# -*- coding: utf-8 -*-
"""Vocab-sharded & replicated LM head greedy samplers parameterized by SPMD sharding axis."""
from __future__ import annotations

from functools import partial
from typing import Any, Dict, Optional, Protocol, Sequence, Tuple

_DEFAULT_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 40, 64, 80, 96, 128, 256)


def vocab_pad_len(vocab_size: int, n_shards: int) -> Tuple[int, int]:
    """Return ``(v_pad, v_local)`` such that ``v_pad >= vocab_size`` and divisible by ``n_shards``."""
    v = max(1, int(vocab_size))
    ns = max(1, int(n_shards))
    v_pad = ((v + ns - 1) // ns) * ns
    return v_pad, v_pad // ns


def pad_and_shard_lm_head(
    jax_mod: Any, jnp: Any, lm_head_nk: Any, mesh: Any, P: Any, *,
    axis: str = "b", dtype: Optional[Any] = None,
) -> Tuple[Any, int]:
    """Pad ``lm_head [V, H]`` along vocab axis and shard ``P(axis, None)`` over ``mesh``."""
    import numpy as np
    from jax.sharding import NamedSharding

    vocab = int(lm_head_nk.shape[0])
    hidden = int(lm_head_nk.shape[1])
    n_shards = int(mesh.shape[axis])
    v_pad, _ = vocab_pad_len(vocab, n_shards)
    tgt_dt = dtype if dtype is not None else lm_head_nk.dtype
    sh = NamedSharding(mesh, P(axis, None))

    if type(lm_head_nk) is np.ndarray:
        host = lm_head_nk
        if v_pad > vocab:
            pad_np = np.zeros((v_pad - vocab, hidden), dtype=host.dtype)
            host = np.concatenate([host, pad_np], axis=0)
        v_loc = v_pad // n_shards
        pcs = [
            jax_mod.device_put(jnp.asarray(host[int(idx[0].start or 0) : int(idx[0].stop)], tgt_dt), dev)
            for dev, idx in sh.addressable_devices_indices_map((v_pad, hidden)).items()
        ]
        del v_loc
        return jax_mod.make_array_from_single_device_arrays((v_pad, hidden), sh, pcs), vocab

    w = jnp.asarray(lm_head_nk, tgt_dt)
    if v_pad > vocab:
        w = jnp.pad(w, ((0, v_pad - vocab), (0, 0)))
    return jax_mod.device_put(w, sh), vocab


def sharded_greedy_argmax_core(
    jnp: Any, lax: Any, h_rows: Any, w_loc: Any, *,
    axis: Optional[str], orig_vocab: int, chunk_rows: int = 4096,
) -> Any:
    """Inside-shard_map chunked greedy argmax over ``P(axis, None)`` sharded LM head weights.

    Guarantees exact lowest-global-index tie-breaking and ignores padded rows ``>= orig_vocab``.
    """
    v_loc, hidden = int(w_loc.shape[0]), int(w_loc.shape[1])
    x_dt = jnp.bfloat16 if w_loc.dtype == jnp.bfloat16 else jnp.float32
    x = jnp.asarray(h_rows, x_dt).reshape(-1, hidden)
    n_rows = int(x.shape[0])
    step = max(1, min(int(chunk_rows), v_loc))
    n_chunks = (v_loc + step - 1) // step
    r_idx = jnp.arange(n_rows, dtype=jnp.int32)
    rank = lax.axis_index(axis) if axis else jnp.int32(0)
    base_rank = rank * jnp.int32(v_loc)
    v_lim = jnp.int32(orig_vocab)
    ar_step = jnp.arange(step, dtype=jnp.int32)

    init = (jnp.full((n_rows,), -jnp.inf, jnp.float32), jnp.full((n_rows,), v_lim, jnp.int32))
    if axis and "pcast" in dir(lax):
        init = (lax.pcast(init[0], axis, to="varying"), lax.pcast(init[1], axis, to="varying"))

    def _body(ci: Any, st: Tuple[Any, Any]) -> Tuple[Any, Any]:
        bv, bi = st
        r0 = jnp.minimum(ci * jnp.int32(step), jnp.int32(v_loc - step))
        w_blk = lax.dynamic_slice_in_dim(w_loc, r0, step, axis=0)
        lg = lax.dot_general(x, jnp.asarray(w_blk, x_dt), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
        g_idx = base_rank + r0 + ar_step
        lg = jnp.where((g_idx < v_lim)[None, :], lg, -jnp.inf)
        loc_ix = jnp.argmax(lg, axis=-1).astype(jnp.int32)
        vals = lg[r_idx, loc_ix]
        cand_g = base_rank + r0 + loc_ix
        # Tie-break preferring lowest global vocab index even when overlapping tail slice occurs.
        take = (vals > bv) | ((vals == bv) & (cand_g < bi))
        return jnp.where(take, vals, bv), jnp.where(take, cand_g, bi)

    bv_loc, bi_loc = lax.fori_loop(0, n_chunks, _body, init)
    if not axis:
        return jnp.where(bi_loc < v_lim, bi_loc, jnp.int32(0))
    max_val = lax.pmax(bv_loc, axis)
    cand_global = jnp.where(bv_loc == max_val, bi_loc, jnp.int32(orig_vocab + 1))
    best_global = lax.pmin(cand_global, axis)
    return jnp.where(best_global < v_lim, best_global, jnp.int32(0))


def _pick_bucket(n: int, buckets: Sequence[int]) -> int:
    for b in buckets:
        if int(b) >= int(n):
            return int(b)
    return int(n)


class HeadSampler(Protocol):
    mode: str
    axis: Optional[str]

    def sample_greedy(self, hiddens: Any, *, bucketed: bool = True) -> Any: ...


class ReplicatedHeadSampler:
    """Chunked greedy sampler on replicated ``P()`` LM head weights (zero vocab collectives)."""

    def __init__(
        self, jax_mod: Any, lm_head_nk: Any, *,
        repl_sharding: Any = None, chunk_rows: int = 4096, buckets: Sequence[int] = _DEFAULT_BUCKETS,
    ) -> None:
        self.mode = "replicated"
        self.axis = None
        self._jax = jax_mod
        self.weight = lm_head_nk
        self._repl = repl_sharding if repl_sharding is not None else (lm_head_nk.sharding if "sharding" in dir(lm_head_nk) else None)
        self._vocab = int(lm_head_nk.shape[0])
        self._hidden = int(lm_head_nk.shape[1])
        self._chunk = int(chunk_rows)
        self._buckets = tuple(int(b) for b in buckets)
        self._jits: Dict[Any, Any] = {}

    def sample_greedy(self, hiddens: Any, *, bucketed: bool = True) -> Any:
        import jax.lax as lax, jax.numpy as jnp

        h = jnp.asarray(hiddens).reshape(-1, self._hidden)
        n_rows = int(h.shape[0])
        b_pad = _pick_bucket(max(1, n_rows), self._buckets) if bucketed else max(1, n_rows)
        sh = self._repl
        ck = ("rep_greedy", b_pad, str(h.dtype), sh)
        fn = self._jits[ck] if ck in self._jits else None
        if fn is None:
            vocab, chunk, hidden = self._vocab, self._chunk, self._hidden

            def _run(x_in: Any, w_in: Any) -> Any:
                xp = jnp.pad(x_in.reshape(-1, hidden), ((0, max(0, b_pad - int(x_in.shape[0]))), (0, 0))) if int(x_in.shape[0]) < b_pad else x_in.reshape(b_pad, hidden)
                return sharded_greedy_argmax_core(jnp, lax, xp, w_in, axis=None, orig_vocab=vocab, chunk_rows=chunk)

            kw: Dict[str, Any] = {"out_shardings": sh} if sh is not None else {}
            fn = self._jits[ck] = self._jax.jit(_run, **kw)
        if b_pad > n_rows:
            h_in = jnp.pad(h, ((0, b_pad - n_rows), (0, 0)))
        else:
            h_in = h
        return fn(h_in, self.weight)[:n_rows]


class VocabShardedHeadSampler:
    """Chunked greedy sampler across ``P(axis, None)`` vocab-sharded LM head without logit materialization."""

    def __init__(
        self, jax_mod: Any, lm_head_nk: Any, mesh: Any, *,
        axis: str = "b", chunk_rows: int = 4096, buckets: Sequence[int] = _DEFAULT_BUCKETS, dtype: Optional[Any] = None,
    ) -> None:
        import jax.numpy as jnp
        from jax.sharding import NamedSharding, PartitionSpec as P

        self.mode = "vocab_sharded"
        self.axis = str(axis)
        self._jax = jax_mod
        self._mesh = mesh
        self._P = P
        self._repl = NamedSharding(mesh, P())
        self._hidden = int(lm_head_nk.shape[1])
        self._chunk = int(chunk_rows)
        self._buckets = tuple(int(b) for b in buckets)
        self._jits: Dict[Any, Any] = {}
        self.weight, self._orig_vocab = pad_and_shard_lm_head(
            jax_mod, jnp, lm_head_nk, mesh, P, axis=self.axis, dtype=dtype,
        )

    def sample_greedy(self, hiddens: Any, *, bucketed: bool = True) -> Any:
        import jax.lax as lax, jax.numpy as jnp

        h = jnp.asarray(hiddens).reshape(-1, self._hidden)
        n_rows = int(h.shape[0])
        b_pad = _pick_bucket(max(1, n_rows), self._buckets) if bucketed else max(1, n_rows)
        if b_pad > n_rows:
            h_in = jnp.pad(h, ((0, b_pad - n_rows), (0, 0)))
        else:
            h_in = h
        if (h_in.sharding if "sharding" in dir(h_in) else None) != self._repl:
            h_in = self._jax.device_put(h_in, self._repl)
        ck = ("vsh_greedy", b_pad, str(h_in.dtype), self.axis)
        fn = self._jits[ck] if ck in self._jits else None
        if fn is None:
            P, ax, orig_v, chunk = self._P, self.axis, self._orig_vocab, self._chunk

            def _map_fn(x_loc: Any, w_loc: Any) -> Any:
                return sharded_greedy_argmax_core(jnp, lax, x_loc, w_loc, axis=ax, orig_vocab=orig_v, chunk_rows=chunk)

            if "shard_map" in dir(self._jax):
                body = self._jax.shard_map(_map_fn, mesh=self._mesh, in_specs=(P(), P(ax, None)), out_specs=P())
            else:
                from jax.experimental.shard_map import shard_map
                body = shard_map(_map_fn, mesh=self._mesh, in_specs=(P(), P(ax, None)), out_specs=P(), check_vma=False)
            fn = self._jits[ck] = self._jax.jit(body, out_shardings=self._repl)
        return fn(h_in, self.weight)[:n_rows]


def make_head_sampler(
    mode: str, jax_mod: Any, lm_head_nk: Any, *,
    mesh: Any = None, repl_sharding: Any = None, axis: str = "b", chunk_rows: int = 4096,
    buckets: Sequence[int] = _DEFAULT_BUCKETS, dtype: Optional[Any] = None,
) -> HeadSampler:
    """Create ``replicated`` or ``vocab_sharded`` HeadSampler for a mesh/axis."""
    m = str(mode)
    if m == "replicated" or mesh is None or int(mesh.shape[axis]) <= 1:
        return ReplicatedHeadSampler(
            jax_mod, lm_head_nk, repl_sharding=repl_sharding, chunk_rows=chunk_rows, buckets=buckets,
        )
    if m == "vocab_sharded":
        return VocabShardedHeadSampler(
            jax_mod, lm_head_nk, mesh, axis=axis, chunk_rows=chunk_rows, buckets=buckets, dtype=dtype,
        )
    raise ValueError(f"Unknown lm_head_mode={mode!r}")


__all__ = [
    "HeadSampler",
    "ReplicatedHeadSampler",
    "VocabShardedHeadSampler",
    "make_head_sampler",
    "pad_and_shard_lm_head",
    "sharded_greedy_argmax_core",
    "vocab_pad_len",
]
