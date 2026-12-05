# -*- coding: utf-8 -*-
"""Generic vocab/EP sharded LM head operations and sharded greedy argmax (no worker.models imports)."""
from __future__ import annotations

from typing import Any, Callable, Optional, Protocol, Tuple, runtime_checkable

from rtp_llm.tpu.worker.modules.base import linear, sampling
from rtp_llm.tpu.worker.runtime import spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind

__all__ = [
    "Glm53ShardedHead",
    "IShardedHead",
    "ShardedHead",
    "_greedy_sample_head_jax",
    "_head_logits_jax",
    "_head_w_pspec",
    "_hw_shard_info",
    "_make_draft_logits_fn",
    "_make_greedy_head_fn",
    "make_sharded_head",
]

_FP8_E4M3_MAX = 448.0


@runtime_checkable
class IShardedHead(Protocol):
    def greedy_tokens(self, hidden: Any) -> Any: ...
    def logits(self, hidden: Any) -> Any: ...


def _head_w_pspec(head_w: Any, *, ep_ax: Any, ep_sz: int) -> Any:
    from jax.sharding import PartitionSpec as P

    if type(head_w) is tuple and ep_ax is not None and int(ep_sz) > 1 and int(head_w[0].shape[0]) % int(ep_sz) == 0:
        return (P(ep_ax, None), P(ep_ax,))
    if ep_ax is not None and int(ep_sz) > 1 and type(head_w) is not tuple and head_w is not None:
        if "sharding" in dir(head_w) and head_w.sharding is not None and "spec" in dir(head_w.sharding):
            spec = tuple(head_w.sharding.spec)
            if spec and spec[0] is not None:
                return P(ep_ax, None)
    return (P(), P()) if type(head_w) is tuple else P()


def _hw_shard_info(hw_pspec: Any, mesh: Any) -> Tuple[Any, int, Tuple[Tuple[str, int], ...]]:
    first_spec = None
    if type(hw_pspec) is tuple:
        if hw_pspec and hw_pspec[0] is not None:
            if type(hw_pspec[0]) is str or type(hw_pspec[0]) is tuple:
                first_spec = hw_pspec[0]
            elif "partition_spec" in dir(hw_pspec[0]) or len(hw_pspec) == 2:
                first_spec = hw_pspec[0][0] if hw_pspec[0] else None
    elif hw_pspec is not None and len(hw_pspec) > 0:
        first_spec = hw_pspec[0]
    if first_spec is None:
        return None, 1, ()
    ax = first_spec
    dims = tuple((a, int(mesh.shape[a])) for a in (ax if type(ax) is tuple else (ax,)))
    sz = 1
    for _, d in dims:
        sz *= d
    return ax, sz, dims


def _head_logits_jax(h: Any, head_w: Any) -> Any:
    _, _, jnp = sbind.require_worker_jax()
    if type(head_w) is tuple:
        return linear.fp8_decode_linear_w8a16(h, head_w[0], head_w[1], w_is_nk=True, out_dtype=jnp.float32)
    return jnp.matmul(h.astype(jnp.float32), head_w.astype(jnp.float32).T)


def _greedy_local_dense_chunks(
    x_2d: Any,
    w_loc: Any,
    *,
    chunk_rows: int,
    lax: Any,
    jnp: Any,
) -> Tuple[Any, Any]:
    vocab_loc = int(w_loc.shape[0])
    n_rows = int(x_2d.shape[0])
    step = max(1, min(int(chunk_rows), vocab_loc))
    n_chunks = (vocab_loc + step - 1) // step
    x_f = x_2d.astype(jnp.float32)
    w_f = w_loc.astype(jnp.float32)
    if n_chunks == 1:
        lg = jnp.matmul(x_f, w_f.T)
        bi = jnp.argmax(lg, axis=-1).astype(jnp.int32)
        bv = jnp.take_along_axis(lg, bi[:, None], axis=-1)[:, 0]
        return bv, bi

    def _body(ci: Any, st: Tuple[Any, Any]) -> Tuple[Any, Any]:
        b_v, b_i = st
        raw_r0 = ci * jnp.int32(step)
        r0 = jnp.minimum(raw_r0, jnp.int32(vocab_loc - step))
        w_blk = lax.dynamic_slice_in_dim(w_f, r0, step, axis=0)
        lg = jnp.matmul(x_f, w_blk.T)
        mask = (r0 + jnp.arange(step, dtype=jnp.int32)) >= raw_r0
        lg_m = jnp.where(mask[None, :], lg, jnp.float32(-jnp.inf))
        ci_loc = jnp.argmax(lg_m, axis=-1).astype(jnp.int32)
        cv = jnp.take_along_axis(lg_m, ci_loc[:, None], axis=-1)[:, 0]
        return jnp.where(cv > b_v, cv, b_v), jnp.where(cv > b_v, ci_loc + r0, b_i)

    return lax.fori_loop(0, n_chunks, _body, (jnp.full((n_rows,), -jnp.inf, jnp.float32), jnp.zeros((n_rows,), jnp.int32)))


def _greedy_sample_head_jax(
    h: Any,
    head_w: Any,
    *,
    chunk_rows: int = 4096,
    p_ax: Optional[str] = None,
    p_sz: int = 1,
    hw_ax: Any = None,
    hw_sz: int = 1,
    hw_dims: Tuple[Tuple[str, int], ...] = (),
) -> Any:
    if type(head_w) is not tuple and hw_sz <= 1:
        return sampling.greedy_sample_chunked_jax(h, head_w, chunk_rows=chunk_rows)
    _, lax, jnp = sbind.require_worker_jax()
    if type(head_w) is tuple:
        wq, ws = head_w
        vocab_loc, hidden = int(wq.shape[0]), int(wq.shape[1])
        x_in = jnp.asarray(h, jnp.bfloat16).reshape(-1, hidden)
        n_loc = int(x_in.shape[0])
        gather_p = bool(hw_sz > 1 and p_ax is not None and p_sz > 1)
        x_2d = lax.all_gather(x_in, axis_name=p_ax, tiled=True) if gather_p else x_in
        n_rows, ws_f32 = int(x_2d.shape[0]), jnp.asarray(ws, jnp.float32).reshape(-1)
        if (tpu_lg := linear.quantized_linear_tpu(x_2d, wq, ws_f32)) is not None:
            lg_f = tpu_lg.astype(jnp.float32)
            bi = jnp.argmax(lg_f, axis=-1).astype(jnp.int32)
            bv = jnp.take_along_axis(lg_f, bi[:, None], axis=-1)[:, 0]
        else:
            step = min(int(chunk_rows), vocab_loc)
            n_chunks = (vocab_loc + step - 1) // step
            if n_chunks == 1:
                lg_f = linear.fp8_decode_linear_w8a16(x_2d, wq, ws_f32, w_is_nk=True, out_dtype=jnp.float32)
                bi = jnp.argmax(lg_f, axis=-1).astype(jnp.int32)
                bv = jnp.take_along_axis(lg_f, bi[:, None], axis=-1)[:, 0]
            else:
                def _body(ci: Any, st: Tuple[Any, Any]) -> Tuple[Any, Any]:
                    b_v, b_i = st
                    raw_r0 = ci * jnp.int32(step)
                    r0 = jnp.minimum(raw_r0, jnp.int32(vocab_loc - step))
                    lg = jnp.where(
                        ((r0 + jnp.arange(step, dtype=jnp.int32)) >= raw_r0)[None, :],
                        linear.fp8_decode_linear_w8a16(
                            x_2d,
                            lax.dynamic_slice(wq, (r0, 0), (step, hidden)),
                            lax.dynamic_slice(ws_f32, (r0,), (step,)),
                            w_is_nk=True,
                            out_dtype=jnp.float32,
                        ),
                        jnp.float32(-jnp.inf),
                    )
                    ci_loc = jnp.argmax(lg, axis=-1).astype(jnp.int32)
                    cv = jnp.take_along_axis(lg, ci_loc[:, None], axis=-1)[:, 0]
                    return jnp.where(cv > b_v, cv, b_v), jnp.where(cv > b_v, ci_loc + r0, b_i)

                bv, bi = lax.fori_loop(0, n_chunks, _body, (jnp.full((n_rows,), -jnp.inf, jnp.float32), jnp.zeros((n_rows,), jnp.int32)))
    else:
        w_loc = head_w
        vocab_loc, hidden = int(w_loc.shape[0]), int(w_loc.shape[1])
        x_in = jnp.asarray(h, jnp.float32 if w_loc.dtype == jnp.float32 else jnp.bfloat16).reshape(-1, hidden)
        n_loc = int(x_in.shape[0])
        gather_p = bool(hw_sz > 1 and p_ax is not None and p_sz > 1)
        x_2d = lax.all_gather(x_in, axis_name=p_ax, tiled=True) if gather_p else x_in
        bv, bi = _greedy_local_dense_chunks(x_2d, w_loc, chunk_rows=chunk_rows, lax=lax, jnp=jnp)

    if hw_sz <= 1:
        return bi
    sidx = jnp.int32(0)
    for ax_n, ax_d in hw_dims:
        sidx = sidx * jnp.int32(ax_d) + lax.axis_index(ax_n)
    g_vals, g_idxs = lax.all_gather(bv, axis_name=hw_ax), lax.all_gather(bi + sidx * jnp.int32(vocab_loc), axis_name=hw_ax)
    g_best = jnp.take_along_axis(g_idxs, jnp.argmax(g_vals, axis=0)[None, :], axis=0)[0]
    return lax.dynamic_slice_in_dim(g_best, lax.axis_index(p_ax) * n_loc, n_loc, axis=0) if gather_p else g_best


def _make_greedy_head_fn(mesh: Any, hw_pspec: Any) -> Callable[..., Any]:
    jax, (hw_ax, hw_sz, hw_dims) = sbind.require_worker_jax()[0], _hw_shard_info(hw_pspec, mesh)
    from jax.sharding import PartitionSpec as P

    if hw_sz <= 1:
        return lambda h, w: _greedy_sample_head_jax(h, w)
    return spmd_mesh.shard_map_compat(
        jax,
        lambda h, w: _greedy_sample_head_jax(h, w, hw_ax=hw_ax, hw_sz=hw_sz, hw_dims=hw_dims),
        mesh=mesh,
        in_specs=(P(), hw_pspec),
        out_specs=P(),
    )


def _make_draft_logits_fn(mesh: Any, hid_sp: Any, hw_pspec: Any) -> Callable[..., Any]:
    (jax, lax, jnp), (hw_ax, hw_sz, _) = sbind.require_worker_jax(), _hw_shard_info(hw_pspec, mesh)
    if hw_sz <= 1:
        return lambda h, hw: _head_logits_jax(h, hw)
    return spmd_mesh.shard_map_compat(
        jax,
        lambda h, hw: jnp.transpose(lax.all_gather(_head_logits_jax(h, hw), axis_name=hw_ax), (1, 2, 0, 3)).reshape(
            int(h.shape[0]), int(h.shape[1]), -1
        ),
        mesh=mesh,
        in_specs=(hid_sp, hw_pspec),
        out_specs=hid_sp,
    )


def _axis_size(mesh: Any, ep_axis: Any) -> Tuple[Any, int, Tuple[Tuple[str, int], ...]]:
    if mesh is None or ep_axis is None:
        return None, 1, ()
    dims = tuple((a, int(mesh.shape[a])) for a in (ep_axis if type(ep_axis) is tuple else (ep_axis,)))
    sz = 1
    for _, d in dims:
        sz *= d
    return ep_axis, sz, dims


class ShardedHead:
    """Vocab-sharded LM / draft head over ``ep_axis`` supporting bf16 and per-row FP8."""

    def __init__(self, head_w: Any, hw_pspec: Any, mesh: Any, *, ep_axis: Any, chunk_rows: int = 4096) -> None:
        self._head_w = head_w
        self._hw_pspec = hw_pspec
        self._mesh = mesh
        self._ep_axis = ep_axis
        self._chunk_rows = int(chunk_rows)
        jax, lax, jnp = sbind.require_worker_jax()
        from jax.sharding import PartitionSpec as P

        self._hw_ax, self._hw_sz, self._hw_dims = _axis_size(mesh, ep_axis)
        self._rep_p = P()
        if mesh is not None and self._hw_sz > 1:
            hw_ax, hw_sz, hw_dims = self._hw_ax, self._hw_sz, self._hw_dims
            cr = self._chunk_rows
            self._greedy_fn = spmd_mesh.shard_map_compat(
                jax,
                lambda h, w: _greedy_sample_head_jax(
                    h, w, chunk_rows=cr, hw_ax=hw_ax, hw_sz=hw_sz, hw_dims=hw_dims
                ),
                mesh=mesh,
                in_specs=(P(), hw_pspec),
                out_specs=P(),
            )
            self._logits_fn = spmd_mesh.shard_map_compat(
                jax,
                lambda h, w: jnp.transpose(lax.all_gather(_head_logits_jax(h, w), axis_name=hw_ax), (1, 0, 2)).reshape(
                    int(h.shape[0]), -1
                ),
                mesh=mesh,
                in_specs=(P(), hw_pspec),
                out_specs=P(),
            )
        else:
            self._greedy_fn = lambda h, w: _greedy_sample_head_jax(h, w, chunk_rows=self._chunk_rows)
            self._logits_fn = lambda h, w: _head_logits_jax(h, w)

    @property
    def sharded_weight(self) -> Any:
        return self._head_w

    @property
    def pspec(self) -> Any:
        return self._hw_pspec

    def greedy_tokens(self, hidden: Any) -> Any:
        _, _, jnp = sbind.require_worker_jax()
        return self._greedy_fn(hidden, self._head_w).astype(jnp.int32)

    def logits(self, hidden: Any) -> Any:
        _, _, jnp = sbind.require_worker_jax()
        return self._logits_fn(hidden, self._head_w).astype(jnp.float32)


Glm53ShardedHead = ShardedHead


def make_sharded_head(head_w: Any, mesh: Any, ep_axis: Any, *, dtype: str = "bf16") -> IShardedHead:
    """Create vocab-sharded ``IShardedHead`` over ``ep_axis`` with strict divisibility checks."""
    dt_s = str(dtype).strip().lower()
    if dt_s not in ("bf16", "fp8"):
        raise ValueError(f"sharded_head dtype must be 'bf16' or 'fp8', got {dtype!r}")
    jax, _, jnp = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    _, ep_sz, _ = _axis_size(mesh, ep_axis)
    is_tup = type(head_w) is tuple
    vocab = int(head_w[0].shape[0]) if is_tup else int(head_w.shape[0])
    if ep_sz > 1 and vocab % ep_sz != 0:
        raise ValueError(f"vocab_size={vocab} must be divisible by ep_size={ep_sz} for sharded lm_head")

    w_pspec = P(ep_axis, None) if (ep_axis is not None and ep_sz > 1) else P()
    s_pspec = P(ep_axis,) if (ep_axis is not None and ep_sz > 1) else P()

    if is_tup:
        wq, ws = head_w
        if mesh is not None and ep_sz > 1:
            wq = jax.device_put(wq, spmd_mesh.make_sharding(mesh, w_pspec))
            ws = jax.device_put(ws, spmd_mesh.make_sharding(mesh, s_pspec))
        return ShardedHead((wq, ws), (w_pspec, s_pspec), mesh, ep_axis=ep_axis)

    w_arr = jnp.asarray(head_w)
    if dt_s == "fp8":
        w_f32 = w_arr.astype(jnp.float32)
        ws = jnp.max(jnp.abs(w_f32), axis=-1) / jnp.float32(_FP8_E4M3_MAX)
        inv = jnp.where(ws > 0, jnp.float32(1.0) / jnp.where(ws > 0, ws, jnp.float32(1.0)), jnp.float32(0.0))
        wq = jnp.clip(w_f32 * inv[:, None], -_FP8_E4M3_MAX, _FP8_E4M3_MAX).astype(jnp.float8_e4m3fn)
        if mesh is not None:
            wq = jax.device_put(wq, spmd_mesh.make_sharding(mesh, w_pspec))
            ws = jax.device_put(ws, spmd_mesh.make_sharding(mesh, s_pspec))
        return ShardedHead((wq, ws), (w_pspec, s_pspec), mesh, ep_axis=ep_axis)

    if mesh is not None:
        w_arr = jax.device_put(w_arr, spmd_mesh.make_sharding(mesh, w_pspec))
    return ShardedHead(w_arr, w_pspec, mesh, ep_axis=ep_axis)
