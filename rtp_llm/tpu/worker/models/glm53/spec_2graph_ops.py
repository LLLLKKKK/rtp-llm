# -*- coding: utf-8 -*-
"""Compact GLM-5.3 2-Graph wiring skeleton + ITpuTwoGraphModel adapter (lazy JAX)."""
from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.runtime.on_device_accept import (
    pack_per_rank_allow_mask,
    register_jax_pytrees,
    verify_and_accept_jax,
    verify_and_accept_rank_local_jax,
)
from rtp_llm.tpu.worker.runtime.spec_2graph_contracts import (
    Graph1Output,
    Graph2Request,
    Graph2Result,
    ITpuTwoGraphModel,
    PackedAllowMask,
    SamplingParams,
)

__all__ = [
    "Glm53TwoGraphWiringAdapter",
    "build_fused_spec_graph2",
    "build_multi_group_trunk_graph1",
    "build_scanned_trunk_graph1",
    "build_sharded_dp_spec_graph2",
    "maybe_create_glm53_two_graph_coordinator",
    "stack_layer_group_weights",
    "stack_layer_kv_states",
    "unstack_layer_kv_states",
]


def _require_jax() -> Tuple[Any, Any, Any]:
    import jax
    import jax.lax as lax
    import jax.numpy as jnp

    return jax, lax, jnp


def _is_none(x: Any) -> bool:
    return x is None


def _is_arr(x: Any) -> bool:
    return "shape" in dir(x) and "dtype" in dir(x)


def _pos_arity(fn: Callable[..., Any]) -> Optional[int]:
    ps = list(inspect.signature(fn).parameters.values())
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in ps):
        return None
    return sum(p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) for p in ps)


def _stack_tree(seq: Sequence[Any], name: str) -> Any:
    jax, _, jnp = _require_jax()
    if not (items := tuple(seq)):
        raise ValueError(f"{name} must be non-empty")

    def _comb(*ls: Any) -> Any:
        x0 = ls[0]
        if x0 is None:
            if any(x is not None for x in ls[1:]):
                raise ValueError(f"{name}: mismatched None")
            return None
        if type(x0) in (bool, int, float, str, bytes):
            if any(type(x) is not type(x0) or x != x0 for x in ls[1:]):
                raise ValueError(f"{name}: scalar mismatch")
            return x0
        if any(not _is_arr(x) or tuple(x.shape) != tuple(x0.shape) for x in ls):
            raise ValueError(f"{name}: shape/type mismatch")
        return jnp.stack(list(ls), axis=0)

    return jax.tree_util.tree_map(_comb, *items, is_leaf=_is_none)


def stack_layer_group_weights(layers_seq: Sequence[Any]) -> Any:
    return _stack_tree(layers_seq, "layers_seq")


def stack_layer_kv_states(kv_seq: Sequence[Any]) -> Any:
    return _stack_tree(kv_seq, "kv_seq")


def unstack_layer_kv_states(stacked_kv: Any, num_layers: Optional[int] = None) -> Tuple[Any, ...]:
    jax, _, _ = _require_jax()
    arrs = [x for x in jax.tree_util.tree_leaves(stacked_kv, is_leaf=_is_none) if _is_arr(x)]
    n = int(arrs[0].shape[0]) if num_layers is None else int(num_layers)
    return tuple(jax.tree_util.tree_map(lambda x, _i=i: x[_i] if _is_arr(x) else x, stacked_kv, is_leaf=_is_none) for i in range(n))


class _CompiledFn:
    def __init__(self, jitted: Any, traces: List[int], prep: Optional[Callable[..., Tuple[Tuple[Any, ...], Dict[str, Any]]]] = None, *, mesh: Any = None, in_specs: Optional[Dict[str, Any]] = None, out_specs: Optional[Tuple[Any, ...]] = None) -> None:
        self._jitted, self._traces, self._prep, self.mesh, self.in_specs, self.out_specs = jitted, traces, prep, mesh, in_specs, out_specs

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._prep is None:
            return self._jitted(*args, **kwargs)
        a, kw = self._prep(*args, **kwargs)
        return self._jitted(*a, **kw)

    def _cache_size(self) -> int:
        return int(self._jitted._cache_size())

    @property
    def compile_count(self) -> int:
        return int(self._jitted._cache_size())

    @property
    def trace_count(self) -> int:
        return int(self._traces[0])


def _compile_trunk(step_fns: Sequence[Callable[..., Tuple[Any, Any]]], final_norm_fn: Callable[..., Any], lm_head_fn: Callable[..., Any], *, single: bool, donate_kv: bool) -> _CompiledFn:
    jax, lax, _ = _require_jax()
    fns, traces = tuple(step_fns), [0]

    def _part(t: Any) -> Tuple[Any, Any]:
        return (
            jax.tree_util.tree_map(lambda x: x if (_is_arr(x) and len(x.shape) >= 1) else None, t, is_leaf=_is_none),
            jax.tree_util.tree_map(lambda x: None if (_is_arr(x) and len(x.shape) >= 1) else x, t, is_leaf=_is_none),
        )

    def _run(hidden_in: Any, weights: Any, kv: Any, step_meta: Any, *aux: Any) -> Tuple[Any, Any, Any]:
        del aux
        traces[0] += 1
        wg, kg = ((weights,), (kv,)) if single else (tuple(weights), tuple(kv))
        h, out_kv = hidden_in, []
        for fn, w_g, k_g in zip(fns, wg, kg):
            (wd, ws), (kd, ks) = _part(w_g), _part(k_g)
            h, nk = lax.scan(lambda c, wk, _f=fn, _ws=ws, _ks=ks: _f(c, jax.tree_util.tree_map(lambda a, b: b if a is None else a, wk[0], _ws, is_leaf=_is_none), jax.tree_util.tree_map(lambda a, b: b if a is None else a, wk[1], _ks, is_leaf=_is_none), step_meta), h, (wd, kd))
            out_kv.append(nk)
        normed = final_norm_fn(h)
        return normed, lm_head_fn(normed), (out_kv[0] if single else tuple(out_kv))

    return _CompiledFn(jax.jit(_run, donate_argnums=(2,) if donate_kv else ()), traces)


def build_scanned_trunk_graph1(layer_step_fn: Callable[..., Tuple[Any, Any]], final_norm_fn: Callable[..., Any], lm_head_fn: Callable[..., Any], *, donate_kv: bool = False) -> _CompiledFn:
    return _compile_trunk((layer_step_fn,), final_norm_fn, lm_head_fn, single=True, donate_kv=bool(donate_kv))


def build_multi_group_trunk_graph1(group_step_fns: Sequence[Callable[..., Tuple[Any, Any]]], final_norm_fn: Callable[..., Any], lm_head_fn: Callable[..., Any], *, donate_kv: bool = False) -> _CompiledFn:
    return _compile_trunk(group_step_fns, final_norm_fn, lm_head_fn, single=False, donate_kv=bool(donate_kv))


def _samp_tuple(sampling_params: Any, b: int) -> Any:
    sp = SamplingParams.greedy(b) if sampling_params is None else sampling_params
    return (sp.do_sample, sp.temperature, sp.top_k, sp.top_p, sp.prng_seed, sp.force_accept) if type(sp) is SamplingParams else sp


def _commit_and_propose(jax: Any, lax: Any, jnp: Any, h3: Any, acc_t: Any, acc_l: Any, draft_kv: Any, kv_lens: Any, prev: Any, p: int, k_steps: int, c_has_mask: bool, n_p: Optional[int], commit_fn: Callable[..., Any], prop_fn: Callable[..., Any], head_fn: Callable[[Any], Any], *, ep_axis: Any = None, ep_size: int = 1, use_ep_mtp: bool = False, p_has_ep: bool = False) -> Tuple[Any, Any]:
    b_loc = int(acc_t.shape[0])

    def _commit(carry: Tuple[Any, Any], x_j: Tuple[Any, Any, Any]) -> Tuple[Tuple[Any, Any], None]:
        kv_c, kvl_c = carry
        j_i, tj, hj = x_j
        val = j_i < acc_l
        raw = commit_fn(tj, hj, kv_c, kvl_c, val) if c_has_mask else commit_fn(tj, hj, kv_c, kvl_c)
        cand = raw if jax.tree_util.tree_structure(raw, is_leaf=_is_none) == jax.tree_util.tree_structure(kv_c, is_leaf=_is_none) else raw[1]
        n_kv = cand if c_has_mask else jax.tree_util.tree_map(lambda a, o: jnp.where(val.reshape((b_loc,) + (1,) * (a.ndim - 1)), a, o) if (_is_arr(o) and o.ndim >= 1 and o.shape[0] == b_loc) else a, cand, kv_c, is_leaf=_is_none)
        return (n_kv, jnp.where(val, kvl_c + jnp.int32(1), kvl_c)), None

    (kv_mid, kvl_mid), _ = lax.scan(_commit, (draft_kv, jnp.asarray(kv_lens, jnp.int32).reshape((b_loc,))), (jnp.arange(p + 1, dtype=jnp.int32), jnp.concatenate([prev[:, None], acc_t[:, :p]], axis=1).T, jnp.swapaxes(h3, 0, 1)))
    s_ix = jnp.clip(acc_l - 1, 0, p)
    s_h, s_t = h3[jnp.arange(b_loc), s_ix, :], acc_t[jnp.arange(b_loc), s_ix]
    if k_steps == 0:
        return jnp.zeros((b_loc, 0), jnp.int32), kv_mid

    def _prop(carry: Tuple[Any, Any, Any, Any], _: Any) -> Tuple[Tuple[Any, Any, Any, Any], Any]:
        ct, ch, ck, cl = carry
        po = prop_fn(ct, ch, ck, cl, ep_axis=ep_axis if use_ep_mtp else None) if p_has_ep else (prop_fn((ct, ch, ck, cl)) if n_p == 1 else prop_fn(ct, ch, ck, cl))
        nh, nk, nl = (po[0], po[1], cl + 1) if len(po) == 2 else ((po[0], po[1], po[2]) if len(po) == 3 else (po[1], po[2], po[3]))
        if use_ep_mtp and ep_axis is not None and not p_has_ep:
            h_all = lax.all_gather(nh, ep_axis, axis=0, tiled=True)
            owners = jnp.arange(int(h_all.shape[0]), dtype=jnp.int32) // jnp.int32(max(1, int(h_all.shape[0]) // max(1, int(ep_size))))
            nh = lax.psum_scatter(jnp.where((owners == lax.axis_index(ep_axis)).reshape((-1,) + (1,) * (h_all.ndim - 1)), h_all, jnp.zeros_like(h_all)), ep_axis, scatter_dimension=0, tiled=True)
        ho = head_fn(nh)
        nt = ho.astype(jnp.int32) if ho.ndim == 1 else jnp.argmax(ho, axis=-1).astype(jnp.int32)
        return (nt, nh, nk, nl), nt

    (_, _, kv_out, _), st = lax.scan(_prop, (s_t, s_h, kv_mid, kvl_mid), xs=None, length=k_steps)
    return jnp.swapaxes(st, 0, 1).astype(jnp.int32), kv_out


def _h3(h_dev: Any, b: int, p: int) -> Any:
    return h_dev[:, : p + 1, :] if h_dev.ndim == 3 else (h_dev[0, :, : p + 1, :] if h_dev.ndim == 4 else h_dev[: b * (p + 1)].reshape(b, p + 1, int(h_dev.shape[-1])))


def build_fused_spec_graph2(accept_fn: Callable[..., Tuple[Any, Any]], mtp_commit_step_fn: Callable[..., Any], mtp_propose_step_fn: Callable[..., Any], draft_head_fn: Callable[[Any], Any], *, propose_steps: int, future_map_update_fn: Optional[Callable[..., Any]] = None, donate_kv: bool = False) -> _CompiledFn:
    jax, lax, jnp = _require_jax()
    k_steps, n_c, n_p, traces = max(0, int(propose_steps)), _pos_arity(mtp_commit_step_fn), _pos_arity(mtp_propose_step_fn), [0]
    c_has_mask = n_c is None or n_c >= 5

    def _run(h_dev: Any, logits: Any, draft_toks: Any, draft_kv: Any, kv_lens: Any, prev_toks: Any, samp: Any, spec_cap: Any, mask: Any, row_idx: Any, key: Any, draft_probs: Any, fmap: Any, slots: Any, *, vocab_size: int, has_mask: bool, do_fmap: bool) -> Tuple[Any, Any, Any, Any, Any]:
        traces[0] += 1
        dt = jnp.asarray(draft_toks, jnp.int32)
        b, p = int(dt.shape[0]), int(dt.shape[1])
        cap = jnp.full((b,), p, jnp.int32) if spec_cap is None else jnp.asarray(spec_cap, jnp.int32).reshape((b,))
        acc_t, acc_l = accept_fn(logits, dt, samp, mask if has_mask else None, row_idx if has_mask else None, cap, jax.random.PRNGKey(0) if key is None else key, int(vocab_size), draft_probs)
        acc_t, acc_l = jnp.asarray(acc_t, jnp.int32), jnp.asarray(acc_l, jnp.int32).reshape((b,))
        prev = jnp.zeros((b,), jnp.int32) if prev_toks is None else jnp.asarray(prev_toks, jnp.int32).reshape((b,))
        nxt_draft, kv_out = _commit_and_propose(jax, lax, jnp, _h3(h_dev, b, p), acc_t, acc_l, draft_kv, kv_lens, prev, p, k_steps, c_has_mask, n_p, mtp_commit_step_fn, mtp_propose_step_fn, draft_head_fn)
        fmap_out = future_map_update_fn(fmap, slots, acc_t, acc_l, nxt_draft) if (do_fmap and future_map_update_fn is not None and fmap is not None) else fmap
        return acc_t, acc_l, nxt_draft, kv_out, fmap_out

    def _prep(h_dev: Any, logits: Any, draft_toks: Any, draft_kv: Any, kv_lens: Any, prev_toks: Any = None, sampling_params: Any = None, spec_cap: Any = None, allow_mask: Any = None, row_idx: Any = None, key: Any = None, vocab_size: Optional[int] = None, draft_probs: Any = None, fmap: Any = None, slots: Any = None, update_future_map: bool = True) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        import numpy as np
        dt = draft_toks if _is_arr(draft_toks) else np.asarray(draft_toks, np.int32)
        b = int(dt.shape[0])
        s_tup = _samp_tuple(sampling_params, b)
        pm, ri = (allow_mask.packed_allow_mask, allow_mask.logits_row_indices if row_idx is None else row_idx) if type(allow_mask) is PackedAllowMask else (allow_mask, row_idx)
        vs = int(allow_mask.vocab_size) if (vocab_size is None and type(allow_mask) is PackedAllowMask) else int(vocab_size or logits.shape[-1])
        cap = allow_mask.spec_cap if (spec_cap is None and type(allow_mask) is PackedAllowMask) else spec_cap
        sl = np.arange(b, dtype=np.int32) if slots is None else (slots if _is_arr(slots) else np.asarray(slots, dtype=np.int32))
        return (h_dev, logits, dt, draft_kv, kv_lens, prev_toks, s_tup, cap, pm, ri if pm is not None else None, key, draft_probs, fmap, sl), {"vocab_size": vs, "has_mask": pm is not None, "do_fmap": bool(update_future_map and future_map_update_fn is not None and fmap is not None)}

    return _CompiledFn(jax.jit(_run, donate_argnums=(3,) if donate_kv else (), static_argnames=("vocab_size", "has_mask", "do_fmap")), traces, _prep)


def build_sharded_dp_spec_graph2(
    mesh: Any, accept_fn: Optional[Callable[..., Tuple[Any, Any]]], mtp_commit_step_fn: Callable[..., Any],
    mtp_propose_step_fn: Callable[..., Any], draft_head_fn: Callable[[Any], Any], *,
    dp_size: int, seqs_per_rank: int, propose_steps: int, vocab_size: int, ep_axis: Optional[str] = "dp",
    use_ep_mtp: bool = False, future_map_update_fn: Optional[Callable[..., Any]] = None, donate_kv: bool = False,
) -> _CompiledFn:
    """Build ``P('dp', None)`` rank-local sharded Graph 2 with optional EP collective in K-step propose."""
    register_jax_pytrees()
    jax, lax, jnp = _require_jax()
    from jax.sharding import NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.runtime import spmd_mesh

    d, s_loc, k_steps, v_size = int(dp_size), int(seqs_per_rank), max(0, int(propose_steps)), int(vocab_size)
    if d < 1 or s_loc < 1 or v_size < 1 or "dp" not in mesh.axis_names or int(mesh.shape["dp"]) != d:
        raise ValueError(f"invalid mesh/sharding dims dp_size={d}, seqs_per_rank={s_loc}, vocab_size={v_size}, mesh={mesh}")
    ep_axes = () if (not use_ep_mtp or ep_axis is None) else (ep_axis if tuple in type(ep_axis).__mro__ else (ep_axis,))
    if any(ax not in mesh.axis_names for ax in ep_axes):
        raise ValueError(f"ep_axis={ep_axis!r} not in {mesh.axis_names}")
    ep_sz = math.prod(int(mesh.shape[ax]) for ax in ep_axes) if ep_axes else 1
    b_tot, n_c, n_p, traces = d * s_loc, _pos_arity(mtp_commit_step_fn), _pos_arity(mtp_propose_step_fn), [0]
    c_has_mask, p_has_ep = (n_c is None or n_c >= 5), ("ep_axis" in inspect.signature(mtp_propose_step_fn).parameters)
    direct_accept = accept_fn is None or accept_fn is verify_and_accept_jax or accept_fn is verify_and_accept_rank_local_jax
    is_dp_leaf = lambda x: _is_arr(x) and len(x.shape) >= 1 and (int(x.shape[0]) == b_tot or (len(x.shape) >= 2 and tuple(int(z) for z in x.shape[:2]) == (d, s_loc)))
    in_spec_map: Dict[str, Any] = {"hidden": P("dp", None), "logits": P("dp", None), "draft_tokens": P("dp", None), "per_rank_mask": P("dp", None, None), "per_rank_cap": P("dp", None)}

    def _run(h_dev: Any, logits: Any, draft_toks: Any, draft_kv: Any, kv_lens: Any, prev_toks: Any, samp: Any, spec_cap: Any, mask: Any, key: Any, draft_probs: Any, fmap: Any, slots: Any, *, has_mask: bool, do_fmap: bool) -> Tuple[Any, Any, Any, Any, Any]:
        traces[0] += 1
        kv_sp = jax.tree_util.tree_map(lambda x: P("dp", *((None,) * (len(x.shape) - 1))) if is_dp_leaf(x) else P(), draft_kv, is_leaf=_is_none)
        in_sp = (P("dp", *((None,) * (h_dev.ndim - 1))), P("dp", *((None,) * (logits.ndim - 1))), P("dp", None), kv_sp, P("dp"), P("dp"), (P("dp"),) * 6, P("dp", *((None,) * (spec_cap.ndim - 1))), P("dp", None, None) if has_mask else None, P() if key is not None else None, P("dp", None, None) if draft_probs is not None else None)

        def _shard(h_l: Any, lgt_l: Any, dt_l: Any, dkv_l: Any, kvl_l: Any, prev_l: Any, sp_l: Any, cap_l: Any, mask_l: Any, key_l: Any, dp_l: Any) -> Tuple[Any, Any, Any, Any]:
            p = int(dt_l.shape[1])
            cap_v = jnp.reshape(jnp.asarray(cap_l, jnp.int32), (s_loc,))
            cap_v = jnp.clip(jnp.where(cap_v < jnp.int32(0), jnp.int32(p), cap_v), 0, p)
            eff_key = jax.random.PRNGKey(0) if key_l is None else key_l
            mask_2d = jnp.reshape(mask_l, (int(mask_l.shape[1]), int(mask_l.shape[2]))) if (has_mask and mask_l.ndim == 3) else mask_l
            if direct_accept:
                acc_t, acc_l, _ = verify_and_accept_rank_local_jax(lgt_l, dt_l, dp_l, SamplingParams(*sp_l), mask_2d if has_mask else None, cap_v, eff_key, v_size)
            else:
                acc_t, acc_l = accept_fn(lgt_l, dt_l, sp_l, mask_2d if has_mask else None, jnp.arange(s_loc * (p + 1), dtype=jnp.int32) if has_mask else None, cap_v, eff_key, v_size, dp_l)  # type: ignore[misc]
            acc_t, acc_l = jnp.asarray(acc_t, jnp.int32), jnp.asarray(acc_l, jnp.int32).reshape((s_loc,))
            nxt_draft, kv_out = _commit_and_propose(jax, lax, jnp, _h3(h_l, s_loc, p), acc_t, acc_l, dkv_l, kvl_l, prev_l, p, k_steps, c_has_mask, n_p, mtp_commit_step_fn, mtp_propose_step_fn, draft_head_fn, ep_axis=ep_axis, ep_size=ep_sz, use_ep_mtp=use_ep_mtp, p_has_ep=p_has_ep)
            return acc_t, acc_l, nxt_draft, kv_out

        acc_t, acc_l, nxt_draft, kv_out = spmd_mesh.shard_map_compat(jax, _shard, mesh=mesh, in_specs=in_sp, out_specs=(P("dp", None), P("dp"), P("dp", None), kv_sp))(h_dev, logits, draft_toks, draft_kv, kv_lens, prev_toks, samp, spec_cap, mask, key, draft_probs)
        return acc_t, acc_l, nxt_draft, kv_out, (future_map_update_fn(fmap, slots, acc_t, acc_l, nxt_draft) if (do_fmap and future_map_update_fn is not None and fmap is not None) else fmap)

    def _place(arr: Any, spec: Tuple[Any, ...]) -> Any:
        if arr is None:
            return None
        sh = NamedSharding(mesh, P(*spec))
        return arr if (_is_arr(arr) and type(arr).__module__ != "numpy" and "sharding" in dir(arr) and arr.sharding == sh) else spmd_mesh.put_host_array_to_global_sharding(jax, arr, arr.shape, sh)

    def _prep(h_dev: Any, logits: Any, draft_toks: Any, draft_kv: Any, kv_lens: Any, prev_toks: Any = None, sampling_params: Any = None, spec_cap: Any = None, allow_mask: Any = None, row_idx: Any = None, key: Any = None, vocab_size: Optional[int] = None, draft_probs: Any = None, fmap: Any = None, slots: Any = None, update_future_map: bool = True, dp_ranks: Any = None) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        import numpy as np
        del vocab_size
        dt = draft_toks if _is_arr(draft_toks) else np.asarray(draft_toks, np.int32)
        if int(dt.shape[0]) != b_tot:
            raise ValueError(f"draft_tokens batch {dt.shape[0]} != dp_size*seqs_per_rank={b_tot}")
        p, s_tup = int(dt.shape[1]), _samp_tuple(sampling_params, b_tot)
        if type(allow_mask) is tuple and len(allow_mask) == 2:
            pm, cap_src = allow_mask[0], (allow_mask[1] if spec_cap is None else spec_cap)
        elif type(allow_mask) is PackedAllowMask:
            pm, cap_src = (allow_mask.packed_allow_mask, allow_mask.spec_cap if spec_cap is None else spec_cap) if (_is_arr(allow_mask.packed_allow_mask) and allow_mask.packed_allow_mask.ndim == 3) else pack_per_rank_allow_mask(allow_mask, row_idx, b_tot, p, v_size, dp_ranks, d, s_loc, spec_cap=spec_cap)
        elif allow_mask is not None:
            m_arr = allow_mask if _is_arr(allow_mask) else np.asarray(allow_mask, np.int32)
            pm, cap_src = (m_arr, spec_cap) if m_arr.ndim == 3 else pack_per_rank_allow_mask(m_arr, row_idx, b_tot, p, v_size, dp_ranks, d, s_loc, spec_cap=spec_cap)
        else:
            pm, cap_src = None, spec_cap
        cap_arr = np.full((d, s_loc), p, np.int32) if cap_src is None else (cap_src if (_is_arr(cap_src) and type(cap_src).__module__ != "numpy") else np.asarray(cap_src, np.int32))
        if type(cap_arr).__module__ == "numpy" and cap_arr.ndim == 1 and int(cap_arr.shape[0]) == b_tot:
            cap_arr = cap_arr.reshape((d, s_loc))
        prev_arr, kvl_arr = (np.zeros((b_tot,), np.int32) if prev_toks is None else (prev_toks if _is_arr(prev_toks) else np.asarray(prev_toks, np.int32))), (kv_lens if _is_arr(kv_lens) else np.asarray(kv_lens, np.int32))
        in_spec_map.update({"hidden": P("dp", *((None,) * (h_dev.ndim - 1))), "logits": P("dp", *((None,) * (logits.ndim - 1))), "per_rank_cap": P("dp", *((None,) * (cap_arr.ndim - 1)))})
        kv_p = jax.tree_util.tree_map(lambda x: _place(x, ("dp",) + (None,) * (len(x.shape) - 1)) if is_dp_leaf(x) else (_place(x, ()) if _is_arr(x) else x), draft_kv, is_leaf=_is_none)
        sl = None if (fmap is None or future_map_update_fn is None or not update_future_map) else (np.arange(b_tot, dtype=np.int32) if slots is None else (slots if _is_arr(slots) else np.asarray(slots, dtype=np.int32)))
        return (_place(h_dev, ("dp",) + (None,) * (h_dev.ndim - 1)), _place(logits, ("dp",) + (None,) * (logits.ndim - 1)), _place(dt, ("dp", None)), kv_p, _place(kvl_arr, ("dp",)), _place(prev_arr, ("dp",)), tuple(_place(x, ("dp",)) for x in s_tup), _place(cap_arr, ("dp",) + (None,) * (cap_arr.ndim - 1)), None if pm is None else _place(pm, ("dp", None, None)), None if key is None else _place(key, ()), None if draft_probs is None else _place(draft_probs, ("dp", None, None)), fmap, sl), {"has_mask": pm is not None, "do_fmap": bool(sl is not None)}

    return _CompiledFn(jax.jit(_run, donate_argnums=(3,) if donate_kv else (), static_argnames=("has_mask", "do_fmap")), traces, _prep, mesh=mesh, in_specs=in_spec_map, out_specs=(P("dp", None), P("dp"), P("dp", None)))


def _dummy_accept(logits: Any, draft: Any, _samp: Any, mask: Any, rows: Any, cap: Any, _key: Any, vocab: int, _dp: Any) -> Tuple[Any, Any]:
    _, _, jnp = _require_jax()
    b, p = int(draft.shape[0]), int(draft.shape[1])
    flat = logits.reshape(-1, int(logits.shape[-1]))[: b * (p + 1), :vocab].astype(jnp.float32)
    if mask is not None and rows is not None:
        v_ix = jnp.arange(vocab, dtype=jnp.int32)
        flat = flat.at[rows].set(jnp.where(((mask[:, v_ix >> 5] >> (v_ix & 31)) & 1) != 0, flat[rows], -jnp.inf), mode="drop")
    preds = jnp.argmax(flat.reshape(b, p + 1, vocab), axis=-1).astype(jnp.int32)
    n_ok = jnp.sum(jnp.cumprod(((preds[:, :p] == draft) & (jnp.arange(p)[None, :] < cap[:, None])).astype(jnp.int32), axis=1), axis=1)
    pos = jnp.arange(p + 1)[None, :]
    return jnp.where(pos < n_ok[:, None], jnp.concatenate([draft, jnp.zeros((b, 1), jnp.int32)], axis=1), jnp.where(pos == n_ok[:, None], preds, 0)).astype(jnp.int32), (n_ok + 1).astype(jnp.int32)


class Glm53TwoGraphWiringAdapter(ITpuTwoGraphModel):
    """Thin mockable ITpuTwoGraphModel wiring Graph 1 (lax.scan) + Graph 2 (fused)."""

    def __init__(self, *, hidden_size: int = 8, vocab_size: int = 32, num_layers: int = 2, propose_steps: int = 2, layer_step_fn: Optional[Callable[..., Any]] = None, final_norm_fn: Optional[Callable[..., Any]] = None, lm_head_fn: Optional[Callable[..., Any]] = None, accept_fn: Optional[Callable[..., Any]] = None, mtp_commit_step_fn: Optional[Callable[..., Any]] = None, mtp_propose_step_fn: Optional[Callable[..., Any]] = None, draft_head_fn: Optional[Callable[[Any], Any]] = None, future_map_update_fn: Optional[Callable[..., Any]] = None, future_map_capacity: int = 16) -> None:
        self.hidden_size, self.vocab_size, self.num_layers, self.propose_steps = int(hidden_size), int(vocab_size), int(num_layers), int(propose_steps)
        self._layer_step_fn, self._final_norm_fn = layer_step_fn or (lambda h, w, kv, _m: (h + w, kv + 1)), final_norm_fn or (lambda h: h)
        self._lm_head_fn, self._accept_fn = lm_head_fn or (lambda h: h[:, :1].repeat(self.vocab_size, axis=-1)), accept_fn or _dummy_accept
        self._commit_fn = mtp_commit_step_fn or (lambda tok, h, kv, kl: kv + (tok[:, None].astype(kv.dtype) * 0 + h[:, :1] * 0 + 1))
        self._propose_fn, self._head_fn = mtp_propose_step_fn or (lambda tok, h, kv, kl: (h + 0.1, kv + 1, kl + 1)), draft_head_fn or (lambda h: (h[:, 0].astype("int32") % self.vocab_size))
        self._fmap_fn = future_map_update_fn or (lambda fm, sl, acc, _al, nd: fm.at[sl].set(nd[:, 0] if nd.shape[1] > 0 else acc[:, 0]))
        self._fmap_cap, self._g1, self._w, self._kv, self._dkv, self._fmap, self._g2_by_k = int(future_map_capacity), None, None, None, None, None, {}

    def _ensure_state(self, b: int) -> None:
        _, _, jnp = _require_jax()
        if self._g1 is None:
            self._g1, self._w = build_scanned_trunk_graph1(self._layer_step_fn, self._final_norm_fn, self._lm_head_fn), stack_layer_group_weights([jnp.zeros((1,), jnp.float32) for _ in range(self.num_layers)])
        if self._kv is None or self._kv.shape[1] != b:
            self._kv = stack_layer_kv_states([jnp.zeros((b, self.hidden_size), jnp.float32) for _ in range(self.num_layers)])
        if self._dkv is None or self._dkv.shape[0] != b:
            self._dkv = jnp.zeros((b, self.hidden_size), jnp.float32)
        if self._fmap is None:
            self._fmap = jnp.zeros((self._fmap_cap,), jnp.int32)

    def run_graph1_verify(self, inputs: Mapping[str, Any]) -> Graph1Output:
        _, _, jnp = _require_jax()
        p_step, b, toks_raw = int(inputs.get("propose_step", self.propose_steps)), int(inputs.get("num_seqs", len(inputs.get("seq_lens", [1])))), inputs.get("token_ids")
        t_tot = int(inputs.get("total_tokens", b * (p_step + 1))) if toks_raw is None else int(len(toks_raw))
        toks = jnp.zeros((t_tot,), jnp.int32) if toks_raw is None else jnp.asarray(toks_raw, jnp.int32)
        self._ensure_state(b)
        h_out, logits, self._kv = self._g1(jnp.broadcast_to((toks[:, None].astype(jnp.float32) * 0.01), (t_tot, self.hidden_size)), self._w, self._kv, None)
        return Graph1Output(hidden_dev=h_out, logits_dev=logits, num_seqs=b, propose_step=p_step, vocab_size=self.vocab_size, total_tokens=t_tot, hidden_size=self.hidden_size)

    def run_graph2_spec(self, req: Graph2Request, hidden_dev: Any, logits_dev: Any, aux_dev: Optional[Any] = None) -> Graph2Result:
        del aux_dev
        k = int(req.propose_steps or self.propose_steps)
        self._ensure_state(len(req.draft_tokens))
        g2 = self._g2_by_k.get(k) or self._g2_by_k.setdefault(k, build_fused_spec_graph2(self._accept_fn, self._commit_fn, self._propose_fn, self._head_fn, propose_steps=k, future_map_update_fn=self._fmap_fn))
        acc_t, acc_l, nxt, self._dkv, self._fmap = g2(hidden_dev, logits_dev, req.draft_tokens, self._dkv, req.draft_kv_lens, sampling_params=req.sampling, spec_cap=req.spec_cap, allow_mask=req.allow_mask, draft_probs=req.draft_probs, fmap=self._fmap, slots=req.request_slots, update_future_map=req.update_future_map)
        return Graph2Result(accepted_tokens=acc_t, accept_len=acc_l, next_draft_tokens=nxt)

    def update_future_map(self, request_slots: Sequence[int], accepted_tokens: Any, accept_len: Any, next_draft_tokens: Any) -> None:
        _, _, jnp = _require_jax()
        self._fmap = self._fmap_fn(jnp.zeros((self._fmap_cap,), jnp.int32) if self._fmap is None else self._fmap, jnp.asarray(request_slots, jnp.int32), jnp.asarray(accepted_tokens, jnp.int32), jnp.asarray(accept_len, jnp.int32), jnp.asarray(next_draft_tokens, jnp.int32))

    def on_async_reset(self) -> None:
        self._kv = self._dkv = self._fmap = None


def maybe_create_glm53_two_graph_coordinator(runner: Any) -> Any:
    """Create a GLM-5.3 TwoGraphSpecCoordinator when ``enable_2graph_spec`` is truthy."""
    cfg = runner.config if "config" in dir(runner) and runner.config is not None else {}
    raw_en = cfg["enable_2graph_spec"] if "enable_2graph_spec" in cfg else False
    enabled = (str(raw_en).strip().lower() not in ("", "0", "false", "no", "off")) if str in type(raw_en).__mro__ else bool(raw_en)
    if not enabled:
        return None
    from rtp_llm.tpu.worker.models.glm53.decode_contracts import resolve_decode_tuning
    from rtp_llm.tpu.worker.runtime.spec_2graph import TwoGraphSpecCoordinator

    tuning = resolve_decode_tuning(cfg)
    max_if = max(1, int(cfg["two_graph_max_in_flight"] if "two_graph_max_in_flight" in cfg and cfg["two_graph_max_in_flight"] is not None else 2))
    sync_dbg = bool(cfg["two_graph_sync_debug"] if "two_graph_sync_debug" in cfg else False)
    if tuning.real_2graph:
        from rtp_llm.tpu.worker.models.glm53.spec_2graph_real import create_glm53_real_2graph_coordinator

        sh_head = runner._sharded_head if "_sharded_head" in dir(runner) else None
        return create_glm53_real_2graph_coordinator(runner, tuning, max_in_flight=max_if, sync_debug=sync_dbg, sharded_head=sh_head)

    geom = runner.geometry if "geometry" in dir(runner) else None
    raw_layers = runner.layers if "layers" in dir(runner) else ()
    raw_k = next((cfg[k] for k in ("mtp_gen_num_per_cycle", "gen_num_per_cycle", "mtp_steps", "num_draft_tokens", "propose_steps") if k in cfg and cfg[k] is not None), 2)
    h_sz = int(geom.hidden) if geom is not None else int(cfg["hidden_size"] if "hidden_size" in cfg and cfg["hidden_size"] else 8)
    v_sz = int(geom.vocab) if geom is not None else int(cfg["vocab_size"] if "vocab_size" in cfg and cfg["vocab_size"] else 32)
    n_l = max(1, len(raw_layers)) if raw_layers else (int(geom.num_layers) if geom is not None else int(cfg["num_layers"] if "num_layers" in cfg and cfg["num_layers"] else 2))
    fmap_cap = max(16, int((runner.s_max if "s_max" in dir(runner) and runner.s_max else 64)))
    adapter = Glm53TwoGraphWiringAdapter(hidden_size=h_sz, vocab_size=v_sz, num_layers=n_l, propose_steps=max(0, int(raw_k)), future_map_capacity=fmap_cap)
    return TwoGraphSpecCoordinator(adapter, max_in_flight=max_if, sync_debug=sync_dbg, name="glm53_2graph_spec")
