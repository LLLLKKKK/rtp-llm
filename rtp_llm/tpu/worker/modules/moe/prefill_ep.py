# -*- coding: utf-8 -*-
"""Generic prefill EP MoE router, pad-masking, ragged-EP v2, and TP/EP compute-comm overlap."""
from __future__ import annotations

from typing import Any, Callable, Optional, Protocol, Tuple, runtime_checkable

from rtp_llm.tpu.worker.modules.base import norms
from rtp_llm.tpu.worker.modules.moe import ep_moe, router
from rtp_llm.tpu.worker.quant import mxfp
from rtp_llm.tpu.worker.runtime import spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind

__all__ = [
    "Glm53PrefillMoe",
    "IPrefillMoe",
    "_dequant_local_expert",
    "_local_mxfp4_gmm",
    "eval_ep_moe",
    "fp8_ep_moe_prefill_ragged_v2",
    "invert_perm_scatter",
    "ragged_m_cap_v2",
    "routed_and_shared_overlap",
    "tp_ep_microbatch_overlap",
    "tp_mlp_overlap",
]


@runtime_checkable
class IPrefillMoe(Protocol):
    def route(
        self,
        h2: Any,
        router_w: Any,
        router_b: Any,
        *,
        tok_valid: Any,
        topk: int,
        route_scale: float,
        opts: Any,
        pin: bool,
        ep_axis: Optional[Any] = None,
        e_loc: int = 0,
    ) -> Tuple[Any, Any]: ...

    def routed(
        self,
        h_local: Any,
        w_ids: Any,
        w_wts: Any,
        w13: Any,
        w13_s: Any,
        w2: Any,
        w2_s: Any,
        *,
        ep_axis: Any,
        ep_size: int,
        opts: Any,
    ) -> Any: ...


def _dequant_local_expert(w: Any, ws: Optional[Any], jnp: Any) -> Any:
    if ws is None:
        return w.astype(jnp.float32)
    if w.dtype == jnp.uint8 and ws.dtype == jnp.uint8:
        if int(w.shape[0]) == int(ws.shape[0]) and int(w.shape[1]) == 16 * int(ws.shape[1]):
            return mxfp.dequant_mxfp4_g32_jax(w, ws, packed_u8=True, transposed_kn=False, out_dtype=jnp.float32).T
        return mxfp.dequant_mxfp4_g32_jax(w, ws, packed_u8=True, transposed_kn=True, out_dtype=jnp.float32)
    if str(w.dtype) == "float4_e2m1fn" or str(ws.dtype) == "float8_e8m0fnu":
        if int(w.shape[0]) == 32 * int(ws.shape[0]) and int(w.shape[1]) == int(ws.shape[1]):
            return mxfp.dequant_mxfp4_g32_jax(w, ws, packed_u8=False, transposed_kn=True, out_dtype=jnp.float32)
        if int(w.shape[0]) == int(ws.shape[0]) and int(w.shape[1]) == 32 * int(ws.shape[1]):
            return mxfp.dequant_mxfp4_g32_jax(w, ws, packed_u8=False, transposed_kn=False, out_dtype=jnp.float32).T
    wf = w.astype(jnp.float32)
    if ws.ndim == 3 and int(ws.shape[1]) == 1 and int(ws.shape[0]) > 0 and int(w.shape[0]) % int(ws.shape[0]) == 0:
        bs = int(w.shape[0]) // int(ws.shape[0])
        return (wf.reshape(int(ws.shape[0]), bs, int(w.shape[1])) * ws[:, 0:1, :].astype(jnp.float32)).reshape(w.shape)
    if ws.ndim == 2 and int(ws.shape[0]) > 1 and int(ws.shape[0]) % int(ws.shape[0]) == 0 and int(ws.shape[1]) == int(w.shape[1]):
        bs = int(w.shape[0]) // int(ws.shape[0])
        return (wf.reshape(int(ws.shape[0]), bs, int(w.shape[1])) * ws[:, None, :].astype(jnp.float32)).reshape(w.shape)
    return wf * ws.astype(jnp.float32)


def _local_mxfp4_gmm(
    h_in: Any,
    topk_w: Any,
    topk_ids: Any,
    w13: Any,
    w13_s: Any,
    w2: Any,
    w2_s: Any,
    *,
    exp_start: Any,
    e_loc: int,
    jnp: Any,
) -> Any:
    from rtp_llm.tpu.worker.kernels.mxfp_moe import mxfp_moe_ffn

    t_loc, topk = int(h_in.shape[0]), int(topk_ids.shape[1])
    flat_ids = topk_ids.astype(jnp.int32).reshape(-1) - exp_start.astype(jnp.int32)
    flat_wts = topk_w.astype(jnp.float32).reshape(-1)
    flat_tok = jnp.repeat(jnp.arange(t_loc, dtype=jnp.int32), topk)
    valid = (flat_ids >= 0) & (flat_ids < e_loc) & (flat_wts != jnp.float32(0.0))
    key = jnp.where(valid, flat_ids, jnp.int32(e_loc))
    order = jnp.argsort(key, stable=True)
    gs = jnp.bincount(key, length=e_loc + 1)[:e_loc].astype(jnp.int32)
    s_tok = flat_tok[order]
    s_wt = jnp.where(key[order] < e_loc, flat_wts[order], jnp.float32(0.0))
    y_s = mxfp_moe_ffn(
        h_in[s_tok].astype(jnp.bfloat16), None, w13, w13_s, w2, w2_s,
        group_sizes=gs, activation="silu", rhs_layout="kn", mode="pallas_gmm", out_dtype=jnp.float32,
    )
    return jnp.zeros((t_loc, int(h_in.shape[1])), jnp.float32).at[s_tok].add(y_s * s_wt[:, None])


def eval_ep_moe(
    h_local: Any,
    topk_w: Any,
    topk_ids: Any,
    w13: Any,
    w13_s: Optional[Any],
    w2: Any,
    w2_s: Optional[Any],
    *,
    ep_axis: Any,
    ep_size: int,
    p_axis: Optional[str] = None,
    p_size: int = 1,
    tp_axis: Optional[str] = None,
    tp_size: int = 1,
    is_decode: bool = False,
    use_tpu: bool = False,
    parity: bool = True,
) -> Any:
    """Evaluate EP/TP-replicated routed MoE layer (generic TPU + CPU-JAX fallback)."""
    del p_size
    jax, lax, jnp = sbind.require_worker_jax()
    e_loc = int(w13.shape[0])
    is_tpu_backend = str(jax.default_backend()) == "tpu"
    is_tp_repl = tp_axis is not None and int(tp_size) > 1 and ep_axis == tp_axis
    is_f8 = w13.dtype == jnp.float8_e4m3fn and w13_s is not None
    is_f4 = w13_s is not None and str(w13.dtype) in ("float4_e2m1fn", "uint32")

    def _local_fori(h_full: Any, wts_f: Any, ids_f: Any, ep_rank: Any) -> Any:
        exp_start, hf = ep_rank.astype(jnp.int32) * jnp.int32(e_loc), h_full.astype(jnp.float32)

        def _body(e: Any, acc: Any) -> Any:
            mask = ids_f == (exp_start + e)

            def _hit(_: None) -> Any:
                gu = hf @ _dequant_local_expert(w13[e], None if w13_s is None else w13_s[e], jnp)
                half = int(gu.shape[-1]) // 2
                y = norms.pin_bf16((norms.silu(gu[:, :half], pin=parity) * gu[:, half:]) @ _dequant_local_expert(w2[e], None if w2_s is None else w2_s[e], jnp), parity)
                return acc + y * jnp.sum(jnp.where(mask, wts_f.astype(jnp.float32), jnp.float32(0.0)), axis=-1, keepdims=True)

            return lax.cond(jnp.any(mask), _hit, lambda _: acc, operand=None)

        return lax.fori_loop(0, e_loc, _body, jnp.zeros(hf.shape, jnp.float32))

    if int(ep_size) <= 1 or ep_axis is None:
        if use_tpu and is_tpu_backend and is_f8:
            from rtp_llm.tpu.worker.kernels.gmm import fused_moe_gmm_local

            return fused_moe_gmm_local(h_local.astype(jnp.bfloat16), w13, w2, w13_s, w2_s, topk_w, topk_ids, topk=int(topk_ids.shape[1]), activation="silu", num_experts=e_loc, use_tokamax=True, multi_core=True).astype(h_local.dtype)
        if use_tpu and is_f4:
            return _local_mxfp4_gmm(h_local, topk_w, topk_ids, w13, w13_s, w2, w2_s, exp_start=jnp.int32(0), e_loc=e_loc, jnp=jnp).astype(h_local.dtype)
        return _local_fori(h_local, topk_w, topk_ids, jnp.int32(0)).astype(h_local.dtype)
    if is_tp_repl:
        if use_tpu:
            if is_f8:
                s13_i = w13_s[:, :, 0, :] if (w13_s.ndim == 4 and not is_tpu_backend) else w13_s
                s2_i = w2_s[:, :, 0, :] if (w2_s is not None and w2_s.ndim == 4 and not is_tpu_backend) else w2_s
                return ep_moe.ep_moe_allgather_gmm(h_local, topk_w, topk_ids, w13, w2, s13_i, s2_i, ep_axis=ep_axis, ep_size=int(ep_size), tp_axis=tp_axis, tp_size=int(tp_size), n_routed=e_loc * int(ep_size))
            if is_f4:
                return lax.psum(_local_mxfp4_gmm(h_local, topk_w, topk_ids, w13, w13_s, w2, w2_s, exp_start=lax.axis_index(ep_axis) * jnp.int32(e_loc), e_loc=e_loc, jnp=jnp), ep_axis).astype(h_local.dtype)
            if w13_s is None:
                return ep_moe.ep_moe_allgather_gmm(h_local, topk_w, topk_ids, w13, w2, None, None, ep_axis=ep_axis, ep_size=int(ep_size), tp_axis=tp_axis, tp_size=int(tp_size), n_routed=e_loc * int(ep_size))
        return lax.psum(_local_fori(h_local, topk_w, topk_ids, lax.axis_index(ep_axis)), ep_axis).astype(h_local.dtype)
    if use_tpu and type(ep_axis) is str:
        if is_decode and (is_f8 or is_f4):
            t_all = int(h_local.shape[0]) * int(ep_size)
            if is_f4 and t_all > 512:
                return ep_moe.w4a8_ep_moe_prefill_dispatch(h_local, topk_w, topk_ids, w13, w13_s, w2, w2_s, ep_axis=ep_axis, ep_size=int(ep_size))
            return ep_moe.ep_moe_w4a8_decode_sc(h_local, topk_w, topk_ids, w13, w13_s, w2, w2_s, ep_axis=ep_axis, ep_size=int(ep_size))
        if (not is_decode) and is_f8:
            return ep_moe.fp8_ep_moe_prefill_ragged(jnp, lax, h_local, topk_w, topk_ids, w13, w2, w13_s, w2_s, ep_axis=ep_axis, ep_size=int(ep_size))
        if (not is_decode) and is_f4:
            return ep_moe.w4a8_ep_moe_prefill_dispatch(h_local, topk_w, topk_ids, w13, w13_s, w2, w2_s, ep_axis=ep_axis, ep_size=int(ep_size))
        if w13_s is None:
            return ep_moe.ep_moe_allgather_gmm(h_local, topk_w, topk_ids, w13, w2, None, None, ep_axis=ep_axis, ep_size=int(ep_size), tp_axis=tp_axis, tp_size=int(tp_size), n_routed=e_loc * int(ep_size))
        return spmd_mesh.ep_moe_allgather_psum_scatter(h_local, topk_w, topk_ids, _local_fori, ep_axis).astype(h_local.dtype)
    if type(ep_axis) is tuple and p_axis is not None and tp_axis is not None:
        ep_r = lax.axis_index(p_axis) * jnp.int32(tp_size) + lax.axis_index(tp_axis)
        h_ag, w_ag, id_ag = lax.all_gather(h_local, p_axis, axis=0, tiled=True), lax.all_gather(topk_w, p_axis, axis=0, tiled=True), lax.all_gather(topk_ids, p_axis, axis=0, tiled=True)
        if use_tpu and is_tpu_backend and is_f8:
            from rtp_llm.tpu.worker.kernels.gmm import fused_moe_gmm_local

            loc = fused_moe_gmm_local(h_ag.astype(jnp.bfloat16), w13, w2, w13_s, w2_s, w_ag, id_ag, topk=int(topk_ids.shape[1]), activation="silu", experts_start=ep_r * jnp.int32(e_loc), num_experts=e_loc, use_tokamax=True, multi_core=True)
        elif use_tpu and is_f4:
            loc = _local_mxfp4_gmm(h_ag, w_ag, id_ag, w13, w13_s, w2, w2_s, exp_start=ep_r * jnp.int32(e_loc), e_loc=e_loc, jnp=jnp)
        else:
            loc = _local_fori(h_ag, w_ag, id_ag, ep_r)
        return lax.psum_scatter(lax.psum(loc.astype(jnp.float32), tp_axis), p_axis, scatter_dimension=0, tiled=True).astype(h_local.dtype)
    return spmd_mesh.ep_moe_allgather_psum_scatter(h_local, topk_w, topk_ids, _local_fori, ep_axis).astype(h_local.dtype)


def ragged_m_cap_v2(buf_cap: int, n_ranks: int, headroom_div: int = 4, m_cap: Optional[int] = None) -> int:
    """Compute compacted row capacity with configurable ``headroom_div`` (aligned to 128)."""
    if m_cap is not None:
        return min(buf_cap, max(1, int(m_cap)))
    div = max(1, int(headroom_div))
    n_pair = (int(buf_cap) + max(1, int(n_ranks)) - 1) // max(1, int(n_ranks))
    headroom = max(128, n_pair // div)
    return min(int(buf_cap), max(128, ((n_pair + headroom + 127) // 128) * 128))


def invert_perm_scatter(y_sorted: Any, r_order: Any) -> Any:
    """Invert a permutation via O(N) scatter instead of a second ``jnp.argsort``."""
    _, _, jnp = sbind.require_worker_jax()
    return jnp.zeros_like(y_sorted).at[r_order].set(y_sorted)


def fp8_ep_moe_prefill_ragged_v2(
    jnp: Any,
    lax: Any,
    h_loc: Any,
    topk_w: Any,
    topk_ids: Any,
    w13: Any,
    w2: Any,
    s13: Any,
    s2: Any,
    *,
    ep_axis: str,
    ep_size: int,
    activation: str = "silu",
    headroom_div: int = 4,
    inverse_scatter: bool = True,
    m_cap: Optional[int] = None,
) -> Any:
    """Ragged-a2a FP8 EP MoE prefill with configurable headroom and O(N) inverse scatter."""
    import jax

    if int(h_loc.shape[0]) == 0:
        return jnp.zeros((0, int(h_loc.shape[1])), dtype=jnp.float32)
    from rtp_llm.tpu.worker.kernels.gmm.tokamax_adapter import tokamax_gmm_call
    from rtp_llm.tpu.worker.kernels.mxfp_moe.kernels import apply_moe_activation
    from rtp_llm.tpu.worker.modules.base.linear import quantize_act_fp8

    if str(jax.default_backend()) != "tpu" or not ep_moe._has_ragged_a2a(jax) or int(ep_size) <= 1 or not ep_axis:
        return ep_moe.w4a8_ep_moe_prefill_dispatch(
            h_loc, topk_w, topk_ids, w13, s13, w2, s2, ep_axis=(ep_axis or ""), ep_size=int(ep_size), activation=activation
        )

    f32, bf16, i32, f8 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.float8_e4m3fn
    e_loc, t_loc, h_dim, topk = int(w13.shape[0]), int(h_loc.shape[0]), int(h_loc.shape[1]), int(topk_ids.shape[1])
    inter = int(w2.shape[1])
    s13_4, s2_4 = ep_moe._scale_4d(s13, jnp), ep_moe._scale_4d(s2, jnp)
    n_pair = t_loc * topk
    _, s_eid, s_tok, s_wt, n_ranks, send_sz, in_off, out_off, recv_sz, recv_off, back_off = ep_moe.ragged_a2a_schedule(
        jnp, lax, topk_ids, topk_w, e_loc=e_loc, ep_axis=ep_axis
    )
    x_q, x_sc_f32 = quantize_act_fp8(h_loc, jnp=jnp)
    x_sc, buf_cap = x_sc_f32.astype(bf16), n_ranks * n_pair
    if (h_dim % 4) == 0:
        w_q32 = h_dim // 4
        w_pad = ((w_q32 + 2 + 31) // 32) * 32
        pk_in = jnp.zeros((n_pair, w_pad), jnp.uint32)
        pk_in = pk_in.at[:, :w_q32].set(lax.bitcast_convert_type(x_q[s_tok].reshape(n_pair, w_q32, 4), jnp.uint32))
        pk_in = pk_in.at[:, w_q32].set(lax.bitcast_convert_type(x_sc[s_tok, 0], jnp.uint16).astype(jnp.uint32))
        pk_in = pk_in.at[:, w_q32 + 1].set(lax.bitcast_convert_type(s_eid, jnp.uint32))
        recv_pk = lax.ragged_all_to_all(pk_in, jnp.zeros((buf_cap, w_pad), jnp.uint32), in_off, send_sz, out_off, recv_sz, axis_name=ep_axis)
        recv_xq = lax.bitcast_convert_type(lax.bitcast_convert_type(recv_pk[:, :w_q32], jnp.uint8).reshape(buf_cap, h_dim), f8)
        recv_xs = lax.bitcast_convert_type(recv_pk[:, w_q32 : w_q32 + 1].astype(jnp.uint16), bf16)
        recv_eid = lax.bitcast_convert_type(recv_pk[:, w_q32 + 1], i32)
    else:
        recv_xq = lax.ragged_all_to_all(x_q[s_tok], jnp.zeros((buf_cap, h_dim), f8), in_off, send_sz, out_off, recv_sz, axis_name=ep_axis)
        recv_xs = lax.ragged_all_to_all(x_sc[s_tok], jnp.ones((buf_cap, 1), bf16), in_off, send_sz, out_off, recv_sz, axis_name=ep_axis)
        recv_eid = lax.ragged_all_to_all(s_eid, jnp.zeros((buf_cap,), i32), in_off, send_sz, out_off, recv_sz, axis_name=ep_axis)
    total_recv = jnp.sum(recv_sz, dtype=i32)
    cap_eff = ragged_m_cap_v2(buf_cap, n_ranks, headroom_div=headroom_div, m_cap=m_cap)
    mid_cap = min(buf_cap, ((cap_eff * 2 + 127) // 128) * 128) if m_cap is None else buf_cap

    def _run_cap(cap: int) -> Any:
        valid = jnp.arange(cap, dtype=i32) < total_recv
        sort_key = jnp.where(valid, recv_eid[:cap], i32(e_loc))
        r_order = jnp.argsort(sort_key, stable=True)
        group_sizes = jnp.bincount(sort_key, length=e_loc + 1)[:e_loc].astype(i32)
        xq_sorted = recv_xq[:cap][r_order]
        xs_sorted = recv_xs[:cap][r_order].astype(f32)
        raw1 = tokamax_gmm_call(
            lhs=xq_sorted, rhs=w13, rhs_scale=s13_4, rhs_bias=None, group_sizes=group_sizes,
            fuse_act=None, out_dtype=bf16, maybe_quantize_lhs=False, lhs_quant_dtype=None,
            rhs_quant_dtype=f8, use_tokamax=True, multi_core=True,
        )
        out1 = apply_moe_activation(raw1.astype(f32) * xs_sorted, activation=activation).astype(bf16)
        gmm_kw = dict(rhs_bias=None, group_sizes=group_sizes, out_dtype=bf16, maybe_quantize_lhs=True, lhs_quant_dtype=f8, rhs_quant_dtype=f8, use_tokamax=True, multi_core=True)
        y_sorted = tokamax_gmm_call(lhs=(out1 if int(out1.shape[1]) == inter else out1[:, :inter]), rhs=w2, rhs_scale=s2_4, fuse_act=None, **gmm_kw)
        y_s = jnp.where(valid[:, None], y_sorted, bf16(0.0))
        y_u = invert_perm_scatter(y_s, r_order) if inverse_scatter else y_s[jnp.argsort(r_order)]
        return jnp.concatenate([y_u, jnp.zeros((buf_cap - cap, h_dim), dtype=bf16)], axis=0) if cap < buf_cap else y_u

    if cap_eff < mid_cap < buf_cap:
        b_idx = jnp.where(total_recv <= cap_eff, i32(0), jnp.where(total_recv <= mid_cap, i32(1), i32(2)))
        y_recv = lax.switch(b_idx, (lambda _: _run_cap(cap_eff), lambda _: _run_cap(mid_cap), lambda _: _run_cap(buf_cap)), None)
    else:
        y_recv = lax.cond(total_recv <= cap_eff, lambda _: _run_cap(cap_eff), lambda _: _run_cap(buf_cap), None) if cap_eff < buf_cap else _run_cap(buf_cap)
    y_back = lax.ragged_all_to_all(y_recv, jnp.zeros((n_pair, h_dim), bf16), recv_off, recv_sz, back_off, send_sz, axis_name=ep_axis)
    return jnp.zeros((t_loc, h_dim), dtype=f32).at[s_tok].add(y_back.astype(f32) * s_wt[:, None])


def _make_local_expert_fn(
    w13: Any,
    w13_s: Optional[Any],
    w2: Any,
    w2_s: Optional[Any],
    *,
    use_tpu: bool,
    parity: bool,
) -> Callable[[Any, Any, Any, Any], Any]:
    """Build local-expert evaluation function matching ``eval_ep_moe`` semantics."""
    jax, lax, jnp = sbind.require_worker_jax()
    e_loc = int(w13.shape[0])
    is_tpu_backend = str(jax.default_backend()) == "tpu"
    is_f8 = w13.dtype == jnp.float8_e4m3fn and w13_s is not None
    is_f4 = w13_s is not None and str(w13.dtype) in ("float4_e2m1fn", "uint32")

    def _local_fori(h_full: Any, wts_f: Any, ids_f: Any, ep_rank: Any) -> Any:
        if use_tpu and is_tpu_backend and is_f8:
            from rtp_llm.tpu.worker.kernels.gmm import fused_moe_gmm_local

            return fused_moe_gmm_local(
                h_full.astype(jnp.bfloat16),
                w13,
                w2,
                w13_s,
                w2_s,
                wts_f,
                ids_f,
                topk=int(ids_f.shape[1]),
                activation="silu",
                experts_start=ep_rank.astype(jnp.int32) * jnp.int32(e_loc),
                num_experts=e_loc,
                use_tokamax=True,
                multi_core=True,
            ).astype(jnp.float32)
        if use_tpu and is_f4:
            return _local_mxfp4_gmm(
                h_full,
                wts_f,
                ids_f,
                w13,
                w13_s,
                w2,
                w2_s,
                exp_start=ep_rank.astype(jnp.int32) * jnp.int32(e_loc),
                e_loc=e_loc,
                jnp=jnp,
            ).astype(jnp.float32)
        exp_start, hf = ep_rank.astype(jnp.int32) * jnp.int32(e_loc), h_full.astype(jnp.float32)

        def _body(e: Any, acc: Any) -> Any:
            mask = ids_f == (exp_start + e)

            def _hit(_: None) -> Any:
                gu = hf @ _dequant_local_expert(w13[e], None if w13_s is None else w13_s[e], jnp)
                half = int(gu.shape[-1]) // 2
                y = norms.pin_bf16(
                    (norms.silu(gu[:, :half], pin=parity) * gu[:, half:])
                    @ _dequant_local_expert(w2[e], None if w2_s is None else w2_s[e], jnp),
                    parity,
                )
                return acc + y * jnp.sum(jnp.where(mask, wts_f.astype(jnp.float32), jnp.float32(0.0)), axis=-1, keepdims=True)

            return lax.cond(jnp.any(mask), _hit, lambda _: acc, operand=None)

        return lax.fori_loop(0, e_loc, _body, jnp.zeros(hf.shape, jnp.float32))

    return _local_fori


def tp_mlp_overlap(
    h_in: Any,
    local_mlp_fn: Callable[[Any], Any],
    *,
    tp_axis: Optional[str],
    tp_size: int,
    micro_batches: int = 2,
) -> Any:
    """Overlap TP ``lax.psum`` all-reduce across token micro-batches with local MLP GEMMs."""
    _, lax, jnp = sbind.require_worker_jax()
    t_loc = int(h_in.shape[0])
    m = max(1, int(micro_batches))
    if tp_axis is None or int(tp_size) <= 1 or m <= 1 or t_loc < m or (t_loc % m) != 0:
        out = local_mlp_fn(h_in)
        return lax.psum(out, tp_axis) if (tp_axis is not None and int(tp_size) > 1) else out
    c = t_loc // m
    chunks = [h_in[i * c : (i + 1) * c] for i in range(m)]
    reduced = [lax.psum(local_mlp_fn(chk), tp_axis) for chk in chunks]
    return jnp.concatenate(reduced, axis=0)


def tp_ep_microbatch_overlap(
    h_local: Any,
    w_wts: Any,
    w_ids: Any,
    local_expert_fn: Callable[[Any, Any, Any, Any], Any],
    *,
    ep_axis: Optional[Any],
    ep_size: int,
    tp_axis: Optional[str] = None,
    tp_size: int = 1,
    p_axis: Optional[str] = None,
    p_size: int = 1,
    micro_batches: int = 2,
) -> Any:
    """Pipeline micro-batch EP dispatch (`all_gather`), local expert compute, and combine (`psum_scatter`/`psum`)."""
    del p_size
    _, lax, jnp = sbind.require_worker_jax()
    t_loc = int(h_local.shape[0])
    m = max(1, int(micro_batches))
    is_tp_repl = tp_axis is not None and int(tp_size) > 1 and ep_axis == tp_axis

    def _dispatch(hc: Any, wc: Any, ic: Any) -> Tuple[Any, Any, Any, Any]:
        if is_tp_repl:
            return hc, wc, ic, lax.axis_index(ep_axis)
        if type(ep_axis) is tuple and p_axis is not None and tp_axis is not None:
            ep_r = lax.axis_index(p_axis) * jnp.int32(tp_size) + lax.axis_index(tp_axis)
            return (
                lax.all_gather(hc, p_axis, axis=0, tiled=True),
                lax.all_gather(wc, p_axis, axis=0, tiled=True),
                lax.all_gather(ic, p_axis, axis=0, tiled=True),
                ep_r,
            )
        if ep_axis is not None and int(ep_size) > 1:
            return (
                lax.all_gather(hc, ep_axis, axis=0, tiled=True),
                lax.all_gather(wc, ep_axis, axis=0, tiled=True),
                lax.all_gather(ic, ep_axis, axis=0, tiled=True),
                lax.axis_index(ep_axis),
            )
        return hc, wc, ic, jnp.int32(0)

    def _combine(loc_out: Any) -> Any:
        if is_tp_repl:
            return lax.psum(loc_out, ep_axis)
        if type(ep_axis) is tuple and p_axis is not None and tp_axis is not None:
            return lax.psum_scatter(lax.psum(loc_out.astype(jnp.float32), tp_axis), p_axis, scatter_dimension=0, tiled=True)
        if ep_axis is not None and int(ep_size) > 1:
            return lax.psum_scatter(loc_out.astype(jnp.float32), ep_axis, scatter_dimension=0, tiled=True)
        return loc_out

    if m <= 1 or t_loc < m or (t_loc % m) != 0:
        hd, wd, idd, ep_r = _dispatch(h_local, w_wts, w_ids)
        return _combine(local_expert_fn(hd, wd, idd, ep_r)).astype(h_local.dtype)

    c = t_loc // m
    h_chunks = [h_local[i * c : (i + 1) * c] for i in range(m)]
    w_chunks = [w_wts[i * c : (i + 1) * c] for i in range(m)]
    i_chunks = [w_ids[i * c : (i + 1) * c] for i in range(m)]

    disp_cur = _dispatch(h_chunks[0], w_chunks[0], i_chunks[0])
    comp_prev: Optional[Any] = None
    out_chunks = []
    for idx in range(m):
        comp_cur = local_expert_fn(disp_cur[0], disp_cur[1], disp_cur[2], disp_cur[3])
        if idx + 1 < m:
            disp_next = _dispatch(h_chunks[idx + 1], w_chunks[idx + 1], i_chunks[idx + 1])
        else:
            disp_next = None
        if comp_prev is not None:
            out_chunks.append(_combine(comp_prev).astype(h_local.dtype))
        comp_prev = comp_cur
        if disp_next is not None:
            disp_cur = disp_next
    if comp_prev is not None:
        out_chunks.append(_combine(comp_prev).astype(h_local.dtype))
    return jnp.concatenate(out_chunks, axis=0)


def routed_and_shared_overlap(
    h_local: Any,
    w_wts: Any,
    w_ids: Any,
    w13: Any,
    w13_s: Optional[Any],
    w2: Any,
    w2_s: Optional[Any],
    shared_fn: Callable[[Any], Any],
    *,
    ep_axis: Any,
    ep_size: int,
    opts: Any,
    local_expert_fn: Optional[Callable[[Any, Any, Any, Any], Any]] = None,
    tp_axis: Optional[str] = None,
    tp_size: int = 1,
    p_axis: Optional[str] = None,
    p_size: int = 1,
    use_tpu: bool = False,
    parity: bool = True,
) -> Any:
    """Overlap shared-expert MLP compute with routed EP MoE dispatch/combine."""
    _, lax, jnp = sbind.require_worker_jax()
    t_loc = int(h_local.shape[0])
    use_tp_ov = bool(opts.tp_overlap) and (t_loc >= 2) and (t_loc % 2 == 0)
    eff_loc_fn = (
        local_expert_fn
        if local_expert_fn is not None
        else (
            _make_local_expert_fn(w13, w13_s, w2, w2_s, use_tpu=use_tpu, parity=parity)
            if (use_tp_ov or bool(opts.shared_expert_overlap))
            else None
        )
    )
    if bool(opts.shared_expert_overlap) and eff_loc_fn is not None and not use_tp_ov:
        is_tp_repl = tp_axis is not None and int(tp_size) > 1 and ep_axis == tp_axis
        if ep_axis is not None and int(ep_size) > 1 and not is_tp_repl and type(ep_axis) is str:
            h_ag = lax.all_gather(h_local, ep_axis, axis=0, tiled=True)
            w_ag = lax.all_gather(w_wts, ep_axis, axis=0, tiled=True)
            id_ag = lax.all_gather(w_ids, ep_axis, axis=0, tiled=True)
            sh_local = shared_fn(h_local)
            loc_moe = eff_loc_fn(h_ag, w_ag, id_ag, lax.axis_index(ep_axis))
            routed_out = lax.psum_scatter(loc_moe.astype(jnp.float32), ep_axis, scatter_dimension=0, tiled=True)
            sh_out = lax.psum(sh_local, tp_axis) if (tp_axis is not None and int(tp_size) > 1) else sh_local
            return sh_out.astype(jnp.float32) + routed_out.astype(jnp.float32)

    if use_tp_ov and eff_loc_fn is not None:
        sh_out = tp_mlp_overlap(h_local, shared_fn, tp_axis=tp_axis, tp_size=tp_size, micro_batches=2)
        routed_out = tp_ep_microbatch_overlap(
            h_local,
            w_wts,
            w_ids,
            eff_loc_fn,
            ep_axis=ep_axis,
            ep_size=ep_size,
            tp_axis=tp_axis,
            tp_size=tp_size,
            p_axis=p_axis,
            p_size=p_size,
            micro_batches=2,
        )
        return sh_out.astype(jnp.float32) + routed_out.astype(jnp.float32)

    sh_out = shared_fn(h_local)
    if tp_axis is not None and int(tp_size) > 1:
        sh_out = lax.psum(sh_out, tp_axis)
    moe = Glm53PrefillMoe()
    routed_out = moe.routed(
        h_local,
        w_ids,
        w_wts,
        w13,
        w13_s,
        w2,
        w2_s,
        ep_axis=ep_axis,
        ep_size=ep_size,
        opts=opts,
        tp_axis=tp_axis,
        tp_size=tp_size,
        p_axis=p_axis,
        p_size=p_size,
        use_tpu=use_tpu,
        parity=parity,
        local_expert_fn=local_expert_fn,
    )
    return sh_out.astype(jnp.float32) + routed_out.astype(jnp.float32)


class Glm53PrefillMoe:
    """Default-off prefill MoE wrapper supporting router selection, pad masks, ragged v2, and overlap."""

    def route(
        self,
        h2: Any,
        router_w: Any,
        router_b: Any,
        *,
        tok_valid: Any,
        topk: int,
        route_scale: float,
        opts: "Glm53PrefillOpts",
        pin: bool,
        ep_axis: Optional[Any] = None,
        e_loc: int = 0,
    ) -> Tuple[Any, Any]:
        _, lax, jnp = sbind.require_worker_jax()
        tk_ids, tk_w = router.route_noaux_bias_topk(
            h2.astype(jnp.float32),
            router_w,
            router_b,
            topk=int(topk),
            route_scale=float(route_scale),
            score_func="sigmoid",
            norm_topk_prob=True,
            topk_impl=opts.router_topk_impl,
            pin=pin,
            valid_mask=None,
            return_ids_first=True,
        )
        if not opts.moe_pad_mask or tok_valid is None:
            return tk_ids, tk_w
        if ep_axis is not None and int(e_loc) > 0:
            if type(ep_axis) is tuple:
                own_exp = jnp.int32(0)
            else:
                own_exp = lax.axis_index(ep_axis).astype(jnp.int32) * jnp.int32(int(e_loc))
        else:
            own_exp = jnp.int32(0)
        vm = jnp.asarray(tok_valid, dtype=jnp.bool_).reshape(int(h2.shape[0]), 1)
        masked_ids = jnp.where(vm, tk_ids, own_exp).astype(jnp.int32)
        masked_w = jnp.where(vm, tk_w, jnp.float32(0.0)).astype(jnp.float32)
        return masked_ids, masked_w

    def routed(
        self,
        h_local: Any,
        w_ids: Any,
        w_wts: Any,
        w13: Any,
        w13_s: Any,
        w2: Any,
        w2_s: Any,
        *,
        ep_axis: Any,
        ep_size: int,
        opts: Any,
        tp_axis: Optional[str] = None,
        tp_size: int = 1,
        p_axis: Optional[str] = None,
        p_size: int = 1,
        use_tpu: bool = False,
        parity: bool = True,
        local_expert_fn: Optional[Callable[[Any, Any, Any, Any], Any]] = None,
    ) -> Any:
        jax, lax, jnp = sbind.require_worker_jax()
        is_f8 = w13.dtype == jnp.float8_e4m3fn and w13_s is not None
        use_ragged_v2 = (
            use_tpu
            and type(ep_axis) is str
            and int(ep_size) > 1
            and is_f8
            and (opts.ep_ragged_inverse_scatter or opts.ep_ragged_headroom_div != 4)
            and str(jax.default_backend()) == "tpu"
            and ep_moe._has_ragged_a2a(jax)
        )
        if use_ragged_v2:
            return fp8_ep_moe_prefill_ragged_v2(
                jnp,
                lax,
                h_local,
                w_wts,
                w_ids,
                w13,
                w2,
                w13_s,
                w2_s,
                ep_axis=ep_axis,
                ep_size=int(ep_size),
                headroom_div=opts.ep_ragged_headroom_div,
                inverse_scatter=opts.ep_ragged_inverse_scatter,
            ).astype(jnp.float32)

        t_loc = int(h_local.shape[0])
        if opts.tp_overlap and t_loc >= 2 and (t_loc % 2) == 0 and (int(ep_size) > 1 or int(tp_size) > 1):
            eff_loc_fn = (
                local_expert_fn
                if local_expert_fn is not None
                else _make_local_expert_fn(w13, w13_s, w2, w2_s, use_tpu=use_tpu, parity=parity)
            )
            return tp_ep_microbatch_overlap(
                h_local,
                w_wts,
                w_ids,
                eff_loc_fn,
                ep_axis=ep_axis,
                ep_size=ep_size,
                tp_axis=tp_axis,
                tp_size=tp_size,
                p_axis=p_axis,
                p_size=p_size,
                micro_batches=2,
            ).astype(jnp.float32)

        return eval_ep_moe(
            h_local,
            w_wts,
            w_ids,
            w13,
            w13_s,
            w2,
            w2_s,
            ep_axis=ep_axis,
            ep_size=ep_size,
            p_axis=p_axis,
            p_size=p_size,
            tp_axis=tp_axis,
            tp_size=tp_size,
            is_decode=False,
            use_tpu=use_tpu,
            parity=parity,
        ).astype(jnp.float32)
