# -*- coding: utf-8 -*-
"""FP8 row-scaled AllGather, micro-chunked TP AG/RS compute-comm overlap, and CP KV gather."""
from __future__ import annotations

from typing import Any, NamedTuple, Optional, Tuple

from rtp_llm.tpu.worker.modules.base import linear as lin_mod, norms

_FP8_E4M3_MAX = 448.0


class QuantRows(NamedTuple):
    """Per-row dynamic FP8 activations paired with float32 row scales."""

    q: Any
    scale: Any


def quantize_rows_fp8(jnp: Any, x: Any) -> QuantRows:
    """Quantize 2-D activations ``[T, H]`` into ``QuantRows(float8_e4m3fn, float32)``."""
    q, scale = lin_mod.quantize_act_fp8(x, jnp=jnp)
    return QuantRows(q=q, scale=scale)


def all_gather_quant_rows(lax: Any, qr: QuantRows, axis: str) -> QuantRows:
    """AllGather quantized FP8 rows along ``axis`` via uint8 transport."""
    import jax.numpy as jnp

    q_dt = qr.q.dtype
    q_u8 = lax.bitcast_convert_type(qr.q, jnp.uint8)
    q_all_u8 = lax.all_gather(q_u8, axis, axis=0, tiled=True)
    q_all = lax.bitcast_convert_type(q_all_u8, q_dt)
    s_all = lax.all_gather(qr.scale, axis, axis=0, tiled=True)
    return QuantRows(q=q_all, scale=s_all)


def fp8_dense_dot_prequant(
    jax: Any, jnp: Any, lax: Any, qr: QuantRows, w_q_or_bf16: Any,
    w_scale: Any = None, w_qt: Any = None, *, out_dtype: Optional[Any] = None,
) -> Any:
    """Matrix multiply pre-quantized ``QuantRows`` against FP8 ``(w_q, w_scale, w_qt)`` or BF16 weights."""
    target_dt = out_dtype if out_dtype is not None else jnp.float32
    row_s = qr.scale.astype(jnp.float32).reshape(int(qr.q.shape[0]), 1)
    if w_scale is not None:
        if str(jax.default_backend()) == "tpu":
            rhs = w_qt if w_qt is not None else jnp.transpose(w_q_or_bf16, (1, 0))
            acc = lax.dot_general(qr.q, rhs, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        else:
            acc = lax.dot_general(
                qr.q.astype(jnp.float32),
                w_q_or_bf16.astype(jnp.float32),
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        y = acc * (row_s * jnp.asarray(w_scale, jnp.float32).reshape(1, -1))
        return jnp.asarray(y, target_dt)
    x_deq = (qr.q.astype(jnp.float32) * row_s).astype(w_q_or_bf16.dtype)
    return lin_mod.bf16_dot(x_deq, w_q_or_bf16, lax=lax, jnp=jnp, out_dtype=target_dt)


def _dense_dot_any(
    jax: Any, jnp: Any, lax: Any, x: Any, w: Any, fp8_w: Any, *, out_dtype: Optional[Any] = None,
) -> Any:
    if fp8_w is not None and str(jax.default_backend()) == "tpu":
        res = lin_mod.fp8_dense_dot(x, w, fp8_w, lax=lax, jnp=jnp)
        return jnp.asarray(res, out_dtype) if out_dtype is not None else res
    if fp8_w is None:
        return lin_mod.bf16_dot(x, w, lax=lax, jnp=jnp, out_dtype=out_dtype)
    res = lin_mod.fp8_dense_dot(x, w, fp8_w, lax=lax, jnp=jnp)
    return jnp.asarray(res, out_dtype) if out_dtype is not None else res


def tp_overlap_ag_dot(
    jax: Any, jnp: Any, lax: Any, x_loc: Any, w: Any, fp8_w: Any = None, *,
    tp_axis: Optional[str], tp_size: int, ag_payload: str = "bf16",
    overlap_chunks: int = 1, out_dtype: Optional[Any] = None,
) -> Any:
    """TP-SP column-parallel projection with optional FP8-AG payload and micro-chunk AG overlap."""
    use_fp8_ag = str(ag_payload) == "fp8"
    is_tpu = str(jax.default_backend()) == "tpu"
    if fp8_w is not None and len(fp8_w) >= 2 and is_tpu:
        wq, ws, wqt = fp8_w[0], fp8_w[1], (fp8_w[2] if len(fp8_w) > 2 else None)
    else:
        wq, ws, wqt = None, None, None

    def _dot_full(xc: Any) -> Any:
        if use_fp8_ag:
            qr = quantize_rows_fp8(jnp, xc)
            qr_all = all_gather_quant_rows(lax, qr, tp_axis) if (tp_axis and int(tp_size) > 1) else qr
            if wq is not None and ws is not None:
                return fp8_dense_dot_prequant(jax, jnp, lax, qr_all, wq, ws, wqt, out_dtype=out_dtype)
            return fp8_dense_dot_prequant(jax, jnp, lax, qr_all, w, None, None, out_dtype=out_dtype)
        x_all = lax.all_gather(xc, tp_axis, axis=0, tiled=True) if (tp_axis and int(tp_size) > 1) else xc
        return _dense_dot_any(jax, jnp, lax, x_all, w, fp8_w, out_dtype=out_dtype)

    t_loc = int(x_loc.shape[0])
    tp_s = max(1, int(tp_size))
    k = max(1, int(overlap_chunks))
    if k <= 1 or tp_axis is None or tp_s <= 1 or t_loc < k or (t_loc % k) != 0:
        return _dot_full(x_loc)

    tc = t_loc // k
    chunks = []
    for c in range(k):
        yc = _dot_full(x_loc[c * tc : (c + 1) * tc])
        chunks.append(yc.reshape(tp_s, tc, int(yc.shape[-1])))
    return jnp.concatenate(chunks, axis=1).reshape(tp_s * t_loc, int(chunks[0].shape[-1]))


def tp_row_proj_rs(
    jax: Any, jnp: Any, lax: Any, x: Any, w: Any, fp8_w: Any = None,
    tp_axis: Optional[str] = None, tp_size: int = 1, *,
    overlap_chunks: int = 1, out_dtype: Optional[Any] = None,
) -> Any:
    """TP-SP row-parallel projection with optional micro-chunk ReduceScatter overlap."""
    tp_s = max(1, int(tp_size))
    if tp_axis is None or tp_s <= 1:
        return _dense_dot_any(jax, jnp, lax, x, w, fp8_w, out_dtype=out_dtype)

    t_all, h_loc = int(x.shape[0]), int(x.shape[1])
    k = max(1, int(overlap_chunks))
    if k <= 1 or (t_all % (k * tp_s)) != 0:
        y = _dense_dot_any(jax, jnp, lax, x, w, fp8_w, out_dtype=out_dtype)
        return lax.psum_scatter(y, tp_axis, scatter_dimension=0, tiled=True)

    t_loc = t_all // tp_s
    tc = t_loc // k
    x_4d = x.reshape(tp_s, k, tc, h_loc)
    outs = []
    for c in range(k):
        xc = x_4d[:, c, :, :].reshape(tp_s * tc, h_loc)
        yc = _dense_dot_any(jax, jnp, lax, xc, w, fp8_w, out_dtype=out_dtype)
        outs.append(lax.psum_scatter(yc, tp_axis, scatter_dimension=0, tiled=True))
    return jnp.concatenate(outs, axis=0)


def qsa_project_tp_sp_fast(
    jax: Any, jnp: Any, lax: Any, cfg: Any, w: Any, mixed_loc: Any, *,
    tp_axis: str, tp_size: int, fp8_q: Any = None, ag_payload: str = "bf16", tp_overlap_chunks: int = 1,
) -> Tuple[Any, Any, Any, Any, Any, Any, Any]:
    """TP-SP QSA projection supporting ``ag_payload='fp8'`` and micro-chunk AG overlap."""
    is_tpu = str(jax.default_backend()) == "tpu"
    ht, kvh, d = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.head_dim)
    ni, di = int(cfg.indexer_n_heads), int(cfg.indexer_head_dim)
    ht_loc, t_loc = ht // int(tp_size), int(mixed_loc.shape[0])
    t_pad = t_loc * int(tp_size)
    dt = jnp.bfloat16 if w.o_proj.dtype != jnp.float32 else jnp.float32
    m_loc = jnp.asarray(mixed_loc, dt)
    q_f8 = (fp8_q[0], fp8_q[1], fp8_q[4]) if (is_tpu and fp8_q and len(fp8_q) >= 6) else None
    kvi_f8 = (fp8_q[6], fp8_q[7], fp8_q[8]) if (is_tpu and fp8_q and len(fp8_q) >= 9) else None

    ir, qd = (ni + 1) * di, ni * di
    exp_repl = 2 * kvh * d + ir
    kvi_sharded = int(w.qkv_idx_proj.shape[0]) != exp_repl
    k_ov = max(1, int(tp_overlap_chunks))

    if str(ag_payload) == "fp8" and k_ov <= 1:
        qr_loc = quantize_rows_fp8(jnp, m_loc)
        qr_all = all_gather_quant_rows(lax, qr_loc, tp_axis)
        qf = (
            fp8_dense_dot_prequant(jax, jnp, lax, qr_all, q_f8[0], q_f8[1], q_f8[2], out_dtype=dt)
            if q_f8 is not None else fp8_dense_dot_prequant(jax, jnp, lax, qr_all, w.q_proj, None, None, out_dtype=dt)
        )
        if kvi_sharded:
            kvh_loc = kvh // int(tp_size)
            kvi = (
                fp8_dense_dot_prequant(jax, jnp, lax, qr_all, kvi_f8[0], kvi_f8[1], kvi_f8[2], out_dtype=dt)
                if kvi_f8 is not None else fp8_dense_dot_prequant(jax, jnp, lax, qr_all, w.qkv_idx_proj, None, None, out_dtype=dt)
            )
            kf = lax.all_gather(kvi[:, : kvh_loc * d].reshape(t_pad, kvh_loc, d), tp_axis, axis=1, tiled=True).reshape(t_pad, kvh, d)
            vf = lax.all_gather(kvi[:, kvh_loc * d : 2 * kvh_loc * d].reshape(t_pad, kvh_loc, d), tp_axis, axis=1, tiled=True).reshape(t_pad, kvh, d)
            qk = kvi[:, 2 * kvh_loc * d :]
        else:
            kvi_loc = (
                fp8_dense_dot_prequant(jax, jnp, lax, qr_loc, kvi_f8[0], kvi_f8[1], kvi_f8[2], out_dtype=dt)
                if kvi_f8 is not None else fp8_dense_dot_prequant(jax, jnp, lax, qr_loc, w.qkv_idx_proj, None, None, out_dtype=dt)
            )
            kvi = lax.all_gather(kvi_loc, tp_axis, axis=0, tiled=True)
            kf = kvi[:, : kvh * d].reshape(t_pad, kvh, d)
            vf = kvi[:, kvh * d : 2 * kvh * d].reshape(t_pad, kvh, d)
            qk = kvi[:, 2 * kvh * d :]
    else:
        qf = tp_overlap_ag_dot(jax, jnp, lax, m_loc, w.q_proj, q_f8, tp_axis=tp_axis, tp_size=tp_size, ag_payload=ag_payload, overlap_chunks=k_ov, out_dtype=dt)
        if kvi_sharded:
            kvh_loc = kvh // int(tp_size)
            kvi = tp_overlap_ag_dot(jax, jnp, lax, m_loc, w.qkv_idx_proj, kvi_f8, tp_axis=tp_axis, tp_size=tp_size, ag_payload=ag_payload, overlap_chunks=k_ov, out_dtype=dt)
            kf = lax.all_gather(kvi[:, : kvh_loc * d].reshape(t_pad, kvh_loc, d), tp_axis, axis=1, tiled=True).reshape(t_pad, kvh, d)
            vf = lax.all_gather(kvi[:, kvh_loc * d : 2 * kvh_loc * d].reshape(t_pad, kvh_loc, d), tp_axis, axis=1, tiled=True).reshape(t_pad, kvh, d)
            qk = kvi[:, 2 * kvh_loc * d :]
        else:
            kvi_loc = _dense_dot_any(jax, jnp, lax, m_loc, w.qkv_idx_proj, kvi_f8, out_dtype=dt)
            kvi = lax.all_gather(kvi_loc, tp_axis, axis=0, tiled=True)
            kf = kvi[:, : kvh * d].reshape(t_pad, kvh, d)
            vf = kvi[:, kvh * d : 2 * kvh * d].reshape(t_pad, kvh, d)
            qk = kvi[:, 2 * kvh * d :]

    qg = qf.reshape(t_pad, ht_loc, 2 * d)
    q_idx = norms.zero_centered_rms_norm(qk[:, :qd].reshape(t_pad, ni, di), w.indexer.q_layernorm, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    q_att = norms.zero_centered_rms_norm(qg[..., :d], w.q_norm, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    k_nrm = norms.zero_centered_rms_norm(kf, w.k_norm, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    return dt, q_idx, q_att, qg[..., d:].reshape(t_pad, ht_loc * d), k_nrm, vf, qk[:, qd:]


def gdn_tp_sp_in_proj(
    jax: Any, jnp: Any, lax: Any, mixed_loc: Any, dt: Any, w: Any,
    fp8_qz: Any, is_tpu: bool, tp_sz: int, ag_payload: str = "bf16", tp_overlap_chunks: int = 1,
) -> Tuple[Any, Any]:
    """TP-SP GDN input projections ``in_proj_qkvz`` and ``in_proj_ba`` with FP8-AG/overlap support."""
    m_loc = jnp.asarray(mixed_loc, dt)
    iqz, iba = w.in_proj_qkvz, w.in_proj_ba
    qz_w = iqz if iqz is not None else w.in_proj_qkv
    qz_f8 = fp8_qz if is_tpu else None
    k_ov = max(1, int(tp_overlap_chunks))
    if str(ag_payload) == "bf16" and k_ov <= 1:
        m_all = lax.all_gather(m_loc, "tp", axis=0, tiled=True) if int(tp_sz) > 1 else m_loc
        fz = _dense_dot_any(jax, jnp, lax, m_all, qz_w, qz_f8)
        if iqz is None:
            fz = jnp.concatenate([fz, lin_mod.bf16_dot(m_all, w.in_proj_z, lax=lax, jnp=jnp)], axis=-1)
        ba = (
            lin_mod.bf16_dot(m_all, iba, lax=lax, jnp=jnp) if iba is not None
            else jnp.concatenate([lin_mod.bf16_dot(m_all, w.in_proj_b, lax=lax, jnp=jnp), lin_mod.bf16_dot(m_all, w.in_proj_a, lax=lax, jnp=jnp)], axis=-1)
        )
        return fz, ba
    if str(ag_payload) == "fp8" and k_ov <= 1 and int(tp_sz) > 1:
        qr_all = all_gather_quant_rows(lax, quantize_rows_fp8(jnp, m_loc), "tp")
        fz = (
            fp8_dense_dot_prequant(jax, jnp, lax, qr_all, qz_f8[0], qz_f8[1], qz_f8[2] if len(qz_f8) > 2 else None, out_dtype=jnp.float32)
            if qz_f8 is not None else fp8_dense_dot_prequant(jax, jnp, lax, qr_all, qz_w, None, None, out_dtype=jnp.float32)
        )
        if iqz is None:
            fz = jnp.concatenate([fz, fp8_dense_dot_prequant(jax, jnp, lax, qr_all, w.in_proj_z, None, None, out_dtype=jnp.float32)], axis=-1)
        if iba is not None:
            ba = fp8_dense_dot_prequant(jax, jnp, lax, qr_all, iba, None, None, out_dtype=jnp.float32)
        else:
            b = fp8_dense_dot_prequant(jax, jnp, lax, qr_all, w.in_proj_b, None, None, out_dtype=jnp.float32)
            a = fp8_dense_dot_prequant(jax, jnp, lax, qr_all, w.in_proj_a, None, None, out_dtype=jnp.float32)
            ba = jnp.concatenate([b, a], axis=-1)
        return fz, ba

    fz = tp_overlap_ag_dot(jax, jnp, lax, m_loc, qz_w, qz_f8, tp_axis="tp", tp_size=tp_sz, ag_payload=ag_payload, overlap_chunks=k_ov, out_dtype=jnp.float32)
    if iqz is None:
        z = tp_overlap_ag_dot(jax, jnp, lax, m_loc, w.in_proj_z, None, tp_axis="tp", tp_size=tp_sz, ag_payload=ag_payload, overlap_chunks=k_ov, out_dtype=jnp.float32)
        fz = jnp.concatenate([fz, z], axis=-1)
    if iba is not None:
        ba = tp_overlap_ag_dot(jax, jnp, lax, m_loc, iba, None, tp_axis="tp", tp_size=tp_sz, ag_payload=ag_payload, overlap_chunks=k_ov, out_dtype=jnp.float32)
    else:
        b = tp_overlap_ag_dot(jax, jnp, lax, m_loc, w.in_proj_b, None, tp_axis="tp", tp_size=tp_sz, ag_payload=ag_payload, overlap_chunks=k_ov, out_dtype=jnp.float32)
        a = tp_overlap_ag_dot(jax, jnp, lax, m_loc, w.in_proj_a, None, tp_axis="tp", tp_size=tp_sz, ag_payload=ag_payload, overlap_chunks=k_ov, out_dtype=jnp.float32)
        ba = jnp.concatenate([b, a], axis=-1)
    return fz, ba


def cp_ag_qsa_kv(
    jnp: Any, lax: Any, k_loc: Any, v_loc: Any, raw_loc: Any, cp_axis: str, ag_payload: str = "bf16",
) -> Tuple[Any, Any, Any]:
    """AllGather QSA K/V/raw tokens across ``cp_axis`` in BF16 or row-scaled FP8."""
    t_l, kvh, d = int(k_loc.shape[0]), int(k_loc.shape[1]), int(k_loc.shape[2])
    di = int(raw_loc.shape[1])
    if str(ag_payload) != "fp8":
        return (
            lax.all_gather(k_loc, cp_axis, axis=0, tiled=True),
            lax.all_gather(v_loc, cp_axis, axis=0, tiled=True),
            lax.all_gather(raw_loc, cp_axis, axis=0, tiled=True),
        )
    kv_w = kvh * d
    packed = jnp.concatenate([k_loc.reshape(t_l, kv_w), v_loc.reshape(t_l, kv_w), raw_loc], axis=-1)
    qr = all_gather_quant_rows(lax, quantize_rows_fp8(jnp, packed), cp_axis)
    deq = qr.q.astype(jnp.float32) * qr.scale.astype(jnp.float32).reshape(int(qr.q.shape[0]), 1)
    t_all = int(deq.shape[0])
    k_all = jnp.asarray(deq[:, :kv_w].reshape(t_all, kvh, d), k_loc.dtype)
    v_all = jnp.asarray(deq[:, kv_w : 2 * kv_w].reshape(t_all, kvh, d), v_loc.dtype)
    r_all = jnp.asarray(deq[:, 2 * kv_w : 2 * kv_w + di], raw_loc.dtype)
    return k_all, v_all, r_all


__all__ = [
    "QuantRows",
    "all_gather_quant_rows",
    "cp_ag_qsa_kv",
    "fp8_dense_dot_prequant",
    "gdn_tp_sp_in_proj",
    "qsa_project_tp_sp_fast",
    "quantize_rows_fp8",
    "tp_overlap_ag_dot",
    "tp_row_proj_rs",
]
