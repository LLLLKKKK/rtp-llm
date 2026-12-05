# -*- coding: utf-8 -*-
"""GLM-5.3 SPMD per-layer attention, indexer, and EP-MoE core ops (lazy JAX)."""
from __future__ import annotations

import inspect
from typing import Any, Callable, Optional, Tuple

from rtp_llm.tpu.worker.kernels.moe_decode import lowtok_opts as lowtok_opts_mod
from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.modules.base import linear, norms, rope
from rtp_llm.tpu.worker.modules.mla.cp_kv import (
    cp_dsa_attend as _cp_dsa_attend,
    cp_overlap_write_and_attend,
    cp_slice_meta as _cp_slice_meta,
    flat_write_dst as _flat_write_dst,
    write_idx_kv_jax as _write_idx_kv_jax,
    write_mla_kv_jax as _write_mla_kv_jax,
)
from rtp_llm.tpu.worker.modules.moe import ep_moe, router
from rtp_llm.tpu.worker.modules.moe.prefill_ep import _dequant_local_expert, _local_mxfp4_gmm, eval_ep_moe
from rtp_llm.tpu.worker.runtime import spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .config import Glm53Geometry, OOB_PAGE, PAGE_SIZE, TOPK
from .types import Glm53IndexerJaxWeights, Glm53LayerJaxWeights


def _row_meta_from_step(t_len: int, seq_lens: Any, cu_q_lens: Any, jnp: Any) -> Tuple[Any, Any, Any]:
    tok = jnp.arange(t_len, dtype=jnp.int32)
    mem = (tok[:, None] >= cu_q_lens[None, :-1]) & (tok[:, None] < cu_q_lens[None, 1:])
    valid = jnp.any(mem, axis=1)
    seq_id = jnp.where(valid, jnp.argmax(mem, axis=1), jnp.int32(0)).astype(jnp.int32)
    pos = (tok + jnp.sum(jnp.where(mem, (seq_lens.astype(jnp.int32) - cu_q_lens[1:].astype(jnp.int32))[None, :], jnp.int32(0)), axis=1)).astype(jnp.int32)
    return seq_id, pos, valid


def _mla_attn_from_pages(q_abs: Any, q_rp: Any, nope_pg: Any, rope_pg: Any, topk_idx: Any, seq_lens: Any, q_pos: Any, q_seq: Any, q_valid: Any, *, rope_dim: int, sm_scale: float, k_scale: float, cp_axis: Optional[str] = None, cp_size: int = 1, cp_method: str = "allgather") -> Any:
    del cp_axis, cp_size, cp_method
    _, lax, jnp = sbind.require_worker_jax()
    s_b, m_kv, ks = int(nope_pg.shape[0]), int(nope_pg.shape[1]) * int(nope_pg.shape[2]), jnp.float32(k_scale)
    k_lat = lax.bitcast_convert_type(lax.bitcast_convert_type(nope_pg, jnp.uint8).reshape(s_b, m_kv, 128, 4).swapaxes(-1, -2).reshape(s_b, m_kv, 512), jnp.float8_e4m3fn).astype(jnp.float32) * ks
    k_rp = lax.bitcast_convert_type(lax.bitcast_convert_type(rope_pg.reshape(s_b, m_kv, 32), jnp.uint8).reshape(s_b, m_kv, 32, 4).swapaxes(-1, -2).reshape(s_b, m_kv, 128)[:, :, : int(rope_dim)], jnp.float8_e4m3fn).astype(jnp.float32) * ks
    t_loc, n_h, d_lat = int(q_abs.shape[0]), int(q_abs.shape[1]), int(q_abs.shape[2])
    tk_mask = jnp.zeros((t_loc, m_kv + 1), jnp.bool_).at[jnp.arange(t_loc, dtype=jnp.int32)[:, None], jnp.where((topk_idx >= 0) & (topk_idx < m_kv), topk_idx, m_kv)].set(True)[:, :m_kv]
    qa_f, qr_f, kv_pos = q_abs.astype(jnp.float32), q_rp.astype(jnp.float32), jnp.arange(m_kv, dtype=jnp.int32)

    def _sb(b: Any, carry: Tuple[Any, Any]) -> Tuple[Any, Any]:
        ao, al = carry
        logits = (jnp.einsum("thd,md->thm", qa_f, k_lat[b]) + jnp.einsum("thr,mr->thm", qr_f, k_rp[b])) * jnp.float32(sm_scale)
        vis = q_valid[:, None] & (q_seq == b)[:, None] & (kv_pos[None, :] <= q_pos[:, None]) & (kv_pos[None, :] < seq_lens[b]) & tk_mask
        lm = jnp.where(vis[:, None, :], logits, -jnp.inf)
        mv = jnp.max(lm, axis=-1)
        ms = jnp.where(jnp.isinf(mv), jnp.float32(0.0), mv)
        pv = jnp.where(vis[:, None, :], jnp.exp(lm - ms[..., None]), jnp.float32(0.0))
        ls = jnp.sum(pv, axis=-1)
        sel = q_seq == b
        out_b = jnp.einsum("thm,md->thd", pv, k_lat[b]) / jnp.where(ls > 0.0, ls, jnp.float32(1.0))[..., None]
        lse_b = jnp.where(ls > 0.0, ms + jnp.log(jnp.maximum(ls, jnp.float32(1e-38))), -jnp.inf)
        return jnp.where(sel[:, None, None], out_b, ao), jnp.where(sel[:, None], lse_b, al)

    return lax.fori_loop(0, s_b, _sb, (jnp.zeros((t_loc, n_h, d_lat), jnp.float32), jnp.full((t_loc, n_h), -jnp.inf, jnp.float32)))[0]


def _indexer_topk_from_pages(iq_q: Any, iw_f: Any, idx_pg: Any, seq_lens: Any, q_pos: Any, q_seq: Any, q_valid: Any, *, head_dim: int, topk: int) -> Any:
    _, lax, jnp = sbind.require_worker_jax()
    t_loc, s_b, w = int(iq_q.shape[0]), int(idx_pg.shape[0]), int(idx_pg.shape[-1])
    m_kv = int(idx_pg.shape[1]) * int(idx_pg.shape[2]) * int(idx_pg.shape[3])
    flat_p, q_f, iw_f32 = idx_pg.reshape(s_b, m_kv, w), iq_q.astype(jnp.float32), iw_f.astype(jnp.float32)
    scores = lax.fori_loop(0, s_b, lambda b, acc: jnp.where((q_seq == b)[:, None], mla_dsa.fast_indexer_scores(q_f, iw_f32, mla_dsa.decode_indexer_k_packed(flat_p[b], head_dim=head_dim, as_f32=True), use_tpu=False), acc), jnp.zeros((t_loc, m_kv), jnp.float32))
    s_idx, take = jnp.arange(m_kv, dtype=jnp.int32)[None, :], min(m_kv, int(topk))
    vis = q_valid[:, None] & (s_idx <= q_pos[:, None]) & (s_idx < seq_lens[q_seq][:, None])
    top_i = jnp.argsort(-jnp.where(vis, scores, -jnp.inf), axis=-1, stable=True)[:, :take]
    out = jnp.where(jnp.take_along_axis(vis, top_i, axis=-1), top_i.astype(jnp.int32), jnp.int32(-1))
    return out if take == int(topk) else jnp.concatenate([out, jnp.full((t_loc, int(topk) - take), -1, jnp.int32)], axis=-1)


class _PureJaxStageDsa:
    def __init__(self, geom: Glm53Geometry) -> None:
        self.geom = geom

    def kv_append_indexer(self, cache_kv: Any, k_rows: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Any:
        del dist
        s_b = int(seq_lens.shape[0])
        seq_id, pos, valid = _row_meta_from_step(int(k_rows.shape[0]), seq_lens, cu_q_lens, sbind.require_worker_jax()[2])
        return _write_idx_kv_jax(cache_kv, k_rows, pos, seq_id, valid, page_indices.reshape(s_b, int(page_indices.shape[0]) // s_b), page_size=PAGE_SIZE)

    def streamindex_topk(self, q: Any, weights: Any, cache_kv: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Any:
        return mla_dsa.mla_sparse_topk_select(use_tpu=False, q=q, indexer_weights=weights, cache_kv=cache_kv, seq_lens=seq_lens, page_indices=page_indices, cu_q_lens=cu_q_lens, distribution=dist, k=TOPK, page_size=PAGE_SIZE)

    def mla_kv_update(self, k_n: Any, k_r: Any, c_n: Any, c_r: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Tuple[Any, Any]:
        del dist
        s_b = int(seq_lens.shape[0])
        seq_id, pos, valid = _row_meta_from_step(int(k_n.shape[0]), seq_lens, cu_q_lens, sbind.require_worker_jax()[2])
        return _write_mla_kv_jax(c_n, c_r, k_n, k_r, pos, seq_id, valid, page_indices.reshape(s_b, int(page_indices.shape[0]) // s_b), page_size=PAGE_SIZE)

    def mla_attention(self, q_n: Any, q_r: Any, c_n: Any, c_r: Any, topk_i: Any, page_indices: Any, cu_q_lens: Any, dist: Any, *, sm_scale: float, k_scale: float = 1.0, seq_lens: Any = None) -> Any:
        del dist
        s_b = int(seq_lens.shape[0])
        bt = page_indices.reshape(s_b, int(page_indices.shape[0]) // s_b)
        seq_id, pos, valid = _row_meta_from_step(int(q_n.shape[0]), seq_lens, cu_q_lens, sbind.require_worker_jax()[2])
        return _mla_attn_from_pages(q_n, q_r, mla_dsa.mla_cp_gather_kv(pool=c_n, page_indices=bt), mla_dsa.mla_cp_gather_kv(pool=c_r, page_indices=bt), topk_i, seq_lens, pos, seq_id, valid, rope_dim=self.geom.rope, sm_scale=sm_scale, k_scale=k_scale)


def _lin(x: Any, w: Any, ws: Optional[Any], *, use_tpu: bool, parity: bool) -> Any:
    _, _, jnp = sbind.require_worker_jax()
    if use_tpu and ws is not None and (out := linear.quantized_linear_tpu(x, w, ws)) is not None:
        return out
    dt = jnp.bfloat16 if use_tpu else jnp.float32
    if use_tpu:
        if ws is not None:
            return linear.fp8_decode_linear_w8a16(x, w, ws, w_is_nk=True, out_dtype=jnp.bfloat16)
        return linear.bf16_dot(x.astype(dt), w.astype(dt), transpose_rhs=True, out_dtype=jnp.bfloat16)
    return norms.pin_bf16(jnp.matmul(x.astype(dt), w.astype(dt).T), parity)







def _indexer_proj(h_norm: Any, q_c: Any, iw: Glm53IndexerJaxWeights, cos: Any, sin: Any, geom: Glm53Geometry, *, use_tpu: bool, parity: bool) -> Tuple[Any, Any, Any]:
    _, _, jnp = sbind.require_worker_jax()
    t_loc, pin_c = int(h_norm.shape[0]), (parity and not use_tpu)
    iq = _lin(q_c, iw.idx_wq_b, iw.idx_wq_b_s, use_tpu=use_tpu, parity=parity).reshape(t_loc, geom.indexer_heads, geom.indexer_head_dim)
    iq = jnp.concatenate([rope.apply_rope(iq[:, :, : geom.rope], cos, sin, interleaved=True, pin=pin_c), iq[:, :, geom.rope :]], axis=-1)
    ik_raw = norms.layer_norm(_lin(h_norm, iw.idx_wk, iw.idx_wk_s, use_tpu=use_tpu, parity=parity), iw.idx_kn_w, iw.idx_kn_b, eps=1e-6, pin=parity)
    ik = jnp.concatenate([rope.apply_rope(ik_raw[:, None, : geom.rope], cos, sin, interleaved=True, pin=pin_c)[:, 0, :], ik_raw[:, geom.rope :]], axis=-1)
    iq_q, iq_sc = mla_dsa.quantize_indexer_q(iq)
    iw_f = mla_dsa.fold_indexer_weights(_lin(h_norm.astype(jnp.float32), iw.idx_wp, None, use_tpu=False, parity=parity), iq_sc, geom.indexer_head_dim ** -0.5, geom.indexer_heads, parity=parity)
    return iq_q, iw_f, mla_dsa.pack_indexer_k_rows(ik, geom.indexer_head_dim)


def run_layer_core(x: Any, lw: Glm53LayerJaxWeights, iw: Optional[Glm53IndexerJaxWeights], mla_n: Any, mla_r: Any, idx_p: Optional[Any], topk_buf: Any, *, has_idx: bool, is_moe: bool, eval_ep_moe_fn: Callable[..., Any], geom: Glm53Geometry, dsa: Any, tok_pos: Any, tok_seq: Any, tok_valid: Any, seq_lens: Any, q_lens: Any, cu_q_lens: Any, page_indices: Any, dist: Any, s_b: int, p_b: int, k_scale: float, parity: bool, use_tpu: bool, is_decode: bool, tp_axis: Optional[str], tp_size: int, ep_axis: Any, ep_size: int, p_axis: Optional[str], p_size: int, kv_axis: Optional[str], ppr: int, cp_method: str, fake_uniform: bool = False, moe_layer_idx: Any = 0, moe_num_layers: int = 1, cp_zigzag: bool = True, prefill_opts: Optional[Any] = None, decode_tuning: Optional[Any] = None) -> Tuple[Any, Any, Any, Optional[Any], Any]:
    del moe_layer_idx, moe_num_layers, cp_method
    jax, lax, jnp = sbind.require_worker_jax()
    t_loc, n_h_loc, pin_c = int(x.shape[0]), geom.n_heads // max(1, int(tp_size)), (parity and not use_tpu)
    h_norm = norms.rms_norm(x, lw.in_norm, geom.rms_norm_eps, pin=parity, out_dtype=(jnp.bfloat16 if use_tpu else jnp.float32))
    cos, sin = rope.rope_cos_sin(tok_pos, geom.rope, theta=geom.rope_theta, out_dtype=jnp.float32)
    q_c = norms.rms_norm(_lin(h_norm, lw.q_a, lw.q_a_s, use_tpu=use_tpu, parity=parity), lw.q_a_norm, geom.rms_norm_eps, pin=parity)
    q_all = _lin(q_c, lw.q_b, lw.q_b_s, use_tpu=use_tpu, parity=parity).reshape(t_loc, n_h_loc, geom.nope + geom.rope)
    q_rp = rope.apply_rope(q_all[:, :, geom.nope :], cos, sin, interleaved=True, pin=pin_c)
    q_abs = linear.head_proj(q_all[:, :, : geom.nope], ((lw.w_uk, lw.w_uk_s) if lw.w_uk_s is not None else lw.w_uk), parity=parity, use_tpu=use_tpu)
    kv_all = _lin(h_norm, lw.kv_a, lw.kv_a_s, use_tpu=use_tpu, parity=parity)
    k_n_f8, k_r_f8 = mla_dsa.quantize_mla_kv(norms.rms_norm(kv_all[:, : geom.kv_lora], lw.kv_a_norm, geom.rms_norm_eps, pin=parity), rope.apply_rope(kv_all[:, geom.kv_lora :][:, None, :], cos, sin, interleaved=True, pin=pin_c)[:, 0, :], k_scale)
    bt_full, new_idx_p = page_indices.reshape(s_b, p_b), idx_p
    is_cp = (not is_decode) and (p_axis == spmd_mesh.AXIS_CP) and (p_size > 1)
    is_dp = is_decode and (p_axis == spmd_mesh.AXIS_DP) and (p_size > 1)
    idx_trip = _indexer_proj(h_norm, q_c, iw, cos, sin, geom, use_tpu=use_tpu, parity=parity) if (has_idx and iw is not None and idx_p is not None) else None
    if is_dp:
        s_loc, dp_r = s_b // p_size, lax.axis_index(p_axis)
        s_off = dp_r * jnp.int32(s_loc)
        sl_l, ql_l = lax.dynamic_slice(seq_lens, (s_off,), (s_loc,)), lax.dynamic_slice(q_lens, (s_off,), (s_loc,))
        cu_raw, bt_l = lax.dynamic_slice(cu_q_lens, (s_off,), (s_loc + 1,)), lax.dynamic_slice(bt_full, (s_off, 0), (s_loc, p_b))
        cu_l, kv_lo = cu_raw - cu_raw[0], ((dp_r * jnp.int32(ppr)) if kv_axis is not None else jnp.int32(0))
        pi_e = jnp.where((bt_l >= kv_lo) & (bt_l < kv_lo + ppr), bt_l - kv_lo, jnp.int32(OOB_PAGE)) if kv_axis is not None else bt_l
        n_act, n_dec = jnp.sum((ql_l > 0).astype(jnp.int32)), jnp.sum((ql_l == 1).astype(jnp.int32))
        d_l = jnp.stack([n_dec, n_dec, n_act]).astype(jnp.int32)
        if kv_axis is None:
            all_pos, all_seq, all_val = lax.all_gather(tok_pos, p_axis, axis=0, tiled=True), lax.all_gather(tok_seq, p_axis, axis=0, tiled=True), lax.all_gather(tok_valid, p_axis, axis=0, tiled=True)
            new_mn, new_mr = _write_mla_kv_jax(mla_n, mla_r, lax.all_gather(k_n_f8, p_axis, axis=0, tiled=True), lax.all_gather(k_r_f8, p_axis, axis=0, tiled=True), all_pos, all_seq, all_val, bt_full, page_size=PAGE_SIZE)
        else:
            new_mn, new_mr = dsa.mla_kv_update(k_n_f8, k_r_f8, mla_n, mla_r, sl_l, pi_e.reshape(-1), cu_l, d_l)
        if idx_trip is not None:
            new_idx_p = _write_idx_kv_jax(idx_p, lax.all_gather(idx_trip[2], p_axis, axis=0, tiled=True), all_pos, all_seq, all_val, bt_full, page_size=PAGE_SIZE) if kv_axis is None else dsa.kv_append_indexer(idx_p, idx_trip[2], sl_l, pi_e.reshape(-1), cu_l, d_l)
            topk_buf = dsa.streamindex_topk(idx_trip[0], idx_trip[1], new_idx_p, sl_l, pi_e.reshape(-1), cu_l, d_l)
        attn_out = dsa.mla_attention(q_abs, q_rp, new_mn, new_mr, topk_buf, pi_e.reshape(-1), cu_l, d_l, sm_scale=geom.mla_sm_scale, k_scale=k_scale, seq_lens=sl_l)
    elif is_cp or kv_axis is not None:
        if prefill_opts is not None and (prefill_opts.cp_sc_kv_write or prefill_opts.cp_overlap or prefill_opts.cp_single_launch):
            from .config import Glm53StepMeta

            step_cp = Glm53StepMeta(tok_pos, tok_pos, seq_lens, q_lens, cu_q_lens, page_indices, dist, jnp.zeros((4,), jnp.int32))
            attn_out, new_mn, new_mr, new_idx_p, topk_buf = cp_overlap_write_and_attend(
                q_abs, q_rp, idx_trip, k_n_f8, k_r_f8, (mla_n, mla_r, idx_p), topk_buf, step_cp, tok_pos, tok_seq, tok_valid,
                s_b=s_b, dsa=dsa, geom=geom, k_scale=k_scale, cp_axis=(p_axis if is_cp else None), cp_size=(p_size if is_cp else 1),
                kv_axis=kv_axis, ppr=ppr, zigzag=cp_zigzag, opts=prefill_opts,
            )
        else:
            ag = lambda a: lax.all_gather(a, p_axis, axis=0, tiled=True) if is_cp else a
            all_kn, all_kr, all_pos, all_seq, all_val = ag(k_n_f8), ag(k_r_f8), ag(tok_pos), ag(tok_seq), ag(tok_valid)
            kv_lo, eff_ppr = ((lax.axis_index(kv_axis) * jnp.int32(ppr)) if kv_axis is not None else jnp.int32(0)), (ppr if kv_axis is not None else None)
            new_mn, new_mr = _write_mla_kv_jax(mla_n, mla_r, all_kn, all_kr, all_pos, all_seq, all_val, bt_full, page_size=PAGE_SIZE, kv_lo=kv_lo, ppr=eff_ppr)
            if idx_trip is not None:
                new_idx_p = _write_idx_kv_jax(idx_p, ag(idx_trip[2]), all_pos, all_seq, all_val, bt_full, page_size=PAGE_SIZE, kv_lo=kv_lo, ppr=eff_ppr)
            if kv_axis is not None:
                g_in = (new_mn, new_mr, new_idx_p) if idx_trip is not None else (new_mn, new_mr)
                split_h = is_cp and cp_zigzag and t_loc >= 2 and (t_loc % 2) == 0

                def _consume_cp(c_pools: Tuple[Any, ...], c_bt: Any) -> Tuple[Any, Any]:
                    bt_u = jnp.where(c_bt >= 0, c_bt, jnp.int32(OOB_PAGE))
                    return _cp_dsa_attend(q_abs, q_rp, idx_trip, topk_buf, c_pools[0], c_pools[1], (None if idx_trip is None else c_pools[2]), bt_u, seq_lens, cu_q_lens, dist, tok_pos, tok_seq, tok_valid, s_b=s_b, dsa=dsa, geom=geom, k_scale=k_scale, split_halves=split_h)

                attn_out, topk_buf = mla_dsa.mla_cp_gather_kv_group(g_in, page_indices=bt_full, kv_axis=kv_axis, ppr=ppr, consume_fn=_consume_cp)
            else:
                attn_out, topk_buf = _cp_dsa_attend(q_abs, q_rp, idx_trip, topk_buf, new_mn, new_mr, new_idx_p, bt_full, seq_lens, cu_q_lens, dist, tok_pos, tok_seq, tok_valid, s_b=s_b, dsa=dsa, geom=geom, k_scale=k_scale, split_halves=(is_cp and cp_zigzag and t_loc >= 2 and (t_loc % 2) == 0))
    else:
        new_mn, new_mr = dsa.mla_kv_update(k_n_f8, k_r_f8, mla_n, mla_r, seq_lens, page_indices, cu_q_lens, dist)
        if idx_trip is not None:
            new_idx_p = dsa.kv_append_indexer(idx_p, idx_trip[2], seq_lens, page_indices, cu_q_lens, dist)
            topk_buf = dsa.streamindex_topk(idx_trip[0], idx_trip[1], new_idx_p, seq_lens, page_indices, cu_q_lens, dist)
        attn_out = dsa.mla_attention(q_abs, q_rp, new_mn, new_mr, topk_buf, page_indices, cu_q_lens, dist, sm_scale=geom.mla_sm_scale, k_scale=k_scale, seq_lens=seq_lens)
    o_out = _lin(linear.head_proj(attn_out, ((lw.w_uv, lw.w_uv_s) if lw.w_uv_s is not None else lw.w_uv), parity=parity, use_tpu=use_tpu).reshape(t_loc, n_h_loc * geom.v_head), lw.o_proj, lw.o_proj_s, use_tpu=use_tpu, parity=parity)
    if tp_axis is not None and tp_size > 1:
        o_out = lax.psum(o_out, tp_axis)
    x = norms.pin_bf16(x.astype(jnp.float32) + o_out.astype(jnp.float32), pin_c).astype(x.dtype)
    h2 = norms.rms_norm(x, lw.post_norm, geom.rms_norm_eps, pin=parity, out_dtype=(jnp.bfloat16 if use_tpu else jnp.float32))
    if is_moe:
        use_pf_moe = (not is_decode) and prefill_opts is not None and prefill_opts.any_active()
        pf_moe_inst = None
        if use_pf_moe:
            from rtp_llm.tpu.worker.modules.moe.prefill_ep import Glm53PrefillMoe, routed_and_shared_overlap

            pf_moe_inst = Glm53PrefillMoe()
        if fake_uniform:
            tk_ids = jnp.broadcast_to(jnp.arange(geom.topk, dtype=jnp.int32)[None, :], (t_loc, geom.topk))
            tk_w = jnp.full((t_loc, geom.topk), jnp.float32(geom.routed_scaling_factor / geom.topk), jnp.float32)
        elif pf_moe_inst is not None:
            e_loc_pf = int(lw.w13.shape[0]) if lw.w13 is not None else 0
            tk_ids, tk_w = pf_moe_inst.route(h2, lw.router_w, lw.router_b, tok_valid=tok_valid, topk=geom.topk, route_scale=geom.routed_scaling_factor, opts=prefill_opts, pin=pin_c, ep_axis=ep_axis, e_loc=e_loc_pf)
        else:
            tk_ids, tk_w = router.route_noaux_bias_topk(h2.astype(jnp.float32), lw.router_w, lw.router_b, topk=geom.topk, route_scale=geom.routed_scaling_factor, score_func="sigmoid", norm_topk_prob=True, pin=pin_c, return_ids_first=True)
        is_f8 = lw.w13 is not None and lw.w13_s is not None and lw.w13.dtype == jnp.float8_e4m3fn
        is_f4 = lw.w13 is not None and lw.w13_s is not None and str(lw.w13.dtype) in ("float4_e2m1fn", "uint32")
        is_tp_repl = tp_axis is not None and int(tp_size) > 1 and ep_axis == tp_axis
        lt_max = 128 if decode_tuning is None else int(decode_tuning.lowtok_max_tokens)
        lt_tile = 8 if decode_tuning is None else int(decode_tuning.lowtok_row_tile)
        lt_vmem = 0.75 if decode_tuning is None else float(decode_tuning.lowtok_vmem_fraction)
        lt_ring = True if decode_tuning is None else bool(decode_tuning.lowtok_w13_parts_ring)
        lt_ik = True if decode_tuning is None else bool(decode_tuning.lowtok_in_kernel_topk)
        use_lowtok = is_decode and use_tpu and type(ep_axis) is str and int(ep_size) > 1 and not is_tp_repl and (is_f8 or is_f4) and lw.sh_gu_dec is not None and lw.sh_gu_dec_s is not None and lw.sh_down_dec is not None and lw.sh_down_dec_s is not None and ep_moe.select_decode_moe_regime(t_loc * int(ep_size), int(lw.w13.shape[0]) * int(ep_size), geom.topk, geom.hidden, geom.moe_inter, lw.w13, lw.w13_s, int(ep_size), jax, has_shared=True, lowtok_max_tokens=lt_max) == "lowtok_fused"
        if use_lowtok:
            lt_opts = lowtok_opts_mod.resolve_lowtok_opts(enabled=True, row_tile=lt_tile, vmem_fraction=lt_vmem, use_w13_parts_ring=lt_ring, in_kernel_topk=lt_ik)
            lt_kw = {"lowtok_opts": lt_opts} if "lowtok_opts" in inspect.signature(ep_moe.lowtok_ep_moe_decode_shared).parameters else {}
            ffn = ep_moe.lowtok_ep_moe_decode_shared(lax.axis_index(ep_axis), h2, None, lw.w13, lw.w2, lw.w13_s, lw.w2_s, lw.sh_gu_dec, lw.sh_gu_dec_s, lw.sh_down_dec, lw.sh_down_dec_s, None, topk=geom.topk, ep_axis=ep_axis, ep_size=int(ep_size), n_loc_experts=int(lw.w13.shape[0]), topk_w_loc=tk_w, topk_ids_loc=tk_ids, routed_scale=1.0, jnp=jnp, lax=lax, **lt_kw).astype(jnp.float32)
        elif pf_moe_inst is not None and (prefill_opts.shared_expert_overlap or prefill_opts.tp_overlap):
            sh_fn = lambda h_in: _lin(norms.silu(_lin(h_in, lw.sh_gate, lw.sh_gate_s, use_tpu=use_tpu, parity=parity), pin=pin_c) * _lin(h_in, lw.sh_up, lw.sh_up_s, use_tpu=use_tpu, parity=parity), lw.sh_down, lw.sh_down_s, use_tpu=use_tpu, parity=parity)
            ffn = routed_and_shared_overlap(h2, tk_w, tk_ids, lw.w13, lw.w13_s, lw.w2, lw.w2_s, sh_fn, ep_axis=ep_axis, ep_size=ep_size, opts=prefill_opts, tp_axis=tp_axis, tp_size=tp_size, p_axis=p_axis, p_size=p_size, use_tpu=use_tpu, parity=parity)
        elif pf_moe_inst is not None:
            ffn = _lin(norms.silu(_lin(h2, lw.sh_gate, lw.sh_gate_s, use_tpu=use_tpu, parity=parity), pin=pin_c) * _lin(h2, lw.sh_up, lw.sh_up_s, use_tpu=use_tpu, parity=parity), lw.sh_down, lw.sh_down_s, use_tpu=use_tpu, parity=parity)
            if tp_axis is not None and tp_size > 1: ffn = lax.psum(ffn, tp_axis)
            ffn = ffn.astype(jnp.float32) + pf_moe_inst.routed(h2, tk_ids, tk_w, lw.w13, lw.w13_s, lw.w2, lw.w2_s, ep_axis=ep_axis, ep_size=ep_size, opts=prefill_opts, tp_axis=tp_axis, tp_size=tp_size, p_axis=p_axis, p_size=p_size, use_tpu=use_tpu, parity=parity).astype(jnp.float32)
        else:
            ffn = _lin(norms.silu(_lin(h2, lw.sh_gate, lw.sh_gate_s, use_tpu=use_tpu, parity=parity), pin=pin_c) * _lin(h2, lw.sh_up, lw.sh_up_s, use_tpu=use_tpu, parity=parity), lw.sh_down, lw.sh_down_s, use_tpu=use_tpu, parity=parity)
            if tp_axis is not None and tp_size > 1: ffn = lax.psum(ffn, tp_axis)
            ffn = ffn.astype(jnp.float32) + eval_ep_moe_fn(h2, tk_w, tk_ids, lw.w13, lw.w13_s, lw.w2, lw.w2_s, ep_axis=ep_axis, ep_size=ep_size, p_axis=p_axis, p_size=p_size, tp_axis=tp_axis, tp_size=tp_size, is_decode=is_decode, use_tpu=use_tpu, parity=parity).astype(jnp.float32)
    else:
        if (not is_decode) and prefill_opts is not None and prefill_opts.tp_overlap and tp_axis is not None and tp_size > 1:
            from rtp_llm.tpu.worker.modules.moe.prefill_ep import tp_mlp_overlap

            ffn = tp_mlp_overlap(h2, lambda h_in: _lin(norms.silu(_lin(h_in, lw.gate, lw.gate_s, use_tpu=use_tpu, parity=parity), pin=pin_c) * _lin(h_in, lw.up, lw.up_s, use_tpu=use_tpu, parity=parity), lw.down, lw.down_s, use_tpu=use_tpu, parity=parity), tp_axis=tp_axis, tp_size=tp_size, micro_batches=2)
        else:
            ffn = _lin(norms.silu(_lin(h2, lw.gate, lw.gate_s, use_tpu=use_tpu, parity=parity), pin=pin_c) * _lin(h2, lw.up, lw.up_s, use_tpu=use_tpu, parity=parity), lw.down, lw.down_s, use_tpu=use_tpu, parity=parity)
            if tp_axis is not None and tp_size > 1: ffn = lax.psum(ffn, tp_axis)
    return norms.pin_bf16(x.astype(jnp.float32) + ffn.astype(jnp.float32), pin_c).astype(x.dtype), new_mn, new_mr, new_idx_p, topk_buf
