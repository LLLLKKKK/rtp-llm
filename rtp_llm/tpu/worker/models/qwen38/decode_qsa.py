# -*- coding: utf-8 -*-
"""Qwen3.8 Regime-S QSA decode step (extracted from decode_rs for <=999 LOC & pool-merge strategies)."""
from __future__ import annotations

from typing import Any, Optional

from rtp_llm.tpu.worker.modules.base import norms, rope as rope_mod

from .batch_types import QsaLayerWeights, _linear, _mrope_cos_sin
from .config import Qwen38FlashNextConfig
from .qsa_ops import _qsa_project


def qsa_step(
    jax: Any, jnp: Any, lax: Any, cfg: Qwen38FlashNextConfig, wq: QsaLayerWeights, mixed: Any,
    qk_p: Any, qv_p: Any, qi_p: Any, qr_p: Any, *,
    pos: Any, kvl: Any, pages2: Any, tok_rows: Any, slots: Any, b: int, q: int, nb_max: int, pt: int, pb: int,
    f8_qi: Any, f8_o: Any, rope_pos: Any = None, open_blk_pos0: Any = None, capture_tok0: bool = False,
    q_valid: Any = None, capture_k: int = 0,
) -> Any:
    """Single-layer Regime-S QSA sparse attention decode/verify step on unified pools."""
    ht, kvh, d, ni, di = (
        int(cfg.num_attention_heads),
        int(cfg.num_key_value_heads),
        int(cfg.head_dim),
        int(cfg.indexer_n_heads),
        int(cfg.indexer_head_dim),
    )
    c, k_top = int(cfg.indexer_compress_ratio), min(int(cfg.indexer_block_topk), int(nb_max))
    _, q_idx, q_attn, gate, k_n, v_n, r_n = _qsa_project(jax, jnp, lax, cfg, wq, mixed, f8_qi, decode_fp8=True)
    pos_b = pos.reshape(b, q)
    if q_valid is not None:
        qv_32 = jnp.asarray(q_valid, jnp.int32)
        tok_mask_bq = jnp.arange(q, dtype=jnp.int32)[None, :] < qv_32[:, None]
        tok_mask = tok_mask_bq.reshape(b * q)
        tok_rows_w = jnp.where(tok_mask, tok_rows, jnp.int32((int(qk_p.shape[0]) - 1) * int(pt)))
        pos_b = jnp.where(tok_mask_bq, pos_b, jnp.int32(-1))
        now = kvl + qv_32
    else:
        tok_mask_bq, tok_rows_w, qv_32, now = None, tok_rows, None, kvl + q
    rp_b = rope_pos.reshape(3, b, q) if rope_pos is not None else None
    cq, sq = _mrope_cos_sin(jnp, rp_b if rp_b is not None else pos_b, cfg, is_3d=(rp_b is not None))
    q_idx_r = rope_mod.apply_partial_rope(q_idx.reshape(b, q, ni, di), cq, sq, jnp=jnp)
    q_r = rope_mod.apply_partial_rope(q_attn.reshape(b, q, ht, d), cq, sq, jnp=jnp)
    k_n_rot = rope_mod.apply_partial_rope(k_n.reshape(b, q, kvh, d), cq, sq, jnp=jnp).reshape(b * q, kvh, d)
    if tok_mask_bq is not None:
        tm3 = tok_mask[:, None, None]
        k_n_rot = jnp.where(tm3, k_n_rot.astype(qk_p.dtype), jnp.zeros((), qk_p.dtype))
        v_n_w = jnp.where(tm3, v_n.astype(qv_p.dtype), jnp.zeros((), qv_p.dtype))
    else:
        k_n_rot, v_n_w = k_n_rot.astype(qk_p.dtype), v_n.astype(qv_p.dtype)
    kf_p = qk_p.reshape(-1, kvh, d).at[tok_rows_w].set(k_n_rot)
    vf_p = qv_p.reshape(-1, kvh, d).at[tok_rows_w].set(v_n_w)
    qk_n, qv_n = kf_p.reshape(qk_p.shape), vf_p.reshape(qv_p.shape)
    b0, cap = kvl // c, (q + c - 1) // c
    qr_prev = jnp.where((slots > 0)[:, None, None], qr_p[slots].astype(jnp.bfloat16), jnp.zeros((), jnp.bfloat16))
    staged = jnp.concatenate([qr_prev, r_n.reshape(b, q, di).astype(jnp.bfloat16)], axis=1)
    btok = (b0[:, None, None] + jnp.arange(cap, dtype=jnp.int32)[None, :, None]) * c + jnp.arange(c, dtype=jnp.int32)[None, None, :]
    sidx = jnp.clip(jnp.where(btok < kvl[:, None, None], btok - b0[:, None, None] * c, btok - kvl[:, None, None] + c), 0, c + q - 1)
    pooled = norms.zero_centered_rms_norm(
        jnp.mean(jnp.take_along_axis(staged[:, None, :, :], jnp.broadcast_to(sidx[..., None], (b, cap, c, di)), axis=2).astype(jnp.float32), axis=2),
        wq.indexer.k_layernorm, out_dtype=jnp.float32, jnp=jnp, lax=lax,
    )
    bidx = b0[:, None] + jnp.arange(cap, dtype=jnp.int32)[None, :]
    blk_pos = bidx * c
    if rp_b is not None:
        in_step, off_in = (blk_pos >= kvl[:, None]) & (blk_pos < now[:, None]), jnp.clip(blk_pos - kvl[:, None], 0, q - 1)
        pos_step = rp_b[:, jnp.arange(b, dtype=jnp.int32)[:, None], off_in]
        ob0 = open_blk_pos0.reshape(3, b) if open_blk_pos0 is not None else rp_b[:, :, 0]
        cb, sb = _mrope_cos_sin(jnp, jnp.where(in_step[None, :, :], pos_step, ob0[:, :, None]), cfg, is_3d=True)
    else:
        cb, sb = _mrope_cos_sin(jnp, blk_pos, cfg, is_3d=False)
    prot, bf_p = rope_mod.apply_partial_rope(pooled[:, :, None, :], cb, sb, jnp=jnp)[:, :, 0, :], qi_p.reshape(-1, di)
    brows = (pages2[jnp.arange(b, dtype=jnp.int32)[:, None], bidx // pb] * pb + (bidx % pb)).reshape(-1)
    bf_p = bf_p.at[brows].set(
        jnp.where((((bidx * c + c) <= now[:, None]) & (slots[:, None] > 0)).reshape(-1)[:, None], prot.reshape(-1, di).astype(bf_p.dtype), bf_p[brows])
    )
    qi_n = bf_p.reshape(qi_p.shape)
    tail = (now // c)[:, None] * c + jnp.arange(c, dtype=jnp.int32)[None, :]
    tidx = jnp.clip(jnp.where(tail < kvl[:, None], tail - b0[:, None] * c, tail - kvl[:, None] + c), 0, c + q - 1)
    qr_n = qr_p.at[slots].set(
        jnp.where((tail < now[:, None])[:, :, None], jnp.take_along_axis(staged, jnp.broadcast_to(tidx[..., None], (b, c, di)), axis=1), jnp.zeros((), staged.dtype)).astype(qr_p.dtype)
    )
    qr_t0 = qr_n
    cap_k = int(capture_k)
    if cap_k > 1 and int(q) > 1:
        r_3 = r_n.reshape(b, q, di).astype(jnp.bfloat16)
        qr_hist = []
        for s_t in range(q):
            qv_s = jnp.minimum(qv_32, jnp.int32(s_t + 1)) if qv_32 is not None else jnp.int32(s_t + 1)
            now_s = kvl + qv_s
            tail_s = (now_s // c)[:, None] * c + jnp.arange(c, dtype=jnp.int32)[None, :]
            tidx_s = jnp.clip(jnp.where(tail_s < kvl[:, None], tail_s - b0[:, None] * c, tail_s - kvl[:, None] + c), 0, c + q - 1)
            st_s = jnp.concatenate([qr_prev, r_3[:, : s_t + 1]], axis=1)
            # staged padded to c + q so take_along_axis shape matches tidx_s bounds.
            if s_t + 1 < q:
                st_s = jnp.concatenate([st_s, jnp.zeros((b, q - 1 - s_t, di), st_s.dtype)], axis=1)
            qr_s = jnp.where(
                (tail_s < now_s[:, None])[:, :, None],
                jnp.take_along_axis(st_s, jnp.broadcast_to(tidx_s[..., None], (b, c, di)), axis=1),
                jnp.zeros((), st_s.dtype),
            ).astype(qr_p.dtype)
            qr_hist.append(qr_s)
        qr_t0 = jnp.stack(qr_hist, axis=1)
    elif capture_tok0:
        now0 = kvl + (jnp.minimum(qv_32, jnp.int32(1)) if qv_32 is not None else 1)
        staged0 = jnp.concatenate([qr_prev, r_n.reshape(b, q, di)[:, :1].astype(jnp.bfloat16)], axis=1)
        tail0 = (now0 // c)[:, None] * c + jnp.arange(c, dtype=jnp.int32)[None, :]
        tidx0 = jnp.clip(jnp.where(tail0 < kvl[:, None], tail0 - b0[:, None] * c, tail0 - kvl[:, None] + c), 0, c)
        qr_t0 = qr_p.at[slots].set(
            jnp.where((tail0 < now0[:, None])[:, :, None], jnp.take_along_axis(staged0, jnp.broadcast_to(tidx0[..., None], (b, c, di)), axis=1), jnp.zeros((), staged0.dtype)).astype(qr_p.dtype)
        )
    q_5d = jnp.asarray(q_r, jnp.bfloat16).reshape(b, q, kvh, ht // kvh, d)
    _sm = lambda a: (e := jnp.exp(a - jnp.max(a, axis=-1, keepdims=True))) / jnp.maximum(jnp.sum(e, axis=-1, keepdims=True), jnp.float32(1e-30))
    if int(nb_max) <= int(cfg.indexer_block_topk):
        w_len = int(pages2.shape[1]) * pt
        kr_raw, vs_raw, tpos = qk_n[pages2].reshape(b, w_len, kvh, d), qv_n[pages2].reshape(b, w_len, kvh, d), jnp.arange(w_len, dtype=jnp.int32)
        ok = (tpos[None, None, :] <= pos_b[:, :, None]) & (tpos[None, None, :] < now[:, None, None])
        if tok_mask_bq is not None:
            ok = ok & tok_mask_bq[:, :, None]
        ok_kv = jnp.any(ok, axis=1)[:, :, None, None]
        kr = jnp.where(ok_kv, jnp.asarray(kr_raw, jnp.bfloat16), jnp.zeros((), jnp.bfloat16))
        vs = jnp.where(ok_kv, jnp.asarray(vs_raw, jnp.bfloat16), jnp.zeros((), jnp.bfloat16))
        attn = jnp.where(
            ok[:, None, :, None, :],
            lax.dot_general(q_5d, kr, (((4,), (3,)), ((0, 2), (0, 2))), preferred_element_type=jnp.float32) * jnp.float32(d ** -0.5),
            jnp.finfo(jnp.float32).min,
        )
        out = lax.dot_general(_sm(attn).astype(jnp.bfloat16), vs, (((4,), (1,)), ((0, 1), (0, 2))), preferred_element_type=jnp.float32).transpose(0, 2, 1, 3, 4).reshape(b * q, ht * d)
    else:
        ba, off_c = jnp.arange(int(nb_max), dtype=jnp.int32), jnp.arange(c, dtype=jnp.int32)
        ok_blk = (ba * c + c - 1)[None, None, :] <= pos_b[:, :, None]
        if tok_mask_bq is not None:
            ok_blk = ok_blk & tok_mask_bq[:, :, None]
        idx_k = bf_p[pages2[:, ba // pb] * pb + (ba % pb)].astype(jnp.bfloat16)
        idx_k = jnp.where(jnp.any(ok_blk, axis=1)[:, :, None], idx_k, jnp.zeros((), jnp.bfloat16))
        sc = jnp.sum(jnp.maximum(lax.dot_general(jnp.asarray(q_idx_r, jnp.bfloat16), idx_k, (((3,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32), jnp.float32(0.0)), axis=2) * jnp.float32(di ** -0.5)
        tv, order = lax.top_k(jnp.where(ok_blk, sc, jnp.float32(-1e9)), k_top)
        sel = jnp.where(tv > jnp.float32(-1e8), order, jnp.int32(-1))
        st_tok, tt_tok = (sel[..., None] * c + off_c[None, None, None, :]).reshape(b, q, k_top * c), ((pos_b + 1) // c * c)[:, :, None] + off_c[None, None, :]
        ok = jnp.concatenate(
            [
                ((sel[..., None] >= 0) & ((sel[..., None] * c + off_c) <= pos_b[:, :, None, None]) & ((sel[..., None] * c + off_c) < now[:, None, None, None])).reshape(b, q, k_top * c),
                (tt_tok <= pos_b[:, :, None]) & (tt_tok < now[:, None, None]),
            ],
            axis=-1,
        )
        if tok_mask_bq is not None:
            ok = ok & tok_mask_bq[:, :, None]
        tok = jnp.where(ok, jnp.concatenate([st_tok, tt_tok], axis=-1), jnp.int32(0))
        pt_ix = pages2[jnp.arange(b, dtype=jnp.int32)[:, None, None], tok // pt] * pt + (tok % pt)
        ok_kv = ok[:, :, :, None, None]
        kr = jnp.where(ok_kv, jnp.asarray(kf_p[pt_ix], jnp.bfloat16), jnp.zeros((), jnp.bfloat16))
        vs = jnp.where(ok_kv, jnp.asarray(vf_p[pt_ix], jnp.bfloat16), jnp.zeros((), jnp.bfloat16))
        attn = jnp.where(
            ok[:, :, None, None, :],
            lax.dot_general(q_5d, kr, (((4,), (4,)), ((0, 1, 2), (0, 1, 3))), preferred_element_type=jnp.float32) * jnp.float32(d ** -0.5),
            jnp.finfo(jnp.float32).min,
        )
        out = lax.dot_general(_sm(attn).astype(jnp.bfloat16), vs, (((4,), (2,)), ((0, 1, 2), (0, 1, 3))), preferred_element_type=jnp.float32).reshape(b * q, ht * d)
    has_ok = jnp.any(ok, axis=-1, keepdims=True).reshape(b * q, 1)
    out = jnp.where(has_ok, out, jnp.zeros_like(out))
    proj_o = _linear(lax, jnp, out.astype(jnp.bfloat16) * norms.sigmoid(gate, jnp=jnp).astype(jnp.bfloat16), wq.o_proj, f8_o)
    return (proj_o, qk_n, qv_n, qi_n, qr_n, qr_t0) if (capture_tok0 or cap_k > 1) else (proj_o, qk_n, qv_n, qi_n, qr_n)


__all__ = ["qsa_step"]
