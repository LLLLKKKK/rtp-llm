# -*- coding: utf-8 -*-
"""QSA paged sparse attention Pallas kernel v2 (uint32 bitmasks & stacked-GQA M=rep*bq)."""
from __future__ import annotations

from functools import partial
from typing import Any, Optional, Tuple


def _align_to(x: int, a: int) -> int:
    return ((int(x) + int(a) - 1) // int(a)) * int(a)


def build_local_page_schedule(
    jnp: Any, sel_q: Any, pos_q: Any, seq_q: Any, val_q: Any, page_table: Any, kv_lens: Any, *,
    rank_i32: Any, blocks_per_rank: int, pt: int, pb: int, c_rat: int, p_max: int, bq: int, align_hit_128: bool,
) -> Tuple[Any, Any, Any]:
    """Compute compacted per-Q-block active local page indices ``(hit_flat, hit_loc, hit_counts)``."""
    s_max = int(page_table.shape[0])
    t_pad_q = int(pos_q.shape[0])
    n_qb, n_pages_flat = t_pad_q // int(bq), s_max * int(p_max)
    rank_start = rank_i32.astype(jnp.int32) * jnp.int32(blocks_per_rank)
    rank_end = rank_start + jnp.int32(blocks_per_rank)
    pt_flat = page_table.reshape(-1).astype(jnp.int32)
    s_of_pg = jnp.repeat(jnp.arange(s_max, dtype=jnp.int32), int(p_max))
    ord_of_pg = jnp.tile(jnp.arange(int(p_max), dtype=jnp.int32), s_max)
    n_live_pg = (kv_lens.astype(jnp.int32) + jnp.int32(pt - 1)) // jnp.int32(pt)
    is_local = (pt_flat >= rank_start) & (pt_flat < rank_end) & (ord_of_pg < n_live_pg[s_of_pg])
    loc_pg_all = jnp.where(is_local, pt_flat - rank_start, jnp.int32(0))

    sel_qb = sel_q.reshape(n_qb, int(bq), int(sel_q.shape[-1]))
    pos_qb = pos_q.reshape(n_qb, int(bq))
    seq_qb = seq_q.reshape(n_qb, int(bq))
    val_qb = val_q.reshape(n_qb, int(bq))

    sel_pg = sel_qb // jnp.int32(pb)
    sel_ok = val_qb[:, :, None] & (sel_qb >= jnp.int32(0)) & (sel_pg < jnp.int32(p_max))
    flat_sel = jnp.where(sel_ok, seq_qb[:, :, None] * jnp.int32(p_max) + sel_pg, jnp.int32(n_pages_flat))
    pg_hit = jnp.zeros((n_qb, n_pages_flat + 1), jnp.bool_).at[
        jnp.arange(n_qb, dtype=jnp.int32)[:, None, None], flat_sel
    ].set(True, mode="drop")[:, :n_pages_flat]

    tail_pg = (((pos_qb + jnp.int32(1)) // jnp.int32(c_rat)) * jnp.int32(c_rat)) // jnp.int32(pt)
    pos_pg = pos_qb // jnp.int32(pt)
    s_ar = jnp.arange(s_max, dtype=jnp.int32)[None, :, None]
    in_s = val_qb[:, None, :] & (seq_qb[:, None, :] == s_ar)
    has_s = jnp.any(in_s, axis=2)
    min_t = jnp.min(jnp.where(in_s, tail_pg[:, None, :], jnp.int32(p_max)), axis=2)
    max_p = jnp.max(jnp.where(in_s, pos_pg[:, None, :], jnp.int32(-1)), axis=2)
    p_ar = jnp.arange(int(p_max), dtype=jnp.int32)[None, None, :]
    tail_hit = (has_s[:, :, None] & (p_ar >= min_t[:, :, None]) & (p_ar <= max_p[:, :, None])).reshape(n_qb, n_pages_flat)

    hit_local = (pg_hit | tail_hit) & is_local[None, :]
    hit_counts = jnp.sum(hit_local.astype(jnp.int32), axis=1)
    max_hit_al = _align_to(n_pages_flat, 128) if align_hit_128 else n_pages_flat
    idx = jnp.cumsum(hit_local.astype(jnp.int32), axis=1) - jnp.int32(1)
    dst = jnp.where(hit_local, idx, jnp.int32(max_hit_al))
    q_idx_ar = jnp.arange(n_qb, dtype=jnp.int32)[:, None]
    hit_flat = jnp.zeros((n_qb, max_hit_al + 1), jnp.int32).at[q_idx_ar, dst].set(
        jnp.arange(n_pages_flat, dtype=jnp.int32)[None, :], mode="drop"
    )[:, :max_hit_al]
    hit_loc = jnp.zeros((n_qb, max_hit_al + 1), jnp.int32).at[q_idx_ar, dst].set(
        loc_pg_all[None, :], mode="drop"
    )[:, :max_hit_al]
    return hit_flat, hit_loc, hit_counts


def build_row_page_bitmasks(
    jnp: Any, sel_qb: Any, hit_flat: Any, *, pb: int, bq: int, p_max: Optional[int] = None, lax: Any = None,
) -> Any:
    """Pack per-(Q-block, hit-page, query-row) block-hit masks into ``uint32[n_qb, max_hit, bq]``."""
    del bq
    if lax is None:
        from jax import lax as _jax_lax
        lax = _jax_lax
    if int(pb) > 32:
        raise ValueError(f"uint32 bitmask requires pb <= 32, got pb={pb}")
    ord_pg = (hit_flat.astype(jnp.int32) % jnp.int32(p_max)) if p_max is not None else hit_flat.astype(jnp.int32)
    sel_i32 = sel_qb.astype(jnp.int32)
    sel_pg = sel_i32 // jnp.int32(pb)
    sel_b = sel_i32 - sel_pg * jnp.int32(pb)
    valid = (sel_i32 >= jnp.int32(0)) & (sel_b >= jnp.int32(0)) & (sel_b < jnp.int32(pb))
    match = valid[:, None, :, :] & (sel_pg[:, None, :, :] == ord_pg[:, :, None, None])
    shift = jnp.clip(sel_b, 0, 31).astype(jnp.uint32)[:, None, :, :]
    bits = jnp.where(match, jnp.uint32(1) << shift, jnp.uint32(0))
    return lax.reduce(bits, jnp.uint32(0), lax.bitwise_or, dimensions=(3,))


def _padded_rows(jnp: Any, arr: Any, t_pad_q: int, fill_val: Any = 0) -> Any:
    t_loc = int(arr.shape[0])
    if t_pad_q <= t_loc:
        return arr
    pad_w = ((0, t_pad_q - t_loc),) + ((0, 0),) * (arr.ndim - 1)
    return jnp.pad(arr, pad_w, constant_values=fill_val)


def _paged_sparse_attn_v2_kernel(
    q_ref: Any, pos_ref: Any, seq_ref: Any, val_ref: Any, bmask_ref: Any,
    hflat_ref: Any, hloc_ref: Any, hcnt_ref: Any,
    qk_ref: Any, qv_ref: Any, kvl_ref: Any,
    o_ref: Any, lse_ref: Any,
    *, jax_mod: Any, jnp: Any, lax: Any, pt: int, c_rat: int, p_max: int,
    bq: int, rep_loc: int, d: int, sm_scale: float,
) -> None:
    del jax_mod
    f32, bf16, i32 = jnp.float32, jnp.bfloat16, jnp.int32
    max_h = int(hflat_ref.shape[1])
    q_stk = q_ref[0, 0].astype(bf16)              # (rep_loc * bq, d)
    pqt = pos_ref[0].reshape(bq).astype(i32)
    sqt = seq_ref[0].reshape(bq).astype(i32)
    vqt = val_ref[0].reshape(bq).astype(i32) != i32(0)
    bmasks = bmask_ref[0].reshape(max_h, bq)
    hflat = hflat_ref[0].reshape(max_h).astype(i32)
    hloc = hloc_ref[0].reshape(max_h).astype(i32)
    hcnt = hcnt_ref[0, 0].astype(i32)
    kvl_all = kvl_ref[...].astype(i32)
    k_all = qk_ref[0]                             # (bpr, pt, d)
    v_all = qv_ref[0]                             # (bpr, pt, d)

    tail_p = ((pqt + i32(1)) // i32(c_rat)) * i32(c_rat)
    ar_pt = jnp.arange(pt, dtype=i32)
    blk_of_pt = (ar_pt // i32(c_rat)).astype(jnp.uint32)

    m_dim = int(rep_loc) * int(bq)
    init_o = jnp.zeros((m_dim, d), f32)
    init_m = jnp.full((m_dim,), f32(-1e30), f32)
    init_l = jnp.zeros((m_dim,), f32)

    def _step(st: Any, carry: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
        oa, ma, la = carry
        fpg, lpg = hflat[st], hloc[st]
        s_pg = fpg // i32(p_max)
        ord_pg = fpg - s_pg * i32(p_max)
        kv_1d = (ord_pg * i32(pt) + ar_pt) < kvl_all[s_pg]
        kp = ord_pg * i32(pt) + ar_pt
        k_pg = k_all[lpg].astype(bf16)
        v_pg = v_all[lpg].astype(bf16)
        k_pg = jnp.where(kv_1d[:, None], k_pg, bf16(0))
        v_pg = jnp.where(kv_1d[:, None], v_pg, bf16(0))

        bm_row = bmasks[st]
        hit_pt = ((bm_row[:, None] >> blk_of_pt[None, :]) & jnp.uint32(1)) != jnp.uint32(0)
        m_row = vqt[:, None] & kv_1d[None, :] & (sqt[:, None] == s_pg) & (kp[None, :] <= pqt[:, None]) & (hit_pt | (kp[None, :] >= tail_p[:, None]))
        m_stk = jnp.tile(m_row, (rep_loc, 1))
        row_has = jnp.any(m_stk, axis=1)

        logits = lax.dot_general(q_stk, k_pg, (((1,), (1,)), ((), ())), preferred_element_type=f32) * f32(sm_scale)
        logits = jnp.where(m_stk, logits, f32(-1e9))
        mt = jnp.where(row_has, jnp.max(logits, axis=1), f32(-1e30))
        mn = jnp.maximum(ma, mt)
        alpha = jnp.exp(ma - mn)
        p = jnp.where(m_stk, jnp.exp(logits - mn[:, None]), f32(0.0))
        pv = lax.dot_general(p.astype(bf16), v_pg, (((1,), (0,)), ((), ())), preferred_element_type=f32)
        return oa * alpha[:, None] + pv, mn, la * alpha + jnp.sum(p, axis=1)

    o_end, m_end, l_end = lax.fori_loop(0, hcnt, _step, (init_o, init_m, init_l))
    has_l = l_end > f32(0.0)
    o_ref[0, 0] = jnp.where(has_l[:, None], o_end / jnp.maximum(l_end[:, None], f32(1e-30)), f32(0.0))
    lse_ref[0, 0] = jnp.where(has_l, m_end + jnp.log(jnp.maximum(l_end, f32(1e-30))), f32(-1e30))


def paged_sparse_attn_v2(
    jax: Any, jnp: Any, lax: Any, cfg: Any,
    q_cur: Any, sel_cur: Any, pos_cur: Any, seq_cur: Any, val_cur: Any,
    qk_p: Any, qv_p: Any, page_table: Any, kv_lens: Any,
    rank_i32: Any, kv_h0: Any, *,
    blocks_per_rank: int, kvh_loc: int, rep_loc: int, interpret: bool = True,
) -> Tuple[Any, Any]:
    """Stacked-GQA Pallas v2 kernel using uint32 bitmasks and SMEM compacted page schedule."""
    from jax.experimental import pallas as pl

    t_loc, ht_loc, d = int(q_cur.shape[0]), int(q_cur.shape[1]), int(cfg.head_dim)
    pt, c_rat = int(cfg.page_tokens), int(cfg.indexer_compress_ratio)
    pb = pt // c_rat
    s_max, p_max = int(page_table.shape[0]), int(page_table.shape[1])
    if t_loc <= 0:
        return jnp.zeros((0, ht_loc, d), jnp.float32), jnp.full((0, ht_loc), jnp.float32(-1e30), jnp.float32)

    bq = 16
    t_pad_q = _align_to(t_loc, bq)
    n_qb = t_pad_q // bq
    sel_pad = _padded_rows(jnp, sel_cur, t_pad_q, -1).astype(jnp.int32)
    pos_pad = _padded_rows(jnp, pos_cur, t_pad_q, 0).astype(jnp.int32)
    seq_pad = _padded_rows(jnp, seq_cur, t_pad_q, 0).astype(jnp.int32)
    val_pad = _padded_rows(jnp, val_cur.astype(jnp.bool_), t_pad_q, False)
    q_pad = _padded_rows(jnp, q_cur, t_pad_q, 0)

    hit_flat, hit_loc, hit_counts = build_local_page_schedule(
        jnp, sel_pad, pos_pad, seq_pad, val_pad, page_table, kv_lens,
        rank_i32=rank_i32, blocks_per_rank=int(blocks_per_rank),
        pt=pt, pb=pb, c_rat=c_rat, p_max=p_max, bq=bq, align_hit_128=True,
    )
    bmasks = build_row_page_bitmasks(
        jnp, sel_pad.reshape(n_qb, bq, int(sel_cur.shape[-1])), hit_flat,
        pb=pb, bq=bq, p_max=p_max, lax=lax,
    )

    max_h = int(hit_flat.shape[1])
    bpr = int(blocks_per_rank)
    kvl_smax = kv_lens.astype(jnp.int32)[:s_max]
    qk_sub = lax.dynamic_slice(qk_p, (0, 0, jnp.asarray(kv_h0, jnp.int32), 0), (bpr, pt, kvh_loc, d)).transpose(2, 0, 1, 3)
    qv_sub = lax.dynamic_slice(qv_p, (0, 0, jnp.asarray(kv_h0, jnp.int32), 0), (bpr, pt, kvh_loc, d)).transpose(2, 0, 1, 3)

    # Stack GQA rep_loc on top of bq -> shape (kvh_loc, n_qb, rep_loc * bq, d).
    q_stk = q_pad.reshape(n_qb, bq, kvh_loc, rep_loc, d).transpose(2, 0, 3, 1, 4).reshape(kvh_loc, n_qb, rep_loc * bq, d)
    pos_qb = pos_pad.reshape(n_qb, bq)
    seq_qb = seq_pad.reshape(n_qb, bq)
    val_qb = val_pad.reshape(n_qb, bq).astype(jnp.int32)
    hcnt_2d = hit_counts.reshape(n_qb, 1)

    out_shapes = (
        jax.ShapeDtypeStruct((kvh_loc, n_qb, rep_loc * bq, d), jnp.float32),
        jax.ShapeDtypeStruct((kvh_loc, n_qb, rep_loc * bq), jnp.float32),
    )
    kern = partial(
        _paged_sparse_attn_v2_kernel,
        jax_mod=jax, jnp=jnp, lax=lax, pt=pt, c_rat=c_rat, p_max=p_max,
        bq=bq, rep_loc=rep_loc, d=d, sm_scale=float(cfg.sm_scale),
    )
    o_stk, lse_stk = pl.pallas_call(
        kern,
        out_shape=out_shapes,
        in_specs=[
            pl.BlockSpec((1, 1, rep_loc * bq, d), lambda kvi, qi: (kvi, qi, 0, 0)),
            pl.BlockSpec((1, bq), lambda _kvi, qi: (qi, 0)),
            pl.BlockSpec((1, bq), lambda _kvi, qi: (qi, 0)),
            pl.BlockSpec((1, bq), lambda _kvi, qi: (qi, 0)),
            pl.BlockSpec((1, max_h, bq), lambda _kvi, qi: (qi, 0, 0)),
            pl.BlockSpec((1, max_h), lambda _kvi, qi: (qi, 0)),
            pl.BlockSpec((1, max_h), lambda _kvi, qi: (qi, 0)),
            pl.BlockSpec((1, 1), lambda _kvi, qi: (qi, 0)),
            pl.BlockSpec((1, bpr, pt, d), lambda kvi, _qi: (kvi, 0, 0, 0)),
            pl.BlockSpec((1, bpr, pt, d), lambda kvi, _qi: (kvi, 0, 0, 0)),
            pl.BlockSpec((s_max,), lambda _kvi, _qi: (0,)),
        ],
        out_specs=(
            pl.BlockSpec((1, 1, rep_loc * bq, d), lambda kvi, qi: (kvi, qi, 0, 0)),
            pl.BlockSpec((1, 1, rep_loc * bq), lambda kvi, qi: (kvi, qi, 0)),
        ),
        grid=(kvh_loc, n_qb),
        interpret=bool(interpret),
    )(q_stk, pos_qb, seq_qb, val_qb, bmasks, hit_flat, hit_loc, hcnt_2d, qk_sub, qv_sub, kvl_smax)

    o_out = o_stk.reshape(kvh_loc, n_qb, rep_loc, bq, d).transpose(1, 3, 0, 2, 4).reshape(t_pad_q, ht_loc, d)[:t_loc]
    lse_out = lse_stk.reshape(kvh_loc, n_qb, rep_loc, bq).transpose(1, 3, 0, 2).reshape(t_pad_q, ht_loc)[:t_loc]
    return o_out, lse_out


__all__ = [
    "build_local_page_schedule",
    "build_row_page_bitmasks",
    "paged_sparse_attn_v2",
]
