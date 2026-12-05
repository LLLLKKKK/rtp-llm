# -*- coding: utf-8 -*-
"""CP QSA gather/ring comm selector and chunk-pipelined compute-communication overlap."""
from __future__ import annotations

from typing import Any, Tuple


def choose_attn_comm(
    t_loc: int, ht_loc: int, d: int, k_top: int, n_sub: int, pt: int, kvh: int,
    ring_size: int, gather_max_pages: int,
) -> str:
    """Select ``'gather'`` vs ``'ring'`` based on active sub-problem page count."""
    del t_loc, ht_loc, d, k_top, pt, kvh
    if int(ring_size) <= 1:
        return "gather"
    if int(gather_max_pages) > 0 and int(n_sub) <= int(gather_max_pages):
        return "gather"
    return "ring"


def _gather_page_range(
    jnp: Any, lax: Any, qk_p: Any, qv_p: Any, pt_sub: Any, *,
    rank: Any, blocks_per_rank: int, ring_axis: str, page_offset: Any, n_chunk: int,
) -> Tuple[Any, Any, Any]:
    s_eff, p_eff = int(pt_sub.shape[0]), int(pt_sub.shape[1])
    pt, kvh, d = int(qk_p.shape[1]), int(qk_p.shape[2]), int(qk_p.shape[3])
    n_sub = s_eff * p_eff
    pt_flat = pt_sub.reshape(n_sub).astype(jnp.int32)
    rk_lo = jnp.asarray(rank, jnp.int32) * jnp.int32(blocks_per_rank)
    rk_hi = rk_lo + jnp.int32(blocks_per_rank)

    ord_flat = jnp.arange(n_sub, dtype=jnp.int32)
    rel_flat = ord_flat - jnp.asarray(page_offset, jnp.int32)
    in_chunk = (rel_flat >= jnp.int32(0)) & (rel_flat < jnp.int32(n_chunk))
    mine = in_chunk & (pt_flat >= rk_lo) & (pt_flat < rk_hi)

    loc_src = jnp.where(mine, pt_flat - rk_lo, jnp.int32(0))
    dst = jnp.where(mine, rel_flat, jnp.int32(n_chunk))
    k_loc = jnp.zeros((n_chunk + 1, pt, kvh, d), jnp.bfloat16).at[dst].set(
        jnp.asarray(qk_p[loc_src], jnp.bfloat16), mode="drop"
    )[:n_chunk]
    v_loc = jnp.zeros((n_chunk + 1, pt, kvh, d), jnp.bfloat16).at[dst].set(
        jnp.asarray(qv_p[loc_src], jnp.bfloat16), mode="drop"
    )[:n_chunk]
    k_all = lax.psum(k_loc, ring_axis)
    v_all = lax.psum(v_loc, ring_axis)
    has_pg = in_chunk & (pt_flat >= jnp.int32(0))
    pt_map = jnp.where(has_pg, rel_flat, jnp.int32(-1)).reshape(s_eff, p_eff)
    return k_all, v_all, pt_map


def gather_pages_psum(
    jnp: Any, lax: Any, qk_p: Any, qv_p: Any, pt_sub: Any, kvl_sub: Any, *,
    rank: Any, blocks_per_rank: int, ring_axis: str, ring_size: int, pt: int,
) -> Tuple[Any, Any, Any]:
    """All-gather active QSA pages across CP ranks into a unified flat page buffer."""
    del kvl_sub, ring_size, pt
    n_sub = int(pt_sub.shape[0]) * int(pt_sub.shape[1])
    return _gather_page_range(
        jnp, lax, qk_p, qv_p, pt_sub,
        rank=rank, blocks_per_rank=blocks_per_rank, ring_axis=ring_axis,
        page_offset=jnp.int32(0), n_chunk=n_sub,
    )


def pipelined_cp_gather_attend(
    jnp: Any, lax: Any, attend_local_fn: Any, merge_fn: Any,
    q_cur: Any, sel: Any, pos: Any, seq: Any, val: Any, qk_p: Any, qv_p: Any,
    pt_sub: Any, kvl_sub: Any, *,
    rank: Any, blocks_per_rank: int, ring_axis: str, ring_size: int, pt: int,
    init_o: Any, init_lse: Any, n_chunks: int = 2,
) -> Tuple[Any, Any]:
    """Pipeline chunked CP page psum gather with QSA attention compute via ``lax.fori_loop``."""
    s_eff, p_eff = int(pt_sub.shape[0]), int(pt_sub.shape[1])
    n_sub = s_eff * p_eff
    k = max(1, int(n_chunks))
    if int(ring_size) <= 1 or n_sub < k or (n_sub % k) != 0:
        k_sub, v_sub, pt_map = gather_pages_psum(
            jnp, lax, qk_p, qv_p, pt_sub, kvl_sub,
            rank=rank, blocks_per_rank=blocks_per_rank, ring_axis=ring_axis, ring_size=ring_size, pt=pt,
        )
        return attend_local_fn(q_cur, sel, pos, seq, val, rank, pt_map, kvl_sub, k_sub, v_sub, n_sub, jnp.int32(0))

    c_len = n_sub // k
    pt_sub_i32 = pt_sub.astype(jnp.int32)
    zero_rk = jnp.int32(0)

    def _step(c_idx: Any, carry: Tuple[Any, Any]) -> Tuple[Any, Any]:
        oa, la = carry
        k_ch, v_ch, pt_ch = _gather_page_range(
            jnp, lax, qk_p, qv_p, pt_sub_i32,
            rank=rank, blocks_per_rank=blocks_per_rank, ring_axis=ring_axis,
            page_offset=jnp.asarray(c_idx, jnp.int32) * jnp.int32(c_len), n_chunk=c_len,
        )
        so, sl = attend_local_fn(q_cur, sel, pos, seq, val, rank, pt_ch, kvl_sub, k_ch, v_ch, c_len, zero_rk)
        return merge_fn(jnp, oa, la, so, sl)

    return lax.fori_loop(0, k, _step, (init_o, init_lse))


def pipelined_cp_ring_attend(
    jnp: Any, lax: Any, attend_local_fn: Any, merge_fn: Any,
    q_cur: Any, sel: Any, pos: Any, seq: Any, val: Any, qk_p: Any, qv_p: Any,
    pt_sub: Any, kvl_sub: Any, *,
    rank: Any, blocks_per_rank: int, ring_axis: str, ring_size: int, pt: int,
    init_o: Any, init_lse: Any,
) -> Tuple[Any, Any]:
    """Pipeline decoupled ring Q+lse transport with local QSA sparse attention across CP ranks."""
    r_sz = int(ring_size)
    s_eff, p_eff = int(pt_sub.shape[0]), int(pt_sub.shape[1])
    n_live_sub = (kvl_sub.astype(jnp.int32) + jnp.int32(pt - 1)) // jnp.int32(pt)
    rk = jnp.asarray(rank, jnp.int32)
    rank_start = rk * jnp.int32(blocks_per_rank)
    rank_end = rank_start + jnp.int32(blocks_per_rank)
    p_ar = jnp.arange(p_eff, dtype=jnp.int32)[None, :]
    live_pg_per_seq = jnp.any((pt_sub >= rank_start) & (pt_sub < rank_end) & (p_ar < n_live_sub[:, None]), axis=1)
    perm = [(i, (i + 1) % r_sz) for i in range(r_sz)]

    def _attend_one(qc: Any, sc: Any, pc: Any, sqc: Any, vc: Any, ork: Any, oa: Any, la: Any) -> Tuple[Any, Any]:
        active = jnp.any(vc & live_pg_per_seq[jnp.clip(sqc, 0, max(1, s_eff) - 1)])

        def _do(_: Any) -> Tuple[Any, Any]:
            so, sl = attend_local_fn(qc, sc, pc, sqc, vc, ork, pt_sub, kvl_sub, qk_p, qv_p, blocks_per_rank, rk)
            return merge_fn(jnp, oa, la, so, sl)

        return lax.cond(active, _do, lambda _: (oa, la), None)

    q_send = (q_cur, sel, pos, seq, val, rk, init_o, init_lse)
    if r_sz <= 1:
        return _attend_one(*q_send)

    # Overlap step 0 local compute with step 1 query/metadata ppermute, then loop remaining r_sz - 1 hops.
    q_next = lax.ppermute(q_send[:6], ring_axis, perm)
    o0, l0 = _attend_one(*q_send)
    o_pass0, l_pass0 = lax.ppermute((o0, l0), ring_axis, perm)

    def _ring_body(step_idx: Any, carry: Tuple[Any, ...]) -> Tuple[Any, ...]:
        del step_idx
        qc, sc, pc, sqc, vc, ork, oa, la = carry
        nxt_q = lax.ppermute((qc, sc, pc, sqc, vc, ork), ring_axis, perm)
        no, nl = _attend_one(qc, sc, pc, sqc, vc, ork, oa, la)
        no_p, nl_p = lax.ppermute((no, nl), ring_axis, perm)
        return nxt_q + (no_p, nl_p)

    end_carry = lax.fori_loop(0, r_sz - 1, _ring_body, q_next + (o_pass0, l_pass0))
    return end_carry[6], end_carry[7]


__all__ = [
    "choose_attn_comm",
    "gather_pages_psum",
    "pipelined_cp_gather_attend",
    "pipelined_cp_ring_attend",
]
