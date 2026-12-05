# -*- coding: utf-8 -*-
"""Generic MLA/DSA CP KV pool writers, unzigzag helpers, and overlapped exchange + attention."""
from __future__ import annotations

from typing import Any, Optional, Protocol, Tuple, runtime_checkable

from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.weights import spec_bind as sbind

__all__ = [
    "CpOverlapKvWriter",
    "DEFAULT_PAGE_SIZE",
    "DefaultCpKvWriter",
    "ICpKvWriter",
    "OOB_PAGE",
    "SparseCoreCpKvWriter",
    "cp_dsa_attend",
    "cp_overlap_write_and_attend",
    "cp_single_launch_dsa_attend",
    "cp_slice_meta",
    "flat_write_dst",
    "resolve_cp_kv_writer",
    "unzigzag_cp_inverse",
    "write_idx_kv_jax",
    "write_mla_kv_jax",
    "zigzag_cp_perm",
]

OOB_PAGE = -1
DEFAULT_PAGE_SIZE = mla_dsa.DEFAULT_MLA_PAGE_SIZE


@runtime_checkable
class ICpKvWriter(Protocol):
    def write(
        self,
        k_n_f8: Any,
        k_r_f8: Any,
        idx_rows: Optional[Any],
        tok_pos: Any,
        tok_seq: Any,
        tok_valid: Any,
        pools: Tuple[Any, Any, Optional[Any]],
        meta: Any,
        *,
        cp_axis: Optional[str],
        cp_size: int,
        zigzag: bool,
        dsa: Any,
        kv_axis: Optional[str] = None,
        ppr: int = 0,
    ) -> Tuple[Any, Any, Optional[Any]]: ...


def _eff_sm_scale(sm_scale: Optional[float], geom: Any) -> float:
    if sm_scale is not None:
        return float(sm_scale)
    if geom is not None:
        return float(geom.mla_sm_scale)
    raise ValueError("either sm_scale or geom must be supplied")


def flat_write_dst(
    n_pg: int,
    ps: int,
    pos: Any,
    seq_id: Any,
    valid: Any,
    bt: Any,
    kv_lo: Any,
    ppr: Optional[int],
    jnp: Any,
) -> Any:
    """Compute flat `[n_pg * ps]` write slot or sentinel `n_pg * ps` for dropped/out-of-shard writes."""
    raw_pg = bt[seq_id, jnp.clip(pos // ps, 0, int(bt.shape[1]) - 1)]
    rel_pg = raw_pg - kv_lo
    return jnp.where(
        valid & (raw_pg >= kv_lo) & (raw_pg < kv_lo + (n_pg if ppr is None else int(ppr))) & (rel_pg >= 0) & (rel_pg < n_pg),
        rel_pg * ps + jnp.clip(pos % ps, 0, ps - 1),
        jnp.int32(n_pg * ps),
    )


def write_mla_kv_jax(
    c_n: Any,
    c_r: Any,
    k_n: Any,
    k_r: Any,
    pos: Any,
    seq_id: Any,
    valid: Any,
    bt: Any,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    kv_lo: Any = 0,
    ppr: Optional[int] = None,
) -> Tuple[Any, Any]:
    """Pack and scatter FP8 MLA nope + rope tokens into packed uint32 cache pages."""
    jax, lax, jnp = sbind.require_worker_jax()
    n_pg, ps, t_n = int(c_n.shape[0]), int(page_size), int(k_n.shape[0])
    dst = flat_write_dst(n_pg, ps, pos, seq_id, valid, bt, kv_lo, ppr, jnp)
    n_u32 = lax.bitcast_convert_type(lax.bitcast_convert_type(k_n, jnp.uint8).reshape(t_n, 4, 128).swapaxes(-1, -2), jnp.uint32)
    r_u8 = lax.bitcast_convert_type(k_r, jnp.uint8)
    r_u32 = lax.bitcast_convert_type(
        jnp.concatenate([r_u8, jnp.zeros((t_n, 128 - int(r_u8.shape[1])), jnp.uint8)], axis=-1).reshape(t_n, 4, 32).swapaxes(-1, -2),
        jnp.uint32,
    )
    return (
        c_n.reshape(n_pg * ps, 128).at[dst].set(n_u32, mode="drop").reshape(c_n.shape),
        c_r.reshape(n_pg * ps, 32).at[dst].set(r_u32, mode="drop").reshape(c_r.shape),
    )


def write_idx_kv_jax(
    c_idx: Any,
    k_rows: Any,
    pos: Any,
    seq_id: Any,
    valid: Any,
    bt: Any,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    kv_lo: Any = 0,
    ppr: Optional[int] = None,
) -> Any:
    """Scatter quantized DSA indexer rows into packed indexer cache pages."""
    _, _, jnp = sbind.require_worker_jax()
    n_pg, ps, w = int(c_idx.shape[0]), int(page_size), int(c_idx.shape[-1])
    dst = flat_write_dst(n_pg, ps, pos, seq_id, valid, bt, kv_lo, ppr, jnp)
    return c_idx.reshape(n_pg * ps, w).at[dst].set(k_rows, mode="drop").reshape(c_idx.shape)


def cp_slice_meta(
    pos_c: Any,
    seq_c: Any,
    val_c: Any,
    seq_lens: Any,
    cu_q_lens: Any,
    dist: Any,
    bt_u: Any,
    s_b: int,
    c_len: int,
    jnp: Any,
) -> Tuple[Any, Any, Any, Any]:
    """Slice contiguous global step metadata onto one CP chunk span."""
    i32, ar_s = jnp.int32, jnp.arange(s_b, dtype=jnp.int32)
    s0 = jnp.clip(seq_c[0].astype(i32), 0, s_b - 1)
    g_start = jnp.where(val_c[0], pos_c[0].astype(i32) - seq_lens[s0].astype(i32) + cu_q_lens[s0 + 1].astype(i32), i32(0))
    g_end = g_start + i32(c_len)
    q_s, q_e = cu_q_lens[:-1].astype(i32), cu_q_lens[1:].astype(i32)
    lo_s, hi_s = jnp.clip(q_s, g_start, g_end), jnp.clip(q_e, g_start, g_end)
    ql_s = jnp.maximum(i32(0), hi_s - lo_s)
    has_s = val_c[0] & (ql_s > 0) & (ar_s < dist[2].astype(i32))
    eff_sl = jnp.where(has_s, seq_lens.astype(i32) - (q_e - hi_s), i32(0))
    n_act = jnp.sum(has_s.astype(i32))
    s_first = jnp.where(n_act > 0, jnp.argmax(has_s.astype(i32)), i32(0))
    shift = jnp.minimum(s_first + ar_s, i32(s_b - 1))
    sl_c = jnp.where(ar_s < n_act, eff_sl[shift], i32(0))
    ql_c = jnp.where(ar_s < n_act, ql_s[shift], i32(0))
    cu_c = jnp.concatenate([jnp.zeros((1,), i32), jnp.cumsum(ql_c, dtype=i32)])
    return sl_c, cu_c, bt_u[shift].reshape(-1), jnp.stack([i32(0), i32(0), n_act]).astype(i32)


def cp_dsa_attend(
    q_abs: Any,
    q_rp: Any,
    idx_trip: Optional[Tuple[Any, Any, Any]],
    topk_buf: Any,
    mn_u: Any,
    mr_u: Any,
    ix_u: Optional[Any],
    bt_u: Any,
    seq_lens: Any,
    cu_q_lens: Any,
    dist: Any,
    tok_pos: Any,
    tok_seq: Any,
    tok_valid: Any,
    *,
    s_b: int,
    dsa: Any,
    sm_scale: Optional[float] = None,
    geom: Any = None,
    k_scale: float,
    split_halves: bool,
) -> Tuple[Any, Any]:
    """Run local DSA streamindex + MLA attention, splitting zigzag halves when requested."""
    _, lax, jnp = sbind.require_worker_jax()
    t_loc = int(q_abs.shape[0])
    scale_f = _eff_sm_scale(sm_scale, geom)

    def _run_one(qa_c: Any, qr_c: Any, iq_c: Optional[Any], iw_c: Optional[Any], tk_c: Any, pos_c: Any, seq_c: Any, val_c: Any) -> Tuple[Any, Any]:
        sl_c, cu_c, pi_c, d_c = cp_slice_meta(pos_c, seq_c, val_c, seq_lens, cu_q_lens, dist, bt_u, s_b, int(qa_c.shape[0]), jnp)

        def _do(_: Any) -> Tuple[Any, Any]:
            ntk = dsa.streamindex_topk(iq_c, iw_c, ix_u, sl_c, pi_c, cu_c, d_c) if (iq_c is not None and iw_c is not None and ix_u is not None) else tk_c
            ao = dsa.mla_attention(qa_c, qr_c, mn_u, mr_u, ntk, pi_c, cu_c, d_c, sm_scale=scale_f, k_scale=k_scale, seq_lens=sl_c).astype(qa_c.dtype)
            return jnp.where(val_c[:, None, None], ao, jnp.zeros_like(qa_c)), ntk

        return lax.cond(jnp.any(val_c), _do, lambda _: (jnp.zeros_like(qa_c), tk_c), None)

    iq_q, iw_f = (idx_trip[0], idx_trip[1]) if idx_trip is not None else (None, None)
    if not split_halves:
        return _run_one(q_abs, q_rp, iq_q, iw_f, topk_buf, tok_pos, tok_seq, tok_valid)
    h = t_loc // 2
    ao0, tk0 = _run_one(q_abs[:h], q_rp[:h], None if iq_q is None else iq_q[:h], None if iw_f is None else iw_f[:h], topk_buf[:h], tok_pos[:h], tok_seq[:h], tok_valid[:h])
    ao1, tk1 = _run_one(q_abs[h:], q_rp[h:], None if iq_q is None else iq_q[h:], None if iw_f is None else iw_f[h:], topk_buf[h:], tok_pos[h:], tok_seq[h:], tok_valid[h:])
    return jnp.concatenate([ao0, ao1], axis=0), jnp.concatenate([tk0, tk1], axis=0)


def zigzag_cp_perm(total_tokens: int, cp_size: int) -> Any:
    """Return permutation mapping sequential ``[0..T-1]`` to zigzag CP rank order."""
    import numpy as np

    cp = max(1, int(cp_size))
    tot = int(total_tokens)
    if cp <= 1 or tot == 0 or (tot % (2 * cp)) != 0:
        return np.arange(tot, dtype=np.int32)
    chunk = tot // (2 * cp)
    idx = np.arange(tot, dtype=np.int32).reshape(2 * cp, chunk)
    parts = [np.concatenate([idx[r], idx[2 * cp - 1 - r]], axis=0) for r in range(cp)]
    return np.concatenate(parts, axis=0)


def unzigzag_cp_inverse(arr: Any, cp_size: int) -> Any:
    """Reorder CP zigzag-packed ``[cp, 2, c, ...]`` array back into sequential order."""
    cp = max(1, int(cp_size))
    if cp <= 1:
        return arr
    return mla_dsa.unzigzag_cp(arr, cp)


def _write_sc_replicated_cp(
    all_kn_seq: Any,
    all_kr_seq: Any,
    all_idx_seq: Optional[Any],
    pools: Tuple[Any, Any, Optional[Any]],
    meta: Any,
    *,
    dsa: Any,
) -> Tuple[Any, Any, Optional[Any]]:
    mla_n, mla_r, idx_p = pools
    new_mn, new_mr = dsa.mla_kv_update(
        all_kn_seq, all_kr_seq, mla_n, mla_r, meta.seq_lens, meta.page_indices, meta.cu_q_lens, meta.distribution
    )
    new_idx = idx_p
    if all_idx_seq is not None and idx_p is not None:
        new_idx = dsa.kv_append_indexer(
            idx_p, all_idx_seq, meta.seq_lens, meta.page_indices, meta.cu_q_lens, meta.distribution
        )
    return new_mn, new_mr, new_idx


def _scatter_cp_pools(
    all_kn: Any,
    all_kr: Any,
    all_idx: Optional[Any],
    all_pos: Any,
    all_seq: Any,
    all_val: Any,
    pools: Tuple[Any, Any, Optional[Any]],
    meta: Any,
    *,
    kv_axis: Optional[str],
    ppr: int,
    page_size: Optional[int] = None,
) -> Tuple[Any, Any, Optional[Any]]:
    _, lax, jnp = sbind.require_worker_jax()
    mla_n, mla_r, idx_p = pools
    ps = int(mla_n.shape[1]) if page_size is None else int(page_size)
    s_b = int(meta.seq_lens.shape[0])
    bt_full = meta.page_indices.reshape(s_b, int(meta.page_indices.shape[0]) // s_b)
    kv_lo = (lax.axis_index(kv_axis) * jnp.int32(ppr)) if kv_axis is not None else jnp.int32(0)
    eff_ppr = int(ppr) if kv_axis is not None else None
    new_mn, new_mr = write_mla_kv_jax(
        mla_n, mla_r, all_kn, all_kr, all_pos, all_seq, all_val, bt_full, page_size=ps, kv_lo=kv_lo, ppr=eff_ppr
    )
    new_idx = idx_p
    if all_idx is not None and idx_p is not None:
        new_idx = write_idx_kv_jax(
            idx_p, all_idx, all_pos, all_seq, all_val, bt_full, page_size=ps, kv_lo=kv_lo, ppr=eff_ppr
        )
    return new_mn, new_mr, new_idx


class DefaultCpKvWriter:
    """Legacy CP KV writer matching ``all_gather`` + XLA scatter."""

    def write(
        self,
        k_n_f8: Any,
        k_r_f8: Any,
        idx_rows: Optional[Any],
        tok_pos: Any,
        tok_seq: Any,
        tok_valid: Any,
        pools: Tuple[Any, Any, Optional[Any]],
        meta: Any,
        *,
        cp_axis: Optional[str],
        cp_size: int,
        zigzag: bool,
        dsa: Any,
        kv_axis: Optional[str] = None,
        ppr: int = 0,
    ) -> Tuple[Any, Any, Optional[Any]]:
        del zigzag, dsa
        _, lax, _ = sbind.require_worker_jax()
        is_cp = cp_axis is not None and int(cp_size) > 1
        ag = (lambda a: lax.all_gather(a, cp_axis, axis=0, tiled=True)) if is_cp else (lambda a: a)
        return _scatter_cp_pools(
            ag(k_n_f8), ag(k_r_f8), (ag(idx_rows) if idx_rows is not None else None),
            ag(tok_pos), ag(tok_seq), ag(tok_valid), pools, meta, kv_axis=kv_axis, ppr=ppr,
        )


class SparseCoreCpKvWriter:
    """CP KV writer routing replicated-pool writes through SparseCore kernels after unzigzag."""

    def write(
        self,
        k_n_f8: Any,
        k_r_f8: Any,
        idx_rows: Optional[Any],
        tok_pos: Any,
        tok_seq: Any,
        tok_valid: Any,
        pools: Tuple[Any, Any, Optional[Any]],
        meta: Any,
        *,
        cp_axis: Optional[str],
        cp_size: int,
        zigzag: bool,
        dsa: Any,
        kv_axis: Optional[str] = None,
        ppr: int = 0,
    ) -> Tuple[Any, Any, Optional[Any]]:
        _, lax, _ = sbind.require_worker_jax()
        is_cp = cp_axis is not None and int(cp_size) > 1
        ag = (lambda a: lax.all_gather(a, cp_axis, axis=0, tiled=True)) if is_cp else (lambda a: a)
        all_kn, all_kr = ag(k_n_f8), ag(k_r_f8)
        all_idx = ag(idx_rows) if idx_rows is not None else None
        if kv_axis is None:
            if is_cp and zigzag:
                all_kn = unzigzag_cp_inverse(all_kn, cp_size)
                all_kr = unzigzag_cp_inverse(all_kr, cp_size)
                if all_idx is not None:
                    all_idx = unzigzag_cp_inverse(all_idx, cp_size)
            return _write_sc_replicated_cp(all_kn, all_kr, all_idx, pools, meta, dsa=dsa)
        return _scatter_cp_pools(
            all_kn, all_kr, all_idx, ag(tok_pos), ag(tok_seq), ag(tok_valid), pools, meta, kv_axis=kv_axis, ppr=ppr
        )


class CpOverlapKvWriter:
    """Pipelined CP ring-exchange KV writer overlapping ``lax.ppermute`` with local pool scatter."""

    def write(
        self,
        k_n_f8: Any,
        k_r_f8: Any,
        idx_rows: Optional[Any],
        tok_pos: Any,
        tok_seq: Any,
        tok_valid: Any,
        pools: Tuple[Any, Any, Optional[Any]],
        meta: Any,
        *,
        cp_axis: Optional[str],
        cp_size: int,
        zigzag: bool,
        dsa: Any,
        kv_axis: Optional[str] = None,
        ppr: int = 0,
    ) -> Tuple[Any, Any, Optional[Any]]:
        del zigzag, dsa
        cp = max(1, int(cp_size))
        if cp <= 1 or cp_axis is None:
            return _scatter_cp_pools(k_n_f8, k_r_f8, idx_rows, tok_pos, tok_seq, tok_valid, pools, meta, kv_axis=kv_axis, ppr=ppr)
        _, lax, _ = sbind.require_worker_jax()
        perm = [(i, (i + 1) % cp) for i in range(cp)]
        cur_pkt = (k_n_f8, k_r_f8, idx_rows, tok_pos, tok_seq, tok_valid)
        cur_pools = pools
        for hop in range(cp):
            next_pkt = lax.ppermute(cur_pkt, cp_axis, perm) if (hop + 1 < cp) else cur_pkt
            cur_pools = _scatter_cp_pools(
                cur_pkt[0], cur_pkt[1], cur_pkt[2], cur_pkt[3], cur_pkt[4], cur_pkt[5],
                cur_pools, meta, kv_axis=kv_axis, ppr=ppr,
            )
            cur_pkt = next_pkt
        return cur_pools


def resolve_cp_kv_writer(opts: Any) -> ICpKvWriter:
    """Select CP KV writer implementation from prefill optimization options."""
    if opts is not None and bool(opts.cp_overlap):
        return CpOverlapKvWriter()
    if opts is not None and bool(opts.cp_sc_kv_write):
        return SparseCoreCpKvWriter()
    return DefaultCpKvWriter()


def cp_single_launch_dsa_attend(
    q_abs: Any,
    q_rp: Any,
    idx_trip: Optional[Tuple[Any, Any, Any]],
    topk_buf: Any,
    mn_u: Any,
    mr_u: Any,
    ix_u: Optional[Any],
    bt_u: Any,
    seq_lens: Any,
    cu_q_lens: Any,
    dist: Any,
    tok_pos: Any,
    tok_seq: Any,
    tok_valid: Any,
    *,
    s_b: int,
    dsa: Any,
    sm_scale: Optional[float] = None,
    geom: Any = None,
    k_scale: float,
) -> Tuple[Any, Any]:
    """Pack zigzag halves as two contiguous pseudo-seq groups and run ONE DSA launch."""
    _, lax, jnp = sbind.require_worker_jax()
    scale_f = _eff_sm_scale(sm_scale, geom)
    t_loc = int(q_abs.shape[0])
    if t_loc < 2 or (t_loc % 2) != 0:
        return cp_dsa_attend(
            q_abs, q_rp, idx_trip, topk_buf, mn_u, mr_u, ix_u, bt_u, seq_lens, cu_q_lens, dist, tok_pos, tok_seq, tok_valid,
            s_b=s_b, dsa=dsa, sm_scale=scale_f, k_scale=k_scale, split_halves=False,
        )
    h = t_loc // 2
    sl0, cu0, pi0, d0 = cp_slice_meta(tok_pos[:h], tok_seq[:h], tok_valid[:h], seq_lens, cu_q_lens, dist, bt_u, s_b, h, jnp)
    sl1, cu1, pi1, d1 = cp_slice_meta(tok_pos[h:], tok_seq[h:], tok_valid[h:], seq_lens, cu_q_lens, dist, bt_u, s_b, h, jnp)
    na0, na1 = d0[2], d1[2]
    nt0 = cu0[na0]
    iq_q, iw_f = (idx_trip[0], idx_trip[1]) if idx_trip is not None else (None, None)

    def _run_merged(_: Any) -> Tuple[Any, Any]:
        i32 = jnp.int32
        p_b, sb2 = int(bt_u.shape[1]), 2 * int(s_b)
        ar = jnp.arange(sb2, dtype=i32)
        pi0_2d, pi1_2d = pi0.reshape(s_b, p_b), pi1.reshape(s_b, p_b)
        sl_m = jnp.where(ar < na0, sl0[jnp.minimum(ar, i32(s_b - 1))], sl1[jnp.minimum(jnp.maximum(i32(0), ar - na0), i32(s_b - 1))])
        ql0, ql1 = cu0[1:] - cu0[:-1], cu1[1:] - cu1[:-1]
        ql_raw = jnp.where(ar < na0, ql0[jnp.minimum(ar, i32(s_b - 1))], ql1[jnp.minimum(jnp.maximum(i32(0), ar - na0), i32(s_b - 1))])
        ql_m = jnp.where(ar < (na0 + na1), ql_raw, i32(0))
        cu_m = jnp.concatenate([jnp.zeros((1,), i32), jnp.cumsum(ql_m, dtype=i32)])
        pi_m = jnp.where((ar < na0)[:, None], pi0_2d[jnp.minimum(ar, i32(s_b - 1))], pi1_2d[jnp.minimum(jnp.maximum(i32(0), ar - na0), i32(s_b - 1))])
        pi_m = jnp.where((ar < (na0 + na1))[:, None], pi_m, i32(OOB_PAGE)).reshape(-1)
        d_m = jnp.stack([i32(0), i32(0), na0 + na1]).astype(i32)

        ar_t = jnp.arange(t_loc, dtype=i32)
        gather_ix = jnp.where(ar_t < nt0, ar_t, jnp.minimum(i32(t_loc - 1), h + (ar_t - nt0)))
        qa_p, qr_p = q_abs[gather_ix], q_rp[gather_ix]
        iq_p = None if iq_q is None else iq_q[gather_ix]
        iw_p = None if iw_f is None else iw_f[gather_ix]

        ntk_p = (
            dsa.streamindex_topk(iq_p, iw_p, ix_u, sl_m, pi_m, cu_m, d_m)
            if (iq_p is not None and iw_p is not None and ix_u is not None)
            else topk_buf[gather_ix]
        )
        ao_p = dsa.mla_attention(qa_p, qr_p, mn_u, mr_u, ntk_p, pi_m, cu_m, d_m, sm_scale=scale_f, k_scale=k_scale, seq_lens=sl_m).astype(q_abs.dtype)

        unpack_ix = jnp.minimum(jnp.where(ar_t < h, jnp.minimum(ar_t, nt0), nt0 + jnp.maximum(i32(0), ar_t - h)), i32(t_loc - 1))
        return jnp.where(tok_valid[:, None, None], ao_p[unpack_ix], jnp.zeros_like(q_abs)), jnp.where(tok_valid[:, None], ntk_p[unpack_ix], topk_buf)

    return lax.cond(jnp.any(tok_valid), _run_merged, lambda _: (jnp.zeros_like(q_abs), topk_buf), None)


def _cp_chunk_ring_pool_overlap(
    q_abs: Any,
    q_rp: Any,
    idx_trip: Optional[Tuple[Any, Any, Any]],
    topk_buf: Any,
    g_in: Tuple[Any, ...],
    bt_full: Any,
    seq_lens: Any,
    cu_q_lens: Any,
    dist: Any,
    tok_pos: Any,
    tok_seq: Any,
    tok_valid: Any,
    *,
    s_b: int,
    dsa: Any,
    sm_scale: float,
    k_scale: float,
    kv_axis: str,
    ppr: int,
    single_launch: bool,
) -> Tuple[Any, Any]:
    """Overlap Q-chunk attention compute with page-sharded KV gather across split halves."""
    _, _, jnp = sbind.require_worker_jax()
    t_loc = int(q_abs.shape[0])
    if t_loc < 2 or (t_loc % 2) != 0 or single_launch:
        def _consume_one(c_pools: Tuple[Any, ...], c_bt: Any) -> Tuple[Any, Any]:
            bt_u = jnp.where(c_bt >= 0, c_bt, jnp.int32(OOB_PAGE))
            fn = cp_single_launch_dsa_attend if single_launch else (lambda *a, **kw: cp_dsa_attend(*a, split_halves=True, **kw))
            return fn(
                q_abs, q_rp, idx_trip, topk_buf, c_pools[0], c_pools[1], (None if idx_trip is None else c_pools[2]),
                bt_u, seq_lens, cu_q_lens, dist, tok_pos, tok_seq, tok_valid, s_b=s_b, dsa=dsa, sm_scale=sm_scale, k_scale=k_scale,
            )

        return mla_dsa.mla_cp_gather_kv_group(g_in, page_indices=bt_full, kv_axis=kv_axis, ppr=ppr, consume_fn=_consume_one)

    h = t_loc // 2
    iq_q, iw_f = (idx_trip[0], idx_trip[1]) if idx_trip is not None else (None, None)

    def _consume_halves(c_pools: Tuple[Any, ...], c_bt: Any) -> Tuple[Any, Any]:
        bt_u = jnp.where(c_bt >= 0, c_bt, jnp.int32(OOB_PAGE))
        idx0 = None if idx_trip is None else (iq_q[:h], iw_f[:h], idx_trip[2])
        idx1 = None if idx_trip is None else (iq_q[h:], iw_f[h:], idx_trip[2])
        ao0, tk0 = cp_dsa_attend(
            q_abs[:h], q_rp[:h], idx0, topk_buf[:h], c_pools[0], c_pools[1], (None if idx_trip is None else c_pools[2]),
            bt_u, seq_lens, cu_q_lens, dist, tok_pos[:h], tok_seq[:h], tok_valid[:h],
            s_b=s_b, dsa=dsa, sm_scale=sm_scale, k_scale=k_scale, split_halves=False,
        )
        ao1, tk1 = cp_dsa_attend(
            q_abs[h:], q_rp[h:], idx1, topk_buf[h:], c_pools[0], c_pools[1], (None if idx_trip is None else c_pools[2]),
            bt_u, seq_lens, cu_q_lens, dist, tok_pos[h:], tok_seq[h:], tok_valid[h:],
            s_b=s_b, dsa=dsa, sm_scale=sm_scale, k_scale=k_scale, split_halves=False,
        )
        return jnp.concatenate([ao0, ao1], axis=0), jnp.concatenate([tk0, tk1], axis=0)

    return mla_dsa.mla_cp_gather_kv_group(g_in, page_indices=bt_full, kv_axis=kv_axis, ppr=ppr, consume_fn=_consume_halves)


def cp_overlap_write_and_attend(
    q_abs: Any,
    q_rp: Any,
    idx_trip: Optional[Tuple[Any, Any, Any]],
    k_n_f8: Any,
    k_r_f8: Any,
    pools: Tuple[Any, Any, Optional[Any]],
    topk_buf: Any,
    meta: Any,
    tok_pos: Any,
    tok_seq: Any,
    tok_valid: Any,
    *,
    s_b: int,
    dsa: Any,
    sm_scale: Optional[float] = None,
    geom: Any = None,
    k_scale: float,
    cp_axis: Optional[str],
    cp_size: int,
    kv_axis: Optional[str],
    ppr: int,
    zigzag: bool,
    opts: Any,
) -> Tuple[Any, Any, Any, Optional[Any], Any]:
    """Execute CP KV exchange/write and DSA attention honoring prefill options."""
    _, _, jnp = sbind.require_worker_jax()
    scale_f = _eff_sm_scale(sm_scale, geom)
    writer = resolve_cp_kv_writer(opts)
    idx_rows = None if idx_trip is None else idx_trip[2]
    new_mn, new_mr, new_idx_p = writer.write(
        k_n_f8, k_r_f8, idx_rows, tok_pos, tok_seq, tok_valid, pools, meta,
        cp_axis=cp_axis, cp_size=cp_size, zigzag=zigzag, dsa=dsa, kv_axis=kv_axis, ppr=ppr,
    )
    t_loc = int(q_abs.shape[0])
    is_cp = cp_axis is not None and int(cp_size) > 1
    split_h = bool(is_cp and zigzag and t_loc >= 2 and (t_loc % 2) == 0)
    single_l = bool(split_h and opts is not None and bool(opts.cp_single_launch))
    bt_full = meta.page_indices.reshape(s_b, int(meta.page_indices.shape[0]) // s_b)
    if kv_axis is not None:
        g_in = (new_mn, new_mr, new_idx_p) if idx_trip is not None else (new_mn, new_mr)
        if opts is not None and bool(opts.cp_overlap):
            attn_out, new_tk = _cp_chunk_ring_pool_overlap(
                q_abs, q_rp, idx_trip, topk_buf, g_in, bt_full, meta.seq_lens, meta.cu_q_lens, meta.distribution,
                tok_pos, tok_seq, tok_valid, s_b=s_b, dsa=dsa, sm_scale=scale_f, k_scale=k_scale,
                kv_axis=kv_axis, ppr=ppr, single_launch=single_l,
            )
        else:
            def _consume_cp(c_pools: Tuple[Any, ...], c_bt: Any) -> Tuple[Any, Any]:
                bt_u = jnp.where(c_bt >= 0, c_bt, jnp.int32(OOB_PAGE))
                if single_l:
                    return cp_single_launch_dsa_attend(
                        q_abs, q_rp, idx_trip, topk_buf, c_pools[0], c_pools[1],
                        (None if idx_trip is None else c_pools[2]), bt_u, meta.seq_lens, meta.cu_q_lens,
                        meta.distribution, tok_pos, tok_seq, tok_valid, s_b=s_b, dsa=dsa, sm_scale=scale_f, k_scale=k_scale,
                    )
                return cp_dsa_attend(
                    q_abs, q_rp, idx_trip, topk_buf, c_pools[0], c_pools[1],
                    (None if idx_trip is None else c_pools[2]), bt_u, meta.seq_lens, meta.cu_q_lens,
                    meta.distribution, tok_pos, tok_seq, tok_valid, s_b=s_b, dsa=dsa, sm_scale=scale_f, k_scale=k_scale,
                    split_halves=split_h,
                )

            attn_out, new_tk = mla_dsa.mla_cp_gather_kv_group(g_in, page_indices=bt_full, kv_axis=kv_axis, ppr=ppr, consume_fn=_consume_cp)
    elif single_l:
        attn_out, new_tk = cp_single_launch_dsa_attend(
            q_abs, q_rp, idx_trip, topk_buf, new_mn, new_mr, new_idx_p, bt_full,
            meta.seq_lens, meta.cu_q_lens, meta.distribution, tok_pos, tok_seq, tok_valid,
            s_b=s_b, dsa=dsa, sm_scale=scale_f, k_scale=k_scale,
        )
    else:
        attn_out, new_tk = cp_dsa_attend(
            q_abs, q_rp, idx_trip, topk_buf, new_mn, new_mr, new_idx_p, bt_full,
            meta.seq_lens, meta.cu_q_lens, meta.distribution, tok_pos, tok_seq, tok_valid,
            s_b=s_b, dsa=dsa, sm_scale=scale_f, k_scale=k_scale, split_halves=split_h,
        )
    return attn_out, new_mn, new_mr, new_idx_p, new_tk
