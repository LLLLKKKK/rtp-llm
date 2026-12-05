# -*- coding: utf-8 -*-
"""DP+EP decode pool merge strategies: legacy full-pool AR, O(b_loc) write-set AG, and zero-comm owner_local."""
from __future__ import annotations

from typing import Any, Optional, Protocol, Tuple

from .rs_layout import _RS_AXIS


def merge_dp_pool(lax: Any, jnp: Any, n: int, po: Any, pn: Any, guard_slot0: bool) -> Any:
    """Legacy full-pool DP delta sum across ``_RS_AXIS`` with optional slot-0 guard."""
    if guard_slot0:
        pn = pn.at[0].set(po[0])
    if n <= 1:
        return pn
    if pn.dtype == jnp.float8_e4m3fn:
        d_i32 = (lax.bitcast_convert_type(po, jnp.uint8) ^ lax.bitcast_convert_type(pn, jnp.uint8)).astype(jnp.int32)
        m_u8 = lax.psum(d_i32, _RS_AXIS).astype(jnp.uint8)
        return lax.bitcast_convert_type(lax.bitcast_convert_type(po, jnp.uint8) ^ m_u8, pn.dtype)
    return lax.psum(pn - po, _RS_AXIS) + po


def _slice_out(lax: Any, jnp: Any, r: Any, n: int, sharded_pool: bool, arr: Any) -> Any:
    if not sharded_pool:
        return arr
    loc = int(arr.shape[0]) // int(n)
    return lax.dynamic_slice_in_dim(arr, r * jnp.int32(loc), loc, axis=0)


def _pad_owner_state_0(jnp: Any, arr: Any) -> Any:
    """Prepend one scratch zero slot row so local slots 0..S-1 shift to indices 1..S (row 0 = pad)."""
    return jnp.concatenate([jnp.zeros((1,) + tuple(int(x) for x in arr.shape[1:]), arr.dtype), arr], axis=0)


def _pad_owner_page_tail(jnp: Any, arr: Any) -> Any:
    """Append one scratch zero page so pad/inactive pages scatter harmlessly to index bpr."""
    return jnp.concatenate([arr, jnp.zeros((1,) + tuple(int(x) for x in arr.shape[1:]), arr.dtype)], axis=0)


def _scatter_all_gather(
    lax: Any, jnp: Any, n: int, base: Any, updated: Any,
    flat_idx: Any, flat_mask: Any, oob_idx: int, *, flatten_first2: bool = False,
) -> Any:
    """Gather ONLY ``O(len(flat_idx))`` written rows across DP ranks and scatter into ``base``."""
    safe_r = jnp.where(flat_mask, flat_idx, jnp.int32(0))
    idx_w = jnp.where(flat_mask, flat_idx, jnp.int32(oob_idx))
    if flatten_first2:
        base_f = base.reshape((-1,) + tuple(int(d) for d in base.shape[2:]))
        upd_f = updated.reshape((-1,) + tuple(int(d) for d in updated.shape[2:]))
        vals = upd_f[safe_r]
        if int(n) > 1:
            idx_w = lax.all_gather(idx_w, _RS_AXIS, axis=0, tiled=True)
            vals = lax.all_gather(vals, _RS_AXIS, axis=0, tiled=True)
        return base_f.at[idx_w].set(vals, mode="drop").reshape(base.shape)
    vals = updated[safe_r]
    if int(n) > 1:
        idx_w = lax.all_gather(idx_w, _RS_AXIS, axis=0, tiled=True)
        vals = lax.all_gather(vals, _RS_AXIS, axis=0, tiled=True)
    return base.at[idx_w].set(vals, mode="drop")


class PoolMergeStrategy(Protocol):
    mode: str
    sharded_pool: bool

    def prepare_in(
        self, jax: Any, lax: Any, jnp: Any, n: int, r: Any, grp_st: Any, sig: Tuple[Tuple[bool, bool], ...],
    ) -> Tuple[Any, Tuple[int, ...]]: ...

    def translate_local_indices(
        self, jnp: Any, r: Any, n: int, slots: Any, pages2: Any, pos: Any,
        st_sample: Any, qk_sample: Any, pt: int, *, kv_num_blocks: int, state_slots: int,
    ) -> Tuple[Any, Any, Any, Any]: ...

    def merge_out(
        self, lax: Any, jnp: Any, n: int, r: Any, sig: Tuple[Tuple[bool, bool], ...],
        full_st: Any, fin_st: Any, *, slots: Any, pages2: Any, kvl: Any, tok_rows: Any,
        q_valid: Any, b_loc: int, q: int, pt: int, pb: int, c: int,
    ) -> Any: ...

    def merge_tok0(
        self, lax: Any, jnp: Any, n: int, r: Any,
        t0_init: Any, t0_fin: Any, slots: Any,
    ) -> Any: ...


class LegacyPoolMerge:
    """Default bit-identical full-pool DP delta all-reduce."""

    def __init__(self, *, sharded_pool: bool) -> None:
        self.mode = "legacy"
        self.sharded_pool = bool(sharded_pool)

    def prepare_in(
        self, jax: Any, lax: Any, jnp: Any, n: int, r: Any, grp_st: Any, sig: Tuple[Tuple[bool, bool], ...],
    ) -> Tuple[Any, Tuple[int, ...]]:
        del jax, jnp, n, r, sig
        if self.sharded_pool:
            return tuple(tuple(lax.all_gather(a, _RS_AXIS, axis=0, tiled=True) for a in st_j) for st_j in grp_st), ()
        return grp_st, ()

    def translate_local_indices(
        self, jnp: Any, r: Any, n: int, slots: Any, pages2: Any, pos: Any,
        st_sample: Any, qk_sample: Any, pt: int, *, kv_num_blocks: int, state_slots: int,
    ) -> Tuple[Any, Any, Any, Any]:
        del jnp, r, n, pos, st_sample, qk_sample, pt, kv_num_blocks, state_slots
        return slots, pages2, None, None

    def merge_out(
        self, lax: Any, jnp: Any, n: int, r: Any, sig: Tuple[Tuple[bool, bool], ...],
        full_st: Any, fin_st: Any, *, slots: Any, pages2: Any, kvl: Any, tok_rows: Any,
        q_valid: Any, b_loc: int, q: int, pt: int, pb: int, c: int,
    ) -> Any:
        del slots, pages2, kvl, tok_rows, q_valid, b_loc, q, pt, pb, c
        return tuple(
            tuple(
                _slice_out(lax, jnp, r, n, self.sharded_pool, merge_dp_pool(lax, jnp, n, a0, a1, g0))
                for a0, a1, g0 in zip(st_0, st_1, ((True,) if ple_on else ()) + ((True, True) if gdn_on else (False, False, False, True)))
            )
            for (gdn_on, ple_on), st_0, st_1 in zip(sig, full_st, fin_st)
        )

    def merge_tok0(
        self, lax: Any, jnp: Any, n: int, r: Any,
        t0_init: Any, t0_fin: Any, slots: Any,
    ) -> Any:
        del slots
        return tuple(
            tuple(
                _slice_out(lax, jnp, r, n, self.sharded_pool, merge_dp_pool(lax, jnp, n, a0, a1, True))
                for a0, a1 in zip(t0_0, t0_1)
            )
            for t0_0, t0_1 in zip(t0_init, t0_fin)
        )


class WriteSetPoolMerge:
    """Gather ONLY the O(b_loc * q) written indices/values per rank across DP; eliminates full-pool AR."""

    def __init__(self, *, sharded_pool: bool) -> None:
        self.mode = "write_set"
        self.sharded_pool = bool(sharded_pool)

    def prepare_in(
        self, jax: Any, lax: Any, jnp: Any, n: int, r: Any, grp_st: Any, sig: Tuple[Tuple[bool, bool], ...],
    ) -> Tuple[Any, Tuple[int, ...]]:
        del jax, jnp, n, r, sig
        if self.sharded_pool:
            return tuple(tuple(lax.all_gather(a, _RS_AXIS, axis=0, tiled=True) for a in st_j) for st_j in grp_st), ()
        return grp_st, ()

    def translate_local_indices(
        self, jnp: Any, r: Any, n: int, slots: Any, pages2: Any, pos: Any,
        st_sample: Any, qk_sample: Any, pt: int, *, kv_num_blocks: int, state_slots: int,
    ) -> Tuple[Any, Any, Any, Any]:
        del jnp, r, n, pos, st_sample, qk_sample, pt, kv_num_blocks, state_slots
        return slots, pages2, None, None

    def merge_out(
        self, lax: Any, jnp: Any, n: int, r: Any, sig: Tuple[Tuple[bool, bool], ...],
        full_st: Any, fin_st: Any, *, slots: Any, pages2: Any, kvl: Any, tok_rows: Any,
        q_valid: Any, b_loc: int, q: int, pt: int, pb: int, c: int,
    ) -> Any:
        sl_i32 = slots.astype(jnp.int32)
        sl_ok = sl_i32 > jnp.int32(0)
        b_i, q_i = int(b_loc), int(q)
        ar_bq = jnp.arange(b_i * q_i, dtype=jnp.int32)
        qv_32 = jnp.asarray(q_valid, jnp.int32) if q_valid is not None else jnp.full((b_i,), q_i, jnp.int32)
        tok_seq_ok = sl_ok[ar_bq // q_i] & ((ar_bq % q_i) < qv_32[ar_bq // q_i])
        now = kvl.astype(jnp.int32) + qv_32
        b0, cap = kvl.astype(jnp.int32) // jnp.int32(c), (q_i + int(c) - 1) // int(c)
        bidx = b0[:, None] + jnp.arange(cap, dtype=jnp.int32)[None, :]
        brows = (pages2[jnp.arange(b_i, dtype=jnp.int32)[:, None], bidx // jnp.int32(pb)] * jnp.int32(pb) + (bidx % jnp.int32(pb))).reshape(-1)
        blk_ok = (((bidx * jnp.int32(c) + jnp.int32(c)) <= now[:, None]) & sl_ok[:, None]).reshape(-1)

        merged_groups = []
        for (gdn_on, ple_on), st_0, st_1 in zip(sig, full_st, fin_st):
            out_j = []
            off = 0
            if ple_on:
                ple_n = _scatter_all_gather(lax, jnp, n, st_0[0], st_1[0], sl_i32, sl_ok, int(st_0[0].shape[0]))
                out_j.append(_slice_out(lax, jnp, r, n, self.sharded_pool, ple_n))
                off = 1
            if gdn_on:
                gc_n = _scatter_all_gather(lax, jnp, n, st_0[off], st_1[off], sl_i32, sl_ok, int(st_0[off].shape[0]))
                gr_n = _scatter_all_gather(lax, jnp, n, st_0[off + 1], st_1[off + 1], sl_i32, sl_ok, int(st_0[off + 1].shape[0]))
                out_j.append(_slice_out(lax, jnp, r, n, self.sharded_pool, gc_n))
                out_j.append(_slice_out(lax, jnp, r, n, self.sharded_pool, gr_n))
            else:
                qk_0, qv_0, qi_0, qr_0 = st_0[off], st_0[off + 1], st_0[off + 2], st_0[off + 3]
                qk_1, qv_1, qi_1, qr_1 = st_1[off], st_1[off + 1], st_1[off + 2], st_1[off + 3]
                oob_tok = int(qk_0.shape[0]) * int(pt)
                oob_blk = int(qi_0.shape[0]) * int(pb)
                qk_n = _scatter_all_gather(lax, jnp, n, qk_0, qk_1, tok_rows, tok_seq_ok, oob_tok, flatten_first2=True)
                qv_n = _scatter_all_gather(lax, jnp, n, qv_0, qv_1, tok_rows, tok_seq_ok, oob_tok, flatten_first2=True)
                qi_n = _scatter_all_gather(lax, jnp, n, qi_0, qi_1, brows, blk_ok, oob_blk, flatten_first2=True)
                qr_n = _scatter_all_gather(lax, jnp, n, qr_0, qr_1, sl_i32, sl_ok, int(qr_0.shape[0]))
                out_j.extend([
                    _slice_out(lax, jnp, r, n, self.sharded_pool, x) for x in (qk_n, qv_n, qi_n, qr_n)
                ])
            merged_groups.append(tuple(out_j))
        return tuple(merged_groups)

    def merge_tok0(
        self, lax: Any, jnp: Any, n: int, r: Any,
        t0_init: Any, t0_fin: Any, slots: Any,
    ) -> Any:
        sl_i32 = slots.astype(jnp.int32)
        sl_ok = sl_i32 > jnp.int32(0)
        return tuple(
            tuple(
                _slice_out(lax, jnp, r, n, self.sharded_pool, _scatter_all_gather(lax, jnp, n, a0, a1, sl_i32, sl_ok, int(a0.shape[0])))
                for a0, a1 in zip(t0_0, t0_1)
            )
            for t0_0, t0_1 in zip(t0_init, t0_fin)
        )


class OwnerLocalPoolMerge:
    """Zero-collective pool merge operating directly on rank-local ``P(_RS_AXIS)`` pool slices."""

    def __init__(self) -> None:
        self.mode = "owner_local"
        self.sharded_pool = True

    def prepare_in(
        self, jax: Any, lax: Any, jnp: Any, n: int, r: Any, grp_st: Any, sig: Tuple[Tuple[bool, bool], ...],
    ) -> Tuple[Any, Tuple[int, ...]]:
        del jax, lax, n, r
        out = []
        for (gdn_on, ple_on), st_j in zip(sig, grp_st):
            off = 0
            items = []
            if ple_on:
                items.append(_pad_owner_state_0(jnp, st_j[0]))
                off = 1
            if gdn_on:
                items.append(_pad_owner_state_0(jnp, st_j[off]))
                items.append(_pad_owner_state_0(jnp, st_j[off + 1]))
            else:
                items.append(_pad_owner_page_tail(jnp, st_j[off]))
                items.append(_pad_owner_page_tail(jnp, st_j[off + 1]))
                items.append(_pad_owner_page_tail(jnp, st_j[off + 2]))
                items.append(_pad_owner_state_0(jnp, st_j[off + 3]))
            out.append(tuple(items))
        return tuple(out), ()

    def translate_local_indices(
        self, jnp: Any, r: Any, n: int, slots: Any, pages2: Any, pos: Any,
        st_sample: Any, qk_sample: Any, pt: int, *, kv_num_blocks: int, state_slots: int,
    ) -> Tuple[Any, Any, Any, Any]:
        del st_sample, qk_sample, pt
        slots_pr = int(state_slots) // max(1, int(n))
        blocks_pr = int(kv_num_blocks) // max(1, int(n))
        rk = jnp.asarray(r, jnp.int32)
        sl_base = rk * jnp.int32(slots_pr)
        pg_base = rk * jnp.int32(blocks_pr)
        loc_slots = jnp.where(slots > jnp.int32(0), (slots.astype(jnp.int32) - sl_base) + jnp.int32(1), jnp.int32(0))
        in_rk = (pages2 >= pg_base) & (pages2 < pg_base + jnp.int32(blocks_pr))
        loc_pages2 = jnp.where(in_rk, pages2.astype(jnp.int32) - pg_base, jnp.int32(blocks_pr))
        return loc_slots, loc_pages2, pos, None

    def merge_out(
        self, lax: Any, jnp: Any, n: int, r: Any, sig: Tuple[Tuple[bool, bool], ...],
        full_st: Any, fin_st: Any, *, slots: Any, pages2: Any, kvl: Any, tok_rows: Any,
        q_valid: Any, b_loc: int, q: int, pt: int, pb: int, c: int,
    ) -> Any:
        del lax, n, r, full_st, slots, pages2, kvl, tok_rows, q_valid, b_loc, q, pt, pb, c, jnp
        out = []
        for (gdn_on, ple_on), st_1 in zip(sig, fin_st):
            off = 0
            items = []
            if ple_on:
                items.append(st_1[0][1:])
                off = 1
            if gdn_on:
                items.append(st_1[off][1:])
                items.append(st_1[off + 1][1:])
            else:
                items.append(st_1[off][:-1])
                items.append(st_1[off + 1][:-1])
                items.append(st_1[off + 2][:-1])
                items.append(st_1[off + 3][1:])
            out.append(tuple(items))
        return tuple(out)

    def merge_tok0(
        self, lax: Any, jnp: Any, n: int, r: Any,
        t0_init: Any, t0_fin: Any, slots: Any,
    ) -> Any:
        del lax, jnp, n, r, t0_init, slots
        return tuple(tuple(a[1:] for a in t0_1) for t0_1 in t0_fin)


def make_pool_merge_strategy(mode: str, *, sharded_pool: bool) -> PoolMergeStrategy:
    """Factory creating pool-merge strategy for ``legacy``, ``write_set``, or ``owner_local``."""
    m = str(mode)
    if m == "legacy":
        return LegacyPoolMerge(sharded_pool=sharded_pool)
    if m == "write_set":
        return WriteSetPoolMerge(sharded_pool=sharded_pool)
    if m == "owner_local":
        if not sharded_pool:
            return WriteSetPoolMerge(sharded_pool=False)
        return OwnerLocalPoolMerge()
    raise ValueError(f"Unknown decode_pool_merge={mode!r}")


__all__ = [
    "LegacyPoolMerge",
    "OwnerLocalPoolMerge",
    "PoolMergeStrategy",
    "WriteSetPoolMerge",
    "make_pool_merge_strategy",
    "merge_dp_pool",
]
