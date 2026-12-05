# -*- coding: utf-8 -*-
"""DP rank-aligned sequence & ragged token batch packing for TPU 2-Graph Spec Decode.

Zero top-level JAX imports: pure NumPy / stdlib control-plane packing shared across
Graph 1, CPU async xgrammar bitmasks, Graph 2 rejection sampling, and MTP draft steps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "DpPackPlan", "build_dp_pack_plan", "pack_rows_by_plan",
    "remap_token_indices_by_plan", "unpack_rows_by_plan", "verify_inferred_dp_ranks",
]


@dataclass(frozen=True)
class DpPackPlan:
    """Deterministic mapping from logical batch order to DP-sharded padded slots."""

    dp_size: int
    s_loc: int
    t_loc: int
    s_b: int
    t_b: int
    num_seqs: int
    total_tokens: int
    dp_ranks: Tuple[int, ...]
    rank_seq_indices: List[List[int]]
    seq_dst: Tuple[int, ...]
    tok_dst: Tuple[int, ...]
    packed_q_lens: np.ndarray
    packed_seq_lens: np.ndarray
    packed_cu_q_lens: np.ndarray
    valid_seq_mask: np.ndarray
    valid_tok_mask: np.ndarray


def _as_int(val: Any, name: str) -> int:
    mro = type(val).__mro__
    if bool in mro or (int not in mro and np.integer not in mro):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    return int(val)


def _as_int_list(vals: Sequence[Any], name: str, *, min_val: Optional[int] = None) -> List[int]:
    out: List[int] = []
    for i, v in enumerate(vals):
        iv = _as_int(v, f"{name}[{i}]")
        if min_val is not None and iv < min_val:
            raise ValueError(f"{name}[{i}]={iv} must be >= {min_val}")
        out.append(iv)
    return out


def _pick_dp_bucket(need: int, buckets: Sequence[int], dp_size: int, label: str) -> int:
    if not buckets:
        raise ValueError(f"{label} buckets must be non-empty")
    clean = sorted({_as_int(b, f"{label}_bucket") for b in buckets})
    if any(b <= 0 for b in clean):
        raise ValueError(f"{label} buckets must contain positive integers, got {clean}")
    aligned = [b for b in clean if b % dp_size == 0]
    if not aligned:
        raise ValueError(f"no {label} bucket in {clean} is divisible by dp_size={dp_size}")
    for b in aligned:
        if b >= need:
            return b
    raise ValueError(f"{label} required size {need} exceeds max DP-aligned bucket {aligned[-1]}")


def build_dp_pack_plan(
    dp_ranks: Sequence[int],
    q_lens: Sequence[int],
    seq_lens: Sequence[int],
    *,
    dp_size: int,
    seq_buckets: Sequence[int],
    token_buckets: Optional[Sequence[int]] = None,
    min_seqs_per_rank: int = 1,
    max_tokens_per_rank: Optional[int] = None,
    allow_token_bucket_growth: bool = True,
) -> DpPackPlan:
    """Build a DP-rank-aligned pack plan minimizing sequence & token padding buckets."""
    dp, min_spr = _as_int(dp_size, "dp_size"), _as_int(min_seqs_per_rank, "min_seqs_per_rank")
    if dp < 1 or min_spr < 1:
        raise ValueError(f"dp_size ({dp}) and min_seqs_per_rank ({min_spr}) must be >= 1")
    ranks = _as_int_list(dp_ranks, "dp_ranks")
    q_list, seq_list = _as_int_list(q_lens, "q_lens", min_val=0), _as_int_list(seq_lens, "seq_lens", min_val=0)
    num_seqs = len(ranks)
    if len(q_list) != num_seqs or len(seq_list) != num_seqs:
        raise ValueError(f"length mismatch: dp_ranks={num_seqs}, q_lens={len(q_list)}, seq_lens={len(seq_list)}")
    for s, r in enumerate(ranks):
        if not 0 <= r < dp:
            raise ValueError(f"dp_ranks[{s}]={r} out of range [0, {dp})")

    rank_seq_indices: List[List[int]] = [[s for s in range(num_seqs) if ranks[s] == r] for r in range(dp)]
    max_rank_seqs = max((len(v) for v in rank_seq_indices), default=0)
    max_rank_toks = max((sum(q_list[s] for s in rank_seq_indices[r]) for r in range(dp)), default=0)
    if max_tokens_per_rank is not None:
        max_tpr = _as_int(max_tokens_per_rank, "max_tokens_per_rank")
        if max_tpr < 1:
            raise ValueError(f"max_tokens_per_rank must be >= 1, got {max_tpr}")
        if max_rank_toks > max_tpr:
            raise ValueError(f"max_rank_toks={max_rank_toks} exceeds max_tokens_per_rank={max_tpr}")

    s_b = _pick_dp_bucket(max(dp * min_spr, max_rank_seqs * dp), seq_buckets, dp, "seq")
    s_loc = s_b // dp
    if token_buckets is not None and len(token_buckets) == 0:
        raise ValueError("token_buckets must be non-empty when provided")
    t_b = s_b
    if max_rank_toks > (t_b // dp):
        if not allow_token_bucket_growth:
            raise ValueError(f"max_rank_toks={max_rank_toks} exceeds t_loc={t_b // dp} with allow_token_bucket_growth=False")
        t_b = _pick_dp_bucket(max(dp, max_rank_toks * dp), token_buckets if token_buckets is not None else seq_buckets, dp, "token")
    t_loc = t_b // dp

    total_tokens = sum(q_list)
    orig_cu = [0]
    for q in q_list:
        orig_cu.append(orig_cu[-1] + q)

    packed_q_lens, packed_seq_lens = np.zeros((s_b,), dtype=np.int32), np.zeros((s_b,), dtype=np.int32)
    packed_cu_q_lens = np.zeros((s_b + 1,), dtype=np.int32)
    valid_seq_mask, valid_tok_mask = np.zeros((s_b,), dtype=np.bool_), np.zeros((t_b,), dtype=np.bool_)
    seq_dst, tok_dst = [0] * num_seqs, [0] * total_tokens

    cum_q = 0
    for r in range(dp):
        r_tok_off = 0
        for lr, s in enumerate(rank_seq_indices[r]):
            ds = r * s_loc + lr
            seq_dst[s] = ds
            packed_q_lens[ds], packed_seq_lens[ds], valid_seq_mask[ds] = q_list[s], seq_list[s], True
            packed_cu_q_lens[ds] = cum_q
            c0, c1 = orig_cu[s], orig_cu[s + 1]
            for t in range(c0, c1):
                dt = r * t_loc + r_tok_off
                tok_dst[t], valid_tok_mask[dt] = dt, True
                r_tok_off += 1
            cum_q += c1 - c0
        for lr in range(len(rank_seq_indices[r]), s_loc):
            packed_cu_q_lens[r * s_loc + lr] = cum_q
    packed_cu_q_lens[s_b] = cum_q

    return DpPackPlan(
        dp_size=dp, s_loc=s_loc, t_loc=t_loc, s_b=s_b, t_b=t_b, num_seqs=num_seqs, total_tokens=total_tokens,
        dp_ranks=tuple(ranks), rank_seq_indices=rank_seq_indices, seq_dst=tuple(seq_dst), tok_dst=tuple(tok_dst),
        packed_q_lens=packed_q_lens, packed_seq_lens=packed_seq_lens, packed_cu_q_lens=packed_cu_q_lens,
        valid_seq_mask=valid_seq_mask, valid_tok_mask=valid_tok_mask,
    )


def _normalize_axis(ndim: int, axis: int) -> int:
    if ndim < 1:
        raise ValueError("array must have at least 1 dimension")
    ax = int(axis) + ndim if int(axis) < 0 else int(axis)
    if not 0 <= ax < ndim:
        raise ValueError(f"axis {axis} out of bounds for array with ndim={ndim}")
    return ax


def pack_rows_by_plan(plan: DpPackPlan, arr: Any, *, axis: int = 0, fill_value: Any = 0, is_token_axis: bool = False) -> np.ndarray:
    """Scatter un-packed rows into DP-aligned padded slots along ``axis``."""
    src = np.asarray(arr)
    ax = _normalize_axis(src.ndim, axis)
    expected = plan.total_tokens if is_token_axis else plan.num_seqs
    target = plan.t_b if is_token_axis else plan.s_b
    dst_idx = plan.tok_dst if is_token_axis else plan.seq_dst
    if src.shape[ax] != expected:
        raise ValueError(f"{'token' if is_token_axis else 'sequence'} axis {ax} size {src.shape[ax]} != expected {expected}")
    out_shape = list(src.shape)
    out_shape[ax] = target
    out = np.full(tuple(out_shape), fill_value, dtype=src.dtype)
    if expected > 0:
        idx = np.asarray(dst_idx, dtype=np.intp)
        if ax == 0:
            out[idx] = src
        else:
            sl = [slice(None)] * src.ndim
            sl[ax] = idx
            out[tuple(sl)] = src
    return out


def unpack_rows_by_plan(plan: DpPackPlan, packed_arr: Any, *, axis: int = 0, is_token_axis: bool = False) -> np.ndarray:
    """Gather packed rows back into original logical batch order along ``axis``."""
    packed = np.asarray(packed_arr)
    ax = _normalize_axis(packed.ndim, axis)
    expected = plan.t_b if is_token_axis else plan.s_b
    orig_len = plan.total_tokens if is_token_axis else plan.num_seqs
    dst_idx = plan.tok_dst if is_token_axis else plan.seq_dst
    if packed.shape[ax] != expected:
        raise ValueError(f"packed {'token' if is_token_axis else 'sequence'} axis {ax} size {packed.shape[ax]} != expected {expected}")
    if orig_len == 0:
        out_shape = list(packed.shape)
        out_shape[ax] = 0
        return np.empty(tuple(out_shape), dtype=packed.dtype)
    return np.take(packed, np.asarray(dst_idx, dtype=np.intp), axis=ax)


def remap_token_indices_by_plan(plan: DpPackPlan, row_indices: Any, *, invalid_value: int = -1) -> np.ndarray:
    """Remap compact token indices (e.g., xgrammar logits_row_indices) into packed [0, t_b)."""
    idx = np.asarray(row_indices, dtype=np.int32)
    if plan.total_tokens == 0:
        return np.full(idx.shape, invalid_value, dtype=np.int32)
    dst_lut = np.asarray(plan.tok_dst, dtype=np.int32)
    valid = (idx >= 0) & (idx < plan.total_tokens)
    return np.where(valid, dst_lut[np.where(valid, idx, 0)], np.int32(invalid_value)).astype(np.int32)


def verify_inferred_dp_ranks(
    explicit_dp_ranks: Sequence[int],
    block_tables: Sequence[Sequence[int]],
    seq_lens: Optional[Sequence[int]],
    q_lens: Optional[Sequence[int]],
    page_size: int,
    dp_size: int,
    pages_per_rank: int,
    *,
    num_blocks: Optional[int] = None,
) -> Tuple[int, ...]:
    """Assert that every non-padding KV block maps to ``explicit_dp_ranks[s]``."""
    dp, ppr, ps = _as_int(dp_size, "dp_size"), _as_int(pages_per_rank, "pages_per_rank"), _as_int(page_size, "page_size")
    if dp < 1 or ppr < 1 or ps < 1:
        raise ValueError(f"dp_size ({dp}), pages_per_rank ({ppr}), and page_size ({ps}) must be >= 1")
    exp_ranks = _as_int_list(explicit_dp_ranks, "explicit_dp_ranks")
    n_seq = len(exp_ranks)
    if len(block_tables) != n_seq:
        raise ValueError(f"block_tables len {len(block_tables)} != explicit_dp_ranks len {n_seq}")
    if (seq_lens is not None and len(seq_lens) != n_seq) or (q_lens is not None and len(q_lens) != n_seq):
        raise ValueError("seq_lens/q_lens length mismatch with explicit_dp_ranks")

    cap = _as_int(num_blocks, "num_blocks") if num_blocks is not None else dp * ppr
    for s, exp_r in enumerate(exp_ranks):
        if not 0 <= exp_r < dp:
            raise ValueError(f"explicit_dp_ranks[{s}]={exp_r} out of range [0, {dp})")
        row = block_tables[s]
        if seq_lens is not None:
            q_val = _as_int(q_lens[s], f"q_lens[{s}]") if q_lens is not None else 0
            active_end = max(0, (_as_int(seq_lens[s], f"seq_lens[{s}]") + q_val + ps - 1) // ps)
            active = row[:active_end] if active_end > 0 else ()
        else:
            active = row
        for pos, raw_b in enumerate(active):
            b = _as_int(raw_b, f"block_tables[{s}][{pos}]")
            if b < 0:
                continue
            if cap > 0 and b >= cap:
                raise ValueError(f"seq {s} block_id={b} out of range [0, {cap})")
            inferred_r = (b // ppr) if dp > 1 else 0
            if inferred_r >= dp:
                raise ValueError(f"seq {s} block_id={b} maps to dp_rank={inferred_r} >= dp_size={dp}")
            if inferred_r != exp_r:
                raise ValueError(f"seq {s} block_id={b} maps to dp_rank={inferred_r} != explicit dp_rank={exp_r} (pages_per_rank={ppr})")
    return tuple(exp_ranks)
