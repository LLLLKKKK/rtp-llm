# -*- coding: utf-8 -*-
"""Prefill chunking planners (fixed vs min_pad DP) and extracted forward runner."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.runtime import async_chain

from .batch_types import SegmentBatch, _np, slice_batch_mm_fields


@dataclass(frozen=True)
class ChunkStep:
    """Single prefill token chunk ``[lo, hi)`` padded to bucket ``t_pad``."""

    lo: int
    hi: int
    t_pad: int


def _eligible_buckets(buckets: Sequence[int], div: int) -> Tuple[int, ...]:
    d = max(1, int(div))
    elig = tuple(sorted({int(b) for b in buckets if int(b) > 0 and (int(b) % d) == 0}))
    if not elig:
        raise ValueError(f"No prefill buckets divisible by {d} in {tuple(buckets)!r}")
    return elig


def _smallest_ge(q_len: int, elig: Tuple[int, ...]) -> int:
    for b in elig:
        if b >= int(q_len):
            return b
    raise ValueError(f"chunk token count {q_len} exceeds max eligible bucket {elig[-1]}")


def plan_chunks_fixed(q_len: int, buckets: Sequence[int], div: int) -> Tuple[ChunkStep, ...]:
    """Legacy fixed chunking: greedy chunks of ``max(eligible buckets)``, tail padded cleanly."""
    q_i = int(q_len)
    if q_i <= 0:
        raise ValueError(f"q_len must be > 0, got {q_i}")
    elig = _eligible_buckets(buckets, div)
    q_chunk = elig[-1]
    steps = []
    for lo in range(0, q_i, q_chunk):
        hi = min(q_i, lo + q_chunk)
        steps.append(ChunkStep(lo=lo, hi=hi, t_pad=_smallest_ge(hi - lo, elig)))
    return tuple(steps)


def _cost_for_bucket(b: int, cost_us: Mapping[int, float]) -> float:
    if int(b) in cost_us:
        return float(cost_us[int(b)])
    if str(int(b)) in cost_us:
        return float(cost_us[str(int(b))])  # type: ignore[index]
    return float(b)


def plan_chunks_min_pad(
    q_len: int, buckets: Sequence[int], div: int, cost_us: Mapping[int, float],
) -> Tuple[ChunkStep, ...]:
    """Plan chunks minimizing total ``sum(cost_us[step.t_pad])`` via DP (tie-breaking on pad, then chunk count)."""
    q_i = int(q_len)
    if q_i <= 0:
        raise ValueError(f"q_len must be > 0, got {q_i}")
    elig = _eligible_buckets(buckets, div)
    fixed_steps = plan_chunks_fixed(q_i, elig, div)
    fixed_key = (
        sum(_cost_for_bucket(s.t_pad, cost_us) for s in fixed_steps),
        sum(s.t_pad - (s.hi - s.lo) for s in fixed_steps),
        len(fixed_steps),
    )

    gcd_b = math.gcd(*elig)
    # Any optimal partition with monotone costs uses at most one partial trailing chunk.
    max_full_states = q_i // gcd_b
    full_dp: dict[int, Tuple[Tuple[float, int, int], Tuple[int, ...]]] = {0: ((0.0, 0, 0), ())}
    if max_full_states <= 50000:
        step_buckets = [b for b in elig if b <= q_i]
        for s_unit in range(0, max_full_states + 1):
            s_tok = s_unit * gcd_b
            if s_tok not in full_dp:
                continue
            cur_key, cur_seq = full_dp[s_tok]
            for b in step_buckets:
                nxt = s_tok + b
                if nxt > q_i:
                    break
                nxt_key = (cur_key[0] + _cost_for_bucket(b, cost_us), cur_key[1], cur_key[2] + 1)
                if nxt not in full_dp or nxt_key < full_dp[nxt][0]:
                    full_dp[nxt] = (nxt_key, cur_seq + (b,))

    best_key = fixed_key
    best_seq: Optional[Tuple[int, ...]] = None
    max_b = elig[-1]
    for s_tok, (cur_key, cur_seq) in full_dp.items():
        rem = q_i - s_tok
        if rem == 0:
            cand_key = cur_key
            cand_seq = cur_seq
        elif rem <= max_b:
            last_b = _smallest_ge(rem, elig)
            cand_key = (
                cur_key[0] + _cost_for_bucket(last_b, cost_us),
                cur_key[1] + (last_b - rem),
                cur_key[2] + 1,
            )
            cand_seq = cur_seq + (last_b,)
        else:
            continue
        if cand_key < best_key:
            best_key = cand_key
            best_seq = cand_seq

    if best_seq is None:
        return fixed_steps

    out = []
    pos = 0
    for idx, b in enumerate(best_seq):
        hi = q_i if idx == len(best_seq) - 1 else min(q_i, pos + b)
        out.append(ChunkStep(lo=pos, hi=hi, t_pad=b))
        pos = hi
    return tuple(out)


def run_prefill_forward(
    ex: Any,
    batch: Any,
    slots: Sequence[int],
    *,
    capture_aux: bool = False,
    last_only: bool = False,
    last_only_sample: Optional[bool] = None,
    return_device: bool = False,
    crop_device: bool = True,
    _is_warmup: bool = False,
    chunk_plan: str = "fixed",
    chunk_cost_table: Optional[Mapping[int, float]] = None,
) -> Any:
    """Multi-sequence packer and chunked prefill driver shared by ``Qwen38SpmdPrefill``."""
    np = _np()
    if len(batch.seq_lens) > 1:
        groups: List[List[int]] = []
        cur_pack: List[int] = []
        cur_toks = 0
        for s in range(len(batch.seq_lens)):
            lo, hi = int(batch.cu_q[s]), int(batch.cu_q[s + 1])
            q_s, prev_s = hi - lo, int(batch.seq_lens[s])
            if ex._s_max > 1 and prev_s == 0 and q_s <= ex._q_chunk:
                if cur_pack and (len(cur_pack) >= ex._s_max or cur_toks + q_s > ex._q_chunk):
                    groups.append(cur_pack)
                    cur_pack, cur_toks = [], 0
                cur_pack.append(s)
                cur_toks += q_s
            else:
                if cur_pack:
                    groups.append(cur_pack)
                    cur_pack, cur_toks = [], 0
                groups.append([s])
        if cur_pack:
            groups.append(cur_pack)
        outs = []
        out_rows_meta: List[Tuple[int, int]] = []
        for idxs in groups:
            slices = [(int(batch.cu_q[s]), int(batch.cu_q[s + 1])) for s in idxs]
            mm_f = slice_batch_mm_fields(batch, slices)
            if len(idxs) == 1:
                s0, (lo, hi) = idxs[0], slices[0]
                sub = SegmentBatch(
                    batch.token_ids[lo:hi], batch.positions[lo:hi], (batch.seq_lens[s0],), (hi - lo,),
                    (0, hi - lo), (batch.block_tables[s0],), batch.mode, batch.prefill_chunk_override,
                    rope_positions=mm_f.rope_positions, mm_features=mm_f.mm_features,
                    mm_feature_locs=mm_f.mm_feature_locs, text_tokens_mask=mm_f.text_tokens_mask,
                    mm_extra_input=mm_f.mm_extra_input,
                )
                outs.append(
                    ex.forward(
                        sub, [slots[s0]], capture_aux=capture_aux, last_only=last_only,
                        last_only_sample=last_only_sample, return_device=return_device,
                        crop_device=crop_device, _is_warmup=_is_warmup,
                    )
                )
            else:
                toks_p = tuple(t for lo, hi in slices for t in batch.token_ids[lo:hi])
                pos_p = tuple(p for lo, hi in slices for p in batch.positions[lo:hi])
                ql_p = tuple(hi - lo for lo, hi in slices)
                cu_p = [0]
                for qv in ql_p:
                    cu_p.append(cu_p[-1] + qv)
                sub = SegmentBatch(
                    toks_p, pos_p, tuple(0 for _ in idxs), ql_p, tuple(cu_p),
                    tuple(batch.block_tables[s] for s in idxs), batch.mode, batch.prefill_chunk_override,
                    rope_positions=mm_f.rope_positions, mm_features=mm_f.mm_features,
                    mm_feature_locs=mm_f.mm_feature_locs, text_tokens_mask=mm_f.text_tokens_mask,
                    mm_extra_input=mm_f.mm_extra_input,
                )
                outs.append(
                    ex._forward_single(
                        sub, [slots[s] for s in idxs], capture_aux=capture_aux, last_only=last_only,
                        last_only_sample=last_only_sample, return_device=return_device,
                        crop_device=crop_device, _is_warmup=_is_warmup,
                    )
                )
            n_tok_g = sum(hi - lo for lo, hi in slices)
            s_rows = len(idxs) if ((last_only and not capture_aux) or (capture_aux and last_only_sample)) else n_tok_g
            out_rows_meta.append((s_rows, n_tok_g))
        if len(outs) == 1:
            return outs[0]
        if return_device and not crop_device:
            if capture_aux:
                hf = async_chain.ChunkedTensorFuture([(o[0], (0, sr)) for o, (sr, _) in zip(outs, out_rows_meta)], hidden_size=int(ex.cfg.hidden_size))
                af = async_chain.ChunkedTensorFuture([(o[1], (0, ar)) for o, (_, ar) in zip(outs, out_rows_meta)], hidden_size=int(ex.cfg.hc_dim))
                return hf, af
            return async_chain.ChunkedTensorFuture([(o, (0, sr)) for o, (sr, _) in zip(outs, out_rows_meta)], hidden_size=int(ex.cfg.hidden_size))
        if capture_aux:
            h_l = [o[0] for o in outs]
            a_l = [o[1] for o in outs]
            cat_h = np.concatenate if type(h_l[0]) is np.ndarray else ex._jnp.concatenate
            cat_a = np.concatenate if type(a_l[0]) is np.ndarray else ex._jnp.concatenate
            return cat_h(h_l, 0), cat_a(a_l, 0)
        cat_o = np.concatenate if type(outs[0]) is np.ndarray else ex._jnp.concatenate
        return cat_o(outs, 0)

    tr = len(batch.token_ids)
    div = max(ex._cp_sz, ex._tp_sz)
    if tr > ex._q_chunk or chunk_plan == "min_pad":
        plan = (
            plan_chunks_min_pad(tr, ex._q_buckets, div, chunk_cost_table or {})
            if chunk_plan == "min_pad"
            else plan_chunks_fixed(tr, ex._q_buckets, div)
        )
        if len(plan) > 1 or tr > ex._q_chunk:
            sl0, prev0, bt0 = int(slots[0]), int(batch.seq_lens[0]), batch.block_tables[0]
            last_out = None
            chunks = []
            chunk_lens: List[int] = []
            for idx, step in enumerate(plan):
                lo, hi = step.lo, step.hi
                mm_f = slice_batch_mm_fields(batch, [(lo, hi)])
                sub = SegmentBatch(
                    batch.token_ids[lo:hi], batch.positions[lo:hi], (prev0 + lo,), (hi - lo,),
                    (0, hi - lo), (bt0,), batch.mode, batch.prefill_chunk_override,
                    rope_positions=mm_f.rope_positions, mm_features=mm_f.mm_features,
                    mm_feature_locs=mm_f.mm_feature_locs, text_tokens_mask=mm_f.text_tokens_mask,
                    mm_extra_input=mm_f.mm_extra_input,
                )
                is_last = idx == (len(plan) - 1)
                res = ex._forward_single(
                    sub, sl0, capture_aux=capture_aux, last_only=(last_only and not capture_aux and is_last),
                    last_only_sample=last_only_sample, return_device=return_device, crop_device=crop_device,
                    _is_warmup=_is_warmup, forced_t_pad=step.t_pad,
                )
                if last_only and not capture_aux:
                    last_out = res
                else:
                    chunks.append(res)
                    chunk_lens.append(hi - lo)
            if last_only and not capture_aux:
                return last_out
            if return_device and not crop_device:
                if capture_aux:
                    af = async_chain.ChunkedTensorFuture([(o[1], (0, cl)) for o, cl in zip(chunks, chunk_lens)], hidden_size=int(ex.cfg.hc_dim))
                    if last_only_sample:
                        return chunks[-1][0], af
                    hf = async_chain.ChunkedTensorFuture([(o[0], (0, cl)) for o, cl in zip(chunks, chunk_lens)], hidden_size=int(ex.cfg.hidden_size))
                    return hf, af
                return async_chain.ChunkedTensorFuture([(c, (0, cl)) for c, cl in zip(chunks, chunk_lens)], hidden_size=int(ex.cfg.hidden_size))
            if capture_aux:
                h_parts = [o[0] for o in chunks]
                a_parts = [o[1] for o in chunks]
                cat_a = np.concatenate if type(a_parts[0]) is np.ndarray else ex._jnp.concatenate
                if last_only_sample:
                    return h_parts[-1], cat_a(a_parts, 0)
                cat_h = np.concatenate if type(h_parts[0]) is np.ndarray else ex._jnp.concatenate
                return cat_h(h_parts, 0), cat_a(a_parts, 0)
            cat_c = np.concatenate if type(chunks[0]) is np.ndarray else ex._jnp.concatenate
            return cat_c(chunks, 0)

    return ex._forward_single(
        batch, int(slots[0]), capture_aux=capture_aux, last_only=last_only,
        last_only_sample=last_only_sample, return_device=return_device,
        crop_device=crop_device, _is_warmup=_is_warmup,
    )


__all__ = [
    "ChunkStep",
    "plan_chunks_fixed",
    "plan_chunks_min_pad",
    "run_prefill_forward",
]
