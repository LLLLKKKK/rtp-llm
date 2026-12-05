# -*- coding: utf-8 -*-
"""1.5x aligned prefill bucket ladder, pad-waste accounting, and warmup subset helpers."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Protocol, Sequence, Tuple, runtime_checkable

from rtp_llm.tpu.worker.models.glm53.prefill_opts import Glm53PrefillOpts
from rtp_llm.tpu.worker.runtime import batch_meta

if TYPE_CHECKING:
    from rtp_llm.tpu.worker.models.glm53.config import Glm53SpmdPlan

__all__ = [
    "DEFAULT_PREFILL_LADDER_1_5X",
    "Glm53PrefillBucketPlanner",
    "IPrefillPlanner",
    "align_prefill_ladder",
    "make_1_5x_prefill_ladder",
    "select_prefill_warmup_buckets",
]

DEFAULT_PREFILL_LADDER_1_5X: Tuple[int, ...] = (
    128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768
)


@runtime_checkable
class IPrefillPlanner(Protocol):
    def ladder(self, plan: "Glm53SpmdPlan", opts: Glm53PrefillOpts) -> Tuple[int, ...]: ...
    def pick(self, total_tokens: int, ladder: Sequence[int], *, align: int) -> int: ...
    def pad_waste(self, lengths: Sequence[int], ladder: Sequence[int], *, align: int) -> float: ...
    def split_chunks(self, total_tokens: int, q_chunk: int, ladder: Sequence[int]) -> Tuple[Tuple[int, int], ...]: ...


def align_prefill_ladder(buckets: Sequence[int], *, align: int) -> Tuple[int, ...]:
    a = max(1, int(align))
    out = sorted({max(a, ((int(b) + a - 1) // a) * a) for b in buckets if int(b) > 0})
    return tuple(out)


def make_1_5x_prefill_ladder(
    max_bucket: int = 32768,
    *,
    cp_size: int = 1,
    cp_zigzag: bool = True,
    min_bucket: int = 128,
) -> Tuple[int, ...]:
    cp = max(1, int(cp_size))
    align = (2 * cp) if (cp > 1 and cp_zigzag) else cp
    lo = max(align, ((int(min_bucket) + align - 1) // align) * align)
    hi = max(lo, (int(max_bucket) // align) * align)
    raw = [b for b in DEFAULT_PREFILL_LADDER_1_5X if lo <= b <= hi]
    if not raw or raw[-1] < hi:
        raw.append(hi)
    return align_prefill_ladder(raw, align=align)


def select_prefill_warmup_buckets(
    ladder: Sequence[int],
    *,
    max_warmup_buckets: Optional[int] = None,
) -> Tuple[int, ...]:
    """Select prefill buckets to compile at warmup within compile-time budgets."""
    ordered = tuple(sorted({int(b) for b in ladder if int(b) > 0}))
    if max_warmup_buckets is None or int(max_warmup_buckets) <= 0 or len(ordered) <= int(max_warmup_buckets):
        return ordered
    cap = int(max_warmup_buckets)
    if cap == 1:
        return (ordered[-1],)
    picked = {ordered[0], ordered[-1]}
    step = float(len(ordered) - 1) / float(cap - 1)
    idx = 0.0
    while len(picked) < cap:
        picked.add(ordered[min(len(ordered) - 1, int(round(idx)))])
        idx += step
        if idx > float(len(ordered) - 1) and len(picked) < cap:
            for item in ordered:
                picked.add(item)
                if len(picked) >= cap:
                    break
    return tuple(sorted(picked))


class Glm53PrefillBucketPlanner:
    """Prefill ladder selector, pad-waste evaluator, and chunk splitter."""

    def ladder(self, plan: "Glm53SpmdPlan", opts: Glm53PrefillOpts) -> Tuple[int, ...]:
        if opts.bucket_ladder:
            return tuple(int(b) for b in opts.bucket_ladder)
        return tuple(int(b) for b in plan.prefill_token_buckets)

    def pick(self, total_tokens: int, ladder: Sequence[int], *, align: int) -> int:
        return int(batch_meta.pick_bucket(total_tokens, ladder, align=align, label="prefill_tokens"))

    def pad_waste(self, lengths: Sequence[int], ladder: Sequence[int], *, align: int) -> float:
        if not lengths:
            return 0.0
        sum_actual = 0
        sum_bucket = 0
        for raw_len in lengths:
            n = int(raw_len)
            if n <= 0:
                continue
            b = self.pick(n, ladder, align=align)
            sum_actual += n
            sum_bucket += b
        if sum_bucket <= 0:
            return 0.0
        return float(sum_bucket - sum_actual) / float(sum_bucket)

    def split_chunks(self, total_tokens: int, q_chunk: int, ladder: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
        tot = int(total_tokens)
        if tot <= 0:
            return ()
        ordered = tuple(sorted({int(b) for b in ladder if int(b) > 0}))
        if not ordered:
            raise ValueError("prefill ladder must be non-empty")
        cap = ordered[-1] if int(q_chunk) <= 0 else min(int(q_chunk), ordered[-1])
        eligible = [b for b in ordered if b <= cap]
        if not eligible:
            raise ValueError(f"no prefill bucket <= cap={cap} in ladder={ordered}")
        chunk_max = eligible[-1]
        spans = []
        cur = 0
        while cur < tot:
            hi = min(tot, cur + chunk_max)
            spans.append((cur, hi))
            cur = hi
        return tuple(spans)
