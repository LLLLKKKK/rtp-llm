# -*- coding: utf-8 -*-
"""Synthetic worker-runner ``forward()`` input builders for the distributed JAX perf benchmark (L3).

Shapes are a pure function of the workload (zero recompile across iterations); only token *values*
vary with ``iter_idx``.  Wire semantics follow the real runner contract (see
``worker/runtime/batch_meta.py``): ``seq_lens[i]`` is the number of KV tokens already cached for row
``i`` *before* this step, ``q_lens[i]`` the number of new tokens, so the block table must cover
``ceil((seq_lens[i] + q_lens[i]) / page_size)`` pages.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES,
    INPUT_CACHE_BLOCK_TABLES,
    INPUT_COMPUTE_LM_HEAD,
    INPUT_CU_SEQLENS,
    INPUT_IS_TARGET_VERIFY,
    INPUT_LAST_TOKEN_ONLY,
    INPUT_MODE,
    INPUT_POSITIONS,
    INPUT_Q_LENS,
    INPUT_RETURN_SAMPLED_TOKENS,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    MODE_MIXED,
    MODE_PREFILL,
    MTP_INPUT_ACCEPTED_TOKENS,
    MTP_INPUT_DRAFT_BLOCK_TABLES,
    MTP_INPUT_DRAFT_KV_LENS,
    MTP_INPUT_NUM_TOKENS,
    MTP_INPUT_REQUEST_SLOTS,
    MTP_INPUT_SEED_TOKENS,
    MTP_INPUT_SKIP_WIRE_HIDDENS,
)
from rtp_llm.tpu.protocol_2graph import (
    SPEC2G_INPUT_DP_RANKS,
    SPEC2G_INPUT_DP_SIZE,
    SPEC2G_INPUT_DRAFT_BLOCK_TABLES,
    SPEC2G_INPUT_DRAFT_KV_LENS,
    SPEC2G_INPUT_DRAFT_TOKENS,
    SPEC2G_INPUT_PROPOSE_STEPS,
    SPEC2G_INPUT_REQUEST_SLOTS,
    SPEC2G_INPUT_SPEC_CAP,
)
from rtp_llm.tpu.worker.bench.contracts import PerfWorkloadSpec

__all__ = [
    "build_synthetic_runner_inputs",
    "dp_row_ranks",
    "plan_rows",
    "synthetic_token_ids",
]

_DEFAULT_VOCAB = 1000
_LCG_MUL = 6364136223846793005
_LCG_ADD = 1442695040888963407
_LCG_MASK = (1 << 64) - 1


def synthetic_token_ids(count: int, *, seed: int, vocab: int = _DEFAULT_VOCAB) -> List[int]:
    """Deterministic pseudo-random ids in ``[1, vocab)`` (64-bit LCG, no numpy needed)."""
    if vocab < 2:
        raise ValueError("vocab must be >= 2")
    state = (seed * 0x9E3779B97F4A7C15 + 0x1234567) & _LCG_MASK
    out: List[int] = []
    for _ in range(count):
        state = (state * _LCG_MUL + _LCG_ADD) & _LCG_MASK
        out.append(1 + (state >> 33) % (vocab - 1))
    return out


def _context_len(workload: PerfWorkloadSpec) -> int:
    """Already-cached KV length of a decode-style row."""
    return workload.kv_cache_len if workload.kv_cache_len > 0 else workload.prompt_len


def plan_rows(workload: PerfWorkloadSpec) -> Tuple[List[int], List[int], str, bool]:
    """Return ``(seq_lens, q_lens, mode, is_target_verify)`` for the workload phase."""
    batch, phase = workload.batch_size, workload.phase
    if phase == "prefill":
        return [workload.kv_cache_len] * batch, [workload.prompt_len] * batch, MODE_PREFILL, False
    if phase == "decode":
        return [_context_len(workload)] * batch, [1] * batch, MODE_DECODE, False
    if phase == "mixed":
        n_prefill = max(1, batch // 2)
        chunk = max(workload.q_len, 1)
        seq_lens = [workload.kv_cache_len] * n_prefill + [_context_len(workload)] * (batch - n_prefill)
        q_lens = [chunk] * n_prefill + [1] * (batch - n_prefill)
        return seq_lens, q_lens, MODE_MIXED, False
    if phase in ("mtp_verify", "mtp_round", "spec_2graph"):
        return [_context_len(workload)] * batch, [workload.mtp_k + 1] * batch, MODE_DECODE, True
    raise ValueError(f"unknown phase {phase!r}")


def dp_row_ranks(batch_size: int, dp_size: int) -> List[int]:
    """Return balanced DP rank ownership ``(row * dp_size) // batch_size`` matching ``dp_kv_rank_for_slot``."""
    b, dp = int(batch_size), int(dp_size)
    if dp < 1 or b < 1:
        raise ValueError(f"batch_size={b} and dp_size={dp} must be >= 1")
    if dp == 1:
        return [0] * b
    if b % dp != 0:
        raise ValueError(f"batch_size={b} must be divisible by dp_size={dp}")
    return [(row * dp) // b for row in range(b)]


def _block_tables(
    seq_lens: List[int],
    q_lens: List[int],
    page_size: int,
    max_blocks: int,
    *,
    dp_size: int = 1,
) -> List[List[int]]:
    if dp_size <= 1:
        tables: List[List[int]] = []
        next_block = 1  # block 0 stays reserved as the padding page
        for kv_before, q in zip(seq_lens, q_lens):
            need = -(-(kv_before + q) // page_size)
            if next_block + need > max_blocks:
                raise ValueError(
                    f"block table overflow: need {next_block + need - 1} pages > max_blocks={max_blocks} "
                    f"(page_size={page_size}); raise max_blocks or shrink the workload"
                )
            tables.append(list(range(next_block, next_block + need)))
            next_block += need
        return tables

    ppr = max_blocks // dp_size
    if ppr < 2 or max_blocks % dp_size != 0:
        raise ValueError(
            f"dp_size={dp_size} requires max_blocks={max_blocks} divisible by dp_size with pages_per_rank >= 2"
        )
    ranks = dp_row_ranks(len(seq_lens), dp_size)
    next_per_rank = [1 if r == 0 else r * ppr for r in range(dp_size)]
    tables = []
    for row_idx, (kv_before, q) in enumerate(zip(seq_lens, q_lens)):
        rank = ranks[row_idx]
        need = -(-(kv_before + q) // page_size)
        start = next_per_rank[rank]
        rank_end = (rank + 1) * ppr
        if start + need > rank_end:
            raise ValueError(
                f"block table overflow on dp_rank={rank}: need block {start + need - 1} >= rank_end={rank_end} "
                f"(pages_per_rank={ppr}, max_blocks={max_blocks}, page_size={page_size})"
            )
        tables.append(list(range(start, start + need)))
        next_per_rank[rank] = start + need
    return tables


def _linear_slots(batch_size: int, dp_size: int, state_slots: Optional[int]) -> List[List[int]]:
    if dp_size <= 1 or state_slots is None:
        return [[row + 1] for row in range(batch_size)]
    total_slots = int(state_slots)
    if total_slots < dp_size or total_slots % dp_size != 0:
        raise ValueError(f"state_slots={total_slots} must be divisible by dp_size={dp_size}")
    spr = total_slots // dp_size
    b_loc = batch_size // dp_size
    ranks = dp_row_ranks(batch_size, dp_size)
    out: List[List[int]] = []
    for row, rank in enumerate(ranks):
        local_idx = row - rank * b_loc
        # Reserve slot 0 on rank 0 as null when spare capacity exists while preserving rank*spr <= slot < (rank+1)*spr.
        offset = local_idx + 1 if local_idx + 1 < spr else local_idx
        if offset >= spr:
            raise ValueError(
                f"state_slots={total_slots} (slots_per_rank={spr}) too small for local batch={b_loc}"
            )
        out.append([rank * spr + offset])
    return out


def _vocab_of(workload: PerfWorkloadSpec) -> int:
    cfg = workload.runner_config
    return int(cfg["synthetic_vocab_size"]) if "synthetic_vocab_size" in cfg else _DEFAULT_VOCAB


def build_synthetic_runner_inputs(
    workload: PerfWorkloadSpec,
    *,
    page_size: int = 16,
    max_blocks: int = 4096,
    dp_size: int = 1,
    iter_idx: int = 0,
    include_cache_block_tables: bool = True,
    state_slots: Optional[int] = None,
) -> Dict[str, Any]:
    """Build the exact worker-runner ``forward()`` input dict for ``workload.phase``.

    Common keys: ``token_ids`` (flat), ``positions`` (flat, ``seq_len + arange(q_len)`` per row),
    ``block_tables`` (disjoint page ids partitioned across ``dp_size`` ranks so every row matches
    ``resolve_dp_seq_ranks`` / ``row_rank_aligned``), ``seq_lens``, ``cu_seqlens``, ``q_lens``,
    ``mode``, ``return_sampled_tokens``, ``compute_lm_head`` (``True`` on non-prefill phases);
    ``cache_block_tables`` is ``{"full": tables, "linear": [[slot]...]}`` unless disabled.

    Raises ``ValueError`` when block tables exceed ``max_blocks`` (or a DP rank's share) or
    ``batch_size`` is not divisible by ``dp_size``.
    """
    workload.validate()
    if page_size < 1 or max_blocks < 2 or dp_size < 1 or iter_idx < 0:
        raise ValueError("page_size>=1, max_blocks>=2, dp_size>=1, iter_idx>=0 required")
    if workload.batch_size % dp_size != 0:
        raise ValueError(f"batch_size={workload.batch_size} must be divisible by dp_size={dp_size}")
    seq_lens, q_lens, mode, is_tv = plan_rows(workload)
    tables = _block_tables(seq_lens, q_lens, page_size, max_blocks, dp_size=dp_size)
    ranks = dp_row_ranks(workload.batch_size, dp_size)
    cu_seqlens = [0]
    for q in q_lens:
        cu_seqlens.append(cu_seqlens[-1] + q)
    positions: List[int] = []
    for kv_before, q in zip(seq_lens, q_lens):
        positions.extend(range(kv_before, kv_before + q))
    total = cu_seqlens[-1]
    want_lm_head = workload.phase != "prefill"
    inputs: Dict[str, Any] = {
        INPUT_TOKEN_IDS: synthetic_token_ids(total, seed=iter_idx + 1, vocab=_vocab_of(workload)),
        INPUT_POSITIONS: positions,
        INPUT_BLOCK_TABLES: tables,
        INPUT_SEQ_LENS: list(seq_lens),
        INPUT_CU_SEQLENS: cu_seqlens,
        INPUT_Q_LENS: list(q_lens),
        INPUT_MODE: mode,
        INPUT_RETURN_SAMPLED_TOKENS: want_lm_head,
        INPUT_COMPUTE_LM_HEAD: want_lm_head,
    }
    if dp_size > 1:
        inputs[SPEC2G_INPUT_DP_RANKS] = ranks
    if include_cache_block_tables:
        inputs[INPUT_CACHE_BLOCK_TABLES] = {
            "full": [list(r) for r in tables],
            "linear": _linear_slots(workload.batch_size, dp_size, state_slots),
        }
    if workload.phase == "prefill":
        inputs[INPUT_LAST_TOKEN_ONLY] = True
    if is_tv:
        inputs[INPUT_IS_TARGET_VERIFY] = True
    slots = list(range(workload.batch_size))
    if workload.phase == "mtp_round":
        seeds = synthetic_token_ids(workload.batch_size, seed=iter_idx + 7, vocab=_vocab_of(workload))
        inputs[MTP_INPUT_REQUEST_SLOTS] = slots
        inputs[MTP_INPUT_SEED_TOKENS] = seeds
        inputs[MTP_INPUT_ACCEPTED_TOKENS] = [[tok] for tok in seeds]
        inputs[MTP_INPUT_DRAFT_BLOCK_TABLES] = [list(r) for r in tables]
        inputs[MTP_INPUT_DRAFT_KV_LENS] = list(seq_lens)
        inputs[MTP_INPUT_NUM_TOKENS] = workload.mtp_k + 1
        inputs[MTP_INPUT_SKIP_WIRE_HIDDENS] = True
    if workload.phase == "spec_2graph":
        steps = max(workload.mtp_k, 1)
        flat = synthetic_token_ids(workload.batch_size * steps, seed=iter_idx + 13, vocab=_vocab_of(workload))
        inputs[SPEC2G_INPUT_DRAFT_TOKENS] = [flat[r * steps : (r + 1) * steps] for r in range(workload.batch_size)]
        inputs[SPEC2G_INPUT_SPEC_CAP] = steps
        inputs[SPEC2G_INPUT_PROPOSE_STEPS] = steps
        inputs[SPEC2G_INPUT_REQUEST_SLOTS] = slots
        inputs[SPEC2G_INPUT_DRAFT_BLOCK_TABLES] = [list(r) for r in tables]
        inputs[SPEC2G_INPUT_DRAFT_KV_LENS] = list(seq_lens)
        inputs[SPEC2G_INPUT_DP_SIZE] = dp_size
        if dp_size > 1:
            inputs[SPEC2G_INPUT_DP_RANKS] = ranks
    return inputs
