# -*- coding: utf-8 -*-
"""Synthetic worker-runner ``forward()`` input builders for the distributed JAX perf benchmark (L3).

Shapes are a pure function of the workload (zero recompile across iterations); only token *values*
vary with ``iter_idx``.  Wire semantics follow the real runner contract (see
``worker/runtime/batch_meta.py``): ``seq_lens[i]`` is the number of KV tokens already cached for row
``i`` *before* this step, ``q_lens[i]`` the number of new tokens, so the block table must cover
``ceil((seq_lens[i] + q_lens[i]) / page_size)`` pages.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES,
    INPUT_CACHE_BLOCK_TABLES,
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
    MTP_INPUT_NUM_TOKENS,
    MTP_INPUT_REQUEST_SLOTS,
    MTP_INPUT_SEED_TOKENS,
)
from rtp_llm.tpu.protocol_2graph import (
    SPEC2G_INPUT_DP_SIZE,
    SPEC2G_INPUT_DRAFT_BLOCK_TABLES,
    SPEC2G_INPUT_DRAFT_KV_LENS,
    SPEC2G_INPUT_DRAFT_TOKENS,
    SPEC2G_INPUT_PROPOSE_STEPS,
    SPEC2G_INPUT_REQUEST_SLOTS,
    SPEC2G_INPUT_SPEC_CAP,
)
from rtp_llm.tpu.worker.bench.contracts import PerfWorkloadSpec

__all__ = ["build_synthetic_runner_inputs", "plan_rows", "synthetic_token_ids"]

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


def _block_tables(seq_lens: List[int], q_lens: List[int], page_size: int, max_blocks: int) -> List[List[int]]:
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
) -> Dict[str, Any]:
    """Build the exact worker-runner ``forward()`` input dict for ``workload.phase``.

    Common keys: ``token_ids`` (flat), ``positions`` (flat, ``seq_len + arange(q_len)`` per row),
    ``block_tables`` (disjoint page ids per row), ``seq_lens``, ``cu_seqlens``, ``q_lens``, ``mode``,
    ``return_sampled_tokens``; ``cache_block_tables`` is ``{"full": tables, "linear": [[slot]...]}``
    (hybrid-state models read it; others ignore it) unless ``include_cache_block_tables`` is False.

    Phase extras:

    * ``prefill``: ``q_len=prompt_len`` per row, ``seq_lens=kv_cache_len`` (prefix), ``last_token_only``.
    * ``decode``: ``q_len=1``, ``seq_lens=kv_cache_len`` (``prompt_len`` when 0).
    * ``mixed``: first ``max(1, B//2)`` rows prefill-style (``q_len``), rest decode rows; mode ``mixed``.
    * ``mtp_verify``: ``q_len=mtp_k+1``, ``is_target_verify=True`` on decode mode.
    * ``mtp_round``: ``mtp_verify`` wire shape plus ``request_slots`` ([B]), ``seed_tokens`` ([B]) and
      ``num_tokens`` (``mtp_k+1``) for ``mtp_commit_and_propose``.
    * ``spec_2graph``: ``mtp_verify`` wire shape plus ``draft_tokens`` ([B][k]), ``spec_cap``,
      ``propose_steps`` (both ``max(mtp_k,1)``), ``request_slots``, ``draft_block_tables``,
      ``draft_kv_lens``, ``dp_size``.

    Raises ``ValueError`` when the disjoint block tables exceed ``max_blocks`` or ``batch_size`` is not
    divisible by ``dp_size``.
    """
    workload.validate()
    if page_size < 1 or max_blocks < 2 or dp_size < 1 or iter_idx < 0:
        raise ValueError("page_size>=1, max_blocks>=2, dp_size>=1, iter_idx>=0 required")
    if workload.batch_size % dp_size != 0:
        raise ValueError(f"batch_size={workload.batch_size} must be divisible by dp_size={dp_size}")
    seq_lens, q_lens, mode, is_tv = plan_rows(workload)
    tables = _block_tables(seq_lens, q_lens, page_size, max_blocks)
    cu_seqlens = [0]
    for q in q_lens:
        cu_seqlens.append(cu_seqlens[-1] + q)
    positions: List[int] = []
    for kv_before, q in zip(seq_lens, q_lens):
        positions.extend(range(kv_before, kv_before + q))
    total = cu_seqlens[-1]
    inputs: Dict[str, Any] = {
        INPUT_TOKEN_IDS: synthetic_token_ids(total, seed=iter_idx + 1, vocab=_vocab_of(workload)),
        INPUT_POSITIONS: positions,
        INPUT_BLOCK_TABLES: tables,
        INPUT_SEQ_LENS: list(seq_lens),
        INPUT_CU_SEQLENS: cu_seqlens,
        INPUT_Q_LENS: list(q_lens),
        INPUT_MODE: mode,
        INPUT_RETURN_SAMPLED_TOKENS: workload.phase != "prefill",
    }
    if include_cache_block_tables:
        inputs[INPUT_CACHE_BLOCK_TABLES] = {
            "full": [list(r) for r in tables],
            "linear": [[row + 1] for row in range(workload.batch_size)],
        }
    if workload.phase == "prefill":
        inputs[INPUT_LAST_TOKEN_ONLY] = True
    if is_tv:
        inputs[INPUT_IS_TARGET_VERIFY] = True
    slots = list(range(workload.batch_size))
    if workload.phase == "mtp_round":
        inputs[MTP_INPUT_REQUEST_SLOTS] = slots
        inputs[MTP_INPUT_SEED_TOKENS] = synthetic_token_ids(workload.batch_size, seed=iter_idx + 7, vocab=_vocab_of(workload))
        inputs[MTP_INPUT_NUM_TOKENS] = workload.mtp_k + 1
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
    return inputs
