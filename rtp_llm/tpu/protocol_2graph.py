# -*- coding: utf-8 -*-
"""L0 stdlib-only 2-Graph speculative decode wire constants and WorkerClient mixin."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

METHOD_SPEC_ACCEPT_AND_PROPOSE_SUBMIT = "spec_accept_and_propose_submit"
METHOD_SPEC_ACCEPT_AND_PROPOSE_FETCH = "spec_accept_and_propose_fetch"

DEVICE_LOGITS_HANDLE_KEY = "device_logits_handle"
SPEC2G_INPUT_HIDDEN_HANDLE = "device_hidden_handle"
SPEC2G_INPUT_LOGITS_HANDLE = "device_logits_handle"
SPEC2G_INPUT_DRAFT_TOKENS = "draft_tokens"
SPEC2G_INPUT_PACKED_ALLOW_MASK = "packed_allow_mask"
SPEC2G_INPUT_LOGITS_ROW_INDICES = "logits_row_indices"
SPEC2G_INPUT_SPEC_CAP = "spec_cap"
SPEC2G_INPUT_SAMPLING_PARAMS = "sampling_params"
SPEC2G_INPUT_REQUEST_SLOTS = "request_slots"
SPEC2G_INPUT_DRAFT_BLOCK_TABLES = "draft_block_tables"
SPEC2G_INPUT_DRAFT_KV_LENS = "draft_kv_lens"
SPEC2G_INPUT_PROPOSE_STEPS = "propose_steps"
SPEC2G_INPUT_DP_RANKS = "dp_ranks"
SPEC2G_INPUT_DP_PACK_ORDER = "dp_pack_order"
SPEC2G_INPUT_DP_SIZE = "dp_size"

SPEC2G_OUTPUT_ACCEPTED_TOKENS = "accepted_tokens"
SPEC2G_OUTPUT_ACCEPT_LEN = "accept_len"
SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS = "next_draft_tokens"
SPEC2G_OUTPUT_ACCEPTED_LOGPROBS = "accepted_logprobs"

BITMASK_ALLOW_ALL = -1

SPEC_2GRAPH_METHOD_ROWS: Tuple[Tuple[str, float, str, bool], ...] = (
    (METHOD_SPEC_ACCEPT_AND_PROPOSE_SUBMIT, 120.0, "异步提交 2-Graph 投机 verify accept+propose 轮次，返回 handle", True),
    (METHOD_SPEC_ACCEPT_AND_PROPOSE_FETCH, 120.0, "异步取回 2-Graph 投机 accept+propose 结果（免 dispatch 锁）", True),
)


def bitmask_word_count(vocab_size: int) -> int:
    """Match SpecLogitsProcessorRequest::bitmaskWordCount: ceil(vocab_size / 32)."""
    if type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive int, got {vocab_size!r}")
    return (vocab_size + 31) // 32


class TwoGraphWorkerClientMixin:
    """WorkerClient RPC methods for 2-Graph speculative accept+propose submit and fetch."""

    def spec_accept_and_propose_submit(self, inputs: Dict[str, Any], *, timeout: Optional[float] = None) -> Dict[str, Any]:
        return self.send_request(METHOD_SPEC_ACCEPT_AND_PROPOSE_SUBMIT, {"inputs": inputs}, timeout=timeout)

    def spec_accept_and_propose_fetch(
        self, handle: int, *, block: bool = True, timeout_ms: int = 30000, timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        return self.send_request(
            METHOD_SPEC_ACCEPT_AND_PROPOSE_FETCH,
            {"handle": int(handle), "block": bool(block), "timeout_ms": int(timeout_ms)},
            timeout=timeout,
        )


__all__ = [
    "BITMASK_ALLOW_ALL",
    "DEVICE_LOGITS_HANDLE_KEY",
    "METHOD_SPEC_ACCEPT_AND_PROPOSE_FETCH",
    "METHOD_SPEC_ACCEPT_AND_PROPOSE_SUBMIT",
    "SPEC2G_INPUT_DP_PACK_ORDER",
    "SPEC2G_INPUT_DP_RANKS",
    "SPEC2G_INPUT_DP_SIZE",
    "SPEC2G_INPUT_DRAFT_BLOCK_TABLES",
    "SPEC2G_INPUT_DRAFT_KV_LENS",
    "SPEC2G_INPUT_DRAFT_TOKENS",
    "SPEC2G_INPUT_HIDDEN_HANDLE",
    "SPEC2G_INPUT_LOGITS_HANDLE",
    "SPEC2G_INPUT_LOGITS_ROW_INDICES",
    "SPEC2G_INPUT_PACKED_ALLOW_MASK",
    "SPEC2G_INPUT_PROPOSE_STEPS",
    "SPEC2G_INPUT_REQUEST_SLOTS",
    "SPEC2G_INPUT_SAMPLING_PARAMS",
    "SPEC2G_INPUT_SPEC_CAP",
    "SPEC2G_OUTPUT_ACCEPTED_LOGPROBS",
    "SPEC2G_OUTPUT_ACCEPTED_TOKENS",
    "SPEC2G_OUTPUT_ACCEPT_LEN",
    "SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS",
    "SPEC_2GRAPH_METHOD_ROWS",
    "TwoGraphWorkerClientMixin",
    "bitmask_word_count",
]
