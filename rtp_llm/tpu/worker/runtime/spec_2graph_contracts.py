# -*- coding: utf-8 -*-
"""Stage 0 typed contracts for TPU 2-Graph Spec Decode + Async CPU xgrammar (zero JAX at import)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from rtp_llm.tpu.protocol import (
    BITMASK_ALLOW_ALL,
    DEVICE_LOGITS_HANDLE_KEY,
    METHOD_SPEC_ACCEPT_AND_PROPOSE_FETCH,
    METHOD_SPEC_ACCEPT_AND_PROPOSE_SUBMIT,
    SPEC2G_INPUT_DP_PACK_ORDER,
    SPEC2G_INPUT_DP_RANKS,
    SPEC2G_INPUT_DP_SIZE,
    SPEC2G_INPUT_DRAFT_BLOCK_TABLES,
    SPEC2G_INPUT_DRAFT_KV_LENS,
    SPEC2G_INPUT_DRAFT_TOKENS,
    SPEC2G_INPUT_HIDDEN_HANDLE,
    SPEC2G_INPUT_LOGITS_HANDLE,
    SPEC2G_INPUT_LOGITS_ROW_INDICES,
    SPEC2G_INPUT_PACKED_ALLOW_MASK,
    SPEC2G_INPUT_PROPOSE_STEPS,
    SPEC2G_INPUT_REQUEST_SLOTS,
    SPEC2G_INPUT_SAMPLING_PARAMS,
    SPEC2G_INPUT_SPEC_CAP,
    SPEC2G_OUTPUT_ACCEPTED_LOGPROBS,
    SPEC2G_OUTPUT_ACCEPTED_TOKENS,
    SPEC2G_OUTPUT_ACCEPT_LEN,
    SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS,
    bitmask_word_count,
)

__all__ = [
    "BITMASK_ALLOW_ALL",
    "DEVICE_LOGITS_HANDLE_KEY",
    "Graph1Output",
    "Graph2Request",
    "Graph2Result",
    "ITpuTwoGraphModel",
    "METHOD_SPEC_ACCEPT_AND_PROPOSE_FETCH",
    "METHOD_SPEC_ACCEPT_AND_PROPOSE_SUBMIT",
    "MockTwoGraphModel",
    "PackedAllowMask",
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
    "SamplingParams",
    "bitmask_word_count",
]


@dataclass(frozen=True)
class PackedAllowMask:
    """Bit-packed vocabulary allow-mask emitted by C++ SpecLogitsVerifyRunner.

    Layout matches SpecLogitsVerifyRunner:
    - ``packed_allow_mask``: int32 [R, ceil(V/32)]; bit ``v & 31`` of word ``v >> 5`` is 1=allow, 0=forbid.
    - ``logits_row_indices``: int32 [R] mapping compact row -> ``stream_idx * (P + 1) + offset``.
    - ``spec_cap``: int32 [B] clamped to ``[0, P]``.
    """

    packed_allow_mask: Any
    logits_row_indices: Any
    spec_cap: Any
    vocab_size: int

    def __post_init__(self) -> None:
        if type(self.vocab_size) is not int or self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive int, got {self.vocab_size!r}")


@dataclass(frozen=True)
class SamplingParams:
    """Per-stream target rejection sampling parameters (all aligned along batch B)."""

    do_sample: Any       # bool [B]
    temperature: Any     # float32 [B]
    top_k: Any           # int32 [B]
    top_p: Any           # float32 [B]
    prng_seed: Any       # uint32 [B]
    force_accept: Any    # bool [B]

    @classmethod
    def greedy(cls, batch_size: int, *, force_accept: bool = False) -> "SamplingParams":
        b = int(batch_size)
        return cls(
            do_sample=np.zeros((b,), dtype=np.bool_),
            temperature=np.ones((b,), dtype=np.float32),
            top_k=np.zeros((b,), dtype=np.int32),
            top_p=np.ones((b,), dtype=np.float32),
            prng_seed=np.arange(b, dtype=np.uint32),
            force_accept=np.full((b,), bool(force_accept), dtype=np.bool_),
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "SamplingParams":
        return cls(
            do_sample=np.asarray(raw["do_sample"], dtype=np.bool_),
            temperature=np.asarray(raw["temperature"], dtype=np.float32),
            top_k=np.asarray(raw["top_k"], dtype=np.int32),
            top_p=np.asarray(raw["top_p"], dtype=np.float32),
            prng_seed=np.asarray(raw["prng_seed"], dtype=np.uint32),
            force_accept=np.asarray(raw["force_accept"], dtype=np.bool_),
        )


@dataclass(frozen=True)
class Graph1Output:
    """Device-resident outputs retained in HBM across Graph 1 -> Graph 2."""

    hidden_dev: Any
    logits_dev: Any
    aux_dev: Optional[Any] = None
    num_seqs: int = 0
    propose_step: int = 0
    vocab_size: int = 0
    total_tokens: int = 0
    hidden_size: int = 0
    dp_ranks: Optional[Tuple[int, ...]] = None
    dp_size: int = 1


@dataclass(frozen=True)
class Graph2Request:
    """Typed request passed to Graph 2 after CPU async xgrammar completes."""

    hidden_handle: int
    logits_handle: int
    draft_tokens: Any                    # int32 [B, P]
    sampling: SamplingParams
    allow_mask: Optional[PackedAllowMask]
    spec_cap: Any                        # int32 [B]
    request_slots: Tuple[int, ...]
    draft_block_tables: Any
    draft_kv_lens: Any
    propose_steps: int
    draft_probs: Optional[Any] = None
    update_future_map: bool = True
    dp_ranks: Optional[Tuple[int, ...]] = None
    dp_size: int = 1


@dataclass(frozen=True)
class Graph2Result:
    """Tiny host-materializable outputs emitted by Graph 2."""

    accepted_tokens: Any                 # int32 [B, P + 1]
    accept_len: Any                      # int32 [B]
    next_draft_tokens: Any               # int32 [B, K]
    accepted_logprobs: Optional[Any] = None


@runtime_checkable
class ITpuTwoGraphModel(Protocol):
    """Runner protocol separating Stage 1 pipeline orchestration from model math."""

    def run_graph1_verify(self, inputs: Mapping[str, Any]) -> Graph1Output: ...

    def run_graph2_spec(
        self,
        req: Graph2Request,
        hidden_dev: Any,
        logits_dev: Any,
        aux_dev: Optional[Any] = None,
    ) -> Graph2Result: ...

    def update_future_map(
        self,
        request_slots: Sequence[int],
        accepted_tokens: Any,
        accept_len: Any,
        next_draft_tokens: Any,
    ) -> None: ...

    def on_async_reset(self) -> None: ...


class MockTwoGraphModel:
    """Deterministic fake ITpuTwoGraphModel with event trace and injectable failure hooks."""

    def __init__(
        self,
        *,
        hidden_size: int = 8,
        vocab_size: int = 64,
        propose_step: int = 2,
        propose_steps: int = 2,
        on_g1: Optional[Callable[[Mapping[str, Any]], None]] = None,
        on_g2: Optional[Callable[[Graph2Request], None]] = None,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.propose_step = int(propose_step)
        self.propose_steps = int(propose_steps)
        self.on_g1 = on_g1
        self.on_g2 = on_g2
        self.events: List[Tuple[str, Any]] = []
        self.future_map_state: Dict[int, Dict[str, Any]] = {}
        self._step_counter = 0

    def run_graph1_verify(self, inputs: Mapping[str, Any]) -> Graph1Output:
        if self.on_g1 is not None:
            self.on_g1(inputs)
        self._step_counter += 1
        num_seqs = int(inputs.get("num_seqs", len(inputs.get("seq_lens", [1]))))
        p_step = int(inputs.get("propose_step", self.propose_step))
        total_toks = int(inputs.get("total_tokens", num_seqs * (p_step + 1)))
        self.events.append(("g1", {"step": self._step_counter, "num_seqs": num_seqs, "total_tokens": total_toks}))
        hidden = np.full((total_toks, self.hidden_size), float(self._step_counter), dtype=np.float32)
        logits = np.zeros((total_toks, self.vocab_size), dtype=np.float32)
        logits[:, (self._step_counter * 3 + 1) % self.vocab_size] = 5.0
        dp_size = max(1, int(inputs.get(SPEC2G_INPUT_DP_SIZE, 1)))
        raw_ranks = inputs.get(SPEC2G_INPUT_DP_RANKS)
        dp_ranks = tuple(int(r) for r in raw_ranks) if (dp_size > 1 and raw_ranks is not None) else None
        return Graph1Output(
            hidden_dev=hidden,
            logits_dev=logits,
            aux_dev=None,
            num_seqs=num_seqs,
            propose_step=p_step,
            vocab_size=self.vocab_size,
            total_tokens=total_toks,
            hidden_size=self.hidden_size,
            dp_ranks=dp_ranks,
            dp_size=dp_size,
        )

    def run_graph2_spec(
        self,
        req: Graph2Request,
        hidden_dev: Any,
        logits_dev: Any,
        aux_dev: Optional[Any] = None,
    ) -> Graph2Result:
        del aux_dev
        if self.on_g2 is not None:
            self.on_g2(req)
        draft = np.asarray(req.draft_tokens, dtype=np.int32)
        b, p_step = draft.shape
        k_steps = int(req.propose_steps or self.propose_steps)
        assert hidden_dev.shape[0] >= b * (p_step + 1)
        assert logits_dev.shape[0] >= b * (p_step + 1)
        cap = np.asarray(req.spec_cap, dtype=np.int32)
        self.events.append(("g2", {
            "hidden_handle": req.hidden_handle,
            "logits_handle": req.logits_handle,
            "has_allow_mask": req.allow_mask is not None,
            "cap": cap.tolist(),
        }))
        accepted = np.zeros((b, p_step + 1), dtype=np.int32)
        accept_len = np.clip(cap + 1, 1, p_step + 1).astype(np.int32)
        for i in range(b):
            keep = int(accept_len[i]) - 1
            if keep > 0:
                accepted[i, :keep] = draft[i, :keep]
            accepted[i, keep] = int(np.argmax(logits_dev[i * (p_step + 1) + keep]))
        next_draft = (np.arange(k_steps, dtype=np.int32)[None, :] + accepted[:, :1] + 1) % self.vocab_size
        return Graph2Result(
            accepted_tokens=accepted,
            accept_len=accept_len,
            next_draft_tokens=next_draft.astype(np.int32),
        )

    def update_future_map(
        self,
        request_slots: Sequence[int],
        accepted_tokens: Any,
        accept_len: Any,
        next_draft_tokens: Any,
    ) -> None:
        self.events.append(("future_map", tuple(int(s) for s in request_slots)))
        for idx, slot in enumerate(request_slots):
            self.future_map_state[int(slot)] = {
                "accepted_tokens": np.asarray(accepted_tokens)[idx].tolist(),
                "accept_len": int(np.asarray(accept_len)[idx]),
                "next_draft_tokens": np.asarray(next_draft_tokens)[idx].tolist(),
            }

    def on_async_reset(self) -> None:
        self.events.append(("reset", None))
        self.future_map_state.clear()
