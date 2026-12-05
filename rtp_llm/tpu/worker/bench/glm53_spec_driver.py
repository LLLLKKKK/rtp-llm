# -*- coding: utf-8 -*-
"""Speculative-decoding round driver for GLM-5.3 and TPU runners (L3).

Supports both host-accept ``mtp_round`` (verify forward -> synthetic/greedy accept ->
``mtp_round_dispatch`` / ``mtp_commit_and_propose``) and 2-graph ``spec_2graph``
(``submit_graph1`` -> ``spec_accept_and_propose_submit`` -> ``spec_accept_and_propose_fetch``)
so ``bench_jax_perf`` can measure end-to-end speculative round latency and sweep
synthetic acceptance rates ``a in [0.0, 1.0]``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from rtp_llm.tpu.protocol import (
    INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_COMPUTE_LM_HEAD,
    INPUT_IS_TARGET_VERIFY,
    INPUT_Q_LENS,
    INPUT_RETURN_SAMPLED_TOKENS,
    MTP_INPUT_ACCEPTED_TOKENS,
    MTP_INPUT_DRAFT_BLOCK_TABLES,
    MTP_INPUT_DRAFT_KV_LENS,
    MTP_INPUT_NUM_TOKENS,
    MTP_INPUT_PAIRED_HIDDENS,
    MTP_INPUT_REQUEST_SLOTS,
    MTP_INPUT_SEED_TOKENS,
    MTP_INPUT_SKIP_WIRE_HIDDENS,
)
from rtp_llm.tpu.protocol_2graph import (
    SPEC2G_INPUT_DRAFT_BLOCK_TABLES,
    SPEC2G_INPUT_DRAFT_KV_LENS,
    SPEC2G_INPUT_DRAFT_TOKENS,
    SPEC2G_INPUT_HIDDEN_HANDLE,
    SPEC2G_INPUT_LOGITS_HANDLE,
    SPEC2G_INPUT_PROPOSE_STEPS,
    SPEC2G_INPUT_REQUEST_SLOTS,
    SPEC2G_INPUT_SPEC_CAP,
)
from rtp_llm.tpu.worker.bench.contracts import PerfWorkloadSpec

__all__ = [
    "Glm53SpecPerfDriver",
    "SpecRoundRecord",
    "expected_tokens_per_round",
    "sample_synthetic_accept_lengths",
]

_PHI_CONJ = 0.6180339887498949
_PHI_OFFSET = 0.3819660112501051


def expected_tokens_per_round(mtp_k: int, accept_rate: float) -> float:
    """Analytical expected tokens committed per round under truncated geometric acceptance."""
    p = max(0, int(mtp_k))
    a = float(accept_rate)
    if a < 0.0 or a > 1.0:
        raise ValueError(f"accept_rate must be in [0.0, 1.0], got {accept_rate}")
    if p == 0 or a == 0.0:
        return 1.0
    if a == 1.0:
        return float(p + 1)
    return (1.0 - (a ** (p + 1))) / (1.0 - a)


def sample_synthetic_accept_lengths(
    batch_size: int,
    mtp_k: int,
    accept_rate: float,
    *,
    iter_idx: int = 0,
) -> List[int]:
    """Sample deterministic low-discrepancy accept lengths in ``[1, mtp_k + 1]``.

    Uses a Weyl/golden-ratio quasi-random sequence inverted through the exact truncated
    geometric CDF so ``mean(lengths)`` converges quickly to
    ``sum_{i=0..mtp_k} accept_rate**i`` (exact ``1`` at ``0.0`` and ``mtp_k + 1`` at ``1.0``).
    """
    b = int(batch_size)
    p = max(0, int(mtp_k))
    a = float(accept_rate)
    if b < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if a < 0.0 or a > 1.0:
        raise ValueError(f"accept_rate must be in [0.0, 1.0], got {accept_rate}")
    if p == 0 or a <= 0.0:
        return [1] * b
    if a >= 1.0:
        return [p + 1] * b

    # Build cumulative probabilities P(L <= L_k) for L_k = 1..p; L_k = p + 1 takes remaining mass.
    cdfs: List[float] = []
    cum = 0.0
    for k in range(1, p + 1):
        cum += (a ** (k - 1)) * (1.0 - a)
        cdfs.append(cum)

    out: List[int] = []
    base = int(iter_idx) * b
    for row in range(b):
        idx = base + row + 1
        u = (idx * _PHI_CONJ + _PHI_OFFSET) % 1.0
        length = p + 1
        for k_idx, threshold in enumerate(cdfs):
            if u < threshold:
                length = k_idx + 1
                break
        out.append(length)
    return out


@dataclass(frozen=True)
class SpecRoundRecord:
    """Per-step timing and acceptance telemetry recorded by :class:`Glm53SpecPerfDriver`."""

    iter_idx: int
    phase: str
    accept_lens: List[int]
    verify_ms: float
    spec_ms: float
    used_two_graph: bool

    @property
    def mean_accept_len(self) -> float:
        return sum(self.accept_lens) / len(self.accept_lens) if self.accept_lens else 0.0


def _block_if_async(result: Any) -> Any:
    if result is None:
        return result
    if "block_until_ready" in dir(result):
        result.block_until_ready()
        return result
    if type(result) is dict:
        fut = result.get("round_future")
        if fut is not None and "block_until_ready" in dir(fut):
            fut.block_until_ready()
        return result
    if "round_future" in dir(result):
        fut = result.round_future
        if fut is not None and "block_until_ready" in dir(fut):
            fut.block_until_ready()
    return result


def _extract_paired_hiddens(verify_out: Any, accept_lens: Sequence[int]) -> Any:
    if type(verify_out) is dict:
        for key in ("paired_hiddens", "aux_hidden_states", "aux_hiddens", "hidden_states", "hiddens"):
            if key in verify_out and verify_out[key] is not None:
                return verify_out[key]
    total_acc = sum(int(x) for x in accept_lens)
    return [[0.0] for _ in range(max(1, total_acc))]


def _extract_sampled_rows(verify_out: Any, batch_size: int, q_len: int, seed_tokens: Sequence[int]) -> List[List[int]]:
    raw = None
    if type(verify_out) is dict:
        raw = verify_out.get("sampled_tokens")
        if raw is None:
            raw = verify_out.get("tokens")
    if type(raw) in (list, tuple) and len(raw) >= batch_size:
        if type(raw[0]) in (list, tuple):
            return [[int(v) for v in raw[r]] for r in range(batch_size)]
        if len(raw) >= batch_size * q_len:
            return [[int(raw[r * q_len + j]) for j in range(q_len)] for r in range(batch_size)]
    return [[int(seed_tokens[r]) + j for j in range(q_len)] for r in range(batch_size)]


def _extract_measured_accept_lens(spec_out: Any, fallback: Sequence[int]) -> List[int]:
    if type(spec_out) is dict:
        for key in ("accept_len", "accept_lens", "hidden_lens"):
            vals = spec_out.get(key)
            if type(vals) in (list, tuple) and vals:
                return [max(1, int(v)) for v in vals]
    if "hidden_lens" in dir(spec_out) and spec_out.hidden_lens:
        return [max(1, int(v)) for v in spec_out.hidden_lens]
    return [int(x) for x in fallback]


@dataclass
class Glm53SpecPerfDriver:
    """Drive synthetic ``mtp_round`` and ``spec_2graph`` steps with accept-rate sweeps."""

    accept_rate: float = 0.7
    records: List[SpecRoundRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        a = float(self.accept_rate)
        if a < 0.0 or a > 1.0:
            raise ValueError(f"accept_rate must be in [0.0, 1.0], got {self.accept_rate}")
        self.accept_rate = a

    def reset(self) -> None:
        self.records.clear()

    def build_verify_inputs(self, step_inputs: Mapping[str, Any], workload: PerfWorkloadSpec) -> Dict[str, Any]:
        verify_in = dict(step_inputs)
        verify_in[INPUT_IS_TARGET_VERIFY] = True
        verify_in[INPUT_COMPUTE_LM_HEAD] = True
        verify_in[INPUT_RETURN_SAMPLED_TOKENS] = True
        verify_in[INPUT_CAPTURE_AUX_HIDDEN] = True
        if INPUT_Q_LENS not in verify_in:
            verify_in[INPUT_Q_LENS] = [workload.mtp_k + 1] * workload.batch_size
        return verify_in

    def build_round_inputs(
        self,
        step_inputs: Mapping[str, Any],
        verify_out: Any,
        workload: PerfWorkloadSpec,
        *,
        iter_idx: int,
        accept_lens: Sequence[int],
    ) -> Dict[str, Any]:
        batch = workload.batch_size
        q_len = max(1, workload.mtp_k + 1)
        seeds = list(step_inputs.get(MTP_INPUT_SEED_TOKENS, [1] * batch))
        rows = _extract_sampled_rows(verify_out, batch, q_len, seeds)
        acc_tokens = [
            (rows[r][: accept_lens[r]] if len(rows[r]) >= accept_lens[r] else (rows[r] + [seeds[r]] * accept_lens[r])[: accept_lens[r]])
            for r in range(batch)
        ]
        round_in = dict(step_inputs)
        round_in[MTP_INPUT_REQUEST_SLOTS] = list(step_inputs.get(MTP_INPUT_REQUEST_SLOTS, list(range(batch))))
        round_in[MTP_INPUT_SEED_TOKENS] = seeds
        round_in[MTP_INPUT_ACCEPTED_TOKENS] = acc_tokens
        round_in[MTP_INPUT_DRAFT_BLOCK_TABLES] = [
            list(r) for r in step_inputs.get(MTP_INPUT_DRAFT_BLOCK_TABLES, step_inputs.get("block_tables", []))
        ]
        round_in[MTP_INPUT_DRAFT_KV_LENS] = list(
            step_inputs.get(MTP_INPUT_DRAFT_KV_LENS, step_inputs.get("seq_lens", [0] * batch))
        )
        round_in[MTP_INPUT_NUM_TOKENS] = q_len
        round_in[MTP_INPUT_SKIP_WIRE_HIDDENS] = True
        round_in[MTP_INPUT_PAIRED_HIDDENS] = _extract_paired_hiddens(verify_out, accept_lens)
        return round_in

    def _run_round_commit_propose(self, runner: Any, round_inputs: Dict[str, Any]) -> Any:
        if "mtp_round_dispatch" in dir(runner):
            return _block_if_async(runner.mtp_round_dispatch(round_inputs))
        if "mtp_commit_and_propose" in dir(runner):
            return _block_if_async(runner.mtp_commit_and_propose(round_inputs))
        return _block_if_async(runner.forward(round_inputs))

    def _run_two_graph_step(
        self, runner: Any, step_inputs: Mapping[str, Any], workload: PerfWorkloadSpec, *, iter_idx: int
    ) -> Dict[str, Any]:
        accept_lens = sample_synthetic_accept_lengths(
            workload.batch_size, workload.mtp_k, self.accept_rate, iter_idx=iter_idx
        )
        coord = runner._ensure_two_graph_coord() if "_ensure_two_graph_coord" in dir(runner) else None
        t0 = time.perf_counter()
        g1_out: Dict[str, Any]
        if coord is not None and "submit_graph1" in dir(coord):
            g1_out = coord.submit_graph1(step_inputs)
        elif "submit_graph1" in dir(runner):
            g1_out = runner.submit_graph1(step_inputs)
        else:
            verify_out = runner.forward(self.build_verify_inputs(step_inputs, workload))
            g1_out = verify_out if type(verify_out) is dict else {}
        t1 = time.perf_counter()

        has_handles = (
            SPEC2G_INPUT_HIDDEN_HANDLE in g1_out
            and SPEC2G_INPUT_LOGITS_HANDLE in g1_out
        ) or ("hidden_handle" in g1_out and "logits_handle" in g1_out)
        if not has_handles and coord is None and "spec_accept_and_propose_submit" not in dir(runner):
            round_in = self.build_round_inputs(
                step_inputs, g1_out, workload, iter_idx=iter_idx, accept_lens=accept_lens
            )
            t2 = time.perf_counter()
            spec_out = self._run_round_commit_propose(runner, round_in)
            t3 = time.perf_counter()
            return self._record_result(
                iter_idx=iter_idx,
                phase=workload.phase,
                accept_lens=accept_lens,
                verify_ms=(t1 - t0) * 1000.0,
                spec_ms=(t3 - t2) * 1000.0,
                used_two_graph=False,
                verify_out=g1_out,
                spec_out=spec_out,
            )

        g2_in = dict(step_inputs)
        if SPEC2G_INPUT_HIDDEN_HANDLE in g1_out:
            g2_in[SPEC2G_INPUT_HIDDEN_HANDLE] = g1_out[SPEC2G_INPUT_HIDDEN_HANDLE]
        elif "hidden_handle" in g1_out:
            g2_in[SPEC2G_INPUT_HIDDEN_HANDLE] = g1_out["hidden_handle"]
        if SPEC2G_INPUT_LOGITS_HANDLE in g1_out:
            g2_in[SPEC2G_INPUT_LOGITS_HANDLE] = g1_out[SPEC2G_INPUT_LOGITS_HANDLE]
        elif "logits_handle" in g1_out:
            g2_in[SPEC2G_INPUT_LOGITS_HANDLE] = g1_out["logits_handle"]
        if SPEC2G_INPUT_SPEC_CAP not in g2_in:
            g2_in[SPEC2G_INPUT_SPEC_CAP] = max(1, workload.mtp_k)
        if SPEC2G_INPUT_PROPOSE_STEPS not in g2_in:
            g2_in[SPEC2G_INPUT_PROPOSE_STEPS] = max(1, workload.mtp_k)
        if SPEC2G_INPUT_REQUEST_SLOTS not in g2_in:
            g2_in[SPEC2G_INPUT_REQUEST_SLOTS] = list(range(workload.batch_size))
        if SPEC2G_INPUT_DRAFT_BLOCK_TABLES not in g2_in:
            g2_in[SPEC2G_INPUT_DRAFT_BLOCK_TABLES] = [list(r) for r in step_inputs.get("block_tables", [])]
        if SPEC2G_INPUT_DRAFT_KV_LENS not in g2_in:
            g2_in[SPEC2G_INPUT_DRAFT_KV_LENS] = list(step_inputs.get("seq_lens", [0] * workload.batch_size))
        if SPEC2G_INPUT_DRAFT_TOKENS not in g2_in:
            g2_in[SPEC2G_INPUT_DRAFT_TOKENS] = [[1] * max(1, workload.mtp_k) for _ in range(workload.batch_size)]
        g2_in["synthetic_accept_lens"] = list(accept_lens)

        t2 = time.perf_counter()
        if "spec_accept_and_propose_submit" in dir(runner) and "spec_accept_and_propose_fetch" in dir(runner):
            sub = runner.spec_accept_and_propose_submit(g2_in)
            hdl = int(sub.get("handle", g2_in.get(SPEC2G_INPUT_HIDDEN_HANDLE, 0))) if type(sub) is dict else 0
            g2_out = runner.spec_accept_and_propose_fetch(hdl, block=True)
        elif coord is not None and "submit_graph2" in dir(coord):
            sub = coord.submit_graph2(g2_in)
            hdl = int(sub.get("handle", g2_in.get(SPEC2G_INPUT_HIDDEN_HANDLE, 0))) if type(sub) is dict else 0
            g2_out = coord.fetch_graph2(hdl, block=True) if "fetch_graph2" in dir(coord) else sub
        else:
            g2_out = runner.forward(g2_in)
        t3 = time.perf_counter()

        measured_lens = _extract_measured_accept_lens(g2_out, accept_lens)
        return self._record_result(
            iter_idx=iter_idx,
            phase=workload.phase,
            accept_lens=measured_lens,
            verify_ms=(t1 - t0) * 1000.0,
            spec_ms=(t3 - t2) * 1000.0,
            used_two_graph=True,
            verify_out=g1_out,
            spec_out=g2_out,
        )

    def _record_result(
        self,
        *,
        iter_idx: int,
        phase: str,
        accept_lens: List[int],
        verify_ms: float,
        spec_ms: float,
        used_two_graph: bool,
        verify_out: Any,
        spec_out: Any,
    ) -> Dict[str, Any]:
        rec = SpecRoundRecord(
            iter_idx=int(iter_idx),
            phase=str(phase),
            accept_lens=[int(x) for x in accept_lens],
            verify_ms=float(verify_ms),
            spec_ms=float(spec_ms),
            used_two_graph=bool(used_two_graph),
        )
        self.records.append(rec)
        return {
            "verify": verify_out,
            "spec": spec_out,
            "accept_lens": list(rec.accept_lens),
            "mean_accept_len": rec.mean_accept_len,
            "verify_ms": rec.verify_ms,
            "spec_ms": rec.spec_ms,
            "used_two_graph": rec.used_two_graph,
        }

    def step(
        self,
        runner: Any,
        step_inputs: Mapping[str, Any],
        workload: PerfWorkloadSpec,
        *,
        iter_idx: int = 0,
    ) -> Dict[str, Any]:
        """Execute one speculative verify + commit/propose round and record metrics."""
        if workload.phase == "spec_2graph":
            return self._run_two_graph_step(runner, step_inputs, workload, iter_idx=iter_idx)

        accept_lens = sample_synthetic_accept_lengths(
            workload.batch_size, workload.mtp_k, self.accept_rate, iter_idx=iter_idx
        )
        verify_in = self.build_verify_inputs(step_inputs, workload)
        t0 = time.perf_counter()
        verify_out = _block_if_async(runner.forward(verify_in))
        t1 = time.perf_counter()

        round_in = self.build_round_inputs(
            step_inputs, verify_out, workload, iter_idx=iter_idx, accept_lens=accept_lens
        )
        t2 = time.perf_counter()
        spec_out = self._run_round_commit_propose(runner, round_in)
        t3 = time.perf_counter()

        measured_lens = _extract_measured_accept_lens(spec_out, accept_lens)
        return self._record_result(
            iter_idx=iter_idx,
            phase=workload.phase,
            accept_lens=measured_lens,
            verify_ms=(t1 - t0) * 1000.0,
            spec_ms=(t3 - t2) * 1000.0,
            used_two_graph=False,
            verify_out=verify_out,
            spec_out=spec_out,
        )

    def summary(self) -> Dict[str, Any]:
        if not self.records:
            return {
                "rounds": 0,
                "accept_rate": self.accept_rate,
                "mean_accept_len": 0.0,
                "mean_verify_ms": 0.0,
                "mean_spec_ms": 0.0,
                "used_two_graph": False,
            }
        all_lens = [x for rec in self.records for x in rec.accept_lens]
        n = len(self.records)
        return {
            "rounds": n,
            "accept_rate": self.accept_rate,
            "mean_accept_len": (sum(all_lens) / len(all_lens)) if all_lens else 0.0,
            "mean_verify_ms": sum(rec.verify_ms for rec in self.records) / n,
            "mean_spec_ms": sum(rec.spec_ms for rec in self.records) / n,
            "used_two_graph": any(rec.used_two_graph for rec in self.records),
        }

    def accept_rate_sweep(
        self,
        runner: Any,
        inputs_fn: Callable[[int], Mapping[str, Any]],
        workload: PerfWorkloadSpec,
        *,
        accept_rates: Sequence[float] = (0.0, 0.7, 1.0),
        iters_per_rate: int = 8,
    ) -> List[Dict[str, Any]]:
        """Run synthetic speculative rounds across multiple accept rates and return summaries."""
        if int(iters_per_rate) < 1:
            raise ValueError(f"iters_per_rate must be >= 1, got {iters_per_rate}")
        out: List[Dict[str, Any]] = []
        orig_rate = self.accept_rate
        try:
            for rate in accept_rates:
                self.accept_rate = float(rate)
                self.reset()
                for it in range(int(iters_per_rate)):
                    self.step(runner, inputs_fn(it), workload, iter_idx=it)
                row = self.summary()
                row["expected_accept_len"] = expected_tokens_per_round(workload.mtp_k, self.accept_rate)
                out.append(row)
        finally:
            self.accept_rate = orig_rate
        return out
