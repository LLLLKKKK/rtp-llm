# -*- coding: utf-8 -*-
"""Pure-python metrics for the JAX-layer perf benchmark: latency, skew, MFU / roofline, report rendering (L3)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

from rtp_llm.tpu.worker.bench.contracts import (
    MODEL_FLOP_PRESETS,
    HardwarePeakSpec,
    LatencySummary,
    ModelFlopSpec,
    PerfReport,
    PerfWorkloadSpec,
    SkewSummary,
    UtilizationSummary,
)

__all__ = [
    "resolve_model_flops",
    "compute_latency_summary",
    "compute_skew_summary",
    "estimate_step_flops",
    "estimate_step_hbm_bytes",
    "compute_utilization_summary",
    "format_markdown_table",
    "reports_to_json_payload",
    "TABLE_HEADER",
    "SCHEMA_NAME",
]

SCHEMA_NAME = "jax_perf_v1"
TABLE_HEADER = (
    "| name | phase | batch | p50_ms | p99_ms | tokens/s | MFU% | HBM% | regime | skew | recompile |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|"
)
_COMPUTE_BOUND_FACTOR = 1.2
_MEMORY_BOUND_FACTOR = 0.8


def resolve_model_flops(workload: PerfWorkloadSpec) -> ModelFlopSpec:
    """Return the explicit override if present, otherwise the preset for ``workload.model_name``."""
    if workload.model_flop_override is not None:
        return workload.model_flop_override
    try:
        return MODEL_FLOP_PRESETS[workload.model_name]
    except KeyError:
        known = sorted(MODEL_FLOP_PRESETS.keys())
        raise ValueError(f"unknown model_name {workload.model_name!r}; known presets: {known}") from None


def _nearest_rank(sorted_vals: List[float], pct: float) -> float:
    n = len(sorted_vals)
    rank = int(math.ceil(pct / 100.0 * n))
    rank = min(max(rank, 1), n)
    return sorted_vals[rank - 1]


def compute_latency_summary(samples_ms: Sequence[float]) -> LatencySummary:
    """Nearest-rank percentiles over ``samples_ms``; empty input is an error."""
    vals = sorted(float(v) for v in samples_ms)
    if not vals:
        raise ValueError("compute_latency_summary requires at least one sample")
    return LatencySummary(
        min_ms=vals[0],
        p50_ms=_nearest_rank(vals, 50.0),
        mean_ms=sum(vals) / len(vals),
        p90_ms=_nearest_rank(vals, 90.0),
        p99_ms=_nearest_rank(vals, 99.0),
        max_ms=vals[-1],
    )


def compute_skew_summary(rank_step_ms_rows: Sequence[Sequence[float]]) -> SkewSummary:
    """Cross-rank skew from rows of per-rank step ms (one row per iteration)."""
    rows = [list(r) for r in rank_step_ms_rows if len(r) > 0]
    if not rows:
        return SkewSummary(max_min_ratio=1.0, max_minus_min_ms=0.0, per_rank_mean_ms=())
    n_ranks = max(len(r) for r in rows)
    sums = [0.0] * n_ranks
    counts = [0] * n_ranks
    for row in rows:
        for rank, v in enumerate(row):
            sums[rank] += float(v)
            counts[rank] += 1
    means = tuple(sums[i] / counts[i] if counts[i] else 0.0 for i in range(n_ranks))
    hi, lo = max(means), min(means)
    ratio = hi / lo if lo > 0.0 else 1.0
    return SkewSummary(max_min_ratio=ratio, max_minus_min_ms=hi - lo, per_rank_mean_ms=means)


def estimate_step_flops(workload: PerfWorkloadSpec, model: ModelFlopSpec) -> float:
    """Analytic FLOPs for one global step (dense matmul on active params + attention score/value)."""
    tokens = float(workload.tokens_per_step())
    dense = 2.0 * model.active_params_b * 1e9 * tokens
    heads_dim = float(model.num_layers) * model.num_q_heads * model.head_dim
    if workload.phase == "prefill":
        # QK^T and PV, each 2*S^2*H*D per sequence, halved by the causal mask.
        attn = 2.0 * 2.0 * heads_dim * workload.batch_size * float(workload.prompt_len) ** 2 / 2.0
    else:
        attn = 4.0 * heads_dim * tokens * float(workload.kv_cache_len)
    return dense + attn


def estimate_step_hbm_bytes(workload: PerfWorkloadSpec, model: ModelFlopSpec) -> float:
    """Analytic HBM traffic for one global step: weights once, KV read (non-prefill) and KV write."""
    tokens = float(workload.tokens_per_step())
    kv_write = model.kv_bytes_per_token * tokens
    total = model.weight_bytes_active + kv_write
    if workload.phase != "prefill":
        total += model.kv_bytes_per_token * float(workload.kv_cache_len) * workload.batch_size
    return total


def _unknown_utilization() -> UtilizationSummary:
    return UtilizationSummary(
        tokens_per_sec=0.0,
        tokens_per_sec_per_chip=0.0,
        achieved_tflops_total=0.0,
        achieved_tflops_per_chip=0.0,
        mfu_pct=0.0,
        achieved_hbm_bw_gb_s_per_chip=0.0,
        hbm_bw_util_pct=0.0,
        arithmetic_intensity_flops_per_byte=0.0,
        bottleneck_regime="unknown",
    )


def _classify_regime(intensity: float, ridge: float) -> str:
    if ridge <= 0.0:
        return "unknown"
    if intensity > _COMPUTE_BOUND_FACTOR * ridge:
        return "compute"
    if intensity < _MEMORY_BOUND_FACTOR * ridge:
        return "memory"
    return "balanced"


def compute_utilization_summary(
    workload: PerfWorkloadSpec,
    model: ModelFlopSpec,
    hardware: HardwarePeakSpec,
    step_ms_mean: float,
    num_chips: int,
) -> UtilizationSummary:
    """MFU / HBM-bandwidth utilisation and roofline regime for a mean step time over ``num_chips`` devices."""
    if num_chips < 1:
        raise ValueError(f"num_chips must be >= 1, got {num_chips}")
    if step_ms_mean <= 0.0:
        return _unknown_utilization()
    step_s = step_ms_mean / 1000.0
    tokens = float(workload.tokens_per_step())
    flops = estimate_step_flops(workload, model)
    hbm_bytes = estimate_step_hbm_bytes(workload, model)
    peak_tflops_total = hardware.peak_tflops(model.precision) * num_chips
    achieved_total = flops / step_s / 1e12
    hbm_gb_s_per_chip = hbm_bytes / num_chips / step_s / 1e9
    intensity = flops / hbm_bytes if hbm_bytes > 0.0 else 0.0
    ridge = hardware.peak_tflops(model.precision) * 1e12 / (hardware.hbm_bw_gb_s_per_chip * 1e9)
    return UtilizationSummary(
        tokens_per_sec=tokens / step_s,
        tokens_per_sec_per_chip=tokens / step_s / num_chips,
        achieved_tflops_total=achieved_total,
        achieved_tflops_per_chip=achieved_total / num_chips,
        mfu_pct=achieved_total / peak_tflops_total * 100.0,
        achieved_hbm_bw_gb_s_per_chip=hbm_gb_s_per_chip,
        hbm_bw_util_pct=hbm_gb_s_per_chip / hardware.hbm_bw_gb_s_per_chip * 100.0,
        arithmetic_intensity_flops_per_byte=intensity,
        bottleneck_regime=_classify_regime(intensity, ridge),
    )


def format_markdown_table(reports: Sequence[PerfReport]) -> str:
    lines = [TABLE_HEADER]
    for report in reports:
        lines.append(report.format_table_row())
    return "\n".join(lines)


def _jsonable(value: Any) -> Any:
    t = type(value)
    if t is dict:
        return {str(k): _jsonable(v) for k, v in value.items()}
    if t is list or t is tuple:
        return [_jsonable(v) for v in value]
    if t is float or t is int or t is str or t is bool or value is None:
        return value
    return str(value)


def reports_to_json_payload(reports: Sequence[PerfReport]) -> Dict[str, Any]:
    return {"schema": SCHEMA_NAME, "reports": [_jsonable(r.to_dict()) for r in reports]}
