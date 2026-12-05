# -*- coding: utf-8 -*-
"""Standalone distributed JAX-layer performance benchmark (L3).

Run from the CLI script ``rtp_llm/tpu/tests/worker/bench_jax_perf.py``.  Heavy deps
(jax / numpy) are imported lazily inside the submodules.
"""

from __future__ import annotations

from .contracts import (
    CPU_MOCK_SPEC, HARDWARE_SPECS, MODEL_FLOP_PRESETS, TPU6E_SPEC, TPU7X_SPEC, DistributedBenchSpec,
    DistributedRuntimeInfo, HardwarePeakSpec, IDistributedBarrier, IJaxPerfTarget, IProfilerHook, IterationSample,
    LatencySummary, ModelFlopSpec, PerfReport, PerfWorkloadSpec, SkewSummary, UtilizationSummary,
)
from .distributed_sync import (
    InProcessMockBarrier, JaxDistributedBarrier, JaxProfilerHook, MockJaxPerfTarget, MockProfilerHook,
    NoopProfilerHook, SingleProcessBarrier,
)
from .harness import JaxPerfHarness, RecompileError, run_perf_sweep
from .metrics import (
    compute_latency_summary, compute_skew_summary, compute_utilization_summary, format_markdown_table,
    reports_to_json_payload, resolve_model_flops,
)
from .runner_adapters import CallableJaxPerfTarget, RunnerPerfAdapter, build_synthetic_runner_inputs, make_perf_target

__all__ = [
    "CPU_MOCK_SPEC", "HARDWARE_SPECS", "MODEL_FLOP_PRESETS", "TPU6E_SPEC", "TPU7X_SPEC",
    "CallableJaxPerfTarget", "DistributedBenchSpec", "DistributedRuntimeInfo", "HardwarePeakSpec",
    "IDistributedBarrier", "IJaxPerfTarget", "IProfilerHook", "InProcessMockBarrier", "IterationSample",
    "JaxDistributedBarrier", "JaxPerfHarness", "JaxProfilerHook", "LatencySummary", "MockJaxPerfTarget",
    "MockProfilerHook", "ModelFlopSpec", "NoopProfilerHook", "PerfReport", "PerfWorkloadSpec", "RecompileError",
    "RunnerPerfAdapter", "SingleProcessBarrier", "SkewSummary", "UtilizationSummary",
    "build_synthetic_runner_inputs", "compute_latency_summary", "compute_skew_summary",
    "compute_utilization_summary", "format_markdown_table", "make_perf_target", "reports_to_json_payload",
    "resolve_model_flops", "run_perf_sweep",
]
