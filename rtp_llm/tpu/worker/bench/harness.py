# -*- coding: utf-8 -*-
"""Distributed JAX-layer perf harness: warmup / measure loops, profiler window, report assembly (L3).

The harness is target-agnostic: everything device-specific lives behind ``IJaxPerfTarget``,
cross-rank coordination behind ``IDistributedBarrier`` and tracing behind ``IProfilerHook``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import sys
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.bench.contracts import (
    HARDWARE_SPECS,
    DistributedBenchSpec,
    IDistributedBarrier,
    IJaxPerfTarget,
    IProfilerHook,
    IterationSample,
    ModelFlopSpec,
    PerfReport,
    PerfWorkloadSpec,
)
from rtp_llm.tpu.worker.bench.metrics import (
    compute_latency_summary,
    compute_skew_summary,
    compute_utilization_summary,
    resolve_model_flops,
)

__all__ = ["JaxPerfHarness", "RecompileError", "run_perf_sweep"]


class RecompileError(RuntimeError):
    """Raised when a strict zero-recompile workload compiled during the measured window."""

    def __init__(self, message: str, report: PerfReport) -> None:
        super().__init__(message)
        self.report = report


class _ProfilerWindow:
    """Starts / stops the profiler exactly once around the configured measured-iteration window."""

    def __init__(self, profiler: IProfilerHook, trace_dir: Optional[str], start_iter: int, end_iter: int) -> None:
        self._profiler = profiler
        self._trace_dir = trace_dir
        self._start_iter = start_iter
        self._end_iter = end_iter
        self._active = False
        self._done = False

    @property
    def started(self) -> bool:
        return self._active or self._done

    @property
    def trace_dir(self) -> Optional[str]:
        return self._trace_dir if self.started else None

    def before(self, iter_idx: int) -> None:
        if self._trace_dir is None or self._active or self._done:
            return
        if iter_idx == self._start_iter:
            self._profiler.start(self._trace_dir)
            self._active = True

    def after(self, iter_idx: int) -> None:
        if self._active and iter_idx >= self._end_iter:
            self._active = False
            self._done = True
            self._profiler.stop()

    def close(self) -> None:
        if self._active:
            self._active = False
            self._done = True
            self._profiler.stop()


@dataclass
class _InFlight:
    iter_idx: int
    handle: Any
    tokens: int
    dispatch_ms: float
    barrier_ms: float
    t_submit: float


class JaxPerfHarness:
    def __init__(
        self,
        target: IJaxPerfTarget,
        barrier: IDistributedBarrier,
        profiler: IProfilerHook,
        dist: DistributedBenchSpec,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._target = target
        self._barrier = barrier
        self._profiler = profiler
        self._dist = dist
        self._clock = clock

    # ------------------------------------------------------------------ public
    def run(self, workload: PerfWorkloadSpec) -> PerfReport:
        workload.validate()
        self._dist.validate()
        info = self._target.setup(workload, self._dist)
        trace_dir = None
        if workload.profile_trace_dir is not None:
            trace_dir = f"{workload.profile_trace_dir}/rank{info.process_index}"
        window = _ProfilerWindow(self._profiler, trace_dir, workload.profile_start_iter, workload.profile_end_iter)
        try:
            self._warmup(workload)
            warmup_compiles = self._target.compile_count()
            self._barrier.barrier("start_measure")
            wall_start = self._clock()
            samples = self._measure(workload, window)
            wall_ms = (self._clock() - wall_start) * 1e3
            window.close()
            report = self._build_report(workload, info, warmup_compiles, samples, wall_ms, window.trace_dir)
            if workload.strict_zero_recompile and not report.zero_recompile_ok:
                raise RecompileError(
                    f"recompile detected in measured window for {workload.name}: "
                    f"compile_count delta={report.measure_compile_delta} (warmup={warmup_compiles})",
                    report,
                )
            return report
        finally:
            try:
                window.close()
            finally:
                self._target.teardown()

    # ------------------------------------------------------------------ loops
    def _warmup(self, workload: PerfWorkloadSpec) -> None:
        for i in range(workload.warmup_iters):
            inputs = self._target.build_step_inputs(workload, i)
            self._barrier.barrier(f"warmup_{i}")
            self._target.run_step_sync(inputs, workload)

    def _measure(self, workload: PerfWorkloadSpec, window: _ProfilerWindow) -> List[IterationSample]:
        if workload.async_depth <= 1:
            return self._measure_sync(workload, window)
        return self._measure_async(workload, window)

    def _measure_sync(self, workload: PerfWorkloadSpec, window: _ProfilerWindow) -> List[IterationSample]:
        samples: List[IterationSample] = []
        for i in range(workload.measure_iters):
            inputs = self._target.build_step_inputs(workload, i)
            window.before(i)
            barrier_ms = self._barrier.barrier(f"iter_{i}")
            t0 = self._clock()
            tokens, dispatch_ms, wait_ms = self._target.run_step_sync(inputs, workload)
            step_ms = (self._clock() - t0) * 1e3
            samples.append(self._record(i, step_ms, dispatch_ms, wait_ms, barrier_ms, tokens))
            window.after(i)
        return samples

    def _measure_async(self, workload: PerfWorkloadSpec, window: _ProfilerWindow) -> List[IterationSample]:
        samples: List[IterationSample] = []
        inflight: Deque[_InFlight] = deque()
        for i in range(workload.measure_iters):
            inputs = self._target.build_step_inputs(workload, i)
            window.before(i)
            while len(inflight) >= workload.async_depth:
                samples.append(self._complete(inflight.popleft(), workload, window))
            barrier_ms = self._barrier.barrier(f"iter_{i}")
            t_submit = self._clock()
            handle, tokens, dispatch_ms = self._target.submit_step_async(inputs, workload)
            inflight.append(_InFlight(i, handle, tokens, dispatch_ms, barrier_ms, t_submit))
        while inflight:
            samples.append(self._complete(inflight.popleft(), workload, window))
        return samples

    def _complete(self, item: _InFlight, workload: PerfWorkloadSpec, window: _ProfilerWindow) -> IterationSample:
        wait_ms = self._target.await_step_async(item.handle, workload)
        step_ms = (self._clock() - item.t_submit) * 1e3
        sample = self._record(item.iter_idx, step_ms, item.dispatch_ms, wait_ms, item.barrier_ms, item.tokens)
        window.after(item.iter_idx)
        return sample

    def _record(
        self, iter_idx: int, step_ms: float, dispatch_ms: float, wait_ms: float, barrier_ms: float, tokens: int
    ) -> IterationSample:
        rank_ms = tuple(float(v) for v in self._barrier.allgather_float(step_ms, f"step_{iter_idx}"))
        return IterationSample(
            iter_idx=iter_idx,
            step_ms=step_ms,
            dispatch_ms=dispatch_ms,
            device_wait_ms=wait_ms,
            barrier_ms=barrier_ms,
            tokens_processed=tokens,
            compile_count_after=self._target.compile_count(),
            rank_step_ms=rank_ms,
        )

    # ------------------------------------------------------------------ report
    def _model_flops(self, workload: PerfWorkloadSpec) -> ModelFlopSpec:
        spec: Optional[ModelFlopSpec] = None
        try:
            spec = self._target.model_flop_spec(workload)
        except Exception:
            spec = None
        if spec is None:
            spec = resolve_model_flops(workload)
        return spec

    def _xla_cost(self, workload: PerfWorkloadSpec) -> Dict[str, Any]:
        try:
            return self._target.xla_cost_analysis(workload)
        except Exception as exc:
            return {"error": str(exc)}

    def _build_report(
        self,
        workload: PerfWorkloadSpec,
        info: Any,
        warmup_compiles: int,
        samples: Sequence[IterationSample],
        wall_ms: float,
        trace_dir: Optional[str],
    ) -> PerfReport:
        hardware = HARDWARE_SPECS[workload.hardware_spec_name]
        model = self._model_flops(workload)
        step_series = [max(s.rank_step_ms) if len(s.rank_step_ms) > 1 else s.step_ms for s in samples]
        skew_rows: List[Tuple[float, ...]] = [s.rank_step_ms if s.rank_step_ms else (s.step_ms,) for s in samples]
        if workload.async_depth > 1:
            step_ms_mean = wall_ms / max(len(samples), 1)  # pipelined: throughput from wall clock
        else:
            step_ms_mean = sum(step_series) / len(step_series)
        delta = samples[-1].compile_count_after - warmup_compiles
        return PerfReport(
            workload=workload,
            runtime=info,
            hardware=hardware,
            model_flops=model,
            warmup_compile_count=warmup_compiles,
            measure_compile_delta=delta,
            zero_recompile_ok=delta == 0,
            latency=compute_latency_summary(step_series),
            skew=compute_skew_summary(skew_rows),
            utilization=compute_utilization_summary(workload, model, hardware, step_ms_mean, info.global_device_count),
            hbm_peak_bytes_per_chip=self._target.hbm_peak_bytes(),
            xla_cost_summary=self._xla_cost(workload),
            samples=tuple(samples),
            profile_trace_dir=trace_dir,
        )


def run_perf_sweep(
    harness_factory: Callable[[], JaxPerfHarness],
    workloads: Sequence[PerfWorkloadSpec],
    *,
    continue_on_error: bool = False,
) -> List[PerfReport]:
    reports: List[PerfReport] = []
    for workload in workloads:
        harness = harness_factory()
        try:
            reports.append(harness.run(workload))
        except RecompileError as exc:
            if not continue_on_error:
                raise
            print(f"[bench] recompile in {workload.name}: {exc}", file=sys.stderr)
            reports.append(exc.report)
        except Exception as exc:
            if not continue_on_error:
                raise
            print(f"[bench] skipped {workload.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return reports
