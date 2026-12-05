# -*- coding: utf-8 -*-
"""Barrier / profiler / mock-target implementations for the JAX-layer perf benchmark (L3)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from rtp_llm.tpu.worker.bench.contracts import (
    MODEL_FLOP_PRESETS,
    DistributedBenchSpec,
    DistributedRuntimeInfo,
    ModelFlopSpec,
    PerfWorkloadSpec,
)
from rtp_llm.tpu.worker.bench.metrics import estimate_step_flops, estimate_step_hbm_bytes

__all__ = [
    "SingleProcessBarrier",
    "JaxDistributedBarrier",
    "InProcessMockBarrier",
    "NoopProfilerHook",
    "JaxProfilerHook",
    "MockProfilerHook",
    "MockJaxPerfTarget",
]


class SingleProcessBarrier:
    """Trivial barrier for a single-process run."""

    def process_index(self) -> int:
        return 0

    def process_count(self) -> int:
        return 1

    def barrier(self, tag: str) -> float:
        del tag
        return 0.0

    def allgather_float(self, value: float, tag: str) -> Tuple[float, ...]:
        del tag
        return (float(value),)


class JaxDistributedBarrier:
    """Barrier backed by ``jax.distributed`` (multi-controller); jax is imported lazily."""

    def process_index(self) -> int:
        import jax

        return int(jax.process_index())

    def process_count(self) -> int:
        import jax

        return int(jax.process_count())

    def barrier(self, tag: str) -> float:
        from rtp_llm.tpu.worker.runtime.distributed import sync_global_devices_if_multihost

        t0 = time.perf_counter()
        sync_global_devices_if_multihost(str(tag))
        return (time.perf_counter() - t0) * 1000.0

    def allgather_float(self, value: float, tag: str) -> Tuple[float, ...]:
        del tag
        if self.process_count() <= 1:
            return (float(value),)
        import numpy as np
        from jax.experimental import multihost_utils

        gathered = multihost_utils.process_allgather(np.asarray([float(value)], np.float64))
        return tuple(float(x) for x in np.asarray(gathered).reshape(-1))


class _MockGroupState:
    """State shared by every rank of one in-process mock group."""

    def __init__(self, world_size: int, timeout_s: float) -> None:
        self.world_size = world_size
        self.timeout_s = timeout_s
        self.barrier = threading.Barrier(world_size, timeout=timeout_s)
        self.slots: List[float] = [0.0] * world_size


class InProcessMockBarrier:
    """Thread-based multi-rank barrier + allgather for tests (one instance per rank)."""

    def __init__(self, rank: int, state: _MockGroupState) -> None:
        self._rank = rank
        self._state = state

    @classmethod
    def create_group(cls, world_size: int, timeout_s: float = 30.0) -> List["InProcessMockBarrier"]:
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        state = _MockGroupState(world_size, float(timeout_s))
        return [cls(rank, state) for rank in range(world_size)]

    def process_index(self) -> int:
        return self._rank

    def process_count(self) -> int:
        return self._state.world_size

    def _wait(self, tag: str) -> None:
        try:
            self._state.barrier.wait(self._state.timeout_s)
        except threading.BrokenBarrierError:
            raise TimeoutError(
                f"InProcessMockBarrier rank={self._rank} tag={tag!r} timed out after {self._state.timeout_s}s"
            ) from None

    def barrier(self, tag: str) -> float:
        t0 = time.perf_counter()
        self._wait(tag)
        return (time.perf_counter() - t0) * 1000.0

    def allgather_float(self, value: float, tag: str) -> Tuple[float, ...]:
        self._state.slots[self._rank] = float(value)
        self._wait(tag)
        result = tuple(self._state.slots)
        # Second phase keeps a fast rank from overwriting its slot before slow ranks have read.
        self._wait(tag)
        return result


class NoopProfilerHook:
    def start(self, logdir: str) -> None:
        del logdir

    def stop(self) -> None:
        return None


class JaxProfilerHook:
    """Profiler hook delegating to the worker runner profiler control (lazy import)."""

    def start(self, logdir: str) -> None:
        from rtp_llm.tpu.worker.runtime.runner_base import runner_profile_control

        runner_profile_control(None, action="start", logdir=logdir)

    def stop(self) -> None:
        from rtp_llm.tpu.worker.runtime.runner_base import runner_profile_control

        runner_profile_control(None, action="stop")


class MockProfilerHook:
    def __init__(self) -> None:
        self.events: List[Tuple[str, ...]] = []

    def start(self, logdir: str) -> None:
        self.events.append(("start", logdir))

    def stop(self) -> None:
        self.events.append(("stop",))


@dataclass(frozen=True)
class _MockHandle:
    deadline_s: float


class MockJaxPerfTarget:
    """Deterministic, jax-free ``IJaxPerfTarget`` used by harness tests and CPU smoke runs."""

    def __init__(
        self,
        step_ms: float = 1.0,
        dispatch_frac: float = 0.2,
        rank: int = 0,
        rank_delay_ms: float = 0.0,
        compile_after_calls: Optional[int] = None,
        warmup_compiles: int = 1,
        hbm_peak: int = 1 << 30,
        flops_per_step: Optional[float] = None,
        model_override: Optional[ModelFlopSpec] = None,
    ) -> None:
        self._step_ms = float(step_ms)
        self._dispatch_frac = min(max(float(dispatch_frac), 0.0), 1.0)
        self._rank = rank
        self._rank_delay_ms = float(rank_delay_ms)
        self._compile_after_calls = compile_after_calls
        self._warmup_compiles = warmup_compiles
        self._hbm_peak = hbm_peak
        self._flops_per_step = flops_per_step
        self._model_override = model_override
        self._calls = 0
        self._compiles = 0
        self._dist: Optional[DistributedBenchSpec] = None

    def setup(self, workload: PerfWorkloadSpec, dist: DistributedBenchSpec) -> DistributedRuntimeInfo:
        del workload
        self._dist = dist
        return DistributedRuntimeInfo(
            mode=dist.mode,
            process_index=self._rank,
            process_count=dist.jax_num_processes,
            local_device_count=1,
            global_device_count=dist.jax_num_processes,
            device_kind="mock",
        )

    def build_step_inputs(self, workload: PerfWorkloadSpec, iter_idx: int) -> Dict[str, Any]:
        return {"iter_idx": iter_idx, "tokens": workload.tokens_per_step()}

    def _total_ms(self) -> float:
        return self._step_ms + self._rank_delay_ms

    def _register_call(self) -> None:
        idx = self._calls
        self._calls += 1
        if idx == 0:
            self._compiles = self._warmup_compiles
        if self._compile_after_calls is not None and idx == self._compile_after_calls:
            self._compiles += 1

    def run_step_sync(self, inputs: Dict[str, Any], workload: PerfWorkloadSpec) -> Tuple[int, float, float]:
        del inputs
        self._register_call()
        total_ms = self._total_ms()
        time.sleep(total_ms / 1000.0)
        dispatch_ms = total_ms * self._dispatch_frac
        return workload.tokens_per_step(), dispatch_ms, total_ms - dispatch_ms

    def submit_step_async(self, inputs: Dict[str, Any], workload: PerfWorkloadSpec) -> Tuple[Any, int, float]:
        del inputs
        self._register_call()
        start = time.perf_counter()
        total_ms = self._total_ms()
        dispatch_ms = total_ms * self._dispatch_frac
        time.sleep(dispatch_ms / 1000.0)
        handle = _MockHandle(deadline_s=start + total_ms / 1000.0)
        return handle, workload.tokens_per_step(), dispatch_ms

    def await_step_async(self, handle: Any, workload: PerfWorkloadSpec) -> float:
        del workload
        t0 = time.perf_counter()
        remaining = handle.deadline_s - t0
        if remaining > 0.0:
            time.sleep(remaining)
        return (time.perf_counter() - t0) * 1000.0

    def compile_count(self) -> int:
        return self._compiles

    def hbm_peak_bytes(self) -> Optional[int]:
        return self._hbm_peak

    def model_flop_spec(self, workload: PerfWorkloadSpec) -> ModelFlopSpec:
        if workload.model_flop_override is not None:
            return workload.model_flop_override
        if self._model_override is not None:
            return self._model_override
        return MODEL_FLOP_PRESETS["mock"]

    def xla_cost_analysis(self, workload: PerfWorkloadSpec) -> Dict[str, Any]:
        model = self.model_flop_spec(workload)
        flops = self._flops_per_step
        if flops is None:
            flops = estimate_step_flops(workload, model)
        return {"flops": float(flops), "bytes accessed": float(estimate_step_hbm_bytes(workload, model))}

    def teardown(self) -> None:
        self._dist = None
