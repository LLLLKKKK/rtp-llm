# -*- coding: utf-8 -*-
"""Perf targets for the distributed JAX-layer benchmark: worker-runner adapter + jit-callable wrapper (L3).

``RunnerPerfAdapter`` drives a real worker runner (``qwen38``/``glm53``/... or the SPMD coordinator)
with synthetic inputs; ``CallableJaxPerfTarget`` wraps any ``jax.jit``-ed function for isolated
kernel/graph microbenchmarks.  jax is imported lazily so the module imports without it.
"""

from __future__ import annotations

import importlib
import time
from typing import Any, Callable, Dict, Optional, Tuple

from rtp_llm.tpu.worker.bench.contracts import (
    MODEL_FLOP_PRESETS,
    DistributedBenchSpec,
    DistributedRuntimeInfo,
    IJaxPerfTarget,
    ModelFlopSpec,
    PerfWorkloadSpec,
)
from rtp_llm.tpu.worker.bench.runner_inputs import build_synthetic_runner_inputs

__all__ = ["CallableJaxPerfTarget", "RunnerPerfAdapter", "build_synthetic_runner_inputs", "make_perf_target"]

_COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"
_FETCH_TIMEOUT_MS = 600_000


class _CompileEventCounter:
    """Process-wide count of XLA backend compiles via a lazily registered jax.monitoring listener."""

    def __init__(self) -> None:
        self.count = 0
        self.installed = False

    def on_event(self, event: str, duration: float, **kwargs: Any) -> None:
        if event == _COMPILE_EVENT:
            self.count += 1

    def install(self, jax_mod: Any) -> None:
        if self.installed:
            return
        try:
            jax_mod.monitoring.register_event_duration_secs_listener(self.on_event)
        except Exception:
            return
        self.installed = True


_COMPILE_COUNTER = _CompileEventCounter()


def _import_jax(jax_mod: Any) -> Any:
    if jax_mod is not None:
        return jax_mod
    try:
        return importlib.import_module("jax")
    except ImportError:
        return None


def _ms_since(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def _has(obj: Any, name: str) -> bool:
    return name in dir(obj)


class _JaxTargetBase:
    """Shared jax-facing helpers (runtime info, HBM, compile counting, blocking)."""

    def __init__(self, jax_mod: Any = None) -> None:
        self._jax_mod = jax_mod
        self._dist: Optional[DistributedBenchSpec] = None

    def _jax(self) -> Any:
        jax = _import_jax(self._jax_mod)
        if jax is not None:
            _COMPILE_COUNTER.install(jax)
        return jax

    def _runtime_info(self, dist: DistributedBenchSpec) -> DistributedRuntimeInfo:
        axes = tuple(
            (name, size)
            for name, size in (("dp", dist.mesh_dp), ("tp", dist.mesh_tp), ("ep", dist.mesh_ep), ("cp", dist.mesh_cp))
            if size > 1
        )
        jax = self._jax()
        if jax is None:
            return DistributedRuntimeInfo(
                dist.mode, dist.jax_process_id, dist.jax_num_processes, 0, 0, "unknown", axes
            )
        local = jax.local_devices()
        return DistributedRuntimeInfo(
            dist.mode,
            int(jax.process_index()),
            int(jax.process_count()),
            len(local),
            int(jax.device_count()),
            str(local[0].device_kind) if local else "unknown",
            axes,
        )

    def _block(self, tree: Any) -> None:
        jax = self._jax()
        if jax is not None:
            jax.block_until_ready(tree)

    def hbm_peak_bytes(self) -> Optional[int]:
        jax = self._jax()
        if jax is None:
            return None
        peaks = []
        for dev in jax.local_devices():
            try:
                stats = dev.memory_stats()
            except Exception:
                continue
            if stats is not None and "peak_bytes_in_use" in stats:
                peaks.append(int(stats["peak_bytes_in_use"]))
        return max(peaks) if peaks else None

    def monitored_compile_count(self) -> int:
        self._jax()
        return _COMPILE_COUNTER.count

    def _resolve_flops(self, workload: PerfWorkloadSpec) -> ModelFlopSpec:
        if workload.model_flop_override is not None:
            return workload.model_flop_override
        if workload.model_name not in MODEL_FLOP_PRESETS:
            raise ValueError(f"unknown model_name {workload.model_name!r}; presets: {sorted(MODEL_FLOP_PRESETS)}")
        return MODEL_FLOP_PRESETS[workload.model_name]

    def model_flop_spec(self, workload: PerfWorkloadSpec) -> ModelFlopSpec:
        return self._resolve_flops(workload)


class RunnerPerfAdapter(_JaxTargetBase):
    """Drive a worker runner (qwen38/glm53/qwen35/qwen3/spmd or ``module:Class``) with synthetic batches."""

    def __init__(self, runner_factory: Optional[Callable[[Dict[str, Any]], Any]] = None, jax_mod: Any = None) -> None:
        super().__init__(jax_mod)
        self._factory = runner_factory
        self._runner: Any = None
        self.config: Dict[str, Any] = {}

    # ---- lifecycle -------------------------------------------------------------------------
    def build_config(self, workload: PerfWorkloadSpec, dist: DistributedBenchSpec) -> Tuple[str, Dict[str, Any]]:
        """Return ``(runner_spec, config)``; SPMD-RPC wraps ``workload.runner`` in the ``spmd`` coordinator."""
        cfg: Dict[str, Any] = dict(workload.runner_config)
        cfg.update(dist.to_distributed_config())
        if dist.mode == "multihost_spmd_rpc":
            cfg["inner_runner"] = workload.runner
            cfg["spmd_peer_addrs"] = list(dist.spmd_peer_addrs)
            return "spmd", cfg
        return workload.runner, cfg

    def setup(self, workload: PerfWorkloadSpec, dist: DistributedBenchSpec) -> DistributedRuntimeInfo:
        dist.validate()
        workload.validate()
        self._dist = dist
        spec, cfg = self.build_config(workload, dist)
        self.config = cfg
        self._jax()
        if dist.mode == "multihost_jax":
            from rtp_llm.tpu.worker.runtime.distributed import ensure_jax_distributed_initialized

            ensure_jax_distributed_initialized(cfg, jax_mod=self._jax_mod)
        if self._factory is not None:
            runner = self._factory(cfg)
        else:
            from rtp_llm.tpu.worker.server_helpers import load_runner_class

            runner = load_runner_class(spec)(cfg)
        if _has(runner, "init_plan"):
            runner.init_plan()
        runner.init()
        self._runner = runner
        return self._runtime_info(dist)

    def teardown(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def _require_runner(self) -> Any:
        if self._runner is None:
            raise RuntimeError("RunnerPerfAdapter.setup() has not been called")
        return self._runner

    # ---- inputs ----------------------------------------------------------------------------
    def build_step_inputs(self, workload: PerfWorkloadSpec, iter_idx: int) -> Dict[str, Any]:
        cfg = self.config
        dp = self._dist.mesh_dp if self._dist is not None else 1
        return build_synthetic_runner_inputs(
            workload,
            page_size=int(cfg["page_size"]) if "page_size" in cfg else 16,
            max_blocks=int(cfg["synthetic_max_blocks"]) if "synthetic_max_blocks" in cfg else 4096,
            dp_size=dp if workload.batch_size % dp == 0 else 1,
            iter_idx=iter_idx,
        )

    # ---- execution -------------------------------------------------------------------------
    @staticmethod
    def _tokens(inputs: Dict[str, Any]) -> int:
        return len(inputs["token_ids"])

    def _phase_forward(self, runner: Any, workload: PerfWorkloadSpec) -> Callable[[Dict[str, Any]], Any]:
        if workload.phase == "mtp_round" and _has(runner, "mtp_commit_and_propose"):
            return runner.mtp_commit_and_propose
        return runner.forward

    def _can_split(self, runner: Any, workload: PerfWorkloadSpec) -> bool:
        """True when dispatch/materialize can be timed separately (non-async mixin runners, plain forward)."""
        if workload.phase == "mtp_round" and _has(runner, "mtp_commit_and_propose"):
            return False
        if not (_has(runner, "forward_dispatch") and _has(runner, "forward_materialize")):
            return False
        return not (_has(runner, "async_enabled") and runner.async_enabled)

    def _chain_ready(self, runner: Any) -> bool:
        return (
            _has(runner, "submit_async")
            and _has(runner, "fetch_async")
            and _has(runner, "async_enabled")
            and bool(runner.async_enabled)
        )

    def run_step_sync(self, inputs: Dict[str, Any], workload: PerfWorkloadSpec) -> Tuple[int, float, float]:
        runner = self._require_runner()
        tokens = self._tokens(inputs)
        if self._can_split(runner, workload):
            t0 = time.perf_counter()
            fut, meta = runner.forward_dispatch(inputs)
            dispatch_ms = _ms_since(t0)
            t1 = time.perf_counter()
            self._block(fut)
            runner.forward_materialize(fut, meta)
            return tokens, dispatch_ms, _ms_since(t1)
        fwd = self._phase_forward(runner, workload)
        t0 = time.perf_counter()
        out = fwd(inputs)
        dispatch_ms = _ms_since(t0)
        t1 = time.perf_counter()
        self._block(out)
        return tokens, dispatch_ms, _ms_since(t1)

    def submit_step_async(self, inputs: Dict[str, Any], workload: PerfWorkloadSpec) -> Tuple[Any, int, float]:
        runner = self._require_runner()
        tokens = self._tokens(inputs)
        t0 = time.perf_counter()
        if self._chain_ready(runner):
            handle: Any = ("chain", runner.submit_async(inputs))
        elif self._can_split(runner, workload):
            fut, meta = runner.forward_dispatch(inputs)
            handle = ("dispatch", fut, meta)
        else:
            handle = ("result", self._phase_forward(runner, workload)(inputs))
        return handle, tokens, _ms_since(t0)

    def await_step_async(self, handle: Any, workload: PerfWorkloadSpec) -> float:
        runner = self._require_runner()
        kind = handle[0]
        t0 = time.perf_counter()
        if kind == "chain":
            res = runner.fetch_async(handle[1], block=True, timeout_ms=_FETCH_TIMEOUT_MS)
            self._block(res)
        elif kind == "dispatch":
            self._block(handle[1])
            runner.forward_materialize(handle[1], handle[2])
        else:
            self._block(handle[1])
        return _ms_since(t0)

    # ---- introspection ---------------------------------------------------------------------
    def compile_count(self) -> int:
        runner = self._runner
        if runner is not None and _has(runner, "state"):
            try:
                state = runner.state()
            except Exception:
                state = {}
            if type(state) is dict and "compile_count" in state:
                return int(state["compile_count"])
        return self.monitored_compile_count()

    def xla_cost_analysis(self, workload: PerfWorkloadSpec) -> Dict[str, Any]:
        runner = self._runner
        if runner is None or not _has(runner, "xla_cost_analysis"):
            return {}
        try:
            out = runner.xla_cost_analysis()
        except Exception:
            return {}
        return dict(out) if type(out) is dict else {}


class CallableJaxPerfTarget(_JaxTargetBase):
    """Wrap an arbitrary (usually ``jax.jit``-ed) callable for isolated kernel/graph microbenchmarks."""

    def __init__(
        self,
        fn: Callable[..., Any],
        args_factory: Callable[[int], Tuple[Any, ...]],
        tokens_per_step: Optional[int] = None,
        flops_per_step: Optional[float] = None,
        bytes_per_step: Optional[float] = None,
        jax_mod: Any = None,
    ) -> None:
        super().__init__(jax_mod)
        self._fn = fn
        self._args_factory = args_factory
        self._tokens = tokens_per_step
        self._flops = flops_per_step
        self._bytes = bytes_per_step
        self._cost_cache: Optional[Dict[str, Any]] = None

    def setup(self, workload: PerfWorkloadSpec, dist: DistributedBenchSpec) -> DistributedRuntimeInfo:
        dist.validate()
        self._dist = dist
        return self._runtime_info(dist)

    def teardown(self) -> None:
        self._cost_cache = None

    def build_step_inputs(self, workload: PerfWorkloadSpec, iter_idx: int) -> Dict[str, Any]:
        return {"args": tuple(self._args_factory(iter_idx))}

    def _tokens_for(self, workload: PerfWorkloadSpec) -> int:
        return self._tokens if self._tokens is not None else workload.tokens_per_step()

    def run_step_sync(self, inputs: Dict[str, Any], workload: PerfWorkloadSpec) -> Tuple[int, float, float]:
        t0 = time.perf_counter()
        out = self._fn(*inputs["args"])
        dispatch_ms = _ms_since(t0)
        t1 = time.perf_counter()
        self._block(out)
        return self._tokens_for(workload), dispatch_ms, _ms_since(t1)

    def submit_step_async(self, inputs: Dict[str, Any], workload: PerfWorkloadSpec) -> Tuple[Any, int, float]:
        t0 = time.perf_counter()
        out = self._fn(*inputs["args"])
        return out, self._tokens_for(workload), _ms_since(t0)

    def await_step_async(self, handle: Any, workload: PerfWorkloadSpec) -> float:
        t0 = time.perf_counter()
        self._block(handle)
        return _ms_since(t0)

    def compile_count(self) -> int:
        try:
            return int(self._fn._cache_size())
        except Exception:
            return self.monitored_compile_count()

    def xla_cost_analysis(self, workload: PerfWorkloadSpec) -> Dict[str, Any]:
        if self._cost_cache is not None:
            return dict(self._cost_cache)
        cost: Dict[str, Any] = {}
        try:
            raw = self._fn.lower(*self._args_factory(0)).compile().cost_analysis()
            if type(raw) in (list, tuple) and raw:
                raw = raw[0]
            if type(raw) is dict:
                cost = {str(k): float(v) for k, v in raw.items() if type(v) in (int, float)}
        except Exception:
            cost = {}
        if self._flops is not None:
            cost["flops"] = float(self._flops)
        if self._bytes is not None:
            cost["bytes accessed"] = float(self._bytes)
        self._cost_cache = cost
        return dict(cost)

    def model_flop_spec(self, workload: PerfWorkloadSpec) -> ModelFlopSpec:
        if workload.model_flop_override is not None:
            return workload.model_flop_override
        return MODEL_FLOP_PRESETS[workload.model_name] if workload.model_name in MODEL_FLOP_PRESETS else MODEL_FLOP_PRESETS["mock"]


def make_perf_target(workload: PerfWorkloadSpec, dist: DistributedBenchSpec) -> IJaxPerfTarget:
    """Real-runner target factory (the ``mock`` runner is handled by the caller, not here)."""
    return RunnerPerfAdapter()
