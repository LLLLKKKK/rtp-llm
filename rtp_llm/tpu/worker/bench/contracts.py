# -*- coding: utf-8 -*-
"""Frozen contracts for the standalone distributed JAX-layer perf benchmark (L3).

Stage 0 SSOT: every other ``worker/bench`` module codes against these types and
``Protocol`` interfaces.  Hardware numbers are **per JAX device** (one TPU7x
device == one die; 8 devices per host).  Model presets are approximations used
only for MFU / roofline accounting; override via ``PerfWorkloadSpec.model_flop_override``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Protocol, Tuple

__all__ = [
    "HARDWARE_SPECS", "MODEL_FLOP_PRESETS", "PHASES", "DIST_MODES", "CPU_MOCK_SPEC", "TPU6E_SPEC", "TPU7X_SPEC",
    "HardwarePeakSpec", "ModelFlopSpec", "DistributedBenchSpec", "DistributedRuntimeInfo", "PerfWorkloadSpec",
    "IterationSample", "LatencySummary", "SkewSummary", "UtilizationSummary", "PerfReport",
    "IJaxPerfTarget", "IDistributedBarrier", "IProfilerHook",
]

PHASES: Tuple[str, ...] = ("prefill", "decode", "mixed", "mtp_verify", "mtp_round", "spec_2graph")
DIST_MODES: Tuple[str, ...] = ("single_host", "multihost_jax", "multihost_spmd_rpc", "mock_distributed")


@dataclass(frozen=True)
class HardwarePeakSpec:
    """Peak capabilities per JAX device."""

    name: str
    bf16_tflops_per_chip: float
    fp8_tflops_per_chip: float
    hbm_bw_gb_s_per_chip: float
    hbm_capacity_gib_per_chip: float
    ici_bw_gb_s_per_chip: float

    def peak_tflops(self, precision: str) -> float:
        return self.fp8_tflops_per_chip if precision in ("fp8", "int8", "mxfp8") else self.bf16_tflops_per_chip


TPU7X_SPEC = HardwarePeakSpec("tpu7x", 1153.0, 2307.0, 3690.0, 94.74, 600.0)
TPU6E_SPEC = HardwarePeakSpec("tpu6e", 918.0, 1836.0, 1640.0, 32.0, 400.0)
CPU_MOCK_SPEC = HardwarePeakSpec("cpu_mock", 1.0, 1.0, 50.0, 16.0, 10.0)
HARDWARE_SPECS: Dict[str, HardwarePeakSpec] = {s.name: s for s in (TPU7X_SPEC, TPU6E_SPEC, CPU_MOCK_SPEC)}


@dataclass(frozen=True)
class ModelFlopSpec:
    """Architecture numbers needed for analytic FLOP / byte estimates."""

    model_name: str
    active_params_b: float
    total_params_b: float
    num_layers: int
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    kv_bytes_per_token_per_layer: float
    weight_bytes_per_param: float = 2.0
    precision: str = "bf16"
    attn_span_cap: int = 0
    prefill_weight_bytes_override: float = 0.0
    replicated_weight_bytes_per_chip: float = 0.0
    per_chip_hbm_bytes_override: float = 0.0

    @property
    def weight_bytes_active(self) -> float:
        return self.active_params_b * 1e9 * self.weight_bytes_per_param

    @property
    def kv_bytes_per_token(self) -> float:
        return self.kv_bytes_per_token_per_layer * self.num_layers


# Approximate presets (B1 verifies against worker/models/*/config.py and may refine values only).
MODEL_FLOP_PRESETS: Dict[str, ModelFlopSpec] = {
    "qwen38": ModelFlopSpec(
        "qwen38",
        6.10,
        125.7,
        12,
        2560,
        24,
        2,
        256,
        2144.0,
        1.0,
        "fp8",
        attn_span_cap=2048,
        prefill_weight_bytes_override=1.24e11,
    ),
    "glm53": ModelFlopSpec(
        "glm53",
        40.3,
        744.0,
        78,
        6144,
        64,
        1,
        544,
        708.9,
        0.77,
        "fp8",
        attn_span_cap=2048,
    ),
    "qwen35": ModelFlopSpec("qwen35", 3.0, 35.0, 40, 2048, 16, 2, 256, 4096.0, 2.0, "bf16"),
    "qwen3": ModelFlopSpec("qwen3", 8.0, 8.0, 36, 4096, 32, 8, 128, 4096.0, 2.0, "bf16"),
    "mock": ModelFlopSpec("mock", 0.001, 0.001, 2, 64, 4, 2, 16, 128.0, 4.0, "bf16"),
}


@dataclass(frozen=True)
class DistributedBenchSpec:
    mode: str = "single_host"
    jax_coordinator_address: Optional[str] = None
    jax_num_processes: int = 1
    jax_process_id: int = 0
    jax_local_device_ids: Optional[Tuple[int, ...]] = None
    spmd_peer_addrs: Tuple[str, ...] = ()
    mesh_dp: int = 1
    mesh_tp: int = 1
    mesh_ep: int = 1
    mesh_cp: int = 1

    def validate(self) -> None:
        if self.mode not in DIST_MODES:
            raise ValueError(f"mode must be one of {DIST_MODES}, got {self.mode!r}")
        if self.jax_num_processes < 1 or not (0 <= self.jax_process_id < self.jax_num_processes):
            raise ValueError(f"bad process topology id={self.jax_process_id} n={self.jax_num_processes}")
        if self.mode in ("multihost_jax", "multihost_spmd_rpc") and self.jax_num_processes < 2:
            raise ValueError(f"mode={self.mode} requires jax_num_processes >= 2")
        if self.mode == "multihost_jax" and not self.jax_coordinator_address:
            raise ValueError("multihost_jax requires jax_coordinator_address")
        if self.mode == "multihost_spmd_rpc" and len(self.spmd_peer_addrs) != self.jax_num_processes - 1:
            raise ValueError("spmd_peer_addrs count must equal jax_num_processes - 1")
        for axis in (self.mesh_dp, self.mesh_tp, self.mesh_ep, self.mesh_cp):
            if axis < 1:
                raise ValueError("mesh axes must be >= 1")

    def to_distributed_config(self) -> Dict[str, Any]:
        """Config dict consumable by ``worker.runtime.distributed`` / ``SpmdCoordinatorRunner``."""
        cfg: Dict[str, Any] = {"jax_num_processes": self.jax_num_processes, "jax_process_id": self.jax_process_id}
        if self.jax_coordinator_address:
            cfg["jax_coordinator_address"] = self.jax_coordinator_address
        if self.jax_local_device_ids is not None:
            cfg["jax_local_device_ids"] = list(self.jax_local_device_ids)
        if self.spmd_peer_addrs:
            cfg["spmd_peer_addrs"] = list(self.spmd_peer_addrs)
        return cfg


@dataclass(frozen=True)
class DistributedRuntimeInfo:
    mode: str
    process_index: int
    process_count: int
    local_device_count: int
    global_device_count: int
    device_kind: str
    mesh_axes: Tuple[Tuple[str, int], ...] = ()


@dataclass(frozen=True)
class PerfWorkloadSpec:
    name: str
    runner: str
    phase: str
    batch_size: int
    prompt_len: int
    kv_cache_len: int = 0
    q_len: int = 1
    mtp_k: int = 0
    async_depth: int = 1
    warmup_iters: int = 3
    measure_iters: int = 10
    strict_zero_recompile: bool = True
    profile_trace_dir: Optional[str] = None
    profile_start_iter: int = 2
    profile_end_iter: int = 4
    runner_config: Dict[str, Any] = field(default_factory=dict)
    hardware_spec_name: str = "tpu7x"
    model_name: str = "mock"
    model_flop_override: Optional[ModelFlopSpec] = None
    num_chips: Optional[int] = None
    accept_rate: Optional[float] = None

    def validate(self) -> None:
        if self.phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}, got {self.phase!r}")
        if self.batch_size < 1 or self.prompt_len < 1 or self.q_len < 1:
            raise ValueError("batch_size/prompt_len/q_len must be >= 1")
        if self.async_depth < 1 or self.warmup_iters < 0 or self.measure_iters < 1:
            raise ValueError("async_depth>=1, warmup_iters>=0, measure_iters>=1 required")
        if self.profile_trace_dir is not None and not (0 <= self.profile_start_iter <= self.profile_end_iter):
            raise ValueError("invalid profile window")
        if self.hardware_spec_name not in HARDWARE_SPECS:
            raise ValueError(f"unknown hardware_spec_name {self.hardware_spec_name!r}")
        if self.num_chips is not None and int(self.num_chips) < 1:
            raise ValueError(f"num_chips must be >= 1, got {self.num_chips!r}")
        if self.accept_rate is not None and not (0.0 <= float(self.accept_rate) <= 1.0):
            raise ValueError(f"accept_rate must be in [0.0, 1.0], got {self.accept_rate!r}")
        if "async_max_in_flight" in self.runner_config and self.runner_config["async_max_in_flight"] is not None:
            max_if = int(self.runner_config["async_max_in_flight"])
            if max_if < 1 or self.async_depth > max_if:
                raise ValueError(f"async_depth={self.async_depth} exceeds async_max_in_flight={max_if}")
        if (
            self.phase == "spec_2graph"
            and "two_graph_max_in_flight" in self.runner_config
            and self.runner_config["two_graph_max_in_flight"] is not None
        ):
            max_2g = int(self.runner_config["two_graph_max_in_flight"])
            if max_2g < 1 or self.async_depth > max_2g:
                raise ValueError(f"async_depth={self.async_depth} exceeds two_graph_max_in_flight={max_2g}")

    def tokens_per_step(self) -> int:
        """Tokens *processed* per step across the global batch (denominator for tokens/s)."""
        if self.phase == "prefill":
            return self.batch_size * self.prompt_len
        if self.phase == "decode":
            return self.batch_size
        if self.phase == "mixed":
            return self.batch_size * max(self.q_len, 1)
        return self.batch_size * (self.mtp_k + 1)


@dataclass(frozen=True)
class IterationSample:
    iter_idx: int
    step_ms: float
    dispatch_ms: float
    device_wait_ms: float
    barrier_ms: float
    tokens_processed: int
    compile_count_after: int
    rank_step_ms: Tuple[float, ...] = ()


@dataclass(frozen=True)
class LatencySummary:
    min_ms: float
    p50_ms: float
    mean_ms: float
    p90_ms: float
    p99_ms: float
    max_ms: float


@dataclass(frozen=True)
class SkewSummary:
    max_min_ratio: float
    max_minus_min_ms: float
    per_rank_mean_ms: Tuple[float, ...]


@dataclass(frozen=True)
class UtilizationSummary:
    tokens_per_sec: float
    tokens_per_sec_per_chip: float
    achieved_tflops_total: float
    achieved_tflops_per_chip: float
    mfu_pct: float
    achieved_hbm_bw_gb_s_per_chip: float
    hbm_bw_util_pct: float
    arithmetic_intensity_flops_per_byte: float
    bottleneck_regime: str  # "compute" | "memory" | "balanced" | "unknown"


@dataclass(frozen=True)
class PerfReport:
    workload: PerfWorkloadSpec
    runtime: DistributedRuntimeInfo
    hardware: HardwarePeakSpec
    model_flops: ModelFlopSpec
    warmup_compile_count: int
    measure_compile_delta: int
    zero_recompile_ok: bool
    latency: LatencySummary
    skew: SkewSummary
    utilization: UtilizationSummary
    hbm_peak_bytes_per_chip: Optional[int] = None
    xla_cost_summary: Dict[str, Any] = field(default_factory=dict)
    samples: Tuple[IterationSample, ...] = ()
    profile_trace_dir: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def format_table_row(self) -> str:
        u, lat = self.utilization, self.latency
        return (
            f"| {self.workload.name} | {self.workload.phase} | B={self.workload.batch_size} "
            f"| {lat.p50_ms:.3f} | {lat.p99_ms:.3f} | {u.tokens_per_sec:.1f} | {u.mfu_pct:.2f} "
            f"| {u.hbm_bw_util_pct:.2f} | {u.bottleneck_regime} | {self.skew.max_min_ratio:.3f} "
            f"| {'OK' if self.zero_recompile_ok else 'RECOMPILE'} |"
        )


class IJaxPerfTarget(Protocol):
    """Something that can execute one timed step (runner adapter, jit callable, or mock)."""

    def setup(self, workload: PerfWorkloadSpec, dist: DistributedBenchSpec) -> DistributedRuntimeInfo: ...

    def build_step_inputs(self, workload: PerfWorkloadSpec, iter_idx: int) -> Dict[str, Any]: ...

    def run_step_sync(self, inputs: Dict[str, Any], workload: PerfWorkloadSpec) -> Tuple[int, float, float]:
        """Return (tokens_processed, dispatch_ms, device_wait_ms); blocks until device done."""
        ...

    def submit_step_async(self, inputs: Dict[str, Any], workload: PerfWorkloadSpec) -> Tuple[Any, int, float]:
        """Return (handle, tokens_processed, dispatch_ms); does not block on device."""
        ...

    def await_step_async(self, handle: Any, workload: PerfWorkloadSpec) -> float:
        """Block on handle; return device_wait_ms."""
        ...

    def compile_count(self) -> int: ...

    def hbm_peak_bytes(self) -> Optional[int]: ...

    def xla_cost_analysis(self, workload: PerfWorkloadSpec) -> Dict[str, Any]: ...

    def model_flop_spec(self, workload: PerfWorkloadSpec) -> ModelFlopSpec: ...

    def teardown(self) -> None: ...


class IDistributedBarrier(Protocol):
    def process_index(self) -> int: ...

    def process_count(self) -> int: ...

    def barrier(self, tag: str) -> float:
        """Block until all ranks arrive; return time spent waiting in ms."""
        ...

    def allgather_float(self, value: float, tag: str) -> Tuple[float, ...]:
        """Return the value contributed by every rank, ordered by process index."""
        ...


class IProfilerHook(Protocol):
    def start(self, logdir: str) -> None: ...

    def stop(self) -> None: ...
