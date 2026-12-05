# -*- coding: utf-8 -*-
"""Unit tests for the JAX perf harness + CLI parsing; local fakes only (no sibling bench modules)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import pytest

from rtp_llm.tpu.worker.bench.cli import (
    build_arg_parser,
    build_dist_spec,
    parse_mesh,
    parse_workloads_from_args,
)
from rtp_llm.tpu.worker.bench.contracts import (
    MODEL_FLOP_PRESETS,
    DistributedBenchSpec,
    DistributedRuntimeInfo,
    ModelFlopSpec,
    PerfWorkloadSpec,
)
from rtp_llm.tpu.worker.bench.harness import JaxPerfHarness, RecompileError, run_perf_sweep


class FakeClock:
    """Each call advances 1 ms so every timed region measures exactly 1 ms (or a multiple)."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 0.001
        return self.t


class FakeTarget:
    def __init__(self, compile_after_steps: Optional[Set[int]] = None, fail_on_step: Optional[int] = None,
                 cost_error: bool = False) -> None:
        self.compile_after_steps = compile_after_steps or set()
        self.fail_on_step = fail_on_step
        self.cost_error = cost_error
        self.calls: List[str] = []
        self.sync_steps = 0
        self.async_submits = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.awaited: List[int] = []
        self.torn_down = 0
        self.compiles = 1

    def setup(self, workload: PerfWorkloadSpec, dist: DistributedBenchSpec) -> DistributedRuntimeInfo:
        self.calls.append("setup")
        return DistributedRuntimeInfo("single_host", 0, 1, 8, 8, "cpu")

    def build_step_inputs(self, workload: PerfWorkloadSpec, iter_idx: int) -> Dict[str, Any]:
        return {"i": iter_idx}

    def _bump(self) -> None:
        step = self.sync_steps + self.async_submits
        if self.fail_on_step is not None and step == self.fail_on_step:
            raise RuntimeError("boom")
        if step in self.compile_after_steps:
            self.compiles += 1

    def run_step_sync(self, inputs: Dict[str, Any], workload: PerfWorkloadSpec) -> Tuple[int, float, float]:
        self._bump()
        self.sync_steps += 1
        return workload.tokens_per_step(), 0.1, 0.9

    def submit_step_async(self, inputs: Dict[str, Any], workload: PerfWorkloadSpec) -> Tuple[Any, int, float]:
        self._bump()
        handle = self.async_submits
        self.async_submits += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        return handle, workload.tokens_per_step(), 0.1

    def await_step_async(self, handle: Any, workload: PerfWorkloadSpec) -> float:
        self.in_flight -= 1
        self.awaited.append(handle)
        return 0.5

    def compile_count(self) -> int:
        return self.compiles

    def hbm_peak_bytes(self) -> Optional[int]:
        return 123

    def xla_cost_analysis(self, workload: PerfWorkloadSpec) -> Dict[str, Any]:
        if self.cost_error:
            raise ValueError("no cost")
        return {"flops": 1.0}

    def model_flop_spec(self, workload: PerfWorkloadSpec) -> ModelFlopSpec:
        return MODEL_FLOP_PRESETS["mock"]

    def teardown(self) -> None:
        self.torn_down += 1


class FakeBarrier:
    def __init__(self, ranks: int = 1, peer_scale: float = 2.0) -> None:
        self.ranks = ranks
        self.peer_scale = peer_scale
        self.tags: List[str] = []
        self.gather_tags: List[str] = []

    def process_index(self) -> int:
        return 0

    def process_count(self) -> int:
        return self.ranks

    def barrier(self, tag: str) -> float:
        self.tags.append(tag)
        return 0.25

    def allgather_float(self, value: float, tag: str) -> Tuple[float, ...]:
        self.gather_tags.append(tag)
        return tuple([value] + [value * self.peer_scale] * (self.ranks - 1))


class FakeProfiler:
    def __init__(self) -> None:
        self.events: List[Tuple[str, Optional[str]]] = []

    def start(self, logdir: str) -> None:
        self.events.append(("start", logdir))

    def stop(self) -> None:
        self.events.append(("stop", None))


def _wl(**kw: Any) -> PerfWorkloadSpec:
    base: Dict[str, Any] = dict(
        name="t", runner="mock", phase="decode", batch_size=2, prompt_len=16,
        warmup_iters=2, measure_iters=5, hardware_spec_name="cpu_mock",
    )
    base.update(kw)
    return PerfWorkloadSpec(**base)


def _harness(target: FakeTarget, barrier: Optional[FakeBarrier] = None, profiler: Optional[FakeProfiler] = None):
    return JaxPerfHarness(
        target, barrier or FakeBarrier(1), profiler or FakeProfiler(), DistributedBenchSpec(), clock=FakeClock()
    )


# --------------------------------------------------------------------------- harness
def test_warmup_measure_isolation() -> None:
    tgt, bar = FakeTarget(), FakeBarrier(1)
    report = _harness(tgt, bar).run(_wl(warmup_iters=3, measure_iters=4))
    assert tgt.sync_steps == 7
    assert len(report.samples) == 4
    assert [s.iter_idx for s in report.samples] == [0, 1, 2, 3]
    assert bar.tags[:3] == ["warmup_0", "warmup_1", "warmup_2"]
    assert "start_measure" in bar.tags
    assert report.zero_recompile_ok and report.measure_compile_delta == 0
    assert report.hbm_peak_bytes_per_chip == 123
    assert report.xla_cost_summary == {"flops": 1.0}
    assert report.runtime.global_device_count == 8
    assert all(abs(s.step_ms - 1.0) < 1e-6 for s in report.samples)
    assert all(s.barrier_ms == 0.25 for s in report.samples)
    assert tgt.torn_down == 1


def test_async_sliding_window() -> None:
    tgt = FakeTarget()
    report = _harness(tgt).run(_wl(async_depth=2, measure_iters=6, warmup_iters=1))
    assert tgt.max_in_flight == 2
    assert tgt.in_flight == 0
    assert sorted(tgt.awaited) == list(range(6))
    assert len(report.samples) == 6
    assert sorted(s.iter_idx for s in report.samples) == list(range(6))
    assert tgt.sync_steps == 1  # warmup stays on the sync path


def test_strict_recompile_raises_with_report() -> None:
    tgt = FakeTarget(compile_after_steps={4})  # warmup=2 -> measured step index 2
    with pytest.raises(RecompileError) as ei:
        _harness(tgt).run(_wl(strict_zero_recompile=True))
    assert "recompile" in str(ei.value)
    assert "delta=1" in str(ei.value)
    rep = ei.value.report
    assert rep.measure_compile_delta == 1 and not rep.zero_recompile_ok
    assert tgt.torn_down == 1


def test_nonstrict_recompile_returns_report() -> None:
    tgt = FakeTarget(compile_after_steps={3, 5})
    report = _harness(tgt).run(_wl(strict_zero_recompile=False))
    assert report.measure_compile_delta == 2
    assert report.zero_recompile_ok is False


def test_warmup_compiles_not_counted() -> None:
    tgt = FakeTarget(compile_after_steps={0, 1})  # compiles during warmup only
    report = _harness(tgt).run(_wl())
    assert report.warmup_compile_count == 3
    assert report.measure_compile_delta == 0


def test_profiler_window_once() -> None:
    prof = FakeProfiler()
    wl = _wl(measure_iters=8, profile_trace_dir="/tmp/tr", profile_start_iter=2, profile_end_iter=4)
    report = _harness(FakeTarget(), profiler=prof).run(wl)
    assert prof.events == [("start", "/tmp/tr/rank0"), ("stop", None)]
    assert report.profile_trace_dir == "/tmp/tr/rank0"


def test_profiler_not_started_without_dir() -> None:
    prof = FakeProfiler()
    report = _harness(FakeTarget(), profiler=prof).run(_wl(measure_iters=8))
    assert prof.events == []
    assert report.profile_trace_dir is None


def test_profiler_stopped_in_finally_on_exception() -> None:
    prof, tgt = FakeProfiler(), FakeTarget(fail_on_step=2 + 3)  # warmup 2 + measured iter 3
    wl = _wl(measure_iters=8, profile_trace_dir="/tmp/tr", profile_start_iter=1, profile_end_iter=6)
    with pytest.raises(RuntimeError, match="boom"):
        _harness(tgt, profiler=prof).run(wl)
    assert [e[0] for e in prof.events] == ["start", "stop"]
    assert tgt.torn_down == 1


def test_profiler_window_beyond_run_stops_at_end() -> None:
    prof = FakeProfiler()
    wl = _wl(measure_iters=3, profile_trace_dir="/tmp/tr", profile_start_iter=1, profile_end_iter=10)
    _harness(FakeTarget(), profiler=prof).run(wl)
    assert [e[0] for e in prof.events] == ["start", "stop"]


def test_teardown_called_when_setup_succeeds_and_step_fails() -> None:
    tgt = FakeTarget(fail_on_step=0)
    with pytest.raises(RuntimeError):
        _harness(tgt).run(_wl())
    assert tgt.torn_down == 1


def test_rank_skew_from_allgather() -> None:
    bar = FakeBarrier(ranks=2, peer_scale=2.0)
    report = _harness(FakeTarget(), bar).run(_wl())
    assert all(len(s.rank_step_ms) == 2 for s in report.samples)
    assert report.skew.max_min_ratio > 1.5
    assert len(report.skew.per_rank_mean_ms) == 2
    assert report.latency.p50_ms == pytest.approx(2.0)  # max across ranks per iteration
    assert bar.gather_tags == [f"step_{i}" for i in range(5)]


def test_xla_cost_error_wrapped() -> None:
    report = _harness(FakeTarget(cost_error=True)).run(_wl())
    assert "no cost" in report.xla_cost_summary["error"]


def test_invalid_workload_rejected_before_setup() -> None:
    tgt = FakeTarget()
    with pytest.raises(ValueError):
        _harness(tgt).run(_wl(phase="bogus"))
    assert tgt.calls == []


def test_sweep_fresh_harness_and_continue_on_error() -> None:
    targets: List[FakeTarget] = []

    def factory() -> JaxPerfHarness:
        idx = len(targets)
        if idx == 0:
            tgt = FakeTarget(compile_after_steps={3})
        elif idx == 1:
            tgt = FakeTarget(fail_on_step=0)
        else:
            tgt = FakeTarget()
        targets.append(tgt)
        return _harness(tgt)

    wls = [_wl(name="a"), _wl(name="b"), _wl(name="c")]
    reports = run_perf_sweep(factory, wls, continue_on_error=True)
    assert [r.workload.name for r in reports] == ["a", "c"]
    assert reports[0].zero_recompile_ok is False
    assert len(targets) == 3 and all(t.torn_down == 1 for t in targets)


def test_sweep_raises_without_continue() -> None:
    with pytest.raises(RuntimeError, match="boom"):
        run_perf_sweep(lambda: _harness(FakeTarget(fail_on_step=0)), [_wl()])
    with pytest.raises(RecompileError):
        run_perf_sweep(lambda: _harness(FakeTarget(compile_after_steps={3})), [_wl()])


# --------------------------------------------------------------------------- cli parsing
def _args(*argv: str):
    return build_arg_parser().parse_args(list(argv))


def test_parse_workloads_matrix_and_names() -> None:
    args = _args("--runner", "qwen38", "--phase", "prefill,decode", "--batch-sizes", "1,8",
                 "--prompt-lens", "128,512", "--kv-cache-lens", "0,64")
    wls = parse_workloads_from_args(args)
    assert len(wls) == 2 * 2 * 2 * 2
    assert wls[0].name == "qwen38-prefill-b1-p128-kv0"
    assert wls[-1].name == "qwen38-decode-b8-p512-kv64"
    assert all(w.model_name == "qwen38" and w.strict_zero_recompile for w in wls)
    assert wls[0].warmup_iters == 3 and wls[0].measure_iters == 10


def test_parse_workloads_defaults_and_flags() -> None:
    wls = parse_workloads_from_args(_args("--runner", "pkg.mod:Cls", "--allow-recompile", "--async-depth", "2"))
    assert [w.phase for w in wls] == ["prefill", "decode"]
    assert wls[0].model_name == "mock" and wls[0].hardware_spec_name == "tpu7x"
    assert wls[0].async_depth == 2 and not wls[0].strict_zero_recompile


def test_parse_workloads_dry_run_overrides() -> None:
    wls = parse_workloads_from_args(_args("--runner", "qwen38", "--dry-run"))
    assert all(w.runner == "mock" and w.hardware_spec_name == "cpu_mock" for w in wls)
    assert wls[0].warmup_iters == 1 and wls[0].measure_iters == 3


def test_parse_workloads_runner_config_json(tmp_path) -> None:
    wls = parse_workloads_from_args(_args("--runner-config-json", '{"a": 1}'))
    assert wls[0].runner_config == {"a": 1}
    cfg = tmp_path / "c.json"
    cfg.write_text('{"b": 2}')
    wls = parse_workloads_from_args(_args("--runner-config-json", f"@{cfg}"))
    assert wls[0].runner_config == {"b": 2}
    with pytest.raises(ValueError):
        parse_workloads_from_args(_args("--runner-config-json", "[1]"))


def test_parse_workloads_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        parse_workloads_from_args(_args("--phase", "nope"))
    with pytest.raises(ValueError):
        parse_workloads_from_args(_args("--batch-sizes", "a"))
    with pytest.raises(ValueError):
        parse_workloads_from_args(_args("--hardware", "h100"))


def test_parse_mesh() -> None:
    assert parse_mesh("dp=1,tp=8,ep=1,cp=1") == (1, 8, 1, 1)
    assert parse_mesh("tp=4,ep=2") == (1, 4, 2, 1)
    with pytest.raises(ValueError):
        parse_mesh("xx=2")
    with pytest.raises(ValueError):
        parse_mesh("tp=0")
    with pytest.raises(ValueError):
        parse_mesh("tp")


def test_build_dist_spec_modes() -> None:
    spec = build_dist_spec(_args("--mesh", "tp=8"))
    assert spec.mode == "single_host" and spec.mesh_tp == 8 and spec.jax_num_processes == 1
    spec = build_dist_spec(_args("--jax-num-processes", "2", "--jax-process-id", "1",
                                 "--jax-coordinator-address", "h:1234", "--jax-local-device-ids", "0,1"))
    assert spec.mode == "multihost_jax" and spec.jax_process_id == 1 and spec.jax_local_device_ids == (0, 1)
    spec = build_dist_spec(_args("--mock-ranks", "3"))
    assert spec.mode == "mock_distributed" and spec.jax_num_processes == 3
    spec = build_dist_spec(_args("--dist-mode", "multihost_spmd_rpc", "--jax-num-processes", "2",
                                 "--spmd-peer-addrs", "a:1"))
    assert spec.spmd_peer_addrs == ("a:1",)
    with pytest.raises(ValueError):
        build_dist_spec(_args("--jax-num-processes", "2"))  # multihost_jax needs coordinator


def test_help_text_has_no_forbidden_hint() -> None:
    text = build_arg_parser().format_help()
    assert "-m rtp_llm.tpu." not in text
    assert "bench_jax_perf.py" in text


def test_s6_cli_flags_parsed() -> None:
    args = _args(
        "--runner",
        "glm53",
        "--phase",
        "prefill",
        "--batch-sizes",
        "1",
        "--prompt-lens",
        "4096",
        "--num-chips",
        "16",
        "--accept-rate",
        "0.7",
        "--reuse-runner",
        "--model-flop-json",
        '{"model_name":"glm53","active_params_b":40.3,"num_layers":78,"hidden_size":6144,"attn_span_cap":2048,"prefill_weight_bytes_override":1.2e11}',
    )
    wls = parse_workloads_from_args(args)
    assert len(wls) == 1
    assert wls[0].num_chips == 16
    assert wls[0].accept_rate == pytest.approx(0.7)
    assert wls[0].model_flop_override is not None
    assert wls[0].model_flop_override.attn_span_cap == 2048
    assert wls[0].model_flop_override.prefill_weight_bytes_override == pytest.approx(1.2e11)
    assert args.reuse_runner is True
