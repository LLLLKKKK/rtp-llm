# -*- coding: utf-8 -*-
"""Tests for worker.bench.metrics and worker.bench.distributed_sync."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from typing import Dict, List, Tuple

import pytest

from rtp_llm.tpu.worker.bench.contracts import (
    CPU_MOCK_SPEC,
    MODEL_FLOP_PRESETS,
    TPU7X_SPEC,
    DistributedBenchSpec,
    DistributedRuntimeInfo,
    PerfReport,
    PerfWorkloadSpec,
)
from rtp_llm.tpu.worker.bench.distributed_sync import (
    InProcessMockBarrier,
    JaxDistributedBarrier,
    JaxProfilerHook,
    MockJaxPerfTarget,
    MockProfilerHook,
    NoopProfilerHook,
    SingleProcessBarrier,
)
from rtp_llm.tpu.worker.bench.metrics import (
    compute_latency_summary,
    compute_skew_summary,
    compute_utilization_summary,
    estimate_step_flops,
    estimate_step_hbm_bytes,
    format_markdown_table,
    reports_to_json_payload,
    resolve_model_flops,
)


def _wl(phase: str = "decode", **kw) -> PerfWorkloadSpec:
    base = dict(name="w", runner="mock", phase=phase, batch_size=4, prompt_len=128, kv_cache_len=1024)
    base.update(kw)
    return PerfWorkloadSpec(**base)


def _make_report(recompile: bool = False) -> PerfReport:
    wl = _wl("decode", model_name="qwen3")
    model = resolve_model_flops(wl)
    util = compute_utilization_summary(wl, model, TPU7X_SPEC, 2.0, 8)
    lat = compute_latency_summary([1.0, 2.0, 3.0])
    skew = compute_skew_summary([[1.0, 2.0], [1.0, 2.0]])
    rt = DistributedRuntimeInfo("single_host", 0, 1, 8, 8, "tpu7x", (("tp", 8),))
    return PerfReport(
        workload=wl,
        runtime=rt,
        hardware=TPU7X_SPEC,
        model_flops=model,
        warmup_compile_count=1,
        measure_compile_delta=1 if recompile else 0,
        zero_recompile_ok=not recompile,
        latency=lat,
        skew=skew,
        utilization=util,
        hbm_peak_bytes_per_chip=123,
        xla_cost_summary={"flops": 1.0},
    )


# ------------------------------- metrics -------------------------------


def test_resolve_model_flops_preset_override_and_unknown():
    assert resolve_model_flops(_wl(model_name="qwen38")) is MODEL_FLOP_PRESETS["qwen38"]
    custom = replace(MODEL_FLOP_PRESETS["mock"], model_name="custom", active_params_b=5.0)
    assert resolve_model_flops(_wl(model_flop_override=custom)) is custom
    with pytest.raises(ValueError):
        resolve_model_flops(_wl(model_name="nope"))


def test_latency_summary_nearest_rank():
    samples = [float(i) for i in range(1, 101)]
    s = compute_latency_summary(list(reversed(samples)))
    assert (s.min_ms, s.max_ms) == (1.0, 100.0)
    assert (s.p50_ms, s.p90_ms, s.p99_ms) == (50.0, 90.0, 99.0)
    assert s.mean_ms == pytest.approx(50.5)


def test_latency_summary_single_and_small():
    s = compute_latency_summary([7.0])
    assert s.min_ms == s.p50_ms == s.p90_ms == s.p99_ms == s.max_ms == 7.0
    s4 = compute_latency_summary([4.0, 1.0, 3.0, 2.0])
    assert s4.p50_ms == 2.0 and s4.p90_ms == 4.0 and s4.p99_ms == 4.0


def test_latency_summary_empty_raises():
    with pytest.raises(ValueError):
        compute_latency_summary([])


def test_skew_summary_math():
    rows = [[1.0, 2.0, 4.0], [3.0, 2.0, 4.0]]
    s = compute_skew_summary(rows)
    assert s.per_rank_mean_ms == (2.0, 2.0, 4.0)
    assert s.max_min_ratio == pytest.approx(2.0)
    assert s.max_minus_min_ms == pytest.approx(2.0)


def test_skew_summary_empty_cases():
    for rows in ([], [[]], [[], []]):
        s = compute_skew_summary(rows)
        assert s.max_min_ratio == 1.0 and s.max_minus_min_ms == 0.0 and s.per_rank_mean_ms == ()


def test_skew_summary_single_rank_and_zero_min():
    s = compute_skew_summary([[2.0], [4.0]])
    assert s.max_min_ratio == 1.0 and s.per_rank_mean_ms == (3.0,)
    z = compute_skew_summary([[0.0, 5.0]])
    assert z.max_min_ratio == 1.0 and z.max_minus_min_ms == 5.0


def test_estimate_flops_prefill_formula():
    m = MODEL_FLOP_PRESETS["qwen3"]
    wl = _wl("prefill", batch_size=2, prompt_len=512)
    dense = 2.0 * m.active_params_b * 1e9 * 1024
    attn = 2.0 * m.num_layers * m.num_q_heads * m.head_dim * 2 * 512**2
    assert estimate_step_flops(wl, m) == pytest.approx(dense + attn)


@pytest.mark.parametrize("phase,extra", [("decode", {}), ("mixed", {"q_len": 4}), ("mtp_verify", {"mtp_k": 3})])
def test_estimate_flops_non_prefill_formula(phase, extra):
    m = MODEL_FLOP_PRESETS["qwen3"]
    wl = _wl(phase, batch_size=8, kv_cache_len=2048, **extra)
    tokens = wl.tokens_per_step()
    expected = 2.0 * m.active_params_b * 1e9 * tokens + 4.0 * m.num_layers * m.num_q_heads * m.head_dim * tokens * 2048
    assert estimate_step_flops(wl, m) == pytest.approx(expected)


def test_estimate_hbm_bytes_prefill_and_decode():
    m = MODEL_FLOP_PRESETS["qwen3"]
    pf = _wl("prefill", batch_size=2, prompt_len=100)
    assert estimate_step_hbm_bytes(pf, m) == pytest.approx(m.weight_bytes_active + m.kv_bytes_per_token * 200)
    dc = _wl("decode", batch_size=4, kv_cache_len=1000)
    expected = m.weight_bytes_active + m.kv_bytes_per_token * 1000 * 4 + m.kv_bytes_per_token * 4
    assert estimate_step_hbm_bytes(dc, m) == pytest.approx(expected)


def test_utilization_mfu_and_hbm_math():
    m = MODEL_FLOP_PRESETS["qwen3"]
    wl = _wl("decode", batch_size=64, kv_cache_len=4096)
    u = compute_utilization_summary(wl, m, TPU7X_SPEC, 10.0, 8)
    flops = estimate_step_flops(wl, m)
    hbm = estimate_step_hbm_bytes(wl, m)
    assert u.tokens_per_sec == pytest.approx(64 / 0.01)
    assert u.tokens_per_sec_per_chip == pytest.approx(64 / 0.01 / 8)
    assert u.achieved_tflops_total == pytest.approx(flops / 0.01 / 1e12)
    assert u.achieved_tflops_per_chip == pytest.approx(u.achieved_tflops_total / 8)
    assert u.mfu_pct == pytest.approx(u.achieved_tflops_total / (TPU7X_SPEC.bf16_tflops_per_chip * 8) * 100)
    assert u.achieved_hbm_bw_gb_s_per_chip == pytest.approx(hbm / 8 / 0.01 / 1e9)
    assert u.hbm_bw_util_pct == pytest.approx(u.achieved_hbm_bw_gb_s_per_chip / TPU7X_SPEC.hbm_bw_gb_s_per_chip * 100)
    assert u.arithmetic_intensity_flops_per_byte == pytest.approx(flops / hbm)


def test_utilization_uses_fp8_peak_for_fp8_model():
    wl = _wl("decode", batch_size=8)
    m8 = MODEL_FLOP_PRESETS["qwen38"]
    u = compute_utilization_summary(wl, m8, TPU7X_SPEC, 5.0, 1)
    assert u.mfu_pct == pytest.approx(u.achieved_tflops_total / TPU7X_SPEC.fp8_tflops_per_chip * 100)


def test_regime_classification():
    m = MODEL_FLOP_PRESETS["qwen3"]
    decode = compute_utilization_summary(_wl("decode", batch_size=1, kv_cache_len=128), m, TPU7X_SPEC, 1.0, 1)
    assert decode.bottleneck_regime == "memory"
    prefill = compute_utilization_summary(_wl("prefill", batch_size=8, prompt_len=8192), m, TPU7X_SPEC, 1.0, 1)
    assert prefill.bottleneck_regime == "compute"
    ridge = TPU7X_SPEC.bf16_tflops_per_chip * 1e12 / (TPU7X_SPEC.hbm_bw_gb_s_per_chip * 1e9)
    # Tune hardware so that the decode intensity lands exactly on the ridge point => balanced.
    wl = _wl("decode", batch_size=1, kv_cache_len=128)
    ai = estimate_step_flops(wl, m) / estimate_step_hbm_bytes(wl, m)
    hw = replace(CPU_MOCK_SPEC, bf16_tflops_per_chip=ai * 100.0 * 1e9 / 1e12, hbm_bw_gb_s_per_chip=100.0)
    assert compute_utilization_summary(wl, m, hw, 1.0, 1).bottleneck_regime == "balanced"
    assert ridge > 0


def test_utilization_unknown_and_bad_chips():
    m = MODEL_FLOP_PRESETS["mock"]
    u = compute_utilization_summary(_wl(), m, CPU_MOCK_SPEC, 0.0, 1)
    assert u.bottleneck_regime == "unknown" and u.mfu_pct == 0.0 and u.tokens_per_sec == 0.0
    with pytest.raises(ValueError):
        compute_utilization_summary(_wl(), m, CPU_MOCK_SPEC, 1.0, 0)


def test_format_markdown_table_and_json_payload():
    reports = [_make_report(False), _make_report(True)]
    table = format_markdown_table(reports)
    lines = table.split("\n")
    assert lines[0].startswith("| name") and lines[1].startswith("|---")
    assert lines[2] == reports[0].format_table_row()
    assert lines[3].endswith("RECOMPILE |")
    assert format_markdown_table([]).count("\n") == 1
    payload = reports_to_json_payload(reports)
    decoded = json.loads(json.dumps(payload))
    assert decoded["schema"] == "jax_perf_v1"
    assert len(decoded["reports"]) == 2
    r0 = decoded["reports"][0]
    assert r0["workload"]["phase"] == "decode"
    assert r0["skew"]["per_rank_mean_ms"] == [1.0, 2.0]
    assert r0["runtime"]["mesh_axes"] == [["tp", 8]]


# ---------------------------- distributed_sync ----------------------------


def test_single_process_barrier():
    b = SingleProcessBarrier()
    assert (b.process_index(), b.process_count()) == (0, 1)
    assert b.barrier("t") == 0.0
    assert b.allgather_float(2.5, "t") == (2.5,)


def test_jax_distributed_barrier_single_process():
    pytest.importorskip("jax")
    b = JaxDistributedBarrier()
    assert b.process_index() == 0 and b.process_count() == 1
    assert b.barrier("t") >= 0.0
    assert b.allgather_float(3.0, "t") == (3.0,)


def test_in_process_mock_barrier_group_shape():
    group = InProcessMockBarrier.create_group(3)
    assert [g.process_index() for g in group] == [0, 1, 2]
    assert all(g.process_count() == 3 for g in group)
    with pytest.raises(ValueError):
        InProcessMockBarrier.create_group(0)
    solo = InProcessMockBarrier.create_group(1)[0]
    assert solo.barrier("x") >= 0.0 and solo.allgather_float(4.0, "x") == (4.0,)


def test_in_process_mock_barrier_threads_3_ranks_5_rounds():
    world, rounds = 3, 5
    group = InProcessMockBarrier.create_group(world, timeout_s=10.0)
    results: Dict[int, List[Tuple[float, ...]]] = {r: [] for r in range(world)}
    waits: Dict[int, List[float]] = {r: [] for r in range(world)}
    errors: List[BaseException] = []

    def worker(rank: int) -> None:
        try:
            for rd in range(rounds):
                if rank == 0:
                    time.sleep(0.02)
                waits[rank].append(group[rank].barrier(f"b{rd}"))
                results[rank].append(group[rank].allgather_float(rank * 10.0 + rd, f"g{rd}"))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    assert not errors
    assert all(not t.is_alive() for t in threads)
    for rd in range(rounds):
        expected = tuple(r * 10.0 + rd for r in range(world))
        for r in range(world):
            assert results[r][rd] == expected
    # Rank 0 sleeps before each barrier so the other ranks wait noticeably longer than rank 0.
    assert min(sum(waits[1]), sum(waits[2])) > sum(waits[0])


def test_in_process_mock_barrier_timeout():
    group = InProcessMockBarrier.create_group(2, timeout_s=0.1)
    with pytest.raises(TimeoutError):
        group[0].barrier("alone")
    group2 = InProcessMockBarrier.create_group(2, timeout_s=0.1)
    with pytest.raises(TimeoutError):
        group2[1].allgather_float(1.0, "alone")


def test_profiler_hooks():
    mock = MockProfilerHook()
    mock.start("/tmp/x")
    mock.stop()
    assert mock.events == [("start", "/tmp/x"), ("stop",)]
    noop = NoopProfilerHook()
    noop.start("/tmp/x")
    noop.stop()
    assert JaxProfilerHook().__class__.__name__ == "JaxProfilerHook"


def test_jax_profiler_hook_delegates():
    import rtp_llm.tpu.worker.runtime.runner_base as rb

    calls: List[Tuple[str, object]] = []

    def fake(runner, *, action, logdir=None):
        calls.append((action, logdir))
        return {}

    original = rb.runner_profile_control
    rb.runner_profile_control = fake
    try:
        hook = JaxProfilerHook()
        hook.start("/tmp/prof")
        hook.stop()
    finally:
        rb.runner_profile_control = original
    assert calls == [("start", "/tmp/prof"), ("stop", None)]


def test_mock_target_setup_and_basic_step():
    wl = _wl("decode", batch_size=4)
    t = MockJaxPerfTarget(step_ms=2.0, dispatch_frac=0.25, rank=1)
    dist = DistributedBenchSpec(mode="mock_distributed", jax_num_processes=2, jax_process_id=1)
    info = t.setup(wl, dist)
    assert info.mode == "mock_distributed" and info.process_index == 1 and info.process_count == 2
    assert info.global_device_count == 2 and info.device_kind == "mock"
    assert t.compile_count() == 0
    inputs = t.build_step_inputs(wl, 0)
    t0 = time.perf_counter()
    tokens, dispatch_ms, wait_ms = t.run_step_sync(inputs, wl)
    elapsed = (time.perf_counter() - t0) * 1000.0
    assert tokens == wl.tokens_per_step() == 4
    assert dispatch_ms == pytest.approx(0.5) and wait_ms == pytest.approx(1.5)
    assert elapsed >= 1.9
    assert t.compile_count() == 1
    assert t.hbm_peak_bytes() == 1 << 30
    t.teardown()


def test_mock_target_rank_delay_and_async():
    wl = _wl("prefill", batch_size=2, prompt_len=8)
    t = MockJaxPerfTarget(step_ms=5.0, dispatch_frac=0.2, rank_delay_ms=5.0)
    t0 = time.perf_counter()
    handle, tokens, dispatch_ms = t.submit_step_async({}, wl)
    submit_ms = (time.perf_counter() - t0) * 1000.0
    assert tokens == 16 and dispatch_ms == pytest.approx(2.0)
    assert submit_ms < 9.0
    wait_ms = t.await_step_async(handle, wl)
    total_ms = (time.perf_counter() - t0) * 1000.0
    assert total_ms >= 9.9 and wait_ms > 0.0
    # Awaiting an already-expired handle returns ~0.
    assert t.await_step_async(handle, wl) < 5.0


def test_mock_target_recompile_simulation():
    wl = _wl("decode")
    t = MockJaxPerfTarget(step_ms=0.0, compile_after_calls=3, warmup_compiles=2)
    counts = []
    for i in range(5):
        t.run_step_sync(t.build_step_inputs(wl, i), wl)
        counts.append(t.compile_count())
    assert counts == [2, 2, 2, 3, 3]
    ta = MockJaxPerfTarget(step_ms=0.0, compile_after_calls=1)
    ta.submit_step_async({}, wl)
    ta.submit_step_async({}, wl)
    assert ta.compile_count() == 2
    no_recompile = MockJaxPerfTarget(step_ms=0.0)
    for _ in range(4):
        no_recompile.run_step_sync({}, wl)
    assert no_recompile.compile_count() == 1


def test_mock_target_model_spec_and_xla_cost():
    wl = _wl("decode", batch_size=2, kv_cache_len=16)
    t = MockJaxPerfTarget(step_ms=0.0)
    assert t.model_flop_spec(wl) is MODEL_FLOP_PRESETS["mock"]
    custom = replace(MODEL_FLOP_PRESETS["mock"], model_name="c")
    assert t.model_flop_spec(replace(wl, model_flop_override=custom)) is custom
    cost = t.xla_cost_analysis(wl)
    assert cost["flops"] == pytest.approx(estimate_step_flops(wl, MODEL_FLOP_PRESETS["mock"]))
    assert cost["bytes accessed"] == pytest.approx(estimate_step_hbm_bytes(wl, MODEL_FLOP_PRESETS["mock"]))
    fixed = MockJaxPerfTarget(step_ms=0.0, flops_per_step=123.0)
    assert fixed.xla_cost_analysis(wl)["flops"] == 123.0
    json.dumps(cost)


def test_mock_targets_with_barrier_end_to_end_skew():
    world = 2
    group = InProcessMockBarrier.create_group(world, timeout_s=10.0)
    wl = _wl("decode")
    out: Dict[int, Tuple[float, ...]] = {}

    def run(rank: int) -> None:
        tgt = MockJaxPerfTarget(step_ms=1.0, rank=rank, rank_delay_ms=3.0 * rank)
        t0 = time.perf_counter()
        tgt.run_step_sync({}, wl)
        ms = (time.perf_counter() - t0) * 1000.0
        out[rank] = group[rank].allgather_float(ms, "step")

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    assert out[0] == out[1] and len(out[0]) == 2
    skew = compute_skew_summary([list(out[0])])
    assert skew.max_minus_min_ms > 2.0 and skew.max_min_ratio > 1.5


def test_s6_attn_span_cap_override_and_host_dispatch_fraction() -> None:
    from rtp_llm.tpu.worker.bench.contracts import IterationSample, ModelFlopSpec
    from rtp_llm.tpu.worker.bench.metrics import compute_host_dispatch_fraction, estimate_step_hbm_bytes_per_chip

    wl = _wl("prefill", prompt_len=8192)
    cap_spec = ModelFlopSpec(
        model_name="cap",
        active_params_b=6.1,
        total_params_b=125.4,
        num_layers=12,
        hidden_size=2560,
        num_q_heads=24,
        num_kv_heads=2,
        head_dim=256,
        kv_bytes_per_token_per_layer=2048.0,
        weight_bytes_per_param=1.0,
        attn_span_cap=2048,
        prefill_weight_bytes_override=1.24e11,
    )
    uncap_spec = ModelFlopSpec(
        model_name="uncap",
        active_params_b=6.1,
        total_params_b=125.4,
        num_layers=12,
        hidden_size=2560,
        num_q_heads=24,
        num_kv_heads=2,
        head_dim=256,
        kv_bytes_per_token_per_layer=2048.0,
        weight_bytes_per_param=1.0,
        attn_span_cap=0,
    )
    assert estimate_step_flops(wl, cap_spec) < estimate_step_flops(wl, uncap_spec)
    assert estimate_step_hbm_bytes(wl, cap_spec) == pytest.approx(1.24e11 + 12 * 2048.0 * 8192 * wl.batch_size)

    wl_d = PerfWorkloadSpec(name="glm-d", runner="glm53", phase="decode", batch_size=16, prompt_len=1, kv_cache_len=4096)
    per_chip = estimate_step_hbm_bytes_per_chip(wl_d, MODEL_FLOP_PRESETS["glm53"], 8)
    assert per_chip > 18.95e9

    samples = [
        IterationSample(0, 10.0, 2.0, 8.0, 16, False, 0),
        IterationSample(1, 10.0, 4.0, 6.0, 16, False, 0),
    ]
    assert compute_host_dispatch_fraction(samples) == pytest.approx(0.30)
