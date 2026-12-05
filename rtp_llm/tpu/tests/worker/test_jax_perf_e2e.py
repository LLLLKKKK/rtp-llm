# -*- coding: utf-8 -*-
"""Integration tests for the standalone JAX perf benchmark (CLI, threaded distributed, real CPU-JAX jit)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Dict, List

import pytest

from rtp_llm.tpu.worker.bench import (
    CallableJaxPerfTarget, DistributedBenchSpec, InProcessMockBarrier, JaxPerfHarness, MockJaxPerfTarget,
    NoopProfilerHook, PerfReport, PerfWorkloadSpec, RecompileError, SingleProcessBarrier, format_markdown_table,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CLI = _REPO_ROOT / "rtp_llm" / "tpu" / "tests" / "worker" / "bench_jax_perf.py"


def _workload(**kw: Any) -> PerfWorkloadSpec:
    base = dict(
        name="e2e", runner="mock", phase="decode", batch_size=4, prompt_len=32, kv_cache_len=64,
        warmup_iters=1, measure_iters=6, hardware_spec_name="cpu_mock", model_name="mock",
    )
    base.update(kw)
    return PerfWorkloadSpec(**base)


def test_cli_dry_run_subprocess_writes_json_and_table(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    proc = subprocess.run(
        [sys.executable, str(_CLI), "--dry-run", "--phase", "prefill,decode", "--batch-sizes", "1,2",
         "--output-json", str(out)],
        capture_output=True, text=True, cwd=str(_REPO_ROOT), timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "| " in proc.stdout
    payload = json.loads(out.read_text())
    assert payload["schema"] == "jax_perf_v1"
    assert len(payload["reports"]) == 4
    assert all(r["zero_recompile_ok"] for r in payload["reports"])


def test_cli_rejects_bad_phase() -> None:
    proc = subprocess.run(
        [sys.executable, str(_CLI), "--dry-run", "--phase", "bogus"],
        capture_output=True, text=True, cwd=str(_REPO_ROOT), timeout=60,
    )
    assert proc.returncode == 2


def test_two_rank_threaded_distributed_captures_straggler_skew() -> None:
    world = 2
    barriers = InProcessMockBarrier.create_group(world)
    dist = DistributedBenchSpec(mode="mock_distributed", jax_num_processes=world)
    reports: Dict[int, PerfReport] = {}
    errors: List[BaseException] = []

    def _rank(rank: int) -> None:
        try:
            target = MockJaxPerfTarget(step_ms=2.0, rank=rank, rank_delay_ms=8.0 if rank == 1 else 0.0)
            rank_dist = DistributedBenchSpec(mode="mock_distributed", jax_num_processes=world, jax_process_id=rank)
            reports[rank] = JaxPerfHarness(target, barriers[rank], NoopProfilerHook(), rank_dist).run(_workload())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    dist.validate()
    threads = [threading.Thread(target=_rank, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors, errors
    skew = reports[0].skew
    assert len(skew.per_rank_mean_ms) == 2
    assert skew.per_rank_mean_ms[1] > skew.per_rank_mean_ms[0]
    assert skew.max_min_ratio > 1.5


def test_mock_recompile_is_flagged_strict_and_non_strict() -> None:
    dist = DistributedBenchSpec()
    target = MockJaxPerfTarget(step_ms=0.2, compile_after_calls=3)
    with pytest.raises(RecompileError) as ei:
        JaxPerfHarness(target, SingleProcessBarrier(), NoopProfilerHook(), dist).run(_workload())
    assert ei.value.report.measure_compile_delta >= 1
    target2 = MockJaxPerfTarget(step_ms=0.2, compile_after_calls=3)
    rep = JaxPerfHarness(target2, SingleProcessBarrier(), NoopProfilerHook(), dist).run(
        _workload(strict_zero_recompile=False)
    )
    assert rep.zero_recompile_ok is False
    assert "RECOMPILE" in format_markdown_table([rep])


def test_real_cpu_jax_sharded_matmul_zero_recompile_and_nonzero_mfu() -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    devs = jax.local_devices()
    assert len(devs) >= 2
    mesh = Mesh(np.array(devs), ("x",))
    n = 64 * len(devs)
    sh_rows = NamedSharding(mesh, P("x", None))
    sh_rep = NamedSharding(mesh, P(None, None))
    w = jax.device_put(jnp.ones((128, 128), jnp.float32), sh_rep)

    @jax.jit
    def step(x: Any) -> Any:
        return (x @ w).sum()

    def args_factory(i: int) -> Any:
        return (jax.device_put(jnp.full((n, 128), float(i + 1), jnp.float32), sh_rows),)

    target = CallableJaxPerfTarget(
        step, args_factory, tokens_per_step=n, flops_per_step=2.0 * n * 128 * 128, bytes_per_step=4.0 * n * 128,
    )
    rep = JaxPerfHarness(target, SingleProcessBarrier(), NoopProfilerHook(), DistributedBenchSpec()).run(
        _workload(name="cpu-jit", runner="callable", batch_size=n, warmup_iters=2, measure_iters=5)
    )
    assert rep.zero_recompile_ok
    assert rep.measure_compile_delta == 0
    assert rep.warmup_compile_count >= 1
    assert rep.runtime.global_device_count >= 2
    assert rep.utilization.tokens_per_sec > 0
    assert rep.utilization.mfu_pct > 0
    json.dumps(rep.to_dict(), default=str)


def test_e2e_dry_run_s6_flags_schema_compatible(tmp_path) -> None:
    from rtp_llm.tpu.worker.bench import cli as bench_cli

    out_json = os.path.join(str(tmp_path), "s6_dry.json")
    rc = bench_cli.main(
        [
            "--dry-run",
            "--phase",
            "decode,mtp_round",
            "--batch-sizes",
            "8",
            "--prompt-lens",
            "1",
            "--kv-cache-lens",
            "4096",
            "--mtp-k",
            "3",
            "--num-chips",
            "16",
            "--accept-rate",
            "0.7",
            "--reuse-runner",
            "--model-flop-json",
            '{"model_name":"glm53_exact","active_params_b":40.3,"num_layers":78,"hidden_size":6144}',
            "--output-json",
            out_json,
        ]
    )
    assert rc == 0
    with open(out_json, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    assert payload["schema"] == "jax_perf_v1"
    assert len(payload["reports"]) == 2
    assert payload["reports"][0]["workload"]["num_chips"] == 16
    assert payload["reports"][0]["workload"]["accept_rate"] == pytest.approx(0.7)
