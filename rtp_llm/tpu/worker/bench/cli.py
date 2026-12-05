# -*- coding: utf-8 -*-
"""CLI for the standalone distributed JAX-layer perf benchmark (L3).

``jax`` / ``numpy`` and the sibling ``distributed_sync`` / ``runner_adapters`` modules are imported lazily
inside functions so ``--help`` and ``--dry-run`` never pull in the accelerator stack.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.bench.contracts import (
    HARDWARE_SPECS,
    MODEL_FLOP_PRESETS,
    PHASES,
    DistributedBenchSpec,
    DistributedRuntimeInfo,
    IDistributedBarrier,
    IJaxPerfTarget,
    IProfilerHook,
    ModelFlopSpec,
    PerfReport,
    PerfWorkloadSpec,
)
from rtp_llm.tpu.worker.bench.harness import JaxPerfHarness, RecompileError, run_perf_sweep

__all__ = ["build_arg_parser", "parse_workloads_from_args", "parse_mesh", "build_dist_spec", "main"]

_EPILOG = (
    "examples:\n"
    "  python rtp_llm/tpu/tests/worker/bench_jax_perf.py --dry-run\n"
    "  python rtp_llm/tpu/tests/worker/bench_jax_perf.py --dry-run --mock-ranks 2 --output-json /tmp/perf.json\n"
    "  python rtp_llm/tpu/tests/worker/bench_jax_perf.py --runner qwen38 --phase decode --batch-sizes 1,8 "
    "--mesh dp=1,tp=8,ep=1,cp=1\n"
)
_MESH_AXES = ("dp", "tp", "ep", "cp")
_DEFAULT_WARMUP = 3
_DEFAULT_MEASURE = 10
_DRY_WARMUP = 1
_DRY_MEASURE = 3
_MOCK_THREAD_TIMEOUT_S = 300.0


def build_arg_parser() -> argparse.ArgumentParser:
    from rtp_llm.tpu.worker.runtime.distributed import add_distributed_cli_args

    ap = argparse.ArgumentParser(
        description="Distributed JAX-layer perf benchmark (latency / MFU / HBM / skew / zero-recompile).",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_distributed_cli_args(ap)
    ap.add_argument("--runner", default="mock", help="runner alias or module:Class (default: mock)")
    ap.add_argument("--model-name", default=None, help="MODEL_FLOP_PRESETS key (default: runner if preset else mock)")
    ap.add_argument("--phase", default="prefill,decode", help=f"comma list from {','.join(PHASES)}")
    ap.add_argument("--batch-sizes", default="1", help="comma ints (default: 1)")
    ap.add_argument("--prompt-lens", default="128", help="comma ints (default: 128)")
    ap.add_argument("--kv-cache-lens", default="0", help="comma ints (default: 0)")
    ap.add_argument("--q-len", type=int, default=1)
    ap.add_argument("--mtp-k", type=int, default=0)
    ap.add_argument("--async-depth", type=int, default=1)
    ap.add_argument("--warmup-iters", type=int, default=None, help=f"default {_DEFAULT_WARMUP} ({_DRY_WARMUP} dry-run)")
    ap.add_argument("--measure-iters", type=int, default=None, help=f"default {_DEFAULT_MEASURE} ({_DRY_MEASURE} dry-run)")
    ap.add_argument("--hardware", default="tpu7x", help=f"one of {','.join(sorted(HARDWARE_SPECS))} (default: tpu7x)")
    ap.add_argument("--mesh", default="dp=1,tp=8,ep=1,cp=1", help="mesh axes, e.g. dp=1,tp=8,ep=1,cp=1")
    ap.add_argument("--dist-mode", default=None, help="single_host|multihost_jax|multihost_spmd_rpc|mock_distributed")
    ap.add_argument("--spmd-peer-addrs", default=None, help="comma host:port peers (multihost_spmd_rpc)")
    ap.add_argument("--runner-config-json", default=None, help="JSON object string or @file passed to the runner")
    ap.add_argument("--profile-dir", default=None, help="write profiler traces under this dir (per-rank subdir)")
    ap.add_argument("--profile-steps", default="2:4", help="measured-iteration window start:end (default 2:4)")
    ap.add_argument("--output-json", default=None, help="write the JSON payload to this path")
    ap.add_argument("--allow-recompile", action="store_true", help="do not fail on recompiles in the measured window")
    ap.add_argument("--dry-run", action="store_true", help="mock runner, cpu_mock hardware, tiny iters; no jax import")
    ap.add_argument("--mock-ranks", type=int, default=0, help="N threaded mock ranks (mock_distributed), dry-run style")
    return ap


# --------------------------------------------------------------------------- parsing helpers
def _csv_ints(raw: str, what: str) -> List[int]:
    out: List[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            out.append(int(tok))
        except ValueError as exc:
            raise ValueError(f"{what} must be comma-separated ints, got {raw!r}") from exc
    if not out:
        raise ValueError(f"{what} cannot be empty")
    return out


def parse_mesh(raw: str) -> Tuple[int, int, int, int]:
    """Parse ``"dp=1,tp=8,ep=1,cp=1"`` into ``(dp, tp, ep, cp)``; missing axes default to 1."""
    axes: Dict[str, int] = {name: 1 for name in _MESH_AXES}
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"bad mesh token {tok!r}; expected axis=int")
        key, _, val = tok.partition("=")
        key = key.strip()
        if key not in axes:
            raise ValueError(f"unknown mesh axis {key!r}; expected one of {_MESH_AXES}")
        try:
            axes[key] = int(val.strip())
        except ValueError as exc:
            raise ValueError(f"mesh axis {key} must be int, got {val!r}") from exc
        if axes[key] < 1:
            raise ValueError("mesh axes must be >= 1")
    return axes["dp"], axes["tp"], axes["ep"], axes["cp"]


def _parse_profile_steps(raw: str) -> Tuple[int, int]:
    lo, sep, hi = raw.partition(":")
    if not sep:
        raise ValueError(f"--profile-steps must be start:end, got {raw!r}")
    try:
        return int(lo), int(hi)
    except ValueError as exc:
        raise ValueError(f"--profile-steps must be start:end ints, got {raw!r}") from exc


def _load_runner_config(raw: Optional[str]) -> Dict[str, Any]:
    if raw is None or not raw.strip():
        return {}
    text = raw.strip()
    if text.startswith("@"):
        with open(text[1:], "r", encoding="utf-8") as fh:
            text = fh.read()
    try:
        cfg = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--runner-config-json is not valid JSON: {exc}") from exc
    if type(cfg) is not dict:
        raise ValueError("--runner-config-json must be a JSON object")
    return cfg


def _is_dry(args: argparse.Namespace) -> bool:
    return bool(args.dry_run) or int(args.mock_ranks) > 0


def build_dist_spec(args: argparse.Namespace) -> DistributedBenchSpec:
    from rtp_llm.tpu._spmd_parse import parse_local_device_ids
    from rtp_llm.tpu.worker.runtime.distributed import extract_distributed_cli_args

    cli = extract_distributed_cli_args(args)
    num_proc = int(cli["jax_num_processes"]) if "jax_num_processes" in cli else 1
    proc_id = int(cli["jax_process_id"]) if "jax_process_id" in cli else 0
    coord = cli["jax_coordinator_address"] if "jax_coordinator_address" in cli else None
    local_ids = parse_local_device_ids(cli["jax_local_device_ids"] if "jax_local_device_ids" in cli else None)
    peers: Tuple[str, ...] = ()
    if args.spmd_peer_addrs:
        peers = tuple(tok.strip() for tok in args.spmd_peer_addrs.split(",") if tok.strip())
    mode = args.dist_mode
    if int(args.mock_ranks) > 0:
        mode = "mock_distributed"
        num_proc = max(num_proc, int(args.mock_ranks))
        proc_id = 0
    elif mode is None:
        mode = "single_host" if num_proc <= 1 else "multihost_jax"
    dp, tp, ep, cp = parse_mesh(args.mesh)
    spec = DistributedBenchSpec(
        mode=mode,
        jax_coordinator_address=coord,
        jax_num_processes=num_proc,
        jax_process_id=proc_id,
        jax_local_device_ids=local_ids,
        spmd_peer_addrs=peers,
        mesh_dp=dp,
        mesh_tp=tp,
        mesh_ep=ep,
        mesh_cp=cp,
    )
    spec.validate()
    return spec


def parse_workloads_from_args(args: argparse.Namespace) -> List[PerfWorkloadSpec]:
    dry = _is_dry(args)
    runner = "mock" if dry else args.runner
    hardware = "cpu_mock" if dry else args.hardware
    model_name = args.model_name
    if model_name is None:
        model_name = runner if runner in MODEL_FLOP_PRESETS else "mock"
    if dry:
        model_name = "mock"
    warmup = args.warmup_iters if args.warmup_iters is not None else (_DRY_WARMUP if dry else _DEFAULT_WARMUP)
    measure = args.measure_iters if args.measure_iters is not None else (_DRY_MEASURE if dry else _DEFAULT_MEASURE)
    phases = [tok.strip() for tok in args.phase.split(",") if tok.strip()]
    if not phases:
        raise ValueError("--phase cannot be empty")
    for phase in phases:
        if phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    batches = _csv_ints(args.batch_sizes, "--batch-sizes")
    prompts = _csv_ints(args.prompt_lens, "--prompt-lens")
    kvs = _csv_ints(args.kv_cache_lens, "--kv-cache-lens")
    start, end = _parse_profile_steps(args.profile_steps)
    runner_config = {} if dry else _load_runner_config(args.runner_config_json)
    out: List[PerfWorkloadSpec] = []
    for phase in phases:
        for batch in batches:
            for prompt in prompts:
                for kv in kvs:
                    wl = PerfWorkloadSpec(
                        name=f"{runner}-{phase}-b{batch}-p{prompt}-kv{kv}",
                        runner=runner,
                        phase=phase,
                        batch_size=batch,
                        prompt_len=prompt,
                        kv_cache_len=kv,
                        q_len=int(args.q_len),
                        mtp_k=int(args.mtp_k),
                        async_depth=int(args.async_depth),
                        warmup_iters=int(warmup),
                        measure_iters=int(measure),
                        strict_zero_recompile=not args.allow_recompile,
                        profile_trace_dir=args.profile_dir,
                        profile_start_iter=start,
                        profile_end_iter=end,
                        runner_config=dict(runner_config),
                        hardware_spec_name=hardware,
                        model_name=model_name,
                    )
                    wl.validate()
                    out.append(wl)
    return out


# --------------------------------------------------------------------------- real target (lazy)
class _LazyTarget:
    """Defers ``make_perf_target`` until ``setup`` (the target depends on the workload)."""

    def __init__(self) -> None:
        self._inner: Optional[IJaxPerfTarget] = None

    def _need(self) -> IJaxPerfTarget:
        if self._inner is None:
            raise RuntimeError("target used before setup()")
        return self._inner

    def setup(self, workload: PerfWorkloadSpec, dist: DistributedBenchSpec) -> DistributedRuntimeInfo:
        from rtp_llm.tpu.worker.bench.runner_adapters import make_perf_target

        self._inner = make_perf_target(workload, dist)
        return self._inner.setup(workload, dist)

    def build_step_inputs(self, workload: PerfWorkloadSpec, iter_idx: int) -> Dict[str, Any]:
        return self._need().build_step_inputs(workload, iter_idx)

    def run_step_sync(self, inputs: Dict[str, Any], workload: PerfWorkloadSpec) -> Tuple[int, float, float]:
        return self._need().run_step_sync(inputs, workload)

    def submit_step_async(self, inputs: Dict[str, Any], workload: PerfWorkloadSpec) -> Tuple[Any, int, float]:
        return self._need().submit_step_async(inputs, workload)

    def await_step_async(self, handle: Any, workload: PerfWorkloadSpec) -> float:
        return self._need().await_step_async(handle, workload)

    def compile_count(self) -> int:
        return self._need().compile_count()

    def hbm_peak_bytes(self) -> Optional[int]:
        return self._need().hbm_peak_bytes()

    def xla_cost_analysis(self, workload: PerfWorkloadSpec) -> Dict[str, Any]:
        return self._need().xla_cost_analysis(workload)

    def model_flop_spec(self, workload: PerfWorkloadSpec) -> ModelFlopSpec:
        return self._need().model_flop_spec(workload)

    def teardown(self) -> None:
        inner, self._inner = self._inner, None
        if inner is not None:
            inner.teardown()


# --------------------------------------------------------------------------- execution modes
def _run_real(workloads: Sequence[PerfWorkloadSpec], dist: DistributedBenchSpec) -> List[PerfReport]:
    from rtp_llm.tpu.worker.bench.distributed_sync import JaxDistributedBarrier, JaxProfilerHook, SingleProcessBarrier

    barrier: IDistributedBarrier = JaxDistributedBarrier() if dist.jax_num_processes > 1 else SingleProcessBarrier()
    profiler: IProfilerHook = JaxProfilerHook()
    return run_perf_sweep(
        lambda: JaxPerfHarness(_LazyTarget(), barrier, profiler, dist), workloads, continue_on_error=True
    )


def _run_dry_single(workloads: Sequence[PerfWorkloadSpec], dist: DistributedBenchSpec) -> List[PerfReport]:
    from rtp_llm.tpu.worker.bench.distributed_sync import MockJaxPerfTarget, NoopProfilerHook, SingleProcessBarrier

    barrier = SingleProcessBarrier()
    profiler = NoopProfilerHook()
    return run_perf_sweep(
        lambda: JaxPerfHarness(MockJaxPerfTarget(), barrier, profiler, dist), workloads, continue_on_error=True
    )


def _run_mock_ranks(workloads: Sequence[PerfWorkloadSpec], dist: DistributedBenchSpec, n: int) -> List[PerfReport]:
    from rtp_llm.tpu.worker.bench.distributed_sync import InProcessMockBarrier, MockJaxPerfTarget, NoopProfilerHook

    barriers = InProcessMockBarrier.create_group(n)
    results: Dict[int, List[PerfReport]] = {}
    errors: Dict[int, BaseException] = {}

    def _rank_main(rank: int) -> None:
        try:
            rank_dist = replace(dist, jax_process_id=rank, jax_num_processes=n)
            profiler = NoopProfilerHook()
            results[rank] = run_perf_sweep(
                lambda: JaxPerfHarness(
                    MockJaxPerfTarget(rank=rank, rank_delay_ms=rank * 0.5), barriers[rank], profiler, rank_dist
                ),
                workloads,
                continue_on_error=True,
            )
        except BaseException as exc:  # surfaced to the caller after join
            errors[rank] = exc

    threads = [threading.Thread(target=_rank_main, args=(r,), name=f"mock-rank-{r}", daemon=True) for r in range(n)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(_MOCK_THREAD_TIMEOUT_S)
    if errors:
        first = errors[min(errors)]
        raise RuntimeError(f"mock rank failed: {type(first).__name__}: {first}") from first
    if 0 not in results:
        raise RuntimeError("mock rank 0 did not finish (barrier timeout?)")
    return results[0]


def _emit(reports: Sequence[PerfReport], output_json: Optional[str]) -> None:
    from rtp_llm.tpu.worker.bench.metrics import format_markdown_table, reports_to_json_payload

    print(format_markdown_table(reports))
    if output_json:
        with open(output_json, "w", encoding="utf-8") as fh:
            json.dump(reports_to_json_payload(reports), fh, indent=2, sort_keys=True, default=str)
            fh.write("\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return exc.code if type(exc.code) is int else 2
    try:
        workloads = parse_workloads_from_args(args)
        dist = build_dist_spec(args)
    except (ValueError, OSError) as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 2
    try:
        if int(args.mock_ranks) > 0:
            reports = _run_mock_ranks(workloads, dist, int(args.mock_ranks))
        elif args.dry_run:
            reports = _run_dry_single(workloads, dist)
        else:
            reports = _run_real(workloads, dist)
    except RecompileError as exc:
        print(f"strict recompile failure: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    _emit(reports, args.output_json)
    if any(rep.workload.strict_zero_recompile and not rep.zero_recompile_ok for rep in reports):
        print("strict recompile failure: measured window triggered recompilation", file=sys.stderr)
        return 3
    if len(reports) < len(workloads):
        print(f"{len(workloads) - len(reports)} workload(s) failed; see stderr above", file=sys.stderr)
        return 1
    return 0
