# -*- coding: utf-8 -*-
"""ICI/DCN collective microbenchmark via ``CallableJaxPerfTarget`` and ``JaxPerfHarness`` (L3).

Supports both TPU hardware runs (8 or 16 chips) and CPU/dry-run validation modes:

  python rtp_llm/tpu/tests/worker/bench_ici_collectives.py --dry-run --mock-ranks 2
  python rtp_llm/tpu/tests/worker/bench_ici_collectives.py --devices 8 --sizes-mb 4,16,64,256
  python rtp_llm/tpu/tests/worker/bench_ici_collectives.py --ici-probe --output-json /tmp/ici_probe.json
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rtp_llm.tpu.tests.worker._hlo_collectives import count_collectives  # noqa: E402
from rtp_llm.tpu.worker.bench.contracts import (
    HARDWARE_SPECS,
    DistributedBenchSpec,
    ModelFlopSpec,
    PerfReport,
    PerfWorkloadSpec,
)
from rtp_llm.tpu.worker.bench.distributed_sync import (
    InProcessMockBarrier,
    JaxDistributedBarrier,
    MockJaxPerfTarget,
    NoopProfilerHook,
    SingleProcessBarrier,
)
from rtp_llm.tpu.worker.bench.harness import JaxPerfHarness, run_perf_sweep
from rtp_llm.tpu.worker.bench.metrics import reports_to_json_payload
from rtp_llm.tpu.worker.bench.runner_adapters import CallableJaxPerfTarget

__all__ = [
    "ALL_COLLECTIVES",
    "build_arg_parser",
    "effective_bandwidth_gb_s",
    "main",
    "probe_device_topology",
    "run_collective_sweep",
]

ALL_COLLECTIVES: Tuple[str, ...] = (
    "all_gather",
    "psum_scatter",
    "psum",
    "ppermute",
    "ragged_all_to_all",
)
_PROBE_SIZES_MB = (1, 4, 16)
_DEFAULT_SIZES_MB = (4, 16, 64, 256)
_MOCK_THREAD_TIMEOUT_S = 120.0


def effective_bandwidth_gb_s(algo_bytes: float, latency_ms: float) -> float:
    """Return effective unidirectional ICI bandwidth ``algo_bytes / (latency_ms * 1e6)`` GB/s."""
    if latency_ms <= 0.0 or algo_bytes <= 0.0:
        return 0.0
    return float(algo_bytes) / (float(latency_ms) * 1.0e6)


def _algo_bytes(collective: str, total_bytes: int, num_devices: int) -> float:
    n = max(1, int(num_devices))
    factor = max(1.0, float(n - 1) / float(n))
    if collective in ("all_gather", "psum_scatter", "all_to_all", "ragged_all_to_all"):
        return float(total_bytes) * factor
    if collective == "psum":
        return 2.0 * float(total_bytes) * factor
    if collective == "ppermute":
        return float(total_bytes) / float(n)
    return float(total_bytes)


def probe_device_topology(jax_mod: Any = None) -> Dict[str, Any]:
    """Inspect local/global JAX devices, coordinates, and slice indices for ICI/DCN routing."""
    if jax_mod is None:
        try:
            import jax as jax_mod  # type: ignore[no-redef]
        except ImportError:
            return {"jax_available": False, "device_count": 0, "devices": [], "slice_indices": []}

    devs = list(jax_mod.devices())
    entries: List[Dict[str, Any]] = []
    slices: set[Any] = set()
    for d in devs:
        d_dir = dir(d)
        coords = list(d.coords) if "coords" in d_dir else None
        slice_idx = int(d.slice_index) if "slice_index" in d_dir else None
        if slice_idx is not None:
            slices.add(slice_idx)
        entries.append(
            {
                "id": int(d.id),
                "process_index": int(d.process_index),
                "device_kind": str(d.device_kind),
                "coords": coords,
                "slice_index": slice_idx,
            }
        )
    return {
        "jax_available": True,
        "process_index": int(jax_mod.process_index()),
        "process_count": int(jax_mod.process_count()),
        "device_count": len(devs),
        "local_device_count": len(jax_mod.local_devices()),
        "slice_indices": sorted(slices),
        "single_ici_slice": len(slices) <= 1 if slices else True,
        "devices": entries,
    }


def _csv_ints(raw: str, name: str) -> List[int]:
    vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals or any(v < 1 for v in vals):
        raise ValueError(f"{name} must be positive comma-separated ints, got {raw!r}")
    return vals


def _csv_collectives(raw: str) -> List[str]:
    vals = [tok.strip() for tok in raw.split(",") if tok.strip()]
    for name in vals:
        if name not in ALL_COLLECTIVES:
            raise ValueError(f"unknown collective {name!r}; expected {ALL_COLLECTIVES}")
    if not vals:
        raise ValueError("--collectives cannot be empty")
    return vals


def _make_jax_collective_target(
    collective: str, size_mb: int, num_devices: int
) -> Tuple[CallableJaxPerfTarget, Dict[str, Tuple[int, int]]]:
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from rtp_llm.tpu.worker.runtime.spmd_mesh import shard_map_compat

    devs = list(jax.devices())
    if len(devs) < num_devices:
        raise RuntimeError(f"requested --devices={num_devices} exceeds visible jax.devices()={len(devs)}")
    mesh = Mesh(devs[:num_devices], ("x",))
    sharding = NamedSharding(mesh, P("x", None))

    total_bytes = int(size_mb) * 1024 * 1024
    # bf16 (2 bytes/elem): keep width multiple of max(num_devices, 16) so all_to_all / psum_scatter tile evenly.
    width = 1024
    per_row_elems = width
    total_elems = max(num_devices, total_bytes // (2 * per_row_elems))
    rows = ((total_elems + num_devices - 1) // num_devices) * num_devices
    exact_bytes = rows * width * 2
    algo_b = _algo_bytes(collective, exact_bytes, num_devices)

    def _body(x: Any) -> Any:
        if collective == "all_gather":
            gathered = lax.all_gather(x, "x", axis=0, tiled=True)
            idx = lax.axis_index("x")
            rows_per_dev = rows // num_devices
            return lax.dynamic_slice(gathered, (idx * rows_per_dev, 0), (rows_per_dev, width))
        if collective == "psum_scatter":
            rep = lax.all_gather(x, "x", axis=0, tiled=True)
            return lax.psum_scatter(rep, "x", scatter_dimension=0, tiled=True)
        if collective == "psum":
            return lax.psum(x, "x")
        if collective == "ppermute":
            perm = [(i, (i + 1) % num_devices) for i in range(num_devices)]
            return lax.ppermute(x, "x", perm)
        if collective == "ragged_all_to_all":
            if "ragged_all_to_all" in dir(lax) and str(jax.devices()[0].platform).lower() == "tpu":
                rows_loc = rows // num_devices
                out_buf = jnp.zeros_like(x)
                chunk = max(1, rows_loc // num_devices)
                offsets = jnp.arange(num_devices, dtype=jnp.int32) * chunk
                sizes = jnp.full((num_devices,), chunk, dtype=jnp.int32)
                return lax.ragged_all_to_all(x, out_buf, offsets, sizes, offsets, sizes, axis_name="x")
            return lax.all_to_all(x, "x", split_axis=0, concat_axis=1, tiled=True)
        raise ValueError(f"unsupported collective {collective!r}")

    fn = jax.jit(shard_map_compat(jax, _body, mesh=mesh, in_specs=sharding.spec, out_specs=sharding.spec), in_shardings=sharding, out_shardings=sharding)

    rows_local = rows // num_devices
    proc_cnt = max(1, int(jax.process_count()))
    local_proc_rows = max(rows_local, rows // proc_cnt)
    local_arr = jnp.ones((local_proc_rows, width), dtype=jnp.bfloat16)
    seed_global = (
        jax.device_put(local_arr, sharding)
        if proc_cnt == 1
        else jax.make_array_from_process_local_data(sharding, local_arr)
    )

    def _args(iter_idx: int) -> Tuple[Any, ...]:
        del iter_idx
        return (seed_global,)

    hlo_counts: Dict[str, Tuple[int, int]] = {}
    try:
        hlo_text = fn.lower(seed_global).compile().as_text()
        hlo_counts = count_collectives(hlo_text)
    except Exception:
        hlo_counts = {}

    tgt = CallableJaxPerfTarget(
        fn,
        _args,
        tokens_per_step=rows,
        flops_per_step=0.0,
        bytes_per_step=algo_b,
        jax_mod=jax,
    )
    return tgt, hlo_counts


def _workload_for(
    collective: str,
    size_mb: int,
    *,
    num_devices: int,
    warmup: int,
    measure: int,
    hardware: str,
    dry_run: bool,
) -> PerfWorkloadSpec:
    exact_bytes = float(size_mb) * 1024.0 * 1024.0
    algo_b = _algo_bytes(collective, int(exact_bytes), num_devices)
    return PerfWorkloadSpec(
        name=f"{collective}-{size_mb}mb-d{num_devices}",
        runner="mock",
        phase="decode",
        batch_size=max(1, num_devices),
        prompt_len=1,
        kv_cache_len=size_mb,
        warmup_iters=warmup,
        measure_iters=measure,
        hardware_spec_name="cpu_mock" if dry_run else hardware,
        model_name="mock",
        num_chips=num_devices,
        model_flop_override=ModelFlopSpec(
            model_name=f"ici_{collective}",
            active_params_b=0.001,
            total_params_b=0.001,
            num_layers=1,
            hidden_size=1024,
            num_q_heads=1,
            num_kv_heads=1,
            head_dim=128,
            kv_bytes_per_token_per_layer=0.0,
            weight_bytes_per_param=1.0,
            per_chip_hbm_bytes_override=algo_b,
        ),
    )


def run_collective_sweep(
    *,
    collectives: Sequence[str],
    sizes_mb: Sequence[int],
    num_devices: int,
    warmup_iters: int = 2,
    measure_iters: int = 8,
    hardware: str = "tpu7x",
    dry_run: bool = False,
    mock_ranks: int = 0,
    ici_probe: bool = False,
) -> Dict[str, Any]:
    """Run ICI collective latency + effective-bandwidth sweeps and return report payload."""
    dist = DistributedBenchSpec(
        mode="mock_distributed" if mock_ranks > 0 else "single_host",
        jax_num_processes=max(1, int(mock_ranks)),
        mesh_tp=max(1, int(num_devices)),
    )
    hlo_by_name: Dict[str, Dict[str, Tuple[int, int]]] = {}
    workloads: List[PerfWorkloadSpec] = []
    for coll in collectives:
        for sz in sizes_mb:
            workloads.append(
                _workload_for(
                    coll,
                    sz,
                    num_devices=num_devices,
                    warmup=warmup_iters,
                    measure=measure_iters,
                    hardware=hardware,
                    dry_run=dry_run or mock_ranks > 0,
                )
            )

    def _run_with_mock_ranks(n_ranks: int) -> List[PerfReport]:
        barriers = InProcessMockBarrier.create_group(n_ranks)
        out_map: Dict[int, List[PerfReport]] = {}
        err_map: Dict[int, BaseException] = {}

        def _worker(rank: int) -> None:
            try:
                rdist = replace(dist, jax_process_id=rank, jax_num_processes=n_ranks)
                out_map[rank] = run_perf_sweep(
                    lambda: JaxPerfHarness(MockJaxPerfTarget(rank=rank, rank_delay_ms=0.2 * rank), barriers[rank], NoopProfilerHook(), rdist),
                    workloads,
                    continue_on_error=True,
                )
            except BaseException as exc:
                err_map[rank] = exc

        threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(n_ranks)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(_MOCK_THREAD_TIMEOUT_S)
        if err_map:
            first = err_map[min(err_map)]
            raise RuntimeError(f"mock rank failed: {first}") from first
        return out_map[0]

    reports: List[PerfReport] = []
    if mock_ranks > 0:
        reports = _run_with_mock_ranks(mock_ranks)
    elif dry_run:
        reports = run_perf_sweep(
            lambda: JaxPerfHarness(MockJaxPerfTarget(), SingleProcessBarrier(), NoopProfilerHook(), dist),
            workloads,
            continue_on_error=True,
        )
    else:
        for wl in workloads:
            coll = wl.name.split("-")[0]
            sz = int(wl.kv_cache_len)
            tgt, hlo_counts = _make_jax_collective_target(coll, sz, num_devices)
            hlo_by_name[wl.name] = hlo_counts
            reports.extend(
                run_perf_sweep(
                    lambda t=tgt: JaxPerfHarness(t, JaxDistributedBarrier() if dist.jax_num_processes > 1 else SingleProcessBarrier(), NoopProfilerHook(), dist),
                    [wl],
                    continue_on_error=False,
                )
            )

    rows: List[Dict[str, Any]] = []
    for rep in reports:
        wl = rep.workload
        coll = wl.name.split("-")[0]
        sz_mb = wl.kv_cache_len
        algo_b = _algo_bytes(coll, int(sz_mb) * 1024 * 1024, num_devices)
        p50 = rep.latency.p50_ms
        p99 = rep.latency.p99_ms
        bw = effective_bandwidth_gb_s(algo_b, p50)
        rows.append(
            {
                "name": wl.name,
                "collective": coll,
                "size_mb": sz_mb,
                "num_devices": num_devices,
                "algo_bytes": algo_b,
                "p50_ms": p50,
                "p99_ms": p99,
                "bw_eff_gb_s": bw,
                "hlo_collectives": hlo_by_name.get(wl.name, {}),
            }
        )

    payload = reports_to_json_payload(reports)
    payload["ici_collectives"] = rows
    if ici_probe:
        payload["topology_probe"] = probe_device_topology() if not (dry_run or mock_ranks > 0) else {
            "jax_available": False,
            "device_count": num_devices,
            "single_ici_slice": True,
            "slice_indices": [0],
            "dry_run": True,
        }
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ICI/DCN collective microbenchmark and topology probe.")
    ap.add_argument("--devices", type=int, default=8, help="device count in mesh (8 or 16)")
    ap.add_argument("--sizes-mb", default="4,16,64,256", help="comma payload sizes in MiB")
    ap.add_argument("--collectives", default=",".join(ALL_COLLECTIVES), help="comma list of collectives")
    ap.add_argument("--warmup-iters", type=int, default=2)
    ap.add_argument("--measure-iters", type=int, default=8)
    ap.add_argument("--hardware", default="tpu7x", help=f"one of {','.join(sorted(HARDWARE_SPECS))}")
    ap.add_argument("--ici-probe", action="store_true", help="probe device topology and run fast ICI bandwidth sweep")
    ap.add_argument("--dry-run", action="store_true", help="use MockJaxPerfTarget without importing jax")
    ap.add_argument("--mock-ranks", type=int, default=0, help="threaded mock rank count")
    ap.add_argument("--output-json", default=None)
    return ap


def _format_table(rows: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "| Collective | Size (MiB) | Devs | p50 (ms) | p99 (ms) | BW_eff (GB/s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['collective']} | {r['size_mb']} | {r['num_devices']} | "
            f"{r['p50_ms']:.3f} | {r['p99_ms']:.3f} | {r['bw_eff_gb_s']:.2f} |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    try:
        args = ap.parse_args(argv)
        collectives = _csv_collectives(args.collectives)
        if args.ici_probe and args.sizes_mb == "4,16,64,256":
            sizes = list(_PROBE_SIZES_MB)
        else:
            sizes = _csv_ints(args.sizes_mb, "--sizes-mb")
        if int(args.devices) < 1:
            raise ValueError("--devices must be >= 1")
    except (ValueError, SystemExit) as exc:
        if type(exc) is SystemExit:
            return exc.code if type(exc.code) is int else 2
        print(f"usage error: {exc}", file=sys.stderr)
        return 2

    payload = run_collective_sweep(
        collectives=collectives,
        sizes_mb=sizes,
        num_devices=int(args.devices),
        warmup_iters=int(args.warmup_iters),
        measure_iters=int(args.measure_iters),
        hardware=str(args.hardware),
        dry_run=bool(args.dry_run),
        mock_ranks=int(args.mock_ranks),
        ici_probe=bool(args.ici_probe),
    )
    print(_format_table(payload["ici_collectives"]))
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, default=str)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
