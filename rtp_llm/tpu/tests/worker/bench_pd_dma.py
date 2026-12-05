# -*- coding: utf-8 -*-
"""Offline A/B benchmark: JAX Transfer DMA (_pull_into_flat / pull) vs pd_wire TCP."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import multiprocessing as mp
import os
import socket
import statistics
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class BenchConfig:
    context_tokens: Tuple[int, ...] = (4096, 16384, 32768)
    tokens_per_block: int = 16
    num_layers: int = 4
    kv_heads: int = 4
    head_dim: int = 128
    contiguous: bool = True
    iters: int = 3
    warmup: int = 1
    dry_run: bool = False
    cpu_devices: int = 8
    host: str = "127.0.0.1"


def _set_cpu_env(n_devs: int) -> None:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    flag = f"--xla_force_host_platform_device_count={n_devs}"
    cur = os.environ.get("XLA_FLAGS", "")
    if flag not in cur:
        os.environ["XLA_FLAGS"] = f"{cur} {flag}".strip()


def _free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _make_mesh_and_pools(tokens: int, cfg: BenchConfig, *, seed: int, zero: bool = False) -> Tuple[Any, Dict[int, Tuple[Any, Any]], int]:
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    devs = jax.local_devices()
    cp_sz = 2 if len(devs) >= 4 else 1
    tp_sz = max(1, len(devs) // cp_sz)
    sh = NamedSharding(Mesh(np.array(devs[: cp_sz * tp_sz]).reshape(cp_sz, tp_sz), ("cp", "tp")), P("cp", None, "tp"))
    blocks = max(cp_sz * 2, (tokens + cfg.tokens_per_block - 1) // cfg.tokens_per_block)
    if cfg.dry_run:
        blocks, tpb, hd, layers = max(cp_sz * 2, min(blocks, 64)), min(cfg.tokens_per_block, 4), min(cfg.head_dim, 32), min(cfg.num_layers, 2)
    else:
        tpb, hd, layers = cfg.tokens_per_block, cfg.head_dim, cfg.num_layers
    shape = (blocks, tpb, max(tp_sz, cfg.kv_heads), hd)
    rng = np.random.default_rng(seed)
    mk = (lambda: np.zeros(shape, np.float32)) if zero else (lambda: rng.standard_normal(shape).astype(np.float32))
    pools = {li: (jax.device_put(mk(), sh), jax.device_put(mk(), sh)) for li in range(layers)}
    return jax, pools, tp_sz


def _prefill_dma_worker(conn_q: Any, req_q: Any, stop_ev: Any, tokens: int, cfg: BenchConfig) -> None:
    if cfg.dry_run:
        _set_cpu_env(cfg.cpu_devices)
    from rtp_llm.tpu import protocol
    from rtp_llm.tpu.worker.runtime import jax_transfer_transport as jtt, pd_dma_ops

    jax, pools, tp_sz = _make_mesh_and_pools(tokens, cfg, seed=17, zero=False)
    tr = jtt.JaxTransferKvTransport(bind_cfg=jtt.resolve_dma_bind_config({"kv_dma_port": _free_port(cfg.host)}, host=cfg.host), jax_mod=jax)
    tr.register_tag_pools("bench_kv", {li: jtt.DmaPoolEntry(arrays=arrs) for li, arrs in pools.items()})
    ep, a0 = tr.capabilities(), pools[0][0]
    contract = pd_dma_ops.build_tag_contract("bench_kv", pools, num_blocks=int(a0.shape[0]), page_size=int(a0.shape[1]), tp_size=tp_sz)
    conn_q.put({"blocks": int(a0.shape[0]), "layers": sorted(pools)})
    while not stop_ev.is_set():
        try:
            msg = req_q.get(timeout=0.05)
        except Exception:
            continue
        if msg is None:
            break
        req_tk = protocol.DmaTransferTicket(uuid=0, request_id=int(msg["req_id"]), tag=msg["tag"], endpoint=ep, contract=contract, layers=tuple(msg["layers"]), src_slots=tuple(msg["slots"]), deadline_ms=30000)
        conn_q.put({"ticket": tr.stage_await_pull(req_tk, msg["slots"], contract, arrays_by_layer=pools)})
    tr.close()


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks, rem = [], n
    while rem > 0:
        pkt = sock.recv(min(rem, 1 << 20))
        if not pkt:
            raise RuntimeError("tcp eof")
        chunks.append(pkt)
        rem -= len(pkt)
    return b"".join(chunks)


def _bench_tcp_roundtrip(
    src_pools: Dict[int, Tuple[Any, Any]], dst_pools: Dict[int, Tuple[Any, Any]], slots: List[int], layers: List[int], cfg: BenchConfig,
) -> Tuple[float, int]:
    from rtp_llm.tpu.worker.runtime import pd_wire

    tcp = pd_wire.TcpKvWireTransport()
    payload = bytearray()
    for li in layers:
        for arr in src_pools[li]:
            raw = tcp.read_device_blocks(arr, slots)
            payload.extend(len(raw).to_bytes(8, "little") + raw)
    wire_bytes = bytes(payload)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv_sock:
        srv_sock.bind((cfg.host, 0))
        srv_sock.listen(4)
        t0 = time.perf_counter()
        with socket.create_connection((cfg.host, int(srv_sock.getsockname()[1])), timeout=10.0) as cli:
            srv_conn, _ = srv_sock.accept()
            send_err: List[BaseException] = []
            def _send_all() -> None:
                try:
                    srv_conn.sendall(len(wire_bytes).to_bytes(8, "little") + wire_bytes)
                except BaseException as exc:
                    send_err.append(exc)
            th = threading.Thread(target=_send_all, daemon=True)
            th.start()
            recv_buf = _recv_exact(cli, int.from_bytes(_recv_exact(cli, 8), "little"))
            th.join(timeout=10.0)
            srv_conn.close()
            if send_err:
                raise send_err[0]
    off = 0
    for li in layers:
        new_arrs = []
        for arr in dst_pools[li]:
            seg_len = int.from_bytes(recv_buf[off : off + 8], "little")
            off += 8
            new_arrs.append(tcp.write_device_blocks(arr, slots, recv_buf[off : off + seg_len]))
            off += seg_len
        dst_pools[li] = (new_arrs[0], new_arrs[1])
    return time.perf_counter() - t0, len(wire_bytes)


def run_benchmark_for_tokens(tokens: int, cfg: BenchConfig) -> Dict[str, Any]:
    if cfg.dry_run:
        _set_cpu_env(cfg.cpu_devices)
    from rtp_llm.tpu.worker.runtime import jax_transfer_transport as jtt, pd_dma_ops

    ctx = mp.get_context("spawn")
    conn_q, req_q, stop_ev = ctx.Queue(), ctx.Queue(), ctx.Event()
    proc = ctx.Process(target=_prefill_dma_worker, args=(conn_q, req_q, stop_ev, tokens, cfg))
    proc.start()
    info = conn_q.get(timeout=30.0)
    jax, dst_pools, tp_sz = _make_mesh_and_pools(tokens, cfg, seed=99, zero=True)
    _, tcp_src_pools, _ = _make_mesh_and_pools(tokens, cfg, seed=17, zero=False)
    _, tcp_dst_pools, _ = _make_mesh_and_pools(tokens, cfg, seed=101, zero=True)
    n_blocks, layers = int(info["blocks"]), list(info["layers"])
    slots = list(range(min(n_blocks, max(2, n_blocks // 2)))) if cfg.contiguous else [i for i in range(0, n_blocks, 2)][: max(2, n_blocks // 2)]

    d_tr = jtt.JaxTransferKvTransport(bind_cfg=jtt.resolve_dma_bind_config({"kv_dma_port": _free_port(cfg.host)}, host=cfg.host), jax_mod=jax)
    d_tr.register_tag_pools("bench_kv", {li: jtt.DmaPoolEntry(arrays=arrs, setter=lambda na, _li=li: dst_pools.__setitem__(_li, tuple(na))) for li, arrs in dst_pools.items()})
    a0 = dst_pools[0][0]
    d_contract = pd_dma_ops.build_tag_contract("bench_kv", dst_pools, num_blocks=int(a0.shape[0]), page_size=int(a0.shape[1]), tp_size=tp_sz)
    dma_times, tcp_times, dma_bytes, tcp_bytes, last_mode = [], [], 0, 0, ""
    try:
        for step in range(cfg.warmup + cfg.iters):
            req_q.put({"tag": "bench_kv", "slots": slots, "layers": layers, "req_id": step + 1})
            staged = conn_q.get(timeout=30.0)
            t0 = time.perf_counter()
            res = d_tr.pull_into_slots(staged["ticket"], slots, d_contract)
            dt_dma = time.perf_counter() - t0
            assert res.completed, f"DMA pull failed: {res.fallback_reason}"
            last_mode = res.mode
            dt_tcp, tb = _bench_tcp_roundtrip(tcp_src_pools, tcp_dst_pools, slots, layers, cfg)
            if step >= cfg.warmup:
                dma_times.append(dt_dma)
                tcp_times.append(dt_tcp)
                dma_bytes, tcp_bytes = int(res.bytes_pulled), int(tb)
    finally:
        stop_ev.set()
        req_q.put(None)
        d_tr.close()
        proc.join(timeout=15.0)
        if proc.is_alive():
            proc.terminate()

    med_dma, med_tcp = (statistics.median(dma_times) if dma_times else 0.0), (statistics.median(tcp_times) if tcp_times else 0.0)
    return {
        "context_tokens": int(tokens), "blocks_transferred": len(slots), "contiguous": bool(cfg.contiguous),
        "dma_mode": last_mode, "dma_bytes": dma_bytes, "tcp_bytes": tcp_bytes,
        "dma_median_ms": round(med_dma * 1000.0, 3), "tcp_median_ms": round(med_tcp * 1000.0, 3),
        "dma_gbps": round((dma_bytes / max(med_dma, 1e-9)) / (1024 ** 3), 4),
        "tcp_gbps": round((tcp_bytes / max(med_tcp, 1e-9)) / (1024 ** 3), 4),
        "speedup_vs_tcp": round(med_tcp / max(med_dma, 1e-9), 3), "dry_run": bool(cfg.dry_run),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="PD KV DMA vs TCP benchmark")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--non-contiguous", action="store_true")
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--contexts", type=str, default="4096,16384,32768")
    args = ap.parse_args(argv)
    cfg = BenchConfig(
        context_tokens=tuple(int(x.strip()) for x in args.contexts.split(",") if x.strip()),
        contiguous=not args.non_contiguous, iters=max(1, int(args.iters)), warmup=max(0, int(args.warmup)), dry_run=bool(args.dry_run),
    )
    print(json.dumps({"results": [run_benchmark_for_tokens(tok, cfg) for tok in cfg.context_tokens]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
