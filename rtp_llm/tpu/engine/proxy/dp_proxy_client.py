# -*- coding: utf-8 -*-
"""Rank-side adapter / bring-up for the CUDA-style host DP coordinator (stdlib + protocol only).

* :class:`DpProxyClient` exposes the :class:`WorkerClient` surface the 2-graph wire helpers and the proxy use
  (``forward_fetch`` / ``spec_accept_and_propose_fetch`` / ``forward_reset`` / ``send_request`` plus the
  ``dp_submit_graph1`` / ``dp_submit_graph2`` / ``dp_sync_fallback`` hooks) and forwards everything to the
  host coordinator, so ``TpuProxyModel._rpc_client()`` can return it when ``local_dp_size > 1``.
* :class:`DpRankWorkerClient` is a plain ``WorkerClient`` whose KV RPCs translate rank-local block ids into
  global ids (PD / KV-copy data plane that talks to the worker directly).
* ``dp_bring_up`` / ``dp_publish_ready`` implement the process bring-up: only local DP rank 0 spawns the worker
  and serves the coordinator; ranks > 0 retry-connect until the health timeout and size their KV cache from
  ``blocks_per_dp``.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from ... import protocol as P
from ...protocol import WorkerClient, WorkerError, WorkerRequestError
from .dp_coordinator import (
    DEFAULT_BARRIER_TIMEOUT_S, DEFAULT_INIT_TIMEOUT_S, DpCoordinatorClient, DpHostCoordinatorServer, coordinator_address,
)
from .dp_coordinator_merge import translate_kv_params

LOGGER = logging.getLogger("rtp_llm.tpu.engine.proxy.dp_proxy_client")

__all__ = [
    "DpProxyClient",
    "DpRankWorkerClient",
    "DpTopology",
    "adapter_for",
    "connect_dp_follower",
    "dp_blocks_per_dp",
    "dp_bring_up",
    "dp_client",
    "dp_publish_ready",
    "face_blocks_per_dp",
    "install_bridge_translation",
    "reset_dp_state",
    "start_dp_leader",
]

_FORWARD_METHODS = frozenset((
    P.METHOD_FORWARD, P.METHOD_FORWARD_STAGE, P.METHOD_FORWARD_SUBMIT, P.METHOD_FORWARD_FETCH,
    P.METHOD_SPEC_ACCEPT_AND_PROPOSE_SUBMIT, P.METHOD_SPEC_ACCEPT_AND_PROPOSE_FETCH,
))


class _DpState:
    server: Optional[DpHostCoordinatorServer] = None
    client: Optional[DpCoordinatorClient] = None
    info: Optional[Dict[str, Any]] = None
    lock = threading.Lock()


_STATE = _DpState()


def reset_dp_state() -> None:
    """Close and forget the process-global coordinator (tests / shutdown)."""
    with _STATE.lock:
        server, client, _STATE.server, _STATE.client, _STATE.info = _STATE.server, _STATE.client, None, None, None
    if client is not None:
        client.close()
    if server is not None:
        server.close()


def dp_client() -> Optional[DpCoordinatorClient]:
    return _STATE.client


class DpTopology:
    """Lazy per-rank view of the host topology (blocks_per_dp / by-tag pools) used for KV id translation."""

    def __init__(self, rank: int, client: Callable[[], Optional[DpCoordinatorClient]]) -> None:
        self.rank, self._client, self._info = int(rank), client, None

    def info(self) -> Dict[str, Any]:
        if self._info is None:
            c = self._client()
            if c is None:
                raise WorkerRequestError("DP coordinator is not initialised for this process")
            self._info = c.dp_init_info()
        return self._info

    def offset_for_tag(self, tag: Optional[str]) -> int:
        info = self.info()
        by_tag = info["blocks_per_dp_by_tag"] if "blocks_per_dp_by_tag" in info else {}
        return self.rank * int(by_tag[tag] if (tag is not None and tag in by_tag) else info["blocks_per_dp"])


class DpRankWorkerClient(WorkerClient):
    """``WorkerClient`` that rewrites rank-local KV block ids to global ids on the wire."""

    def __init__(self, host: str, port: int, topology: DpTopology, **kw: Any) -> None:
        super().__init__(host, port, **kw)
        self._dp_topology = topology

    def send_request(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Any:
        if method in (P.METHOD_KV_READ, P.METHOD_KV_WRITE, P.METHOD_KV_COPY, P.METHOD_KV_FREE):
            params = translate_kv_params(method, params or {}, self._dp_topology.offset_for_tag)
        return super().send_request(method, params, timeout=timeout)


class DpProxyClient:
    """WorkerClient-compatible adapter over a :class:`DpCoordinatorClient` (one per rank)."""

    is_dp_coordinator = True

    def __init__(self, coord: DpCoordinatorClient) -> None:
        self.coord = coord

    # -- 2-graph wire hooks (ctl = step_kind / is_noop / needs_drain / in_flight / attempt from the C++ payload)
    def dp_submit_graph1(self, wire: Dict[str, Any], ctl: Dict[str, Any]) -> Dict[str, Any]:
        noop = bool(ctl["is_noop"])
        return self.coord.dp_submit_graph1(
            None if noop else wire, step_kind=str(ctl["step_kind"]), is_noop=noop, needs_drain=bool(ctl["needs_drain"]),
            in_flight=int(ctl["in_flight"]), attempt=int(ctl["attempt"]),
        )

    def dp_sync_fallback(self, wire: Dict[str, Any], ctl: Dict[str, Any]) -> Dict[str, Any]:
        return self.coord.dp_sync_fallback(wire, in_flight=int(ctl["in_flight"]), attempt=int(ctl["attempt"]))

    def dp_submit_graph2(self, wire: Dict[str, Any], ctl: Dict[str, Any]) -> Dict[str, Any]:
        return self.coord.dp_submit_graph2(wire, is_noop=bool(ctl["is_noop"]))

    # -- WorkerClient surface
    def forward_fetch(self, handle: int, block: bool = True, timeout_ms: Optional[int] = None, timeout: Optional[float] = None, **_kw: Any) -> Dict[str, Any]:
        del timeout
        return self.coord.dp_fetch_normal(int(handle), block=block, timeout_ms=timeout_ms)

    def spec_accept_and_propose_fetch(self, handle: int, *, block: bool = True, timeout_ms: Optional[int] = None, timeout: Optional[float] = None) -> Dict[str, Any]:
        del timeout
        return self.coord.dp_fetch_graph2(int(handle), block=block, timeout_ms=timeout_ms)

    def forward_reset(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        del timeout
        return self.coord.dp_reset_async("forward_reset")

    def kv_free(self, blocks: List[int], *, tag: Optional[str] = None, timeout: Optional[float] = None) -> Dict[str, Any]:
        del timeout
        return self.coord.dp_kv_free(blocks, tag=tag)

    def release_request(self, request_id: Any, *, timeout: Optional[float] = None) -> Dict[str, Any]:
        del timeout
        return self.coord.dp_release_request(request_id)

    def send_request(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Any:
        del timeout
        p = dict(params or {})
        if method == P.METHOD_KV_FREE:
            return self.coord.dp_kv_free(p["blocks"], tag=p["tag"] if "tag" in p else None)
        if method == P.METHOD_RELEASE_REQUEST:
            return self.coord.dp_release_request(p["request_id"])
        if method == P.METHOD_FORWARD_RESET:
            return self.coord.dp_reset_async("send_request")
        if method in _FORWARD_METHODS:
            raise WorkerRequestError(f"{method} is not available on a DP rank client; use the Graph-1/2 wire helpers")
        return self.coord.dp_worker_op(method, p)

    def close(self) -> None:
        return None


def install_bridge_translation(bridge: Any, addr: Tuple[str, int], rank: int) -> None:
    """Make a ``NativePdBridge`` talk to the worker through block-id-translating clients (rank-local -> global ids)."""
    topo = DpTopology(rank, dp_client)

    def factory() -> DpRankWorkerClient:
        return DpRankWorkerClient(addr[0], int(addr[1]), topo)

    bridge._new_stream_client = factory
    bridge._client = factory()


def adapter_for(proxy: Any) -> DpProxyClient:
    """Cached per-proxy adapter over the process-global coordinator client."""
    cached = proxy._dp_proxy_client if "_dp_proxy_client" in dir(proxy) else None
    if cached is not None:
        return cached
    coord = _STATE.client
    if coord is None:
        raise WorkerRequestError("DP coordinator is not initialised (local_dp_size > 1 requires dp_bring_up)")
    proxy._dp_proxy_client = DpProxyClient(coord)
    return proxy._dp_proxy_client


# ---------------------------------------------------------------------------------------------- bring-up
def _worker_port() -> int:
    from ..config.engine_config import cfg_int
    from ..runtime.spawn import DEFAULT_WORKER_PORT, resolved_worker_addr

    addr = resolved_worker_addr()
    return int(addr[1]) if addr is not None else cfg_int(None, "worker_port", DEFAULT_WORKER_PORT)


def _default_factory() -> Any:
    from ..config.engine_config import cfg_int, cfg_str
    from ..runtime.spawn import DEFAULT_WORKER_HOST, DEFAULT_WORKER_PORT, resolved_worker_addr

    addr = resolved_worker_addr()
    host, port = addr if addr is not None else (cfg_str(None, "worker_host") or DEFAULT_WORKER_HOST, cfg_int(None, "worker_port", DEFAULT_WORKER_PORT))
    return WorkerClient(host, int(port))


def start_dp_leader(
    dp_size: int, max_seqs_per_rank: int, *, worker_port: Optional[int] = None,
    factory: Optional[Callable[[], Any]] = None, address: Optional[Tuple[str, Any]] = None,
) -> DpCoordinatorClient:
    """Local DP rank 0: start the coordinator server (idempotent); returns the in-process loopback client."""
    from ..config.engine_config import cfg_float

    with _STATE.lock:
        if _STATE.server is not None and _STATE.client is not None:
            return _STATE.client
        server = DpHostCoordinatorServer(
            factory or _default_factory, dp_size, None, max_seqs_per_rank,
            barrier_timeout_s=cfg_float(None, "dp_barrier_timeout_s", DEFAULT_BARRIER_TIMEOUT_S),
            init_timeout_s=cfg_float(None, "worker_init_timeout_s", DEFAULT_INIT_TIMEOUT_S),
        )
        server.start(address or coordinator_address(worker_port if worker_port is not None else _worker_port()))
        _STATE.server, _STATE.client = server, server.local_client()
        LOGGER.info("DP host coordinator listening (dp_size=%d, max_seqs_per_rank=%d)", dp_size, max_seqs_per_rank)
        return _STATE.client


def connect_dp_follower(
    rank: int, *, worker_port: Optional[int] = None, timeout_s: Optional[float] = None, poll_s: float = 1.0,
    address: Optional[Tuple[str, Any]] = None, clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> DpCoordinatorClient:
    """Local DP rank > 0: retry-connect to rank 0's coordinator until the health timeout (idempotent)."""
    from ..config.engine_config import cfg_float
    from ..runtime.spawn import DEFAULT_HEALTH_TIMEOUT_S

    with _STATE.lock:
        if _STATE.client is not None:
            return _STATE.client
    addr = address or coordinator_address(worker_port if worker_port is not None else _worker_port())
    budget = float(timeout_s if timeout_s is not None else cfg_float(None, "worker_health_timeout_s", DEFAULT_HEALTH_TIMEOUT_S))
    deadline, last = clock() + budget, None
    client = DpCoordinatorClient(rank, address=addr)
    while True:
        try:
            client.probe()
            break
        except OSError as exc:
            last = exc
        if clock() >= deadline:
            raise WorkerError(f"DP coordinator {addr} unreachable after {budget}s (last error: {last})")
        sleep(poll_s)
    with _STATE.lock:
        _STATE.client = client
    return client


def dp_bring_up(pc: Any, max_seqs_per_rank: int, *, worker_port: Optional[int] = None) -> str:
    """Process bring-up. Returns ``"off"`` (D == 1), ``"leader"`` (rank 0: spawn the worker next) or ``"follower"``.

    A follower returns only once the coordinator reports the host worker initialised (``dp_init_info``), so the
    caller may immediately size its KV cache from ``blocks_per_dp``.
    """
    from ..config.parallel_config import resolve_local_dp

    size, rank = resolve_local_dp(pc)
    if size <= 1:
        return "off"
    if rank == 0:
        start_dp_leader(size, max_seqs_per_rank, worker_port=worker_port)
        return "leader"
    client = connect_dp_follower(rank, worker_port=worker_port)
    _STATE.info = client.dp_init_info()
    if int(_STATE.info["max_seqs_per_rank"]) != int(max_seqs_per_rank) or int(_STATE.info["dp_size"]) != size:
        raise RuntimeError(f"DP topology mismatch with rank 0: coordinator={_STATE.info!r}, local dp_size={size}, max_seqs_per_rank={max_seqs_per_rank}")
    return "follower"


def dp_publish_ready(pc: Any, runner_state: Dict[str, Any], kv_cfg: Any = None) -> Optional[int]:
    """Resolve ``blocks_per_dp`` for this rank (rank 0: from the worker state, then publish to followers)."""
    from ..config.parallel_config import resolve_local_dp
    from ..runtime.hbm_sizing import extract_worker_kv_num_blocks

    size, rank = resolve_local_dp(pc)
    if size <= 1:
        return None
    if rank != 0:
        return int(_STATE.info["blocks_per_dp"]) if _STATE.info is not None else int(dp_client().dp_init_info()["blocks_per_dp"])
    server = _STATE.server
    if server is None:
        return None
    wb = extract_worker_kv_num_blocks(runner_state)
    eb = int((kv_cfg.test_block_num if (kv_cfg is not None and "test_block_num" in dir(kv_cfg)) else 0) or 0)
    bpd = (int(wb) // size) if wb else eb
    if bpd <= 0:
        raise RuntimeError(f"cannot derive blocks_per_dp from worker state (num_blocks={wb}, test_block_num={eb}, dp={size})")
    page = int(runner_state["page_size"]) if ("page_size" in runner_state and runner_state["page_size"] is not None) else None
    pools = runner_state["pools"] if ("pools" in runner_state and type(runner_state["pools"]) is dict) else {}
    by_tag = {str(t): int(p["num_blocks"]) // size for t, p in pools.items() if (type(p) is dict and "num_blocks" in p and p["num_blocks"])}
    caps = {k: runner_state[k] for k in ("supports_async_forward", "supports_2graph_spec", "supports_future_map_target_verify", "max_in_flight", "future_map_capacity", "future_map_row_width") if k in runner_state}
    server.set_ready(bpd, page, caps, by_tag)
    _STATE.info = server.handle({"op": "dp_init_info", "local_dp_rank": 0})["result"]
    return bpd


def face_blocks_per_dp(face: Any, runner_state: Any) -> Optional[int]:
    """Per-rank KV blocks for an engine model face under host DP; ``None`` when D == 1 or for a draft face."""
    from ..config.parallel_config import resolve_local_dp

    pc = face.parallelism_config if "parallelism_config" in dir(face) else None
    if face._is_draft_face or face.kv_cache_config is None or resolve_local_dp(pc)[0] <= 1:
        return None
    return dp_publish_ready(pc, dict(runner_state or {}), face.kv_cache_config)


def dp_blocks_per_dp() -> Optional[int]:
    return int(_STATE.info["blocks_per_dp"]) if _STATE.info is not None else None
