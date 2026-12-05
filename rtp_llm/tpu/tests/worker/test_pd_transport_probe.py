# -*- coding: utf-8 -*-
"""Unit tests for PD primary TCP default, topology/reachability probing, and AutoSelectKvTransport."""

from __future__ import annotations

import os
import socket
import sys

import numpy as np
import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from rtp_llm.tpu import protocol  # noqa: E402
from rtp_llm.tpu.worker.runtime.kv_transport import (  # noqa: E402
    AutoSelectKvTransport,
    IKvTransport,
    TcpKvWireTransport,
    create_kv_transport,
)
from rtp_llm.tpu.worker.runtime.pd_transport_probe import (  # noqa: E402
    FabricIdentity,
    ITransportProber,
    PATH_DMA,
    PATH_TCP,
    PdTransportProber,
    PeerProbeTarget,
)


def _contract() -> protocol.DmaTagContract:
    return protocol.DmaTagContract(
        tag="kv",
        num_layers=1,
        num_blocks=8,
        page_size=4,
        block_shape=(4, 2, 8),
        shard_block_shape=(4, 2, 8),
        dtype="bfloat16",
        shard_slot_bytes=128,
        tp_size=1,
        array_dtypes=("bfloat16",),
        array_shard_slot_bytes=(128,),
        array_shard_shapes=((4, 2, 8),),
    )


def _ticket(host: str, port: int = 19001, *, dma_supported: bool = True) -> protocol.DmaTransferTicket:
    ep = protocol.DmaEndpointInfo(
        host=host,
        control_address=f"{host}:{port}",
        transport_addresses=(f"{host}:{port + 1}",),
        backend="jax_transfer",
        dma_supported=dma_supported,
    )
    return protocol.DmaTransferTicket(
        uuid=42,
        request_id=7,
        tag="kv",
        endpoint=ep,
        contract=_contract(),
        layers=(0,),
        src_slots=(0, 1),
    )


class _StubDmaTransport(IKvTransport):
    def __init__(self, *, fail_pull: bool = False, fail_exc: bool = False) -> None:
        self.fail_pull = fail_pull
        self.fail_exc = fail_exc
        self.calls = 0
        self.closed = False

    def capabilities(self) -> protocol.DmaEndpointInfo:
        return protocol.DmaEndpointInfo(
            host="127.0.0.1",
            control_address="127.0.0.1:29000",
            backend="jax_transfer",
            dma_supported=True,
        )

    def stage_await_pull(self, ticket, slot_indices, tag_contract, *, arrays_by_layer=None):
        del arrays_by_layer
        return ticket

    def pull_into_slots(self, ticket, dst_slot_indices, tag_contract, *, pools_by_layer=None):
        del tag_contract, pools_by_layer
        self.calls += 1
        if self.fail_exc:
            raise RuntimeError("dma link reset")
        if self.fail_pull:
            return protocol.DmaPullResult(
                uuid=ticket.uuid,
                tag=ticket.tag,
                blocks_pulled=0,
                bytes_pulled=0,
                layers_pulled=0,
                mode="tcp_fallback",
                completed=False,
                fallback_reason="dma_timeout",
            )
        return protocol.DmaPullResult(
            uuid=ticket.uuid,
            tag=ticket.tag,
            blocks_pulled=len(dst_slot_indices),
            bytes_pulled=len(dst_slot_indices) * 128,
            layers_pulled=1,
            mode="pull_into_flat",
            completed=True,
        )

    def cancel_pull(self, uuid: int) -> None:
        del uuid

    def read_device_blocks(self, arr, idx_np: np.ndarray) -> bytes:
        del arr, idx_np
        return b""

    def write_device_blocks(self, arr, idx_np: np.ndarray, raw: bytes, block_shape=None, *, count=None):
        del idx_np, raw, block_shape, count
        return arr

    def close(self) -> None:
        self.closed = True


def test_create_kv_transport_defaults_to_primary_tcp_and_modes() -> None:
    assert type(create_kv_transport()) is TcpKvWireTransport
    assert type(create_kv_transport({})) is TcpKvWireTransport
    assert type(create_kv_transport({"kv_transport_mode": "tcp"})) is TcpKvWireTransport
    assert type(create_kv_transport(enabled=False)) is TcpKvWireTransport
    assert type(create_kv_transport({"kv_transport_mode": "auto"})) is AutoSelectKvTransport
    assert type(create_kv_transport({"kv_dma_enable": "auto"})) is AutoSelectKvTransport
    assert type(create_kv_transport(mode="auto")) is AutoSelectKvTransport
    with pytest.raises(ValueError, match="kv_transport_mode"):
        create_kv_transport({"kv_transport_mode": "invalid"})


def test_prober_fabric_selection_caching_ttl_and_refresh() -> None:
    now = [100.0]
    probes = [0]

    def _reach(addr: str, timeout_s: float) -> bool:
        del addr, timeout_s
        probes[0] += 1
        return True

    local = FabricIdentity(
        host="10.0.0.10",
        host_aliases=("10.0.0.10", "127.0.0.1", "localhost"),
        slice_id="slice-0",
        dma_capable=True,
    )
    prober = PdTransportProber(
        local_fabric=local,
        cache_ttl_s=10.0,
        reachability_fn=_reach,
        clock_fn=lambda: now[0],
    )
    same_target = PeerProbeTarget(
        peer_id="10.0.0.11:19001",
        host="10.0.0.11",
        control_address="10.0.0.11:19001",
        dma_supported=True,
        slice_id="slice-0",
    )
    # Cross-IP inside same TPU slice -> DMA eligible & cached on second call.
    r1 = prober.probe(same_target)
    assert r1.selected_path == PATH_DMA and r1.same_fabric and r1.reachable and not r1.cached
    r2 = prober.probe(same_target)
    assert r2.selected_path == PATH_DMA and r2.cached and probes[0] == 1

    # Explicit refresh re-runs probe.
    r3 = prober.probe(same_target, refresh=True)
    assert r3.selected_path == PATH_DMA and not r3.cached and probes[0] == 2

    # Advancing clock past TTL forces fresh probe.
    now[0] += 15.0
    r4 = prober.probe(same_target)
    assert not r4.cached and probes[0] == 3

    # Cross-slice or cross-host without matching slice routes cleanly to TCP.
    diff_slice = PeerProbeTarget(
        peer_id="10.0.0.12:19001",
        host="10.0.0.12",
        control_address="10.0.0.12:19001",
        dma_supported=True,
        slice_id="slice-1",
    )
    r_cross = prober.probe(diff_slice)
    assert r_cross.selected_path == PATH_TCP and not r_cross.dma_eligible and not r_cross.same_fabric

    # Invalidate works cleanly.
    prober.invalidate(same_target.peer_id)
    assert prober.cached_verdict(same_target.peer_id) is None

    # Probe error must never raise, must route to TCP.
    def _boom(addr: str, timeout_s: float) -> bool:
        del addr, timeout_s
        raise OSError("network timeout")

    err_prober = PdTransportProber(local_fabric=local, reachability_fn=_boom)
    r_err = err_prober.probe(same_target)
    assert r_err.selected_path == PATH_TCP and not r_err.reachable


def test_prober_real_socket_reachability_localhost() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        local = FabricIdentity(host="127.0.0.1", host_aliases=("127.0.0.1", "localhost"), dma_capable=True)
        prober = PdTransportProber(local_fabric=local, require_socket_reachability=True, probe_timeout_s=0.5)
        ok_ep = protocol.DmaEndpointInfo(host="127.0.0.1", control_address=f"127.0.0.1:{port}", dma_supported=True)
        assert prober.probe_endpoint(ok_ep).selected_path == PATH_DMA
        # Remote host IP must select TCP without even needing same fabric.
        remote_ep = protocol.DmaEndpointInfo(host="198.51.100.42", control_address="198.51.100.42:19001", dma_supported=True)
        assert prober.probe_endpoint(remote_ep).selected_path == PATH_TCP
    finally:
        srv.close()


def test_auto_select_kv_transport_routing_and_transparent_failover() -> None:
    local = FabricIdentity(host="127.0.0.1", host_aliases=("127.0.0.1", "localhost"), dma_capable=True)
    prober = PdTransportProber(local_fabric=local, cache_ttl_s=60.0)
    dma = _StubDmaTransport()
    auto = AutoSelectKvTransport(prober=prober, dma_transport=dma)

    # 1. Cross-host peer -> routes straight to TCP, never invokes DMA.
    cross_tk = _ticket("10.20.30.40", 19002, dma_supported=True)
    res_cross = auto.pull_into_slots(cross_tk, [0, 1], _contract())
    assert res_cross.mode == "tcp_fallback" and not res_cross.completed
    assert dma.calls == 0 and auto.stats()["tcp_routed_count"] == 1

    # 2. Same-fabric peer -> selects DMA.
    local_tk = _ticket("127.0.0.1", 19003, dma_supported=True)
    res_dma = auto.pull_into_slots(local_tk, [0, 1], _contract())
    assert res_dma.completed and res_dma.mode == "pull_into_flat"
    assert dma.calls == 1 and auto.stats()["dma_routed_count"] == 1

    # 3. Transparent failover when DMA pull raises -> returns tcp_fallback & demotes cached verdict.
    dma.fail_exc = True
    res_fail = auto.pull_into_slots(local_tk, [0, 1], _contract())
    assert res_fail.mode == "tcp_fallback" and not res_fail.completed
    assert "dma_failover" in (res_fail.fallback_reason or "")
    assert auto.stats()["failover_count"] == 1
    assert prober.cached_verdict("127.0.0.1:19003").selected_path == PATH_TCP

    # Subsequent transfer uses cached TCP demotion directly without touching DMA.
    dma.calls = 0
    res_cached_tcp = auto.pull_into_slots(local_tk, [0, 1], _contract())
    assert res_cached_tcp.mode == "tcp_fallback" and dma.calls == 0

    # 4. Explicit refresh restores DMA path after link recovery.
    dma.fail_exc = False
    refreshed = auto.refresh_probe(local_tk)
    assert refreshed.selected_path == PATH_DMA
    res_recovered = auto.pull_into_slots(local_tk, [0, 1], _contract())
    assert res_recovered.completed and dma.calls == 1

    # 5. Failing prober -> failover cleanly to TCP without raising.
    class _BrokenProber:
        def probe(self, target, *, refresh=False):
            del target, refresh
            raise RuntimeError("probe crashed")

        def probe_endpoint(self, endpoint, *, slice_id=None, refresh=False):
            del endpoint, slice_id, refresh
            raise RuntimeError("probe crashed")

        def cached_verdict(self, peer_id):
            del peer_id
            return None

        def invalidate(self, peer_id=None):
            del peer_id

        def record_failure(self, peer_id, reason):
            del peer_id, reason

    # Ensure broken prober implements ITransportProber protocol shape and fails over cleanly.
    p: ITransportProber = _BrokenProber()  # type: ignore[assignment]
    auto_broken = create_kv_transport({"kv_transport_mode": "auto"}, prober=p, dma_factory=lambda: dma)
    assert type(auto_broken) is AutoSelectKvTransport
    res_broken = auto_broken.pull_into_slots(local_tk, [0], _contract())
    assert res_broken.mode == "tcp_fallback" and not res_broken.completed
    auto.close()
    assert dma.closed
