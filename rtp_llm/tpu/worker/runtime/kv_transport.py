# -*- coding: utf-8 -*-
"""L3 KV transport interface, pd_wire TCP fallback transport, and factory selector."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from rtp_llm.tpu import protocol
from .pd_transport_probe import (
    ITransportProber,
    PATH_DMA,
    PATH_TCP,
    PdTransportProber,
    PeerProbeTarget,
    TransportProbeResult,
    peer_target_from_endpoint,
    peer_target_from_ticket,
)

__all__ = ["AutoSelectKvTransport", "IKvTransport", "TcpKvWireTransport", "create_kv_transport"]

LOGGER = logging.getLogger(__name__)


class IKvTransport:
    """L3 KV transport seam supporting zero-repack DMA alongside pd_wire TCP fallback."""

    def capabilities(self) -> protocol.DmaEndpointInfo:
        raise NotImplementedError

    def stage_await_pull(
        self,
        ticket: protocol.DmaTransferTicket,
        slot_indices: Sequence[int],
        tag_contract: protocol.DmaTagContract,
        *,
        arrays_by_layer: Optional[Mapping[int, Sequence[Any]]] = None,
    ) -> protocol.DmaTransferTicket:
        raise NotImplementedError

    def pull_into_slots(
        self,
        ticket: protocol.DmaTransferTicket,
        dst_slot_indices: Sequence[int],
        tag_contract: protocol.DmaTagContract,
        *,
        pools_by_layer: Optional[Mapping[int, Any]] = None,
    ) -> protocol.DmaPullResult:
        raise NotImplementedError

    def cancel_pull(self, uuid: int) -> None:
        raise NotImplementedError

    def read_device_blocks(self, arr: Any, idx_np: np.ndarray) -> bytes:
        raise NotImplementedError

    def write_device_blocks(
        self,
        arr: Any,
        idx_np: np.ndarray,
        raw: bytes,
        block_shape: Optional[Tuple[int, ...]] = None,
        *,
        count: Optional[int] = None,
    ) -> Any:
        raise NotImplementedError

    def close(self) -> None:
        return None


class TcpKvWireTransport(IKvTransport):
    """Default pd_wire TCP fallback transport implementing IKvTransport."""

    def capabilities(self) -> protocol.DmaEndpointInfo:
        return protocol.DmaEndpointInfo(host="127.0.0.1", control_address="", backend="tcp", dma_supported=False)

    def stage_await_pull(
        self,
        ticket: protocol.DmaTransferTicket,
        slot_indices: Sequence[int],
        tag_contract: protocol.DmaTagContract,
        *,
        arrays_by_layer: Optional[Mapping[int, Sequence[Any]]] = None,
    ) -> protocol.DmaTransferTicket:
        del arrays_by_layer
        return protocol.DmaTransferTicket(
            uuid=ticket.uuid,
            request_id=ticket.request_id,
            tag=ticket.tag,
            endpoint=self.capabilities(),
            contract=tag_contract,
            layers=ticket.layers,
            src_slots=tuple(int(s) for s in slot_indices),
            staged_contiguous=False,
            deadline_ms=ticket.deadline_ms,
            fallback_reason="tcp_transport_only",
        )

    def pull_into_slots(
        self,
        ticket: protocol.DmaTransferTicket,
        dst_slot_indices: Sequence[int],
        tag_contract: protocol.DmaTagContract,
        *,
        pools_by_layer: Optional[Mapping[int, Any]] = None,
    ) -> protocol.DmaPullResult:
        del dst_slot_indices, tag_contract, pools_by_layer
        return protocol.DmaPullResult(
            uuid=ticket.uuid,
            tag=ticket.tag,
            blocks_pulled=0,
            bytes_pulled=0,
            layers_pulled=0,
            mode="tcp_fallback",
            completed=False,
            fallback_reason="tcp_transport_only",
        )

    def cancel_pull(self, uuid: int) -> None:
        del uuid

    def read_device_blocks(self, arr: Any, idx_np: np.ndarray) -> bytes:
        from . import pd_wire

        return pd_wire.read_device_blocks(arr, idx_np)

    def write_device_blocks(
        self,
        arr: Any,
        idx_np: np.ndarray,
        raw: bytes,
        block_shape: Optional[Tuple[int, ...]] = None,
        *,
        count: Optional[int] = None,
    ) -> Any:
        from . import pd_wire

        return pd_wire.write_device_blocks(arr, idx_np, raw, block_shape, count=count)


class AutoSelectKvTransport(IKvTransport):
    """Probing KV transport that prefers primary TCP and upgrades to DMA only on same-fabric success."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        *,
        prober: Optional[ITransportProber] = None,
        tcp_transport: Optional[TcpKvWireTransport] = None,
        dma_transport: Optional[IKvTransport] = None,
        dma_factory: Optional[Callable[[], Optional[IKvTransport]]] = None,
        jax_mod: Any = None,
    ) -> None:
        self._config = dict(config or {})
        self._tcp = tcp_transport if tcp_transport is not None else TcpKvWireTransport()
        self._prober: ITransportProber = (
            prober if prober is not None else PdTransportProber(self._config, jax_mod=jax_mod)
        )
        self._jax_mod = jax_mod
        self._dma_factory = dma_factory
        self._dma: Optional[IKvTransport] = dma_transport
        self._dma_init_attempted = dma_transport is not None
        self._lock = threading.RLock()
        self._dma_routed_count = 0
        self._tcp_routed_count = 0
        self._failover_count = 0

    @property
    def prober(self) -> ITransportProber:
        return self._prober

    @property
    def tcp_transport(self) -> TcpKvWireTransport:
        return self._tcp

    def _get_dma(self) -> Optional[IKvTransport]:
        with self._lock:
            if self._dma_init_attempted:
                return self._dma
            self._dma_init_attempted = True
            if self._dma_factory is not None:
                try:
                    self._dma = self._dma_factory()
                except ValueError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("AutoSelectKvTransport DMA factory unavailable (%s); staying on TCP", exc)
                    self._dma = None
                return self._dma
            try:
                from .jax_transfer_transport import JaxTransferKvTransport

                self._dma = JaxTransferKvTransport.from_config(self._config, jax_mod=self._jax_mod)
            except ValueError:
                raise
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("JaxTransferKvTransport unavailable (%s); staying on TCP", exc)
                self._dma = None
            return self._dma

    def _target_for(
        self,
        ticket_or_endpoint: Union[protocol.DmaTransferTicket, protocol.DmaEndpointInfo, PeerProbeTarget],
        *,
        slice_id: Optional[str] = None,
    ) -> PeerProbeTarget:
        if type(ticket_or_endpoint) is PeerProbeTarget:
            return ticket_or_endpoint
        if type(ticket_or_endpoint) is protocol.DmaTransferTicket:
            return peer_target_from_ticket(ticket_or_endpoint, slice_id=slice_id)
        if type(ticket_or_endpoint) is protocol.DmaEndpointInfo:
            return peer_target_from_endpoint(ticket_or_endpoint, slice_id=slice_id)
        raise TypeError(f"unsupported probe target type: {type(ticket_or_endpoint).__name__}")

    def select_path(
        self,
        ticket_or_endpoint: Union[protocol.DmaTransferTicket, protocol.DmaEndpointInfo, PeerProbeTarget],
        *,
        slice_id: Optional[str] = None,
        refresh: bool = False,
    ) -> TransportProbeResult:
        """Probe peer reachability/topology and return whether DMA or TCP should handle transfers."""
        target = self._target_for(ticket_or_endpoint, slice_id=slice_id)
        try:
            verdict = self._prober.probe(target, refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            self._prober.record_failure(target.peer_id, f"probe_exception:{exc}")
            return TransportProbeResult(
                peer_id=target.peer_id,
                selected_path=PATH_TCP,
                dma_eligible=False,
                reachable=False,
                same_fabric=False,
                reason=f"probe_exception:{exc}",
                probed_monotonic_s=0.0,
            )
        if verdict.selected_path == PATH_DMA:
            try:
                dma = self._get_dma()
            except Exception as exc:  # noqa: BLE001
                self._prober.record_failure(target.peer_id, f"dma_init_error:{exc}")
                return TransportProbeResult(
                    peer_id=target.peer_id,
                    selected_path=PATH_TCP,
                    dma_eligible=False,
                    reachable=verdict.reachable,
                    same_fabric=verdict.same_fabric,
                    reason=f"dma_init_error:{exc}",
                    probed_monotonic_s=verdict.probed_monotonic_s,
                    rtt_ms=verdict.rtt_ms,
                )
            if dma is None:
                self._prober.record_failure(target.peer_id, "dma_backend_unavailable")
                return TransportProbeResult(
                    peer_id=target.peer_id,
                    selected_path=PATH_TCP,
                    dma_eligible=False,
                    reachable=verdict.reachable,
                    same_fabric=verdict.same_fabric,
                    reason="dma_backend_unavailable",
                    probed_monotonic_s=verdict.probed_monotonic_s,
                    rtt_ms=verdict.rtt_ms,
                )
        return verdict

    def refresh_probe(
        self,
        ticket_or_endpoint: Union[protocol.DmaTransferTicket, protocol.DmaEndpointInfo, PeerProbeTarget],
        *,
        slice_id: Optional[str] = None,
    ) -> TransportProbeResult:
        return self.select_path(ticket_or_endpoint, slice_id=slice_id, refresh=True)

    def invalidate_probe(self, peer_id: Optional[str] = None) -> None:
        self._prober.invalidate(peer_id)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "dma_routed_count": self._dma_routed_count,
                "tcp_routed_count": self._tcp_routed_count,
                "failover_count": self._failover_count,
            }

    def capabilities(self) -> protocol.DmaEndpointInfo:
        try:
            dma = self._get_dma()
        except Exception:  # noqa: BLE001
            dma = None
        if dma is not None:
            return dma.capabilities()
        return self._tcp.capabilities()

    def stage_await_pull(
        self,
        ticket: protocol.DmaTransferTicket,
        slot_indices: Sequence[int],
        tag_contract: protocol.DmaTagContract,
        *,
        arrays_by_layer: Optional[Mapping[int, Sequence[Any]]] = None,
    ) -> protocol.DmaTransferTicket:
        try:
            dma = self._get_dma()
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("DMA stage failed (%s); falling back to TcpKvWireTransport", exc)
            dma = None
        if dma is not None:
            try:
                return dma.stage_await_pull(ticket, slot_indices, tag_contract, arrays_by_layer=arrays_by_layer)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._failover_count += 1
                LOGGER.warning("DMA stage_await_pull failed (%s); falling back to TcpKvWireTransport", exc)
        return self._tcp.stage_await_pull(ticket, slot_indices, tag_contract, arrays_by_layer=arrays_by_layer)

    def pull_into_slots(
        self,
        ticket: protocol.DmaTransferTicket,
        dst_slot_indices: Sequence[int],
        tag_contract: protocol.DmaTagContract,
        *,
        pools_by_layer: Optional[Mapping[int, Any]] = None,
        refresh_probe: bool = False,
    ) -> protocol.DmaPullResult:
        verdict = self.select_path(ticket, refresh=refresh_probe)
        target = peer_target_from_ticket(ticket)
        if verdict.selected_path != PATH_DMA:
            with self._lock:
                self._tcp_routed_count += 1
            res = self._tcp.pull_into_slots(ticket, dst_slot_indices, tag_contract, pools_by_layer=pools_by_layer)
            return protocol.DmaPullResult(
                uuid=res.uuid,
                tag=res.tag,
                blocks_pulled=res.blocks_pulled,
                bytes_pulled=res.bytes_pulled,
                layers_pulled=res.layers_pulled,
                mode=res.mode,
                completed=res.completed,
                fallback_reason=verdict.reason or res.fallback_reason,
            )

        dma = self._get_dma()
        if dma is None:
            self._prober.record_failure(target.peer_id, "dma_backend_unavailable")
            with self._lock:
                self._failover_count += 1
                self._tcp_routed_count += 1
            return self._tcp.pull_into_slots(ticket, dst_slot_indices, tag_contract, pools_by_layer=pools_by_layer)

        try:
            res = dma.pull_into_slots(ticket, dst_slot_indices, tag_contract, pools_by_layer=pools_by_layer)
        except Exception as exc:  # noqa: BLE001
            self._prober.record_failure(target.peer_id, f"pull_error:{exc}")
            with self._lock:
                self._failover_count += 1
                self._tcp_routed_count += 1
            LOGGER.warning("DMA pull_into_slots failed for peer=%s (%s); failing over to TCP", target.peer_id, exc)
            return protocol.DmaPullResult(
                uuid=ticket.uuid,
                tag=ticket.tag,
                blocks_pulled=0,
                bytes_pulled=0,
                layers_pulled=0,
                mode="tcp_fallback",
                completed=False,
                fallback_reason=f"dma_failover:{exc}",
            )
        if res.completed:
            with self._lock:
                self._dma_routed_count += 1
            return res
        # Keep the probe cache clean when DMA fails for transport/timeout reasons vs local layout mismatches.
        reason = str(res.fallback_reason or "")
        if "timeout" in reason or "connect" in reason or "unreachable" in reason or "error" in reason:
            self._prober.record_failure(target.peer_id, reason or "dma_incomplete")
            with self._lock:
                self._failover_count += 1
        with self._lock:
            self._tcp_routed_count += 1
        return res

    def cancel_pull(self, uuid: int) -> None:
        with self._lock:
            dma = self._dma
        if dma is not None:
            try:
                dma.cancel_pull(uuid)
            except Exception:  # noqa: BLE001
                pass
        self._tcp.cancel_pull(uuid)

    def read_device_blocks(self, arr: Any, idx_np: np.ndarray) -> bytes:
        return self._tcp.read_device_blocks(arr, idx_np)

    def write_device_blocks(
        self,
        arr: Any,
        idx_np: np.ndarray,
        raw: bytes,
        block_shape: Optional[Tuple[int, ...]] = None,
        *,
        count: Optional[int] = None,
    ) -> Any:
        return self._tcp.write_device_blocks(arr, idx_np, raw, block_shape, count=count)

    def close(self) -> None:
        with self._lock:
            dma, self._dma = self._dma, None
            self._dma_init_attempted = False
        if dma is not None:
            dma.close()
        self._tcp.close()


def _parse_kv_dma_setting(val: Any) -> Any:
    if val is None:
        return None
    if type(val) is bool:
        return val
    text = str(val).strip().lower()
    if text in ("auto", "probe"):
        return "auto"
    if text in ("0", "false", "no", "off", "tcp"):
        return False
    if text in ("1", "true", "yes", "on", "dma"):
        return True
    return None


def create_kv_transport(
    config: Optional[Mapping[str, Any]] = None,
    *,
    enabled: Optional[bool] = None,
    mode: Optional[str] = None,
    prober: Optional[ITransportProber] = None,
    jax_mod: Any = None,
    dma_factory: Optional[Callable[[], Optional[IKvTransport]]] = None,
) -> IKvTransport:
    """Create the L3 KV transport, defaulting to scalable primary :class:`TcpKvWireTransport`.

    Modes:
    * Default (unconfigured / ``mode="tcp"`` / ``enabled=False``): :class:`TcpKvWireTransport`.
    * ``mode="auto"`` (or ``kv_transport_mode="auto"`` / ``kv_dma_enable="auto"`` / ``prober=...`` /
      explicit ``kv_dma_port`` without ``kv_dma_enable``): :class:`AutoSelectKvTransport` which
      probes same-fabric DMA reachability and uses DMA only when the probe succeeds.
    * Explicit ``enabled=True`` / ``mode="dma"`` / ``kv_dma_enable=True``: direct
      ``JaxTransferKvTransport.from_config`` with TCP fallback on backend unavailability.
    """
    cfg = config or {}
    raw_mode = mode if mode is not None else cfg.get("kv_transport_mode")
    norm_mode: Optional[str] = None
    if raw_mode is not None:
        norm_mode = str(raw_mode).strip().lower()
        if norm_mode not in ("tcp", "auto", "dma"):
            raise ValueError(f"kv_transport_mode must be 'tcp'|'auto'|'dma', got {raw_mode!r}")

    dma_setting = _parse_kv_dma_setting(cfg.get("kv_dma_enable"))
    if enabled is False or norm_mode == "tcp" or dma_setting is False:
        return TcpKvWireTransport()

    if enabled is True or norm_mode == "dma" or dma_setting is True:
        try:
            from .jax_transfer_transport import JaxTransferKvTransport

            return JaxTransferKvTransport.from_config(config, jax_mod=jax_mod)
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("JaxTransferKvTransport unavailable (%s); falling back to TcpKvWireTransport", exc)
            return TcpKvWireTransport()

    has_dma_port = "kv_dma_port" in cfg and cfg.get("kv_dma_port") is not None
    if norm_mode == "auto" or dma_setting == "auto" or prober is not None or has_dma_port:
        return AutoSelectKvTransport(
            config,
            prober=prober,
            dma_factory=dma_factory,
            jax_mod=jax_mod,
        )

    return TcpKvWireTransport()
