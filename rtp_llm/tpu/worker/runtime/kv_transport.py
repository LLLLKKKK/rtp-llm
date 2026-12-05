# -*- coding: utf-8 -*-
"""L3 KV transport interface, pd_wire TCP fallback transport, and factory selector."""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

from rtp_llm.tpu import protocol

__all__ = ["IKvTransport", "TcpKvWireTransport", "create_kv_transport"]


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


def create_kv_transport(
    config: Optional[Mapping[str, Any]] = None,
    *,
    enabled: Optional[bool] = None,
    jax_mod: Any = None,
) -> IKvTransport:
    """Select JaxTransferKvTransport when enabled and available, else fall back to TcpKvWireTransport."""
    if enabled is False:
        return TcpKvWireTransport()
    if enabled is None:
        raw = (config or {}).get("kv_dma_enable")
        if raw is not None and str(raw).strip().lower() in ("0", "false", "no", "off"):
            return TcpKvWireTransport()
    try:
        from .jax_transfer_transport import JaxTransferKvTransport

        return JaxTransferKvTransport.from_config(config, jax_mod=jax_mod)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).warning(
            "JaxTransferKvTransport unavailable (%s); falling back to TcpKvWireTransport", exc
        )
        return TcpKvWireTransport()
