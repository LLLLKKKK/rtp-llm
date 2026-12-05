# -*- coding: utf-8 -*-
"""L0 stdlib-only PD DMA protocol constants, contracts, and WorkerClient mixin."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

METHOD_DMA_ENDPOINT = "dma_endpoint"
METHOD_DMA_STAGE_PULL = "dma_stage_pull"
METHOD_DMA_EXEC_PULL = "dma_exec_pull"
METHOD_DMA_CANCEL_PULL = "dma_cancel_pull"

DMA_METHOD_ROWS: Tuple[Tuple[str, float, str, bool], ...] = (
    (METHOD_DMA_ENDPOINT, 10.0, "PD DMA endpoint & tag contracts", True),
    (METHOD_DMA_STAGE_PULL, 60.0, "Stage prefill KV blocks for zero-repack DMA pull", True),
    (METHOD_DMA_EXEC_PULL, 120.0, "Execute zero-repack DMA pull into decode slots", True),
    (METHOD_DMA_CANCEL_PULL, 10.0, "Cancel staged PD DMA pull entry", True),
)


@dataclass(frozen=True)
class DmaEndpointInfo:
    """L0 descriptor for a worker's PD DMA server endpoint and capabilities."""

    host: str = ""
    control_address: str = ""
    transport_addresses: Tuple[str, ...] = ()
    backend: str = "tcp"
    process_index: int = 0
    num_local_devices: int = 1
    dma_supported: bool = False
    supports_pinned_allocator: bool = False
    use_raw_buffers: bool = False
    max_num_parallel_copies: int = 8
    transfer_size: int = 268435456


@dataclass(frozen=True)
class DmaTagContract:
    """L0 per-tag device pool contract used to negotiate zero-repack PD DMA."""

    tag: str
    num_layers: int = 0
    num_blocks: int = 0
    page_size: int = 1
    block_shape: Tuple[int, ...] = ()
    shard_block_shape: Tuple[int, ...] = ()
    dtype: str = "float32"
    shard_slot_bytes: int = 0
    mesh_axes: Tuple[str, ...] = ()
    mesh_shape: Tuple[int, ...] = ()
    pspec: Tuple[Optional[str], ...] = ()
    axis0_shards: int = 1
    tp_size: int = 1
    tp_rank: int = 0
    axis0_most_major: bool = True
    dma_eligible: bool = True
    host_only: bool = False
    layout_tag: str = ""
    array_dtypes: Tuple[str, ...] = ()
    array_shard_slot_bytes: Tuple[int, ...] = ()
    array_shard_shapes: Tuple[Tuple[int, ...], ...] = ()
    array_pjrt_layouts: Tuple[str, ...] = ()

    def compatible_with(self, other: "DmaTagContract") -> Tuple[bool, str]:
        """Validate whether self (source) and other (dest) support zero-repack DMA."""
        checks = (
            (not (self.host_only or other.host_only), "host_only_tag"),
            (self.dma_eligible and other.dma_eligible, "dma_ineligible"),
            (self.num_layers == other.num_layers, f"num_layers_mismatch:{self.num_layers}!={other.num_layers}"),
            (self.tp_size == other.tp_size, f"tp_mismatch:{self.tp_size}!={other.tp_size}"),
            (self.axis0_shards == other.axis0_shards, f"axis0_shards_mismatch:{self.axis0_shards}!={other.axis0_shards}"),
            (self.mesh_shape == other.mesh_shape, f"mesh_shape_mismatch:{self.mesh_shape}!={other.mesh_shape}"),
            (self.pspec == other.pspec, f"pspec_mismatch:{self.pspec}!={other.pspec}"),
            (self.layout_tag == other.layout_tag, f"layout_mismatch:{self.layout_tag}!={other.layout_tag}"),
            (
                self.block_shape == other.block_shape and self.shard_block_shape == other.shard_block_shape,
                f"shape_mismatch:{self.shard_block_shape}!={other.shard_block_shape}",
            ),
            (
                self.dtype == other.dtype and self.shard_slot_bytes == other.shard_slot_bytes,
                f"dtype_or_bytes_mismatch:{self.dtype}/{self.shard_slot_bytes}!={other.dtype}/{other.shard_slot_bytes}",
            ),
            (
                self.array_dtypes == other.array_dtypes and self.array_shard_shapes == other.array_shard_shapes,
                "multi_array_mismatch",
            ),
            (self.array_shard_slot_bytes == other.array_shard_slot_bytes, "multi_array_bytes_mismatch"),
        )
        for ok, reason in checks:
            if not ok:
                return False, reason
        return True, ""


@dataclass(frozen=True)
class DmaTransferTicket:
    """L0 staged Prefill transfer ticket sent over control RPC instead of bulk KV bytes."""

    uuid: int
    request_id: int
    tag: str
    endpoint: DmaEndpointInfo
    contract: DmaTagContract
    layers: Tuple[int, ...]
    src_slots: Tuple[int, ...]
    run_uuids: Tuple[Tuple[int, int, int, int, int, int], ...] = ()
    staged_contiguous: bool = True
    deadline_ms: int = 30000
    created_monotonic_ms: int = 0
    fallback_reason: str = ""
    staged_dev_bytes: Tuple[int, ...] = ()
    staged_pjrt_layouts: Tuple[str, ...] = ()


@dataclass(frozen=True)
class DmaPullResult:
    """L0 completion report returned after executing or falling back a DMA pull."""

    uuid: int
    tag: str
    blocks_pulled: int
    bytes_pulled: int
    layers_pulled: int
    mode: str
    completed: bool
    elapsed_ms: float = 0.0
    fallback_reason: str = ""


class DmaWorkerClientMixin:
    """WorkerClient RPC methods for PD DMA endpoint discovery and pull transfers."""

    def dma_endpoint(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        return self._expect_dict(METHOD_DMA_ENDPOINT, timeout=timeout)

    def dma_stage_pull(
        self,
        request_id: int,
        tag: str,
        blocks: List[int],
        layers: Optional[List[int]] = None,
        *,
        deadline_ms: int = 30000,
        timeout: Optional[float] = None,
    ) -> DmaTransferTicket:
        return self.send_request(
            METHOD_DMA_STAGE_PULL,
            {"request_id": int(request_id), "tag": str(tag), "blocks": list(blocks), "layers": layers, "deadline_ms": int(deadline_ms)},
            timeout=timeout,
        )

    def dma_exec_pull(self, ticket: Any, dst_blocks: List[int], *, timeout: Optional[float] = None) -> DmaPullResult:
        return self.send_request(METHOD_DMA_EXEC_PULL, {"ticket": ticket, "dst_blocks": list(dst_blocks)}, timeout=timeout)

    def dma_cancel_pull(self, uuid: int, *, timeout: Optional[float] = None) -> Dict[str, Any]:
        return self.send_request(METHOD_DMA_CANCEL_PULL, {"uuid": int(uuid)}, timeout=timeout)


__all__ = [
    "DMA_METHOD_ROWS",
    "DmaEndpointInfo",
    "DmaPullResult",
    "DmaTagContract",
    "DmaTransferTicket",
    "DmaWorkerClientMixin",
    "METHOD_DMA_CANCEL_PULL",
    "METHOD_DMA_ENDPOINT",
    "METHOD_DMA_EXEC_PULL",
    "METHOD_DMA_STAGE_PULL",
]
