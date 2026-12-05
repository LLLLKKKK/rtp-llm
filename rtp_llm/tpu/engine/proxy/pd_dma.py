# -*- coding: utf-8 -*-
"""L2 PD DMA coordinator, fallback policy, and chunked-prefill export tracker (Py3.10, zero L3 imports)."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from ..config.engine_config import cfg_value

from ...protocol import (
    METHOD_DMA_CANCEL_PULL,
    METHOD_DMA_ENDPOINT,
    METHOD_DMA_EXEC_PULL,
    METHOD_DMA_STAGE_PULL,
    DmaEndpointInfo,
    DmaPullResult,
    DmaTagContract,
    DmaTransferTicket,
)

LOGGER = logging.getLogger(__name__)
CFG_KV_DMA_ENABLE = "kv_dma_enable"
_TRACKER_MAX_ENTRIES = 4096


class DmaDecision(NamedTuple):
    use_dma: bool
    reason: str
    tag: str


class DmaEndpointState(NamedTuple):
    endpoint: DmaEndpointInfo
    contracts: Dict[str, DmaTagContract]


class _TrackedExport(NamedTuple):
    complete_blocks: Tuple[int, ...]
    exported_tokens: int


def _lru_set(od: OrderedDict, key: Tuple[int, str], val: Any, max_entries: int) -> None:
    od[key] = val
    od.move_to_end(key)
    while len(od) > max_entries:
        od.popitem(last=False)


def _pull_miss(ticket: DmaTransferTicket, mode: str, reason: str, *, completed: bool = False) -> DmaPullResult:
    return DmaPullResult(
        uuid=ticket.uuid, tag=ticket.tag, blocks_pulled=0, bytes_pulled=0, layers_pulled=0,
        mode=mode, completed=completed, fallback_reason=reason,
    )


def _parse_int_request_id(request_id: Any) -> Optional[int]:
    if request_id is None or type(request_id) is bool:
        return None
    if type(request_id) is int:
        return request_id
    if type(request_id) is str:
        text = request_id.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            return None
    try:
        return int(request_id)
    except (TypeError, ValueError):
        return None


class PrefillDmaExportTracker:
    """Bounded LRU tracking complete exported blocks per (request_id, tag) for chunked prefill."""

    def __init__(self, max_entries: int = _TRACKER_MAX_ENTRIES) -> None:
        self._max = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._entries: OrderedDict[Tuple[int, str], _TrackedExport] = OrderedDict()

    @staticmethod
    def _norm_complete(blocks: Sequence[int], total_tokens: int, page_size: int) -> Tuple[List[int], int]:
        norm = [int(b) for b in blocks if int(b) >= 0]
        return norm, min(len(norm), max(0, int(total_tokens)) // max(1, int(page_size)))

    def plan_incremental(
        self, request_id: int, tag: str, blocks: Sequence[int], *, total_tokens: int, page_size: int,
    ) -> Tuple[List[int], int]:
        norm, n_complete = self._norm_complete(blocks, total_tokens, page_size)
        if not norm:
            return [], 0
        key = (int(request_id), str(tag))
        with self._lock:
            if (prev := self._entries.get(key)) is not None:
                self._entries.move_to_end(key)
                k = len(prev.complete_blocks)
                if k > 0 and n_complete >= k and tuple(norm[:k]) == prev.complete_blocks:
                    return norm[k:], k
        return norm, 0

    def commit(self, request_id: int, tag: str, blocks: Sequence[int], *, total_tokens: int, page_size: int) -> None:
        norm, n_complete = self._norm_complete(blocks, total_tokens, page_size)
        with self._lock:
            _lru_set(self._entries, (int(request_id), str(tag)), _TrackedExport(tuple(norm[:n_complete]), int(total_tokens)), self._max)

    def invalidate(self, request_id: int, tag: Optional[str] = None) -> None:
        rid = int(request_id)
        with self._lock:
            if tag is not None:
                self._entries.pop((rid, str(tag)), None)
                return
            for k in [k for k in self._entries if k[0] == rid]:
                self._entries.pop(k, None)


class DmaFallbackPolicy:
    """Explicit L2 policy deciding zero-repack DMA vs pd_wire TCP fallback per tag."""

    @staticmethod
    def is_enabled(cfg: Optional[Mapping[str, Any]] = None) -> bool:
        raw = cfg_value(dict(cfg) if cfg is not None else None, CFG_KV_DMA_ENABLE)
        if raw is None or not str(raw).strip():
            return True
        return str(raw).strip().lower() not in ("0", "false", "no", "off")

    @staticmethod
    def evaluate(
        tag: str, src_state: Optional[DmaEndpointState], dst_state: Optional[DmaEndpointState],
        *, host_cache_tier: bool = False, dma_enabled: bool = True,
    ) -> DmaDecision:
        if not dma_enabled:
            return DmaDecision(False, "dma_disabled", tag)
        if host_cache_tier:
            return DmaDecision(False, "cache_tier_host_io", tag)
        if src_state is None or not src_state.endpoint.dma_supported:
            return DmaDecision(False, "src_dma_unavailable", tag)
        if dst_state is None or not dst_state.endpoint.dma_supported:
            return DmaDecision(False, "dst_dma_unavailable", tag)
        src_c, dst_c = src_state.contracts.get(tag), dst_state.contracts.get(tag)
        if src_c is None or dst_c is None:
            return DmaDecision(False, "contract_missing", tag)
        ok, reason = src_c.compatible_with(dst_c)
        return DmaDecision(True, "zero_repack_dma", tag) if ok else DmaDecision(False, reason, tag)


class DmaTicketRegistry:
    """Thread-safe ticket exchange registry keyed by (request_id, tag)."""

    def __init__(self, max_entries: int = _TRACKER_MAX_ENTRIES) -> None:
        self._max = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._tickets: OrderedDict[Tuple[int, str], DmaTransferTicket] = OrderedDict()

    def put(self, ticket: DmaTransferTicket) -> None:
        with self._lock:
            _lru_set(self._tickets, (int(ticket.request_id), str(ticket.tag)), ticket, self._max)

    def pop(self, request_id: int, tag: str) -> Optional[DmaTransferTicket]:
        with self._lock:
            return self._tickets.pop((int(request_id), str(tag)), None)

    def pop_request(self, request_id: int) -> List[DmaTransferTicket]:
        rid = int(request_id)
        with self._lock:
            return [self._tickets.pop(k) for k in [k for k in self._tickets if k[0] == rid]]

    def __len__(self) -> int:
        with self._lock:
            return len(self._tickets)


class PdDmaCoordinator:
    """L2 coordinator negotiating endpoints/contracts, staging prefill pulls, and executing/cancelling on decode."""

    def __init__(
        self, *, enabled: Optional[bool] = None, cfg: Optional[Mapping[str, Any]] = None,
        policy: Optional[DmaFallbackPolicy] = None, tracker: Optional[PrefillDmaExportTracker] = None,
        registry: Optional[DmaTicketRegistry] = None,
    ) -> None:
        self.enabled = DmaFallbackPolicy.is_enabled(cfg) if enabled is None else bool(enabled)
        self._policy = policy or DmaFallbackPolicy()
        self.tracker = tracker or PrefillDmaExportTracker()
        self.registry = registry or DmaTicketRegistry()
        self._lock = threading.Lock()
        self._endpoints: Dict[int, DmaEndpointState] = {}

    def fetch_endpoint_state(self, client: Any, *, refresh: bool = False) -> Optional[DmaEndpointState]:
        if not self.enabled or client is None:
            return None
        cid = id(client)
        with self._lock:
            if not refresh and cid in self._endpoints:
                return self._endpoints[cid]
        try:
            raw = client.send_request(METHOD_DMA_ENDPOINT, {}, timeout=10.0)
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("DMA endpoint probe unavailable (%s); falling back to TCP", exc)
            return None
        if type(raw) is not dict:
            return None
        ep, contracts = raw.get("endpoint"), raw.get("contracts")
        if type(ep) is not DmaEndpointInfo or type(contracts) is not dict:
            return None
        state = DmaEndpointState(endpoint=ep, contracts=dict(contracts))
        with self._lock:
            self._endpoints[cid] = state
        return state

    def stage_prefill_tag(
        self, src_client: Any, request_id: int, tag: str, blocks: Sequence[int],
        *, layers: Optional[Sequence[int]] = None, total_tokens: int = 0, page_size: int = 128, deadline_ms: int = 30000,
    ) -> Optional[DmaTransferTicket]:
        if not self.enabled or src_client is None:
            return None
        delta_blocks, _ = self.tracker.plan_incremental(request_id, tag, blocks, total_tokens=total_tokens, page_size=page_size)
        if not delta_blocks:
            return None
        res = src_client.send_request(
            METHOD_DMA_STAGE_PULL,
            {"request_id": int(request_id), "tag": str(tag), "blocks": list(delta_blocks), "layers": None if layers is None else list(layers), "deadline_ms": int(deadline_ms)},
            timeout=max(5.0, float(deadline_ms) / 1000.0),
        )
        if type(res) is not DmaTransferTicket:
            return None
        self.registry.put(res)
        self.tracker.commit(request_id, tag, blocks, total_tokens=total_tokens, page_size=page_size)
        return res

    def pull_or_cancel_tag(
        self, src_client: Any, dst_client: Any, ticket: DmaTransferTicket, dst_blocks: Sequence[int],
        *, prefix_cache_hit: bool = False, host_cache_tier: bool = False,
    ) -> DmaPullResult:
        if prefix_cache_hit or not dst_blocks:
            self.cancel_ticket(src_client, ticket)
            return _pull_miss(ticket, "cancelled", "prefix_cache_hit", completed=True)
        src_st = self.fetch_endpoint_state(src_client) if src_client is not None else DmaEndpointState(ticket.endpoint, {ticket.tag: ticket.contract})
        dec = self._policy.evaluate(ticket.tag, src_st, self.fetch_endpoint_state(dst_client), host_cache_tier=host_cache_tier, dma_enabled=self.enabled)
        if not dec.use_dma:
            self.cancel_ticket(src_client, ticket)
            return _pull_miss(ticket, "tcp_fallback", dec.reason)
        res = dst_client.send_request(
            METHOD_DMA_EXEC_PULL,
            {"ticket": ticket, "dst_blocks": [int(b) for b in dst_blocks if int(b) >= 0]},
            timeout=max(5.0, float(ticket.deadline_ms) / 1000.0),
        )
        if type(res) is not DmaPullResult or not res.completed:
            self.cancel_ticket(src_client, ticket)
            return _pull_miss(ticket, "tcp_fallback", res.fallback_reason if type(res) is DmaPullResult else "dma_exec_failed")
        return res

    def cancel_ticket(self, src_client: Any, ticket: DmaTransferTicket) -> None:
        if src_client is None or int(ticket.uuid) <= 0:
            return
        try:
            src_client.send_request(METHOD_DMA_CANCEL_PULL, {"uuid": int(ticket.uuid)}, timeout=10.0)
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("DMA cancel_pull uuid=%d failed: %s", ticket.uuid, exc)


def try_dma_export_prefill(
    bridge: Any,
    plans_fn: Any,
    blocks: Any,
    timeout_ms: float,
    *,
    on_layer_staged: Any,
    tag_map: Optional[Mapping[str, str]],
    request_id: Any,
    total_tokens: int,
    host_cache_tier: bool,
    dma_ticket_sink: Any,
    normalize_blocks_fn: Any,
) -> Optional[List[Any]]:
    """Negotiate and stage prefill DMA pulls per eligible tag; return None (inactive), [] (all DMA), or TCP plans."""
    coord = bridge.dma_coordinator
    rid = _parse_int_request_id(request_id)
    if not coord.enabled or host_cache_tier or rid is None or dma_ticket_sink is None:
        return None
    if bridge.role != "PREFILL" or not bridge.enabled:
        raise RuntimeError("native TPU PD requires a configured PREFILL bridge")
    bmap = type(blocks) is dict
    with bridge._lock:
        bridge._check_healthy()
        ps = plans_fn()
        client = bridge._connection()
        ep_st = coord.fetch_endpoint_state(client)
        if ep_st is None or not ep_st.endpoint.dma_supported:
            return list(ps)
        tcp_plans: List[Any] = []
        for p in ps:
            wtag = tag_map.get(p.tag, p.tag) if tag_map else p.tag
            c = ep_st.contracts.get(wtag)
            raw_blks = (blocks[p.tag] if p.tag in blocks else ()) if bmap else blocks
            nb = normalize_blocks_fn(raw_blks, p.capacity)
            tk = (
                coord.stage_prefill_tag(
                    client, rid, wtag, nb,
                    total_tokens=int(total_tokens), page_size=c.page_size, deadline_ms=int(timeout_ms),
                )
                if (c is not None and c.dma_eligible and nb)
                else None
            )
            if tk is not None:
                if type(dma_ticket_sink) is dict:
                    dma_ticket_sink[wtag] = tk
                    if p.tag != wtag:
                        dma_ticket_sink[p.tag] = tk
                else:
                    dma_ticket_sink(tk)
                if on_layer_staged is not None:
                    for e in p.entries:
                        on_layer_staged(e.layer_id)
            else:
                tcp_plans.append(p)
        return tcp_plans


def try_dma_import_loaded(
    bridge: Any,
    plans_fn: Any,
    request_id: Any,
    blocks_by_tag: Mapping[str, Any],
    *,
    tag_map: Optional[Mapping[str, str]],
    dma_tickets: Optional[Mapping[str, Any]],
    src_client: Any,
    host_cache_tier: bool,
    prefix_cache_hit: bool,
    normalize_blocks_fn: Any,
) -> Optional[List[Any]]:
    """Pull staged DMA tickets into decode slots; return None (inactive), [] (all DMA), or remaining TCP plans."""
    coord = bridge.dma_coordinator
    if not coord.enabled or host_cache_tier:
        return None
    rid = _parse_int_request_id(request_id)
    if dma_tickets is not None:
        if not dma_tickets:
            return None
    elif rid is None or len(coord.registry) == 0:
        return None
    if bridge.role not in ("PREFILL", "DECODE", "PDFUSION") or not (bridge.enabled or bridge.role == "PDFUSION"):
        raise RuntimeError("native TPU PD requires a configured PREFILL/DECODE/PDFUSION bridge")
    with bridge._lock:
        bridge._check_healthy()
        ps = plans_fn()
        client = bridge._connection()
        tcp_plans: List[Any] = []
        for p in ps:
            wtag = tag_map.get(p.tag, p.tag) if tag_map else p.tag
            tk = (
                (dma_tickets.get(wtag) or dma_tickets.get(p.tag))
                if dma_tickets is not None
                else coord.registry.pop(rid, wtag)
            )
            if tk is not None:
                raw_blks = blocks_by_tag[p.tag] if p.tag in blocks_by_tag else ()
                nb = normalize_blocks_fn(raw_blks, p.capacity)
                if coord.pull_or_cancel_tag(
                    src_client, client, tk, nb,
                    prefix_cache_hit=prefix_cache_hit, host_cache_tier=host_cache_tier,
                ).completed:
                    continue
            tcp_plans.append(p)
        return tcp_plans


def make_multitag_layer_publish_cb(
    lg_map: Mapping[int, Sequence[Any]],
    active_tags: Optional[Sequence[str]],
    write_fn: Any,
    written_list: List[int],
) -> Any:
    """Build a thread-safe per-layer barrier callback waiting for all active tags before CacheStore write."""
    pub_lock = threading.Lock()
    pub_set: Set[int] = set()
    tag_set = set(active_tags) if active_tags is not None else None
    staged_cnt: Dict[int, int] = {}
    need_cnt = {
        lid: max(1, sum(1 for g in gs if (tag_set is None or g.tag in tag_set)))
        for lid, gs in lg_map.items()
    }

    def _pub(lid: int, *, force: bool = False) -> None:
        with pub_lock:
            if lid in pub_set:
                return
            if not force:
                staged_cnt[lid] = staged_cnt.get(lid, 0) + 1
                if staged_cnt[lid] < need_cnt.get(lid, 1):
                    return
            pub_set.add(lid)
        for lkv in lg_map[lid]:
            write_fn(lkv)
        with pub_lock:
            written_list.append(len(lg_map[lid]))

    return _pub


def extract_hook_dma_kwargs(primary: Any, host_seq_fn: Any, dma_ticket_sink: Any = None) -> Dict[str, Any]:
    """Extract DMA export kwargs (request_id, total_tokens, dma_ticket_sink) from primary attention inputs."""
    cs = primary.cache_store_inputs
    raw_rid = cs.request_id if (cs is not None and "request_id" in dir(cs)) else None
    req_id: Optional[int] = None
    if type(raw_rid) is int:
        req_id = raw_rid
    elif type(raw_rid) is str:
        req_id = _parse_int_request_id(raw_rid)
    elif raw_rid is not None and type(raw_rid) is not bool:
        seq_rid = host_seq_fn(raw_rid)
        if seq_rid:
            req_id = _parse_int_request_id(seq_rid[0])
    inps_s = host_seq_fn(primary.input_lengths if "input_lengths" in dir(primary) else None) or []
    prefs_s = host_seq_fn(primary.prefix_lengths if "prefix_lengths" in dir(primary) else None) or []
    total_toks = sum(
        int(inps_s[i] or 0) + (int(prefs_s[i] or 0) if i < len(prefs_s) else 0)
        for i in range(len(inps_s))
    )
    out: Dict[str, Any] = {}
    if total_toks > 0:
        out["total_tokens"] = total_toks
    if req_id is not None:
        out["request_id"] = req_id
    if dma_ticket_sink is not None:
        out["dma_ticket_sink"] = dma_ticket_sink
    return out


__all__ = [
    "CFG_KV_DMA_ENABLE",
    "DmaDecision",
    "DmaEndpointState",
    "DmaFallbackPolicy",
    "DmaTicketRegistry",
    "PdDmaCoordinator",
    "PrefillDmaExportTracker",
    "extract_hook_dma_kwargs",
    "make_multitag_layer_publish_cb",
    "try_dma_export_prefill",
    "try_dma_import_loaded",
]
