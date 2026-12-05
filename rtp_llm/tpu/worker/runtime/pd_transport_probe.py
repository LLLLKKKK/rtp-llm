# -*- coding: utf-8 -*-
"""Peer topology & reachability probing for PD KV transport selection (L3).

Defines :class:`ITransportProber` and :class:`PdTransportProber` so
:class:`~rtp_llm.tpu.worker.runtime.kv_transport.AutoSelectKvTransport` picks same-fabric
DMA (``JaxTransferKvTransport``) only when local and peer nodes share a reachable DMA
fabric/slice, routing cross-host DCN and degraded peers cleanly to primary TCP.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import importlib.util
import socket
import sys
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Tuple

from rtp_llm.tpu import protocol

__all__ = [
    "FabricIdentity",
    "ITransportProber",
    "PATH_DMA",
    "PATH_TCP",
    "PdTransportProber",
    "PeerProbeTarget",
    "TransportProbeResult",
    "discover_local_fabric_info",
    "parse_host_port",
    "peer_target_from_endpoint",
    "peer_target_from_ticket",
]

PATH_TCP = "tcp"
PATH_DMA = "dma"
_DEFAULT_CACHE_TTL_S = 30.0
_DEFAULT_PROBE_TIMEOUT_S = 1.0
_LOOPBACK_ALIASES = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", ""})


def parse_host_port(address: str) -> Tuple[str, Optional[int]]:
    """Split ``host:port`` or ``[ipv6]:port`` into ``(host, port)``."""
    raw = str(address or "").strip()
    if not raw:
        return "", None
    if raw.startswith("[") and "]" in raw:
        end = raw.index("]")
        host = raw[1:end]
        rest = raw[end + 1 :]
        if rest.startswith(":") and rest[1:].isdigit():
            return host, int(rest[1:])
        return host, None
    if ":" in raw and raw.count(":") == 1:
        host, port_s = raw.split(":", 1)
        if port_s.isdigit():
            return host.strip(), int(port_s)
    return raw, None


def _parse_bool_flag(val: Any) -> Optional[bool]:
    if val is None:
        return None
    if type(val) is bool:
        return val
    text = str(val).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    return None


def _check_transfer_available(jax_mod: Any = None) -> bool:
    if jax_mod is not None:
        if "experimental" in dir(jax_mod):
            return "transfer" in dir(jax_mod.experimental)
        return False
    try:
        return importlib.util.find_spec("jax.experimental.transfer") is not None
    except (ImportError, ValueError):
        return False


def _local_slice_from_jax(jax_mod: Any = None) -> Optional[str]:
    mod = jax_mod if jax_mod is not None else sys.modules.get("jax")
    if mod is None or "local_devices" not in dir(mod):
        return None
    try:
        slices = {
            str(dev.slice_index)
            for dev in mod.local_devices()
            if "slice_index" in dir(dev) and dev.slice_index is not None
        }
        if len(slices) == 1:
            return next(iter(slices))
    except Exception:
        return None
    return None


@dataclass(frozen=True)
class FabricIdentity:
    """Local worker fabric, host-alias, and DMA capability descriptor."""

    host: str
    host_aliases: Tuple[str, ...]
    slice_id: Optional[str] = None
    dma_capable: bool = False
    backend: str = PATH_TCP
    transport_addresses: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PeerProbeTarget:
    """Normalized descriptor of a remote (or local) PD endpoint to probe."""

    peer_id: str
    host: str
    control_address: str = ""
    transport_addresses: Tuple[str, ...] = ()
    dma_supported: bool = False
    slice_id: Optional[str] = None
    backend: str = ""


@dataclass(frozen=True)
class TransportProbeResult:
    """Probe outcome and selected KV path for one PD peer."""

    peer_id: str
    selected_path: str
    dma_eligible: bool
    reachable: bool
    same_fabric: bool
    reason: str
    probed_monotonic_s: float
    cached: bool = False
    rtt_ms: Optional[float] = None


def discover_local_fabric_info(
    config: Optional[Mapping[str, Any]] = None,
    *,
    jax_mod: Any = None,
) -> FabricIdentity:
    """Collect local host aliases, fabric slice id, and JAX DMA readiness."""
    cfg = config or {}
    cfg_host = None
    for key in ("kv_dma_host", "dma_host", "host", "pod_ip"):
        raw = cfg.get(key)
        if type(raw) is str and raw.strip():
            cfg_host = raw.strip()
            break

    aliases = set(_LOOPBACK_ALIASES)
    if cfg_host:
        aliases.add(cfg_host.lower())
    try:
        hn = socket.gethostname()
        if hn:
            aliases.add(hn.lower())
        fqdn = socket.getfqdn()
        if fqdn:
            aliases.add(fqdn.lower())
    except OSError:
        hn = ""
    resolved_host = cfg_host or hn or "127.0.0.1"
    if resolved_host not in ("127.0.0.1", "localhost"):
        try:
            aliases.add(socket.gethostbyname(resolved_host).lower())
        except OSError:
            pass

    slice_id: Optional[str] = None
    for skey in ("kv_dma_fabric_id", "fabric_id", "tpu_slice_id", "slice_index"):
        sval = cfg.get(skey)
        if sval is not None and str(sval).strip():
            slice_id = str(sval).strip()
            break
    if slice_id is None:
        slice_id = _local_slice_from_jax(jax_mod=jax_mod)

    explicit_cap = _parse_bool_flag(cfg.get("kv_dma_capable"))
    dma_capable = explicit_cap if explicit_cap is not None else _check_transfer_available(jax_mod=jax_mod)
    return FabricIdentity(
        host=resolved_host,
        host_aliases=tuple(sorted(a for a in aliases if a)),
        slice_id=slice_id,
        dma_capable=bool(dma_capable),
        backend="jax_transfer" if dma_capable else PATH_TCP,
    )


def peer_target_from_endpoint(
    endpoint: protocol.DmaEndpointInfo,
    *,
    slice_id: Optional[str] = None,
) -> PeerProbeTarget:
    """Convert a :class:`protocol.DmaEndpointInfo` into a :class:`PeerProbeTarget`."""
    ctrl = str(endpoint.control_address or "").strip()
    ctrl_host, _ = parse_host_port(ctrl)
    ep_host = str(endpoint.host or "").strip() or ctrl_host
    inferred_slice = slice_id
    if inferred_slice is None and ":" in str(endpoint.backend or "") and "slice=" in str(endpoint.backend):
        for part in str(endpoint.backend).split(","):
            if part.strip().startswith("slice="):
                inferred_slice = part.split("=", 1)[1].strip() or None
    peer_id = ctrl or (f"{ep_host}:{inferred_slice}" if inferred_slice else ep_host) or "unknown"
    return PeerProbeTarget(
        peer_id=peer_id,
        host=ep_host,
        control_address=ctrl,
        transport_addresses=tuple(str(a) for a in (endpoint.transport_addresses or ())),
        dma_supported=bool(endpoint.dma_supported),
        slice_id=inferred_slice,
        backend=str(endpoint.backend or ""),
    )


def peer_target_from_ticket(
    ticket: protocol.DmaTransferTicket,
    *,
    slice_id: Optional[str] = None,
) -> PeerProbeTarget:
    """Convert a :class:`protocol.DmaTransferTicket` into a :class:`PeerProbeTarget`."""
    return peer_target_from_endpoint(ticket.endpoint, slice_id=slice_id)


class ITransportProber(Protocol):
    """Protocol for probing PD peer reachability/topology before choosing DMA vs TCP."""

    def probe(self, target: PeerProbeTarget, *, refresh: bool = False) -> TransportProbeResult: ...

    def probe_endpoint(
        self,
        endpoint: protocol.DmaEndpointInfo,
        *,
        slice_id: Optional[str] = None,
        refresh: bool = False,
    ) -> TransportProbeResult: ...

    def cached_verdict(self, peer_id: str) -> Optional[TransportProbeResult]: ...

    def invalidate(self, peer_id: Optional[str] = None) -> None: ...

    def record_failure(self, peer_id: str, reason: str) -> None: ...


class PdTransportProber:
    """Topology- and reachability-aware prober with TTL verdict cache & failover invalidation."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        *,
        local_fabric: Optional[FabricIdentity] = None,
        cache_ttl_s: Optional[float] = None,
        probe_timeout_s: Optional[float] = None,
        require_socket_reachability: Optional[bool] = None,
        reachability_fn: Optional[Callable[[str, float], bool]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
        jax_mod: Any = None,
    ) -> None:
        cfg = config or {}
        self._local = (
            local_fabric
            if local_fabric is not None
            else discover_local_fabric_info(cfg, jax_mod=jax_mod)
        )
        raw_ttl = cache_ttl_s if cache_ttl_s is not None else cfg.get("kv_probe_cache_ttl_s", _DEFAULT_CACHE_TTL_S)
        raw_tmo = probe_timeout_s if probe_timeout_s is not None else cfg.get("kv_probe_timeout_s", _DEFAULT_PROBE_TIMEOUT_S)
        self._cache_ttl_s = max(0.0, float(raw_ttl))
        self._probe_timeout_s = max(0.05, float(raw_tmo))
        sock_cfg = _parse_bool_flag(cfg.get("kv_probe_socket"))
        self._require_socket = bool(require_socket_reachability) if require_socket_reachability is not None else bool(sock_cfg)
        self._reachability_fn = reachability_fn
        self._clock_fn = clock_fn if clock_fn is not None else time.monotonic
        self._lock = threading.RLock()
        self._cache: Dict[str, TransportProbeResult] = {}

    @property
    def local_fabric(self) -> FabricIdentity:
        return self._local

    def _is_same_fabric(self, target: PeerProbeTarget) -> Tuple[bool, str]:
        if self._local.slice_id is not None and target.slice_id is not None:
            same = self._local.slice_id == target.slice_id
            return same, "same_slice" if same else f"cross_slice:{self._local.slice_id}!={target.slice_id}"
        if target.slice_id is not None and self._local.slice_id is None:
            return False, f"cross_slice:local_unknown!={target.slice_id}"

        ctrl_host, _ = parse_host_port(target.control_address)
        cand_hosts = [h.lower() for h in (target.host, ctrl_host) if h]
        local_aliases = set(self._local.host_aliases)
        if cand_hosts and any(h in local_aliases for h in cand_hosts):
            return True, "same_host_fabric"
        if not cand_hosts:
            return False, "missing_peer_host"
        return False, f"cross_host_dcn:{cand_hosts[0]}"

    def _default_socket_probe(self, address: str, timeout_s: float) -> Tuple[bool, Optional[float], str]:
        host, port = parse_host_port(address)
        if not host or port is None or port <= 0:
            return False, None, "invalid_probe_address"
        t0 = self._clock_fn()
        with socket.create_connection((host, port), timeout=timeout_s):
            rtt_ms = max(0.0, (self._clock_fn() - t0) * 1000.0)
            return True, rtt_ms, "socket_ok"

    def _check_reachable(self, target: PeerProbeTarget) -> Tuple[bool, Optional[float], str]:
        addr = target.control_address or (target.transport_addresses[0] if target.transport_addresses else target.host)
        if not addr:
            return False, None, "missing_peer_address"
        if self._reachability_fn is not None:
            t0 = self._clock_fn()
            try:
                ok = bool(self._reachability_fn(addr, self._probe_timeout_s))
            except Exception as exc:  # noqa: BLE001
                return False, None, f"reachability_probe_error:{exc}"
            rtt = max(0.0, (self._clock_fn() - t0) * 1000.0)
            return (True, rtt, "reachability_ok") if ok else (False, rtt, "peer_unreachable")
        if self._require_socket:
            try:
                return self._default_socket_probe(target.control_address, self._probe_timeout_s)
            except OSError as exc:
                return False, None, f"socket_unreachable:{exc}"
        return True, None, "endpoint_advertised"

    def _run_probe(self, target: PeerProbeTarget) -> TransportProbeResult:
        now = self._clock_fn()
        if not self._local.dma_capable:
            return TransportProbeResult(
                peer_id=target.peer_id,
                selected_path=PATH_TCP,
                dma_eligible=False,
                reachable=True,
                same_fabric=False,
                reason="local_dma_unavailable",
                probed_monotonic_s=now,
            )
        if not target.dma_supported:
            return TransportProbeResult(
                peer_id=target.peer_id,
                selected_path=PATH_TCP,
                dma_eligible=False,
                reachable=True,
                same_fabric=False,
                reason="peer_dma_unsupported",
                probed_monotonic_s=now,
            )
        same_fabric, fabric_reason = self._is_same_fabric(target)
        if not same_fabric:
            return TransportProbeResult(
                peer_id=target.peer_id,
                selected_path=PATH_TCP,
                dma_eligible=False,
                reachable=True,
                same_fabric=False,
                reason=fabric_reason,
                probed_monotonic_s=now,
            )
        reachable, rtt_ms, reach_reason = self._check_reachable(target)
        if not reachable:
            return TransportProbeResult(
                peer_id=target.peer_id,
                selected_path=PATH_TCP,
                dma_eligible=False,
                reachable=False,
                same_fabric=True,
                reason=reach_reason,
                probed_monotonic_s=now,
                rtt_ms=rtt_ms,
            )
        return TransportProbeResult(
            peer_id=target.peer_id,
            selected_path=PATH_DMA,
            dma_eligible=True,
            reachable=True,
            same_fabric=True,
            reason=f"{fabric_reason}:{reach_reason}",
            probed_monotonic_s=now,
            rtt_ms=rtt_ms,
        )

    def probe(self, target: PeerProbeTarget, *, refresh: bool = False) -> TransportProbeResult:
        """Probe ``target`` and return cached or fresh path verdict (never raises)."""
        now = self._clock_fn()
        with self._lock:
            if not refresh and self._cache_ttl_s > 0.0 and target.peer_id in self._cache:
                prev = self._cache[target.peer_id]
                if (now - prev.probed_monotonic_s) < self._cache_ttl_s:
                    return replace(prev, cached=True)
        try:
            res = self._run_probe(target)
        except Exception as exc:  # noqa: BLE001
            res = TransportProbeResult(
                peer_id=target.peer_id,
                selected_path=PATH_TCP,
                dma_eligible=False,
                reachable=False,
                same_fabric=False,
                reason=f"probe_error:{exc}",
                probed_monotonic_s=self._clock_fn(),
            )
        with self._lock:
            self._cache[target.peer_id] = res
        return res

    def probe_endpoint(
        self,
        endpoint: protocol.DmaEndpointInfo,
        *,
        slice_id: Optional[str] = None,
        refresh: bool = False,
    ) -> TransportProbeResult:
        """Convenience wrapper around :meth:`probe` from :class:`DmaEndpointInfo`."""
        return self.probe(peer_target_from_endpoint(endpoint, slice_id=slice_id), refresh=refresh)

    def cached_verdict(self, peer_id: str) -> Optional[TransportProbeResult]:
        with self._lock:
            return self._cache.get(peer_id)

    def invalidate(self, peer_id: Optional[str] = None) -> None:
        """Invalidate one peer cache entry or the entire probe cache."""
        with self._lock:
            if peer_id is None:
                self._cache.clear()
            else:
                self._cache.pop(peer_id, None)

    def record_failure(self, peer_id: str, reason: str) -> None:
        """Immediately demote ``peer_id`` to TCP failover until explicit refresh or TTL expiry."""
        with self._lock:
            prev = self._cache.get(peer_id)
            self._cache[peer_id] = TransportProbeResult(
                peer_id=peer_id,
                selected_path=PATH_TCP,
                dma_eligible=False,
                reachable=False,
                same_fabric=prev.same_fabric if prev is not None else False,
                reason=f"transfer_failover:{reason}",
                probed_monotonic_s=self._clock_fn(),
            )

    def snapshot(self) -> Dict[str, TransportProbeResult]:
        with self._lock:
            return dict(self._cache)
