# -*- coding: utf-8 -*-
"""Zero-repack PD KV DMA transport using jax.experimental.transfer (L3)."""

from __future__ import annotations

import datetime
import itertools
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu import protocol
from . import kv_transport, pd_dma_ops, pd_wire

_FORBIDDEN_FIXED_PORTS = frozenset({8476})
_DEFAULT_TTL_MS = 30000
_DEFAULT_MAX_COPIES = 8
_DEFAULT_DUAL_NIC_MAX_COPIES = 16
_MAX_COPIES_CAP = 31
_DEFAULT_TRANSFER_BYTES = 256 * 1024 * 1024
_DTYPE_ALIASES = {"bf16": "bfloat16", "f32": "float32", "f16": "float16", "fp8_e4m3fn": "float8_e4m3fn", "u8": "uint8"}


@dataclass(frozen=True)
class DmaPoolEntry:
    """Registered device pool arrays + update callback for a single (tag, layer)."""

    arrays: Tuple[Any, ...]
    setter: Optional[Callable[[Sequence[Any]], None]] = None


@dataclass(frozen=True)
class DmaBindConfig:
    host: str
    port: int
    transport_addresses: Tuple[str, ...]
    max_num_parallel_copies: int
    transfer_size: int
    supports_pinned_allocator: bool
    use_raw_buffers: bool
    default_ttl_ms: int


@dataclass
class _PendingPull:
    uuid: int
    sub_uuids: Tuple[int, ...]
    pinned_arrays: Tuple[Any, ...]
    deadline_monotonic: float


def _parse_bool_flag(raw: Any, default: bool) -> bool:
    if raw is None or not str(raw).strip():
        return default
    val = str(raw).strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"invalid boolean DMA flag: {raw!r}")


def validate_dma_port(port: int, *, start_port: int = 0) -> int:
    p = int(port)
    if p < 0 or p > 65535:
        raise ValueError(f"DMA port {p} out of [0, 65535]")
    if p == 0:
        return 0
    sp = int(start_port)
    forbidden = set(_FORBIDDEN_FIXED_PORTS) | ({sp, sp + 2, sp + 4} if sp > 0 else set())
    if p in forbidden:
        raise ValueError(f"DMA port {p} collides with reserved libtpu/CacheStore port {sorted(forbidden)}")
    return p


def _ephemeral_addr(raw_ip: str) -> str:
    s = raw_ip.strip()
    if not s:
        return "127.0.0.1:0"
    if s.count(":") == 1:
        s = s.split(":", 1)[0].strip() or "127.0.0.1"
    return f"{s}:0"


def build_transport_addresses(host: str, nics_raw: Optional[Any], max_copies: int = 1) -> Tuple[str, ...]:
    del max_copies
    if type(nics_raw) in (list, tuple):
        ips = [str(s).strip() for s in nics_raw if str(s).strip()]
    else:
        ips = [s.strip() for s in str(nics_raw or "").split(",") if s.strip()]
    if not ips:
        ips = [host or "127.0.0.1"]
    return tuple(_ephemeral_addr(ip) for ip in ips)


def _cfg_val(cfg: Mapping[str, Any], k: str, default: Any = None) -> Any:
    v = cfg.get(k)
    return v if (v is not None and (type(v) is not str or v.strip())) else default


def _pick_host(*candidates: Any) -> str:
    for raw in candidates:
        if raw is not None and (val := str(raw).strip()):
            return val
    return "127.0.0.1"


def resolve_dma_bind_config(
    config: Optional[Mapping[str, Any]] = None,
    *,
    host: Optional[str] = None,
    start_port: Optional[int] = None,
    port: Optional[int] = None,
    port_offset: Optional[int] = None,
    nics: Optional[Any] = None,
    max_copies: Optional[int] = None,
    transfer_size: Optional[int] = None,
    supports_pinned_allocator: Optional[bool] = None,
    use_raw_buffers: Optional[bool] = None,
    default_ttl_ms: Optional[int] = None,
) -> DmaBindConfig:
    cfg = config or {}
    eff_host = _pick_host(host, cfg.get("kv_dma_host"), cfg.get("dma_host"), cfg.get("host"), cfg.get("pod_ip"))
    sp = int(start_port if start_port is not None else _cfg_val(cfg, "start_port", 0))
    raw_port = port if port is not None else _cfg_val(cfg, "kv_dma_port")
    if raw_port is not None and str(raw_port).strip():
        resolved_port = validate_dma_port(int(str(raw_port).strip()), start_port=sp)
    elif sp > 0:
        offset = port_offset if port_offset is not None else _cfg_val(cfg, "kv_dma_port_offset", 6)
        resolved_port = validate_dma_port(sp + int(offset), start_port=sp)
    else:
        resolved_port = 0
    raw_nics = nics if nics is not None else _cfg_val(cfg, "kv_dma_nics", "")
    t_addrs = build_transport_addresses(eff_host, raw_nics)
    def_copies = _DEFAULT_DUAL_NIC_MAX_COPIES if len(t_addrs) >= 2 else _DEFAULT_MAX_COPIES
    raw_copies = max_copies if max_copies is not None else _cfg_val(cfg, "kv_dma_max_copies", def_copies)
    eff_copies = min(_MAX_COPIES_CAP, max(1, int(raw_copies)))
    raw_xfer = transfer_size if transfer_size is not None else _cfg_val(cfg, "kv_dma_transfer_size", _DEFAULT_TRANSFER_BYTES)
    raw_pinned = supports_pinned_allocator if supports_pinned_allocator is not None else _cfg_val(cfg, "kv_dma_pinned_alloc")
    raw_raw = use_raw_buffers if use_raw_buffers is not None else _cfg_val(cfg, "kv_dma_raw_buffers")
    raw_ttl = default_ttl_ms if default_ttl_ms is not None else _cfg_val(cfg, "kv_dma_ttl_ms", _DEFAULT_TTL_MS)
    return DmaBindConfig(
        host=eff_host,
        port=resolved_port,
        transport_addresses=t_addrs,
        max_num_parallel_copies=eff_copies,
        transfer_size=max(4096, int(raw_xfer)),
        supports_pinned_allocator=_parse_bool_flag(raw_pinned, False),
        use_raw_buffers=_parse_bool_flag(raw_raw, False),
        default_ttl_ms=max(100, int(raw_ttl)),
    )


def _jax_dtype_for_name(jnp: Any, name: str) -> Any:
    canon = name.strip().lower()
    try:
        return jnp.dtype(_DTYPE_ALIASES.get(canon, canon))
    except Exception as exc:
        raise ValueError(f"unsupported JAX DMA dtype {name!r}") from exc


def _pull_result(
    ticket: protocol.DmaTransferTicket, tag: str, mode: str, *, completed: bool, t0: float = 0.0,
    blocks: int = 0, total_bytes: int = 0, layers: int = 0, reason: str = "",
) -> protocol.DmaPullResult:
    elapsed = (time.monotonic() - t0) * 1000.0 if t0 > 0.0 else 0.0
    return protocol.DmaPullResult(
        uuid=ticket.uuid, tag=tag, blocks_pulled=blocks, bytes_pulled=total_bytes, layers_pulled=layers,
        mode=mode, completed=completed, elapsed_ms=elapsed, fallback_reason=reason,
    )


class JaxTransferKvTransport(kv_transport.IKvTransport):
    """Zero-repack PD KV transport backed by jax.experimental.transfer.start_transfer_server."""

    def __init__(
        self, bind_cfg: DmaBindConfig, *, jax_mod: Any = None, transfer_mod: Any = None,
        auto_start: bool = True, start_reaper: bool = True,
    ) -> None:
        self._cfg = bind_cfg
        if jax_mod is None:
            import jax as jax_mod
        self._jax = jax_mod
        if transfer_mod is None:
            from jax.experimental import transfer as transfer_mod
        self._transfer = transfer_mod
        self._lock, self._conn_lock, self._pending_lock = threading.RLock(), threading.Lock(), threading.Lock()
        self._uuid_gen = itertools.count(1)
        self._server: Any = None
        self._conns: Dict[str, Any] = {}
        self._pending: Dict[int, _PendingPull] = {}
        self._pools_by_tag: Dict[str, Dict[int, DmaPoolEntry]] = {}
        self._stop_ev, self._closed = threading.Event(), False
        if auto_start:
            self.start()
        if start_reaper:
            threading.Thread(target=self._reaper_loop, name="tpu-dma-ttl-reaper", daemon=True).start()

    @classmethod
    def from_config(
        cls,
        config: Optional[Mapping[str, Any]] = None,
        *,
        jax_mod: Any = None,
        auto_start: bool = True,
        host: Optional[str] = None,
        start_port: Optional[int] = None,
    ) -> "JaxTransferKvTransport":
        return cls(resolve_dma_bind_config(config, host=host, start_port=start_port), jax_mod=jax_mod, auto_start=auto_start)

    def _reaper_loop(self) -> None:
        while not self._stop_ev.wait(1.0):
            try:
                self.reap_expired()
            except Exception:  # noqa: BLE001
                pass

    def _ensure_server(self) -> Any:
        with self._lock:
            if self._server is None:
                self.start()
            return self._server

    def start(self) -> str:
        with self._lock:
            if self._closed:
                raise RuntimeError("JaxTransferKvTransport is closed")
            if self._server is not None:
                return str(self._server.address())
            devs = list(self._jax.local_devices())
            if not devs:
                raise RuntimeError("no local JAX devices for start_transfer_server")
            t_addrs = list(self._cfg.transport_addresses) or [f"{self._cfg.host or '127.0.0.1'}:0"]
            self._server = self._transfer.start_transfer_server(
                devs[0].client, f"{self._cfg.host}:{self._cfg.port}", t_addrs,
                max_num_parallel_copies=self._cfg.max_num_parallel_copies, transfer_size=self._cfg.transfer_size,
                supports_pinned_allocator=self._cfg.supports_pinned_allocator, use_raw_buffers=self._cfg.use_raw_buffers,
            )
            return str(self._server.address())

    def capabilities(self) -> protocol.DmaEndpointInfo:
        addr = str(self._ensure_server().address())
        return protocol.DmaEndpointInfo(
            host=self._cfg.host, control_address=addr, transport_addresses=self._cfg.transport_addresses,
            backend=str(self._jax.default_backend()) if "default_backend" in dir(self._jax) else "unknown",
            process_index=int(self._jax.process_index()) if "process_index" in dir(self._jax) else 0,
            num_local_devices=len(list(self._jax.local_devices())), dma_supported=True,
            supports_pinned_allocator=self._cfg.supports_pinned_allocator, use_raw_buffers=self._cfg.use_raw_buffers,
            max_num_parallel_copies=self._cfg.max_num_parallel_copies, transfer_size=self._cfg.transfer_size,
        )

    def _get_conn(self, control_address: str) -> Any:
        srv = self._ensure_server()
        with self._conn_lock:
            if (conn := self._conns.get(control_address)) is None:
                conn = srv.connect(control_address)
                self._conns[control_address] = conn
            return conn

    def _cancel_sub_uuids(self, sub_uuids: Sequence[int]) -> None:
        srv = self._server
        if srv is None or not sub_uuids:
            return
        now = datetime.datetime.now()
        for suid in sub_uuids:
            try:
                srv.await_pull(int(suid), [], timeout=now)
            except Exception:  # noqa: BLE001
                pass

    def cancel_pull(self, uuid: int) -> None:
        with self._pending_lock:
            entry = self._pending.pop(int(uuid), None)
        if entry is not None:
            self._cancel_sub_uuids(entry.sub_uuids)

    def reap_expired(self, *, now_monotonic: Optional[float] = None) -> int:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._pending_lock:
            dead_ids = [uid for uid, ent in self._pending.items() if now >= ent.deadline_monotonic]
            expired = [self._pending.pop(uid) for uid in dead_ids]
        for ent in expired:
            self._cancel_sub_uuids(ent.sub_uuids)
        return len(expired)

    def pending_count(self) -> int:
        with self._pending_lock:
            return len(self._pending)

    def register_tag_pools(self, tag: str, pools_by_layer: Mapping[int, DmaPoolEntry]) -> None:
        self._pools_by_tag[str(tag)] = {int(k): v for k, v in pools_by_layer.items()}

    def stage_await_pull(
        self, ticket: protocol.DmaTransferTicket, slot_indices: Sequence[int], tag_contract: protocol.DmaTagContract,
        *, arrays_by_layer: Optional[Mapping[int, Sequence[Any]]] = None,
    ) -> protocol.DmaTransferTicket:
        self.reap_expired()
        srv = self._ensure_server()
        if arrays_by_layer is None:
            reg = self._pools_by_tag.get(tag_contract.tag)
            arrays_by_layer = {l: e.arrays for l, e in reg.items()} if reg else None
        if not arrays_by_layer:
            raise ValueError("stage_await_pull requires non-empty arrays_by_layer")
        slots = [int(s) for s in slot_indices]
        layers = tuple(int(l) for l in (ticket.layers or sorted(arrays_by_layer)))
        ddl_ms = int(ticket.deadline_ms) if int(ticket.deadline_ms) > 0 else self._cfg.default_ttl_ms
        if not slots:
            return protocol.DmaTransferTicket(
                uuid=0, request_id=ticket.request_id, tag=tag_contract.tag, endpoint=self.capabilities(),
                contract=tag_contract, layers=layers, src_slots=(), run_uuids=(), staged_contiguous=True,
                deadline_ms=ddl_ms, created_monotonic_ms=int(time.monotonic() * 1000),
            )
        a0_shards = max(1, int(tag_contract.axis0_shards))
        ppr = max(1, int(tag_contract.num_blocks) // a0_shards)
        chunks = pd_dma_ops.plan_staged_chunks(slots, ppr, a0_shards)
        parent_uuid = int(ticket.uuid) if int(ticket.uuid) > 0 else next(self._uuid_gen)
        run_entries, sub_uuids, pinned, s_dev_bytes, s_layouts = [], [], [], [], []
        for cidx, (is_bkt, r_src, vlen, locs, slen) in enumerate(chunks):
            for lyr in layers:
                for arr_idx, arr in enumerate(arrays_by_layer[lyr]):
                    suid = next(self._uuid_gen)
                    targets = pd_dma_ops.shards_for_axis0_rank(arr, r_src, a0_shards) if a0_shards > 1 else [arr]
                    views = [
                        pd_dma_ops.slice_contiguous_bucket(self._jax, t, locs[0], slen)
                        if is_bkt == 0 else pd_dma_ops.gather_bucketed_slots(self._jax, t, locs)[0]
                        for t in targets
                    ]
                    srv.await_pull(suid, views)
                    sub_uuids.append(suid)
                    pinned.extend(views)
                    run_entries.append((suid, int(lyr), int(arr_idx), cidx, vlen, slen))
                    v0 = pd_dma_ops._first_shard_data(views[0])
                    s_dev_bytes.append(pd_dma_ops.shard_device_bytes_of(v0))
                    s_layouts.append(pd_dma_ops.pjrt_layout_str(views[0]))
        with self._pending_lock:
            self._pending[parent_uuid] = _PendingPull(
                uuid=parent_uuid, sub_uuids=tuple(sub_uuids), pinned_arrays=tuple(pinned),
                deadline_monotonic=time.monotonic() + ddl_ms / 1000.0,
            )
        return protocol.DmaTransferTicket(
            uuid=parent_uuid, request_id=ticket.request_id, tag=tag_contract.tag, endpoint=self.capabilities(),
            contract=tag_contract, layers=layers, src_slots=tuple(slots), run_uuids=tuple(run_entries),
            staged_contiguous=all(c[0] == 0 for c in chunks), deadline_ms=ddl_ms,
            created_monotonic_ms=int(time.monotonic() * 1000),
            staged_dev_bytes=tuple(s_dev_bytes), staged_pjrt_layouts=tuple(s_layouts),
        )

    def pull_into_slots(
        self, ticket: protocol.DmaTransferTicket, dst_slot_indices: Sequence[int], tag_contract: protocol.DmaTagContract,
        *, pools_by_layer: Optional[Mapping[int, DmaPoolEntry]] = None,
    ) -> protocol.DmaPullResult:
        t0 = time.monotonic()
        ok, reason = ticket.contract.compatible_with(tag_contract)
        if not ok:
            return _pull_result(ticket, tag_contract.tag, "tcp_fallback", completed=False, t0=t0, reason=reason)
        dst_slots = [int(s) for s in dst_slot_indices]
        if len(dst_slots) != len(ticket.src_slots):
            return _pull_result(
                ticket, tag_contract.tag, "tcp_fallback", completed=False, t0=t0,
                reason=f"slot_count_mismatch:{len(dst_slots)}!={len(ticket.src_slots)}",
            )
        if not dst_slots or not ticket.run_uuids:
            return _pull_result(ticket, tag_contract.tag, "pull_into_flat", completed=True, t0=t0)
        pools_by_layer = pools_by_layer or self._pools_by_tag.get(tag_contract.tag)
        if not pools_by_layer:
            raise ValueError("pull_into_slots requires pools_by_layer")

        chunk_meta = {cidx: vlen for _, _, _, cidx, vlen, _ in ticket.run_uuids}
        chunk_dst_slots: Dict[int, List[int]] = {}
        pos = 0
        for cidx in sorted(chunk_meta):
            chunk_dst_slots[cidx] = dst_slots[pos : pos + chunk_meta[cidx]]
            pos += chunk_meta[cidx]

        conn = self._get_conn(ticket.endpoint.control_address)
        a0_shards = max(1, int(tag_contract.axis0_shards))
        ppr = max(1, int(tag_contract.num_blocks) // a0_shards)
        tokens: List[Any] = []
        updated_layers: Dict[int, List[Any]] = {lyr: list(pools_by_layer[lyr].arrays) for lyr in ticket.layers}
        used_scatter = used_flat = False
        total_bytes = 0
        ssb_per_arr = tag_contract.array_shard_slot_bytes or (tag_contract.shard_slot_bytes,)
        dt_per_arr = tag_contract.array_dtypes or (tag_contract.dtype,)
        shp_per_arr = tag_contract.array_shard_shapes or (tag_contract.shard_block_shape,)

        ddl_ms = max(1, int(ticket.deadline_ms) if int(ticket.deadline_ms) > 0 else self._cfg.default_ttl_ms)
        deadline_mono = t0 + ddl_ms / 1000.0
        tp_mult = max(1, int(tag_contract.tp_size)) if (not tag_contract.pspec or "tp" in tag_contract.pspec) else 1

        def _abs_deadline() -> datetime.datetime:
            rem_ms = max(1, int((deadline_mono - time.monotonic()) * 1000.0))
            return datetime.datetime.now() + datetime.timedelta(milliseconds=rem_ms)

        def _wait_ready(objs: Sequence[Any]) -> None:
            if not objs:
                return
            rem_s = deadline_mono - time.monotonic()
            if rem_s <= 0.0:
                raise TimeoutError(f"dma_pull_timeout:{ddl_ms}ms")
            timed_out = threading.Event()

            def _abort() -> None:
                timed_out.set()
                if "_poison_connection" in dir(conn):
                    try:
                        conn._poison_connection()
                    except Exception:  # noqa: BLE001
                        pass

            timer = threading.Timer(rem_s, _abort)
            timer.daemon = True
            timer.start()
            try:
                for obj in objs:
                    obj.block_until_ready()
            finally:
                timer.cancel()
            if timed_out.is_set():
                raise TimeoutError(f"dma_pull_timeout:{ddl_ms}ms")

        def _flush() -> None:
            _wait_ready(tokens)
            tokens.clear()

        try:
            for run_idx, (suid, lyr, arr_idx, cidx, vlen, slen) in enumerate(ticket.run_uuids):
                c_dst, arr = chunk_dst_slots[cidx], updated_layers[lyr][arr_idx]
                sb = int(ssb_per_arr[arr_idx])
                d_pairs = [pd_dma_ops.slot_to_rank_local(d, ppr, a0_shards) for d in c_dst]
                r0_d = d_pairs[0][0]
                is_contig = vlen == slen and all(r == r0_d for r, _ in d_pairs) and all(
                    d_pairs[i][1] == d_pairs[i - 1][1] + 1 for i in range(1, len(d_pairs))
                )
                d_targets = pd_dma_ops.shards_for_axis0_rank(arr, r0_d, a0_shards) if a0_shards > 1 else [arr]
                dst_sh0 = pd_dma_ops._first_shard_data(d_targets[0])
                dst_dev_bytes = pd_dma_ops.shard_device_bytes_of(dst_sh0)
                dst_rows = max(1, int(dst_sh0.shape[0]))
                dst_row_bytes = dst_dev_bytes // dst_rows
                s_dev_bytes = int(ticket.staged_dev_bytes[run_idx]) if run_idx < len(ticket.staged_dev_bytes) else (slen * dst_row_bytes)
                s_lay = ticket.staged_pjrt_layouts[run_idx] if run_idx < len(ticket.staged_pjrt_layouts) else (
                    ticket.contract.array_pjrt_layouts[arr_idx] if arr_idx < len(ticket.contract.array_pjrt_layouts) else ""
                )
                d_lay = pd_dma_ops.pjrt_layout_str(dst_sh0)
                can_flat = (
                    is_contig and tag_contract.axis0_most_major and ticket.contract.axis0_most_major
                    and pd_dma_ops.is_axis0_most_major(arr) and dst_row_bytes > 0
                    and dst_dev_bytes == dst_rows * dst_row_bytes and s_dev_bytes == slen * dst_row_bytes
                    and (not s_lay or not d_lay or s_lay == d_lay)
                )
                total_bytes += vlen * (sb or dst_row_bytes) * tp_mult
                if can_flat:
                    used_flat = True
                    d_loc0 = d_pairs[0][1]
                    byte_slc = slice(d_loc0 * dst_row_bytes, (d_loc0 + slen) * dst_row_bytes)
                    tokens.extend(conn._pull_into_flat(int(suid), d_targets, [byte_slc] * len(d_targets), timeout=_abs_deadline()))
                    if len(tokens) >= self._cfg.max_num_parallel_copies:
                        _flush()
                    continue
                used_scatter = True
                _flush()
                jax_dt = _jax_dtype_for_name(self._jax.numpy, dt_per_arr[arr_idx])
                if a0_shards > 1:
                    ranks_present = sorted({r for r, _ in d_pairs})
                    rank_shards = {r: pd_dma_ops.shards_for_axis0_rank(arr, r, a0_shards) for r in ranks_present}
                    avals = [self._jax.ShapeDtypeStruct((slen, *shp_per_arr[arr_idx]), jax_dt, sharding=sd.sharding) for sd in rank_shards[ranks_present[0]]]
                    pulled_shards = conn.pull(int(suid), avals, timeout=_abs_deadline())
                    _wait_ready(pulled_shards)
                    arr_shape, arr_sh = arr.shape, arr.sharding
                    by_dev = {int(s.device.id): s.data for s in arr.addressable_shards}
                    for r_tgt in ranks_present:
                        masked = [loc if r == r_tgt else ppr for r, loc in d_pairs]
                        for sh_d, p_sh in zip(rank_shards[r_tgt], pulled_shards):
                            dev_id = int(sh_d.device.id)
                            p_dev = self._jax.device_put(p_sh, sh_d.device) if p_sh.sharding != sh_d.sharding else p_sh
                            by_dev[dev_id] = pd_dma_ops.scatter_bucketed_slots(self._jax, sh_d, masked, p_dev, donate=False)
                    arr = self._jax.make_array_from_single_device_arrays(arr_shape, arr_sh, [by_dev[int(d.id)] for d in arr_sh.addressable_devices])
                else:
                    g_sh = pd_dma_ops._array_out_sharding_for_gather(self._jax, arr)
                    pulled = conn.pull(int(suid), [self._jax.ShapeDtypeStruct((slen, *arr.shape[1:]), jax_dt, sharding=g_sh)], timeout=_abs_deadline())[0]
                    _wait_ready([pulled])
                    arr = pd_dma_ops.scatter_bucketed_slots(self._jax, arr, c_dst, pulled, donate=False)
                updated_layers[lyr][arr_idx] = arr
            _flush()
        except (TimeoutError, RuntimeError, OSError) as exc:
            with self._conn_lock:
                self._conns.pop(ticket.endpoint.control_address, None)
            if "_poison_connection" in dir(conn):
                try:
                    conn._poison_connection()
                except Exception:  # noqa: BLE001
                    pass
            return _pull_result(ticket, tag_contract.tag, "tcp_fallback", completed=False, t0=t0, reason=f"{type(exc).__name__}:{exc}"[:256])

        reg_tag = self._pools_by_tag.get(tag_contract.tag)
        for lyr, new_arrs in updated_layers.items():
            entry = pools_by_layer[lyr]
            if used_flat and not used_scatter:
                new_arrs = [
                    self._jax.make_array_from_single_device_arrays(arr.shape, arr.sharding, [s.data for s in arr.addressable_shards])
                    if ("addressable_shards" in dir(arr) and "sharding" in dir(arr) and arr.sharding is not None) else arr
                    for arr in new_arrs
                ]
            if entry.setter is not None:
                entry.setter(new_arrs)
            if reg_tag is not None and lyr in reg_tag:
                reg_tag[lyr] = DmaPoolEntry(arrays=tuple(new_arrs), setter=entry.setter)

        mode_str = "pull_into_flat" if (used_flat and not used_scatter) else ("pull_scatter" if not used_flat else "hybrid_flat_scatter")
        return _pull_result(
            ticket, tag_contract.tag, mode_str, completed=True, t0=t0,
            blocks=len(dst_slots), total_bytes=total_bytes, layers=len(ticket.layers),
        )

    def read_device_blocks(self, arr: Any, idx_np: Any) -> bytes:
        return pd_wire.read_device_blocks(arr, idx_np)

    def write_device_blocks(
        self, arr: Any, idx_np: Any, raw: bytes, block_shape: Optional[Tuple[int, ...]] = None, *, count: Optional[int] = None,
    ) -> Any:
        return pd_wire.write_device_blocks(arr, idx_np, raw, block_shape, count=count)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._stop_ev.set()
        with self._pending_lock:
            items = list(self._pending.values())
            self._pending.clear()
        for ent in items:
            self._cancel_sub_uuids(ent.sub_uuids)
        with self._conn_lock:
            self._conns.clear()


def ensure_runner_kv_transport(runner: Any) -> kv_transport.IKvTransport:
    if (existing := runner._kv_transport if "_kv_transport" in dir(runner) else None) is not None:
        return existing
    tr = pd_wire.create_kv_transport(runner.config if "config" in dir(runner) else None)
    runner._kv_transport = tr
    return tr


def _ssot_for_tag(runner: Any, tag: str) -> Any:
    adapter = runner._pd_adapter if "_pd_adapter" in dir(runner) else None
    if adapter is None:
        return None
    descs = adapter._descs if "_descs" in dir(adapter) else None
    if type(descs) is dict:
        if tag in descs:
            return descs[tag].ssot
        aliases = adapter._aliases if "_aliases" in dir(adapter) else None
        if type(aliases) is dict and tag in aliases and aliases[tag] in descs:
            return descs[aliases[tag]].ssot
    return None


def _validate_dma_slots_for_tag(runner: Any, tag: str, blocks: Sequence[int], num_blocks: int) -> List[int]:
    blk_list = [int(b) for b in blocks]
    if not blk_list:
        return blk_list
    ssot = _ssot_for_tag(runner, tag)
    ssot_n = int(ssot.spec.num_blocks) if (ssot is not None and int(ssot.spec.num_blocks) > 0) else 0
    limit = int(num_blocks) if int(num_blocks) > 0 else ssot_n
    if ssot_n > 0 and limit > 0:
        limit = min(limit, ssot_n)
    if limit > 0:
        return pd_wire.validate_block_ids(blk_list, limit, label="block", unique=True)
    return blk_list


def runner_dma_endpoint(runner: Any) -> Dict[str, Any]:
    tr = ensure_runner_kv_transport(runner)
    contracts = runner.dma_tag_contracts() if "dma_tag_contracts" in dir(runner) else {}
    return {"endpoint": tr.capabilities(), "contracts": dict(contracts)}


def runner_dma_stage_pull(
    runner: Any, request_id: int, tag: str, blocks: Sequence[int], layers: Optional[Sequence[int]] = None, *, deadline_ms: int = 30000,
) -> protocol.DmaTransferTicket:
    tr, contracts, pools_map = ensure_runner_kv_transport(runner), runner.dma_tag_contracts(), runner.get_dma_pool_specs()
    if tag not in contracts or tag not in pools_map:
        raise ValueError(f"unknown DMA tag {tag!r} for runner {runner.name}")
    contract, tag_layers = contracts[tag], pools_map[tag]
    sel_layers = tuple(
        pd_wire.validate_layer_indices(
            None if layers is None else [int(l) for l in layers], tag_layers.keys(), label=tag
        )
    )
    blk_list = _validate_dma_slots_for_tag(runner, tag, blocks, int(contract.num_blocks))
    req_ticket = protocol.DmaTransferTicket(
        uuid=0, request_id=int(request_id), tag=tag, endpoint=tr.capabilities(), contract=contract,
        layers=sel_layers, src_slots=tuple(blk_list), deadline_ms=int(deadline_ms),
    )
    return tr.stage_await_pull(
        req_ticket, blk_list, contract, arrays_by_layer={l: tag_layers[l].arrays for l in sel_layers}
    )


def runner_dma_exec_pull(runner: Any, ticket: protocol.DmaTransferTicket, dst_blocks: Sequence[int]) -> protocol.DmaPullResult:
    tag = ticket.tag
    dst_list = [int(b) for b in dst_blocks]
    if "prepare_dma_import" in dir(runner):
        runner.prepare_dma_import(tag, list(dst_list), list(ticket.layers))
    tr, contracts, pools_map = ensure_runner_kv_transport(runner), runner.dma_tag_contracts(), runner.get_dma_pool_specs()
    if tag not in contracts or tag not in pools_map:
        return _pull_result(ticket, tag, "tcp_fallback", completed=False, reason=f"missing_tag:{tag}")
    contract, tag_layers = contracts[tag], pools_map[tag]
    dst_list = _validate_dma_slots_for_tag(runner, tag, dst_list, int(contract.num_blocks))
    if ticket.layers:
        pd_wire.validate_layer_indices([int(l) for l in ticket.layers], tag_layers.keys(), label=tag)
    res = tr.pull_into_slots(ticket, dst_list, contract, pools_by_layer=tag_layers)
    if res.completed and "apply_dma_imported_blocks" in dir(runner):
        runner.apply_dma_imported_blocks(tag, list(dst_list), list(ticket.layers), phys_map={int(d): int(d) for d in dst_list})
    return res


def runner_dma_cancel_pull(runner: Any, uuid: int) -> Dict[str, Any]:
    ensure_runner_kv_transport(runner).cancel_pull(int(uuid))
    return {"cancelled": True, "uuid": int(uuid)}


__all__ = [
    "DmaBindConfig", "DmaPoolEntry", "JaxTransferKvTransport", "build_transport_addresses",
    "ensure_runner_kv_transport", "resolve_dma_bind_config", "runner_dma_cancel_pull",
    "runner_dma_endpoint", "runner_dma_exec_pull", "runner_dma_stage_pull", "validate_dma_port",
]
