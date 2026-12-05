# -*- coding: utf-8 -*-
"""Single-FIFO 2-Graph Spec Decode runtime coordinator (zero top-level JAX)."""

from __future__ import annotations

import collections
import itertools
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Dict, NoReturn, Optional, Sequence, Tuple

import numpy as np

from rtp_llm.tpu.protocol import FETCH_TIMEOUT_MS_DEFAULT
from rtp_llm.tpu.worker.runtime.async_spec_pipeline import (
    ChainError,
    ChainExecutionError,
    ChainPoisonedError,
    ChainStateError,
    ChainTimeoutError,
    DeviceFuture,
    DeviceSpecStateCache,
    FetchOrderError,
    ForwardMeta,
    FutureMapLayout,
    InFlightLimitError,
    _is_jax_obj,
)

from . import spec_2graph_contracts as C

__all__ = ["FutureMapLayout", "RoundState", "TwoGraphSpecCoordinator", "can_enable_2graph_spec", "validate_2graph_spec_caps"]


class RoundState(Enum):
    G1_SUBMITTED = "g1_submitted"
    G2_SUBMITTING = "g2_submitting"
    G2_SUBMITTED = "g2_submitted"
    FETCHING = "fetching"
    MATERIALIZED = "materialized"
    FAILED = "failed"


@dataclass
class _PendingRound:
    handle: int
    device_hidden_handle: int
    device_logits_handle: int
    g1_output: Optional[C.Graph1Output]
    submit_g1_ts: float
    epoch: int
    state: RoundState = RoundState.G1_SUBMITTED
    g2_result: Optional[C.Graph2Result] = None
    submit_g2_ts: Optional[float] = None
    error: Optional[BaseException] = None


def _is_mapping(obj: Any) -> bool:
    mro = type(obj).__mro__
    return dict in mro or Mapping in mro or MappingProxyType in mro


def _is_tpu_two_graph_model(model: Any) -> bool:
    if C.ITpuTwoGraphModel in type(model).__mro__:
        return True
    attrs = dir(model)
    return (
        "run_graph1_verify" in attrs
        and "__call__" in dir(model.run_graph1_verify)
        and "run_graph2_spec" in attrs
        and "__call__" in dir(model.run_graph2_spec)
        and "update_future_map" in attrs
        and "__call__" in dir(model.update_future_map)
        and "on_async_reset" in attrs
        and "__call__" in dir(model.on_async_reset)
    )


def _strict_int(val: Any) -> Optional[int]:
    mro = type(val).__mro__
    return int(val) if (bool not in mro and (int in mro or np.integer in mro)) else None


def validate_2graph_spec_caps(
    supports_future_map_target_verify: Any = None, batch: Optional[int] = None, propose_step: Optional[int] = None,
    future_map_capacity: Optional[int] = None, future_map_row_width: Optional[int] = None, *,
    caps: Optional[Any] = None, layout: Optional[FutureMapLayout] = None, batch_size: Optional[int] = None,
    capacity: Optional[int] = None, row_width: Optional[int] = None,
) -> Tuple[bool, str]:
    """Validate C1+C4 FutureMap & capability bounds for 2-graph async spec decode."""
    first = supports_future_map_target_verify
    if caps is None and first is not None and type(first) is not bool and (_is_mapping(first) or "supports_future_map_target_verify" in dir(first)):
        caps, supports_future_map_target_verify = first, None
    if caps is not None:
        if _is_mapping(caps):
            c_sup = caps.get("supports_future_map_target_verify", False)
            c_cap = caps.get("future_map_capacity")
            c_rw = caps.get("future_map_row_width")
        else:
            caps_attrs = dir(caps)
            c_sup = caps.supports_future_map_target_verify if "supports_future_map_target_verify" in caps_attrs else False
            c_cap = caps.future_map_capacity if "future_map_capacity" in caps_attrs else None
            c_rw = caps.future_map_row_width if "future_map_row_width" in caps_attrs else None
        supports_future_map_target_verify = bool(c_sup) if supports_future_map_target_verify is None else supports_future_map_target_verify
        future_map_capacity = c_cap if future_map_capacity is None else future_map_capacity
        future_map_row_width = c_rw if future_map_row_width is None else future_map_row_width
    b, p = _strict_int(batch if batch is not None else batch_size), _strict_int(propose_step)
    cap = _strict_int(future_map_capacity if future_map_capacity is not None else (capacity if capacity is not None else (layout.capacity if layout is not None else None)))
    rw = _strict_int(future_map_row_width if future_map_row_width is not None else (row_width if row_width is not None else (layout.row_width if layout is not None else None)))
    checks = (
        (not bool(supports_future_map_target_verify), "supports_future_map_target_verify is False"),
        (b is None or b <= 0, f"invalid batch={b!r}"), (p is None or p < 0, f"invalid propose_step={p!r}"),
        (cap is None or cap <= 0 or rw is None or rw <= 0, f"invalid future_map_capacity={cap!r} or row_width={rw!r}"),
        (b is not None and cap is not None and b > cap, f"batch {b} > future_map_capacity {cap}"),
        (p is not None and rw is not None and p + 1 > rw, f"propose_step + 1 ({(p or 0) + 1}) > future_map_row_width {rw}"),
    )
    return next(((False, msg) for bad, msg in checks if bad), (True, "ok"))


def can_enable_2graph_spec(*args: Any, **kwargs: Any) -> bool:
    """Return True iff 2-graph async spec + FutureMap bounds hold."""
    return validate_2graph_spec_caps(*args, **kwargs)[0]


def _g2_spec_fields(res: C.Graph2Result) -> Tuple[Tuple[str, Any, Any], ...]:
    base = ((C.SPEC2G_OUTPUT_ACCEPTED_TOKENS, res.accepted_tokens, np.int32), (C.SPEC2G_OUTPUT_ACCEPT_LEN, res.accept_len, np.int32), (C.SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS, res.next_draft_tokens, np.int32))
    return base + (((C.SPEC2G_OUTPUT_ACCEPTED_LOGPROBS, res.accepted_logprobs, np.float32),) if res.accepted_logprobs is not None else ())


def _await_ready(vals: Sequence[Any], block: bool, timeout_ms: int, label: str) -> bool:
    if not block:
        return all(_value_is_ready(v) for v in vals)
    deadline = time.monotonic() + max(0.0, float(timeout_ms) / 1000.0)
    while not all(_value_is_ready(v) for v in vals):
        if time.monotonic() >= deadline:
            raise ChainTimeoutError(f"{label} timed out after {timeout_ms}ms")
        time.sleep(0.0005)
    return True


def _value_is_ready(val: Any) -> bool:
    return bool(val.is_ready()) if (val is not None and (DeviceFuture in type(val).__mro__ or _is_jax_obj(val))) else True


def _materialize_array(val: Any, dtype: Any) -> Tuple[np.ndarray, bool]:
    if DeviceFuture in type(val).__mro__:
        val.block_until_ready()
        return np.ascontiguousarray(val.device_get(), dtype=dtype), True
    if _is_jax_obj(val):
        import jax
        from rtp_llm.tpu.worker.runtime import spmd_mesh

        arr = spmd_mesh.to_host_np(jax, val, dtype=dtype) if not spmd_mesh.is_fully_addressable(val) else jax.device_get(val)
        return np.ascontiguousarray(arr, dtype=dtype), True
    return np.ascontiguousarray(val, dtype=dtype), False


def _normalize_allow_mask(params: Mapping[str, Any], spec_cap_override: Any, batch: int, g1_p: int, g1_vocab: int) -> Tuple[Optional[C.PackedAllowMask], Any]:
    cap_or = lambda fb: np.asarray(spec_cap_override if spec_cap_override is not None else fb, dtype=np.int32)
    default_cap = np.full((batch,), g1_p, dtype=np.int32)
    raw_am = params.get("allow_mask")
    if C.PackedAllowMask in type(raw_am).__mro__:
        return raw_am, cap_or(raw_am.spec_cap)
    src = raw_am if _is_mapping(raw_am) else params
    if (raw_packed := src.get(C.SPEC2G_INPUT_PACKED_ALLOW_MASK)) is None:
        return None, cap_or(default_cap)
    packed = np.asarray(raw_packed, dtype=np.int32)
    if (raw_rows := src.get(C.SPEC2G_INPUT_LOGITS_ROW_INDICES)) is None and not (packed.ndim == 2 and packed.shape[0] == 0):
        raise ValueError(f"{C.SPEC2G_INPUT_LOGITS_ROW_INDICES!r} required when {C.SPEC2G_INPUT_PACKED_ALLOW_MASK!r} is set")
    rows = np.zeros((0,), dtype=np.int32) if raw_rows is None else np.asarray(raw_rows, dtype=np.int32)
    raw_vocab = src["vocab_size"] if "vocab_size" in src else (params["vocab_size"] if "vocab_size" in params else (g1_vocab if g1_vocab > 0 else None))
    if raw_vocab is None or int(raw_vocab) <= 0:
        raise ValueError(f"vocab_size must be positive int, got {raw_vocab!r}")
    cap = cap_or(src.get(C.SPEC2G_INPUT_SPEC_CAP) if (src is raw_am and C.SPEC2G_INPUT_SPEC_CAP in raw_am) else default_cap)
    return C.PackedAllowMask(packed, rows, cap, int(raw_vocab)), cap


def _build_graph2_request(params: Mapping[str, Any], hidden_handle: int, logits_handle: int, g1_out: Optional[C.Graph1Output]) -> C.Graph2Request:
    draft_tokens = np.asarray(params[C.SPEC2G_INPUT_DRAFT_TOKENS], dtype=np.int32)
    if draft_tokens.ndim != 2:
        raise ValueError(f"{C.SPEC2G_INPUT_DRAFT_TOKENS!r} must be 2D [B, P], got shape {draft_tokens.shape}")
    batch, p_draft = int(draft_tokens.shape[0]), int(draft_tokens.shape[1])
    g1_p = int(g1_out.propose_step) if (g1_out is not None and g1_out.propose_step > 0) else p_draft
    allow_mask, spec_cap = _normalize_allow_mask(params, params.get(C.SPEC2G_INPUT_SPEC_CAP), batch, g1_p, int(g1_out.vocab_size) if g1_out is not None else 0)
    raw_samp = params.get(C.SPEC2G_INPUT_SAMPLING_PARAMS)
    if C.SamplingParams in type(raw_samp).__mro__:
        sampling = raw_samp
    elif raw_samp is None or _is_mapping(raw_samp):
        sampling = C.SamplingParams.greedy(batch) if raw_samp is None else C.SamplingParams.from_mapping(raw_samp)
    else:
        raise TypeError(f"{C.SPEC2G_INPUT_SAMPLING_PARAMS!r} must be SamplingParams or Mapping, got {type(raw_samp).__name__}")
    raw_slots, raw_k = params.get(C.SPEC2G_INPUT_REQUEST_SLOTS), params.get(C.SPEC2G_INPUT_PROPOSE_STEPS)
    raw_dp_sz = params.get(C.SPEC2G_INPUT_DP_SIZE)
    dp_size = _strict_int(raw_dp_sz) if raw_dp_sz is not None else (int(g1_out.dp_size) if g1_out is not None else 1)
    if dp_size is None or dp_size < 1:
        raise ValueError(f"{C.SPEC2G_INPUT_DP_SIZE!r} must be int >= 1, got {raw_dp_sz!r}")
    raw_ranks = params.get(C.SPEC2G_INPUT_DP_RANKS)
    if raw_ranks is None and dp_size > 1 and g1_out is not None:
        raw_ranks = g1_out.dp_ranks
    dp_ranks: Optional[Tuple[int, ...]] = None
    if dp_size > 1 and raw_ranks is not None:
        parsed_ranks = [_strict_int(r) for r in raw_ranks]
        if not parsed_ranks or len(parsed_ranks) > batch or any(r is None or r < 0 or r >= dp_size for r in parsed_ranks):
            raise ValueError(f"invalid {C.SPEC2G_INPUT_DP_RANKS}={raw_ranks!r} for batch={batch}, dp_size={dp_size}")
        dp_ranks = tuple(int(r) for r in parsed_ranks)  # type: ignore[arg-type]
    return C.Graph2Request(
        hidden_handle=hidden_handle, logits_handle=logits_handle, draft_tokens=draft_tokens, sampling=sampling, allow_mask=allow_mask, spec_cap=spec_cap,
        request_slots=tuple(int(s) for s in raw_slots) if raw_slots is not None else (),
        draft_block_tables=params.get(C.SPEC2G_INPUT_DRAFT_BLOCK_TABLES), draft_kv_lens=params.get(C.SPEC2G_INPUT_DRAFT_KV_LENS),
        propose_steps=int(raw_k) if raw_k is not None else g1_p, draft_probs=params.get("draft_probs"),
        update_future_map=bool(params.get("update_future_map", True)), dp_ranks=dp_ranks, dp_size=dp_size,
    )


class TwoGraphSpecCoordinator:
    """Single-FIFO round coordinator owning Graph 1 -> Graph 2 -> FutureMap -> FIFO fetch."""

    def __init__(
        self, model: C.ITpuTwoGraphModel, max_in_flight: int = 2, *, sync_debug: bool = False,
        spec_cache: Optional[DeviceSpecStateCache] = None, name: str = "tpu_2graph_spec",
    ) -> None:
        if not _is_tpu_two_graph_model(model):
            raise TypeError(f"model must implement ITpuTwoGraphModel, got {type(model).__name__}")
        if type(max_in_flight) is not int or max_in_flight < 1:
            raise ValueError(f"max_in_flight must be int >= 1, got {max_in_flight!r}")
        self._model, self._max_in_flight, self._sync_debug, self._name = model, int(max_in_flight), bool(sync_debug), str(name)
        self._effective_max_in_flight = 1 if self._sync_debug else self._max_in_flight
        self._spec_cache = spec_cache if spec_cache is not None else DeviceSpecStateCache(max(16, self._effective_max_in_flight * 4))
        self._lock, self._pending, self._handle_seq = threading.RLock(), collections.OrderedDict(), itertools.count(1)
        self._reserved = self._epoch = self._submitted_total = self._g2_submitted_total = self._materialized_total = self._host_sync_count = self._max_observed_in_flight = 0
        self._poisoned: Optional[BaseException] = None
        self._timings: collections.deque = collections.deque(maxlen=256)

    @property
    def name(self) -> str:
        return self._name

    @property
    def sync_debug(self) -> bool:
        return self._sync_debug

    @property
    def max_in_flight(self) -> int:
        return self._max_in_flight

    @property
    def effective_max_in_flight(self) -> int:
        return self._effective_max_in_flight

    @property
    def spec_cache(self) -> DeviceSpecStateCache:
        return self._spec_cache

    def _check_poison_locked(self) -> None:
        if self._poisoned is not None:
            raise ChainPoisonedError(f"[{self._name}] coordinator poisoned: {self._poisoned}; call reset()") from self._poisoned

    def _poison_state_err_locked(self, msg: str) -> ChainStateError:
        err = ChainStateError(f"[{self._name}] {msg}")
        self._poisoned = self._poisoned or err
        return err

    def _check_epoch_locked(self, epoch: int, op: str) -> None:
        if epoch != self._epoch:
            raise ChainStateError(f"[{self._name}] coordinator reset during {op} ({epoch} -> {self._epoch})")

    def _fail_and_raise(self, pending: Optional[_PendingRound], exc: BaseException, epoch: int, label: str, *, release_reserved: bool = False) -> NoReturn:
        with self._lock:
            if epoch == self._epoch:
                self._reserved -= int(release_reserved)
                if pending is not None:
                    pending.state, pending.error = RoundState.FAILED, exc
                self._poisoned = self._poisoned or exc
        if ChainError in type(exc).__mro__:
            raise exc
        raise ChainExecutionError(f"[{self._name}] {label}: {exc}") from exc

    def submit_graph1(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        """Dispatch Graph 1 verify onto TPU stream, keeping hidden/logits in HBM."""
        with self._lock:
            self._check_poison_locked()
            if len(self._pending) + self._reserved >= self._effective_max_in_flight:
                raise InFlightLimitError(f"[{self._name}] in-flight {len(self._pending) + self._reserved} >= max {self._effective_max_in_flight}")
            self._reserved += 1
            epoch = self._epoch
        try:
            g1_out = self._model.run_graph1_verify(inputs)
            if C.Graph1Output not in type(g1_out).__mro__:
                raise TypeError(f"run_graph1_verify must return Graph1Output, got {type(g1_out).__name__}")
        except BaseException as exc:  # noqa: BLE001
            self._fail_and_raise(None, exc, epoch, "Graph 1 execution failed", release_reserved=True)
        with self._lock:
            self._check_epoch_locked(epoch, "submit_graph1")
            self._reserved, rpc_handle = self._reserved - 1, next(self._handle_seq)
            h_shape = g1_out.hidden_dev.shape if "shape" in dir(g1_out.hidden_dev) else None
            total_tok = int(g1_out.total_tokens) if g1_out.total_tokens > 0 else (int(h_shape[0]) if h_shape and len(h_shape) >= 2 else 0)
            hidden_sz = int(g1_out.hidden_size) if g1_out.hidden_size > 0 else (int(h_shape[-1]) if h_shape and len(h_shape) >= 2 else 0)
            meta = ForwardMeta(total_tok, total_tok, max(1, hidden_sz), num_seqs=int(g1_out.num_seqs), device_hidden_handle=rpc_handle, skip_wire_hidden=True)
            self._spec_cache.put(rpc_handle, hidden=g1_out.hidden_dev, aux=g1_out.aux_dev, tokens=g1_out.logits_dev, slots=inputs.get(C.SPEC2G_INPUT_REQUEST_SLOTS), meta=meta)
            self._pending[rpc_handle] = _PendingRound(rpc_handle, rpc_handle, rpc_handle, g1_out, time.monotonic(), epoch)
            self._submitted_total += 1
            self._max_observed_in_flight = max(self._max_observed_in_flight, len(self._pending))
            in_flight = len(self._pending)
            return {"handle": rpc_handle, "in_flight": in_flight, "queue_ahead": in_flight - 1, C.SPEC2G_INPUT_HIDDEN_HANDLE: rpc_handle, C.DEVICE_LOGITS_HANDLE_KEY: rpc_handle, "shape": [total_tok, hidden_sz], "dtype": "bfloat16"}

    def submit_graph2(self, params: Mapping[str, Any]) -> Dict[str, Any]:
        """Resolve cached HBM handles, run Graph 2 spec + FutureMap update on the same FIFO round."""
        with self._lock:
            self._check_poison_locked()
            raw_h, raw_l = params.get(C.SPEC2G_INPUT_HIDDEN_HANDLE, params.get("hidden_handle")), params.get(C.SPEC2G_INPUT_LOGITS_HANDLE, params.get("logits_handle"))
            pending = self._pending.get(raw_h) if (type(raw_h) is int and type(raw_l) is int) else None
            if pending is None or pending.device_hidden_handle != raw_h or pending.device_logits_handle != raw_l:
                raise self._poison_state_err_locked(f"unknown or mismatched round handles hidden={raw_h!r}, logits={raw_l!r}")
            if pending.state != RoundState.G1_SUBMITTED:
                raise self._poison_state_err_locked(f"round {pending.handle} state {pending.state.value} != {RoundState.G1_SUBMITTED.value}")
            cache_entry = self._spec_cache.get(raw_h)
            if cache_entry is None or cache_entry.hidden is None or cache_entry.tokens is None:
                raise self._poison_state_err_locked(f"device handle {raw_h} missing or evicted from DeviceSpecStateCache")
            epoch, g1_out, hidden_dev, logits_dev, aux_dev = pending.epoch, pending.g1_output, cache_entry.hidden, cache_entry.tokens, cache_entry.aux
            pending.state = RoundState.G2_SUBMITTING
        try:
            req = _build_graph2_request(params, raw_h, raw_l, g1_out)
            res = self._model.run_graph2_spec(req, hidden_dev, logits_dev, aux_dev)
            if C.Graph2Result not in type(res).__mro__:
                raise TypeError(f"run_graph2_spec must return Graph2Result, got {type(res).__name__}")
            if fm_updated := bool(req.update_future_map and req.request_slots):
                self._model.update_future_map(req.request_slots, res.accepted_tokens, res.accept_len, res.next_draft_tokens)
        except BaseException as exc:  # noqa: BLE001
            self._fail_and_raise(pending, exc, epoch, f"Graph 2 execution failed for handle {raw_h}")
        with self._lock:
            self._check_epoch_locked(epoch, "submit_graph2")
            pending.state, pending.g2_result, pending.submit_g2_ts, pending.g1_output = RoundState.G2_SUBMITTED, res, time.monotonic(), None
            self._spec_cache.evict(pending.device_hidden_handle)
            self._g2_submitted_total += 1
            return {"handle": pending.handle, "g2_handle": pending.handle, "in_flight": len(self._pending), "queue_ahead": list(self._pending).index(pending.handle), "state": RoundState.G2_SUBMITTED.value, C.SPEC2G_INPUT_HIDDEN_HANDLE: pending.device_hidden_handle, C.DEVICE_LOGITS_HANDLE_KEY: pending.device_logits_handle, "future_map_updated": fm_updated}

    def _begin_fetch_locked(self, handle: int) -> _PendingRound:
        if (pending := self._pending.get(handle)) is None:
            raise ChainStateError(f"[{self._name}] unknown or consumed handle {handle} (pending={list(self._pending)})")
        if handle != (oldest := next(iter(self._pending))):
            raise FetchOrderError(f"[{self._name}] out-of-order fetch: handle {handle} precedes oldest {oldest}")
        if pending.state == RoundState.FAILED:
            raise ChainExecutionError(f"[{self._name}] handle {handle} failed") from pending.error
        if pending.state == RoundState.FETCHING:
            raise ChainStateError(f"[{self._name}] handle {handle} already fetching")
        self._check_poison_locked()
        if pending.state != RoundState.G2_SUBMITTED or pending.g2_result is None:
            raise ChainStateError(f"[{self._name}] handle {handle} not in {RoundState.G2_SUBMITTED.value} (got {pending.state.value})")
        pending.state = RoundState.FETCHING
        return pending

    def fetch_graph2(self, handle: int, *, block: bool = True, timeout_ms: int = FETCH_TIMEOUT_MS_DEFAULT) -> Dict[str, Any]:
        """Enforce strict oldest-first FIFO order and materialize tiny token outputs only."""
        if type(handle) is not int:
            raise ChainStateError(f"[{self._name}] handle must be int, got {handle!r}")
        with self._lock:
            pending = self._begin_fetch_locked(handle)
            g2_res, epoch = pending.g2_result, pending.epoch
        try:
            spec_fields = _g2_spec_fields(g2_res)
            try:
                if not _await_ready([v for _, v, _ in spec_fields], block, timeout_ms, f"[{self._name}] fetch handle {handle}"):
                    with self._lock:
                        return {"ready": False, "handle": pending.handle, "in_flight": len(self._pending), "unconfirmed": self._submitted_total - self._materialized_total}
                t_ready, did_sync, payload = time.monotonic(), False, {}
                for key, val, dt in spec_fields:
                    payload[key], synced = _materialize_array(val, dt)
                    did_sync = did_sync or synced
            except Exception as exc:  # noqa: BLE001
                if ChainTimeoutError in type(exc).__mro__:
                    raise
                self._fail_and_raise(pending, exc, epoch, f"handle {handle} fetch failed")
            timings = {"enqueue_to_ready_us": max(0, int((t_ready - pending.submit_g1_ts) * 1e6)), "g2_to_ready_us": max(0, int((t_ready - (pending.submit_g2_ts or pending.submit_g1_ts)) * 1e6)), "materialize_us": max(0, int((time.monotonic() - t_ready) * 1e6))}
            with self._lock:
                self._check_epoch_locked(epoch, "fetch_graph2")
                pending.state, pending.g2_result = RoundState.MATERIALIZED, None
                self._pending.pop(pending.handle, None)
                self._materialized_total, self._host_sync_count = self._materialized_total + 1, self._host_sync_count + int(did_sync)
                self._timings.append(timings)
                return {"ready": True, "handle": pending.handle, **payload, "in_flight": len(self._pending), "unconfirmed": self._submitted_total - self._materialized_total, "timings_us": timings}
        finally:
            with self._lock:
                if pending.state == RoundState.FETCHING:
                    pending.state = RoundState.G2_SUBMITTED

    def reset(self) -> Dict[str, Any]:
        """Clear pending FIFO, poison state, and DeviceSpecStateCache; notify model."""
        with self._lock:
            stats_before, poisoned_before, dropped = self.stats(), self._poisoned is not None, [int(h) for h in self._pending]
            self._pending.clear()
            self._reserved, self._epoch, self._poisoned = 0, self._epoch + 1, None
            self._spec_cache.clear()
        self._model.on_async_reset()
        return {"dropped": dropped, "poisoned_before": poisoned_before, "stats_before": stats_before}

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            cs = self._spec_cache.stats()
            return {
                "name": self._name, "sync_debug": self._sync_debug, "configured_max_in_flight": self._max_in_flight,
                "effective_max_in_flight": self._effective_max_in_flight, "max_in_flight": self._effective_max_in_flight,
                "in_flight": len(self._pending), "in_flight_depth": len(self._pending), "max_observed_in_flight": self._max_observed_in_flight,
                "reserved": self._reserved, "poisoned": self._poisoned is not None, "submitted_total": self._submitted_total,
                "g2_submitted_total": self._g2_submitted_total, "materialized_total": self._materialized_total,
                "unconfirmed": self._submitted_total - self._materialized_total, "host_sync_count": self._host_sync_count,
                "hidden_d2h_count": 0, "device_hidden_hits": cs["hits"], "device_hidden_misses": cs["misses"],
                "device_hidden_entries": cs["entries"], "pending_handles": list(self._pending), "timings_us_recent": list(self._timings)[-8:],
            }
