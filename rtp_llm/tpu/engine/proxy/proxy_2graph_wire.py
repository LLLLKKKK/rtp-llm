# -*- coding: utf-8 -*-
"""Standalone L2 wire codec & 7-hook helpers for TPU 2-Graph Spec Decode (torch/stdlib only)."""
from __future__ import annotations

from collections.abc import Mapping
import math
from types import MappingProxyType
from typing import Any, Dict, List, Optional, Tuple
import torch

from rtp_llm.tpu import protocol as P

__all__ = [
    "fetch_graph2_wire",
    "apply_host_sampling",
    "fetch_normal_wire",
    "reset_async_forward",
    "run_sync_fallback_wire",
    "submit_graph1_wire",
    "submit_graph2_wire",
    "tpu_worker_capabilities",
]

_CAP_KEYS = (
    "supports_async_forward",
    "supports_2graph_spec",
    "supports_future_map_target_verify",
    "sync_debug",
    "max_in_flight",
    "future_map_capacity",
    "future_map_row_width",
    "vocab_size",
    "dp_size",
    "max_seqs_per_rank",
    "needs_dp_step_sync",
)
_G1_OPTIONAL_KEYS = (
    P.SPEC2G_INPUT_SAMPLING_PARAMS, P.SPEC2G_INPUT_PACKED_ALLOW_MASK, P.SPEC2G_INPUT_LOGITS_ROW_INDICES, "vocab_size",
    "has_allow_mask",
)
_HOST_STASH_MAX = 64
_WIRE_DTYPE_SPECS: Dict[str, Tuple[torch.dtype, int]] = {
    "bool": (torch.bool, 1),
    "uint8": (torch.uint8, 1),
    "int8": (torch.int8, 1),
    "float16": (torch.float16, 2),
    "int16": (torch.int16, 2),
    "uint16": (torch.uint16, 2),
    "int32": (torch.int32, 4),
    "uint32": (torch.uint32, 4),
    "float32": (torch.float32, 4),
    "int64": (torch.int64, 8),
    "uint64": (torch.uint64, 8),
    "float64": (torch.float64, 8),
    "bfloat16": (torch.bfloat16, 2),
}
_SAMPLING_SPECS = (
    ("do_sample", torch.bool, bool),
    ("temperature", torch.float32, float),
    ("top_k", torch.int32, int),
    ("top_p", torch.float32, float),
    ("prng_seed", torch.uint32, int),
    ("force_accept", torch.bool, bool),
)
_STEP_TENSOR_FIELDS = (
    (P.SPEC2G_OUTPUT_ACCEPTED_TOKENS, torch.int32),
    (P.OUTPUT_SAMPLED_TOKENS, torch.int32),
    (P.SPEC2G_OUTPUT_ACCEPT_LEN, torch.int32),
    (P.SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS, torch.int32),
    (P.SPEC2G_OUTPUT_ACCEPTED_LOGPROBS, torch.float32),
    (P.OUTPUT_SAMPLED_PROBS, torch.float32),
    (P.OUTPUT_LOGITS, None),
    ("host_logits", None),
    ("hidden_states", None),
    ("host_hidden_states", None),
)
_G1_1D_KEYS = (
    P.INPUT_TOKEN_IDS,
    P.INPUT_POSITIONS,
    P.INPUT_SEQ_LENS,
    P.INPUT_Q_LENS,
    P.INPUT_CU_SEQLENS,
    P.SPEC2G_INPUT_REQUEST_SLOTS,
    P.SPEC2G_INPUT_DP_RANKS,
    P.SPEC2G_INPUT_DP_PACK_ORDER,
)
_G1_BOOL_KEYS = (
    P.INPUT_IS_TARGET_VERIFY,
    P.INPUT_CACHE_DEVICE_HIDDEN,
    P.INPUT_SKIP_WIRE_HIDDEN,
    P.INPUT_COMPUTE_LM_HEAD,
    P.INPUT_RETURN_SAMPLED_TOKENS,
    P.INPUT_CAPTURE_AUX_HIDDEN,
    P.INPUT_NEED_ALL_LOGITS,
    P.INPUT_LAST_TOKEN_ONLY,
    "is_last_step",
)


def _is_mapping(obj: Any) -> bool:
    return dict in type(obj).__mro__ or Mapping in type(obj).__mro__ or MappingProxyType in type(obj).__mro__


def _resolve_client(proxy: Any) -> Any:
    pd = dir(proxy)
    if "_rpc_client" in pd and "__call__" in dir(proxy._rpc_client):
        if (client := proxy._rpc_client()) is not None:
            return client
    if "_client" in pd and proxy._client is not None:
        return proxy._client
    raise RuntimeError("TPU proxy does not expose _rpc_client() or _client")


def _to_tensor(val: Any, dtype: Optional[torch.dtype] = None) -> Optional[torch.Tensor]:
    if val is None:
        return None
    if torch.is_tensor(val):
        t = val.detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype=dtype)
        return t.contiguous()
    return torch.as_tensor(val, dtype=dtype).contiguous()


def _to_int_lists(val: Any, *, two_d: bool = False) -> Any:
    if val is None:
        return None
    t = _to_tensor(val, torch.int32)
    assert t is not None
    if not two_d:
        return [int(t.item())] if t.ndim == 0 else [int(x) for x in t.reshape(-1).tolist()]
    if t.ndim == 2:
        return [[int(x) for x in row] for row in t.tolist()]
    if t.ndim == 1:
        return [[int(x) for x in t.tolist()]] if t.numel() > 0 else []
    return [[int(t.item())]] if t.ndim == 0 else [[int(x) for x in row] for row in t.reshape(t.shape[0], -1).tolist()]


def _decode_wire_value(val: Any, target_dtype: Optional[torch.dtype] = None) -> Any:
    if val is None:
        return None
    if (
        type(val) in (tuple, list)
        and len(val) == 3
        and type(val[0]) in (bytes, bytearray, memoryview)
        and type(val[1]) is str
        and bool(val[1])
        and type(val[2]) in (list, tuple)
        and all(type(d) is int and d >= 0 for d in val[2])
    ):
        raw, dt_str, shape = val
        dt = str(dt_str).lower()
        shp = tuple(int(d) for d in shape)
        if dt not in _WIRE_DTYPE_SPECS:
            raise ValueError(f"unsupported wire tensor dtype {dt_str!r}")
        torch_dt, itemsize = _WIRE_DTYPE_SPECS[dt]
        numel = math.prod(shp) if shp else 1
        if len(raw) != numel * itemsize:
            raise ValueError(f"{dt} wire size mismatch: {len(raw)}B vs shape {list(shp)}")
        if numel == 0:
            out_dt = target_dtype if target_dtype is not None else (torch.float32 if dt == "bfloat16" else torch_dt)
            return torch.empty(shp, dtype=out_dt)
        if dt == "bfloat16":
            u16 = torch.frombuffer(bytearray(raw), dtype=torch.int16)
            t = ((u16.to(torch.int32) & 0xFFFF) << 16).view(torch.float32).reshape(shp)
        else:
            t = torch.frombuffer(bytearray(raw), dtype=torch_dt).reshape(shp).clone()
        if target_dtype is not None and t.dtype != target_dtype:
            t = t.to(dtype=target_dtype)
        return t.contiguous()
    if "device_get" in dir(val) and "__call__" in dir(val.device_get):
        if "block_until_ready" in dir(val) and "__call__" in dir(val.block_until_ready):
            val.block_until_ready()
        return _to_tensor(val.device_get(), target_dtype)
    return _to_tensor(val, target_dtype)


def _normalize_sampling_params(raw: Any) -> Optional[Dict[str, List[Any]]]:
    if raw is None:
        return None
    if not _is_mapping(raw):
        d = set(dir(raw))
        raw = {
            k: v
            for k, v in (
                ("do_sample", raw.do_sample if "do_sample" in d else None),
                ("temperature", raw.temperature if "temperature" in d else None),
                ("top_k", raw.top_k if "top_k" in d else None),
                ("top_p", raw.top_p if "top_p" in d else None),
                ("prng_seed", raw.prng_seed if "prng_seed" in d else None),
                ("force_accept", raw.force_accept if "force_accept" in d else None),
            )
            if v is not None
        }
    return {
        k: [cast(x) for x in _to_tensor(raw[k], dt).reshape(-1).tolist()]
        for k, dt, cast in _SAMPLING_SPECS
        if k in raw and raw[k] is not None
    }


def _normalize_stream_errors(raw: Any) -> List[Any]:
    if raw is None:
        return []
    out: List[Any] = []
    for item in raw:
        if item is None:
            out.append(None)
        elif _is_mapping(item):
            out.append({k: (int(item[k]) if k == "code" else str(item[k])) for k in ("code", "message") if k in item and item[k] is not None})
        else:
            d = set(dir(item))
            out.append(
                {
                    k: v
                    for k, v in (
                        ("code", int(item.code) if ("code" in d and item.code is not None) else None),
                        ("message", str(item.message) if ("message" in d and item.message is not None) else None),
                    )
                    if v is not None
                }
                if ("code" in d or "message" in d)
                else str(item)
            )
    return out


def _read_caps_obj(src: Any) -> Dict[str, Any]:
    if src is None:
        return {}
    if _is_mapping(src):
        return {k: src[k] for k in _CAP_KEYS if k in src and src[k] is not None}
    d = set(dir(src))
    vals = (
        src.supports_async_forward if "supports_async_forward" in d else None,
        src.supports_2graph_spec if "supports_2graph_spec" in d else None,
        src.supports_future_map_target_verify if "supports_future_map_target_verify" in d else None,
        src.sync_debug if "sync_debug" in d else None,
        src.max_in_flight if "max_in_flight" in d else None,
        src.future_map_capacity if "future_map_capacity" in d else None,
        src.future_map_row_width if "future_map_row_width" in d else None,
        src.vocab_size if "vocab_size" in d else None,
        src.dp_size if "dp_size" in d else None,
        src.max_seqs_per_rank if "max_seqs_per_rank" in d else None,
        src.needs_dp_step_sync if "needs_dp_step_sync" in d else None,
    )
    return {k: v for k, v in zip(_CAP_KEYS, vals) if v is not None}


def tpu_worker_capabilities(proxy: Any) -> Dict[str, Any]:
    """Build the 11-key capability dict consumed by C++ TpuWorkerBridge (``needs_dp_step_sync`` = local DP > 1)."""
    pd = set(dir(proxy))
    af = proxy._async_forward if ("_async_forward" in pd and proxy._async_forward is not None) else None
    cfg = proxy.config if ("config" in pd and proxy.config is not None) else None
    pcfg = proxy._parallel_cfg if ("_parallel_cfg" in pd and proxy._parallel_cfg is not None) else None
    cs = _read_caps_obj(proxy._worker_caps if "_worker_caps" in pd else None)
    pv = _read_caps_obj(proxy)
    ad = set(dir(af)) if af is not None else set()
    af_sync = (
        bool(af.sync_debug)
        if ("sync_debug" in ad and af.sync_debug is not None)
        else (bool(af._sync_debug) if ("_sync_debug" in ad and af._sync_debug is not None) else False)
    )
    sync_debug = ("sync_debug" in pv and bool(pv["sync_debug"])) or ("sync_debug" in cs and bool(cs["sync_debug"])) or af_sync
    af_on = ((bool(af._enabled) if "_enabled" in ad else True) and (af.mode not in ("v1", "off") if "mode" in ad else True)) if af is not None else None
    af_depth = af.pipeline_depth if "pipeline_depth" in ad else (af.max_in_flight if "max_in_flight" in ad else (af._pipeline_depth if "_pipeline_depth" in ad else None))
    cfg_v = cfg.vocab_size if (cfg is not None and "vocab_size" in dir(cfg)) else None
    pc_dp = pcfg.dp_size if (pcfg is not None and "dp_size" in dir(pcfg)) else (proxy._dp_size if "_dp_size" in pd else None)
    pc_spr = pcfg.max_seqs_per_rank if (pcfg is not None and "max_seqs_per_rank" in dir(pcfg)) else None

    def _b(k: str) -> bool:
        return bool(pv[k]) if k in pv else (bool(cs[k]) if k in cs else False)

    def _i(k: str, fb: Any, lo: int) -> int:
        v = pv[k] if k in pv else (cs[k] if k in cs else fb)
        return max(lo, int(v)) if (v is not None and bool not in type(v).__mro__ and int in type(v).__mro__) else lo

    caps = {
        "supports_async_forward": bool(pv["supports_async_forward"]) if "supports_async_forward" in pv else (bool(cs["supports_async_forward"]) if "supports_async_forward" in cs else bool(af_on)),
        "supports_2graph_spec": _b("supports_2graph_spec"),
        "supports_future_map_target_verify": _b("supports_future_map_target_verify"),
        "max_in_flight": 1 if sync_debug else _i("max_in_flight", af_depth, 1),
        "sync_debug": sync_debug,
        "future_map_capacity": _i("future_map_capacity", 0, 0),
        "future_map_row_width": _i("future_map_row_width", 0, 0),
        "vocab_size": _i("vocab_size", cfg_v, 0),
        "dp_size": _i("dp_size", pc_dp, 1),
        "max_seqs_per_rank": _i("max_seqs_per_rank", pc_spr, 0),
        "needs_dp_step_sync": False,
    }
    ldp = int(proxy._local_dp_size) if ("_local_dp_size" in pd and proxy._local_dp_size is not None) else 1
    if ldp > 1:
        # CUDA-style host DP: this process is one single-DP engine; slots/pool are per rank (coordinator offsets them).
        mspr = int(proxy._dp_max_seqs_per_rank or 0) if "_dp_max_seqs_per_rank" in pd else 0
        mspr = mspr or caps["max_seqs_per_rank"]
        fmc = caps["future_map_capacity"]
        caps["future_map_capacity"] = min(fmc // ldp, mspr) if (fmc > 0 and mspr > 0) else (mspr if mspr > 0 else fmc // ldp)
        caps["max_seqs_per_rank"], caps["needs_dp_step_sync"] = mspr, True
        caps["supports_async_forward"] = not sync_debug
    return caps


def _copy_wire_fields(src: Mapping[str, Any], wire: Dict[str, Any], groups: Tuple[Tuple[Tuple[str, ...], Any], ...]) -> None:
    for keys, conv in groups:
        for k in keys:
            if k in src and src[k] is not None:
                wire[k] = conv(src[k])
    if P.SPEC2G_INPUT_DP_SIZE in src and src[P.SPEC2G_INPUT_DP_SIZE] is not None:
        wire[P.SPEC2G_INPUT_DP_SIZE] = max(1, int(src[P.SPEC2G_INPUT_DP_SIZE]))


def _normalize_graph1_inputs(payload: Mapping[str, Any]) -> Tuple[Dict[str, Any], int]:
    wire: Dict[str, Any] = {}
    _copy_wire_fields(
        payload,
        wire,
        (
            (_G1_1D_KEYS, _to_int_lists),
            ((P.INPUT_BLOCK_TABLES,), lambda v: _to_int_lists(v, two_d=True)),
            (("step_id", "total_tokens", "num_seqs", "propose_step"), int),
            (_G1_BOOL_KEYS, bool),
            ((P.INPUT_MODE,), str),
        ),
    )
    sub = {k: payload[k] for k in _G1_OPTIONAL_KEYS if (k in payload and payload[k] is not None)}
    _normalize_spec_fields(sub, wire)
    if "has_allow_mask" in sub:
        wire["has_allow_mask"] = bool(sub["has_allow_mask"])
    cw = max(1, int(payload[P.INPUT_CLIENT_WINDOW])) if (P.INPUT_CLIENT_WINDOW in payload and payload[P.INPUT_CLIENT_WINDOW] is not None) else 1
    wire[P.INPUT_CLIENT_WINDOW] = cw
    return wire, cw


def _normalize_spec_fields(payload: Mapping[str, Any], wire: Dict[str, Any]) -> None:
    _copy_wire_fields(
        payload,
        wire,
        (
            (
                (P.SPEC2G_INPUT_SPEC_CAP, P.SPEC2G_INPUT_REQUEST_SLOTS, P.SPEC2G_INPUT_DRAFT_KV_LENS, P.SPEC2G_INPUT_DP_RANKS, P.SPEC2G_INPUT_DP_PACK_ORDER),
                _to_int_lists,
            ),
            ((P.SPEC2G_INPUT_DRAFT_TOKENS, P.SPEC2G_INPUT_DRAFT_BLOCK_TABLES), lambda v: _to_int_lists(v, two_d=True)),
            ((P.SPEC2G_INPUT_PROPOSE_STEPS, "vocab_size", "step_id", "rpc_handle"), int),
            (("update_future_map",), bool),
            ((P.SPEC2G_INPUT_SAMPLING_PARAMS,), _normalize_sampling_params),
        ),
    )
    has_mask = payload["has_allow_mask"] if "has_allow_mask" in payload else None
    if has_mask is not False and P.SPEC2G_INPUT_PACKED_ALLOW_MASK in payload and payload[P.SPEC2G_INPUT_PACKED_ALLOW_MASK] is not None:
        wire[P.SPEC2G_INPUT_PACKED_ALLOW_MASK] = _to_int_lists(payload[P.SPEC2G_INPUT_PACKED_ALLOW_MASK], two_d=True)
        if P.SPEC2G_INPUT_LOGITS_ROW_INDICES in payload and payload[P.SPEC2G_INPUT_LOGITS_ROW_INDICES] is not None:
            wire[P.SPEC2G_INPUT_LOGITS_ROW_INDICES] = _to_int_lists(payload[P.SPEC2G_INPUT_LOGITS_ROW_INDICES])


def _decode_step_dict(raw: Any, *, default_is_spec: Optional[bool] = None, check_ready: Optional[str] = None) -> Dict[str, Any]:
    if not _is_mapping(raw):
        rd = set(dir(raw))
        src: Dict[str, Any] = {
            "ready": raw.ready if "ready" in rd else None,
            "handle": raw.handle if "handle" in rd else None,
            "hidden_states": raw.hidden if "hidden" in rd else (raw.hidden_states if "hidden_states" in rd else None),
            "logits": raw.logits if "logits" in rd else None,
            "sampled_tokens": raw.sampled_tokens if "sampled_tokens" in rd else None,
            "sampled_probs": raw.sampled_probs if "sampled_probs" in rd else None,
            "wire_hidden_skipped": raw.wire_hidden_skipped if "wire_hidden_skipped" in rd else None,
            "device_hidden_handle": raw.device_hidden_handle if "device_hidden_handle" in rd else None,
        }
    else:
        src = {**raw, **raw["result"]} if ("result" in raw and _is_mapping(raw["result"]) and P.SPEC2G_OUTPUT_ACCEPTED_TOKENS not in raw) else dict(raw)
    out: Dict[str, Any] = {
        k: src[k]
        for k in ("ready", "handle", "step_id", "error", "error_code", "dp_drain_first", "dp_all_idle", P.WIRE_HIDDEN_SKIPPED_KEY, P.DEVICE_HIDDEN_HANDLE_KEY)
        if k in src and src[k] is not None
    }
    if "is_spec" in src and src["is_spec"] is not None:
        out["is_spec"] = bool(src["is_spec"])
    elif default_is_spec is not None:
        out["is_spec"] = default_is_spec
    for k, dt in _STEP_TENSOR_FIELDS:
        if k in src and src[k] is not None:
            out[k] = _decode_wire_value(src[k], dt)
    if "stream_errors" in src:
        out["stream_errors"] = _normalize_stream_errors(src["stream_errors"])
    if check_ready is not None and "ready" in out and out["ready"] is False and "error" not in out:
        raise TimeoutError(f"{check_ready} returned ready=False")
    return out


def _dp_ctl(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Host-barrier inputs the C++ executor attaches to a Graph-1/Graph-2/sync payload when ``needs_dp_step_sync``."""

    def g(k: str, d: Any) -> Any:
        return payload[k] if (k in payload and payload[k] is not None) else d

    return {
        "step_kind": str(g("step_kind", "decode")), "is_noop": bool(g("is_noop", False)),
        "needs_drain": bool(g("needs_drain", False)), "in_flight": int(g("in_flight", 0)), "attempt": int(g("attempt", 0)),
    }


def _is_dp_client(client: Any) -> bool:
    return "dp_submit_graph1" in dir(client) and "__call__" in dir(client.dp_submit_graph1)


def _stash_host_sampling(proxy: Any, rpc_hdl: int, wire: Mapping[str, Any]) -> None:
    """Remember rank-local sampling params / allow-mask so a logits-only worker result can be sampled on host."""
    keys = (P.SPEC2G_INPUT_SAMPLING_PARAMS, P.SPEC2G_INPUT_PACKED_ALLOW_MASK, P.SPEC2G_INPUT_LOGITS_ROW_INDICES)
    if not any(k in wire for k in keys):
        return
    pd = set(dir(proxy))
    stash = proxy._g1_host_stash if ("_g1_host_stash" in pd and type(proxy._g1_host_stash) is dict) else {}
    stash[int(rpc_hdl)] = {k: wire[k] for k in keys if k in wire}
    while len(stash) > _HOST_STASH_MAX:
        stash.pop(next(iter(stash)))
    proxy._g1_host_stash = stash


def submit_graph1_wire(proxy: Any, payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize Graph 1 CPU tensors to wire lists and dispatch via forward_submit (or the DP host coordinator)."""
    client, (wire, cw) = _resolve_client(proxy), _normalize_graph1_inputs(payload)
    is_dp = _is_dp_client(client)
    if is_dp:
        ack = client.dp_submit_graph1(wire, _dp_ctl(payload))
    elif "forward_submit" in dir(client) and "__call__" in dir(client.forward_submit):
        ack = client.forward_submit(wire, client_window=cw)
    else:
        ack = client.send_request(P.METHOD_FORWARD_SUBMIT, P.make_forward_submit_params(wire, client_window=cw))
    amap = (
        ack
        if _is_mapping(ack)
        else {
            "rpc_handle": ack.rpc_handle if "rpc_handle" in dir(ack) else None,
            "handle": ack.handle if "handle" in dir(ack) else None,
            P.DEVICE_HIDDEN_HANDLE_KEY: ack.device_hidden_handle if "device_hidden_handle" in dir(ack) else None,
            P.DEVICE_LOGITS_HANDLE_KEY: ack.device_logits_handle if "device_logits_handle" in dir(ack) else None,
        }
    )
    dp_flags = (
        {k: bool(amap[k]) if k in amap else False for k in ("dp_all_idle", "dp_drain_first", "dp_spec_round")}
        if is_dp
        else {}
    )
    raw_rpc = amap["rpc_handle"] if ("rpc_handle" in amap and amap["rpc_handle"] is not None) else (amap["handle"] if ("handle" in amap and amap["handle"] is not None) else None)
    if raw_rpc is None:
        if is_dp and (dp_flags["dp_all_idle"] or dp_flags["dp_drain_first"]):
            return {"rpc_handle": -1, P.DEVICE_HIDDEN_HANDLE_KEY: None, P.DEVICE_LOGITS_HANDLE_KEY: None, **dp_flags}
        raise RuntimeError(f"forward_submit ack missing handle: {ack!r}")
    rpc_hdl = int(raw_rpc)
    hid_hdl = int(amap[P.DEVICE_HIDDEN_HANDLE_KEY]) if (P.DEVICE_HIDDEN_HANDLE_KEY in amap and amap[P.DEVICE_HIDDEN_HANDLE_KEY] is not None) else None
    raw_lgt = amap[P.DEVICE_LOGITS_HANDLE_KEY] if P.DEVICE_LOGITS_HANDLE_KEY in amap else None
    _stash_host_sampling(proxy, rpc_hdl, wire)
    return {
        "rpc_handle": rpc_hdl,
        P.DEVICE_HIDDEN_HANDLE_KEY: hid_hdl,
        P.DEVICE_LOGITS_HANDLE_KEY: int(raw_lgt) if raw_lgt is not None else (hid_hdl if hid_hdl is not None else rpc_hdl),
        **dp_flags,
    }


def _unpack_allow_row(words: Any, vocab: int) -> torch.Tensor:
    """Packed int32 allow-bitmask row -> bool[V] (bit ``v & 31`` of word ``v >> 5``; missing words allow all)."""
    w = torch.as_tensor([int(x) for x in words], dtype=torch.int64) & 0xFFFFFFFF
    bits = ((w.unsqueeze(1) >> torch.arange(32, dtype=torch.int64)) & 1).reshape(-1).bool()
    if bits.numel() < vocab:
        bits = torch.cat([bits, torch.ones(vocab - bits.numel(), dtype=torch.bool)])
    return bits[:vocab]


def _sample_row(row: torch.Tensor, temp: float, top_k: int, top_p: float, seed: int, do_sample: bool) -> int:
    if not do_sample or temp <= 0.0:
        return int(torch.argmax(row).item())
    row = row / temp
    if 0 < top_k < row.numel():
        row = row.masked_fill(row < torch.topk(row, top_k).values[-1], float("-inf"))
    probs = torch.softmax(row, dim=-1)
    if 0.0 < top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        drop = (torch.cumsum(sp, dim=-1) - sp) > top_p
        probs = torch.zeros_like(probs).scatter(0, si, sp.masked_fill(drop, 0.0))
        probs = probs / probs.sum()
    gen = torch.Generator().manual_seed(int(seed) & 0xFFFFFFFF)
    return int(torch.multinomial(probs, 1, generator=gen).item())


def apply_host_sampling(out: Dict[str, Any], stash: Mapping[str, Any], *, force: bool = False, expect_rows: Optional[int] = None) -> Dict[str, Any]:
    """Fill ``accepted_tokens`` / ``accept_len`` from logits when a plain worker returned no sampled tokens.

    ``force=True`` (sync non-spec path with an active grammar mask / stochastic sampling) overrides tokens the
    worker already sampled greedily; ``expect_rows`` skips results whose logits are not one row per sequence.

    Applies the optional packed allow-mask (``logits_row_indices`` rows) and the per-row sampling params
    (greedy when ``do_sample`` is false / temperature <= 0, else CPU temperature / top-k / top-p) so the C++
    executor never needs its own sampler for the non-spec 1-graph path.
    """
    if not force and (P.SPEC2G_OUTPUT_ACCEPTED_TOKENS in out or P.OUTPUT_SAMPLED_TOKENS in out):
        return out
    logits = out[P.OUTPUT_LOGITS] if P.OUTPUT_LOGITS in out else (out["host_logits"] if "host_logits" in out else None)
    if logits is None or not torch.is_tensor(logits) or logits.ndim != 2:
        return out
    n_rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    if expect_rows is not None and n_rows != int(expect_rows):
        return out
    lg = logits.detach().float().clone()
    if P.SPEC2G_INPUT_PACKED_ALLOW_MASK in stash and stash[P.SPEC2G_INPUT_PACKED_ALLOW_MASK] is not None:
        masks = stash[P.SPEC2G_INPUT_PACKED_ALLOW_MASK]
        idx = stash[P.SPEC2G_INPUT_LOGITS_ROW_INDICES] if (P.SPEC2G_INPUT_LOGITS_ROW_INDICES in stash and stash[P.SPEC2G_INPUT_LOGITS_ROW_INDICES] is not None) else list(range(len(masks)))
        for r, words in zip(idx, masks):
            if 0 <= int(r) < n_rows:
                lg[int(r)] = lg[int(r)].masked_fill(~_unpack_allow_row(words, vocab), float("-inf"))
    sp = stash[P.SPEC2G_INPUT_SAMPLING_PARAMS] if (P.SPEC2G_INPUT_SAMPLING_PARAMS in stash and stash[P.SPEC2G_INPUT_SAMPLING_PARAMS] is not None) else {}

    def pick(key: str, i: int, default: Any) -> Any:
        return sp[key][i] if (key in sp and i < len(sp[key])) else default

    toks = [
        _sample_row(lg[i], float(pick("temperature", i, 1.0)), int(pick("top_k", i, 0)), float(pick("top_p", i, 1.0)), int(pick("prng_seed", i, 0)), bool(pick("do_sample", i, False)))
        for i in range(n_rows)
    ]
    out[P.SPEC2G_OUTPUT_ACCEPTED_TOKENS] = torch.tensor(toks, dtype=torch.int32).reshape(n_rows, 1)
    out[P.SPEC2G_OUTPUT_ACCEPT_LEN] = torch.ones((n_rows,), dtype=torch.int32)
    return out


def fetch_normal_wire(proxy: Any, rpc_handle: int, timeout_ms: Optional[int] = P.FETCH_TIMEOUT_MS_DEFAULT) -> Dict[str, Any]:
    """Fetch a normal forward handle and decode wire tensor tuples into contiguous PyTorch CPU tensors."""
    client = _resolve_client(proxy)
    tmo = P.FETCH_TIMEOUT_MS_DEFAULT if timeout_ms is None else int(timeout_ms)
    raw = (
        client.forward_fetch(int(rpc_handle), block=True, timeout_ms=tmo)
        if ("forward_fetch" in dir(client) and "__call__" in dir(client.forward_fetch))
        else client.send_request(P.METHOD_FORWARD_FETCH, P.make_forward_fetch_params(int(rpc_handle), block=True, timeout_ms=tmo))
    )
    out = _decode_step_dict(raw, default_is_spec=False, check_ready=f"forward_fetch handle {int(rpc_handle)}")
    pd = set(dir(proxy))
    if "_g1_host_stash" in pd and type(proxy._g1_host_stash) is dict and int(rpc_handle) in proxy._g1_host_stash:
        apply_host_sampling(out, proxy._g1_host_stash.pop(int(rpc_handle)))
    return out


def submit_graph2_wire(proxy: Any, payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize Graph 2 spec payload and submit via METHOD_SPEC_ACCEPT_AND_PROPOSE_SUBMIT."""
    client = _resolve_client(proxy)
    hid_hdl = int(payload[P.SPEC2G_INPUT_HIDDEN_HANDLE] if P.SPEC2G_INPUT_HIDDEN_HANDLE in payload else payload["hidden_handle"])
    lgt_raw = payload[P.SPEC2G_INPUT_LOGITS_HANDLE] if P.SPEC2G_INPUT_LOGITS_HANDLE in payload else (payload["logits_handle"] if "logits_handle" in payload else hid_hdl)
    wire: Dict[str, Any] = {
        P.SPEC2G_INPUT_HIDDEN_HANDLE: hid_hdl,
        P.SPEC2G_INPUT_LOGITS_HANDLE: hid_hdl if (lgt_raw is None or int(lgt_raw) < 0) else int(lgt_raw),
    }
    _normalize_spec_fields(payload, wire)
    ack = (
        client.dp_submit_graph2(wire, _dp_ctl(payload))
        if _is_dp_client(client)
        else client.spec_accept_and_propose_submit(wire)
        if ("spec_accept_and_propose_submit" in dir(client) and "__call__" in dir(client.spec_accept_and_propose_submit))
        else client.send_request(P.METHOD_SPEC_ACCEPT_AND_PROPOSE_SUBMIT, {"inputs": wire})
    )
    raw_rpc = ack["rpc_handle"] if (_is_mapping(ack) and "rpc_handle" in ack) else (ack["handle"] if _is_mapping(ack) else ack.handle)
    return {"rpc_handle": int(raw_rpc)}


def fetch_graph2_wire(proxy: Any, rpc_handle: int, timeout_ms: Optional[int] = P.FETCH_TIMEOUT_MS_DEFAULT) -> Dict[str, Any]:
    """Fetch Graph 2 speculative results and decode tensors/stream_errors cleanly."""
    client = _resolve_client(proxy)
    tmo = P.FETCH_TIMEOUT_MS_DEFAULT if timeout_ms is None else int(timeout_ms)
    raw = (
        client.spec_accept_and_propose_fetch(int(rpc_handle), block=True, timeout_ms=tmo)
        if ("spec_accept_and_propose_fetch" in dir(client) and "__call__" in dir(client.spec_accept_and_propose_fetch))
        else client.send_request(
            P.METHOD_SPEC_ACCEPT_AND_PROPOSE_FETCH,
            {P.FETCH_PARAM_HANDLE: int(rpc_handle), P.FETCH_PARAM_BLOCK: True, P.FETCH_PARAM_TIMEOUT_MS: tmo},
        )
    )
    out = _decode_step_dict(raw, default_is_spec=True, check_ready=f"spec_accept_and_propose_fetch handle {int(rpc_handle)}")
    if "stream_errors" not in out:
        out["stream_errors"] = []
    return out


def run_sync_fallback_wire(proxy: Any, payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Execute safe synchronous fallback directly via client.forward bypassing _client_forward gate."""
    client = _resolve_client(proxy)
    wire, _ = _normalize_graph1_inputs(payload["forward"] if ("forward" in payload and _is_mapping(payload["forward"])) else payload)
    _normalize_spec_fields(payload, wire)
    _copy_wire_fields(payload, wire, ((("is_spec", "has_allow_mask"), bool), (("sync_fallback_reason",), str)))
    if _is_dp_client(client):
        raw = client.dp_sync_fallback(wire, _dp_ctl(payload["forward"] if ("forward" in payload and _is_mapping(payload["forward"])) else payload))
    else:
        raw = client.forward(wire) if ("forward" in dir(client) and "__call__" in dir(client.forward)) else client.send_request(P.METHOD_FORWARD, {"inputs": wire})
    out = _decode_step_dict(raw, default_is_spec=bool(wire["is_spec"]) if "is_spec" in wire else False)
    if "dp_drain_first" in out and out["dp_drain_first"]:
        return out
    for dst_k, src_k in ((P.SPEC2G_OUTPUT_ACCEPTED_TOKENS, P.OUTPUT_SAMPLED_TOKENS), ("host_logits", P.OUTPUT_LOGITS), ("host_hidden_states", "hidden_states")):
        if dst_k not in out and src_k in out:
            out[dst_k] = out[src_k]
    is_spec = "is_spec" in out and bool(out["is_spec"])
    if not is_spec and ("has_allow_mask" in wire and wire["has_allow_mask"] or P.SPEC2G_INPUT_SAMPLING_PARAMS in wire):
        stash = {k: wire[k] for k in (P.SPEC2G_INPUT_SAMPLING_PARAMS, P.SPEC2G_INPUT_PACKED_ALLOW_MASK, P.SPEC2G_INPUT_LOGITS_ROW_INDICES) if k in wire}
        stochastic = P.SPEC2G_INPUT_SAMPLING_PARAMS in wire and any(wire[P.SPEC2G_INPUT_SAMPLING_PARAMS]["do_sample"] if "do_sample" in wire[P.SPEC2G_INPUT_SAMPLING_PARAMS] else [])
        if stochastic or P.SPEC2G_INPUT_PACKED_ALLOW_MASK in stash:
            apply_host_sampling(out, stash, force=True, expect_rows=int(wire["num_seqs"]) if "num_seqs" in wire else None)
    if P.SPEC2G_OUTPUT_ACCEPT_LEN not in out and P.SPEC2G_OUTPUT_ACCEPTED_TOKENS in out and not is_spec:
        acc = out[P.SPEC2G_OUTPUT_ACCEPTED_TOKENS]
        if torch.is_tensor(acc) and acc.ndim >= 1:
            out[P.SPEC2G_OUTPUT_ACCEPT_LEN] = torch.ones((int(acc.shape[0]),), dtype=torch.int32)
    return out


def reset_async_forward(proxy: Any) -> Dict[str, Any]:
    """Reset worker async FIFO & DeviceSpecStateCache via client.forward_reset()."""
    client = _resolve_client(proxy)
    ack = client.forward_reset() if ("forward_reset" in dir(client) and "__call__" in dir(client.forward_reset)) else client.send_request(P.METHOD_FORWARD_RESET)
    pd = set(dir(proxy))
    if "_dev_handles_by_rpc" in pd and type(proxy._dev_handles_by_rpc) is dict:
        proxy._dev_handles_by_rpc.clear()
    if "_last_device_hidden_handle" in pd:
        proxy._last_device_hidden_handle = None
    return dict(ack) if _is_mapping(ack) else ({} if ack is None else {"result": ack})
