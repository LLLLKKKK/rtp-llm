# -*- coding: utf-8 -*-
"""Stateless L1 validation, KV wire preflight, error formatting, and static runner loading helpers."""

from __future__ import annotations

from dataclasses import dataclass
import errno
import logging
from multiprocessing import shared_memory
import os
import pkgutil
import signal
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import protocol

LOGGER = logging.getLogger("rtp_llm.tpu.worker.server")

KV_COPY_SKIP_LOG_TAG = "kv copy mirror skipped"
_KV_READ_FRAME_OVERHEAD_SLACK = 64 * 1024
_TRANSIENT_ACCEPT_ERRNOS = frozenset({errno.ECONNABORTED, errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EINTR})
_NON_CALLABLE_BUILTINS = (type(None), bool, int, float, str, bytes, bytearray, list, tuple, dict, set, frozenset)
_PARENT_WATCHDOG_ENV = "TPU_WORKER_PARENT_WATCHDOG"
_PARENT_WATCHDOG_POLL_ENV = "TPU_WORKER_PARENT_WATCHDOG_POLL_S"
_DEFAULT_PARENT_WATCHDOG_POLL_S = 1.0
_PARENT_WATCHDOG_EXIT_GRACE_S = 3.0

_RUNNER_ALIAS_MAP: Dict[str, str] = {
    "pipeline": "rtp_llm.tpu.worker.multi_node_pipeline:PipelineCoordinatorRunner",
    "spmd": "rtp_llm.tpu.worker.multi_node_spmd:SpmdCoordinatorRunner",
    "qwen3": "rtp_llm.tpu.worker.models.qwen3:Qwen3Runner",
    "qwen35": "rtp_llm.tpu.worker.models.qwen35:Qwen35Runner",
    "qwen38": "rtp_llm.tpu.worker.models.qwen38:Qwen38Runner",
    "qwen4_vit": "rtp_llm.tpu.worker.vit.qwen4_vit_runner:Qwen4VitRunner",
    "kimi": "rtp_llm.tpu.worker.models.kimi:KimiRunner",
    "dsv41": "rtp_llm.tpu.worker.models.dsv41:Dsv41Runner",
    "dsv32": "rtp_llm.tpu.worker.models.dsv32:Dsv32Runner",
    "glm5": "rtp_llm.tpu.worker.models.glm5:Glm5Runner",
    "glm53": "rtp_llm.tpu.worker.models.glm53:Glm53Runner",
}


def resolve_runner_alias(spec: str) -> str:
    norm = spec.strip().lower()
    return spec if ":" in spec else (_RUNNER_ALIAS_MAP[norm] if norm in _RUNNER_ALIAS_MAP else spec)


def load_runner_class(spec: str) -> Any:
    resolved = resolve_runner_alias(spec)
    mod_name, _, cls_name = resolved.partition(":")
    if not mod_name or not cls_name:
        raise ValueError(f"--runner expects 'module:Class' or runner alias, got {spec!r}")
    return pkgutil.resolve_name(resolved)


def _resolve_runner_factory(spec: str) -> Callable[[Dict[str, Any]], Any]:
    runner_cls = load_runner_class(spec)
    return lambda config: runner_cls(config)


def _validate_int_list(value: Any, name: str) -> List[int]:
    if type(value) not in (list, tuple) or not value:
        raise TypeError(f"{name} must be a non-empty list[int], got {value!r}")
    out: List[int] = []
    for item in value:
        if type(item) is not int:
            raise TypeError(f"{name} item must be int, got {item!r}")
        out.append(item)
    return out


def _require_bytes(value: Any, label: str) -> bytes:
    if type(value) not in (bytes, bytearray, memoryview):
        raise TypeError(f"{label} must be bytes, got {type(value).__name__}")
    return bytes(value)


def _omit_result_keys(result: Dict[str, Any], *keys: str) -> Dict[str, Any]:
    omitted = {k: v for k, v in result.items() if k not in keys}
    omitted["omitted"] = True
    return omitted


def kv_copy_skipped_ack(runner_name: str, reason: str, source_blocks: Any) -> Dict[str, Any]:
    try:
        count = len(source_blocks) if source_blocks is not None else 0
    except TypeError:
        count = 0
    LOGGER.warning(
        "%s: %s: %s; pages=%d — COW/share copies NOT mirrored (grep '%s' to audit)",
        runner_name, KV_COPY_SKIP_LOG_TAG, reason, count, KV_COPY_SKIP_LOG_TAG,
    )
    return {"copied_blocks": count, "completed": True}


def _has_decode_rows(inputs: Dict[str, Any]) -> bool:
    seq_lens = inputs[protocol.INPUT_SEQ_LENS] if protocol.INPUT_SEQ_LENS in inputs else None
    if type(seq_lens) not in (list, tuple):
        return True
    raw_q = inputs[protocol.INPUT_Q_LENS] if protocol.INPUT_Q_LENS in inputs else None
    raw_cu = inputs[protocol.INPUT_CU_SEQLENS] if protocol.INPUT_CU_SEQLENS in inputs else None
    if raw_q is not None:
        if type(raw_q) not in (list, tuple) or len(raw_q) != len(seq_lens):
            return True
        q_lens = [int(q) for q in raw_q]
    elif type(raw_cu) in (list, tuple) and len(raw_cu) == len(seq_lens) + 1:
        q_lens = [int(raw_cu[i + 1]) - int(raw_cu[i]) for i in range(len(seq_lens))]
    else:
        return True
    return any(q <= 0 for q in q_lens) or any(q == 1 and int(s) > 0 for q, s in zip(q_lens, seq_lens))


def _apply_sync_debug_init(config: Dict[str, Any]) -> bool:
    raw = config[protocol.CFG_SYNC_DEBUG] if protocol.CFG_SYNC_DEBUG in config else False
    sync_debug = raw.strip().lower() in ("1", "true", "yes", "on") if type(raw) is str else bool(raw)
    if sync_debug:
        config[protocol.CFG_SYNC_DEBUG] = True
        config["async_max_in_flight"] = 1
        config["async_token_subst"] = False
        LOGGER.warning(
            "%s sync_debug=True active on WorkerServer: forcing async_max_in_flight=1, async_token_subst=False, allowing sync forward RPC",
            protocol.SYNC_DEBUG_LOG_PREFIX,
        )
        return True
    config.setdefault("async_max_in_flight", 2)
    config.setdefault("async_token_subst", True)
    return False


def _is_sync_disallowed(inputs: Dict[str, Any], *, runner_has_async: bool = False, sync_debug: bool = False) -> bool:
    if sync_debug:
        return False
    if ("dspark_phase" in inputs and inputs["dspark_phase"] is not None) or (
        protocol.INPUT_FIXED_STEP_ARGS in inputs and inputs[protocol.INPUT_FIXED_STEP_ARGS].dspark_phase
    ):
        return bool(runner_has_async)
    mode = inputs[protocol.INPUT_MODE] if protocol.INPUT_MODE in inputs else None
    if mode is None and protocol.INPUT_FIXED_STEP_ARGS in inputs:
        mode = inputs[protocol.INPUT_FIXED_STEP_ARGS].header.mode
    if runner_has_async and mode in (protocol.MODE_DECODE, protocol.MODE_MIXED, protocol.MODE_PREFILL):
        return True
    return (
        mode == protocol.MODE_DECODE
        or (mode is None and protocol.INPUT_TOKEN_IDS in inputs)
        or (mode == protocol.MODE_MIXED and _has_decode_rows(inputs))
    )


def _require_inputs_dict(params: Dict[str, Any], method: str) -> Dict[str, Any]:
    inputs = params["inputs"] if "inputs" in params else None
    if type(inputs) is not dict:
        raise protocol.WorkerRequestError(f"{method} requires a dict param 'inputs', got {type(inputs).__name__}")
    return inputs


def _call_runner_checked(fn: Callable[[Dict[str, Any]], Any], inputs: Dict[str, Any]) -> Any:
    try:
        return fn(inputs)
    except protocol.WorkerRequestError as exc:
        raise protocol.WorkerRemoteError(str(exc)) from exc


def _validate_hidden_result(result: Any, method: str) -> Dict[str, Any]:
    if type(result) is not dict:
        raise TypeError(f"runner.{method} must return dict result")
    skipped = bool(protocol.WIRE_HIDDEN_SKIPPED_KEY in result and result[protocol.WIRE_HIDDEN_SKIPPED_KEY])
    if "hidden_states" in result and result["hidden_states"] is not None:
        protocol.TensorPayload.from_wire(result["hidden_states"]).validate()
    elif not skipped:
        raise TypeError(f"runner.{method} must return {{'hidden_states': (bytes, dtype, shape)}}")
    for key in (protocol.OUTPUT_LOGITS, protocol.OUTPUT_SAMPLED_TOKENS, protocol.OUTPUT_SAMPLED_PROBS):
        if key in result and result[key] is not None:
            protocol.TensorPayload.from_wire(result[key]).validate()
    return result


def _parse_blocks_layers(params: Dict[str, Any]) -> Tuple[List[int], Optional[List[int]], Any]:
    blocks = _validate_int_list(params["blocks"] if "blocks" in params else None, "blocks")
    raw_layers = params["layers"] if "layers" in params else None
    layers = _validate_int_list(raw_layers, "layers") if raw_layers is not None else None
    return blocks, layers, (params["tag"] if "tag" in params else None)


def _parse_fetch_args(
    params: Dict[str, Any], method: str, *, min_handle: Optional[int] = None
) -> Tuple[int, bool, int, bool]:
    handle = params[protocol.FETCH_PARAM_HANDLE] if protocol.FETCH_PARAM_HANDLE in params else None
    block = params[protocol.FETCH_PARAM_BLOCK] if protocol.FETCH_PARAM_BLOCK in params else True
    timeout_ms = params[protocol.FETCH_PARAM_TIMEOUT_MS] if protocol.FETCH_PARAM_TIMEOUT_MS in params else protocol.FETCH_TIMEOUT_MS_DEFAULT
    probe_only = params["probe_only"] if "probe_only" in params else False
    if type(handle) is not int or (min_handle is not None and handle < min_handle):
        bound = f" >= {min_handle}" if min_handle is not None else ""
        raise protocol.WorkerRequestError(f"{method} requires int 'handle'{bound}, got {handle!r}")
    if type(block) is not bool:
        raise protocol.WorkerRequestError(f"{method} 'block' must be bool, got {block!r}")
    if type(timeout_ms) is not int or timeout_ms < 0:
        raise protocol.WorkerRequestError(f"{method} 'timeout_ms' must be int >= 0, got {timeout_ms!r}")
    if type(probe_only) is not bool:
        raise protocol.WorkerRequestError(f"{method} 'probe_only' must be bool, got {probe_only!r}")
    return handle, block, timeout_ms, probe_only


def _format_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:2048]


def _validate_names_and_shapes(names_and_shapes: Any) -> None:
    if type(names_and_shapes) is not list or not names_and_shapes:
        raise TypeError(f"names_and_shapes must be a non-empty list, got {type(names_and_shapes).__name__}")
    for item in names_and_shapes:
        if type(item) not in (tuple, list) or len(item) != 2:
            raise TypeError(f"names_and_shapes item must be (name, shape), got {item!r}")
        name, shape = item
        if type(name) is not str or not name:
            raise TypeError(f"weight name must be non-empty str, got {name!r}")
        if type(shape) is not list or not all(type(d) is int and d >= 0 for d in shape):
            raise TypeError(f"weight shape must be list[int], got {shape!r} for {name!r}")


def _is_transient_accept_error(exc: OSError) -> bool:
    return exc.errno is not None and exc.errno in _TRANSIENT_ACCEPT_ERRNOS


def _sync_kv_write_completion(runner: Any, layers: Optional[List[int]], tag: Any) -> None:
    from .server import RunnerBase

    if type(runner).kv_wait_ready is not RunnerBase.kv_wait_ready:
        if tag is not None and runner.accepts_kv_tag:
            runner.kv_wait_ready(layers, tag=tag)
        else:
            runner.kv_wait_ready(layers)
        return
    cache_layers = runner.kv_layers(tag=tag) if (tag is not None and runner.accepts_kv_tag) else None
    if cache_layers is None and runner.kv is not None:
        cache_layers = runner.kv.layers
    if cache_layers is None:
        cache_layers = runner.kv_layers()
    if cache_layers is None:
        runner.kv_wait_ready(layers, tag=tag)
        return
    selected = layers if layers is not None else (cache_layers.keys() if type(cache_layers) is dict else range(len(cache_layers)))
    for layer in selected:
        cache_layers[layer].block_until_ready()


def _preflight_kv_read_frame_size(
    runner: Any, blocks: List[int], layers: Optional[List[int]], tag: Optional[str] = None
) -> None:
    if not blocks or runner.kv is None:
        return
    norm_tag = tag.strip() if type(tag) is str else ""
    parts = norm_tag.split("@") if norm_tag else [""]
    tp_div = 1
    for seg in parts[1:]:
        if seg.startswith("tp="):
            _, _, denom = seg[3:].partition("/")
            if denom.isdigit() and int(denom) > 0:
                tp_div = int(denom)
    try:
        total_layers, raw_block_nbytes = runner.kv_preflight_geometry(norm_tag or None)
    except Exception:  # noqa: BLE001
        return
    layer_count = len(layers) if layers is not None else total_layers
    if type(layer_count) is not int or layer_count <= 0 or type(raw_block_nbytes) is not int or raw_block_nbytes <= 0:
        return
    per_rank = max(1, raw_block_nbytes // tp_div) if tp_div > 1 else raw_block_nbytes
    expected = len(blocks) * layer_count * per_rank
    limit = protocol.MAX_FRAME_BYTES - _KV_READ_FRAME_OVERHEAD_SLACK
    if expected > limit:
        raise protocol.WorkerRequestError(
            f"kv_read response would exceed the frame limit: {expected}B ({len(blocks)}x{layer_count}x{per_rank}) > {limit}; split the call"
        )


def _publish_kernel_gate_config(config: Dict[str, Any]) -> None:
    combine = config["gmm_combine"] if "gmm_combine" in config else None
    single_sort = config["gmm_single_sort"] if "gmm_single_sort" in config else None
    counting_sort = config["gmm_counting_sort"] if "gmm_counting_sort" in config else None
    if combine is not None or single_sort is not None or counting_sort is not None:
        from rtp_llm.tpu.worker.kernels.gmm import combine_dispatch
        combine_dispatch.configure(combine=combine, single_sort=single_sort, counting_sort=counting_sort)
    if "gmm_disable_multi_core" in config and config["gmm_disable_multi_core"] is not None:
        from rtp_llm.tpu.worker.kernels.gmm import tokamax_adapter
        tokamax_adapter.configure(disable_multi_core=config["gmm_disable_multi_core"])
    if "router_topk_weights_f32" in config and config["router_topk_weights_f32"] is not None:
        from rtp_llm.tpu.worker.kernels import router as router_pkg
        router_pkg.configure(topk_weights_f32=config["router_topk_weights_f32"])
    shard_cfg: Dict[str, Any] = {}
    for cfg_key, arg_name in (
        ("shard_cache_dir", "cache_dir"), ("shard_cache_bytes", "max_bytes"),
        ("shard_cache_min_free_bytes", "min_free_bytes"), ("peer_shard_base_urls", "peer_base_urls"),
        ("allow_shm_shard_cache", "allow_shm"), ("shard_lru_port", "serve_port"),
        ("ple_allow_lru", "ple_allow_lru"), ("ple_pin_lru", "ple_pin"),
        ("trunk_allow_lru", "trunk_allow_lru"), ("trunk_allow_lru_write", "trunk_allow_lru_write"),
    ):
        if cfg_key in config and config[cfg_key] is not None:
            shard_cfg[arg_name] = config[cfg_key]
    if shard_cfg:
        from rtp_llm.tpu.worker.weights import remote_cache as _rc
        _rc.configure_shard_cache(**shard_cfg)
        if "serve_port" in shard_cfg:
            _rc.maybe_start_shard_lru_server()


def _pf() -> Any:
    from .. import protocol_fixed  # deferred: L1 module-init stays stdlib + protocol
    return protocol_fixed


@dataclass
class AttachedFixedRing:
    """L1 worker-side attached POSIX SharedMemory ring handle for one epoch."""

    spec: Any
    shm: Optional[shared_memory.SharedMemory]

    def slot_memoryview(self, slot_idx: int) -> memoryview:
        if self.shm is None:
            raise protocol.WorkerRequestError(f"fixed ring epoch {self.spec.epoch} has no attached SharedMemory")
        if not 0 <= slot_idx < self.spec.ring_depth:
            raise protocol.WorkerRequestError(f"fixed ring slot_idx={slot_idx} out of range [0, {self.spec.ring_depth})")
        start = int(slot_idx) * int(self.spec.slot_bytes)
        return memoryview(self.shm.buf)[start : start + int(self.spec.slot_bytes)]

    def close(self) -> None:
        shm, self.shm = self.shm, None
        if shm is not None:
            try:
                shm.close()
            except Exception:  # noqa: BLE001
                pass


def attach_fixed_ring(spec: Any, rings: Dict[int, AttachedFixedRing], *, force_tcp: bool = False) -> Tuple[bool, str]:
    """Attach POSIX SharedMemory for ``spec`` (create=False) or preserve ``spec`` for TCP fallback."""
    old = rings[spec.epoch] if spec.epoch in rings else None
    if not force_tcp and old is not None and old.shm is not None and old.spec == spec:
        return True, "already_attached"

    def _record(shm_obj: Optional[shared_memory.SharedMemory], ready: bool, reason: str) -> Tuple[bool, str]:
        if old is not None:
            old.close()
        rings[spec.epoch] = AttachedFixedRing(spec=spec, shm=shm_obj)
        cutoff = int(spec.epoch) - max(8, int(spec.ring_depth))
        for ep in [k for k in rings if k < cutoff]:
            rings.pop(ep).close()
        return ready, reason

    if force_tcp:
        return _record(None, False, "force_tcp")
    try:
        shm = shared_memory.SharedMemory(name=spec.shm_name, create=False)
    except OSError:
        return _record(None, False, "shm_unavailable")
    if int(shm.size) < int(spec.total_bytes):
        try:
            shm.close()
        except Exception:  # noqa: BLE001
            pass
        return _record(None, False, "shm_size_mismatch")
    return _record(shm, True, "attached")


def close_fixed_rings(rings: Dict[int, AttachedFixedRing]) -> None:
    for ep in list(rings):
        rings.pop(ep).close()


def _read_ints(buf: memoryview, byte_off: int, count: int, fmt: str = "i", width: int = 4) -> List[int]:
    if count <= 0:
        return []
    sl = buf[byte_off : byte_off + count * width]
    iv = sl.cast(fmt)
    try:
        return list(iv)
    finally:
        iv.release()
        sl.release()


def _decode_fixed_step_raw(wire: Any, rings: Dict[int, AttachedFixedRing]) -> Dict[str, Any]:
    hdr = wire.header
    s_n, t_n, g_n, w_n = hdr.num_seqs, hdr.total_tokens, hdr.active_groups, hdr.active_block_width
    mvs: List[memoryview] = []
    try:
        if wire.tcp_frame is not None:
            tf = _pf().unpack_tcp_step_frame(wire.tcp_frame)
            if tf.header != hdr:
                raise protocol.WorkerRequestError("tcp_frame header mismatch with FixedStepWireParams.header")
            raw_mvs = tuple(memoryview(b) for b in (
                tf.token_ids_bytes, tf.positions_bytes, tf.seq_lens_bytes, tf.q_lens_bytes, tf.cu_seqlens_bytes,
                tf.request_ids_bytes, tf.block_tables_bytes, tf.mtp_draft_blocks_bytes, tf.mtp_draft_kv_lens_bytes,
                tf.mtp_accepted_tokens_bytes, tf.mtp_accepted_lens_bytes,
            ))
            mvs.extend(raw_mvs)
            mv_tok, mv_pos, mv_seq, mv_q, mv_cu, mv_rid, mv_bt, mv_dbt, mv_dkv, mv_acc, mv_al = raw_mvs
            offs = (0,) * 11
            pos_stride, bt_g_stride, bt_r_stride = t_n * 4, s_n * w_n * 4, w_n * 4
            wd_n, dbt_stride, k_n, acc_stride = tf.mtp_draft_width, tf.mtp_draft_width * 4, tf.mtp_steps, tf.mtp_steps * 4
            has_dkv, has_al = len(tf.mtp_draft_kv_lens_bytes) >= s_n * 4, len(tf.mtp_accepted_lens_bytes) >= s_n * 4
        else:
            ring = rings[hdr.epoch] if hdr.epoch in rings else None
            if ring is None or ring.shm is None:
                raise protocol.WorkerRequestError(f"missing attached SHM ring for epoch={hdr.epoch}; call init_fixed_ring before step")
            sp = ring.spec
            if s_n > sp.max_seqs or t_n > sp.max_tokens or g_n > sp.max_groups or w_n > sp.max_blocks_per_seq:
                raise protocol.WorkerRequestError(f"fixed step header exceeds ring epoch={hdr.epoch} bounds")
            slot_mv = ring.slot_memoryview(hdr.slot_idx)
            mvs.append(slot_mv)
            mv_tok = mv_pos = mv_seq = mv_q = mv_cu = mv_rid = mv_bt = mv_dbt = mv_dkv = mv_acc = mv_al = slot_mv
            offs = (
                sp.off_token_ids, sp.off_positions, sp.off_seq_lens, sp.off_q_lens, sp.off_cu_seqlens,
                sp.off_request_ids, sp.off_block_tables, sp.off_mtp_draft_blocks, sp.off_mtp_draft_kv_lens,
                sp.off_mtp_accepted_tokens, sp.off_mtp_accepted_lens,
            )
            pos_stride, bt_g_stride, bt_r_stride = sp.max_tokens * 4, sp.max_seqs * sp.max_blocks_per_seq * 4, sp.max_blocks_per_seq * 4
            wd_n = (min(sp.max_mtp_draft_blocks, w_n) if w_n > 0 else sp.max_mtp_draft_blocks) if sp.max_mtp_draft_blocks > 0 else 0
            dbt_stride, k_n, acc_stride, has_dkv, has_al = sp.max_mtp_draft_blocks * 4, sp.max_mtp_steps, sp.max_mtp_steps * 4, sp.max_seqs > 0, sp.max_mtp_steps > 0

        tok_ids, seq_lens, q_lens = _read_ints(mv_tok, offs[0], t_n), _read_ints(mv_seq, offs[2], s_n), _read_ints(mv_q, offs[3], s_n)
        cu_seqlens, raw_rids = _read_ints(mv_cu, offs[4], s_n + 1), _read_ints(mv_rid, offs[5], s_n, "q", 8)
        if hdr.position_ndim == 1:
            positions, mrope = _read_ints(mv_pos, offs[1], t_n), None
        else:
            mrope = [_read_ints(mv_pos, offs[1] + r * pos_stride, t_n) for r in range(3)]
            pos_1d = [int(seq_lens[si]) + off for si in range(s_n) for off in range(max(0, int(q_lens[si])))]
            positions = pos_1d if len(pos_1d) == t_n else mrope[0]
        bt_groups = [[_read_ints(mv_bt, offs[6] + gi * bt_g_stride + si * bt_r_stride, w_n) for si in range(s_n)] for gi in range(g_n)]
        mtp_draft_blocks = [_read_ints(mv_dbt, offs[7] + si * dbt_stride, wd_n) for si in range(s_n)] if wd_n > 0 else [[] for _ in range(s_n)]
        mtp_draft_kv_lens = _read_ints(mv_dkv, offs[8], s_n) if has_dkv else []
        mtp_accepted_lens = _read_ints(mv_al, offs[10], s_n) if has_al else []
        mtp_accepted_tokens = [_read_ints(mv_acc, offs[9] + si * acc_stride, mtp_accepted_lens[si]) for si in range(s_n)] if (k_n > 0 and len(mtp_accepted_lens) == s_n) else []
    finally:
        for mv in mvs:
            mv.release()
    return {
        "tok_ids": tok_ids, "positions": positions, "mrope": mrope, "seq_lens": seq_lens, "q_lens": q_lens,
        "cu_seqlens": cu_seqlens, "raw_rids": raw_rids, "bt_groups": bt_groups, "mtp_draft_blocks": mtp_draft_blocks,
        "mtp_draft_kv_lens": mtp_draft_kv_lens, "mtp_accepted_lens": mtp_accepted_lens, "mtp_accepted_tokens": mtp_accepted_tokens,
    }


def _decode_fixed_step_inputs(
    wire: Any, rings: Dict[int, AttachedFixedRing],
    *, supports_fixed_step: bool = False, is_mtp_commit: bool = False,
) -> Dict[str, Any]:
    hdr = wire.header
    skip_w = wire.skip_wire_hidden or hdr.skip_wire_hiddens
    if supports_fixed_step:
        out: Dict[str, Any] = {protocol.INPUT_FIXED_STEP_ARGS: wire, protocol.INPUT_FIXED_STEP_HEADER: hdr, protocol.INPUT_MODE: hdr.mode}
        if hdr.epoch in rings:
            out[protocol.INPUT_FIXED_STEP_SPEC] = rings[hdr.epoch].spec
        if wire.dspark_phase:
            out["dspark_phase"] = wire.dspark_phase
        if wire.seed_hiddens_handle is not None:
            out[protocol.MTP_INPUT_SEED_HIDDENS_HANDLE] = wire.seed_hiddens_handle
        if wire.paired_hiddens_handle is not None:
            out[protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE] = wire.paired_hiddens_handle
            if wire.paired_hidden_rows:
                out[protocol.MTP_INPUT_PAIRED_HIDDEN_ROWS] = list(wire.paired_hidden_rows)
        if wire.client_window > 0:
            out[protocol.INPUT_CLIENT_WINDOW] = wire.client_window
        if wire.cache_device_hidden:
            out[protocol.INPUT_CACHE_DEVICE_HIDDEN] = True
        if skip_w:
            out[protocol.INPUT_SKIP_WIRE_HIDDEN] = True
        if wire.compute_lm_head:
            out[protocol.INPUT_COMPUTE_LM_HEAD] = True
        if wire.return_sampled_tokens:
            out[protocol.INPUT_RETURN_SAMPLED_TOKENS] = True
        if wire.need_all_logits:
            out[protocol.INPUT_NEED_ALL_LOGITS] = True
        if wire.is_partial_batch:
            out["is_partial_batch"] = True
        if wire.skip_greedy:
            out["skip_greedy"] = True
        if wire.last_only_rows:
            out["last_only_rows"] = True
        return out

    raw = _decode_fixed_step_raw(wire, rings)
    bt_groups, tags = raw["bt_groups"], wire.group_tags
    cbt = {(tags[gi] if gi < len(tags) else f"group_{gi}"): bt_groups[gi] for gi in range(1, len(bt_groups))}
    if is_mtp_commit:
        out = {
            protocol.MTP_INPUT_ACCEPTED_TOKENS: raw["mtp_accepted_tokens"],
            protocol.MTP_INPUT_PAIRED_HIDDEN_LENS: raw["mtp_accepted_lens"] or raw["q_lens"],
            protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: raw["mtp_draft_blocks"],
            protocol.MTP_INPUT_DRAFT_KV_LENS: raw["mtp_draft_kv_lens"] or raw["seq_lens"],
        }
        hdl_key, wire_key, skip_key = protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE, protocol.MTP_INPUT_PAIRED_HIDDENS, protocol.MTP_INPUT_SKIP_WIRE_HIDDENS
        hdl = wire.paired_hiddens_handle
    else:
        out = {
            protocol.INPUT_TOKEN_IDS: raw["tok_ids"], protocol.INPUT_POSITIONS: raw["positions"],
            protocol.INPUT_BLOCK_TABLES: bt_groups[0] if bt_groups else [[] for _ in range(hdr.num_seqs)],
            protocol.INPUT_SEQ_LENS: raw["seq_lens"], protocol.INPUT_CU_SEQLENS: raw["cu_seqlens"],
            protocol.INPUT_Q_LENS: raw["q_lens"], protocol.INPUT_MODE: hdr.mode, "is_last_step": False,
        }
        if raw["mrope"] is not None:
            out[protocol.INPUT_MROPE_POSITIONS] = raw["mrope"]
        if hdr.is_target_verify:
            out[protocol.INPUT_IS_TARGET_VERIFY] = True
        if any(r >= 0 for r in raw["raw_rids"]):
            out["request_ids"] = [r if r >= 0 else None for r in raw["raw_rids"]]
        if wire.dspark_phase:
            out["dspark_phase"] = wire.dspark_phase
        if wire.mm_extra_input:
            out[protocol.INPUT_MM_EXTRA_INPUT] = [list(row) for row in wire.mm_extra_input]
        if wire.text_tokens_mask:
            out[protocol.INPUT_TEXT_TOKENS_MASK] = list(wire.text_tokens_mask)
        if hdr.capture_aux_hidden:
            out[protocol.INPUT_CAPTURE_AUX_HIDDEN] = True
        if wire.cache_device_hidden:
            out[protocol.INPUT_CACHE_DEVICE_HIDDEN] = True
        if wire.last_token_only:
            out[protocol.INPUT_LAST_TOKEN_ONLY] = True
        if wire.compute_lm_head:
            out[protocol.INPUT_COMPUTE_LM_HEAD] = True
        if wire.return_sampled_tokens:
            out[protocol.INPUT_RETURN_SAMPLED_TOKENS] = True
        if wire.need_all_logits:
            out[protocol.INPUT_NEED_ALL_LOGITS] = True
        if wire.is_partial_batch:
            out["is_partial_batch"] = True
        if wire.client_window > 0:
            out[protocol.INPUT_CLIENT_WINDOW] = wire.client_window
        hdl_key, wire_key, skip_key = protocol.MTP_INPUT_SEED_HIDDENS_HANDLE, protocol.MTP_INPUT_SEED_HIDDENS, protocol.INPUT_SKIP_WIRE_HIDDEN
        hdl = wire.seed_hiddens_handle

    if hdl is not None:
        out[hdl_key] = hdl
        if is_mtp_commit and wire.paired_hidden_rows:
            out[protocol.MTP_INPUT_PAIRED_HIDDEN_ROWS] = list(wire.paired_hidden_rows)
    elif wire.hiddens_wire is not None:
        out[wire_key] = (wire.hiddens_wire[0], wire.hiddens_wire[1], list(wire.hiddens_wire[2]))
    if skip_w:
        out[skip_key] = True
    if cbt:
        out[protocol.INPUT_CACHE_BLOCK_TABLES] = cbt
    if wire.mm_features:
        out[protocol.INPUT_MM_FEATURES] = [(b, dt, list(sh)) for b, dt, sh in wire.mm_features]
        out[protocol.INPUT_MM_FEATURE_LOCS] = list(wire.mm_feature_locs)
    if wire.skip_greedy:
        out["skip_greedy"] = True
    if wire.last_only_rows:
        out["last_only_rows"] = True
    return out


def _decode_kv_copy_mapping_bytes(hdr: Any) -> Tuple[List[int], List[int]]:
    if hdr.num_ops == 0:
        return [], []
    if len(hdr.mapping_bytes) != hdr.num_ops * 12:
        raise protocol.WorkerRequestError(f"kv_copy_header mapping_bytes len {len(hdr.mapping_bytes)} != {hdr.num_ops * 12}")
    mv = memoryview(hdr.mapping_bytes)
    try:
        flat = _read_ints(mv, 0, hdr.num_ops * 3)
    finally:
        mv.release()
    src, dst = flat[1::3], flat[2::3]
    if len(set(dst)) != len(dst):
        raise ValueError("KV copy target pages must be unique")
    return src, dst


def _decode_kv_transfer_ref_ids(ref: Any) -> Tuple[List[int], Optional[List[int]], Optional[str]]:
    if ref.num_blocks > 0 and len(ref.block_ids_i32) != ref.num_blocks * 4:
        raise protocol.WorkerRequestError(f"kv_transfer block_ids_i32 len {len(ref.block_ids_i32)} != {ref.num_blocks * 4}")
    if ref.num_blocks > 0:
        mv = memoryview(ref.block_ids_i32)
        try:
            blocks = _read_ints(mv, 0, ref.num_blocks)
        finally:
            mv.release()
    else:
        blocks = []
    return blocks, (list(ref.layer_ids) if ref.layer_ids else None), (ref.group_tag or None)


def _resolve_inputs_or_fixed(
    params: Dict[str, Any], method: str, runner: Any, rings: Dict[int, AttachedFixedRing], *, is_mtp_commit: bool = False
) -> Tuple[Dict[str, Any], bool]:
    wire = params[protocol.INPUT_FIXED_STEP_ARGS] if protocol.INPUT_FIXED_STEP_ARGS in params else None
    if wire is None:
        raw = _require_inputs_dict(params, method)
        if protocol.INPUT_FIXED_STEP_ARGS not in raw:
            return raw, False
        wire = raw[protocol.INPUT_FIXED_STEP_ARGS]
    if type(wire) is not _pf().FixedStepWireParams:
        raise protocol.WorkerRequestError(f"{method} fixed step args must be FixedStepWireParams, got {type(wire).__name__}")
    return _decode_fixed_step_inputs(wire, rings, supports_fixed_step=bool(runner.supports_fixed_step), is_mtp_commit=is_mtp_commit), bool(wire.omit_outputs)


def _parse_kv_transfer_ref(params: Dict[str, Any], method: str) -> Any:
    rpc_args = params[protocol.INPUT_KV_TRANSFER_REF]
    if type(rpc_args) is not _pf().KvTransferRpcArgs:
        raise protocol.WorkerRequestError(f"{method} invalid ref type {type(rpc_args).__name__}")
    if rpc_args.ref.num_blocks <= 0:
        raise protocol.WorkerRequestError(f"blocks must be non-empty, got num_blocks={rpc_args.ref.num_blocks}")
    return rpc_args


def _validate_unique_layers(raw: Any) -> Optional[List[int]]:
    if raw is None or (type(raw) is tuple and not raw):
        return None
    layers = _validate_int_list(list(raw) if type(raw) is tuple else raw, "layers")
    if len(set(layers)) != len(layers):
        raise ValueError("KV copy layers must be nonempty and unique")
    return layers


def _watchdog_disabled() -> bool:
    raw = (os.environ[_PARENT_WATCHDOG_ENV] if _PARENT_WATCHDOG_ENV in os.environ else "").strip().lower()
    return raw in ("0", "false", "no", "off")


def _resolve_watchdog_poll_s(poll_interval_s: Optional[float]) -> float:
    if poll_interval_s is not None:
        return max(0.05, float(poll_interval_s))
    raw = (os.environ[_PARENT_WATCHDOG_POLL_ENV] if _PARENT_WATCHDOG_POLL_ENV in os.environ else "").strip()
    if raw:
        try:
            return max(0.05, float(raw))
        except ValueError:
            LOGGER.warning("invalid %s=%r; using default %.1fs", _PARENT_WATCHDOG_POLL_ENV, raw, _DEFAULT_PARENT_WATCHDOG_POLL_S)
    return _DEFAULT_PARENT_WATCHDOG_POLL_S


def _start_parent_watchdog(
    *,
    initial_ppid: Optional[int] = None,
    poll_interval_s: Optional[float] = None,
    exit_grace_s: float = _PARENT_WATCHDOG_EXIT_GRACE_S,
    on_parent_exit: Optional[Callable[[], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Optional[threading.Thread]:
    """Start daemon parent-PID watchdog so reparented workers release TPU FDs instead of orphaning."""
    if _watchdog_disabled():
        return None
    ppid0 = os.getppid() if initial_ppid is None else int(initial_ppid)
    if ppid0 <= 1:
        return None
    poll_s = _resolve_watchdog_poll_s(poll_interval_s)
    grace_s = max(0.1, float(exit_grace_s))
    stop = stop_event if stop_event is not None else threading.Event()

    def _watch() -> None:
        while not stop.wait(poll_s):
            cur_ppid = os.getppid()
            if cur_ppid == ppid0:
                continue
            LOGGER.warning(
                "parent process exited (initial_ppid=%d, current_ppid=%d); stopping TPU worker pid=%d",
                ppid0, cur_ppid, os.getpid(),
            )
            if on_parent_exit is not None:
                try:
                    on_parent_exit()
                except Exception:  # noqa: BLE001
                    LOGGER.exception("parent watchdog shutdown callback failed")
            try:
                os.kill(os.getpid(), signal.SIGTERM)
            except OSError:
                pass
            if stop.wait(grace_s):
                return
            LOGGER.error(
                "TPU worker pid=%d still alive %.2fs after parent exit; forcing os._exit(0)",
                os.getpid(), grace_s,
            )
            os._exit(0)

    th = threading.Thread(target=_watch, name="tpu-worker-parent-watchdog", daemon=True)
    th.start()
    return th


def _validate_and_load_weight_chunk(runner: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    name = params["name"] if "name" in params else None
    raw_bytes = params["tensor_bytes"] if "tensor_bytes" in params else None
    dtype = params["dtype"] if "dtype" in params else None
    shape = params["shape"] if "shape" in params else None
    if type(name) is not str or not name:
        raise TypeError(f"load_weight_chunk requires non-empty str 'name', got {name!r}")
    tensor_bytes = _require_bytes(raw_bytes, "load_weight_chunk 'tensor_bytes'")
    if type(dtype) is not str or not dtype:
        raise TypeError(f"load_weight_chunk requires non-empty str 'dtype', got {dtype!r}")
    if type(shape) is not list or not all(type(d) is int and d >= 0 for d in shape):
        raise TypeError(f"load_weight_chunk 'shape' must be list[int], got {shape!r}")
    if len(tensor_bytes) > protocol.MAX_WEIGHT_CHUNK_BYTES:
        raise ValueError(f"weight chunk {name!r} ({len(tensor_bytes)}B) exceeds {protocol.MAX_WEIGHT_CHUNK_BYTES}")
    if dtype in protocol.DTYPE_ITEMSIZE:
        itemsize = protocol.DTYPE_ITEMSIZE[dtype]
        num_el = 1
        for d in shape:
            num_el *= d
        if len(tensor_bytes) != num_el * itemsize:
            raise ValueError(f"weight chunk {name!r} size mismatch: {len(tensor_bytes)}B vs {shape} {dtype}")
    runner.load_weight_chunk(name, tensor_bytes, dtype, shape)
    return {"name": name, "received_bytes": len(tensor_bytes)}


def _handle_init_fixed_ring(params: Dict[str, Any], rings: Dict[int, AttachedFixedRing], runner: Any) -> Dict[str, Any]:
    pf = _pf()
    raw = params[protocol.INPUT_FIXED_STEP_SPEC] if protocol.INPUT_FIXED_STEP_SPEC in params else None
    if type(raw) is pf.FixedInitRingArgs:
        spec, force_tcp = raw.spec, raw.force_tcp
    elif type(raw) is pf.FixedStepBufferSpec:
        spec, force_tcp = raw, bool("force_tcp" in params and params["force_tcp"])
    else:
        raise protocol.WorkerRequestError(f"init_fixed_ring requires FixedInitRingArgs or FixedStepBufferSpec, got {type(raw).__name__}")
    shm_ready, reason = attach_fixed_ring(spec, rings, force_tcp=force_tcp)
    if shm_ready and runner is not None:
        runner.init_fixed_ring(spec)
    return {"shm_ready": shm_ready, "epoch": spec.epoch, "ring_depth": spec.ring_depth, "reason": reason}


def _build_mtp_propose_from_commit(c_res: Dict[str, Any], resolved: Dict[str, Any], rings: Dict[int, AttachedFixedRing]) -> Dict[str, Any]:
    if protocol.INPUT_FIXED_STEP_HEADER in resolved:
        hdr, wire = resolved[protocol.INPUT_FIXED_STEP_HEADER], resolved[protocol.INPUT_FIXED_STEP_ARGS]
        raw = _decode_fixed_step_raw(wire, rings)
        acc_lens = raw["mtp_accepted_lens"] or raw["q_lens"]
        dkv = raw["mtp_draft_kv_lens"] or raw["seq_lens"]
        kv_after = [int(dkv[i]) + int(acc_lens[i]) for i in range(int(hdr.num_seqs))]
        return {
            protocol.MTP_INPUT_SEED_TOKENS: list(c_res["first_proposal"]),
            protocol.MTP_INPUT_SEED_HIDDENS: c_res["last_hidden"],
            protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: raw["mtp_draft_blocks"],
            protocol.MTP_INPUT_DRAFT_KV_LENS: kv_after,
            protocol.MTP_INPUT_NUM_TOKENS: int(wire.mtp_num_tokens or hdr.total_tokens),
        }
    acc = resolved[protocol.MTP_INPUT_ACCEPTED_TOKENS]
    kv_after_commit = [int(resolved[protocol.MTP_INPUT_DRAFT_KV_LENS][i]) + len(acc[i]) for i in range(len(acc))]
    return {
        protocol.MTP_INPUT_SEED_TOKENS: list(c_res["first_proposal"]),
        protocol.MTP_INPUT_SEED_HIDDENS: c_res["last_hidden"],
        protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: resolved[protocol.MTP_INPUT_DRAFT_BLOCK_TABLES],
        protocol.MTP_INPUT_DRAFT_KV_LENS: kv_after_commit,
        protocol.MTP_INPUT_NUM_TOKENS: int(resolved[protocol.MTP_INPUT_NUM_TOKENS]),
    }


def _handle_kv_read(runner: Any, params: Dict[str, Any]) -> bytes:
    if protocol.INPUT_KV_TRANSFER_REF in params:
        ref = _parse_kv_transfer_ref(params, "kv_read").ref
        if runner.supports_fixed_kv_transfer:
            return _require_bytes(runner.kv_read_fixed(ref), "runner.kv_read_fixed return")
        blocks, layers, tag = _decode_kv_transfer_ref_ids(ref)
    else:
        blocks, layers, tag = _parse_blocks_layers(params)
    _preflight_kv_read_frame_size(runner, blocks, layers, tag=tag)
    payload = runner.kv_read(blocks, layers, tag=tag) if (tag is not None and runner.accepts_kv_tag) else runner.kv_read(blocks, layers)
    return _require_bytes(payload, "runner.kv_read return")


def _handle_kv_copy(runner: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    if protocol.INPUT_KV_COPY_HEADER in params:
        hdr = params[protocol.INPUT_KV_COPY_HEADER]
        if type(hdr) is not _pf().KvCopyBatchHeader:
            raise protocol.WorkerRequestError(f"kv_copy invalid header type {type(hdr).__name__}")
        layers = _validate_unique_layers(params[protocol.INPUT_KV_COPY_LAYERS] if protocol.INPUT_KV_COPY_LAYERS in params else None)
        if runner.supports_fixed_kv_copy:
            result, expected = runner.copy_blocks_fixed(hdr, layers), hdr.num_ops
        else:
            source, target = _decode_kv_copy_mapping_bytes(hdr)
            result, expected = runner.copy_blocks(source, target, layers), len(source)
    else:
        source = _validate_int_list(params["source_blocks"] if "source_blocks" in params else None, "source_blocks")
        target = _validate_int_list(params["target_blocks"] if "target_blocks" in params else None, "target_blocks")
        if len(source) != len(target) or len(set(target)) != len(target):
            raise ValueError("KV copy requires equal lengths and unique target pages")
        layers = _validate_unique_layers(params["layers"] if "layers" in params else None)
        result, expected = runner.copy_blocks(source, target, layers), len(source)
    if type(result) is not dict or ("copied_blocks" not in result or result["copied_blocks"] != expected) or ("completed" not in result or result["completed"] is not True):
        raise RuntimeError("runner did not acknowledge completed KV copy")
    return result


def _handle_dma_stage_pull(runner: Any, params: Dict[str, Any]) -> Any:
    tag = params.get("tag")
    if type(tag) is not str or not tag.strip():
        raise TypeError(f"dma_stage_pull requires non-empty str 'tag', got {tag!r}")
    blocks = _validate_int_list(params.get("blocks"), "blocks")
    raw_layers = params.get("layers")
    layers = _validate_int_list(raw_layers, "layers") if raw_layers is not None else None
    raw_rid = params.get("request_id")
    raw_ddl = params.get("deadline_ms")
    rid = 0 if raw_rid is None else int(raw_rid)
    ddl = 30000 if raw_ddl is None else int(raw_ddl)
    return runner.dma_stage_pull(rid, tag.strip(), blocks, layers, deadline_ms=ddl)


def _handle_dma_exec_pull(runner: Any, params: Dict[str, Any]) -> Any:
    ticket = params.get("ticket")
    if type(ticket) is not protocol.DmaTransferTicket:
        raise TypeError(f"dma_exec_pull requires DmaTransferTicket, got {type(ticket).__name__}")
    dst_blocks = _validate_int_list(params.get("dst_blocks"), "dst_blocks")
    return runner.dma_exec_pull(ticket, dst_blocks)


def _handle_dma_cancel_pull(runner: Any, params: Dict[str, Any]) -> Any:
    uid = params.get("uuid")
    if type(uid) is not int or uid < 0:
        raise TypeError(f"dma_cancel_pull requires non-negative int 'uuid', got {uid!r}")
    return runner.dma_cancel_pull(uid)


def _handle_spec_2graph_submit(runner: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    inputs = _require_inputs_dict(params, protocol.METHOD_SPEC_ACCEPT_AND_PROPOSE_SUBMIT)
    return runner.spec_accept_and_propose_submit(inputs)


def _handle_spec_2graph_fetch(runner: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    hdl, blk, tmo, _probe = _parse_fetch_args(params, protocol.METHOD_SPEC_ACCEPT_AND_PROPOSE_FETCH, min_handle=0)
    return runner.spec_accept_and_propose_fetch(hdl, block=blk, timeout_ms=tmo)
