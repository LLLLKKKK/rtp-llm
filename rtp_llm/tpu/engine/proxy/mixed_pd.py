# -*- coding: utf-8 -*-
"""Engine-side forward payload assembly, dispatch, and mixed prefill+decode helpers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import logging

import torch

from ...protocol import (
    DEVICE_HIDDEN_HANDLE_KEY, INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_COMPUTE_LM_HEAD, INPUT_CU_SEQLENS, INPUT_IS_TARGET_VERIFY, INPUT_LAST_TOKEN_ONLY, INPUT_MODE,
    INPUT_NEED_ALL_LOGITS, INPUT_POSITIONS, INPUT_Q_LENS, INPUT_RETURN_SAMPLED_TOKENS, INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS, MODE_DECODE, MODE_MIXED, MODE_PREFILL, MTP_INPUT_SEED_HIDDENS,
    MTP_INPUT_SEED_HIDDENS_HANDLE, WIRE_HIDDEN_SKIPPED_KEY, SubmitAck, TensorPayload, WorkerRequestError,
)
from ...protocol_fixed import FixedStepWireParams
from ..models.base import decode_target_outputs
from .fixed_step_buffer import FixedStepSlotBinding, as_i32_cpu_tensor, build_positions_tensor
from .kv_sync import PdSeamError, proxy_forward_store_hook
from .multimodal import extract_multimodal_payload
from .parallel import encode_hiddens_wire, expand_last_token_result, should_use_last_token_only, tensor_to_bytes

INPUT_REQUEST_IDS, _MAX_RID = "request_ids", 1 << 62
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ForwardFetchContext:
    """Host-only typed context returned by ``submit_forward_payload`` for ``fetch_forward_payload``."""

    raw_attn: Any
    mode: str
    q_lens: List[int]
    cu: List[int]
    use_last: bool
    device_hidden_handle: Optional[int] = None
    cache_device_hidden: bool = False


def extract_explicit_request_ids_tensor(attn: Any, num_seqs: int) -> Optional[torch.Tensor]:
    if num_seqs <= 0 or attn is None or "cache_store_inputs" not in dir(attn) or attn.cache_store_inputs is None:
        return None
    cs = attn.cache_store_inputs
    if "request_id" not in dir(cs) or (raw := cs.request_id) is None:
        return None
    t = raw.detach().cpu().to(dtype=torch.int64).reshape(-1) if torch.is_tensor(raw) else torch.tensor(
        [int(v) if (v is not None and type(v) is not bool) else -1 for v in raw], dtype=torch.int64
    )
    if int(t.numel()) != num_seqs:
        return None
    valid = (t >= 0) & (t < _MAX_RID)
    return torch.where(valid, t, torch.full_like(t, -1)) if bool(valid.any().item()) else None


def extract_explicit_request_ids(inputs: Any, attn: Any, num_seqs: int) -> Optional[List[Optional[int]]]:
    del inputs
    t = extract_explicit_request_ids_tensor(attn, num_seqs)
    if t is None:
        return None
    import array
    arr = array.array("q")
    arr.frombytes(tensor_to_bytes(t.contiguous()))
    return [int(v) if int(v) >= 0 else None for v in arr]


def extract_extra_group_tensors(raw_attn: Any, primary_tag: Optional[str], *, start: int = 0, stop: Optional[int] = None) -> List[Tuple[str, torch.Tensor]]:
    if type(raw_attn) is not dict:
        return []
    out: List[Tuple[str, torch.Tensor]] = []
    for tag, a in raw_attn.items():
        if tag == primary_tag or a is None or (raw := a.kv_cache_block_id if a.kv_cache_block_id is not None else a.kv_cache_kernel_block_id) is None:
            continue
        t = as_i32_cpu_tensor(raw, f"group:{tag}")
        if t.ndim == 1:
            t = t.unsqueeze(0)
        if start or stop is not None:
            t = t[start:stop]
        if int(t.shape[0]) > 0:
            out.append((str(tag), t))
    return out


def log_prefix_reuse_if_hit(mode: str, q_lens: Sequence[Any], seq_lens: Sequence[Any], is_prefill_rows: Optional[Sequence[bool]] = None) -> int:
    if is_prefill_rows is None and mode != "prefill":
        return 0
    if torch.is_tensor(seq_lens):
        sl = seq_lens.to(dtype=torch.int64).reshape(-1)
        if sl.numel() == 0:
            return 0
        mask = sl > 0
        if torch.is_tensor(q_lens) and int(q_lens.numel()) >= int(sl.numel()):
            mask = mask & (q_lens[: int(sl.numel())] > 0)
        if is_prefill_rows is not None:
            mask = mask & torch.as_tensor(list(is_prefill_rows[: int(sl.numel())]), dtype=torch.bool)
        toks = int(sl[mask].sum().item())
    else:
        toks = sum(int(seq_lens[i]) for i in range(len(seq_lens)) if int(seq_lens[i]) > 0 and (i >= len(q_lens) or int(q_lens[i]) > 0) and (is_prefill_rows is None or (i < len(is_prefill_rows) and is_prefill_rows[i])))
    if toks > 0:
        _LOGGER.info("[TPU-PREFIX-HIT] mode=%s reuse_tokens=%d", mode, toks)
    return toks


def _extract_mm_tuple_fields(inputs: Any, total: int, *, token_offset: int = 0, token_limit: Optional[int] = None) -> Tuple[Any, Any, Any, Any]:
    mm_in = inputs.multimodal_inputs if "multimodal_inputs" in dir(inputs) else None
    emb_in = inputs.embedding_inputs if "embedding_inputs" in dir(inputs) else None
    if mm_in is None and emb_in is None:
        return (), (), (), ()
    extra = extract_multimodal_payload(inputs, total, token_offset=token_offset, token_limit=token_limit, precomputed_mrope=[])
    mm_feats = extra["mm_features"] if "mm_features" in extra else ()
    mm_locs = extra["mm_feature_locs"] if "mm_feature_locs" in extra else ()
    mm_extra = extra["mm_extra_input"] if "mm_extra_input" in extra else ()
    txt_mask = extra["text_tokens_mask"] if "text_tokens_mask" in extra else ()
    return (
        tuple((bytes(f[0]), str(f[1]), tuple(int(d) for d in f[2])) for f in mm_feats),
        tuple(int(v) for v in mm_locs),
        tuple(tuple(int(x) for x in r) for r in mm_extra),
        tuple(int(v) for v in txt_mask),
    )


def _opt_i32(raw: Any, label: str) -> torch.Tensor:
    return as_i32_cpu_tensor(raw, label).reshape(-1) if raw is not None else torch.empty((0,), dtype=torch.int32)


def extract_attn_step_tensors(
    inputs: Any, attn: Any, raw_attn: Any, primary_tag: Optional[str],
    *, tok_t: torch.Tensor, prefs_t: torch.Tensor, seqs_t: torch.Tensor, inps_t: torch.Tensor,
    mode: str, require_nonempty_q: bool = False,
) -> Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, List[Tuple[str, torch.Tensor]]]:
    total = int(tok_t.numel())
    is_tv = "is_target_verify" in dir(attn) and bool(attn.is_target_verify)
    if mode == MODE_DECODE and not is_tv:
        n = int(seqs_t.numel()) or int(prefs_t.numel())
        seq_lens_t, q_lens_t = seqs_t, torch.ones((n,), dtype=torch.int32)
    elif mode == MODE_DECODE and is_tv:
        n = int(inps_t.numel()) or int(seqs_t.numel()) or int(prefs_t.numel())
        q_lens_t = inps_t if int(inps_t.numel()) == n else torch.ones((n,), dtype=torch.int32)
        if int(seqs_t.numel()) >= n:
            seq_lens_t = seqs_t[:n]
        elif int(prefs_t.numel()) >= n:
            seq_lens_t = prefs_t[:n]
        else:
            seq_lens_t = torch.zeros((n,), dtype=torch.int32)
            if int(prefs_t.numel()) > 0:
                seq_lens_t[: int(prefs_t.numel())].copy_(prefs_t)
    else:
        n, q_lens_t = int(inps_t.numel()), inps_t
        if int(prefs_t.numel()) >= n:
            seq_lens_t = prefs_t[:n]
        else:
            seq_lens_t = torch.zeros((n,), dtype=torch.int32)
            if int(prefs_t.numel()) > 0:
                seq_lens_t[: int(prefs_t.numel())].copy_(prefs_t)
    q_sum = int(q_lens_t.sum().item()) if n > 0 else 0
    assert q_sum == total, f"q_lens sum {q_sum} != token count {total} (mode={mode})"
    if require_nonempty_q and (n <= 0 or bool((q_lens_t < 1).any().item())):
        raise ValueError(f"MTP draft forward requires non-empty per-sequence q_lens >= 1, got num_seqs={n}")
    btable_t = as_i32_cpu_tensor(attn.kv_cache_kernel_block_id, "kv_cache_kernel_block_id") if ("kv_cache_kernel_block_id" in dir(attn) and attn.kv_cache_kernel_block_id is not None) else torch.empty((n, 0), dtype=torch.int32)
    if btable_t.ndim == 1:
        btable_t = btable_t.unsqueeze(0)
    phys_t = as_i32_cpu_tensor(attn.kv_cache_block_id, "kv_cache_block_id") if ("kv_cache_block_id" in dir(attn) and attn.kv_cache_block_id is not None) else None
    if phys_t is not None and phys_t.ndim == 1:
        phys_t = phys_t.unsqueeze(0)
    return n, seq_lens_t, q_lens_t, btable_t, phys_t, build_positions_tensor(inputs.combo_position_ids, total, seq_lens_t, q_lens_t), extract_extra_group_tensors(raw_attn, primary_tag)


def build_fixed_step_payload(
    model: Any, writer: Any, *, step_id: int, token_ids: torch.Tensor, positions: torch.Tensor,
    seq_lens: torch.Tensor, q_lens: torch.Tensor, block_tables: torch.Tensor,
    phys_block_tables: Optional[torch.Tensor] = None, request_ids: Optional[torch.Tensor] = None,
    extra_groups: Sequence[Tuple[str, torch.Tensor]] = (), mode: str, is_target_verify: bool = False,
    hiddens_wire: Optional[tuple] = None, skip_wire_hidden: bool = False, capture_aux_hidden: bool = False,
    cache_device_hidden: bool = False, mm_fields: Tuple[Any, Any, Any, Any] = ((), (), (), ()),
    mtp_draft_blocks: Optional[torch.Tensor] = None, mtp_draft_kv_lens: Optional[torch.Tensor] = None,
    mtp_accepted_tokens: Optional[torch.Tensor] = None, mtp_accepted_lens: Optional[torch.Tensor] = None,
    paired_hiddens_handle: Optional[int] = None, paired_hidden_rows: Tuple[int, ...] = (),
    compute_lm_head: bool = False, return_sampled_tokens: bool = False, need_all_logits: bool = False,
    is_partial_batch: bool = False, skip_greedy: bool = False, last_only_rows: bool = False,
) -> Tuple[FixedStepWireParams, FixedStepSlotBinding]:
    extra = model._extra_payload_inputs(block_tables, mode, int(q_lens.numel()), seq_lens)
    dspark_phase = str(extra["dspark_phase"]) if (type(extra) is dict and "dspark_phase" in extra) else ""
    seed_hdl = extra[MTP_INPUT_SEED_HIDDENS_HANDLE] if (type(extra) is dict and MTP_INPUT_SEED_HIDDENS_HANDLE in extra) else None
    model._handshake_fixed_ring(writer)
    write_kw = dict(
        step_id=step_id, mode=mode, token_ids=token_ids, positions=positions, seq_lens=seq_lens, q_lens=q_lens,
        block_tables=block_tables, phys_block_tables=phys_block_tables, request_ids=request_ids,
        extra_group_tables=extra_groups or None, is_target_verify=is_target_verify,
        capture_aux_hidden=capture_aux_hidden or bool(model._capture_aux_hidden), skip_wire_hiddens=skip_wire_hidden,
        mtp_draft_blocks=mtp_draft_blocks, mtp_draft_kv_lens=mtp_draft_kv_lens,
        mtp_accepted_tokens=mtp_accepted_tokens, mtp_accepted_lens=mtp_accepted_lens,
    )
    header, tcp_bytes = writer.write_step_inplace(**write_kw)
    model._handshake_fixed_ring(writer)
    if tcp_bytes is None and not writer.shm_ready:
        writer.retire_slot_if_active(header.slot_idx, header.generation)
        header, tcp_bytes = writer.write_step_inplace(**write_kw)
        model._handshake_fixed_ring(writer)
    hw_norm = (bytes(hiddens_wire[0]), str(hiddens_wire[1]), tuple(int(d) for d in hiddens_wire[2])) if hiddens_wire is not None else None
    binding = FixedStepSlotBinding(writer=writer, epoch=header.epoch, slot_idx=header.slot_idx, generation=header.generation, step_id=header.step_id)
    mm_f, mm_l, mm_e, mm_t = mm_fields
    return FixedStepWireParams(
        header=header, group_tags=writer.spec.group_tags[: header.active_groups], tcp_frame=tcp_bytes,
        cache_device_hidden=cache_device_hidden, skip_wire_hidden=skip_wire_hidden, dspark_phase=dspark_phase,
        seed_hiddens_handle=None if seed_hdl is None else int(seed_hdl),
        paired_hiddens_handle=paired_hiddens_handle, paired_hidden_rows=paired_hidden_rows,
        hiddens_wire=hw_norm, mm_features=mm_f, mm_feature_locs=mm_l, mm_extra_input=mm_e, text_tokens_mask=mm_t,
        compute_lm_head=bool(compute_lm_head), return_sampled_tokens=bool(return_sampled_tokens),
        need_all_logits=bool(need_all_logits), is_partial_batch=bool(is_partial_batch),
        skip_greedy=bool(skip_greedy), last_only_rows=bool(last_only_rows),
    ), binding


def build_forward_payload(
    model: Any, token_ids: List[int], positions: Any, block_tables: List[List[int]],
    seq_lens: List[int], q_lens: List[int], mode: str,
    *, rids: Optional[List[Optional[int]]] = None, cache_block_tables: Optional[Dict[str, List[List[int]]]] = None,
    is_target_verify: bool = False, mm_extra: Optional[Dict[str, Any]] = None, hiddens_wire: Optional[tuple] = None,
    compute_lm_head: bool = False, return_sampled_tokens: bool = False, need_all_logits: bool = False,
) -> Dict[str, Any]:
    cu = [0]
    for q in q_lens:
        cu.append(cu[-1] + int(q))
    payload: Dict[str, Any] = {
        INPUT_TOKEN_IDS: token_ids, INPUT_POSITIONS: positions, INPUT_BLOCK_TABLES: block_tables,
        INPUT_SEQ_LENS: [int(s) for s in seq_lens], INPUT_CU_SEQLENS: cu,
        INPUT_Q_LENS: [int(q) for q in q_lens], INPUT_MODE: mode, "is_last_step": False,
    }
    if is_target_verify:
        payload[INPUT_IS_TARGET_VERIFY] = True
    if compute_lm_head:
        payload[INPUT_COMPUTE_LM_HEAD] = True
    if return_sampled_tokens:
        payload[INPUT_RETURN_SAMPLED_TOKENS] = True
    if need_all_logits:
        payload[INPUT_NEED_ALL_LOGITS] = True
    if rids is not None:
        payload[INPUT_REQUEST_IDS] = rids
    if cache_block_tables:
        payload[INPUT_CACHE_BLOCK_TABLES] = cache_block_tables
    if (extra := model._extra_payload_inputs(block_tables, mode, len(q_lens), seq_lens)):
        payload.update(extra)
    if hiddens_wire is not None and MTP_INPUT_SEED_HIDDENS_HANDLE not in payload:
        payload[MTP_INPUT_SEED_HIDDENS] = hiddens_wire
    if mm_extra:
        payload.update(mm_extra)
    if model._capture_aux_hidden:
        payload[INPUT_CAPTURE_AUX_HIDDEN] = True
    return payload


def _q_cu_list(q_lens: Any) -> Tuple[List[int], List[int], int]:
    if torch.is_tensor(q_lens):
        import array
        arr = array.array("i")
        arr.frombytes(tensor_to_bytes(as_i32_cpu_tensor(q_lens).reshape(-1)))
        ql = [int(v) for v in arr]
    else:
        ql = [int(q) for q in q_lens]
    cu = [0]
    for q in ql:
        cu.append(cu[-1] + q)
    return ql, cu, cu[-1]


def submit_forward_payload(
    model: Any, payload: Any, raw_attn: Any, inputs: Any, attn: Any,
    mode: str, q_lens: Any, *, client_window: int = 2, cache_device_hidden: bool = False,
    ring_binding: Optional[FixedStepSlotBinding] = None,
) -> Tuple[SubmitAck, ForwardFetchContext]:
    try:
        ql, cu, total_t = _q_cu_list(q_lens)
        use_last = should_use_last_token_only(model, inputs, attn, mode, ql, total_t, mode_prefill=MODE_PREFILL)
        if type(payload) is FixedStepWireParams:
            eff_pl = replace(payload, last_token_only=True) if use_last else payload
            ack = model._client_forward_submit(eff_pl, client_window=client_window, ring_binding=ring_binding)
        else:
            if use_last:
                payload[INPUT_LAST_TOKEN_ONLY] = True
            ack = model._client_forward_submit(payload, client_window=client_window)
    except Exception:
        if ring_binding is not None:
            ring_binding.retire()
        raise
    ctx = ForwardFetchContext(
        raw_attn=raw_attn, mode=mode, q_lens=ql, cu=cu, use_last=use_last,
        device_hidden_handle=ack.device_hidden_handle, cache_device_hidden=bool(cache_device_hidden),
    )
    return ack, ctx


def _invoke_store_hook(store_hook: Any, model: Any, raw_attn: Any, mode: str) -> None:
    try:
        store_hook(model, raw_attn, mode=mode)
    except (PdSeamError, TimeoutError, RuntimeError) as exc:
        raise WorkerRequestError(f"native TPU PD publication failed: {exc}") from exc


def fetch_forward_payload(
    model: Any, handle: int, ctx: ForwardFetchContext, outputs_cls: Any, *,
    block: bool = True, timeout_ms: Optional[int] = None, store_hook: Any = proxy_forward_store_hook,
) -> Optional[Any]:
    result = model._client_forward_fetch(handle, block=block, timeout_ms=timeout_ms)
    if type(result) is dict and ("ready" in result and result["ready"] is False):
        return None
    dev_hdl = result[DEVICE_HIDDEN_HANDLE_KEY] if (type(result) is dict and DEVICE_HIDDEN_HANDLE_KEY in result) else None
    if dev_hdl is None:
        dev_hdl = ctx.device_hidden_handle
    if dev_hdl is not None:
        model._last_device_hidden_handle = int(dev_hdl)
        if ctx.cache_device_hidden and "_record_fetched_dev_handle" in dir(model):
            model._record_fetched_dev_handle(int(handle), int(dev_hdl))
    if type(result) is dict and (WIRE_HIDDEN_SKIPPED_KEY in result and result[WIRE_HIDDEN_SKIPPED_KEY] is True):
        _invoke_store_hook(store_hook, model, ctx.raw_attn, ctx.mode)
        return decode_target_outputs(model, result, outputs_cls)
    if ctx.use_last and type(result) is dict:
        result = expand_last_token_result(result, ctx.q_lens, ctx.cu, TensorPayload)
    _invoke_store_hook(store_hook, model, ctx.raw_attn, ctx.mode)
    return decode_target_outputs(model, result, outputs_cls)


@dataclass(frozen=True)
class ChunkedPayloadSpec:
    """One chunk or split sub-batch payload dispatched via ``pipeline_chunked_payloads``."""

    payload: Any
    raw_attn: Any
    mode: str
    q_lens: Any
    store_hook: Any = proxy_forward_store_hook
    ring_binding: Optional[FixedStepSlotBinding] = None
    payload_factory: Optional[Callable[[], Tuple[Any, Optional[FixedStepSlotBinding]]]] = None


def _materialize_chunk(sp: ChunkedPayloadSpec) -> Tuple[Any, Optional[FixedStepSlotBinding]]:
    if sp.payload_factory is not None:
        return sp.payload_factory()
    return sp.payload, sp.ring_binding


def pipeline_chunked_payloads(
    model: Any,
    specs: Sequence[ChunkedPayloadSpec],
    inputs: Any,
    attn: Any,
    outputs_cls: Any,
    *,
    window: Optional[int] = None,
) -> List[Any]:
    """Execute multi-payload chunks/splits via depth >= 2 submit-ahead FIFO pipelining."""
    if not specs:
        return []
    sync_debug = bool(model.sync_debug) if "sync_debug" in dir(model) else False
    tp_distributed = int(model._tp_size or 1) > 1 and int(model._world_size or 1) > 1
    af = model._ensure_async_consumer() if "_ensure_async_consumer" in dir(model) else None
    af_enabled = bool(af._enabled) if (af is not None and "_enabled" in dir(af)) else True
    can_pipeline = (
        not sync_debug
        and not tp_distributed
        and len(specs) > 1
        and af is not None
        and af_enabled
        and "submit_async" in dir(af)
        and "fetch_async" in dir(af)
    )
    if not can_pipeline:
        outs: List[Any] = []
        for sp in specs:
            pl, binding = _materialize_chunk(sp)
            if sp.store_hook is proxy_forward_store_hook:
                outs.append(dispatch_forward_payload(model, pl, sp.raw_attn, inputs, attn, sp.mode, sp.q_lens, outputs_cls, ring_binding=binding))
            else:
                outs.append(dispatch_forward_payload(model, pl, sp.raw_attn, inputs, attn, sp.mode, sp.q_lens, outputs_cls, store_hook=sp.store_hook, ring_binding=binding))
        return outs
    depth = max(2, int(window) if window is not None else int(af.pipeline_depth))
    pending: List[Tuple[int, ForwardFetchContext, Any]] = []
    outputs: List[Any] = []
    for sp in specs:
        pl, binding = _materialize_chunk(sp)
        ack, ctx = submit_forward_payload(
            model, pl, sp.raw_attn, inputs, attn, sp.mode, sp.q_lens, client_window=depth, ring_binding=binding,
        )
        pending.append((ack.handle, ctx, sp.store_hook))
        if len(pending) >= depth:
            h, pctx, shook = pending.pop(0)
            outputs.append(fetch_forward_payload(model, h, pctx, outputs_cls, block=True, store_hook=shook))
    for h, pctx, shook in pending:
        outputs.append(fetch_forward_payload(model, h, pctx, outputs_cls, block=True, store_hook=shook))
    return outputs


def dispatch_forward_payload(
    model: Any, payload: Any, raw_attn: Any, inputs: Any, attn: Any,
    mode: str, q_lens: Any, outputs_cls: Any, *, store_hook: Any = proxy_forward_store_hook,
    ring_binding: Optional[FixedStepSlotBinding] = None,
) -> Any:
    if int(model._tp_size or 1) > 1 and int(model._world_size or 1) > 1:
        try:
            return model._forward_tp_outputs(payload, raw_attn, mode)
        finally:
            if ring_binding is not None:
                ring_binding.retire()
    try:
        ql, cu, total_t = _q_cu_list(q_lens)
        use_last = should_use_last_token_only(model, inputs, attn, mode, ql, total_t, mode_prefill=MODE_PREFILL)
        if type(payload) is FixedStepWireParams:
            eff_pl = replace(payload, last_token_only=True) if use_last else payload
            result = model._client_forward(eff_pl, ring_binding=ring_binding)
        else:
            if use_last:
                payload[INPUT_LAST_TOKEN_ONLY] = True
            try:
                result = model._client_forward(payload)
            finally:
                if ring_binding is not None:
                    ring_binding.retire()
    except Exception:
        if ring_binding is not None:
            ring_binding.retire()
        raise
    if use_last and type(result) is dict:
        result = expand_last_token_result(result, ql, cu, TensorPayload)
    _invoke_store_hook(store_hook, model, raw_attn, mode)
    return decode_target_outputs(model, result, outputs_cls)


def _merge_outputs(out_dec: Any, out_pre: Any, outputs_cls: Any) -> Any:
    hidden = torch.cat([out_dec.hidden_states, out_pre.hidden_states], dim=0).contiguous()
    da, pa = out_dec.mtp_target_hidden_states, out_pre.mtp_target_hidden_states
    if (da is None) != (pa is None):
        raise RuntimeError("inconsistent mtp_target_hidden_states between mixed split substeps")
    merged = outputs_cls(hidden, torch.cat([da, pa], dim=0).contiguous()) if da is not None else outputs_cls(hidden)
    dl, pl = out_dec.logits, out_pre.logits
    if dl is not None and pl is not None:
        merged.logits = torch.cat([dl, pl], dim=0).contiguous()
    ds, ps = out_dec.sampled_tokens, out_pre.sampled_tokens
    if ds is not None and ps is not None:
        merged.sampled_tokens = torch.cat([ds, ps], dim=0).contiguous()
    dsp, psp = out_dec.sampled_probs, out_pre.sampled_probs
    if dsp is not None and psp is not None:
        merged.sampled_probs = torch.cat([dsp, psp], dim=0).contiguous()
    dp, pp = out_dec.pp_intermediates, out_pre.pp_intermediates
    if type(dp) is dict and type(pp) is dict and (dp or pp):
        merged.pp_intermediates = {k: torch.cat([dp[k], pp[k]], dim=0).contiguous() for k in dp}
    return merged


def prepare_attn_step_context(
    model: Any, inputs: Any, raw_attn: Any, attn: Any, ptag: Optional[str],
    *, require_nonempty_q: bool = False,
) -> Tuple[torch.Tensor, int, str, int, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, List[Tuple[str, torch.Tensor]]]:
    del model
    tok_t = as_i32_cpu_tensor(inputs.input_ids, "input_ids").reshape(-1)
    total, mode = int(tok_t.numel()), (MODE_PREFILL if attn.is_prefill else MODE_DECODE)
    n, seq_lens_t, q_lens_t, btable_t, phys_t, pos_t, extra_groups = extract_attn_step_tensors(
        inputs, attn, raw_attn, ptag, tok_t=tok_t, prefs_t=_opt_i32(attn.prefix_lengths, "prefix_lengths"),
        seqs_t=_opt_i32(attn.sequence_lengths, "sequence_lengths"), inps_t=_opt_i32(attn.input_lengths, "input_lengths"),
        mode=mode, require_nonempty_q=require_nonempty_q,
    )
    return tok_t, total, mode, n, seq_lens_t, q_lens_t, btable_t, phys_t, pos_t, extra_groups


def assemble_chunked_outputs(outs: Sequence[Any], spec_pairs: Sequence[Tuple[ChunkedPayloadSpec, bool]], outputs_cls: Any) -> Any:
    h_parts: List[torch.Tensor] = []
    aux_parts: List[Optional[torch.Tensor]] = []
    logits_parts: List[Optional[torch.Tensor]] = []
    sampled_parts: List[Optional[torch.Tensor]] = []
    probs_parts: List[Optional[torch.Tensor]] = []
    for out, (_, sub_lm) in zip(outs, spec_pairs):
        h_parts.append(out.hidden_states)
        aux_parts.append(out.mtp_target_hidden_states)
        if sub_lm:
            logits_parts.append(out.logits)
            sampled_parts.append(out.sampled_tokens)
            probs_parts.append(out.sampled_probs)
    has_aux = [a is not None for a in aux_parts]
    if any(has_aux) and not all(has_aux):
        raise RuntimeError("inconsistent mtp_target_hidden_states across chunked prefill substeps")
    hidden = torch.cat(h_parts, dim=0).contiguous()
    out = outputs_cls(hidden, mtp_target_hidden_states=torch.cat(aux_parts, dim=0).contiguous()) if (all(has_aux) and aux_parts) else outputs_cls(hidden)
    if logits_parts and all(x is not None for x in logits_parts):
        out.logits = torch.cat([x for x in logits_parts if x is not None], dim=0).contiguous()
    if sampled_parts and all(x is not None for x in sampled_parts):
        out.sampled_tokens = torch.cat([x for x in sampled_parts if x is not None], dim=0).contiguous()
    if probs_parts and all(x is not None for x in probs_parts):
        out.sampled_probs = torch.cat([x for x in probs_parts if x is not None], dim=0).contiguous()
    return out


def build_chunked_prefill_specs(
    model: Any, inputs: Any, attn: Any, raw_attn: Any, token_ids: Any,
    seq_lens: Any, q_lens: Any, blocks: Any, *,
    positions_override: Any = None, rids_override: Any = None,
    extra_groups_override: Any = None, hiddens_override: Any = None,
    min_seqs_hint: int = 1, min_tokens_hint: int = 1,
) -> List[Tuple[ChunkedPayloadSpec, bool]]:
    import array
    assert model._max_prefill_tokens is not None
    tok_t = as_i32_cpu_tensor(token_ids, "token_ids").reshape(-1)
    seq_t = as_i32_cpu_tensor(seq_lens, "seq_lens").reshape(-1)
    q_t = as_i32_cpu_tensor(q_lens, "q_lens").reshape(-1)
    blk_t = as_i32_cpu_tensor(blocks, "block_tables")
    if blk_t.ndim == 1:
        blk_t = blk_t.unsqueeze(0)
    q_arr = array.array("i")
    q_arr.frombytes(tensor_to_bytes(q_t))
    q_list = [int(v) for v in q_arr]
    cap, total = int(model._max_prefill_tokens), int(tok_t.numel())
    if model._has_multimodal_features(inputs.multimodal_inputs) and (total > cap or any(q > cap for q in q_list)):
        raise WorkerRequestError(f"TPU chunked prefill does not support multimodal inputs exceeding max_prefill_tokens={cap}")
    ps = int(model._page_size or 0)
    if ps > 0 and cap < ps and any(q > cap for q in q_list):
        raise WorkerRequestError(f"max_prefill_tokens={cap} < page_size={ps}; cannot page-align chunked prefill")
    stride = (cap // ps) * ps if ps > 0 and cap >= ps else cap
    pos_t = positions_override if positions_override is not None else build_positions_tensor(inputs.combo_position_ids, total, seq_t, q_t)
    rids_t = rids_override if rids_override is not None else extract_explicit_request_ids_tensor(attn, len(q_list))
    extra_all = extra_groups_override if extra_groups_override is not None else extract_extra_group_tensors(raw_attn, model._kv_cache_tag)
    hiddens = hiddens_override if hiddens_override is not None else inputs.input_hiddens
    has_h = hiddens is not None and hiddens.numel() > 0
    if has_h and hiddens.dim() == 2 and hiddens.size(0) != total:
        raise WorkerRequestError(f"input_hiddens row count {hiddens.size(0)} != total_tokens {total}")
    log_prefix_reuse_if_hit(MODE_PREFILL, q_t, seq_t)
    no_store, is_tv = (lambda *_a, **_kw: False), ("is_target_verify" in dir(attn) and bool(attn.is_target_verify))
    want_lm, want_sm = model._input_sampling_flags(inputs)
    need_all_lg = model._input_need_all_logits(inputs)
    drafts = model._draft_kv_models if "_draft_kv_models" in dir(model) else ()
    skip_wire = model._should_skip_wire_hidden(inputs, want_lm, drafts)
    primary_tag = model._kv_cache_tag or "full"
    w_max = max([int(blk_t.shape[1]), *(int(g.shape[1]) for _, g in extra_all)]) if (extra_all or int(blk_t.shape[1]) > 0) else 0
    writer = model._ensure_fixed_ring_writer(
        min_seqs=max(1, len(q_list), int(min_seqs_hint)), min_blocks=w_max,
        min_tokens=max(min(max(1, total), cap), int(min_tokens_hint)),
        group_tags=tuple([primary_tag] + [t for t, _ in extra_all if t != primary_tag]),
    )
    spec_pairs: List[Tuple[ChunkedPayloadSpec, bool]] = []
    bat_seqs: List[Tuple[int, int, int]] = []
    bat_tokens, tok_off = 0, 0

    def _emit(
        sub_toks: torch.Tensor, sub_pos: torch.Tensor, sub_blks: torch.Tensor, sub_seqs: torch.Tensor,
        sub_qs: torch.Tensor, sub_r: Optional[torch.Tensor], sub_ex: List[Tuple[str, torch.Tensor]],
        sub_h: Any, *, sub_lm: bool, sub_sm: bool,
    ) -> None:
        def _factory() -> Tuple[FixedStepWireParams, FixedStepSlotBinding]:
            hw = encode_hiddens_wire(sub_h, WorkerRequestError) if sub_h is not None else None
            has_mm = inputs.multimodal_inputs is not None or ("embedding_inputs" in dir(inputs) and inputs.embedding_inputs is not None)
            mm_fields = _extract_mm_tuple_fields(inputs, int(sub_toks.numel())) if has_mm else ((), (), (), ())
            return build_fixed_step_payload(
                model, writer, step_id=model._next_step_id(), token_ids=sub_toks, positions=sub_pos,
                seq_lens=sub_seqs, q_lens=sub_qs, block_tables=sub_blks, request_ids=sub_r,
                extra_groups=sub_ex, mode=MODE_PREFILL, is_target_verify=is_tv, hiddens_wire=hw,
                skip_wire_hidden=skip_wire, compute_lm_head=sub_lm, return_sampled_tokens=sub_sm,
                need_all_logits=need_all_lg, mm_fields=mm_fields,
            )
        spec_pairs.append((ChunkedPayloadSpec(payload=None, raw_attn=raw_attn, mode=MODE_PREFILL, q_lens=sub_qs, store_hook=no_store, payload_factory=_factory), sub_lm))

    def _flush() -> None:
        nonlocal bat_seqs, bat_tokens
        if not bat_seqs:
            return
        s0, e0 = bat_seqs[0][1], bat_seqs[-1][1] + bat_seqs[-1][2]
        idx_t = torch.tensor([x[0] for x in bat_seqs], dtype=torch.long)
        sub_pos = pos_t[:, s0:e0] if pos_t.ndim == 2 else pos_t[s0:e0]
        sub_r = rids_t.index_select(0, idx_t) if rids_t is not None else None
        sub_ex = [(t, g.index_select(0, idx_t)) for t, g in extra_all]
        _emit(tok_t[s0:e0], sub_pos, blk_t.index_select(0, idx_t), seq_t.index_select(0, idx_t), q_t.index_select(0, idx_t), sub_r, sub_ex, hiddens[s0:e0] if has_h else None, sub_lm=want_lm, sub_sm=want_sm)
        bat_seqs, bat_tokens = [], 0

    for i, q_i in enumerate(q_list):
        if q_i <= cap:
            if bat_seqs and bat_tokens + q_i > cap:
                _flush()
            bat_seqs.append((i, tok_off, q_i))
            bat_tokens += q_i
        else:
            _flush()
            sub_r = rids_t[i : i + 1] if rids_t is not None else None
            sub_ex = [(t, g[i : i + 1]) for t, g in extra_all]
            s_base = int(seq_t[i].item())
            off = 0
            while off < q_i:
                c_len = min(stride, q_i - off)
                is_final = (off + c_len) >= q_i
                sub_pos = pos_t[:, tok_off + off : tok_off + off + c_len] if pos_t.ndim == 2 else pos_t[tok_off + off : tok_off + off + c_len]
                _emit(
                    tok_t[tok_off + off : tok_off + off + c_len], sub_pos, blk_t[i : i + 1],
                    torch.tensor([s_base + off], dtype=torch.int32), torch.tensor([c_len], dtype=torch.int32),
                    sub_r, sub_ex, hiddens[tok_off + off : tok_off + off + c_len] if has_h else None,
                    sub_lm=(want_lm and (is_final or (need_all_lg and not want_sm))), sub_sm=(want_sm and is_final),
                )
                off += c_len
        tok_off += q_i
    _flush()
    return spec_pairs


def forward_chunked_prefill(
    model: Any, inputs: Any, attn: Any, raw_attn: Any, token_ids: Any,
    seq_lens: Any, q_lens: Any, blocks: Any, outputs_cls: Any, *,
    positions_override: Any = None, rids_override: Any = None,
    extra_groups_override: Any = None, hiddens_override: Any = None,
    call_store_hook: bool = True,
    store_hook: Any = proxy_forward_store_hook,
) -> Any:
    spec_pairs = build_chunked_prefill_specs(
        model, inputs, attn, raw_attn, token_ids, seq_lens, q_lens, blocks,
        positions_override=positions_override, rids_override=rids_override,
        extra_groups_override=extra_groups_override, hiddens_override=hiddens_override,
    )
    prev_suppress = model._suppress_tp_store_hook
    model._suppress_tp_store_hook = True
    try:
        outs = pipeline_chunked_payloads(model, [sp for sp, _ in spec_pairs], inputs, attn, outputs_cls)
    finally:
        model._suppress_tp_store_hook = prev_suppress
    if call_store_hook and (int(model._tp_size or 1) <= 1 or int(model._world_size or 1) <= 1 or int(model._tp_rank) == 0):
        store_hook(model, raw_attn, mode=MODE_PREFILL)
    return assemble_chunked_outputs(outs, spec_pairs, outputs_cls)


def forward_mixed_budget_split(
    model: Any, inputs: Any, attn: Any, raw_attn: Any, tok_t: Any,
    prefs_t: Any, seqs_t: Any, inps_t: Any, outputs_cls: Any, *,
    store_hook: Any = proxy_forward_store_hook,
) -> Any:
    num_dec = int(seqs_t.numel())
    num_ctx = int(inps_t.numel()) - num_dec
    if num_dec <= 0 or num_ctx <= 0:
        raise ValueError(f"mixed P+D requires both decode and context rows, got D={num_dec}, C={num_ctx}")
    dec_q, ctx_q, dec_s, p_len = torch.ones((num_dec,), dtype=torch.int32), inps_t[num_dec:], seqs_t, int(prefs_t.numel())
    ctx_s = prefs_t[:num_ctx] if p_len >= num_ctx else torch.cat([prefs_t, torch.zeros((num_ctx - p_len,), dtype=torch.int32)])
    all_q, all_s, total = torch.cat([dec_q, ctx_q]), torch.cat([dec_s, ctx_s]), int(tok_t.numel())
    assert int(all_q.sum().item()) == total, f"q_lens sum {int(all_q.sum().item())} != token count {total} (mode=mixed)"
    if model._max_prefill_tokens is not None and model._has_multimodal_features(inputs.multimodal_inputs):
        cap = int(model._max_prefill_tokens)
        if total > cap or bool((ctx_q > cap).any().item()):
            raise WorkerRequestError(f"TPU mixed budget split does not support multimodal inputs exceeding max_prefill_tokens={cap}")
    btable_t = as_i32_cpu_tensor(attn.kv_cache_kernel_block_id, "block_tables") if attn.kv_cache_kernel_block_id is not None else torch.empty((num_dec + num_ctx, 0), dtype=torch.int32)
    if btable_t.ndim == 1:
        btable_t = btable_t.unsqueeze(0)
    try:
        all_pos = build_positions_tensor(inputs.combo_position_ids, total, all_s, all_q)
    except ValueError as exc:
        raise WorkerRequestError(str(exc)) from exc
    all_r = extract_explicit_request_ids_tensor(attn, num_dec + num_ctx)
    dec_r, ctx_r = (all_r[:num_dec], all_r[num_dec:]) if all_r is not None else (None, extract_explicit_request_ids_tensor(attn, num_ctx))
    log_prefix_reuse_if_hit(MODE_PREFILL, all_q, all_s, is_prefill_rows=[False] * num_dec + [True] * num_ctx)
    hiddens = inputs.input_hiddens
    has_h = hiddens is not None and hiddens.numel() > 0
    if has_h and hiddens.dim() == 2 and hiddens.size(0) != total:
        raise WorkerRequestError(f"input_hiddens row count {hiddens.size(0)} != total_tokens {total}")
    extra_all = extract_extra_group_tensors(raw_attn, model._kv_cache_tag)
    dec_ex = [(t, g[:num_dec]) for t, g in extra_all]
    ctx_ex = [(t, g[num_dec : num_dec + num_ctx]) for t, g in extra_all]
    pos_pre = all_pos[:, num_dec:] if all_pos.ndim == 2 else all_pos[num_dec:]
    pos_dec = all_pos[:, :num_dec] if all_pos.ndim == 2 else all_pos[:num_dec]
    pre_pairs = build_chunked_prefill_specs(
        model, inputs, attn, raw_attn, tok_t[num_dec:], ctx_s, ctx_q, btable_t[num_dec : num_dec + num_ctx],
        positions_override=pos_pre, rids_override=ctx_r, extra_groups_override=ctx_ex,
        hiddens_override=(hiddens[num_dec:] if has_h else None),
        min_seqs_hint=num_dec, min_tokens_hint=num_dec,
    )
    dec_hw = encode_hiddens_wire(hiddens[:num_dec], WorkerRequestError) if has_h else None
    want_lm, want_sm = model._input_sampling_flags(inputs)
    drafts = model._draft_kv_models if "_draft_kv_models" in dir(model) else ()
    skip_wire = model._should_skip_wire_hidden(inputs, want_lm, drafts)
    need_all_lg = model._input_need_all_logits(inputs)
    primary_tag = model._kv_cache_tag or "full"
    w_max = max([int(btable_t.shape[1]), *(int(g.shape[1]) for _, g in extra_all)]) if (extra_all or int(btable_t.shape[1]) > 0) else 0
    writer = model._ensure_fixed_ring_writer(
        min_seqs=max(1, num_ctx, num_dec), min_blocks=w_max, min_tokens=max(1, num_dec),
        group_tags=tuple([primary_tag] + [t for t, _ in extra_all if t != primary_tag]),
    )
    def _dec_factory() -> Tuple[FixedStepWireParams, FixedStepSlotBinding]:
        return build_fixed_step_payload(
            model, writer, step_id=model._next_step_id(), token_ids=tok_t[:num_dec], positions=pos_dec,
            seq_lens=dec_s, q_lens=dec_q, block_tables=btable_t[:num_dec], request_ids=dec_r, extra_groups=dec_ex,
            mode=MODE_DECODE, hiddens_wire=dec_hw, skip_wire_hidden=skip_wire,
            compute_lm_head=want_lm, return_sampled_tokens=want_sm, need_all_logits=need_all_lg,
            mm_fields=_extract_mm_tuple_fields(inputs, total, token_offset=0, token_limit=num_dec),
            is_partial_batch=True,
        )
    dec_spec = ChunkedPayloadSpec(payload=None, raw_attn=raw_attn, mode=MODE_DECODE, q_lens=dec_q, payload_factory=_dec_factory)
    prev_suppress = model._suppress_tp_store_hook
    model._suppress_tp_store_hook = True
    try:
        all_outs = pipeline_chunked_payloads(model, [sp for sp, _ in pre_pairs] + [dec_spec], inputs, attn, outputs_cls)
    finally:
        model._suppress_tp_store_hook = prev_suppress
    out_pre = assemble_chunked_outputs(all_outs[:-1], pre_pairs, outputs_cls)
    out_dec = all_outs[-1]
    if int(model._tp_size or 1) <= 1 or int(model._world_size or 1) <= 1 or int(model._tp_rank) == 0:
        store_hook(model, raw_attn, mode=MODE_PREFILL)
    return _merge_outputs(out_dec, out_pre, outputs_cls)


def prepare_attn_step_context(
    model: Any, inputs: Any, raw_attn: Any, attn: Any, ptag: Optional[str],
    *, require_nonempty_q: bool = False,
) -> Tuple[torch.Tensor, int, str, int, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, List[Tuple[str, torch.Tensor]]]:
    del model
    tok_t = as_i32_cpu_tensor(inputs.input_ids, "input_ids").reshape(-1)
    is_tv = "is_target_verify" in dir(attn) and bool(attn.is_target_verify)
    total, mode = int(tok_t.numel()), (MODE_DECODE if is_tv else (MODE_PREFILL if attn.is_prefill else MODE_DECODE))
    n, seq_lens_t, q_lens_t, btable_t, phys_t, pos_t, extra_groups = extract_attn_step_tensors(
        inputs, attn, raw_attn, ptag, tok_t=tok_t, prefs_t=_opt_i32(attn.prefix_lengths, "prefix_lengths"),
        seqs_t=_opt_i32(attn.sequence_lengths, "sequence_lengths"), inps_t=_opt_i32(attn.input_lengths, "input_lengths"),
        mode=mode, require_nonempty_q=require_nonempty_q,
    )
    return tok_t, total, mode, n, seq_lens_t, q_lens_t, btable_t, phys_t, pos_t, extra_groups


def forward_mixed_pd(
    model: Any, inputs: Any, attn: Any, raw_attn: Any, token_ids: Any,
    prefix_lengths: Any, sequence_lengths: Any, input_lengths: Any, outputs_cls: Any,
) -> Any:
    """Execute a mixed prefill+decode batch via fixed-shape SHM/TCP either natively (``MODE_MIXED``) or P-then-D split."""
    tok_t = as_i32_cpu_tensor(token_ids, "token_ids").reshape(-1)
    prefs_t = as_i32_cpu_tensor(prefix_lengths, "prefix_lengths").reshape(-1)
    seqs_t = as_i32_cpu_tensor(sequence_lengths, "sequence_lengths").reshape(-1)
    inps_t = as_i32_cpu_tensor(input_lengths, "input_lengths").reshape(-1)
    num_dec = int(seqs_t.numel())
    num_ctx = int(inps_t.numel()) - num_dec
    if num_dec <= 0 or num_ctx <= 0:
        raise ValueError(f"mixed P+D requires both decode and context rows, got D={num_dec}, C={num_ctx}")
    dec_q, ctx_q, dec_s, p_len = torch.ones((num_dec,), dtype=torch.int32), inps_t[num_dec:], seqs_t, int(prefs_t.numel())
    ctx_s = prefs_t[:num_ctx] if p_len >= num_ctx else torch.cat([prefs_t, torch.zeros((num_ctx - p_len,), dtype=torch.int32)])
    all_q, all_s, total = torch.cat([dec_q, ctx_q]), torch.cat([dec_s, ctx_s]), int(tok_t.numel())
    assert int(all_q.sum().item()) == total, f"q_lens sum {int(all_q.sum().item())} != token count {total} (mode={MODE_MIXED})"
    btable_t = as_i32_cpu_tensor(attn.kv_cache_kernel_block_id, "block_tables") if attn.kv_cache_kernel_block_id is not None else torch.empty((num_dec + num_ctx, 0), dtype=torch.int32)
    if btable_t.ndim == 1:
        btable_t = btable_t.unsqueeze(0)
    try:
        all_pos = build_positions_tensor(inputs.combo_position_ids, total, all_s, all_q)
    except ValueError as exc:
        raise WorkerRequestError(str(exc)) from exc
    all_r = extract_explicit_request_ids_tensor(attn, num_dec + num_ctx)
    dec_r, ctx_r = ((all_r[:num_dec], all_r[num_dec:]) if all_r is not None else (None, extract_explicit_request_ids_tensor(attn, num_ctx)))
    log_prefix_reuse_if_hit(MODE_MIXED if model.supports_mixed_pd_step else MODE_PREFILL, all_q, all_s, is_prefill_rows=[False] * num_dec + [True] * num_ctx)
    hiddens, primary_tag = inputs.input_hiddens, model._kv_cache_tag
    has_h = hiddens is not None and hiddens.numel() > 0
    extra_all = extract_extra_group_tensors(raw_attn, primary_tag)
    writer = model._ensure_fixed_ring_writer(
        min_seqs=num_dec + num_ctx,
        min_blocks=max([1, int(btable_t.shape[1]), *(int(g.shape[1]) for _, g in extra_all)]) if (extra_all or int(btable_t.shape[1]) > 0) else 0,
        min_tokens=max(1, total),
        group_tags=tuple([primary_tag or "full"] + [t for t, _ in extra_all if t != (primary_tag or "full")]),
    )
    if model.supports_mixed_pd_step:
        if not model._logged_mixed_pd_mode:
            model._logged_mixed_pd_mode = True
            print("[tpu-mixed-pd] executing native single-graph MODE_MIXED", flush=True)
        pl, binding = build_fixed_step_payload(
            model, writer, step_id=model._next_step_id(), token_ids=tok_t, positions=all_pos,
            seq_lens=all_s, q_lens=all_q, block_tables=btable_t, request_ids=all_r, extra_groups=extra_all,
            mode=MODE_MIXED, hiddens_wire=encode_hiddens_wire(hiddens, WorkerRequestError) if has_h else None,
            mm_fields=_extract_mm_tuple_fields(inputs, total),
        )
        return dispatch_forward_payload(model, pl, raw_attn, inputs, attn, MODE_MIXED, all_q, outputs_cls, ring_binding=binding)

    if not model._logged_mixed_pd_mode:
        model._logged_mixed_pd_mode = True
        print("[tpu-mixed-pd] executing split prefill-then-decode fallback", flush=True)
    if has_h and hiddens.dim() == 2 and hiddens.size(0) != total:
        raise WorkerRequestError(f"input_hiddens row count {hiddens.size(0)} != total_tokens {total}")
    dec_hw, ctx_hw = (encode_hiddens_wire(hiddens[:num_dec], WorkerRequestError), encode_hiddens_wire(hiddens[num_dec:], WorkerRequestError)) if has_h else (None, None)
    pos_pre = all_pos[:, num_dec:] if all_pos.ndim == 2 else all_pos[num_dec:]
    pos_dec = all_pos[:, :num_dec] if all_pos.ndim == 2 else all_pos[:num_dec]
    ctx_ex = [(t, g[num_dec : num_dec + num_ctx]) for t, g in extra_all]
    dec_ex = [(t, g[:num_dec]) for t, g in extra_all]
    ctx_mm = _extract_mm_tuple_fields(inputs, total, token_offset=num_dec, token_limit=total - num_dec)
    dec_mm = _extract_mm_tuple_fields(inputs, total, token_offset=0, token_limit=num_dec)
    def _ctx_factory() -> Tuple[FixedStepWireParams, FixedStepSlotBinding]:
        return build_fixed_step_payload(
            model, writer, step_id=model._next_step_id(), token_ids=tok_t[num_dec:], positions=pos_pre,
            seq_lens=ctx_s, q_lens=ctx_q, block_tables=btable_t[num_dec : num_dec + num_ctx],
            request_ids=ctx_r, extra_groups=ctx_ex, mode=MODE_PREFILL, hiddens_wire=ctx_hw,
            mm_fields=ctx_mm, is_partial_batch=True,
        )
    def _dec_factory() -> Tuple[FixedStepWireParams, FixedStepSlotBinding]:
        return build_fixed_step_payload(
            model, writer, step_id=model._next_step_id(), token_ids=tok_t[:num_dec], positions=pos_dec,
            seq_lens=dec_s, q_lens=dec_q, block_tables=btable_t[:num_dec],
            request_ids=dec_r, extra_groups=dec_ex, mode=MODE_DECODE, hiddens_wire=dec_hw,
            mm_fields=dec_mm, is_partial_batch=True,
        )
    specs = [
        ChunkedPayloadSpec(payload=None, raw_attn=raw_attn, mode=MODE_PREFILL, q_lens=ctx_q, payload_factory=_ctx_factory),
        ChunkedPayloadSpec(payload=None, raw_attn=raw_attn, mode=MODE_DECODE, q_lens=dec_q, payload_factory=_dec_factory),
    ]
    out_pre, out_dec = pipeline_chunked_payloads(model, specs, inputs, attn, outputs_cls)
    return _merge_outputs(out_dec, out_pre, outputs_cls)
