"""TpuProxyModel: TPU proxy implementing the C++ PyWrappedModel forward contract."""

import array
from dataclasses import replace
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch

from rtp_llm.models_py.model_desc.block_map import get_attention_inputs_value
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.ops.compute_ops import PyModelInitResources, PyModelInputs, PyModelOutputs

from ...protocol import (
    AUX_HIDDEN_STATES_KEY, DEVICE_HIDDEN_HANDLE_KEY, INPUT_CACHE_DEVICE_HIDDEN, INPUT_COMPUTE_LM_HEAD,
    INPUT_LAST_TOKEN_ONLY, INPUT_SKIP_WIRE_HIDDEN, METHOD_KV_FREE, METHOD_RELEASE_REQUEST,
    MODE_DECODE, MODE_PREFILL, SYNC_DEBUG_LOG_PREFIX, SubmitAck, TensorPayload, WIRE_HIDDEN_SKIPPED_KEY,
    WorkerClient, WorkerRemoteError, WorkerRequestError,
)
from ..config.engine_config import resolve_sync_debug
from .async_forward import AsyncForwardConsumer, resolve_enabled
from .kv_sync import NativePdBridge, proxy_forward_store_hook


class _TpuFmhaPlaceholder:
    def __init__(self, kv_cache, page_size: int):
        self.kv_cache, self.page_size = kv_cache, page_size


class TpuProxyModel(GptModelBase):
    """Proxy model bridging the C++ inference engine and remote TPU worker."""

    recoverable_forward_error_type = WorkerRequestError
    supports_mixed_prefill_decode = True
    supports_mixed_pd_step = is_draft_model = False
    TRANSPORT_V1_BRIDGE, TRANSPORT_ASYNC_CONSUMER, TRANSPORT_V1_DIRECT = "v1_bridge", "async_consumer", "v1_direct"

    config: Any = None
    kv_cache: Any = None
    _worker_addr: Tuple[str, int] = ("127.0.0.1", 9790)
    _kv_cache_tag: Optional[str] = None
    _kv_cache_head_dim: Optional[int] = None
    _capture_aux_hidden: bool = False
    _native_pd_layout: Optional[str] = None
    _native_pd_tags: Optional[Tuple[str, ...]] = None
    _native_pd_tag_map: Optional[Dict[str, str]] = None
    _native_pd_expected_block_bytes: Optional[Dict[str, int]] = None
    _client: Optional["WorkerClient"] = None
    _async_forward: Optional["AsyncForwardConsumer"] = None
    _last_device_hidden_handle: Optional[int] = None
    _page_size: int = 128
    _native_pd_bridge: Optional["NativePdBridge"] = None
    _forward_transport: Optional[str] = None
    _kv_copy_mirror_skip_reason: Optional[str] = None
    _logged_mixed_pd_mode: bool = False
    _parallel_cfg: Any = None
    _tp_size = _ep_size = _dp_size = _pp_size = _cp_size = _world_size = 1
    _world_rank = _tp_rank = _tp_root_rank = 0
    _tp_group: Any = None
    supports_pd_prefix_cache: bool = False
    supports_layer_scoped_kv_copy: bool = False
    supports_draft_kv_sync: bool = False
    supports_device_lm_head: bool = False
    supports_device_sampling: bool = False
    _max_prefill_tokens: Optional[int] = None
    _suppress_tp_store_hook: bool = False
    sync_debug: bool = False
    _fixed_ring_writer: Optional[Any] = None
    _fixed_ring_epoch_sent: int = -1
    _fixed_step_seq: int = 0
    _local_dp_size: int = 1
    _local_dp_rank: int = 0
    _dp_max_seqs_per_rank: int = 0
    _dp_proxy_client: Any = None
    _worker_caps: Optional[Dict[str, Any]] = None
    _worker_caps_probe: bool = False

    def __init__(
        self, config, parallelism_config, weight, max_generate_batch_size: int,
        fmha_config=None, py_hw_kernel_config=None, device_resource_config=None,
        worker_addr: Optional[Tuple[str, int]] = None, kv_cache_tag: Optional[str] = None,
        kv_cache_head_dim: Optional[int] = None, capture_aux_hidden: bool = False,
        native_pd_layout: Optional[str] = None, native_pd_tags: Optional[Tuple[str, ...]] = None,
        native_pd_tag_map: Optional[Dict[str, str]] = None, native_pd_expected_block_bytes: Optional[Dict[str, int]] = None,
        supports_pd_prefix_cache: bool = False, max_prefill_tokens: Optional[int] = None,
        supports_device_lm_head: bool = False, supports_device_sampling: bool = False,
    ):
        del device_resource_config
        super().__init__(config, parallelism_config, weight, max_generate_batch_size=max_generate_batch_size, fmha_config=fmha_config, py_hw_kernel_config=py_hw_kernel_config)
        self._disable_capture_context()
        if worker_addr is None:
            from rtp_llm.tpu.engine.config.engine_config import cfg_int
            from rtp_llm.tpu.engine.runtime.spawn import resolved_worker_addr
            addr = resolved_worker_addr() or ("127.0.0.1", cfg_int(None, "worker_port", 9790))
        else:
            addr = worker_addr
        self._worker_addr, self._kv_cache_tag = addr, kv_cache_tag
        self._kv_cache_head_dim = None if kv_cache_head_dim is None else int(kv_cache_head_dim)
        self._capture_aux_hidden, self._native_pd_layout = bool(capture_aux_hidden), native_pd_layout
        self._native_pd_tags = tuple(native_pd_tags) if native_pd_tags else None
        self._native_pd_tag_map = dict(native_pd_tag_map) if native_pd_tag_map else None
        self._native_pd_expected_block_bytes = dict(native_pd_expected_block_bytes) if native_pd_expected_block_bytes else None
        self.supports_pd_prefix_cache = bool(supports_pd_prefix_cache)
        if max_prefill_tokens is not None and int(max_prefill_tokens) <= 0:
            raise ValueError(f"max_prefill_tokens must be positive, got {max_prefill_tokens!r}")
        self._max_prefill_tokens = None if max_prefill_tokens is None else int(max_prefill_tokens)
        self._client = self._fetch_client = self._async_forward = self._forward_transport = None
        self._owns_client = True
        self.sync_debug = resolve_sync_debug()
        if self.sync_debug:
            logging.getLogger(__name__).warning(
                "%s sync_debug=True enabled on TpuProxyModel: forcing in_flight=1 and allowing sync forward",
                SYNC_DEBUG_LOG_PREFIX,
            )
        self._fixed_ring_writer = None
        self._fixed_ring_epoch_sent = -1
        self._fixed_step_seq = 0
        self._suppress_tp_store_hook = False
        self._draft_kv_models: List["TpuProxyModel"] = []
        self._dev_handles_by_rpc: Dict[int, int] = {}
        self._pending_target_dev_handles: List[int] = []
        self._pending_target_dev_handle: Optional[int] = None
        self._page_size = self._resolve_init_page_size(config)
        from rtp_llm.tpu.engine.proxy.parallel import configure_proxy_parallelism

        configure_proxy_parallelism(self, parallelism_config)
        tp_distributed = int(self._tp_size or 1) > 1 and int(self._world_size or 1) > 1
        self.supports_device_lm_head = bool(supports_device_lm_head) and not tp_distributed
        self.supports_device_sampling = bool(supports_device_sampling) and not tp_distributed
        self._native_pd_bridge = NativePdBridge(addr)
        from rtp_llm.tpu.engine.config.parallel_config import resolve_local_dp

        self._local_dp_size, self._local_dp_rank = resolve_local_dp(parallelism_config)
        self._worker_caps, self._worker_caps_probe = None, True
        if self._local_dp_size > 1:
            from rtp_llm.tpu.engine.proxy.dp_proxy_client import install_bridge_translation

            self._dp_max_seqs_per_rank = int(max_generate_batch_size or 0)
            install_bridge_translation(self._native_pd_bridge, addr, self._local_dp_rank)

    def _new_worker_client(self) -> "WorkerClient":
        if int(self._local_dp_size) > 1:
            from rtp_llm.tpu.engine.proxy.dp_proxy_client import DpRankWorkerClient, DpTopology, dp_client

            return DpRankWorkerClient(self._worker_addr[0], int(self._worker_addr[1]), DpTopology(self._local_dp_rank, dp_client))
        return WorkerClient(*self._worker_addr)

    def _next_step_id(self) -> int:
        seq = (int(self._fixed_step_seq) if "_fixed_step_seq" in dir(self) else 0) + 1
        self._fixed_step_seq = seq
        return seq

    def _ensure_fixed_ring_writer(
        self,
        *,
        min_seqs: int = 1,
        min_blocks: int = 0,
        min_tokens: int = 1,
        group_tags: Tuple[str, ...] = ("full",),
        max_in_flight: int = 2,
        min_mtp_draft_blocks: int = 0,
        min_mtp_steps: int = 0,
        max_mtp_steps: int = 0,
    ) -> Any:
        writer = self._fixed_ring_writer if "_fixed_ring_writer" in dir(self) else None
        if writer is None:
            from rtp_llm.tpu.engine.proxy.fixed_step_buffer import FixedStepRingWriter
            depth = max(8, int(max_in_flight) + 2)
            writer = FixedStepRingWriter(
                max_seqs=max(1, int(min_seqs)),
                max_blocks_per_seq=max(0, int(min_blocks)),
                max_tokens=max(1, int(min_tokens)),
                group_tags=tuple(group_tags) or ("full",),
                max_in_flight=max(2, int(max_in_flight)),
                ring_depth=depth,
                max_mtp_draft_blocks=max(0, int(min_mtp_draft_blocks)),
                max_mtp_steps=max(0, int(max_mtp_steps), int(min_mtp_steps)),
            )
            self._fixed_ring_writer = writer
        return writer

    def _handshake_fixed_ring(self, writer: Any) -> None:
        sent_ep = int(self._fixed_ring_epoch_sent) if "_fixed_ring_epoch_sent" in dir(self) else -1
        if sent_ep == int(writer.spec.epoch):
            return
        prev_ep = int(writer.spec.epoch)
        if self._native_pd_bridge is not None and bool(self._native_pd_bridge.enabled):
            res = self._native_pd_bridge.init_fixed_ring(writer.spec)
            writer.set_shm_ready(bool(type(res) is dict and "shm_ready" in res and res["shm_ready"]))
            if int(writer.spec.epoch) != prev_ep:
                self._native_pd_bridge.init_fixed_ring(writer.spec, force_tcp=True)
            self._fixed_ring_epoch_sent = int(writer.spec.epoch)
            return
        self._client = self._client or WorkerClient(*self._worker_addr)
        cname = type(self._client).__name__
        if (cname == "FakeWorkerClient" and "init_fixed_ring" not in (self._client.handlers or {})) or cname == "SimpleNamespace":
            writer.set_shm_ready(False)
            self._fixed_ring_epoch_sent = int(writer.spec.epoch)
            return
        res = self._client.init_fixed_ring(writer.spec)
        writer.set_shm_ready(bool(type(res) is dict and "shm_ready" in res and res["shm_ready"]))
        if int(writer.spec.epoch) != prev_ep:
            self._client.init_fixed_ring(writer.spec, force_tcp=True)
        self._fixed_ring_epoch_sent = int(writer.spec.epoch)

    def close(self) -> None:
        if "_async_forward" in dir(self) and self._async_forward is not None:
            self._async_forward.retire_active_slots()
        w = self._fixed_ring_writer if "_fixed_ring_writer" in dir(self) else None
        self._fixed_ring_writer = None
        self._fixed_ring_epoch_sent = -1
        if w is not None:
            w.close()
        fc = self._fetch_client if "_fetch_client" in dir(self) else None
        if "_fetch_client" in dir(self):
            self._fetch_client = None
        if fc is not None and "_owns_client" in dir(self) and bool(self._owns_client):
            fc.close()

    def __del__(self) -> None:
        w = self._fixed_ring_writer if "_fixed_ring_writer" in dir(self) else None
        self._fixed_ring_writer = None
        if w is not None:
            try:
                w.close()
            except Exception:
                pass

    def register_draft_kv_model(self, draft_model: Optional["TpuProxyModel"]) -> None:
        if draft_model is None or draft_model is self or "supports_draft_kv_sync" not in dir(draft_model):
            return
        if not bool(draft_model.supports_draft_kv_sync):
            return
        if "_draft_kv_models" not in dir(self):
            self._draft_kv_models = []
        if draft_model not in self._draft_kv_models:
            self._draft_kv_models.append(draft_model)
        draft_model._target_kv_model = self

    @staticmethod
    def _resolve_init_page_size(config: Any) -> int:
        if "TPU_PAGE_SIZE" in os.environ and str(os.environ["TPU_PAGE_SIZE"]).strip():
            return int(str(os.environ["TPU_PAGE_SIZE"]).strip())
        if config is not None and config.attn_config is not None:
            tpb = config.attn_config.tokens_per_block
            if type(tpb) is int and tpb > 0:
                return tpb
        return 128

    @property
    def supports_async_forward(self) -> bool:
        return self._resolve_forward_transport() == self.TRANSPORT_ASYNC_CONSUMER

    def _resolve_forward_transport(self) -> str:
        if self._forward_transport is not None:
            return self._forward_transport
        bridge, async_gate = self._native_pd_bridge, resolve_enabled()
        eff_sync_debug = bool(self.sync_debug) if "sync_debug" in dir(self) else resolve_sync_debug()
        from rtp_llm.tpu.engine.proxy.parallel import resolve_proxy_transport

        transport, warning = resolve_proxy_transport(self, async_gate=async_gate, transport_v1_direct=self.TRANSPORT_V1_DIRECT, transport_v1_bridge=self.TRANSPORT_V1_BRIDGE, transport_async_consumer=self.TRANSPORT_ASYNC_CONSUMER, sync_debug=eff_sync_debug)
        if warning:
            print(warning, flush=True)
        self._forward_transport = transport
        print(f"[tpu-proxy] forward transport resolved: {transport} (bridge={'absent' if bridge is None else ('enabled' if bool(bridge.enabled) else 'present')}, async_gate={int(async_gate)}, sync_debug={int(eff_sync_debug)})", flush=True)
        return transport

    def _ensure_async_consumer(self) -> "AsyncForwardConsumer":
        bridge = self._native_pd_bridge
        eff_sync_debug = bool(self.sync_debug) if "sync_debug" in dir(self) else resolve_sync_debug()
        if bridge is not None and bool(bridge.enabled):
            if self._async_forward is None:
                if "_ensure_fetch_conn" in dir(bridge):
                    self._async_forward = AsyncForwardConsumer(lambda: self._native_pd_bridge, fetch_client_getter=lambda: self._native_pd_bridge._ensure_fetch_conn(), sync_debug=eff_sync_debug)
                else:
                    self._async_forward = AsyncForwardConsumer(lambda: self._native_pd_bridge, sync_debug=eff_sync_debug)
        else:
            self._client = self._client or WorkerClient(*self._worker_addr)
            if self._async_forward is None:
                if "_owns_client" in dir(self) and bool(self._owns_client) and type(self._client) is WorkerClient:
                    fc = self._fetch_client if ("_fetch_client" in dir(self) and self._fetch_client is not None) else WorkerClient(*self._worker_addr)
                    self._fetch_client = fc
                    self._async_forward = AsyncForwardConsumer(lambda: self._client, fetch_client_getter=lambda: self._fetch_client, sync_debug=eff_sync_debug)
                else:
                    self._async_forward = AsyncForwardConsumer(lambda: self._client, sync_debug=eff_sync_debug)
        return self._async_forward

    def _record_dev_handle(self, res: Any) -> None:
        if type(res) is dict and DEVICE_HIDDEN_HANDLE_KEY in res and res[DEVICE_HIDDEN_HANDLE_KEY] is not None:
            self._last_device_hidden_handle = int(res[DEVICE_HIDDEN_HANDLE_KEY])

    def _save_dev_handle_by_rpc(self, rpc_handle: int, dev_hdl: int) -> None:
        by_rpc = self._dev_handles_by_rpc if "_dev_handles_by_rpc" in dir(self) else {}
        key = int(rpc_handle)
        by_rpc.pop(key, None)
        by_rpc[key] = int(dev_hdl)
        while len(by_rpc) > 256:
            by_rpc.pop(next(iter(by_rpc)), None)
        self._dev_handles_by_rpc = by_rpc

    @staticmethod
    def _input_sampling_flags(inputs: PyModelInputs) -> Tuple[bool, bool]:
        in_dirs = dir(inputs)
        return (
            bool(inputs.compute_lm_head) if "compute_lm_head" in in_dirs else False,
            bool(inputs.return_sampled_tokens) if "return_sampled_tokens" in in_dirs else False,
        )

    @staticmethod
    def _input_need_all_logits(inputs: PyModelInputs) -> bool:
        return bool(inputs.need_all_logits) if "need_all_logits" in dir(inputs) else False

    def _should_skip_wire_hidden(self, inputs: PyModelInputs, want_lm: bool, drafts: Any) -> bool:
        return (
            want_lm
            and not bool(self._capture_aux_hidden)
            and self._no_full_hidden_requested(inputs)
            and self._can_skip_wire_hidden(drafts)
        )

    @staticmethod
    def _no_full_hidden_requested(inputs: PyModelInputs) -> bool:
        return (
            not bool(inputs.capture_hidden_states)
            and not bool(inputs.need_all_hidden_states)
            and not bool(inputs.need_all_logits)
        )

    def _can_skip_wire_hidden(self, drafts: List[Any]) -> bool:
        if bool(self.is_draft_model) or not bool(self._capture_aux_hidden):
            return True
        if not drafts:
            return False
        return all(
            "_dspark_phase" not in dir(d)
            and (
                not ("mtp_commit_and_propose_batch" in dir(d) and d.mtp_commit_and_propose_batch is None)
                or ("supports_draft_kv_sync" in dir(d) and bool(d.supports_draft_kv_sync))
            )
            for d in drafts
        )

    def _enqueue_target_dev_handle(self, dev_hdl: int, *, clear_existing: bool = False) -> None:
        q = list(self._pending_target_dev_handles) if ("_pending_target_dev_handles" in dir(self) and not clear_existing) else []
        q.append(int(dev_hdl))
        self._pending_target_dev_handles = q
        self._pending_target_dev_handle = q[0]

    def _pop_target_dev_handle(self) -> Optional[int]:
        q = self._pending_target_dev_handles if "_pending_target_dev_handles" in dir(self) else None
        direct = self._pending_target_dev_handle if "_pending_target_dev_handle" in dir(self) else None
        if q:
            head = int(q.pop(0))
            self._pending_target_dev_handle = q[0] if q else None
            return head
        if direct is not None:
            self._pending_target_dev_handle = None
            return int(direct)
        return None

    @staticmethod
    def _clear_draft_target_dev_handles(drafts: List[Any]) -> None:
        for d in drafts:
            if "_pending_target_dev_handles" in dir(d):
                d._pending_target_dev_handles = []
            d._pending_target_dev_handle = None

    def _push_draft_target_dev_handle(self, dev_hdl: int, *, clear_existing: bool = False) -> None:
        drafts = self._draft_kv_models if "_draft_kv_models" in dir(self) else ()
        for d in drafts:
            if "_enqueue_target_dev_handle" in dir(d):
                d._enqueue_target_dev_handle(int(dev_hdl), clear_existing=clear_existing)
            else:
                d._pending_target_dev_handle = int(dev_hdl)

    def _record_fetched_dev_handle(self, rpc_handle: int, dev_hdl: int) -> None:
        self._save_dev_handle_by_rpc(rpc_handle, dev_hdl)
        self._last_device_hidden_handle = int(dev_hdl)
        self._push_draft_target_dev_handle(int(dev_hdl), clear_existing=False)

    def device_hidden_handle_for(self, rpc_handle: int) -> Optional[int]:
        by_rpc = self._dev_handles_by_rpc if "_dev_handles_by_rpc" in dir(self) else {}
        if int(rpc_handle) in by_rpc:
            return int(by_rpc[int(rpc_handle)])
        af = self._async_forward if "_async_forward" in dir(self) else None
        if af is not None and "device_hidden_handle_for" in dir(af):
            return af.device_hidden_handle_for(int(rpc_handle))
        return None

    def _client_forward(self, payload: Any, *, ring_binding: Optional[Any] = None) -> dict:
        transport, bridge = self._resolve_forward_transport(), self._native_pd_bridge
        eff_sync_debug = bool(self.sync_debug) if "sync_debug" in dir(self) else resolve_sync_debug()
        from rtp_llm.tpu.engine.proxy.async_forward import is_decode_payload
        from rtp_llm.tpu.protocol_fixed import FixedStepWireParams

        if transport != self.TRANSPORT_ASYNC_CONSUMER and is_decode_payload(payload) and not eff_sync_debug:
            if ring_binding is not None:
                ring_binding.retire()
            raise WorkerRequestError(f"TPU decode is async-only; synchronous transport {transport!r} is forbidden for decode")
        is_fixed = type(payload) is FixedStepWireParams
        if transport == self.TRANSPORT_V1_BRIDGE:
            assert bridge is not None
            try:
                return bridge.forward_fixed(payload) if is_fixed else bridge.forward(payload)
            finally:
                if ring_binding is not None:
                    ring_binding.retire()
        if transport == self.TRANSPORT_ASYNC_CONSUMER:
            res = self._ensure_async_consumer().forward(payload, ring_binding=ring_binding)
            self._record_dev_handle(res)
            return res
        try:
            self._client = self._client or WorkerClient(*self._worker_addr)
            return self._client.forward_fixed(payload) if is_fixed else self._client.forward(payload)
        finally:
            if ring_binding is not None:
                ring_binding.retire()

    def _client_forward_submit(self, payload: Any, *, client_window: int = 2, ring_binding: Optional[Any] = None) -> "SubmitAck":
        transport = self._resolve_forward_transport()
        if transport != self.TRANSPORT_ASYNC_CONSUMER:
            if ring_binding is not None:
                ring_binding.retire()
            raise WorkerRequestError(f"forward_submit requires async consumer transport, got {transport!r}")
        ack = self._ensure_async_consumer().submit_async(payload, client_window=client_window, ring_binding=ring_binding)
        if ack.device_hidden_handle is not None:
            self._save_dev_handle_by_rpc(ack.handle, ack.device_hidden_handle)
            self._last_device_hidden_handle = ack.device_hidden_handle
        return ack

    def _client_forward_fetch(self, handle: Optional[int] = None, *, block: bool = True, timeout_ms: Optional[int] = None) -> dict:
        res = self._ensure_async_consumer().fetch_async(handle, block=block, timeout_ms=timeout_ms)
        self._record_dev_handle(res)
        if handle is not None and type(res) is dict and ("ready" not in res or res["ready"] is not False) and (DEVICE_HIDDEN_HANDLE_KEY in res and res[DEVICE_HIDDEN_HANDLE_KEY] is not None):
            self._save_dev_handle_by_rpc(handle, res[DEVICE_HIDDEN_HANDLE_KEY])
        return res

    def _rpc_client(self) -> Any:
        if int(self._local_dp_size) > 1:
            from rtp_llm.tpu.engine.proxy.dp_proxy_client import adapter_for

            return adapter_for(self)
        bridge = self._native_pd_bridge
        if bridge is not None and bool(bridge.enabled):
            return bridge
        self._client = self._client or WorkerClient(*self._worker_addr)
        return self._client

    def release_request(self, request_id: Any) -> bool:
        res = self._rpc_client().send_request(METHOD_RELEASE_REQUEST, {"request_id": request_id})
        return bool(type(res) is dict and "released" in res and res["released"])

    def kv_free(self, blocks: List[int], *, tag: Optional[str] = None) -> int:
        if not blocks:
            return 0
        params: Dict[str, Any] = {"blocks": [int(b) for b in blocks]}
        if tag is not None:
            params["tag"] = tag
        res = self._rpc_client().send_request(METHOD_KV_FREE, params)
        return int(res["freed_blocks"]) if (type(res) is dict and "freed_blocks" in res) else len(blocks)

    def _forward_draft_kv_sync(
        self, is_export: bool, request_id: int, blocks_by_tag: Dict[str, List[int]],
        remaining_timeout_ms: int, deadline: Optional[float],
    ) -> None:
        drafts = self._draft_kv_models if "_draft_kv_models" in dir(self) else ()
        if not drafts or not blocks_by_tag:
            return
        import time

        t_raw = int(remaining_timeout_ms)
        for draft in drafts:
            ntags = draft._native_pd_tags if "_native_pd_tags" in dir(draft) else None
            ktag = draft._kv_cache_tag if "_kv_cache_tag" in dir(draft) else None
            allowed = tuple(ntags) if ntags else ((ktag,) if ktag else ())
            if not allowed:
                continue
            draft_blocks = {tag: ids for tag, ids in blocks_by_tag.items() if tag in allowed and ids}
            if not draft_blocks:
                continue
            rem_ms = max(1, int((deadline - time.monotonic()) * 1000.0)) if deadline is not None else t_raw
            if is_export:
                draft.on_kv_cache_export(request_id, draft_blocks, rem_ms)
            else:
                draft.on_kv_cache_loaded(request_id, draft_blocks, rem_ms)

    def on_kv_cache_export(self, request_id: int, blocks_by_tag: Dict[str, List[int]], remaining_timeout_ms: int) -> None:
        """Export completed TPU HBM KV blocks into host staging buffers before Memory/Disk admission."""
        if not blocks_by_tag or not any(blocks_by_tag.values()):
            return
        import time

        t_raw = int(remaining_timeout_ms)
        deadline = (time.monotonic() + t_raw / 1000.0) if t_raw > 0 else None
        bridge = self._native_pd_bridge
        if bridge is not None:
            from rtp_llm.tpu.engine.proxy.kv_sync import resolve_native_pd_layers

            pd_spec = resolve_native_pd_layers(self)
            bridge.export_local_cache(
                self.kv_cache,
                request_id,
                blocks_by_tag,
                remaining_timeout_ms,
                tag=pd_spec.tag,
                head_dim=pd_spec.head_dim,
                tags=pd_spec.tags,
                layout=pd_spec.layout,
                tag_map=pd_spec.tag_map,
                **({"expected_by_tag": pd_spec.expected_block_bytes} if pd_spec.expected_block_bytes else {}),
            )
        self._forward_draft_kv_sync(True, request_id, blocks_by_tag, t_raw, deadline)

    def on_kv_cache_loaded(self, request_id: int, blocks_by_tag: Dict[str, List[int]], remaining_timeout_ms: int):
        if not blocks_by_tag or not any(blocks_by_tag.values()):
            return
        import time

        t_raw = int(remaining_timeout_ms)
        deadline = (time.monotonic() + t_raw / 1000.0) if t_raw > 0 else None
        bridge = self._native_pd_bridge
        if bridge is not None:
            from rtp_llm.tpu.engine.proxy.kv_sync import resolve_native_pd_layers

            pd_spec = resolve_native_pd_layers(self)
            bridge.import_loaded(
                self.kv_cache,
                request_id,
                blocks_by_tag,
                remaining_timeout_ms,
                tag=pd_spec.tag,
                head_dim=pd_spec.head_dim,
                tags=pd_spec.tags,
                layout=pd_spec.layout,
                tag_map=pd_spec.tag_map,
            )
        self._forward_draft_kv_sync(False, request_id, blocks_by_tag, t_raw, deadline)

    def on_kv_cache_copy(self, mapping: "torch.Tensor", group_tags):
        """Mirror allocator page copies in worker KV before forward (single- or multi-group)."""
        def skip_mirror(reason: str):
            if self._kv_copy_mirror_skip_reason is None:
                self._kv_copy_mirror_skip_reason = reason[:512]
                print(f"[tpu-proxy] kv copy mirror skipped: {reason} (group_tags={list(group_tags)})", flush=True)

        def _make_copy_hdr(src: List[int], dst: List[int], tag_lbl: str) -> Any:
            import struct
            from rtp_llm.tpu.protocol_fixed import KvCopyBatchHeader
            raw = b"".join(struct.pack("<iii", 0, int(s), int(d)) for s, d in zip(src, dst))
            return KvCopyBatchHeader(group_tags=(str(tag_lbl),), num_ops=len(src), mapping_bytes=raw)

        def _dispatch_copy(src: List[int], dst: List[int], *, layers: Optional[List[int]] = None, tag_lbl: str = "default") -> None:
            if self._native_pd_bridge is not None:
                if layers is None and ("copy_blocks_header" in dir(self._native_pd_bridge) or NativePdBridge in type(self._native_pd_bridge).__mro__):
                    self._native_pd_bridge.copy_blocks_header(_make_copy_hdr(src, dst, tag_lbl))
                else:
                    self._native_pd_bridge.copy_blocks(src, dst) if layers is None else self._native_pd_bridge.copy_blocks(src, dst, layers=layers)
            else:
                self._client = self._client or self._new_worker_client()
                if layers is None and ("kv_copy_fixed" in dir(self._client) or WorkerClient in type(self._client).__mro__):
                    res = self._client.kv_copy_fixed(_make_copy_hdr(src, dst, tag_lbl))
                else:
                    res = self._client.kv_copy(src, dst) if layers is None else self._client.kv_copy(src, dst, layers=layers)
                if type(res) is not dict or ("copied_blocks" not in res or res["copied_blocks"] != len(src)) or ("completed" not in res or res["completed"] is not True):
                    raise RuntimeError("worker did not acknowledge completed KV copy")

        def apply_copy():
            if mapping.device.type != "cpu" or mapping.dtype != torch.int32 or mapping.ndim != 2 or mapping.shape[1] != 3:
                raise ValueError("KV copy mapping must be CPU int32 [N,3]")
            if not mapping.numel():
                return
            if self.kv_cache is None:
                raise RuntimeError("TPU KV copy requires the engine KV cache host views")
            tag_list = [str(t) for t in group_tags]
            if not tag_list:
                skip_mirror("TPU KV copy received empty group_tags")
                return
            kv_tag = self._kv_cache_tag if "_kv_cache_tag" in dir(self) else None
            kv_hd = self._kv_cache_head_dim if "_kv_cache_head_dim" in dir(self) else None
            pd_layout = self._native_pd_layout if "_native_pd_layout" in dir(self) else None
            ntags = self._native_pd_tags if "_native_pd_tags" in dir(self) else None
            from rtp_llm.tpu.engine.proxy.parallel import tensor_to_bytes
            arr = array.array("i")
            arr.frombytes(tensor_to_bytes(mapping.contiguous()))
            rows = [(int(arr[i]), int(arr[i + 1]), int(arr[i + 2])) for i in range(0, len(arr), 3)]
            if len(tag_list) == 1 and not ntags:
                try:
                    tag, layers = NativePdBridge._layers(self.kv_cache, tag=kv_tag, head_dim=kv_hd, layout=pd_layout)
                except (RuntimeError, ValueError) as exc:
                    skip_mirror(str(exc))
                    return
                if tag_list != [tag]:
                    skip_mirror(f"TPU KV copy requires one matching MHA cache tag; engine={tag!r} vs allocator={tag_list}")
                    return
                if any(row[0] != 0 for row in rows):
                    raise ValueError("KV copy mapping has an invalid cache group index")
                cap, src, dst = layers[0][1].shape[0], [r[1] for r in rows], [r[2] for r in rows]
                if any(b <= 0 or b >= cap for b in src + dst):
                    raise ValueError("KV copy mapping has a page outside the allocated pool")
                if len(set(dst)) != len(dst):
                    raise ValueError("KV copy target pages must be unique")
                _dispatch_copy(src, dst, tag_lbl=tag)
                return
            from rtp_llm.tpu.engine.proxy.kv_sync import resolve_transfer_plans
            try:
                plans = resolve_transfer_plans(self.kv_cache, tags=tag_list, head_dim=kv_hd, layout=pd_layout)
            except (RuntimeError, ValueError) as exc:
                skip_mirror(str(exc))
                return
            if [p.tag for p in plans] != tag_list or (ntags and not set(tag_list).issubset(set(ntags))):
                skip_mirror(f"TPU KV copy cache tags mismatch; engine={ntags or [p.tag for p in plans]!r} vs allocator={tag_list}")
                return
            if any(not (0 <= row[0] < len(tag_list)) for row in rows):
                raise ValueError("KV copy mapping has an invalid cache group index")
            by_grp: Dict[int, List[Tuple[int, int]]] = {}
            for gidx, s_blk, d_blk in rows:
                by_grp.setdefault(int(gidx), []).append((int(s_blk), int(d_blk)))
            seen_ops: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
            for gidx, pairs in by_grp.items():
                cap = plans[gidx].capacity
                g_src, g_dst = [p[0] for p in pairs], [p[1] for p in pairs]
                if any(b <= 0 or b >= cap for b in g_src + g_dst):
                    raise ValueError("KV copy mapping has a page outside the allocated pool")
                if len(set(g_dst)) != len(g_dst):
                    raise ValueError("KV copy target pages must be unique")
                key = (tuple(g_src), tuple(g_dst))
                if key not in seen_ops:
                    seen_ops.append(key)
            if len(seen_ops) > 1 or (len(tag_list) > 1 and by_grp and len(by_grp) != len(tag_list)) or (ntags and len(tag_list) < len(ntags)):
                layer_scoped = bool(self.supports_layer_scoped_kv_copy) if "supports_layer_scoped_kv_copy" in dir(self) else False
                if layer_scoped and by_grp:
                    per_grp_layers = {gi: [int(e.layer_id) for e in plans[gi].entries] for gi in range(len(plans))}
                    chk_plans = resolve_transfer_plans(self.kv_cache, tags=list(ntags), head_dim=kv_hd, layout=pd_layout) if (ntags and len(tag_list) < len(ntags)) else plans
                    all_layers = [int(e.layer_id) for p in chk_plans for e in p.entries]
                    if all(bool(per_grp_layers[gidx]) for gidx in by_grp) and len(set(all_layers)) == len(all_layers):
                        for gidx, pairs in sorted(by_grp.items()):
                            _dispatch_copy([p[0] for p in pairs], [p[1] for p in pairs], layers=per_grp_layers[gidx])
                        return
                if len(seen_ops) > 1 or (len(tag_list) > 1 and by_grp and len(by_grp) != len(tag_list)) or (ntags and len(tag_list) < len(ntags)):
                    raise ValueError("KV copy mapping has distinct or partial-group (src, dst) block pairs across cache groups; tagless kv_copy cannot scope per group")
            if seen_ops:
                _dispatch_copy(list(seen_ops[0][0]), list(seen_ops[0][1]))

        if self._tp_size == 1:
            apply_copy()
            return
        import torch.distributed as dist

        if not dist.is_initialized():
            raise RuntimeError("TPU KV copy requires initialized TP communication")
        status, error = torch.zeros(1, dtype=torch.int32), None
        if int(self._tp_rank) == 0:
            try:
                apply_copy()
            except Exception as exc:
                status[0], error = 1, exc
        group = self._tp_group
        if group is None and int(self._world_size or 1) > int(self._tp_size or 1):
            from rtp_llm.tpu.engine.proxy.parallel import resolve_tp_group
            group = self._tp_group = resolve_tp_group(int(self._world_size), int(self._tp_size))
        dist.broadcast(status, src=int(self._tp_root_rank), **({"group": group} if group is not None else {}))
        if status.item():
            raise WorkerRemoteError("TPU allocator KV copy failed on rank zero") from error

    @staticmethod
    def _input_hiddens_wire(inputs: PyModelInputs) -> Optional[tuple]:
        from rtp_llm.tpu.engine.proxy.parallel import encode_hiddens_wire
        return encode_hiddens_wire(inputs.input_hiddens, WorkerRequestError)

    @staticmethod
    def _decode_hidden(result: dict) -> "torch.Tensor":
        if type(result) is dict and (
            (WIRE_HIDDEN_SKIPPED_KEY in result and result[WIRE_HIDDEN_SKIPPED_KEY] is True)
            or ("hidden_states" not in result or result["hidden_states"] is None)
        ):
            return torch.empty((0, 0), dtype=torch.bfloat16)
        from rtp_llm.tpu.engine.proxy.parallel import decode_wire_bfloat16
        return decode_wire_bfloat16(result["hidden_states"], "forward", TensorPayload)

    def _forward_tp_outputs_pair(self, payload: dict, raw_attn: Any, mode: str, store_hook: Any = None) -> Tuple["torch.Tensor", Optional["torch.Tensor"]]:
        import torch.distributed as dist
        if not dist.is_initialized():
            raise RuntimeError("TP>1 requires initialized torch.distributed (gloo) for TPU proxy broadcast")
        from rtp_llm.tpu.engine.proxy.parallel import forward_tp_broadcast
        effective_hook = (lambda *_a, **_kw: False) if self._suppress_tp_store_hook else (store_hook if store_hook is not None else proxy_forward_store_hook)
        return forward_tp_broadcast(self, payload, raw_attn, mode, aux_key=AUX_HIDDEN_STATES_KEY, tensor_payload_cls=TensorPayload, store_hook=effective_hook, req_err_cls=WorkerRequestError, remote_err_cls=WorkerRemoteError)

    def _forward_tp_outputs(self, payload: dict, raw_attn: Any, mode: str, store_hook: Any = None) -> "PyModelOutputs":
        hidden, aux = self._forward_tp_outputs_pair(payload, raw_attn, mode, store_hook=store_hook)
        return PyModelOutputs(hidden.contiguous(), mtp_target_hidden_states=aux.contiguous()) if aux is not None else PyModelOutputs(hidden.contiguous())

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        self.kv_cache = init_resource.kv_cache
        is_spec = bool(init_resource.is_speculative)
        if is_spec:
            self._capture_aux_hidden = True
        if self._native_pd_bridge is not None and (
            self._native_pd_bridge.enabled
            or (self._native_pd_bridge.role == "PDFUSION" and bool(self._native_pd_tags))
        ):
            if is_spec and self.is_draft_model and self.kv_cache is None:
                raise RuntimeError("native TPU PD speculative cache import is not implemented")
            if self.kv_cache is not None and (not self.is_draft_model or bool(self._native_pd_tags)):
                from rtp_llm.tpu.engine.proxy.kv_sync import resolve_native_pd_layers, resolve_transfer_plans
                pd_spec = resolve_native_pd_layers(self)
                if self._native_pd_tags:
                    plans = resolve_transfer_plans(self.kv_cache, tags=pd_spec.tags, head_dim=pd_spec.head_dim, layout=pd_spec.layout)
                    NativePdBridge.validate_expected_block_bytes(plans, self._native_pd_expected_block_bytes, tag_map=pd_spec.tag_map)
                else:
                    self._native_pd_bridge._layers(self.kv_cache, tag=pd_spec.tag, head_dim=pd_spec.head_dim, layout=pd_spec.layout)
        return True

    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False, cuda_graph_selection_mode: Any = None):
        del inputs, is_cuda_graph, cuda_graph_selection_mode
        return _TpuFmhaPlaceholder(self.kv_cache, self._page_size)

    def _extra_payload_inputs(self, block_tables, mode: str, num_seqs: int, seq_lens) -> Optional[Dict[str, Any]]:
        del block_tables, mode, num_seqs, seq_lens
        return None

    @staticmethod
    def _has_multimodal_features(mm: Any) -> bool:
        if mm is None:
            return False
        attrs = dir(mm)
        if "multimodal_features" in attrs:
            if mm.multimodal_features:
                return True
            if "mm_features_locs" in attrs:
                locs = mm.mm_features_locs
                if locs is not None:
                    return int(locs.numel()) > 0 if "numel" in dir(locs) else len(locs) > 0
            return False
        return True

    def _forward_chunked_prefill(
        self, inputs: PyModelInputs, attn: Any, raw_attn: Any, token_ids: Any,
        seq_lens: Any, q_lens: Any, blocks: Any, *,
        positions_override: Any = None, rids_override: Any = None,
        extra_groups_override: Any = None, hiddens_override: Any = None,
        call_store_hook: bool = True,
    ) -> PyModelOutputs:
        from rtp_llm.tpu.engine.proxy.mixed_pd import forward_chunked_prefill
        return forward_chunked_prefill(
            self, inputs, attn, raw_attn, token_ids, seq_lens, q_lens, blocks, PyModelOutputs,
            positions_override=positions_override, rids_override=rids_override,
            extra_groups_override=extra_groups_override, hiddens_override=hiddens_override,
            call_store_hook=call_store_hook, store_hook=proxy_forward_store_hook,
        )

    def _forward_mixed_budget_split(self, inputs: PyModelInputs, attn: Any, raw_attn: Any, tok_t: Any, prefs_t: Any, seqs_t: Any, inps_t: Any) -> PyModelOutputs:
        from rtp_llm.tpu.engine.proxy.mixed_pd import forward_mixed_budget_split
        return forward_mixed_budget_split(
            self, inputs, attn, raw_attn, tok_t, prefs_t, seqs_t, inps_t, PyModelOutputs,
            store_hook=proxy_forward_store_hook,
        )

    def _prepare_step_payload(
        self, inputs: PyModelInputs, *, allow_mixed: bool = False,
        skip_wire_hidden: bool = False, cache_device_hidden: bool = False, max_in_flight: int = 2,
    ) -> Tuple[Any, Any, Any, str, Any, Any, Optional[Any]]:
        from rtp_llm.tpu.engine.proxy.fixed_step_buffer import as_i32_cpu_tensor
        from rtp_llm.tpu.engine.proxy.mixed_pd import (
            _extract_mm_tuple_fields, _opt_i32, build_fixed_step_payload, extract_attn_step_tensors,
            extract_explicit_request_ids_tensor, forward_mixed_pd,
        )

        raw_attn = attn = get_attention_inputs_value(inputs)
        if type(attn) is dict:
            if not self._kv_cache_tag or self._kv_cache_tag not in attn:
                raise RuntimeError(f"hybrid attention_inputs (tags={sorted(attn)}) requires a kv_cache_tag binding")
            attn = attn[self._kv_cache_tag]
        tok_t = as_i32_cpu_tensor(inputs.input_ids, "input_ids").reshape(-1)
        is_tv = "is_target_verify" in dir(attn) and bool(attn.is_target_verify)
        total, mode = int(tok_t.numel()), (MODE_DECODE if is_tv else (MODE_PREFILL if attn.is_prefill else MODE_DECODE))
        prefs_t, seqs_t, inps_t = _opt_i32(attn.prefix_lengths, "prefix_lengths"), _opt_i32(attn.sequence_lengths, "sequence_lengths"), _opt_i32(attn.input_lengths, "input_lengths")
        if allow_mixed and int(seqs_t.numel()) > 0 and int(inps_t.numel()) > int(seqs_t.numel()):
            if self._max_prefill_tokens is not None and (total > self._max_prefill_tokens or bool((inps_t[int(seqs_t.numel()):] > self._max_prefill_tokens).any().item())):
                return self._forward_mixed_budget_split(inputs, attn, raw_attn, tok_t, prefs_t, seqs_t, inps_t), None, None, "", None, None, None
            return forward_mixed_pd(self, inputs, attn, raw_attn, tok_t, prefs_t, seqs_t, inps_t, PyModelOutputs), None, None, "", None, None, None
        n, seq_lens_t, q_lens_t, btable_t, phys_t, pos_t, extra_groups = extract_attn_step_tensors(
            inputs, attn, raw_attn, self._kv_cache_tag, tok_t=tok_t, prefs_t=prefs_t, seqs_t=seqs_t, inps_t=inps_t, mode=mode
        )
        if mode == MODE_PREFILL and not is_tv and self._max_prefill_tokens is not None and (total > self._max_prefill_tokens or bool((q_lens_t > self._max_prefill_tokens).any().item())):
            if not allow_mixed:
                raise WorkerRequestError(f"TPU forward_submit prefill tokens {total} exceeds max_prefill_tokens={self._max_prefill_tokens}")
            return self._forward_chunked_prefill(inputs, attn, raw_attn, tok_t, seq_lens_t, q_lens_t, btable_t, positions_override=pos_t, extra_groups_override=extra_groups), None, None, "", None, None, None
        rids_t, primary_tag = extract_explicit_request_ids_tensor(attn, n), (self._kv_cache_tag or "full")
        w_max = max([int(btable_t.shape[1]), *(int(g.shape[1]) for _, g in extra_groups)]) if (extra_groups or int(btable_t.shape[1]) > 0) else 0
        writer = self._ensure_fixed_ring_writer(
            min_seqs=max(1, n), min_blocks=w_max, min_tokens=max(1, total),
            group_tags=tuple([primary_tag] + [t for t, _ in extra_groups if t != primary_tag]),
            max_in_flight=max(2, int(max_in_flight)),
        )
        want_lm, want_sm = self._input_sampling_flags(inputs)
        pl, binding = build_fixed_step_payload(
            self, writer, step_id=self._next_step_id(), token_ids=tok_t, positions=pos_t,
            seq_lens=seq_lens_t, q_lens=q_lens_t, block_tables=btable_t, phys_block_tables=phys_t,
            request_ids=rids_t, extra_groups=extra_groups, mode=mode, is_target_verify=is_tv,
            hiddens_wire=None if skip_wire_hidden else self._input_hiddens_wire(inputs),
            skip_wire_hidden=bool(skip_wire_hidden), cache_device_hidden=bool(cache_device_hidden),
            mm_fields=_extract_mm_tuple_fields(inputs, total),
            compute_lm_head=want_lm, return_sampled_tokens=want_sm, need_all_logits=self._input_need_all_logits(inputs),
        )
        return pl, raw_attn, attn, mode, q_lens_t, seq_lens_t, binding

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        del fmha_impl
        pl, raw_attn, attn, mode, q_lens, seq_lens, binding = self._prepare_step_payload(inputs, allow_mixed=True)
        if attn is None:
            return pl
        try:
            drafts = self._draft_kv_models if "_draft_kv_models" in dir(self) else ()
            self._clear_draft_target_dev_handles(drafts)
            self._last_device_hidden_handle = None
            want_lm_head = bool(pl.compute_lm_head)
            no_full_hidden = self._no_full_hidden_requested(inputs)
            is_async = self._resolve_forward_transport() == self.TRANSPORT_ASYNC_CONSUMER
            can_skip_wire = self._can_skip_wire_hidden(drafts)
            is_tv = "is_target_verify" in dir(attn) and bool(attn.is_target_verify)
            skip_hidden_d2h = want_lm_head and no_full_hidden and can_skip_wire
            zero_d2h_aux = (
                bool(self._capture_aux_hidden) and bool(drafts) and can_skip_wire and mode == MODE_PREFILL
                and not is_tv and no_full_hidden and is_async and not want_lm_head
            )
            cache_dev_hidden = bool(self._capture_aux_hidden) and bool(drafts) and can_skip_wire and no_full_hidden and is_async and (zero_d2h_aux or skip_hidden_d2h)
            if zero_d2h_aux:
                pl = replace(pl, cache_device_hidden=True, last_token_only=True)
            else:
                eff_last = (skip_hidden_d2h and mode == MODE_PREFILL and not is_tv) or pl.last_token_only
                pl = replace(
                    pl,
                    skip_wire_hidden=skip_hidden_d2h or pl.skip_wire_hidden,
                    last_token_only=eff_last,
                    cache_device_hidden=cache_dev_hidden or pl.cache_device_hidden,
                )
            from rtp_llm.tpu.engine.proxy.mixed_pd import dispatch_forward_payload, log_prefix_reuse_if_hit
            log_prefix_reuse_if_hit(mode, q_lens, seq_lens)
            out = dispatch_forward_payload(self, pl, raw_attn, inputs, attn, mode, q_lens, PyModelOutputs, store_hook=proxy_forward_store_hook, ring_binding=binding)
            binding = None
            if cache_dev_hidden and self._last_device_hidden_handle is not None:
                self._push_draft_target_dev_handle(self._last_device_hidden_handle, clear_existing=True)
            return out
        finally:
            if binding is not None:
                binding.retire()

    def forward_submit(self, inputs: PyModelInputs, *, client_window: int = 2, skip_wire_hidden: bool = False, cache_device_hidden: bool = True) -> Tuple["SubmitAck", "ForwardFetchContext"]:
        """Non-blocking phase-1 forward enqueue returning ``(SubmitAck, fetch_context)``."""
        from rtp_llm.tpu.engine.proxy.mixed_pd import submit_forward_payload
        pl, raw_attn, attn, mode, q_lens, _seq_lens, binding = self._prepare_step_payload(
            inputs, skip_wire_hidden=skip_wire_hidden, cache_device_hidden=cache_device_hidden, max_in_flight=max(2, int(client_window)),
        )
        try:
            drafts = self._draft_kv_models if "_draft_kv_models" in dir(self) else ()
            can_skip_wire = self._can_skip_wire_hidden(drafts)
            if cache_device_hidden and can_skip_wire and not pl.cache_device_hidden:
                pl = replace(pl, cache_device_hidden=True)
            if skip_wire_hidden and can_skip_wire and self._no_full_hidden_requested(inputs) and not pl.skip_wire_hidden:
                pl = replace(pl, skip_wire_hidden=True)
            res = submit_forward_payload(self, pl, raw_attn, inputs, attn, mode, q_lens, client_window=client_window, cache_device_hidden=bool(cache_device_hidden and can_skip_wire), ring_binding=binding)
            binding = None
            return res
        finally:
            if binding is not None:
                binding.retire()

    def forward_fetch(self, handle: int, ctx: "ForwardFetchContext", *, block: bool = True, timeout_ms: Optional[int] = None) -> Optional[PyModelOutputs]:
        """Phase-2 forward collection matching a prior ``forward_submit`` call."""
        from rtp_llm.tpu.engine.proxy.mixed_pd import fetch_forward_payload
        return fetch_forward_payload(self, handle, ctx, PyModelOutputs, block=block, timeout_ms=timeout_ms, store_hook=proxy_forward_store_hook)

    def load_weights(self, weights_loader):
        del weights_loader

    def _probe_worker_caps(self) -> None:
        """One-shot read of the runner capability keys from the worker state (plain models expose them too)."""
        if not self._worker_caps_probe or self._worker_caps is not None:
            return
        self._worker_caps_probe = False
        client = WorkerClient(*self._worker_addr)
        try:
            info = client.state()
            st = info["state"] if (type(info) is dict and "state" in info and type(info["state"]) is dict) else {}
            keys = ("supports_async_forward", "supports_2graph_spec", "supports_future_map_target_verify", "max_in_flight", "future_map_capacity", "future_map_row_width", "vocab_size")
            self._worker_caps = {k: st[k] for k in keys if k in st} or None
        except Exception:  # noqa: BLE001 - worker not reachable yet: capabilities stay at defaults
            self._worker_caps = None
        finally:
            client.close()

    def tpu_worker_capabilities(self) -> Dict[str, Any]:
        from rtp_llm.tpu.engine.proxy.proxy_2graph_wire import tpu_worker_capabilities as _fn
        self._probe_worker_caps()
        return _fn(self)

    def submit_graph1_wire(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        from rtp_llm.tpu.engine.proxy.proxy_2graph_wire import submit_graph1_wire as _fn
        return _fn(self, payload)

    def fetch_normal_wire(self, rpc_handle: int, timeout_ms: Optional[int] = None) -> Dict[str, Any]:
        from rtp_llm.tpu.engine.proxy.proxy_2graph_wire import fetch_normal_wire as _fn
        return _fn(self, rpc_handle, timeout_ms=timeout_ms)

    def submit_graph2_wire(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        from rtp_llm.tpu.engine.proxy.proxy_2graph_wire import submit_graph2_wire as _fn
        return _fn(self, payload)

    def fetch_graph2_wire(self, rpc_handle: int, timeout_ms: Optional[int] = None) -> Dict[str, Any]:
        from rtp_llm.tpu.engine.proxy.proxy_2graph_wire import fetch_graph2_wire as _fn
        return _fn(self, rpc_handle, timeout_ms=timeout_ms)

    def run_sync_fallback_wire(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        from rtp_llm.tpu.engine.proxy.proxy_2graph_wire import run_sync_fallback_wire as _fn
        return _fn(self, payload)

    def reset_async_forward(self) -> Dict[str, Any]:
        from rtp_llm.tpu.engine.proxy.proxy_2graph_wire import reset_async_forward as _fn
        return _fn(self)
