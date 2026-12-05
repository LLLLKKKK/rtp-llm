# -*- coding: utf-8 -*-
"""GLM-5.3 TPU worker runner (SPMD trunk, MTP mixin, async chain, PD KV wire)."""
from __future__ import annotations

import contextlib, gc, json, os, threading
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY, INPUT_BLOCK_TABLES, INPUT_CACHE_DEVICE_HIDDEN, INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_COMPUTE_LM_HEAD, INPUT_FIXED_STEP_ARGS, INPUT_FIXED_STEP_HEADER, INPUT_FIXED_STEP_SPEC,
    INPUT_IS_TARGET_VERIFY, INPUT_LAST_TOKEN_ONLY, INPUT_MODE, INPUT_NEED_ALL_LOGITS,
    INPUT_POSITIONS, INPUT_RETURN_SAMPLED_TOKENS, INPUT_SEQ_LENS, INPUT_SKIP_WIRE_HIDDEN, INPUT_TOKEN_IDS,
    MODE_DECODE, MTP_INPUT_ACCEPTED_TOKENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS,
    MTP_INPUT_NUM_TOKENS, MTP_INPUT_PAIRED_HIDDENS, MTP_INPUT_REQUEST_SLOTS, MTP_INPUT_SKIP_WIRE_HIDDENS,
    OUTPUT_LOGITS, OUTPUT_SAMPLED_TOKENS, TensorPayload, WIRE_HIDDEN_SKIPPED_KEY, WorkerRequestError,
)
from rtp_llm.tpu.worker.core.fixed_block_table import DeviceBlockTableView, FixedBlockTableSSOT, FixedRingRunnerMixin, PoolSSOTSpec, next_pow2_bucket
from rtp_llm.tpu.worker.models.dsv32 import _ensure_mla_idx_ssots_for_spec
from rtp_llm.tpu.worker.modules.speculative import mtp
from rtp_llm.tpu.worker.runtime import async_chain, batch_meta, bf16_wire, kv_hbm_budget, kv_pools, pd_wire, runner_base, spmd_mesh
from rtp_llm.tpu.worker.runtime.spmd_runner import TpuSpmdRunner
from rtp_llm.tpu.worker.weights import pp_stage_slice, spec_bind as sbind

from .config import (
    DEFAULT_PREFILL_TOKEN_BUCKETS, DsaStepMeta, FORWARD_FACE_FULL_TRUNK, FORWARD_FACE_JAX_TRUNK,
    FORWARD_FACE_PP_STAGE_JIT, GAPS, Glm53Geometry, Glm53KvPlan, Glm53KvPools, Glm53LayerPlan,
    Glm53TopkBuffer, Glm53TopkBufferPlan, LayerRoleError, OOB_PAGE, PAGE_SIZE, RopeLayoutPlan,
    TAG_INDEXER_KV, TAG_MLA_KV, TOPK, VERIFY_TOKEN_BUCKETS, _DEFAULT_BLOCKS, _mval, build_step_meta, classify_quant_config,
    engine_gate_enabled, infer_positions, jax_trunk_config, mtp_draft_jit_config, normalize_glm53_tag,
    resolve_hack_layer_num, resolve_mtp_verify_width, validate_moe_router_dtype,
)
from .decode_contracts import Glm53DecodeTuning, resolve_decode_tuning
from .exec_spmd import _i32_wire, attach_spmd_controller, run_stage_rotate_forward
from .futures import _Glm53AsyncFuture, _Glm53SampledAsyncFuture, _expand_last_u16, _hidden_only_device_get
from rtp_llm.tpu.worker.modules.base.head_ops import make_sharded_head
from .mtp_draft import _unpermute_hiddens, wire_mtp_draft_jit
from .spec_2graph_ops import maybe_create_glm53_two_graph_coordinator
from .types import Glm53LayerJaxWeights, Glm53StageTopWeights
from .weights import build_runner_weights
from . import weights_stream


def _resolve_rope_layout(cfg: Mapping[str, Any], geom: Glm53Geometry) -> Optional[RopeLayoutPlan]:
    if not batch_meta.resolve_flag(cfg, "tpu_rope_packed64", default=False).value:
        return None
    from rtp_llm.tpu.worker.kernels.glm53.mla.sparse import rope_packed64 as rp64

    rc = rp64.rope_cache_plan(int(geom.rope), PAGE_SIZE, env={rp64.ROPE_PACKED64_ENV: "1"})
    return RopeLayoutPlan(rc.form, rc.token_bytes, rc.tokens_per_row, rc.rows_per_page)


def _preload_tpu_trace_context() -> None:
    """Import lazy Pallas/tokamax modules before JIT warmup so jax.trace_context stays constant."""
    try: import jax.experimental.pallas.tpu as _pltpu  # noqa: F401
    except ImportError: pass
    try: import tokamax as _tokamax  # noqa: F401
    except ImportError: pass


class Glm53Runner(FixedRingRunnerMixin, mtp.MtpRunnerMixin, TpuSpmdRunner):
    name: str = "glm53_runner"
    _default_kv_tag: Optional[str] = TAG_MLA_KV
    _mtp_disabled_exc_type: Any = RuntimeError
    supports_kv_wire: bool = True
    supports_concurrent_kv_io: bool = True
    supports_device_lm_head: bool = True
    supports_device_sampling: bool = True
    supports_copy_blocks: bool = True
    accepts_kv_tag: bool = True

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.geometry = self.layer_plan = self.kv_plan = self.topk_buffer_plan = self.rope_layout = self.stage = self.weights = self.kv_pools = self.topk_buffer = self._stage_ckpt_form = self._jax_trunk = self._mtp_draft_jit = self._mtp_proposer = self._mtp_draft_jit_cfg = self._spmd_kv_invalidate = self._layer_exec = None
        self.num_blocks: Dict[str, int] = {}
        self.page_size, self.device_index = PAGE_SIZE, 0
        self.mtp_enabled = self.numeric_first_layer = self.numeric_full_trunk = self.glm53_runner = self._plan_ready = self._stage_active = self._release_host_weights = False
        self._stage_layers: Dict[int, Glm53LayerJaxWeights] = {}
        self._stage_top: Glm53StageTopWeights = Glm53StageTopWeights()
        self._layer_device_map: Dict[int, Any] = {}
        self._kv_pool_lock = threading.RLock()
        self._rep_sharding_cache: Dict[Tuple[str, int], Any] = {}
        self._ssot_mla: Optional[FixedBlockTableSSOT] = None
        self._ssot_idx: Optional[FixedBlockTableSSOT] = None
        self._two_graph_coord: Optional[Any] = None
        self._auto_hbm_budget: Optional[Dict[str, Any]] = None
        self._decode_tuning: Glm53DecodeTuning = resolve_decode_tuning(config)
        self._sharded_head_by_phase: Dict[str, Any] = {}
        self._real_g1_by_hid: Dict[int, Tuple[Any, int, int, Any]] = {}
        self.p_max, self.s_max, self.t_max = _DEFAULT_BLOCKS, 64, 8192

    def _ensure_two_graph_coord(self) -> Any:
        if self._two_graph_coord is None:
            self._two_graph_coord = maybe_create_glm53_two_graph_coordinator(self)
        return self._two_graph_coord

    def _ensure_sharded_head(self, phase: str, lm_head: Any) -> Any:
        if phase in self._sharded_head_by_phase:
            return self._sharded_head_by_phase[phase]
        mesh = self._jax_trunk._meshes.for_phase(phase)
        ep_ax = spmd_mesh.AXIS_DP if self._jax_trunk.plan.uses_dp else spmd_mesh.AXIS_EP
        if ep_ax not in mesh.axis_names:
            ep_ax = None
        sh_head = make_sharded_head(lm_head, mesh, ep_ax, dtype=self._decode_tuning.head_dtype)
        self._sharded_head_by_phase[phase] = sh_head
        return sh_head

    def spec_accept_and_propose_submit(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if (coord := self._ensure_two_graph_coord()) is None:
            raise RuntimeError("2-graph spec coordinator is not enabled")
        if "maybe_adopt_from_chain" in dir(coord):
            coord.maybe_adopt_from_chain(self, inputs)
        return coord.submit_graph2(inputs)

    def spec_accept_and_propose_fetch(self, handle: int, *, block: bool = True, timeout_ms: int = 30000) -> Dict[str, Any]:
        if (coord := self._ensure_two_graph_coord()) is None:
            raise RuntimeError("2-graph spec coordinator is not enabled")
        return coord.fetch_graph2(int(handle), block=bool(block), timeout_ms=int(timeout_ms))

    def _kv_wire_read(self, blocks: List[int], layers: Optional[List[int]], tag: Optional[str]) -> bytes:
        return super()._kv_wire_read(blocks, layers, tag)

    def _kv_wire_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str]) -> int:
        return super()._kv_wire_write(blocks, layers, payload, tag)

    @property
    def layer_exec(self) -> Any: return self._layer_exec
    def _mtp_round_future_map_sharding(self) -> Any:
        return None if self._mtp_proposer is None else spmd_mesh.make_sharding(self._mtp_proposer.draft_ctrl._meshes.for_phase("decode"), ())

    def _parse_kv_groups(self) -> None:
        cfg = self.config
        raw = _mval(cfg, "kv_groups") or _mval(cfg, "pools") or (_mval(cfg, "num_blocks") if "num_blocks" in cfg else _mval(cfg, "num_kv_blocks"))
        raw_grp = _mval(raw, TAG_MLA_KV, _mval(raw, "default")) if type(raw) in (dict, MappingProxyType) else None
        raw_nb = (_mval(raw_grp, "num_blocks") if type(raw_grp) in (dict, MappingProxyType) else raw_grp) if type(raw) in (dict, MappingProxyType) else raw
        if self.geometry is not None and self.kv_plan is not None and kv_hbm_budget.is_auto_num_blocks_requested(raw_nb, cfg):
            tp_v = max(1, int(_mval(cfg, "decode_tp_size") or _mval(cfg, "prefill_tp_size") or _mval(cfg, "tp_size") or _mval(cfg, "spmd_tp") or 1))
            dp_v = max(1, int(_mval(cfg, "dp_size") or 1))
            res = kv_hbm_budget.resolve_glm53_auto_num_blocks(cfg, page_size=int(_mval(cfg, "page_size", PAGE_SIZE) or PAGE_SIZE), num_layers=max(1, len(self.kv_plan.mla_kv.layer_ids)), kv_lora_rank=self.geometry.kv_lora, rope_head_dim=self.geometry.rope, tp_size=tp_v, dp_size=dp_v, num_indexer_layers=len(self.kv_plan.indexer_kv.layer_ids), indexer_head_dim=self.geometry.indexer_head_dim)
            self.num_blocks, self._auto_hbm_budget = {TAG_MLA_KV: res.num_blocks, TAG_INDEXER_KV: res.num_blocks}, kv_hbm_budget.hbm_budget_state_dict(res)
            self.config = {**cfg, "num_blocks": res.num_blocks}
            return
        if type(raw) in (dict, MappingProxyType):
            nm = _mval(raw, TAG_MLA_KV, _mval(raw, "default"))
            ni = _mval(raw, TAG_INDEXER_KV, _mval(raw, TAG_MLA_KV, _mval(raw, "default")))
            b_mla = runner_base.positive_pool_field(TAG_MLA_KV, "num_blocks", _mval(nm, "num_blocks") if type(nm) in (dict, MappingProxyType) else nm, _DEFAULT_BLOCKS)
            b_idx = runner_base.positive_pool_field(TAG_INDEXER_KV, "num_blocks", _mval(ni, "num_blocks") if type(ni) in (dict, MappingProxyType) else ni, b_mla)
        else:
            b_mla = b_idx = int(raw) if (type(raw) is int and raw > 0) else int(_mval(cfg, "num_kv_blocks", _DEFAULT_BLOCKS))
        self.num_blocks = {TAG_MLA_KV: b_mla, TAG_INDEXER_KV: b_idx}

    def init_plan(self) -> None:
        cfg, model_dir = self.config, _mval(self.config, "model_path")
        if type(model_dir) is not str or not model_dir: raise ValueError("init config requires model_path (str)")
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as fh: raw_cfg: Dict[str, Any] = json.load(fh)
        layers_cfg = _mval(cfg, "layers") or {}
        raw_idx = layers_cfg["indexer_types"] if _mval(layers_cfg, "indexer_types") is not None else _mval(raw_cfg, "indexer_types")
        self.geometry, idx_types = resolve_hack_layer_num(raw_cfg, cfg, raw_idx)
        self._stage_ckpt_form = classify_quant_config(_mval(raw_cfg, "quantization_config"), num_hidden_layers=_mval(raw_cfg, "num_hidden_layers"), num_nextn_predict_layers=int(_mval(raw_cfg, "num_nextn_predict_layers", 0) or 0))
        validate_moe_router_dtype(_mval(raw_cfg, "moe_router_dtype", "float32"))
        if idx_types is not None and _mval(layers_cfg, "num") is not None and int(layers_cfg["num"]) != self.geometry.num_layers: raise LayerRoleError(f"layers.num {layers_cfg['num']} != num_hidden_layers {self.geometry.num_layers}")
        has_pp = int(_mval(cfg, "pp_size", 1) or 1) > 1 or _mval(cfg, "layer_range") is not None or _mval(cfg, "stage_layers") is not None or bool(_mval(cfg, "stage_device_rotate", False))
        self.stage = pp_stage_slice.resolve_pp_stage(cfg, self.geometry.num_layers, respect_hack_layer_num=True) if has_pp else None
        self._stage_active = self.stage is not None
        self.is_first_stage, self.is_last_stage = (True, True) if self.stage is None else (bool(self.stage.is_first_stage), bool(self.stage.is_last_stage))
        self.layer_plan = Glm53LayerPlan.from_geometry(self.geometry, idx_types, stage=self.stage)
        self.layer_plan.validate()
        self.layers = tuple(self.layer_plan.backbone_layers())
        if (raw_mtp := _mval(cfg, "mtp_enabled")) is not None and type(raw_mtp) is not bool: raise LayerRoleError(f"mtp_enabled must be bool, got {raw_mtp!r}")
        self.mtp_enabled, self.rope_layout = bool(raw_mtp), _resolve_rope_layout(cfg, self.geometry)
        if self.rope_layout is not None and self.rope_layout.form == "packed" and self.mtp_enabled: raise LayerRoleError("tpu_rope_packed64 is incompatible with mtp_enabled")
        self.kv_plan = Glm53KvPlan.from_layer_plan(self.layer_plan, mtp_enabled=self.mtp_enabled, rope_layout=self.rope_layout)
        self._parse_kv_groups()
        cfg = self.config
        jcfg = jax_trunk_config(cfg)
        self._jax_trunk = attach_spmd_controller(self, jcfg) if (jcfg is not None and not bool(_mval(cfg, "stage_device_rotate", False))) else None
        default_max_toks = max(self._jax_trunk.plan.prefill_token_buckets) if self._jax_trunk is not None else max(DEFAULT_PREFILL_TOKEN_BUCKETS)
        max_toks, topk, page_size = _mval(cfg, "max_num_batched_tokens", default_max_toks), int(_mval(cfg, "topk", TOPK)), int(_mval(cfg, "page_size", PAGE_SIZE))
        if type(max_toks) is not int or max_toks <= 0 or topk != TOPK or page_size != PAGE_SIZE: raise LayerRoleError(f"invalid max_toks={max_toks!r} / frozen topk={topk} (expected {TOPK}) / page_size={page_size} (expected {PAGE_SIZE})")
        self.topk_buffer_plan = Glm53TopkBufferPlan(max_toks, topk)
        self.topk_buffer_plan.validate()
        self.page_size, self.device_index, self.glm53_runner = page_size, int(_mval(cfg, "device_index", 0)), engine_gate_enabled(cfg)
        self.p_max = int(self._jax_trunk.plan.max_pages_per_seq) if self._jax_trunk is not None else max(1, int(_mval(cfg, "max_blocks_per_seq") or _DEFAULT_BLOCKS))
        dec_bks = self._jax_trunk.plan.decode_buckets if self._jax_trunk is not None else (64,)
        pf_bks = self._jax_trunk.plan.prefill_token_buckets if self._jax_trunk is not None else (8192,)
        pf_seqs = int(self._jax_trunk.plan.max_prefill_seqs) if self._jax_trunk is not None else 16
        self.t_max = max(max_toks, *dec_bks, *pf_bks)
        self.s_max = max(64, int(_mval(cfg, "max_num_seqs", 64) or 64), *dec_bks, pf_seqs, next_pow2_bucket(max(pf_bks)))
        self._mtp_draft_jit_cfg = mtp_draft_jit_config(cfg, mtp_enabled=self.mtp_enabled, jax_trunk_attached=self._jax_trunk is not None)
        self._release_host_weights = batch_meta.resolve_flag(cfg, "release_host_weights", default=False, env_key="TPU_RELEASE_HOST_WEIGHTS", env_overrides=False).value
        if self._release_host_weights and self.mtp_enabled and self._mtp_draft_jit_cfg is None: raise LayerRoleError("release_host_weights with mtp_enabled requires glm53_mtp_draft_jit")
        if self._jax_trunk is not None: self._arm_compile_cache(model_dir=model_dir, buckets=self._jax_trunk.plan.decode_buckets, pages_per_seq=self.p_max, num_layers=len(self.layers), page_size=self.page_size, num_pages=self.num_blocks[TAG_MLA_KV])
        raw_k = _mval(cfg, "mtp_gen_num_per_cycle") or _mval(cfg, "gen_num_per_cycle") or _mval(cfg, "mtp_steps") or _mval(cfg, "num_draft_tokens")
        row_width = max(1, (int(raw_k) if raw_k is not None else 4) + 1) if self.mtp_enabled else 1
        self._init_async_runner(cfg, chain_name="glm53_async_chain", capacity=max(64, int(_mval(cfg, "max_num_seqs", 64) or 64)), row_width=row_width)
        self._two_graph_coord = self._ensure_two_graph_coord()
        self._plan_ready = True

    def _ensure_ssots(self) -> None:
        if self._ssot_mla is not None:
            return
        jax = runner_base.require_worker_jax(self.name, "init_plan only on CPU hosts")
        if self._fixed_ring_spec is not None:
            self.s_max = max(self.s_max, int(self._fixed_ring_spec.max_seqs))
            self.p_max = max(self.p_max, int(self._fixed_ring_spec.max_blocks_per_seq))
            self.t_max = max(self.t_max, int(self._fixed_ring_spec.max_tokens))
        self._ssot_mla = FixedBlockTableSSOT(PoolSSOTSpec(TAG_MLA_KV, int(self.num_blocks[TAG_MLA_KV]), int(self.page_size), int(self.p_max), int(self.s_max), int(self.t_max), kv_ranks=1), jax_mod=jax, use_jax=True)
        self._ssot_idx = FixedBlockTableSSOT(PoolSSOTSpec(TAG_INDEXER_KV, int(self.num_blocks[TAG_INDEXER_KV]), int(self.page_size), int(self.p_max), int(self.s_max), int(self.t_max), kv_ranks=1), jax_mod=jax, use_jax=True)

    def _ssot_specs_for(self, spec: Any = None) -> Tuple[Tuple[Optional[Any], Optional[str]], ...]:
        del spec
        return ((self._ssot_mla, TAG_MLA_KV), (self._ssot_idx, TAG_INDEXER_KV))

    def _ensure_ssots_for_spec(self, spec: Any) -> None:
        _ensure_mla_idx_ssots_for_spec(self, spec)

    def _before_close(self) -> None:
        self.on_async_reset([])
        if self._mtp_draft_jit is not None and self._mtp_draft_jit._ssot is not None:
            self._mtp_draft_jit._ssot.detach_shm_ring()

    def init(self) -> None:
        if not self._plan_ready: self.init_plan()
        jax = runner_base.require_worker_jax(self.name, "init_plan only on CPU hosts")
        assert self.geometry is not None and self.layer_plan is not None and self.kv_plan is not None and self.topk_buffer_plan is not None
        all_devs = spmd_mesh.select_worker_devices(jax.devices(), self.config)
        if str(jax.default_backend()) == "tpu": _preload_tpu_trace_context()
        if self._jax_trunk is None and self._stage_active:
            stage_devs = spmd_mesh.slice_stage_devices(all_devs, pp_size=int(_mval(self.config, "pp_size", 1) or 1), pp_rank=int(_mval(self.config, "pp_rank", 0) or 0))
            owned = self.layer_plan.backbone_layers()
            self._layer_device_map = pp_stage_slice.assign_stage_layer_devices(owned, owned[0] if owned else 0, stage_devs)
            self.kv_pools = Glm53KvPools(self.kv_plan, self.num_blocks, layer_devices=self._layer_device_map)
            self.topk_buffer = Glm53TopkBuffer(self.topk_buffer_plan, device=stage_devs[0])
            self._stage_layers, self._stage_top, self._stage_ckpt_form = weights_stream.stream_rotate_weights(self.config["model_path"], self.geometry, self.layer_plan, self._layer_device_map, stage_devs=stage_devs, cfg_map=self.config, use_tpu=(str(jax.default_backend()) == "tpu"))
        elif self._jax_trunk is not None:
            dev0 = all_devs[min(self.device_index, len(all_devs) - 1)]
            self.topk_buffer = Glm53TopkBuffer(self.topk_buffer_plan, device=dev0, lazy=True)
            self._jax_trunk.build()
            if self._jax_trunk._use_tpu or batch_meta.resolve_flag(self.config, "glm53_warmup_buckets", default=False).value:
                self._jax_trunk.warmup()
            self.spmd_exec = self._jax_trunk._exec
            self._layer_exec = self._jax_trunk._layer_exec
        else:
            self.weights = build_runner_weights(self.config["model_path"], self.geometry, self.layer_plan, include_mtp=(self.mtp_enabled and self.is_last_stage), stage=self.stage, cfg_map=self.config)
            self._stage_ckpt_form = self.weights.ckpt_form
            dev0 = all_devs[min(self.device_index, len(all_devs) - 1)]
            self.kv_pools = Glm53KvPools(self.kv_plan, self.num_blocks, device=dev0)
            self.topk_buffer = Glm53TopkBuffer(self.topk_buffer_plan, device=dev0)
        if self.mtp_enabled and self.is_last_stage:
            wire_mtp_draft_jit(self)
            if self._mtp_draft_jit is not None and (
                (self._jax_trunk is not None and self._jax_trunk._use_tpu)
                or batch_meta.resolve_flag(self.config, "glm53_warmup_buckets", default=False).value
            ):
                raw_k = _mval(self.config, "mtp_gen_num_per_cycle") or _mval(self.config, "gen_num_per_cycle") or _mval(self.config, "mtp_steps") or _mval(self.config, "num_draft_tokens")
                self._mtp_draft_jit.warmup(k_steps_list=((max(1, int(raw_k)),) if raw_k is not None else (1, 2, 3, 4)))
        if self._release_host_weights:
            self.weights = None
            gc.collect()
        if self._jax_trunk is not None and self.is_last_stage:
            warm_all = self._jax_trunk._use_tpu or batch_meta.resolve_flag(self.config, "glm53_warmup_buckets", default=False).value
            if warm_all or (self.token_substitutor is not None and self.token_substitutor.enabled):
                import jax.numpy as jnp
                from rtp_llm.tpu.worker.modules.base import sampling

                plan_w = self._jax_trunk.plan
                vw_w = max(resolve_mtp_verify_width(self.config), 4) if self.mtp_enabled else 1
                tv_caps = [plan_w.decode_verify_token_bucket(int(db) * vw_w, allow_raise=False) or 0 for db in plan_w.decode_buckets] if vw_w > 1 else [0]
                max_dec = max((0, *plan_w.decode_buckets))
                max_w = max((0, max_dec, *tv_caps))
                warm_b = tuple(sorted({*plan_w.decode_buckets, *(b for b in sampling.DEFAULT_SAMPLE_BUCKETS if b <= max_w)}))
                fm_b = tuple(sorted({*plan_w.decode_buckets, *(b for b in sampling.DEFAULT_SAMPLE_BUCKETS if b <= max_dec)}))
                pf_b = tuple(sorted({*(b for b in sampling.DEFAULT_SAMPLE_BUCKETS if b <= plan_w.max_prefill_seqs)})) or (1,)
                h_dts_w = (jnp.float32,) if (not self._jax_trunk._use_tpu or self._jax_trunk.parity) else (jnp.bfloat16,)
                phases_w = ("prefill",) if plan_w.pd_role == "prefill" else (("decode",) if plan_w.pd_role == "decode" else ("prefill", "decode"))
                warm_logits = batch_meta.resolve_flag(self.config, "glm53_prewarm_logits", default=False).value
                for ph_warm in (phases_w if warm_all else (("prefill",) if plan_w.pd_role == "prefill" else ("decode",))):
                    self._jax_trunk._ensure_phase_weights(ph_warm)
                    jw_w = _mval(self._jax_trunk._jw_by_phase, ph_warm)
                    rep_w = spmd_mesh.make_sharding(self._jax_trunk._meshes.for_phase(ph_warm), ())
                    is_pf_w = ph_warm == "prefill"
                    gb_w = None if is_pf_w else plan_w.decode_buckets
                    src_w = (plan_w.max_prefill_seqs,) if is_pf_w else tuple(sorted({*plan_w.decode_buckets, *(c for c in tv_caps if c > 0), *(b for b in VERIFY_TOKEN_BUCKETS if b <= max_w)}))
                    greedy_b_w = pf_b if is_pf_w else tuple(sorted({*plan_w.decode_buckets, *(b for b in (1, 2, 4, 8, 16, 24, 32, 40, 64) if b <= max_w)}))
                    self.prewarm_sampling_and_future_map(
                        buckets=(pf_b if is_pf_w else warm_b), lm_head=(None if jw_w is None else jw_w.lm_head),
                        hidden_size=self.geometry.hidden, sharding_or_device=rep_w, hidden_sharding=rep_w,
                        warm_rows=(bool(self.mtp_enabled) and not is_pf_w), hidden_dtypes=h_dts_w,
                        prewarm_pad_rows=False, prewarm_logits=warm_logits,
                        gather_buckets=(gb_w if (warm_all and gb_w is not None) else None), slice_sources=(src_w if warm_all else None),
                        warm_alias=False, warm_future_map=(not is_pf_w), future_map_buckets=(None if is_pf_w else fm_b),
                        gather_max_rows=(plan_w.max_prefill_seqs if is_pf_w else max_dec),
                        gather_sharding=("tok" if (is_pf_w and plan_w.uses_cp) else None),
                        greedy_buckets=greedy_b_w,
                    )
        self._ensure_ssots()
        if self._fixed_ring_spec is not None:
            self.init_fixed_ring(self._fixed_ring_spec)
        p = self.kv_pools
        assert p is not None
        descs = [
            pd_wire.TagWireDesc(TAG_MLA_KV, lambda: int(p.num_blocks[TAG_MLA_KV]), lambda: sorted(p.mla_nope), lambda l: p.mla_pair(l), lambda l, a: p.replace_mla(l, a[0], a[1]), "mla_kv block", False, post_write=self._after_kv_write, write_lock=lambda: self._kv_pool_lock, ssot=self._ssot_mla),
            pd_wire.TagWireDesc(TAG_INDEXER_KV, lambda: int(p.num_blocks[TAG_INDEXER_KV]), lambda: sorted(p.indexer_kv), lambda l: (p.indexer_row(l),), lambda l, a: p.replace_indexer(l, a[0]), "indexer_kv block", False, post_write=self._after_kv_write, write_lock=lambda: self._kv_pool_lock, ssot=self._ssot_idx),
        ]
        if self._mtp_draft_jit is not None and (ml := int(self.layer_plan.mtp_layer)) in p.mla_nope:
            _dl = lambda l, _ml=ml: (_ml if int(l) == 0 else int(l))
            descs.append(pd_wire.TagWireDesc("draft_mla_kv", lambda: int(p.num_blocks[TAG_MLA_KV]), lambda: (0,), lambda l: p.mla_pair(_dl(l)), lambda l, a: p.replace_mla(_dl(l), a[0], a[1]), "draft mla_kv block", False, post_write=self._after_kv_write, write_lock=lambda: self._kv_pool_lock, lock_tag=TAG_MLA_KV, lock_layer=ml))
            if ml in p.indexer_kv:
                descs.append(pd_wire.TagWireDesc("draft_indexer_kv", lambda: int(p.num_blocks[TAG_INDEXER_KV]), lambda: (0,), lambda l: (p.indexer_row(_dl(l)),), lambda l, a: p.replace_indexer(_dl(l), a[0]), "draft indexer_kv block", False, post_write=self._after_kv_write, write_lock=lambda: self._kv_pool_lock, lock_tag=TAG_INDEXER_KV, lock_layer=ml))
        self.register_kv_wire(tuple(descs), aliases={"default": TAG_MLA_KV}, default_tag=TAG_MLA_KV, label="glm53")
        if self._jax_trunk is not None and (
            bool(self._jax_trunk.plan.pd_role)
            or batch_meta.resolve_flag(self.config, "enable_memory_cache", default=False, env_key="ENABLE_MEMORY_CACHE").value
            or batch_meta.resolve_flag(self.config, "enable_disk_cache", default=False, env_key="ENABLE_DISK_CACHE").value
        ) and (self._jax_trunk._use_tpu or batch_meta.resolve_flag(self.config, "glm53_warmup_buckets", default=False).value):
            mla_ids, idx_ids = sorted(p.mla_nope), sorted(p.indexer_kv)
            sample_arrs = [*(p.mla_pair(mla_ids[0]) if mla_ids else ()), *((p.indexer_row(idx_ids[0]),) if idx_ids else ())]
            pd_wire.prewarm_kv_gather(sample_arrs)
            pd_wire.prewarm_kv_scatter(sample_arrs)
        self._weights_ready = True

    def _face(self) -> str:
        if self._stage_active:
            return FORWARD_FACE_PP_STAGE_JIT
        return FORWARD_FACE_JAX_TRUNK if self._jax_trunk is not None else FORWARD_FACE_FULL_TRUNK

    def _pick_buckets(self, mode: str, total: int, n_seq: int) -> Tuple[int, int]:
        if self._jax_trunk is None:
            return max(1, int(total)), max(1, int(n_seq))
        if mode == "decode":
            t_b, s_b, _ = self._jax_trunk.plan.bucket_decode_shape(n_seq)
            if int(total) > int(t_b):
                t_v = self._jax_trunk.plan.decode_verify_token_bucket(int(total), allow_raise=False)
                t_b = max(int(t_b), int(t_v) if t_v is not None else int(total))
            return t_b, s_b
        t_b, s_b, _ = self._jax_trunk.plan.bucket_prefill_shape(total, n_seq)
        return t_b, s_b

    def _prepare_batch(self, inputs: Mapping[str, Any]) -> Tuple[DeviceBlockTableView, int, int, str, Optional[List[int]], List[int]]:
        if not self._weights_ready:
            raise RuntimeError("Glm53Runner.init() must complete before forward()")
        self._ensure_ssots()
        assert self._ssot_mla is not None
        if INPUT_FIXED_STEP_ARGS in inputs:
            wire, hdr = inputs[INPUT_FIXED_STEP_ARGS], inputs[INPUT_FIXED_STEP_HEADER]
            if (spec := _mval(inputs, INPUT_FIXED_STEP_SPEC)) is not None and self._fixed_ring_spec is not spec:
                self.init_fixed_ring(spec)
            mode, total, n_seq = ("decode" if str(hdr.mode) == MODE_DECODE else "prefill"), int(hdr.total_tokens), int(hdr.num_seqs)
            t_b, s_b = self._pick_buckets(mode, total, n_seq)
            return self._ssot_mla.stage_step_inplace(header=hdr, tcp_frame=wire.tcp_frame, t_bucket=t_b, s_bucket=s_b), total, n_seq, mode, None, []
        if _mval(inputs, INPUT_SEQ_LENS) is not None:
            front, order, cu_orig = self.parse_forward_front(inputs, reorder_decode_first=True)
            seq_before = [int(s) for s in front.seq_lens]
            if front.mode == "prefill" and not bool(_mval(inputs, INPUT_IS_TARGET_VERIFY, False)):
                reused = {int(b) for i, row in enumerate(front.block_tables) for p_i, b in enumerate(row) if 0 <= int(b) != OOB_PAGE and p_i * self.page_size < int(front.seq_lens[i])}
                fresh = [int(b) for i, row in enumerate(front.block_tables) for p_i, b in enumerate(row) if 0 <= int(b) != OOB_PAGE and p_i * self.page_size >= int(front.seq_lens[i]) and int(b) not in reused]
                if fresh: self.free_blocks(fresh)
        else:
            kv_in = [int(x) for x in inputs["kv_lens"]]
            eff_in = {**inputs, "seq_lens": kv_in, **({INPUT_POSITIONS: infer_positions([int(x) for x in inputs["cu_seqlens"]], kv_in)} if _mval(inputs, INPUT_POSITIONS) is None else {})}
            front, order, cu_orig = self.parse_forward_front(eff_in, reorder_decode_first=True)
            seq_before = [max(0, int(kv) - int(ql)) for kv, ql in zip(front.seq_lens, front.q_lens)]
        total, n_seq = len(front.token_ids), len(front.seq_lens)
        t_b, s_b = self._pick_buckets(front.mode, total, n_seq)
        view = self._ssot_mla.stage_step_inplace(token_ids=front.token_ids, positions=front.positions, seq_lens=seq_before, cu_q=front.cu_q, block_tables=front.block_tables, t_bucket=t_b, s_bucket=s_b)
        return view, total, n_seq, front.mode, order, cu_orig

    def _permute_wire_in(self, val: Any, order: Optional[List[int]], cu_orig: Sequence[int]) -> Any:
        if val is None or order is None:
            return val
        import numpy as np

        idx = [r for s in order for r in range(cu_orig[s], cu_orig[s + 1])]
        if type(val) is tuple and len(val) == 3 and type(val[0]) in (bytes, bytearray, memoryview):
            raw, dt, shp = val
            np_dt = np.uint16 if dt == "bfloat16" else (np.int32 if dt == "int32" else np.float32)
            perm = np.ascontiguousarray(np.frombuffer(bytes(raw), np_dt).reshape(tuple(shp))[idx])
            return (perm.tobytes(), dt, list(perm.shape))
        return np.asarray(val)[idx]

    def _rep_sharding(self, phase: str) -> Any:
        if self._jax_trunk is None:
            return None
        mesh = self._jax_trunk._meshes.for_phase(phase)
        if mesh is None:
            return None
        ckey = (str(phase), id(mesh))
        sh = self._rep_sharding_cache[ckey] if ckey in self._rep_sharding_cache else None
        if sh is None:
            sh = spmd_mesh.make_sharding(mesh, ())
            self._rep_sharding_cache[ckey] = sh
        return sh

    def _update_future_tokens_decode(self, inputs: Mapping[str, Any], h_dev: Any, n_seq: int, *, next_token_ids: Any = None) -> None:
        if self.token_substitutor is None or not self.token_substitutor.enabled or not self.is_last_stage or self._jax_trunk is None:
            return
        dec_jw = _mval(self._jax_trunk._jw_by_phase, "decode")
        lm_head = None if dec_jw is None else dec_jw.lm_head
        rep = self._rep_sharding("decode")
        self.update_future_map_greedy(h_dev, lm_head, inputs, n_seq, sharding_or_device=rep, next_token_ids=next_token_ids, align_hidden=False)

    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, async_chain.ForwardMeta]:
        if self._jax_trunk is None or self.geometry is None or not self._weights_ready:
            raise async_chain.PreEnqueueError("Glm53Runner.init() must complete before forward()")
        try:
            view, total, n_seq, mode, order, _ = self._prepare_batch(inputs)
            if order is not None:
                raise async_chain.PreEnqueueError("async dispatch requires decode-first ordered batch")
            phase = "decode" if str(mode).lower() == "decode" else "prefill"
            if self._jax_trunk.plan.pd_role in ("prefill", "decode") and phase != self._jax_trunk.plan.pd_role:
                raise async_chain.PreEnqueueError(f"pd_role={self._jax_trunk.plan.pd_role!r} forbids phase {phase!r}")
            is_tv = bool(_mval(inputs, INPUT_IS_TARGET_VERIFY, False))
            ri = int(view.ring_idx)
            assert self._ssot_mla is not None
            ql_h = [int(x) for x in self._ssot_mla._host_q_lens[ri, :n_seq].tolist()]
            cu_h = [int(x) for x in self._ssot_mla._host_cu_q[ri, : n_seq + 1].tolist()]
            p_act = max(1, min(int(self._ssot_mla.spec.p_max), int(self._ssot_mla._prev_active_cols[ri])))
            if phase == "decode":
                plan = self._jax_trunk.plan
                _, s_b, _ = plan.bucket_decode_shape(n_seq, p_act)
                if total > n_seq:
                    p_sz = max(1, int(plan.dp_size))
                    s_loc = max(1, s_b // p_sz)
                    max_rq = max((sum(ql_h[r * s_loc : min(n_seq, (r + 1) * s_loc)]) for r in range(p_sz)), default=1)
                    if p_sz <= 1 or max_rq > s_loc:
                        plan.decode_verify_token_bucket(total if p_sz <= 1 else p_sz * max_rq, allow_raise=True)
            else:
                self._jax_trunk.plan.bucket_prefill_shape(total, n_seq, p_act)
        except async_chain.PreEnqueueError:
            raise
        except (ValueError, KeyError, TypeError, IndexError, WorkerRequestError) as exc:
            raise async_chain.PreEnqueueError(str(exc)) from exc
        cap_aux = bool(_mval(inputs, INPUT_CAPTURE_AUX_HIDDEN, False))
        cache_dev = bool(_mval(inputs, INPUT_CACHE_DEVICE_HIDDEN, False))
        want_lm = bool(_mval(inputs, INPUT_COMPUTE_LM_HEAD, False))
        need_all = bool(_mval(inputs, INPUT_NEED_ALL_LOGITS, False))
        skip_wire = bool(_mval(inputs, INPUT_SKIP_WIRE_HIDDEN, False))
        if want_lm and not self.is_last_stage:
            raise async_chain.PreEnqueueError("compute_lm_head requires is_last_stage=True")
        fmap = self._future_token_ids_map if (self.token_substitutor is not None and self.token_substitutor.enabled) else None
        lt_idx = batch_meta.last_token_indices(inputs, total) if (self.is_last_stage and not need_all and not is_tv) else None
        keep_full_aux = bool(cap_aux and cache_dev)
        pass_lt = lt_idx if not keep_full_aux else None
        raw_dr = _mval(inputs, "dp_ranks")
        if raw_dr is None and _mval(inputs, "dp_rank") is not None:
            raw_dr = [int(inputs["dp_rank"])] * n_seq
        h_dev, aux_dev, carry_dev, probe = self._jax_trunk.forward_device(
            view, total_tokens=total, num_seqs=n_seq, mode=mode, capture_aux_hidden=cap_aux, future_map=fmap,
            hidden_in=_mval(inputs, "hidden_states"), stage_carry_in=_mval(inputs, "stage_carry"),
            last_token_indices=pass_lt,
            request_ids=batch_meta.explicit_row_request_ids(inputs),
            dp_ranks=raw_dr,
        )
        h_wire_dev = h_dev
        if keep_full_aux and lt_idx is not None and int(h_dev.shape[0]) > len(lt_idx):
            from rtp_llm.tpu.worker.modules.base import sampling

            h_wire_dev = sampling.compiled_gather_rows_bucketed(h_dev, lt_idx, out_sharding=self._rep_sharding(phase))
        tot_rows = total if keep_full_aux else (len(lt_idx) if lt_idx is not None else total)
        bucket_rows = int((aux_dev if (keep_full_aux and aux_dev is not None) else h_wire_dev).shape[0])
        meta = async_chain.make_forward_meta(tot_rows, bucket_rows, self.geometry.hidden, mode=mode, num_seqs=n_seq, stage_carry_dev=carry_dev, skip_wire_hidden=skip_wire)
        if want_lm:
            jw_phase = _mval(self._jax_trunk._jw_by_phase, phase)
            lm_head = None if jw_phase is None else jw_phase.lm_head
            if lm_head is None:
                raise RuntimeError(f"Glm53Runner lm_head missing for phase={phase!r}")
            out_sh = self._rep_sharding(phase)
            if self._decode_tuning.sharded_head:
                from rtp_llm.tpu.worker.modules.base import sampling

                sh_head = self._ensure_sharded_head(phase, lm_head)
                is_jax_s = type(h_wire_dev).__module__.startswith(("jax", "jaxlib"))
                is_compact_pf = mode == "prefill" and not need_all and not is_tv and total > n_seq > 0
                eff_last_rows = (len(lt_idx) if lt_idx is not None else (total if is_tv else None))
                sample_rows = int(eff_last_rows) if eff_last_rows is not None else (n_seq if is_compact_pf else (n_seq if int(h_wire_dev.shape[0]) == n_seq else total))
                if is_jax_s and eff_last_rows is not None and int(h_wire_dev.shape[0]) > eff_last_rows:
                    eff_last_rows = sampling._pick_bucket(max(1, eff_last_rows), sampling.DEFAULT_SAMPLE_BUCKETS)
                sample_lm = runner_base.select_rows_for_lm_head(
                    h_wire_dev, inputs, n_seq=n_seq, total_toks=total, cu_q=cu_h, mode=mode,
                    last_only_rows=eff_last_rows, return_bucketed=(is_jax_s and is_compact_pf), out_sharding=out_sh,
                )
                want_sampled = bool(_mval(inputs, INPUT_RETURN_SAMPLED_TOKENS, False))
                logits_out = None if want_sampled else sh_head.logits(sample_lm)
                sampled_out = sh_head.greedy_tokens(sample_lm) if want_sampled else None
                if mode == "decode" and not is_tv:
                    self._update_future_tokens_decode(inputs, h_dev, n_seq, next_token_ids=sampled_out)
                if is_tv and self._decode_tuning.real_2graph:
                    g1_dev = sampled_out if (sampled_out is not None and self._decode_tuning.greedy_accept_fast) else (sh_head.greedy_tokens(sample_lm) if self._decode_tuning.greedy_accept_fast else (logits_out if logits_out is not None else sh_head.logits(sample_lm)))
                    self._real_g1_by_hid[id(h_wire_dev)] = (g1_dev, n_seq, total, _mval(inputs, MTP_INPUT_REQUEST_SLOTS))
                fut_kw = {"sampled_rows": sample_rows} if want_sampled else {"logits_rows": sample_rows}
                fut = _Glm53SampledAsyncFuture(h_wire_dev, aux_dev, logits=logits_out, sampled_tokens=sampled_out, skip_aux_wire=cache_dev, probe=probe, lt_idx=lt_idx, total_tokens=total, **fut_kw)
                return fut, None, meta
            fut, _ = runner_base.build_sampled_step_output(
                h_wire_dev, aux_dev, inputs, lm_head, n_seq=n_seq, total_toks=total,
                cu_q=cu_h, mode=mode, out_sharding=out_sh,
                last_only_rows=(len(lt_idx) if lt_idx is not None else (total if is_tv else None)),
                after_sample_fn=(lambda s_tok: self._update_future_tokens_decode(inputs, h_dev, n_seq, next_token_ids=s_tok) if (mode == "decode" and not is_tv) else None),
                future_cls=_Glm53SampledAsyncFuture, probe=probe, lt_idx=lt_idx, total_tokens=total,
            )
            if is_tv and self._decode_tuning.real_2graph:
                from rtp_llm.tpu.worker.modules.base.head_ops import _greedy_sample_head_jax, _head_logits_jax

                g1_dev = _greedy_sample_head_jax(h_wire_dev[:total], lm_head) if self._decode_tuning.greedy_accept_fast else _head_logits_jax(h_wire_dev[:total], lm_head)
                self._real_g1_by_hid[id(h_wire_dev)] = (g1_dev, n_seq, total, _mval(inputs, MTP_INPUT_REQUEST_SLOTS))
            return fut, None, meta
        if is_tv and self._decode_tuning.real_2graph:
            jw_phase = _mval(self._jax_trunk._jw_by_phase, phase)
            lm_head = None if jw_phase is None else jw_phase.lm_head
            if lm_head is not None:
                if self._decode_tuning.sharded_head:
                    sh_head = self._ensure_sharded_head(phase, lm_head)
                    g1_dev = sh_head.greedy_tokens(h_wire_dev[:total]) if self._decode_tuning.greedy_accept_fast else sh_head.logits(h_wire_dev[:total])
                else:
                    from rtp_llm.tpu.worker.modules.base.head_ops import _greedy_sample_head_jax, _head_logits_jax

                    g1_dev = _greedy_sample_head_jax(h_wire_dev[:total], lm_head) if self._decode_tuning.greedy_accept_fast else _head_logits_jax(h_wire_dev[:total], lm_head)
                self._real_g1_by_hid[id(h_wire_dev)] = (g1_dev, n_seq, total, _mval(inputs, MTP_INPUT_REQUEST_SLOTS))
        if mode == "decode" and not is_tv:
            self._update_future_tokens_decode(inputs, h_dev, n_seq)
        return _Glm53AsyncFuture(h_wire_dev, aux_dev, probe, skip_aux_wire=keep_full_aux, lt_idx=lt_idx, total_tokens=total), None, meta

    def _forward_chunked_prefill(self, inputs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self._jax_trunk is None or not bool(_mval(self.config, "prefill_chunk_oversized", False)): return None
        if INPUT_FIXED_STEP_ARGS in inputs or _mval(inputs, "hidden_states") is not None: return None
        if _mval(inputs, INPUT_SEQ_LENS) is not None:
            front, order, cu_orig = self.parse_forward_front(inputs, reorder_decode_first=True)
        else:
            kv_in, cu_in = [int(x) for x in inputs["kv_lens"]], [int(x) for x in inputs["cu_seqlens"]]
            eff_in = {**inputs, "seq_lens": kv_in, **({INPUT_POSITIONS: infer_positions(cu_in, kv_in)} if _mval(inputs, INPUT_POSITIONS) is None else {})}
            front, order, cu_orig = self.parse_forward_front(eff_in, reorder_decode_first=True)
        if str(front.mode).lower() == "decode" or order is not None:
            return None
        q_chunk, s_max, n_seq = int(self._jax_trunk.plan.q_chunk), int(self._jax_trunk.plan.max_prefill_seqs), len(cu_orig) - 1
        total = len(front.token_ids)
        if total <= q_chunk and n_seq <= s_max:
            return None
        tok_ids, pos = front.token_ids, front.positions
        from collections import deque
        import numpy as np

        done, s_len = [0] * n_seq, [int(cu_orig[s + 1]) - int(cu_orig[s]) for s in range(n_seq)]
        raw_sl = [int(x) for x in inputs[INPUT_SEQ_LENS]] if _mval(inputs, INPUT_SEQ_LENS) is not None else [max(0, int(x) - s_len[i]) for i, x in enumerate(_mval(inputs, "kv_lens") or [0] * n_seq)]
        bts = [[int(b) for b in r] for r in inputs[INPUT_BLOCK_TABLES]]
        want_lm, want_sampled = bool(_mval(inputs, INPUT_COMPUTE_LM_HEAD, False)), bool(_mval(inputs, INPUT_RETURN_SAMPLED_TOKENS, False))
        need_all, skip_wire = bool(_mval(inputs, INPUT_NEED_ALL_LOGITS, False)), bool(_mval(inputs, INPUT_SKIP_WIRE_HIDDEN, False))
        cache_dev, cap_aux = bool(_mval(inputs, INPUT_CACHE_DEVICE_HIDDEN, False)), bool(_mval(inputs, INPUT_CAPTURE_AUX_HIDDEN, False))
        last_only = batch_meta.last_token_indices(inputs, total) is not None and self.is_last_stage and not need_all
        seq_h, seq_a, seq_out = [[] for _ in range(n_seq)], [[] for _ in range(n_seq)], [[] for _ in range(n_seq)]
        last_h, last_a, last_out = [None] * n_seq, [None] * n_seq, [None] * n_seq
        chunks: List[Tuple[List[Tuple[int, int, int, int, bool]], List[int], bool, Dict[str, Any]]] = []
        while True:
            items, tok_cnt = [], 0
            for s in range(n_seq):
                if (rem := s_len[s] - done[s]) <= 0:
                    continue
                if (avail := q_chunk - tok_cnt) <= 0 or len(items) >= s_max:
                    break
                take = min(rem, avail)
                items.append((s, int(cu_orig[s]) + done[s], take, raw_sl[s] + done[s], (done[s] + take) == s_len[s]))
                done[s] += take
                tok_cnt += take
                if tok_cnt >= q_chunk or len(items) >= s_max:
                    break
            if not items:
                break
            c_toks, c_pos, c_sl, c_ql, c_cu, c_bt = [], [], [], [], [0], []
            for s, lo, take, kv_off, _ in items:
                c_toks.extend(tok_ids[lo : lo + take])
                c_pos.extend(pos[lo : lo + take])
                c_sl.append(kv_off)
                c_ql.append(take)
                c_cu.append(len(c_toks))
                c_bt.append(bts[s])
            chunk_lm = want_lm and (need_all or any(it[4] for it in items))
            c_in: Dict[str, Any] = {
                INPUT_TOKEN_IDS: c_toks, INPUT_POSITIONS: c_pos, INPUT_SEQ_LENS: c_sl,
                "q_lens": c_ql, "cu_seqlens": c_cu, INPUT_BLOCK_TABLES: c_bt, INPUT_MODE: "prefill",
                **({INPUT_CAPTURE_AUX_HIDDEN: True} if cap_aux else {}), **({INPUT_LAST_TOKEN_ONLY: True} if last_only else {}),
                **({INPUT_SKIP_WIRE_HIDDEN: True} if skip_wire else {}), **({INPUT_COMPUTE_LM_HEAD: True} if chunk_lm else {}),
                **({INPUT_RETURN_SAMPLED_TOKENS: True} if (chunk_lm and want_sampled) else {}), **({INPUT_NEED_ALL_LOGITS: True} if (chunk_lm and need_all) else {}),
            }
            chunks.append((items, c_cu, chunk_lm, c_in))

        def _consume(items: Sequence[Tuple[int, int, int, int, bool]], c_cu: Sequence[int], chunk_lm: bool, c_resp: Mapping[str, Any]) -> None:
            h_u16 = bf16_wire.wire_to_bf16_u16(bytes(c_resp["hidden_states"][0]), c_resp["hidden_states"][2]) if "hidden_states" in c_resp else None
            a_u16 = bf16_wire.wire_to_bf16_u16(bytes(c_resp[AUX_HIDDEN_STATES_KEY][0]), c_resp[AUX_HIDDEN_STATES_KEY][2]) if AUX_HIDDEN_STATES_KEY in c_resp else None
            lm_k = OUTPUT_SAMPLED_TOKENS if want_sampled else OUTPUT_LOGITS
            lm_arr = np.frombuffer(bytes(c_resp[lm_k][0]), (np.int32 if want_sampled else np.float32)).reshape(tuple(c_resp[lm_k][2])) if (chunk_lm and lm_k in c_resp) else None
            for j, (s, _lo, _tk, _kv, is_fin) in enumerate(items):
                if last_only and is_fin:
                    if h_u16 is not None: last_h[s] = h_u16[j : j + 1]
                    if a_u16 is not None: last_a[s] = a_u16[j : j + 1]
                elif not last_only and h_u16 is not None:
                    seq_h[s].append(h_u16[c_cu[j] : c_cu[j + 1]])
                    if a_u16 is not None: seq_a[s].append(a_u16[c_cu[j] : c_cu[j + 1]])
                if lm_arr is not None:
                    if need_all: seq_out[s].append(lm_arr[c_cu[j] : c_cu[j + 1]])
                    elif is_fin: last_out[s] = lm_arr[j : j + 1]

        if self.async_enabled and self.async_chain is not None:
            win, inflight = min(max(1, int(self.async_chain.max_in_flight)), 2), deque()
            for items, c_cu, chunk_lm, c_in in chunks:
                inflight.append((items, c_cu, chunk_lm, self.submit_async(c_in)))
                if len(inflight) >= win:
                    it0, cu0, clm0, hdl0 = inflight.popleft()
                    _consume(it0, cu0, clm0, self.async_chain.fetch(hdl0, timeout_s=None))
            while inflight:
                it0, cu0, clm0, hdl0 = inflight.popleft()
                _consume(it0, cu0, clm0, self.async_chain.fetch(hdl0, timeout_s=None))
        else:
            for items, c_cu, chunk_lm, c_in in chunks:
                _consume(items, c_cu, chunk_lm, self.forward(c_in))
        _cat = lambda ps, ls: np.concatenate([x for x in ls if x is not None], axis=0) if last_only else np.concatenate([np.concatenate(p, axis=0) for p in ps if p], axis=0)
        out: Dict[str, Any] = {WIRE_HIDDEN_SKIPPED_KEY: True} if skip_wire else {"hidden_states": bf16_wire.hidden_to_wire((h_all := _cat(seq_h, last_h)), int(h_all.shape[0]))}
        if cap_aux and not cache_dev and (any((x is not None) for x in last_a) or any(seq_a)):
            out[AUX_HIDDEN_STATES_KEY] = bf16_wire.hidden_to_wire((a_all := _cat(seq_a, last_a)), int(a_all.shape[0]))
        if want_lm:
            lm_all = np.ascontiguousarray(np.concatenate([np.concatenate(p, axis=0) for p in seq_out if p], axis=0) if need_all else np.concatenate([x for x in last_out if x is not None], axis=0), dtype=(np.int32 if want_sampled else np.float32))
            out[OUTPUT_SAMPLED_TOKENS if want_sampled else OUTPUT_LOGITS] = (lm_all.tobytes(), ("int32" if want_sampled else "float32"), [int(d) for d in lm_all.shape])
        return out

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if (chunked := self._forward_chunked_prefill(inputs)) is not None: return chunked
        if not _mval(inputs, "return_device_handle") and _mval(inputs, "hidden_states") is None:
            if self.async_enabled: return self._forward_via_chain(inputs)
            if self._jax_trunk is not None and _mval(inputs, INPUT_COMPUTE_LM_HEAD):
                with self._profiler_step(inputs): return self.forward_materialize(*self.forward_dispatch(inputs))
        return self.forward_stage(inputs)

    def forward_stage(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np

        view, total, n_seq, mode, order, cu_orig = self._prepare_batch(inputs)
        cap_aux = bool(_mval(inputs, "capture_aux_hidden", False))
        h_in = self._permute_wire_in(_mval(inputs, "hidden_states"), order, cu_orig)
        c_in = self._permute_wire_in(_mval(inputs, "stage_carry"), order, cu_orig)
        if self._jax_trunk is not None:
            fmap = self._future_token_ids_map if (self.token_substitutor is not None and self.token_substitutor.enabled) else None
            if _mval(inputs, "return_device_handle"):
                assert self.geometry is not None
                h_dev, aux_dev, carry_dev, _ = self._jax_trunk.forward_device(view, total_tokens=total, num_seqs=n_seq, mode=mode, capture_aux_hidden=cap_aux, future_map=fmap, hidden_in=h_in, stage_carry_in=c_in)
                resp: Dict[str, Any] = {
                    "hidden_states": bf16_wire.DeviceHiddenHandle(h_dev, total_tokens=total, hidden_size=self.geometry.hidden),
                    **({AUX_HIDDEN_STATES_KEY: bf16_wire.jax_to_wire(aux_dev, rows=total)} if aux_dev is not None else {}),
                    **({"stage_carry": _i32_wire(carry_dev, total)} if carry_dev is not None else {}),
                }
            else:
                resp = self._jax_trunk.forward(view, total_tokens=total, num_seqs=n_seq, mode=mode, capture_aux_hidden=cap_aux, future_map=fmap, hidden_in=h_in, stage_carry_in=c_in, last_token_inputs=(inputs if order is None else None))
        else:
            lt_rot = batch_meta.last_token_indices(inputs, total) if (self.is_last_stage and order is None) else None
            resp = run_stage_rotate_forward(self, view, total_tokens=total, num_seqs=n_seq, hidden_in=h_in, stage_carry_in=c_in, capture_aux_hidden=cap_aux, last_token_indices=lt_rot)
        if order is not None and not _mval(inputs, "return_device_handle"):
            resp = batch_meta.unpermute_wire_resp(resp, order, cu_orig)
            if "stage_carry" in resp:
                raw, dt, shp = resp["stage_carry"]
                arr, out_c, pos_c = np.frombuffer(bytes(raw), np.int32).reshape(tuple(shp)), np.empty(tuple(shp), np.int32), 0
                for idx in order:
                    s0, s1 = cu_orig[idx], cu_orig[idx + 1]
                    out_c[s0:s1] = arr[pos_c : pos_c + (s1 - s0)]
                    pos_c += s1 - s0
                resp["stage_carry"] = (out_c.tobytes(), dt, list(out_c.shape))
            if self.is_last_stage and (l_idx := batch_meta.last_token_indices(inputs, total)):
                hs = _mval(resp, "hidden_states")
                if type(hs) is tuple and len(hs) == 3 and type(hs[0]) in (bytes, bytearray, memoryview):
                    raw_b, dt_h, shp_h = bytes(hs[0]), hs[1], hs[2]
                    rows_h = int(shp_h[0])
                    rb = len(raw_b) // rows_h if rows_h > 0 else 0
                    if rb > 0:
                        resp["hidden_states"] = (b"".join(raw_b[i * rb : (i + 1) * rb] for i in l_idx), dt_h, [len(l_idx), *shp_h[1:]])
        if _mval(inputs, AUX_HIDDEN_STATES_KEY) is not None:
            resp[AUX_HIDDEN_STATES_KEY] = mtp.merge_aux_hidden_wire(inputs[AUX_HIDDEN_STATES_KEY], resp[AUX_HIDDEN_STATES_KEY]) if AUX_HIDDEN_STATES_KEY in resp else inputs[AUX_HIDDEN_STATES_KEY]
        return resp

    def _unwrap_fixed_mtp_inputs(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        if INPUT_FIXED_STEP_ARGS not in inputs:
            return dict(inputs)
        from rtp_llm.tpu.worker import server_helpers

        if (spec := _mval(inputs, INPUT_FIXED_STEP_SPEC)) is not None and self._fixed_ring_spec is not spec:
            self.init_fixed_ring(spec)
        wire = inputs[INPUT_FIXED_STEP_ARGS]
        dec = server_helpers._decode_fixed_step_inputs(wire, self._attached_ring(self._ssot_mla), supports_fixed_step=False, is_mtp_commit=True)
        if MTP_INPUT_PAIRED_HIDDENS not in dec and MTP_INPUT_PAIRED_HIDDENS in inputs:
            dec[MTP_INPUT_PAIRED_HIDDENS] = inputs[MTP_INPUT_PAIRED_HIDDENS]
        if wire.mtp_num_tokens > 0:
            dec[MTP_INPUT_NUM_TOKENS] = int(wire.mtp_num_tokens)
        if wire.request_slots:
            dec[MTP_INPUT_REQUEST_SLOTS] = list(wire.request_slots)
        return dec

    def mtp_propose(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        return super().mtp_propose(self._unwrap_fixed_mtp_inputs(inputs))

    def mtp_commit_and_propose(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        return super().mtp_commit_and_propose(self._unwrap_fixed_mtp_inputs(inputs))

    def mtp_commit(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        inputs = self._unwrap_fixed_mtp_inputs(inputs)
        last_only, skip_greedy = bool(_mval(inputs, "last_only_rows", False)), bool(_mval(inputs, "skip_greedy", False))
        prop = self._mtp_proposer
        if prop is None or (not last_only and not skip_greedy) or "_commit_device" not in dir(prop):
            return super().mtp_commit(inputs)
        import numpy as np

        acc = [[int(t) for t in r] for r in inputs[MTP_INPUT_ACCEPTED_TOKENS]]
        tables = [[int(b) for b in r] for r in inputs[MTP_INPUT_DRAFT_BLOCK_TABLES]]
        kv_lens = [int(x) for x in inputs[MTP_INPUT_DRAFT_KV_LENS]]
        raw_p = inputs[MTP_INPUT_PAIRED_HIDDENS]
        if type(raw_p) is mtp.DevicePairedHiddens or mtp._is_jax_array(raw_p):
            paired: Any = raw_p
        else:
            w = TensorPayload.from_wire(raw_p)
            w.validate()
            paired = mtp.mtp_hidden_from_wire(w.data, list(w.shape))
        jax, _, _ = sbind.require_worker_jax()
        n_seq, skip_wire = len(acc), bool(_mval(inputs, MTP_INPUT_SKIP_WIRE_HIDDENS, False))
        guard = prop.draft_ctrl._guard_ctx(jax, "glm53_mtp.commit")
        try:
            with guard if guard is not None else contextlib.nullcontext():
                h_dev, first_dev, last_dev, order, cu, _ = prop._commit_device(acc, paired, tables, kv_lens, skip_greedy=skip_greedy)
        finally:
            if guard is not None:
                prop.draft_ctrl._last_guard_report = guard.report
        if skip_greedy or first_dev is None:
            first = [0] * n_seq
        else:
            first = [int(v) for v in np.asarray(spmd_mesh.to_host_np(jax, first_dev)).reshape(-1).tolist()[:n_seq]]
        if last_only or skip_wire:
            last_np = np.asarray(spmd_mesh.to_host_np(jax, last_dev), np.float32)[:n_seq]
            if last_only:
                return {"last_hidden": mtp.mtp_hidden_to_wire(last_np), "last_only_rows_used": True, "hidden_lens": [len(r) for r in acc], "first_proposal": first}
            return {"hiddens": mtp._zero_wire([cu[-1], int(last_np.shape[-1])]), "hidden_lens": [len(r) for r in acc], "first_proposal": first, "last_hidden": mtp.mtp_hidden_to_wire(last_np)}
        h_ord_raw = spmd_mesh.to_host_np(jax, h_dev)
        h_orig, last_h = _unpermute_hiddens(np.asarray(h_ord_raw, np.float32)[: cu[-1]], order, cu, n_seq)
        return {"hiddens": mtp.mtp_hidden_to_wire(np.asarray(h_orig, np.float32)), "hidden_lens": [len(r) for r in acc], "first_proposal": first, "last_hidden": mtp.mtp_hidden_to_wire(last_h)}

    def mtp_round_dispatch(self, inputs: Mapping[str, Any]) -> Any:
        inputs = self._unwrap_fixed_mtp_inputs(inputs)
        req_slots, subst = _mval(inputs, MTP_INPUT_REQUEST_SLOTS), self.token_substitutor
        lean = bool(_mval(inputs, MTP_INPUT_SKIP_WIRE_HIDDENS, True))
        ctx = self._mtp_proposer._lean_round_ctx(lean) if (self._mtp_proposer is not None and "_lean_round_ctx" in dir(self._mtp_proposer)) else contextlib.nullcontext()
        with ctx:
            if req_slots is not None and subst is not None and subst.enabled:
                out = super().mtp_round_dispatch({k: v for k, v in inputs.items() if k != MTP_INPUT_REQUEST_SLOTS})
                dev_toks = out.device_tokens
                if dev_toks is not None:
                    import jax, numpy as np

                    rows_b, sl = int(dev_toks.shape[0]), np.asarray(req_slots, dtype=np.int32).reshape(-1)
                    if int(sl.shape[0]) < rows_b:
                        pad = np.full((rows_b,), -1, dtype=np.int32)
                        pad[: int(sl.shape[0])] = sl
                        sl = pad
                    sh = self._mtp_round_future_map_sharding()
                    self.update_device_future_map(spmd_mesh.put_to_target(jax, sl, sh) if sh is not None else sl, dev_toks, sharding_or_device=sh)
                return out
            return super().mtp_round_dispatch(inputs)

    def update_device_future_map(self, req_slot_indices: Any, next_tokens_or_rows: Any, valid_mask: Any = None, *, donate_map: bool = False, sharding_or_device: Any = None) -> Any:
        import numpy as np

        c = lambda v, dt: (np.asarray(v, dtype=dt) if type(v) in (list, tuple) else v)
        return super().update_device_future_map(c(req_slot_indices, np.int32), c(next_tokens_or_rows, np.int32), c(valid_mask, np.bool_), donate_map=donate_map, sharding_or_device=sharding_or_device)

    def _after_kv_write(self, blocks: Sequence[int], _layers: Sequence[int], *, register_used: bool = True) -> None:
        del blocks, _layers, register_used
        if self._spmd_kv_invalidate is not None and (self._jax_trunk is None or self._jax_trunk._kv_phase != self._jax_trunk.plan.primary_phase):
            self._spmd_kv_invalidate()

    def free_blocks(self, block_ids: Sequence[int]) -> Dict[str, Any]:
        if not (bids := kv_pools.norm_block_indices(block_ids, "block_ids")): return {"freed_blocks": 0}
        return {"freed_blocks": len(bids)}

    def zero_blocks(self, block_ids: Sequence[int], tag: Optional[str] = None) -> None:
        if self.kv_pools is None: raise RuntimeError("Glm53Runner KV pools are not initialized")
        tags = (TAG_MLA_KV, TAG_INDEXER_KV) if tag is None else (normalize_glm53_tag(tag),)
        lock_specs = [(t, l) for t, lm in ((TAG_MLA_KV, self.kv_pools.mla_nope), (TAG_INDEXER_KV, self.kv_pools.indexer_kv)) if t in tags for l in sorted(lm)]
        with contextlib.ExitStack() as stk:
            for t, l in lock_specs: stk.enter_context(pd_wire.get_layer_io_lock(t, l))
            with self._kv_pool_lock:
                self.kv_pools.zero_blocks(block_ids, tag=tag)
                self._after_kv_write(block_ids, (), register_used=False)

    def copy_blocks(self, source_blocks: Sequence[int], target_blocks: Sequence[int], layers: Optional[Sequence[int]] = None, *, tag: Optional[str] = None, token_lengths: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        if self.kv_pools is None: raise RuntimeError("Glm53Runner KV pools are not initialized")
        srcs, dsts = kv_pools.norm_block_indices(source_blocks, "source_blocks"), kv_pools.norm_block_indices(target_blocks, "target_blocks")
        if len(srcs) != len(dsts): raise ValueError(f"source_blocks len {len(srcs)} != target_blocks len {len(dsts)}")
        if len(set(dsts)) != len(dsts): raise ValueError(f"target_blocks must be unique, got {dsts!r}")
        if not srcs: return {"copied_blocks": 0, "completed": True}
        tags = (TAG_MLA_KV, TAG_INDEXER_KV) if tag is None else (normalize_glm53_tag(tag),)
        mla_set, idx_set = set(self.kv_pools.mla_nope), set(self.kv_pools.indexer_kv)
        owned_for_tags = (mla_set if TAG_MLA_KV in tags else set()) | (idx_set if TAG_INDEXER_KV in tags else set())
        if layers is None:
            mla_layers = sorted(mla_set) if TAG_MLA_KV in tags else ()
            idx_layers = sorted(idx_set) if TAG_INDEXER_KV in tags else ()
        else:
            req_layers = [int(l) for l in layers]
            if any(l not in owned_for_tags for l in req_layers):
                raise LayerRoleError(f"requested layers {req_layers} not in owned pool layers {sorted(owned_for_tags)}")
            mla_layers = [l for l in req_layers if l in mla_set] if TAG_MLA_KV in tags else ()
            idx_layers = [l for l in req_layers if l in idx_set] if TAG_INDEXER_KV in tags else ()
        lock_specs = [*((TAG_MLA_KV, l) for l in sorted(set(mla_layers))), *((TAG_INDEXER_KV, l) for l in sorted(set(idx_layers)))]
        with contextlib.ExitStack() as stk:
            for t, l in lock_specs: stk.enter_context(pd_wire.get_layer_io_lock(t, l))
            with self._kv_pool_lock:
                for t_tag in tags:
                    cap = int(self.num_blocks[t_tag])
                    for b in (*srcs, *dsts):
                        if not 0 <= int(b) < cap: raise ValueError(f"{t_tag} block {b} out of range [0, {cap})")
                self.kv_pools.copy_blocks(srcs, dsts, mla_layers=mla_layers, indexer_layers=idx_layers, token_lengths=token_lengths)
                self._after_kv_write(dsts, (*mla_layers, *idx_layers))
        return {"copied_blocks": len(srcs), "completed": True}

    def kv_wait_ready(self, layers: Optional[List[int]] = None, *, tag: Optional[str] = None) -> None:
        if self.kv_pools is None: return
        ad = self._pd_kv_wire_adapter()
        desc, _ = ad.parse(tag)
        for lyr in sorted(set(pd_wire.validate_layer_indices(layers, desc.known_layers(), desc.tag))):
            with ad._layer_lock(desc, lyr), self._kv_pool_lock:
                pd_wire.LayerReadyGroup(desc.get_arrays(lyr)).block_until_ready()

    def get_dma_pool_specs(self) -> Dict[str, Dict[int, Any]]:
        if (p := self.kv_pools) is None:
            return {}
        from rtp_llm.tpu.worker.runtime.jax_transfer_transport import DmaPoolEntry

        def _set_mla(a: Sequence[Any], _l: int) -> None:
            with self._kv_pool_lock:
                p.replace_mla(_l, a[0], a[1])

        def _set_idx(a: Sequence[Any], _l: int) -> None:
            with self._kv_pool_lock:
                p.replace_indexer(_l, a[0])

        return {
            TAG_MLA_KV: {
                int(l): DmaPoolEntry(tuple(p.mla_pair(l)), setter=lambda a, _l=int(l): _set_mla(a, _l))
                for l in sorted(p.mla_nope)
            },
            TAG_INDEXER_KV: {
                int(l): DmaPoolEntry((p.indexer_row(l),), setter=lambda a, _l=int(l): _set_idx(a, _l))
                for l in sorted(p.indexer_kv)
            },
        }

    def dma_tag_contracts(self) -> Dict[str, Any]:
        if not (specs := self.get_dma_pool_specs()):
            return {}
        from rtp_llm.tpu.worker.runtime import pd_dma_ops

        ltag = "packed64" if (self.rope_layout is not None and self.rope_layout.form == "packed") else "standard"
        tp = int(self._jax_trunk.plan.tp_size) if self._jax_trunk is not None else 1
        return {
            tag: pd_dma_ops.build_tag_contract(
                tag,
                {l: ent.arrays for l, ent in by_lyr.items()},
                num_blocks=int(_mval(self.num_blocks, tag, PAGE_SIZE)),
                page_size=self.page_size,
                tp_size=tp,
                layout_tag=(ltag if tag == TAG_MLA_KV else "standard"),
            )
            for tag, by_lyr in specs.items()
        }

    def apply_dma_imported_blocks(
        self, tag: str, blocks: Sequence[int], layers: Optional[Sequence[int]] = None, *, phys_map: Optional[Mapping[int, int]] = None
    ) -> None:
        del tag
        self._after_kv_write(blocks, layers or ())
        if phys_map:
            upd = {int(k): int(v) for k, v in phys_map.items()}
            for obj in (self._jax_trunk, self._mtp_draft_jit):
                if obj is not None and "_logical_to_phys_dp" in dir(obj):
                    obj._logical_to_phys_dp.update(upd)

    def state(self) -> Dict[str, Any]:
        jax_panel = None if self._jax_trunk is None else self._jax_trunk.state()
        sp = None if self._jax_trunk is None else self._jax_trunk.plan
        extra: Dict[str, Any] = {
            "plan_ready": bool(self._plan_ready), "mtp_enabled": bool(self.mtp_enabled), "supports_device_lm_head": True,
            "supports_2graph_spec": self._two_graph_coord is not None,
            **({"hbm_kv_budget": dict(self._auto_hbm_budget)} if self._auto_hbm_budget is not None else {}),
            "supports_device_sampling": True, "numeric_first_layer": bool(self.numeric_first_layer),
            "numeric_full_trunk": bool(self.numeric_full_trunk), "glm53_runner": bool(self.glm53_runner),
            "forward_face": self._face(), "pending": [f"{gid}: {note}" for gid, note in GAPS],
            **({"mtp": {"mtp_layer": (None if self.layer_plan is None else self.layer_plan.mtp_layer), "proposer_ready": self._mtp_proposer is not None, "skip_topk": (True if self._mtp_proposer is None else self._mtp_proposer.skip_topk), "pool_pages": _mval(self.num_blocks, TAG_MLA_KV), **({"draft_jit": self._mtp_draft_jit.state()} if self._mtp_draft_jit is not None else {})}} if self.mtp_enabled else {}),
            **({"jax_trunk": jax_panel} if jax_panel is not None else {}),
            **({"layer_plan": self.layer_plan.summary()} if self.layer_plan is not None else {}),
            **({"kv_plan": self.kv_plan.summary(), "num_blocks": dict(self.num_blocks)} if self.kv_plan is not None else {}),
            **({"topk_buffer": {"shape": list(self.topk_buffer_plan.shape()), "dtype": self.topk_buffer_plan.dtype, "num_full_writers": len(self.layer_plan.full_indexer_layers)}} if (self.topk_buffer_plan is not None and self.layer_plan is not None) else {}),
            **({"loaded_layers": list(self.stage.loaded_layers())} if self.stage is not None else {}),
            **({"layer_devices": {int(k): str(v) for k, v in self._layer_device_map.items()}} if self._layer_device_map else {}),
            **({"ckpt_form": self._stage_ckpt_form} if self._stage_ckpt_form is not None else {}),
            **({"spmd": (ss := sp.summary()), **({"tp_size": ss["tp_size"], "pp_size": int(sp.pp_size)} if (sp.is_spmd or sp.pp_size > 1) else {})} if sp is not None else {}),
            **({"aot_dispatch": jax_panel["aot_dispatch"]} if (jax_panel is not None and "aot_dispatch" in jax_panel) else {}),
            **({"compile_guard": jax_panel["compile_guard"]} if (jax_panel is not None and "compile_guard" in jax_panel) else {}),
            **({"hbm_stats": hbm} if (hbm := self._local_hbm_stats()) is not None else {}),
        }
        return self.base_state_panel(extra)

    def _local_hbm_stats(self) -> Optional[Dict[str, Any]]:
        try:
            from rtp_llm.tpu.worker.weights import spec_bind as sbind
            jax, _, _ = sbind.require_worker_jax()
            rows = [r for d in jax.local_devices() if "memory_stats" in dir(d) and type(r := d.memory_stats()) is dict and "bytes_in_use" in r]
            if not rows: return None
            return {"num_local_devices": len(rows), "max_in_use_gib": round(max(int(r["bytes_in_use"]) for r in rows) / (1024**3), 3), "max_peak_gib": round(max(int(r["peak_bytes_in_use"]) for r in rows if "peak_bytes_in_use" in r) / (1024**3), 3) if any("peak_bytes_in_use" in r for r in rows) else None, "limit_gib": round(int(rows[0]["bytes_limit"]) / (1024**3), 3) if "bytes_limit" in rows[0] else None}
        except Exception: return None


def runner_factory(config: Dict[str, Any]) -> Glm53Runner: return Glm53Runner(config)
