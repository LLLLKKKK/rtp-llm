# -*- coding: utf-8 -*-
"""DeepSeek V4.1 TPU worker runner and 5-tag PD KV wire helpers."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES,
    INPUT_CU_SEQLENS,
    INPUT_FIXED_STEP_ARGS,
    INPUT_FIXED_STEP_HEADER,
    INPUT_FIXED_STEP_SPEC,
    INPUT_LAST_TOKEN_ONLY,
    INPUT_MODE,
    INPUT_POSITIONS,
    INPUT_Q_LENS,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    TensorPayload,
    WorkerRequestError,
    attach_aux_hidden_states,
)
from rtp_llm.tpu.worker.core.fixed_block_table import FixedBlockTableSSOT, FixedRingRunnerMixin, PoolSSOTSpec
from rtp_llm.tpu.worker.modules.base import multimodal as mm
from rtp_llm.tpu.worker.modules.moe import ep_moe
from rtp_llm.tpu.worker.modules.speculative.dspark import (
    DSPARK_PHASE_COMMIT,
    DSPARK_PHASE_PROPOSE,
    forward_dspark_payload,
    validate_dspark_phase,
)
from rtp_llm.tpu.worker.runtime import (
    async_chain as achain,
    batch_meta as bm,
    bf16_wire as bfw,
    pd_wire as pdw,
    spmd_mesh as sp,
)
from rtp_llm.tpu.worker.runtime.spmd_runner import TpuSpmdRunner
from rtp_llm.tpu.worker.weights import pp_stage_slice as pps, quant_bind as qbind, spec_bind as sbind

from .config import (
    ALL_TAGS,
    DEFAULT_PREFILL_Q_BUCKETS,
    DEFAULT_PREFILL_Q_CHUNK,
    DEFAULT_PREFILL_S_MAX,
    DsaCacheSet,
    DsaForwardMeta,
    Dsv41HostLayer,
    Dsv41LayerPlan,
    Dsv41ModelParams,
    Dsv41SliceConfig,
    SLICE4_BASE_LAYERS,
    TAG_SWA,
    _mval,
    build_dsv41_dspark_config,
    build_dsv41_dspark_pool_spec,
    build_layer_plans,
    is_spmd_active,
    mhc_comb_gated_enabled,
    resolve_aux_capture_layer_ids,
)
from .dp_pages import (
    Dsv41PdKvWireMixin,
    _active_spmd,
    _spmd_arr,
    _spmd_locs,
    _spmd_read,
    _spmd_tag_entries,
    _spmd_target,
    _spmd_write,
    kv_layers,
    layer_block_nbytes,
    pack_mxfp4_rows,
    pack_spmd_wire_entry,
    read_blocks,
    runner_kv_layers,
    runner_kv_read,
    runner_kv_write,
    unpack_mxfp4_rows,
    unpack_spmd_wire_entry,
    write_blocks,
)
from .dspark import build_spmd_dspark_runtime
from .spmd_plan import (
    Dsv41SpmdPlan,
    Dsv41SpmdPools,
    build_dsv41_spmd_plan,
    init_spmd_pools,
    load_and_bind_stage_weights,
    shard_stage_weights,
)
from .trunk import (
    Dsv41DeviceStepResult,
    Dsv41StepOutput,
    Dsv41StepPrep,
    Dsv41Tp20JitRuntime,
    _reorder_rows,
    ensure_stage_plan_for_tp20,
    pick_step_bucket_size,
    resolve_direct_step_contract,
    resolve_tp20_jit_config,
    run_spmd_stage_step,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Dsv41ParsedStep:
    phase: str
    toks: Any
    pos: Any
    h_in: Any
    c_in: Any
    up_aux: Any
    bt: Any
    slots: Any
    cu_q: Any
    seq_lens: Optional[List[int]]
    q_lens: Optional[List[int]]
    has_mm: bool
    mm_embeds: Any
    mm_mask: Any
    img_mask: Any
    cap_aux: bool
    last_only: bool


@dataclass(frozen=True)
class Dsv41PackedPrefillSlice:
    toks: Any
    pos: Any
    h_in: Any
    c_in: Any
    mm_embeds: Any
    mm_mask: Any
    img_mask: Any
    bt: Any
    slots: List[int]
    cu_q: List[int]
    seq_lens: List[int]
    keep_seq_indices: Tuple[int, ...]
    n_tok: int


class Dsv41SkeletonPending(RuntimeError):
    pass


def _wire_to_f32(val: Any) -> Optional[Any]:
    import numpy as np

    if val is None:
        return None
    val = val.to_wire() if type(val) is TensorPayload else val
    if type(val) in (tuple, list) and len(val) == 3 and type(val[0]) in (bytes, bytearray, memoryview):
        raw_b, dt, shp = bytes(val[0]), str(val[1]), tuple(int(d) for d in val[2])
        if dt == "bfloat16":
            return bfw.bf16_u16_to_f32(bfw.wire_to_bf16_u16(raw_b, shp))
        return np.frombuffer(raw_b, dtype=np.float32).reshape(shp).copy()
    return np.asarray(val, dtype=np.float32)


class _Dsv41StageFuture(achain.MultiTensorFuture):
    def __init__(self, hidden_dev: Any, aux_dev: Any, carry_dev: Any, prep: Dsv41StepPrep, *, upstream_aux: Optional[Any] = None, is_last_stage: bool = True, has_aux: bool = False) -> None:
        super().__init__(hidden_dev, aux_dev)
        self._carry_fut = None if carry_dev is None else achain.MultiTensorFuture(carry_dev)
        self._prep, self._up_aux, self._is_last, self._has_aux = prep, upstream_aux, bool(is_last_stage), bool(has_aux)

    def is_ready(self) -> bool:
        return super().is_ready() and (self._carry_fut is None or self._carry_fut.is_ready())

    def block_until_ready(self) -> None:
        super().block_until_ready()
        if self._carry_fut is not None:
            self._carry_fut.block_until_ready()

    def device_get(self) -> Any:
        import numpy as np

        raw = super().device_get()
        if self._prep.last_only and not self._has_aux:
            return np.ascontiguousarray(raw[: int(self._prep.n_seq)])
        return np.ascontiguousarray(_reorder_rows(raw, self._prep))

    def aux_wire(self, total_tokens: int) -> Optional[Tuple[bytes, str, List[int]]]:
        import numpy as np

        loc = self.get_aux_host()
        loc_r = None if loc is None else np.ascontiguousarray(_reorder_rows(loc, self._prep))
        if self._up_aux is not None and loc_r is not None:
            return bfw.hidden_to_wire(np.concatenate([bfw.f32_to_bf16_u16(self._up_aux), loc_r], axis=-1), int(total_tokens))
        if loc_r is not None:
            return bfw.hidden_to_wire(loc_r, int(total_tokens))
        return bfw.encode_bf16_wire(self._up_aux[: int(total_tokens)]) if self._up_aux is not None else None

    def extra_keys(self) -> Dict[str, Any]:
        import numpy as np

        if self._is_last or self._carry_fut is None:
            return {}
        return {"stage_carry": bfw.encode_bf16_wire(np.ascontiguousarray(_reorder_rows(self._carry_fut.device_get(), self._prep)))}


class _Dsv41MultiStageFuture(achain.DeviceFuture):
    _future_kind = "dsv41_multi"
    has_aux_or_extra = True

    def __init__(self, futures: Sequence[_Dsv41StageFuture], keep_indices: Sequence[Tuple[int, ...]], *, last_only: bool, is_last_stage: bool, upstream_aux: Optional[Any] = None) -> None:
        self._futs = tuple(futures)
        self._keep_indices = tuple(tuple(int(i) for i in ks) for ks in keep_indices)
        self._last_only, self._is_last, self._up_aux = bool(last_only), bool(is_last_stage), upstream_aux

    def is_ready(self) -> bool:
        return all(f.is_ready() for f in self._futs)

    def block_until_ready(self) -> None:
        for f in self._futs:
            f.block_until_ready()

    def device_get(self) -> Any:
        import numpy as np

        parts = []
        for f, ks in zip(self._futs, self._keep_indices):
            arr = np.asarray(f.device_get())
            if self._last_only:
                if ks:
                    parts.append(arr[list(ks)])
            else:
                parts.append(arr)
        return np.ascontiguousarray(np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0])

    def aux_wire(self, total_tokens: int) -> Optional[Tuple[bytes, str, List[int]]]:
        import numpy as np

        locs = []
        for f in self._futs:
            loc = f.get_aux_host()
            if loc is not None:
                locs.append(np.ascontiguousarray(_reorder_rows(loc, f._prep)))
        loc_r = (np.concatenate(locs, axis=0) if len(locs) > 1 else locs[0]) if locs else None
        if self._up_aux is not None and loc_r is not None:
            return bfw.hidden_to_wire(np.concatenate([bfw.f32_to_bf16_u16(self._up_aux), loc_r], axis=-1), int(total_tokens))
        if loc_r is not None:
            return bfw.hidden_to_wire(loc_r, int(total_tokens))
        return bfw.encode_bf16_wire(self._up_aux[: int(total_tokens)]) if self._up_aux is not None else None

    def extra_keys(self) -> Dict[str, Any]:
        import numpy as np

        if self._is_last or any(f._carry_fut is None for f in self._futs):
            return {}
        parts = [np.ascontiguousarray(_reorder_rows(f._carry_fut.device_get(), f._prep)) for f in self._futs if f._carry_fut is not None]
        return {"stage_carry": bfw.encode_bf16_wire(np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0])}


class Dsv41Runner(FixedRingRunnerMixin, Dsv41PdKvWireMixin, TpuSpmdRunner):
    name, kv_copy_skip_reason = "dsv41_runner", "multi-tag DsaCacheSet page spaces are not addressable by tag-less kv_copy"

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.stage: Optional[pps.StageSelection] = None
        self.layer_plans: Tuple[Dsv41LayerPlan, ...] = ()
        self.block_size = self.pools = self.params = self.slice_cfg = self._slice_weights = self._spmd_plan = self._tp20_rt = self._aux_capture_layer_ids = self._dspark_cfg = self._dspark_pool_spec = self._dspark_draft = self._layer_exec = self._direct_contract = self._direct_decode_buckets = self._direct_compile_cache = None
        self._ssot_swa: Optional[FixedBlockTableSSOT] = None
        self._ssots: Dict[str, FixedBlockTableSSOT] = {}
        self._moe_gmm_bind: Dict[int, qbind.MoeGmmBind] = {}
        self._layer_device_map: Dict[int, Any] = {}
        self._async_dropped_handles: List[int] = []
        self._direct_jit_cache: Dict[Any, Any] = {}
        self._decode_rep_mesh: Any = None
        self._decode_rep_sharding: Any = None

    def _ensure_ssots(self) -> None:
        if self._ssot_swa is not None:
            return
        if self._spmd_plan is not None and self._spmd_plan.ssot is not None:
            self._ssot_swa = self._spmd_plan.ssot
        else:
            nb = self.pools.num_blocks(TAG_SWA) if self.pools is not None else 16
            bs = int(self.block_size or 128)
            s_cap = max(64, int(self._fixed_ring_spec.max_seqs) if self._fixed_ring_spec is not None else 0)
            p_cap = max(nb, int(self._fixed_ring_spec.max_blocks_per_seq) if self._fixed_ring_spec is not None else 0)
            t_cap = max(2048, nb * bs, int(self._fixed_ring_spec.max_tokens) if self._fixed_ring_spec is not None else 0)
            self._ssot_swa = FixedBlockTableSSOT(PoolSSOTSpec(TAG_SWA, nb, bs, p_cap, s_cap, t_cap, kv_ranks=1), use_jax=False)
        self._ssots = {TAG_SWA: self._ssot_swa}

    def _ssot_specs_for(self, spec: Any = None) -> Tuple[Tuple[Optional[Any], Optional[str]], ...]:
        del spec
        if not self._ssots:
            return ((self._ssot_swa, TAG_SWA),)
        return tuple((self._ssots[t], t) for t in self._ssots)

    def _ensure_ssots_for_spec(self, spec: Any) -> None:
        if self.pools is None and self._spmd_plan is None:
            return
        if self._ssot_swa is not None and (int(spec.max_seqs) > self._ssot_swa.spec.s_max or int(spec.max_blocks_per_seq) > self._ssot_swa.spec.p_max or int(spec.max_tokens) > self._ssot_swa.spec.t_max):
            for s in self._ssots.values():
                s.detach_shm_ring()
            self._ssot_swa = None
            self._ssots.clear()
        self._ensure_ssots()

    def _before_close(self) -> None:
        self.on_async_reset([])

    @property
    def layer_exec(self) -> Any:
        return self._layer_exec

    def _resolve_num_blocks_by_tag(self, cfg_map: Mapping[str, Any]) -> Dict[str, int]:
        if type(by_tag := _mval(cfg_map, "num_blocks_by_tag")) is dict:
            return {t: int(by_tag[t]) for t in ALL_TAGS}
        nb = int(_mval(cfg_map, "num_blocks") or _mval(cfg_map, "kv_cache_num_blocks") or 16)
        return {t: nb for t in ALL_TAGS}

    def _resolve_spmd_blocks_per_rank(self, cfg_map: Mapping[str, Any], dp_size: int) -> int:
        del dp_size
        if _mval(cfg_map, "spmd_blocks_per_rank") is not None:
            return int(cfg_map["spmd_blocks_per_rank"])
        return max(4, self.pools.num_blocks(TAG_SWA) if self.pools is not None else 16)

    def _extract_weights(self) -> Optional[Tuple[Sequence[Union[Dsv41HostLayer, Mapping[str, Any]]], Any, Any, Any]]:
        if (syn := _mval(self.config, "_synthetic_stage_weights")) is not None:
            lset = set(self.layers)
            return [lw for lw in syn["layers"] if int(lw["layer_id"]) in lset], _mval(syn, "embed"), _mval(syn, "final_norm"), _mval(syn, "lm_head")
        if self._slice_weights is not None:
            j = self._slice_weights.jax
            return j.layers, j.embed, j.final_norm, j.head
        return None

    def init(self) -> None:
        model_dir = str(self.config["model_path"])
        self.slice_cfg, self.params = Dsv41SliceConfig.from_model_dir(model_dir), Dsv41ModelParams.from_model_dir(model_dir)
        self.stage = pps.resolve_pp_stage(self.config, self.slice_cfg.num_main_layers, respect_hack_layer_num=True)
        cfg_map = dict(self.config)
        if self.stage.pp_size is not None and self.stage.pp_size > 1:
            cfg_map.setdefault("layer_range", [self.stage.layer_start, self.stage.layer_end])
            cfg_map.setdefault("is_first_stage", self.stage.is_first_stage)
            cfg_map.setdefault("is_last_stage", self.stage.is_last_stage)
        explicit = _mval(cfg_map, "layers")
        self.layers = tuple(int(i) for i in explicit) if explicit is not None else (tuple(self.stage.loaded_layers()) if (bool(_mval(cfg_map, "full_model")) or pps.has_pp_or_stream(cfg_map) or is_spmd_active(cfg_map)) else SLICE4_BASE_LAYERS)
        if len(set(self.layers)) != len(self.layers):
            raise ValueError(f"duplicate slice layer IDs: {self.layers}")
        self.is_first_stage, self.is_last_stage = bool(self.stage.is_first_stage), bool(self.stage.is_last_stage)
        self.layer_plans, self.block_size = build_layer_plans(self.slice_cfg, self.layers), int(_mval(cfg_map, "block_size", 128))
        lset = set(self.layers)
        for lp in self.layer_plans:
            if lp.roles.ratio != 0 and (lp.roles.kv_source_of is None or lp.roles.kv_source_of not in lset):
                raise ValueError(f"dsv41 layer {lp.layer_id} (ratio={lp.roles.ratio}) requires kv_source_of={lp.roles.kv_source_of} in stage layers {self.layers}")
            if lp.roles.is_engram and not bool(_mval(cfg_map, "dry_run", False)):
                raise NotImplementedError(f"dsv41 TPU SPMD does not implement engram injection for layer {lp.layer_id}")
        self.page_size = self.block_size
        self.pools = DsaCacheSet(self.slice_cfg, self._resolve_num_blocks_by_tag(cfg_map), block_size=self.block_size, swa_phys_pad_tokens=int(_mval(cfg_map, "swa_phys_pad_tokens", 4)))
        self._aux_capture_layer_ids = resolve_aux_capture_layer_ids(cfg_map, self.slice_cfg.num_main_layers, model_dir)
        self._init_async_runner(cfg_map, chain_name="dsv41_async_chain", capacity=max(64, int(_mval(cfg_map, "max_batch_size") or 64)))
        if _mval(cfg_map, "dry_run", False):
            self._weights_ready = False
            self._ensure_ssots()
            if self._fixed_ring_spec is not None:
                self.init_fixed_ring(self._fixed_ring_spec)
            self._init_dspark(cfg_map, dry_run=True)
            return
        if _mval(cfg_map, "_synthetic_stage_weights") is None:
            load_and_bind_stage_weights(self, cfg_map)
        if (ext := self._extract_weights()) is not None and (is_spmd_active(cfg_map) or resolve_tp20_jit_config(cfg_map).enabled):
            plan = build_dsv41_spmd_plan(cfg_map)
            self.spmd_exec = plan.spmd_exec
            shard_stage_weights(plan, ext[0], embed=ext[1], final_norm=ext[2], lm_head=ext[3], params=self.params, slice_cfg=self.slice_cfg, moe_bind=self._moe_gmm_bind)
            init_spmd_pools(plan, self.params, blocks_per_rank=self._resolve_spmd_blocks_per_rank(cfg_map, plan.mode_cfg.decode_dp_size), block_size=self.block_size, slice_cfg=self.slice_cfg)
            self._spmd_plan, self._layer_exec, self._weights_ready = plan, plan.layer_exec, True
            if (tp20 := resolve_tp20_jit_config(cfg_map)).enabled:
                use_fm = bool(self.token_substitutor is not None and self.token_substitutor.enabled and self.stage.is_first_stage)
                self._tp20_rt = Dsv41Tp20JitRuntime(plan, self.params, tp20, cfg_map=cfg_map, is_first_stage=bool(self.stage.is_first_stage), is_last_stage=bool(self.stage.is_last_stage), capture_layer_ids=self._aux_capture_layer_ids or (), has_future_map=use_fm)
                self._layer_exec = self._tp20_rt._layer_exec
                if tp20.warmup_matrix:
                    self._tp20_rt.warmup(future_map=self.ensure_stage_future_map() if use_fm else None)
            else:
                if _mval(cfg_map, "prefill_token_buckets") is None or _mval(cfg_map, "decode_buckets") is None:
                    LOGGER.warning("dsv41 direct SPMD path missing explicit prefill_token_buckets/decode_buckets; falling back to defaults")
                self._direct_contract, self._direct_decode_buckets, self._direct_compile_cache = resolve_direct_step_contract(plan, cfg_map, self.block_size)
                if not bool(_mval(cfg_map, "skip_direct_warmup", False)):
                    self._warm_direct_buckets(cfg_map)
        self._ensure_ssots()
        if self._fixed_ring_spec is not None:
            self.init_fixed_ring(self._fixed_ring_spec)
        self._init_dspark(cfg_map, dry_run=False)

    def _warm_direct_buckets(self, cfg_map: Mapping[str, Any]) -> None:
        import numpy as np
        plan, c_spec = self._spmd_plan, self._direct_contract
        if plan is None or plan.spmd_pools is None or c_spec is None or self._direct_decode_buckets is None:
            return
        pools, hid, hc = plan.spmd_pools, int(self.params.hidden_size), int(self.params.hc_mult)
        ppr, sm, pm = int(pools.blocks_per_rank), int(c_spec.s_max), int(c_spec.p_max)
        is_f, is_l = (bool(self.stage.is_first_stage), bool(self.stage.is_last_stage)) if self.stage is not None else (True, True)
        fmap = self.ensure_stage_future_map() if (self.token_substitutor is not None and self.token_substitutor.enabled and is_f) else None
        for b in c_spec.q_buckets:
            if b > int(_mval(cfg_map, "direct_warmup_max_q", 128)):
                continue
            run_spmd_stage_step(plan, phase="prefill", params=self.params, token_ids=np.zeros((b,), np.int32) if is_f else None, hidden_in=None if is_f else np.zeros((b, hc * hid), np.float32), stage_carry=None if is_f else np.full((b, hc), 1.0 / hc, np.float32), positions=np.arange(b, dtype=np.int32), valid_mask=np.zeros((b,), dtype=bool), block_tables=np.zeros((sm, pm), np.int32), slot_indices=np.arange(sm, dtype=np.int32), is_first_stage=is_f, is_last_stage=is_l, capture_layer_ids=self._aux_capture_layer_ids or (), jit_cache=self._direct_jit_cache, bucket_size=b, s_max=sm, p_max=pm, last_only=False)
        kvr = int(pools.kv_ranks)
        for b in self._direct_decode_buckets:
            bt_w = np.repeat((np.arange(b, dtype=np.int32) % kvr)[:, None] * ppr, ppr, axis=1) if kvr > 1 else np.zeros((b, ppr), np.int32)
            run_spmd_stage_step(plan, phase="decode", params=self.params, token_ids=np.zeros((b,), np.int32) if is_f else None, hidden_in=None if is_f else np.zeros((b, hc * hid), np.float32), stage_carry=None if is_f else np.full((b, hc), 1.0 / hc, np.float32), positions=np.zeros((b,), np.int32), valid_mask=np.zeros((b,), dtype=bool), block_tables=bt_w, slot_indices=np.arange(b, dtype=np.int32), is_first_stage=is_f, is_last_stage=is_l, capture_layer_ids=self._aux_capture_layer_ids or (), future_map=fmap, jit_cache=self._direct_jit_cache, bucket_size=b, s_max=sm, p_max=pm)
        pools.k = [sp.zero_array_preserving_sharding(a) for a in pools.k]
        pools.v = [sp.zero_array_preserving_sharding(a) for a in pools.v]
        if pools.global_pools is not None:
            pools.global_pools = tuple([sp.zero_array_preserving_sharding(a) for a in g] for g in pools.global_pools)  # type: ignore[assignment]

    def _init_dspark(self, cfg_map: Mapping[str, Any], *, dry_run: bool) -> None:
        if (self.stage is not None and not self.stage.is_last_stage) or (spec := build_dsv41_dspark_pool_spec(cfg_map, int(self.block_size or 128), head_dim=int(self.params.head_dim))) is None:
            self._dspark_draft = None
            return
        self._dspark_pool_spec, self._dspark_cfg = spec, build_dsv41_dspark_config(str(cfg_map["model_path"]), spec.num_layers, self._aux_capture_layer_ids)
        if not dry_run:
            ext = self._extract_weights()
            self._dspark_draft = build_spmd_dspark_runtime(self._dspark_cfg, spec, spmd_plan=self._spmd_plan, cfg_map=cfg_map, embed_weight=None if ext is None else ext[1], final_norm_weight=None if ext is None else ext[2], comb_gated=mhc_comb_gated_enabled(cfg_map))

    def state(self) -> Dict[str, Any]:
        pools_spmd = None if self._spmd_plan is None else self._spmd_plan.spmd_pools
        extra: Dict[str, Any] = {
            "plan_ready": bool(self.layer_plans),
            "block_size": self.block_size,
            "dry_run": bool(_mval(self.config, "dry_run", False)),
            "moe_gmm_bound": bool(self._moe_gmm_bind),
            "moe_gmm_layers": sorted(self._moe_gmm_bind),
            "prefill_chunk": ep_moe.resolve_chunk_gate(_mval(self.config, "prefill_chunk"), None, what="prefill_chunk"),
            "tp_size": int(_mval(self.config, "tp_size") or 1),
            "spmd_parallel": bool(self._spmd_plan is not None),
            "async_enabled": bool(self.async_enabled),
            **({"blocks_per_rank": int(pools_spmd.blocks_per_rank), "kv_ranks": int(pools_spmd.kv_ranks), "spmd_blocks_total": int(pools_spmd.blocks_per_rank) * int(pools_spmd.kv_ranks)} if pools_spmd is not None else {}),
            **({"loaded_layers": list(self.layers)} if self.stage is not None else {}),
            **({"layer_devices": {int(k): str(v) for k, v in self._layer_device_map.items()}} if self._layer_device_map else {}),
            **({"parallel_summary": self._spmd_plan.parallel_summary(), "stage_devices": [sp.device_id(d) for d in self._spmd_plan.stage_devices]} if self._spmd_plan is not None else {}),
            **({"tp20_jit_buckets": self._tp20_rt.state()} if self._tp20_rt is not None else {}),
            **({"direct_compile_cache": self._direct_compile_cache.stats()} if self._direct_compile_cache is not None else {}),
            **({"aux_capture_layer_ids": list(self._aux_capture_layer_ids), "aux_hidden_width": len(self._aux_capture_layer_ids) * int(self.params.hidden_size)} if self._aux_capture_layer_ids else {}),
            **({**self._dspark_pool_spec.state(), "dspark_target_layer_ids": (list(self._dspark_cfg.target_layer_ids) if self._dspark_cfg is not None else []), "dspark_draft_weights": bool(self._dspark_draft is not None)} if self._dspark_pool_spec is not None else {}),
            **({"async_dropped_handles": list(self._async_dropped_handles)} if self._async_dropped_handles else {}),
            **({"tags": list(self.pools.tags), "pools_summary": self.pools.summary()} if self.pools is not None else {}),
        }
        return self.base_state_panel(extra)

    def zero_blocks(self, updates: Sequence[Tuple[str, int]]) -> Dict[str, List[int]]:
        return self.pools.zero_blocks(updates)

    def on_async_reset(self, dropped_handles: List[int]) -> None:
        super().on_async_reset(dropped_handles)
        self._async_dropped_handles, self._future_token_ids_map = [int(h) for h in dropped_handles], None

    def dspark_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return forward_dspark_payload(self._dspark_draft, inputs, phase=DSPARK_PHASE_PROPOSE)

    def dspark_commit(self, inputs: Dict[str, Any], hiddens: Any = None) -> Dict[str, Any]:
        return forward_dspark_payload(self._dspark_draft, ({**inputs, "seed_hiddens": hiddens} if hiddens is not None else inputs), phase=DSPARK_PHASE_COMMIT)

    def _ensure_ready(self) -> None:
        if self._spmd_plan is not None:
            return
        ext = self._extract_weights()
        if _mval(self.config, "dry_run", False) or ext is None:
            raise Dsv41SkeletonPending("weights not loaded (dry_run=True)")
        self._spmd_plan = ensure_stage_plan_for_tp20(self.config, layer_weights=ext[0], embed=ext[1], final_norm=ext[2], lm_head=ext[3], params=self.params, num_blocks=self._resolve_spmd_blocks_per_rank(self.config, 1), block_size=int(self.block_size or 16), slice_cfg=self.slice_cfg, moe_bind=self._moe_gmm_bind)
        self.spmd_exec, self._layer_exec, self._weights_ready = self._spmd_plan.spmd_exec, self._spmd_plan.layer_exec, True

    def _pick_step_buckets(self, phase: str, total: int, n_seq: int) -> Tuple[int, int]:
        plan = self._spmd_plan
        if plan is None:
            return max(1, int(total)), max(1, int(n_seq))
        mc = plan.mode_cfg
        if phase == "prefill":
            bks = self._tp20_rt.contract.q_buckets if self._tp20_rt is not None else (plan.prefill_q_buckets or DEFAULT_PREFILL_Q_BUCKETS)
            sm = int(self._tp20_rt.contract.s_max) if self._tp20_rt is not None else int(plan.prefill_s_max)
            return bm.pick_bucket(max(1, int(total)), bks, align=math.lcm(max(1, int(mc.prefill_cp_size)), max(1, int(mc.prefill_tp_size))), label="prefill"), max(sm, int(n_seq))
        dec_b = self._tp20_rt.cfg.decode_buckets if self._tp20_rt is not None else (self._direct_decode_buckets or plan.decode_buckets)
        b_tok = bm.pick_bucket(max(1, int(total)), dec_b, align=max(1, int(mc.decode_dp_size)), label="decode")
        return b_tok, max(b_tok, int(n_seq))

    def _parse_step(self, inputs: Mapping[str, Any], hidden_in: Any = None) -> Dsv41ParsedStep:
        import numpy as np

        if INPUT_FIXED_STEP_ARGS in inputs:
            self._ensure_ssots()
            assert self._ssot_swa is not None
            wire, hdr = inputs[INPUT_FIXED_STEP_ARGS], inputs[INPUT_FIXED_STEP_HEADER]
            if (spec := _mval(inputs, INPUT_FIXED_STEP_SPEC)) is not None and self._fixed_ring_spec is not spec:
                self.init_fixed_ring(spec)
            phase = "prefill" if str(hdr.mode) != MODE_DECODE else "decode"
            t_act, n_act = int(hdr.total_tokens), int(hdr.num_seqs)
            t_b, s_b = self._pick_step_buckets(phase, t_act, n_act)
            view = self._ssot_swa.stage_step_inplace(header=hdr, tcp_frame=wire.tcp_frame, t_bucket=t_b, s_bucket=s_b)
            pos_src = view.positions_d[0] if view.positions_d.ndim == 2 else view.positions_d
            h_in = _wire_to_f32(hidden_in if hidden_in is not None else _mval(inputs, "hidden_states"))
            is_l = bool(self.stage.is_last_stage) if self.stage is not None else True
            cap_aux = bool(_mval(inputs, "capture_aux_hidden") or self._aux_capture_layer_ids)
            up_aux = _wire_to_f32(_mval(inputs, "aux_hidden_states"))
            last_only = bool(phase == "prefill" and (wire.last_token_only or _mval(inputs, INPUT_LAST_TOKEN_ONLY) or _mval(inputs, "return_last_token_only") or _mval(inputs, "last_only")) and is_l and (not cap_aux) and (up_aux is None))
            return Dsv41ParsedStep(
                phase=phase,
                toks=view.token_ids_d[:t_act].copy(),
                pos=pos_src[:t_act].copy(),
                h_in=h_in,
                c_in=_wire_to_f32(_mval(inputs, "stage_carry")),
                up_aux=up_aux,
                bt=view.block_table_d[:n_act, :max(1, int(hdr.active_block_width))].copy(),
                slots=(np.asarray(wire.request_slots, dtype=np.int32) if wire.request_slots else None),
                cu_q=[int(x) for x in view.cu_q_d[: n_act + 1]],
                seq_lens=[int(x) for x in view.seq_lens_d[:n_act]],
                q_lens=[int(x) for x in view.q_lens_d[:n_act]],
                has_mm=False,
                mm_embeds=None,
                mm_mask=None,
                img_mask=None,
                cap_aux=cap_aux,
                last_only=last_only,
            )

        phase = "prefill" if str(_mval(inputs, "phase") or _mval(inputs, INPUT_MODE) or "decode") == "prefill" else "decode"
        tok_np = None if _mval(inputs, INPUT_TOKEN_IDS) is None else np.asarray(inputs[INPUT_TOKEN_IDS], dtype=np.int32).reshape(-1)
        pos_np = np.asarray(inputs[INPUT_POSITIONS], dtype=np.int32).reshape(-1) if _mval(inputs, INPUT_POSITIONS) is not None else np.arange(len(tok_np), dtype=np.int32)
        h_in, has_mm, tm = _wire_to_f32(hidden_in if hidden_in is not None else _mval(inputs, "hidden_states")), False, _mval(inputs, "text_tokens_mask")
        mm_emb_np = mm_mask_np = None
        if (bool(self.stage.is_first_stage) if self.stage is not None else True) and _mval(inputs, "mm_features") is not None and tok_np is not None:
            mm_f, mm_l = mm.decode_mm_features(inputs)
            if mm_f:
                vocab_n = int(self._spmd_plan.embed.shape[0]) if (self._spmd_plan is not None and self._spmd_plan.embed is not None) else int(self.params.vocab_size)
                tok_np = mm.clamp_token_ids_for_embed(tok_np, tm, vocab_n)
                mm_emb_np, mm_mask_np = mm.scatter_mm_slices_np(mm_f, mm_l, (int(tok_np.shape[0]),), int(self.params.hidden_size), [(0, int(tok_np.shape[0]), (0,))])
                has_mm = True
        is_l = bool(self.stage.is_last_stage) if self.stage is not None else True
        cap_aux = bool(_mval(inputs, "capture_aux_hidden") or self._aux_capture_layer_ids)
        up_aux = _wire_to_f32(_mval(inputs, "aux_hidden_states"))
        last_only = bool(phase == "prefill" and (_mval(inputs, INPUT_LAST_TOKEN_ONLY) or _mval(inputs, "return_last_token_only") or _mval(inputs, "last_only")) and is_l and (not cap_aux) and (up_aux is None))
        return Dsv41ParsedStep(
            phase=phase,
            toks=tok_np,
            pos=pos_np,
            h_in=h_in,
            c_in=_wire_to_f32(_mval(inputs, "stage_carry")),
            up_aux=up_aux,
            bt=None if _mval(inputs, INPUT_BLOCK_TABLES) is None else np.asarray(inputs[INPUT_BLOCK_TABLES], dtype=np.int32),
            slots=None if _mval(inputs, "slot_indices") is None else np.asarray(inputs["slot_indices"], dtype=np.int32).reshape(-1),
            cu_q=inputs[INPUT_CU_SEQLENS] if _mval(inputs, INPUT_CU_SEQLENS) is not None else _mval(inputs, "cu_q"),
            seq_lens=(None if _mval(inputs, INPUT_SEQ_LENS) is None else [int(x) for x in inputs[INPUT_SEQ_LENS]]),
            q_lens=(None if _mval(inputs, INPUT_Q_LENS) is None else [int(x) for x in inputs[INPUT_Q_LENS]]),
            has_mm=has_mm,
            mm_embeds=mm_emb_np,
            mm_mask=mm_mask_np,
            img_mask=None if tm is None else (np.asarray(tm, dtype=np.int32).reshape(-1) == 0),
            cap_aux=cap_aux,
            last_only=last_only,
        )

    def _plan_prefill_packs(self, p: Dsv41ParsedStep, s_max: int, q_chunk: int) -> List[Dsv41PackedPrefillSlice]:
        import numpy as np

        n_tok_tot = int(p.pos.shape[0])
        cu = [int(x) for x in p.cu_q] if p.cu_q is not None else [0, n_tok_tot]
        n_seq = max(1, len(cu) - 1)
        q_lens = [int(p.q_lens[i]) for i in range(n_seq)] if p.q_lens is not None else [cu[i + 1] - cu[i] for i in range(n_seq)]
        seq_lens = [int(p.seq_lens[i]) for i in range(n_seq)] if p.seq_lens is not None else [int(p.pos[cu[i]]) if (cu[i] < cu[i + 1] and cu[i] < n_tok_tot) else 0 for i in range(n_seq)]
        slots_all = [int(p.slots[i]) for i in range(n_seq)] if (p.slots is not None and len(p.slots) >= n_seq) else list(range(n_seq))
        bt_all = None if p.bt is None else (p.bt[None, :] if p.bt.ndim == 1 else p.bt)
        segs: List[Tuple[int, int, int, int, bool]] = []
        for i in range(n_seq):
            lo, hi = cu[i], cu[i + 1]
            ql = max(0, hi - lo)
            if ql == 0:
                continue
            if ql <= q_chunk:
                segs.append((i, lo, hi, seq_lens[i], True))
            else:
                for off in range(0, ql, q_chunk):
                    c_lo, c_hi = lo + off, min(hi, lo + off + q_chunk)
                    segs.append((i, c_lo, c_hi, seq_lens[i] + off, c_hi == hi))
        if not segs:
            return [Dsv41PackedPrefillSlice(p.toks, p.pos, p.h_in, p.c_in, p.mm_embeds, p.mm_mask, p.img_mask, bt_all, slots_all[:1], [0, n_tok_tot], seq_lens[:1], (0,), n_tok_tot)]
        packs: List[List[Tuple[int, int, int, int, bool]]] = []
        cur: List[Tuple[int, int, int, int, bool]] = []
        cur_toks = 0
        cur_seqs: set[int] = set()
        for seg in segs:
            si, c_lo, c_hi, _, _ = seg
            w = c_hi - c_lo
            if cur and (len(cur) >= s_max or cur_toks + w > q_chunk or si in cur_seqs):
                packs.append(cur)
                cur, cur_toks, cur_seqs = [], 0, set()
            cur.append(seg)
            cur_toks += w
            cur_seqs.add(si)
        if cur:
            packs.append(cur)

        def _take_toks(arr: Any, pk: List[Tuple[int, int, int, int, bool]]) -> Any:
            if arr is None:
                return None
            if len(pk) == 1 and pk[0][1] == 0 and pk[0][2] == n_tok_tot:
                return arr
            parts = [arr[lo:hi] for _, lo, hi, _, _ in pk]
            return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)

        out: List[Dsv41PackedPrefillSlice] = []
        for pk in packs:
            cu_pk = [0]
            for _, lo, hi, _, _ in pk:
                cu_pk.append(cu_pk[-1] + (hi - lo))
            s_idx = [s for s, _, _, _, _ in pk]
            bt_pk = None if bt_all is None else np.stack([bt_all[min(s, bt_all.shape[0] - 1)] for s in s_idx], axis=0)
            out.append(Dsv41PackedPrefillSlice(
                toks=_take_toks(p.toks, pk),
                pos=_take_toks(p.pos, pk),
                h_in=_take_toks(p.h_in, pk),
                c_in=_take_toks(p.c_in, pk),
                mm_embeds=_take_toks(p.mm_embeds, pk),
                mm_mask=_take_toks(p.mm_mask, pk),
                img_mask=_take_toks(p.img_mask, pk),
                bt=bt_pk,
                slots=[slots_all[s] for s in s_idx],
                cu_q=cu_pk,
                seq_lens=[prv for _, _, _, prv, _ in pk],
                keep_seq_indices=tuple(idx for idx, (_, _, _, _, is_fin) in enumerate(pk) if is_fin),
                n_tok=cu_pk[-1],
            ))
        return out

    def _pack_wire(self, res: Dsv41StepOutput, up_aux: Optional[Any], inputs: Mapping[str, Any], *, already_last_sliced: bool = False) -> Dict[str, Any]:
        import numpy as np

        h_np = np.asarray(res.hidden, dtype=np.float32)
        if (not already_last_sliced) and (self.stage is None or self.stage.is_last_stage) and res.aux_hidden is None and up_aux is None and (li := bm.last_token_indices(inputs, int(h_np.shape[0]))):
            h_np = h_np[li]
        out: Dict[str, Any] = {"hidden_states": bfw.encode_bf16_wire(h_np)}
        if res.stage_carry is not None:
            out["stage_carry"] = bfw.encode_bf16_wire(res.stage_carry)
        loc_aux = res.aux_hidden
        aux = np.concatenate([up_aux, loc_aux], axis=-1) if (up_aux is not None and loc_aux is not None) else (loc_aux if loc_aux is not None else up_aux)
        return attach_aux_hidden_states(out, bfw.encode_bf16_wire(aux)) if aux is not None else out

    def _update_future_tokens(self, inputs: Mapping[str, Any], slots: Optional[Any], n_tok: int, hidden_dev: Any = None, packed_idx: Any = None) -> None:
        if self.token_substitutor is None or not self.token_substitutor.enabled:
            return
        dec_mesh = self._spmd_plan.decode_mesh
        if self._decode_rep_sharding is None or self._decode_rep_mesh is not dec_mesh:
            self._decode_rep_mesh = dec_mesh
            self._decode_rep_sharding = sp.make_sharding(dec_mesh, ())
        sh = self._decode_rep_sharding
        if hidden_dev is not None and packed_idx is not None:
            import numpy as np
            jax = sbind.require_worker_jax()[0]
            h_rep = sp.put_to_target(jax, hidden_dev, sh) if pdw.arr_sharding(hidden_dev) != sh else hidden_dev
            ix_rep = jax.device_put(np.asarray(packed_idx, dtype=np.int32), sh)
            hidden_dev = self._layer_exec.run_stage(("future_unperm", int(h_rep.shape[0]), int(ix_rep.shape[0]), str(h_rep.dtype)), lambda: (lambda a, ix: a[ix]), (h_rep, ix_rep), out_shardings=sh) if self._layer_exec is not None else h_rep[ix_rep]
        lm_head = self._spmd_plan.lm_head if (hidden_dev is not None and self.stage.is_last_stage) else None
        inp = inputs if slots is None else {**inputs, "slot_indices": slots}
        self.update_future_map_greedy(hidden_dev, lm_head, inp, n_tok, sharding_or_device=sh, align_hidden=False)

    def _run_backend(self, inputs: Mapping[str, Any], *, hidden_in: Any = None, return_device: bool = False, prefill_chunk: Optional[int] = None) -> Union[Dict[str, Any], Tuple[Any, Any]]:
        self._ensure_ready()
        p = self._parse_step(inputs, hidden_in=hidden_in)
        is_f, is_l = (bool(self.stage.is_first_stage), bool(self.stage.is_last_stage)) if self.stage is not None else (True, True)
        fmap = self.ensure_stage_future_map() if (self.token_substitutor is not None and self.token_substitutor.enabled and is_f and p.phase == "decode" and not p.has_mm) else None
        caps = (self._aux_capture_layer_ids or ()) if p.cap_aux else ()

        def _exec(**kw: Any) -> Any:
            if self._tp20_rt is not None:
                return self._tp20_rt.run(capture_aux=p.cap_aux, **kw)
            b_kw: Dict[str, Any] = {}
            if self._direct_contract is not None and self._direct_decode_buckets is not None:
                b_kw = {
                    "bucket_size": pick_step_bucket_size(
                        kw["phase"], kw["positions"], kw["slot_indices"] if "slot_indices" in kw else None,
                        self._spmd_plan.mode_cfg, self._direct_contract, self._direct_decode_buckets,
                        block_tables=kw["block_tables"] if "block_tables" in kw else None,
                        seq_lens=kw["seq_lens"] if "seq_lens" in kw else None,
                        pools=self._spmd_plan.spmd_pools,
                    ),
                    "s_max": self._direct_contract.s_max,
                    "p_max": self._direct_contract.p_max,
                    "strict_bucket": True,
                }
            return run_spmd_stage_step(self._spmd_plan, params=self.params, is_first_stage=is_f, is_last_stage=is_l, capture_layer_ids=caps, jit_cache=self._direct_jit_cache, **b_kw, **kw)

        if p.phase == "prefill":
            s_max = int(self._tp20_rt.contract.s_max) if self._tp20_rt is not None else (int(self._spmd_plan.prefill_s_max) if self._spmd_plan is not None else DEFAULT_PREFILL_S_MAX)
            q_chunk_cfg = int(self._tp20_rt.contract.q_chunk) if self._tp20_rt is not None else (max(self._spmd_plan.prefill_q_buckets) if (self._spmd_plan is not None and self._spmd_plan.prefill_q_buckets) else DEFAULT_PREFILL_Q_CHUNK)
            chk_gate = ep_moe.resolve_chunk_gate(_mval(self.config, "prefill_chunk"), _mval(inputs, "prefill_chunk"), what="prefill_chunk") if prefill_chunk is None else int(prefill_chunk)
            eff_chunk = min(q_chunk_cfg, int(chk_gate)) if chk_gate is not None else q_chunk_cfg
            packs = self._plan_prefill_packs(p, s_max, eff_chunk)
            if len(packs) == 1:
                pk = packs[0]
                res = _exec(
                    phase="prefill", token_ids=pk.toks, hidden_in=pk.h_in, stage_carry=pk.c_in, positions=pk.pos,
                    block_tables=pk.bt, slot_indices=pk.slots, has_mm_embeds=p.has_mm, mm_embeds=pk.mm_embeds,
                    mm_mask=pk.mm_mask, image_mask=pk.img_mask, cu_q=pk.cu_q, seq_lens=pk.seq_lens,
                    last_only=p.last_only, return_device=return_device,
                )
                if return_device:
                    assert type(res) is Dsv41DeviceStepResult
                    return res, p.up_aux
                assert type(res) is Dsv41StepOutput
                return self._pack_wire(res, p.up_aux, inputs, already_last_sliced=p.last_only)
            if return_device:
                dev_res_list: List[Dsv41DeviceStepResult] = []
                keeps: List[Tuple[int, ...]] = []
                for pk in packs:
                    r_d = _exec(
                        phase="prefill", token_ids=pk.toks, hidden_in=pk.h_in, stage_carry=pk.c_in, positions=pk.pos,
                        block_tables=pk.bt, slot_indices=pk.slots, has_mm_embeds=p.has_mm, mm_embeds=pk.mm_embeds,
                        mm_mask=pk.mm_mask, image_mask=pk.img_mask, cu_q=pk.cu_q, seq_lens=pk.seq_lens,
                        last_only=p.last_only, return_device=True,
                    )
                    assert type(r_d) is Dsv41DeviceStepResult
                    dev_res_list.append(r_d)
                    keeps.append(pk.keep_seq_indices)
                return (dev_res_list, keeps, p.last_only), p.up_aux
            import numpy as np

            hs, cs, ax = [], [], []
            for pk in packs:
                r_h = _exec(
                    phase="prefill", token_ids=pk.toks, hidden_in=pk.h_in, stage_carry=pk.c_in, positions=pk.pos,
                    block_tables=pk.bt, slot_indices=pk.slots, has_mm_embeds=p.has_mm, mm_embeds=pk.mm_embeds,
                    mm_mask=pk.mm_mask, image_mask=pk.img_mask, cu_q=pk.cu_q, seq_lens=pk.seq_lens,
                    last_only=p.last_only, return_device=False,
                )
                assert type(r_h) is Dsv41StepOutput
                if p.last_only:
                    if pk.keep_seq_indices:
                        hs.append(r_h.hidden[list(pk.keep_seq_indices)])
                else:
                    hs.append(r_h.hidden)
                if r_h.stage_carry is not None:
                    cs.append(r_h.stage_carry)
                if r_h.aux_hidden is not None:
                    ax.append(r_h.aux_hidden)
            agg = Dsv41StepOutput(
                hidden=np.concatenate(hs, axis=0) if len(hs) > 1 else hs[0],
                stage_carry=(np.concatenate(cs, axis=0) if len(cs) > 1 else cs[0]) if cs else None,
                aux_hidden=(np.concatenate(ax, axis=0) if len(ax) > 1 else ax[0]) if ax else None,
            )
            return self._pack_wire(agg, p.up_aux, inputs, already_last_sliced=p.last_only)

        res = _exec(phase=p.phase, token_ids=p.toks, hidden_in=p.h_in, stage_carry=p.c_in, positions=p.pos, block_tables=p.bt, slot_indices=p.slots, seq_lens=p.seq_lens, has_mm_embeds=p.has_mm, mm_embeds=p.mm_embeds, mm_mask=p.mm_mask, future_map=fmap, image_mask=p.img_mask, return_device=return_device)
        if return_device:
            assert type(res) is Dsv41DeviceStepResult
            self._update_future_tokens(inputs, p.slots, int(p.pos.size), res.hidden_dev, res.prep.packed_idx)
            return res, p.up_aux
        assert type(res) is Dsv41StepOutput
        self._update_future_tokens(inputs, p.slots, int(p.pos.size), None)
        return self._pack_wire(res, p.up_aux, inputs)

    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, achain.ForwardMeta]:
        if (phase := validate_dspark_phase(inputs)) is not None:
            if self._dspark_draft is None:
                raise achain.PreEnqueueError(f"dspark {phase} requires DSpARK draft pool")
            if phase == DSPARK_PHASE_COMMIT:
                raw_h = _mval(inputs, "seed_hiddens")
                if raw_h is None:
                    raise achain.PreEnqueueError("dspark commit requires seed_hiddens or seed_hiddens_handle")
                h_in = raw_h if type(raw_h).__module__.startswith(("jax", "jaxlib")) else _wire_to_f32(raw_h)
                out_dev = self._dspark_draft.commit_forward(inputs, h_in, return_device=True)
            else:
                out_dev = self._dspark_draft.propose_forward(inputs, return_device=True)
            rows, hid = int(out_dev.shape[0]), int(out_dev.shape[-1])
            return achain.JaxArrayFuture(out_dev), None, achain.make_forward_meta(rows, rows, hid, mode=str(_mval(inputs, INPUT_MODE) or "decode"))
        try:
            dev_res = self._run_backend(inputs, return_device=True)
        except achain.PreEnqueueError:
            raise
        except (ValueError, KeyError, TypeError, WorkerRequestError) as exc:
            raise achain.PreEnqueueError(str(exc)) from exc
        assert type(dev_res) is tuple
        res, up_aux = dev_res
        is_l = bool(self.stage.is_last_stage) if self.stage is not None else True
        hid_dim = int(self.params.hidden_size) if is_l else int(self.params.hc_mult) * int(self.params.hidden_size)
        mode_s = str(_mval(inputs, "phase") or _mval(inputs, INPUT_MODE) or "decode")
        if type(res) is tuple:
            res_list, keeps, last_only = res
            has_aux = any(r.aux_dev is not None for r in res_list)
            futs = [_Dsv41StageFuture(r.hidden_dev, r.aux_dev, r.carry_dev, r.prep, upstream_aux=up_aux, is_last_stage=is_l, has_aux=has_aux) for r in res_list]
            tot_out = sum(len(k) for k in keeps) if last_only else sum(int(r.prep.n_tok) for r in res_list)
            tot_pad = max(tot_out, max(int(r.prep.t_pad) for r in res_list))
            return _Dsv41MultiStageFuture(futs, keeps, last_only=last_only, is_last_stage=is_l, upstream_aux=up_aux), None, achain.make_forward_meta(tot_out, tot_pad, hid_dim, mode=mode_s)
        prep = res.prep
        has_aux = res.aux_dev is not None
        out_rows = int(prep.n_seq) if (prep.last_only and not has_aux) else int(prep.n_tok)
        b_rows = max(out_rows, int(prep.t_pad))
        return _Dsv41StageFuture(res.hidden_dev, res.aux_dev, res.carry_dev, prep, upstream_aux=up_aux, is_last_stage=is_l, has_aux=has_aux), None, achain.make_forward_meta(out_rows, b_rows, hid_dim, mode=mode_s)

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if (phase := validate_dspark_phase(inputs)) is not None:
            return forward_dspark_payload(self._dspark_draft, inputs, phase=phase)
        if self.async_enabled:
            return super().forward(inputs)
        chunk = ep_moe.resolve_chunk_gate(_mval(self.config, "prefill_chunk"), _mval(inputs, "prefill_chunk"), what="prefill_chunk")
        out = self._run_backend(inputs, prefill_chunk=chunk)
        assert type(out) is dict
        return out

    def forward_stage(self, hidden_or_inputs: Any, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if inputs is None and type(hidden_or_inputs) is not dict:
            raise TypeError("Dsv41Runner.forward_stage requires inputs dict")
        out = self._run_backend(dict(hidden_or_inputs), hidden_in=_mval(hidden_or_inputs, "hidden_states")) if inputs is None else self._run_backend(inputs, hidden_in=hidden_or_inputs)
        assert type(out) is dict
        return out


def runner_factory(config: Dict[str, Any]) -> Dsv41Runner:
    return Dsv41Runner(config)
