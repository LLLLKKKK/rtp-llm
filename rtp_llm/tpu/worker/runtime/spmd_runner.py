# -*- coding: utf-8 -*-
"""Reusable SPMD TPU runner base, step executor, shared BF16 SPMD KV pool, and linear/opaque wire helpers."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY, INPUT_BLOCK_TABLES, INPUT_CU_SEQLENS, INPUT_FIXED_STEP_HEADER, INPUT_IS_TARGET_VERIFY,
    INPUT_MODE, INPUT_POSITIONS, INPUT_Q_LENS, INPUT_SEQ_LENS, MODE_DECODE, MODE_PREFILL, MTP_INPUT_REQUEST_SLOTS,
)
from rtp_llm.tpu.worker.core.fixed_block_table import next_pow2_bucket

from . import aot_compile, batch_meta, compile_cache, pd_wire, spmd_mesh
from .runner_base import TpuModelRunnerBase, require_worker_jax, resolve_runner_input_ids

__all__ = [
    "SpmdPlanSpec", "SpmdStepExecutor", "TpuSpmdRunner",
    "prewarm_sampling_and_future_map", "resolve_future_map_buckets", "resolve_spmd_plan", "update_future_map_greedy",
]

_DEF_PREFILL_BUCKETS = (64, 128, 256, 512, 1024, 2048)
_DEF_DECODE_BUCKETS = (1, 2, 4, 8, 16, 32)
_PAD_1D_JIT_CACHE: Dict[Any, Any] = {}
_PAD_2D_JIT_CACHE: Dict[Any, Any] = {}
_BCAST_ROWS_JIT_CACHE: Dict[Any, Any] = {}
_SINGLE_DEV_SHARDING_CACHE: Dict[Tuple[int, int], Tuple[Any, Any]] = {}


@dataclass(frozen=True)
class SpmdPlanSpec:
    mode: spmd_mesh.ParallelModeConfig
    layer_range: Optional[Tuple[int, int]]
    is_first_stage: bool
    is_last_stage: bool
    prefill_token_buckets: Tuple[int, ...]
    decode_buckets: Tuple[int, ...]
    cp_attn_mode: str = "ring"
    enable_cuda_graph: bool = True
    uses_spmd_unified: bool = True

    def stage_devices(self, devices: Optional[Sequence[Any]] = None) -> List[Any]:
        devs = list(devices) if devices is not None else list(require_worker_jax("spmd_runner", "stage_devices").devices())
        sl = spmd_mesh.slice_stage_devices(devs, pp_size=self.mode.pp_size, pp_rank=self.mode.pp_rank)
        n = max(1, self.mode.stage_devices_count)
        return sl[:n] if len(sl) >= n else sl

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            **self.mode.summary(),
            "uses_spmd_unified": self.uses_spmd_unified,
            "is_first_stage": self.is_first_stage,
            "is_last_stage": self.is_last_stage,
            "cp_attn_mode": self.cp_attn_mode,
            "enable_cuda_graph": self.enable_cuda_graph,
            "prefill_token_buckets": list(self.prefill_token_buckets),
            "decode_buckets": list(self.decode_buckets),
        }
        if self.layer_range is not None:
            return {**out, "layer_range": [int(self.layer_range[0]), int(self.layer_range[1])]}
        return out


def resolve_spmd_plan(
    cfg_map: Optional[Mapping[str, Any]], *, is_moe: bool = True, supports_pp: bool = True, num_layers: int = 0,
    visible_devices: Optional[int] = None, default_prefill_buckets: Tuple[int, ...] = _DEF_PREFILL_BUCKETS,
    default_decode_buckets: Tuple[int, ...] = _DEF_DECODE_BUCKETS, require_cp_eq_dp: bool = False,
) -> SpmdPlanSpec:
    cfg = dict(cfg_map or {})
    mode = spmd_mesh.resolve_parallel_mode(cfg, is_moe=is_moe, supports_pp=supports_pp, visible_devices=visible_devices)
    if (require_cp_eq_dp and mode.kv_layout == spmd_mesh.KV_LAYOUT_PAGE_SHARDED
            and mode.uses_cp and mode.uses_dp and mode.prefill_cp_size != mode.decode_dp_size):
        raise spmd_mesh.ParallelConfigError(
            f"page_sharded requires cp==dp (cp={mode.prefill_cp_size}, dp={mode.decode_dp_size})"
        )
    raw_lr = cfg["layer_range"] if "layer_range" in cfg else None
    lr: Optional[Tuple[int, int]] = None
    if raw_lr is not None:
        if (
            len(raw_lr) != 2
            or int(raw_lr[0]) < 0
            or int(raw_lr[1]) < int(raw_lr[0])
            or (num_layers > 0 and int(raw_lr[1]) > int(num_layers))
        ):
            raise ValueError(f"Invalid layer_range={raw_lr!r} for num_layers={num_layers}")
        lr = (int(raw_lr[0]), int(raw_lr[1]))
    elif mode.pp_size > 1 and num_layers > 0:
        per = max(1, int(num_layers) // mode.pp_size)
        end = int(num_layers) if mode.pp_rank == mode.pp_size - 1 else min(int(num_layers), (mode.pp_rank + 1) * per)
        lr = (mode.pp_rank * per, end)
    pb = batch_meta.positive_buckets(
        cfg["prefill_token_buckets"] if "prefill_token_buckets" in cfg else None, "prefill_token_buckets"
    ) or tuple(default_prefill_buckets)
    max_bs = max(
        int((cfg["max_generate_batch_size"] if "max_generate_batch_size" in cfg else 0) or 0),
        int((cfg["concurrency_limit"] if "concurrency_limit" in cfg else 0) or 0),
    )
    if "decode_buckets" in cfg and cfg["decode_buckets"]:
        db = batch_meta.positive_buckets(cfg["decode_buckets"], "decode_buckets")
        if max_bs > 0 and max(db) < max_bs:
            raise ValueError(f"decode_buckets max={max(db)} < batch limit {max_bs}")
    else:
        dp_extra = {16, 32, 64} if mode.decode_dp_size > 1 else set()
        bs_extra = ({1 << k for k in range(max_bs.bit_length())} | {max_bs}) if max_bs > 0 else set()
        db = tuple(sorted(set(default_decode_buckets) | dp_extra | bs_extra))
    cp_attn = str((cfg["cp_attn_mode"] if "cp_attn_mode" in cfg else None) or "ring").strip().lower()
    if cp_attn not in ("ring", "allgather"):
        raise ValueError(f"cp_attn_mode must be 'ring' or 'allgather', got {cp_attn!r}")
    dg = cfg["decode_jit"] if "decode_jit" in cfg else True
    return SpmdPlanSpec(
        mode,
        lr,
        bool(cfg["is_first_stage"] if "is_first_stage" in cfg else (mode.pp_rank == 0)),
        bool(cfg["is_last_stage"] if "is_last_stage" in cfg else (mode.pp_rank == max(0, mode.pp_size - 1))),
        pb,
        db,
        cp_attn,
        bool(cfg["enable_cuda_graph"] if "enable_cuda_graph" in cfg else dg),
    )


class SpmdStepExecutor:
    """Shared SPMD mesh, bucket selection, compiled-step cache, and AOT dispatch helper."""

    def __init__(
        self, plan: SpmdPlanSpec, cfg_map: Optional[Mapping[str, Any]] = None, *, devices: Optional[Sequence[Any]] = None,
        compile_cache_mgr: Optional[compile_cache.CompileCacheManager] = None,
        aot_dispatcher: Optional[aot_compile.AotDispatcher] = None,
    ) -> None:
        self.plan, self.cfg_map, self.compile_cache = plan, dict(cfg_map or {}), compile_cache_mgr
        self.aot = (
            aot_dispatcher
            if aot_dispatcher is not None
            else (aot_compile.AotDispatcher() if aot_compile.aot_dispatch_enabled(self.cfg_map).value else None)
        )
        self.prefill_mesh = spmd_mesh.build_prefill_mesh(plan.mode, devices)
        self.decode_mesh = spmd_mesh.build_decode_mesh(plan.mode, devices)
        self._step_fns: Dict[Any, Any] = {}

    def pick_prefill_bucket(self, total_tokens: int, *, align: int = 1) -> int:
        return batch_meta.pick_bucket(total_tokens, self.plan.prefill_token_buckets, align=align, label="prefill_tokens")

    def precompile(
        self, entries: List[Tuple[Any, Any, Tuple[Any, ...]]], *, label: str, workers: Optional[int] = None
    ) -> Any:
        n_workers = aot_compile.precompile_workers_from(self.cfg_map) if workers is None else int(workers)
        return aot_compile.precompile_bucket_ladder(entries, workers=n_workers, label=label)

    def state_panel(self) -> Dict[str, Any]:
        m = self.plan.mode
        out = {
            "parallel": self.plan.summary(),
            "tp_size": m.decode_tp_size if m.decode_tp_size > 1 else m.prefill_tp_size,
            "cp_size": m.prefill_cp_size,
            "dp_size": m.decode_dp_size,
            "ep_size": max(m.prefill_ep_size, m.decode_ep_size),
            "enable_cuda_graph": self.plan.enable_cuda_graph,
        }
        return {**out, "aot_dispatch": self.aot.stats()} if self.aot is not None else out


class _FrontScratch:
    """Pre-allocated host staging buffers for ``parse_forward_front`` & ``update_future_map_greedy``."""

    __slots__ = (
        "s_cap", "t_cap", "cu_orig", "cu_eff", "seq_lens", "q_lens",
        "tok_ids", "tok_out", "pos", "pos_out", "r_idx", "fut_slots", "fut_toks",
    )

    def __init__(self, s_init: int = 64, t_init: int = 4096) -> None:
        import numpy as np

        self.s_cap = self.t_cap = 0
        self.cu_orig = self.cu_eff = self.seq_lens = self.q_lens = self.fut_slots = self.fut_toks = np.empty((0,), np.int32)
        self.tok_ids = self.tok_out = self.pos = self.pos_out = self.r_idx = np.empty((0,), np.int32)
        self.ensure_seq(s_init)
        self.ensure_tok(t_init)

    def ensure_seq(self, need: int) -> None:
        if need <= self.s_cap:
            return
        import numpy as np

        sc = self.s_cap = next_pow2_bucket(max(64, int(need)))
        self.cu_orig, self.cu_eff = np.zeros((sc + 1,), np.int32), np.zeros((sc + 1,), np.int32)
        self.seq_lens, self.q_lens, self.fut_slots, self.fut_toks = (np.zeros((sc,), np.int32) for _ in range(4))

    def ensure_tok(self, need: int) -> None:
        if need <= self.t_cap:
            return
        import numpy as np

        tc = self.t_cap = next_pow2_bucket(max(256, int(need)))
        self.tok_ids, self.tok_out, self.pos, self.pos_out, self.r_idx = (np.zeros((tc,), np.int32) for _ in range(5))


_FUTURE_SCRATCH_BY_TID: Dict[int, _FrontScratch] = {}


def _single_device_sharding(jax: Any, dev: Any) -> Any:
    key = (id(jax), id(dev))
    if key in _SINGLE_DEV_SHARDING_CACHE:
        hit = _SINGLE_DEV_SHARDING_CACHE[key]
        if hit[0] is dev:
            return hit[1]
    sh = jax.sharding.SingleDeviceSharding(dev)
    if len(_SINGLE_DEV_SHARDING_CACHE) >= 256:
        _SINGLE_DEV_SHARDING_CACHE.clear()
    _SINGLE_DEV_SHARDING_CACHE[key] = (dev, sh)
    return sh


def _future_scratch() -> _FrontScratch:
    tid = threading.get_ident()
    if tid in _FUTURE_SCRATCH_BY_TID:
        return _FUTURE_SCRATCH_BY_TID[tid]
    if len(_FUTURE_SCRATCH_BY_TID) >= 64:
        _FUTURE_SCRATCH_BY_TID.clear()
    sc = _FrontScratch()
    _FUTURE_SCRATCH_BY_TID[tid] = sc
    return sc


def _fill_i32_seq(dst: Any, src: Sequence[Any], n: int) -> None:
    import numpy as np

    if type(src) is np.ndarray:
        np.copyto(dst[:n], src[:n], casting="unsafe")
    else:
        for i in range(n):
            dst[i] = int(src[i])


class TpuSpmdRunner(pd_wire.GenericPdKvWireMixin, TpuModelRunnerBase):
    """Canonical reusable SPMD TPU runner base combining mesh, buckets, AOT, async, and multi-tag KV/state wire."""

    name: str = "tpu_spmd_runner"
    decode_buckets: Tuple[int, ...] = ()
    _front_scratch: Optional[_FrontScratch] = None
    _kv_transport: Any = None

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.spmd_plan: Optional[SpmdPlanSpec] = None
        self.spmd_exec: Optional[SpmdStepExecutor] = None
        self._pd_adapter: Optional[pd_wire.PdKvWireAdapter] = None
        self._kv_transport: Any = None
        self.layers: Tuple[int, ...] = ()
        self.decode_buckets = ()
        self.is_first_stage: bool = True
        self.is_last_stage: bool = True
        self._weights_ready: bool = False
        self._front_scratch = _FrontScratch()

    def load_weight_meta(self, names_and_shapes: List[Any]) -> None:
        del names_and_shapes

    def load_weight_chunk(self, name: str, tensor_bytes: bytes, dtype: str, shape: List[int]) -> None:
        del name, tensor_bytes, dtype, shape

    def load_weight_finish(self) -> None:
        return None

    def release_request(self, request_id: int) -> bool:
        del request_id
        return False

    def init_spmd_runtime(
        self, cfg_map: Optional[Mapping[str, Any]] = None, *, is_moe: bool = True, supports_pp: bool = True,
        num_layers: int = 0, model_dir: str = "", chain_name: str = "spmd_async_chain", pages_per_seq: int = 1,
        num_pages: Optional[int] = None, page_size: Optional[int] = None, capacity: int = 64, row_width: int = 1,
        devices: Optional[Sequence[Any]] = None, require_cp_eq_dp: bool = False,
        reset_fn: Optional[Callable[[List[int]], None]] = None,
    ) -> SpmdStepExecutor:
        cfg = self.config if cfg_map is None else cfg_map
        if devices is not None:
            devs: Optional[List[Any]] = list(devices)
        elif "device_indices" in cfg and cfg["device_indices"] is not None:
            devs = spmd_mesh.select_worker_devices(require_worker_jax(self.name, "init_spmd_runtime").devices(), cfg)
        else:
            devs = None
        plan = resolve_spmd_plan(
            cfg, is_moe=is_moe, supports_pp=supports_pp, num_layers=num_layers,
            visible_devices=(len(devs) if devs else None), require_cp_eq_dp=require_cp_eq_dp,
        )
        self.spmd_plan, self.decode_buckets = plan, plan.decode_buckets
        self.is_first_stage, self.is_last_stage = plan.is_first_stage, plan.is_last_stage
        cc = (
            self._arm_compile_cache(
                model_dir=model_dir or str((cfg["model_path"] if "model_path" in cfg else "") or ""),
                buckets=plan.decode_buckets, pages_per_seq=pages_per_seq, num_layers=num_layers,
                page_size=page_size, num_pages=num_pages, cfg_map=cfg,
            )
            if (model_dir or ("jit_cache_dir" in cfg and cfg["jit_cache_dir"])) else None
        )
        self.spmd_exec = SpmdStepExecutor(plan, cfg, devices=devs, compile_cache_mgr=cc)
        self._init_async_runner(cfg, chain_name=chain_name, capacity=capacity, row_width=row_width, reset_fn=reset_fn)
        return self.spmd_exec

    def register_kv_wire(
        self,
        descriptors: Sequence[pd_wire.TagWireDesc],
        *,
        aliases: Optional[Mapping[str, str]] = None,
        rejected_tags: Optional[Mapping[str, str]] = None,
        default_tag: Optional[str] = None,
        label: Optional[str] = None,
    ) -> pd_wire.PdKvWireAdapter:
        self._pd_adapter = pd_wire.PdKvWireAdapter(
            descriptors, aliases=aliases, rejected_tags=rejected_tags, default_tag=default_tag, label=label or self.name
        )
        return self._pd_adapter

    def _pd_kv_wire_adapter(self) -> pd_wire.PdKvWireAdapter:
        if self._pd_adapter is None:
            raise RuntimeError(f"{self.name} KV wire adapter not initialized")
        return self._pd_adapter

    def get_dma_pool_specs(self) -> Dict[str, Dict[int, Any]]:
        return {}

    def dma_tag_contracts(self) -> Dict[str, Any]:
        return {}

    def prepare_dma_import(self, tag: str, blocks: Sequence[int], layers: Optional[Sequence[int]] = None) -> None:
        del tag, blocks, layers

    def apply_dma_imported_blocks(
        self, tag: str, blocks: Sequence[int], layers: Optional[Sequence[int]] = None, *, phys_map: Optional[Mapping[int, int]] = None
    ) -> None:
        del tag, blocks, layers, phys_map

    def close(self) -> None:
        if self._kv_transport is not None and "close" in dir(self._kv_transport):
            self._kv_transport.close()
        self._kv_transport = None
        super().close()

    def dma_endpoint(self) -> Dict[str, Any]:
        from . import jax_transfer_transport as jtt

        return jtt.runner_dma_endpoint(self)

    def dma_stage_pull(
        self, request_id: int, tag: str, blocks: Sequence[int], layers: Optional[Sequence[int]] = None, *, deadline_ms: int = 30000
    ) -> Any:
        from . import jax_transfer_transport as jtt

        return jtt.runner_dma_stage_pull(self, request_id, tag, blocks, layers, deadline_ms=deadline_ms)

    def dma_exec_pull(self, ticket: Any, dst_blocks: Sequence[int]) -> Any:
        from . import jax_transfer_transport as jtt

        return jtt.runner_dma_exec_pull(self, ticket, dst_blocks)

    def dma_cancel_pull(self, uuid: int) -> Dict[str, Any]:
        from . import jax_transfer_transport as jtt

        return jtt.runner_dma_cancel_pull(self, uuid)

    def parse_forward_front(
        self, inputs: Mapping[str, Any], *, reorder_decode_first: bool = False
    ) -> Tuple[batch_meta.ForwardFront, Optional[List[int]], Any]:
        import numpy as np

        sc = self._front_scratch if self._front_scratch is not None else _future_scratch()
        self._front_scratch = sc
        raw_cu = (
            inputs[INPUT_CU_SEQLENS]
            if (INPUT_CU_SEQLENS in inputs and inputs[INPUT_CU_SEQLENS] is not None)
            else inputs["cu_q_lens"]
        )
        raw_seq = (
            inputs[INPUT_SEQ_LENS]
            if (INPUT_SEQ_LENS in inputs and inputs[INPUT_SEQ_LENS] is not None)
            else (inputs["kv_lens"] if "kv_lens" in inputs else ())
        )
        n_seq = len(raw_seq)
        sc.ensure_seq(max(1, n_seq))
        cu_v = sc.cu_orig[: n_seq + 1]
        _fill_i32_seq(cu_v, raw_cu, n_seq + 1)
        seq_v = sc.seq_lens[:n_seq]
        _fill_i32_seq(seq_v, raw_seq, n_seq)
        q_v = sc.q_lens[:n_seq]
        if INPUT_Q_LENS in inputs and inputs[INPUT_Q_LENS] is not None:
            _fill_i32_seq(q_v, inputs[INPUT_Q_LENS], n_seq)
        elif n_seq > 0:
            np.subtract(cu_v[1:], cu_v[:-1], out=q_v)
        tot = int(cu_v[-1])
        sc.ensure_tok(max(1, tot))
        tok_v = sc.tok_ids[:tot]
        raw_ids = resolve_runner_input_ids(self, inputs)
        if raw_ids is not None:
            _fill_i32_seq(tok_v, raw_ids, tot)
        else:
            tok_v.fill(0)
        pos_v = sc.pos[:tot]
        if INPUT_POSITIONS in inputs and inputs[INPUT_POSITIONS] is not None:
            _fill_i32_seq(pos_v, inputs[INPUT_POSITIONS], tot)
        else:
            for i in range(n_seq):
                s0, ql = int(seq_v[i]), int(cu_v[i + 1] - cu_v[i])
                if ql > 0:
                    pos_v[int(cu_v[i]) : int(cu_v[i + 1])] = np.arange(s0, s0 + ql, dtype=np.int32)
        bt = inputs[INPUT_BLOCK_TABLES]
        order = batch_meta.decode_first_order(q_v) if reorder_decode_first else None
        if order is not None:
            r_v = sc.r_idx[:tot]
            off = 0
            cu_eff = sc.cu_eff[: n_seq + 1]
            cu_eff[0] = 0
            for idx_o, s in enumerate(order):
                c0, c1 = int(cu_v[s]), int(cu_v[s + 1])
                ql = c1 - c0
                if ql > 0:
                    r_v[off : off + ql] = np.arange(c0, c1, dtype=np.int32)
                    off += ql
                cu_eff[idx_o + 1] = off
            tok_out = sc.tok_out[:tot]
            pos_out = sc.pos_out[:tot]
            np.take(tok_v, r_v, out=tok_out)
            np.take(pos_v, r_v, out=pos_out)
            bt_eff: Any = [bt[s] for s in order]
            seq_eff: Any = [int(seq_v[s]) for s in order]
            q_eff: Any = [int(q_v[s]) for s in order]
            tok_ret, pos_ret, cu_ret = tok_out, pos_out, cu_eff
        else:
            bt_eff, seq_eff, q_eff, tok_ret, pos_ret, cu_ret = bt, seq_v, q_v, tok_v, pos_v, cu_v
        hdr = inputs[INPUT_FIXED_STEP_HEADER] if INPUT_FIXED_STEP_HEADER in inputs else None
        is_tv = (INPUT_IS_TARGET_VERIFY in inputs and bool(inputs[INPUT_IS_TARGET_VERIFY])) or (
            hdr is not None and bool(hdr.is_target_verify)
        )
        mode = str(
            MODE_DECODE
            if is_tv
            else (inputs[INPUT_MODE] if INPUT_MODE in inputs else None)
            or (MODE_DECODE if all(int(q) == 1 for q in q_eff) else MODE_PREFILL)
        ).lower()
        in_ref: Any = inputs if type(inputs) is dict else dict(inputs)
        return (
            batch_meta.ForwardFront(in_ref, mode, tok_ret, pos_ret, cu_ret, seq_eff, bt_eff, q_eff, n_seq, tot),
            order,
            cu_v,
        )

    def finish_forward_resp(
        self, resp: Dict[str, Any], order: Optional[Sequence[int]], orig_cu: Sequence[int], inputs: Mapping[str, Any]
    ) -> Dict[str, Any]:
        out = batch_meta.unpermute_wire_resp(resp, order, orig_cu) if order is not None else resp
        has_aux = AUX_HIDDEN_STATES_KEY in inputs and inputs[AUX_HIDDEN_STATES_KEY] is not None
        if has_aux and AUX_HIDDEN_STATES_KEY not in out:
            return {**out, AUX_HIDDEN_STATES_KEY: inputs[AUX_HIDDEN_STATES_KEY]}
        return out

    def ensure_stage_future_map(self) -> Any:
        sh = spmd_mesh.make_sharding(self.spmd_exec.decode_mesh, ()) if self.spmd_exec is not None else None
        return self.ensure_future_token_map(sh)

    def update_future_map_greedy(
        self, hidden_dev: Any, lm_head: Any, inputs: Mapping[str, Any], num_seqs: int, *,
        sharding_or_device: Any = None, next_token_ids: Any = None, chunk_rows: int = 4096,
        align_hidden: bool = True, update_fn: Optional[Callable[..., Any]] = None, buckets: Optional[Sequence[int]] = None,
    ) -> Any:
        """On-device compiled greedy argmax -> future-token map update with zero host syncs."""
        return update_future_map_greedy(
            self, hidden_dev, lm_head, inputs, num_seqs, sharding_or_device=sharding_or_device,
            next_token_ids=next_token_ids, chunk_rows=chunk_rows, align_hidden=align_hidden,
            update_fn=update_fn, buckets=buckets,
        )

    def prewarm_sampling_and_future_map(
        self, buckets: Optional[Sequence[int]] = None, *, lm_head: Any = None, hidden_size: Optional[int] = None,
        sharding_or_device: Any = None, hidden_sharding: Any = None, chunk_rows: int = 4096,
        resolve_buckets: Optional[Sequence[int]] = None, warm_rows: bool = False,
        hidden_dtypes: Optional[Sequence[Any]] = None, prewarm_pad_rows: bool = False,
        prewarm_logits: bool = False, gather_buckets: Optional[Sequence[int]] = None,
        slice_sources: Optional[Sequence[int]] = None, warm_alias: bool = True, warm_future_map: bool = True,
        future_map_buckets: Optional[Sequence[int]] = None, gather_max_rows: Optional[int] = None,
        gather_sharding: Optional[str] = None, greedy_buckets: Optional[Sequence[int]] = None,
    ) -> Tuple[int, ...]:
        """Pre-warm bucketed greedy sampling, future-token map updates, and input token resolution."""
        return prewarm_sampling_and_future_map(
            self, buckets, lm_head=lm_head, hidden_size=hidden_size, sharding_or_device=sharding_or_device,
            hidden_sharding=hidden_sharding, chunk_rows=chunk_rows, resolve_buckets=resolve_buckets,
            warm_rows=warm_rows, hidden_dtypes=hidden_dtypes, prewarm_pad_rows=prewarm_pad_rows,
            prewarm_logits=prewarm_logits, gather_buckets=gather_buckets, slice_sources=slice_sources,
            warm_alias=warm_alias, warm_future_map=warm_future_map, future_map_buckets=future_map_buckets,
            gather_max_rows=gather_max_rows, gather_sharding=gather_sharding, greedy_buckets=greedy_buckets,
        )

    def base_state_panel(self, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "runner": self.name,
            "model_path": (self.config["model_path"] if "model_path" in self.config else None),
            "page_size": self.page_size,
            "weights_ready": bool(self._weights_ready),
            "layers": list(self.layers),
            "stage_first": bool(self.is_first_stage),
            "stage_last": bool(self.is_last_stage),
            "pp_size": int((self.config["pp_size"] if "pp_size" in self.config else 1) or 1),
            "pp_rank": int((self.config["pp_rank"] if "pp_rank" in self.config else 0) or 0),
            **(self.spmd_exec.state_panel() if self.spmd_exec is not None else {}),
            **(dict(extra) if extra else {}),
        }
        self._compile_cache_state_panel(out)
        self._async_state_panel(out)
        return out


def resolve_future_map_buckets(runner: Any, buckets: Optional[Sequence[int]] = None) -> Tuple[int, ...]:
    if buckets is not None:
        vals = tuple(sorted({int(b) for b in buckets if int(b) > 0}))
        if vals:
            return vals
    runner_dir = dir(runner)
    if "spmd_plan" in runner_dir and runner.spmd_plan is not None and runner.spmd_plan.decode_buckets:
        return tuple(int(b) for b in runner.spmd_plan.decode_buckets)
    if "decode_buckets" in runner_dir and runner.decode_buckets:
        return tuple(int(b) for b in runner.decode_buckets)
    return _DEF_DECODE_BUCKETS


def _out_sharding_for(jax: Any, sharding_or_device: Any) -> Any:
    if sharding_or_device is None:
        return None
    if spmd_mesh.is_sharding_target(sharding_or_device):
        return sharding_or_device
    return _single_device_sharding(jax, sharding_or_device)


def _pad_device_array_to_bucket(jax: Any, arr: Any, bucket: int, *, fill_value: int = 0) -> Any:
    n_cur = int(arr.shape[0])
    if n_cur == bucket:
        return arr
    if n_cur > bucket:
        from rtp_llm.tpu.worker.modules.base import sampling

        return sampling._slice_rows(jax, arr, bucket)
    ck = ("pad_fmap", tuple(int(d) for d in arr.shape), arr.dtype, bucket, int(fill_value))
    if ck not in _PAD_1D_JIT_CACHE:
        import jax.numpy as jnp

        pad_spec = ((0, bucket - n_cur),) + tuple((0, 0) for _ in range(arr.ndim - 1))
        _PAD_1D_JIT_CACHE[ck] = jax.jit(lambda x, _ps=pad_spec, _fv=fill_value: jnp.pad(x, _ps, constant_values=_fv))
    return _PAD_1D_JIT_CACHE[ck](arr)


def _sharding_key(sh: Any) -> Any:
    if sh is None:
        return None
    try:
        hash(sh)
        return sh
    except TypeError:
        return id(sh)


def _pad_2d_to_bucket(jax: Any, arr: Any, bucket: int, *, out_sharding: Any = None) -> Any:
    n_cur = int(arr.shape[0])
    if arr.ndim == 2 and n_cur == bucket:
        return arr
    from rtp_llm.tpu.worker.modules.base import sampling

    if arr.ndim == 2 and n_cur > bucket:
        return sampling._slice_rows(jax, arr, bucket, out_sharding=out_sharding)
    out_sh = sampling.aligned_row_sharding(jax, _out_sharding_for(jax, out_sharding), bucket)
    sh_id = _sharding_key(out_sh)
    ck = ("pad_2d", tuple(int(d) for d in arr.shape), arr.dtype, int(bucket), sh_id)
    if ck not in _PAD_2D_JIT_CACHE:
        import jax.numpy as jnp

        pad_spec = ((0, int(bucket) - n_cur), (0, 0))
        j_fn = lambda x, _ps=pad_spec: jnp.pad(x, _ps)
        _PAD_2D_JIT_CACHE[ck] = jax.jit(j_fn, out_shardings=out_sh) if out_sh is not None else jax.jit(j_fn)
    return _PAD_2D_JIT_CACHE[ck](arr)


def _broadcast_rows_to_width(jax: Any, arr: Any, row_width: int, *, out_sharding: Any = None) -> Any:
    rw = max(1, int(row_width))
    if rw <= 1:
        return arr
    if not pd_wire.is_jax_array(arr):
        import numpy as np

        a_np = np.asarray(arr, dtype=np.int32).reshape(-1)
        return np.broadcast_to(a_np[:, None], (int(a_np.shape[0]), rw))
    out_sh = _out_sharding_for(jax, out_sharding)
    sh_id = _sharding_key(out_sh)
    ck = ("bcast_rows", tuple(int(d) for d in arr.shape), arr.dtype, rw, sh_id)
    if ck not in _BCAST_ROWS_JIT_CACHE:
        import jax.numpy as jnp

        j_fn = lambda x, _rw=rw: jnp.broadcast_to(x[:, None], (int(x.shape[0]), _rw))
        _BCAST_ROWS_JIT_CACHE[ck] = jax.jit(j_fn, out_shardings=out_sh) if out_sh is not None else jax.jit(j_fn)
    return _BCAST_ROWS_JIT_CACHE[ck](arr)


def _dev_fill_buf(jax: Any, jnp: Any, shape: Tuple[int, ...], dtype: Any, fill_val: int, sharding: Any) -> Any:
    if sharding is not None:
        return jax.jit(lambda _s=shape, _d=dtype, _v=fill_val: jnp.full(_s, _v, dtype=_d) if _v else jnp.zeros(_s, dtype=_d), out_shardings=sharding)()
    return jnp.full(shape, fill_val, dtype=dtype) if fill_val else jnp.zeros(shape, dtype=dtype)


def prewarm_sampling_and_future_map(
    runner: Any, buckets: Optional[Sequence[int]] = None, *, lm_head: Any = None, hidden_size: Optional[int] = None,
    sharding_or_device: Any = None, hidden_sharding: Any = None, chunk_rows: int = 4096,
    resolve_buckets: Optional[Sequence[int]] = None, warm_rows: bool = False, hidden_dtypes: Optional[Sequence[Any]] = None,
    prewarm_pad_rows: bool = False, prewarm_logits: bool = False, gather_buckets: Optional[Sequence[int]] = None,
    slice_sources: Optional[Sequence[int]] = None, warm_alias: bool = True, warm_future_map: bool = True,
    future_map_buckets: Optional[Sequence[int]] = None, gather_max_rows: Optional[int] = None,
    gather_sharding: Optional[str] = None, greedy_buckets: Optional[Sequence[int]] = None,
) -> Tuple[int, ...]:
    """Pre-warm ``compiled_greedy_sample_chunked`` and future-map helpers across active buckets."""
    from rtp_llm.tpu.worker.modules.base import sampling
    from . import runner_base

    jax = require_worker_jax("spmd_runner", "prewarm_sampling_and_future_map")
    import jax.numpy as jnp

    eff_buckets = resolve_future_map_buckets(runner, buckets)
    greedy_b = eff_buckets if greedy_buckets is None else tuple(sorted({int(b) for b in greedy_buckets if int(b) > 0}))
    out_sharding = _out_sharding_for(jax, sharding_or_device)
    tok_sh, tok_div, tok_ax = None, 1, None
    if spmd_mesh._is_named_sharding(out_sharding):
        for ax in ("cp", "dp"):
            if ax in out_sharding.mesh.axis_names and int(out_sharding.mesh.shape[ax]) > 1:
                tok_ax, tok_div = ax, int(out_sharding.mesh.shape[ax])
                tok_sh = jax.sharding.NamedSharding(out_sharding.mesh, jax.sharding.PartitionSpec(ax, None))
                break
    ready_vals: List[Any] = []

    def _push(val: Any) -> None:
        ready_vals.append(val)
        if len(ready_vals) >= 8:
            jax.block_until_ready(ready_vals)
            ready_vals.clear()

    b_set = set(eff_buckets)
    src_set = sorted({int(s) for s in (slice_sources or ()) if int(s) > 0} | (b_set if prewarm_logits else set()))
    if lm_head is not None:
        lm_arr = jnp.asarray(lm_head)
        h_dim = int(lm_arr.shape[1]) if hidden_size is None else int(hidden_size)
        h_dts = tuple(hidden_dtypes) if hidden_dtypes is not None else ((jnp.float32, jnp.bfloat16) if lm_arr.dtype in (jnp.bfloat16, jnp.uint16) else (jnp.float32,))
        h_target = hidden_sharding if hidden_sharding is not None else out_sharding
        put_target = h_target if h_target is not None else (lm_arr.sharding if lm_arr.committed else None)
        max_pad_b = min(max(eff_buckets), 32) if (prewarm_pad_rows and eff_buckets) else 0
        dec_gather = {b for b in eff_buckets if b >= tok_div and b % tok_div == 0} if tok_ax == "dp" else set()
        g_set = sorted({int(g) for g in (gather_buckets or ()) if int(g) > 0} | dec_gather)
        sh_specs: List[Tuple[Any, int]] = []
        seen_sh: set = set()
        for sh_c, d_c in ((put_target, 1), (out_sharding, 1), (tok_sh, tok_div)):
            if (sk := sampling._sharding_key(sh_c)) not in seen_sh and (sh_c is not None or not sh_specs):
                seen_sh.add(sk)
                sh_specs.append((sh_c, d_c))
        for h_dt in h_dts:
            for sh_in, div_in in sh_specs:
                is_tok = tok_sh is not None and sampling._sharding_key(sh_in) == sampling._sharding_key(tok_sh)
                gb_in = [b for b in greedy_b if b % div_in == 0]
                src_in = [s for s in src_set if s % div_in == 0]
                g_in = [g for g in g_set if g % div_in == 0]
                pad_in = [] if is_tok else [n for n in range(1, max_pad_b) if n not in b_set]
                max_r = max((0, *gb_in, *src_in, *g_in, *pad_in))
                if max_r <= 0:
                    continue
                buf_max = _dev_fill_buf(jax, jnp, (max_r, h_dim), h_dt, 0, sh_in)
                _sl = lambda n, _bm=buf_max, _sh=sh_in: sampling._slice_rows(jax, _bm, n, out_sharding=_sh)
                for b in gb_in:
                    dh = _sl(b)
                    _push(sampling.compiled_greedy_sample_chunked(dh, lm_arr, chunk_rows=chunk_rows, buckets=eff_buckets, out_sharding=out_sharding, return_bucketed=prewarm_logits))
                    if prewarm_logits:
                        _push(sampling.compiled_lm_head_logits(dh, lm_arr, buckets=eff_buckets, out_sharding=out_sharding, return_bucketed=True))
                    if is_tok and warm_alias:
                        _push(spmd_mesh.zero_copy_mesh_alias(dh, out_sharding.mesh, ()))
                for src_b in src_in:
                    ds = _sl(src_b)
                    for tgt_b in eff_buckets:
                        if src_b > tgt_b:
                            _push(runner_base._slice_jax_prefix_rows(ds, tgt_b, out_sharding=out_sharding))
                            if warm_alias and is_tok and tgt_b % div_in == 0:
                                _push(runner_base._slice_jax_prefix_rows(ds, tgt_b))
                if not (gather_sharding == "tok" and tok_sh is not None and not is_tok):
                    g_cap = 32 if gather_max_rows is None else max(1, int(gather_max_rows))
                    for gb in g_in:
                        dg = _sl(gb)
                        if is_tok and warm_alias:
                            _push(spmd_mesh.zero_copy_mesh_alias(dg, out_sharding.mesh, ()))
                        for nb in (n for n in sampling.DEFAULT_SAMPLE_BUCKETS if n <= min(gb, g_cap)):
                            _push(sampling.compiled_gather_rows_bucketed(dg, [0] * nb, out_sharding=out_sharding))
                for n_r in pad_in:
                    _push(_pad_2d_to_bucket(jax, _sl(n_r), batch_meta.pick_bucket_pow2(n_r, eff_buckets), out_sharding=put_target))
                if ready_vals:
                    jax.block_until_ready(ready_vals)
                    ready_vals.clear()
    subst = runner.token_substitutor
    if warm_future_map and subst is not None and subst.enabled and eff_buckets:
        runner.ensure_future_token_map(sharding_or_device)
        fm_buckets = resolve_future_map_buckets(runner, future_map_buckets) if future_map_buckets is not None else eff_buckets
        rw, max_b, max_eff = int(subst.layout.row_width), max(fm_buckets), max(eff_buckets)
        rw_set = ({rw, rw - 1} if rw > 2 else ({rw} if rw > 1 else ())) if (warm_rows or rw > 1) else ()
        res_buckets = resolve_future_map_buckets(runner, resolve_buckets) if resolve_buckets is not None else fm_buckets
        sl1_srcs = sorted({s for s in (16, 24, 32, 40, 64, 80, 96, 128, 256) if s <= max_eff})
        sl_max = _dev_fill_buf(jax, jnp, (max_b,), jnp.int32, -1, out_sharding)
        tk_max = _dev_fill_buf(jax, jnp, (max((max_b, *sl1_srcs)),), jnp.int32, 0, out_sharding)
        id_max = _dev_fill_buf(jax, jnp, (max(res_buckets),), jnp.int32, 0, out_sharding)
        for b in fm_buckets:
            sl_d = sampling._slice_rows(jax, sl_max, b, out_sharding=out_sharding)
            tk_d = sampling._slice_rows(jax, tk_max, b, out_sharding=out_sharding)
            _push(runner.update_device_future_map(sl_d, tk_d, sharding_or_device=sharding_or_device) if sharding_or_device is not None else runner.update_device_future_map(sl_d, tk_d))
            for r_w in rw_set:
                row_shs = (out_sharding, tok_sh) if (tok_ax == "dp" and tok_sh is not None and b % tok_div == 0) else (out_sharding,)
                for r_sh in row_shs:
                    rw_d = _broadcast_rows_to_width(jax, tk_d, r_w, out_sharding=r_sh)
                    _push(runner.update_device_future_map(sl_d, rw_d, sharding_or_device=sharding_or_device) if sharding_or_device is not None else runner.update_device_future_map(sl_d, rw_d))
        for s1 in sl1_srcs:
            s_buf = sampling._slice_rows(jax, tk_max, s1, out_sharding=out_sharding)
            for b in eff_buckets:
                if s1 > b:
                    _push(sampling._slice_rows(jax, s_buf, b, out_sharding=out_sharding))
        for rb in res_buckets:
            _push(runner.resolve_device_input_ids(sampling._slice_rows(jax, id_max, rb, out_sharding=out_sharding)))
    if ready_vals:
        jax.block_until_ready(ready_vals)
    return eff_buckets


def update_future_map_greedy(
    runner: Any,
    hidden_dev: Any,
    lm_head: Any,
    inputs: Mapping[str, Any],
    num_seqs: int,
    *,
    sharding_or_device: Any = None,
    next_token_ids: Any = None,
    chunk_rows: int = 4096,
    align_hidden: bool = True,
    update_fn: Optional[Callable[..., Any]] = None,
    buckets: Optional[Sequence[int]] = None,
) -> Any:
    """Update ``runner``'s device future-token map from ``next_token_ids`` or compiled greedy argmax (0 host syncs)."""
    n_seq = int(num_seqs)
    if n_seq <= 0:
        return None
    subst = runner.token_substitutor
    if subst is None or not subst.enabled:
        return None
    in_nt = inputs["next_token_ids"] if "next_token_ids" in inputs else None
    raw_nt = next_token_ids if next_token_ids is not None else in_nt
    if raw_nt is None and lm_head is None:
        return None
    import numpy as np

    jax = require_worker_jax("spmd_runner", "update_future_map_greedy")
    sc = _future_scratch()
    eff_buckets = resolve_future_map_buckets(runner, buckets)
    bucket = batch_meta.pick_bucket_pow2(n_seq, eff_buckets)
    use_bucket = update_fn is None
    out_sh = _out_sharding_for(jax, sharding_or_device)
    if raw_nt is not None:
        if pd_wire.is_jax_array(raw_nt):
            valid_n = min(n_seq, int(raw_nt.shape[0]))
            nt = _pad_device_array_to_bucket(jax, raw_nt, bucket) if use_bucket else raw_nt
        else:
            raw_len = len(raw_nt)
            valid_n = min(n_seq, raw_len)
            cap_nt = bucket if use_bucket else valid_n
            sc.ensure_seq(max(1, cap_nt))
            _fill_i32_seq(sc.fut_toks, raw_nt, valid_n)
            if cap_nt > valid_n:
                sc.fut_toks[valid_n:cap_nt].fill(0)
            nt_np = sc.fut_toks[:cap_nt]
            nt = spmd_mesh.put_to_target(jax, nt_np, sharding_or_device) if sharding_or_device is not None else nt_np
        m = int(nt.shape[0])
    else:
        from rtp_llm.tpu.worker.modules.base import sampling
        from rtp_llm.tpu.worker.modules.speculative.mtp import align_array_to_ref

        h_in = align_array_to_ref(hidden_dev, lm_head, jax) if align_hidden else hidden_dev
        if use_bucket:
            h_rows = int(h_in.shape[0]) if pd_wire.is_jax_array(h_in) or type(h_in).__module__ == "numpy" else n_seq
            if h_rows > bucket and eff_buckets and h_rows <= max(eff_buckets):
                bucket = batch_meta.pick_bucket_pow2(max(n_seq, h_rows), eff_buckets)
            elif h_rows > bucket and pd_wire.is_jax_array(h_in):
                h_in = sampling._slice_rows(jax, h_in, bucket)
            if pd_wire.is_jax_array(h_in) and int(h_in.shape[0]) < bucket:
                h_sh = out_sh if out_sh is not None else (h_in.sharding if h_in.committed else None)
                h_in = _pad_2d_to_bucket(jax, h_in, bucket, out_sharding=h_sh)
        elif pd_wire.is_jax_array(h_in) and len(tuple(h_in.devices())) <= 1 and int(h_in.shape[0]) > n_seq:
            h_in = sampling._slice_rows(jax, h_in, n_seq)
        ids = sampling.compiled_greedy_sample_chunked(
            h_in,
            lm_head,
            chunk_rows=chunk_rows,
            buckets=eff_buckets,
            out_sharding=out_sh,
        )
        if use_bucket:
            valid_n = min(n_seq, int(ids.shape[0]))
            nt = _pad_device_array_to_bucket(jax, ids, bucket)
            m = int(nt.shape[0])
        else:
            nt = sampling._slice_rows(jax, ids, n_seq) if int(ids.shape[0]) != n_seq else ids
            valid_n = n_seq
            m = n_seq
    if valid_n <= 0 or m <= 0:
        return None
    has_req_slots = MTP_INPUT_REQUEST_SLOTS in inputs and inputs[MTP_INPUT_REQUEST_SLOTS] is not None
    raw_slots = (
        inputs[MTP_INPUT_REQUEST_SLOTS] if has_req_slots
        else (inputs["slot_indices"] if "slot_indices" in inputs else None)
    )
    cap_sl = bucket if use_bucket else m
    sc.ensure_seq(max(1, cap_sl))
    if use_bucket:
        if raw_slots is None:
            for i in range(valid_n):
                sc.fut_slots[i] = i
            n_sl = valid_n
        else:
            n_sl = min(valid_n, len(raw_slots))
            _fill_i32_seq(sc.fut_slots, raw_slots, n_sl)
        if bucket > n_sl:
            sc.fut_slots[n_sl:bucket].fill(-1)
        slots_np = sc.fut_slots[:bucket]
    else:
        if raw_slots is None:
            for i in range(m):
                sc.fut_slots[i] = i
        else:
            n_sl = min(m, len(raw_slots))
            _fill_i32_seq(sc.fut_slots, raw_slots, n_sl)
            if m > n_sl:
                sc.fut_slots[n_sl:m].fill(-1)
        slots_np = sc.fut_slots[:m]
    slots_in = spmd_mesh.put_to_target(jax, slots_np, sharding_or_device) if sharding_or_device is not None else slots_np
    if sharding_or_device is not None:
        runner.ensure_future_token_map(sharding_or_device)
    if update_fn is not None:
        return update_fn(slots_in, nt)
    rw = int(subst.layout.row_width)
    nt_upd = _broadcast_rows_to_width(jax, nt, rw, out_sharding=out_sh) if rw > 1 else nt
    if sharding_or_device is not None:
        return runner.update_device_future_map(slots_in, nt_upd, sharding_or_device=sharding_or_device)
    return runner.update_device_future_map(slots_in, nt_upd)
