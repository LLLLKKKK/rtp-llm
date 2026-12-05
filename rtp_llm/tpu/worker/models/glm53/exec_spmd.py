# -*- coding: utf-8 -*-
"""GLM-5.3 SPMD per-layer compiled trunk execution, MLA/indexer/MoE core, and stage-rotate."""
from __future__ import annotations

import contextlib
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.core.fixed_block_table import DeviceBlockTableView
from rtp_llm.tpu.worker.core.prefill_contract import ZeroRecompileGuard
from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.modules.base import norms
from rtp_llm.tpu.worker.runtime import aot_compile, async_chain, batch_meta, bf16_wire, layer_compile, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.runtime.async_spec_pipeline import PreEnqueueError
from rtp_llm.tpu.worker.runtime.spmd_runner import SpmdPlanSpec, SpmdStepExecutor
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .config import (
    DsaStepMeta, FORWARD_FACE_JAX_TRUNK, Glm53DsaKernels, Glm53Geometry, Glm53KvPools, Glm53LayerPlan,
    Glm53SpmdPlan, K_SCALE_CONFIG_KEY, OOB_PAGE, PAGE_SIZE, PARITY_CONFIG_KEY, TAG_INDEXER_KV, TAG_MLA_KV, TOPK,
    _phase_axes, build_pool_pspecs, build_step_meta, fake_uniform_routing_enabled, pack_step_meta,
    resolve_dsa_block_config, resolve_glm53_spmd_plan, resolve_mtp_verify_width, step_meta_layout,
)
from .decode_contracts import DecodeGraphKey, Glm53DecodeTuning, HostStepView, resolve_decode_tuning
from .decode_graph import Glm53DecodeMegaGraph
from .decode_meta import NumpyDecodeMetaPacker, pack_dp_verify_batch, resolve_dp_step_stateless
from .exec_spmd_meta import (
    _i32_wire, _pack_tok_meta, _pack_tok_meta_np, _reorder_step_and_slots,
    _slotted_step_for_pack, _unpack_ssot_view, _unpack_ssot_view_np, _unpack_step_meta,
)
from .prefill_buckets import select_prefill_warmup_buckets
from .prefill_opts import Glm53PrefillOpts, resolve_prefill_opts
from .types import Glm53IndexerJaxWeights, Glm53JaxTrunkConfig, Glm53LayerJaxWeights, Glm53PhaseMeshes, Glm53StageJaxWeights, Glm53StepMeta
from .layer_ops import _PureJaxStageDsa, _indexer_topk_from_pages, _lin, _mla_attn_from_pages, _row_meta_from_step, _write_idx_kv_jax, _write_mla_kv_jax, eval_ep_moe, run_layer_core
from . import weights_stream


class _GroupIoLock:
    """Acquire only the per-layer ``pd_wire`` IO locks for each compiled layer group in order."""

    def __init__(self, groups: Sequence[layer_compile.LayerGroupSpec], backbone: Sequence[int]) -> None:
        self._groups, self._backbone, self._idx, self._stack = groups, backbone, 0, None

    def __enter__(self) -> "_GroupIoLock":
        grp = self._groups[self._idx]
        self._idx += 1
        stack = contextlib.ExitStack()
        try:
            for l in sorted(int(self._backbone[i]) for i in grp.layer_indices):
                stack.enter_context(pd_wire.get_layer_io_lock(TAG_MLA_KV, l))
            for l in sorted(int(self._backbone[i]) for i, (_, hi) in zip(grp.layer_indices, grp.sig) if hi):
                stack.enter_context(pd_wire.get_layer_io_lock(TAG_INDEXER_KV, l))
        except BaseException:
            stack.close()
            raise
        self._stack = stack
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._stack is not None:
            self._stack.close()
            self._stack = None


def _init_spmd_ctx(runner: Any, plan: Glm53SpmdPlan) -> Tuple[bool, Any, SpmdStepExecutor, Glm53PhaseMeshes]:
    jax, _, _ = sbind.require_worker_jax()
    use_tpu = str(jax.default_backend()) == "tpu"
    cc_mgr = runner._compile_cache if "_compile_cache" in dir(runner) else None
    ex = SpmdStepExecutor(SpmdPlanSpec(plan.mode_cfg, None, True, True, plan.prefill_token_buckets, plan.decode_buckets, plan.cp_method, plan.enable_cuda_graph), runner.config, devices=spmd_mesh.select_worker_devices(jax.devices(), runner.config), compile_cache_mgr=cc_mgr)
    return use_tpu, (Glm53DsaKernels(resolve_dsa_block_config(runner.config), topk=TOPK, kv_lora=runner.geometry.kv_lora, rope_dim=runner.geometry.rope) if use_tpu else _PureJaxStageDsa(runner.geometry)), ex, Glm53PhaseMeshes(prefill=ex.prefill_mesh, decode=ex.decode_mesh)


def rebind_array(arr: Any, mesh: Any, spec: Any) -> Any:
    return spmd_mesh.zero_copy_mesh_alias(arr, mesh, tuple(spec))


def fetch_wire_and_probe(h_dev: Any, probe: Any, total: int, idx_t: Optional[Tuple[int, ...]] = None) -> Tuple[Tuple[bytes, str, List[int]], bool]:
    import numpy as np

    jax, _, _ = sbind.require_worker_jax()
    host_h, host_ok = spmd_mesh.to_host_np(jax, h_dev), spmd_mesh.to_host_np(jax, probe)
    h_u16 = bf16_wire.as_bf16_u16(host_h)
    if idx_t is not None:
        sel = h_u16[np.asarray(idx_t, dtype=np.int32)] if len(idx_t) > 0 else h_u16[:0]
    else:
        sel = h_u16[: int(total)]
    return bf16_wire.hidden_to_wire(sel, int(sel.shape[0])), bool(np.asarray(host_ok).all())


def resolve_aux_capture_layers(cfg: Optional[Mapping[str, Any]], layer_plan: Glm53LayerPlan, *, is_last_stage: bool) -> Tuple[int, ...]:
    raw = None if (cfg is None or "aux_hidden_layer_ids" not in cfg) else cfg["aux_hidden_layer_ids"]
    if raw is not None:
        if len(ids := tuple(int(x) for x in raw)) > 1:
            raise ValueError(f"aux_hidden_layer_ids must have <= 1 layer for GLM-5.3, got {ids}")
        return ids
    b = layer_plan.backbone_layers()
    return (int(b[-1]),) if (is_last_stage and b) else ()


def _unwrap_wire(val: Any, rows: int, width: int, *, as_i32: bool = False) -> Any:
    import numpy as np

    if type(val) is tuple and len(val) == 3 and type(val[0]) in (bytes, bytearray, memoryview):
        raw, dt, shp = val
        if as_i32:
            return np.frombuffer(bytes(raw), np.int32).reshape(tuple(shp))[:rows, :width].copy()
        if dt == "bfloat16":
            return bf16_wire.bf16_u16_to_f32(np.frombuffer(bytes(raw), np.uint16).reshape(tuple(shp)))[:rows, :width]
        return np.frombuffer(bytes(raw), np.float32).reshape(tuple(shp))[:rows, :width].copy()
    return np.asarray(val, dtype=(np.int32 if as_i32 else np.float32))[:rows, :width]


def _gather_ix_fn(a: Any, ix: Any) -> Any:
    return a[ix]


class Glm53SpmdTrunkController:
    def __init__(self, runner: Any, jcfg: Any, plan: Glm53SpmdPlan) -> None:
        self._runner, self.plan, self.geometry, self.layer_plan = runner, plan, runner.geometry, runner.layer_plan
        self.is_first_stage, self.is_last_stage = bool(self.layer_plan.stage_first), bool(self.layer_plan.stage_last)
        if Glm53JaxTrunkConfig in type(jcfg).__mro__:
            self.k_scale, self.k_scale_policy, self.parity = float(jcfg.k_scale), str(jcfg.k_scale_policy), bool(jcfg.parity)
        else:
            self.k_scale = float(jcfg["k_scale"] if "k_scale" in jcfg else 1.0)
            self.k_scale_policy = str(jcfg["k_scale_policy"] if "k_scale_policy" in jcfg else "static")
            self.parity = bool(jcfg["parity"] if "parity" in jcfg else True)
        self.aux_layers = resolve_aux_capture_layers(runner.config, self.layer_plan, is_last_stage=self.is_last_stage)
        self.fake_uniform = fake_uniform_routing_enabled(runner.config)
        self._built = self._use_tpu = False
        self._dsa = self._exec = self._kv_phase = self._layer_exec = None
        self._meshes = Glm53PhaseMeshes(prefill=None, decode=None)
        self._jw_by_phase: Dict[str, Glm53StageJaxWeights] = {}
        self._jw_pspecs: Dict[str, Glm53StageJaxWeights] = {}
        self._jitted: Dict[Any, Any] = {}
        self._aot = aot_compile.AotDispatcher() if plan.aot_dispatch else None
        self._backbone: Tuple[int, ...] = ()
        self._layer_groups: Tuple[layer_compile.LayerGroupSpec, ...] = ()
        self._guard_armed: bool = False
        self._last_guard_report: Any = None
        self._prefill_opts: Glm53PrefillOpts = resolve_prefill_opts(runner.config, plan)
        self._decode_tuning: Glm53DecodeTuning = resolve_decode_tuning(runner.config, dp_size=plan.dp_size)
        self._megagraph: Glm53DecodeMegaGraph = Glm53DecodeMegaGraph(self)
        self._meta_packer: Optional[NumpyDecodeMetaPacker] = None

    def _ensure_meta_packer(self) -> NumpyDecodeMetaPacker:
        if self._meta_packer is None:
            self._meta_packer = NumpyDecodeMetaPacker(self._runner.num_blocks, decode_buckets=self.plan.decode_buckets)
        return self._meta_packer

    def _phase_opt_suffix(self, phase: str) -> Tuple[str, ...]:
        if phase == "prefill":
            fp = self._prefill_opts.fingerprint()
            return (fp,) if fp else ()
        fp = self._decode_tuning.graph_fingerprint()
        return (fp,) if fp else ()

    @property
    def layer_exec(self) -> Optional[layer_compile.CompiledLayerExecutor]:
        return self._layer_exec

    def _shard_kv_pools(self, phase: str, *, rebind: bool = False) -> None:
        jax, _, _ = sbind.require_worker_jax()
        from jax.sharding import NamedSharding

        mesh, pools = self._meshes.for_phase(phase), self._runner.kv_pools
        mn_sp, mr_sp, idx_sp = build_pool_pspecs(self.plan, phase)
        sh_mn, sh_mr, sh_idx = NamedSharding(mesh, mn_sp), NamedSharding(mesh, mr_sp), NamedSharding(mesh, idx_sp)
        put = (lambda a, sp_, _sh: rebind_array(a, mesh, sp_)) if rebind else (lambda a, _sp, sh_: jax.device_put(a, sh_))
        for l in self._backbone:
            mn, mr = pools.mla_pair(l)
            pools.replace_mla(l, put(mn, mn_sp, sh_mn), put(mr, mr_sp, sh_mr))
        for l in self.layer_plan.active_full_indexer_layers():
            pools.replace_indexer(l, put(pools.indexer_row(l), idx_sp, sh_idx))

    def _ensure_phase_weights(self, phase: str) -> None:
        if phase in self._jw_by_phase:
            return
        if self.plan.pd_role in ("prefill", "decode") and phase != self.plan.pd_role:
            raise ValueError(f"pd_role={self.plan.pd_role!r} forbids phase {phase!r}")
        p0 = self.plan.primary_phase
        self._jw_by_phase[phase], self._jw_pspecs[phase] = weights_stream.alias_pytree_to_phase(
            self._jw_by_phase[p0], self.plan, self._meshes.for_phase(phase), phase
        )

    def build(self) -> None:
        if self._built:
            return
        jax, _, _ = sbind.require_worker_jax()
        self._use_tpu, self._dsa, self._exec, self._meshes = _init_spmd_ctx(self._runner, self.plan)
        self._jitted = self._exec._step_fns
        if self._aot is None:
            self._aot = self._exec.aot
        self._layer_exec = layer_compile.CompiledLayerExecutor(jax=jax, aot_dispatcher=self._aot, compile_cache_mgr=self._exec.compile_cache, label="glm53")
        self._backbone = tuple(self.layer_plan.backbone_layers())
        sigs = tuple((bool(self.layer_plan.is_moe(l)), bool(self.layer_plan.is_full_indexer(l))) for l in self._backbone)
        self._layer_groups = layer_compile.plan_layer_groups(sigs)
        p0 = self.plan.primary_phase
        if self._runner.weights is not None:
            from .weights import _build_per_layer_jw_phases, build_jax_weights

            jw0 = build_jax_weights(self._runner.weights, self.layer_plan, use_tpu=self._use_tpu)
            jw_p, ps_p = _build_per_layer_jw_phases(jw0, self.layer_plan, self.plan, Glm53PhaseMeshes(self._meshes.for_phase(p0), self._meshes.for_phase(p0)), use_tpu=self._use_tpu)
            self._jw_by_phase[p0], self._jw_pspecs[p0] = jw_p[p0], ps_p[p0]
        else:
            include_mtp = bool(self._runner.mtp_enabled)
            _, jw0, ps0, _ = weights_stream.stream_spmd_weights(
                self._runner.config["model_path"], self.geometry, self.layer_plan, self.plan, self._meshes,
                cfg_map=self._runner.config, use_tpu=self._use_tpu, include_mtp=include_mtp,
            )
            self._jw_by_phase[p0], self._jw_pspecs[p0] = jw0, ps0
        if self._runner.kv_pools is None:
            from jax.sharding import NamedSharding

            mesh0 = self._meshes.for_phase(p0)
            mn_sp, mr_sp, idx_sp = build_pool_pspecs(self.plan, p0)
            self._runner.kv_pools = Glm53KvPools(
                self._runner.kv_plan, self._runner.num_blocks,
                mla_sharding=(NamedSharding(mesh0, mn_sp), NamedSharding(mesh0, mr_sp)),
                indexer_sharding=NamedSharding(mesh0, idx_sp),
            )
        else:
            self._shard_kv_pools(p0, rebind=False)
        self._kv_phase = p0
        self._runner._spmd_kv_invalidate = self.invalidate_kv_phase
        self._built = True

    def invalidate_kv_phase(self) -> None:
        self._kv_phase = None

    def _ensure_pool_phase(self, phase: str) -> None:
        if self._kv_phase is None:
            self._shard_kv_pools(phase, rebind=False)
            self._kv_phase = phase
        elif self._kv_phase != phase:
            self._shard_kv_pools(phase, rebind=True)
            self._kv_phase = phase

    def _ensure_topk_rows(self, t_b: int, *, phase: str = "prefill") -> Any:
        mesh = self._meshes.for_phase(phase)
        p_ax = spmd_mesh.AXIS_CP if phase == "prefill" else spmd_mesh.AXIS_DP
        spec = (p_ax, None) if int(mesh.shape[p_ax]) > 1 else ()
        return self._runner.topk_buffer.slice_rows(t_b, spmd_mesh.make_sharding(mesh, spec))

    def _bucket_builders(self, phase: str, t_b: int, s_b: int, p_b: int, *, use_fmap: bool, has_aux: bool, aux_raw_present: bool, last_only: bool = False) -> Tuple[Any, ...]:
        from jax.sharding import PartitionSpec as P

        jax, _, jnp = sbind.require_worker_jax()
        mesh = self._meshes.for_phase(phase)
        is_pf, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(self.plan, mesh, phase)
        ppr = (int(self._runner.num_blocks[TAG_MLA_KV]) // p_sz) if kv_ax is not None else int(self._runner.num_blocks[TAG_MLA_KV])
        tok_sp = P(p_ax, None) if p_sz > 1 else P()
        mn_sp, mr_sp, idx_sp = build_pool_pspecs(self.plan, phase)
        need_unzig = is_pf and p_sz > 1 and self.plan.cp_zigzag
        jw_p, jw_sp, pools, geom, parity, use_tpu = self._jw_by_phase[phase], self._jw_pspecs[phase], self._runner.kv_pools, self.geometry, self.parity, self._use_tpu
        layers_w, layers_sp = jw_p.layers, jw_sp.layers

        def _build_emb() -> Callable[..., Any]:
            if self.is_first_stage:
                in_sp = (tok_sp, tok_sp, P(), P()) if use_fmap else (tok_sp, tok_sp, P())

                def _eb(*a: Any) -> Tuple[Any, Any]:
                    tm, tk_i = a[0], a[1]
                    fm, ew = (a[2], a[3]) if use_fmap else (None, a[2])
                    tids = async_chain.resolve_future_token_ids(tm[:, 0], fm) if use_fmap else tm[:, 0]
                    return norms.pin_bf16(ew[jnp.clip(tids, 0, geom.vocab - 1)], parity and not use_tpu), tk_i

                return spmd_mesh.shard_map_compat(jax, _eb, mesh=mesh, in_specs=in_sp, out_specs=(tok_sp, tok_sp))
            return spmd_mesh.shard_map_compat(jax, lambda hi, ci, _ew: (hi.astype(jnp.bfloat16 if use_tpu else jnp.float32), ci), mesh=mesh, in_specs=(tok_sp, tok_sp, P()), out_specs=(tok_sp, tok_sp))

        def _get_st(grp: layer_compile.LayerGroupSpec) -> Tuple[Any, ...]:
            out = []
            for pos_i, (_, hi) in zip(grp.layer_indices, grp.sig):
                l = self._backbone[pos_i]
                mn, mr = pools.mla_pair(l)
                out.append((mn, mr, pools.indexer_row(l)) if hi else (mn, mr))
            return tuple(out)

        def _set_st(grp: layer_compile.LayerGroupSpec, st_new: Tuple[Any, ...]) -> None:
            for pos_i, (_, hi), item in zip(grp.layer_indices, grp.sig, st_new):
                l = self._backbone[pos_i]
                pools.replace_mla(l, item[0], item[1])
                if hi:
                    pools.replace_indexer(l, item[2])

        def _get_w(grp: layer_compile.LayerGroupSpec) -> Tuple[Any, ...]:
            return tuple(layers_w[self._backbone[pos_i]] for pos_i in grp.layer_indices)

        def _build_grp(grp: layer_compile.LayerGroupSpec) -> Callable[..., Any]:
            st_sp = tuple(((mn_sp, mr_sp, idx_sp) if hi else (mn_sp, mr_sp)) for _, hi in grp.sig)
            w_sp = tuple(layers_sp[self._backbone[pos_i]] for pos_i in grp.layer_indices)
            multi = len(grp.sig) > 1

            def _gb(h_c: Tuple[Any, Any], st_g: Tuple[Any, ...], w_g: Tuple[Any, ...], m_f: Any, t_m: Any) -> Any:
                u = _unpack_step_meta(m_f, t_b, s_b, p_b)
                cx, ctk, st_o, xs_o = h_c[0], h_c[1], [], []
                t_pos, t_seq, t_val = t_m[:, 1], t_m[:, 2], t_m[:, 3] != 0
                for j, (is_m, hi) in enumerate(grp.sig):
                    lw_j, st_j = w_g[j], st_g[j]
                    cx, nmn, nmr, nip, ctk = run_layer_core(
                        cx, lw_j, (lw_j.indexer if hi else None), st_j[0], st_j[1], (st_j[2] if hi else None), ctk,
                        has_idx=hi, is_moe=is_m, eval_ep_moe_fn=eval_ep_moe, geom=geom, dsa=self._dsa,
                        tok_pos=t_pos, tok_seq=t_seq, tok_valid=t_val, seq_lens=u.seq_lens, q_lens=u.q_lens,
                        cu_q_lens=u.cu_q_lens, page_indices=u.page_indices, dist=u.distribution, s_b=s_b, p_b=p_b,
                        k_scale=self.k_scale, parity=parity, use_tpu=use_tpu, is_decode=(not is_pf), tp_axis=tp_ax,
                        tp_size=tp_sz, ep_axis=ep_ax, ep_size=ep_sz, p_axis=(p_ax if p_sz > 1 else None), p_size=p_sz,
                        kv_axis=kv_ax, ppr=ppr, cp_method=self.plan.cp_method, fake_uniform=self.fake_uniform,
                        prefill_opts=(self._prefill_opts if is_pf else None),
                        decode_tuning=(self._decode_tuning if not is_pf else None),
                    )
                    st_o.append((nmn, nmr, nip) if hi else (nmn, nmr))
                    xs_o.append(cx)
                return ((cx, ctk), tuple(st_o), tuple(xs_o)) if multi else ((cx, ctk), tuple(st_o))

            out_sp = ((tok_sp, tok_sp), st_sp, (tok_sp,) * len(grp.sig)) if multi else ((tok_sp, tok_sp), st_sp)
            return spmd_mesh.shard_map_compat(jax, _gb, mesh=mesh, in_specs=((tok_sp, tok_sp), st_sp, w_sp, P(), tok_sp), out_specs=out_sp)

        def _build_fn() -> Callable[..., Any]:
            in_sp = (tok_sp, tok_sp, tok_sp, P()) if aux_raw_present else (tok_sp, tok_sp, P())
            out_sp = (tok_sp, P(), tok_sp, tok_sp) if has_aux else (tok_sp, P(), tok_sp)

            def _fb(*a: Any) -> Tuple[Any, ...]:
                xi, tki = a[0], a[1]
                ax_i, fw = (a[2], a[3]) if aux_raw_present else (None, a[2])
                h_o = norms.rms_norm(xi, fw, geom.rms_norm_eps, pin=parity) if self.is_last_stage else xi
                ok_o = jnp.all(jnp.isfinite(h_o.astype(jnp.float32)))
                return (h_o, ok_o, (ax_i if ax_i is not None else jnp.zeros_like(h_o)), tki) if has_aux else (h_o, ok_o, tki)

            smap = spmd_mesh.shard_map_compat(jax, _fb, mesh=mesh, in_specs=in_sp, out_specs=out_sp)

            def _outer(*a: Any) -> Tuple[Any, ...]:
                o = smap(*(a[:-1] if last_only else a))
                lst = list(o)
                if need_unzig:
                    lst[0] = mla_dsa.unzigzag_cp(lst[0], p_sz)
                    if has_aux:
                        lst[2] = mla_dsa.unzigzag_cp(lst[2], p_sz)
                    if not self.is_last_stage:
                        lst[-1] = mla_dsa.unzigzag_cp(lst[-1], p_sz)
                if last_only:
                    lt_ix = a[-1]
                    v_m = lt_ix >= 0
                    sf = jnp.where(v_m, lt_ix, 0)
                    lst[0] = jnp.where(v_m[:, None], lst[0][sf], jnp.zeros_like(lst[0][sf]))
                    if has_aux:
                        lst[2] = jnp.where(v_m[:, None], lst[2][sf], jnp.zeros_like(lst[2][sf]))
                return tuple(lst)

            return _outer

        return _build_emb, _get_st, _set_st, _get_w, _build_grp, _build_fn

    def warmup(self, *, phases: Optional[Sequence[str]] = None) -> List[Tuple[str, int, int, int]]:
        import numpy as np

        if not self._built:
            self.build()
        assert self._layer_exec is not None
        self._guard_armed = False
        jax, _, jnp = sbind.require_worker_jax()
        if phases is None:
            phases_t: Tuple[str, ...] = (self.plan.pd_role,) if self.plan.pd_role in ("prefill", "decode") else ("prefill", "decode")
        else:
            phases_t = tuple(phases)
        lex, geom, use_tpu = self._layer_exec, self.geometry, self._use_tpu
        w_dt = jnp.bfloat16 if use_tpu else jnp.float32
        pad_pg = max(0, int(self._runner.num_blocks[TAG_MLA_KV]) - 1)
        sds, eff_w = jax.ShapeDtypeStruct, aot_compile.precompile_workers_from(self._runner.config)
        sub_on = self.is_first_stage and self._runner.token_substitutor is not None and self._runner.token_substitutor.enabled
        rep_by_sig: Dict[Tuple[Any, ...], layer_compile.LayerGroupSpec] = {}
        for g in self._layer_groups:
            rep_by_sig.setdefault(g.sig, g)
        warmed: List[Tuple[str, int, int, int]] = []
        try:
            for phase in phases_t:
                self._ensure_phase_weights(phase)
                self._ensure_pool_phase(phase)
                mesh = self._meshes.for_phase(phase)
                is_pf, p_ax, p_sz, _, _, _, _, _ = _phase_axes(self.plan, mesh, phase)
                rep_s = spmd_mesh.make_sharding(mesh, ())
                tok_s = spmd_mesh.make_sharding(mesh, (p_ax, None) if p_sz > 1 else ())
                jw_p = self._jw_by_phase[phase]
                emb_w = jw_p.embed if jw_p.embed is not None else sds((1, geom.hidden), jnp.float32, sharding=rep_s)
                fn_w = jw_p.final_norm if jw_p.final_norm is not None else sds((geom.hidden,), jnp.float32, sharding=rep_s)
                buckets = self.plan.decode_buckets if phase == "decode" else self.plan.prefill_token_buckets
                if phase == "prefill":
                    max_wb = self._runner.config["glm53_prefill_max_warmup_buckets"] if ("config" in dir(self._runner) and self._runner.config is not None and "glm53_prefill_max_warmup_buckets" in self._runner.config) else None
                    if max_wb is not None:
                        buckets = select_prefill_warmup_buckets(buckets, max_warmup_buckets=int(max_wb))
                opt_sfx = self._phase_opt_suffix(phase)
                jobs: List[layer_compile.StagePrecompileJob] = []
                seen_keys: set[Any] = set()
                vw = resolve_mtp_verify_width(self._runner.config) if (phase == "decode" and self._runner.mtp_enabled) else 1
                for b in buckets:
                    n_s = int(b) if phase == "decode" else 1
                    t_b0, s_b, p_b = self.plan.bucket_decode_shape(n_s, 1) if phase == "decode" else self.plan.bucket_prefill_shape(int(b), n_s, 1)
                    t_cands = [t_b0]
                    if phase == "decode" and vw > 1:
                        s_loc = max(1, s_b // max(1, p_sz))
                        mults = range(s_loc + 1, s_loc * vw + 1) if p_sz > 1 else range(s_b + 1, s_b * vw + 1)
                        for k_r in mults:
                            req_t = (p_sz * k_r) if p_sz > 1 else k_r
                            if (t_v := self.plan.decode_verify_token_bucket(req_t, allow_raise=False)) is not None and t_v > t_b0 and t_v not in t_cands:
                                t_cands.append(t_v)
                    for t_b in t_cands:
                        self._ensure_topk_rows(t_b, phase=phase)
                        if p_sz > 1:
                            ix_v = sds((t_b,), jnp.int32, sharding=rep_s)
                            for dt_g in {w_dt, jnp.float32}:
                                dt_gs = str(jnp.dtype(dt_g))
                                gk_h = ("dp_gather_h", t_b, dt_gs)
                                if gk_h not in seen_keys:
                                    seen_keys.add(gk_h)
                                    jobs.append(layer_compile.StagePrecompileJob(gk_h, lex.get_or_build(gk_h, lambda: _gather_ix_fn, out_shardings=rep_s), (sds((t_b, int(geom.hidden)), dt_g, sharding=tok_s), ix_v)))
                            if not self.is_last_stage:
                                gk_c = ("dp_gather_h", t_b, "int32")
                                if gk_c not in seen_keys:
                                    seen_keys.add(gk_c)
                                    jobs.append(layer_compile.StagePrecompileJob(gk_c, lex.get_or_build(gk_c, lambda: _gather_ix_fn, out_shardings=rep_s), (sds((t_b, TOPK), jnp.int32, sharding=tok_s), ix_v)))
                        step = DsaStepMeta(np.ones((n_s,), np.int32), np.ones((n_s,), np.int32), np.arange(n_s + 1, dtype=np.int32), np.full((n_s,), pad_pg, np.int32), n_s, n_s, 1, (n_s if phase == "decode" else 0, n_s, n_s), np.ones((n_s,), np.int32), self._runner.page_size)
                        meta_sds = sds(pack_step_meta(t_b, s_b, p_b, step, [0] * n_s, [0] * n_s).shape, jnp.int32, sharding=rep_s)
                        tok_sds = sds((t_b, 4), jnp.int32, sharding=tok_s)
                        tk_sds = sds((t_b, TOPK), jnp.int32, sharding=tok_s)
                        x_sds = sds((t_b, int(geom.hidden)), w_dt, sharding=tok_s)
                        need_unzig = is_pf and p_sz > 1 and self.plan.cp_zigzag
                        emb_head = (tok_sds, tk_sds) if self.is_first_stage else (sds((t_b, int(geom.hidden)), jnp.float32, sharding=tok_s), tk_sds)
                        for use_fm in ((False, True) if sub_on else (False,)):
                            _b_emb, _get_st, _, _get_w, _b_grp, _ = self._bucket_builders(phase, t_b, s_b, p_b, use_fmap=use_fm, has_aux=False, aux_raw_present=False)
                            ek = ("embed", phase, t_b, self.is_first_stage, use_fm, *opt_sfx)
                            if ek not in seen_keys:
                                seen_keys.add(ek)
                                fm_sds = (sds((self._runner.token_substitutor.layout.map_size,), jnp.int32, sharding=rep_s),) if use_fm else ()
                                e_head = (*emb_head, *fm_sds)
                                jobs.append(layer_compile.StagePrecompileJob(ek, lex.get_or_build(ek, _b_emb), (*e_head, emb_w), aot_split=layer_compile.StageAotSplit(e_head, emb_w, ())))
                            if not use_fm:
                                for sig, rep in rep_by_sig.items():
                                    gk = (("layer_prefill_apg3" if phase == "prefill" else f"layer_{phase}"), sig, (t_b, s_b, p_b), *opt_sfx)
                                    if gk not in seen_keys:
                                        seen_keys.add(gk)
                                        gfn = lex.get_or_build(gk, lambda _r=rep, _bg=_b_grp: _bg(_r), donate_argnums=(1,))
                                        st_sds = jax.tree_util.tree_map(lambda a: sds(a.shape, a.dtype, sharding=a.sharding), _get_st(rep))
                                        jobs.append(layer_compile.StagePrecompileJob(gk, gfn, ((x_sds, tk_sds), st_sds, _get_w(rep), meta_sds, tok_sds)))
                        lt_sds = sds((s_b,), jnp.int32, sharding=rep_s)
                        for ha_v in ((False, True) if self.aux_layers else (False,)):
                            for arp_v in ((True, False) if ha_v else (False,)):
                                for lo_v in ((False, True) if self.is_last_stage else (False,)):
                                    _bfn = self._bucket_builders(phase, t_b, s_b, p_b, use_fmap=False, has_aux=ha_v, aux_raw_present=arp_v, last_only=lo_v)[5]
                                    fn_k = ("final_norm", phase, t_b, self.is_last_stage, ha_v, arp_v, need_unzig, lo_v, int(s_b) if lo_v else 0, *opt_sfx)
                                    if fn_k not in seen_keys:
                                        seen_keys.add(fn_k)
                                        fn_head: Tuple[Any, ...] = (x_sds, tk_sds, x_sds) if arp_v else (x_sds, tk_sds)
                                        fn_tail: Tuple[Any, ...] = (lt_sds,) if lo_v else ()
                                        jobs.append(layer_compile.StagePrecompileJob(fn_k, lex.get_or_build(fn_k, _bfn), (*fn_head, fn_w, *fn_tail), aot_split=layer_compile.StageAotSplit(fn_head, fn_w, fn_tail)))
                        for ha_v in ((False, True) if self.aux_layers else (False,)):
                            for use_fm in ((False, True) if sub_on else (False,)):
                                sk_w: DecodeGraphKey = (phase, t_b, s_b, p_b, ha_v, use_fm)
                                if phase == "decode" and self._decode_tuning.megagraph:
                                    self._megagraph.ensure(sk_w)
                                    ek_mg = self._megagraph.exec_key(sk_w)
                                    if ek_mg not in seen_keys:
                                        seen_keys.add(ek_mg)
                                        st_all_sds = tuple(
                                            jax.tree_util.tree_map(lambda a: sds(a.shape, a.dtype, sharding=a.sharding), _get_st(g))
                                            for g in self._layer_groups
                                        )
                                        w_all_sds = tuple(_get_w(g) for g in self._layer_groups)
                                        jobs.append(layer_compile.StagePrecompileJob(ek_mg, lex.get_or_build(ek_mg, lambda: None), ((x_sds, tk_sds), st_all_sds, w_all_sds, meta_sds, tok_sds)))
                                self._jitted[(*sk_w, *opt_sfx)] = True
                        warmed.append((phase, t_b, s_b, p_b))
                lex.precompile_stage_jobs(jobs, label=f"glm53:{phase}", workers=eff_w, use_exec_disk_cache=True)
            if len(phases_t) > 1:
                self._ensure_pool_phase(self.plan.primary_phase)
        finally:
            pass
        self._guard_armed = bool(self.plan.assert_no_runtime_compile)
        return warmed

    def forward_device(
        self,
        view_or_tokens: Any,
        positions: Optional[Sequence[int]] = None,
        step: Optional[DsaStepMeta] = None,
        *,
        total_tokens: Optional[int] = None,
        num_seqs: Optional[int] = None,
        mode: str = "prefill",
        capture_aux_hidden: bool = False,
        future_map: Any = None,
        hidden_in: Any = None,
        stage_carry_in: Any = None,
        slot_indices: Optional[Sequence[int]] = None,
        last_token_indices: Optional[Sequence[int]] = None,
        request_ids: Optional[Sequence[Optional[int]]] = None,
        dp_ranks: Optional[Sequence[Optional[int]]] = None,
    ) -> Tuple[Any, Any, Any, Any]:
        import numpy as np

        jax, _, _ = sbind.require_worker_jax()
        if not self._built: self.build()
        assert self._layer_exec is not None
        if type(view_or_tokens) is DeviceBlockTableView:
            if total_tokens is None or num_seqs is None:
                raise ValueError("forward_device with DeviceBlockTableView requires total_tokens and num_seqs")
            ssot_ref = self._runner._ssot_mla if "_ssot_mla" in dir(self._runner) else None
            token_ids, positions, step = _unpack_ssot_view(ssot_ref, view_or_tokens, int(total_tokens), int(num_seqs), num_blocks=self._runner.num_blocks, page_size=self._runner.page_size, jax_mod=jax)
        else:
            token_ids = view_or_tokens
            if positions is None or step is None:
                raise ValueError("forward_device requires (token_ids, positions, step)")
        phase = "decode" if str(mode).lower() == "decode" else "prefill"
        packed_step = None
        if type(view_or_tokens) is DeviceBlockTableView:
            if total_tokens is None or num_seqs is None:
                raise ValueError("forward_device with DeviceBlockTableView requires total_tokens and num_seqs")
            ssot_ref = self._runner._ssot_mla if "_ssot_mla" in dir(self._runner) else None
            if phase == "decode" and self._decode_tuning.fast_meta and ssot_ref is not None:
                ri = int(view_or_tokens.ring_idx)
                pos_row = ssot_ref._host_positions[ri, 0, : int(total_tokens)] if len(ssot_ref._host_positions.shape) == 3 else ssot_ref._host_positions[ri, : int(total_tokens)]
                p_act = max(1, min(int(ssot_ref.spec.p_max), int(ssot_ref._prev_active_cols[ri])))
                hv = HostStepView(
                    ring_idx=ri,
                    total_tokens=int(total_tokens),
                    num_seqs=int(num_seqs),
                    page_size=int(self._runner.page_size),
                    token_ids=ssot_ref._host_tok_ids[ri, : int(total_tokens)],
                    positions=pos_row,
                    cu_q=ssot_ref._host_cu_q[ri, : int(num_seqs) + 1],
                    kv_ends=ssot_ref._host_kv_ends[ri, : int(num_seqs)],
                    block_table=ssot_ref._host_bt[ri, : int(num_seqs), :p_act],
                    p_act=p_act,
                )
                packed_step = self._ensure_meta_packer().pack(
                    hv, self.plan, slot_indices=slot_indices, last_token_indices=last_token_indices, verify=(int(total_tokens) > int(num_seqs)),
                )
            elif phase == "prefill" and self._prefill_opts.host_meta_vectorized:
                token_ids, positions, step = _unpack_ssot_view_np(ssot_ref, view_or_tokens, int(total_tokens), int(num_seqs), num_blocks=self._runner.num_blocks, page_size=self._runner.page_size, jax_mod=jax)
            else:
                token_ids, positions, step = _unpack_ssot_view(ssot_ref, view_or_tokens, int(total_tokens), int(num_seqs), num_blocks=self._runner.num_blocks, page_size=self._runner.page_size, jax_mod=jax)
        else:
            token_ids = view_or_tokens
            if positions is None or step is None:
                raise ValueError("forward_device requires (token_ids, positions, step)")
        opt_sfx = self._phase_opt_suffix(phase)
        guard = ZeroRecompileGuard(jax, layer_exec=self._layer_exec, strict=True, label=f"glm53.{phase}") if self._guard_armed else None
        try:
            with guard if guard is not None else contextlib.nullcontext():
                self._ensure_phase_weights(phase)
                mesh = self._meshes.for_phase(phase)
                is_pf, p_ax, p_sz, _, _, _, _, _ = _phase_axes(self.plan, mesh, phase)
                self._ensure_pool_phase(phase)
                uses_cp = phase == "prefill" and p_sz > 1
                rep_s = spmd_mesh.make_sharding(mesh, ())
                tok_s = spmd_mesh.make_sharding(mesh, (p_ax, None) if p_sz > 1 else ())
                _put_h = lambda a, sh: spmd_mesh.put_host_array_to_global_sharding(jax, a, np.shape(a), sh)
                if packed_step is not None:
                    total = int(total_tokens or 0)
                    t_b, s_b, p_b = packed_step.t_b, packed_step.s_b, packed_step.p_b
                    ord_slots = list(packed_step.ord_slots)
                    dst_idx = None if packed_step.dst_idx is None else list(packed_step.dst_idx)
                    m0, m1 = packed_step.layout["meta"]
                    t0, t1 = packed_step.layout["tok_meta"]
                    meta_d = _put_h(packed_step.buf[m0:m1], rep_s)
                    tok_d = _put_h(packed_step.buf[t0:t1].reshape(t_b, 4), tok_s)
                else:
                    total, n_seq = int(step.total_tokens), int(step.num_seqs)
                    t_b, s_b, p_b = self.plan.bucket_decode_shape(n_seq, int(step.pages_per_seq)) if phase == "decode" else self.plan.bucket_prefill_shape(total, n_seq, int(step.pages_per_seq))
                    total_pages = int(self._runner.num_blocks[TAG_MLA_KV])
                    kv_lock = self._runner._kv_pool_lock if "_kv_pool_lock" in dir(self._runner) else None
                    with (contextlib.nullcontext() if kv_lock is None else kv_lock):
                        eff_step, ord_slots, seq_order, s_b, _ = resolve_dp_step_stateless(
                            self.plan, phase, step, s_b, total_pages, decode_buckets=self.plan.decode_buckets, slot_indices=slot_indices,
                        )
                        if phase == "decode" and total <= s_b:
                            t_b = max(t_b, s_b)
                    dst_idx = None
                    tok_meta_np: Any = None
                    if phase == "decode":
                        if p_sz <= 1:
                            if total > t_b:
                                t_v = self.plan.decode_verify_token_bucket(total, allow_raise=True)
                                assert t_v is not None
                                t_b = t_v
                        else:
                            t_v, tok_meta_np, dst_idx = pack_dp_verify_batch(eff_step, token_ids, positions, s_b, n_seq, p_sz, self.plan, slot_indices=ord_slots, seq_order=seq_order, orig_cu_q=step.cu_q_lens, allow_raise=True)
                            if t_v is not None: t_b = t_v
                    meta_d = _put_h(pack_step_meta(t_b, s_b, p_b, _slotted_step_for_pack(eff_step, ord_slots, s_b), token_ids, positions), rep_s)
                    if tok_meta_np is not None:
                        tok_arr = tok_meta_np
                    elif phase == "prefill" and self._prefill_opts.host_meta_vectorized:
                        tok_arr = _pack_tok_meta_np(token_ids, positions, eff_step, t_b, uses_cp=uses_cp, cp_size=p_sz, cp_zigzag=self.plan.cp_zigzag)
                    else:
                        tok_arr = _pack_tok_meta(token_ids, positions, eff_step, t_b, uses_cp=uses_cp, cp_size=p_sz, cp_zigzag=self.plan.cp_zigzag)
                    tok_d = _put_h(tok_arr, tok_s)
                has_aux = bool(capture_aux_hidden and self.aux_layers)
                use_fmap = future_map is not None
                need_unzig = is_pf and p_sz > 1 and self.plan.cp_zigzag
                last_only = bool(last_token_indices is not None and self.is_last_stage)
                jw_p, geom = self._jw_by_phase[phase], self.geometry
                lex, tk_a = self._layer_exec, self._ensure_topk_rows(t_b, phase=phase)
                emb_w = jw_p.embed if jw_p.embed is not None else _put_h(np.zeros((1, geom.hidden), np.float32), rep_s)
                fn_w = jw_p.final_norm if jw_p.final_norm is not None else _put_h(np.ones((geom.hidden,), np.float32), rep_s)
                lid_to_pos = {int(l): i for i, l in enumerate(self._backbone)}
                aux_pos = tuple(lid_to_pos[int(a)] for a in self.aux_layers if int(a) in lid_to_pos) if has_aux else ()
                _build_emb, _get_st, _set_st, _get_w, _build_grp, _build_fn = self._bucket_builders(phase, t_b, s_b, p_b, use_fmap=use_fmap, has_aux=has_aux, aux_raw_present=bool(has_aux and aux_pos), last_only=last_only)
                emb_key = ("embed", phase, t_b, self.is_first_stage, use_fmap, *opt_sfx)
                if self.is_first_stage:
                    fmap_d = (spmd_mesh.zero_copy_mesh_alias(future_map, mesh, ()) if sbind._is_jax_array(future_map) else _put_h(future_map, rep_s)) if use_fmap else None
                    emb_head: Tuple[Any, ...] = (tok_d, tk_a, fmap_d) if use_fmap else (tok_d, tk_a)
                else:
                    h_arr = np.zeros((t_b, int(geom.hidden)), np.float32)
                    c_arr = np.full((t_b, TOPK), -1, np.int32)
                    if dst_idx is not None:
                        h_arr[np.asarray(dst_idx, np.int32)] = _unwrap_wire(hidden_in, total, int(geom.hidden))
                        if stage_carry_in is not None:
                            c_arr[np.asarray(dst_idx, np.int32)] = _unwrap_wire(stage_carry_in, total, TOPK, as_i32=True)
                    else:
                        h_arr[:total] = _unwrap_wire(hidden_in, total, int(geom.hidden))
                        if stage_carry_in is not None:
                            c_arr[:total] = _unwrap_wire(stage_carry_in, total, TOPK, as_i32=True)
                    if uses_cp and self.plan.cp_zigzag:
                        h_arr = spmd_mesh.cp_shard_sequence(h_arr, p_sz, seq_axis=0, zigzag=True)
                        c_arr = spmd_mesh.cp_shard_sequence(c_arr, p_sz, seq_axis=0, zigzag=True)
                    emb_head = (_put_h(h_arr, tok_s), _put_h(c_arr, tok_s))
                lex.get_or_build(emb_key, _build_emb)
                x, tk_b = lex.call_executable(emb_key, (*emb_head, emb_w), aot_head=emb_head, aot_stable=emb_w, aot_tail=())
                bkey = (t_b, s_b, p_b)
                t0 = time.perf_counter()
                mg_key: DecodeGraphKey = (phase, t_b, s_b, p_b, has_aux, use_fmap)
                step_key = (*mg_key, *opt_sfx)
                is_new = step_key not in self._jitted
                if phase == "decode" and self._decode_tuning.megagraph and self._megagraph.has_key(mg_key):
                    st_in = tuple(_get_st(g) for g in self._layer_groups)
                    w_in = tuple(_get_w(g) for g in self._layer_groups)
                    (x, tk_b), st_out, aux_raw = self._megagraph.run_with_aux(mg_key, (x, tk_b), st_in, w_in, meta_d, tok_d)
                    for g, so in zip(self._layer_groups, st_out):
                        _set_st(g, so)
                else:
                    grp_phase = ("layer_prefill_apg3" if phase == "prefill" else f"layer_{phase}")
                    (x, tk_b), aux_map = lex.run_groups((x, tk_b), self._layer_groups, phase=grp_phase, bucket_key=((*bkey, *opt_sfx) if opt_sfx else bkey), get_group_weights=_get_w, get_group_state=_get_st, set_group_state=_set_st, build_group_fn=_build_grp, shared_args=(meta_d, tok_d), donate_argnums=(1,), aux_layers=aux_pos, state_lock=_GroupIoLock(self._layer_groups, self._backbone))
                    aux_raw = None
                    if has_aux and aux_pos:
                        av = aux_map[aux_pos[0]]
                        aux_raw = av[0] if type(av) is tuple else av
                fn_key = ("final_norm", phase, t_b, self.is_last_stage, has_aux, aux_raw is not None, need_unzig, last_only, int(s_b) if last_only else 0, *opt_sfx)
                fn_head: Tuple[Any, ...] = (x, tk_b, aux_raw) if (aux_raw is not None) else (x, tk_b)
                lt_d = None
                if last_only and last_token_indices is not None:
                    if packed_step is not None:
                        l0, l1 = packed_step.layout["last_tok"]
                        lt_d = _put_h(packed_step.buf[l0:l1], rep_s)
                    else:
                        lt_np = np.full((s_b,), -1, np.int32)
                        raw_lt = [dst_idx[int(ix)] for ix in last_token_indices] if dst_idx is not None else list(last_token_indices)
                        src_lt = np.asarray(raw_lt, np.int32).reshape(-1)[:s_b]
                        lt_np[: len(src_lt)] = src_lt
                        lt_d = _put_h(lt_np, rep_s)
                lex.get_or_build(fn_key, _build_fn)
                fn_args_d: Tuple[Any, ...] = (*fn_head, fn_w, lt_d) if last_only else (*fn_head, fn_w)
                f_outs = lex.call_executable(fn_key, fn_args_d, aot_head=fn_head, aot_stable=fn_w, aot_tail=((lt_d,) if last_only else ()))
                self._jitted[step_key] = True
                if is_new and self._use_tpu:
                    print(f"[glm53_spmd] first-call key={step_key} elapsed={time.perf_counter() - t0:.2f}s", flush=True)
            h_dev, aux_dev, carry_dev = f_outs[0], (f_outs[2] if has_aux else None), (f_outs[-1] if not self.is_last_stage else None)
            probe, tk_out = f_outs[1], f_outs[-1]
            if aux_dev is not None and int(aux_dev.shape[-1]) != int(geom.hidden): raise ValueError(f"aux_hidden_states width {int(aux_dev.shape[-1])} != hidden {int(geom.hidden)}; pin aux_hidden_layer_ids to a single layer")
            self._runner.topk_buffer.replace(tk_out)
            if dst_idx is not None:
                gather_pad = np.zeros((t_b,), np.int32)
                gather_pad[: len(dst_idx)] = np.asarray(dst_idx, np.int32)
                g_ix = _put_h(gather_pad, rep_s)
                if not last_only:
                    h_dev = lex.run_stage(("dp_gather_h", t_b, str(h_dev.dtype)), lambda: _gather_ix_fn, (h_dev, g_ix), out_shardings=rep_s)
                if aux_dev is not None: aux_dev = lex.run_stage(("dp_gather_h", t_b, str(aux_dev.dtype)), lambda: _gather_ix_fn, (aux_dev, g_ix), out_shardings=rep_s)
                if carry_dev is not None: carry_dev = lex.run_stage(("dp_gather_h", t_b, str(carry_dev.dtype)), lambda: _gather_ix_fn, (carry_dev, g_ix), out_shardings=rep_s)
            return h_dev, aux_dev, carry_dev, probe
        finally:
            if guard is not None: self._last_guard_report = guard.report

    def forward(
        self,
        view_or_tokens: Any,
        positions: Optional[Sequence[int]] = None,
        step: Optional[DsaStepMeta] = None,
        *,
        total_tokens: Optional[int] = None,
        num_seqs: Optional[int] = None,
        mode: str = "prefill",
        capture_aux_hidden: bool = False,
        future_map: Any = None,
        hidden_in: Any = None,
        stage_carry_in: Any = None,
        slot_indices: Optional[Sequence[int]] = None,
        last_token_inputs: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        is_view = type(view_or_tokens) is DeviceBlockTableView
        total = int(total_tokens) if is_view else int(step.total_tokens)
        l_idx = batch_meta.last_token_indices(last_token_inputs, total) if (last_token_inputs is not None and self.is_last_stage) else None
        h_dev, aux_dev, carry_dev, probe = self.forward_device(view_or_tokens, positions, step, total_tokens=total_tokens, num_seqs=num_seqs, mode=mode, capture_aux_hidden=capture_aux_hidden, future_map=future_map, hidden_in=hidden_in, stage_carry_in=stage_carry_in, slot_indices=slot_indices, last_token_indices=l_idx)
        keep_rows = len(l_idx) if l_idx is not None else total
        h_wire, ok = fetch_wire_and_probe(h_dev, probe, keep_rows, None)
        if not ok: raise ValueError("Non-finite hidden_states produced in Glm53SpmdTrunkController")
        jax = sbind.require_worker_jax()[0]
        return {"hidden_states": h_wire, **({"aux_hidden_states": bf16_wire.hidden_to_wire(spmd_mesh.to_host_np(jax, aux_dev), keep_rows)} if aux_dev is not None else {}), **({"stage_carry": _i32_wire(carry_dev, total)} if carry_dev is not None else {})}

    def state(self) -> Dict[str, Any]:
        return {"enabled": True, "face": FORWARD_FACE_JAX_TRUNK, "controller": "spmd", "parity": self.parity, "k_scale": self.k_scale, "k_scale_policy": self.k_scale_policy, "spmd": self.plan.summary(), "buckets": {"decode": list(self.plan.decode_buckets), "prefill": list(self.plan.prefill_token_buckets)}, "compiled_keys": [list(k) for k in sorted(self._jitted.keys(), key=str)], "compile_guard": {"armed": bool(self._guard_armed), "assert_no_runtime_compile": bool(self.plan.assert_no_runtime_compile), "last_detail": self._last_guard_report.detail if self._last_guard_report is not None else None}, **({"layer_compile": self._layer_exec.stats()} if self._layer_exec is not None else {}), **({"aot_dispatch": self._aot.stats()} if self._aot is not None else {})}


def run_stage_rotate_forward(
    runner: Any,
    view_or_tokens: Any,
    positions: Optional[Sequence[int]] = None,
    step: Optional[DsaStepMeta] = None,
    *,
    total_tokens: Optional[int] = None,
    num_seqs: Optional[int] = None,
    hidden_in: Any = None,
    stage_carry_in: Any = None,
    capture_aux_hidden: bool = False,
    last_token_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    import numpy as np

    jax, _, jnp = sbind.require_worker_jax()
    geom, lp, use_tpu = runner.geometry, runner.layer_plan, (str(jax.default_backend()) == "tpu")
    dsa = Glm53DsaKernels(resolve_dsa_block_config(runner.config), topk=TOPK, kv_lora=geom.kv_lora, rope_dim=geom.rope) if use_tpu else _PureJaxStageDsa(geom)
    is_view = type(view_or_tokens) is DeviceBlockTableView
    if is_view:
        if total_tokens is None or num_seqs is None:
            raise ValueError("run_stage_rotate_forward with DeviceBlockTableView requires total_tokens and num_seqs")
        total, n_seq, pps = int(total_tokens), int(num_seqs), int(view_or_tokens.block_table_d.shape[1])
    else:
        if positions is None or step is None:
            raise ValueError("run_stage_rotate_forward requires (token_ids, positions, step)")
        total, n_seq, pps = int(step.total_tokens), int(step.num_seqs), int(step.pages_per_seq)
    k_scale = float(runner.config[K_SCALE_CONFIG_KEY] if K_SCALE_CONFIG_KEY in runner.config else 1.0)
    parity = bool(runner.config[PARITY_CONFIG_KEY] if PARITY_CONFIG_KEY in runner.config else True)
    aux_layers, devs = resolve_aux_capture_layers(runner.config, lp, is_last_stage=lp.stage_last), runner._layer_device_map
    lex = runner._layer_exec = runner._layer_exec or layer_compile.CompiledLayerExecutor(jax=jax, label="glm53_rotate")
    backbone = tuple(lp.backbone_layers())
    if lp.stage_first:
        tok_arg = view_or_tokens.token_ids_d[:total] if is_view else np.asarray(view_or_tokens[:total], np.int32)
        x, topk_b = lex.run_stage(("rot_embed", total), lambda: (lambda ew, ti: (norms.pin_bf16(ew[ti], parity and not use_tpu), jnp.full((total, TOPK), -1, jnp.int32))), (runner._stage_top.embed, tok_arg))
    else:
        h_in_np, c_in_np = _unwrap_wire(hidden_in, total, geom.hidden), (_unwrap_wire(stage_carry_in, total, TOPK, as_i32=True) if stage_carry_in is not None else np.full((total, TOPK), -1, np.int32))
        x, topk_b = lex.run_stage(("rot_h_in", total), lambda: (lambda hi, ci: (hi.astype(jnp.bfloat16 if use_tpu else jnp.float32), ci)), (h_in_np, c_in_np))
    if is_view:
        pos_src = view_or_tokens.positions_d[0] if len(view_or_tokens.positions_d.shape) == 2 else view_or_tokens.positions_d
        tok_pos_h, seq_ids, tok_val_h = pos_src[:total], view_or_tokens.tok_seq_id_d[:total], np.ones((total,), np.bool_)
        ql_h = np.asarray(spmd_mesh.to_host_np(jax, view_or_tokens.q_lens_d[:n_seq]), np.int32)
        dist_h = np.asarray([int(np.sum(ql_h == 1)), n_seq, n_seq], np.int32)
        rot_meta: Tuple[Any, ...] = (view_or_tokens.kv_ends_d[:n_seq], view_or_tokens.q_lens_d[:n_seq], view_or_tokens.cu_q_d[: n_seq + 1], view_or_tokens.block_table_d[:n_seq].reshape(-1), dist_h)
    else:
        assert step is not None and positions is not None
        cu, seq_ids = np.asarray(step.cu_q_lens, np.int32), np.zeros((total,), np.int32)
        for s in range(n_seq): seq_ids[int(cu[s]) : int(cu[s + 1])] = s
        tok_pos_h, tok_val_h = np.asarray(positions[:total], np.int32), np.ones((total,), np.bool_)
        rot_meta = (np.asarray(step.seq_lens, np.int32), np.asarray(step.q_lens, np.int32), cu, np.asarray(step.page_indices, np.int32), np.asarray(step.distribution, np.int32))
    aux_dev, bkey, dev_shared = None, (total, n_seq, pps), {}
    groups = layer_compile.plan_layer_groups(tuple((bool(lp.is_moe(l)), bool(lp.is_full_indexer(l))) for l in backbone), max_cycle_period=1)
    def _build_rot(grp: layer_compile.LayerGroupSpec) -> Callable[..., Any]:
        is_m, hi = grp.sig[0]
        def _rf(h_c: Tuple[Any, Any], st: Tuple[Any, ...], lw: Glm53LayerJaxWeights, *sa: Any) -> Tuple[Tuple[Any, Any], Tuple[Any, ...]]:
            nx, nmn, nmr, nip, ntk = run_layer_core(h_c[0], lw, (lw.indexer if hi else None), st[0], st[1], (st[2] if hi else None), h_c[1], has_idx=hi, is_moe=is_m, eval_ep_moe_fn=eval_ep_moe, geom=geom, dsa=dsa, tok_pos=sa[0], tok_seq=sa[1], tok_valid=sa[2], seq_lens=sa[3], q_lens=sa[4], cu_q_lens=sa[5], page_indices=sa[6], dist=sa[7], s_b=n_seq, p_b=pps, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=False, tp_axis=None, tp_size=1, ep_axis=None, ep_size=1, p_axis=None, p_size=1, kv_axis=None, ppr=0, cp_method="allgather")
            return (nx, ntk), ((nmn, nmr, nip) if hi else (nmn, nmr))
        return _rf
    for grp in groups:
        lid = backbone[grp.layer_indices[0]]
        d, hi = (devs[lid] if lid in devs else None), grp.sig[0][1]
        if d not in dev_shared:
            dev_shared[d] = tuple((jax.device_put(a, d) if d is not None else jnp.asarray(a)) for a in (tok_pos_h, seq_ids, tok_val_h, *rot_meta))
        carry_in = (jax.device_put(x, d) if d is not None else x, jax.device_put(topk_b, d) if d is not None else topk_b)
        def _set_rot(_g: Any, st: Tuple[Any, ...], _l: int = lid, _hi: bool = hi) -> None:
            runner.kv_pools.replace_mla(_l, st[0], st[1])
            if _hi: runner.kv_pools.replace_indexer(_l, st[2])
        (x, topk_b), _ = lex.run_groups(carry_in, (grp,), phase="rot_layer", bucket_key=bkey, get_group_weights=lambda _g, _l=lid: runner._stage_layers[_l], get_group_state=lambda _g, _l=lid, _hi=hi: ((*runner.kv_pools.mla_pair(_l), runner.kv_pools.indexer_row(_l)) if _hi else runner.kv_pools.mla_pair(_l)), set_group_state=_set_rot, build_group_fn=_build_rot, shared_args=dev_shared[d], donate_argnums=(1,))
        if capture_aux_hidden and lid in aux_layers: aux_dev = x
    if lp.stage_last:
        fn = runner._stage_top.final_norm
        x = lex.run_stage(("rot_final", total), lambda: (lambda xi, fw: norms.rms_norm(xi, fw, geom.rms_norm_eps, pin=parity)), (jax.device_put(x, next(iter(fn.devices()))) if len(fn.devices()) == 1 else x, fn))
    out_rows = total
    if lp.stage_last and not capture_aux_hidden and last_token_indices is not None:
        idx_arr = np.asarray(list(last_token_indices), dtype=np.int32)
        x, out_rows = (x[idx_arr] if int(idx_arr.size) > 0 else x[:0]), int(idx_arr.size)
    return {"hidden_states": bf16_wire.jax_to_wire(x, rows=out_rows), **({"aux_hidden_states": bf16_wire.jax_to_wire(aux_dev, rows=total)} if aux_dev is not None else {}), **({"stage_carry": _i32_wire(topk_b, total)} if not lp.stage_last else {})}


def attach_spmd_controller(runner: Any, jcfg: Any) -> Glm53SpmdTrunkController:
    try:
        vis: Optional[int] = len(spmd_mesh.select_worker_devices(sbind.require_worker_jax()[0].devices(), runner.config))
    except ImportError:
        vis = None
    return Glm53SpmdTrunkController(runner, jcfg, resolve_glm53_spmd_plan(runner.config, runner.geometry, visible_devices=vis))
