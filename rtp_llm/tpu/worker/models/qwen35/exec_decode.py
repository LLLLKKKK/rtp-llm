# -*- coding: utf-8 -*-
"""Qwen3.5 per-group compiled SPMD executor (SSOT-backed decode/verify/prefill & precompilation)."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import MODE_PREFILL
from rtp_llm.tpu.worker.core.fixed_block_table import FixedBlockTableSSOT
from rtp_llm.tpu.worker.core.prefill_contract import PrefillWarmupPlan, RuntimeCompileError
from rtp_llm.tpu.worker.models.qwen35.batching import (
    SpmdForwardOutput,
    _gather_bucketed_jax,
    decode_bucket_of,
    permute_mixed_inputs,
    permute_mrope_positions,
    resolve_decode_buckets,
    resolve_linear_slots_fallback,
    resolve_mixed_batch_plan,
    unpermute_mixed_output,
)
from rtp_llm.tpu.worker.models.qwen35.config import (
    LAYER_FULL,
    LAYER_LINEAR,
    _m,
    local_qwen35_config,
    mrope_cos_sin_device,
    resolve_qwen35_prefill_contract,
    rope_cos_sin_device,
)
from rtp_llm.tpu.worker.models.qwen35.exec_prefill import (
    _dense_dot,
    _merge_replicated_u16,
    _run_dp_verify_layer,
    _run_transformer_layer,
    forward_split_by_s_max,
    run_prefill_step,
)
from rtp_llm.tpu.worker.models.qwen35.pools import FullAttnKvCache, GdnStatePool, build_gdn_state_pool
from rtp_llm.tpu.worker.models.qwen35.warmup_plan import run_qwen35_precompile_plan
from rtp_llm.tpu.worker.models.qwen35.weights import Qwen35LayerWeights, SpmdStageWeights, _ep_axis_for
from rtp_llm.tpu.worker.modules.base import multimodal as mod_mm, norms as mod_norms
from rtp_llm.tpu.worker.runtime import (
    aot_compile as rt_aot,
    batch_meta as rt_meta,
    layer_compile as rt_lc,
    pd_wire as rt_pd,
    spmd_mesh as rt_mesh,
)
from rtp_llm.tpu.worker.runtime.spmd_runner import SpmdPlanSpec, SpmdStepExecutor
from rtp_llm.tpu.worker.weights import spec_bind as w_sb


def _merge_replicated_f32(lax: Any, jnp: Any, po: Any, pn: Any, axis: str) -> Any:
    if int(po.size) == 0:
        return pn
    uo = lax.bitcast_convert_type(po, jnp.int32)
    un = lax.bitcast_convert_type(pn, jnp.int32)
    return lax.bitcast_convert_type(uo ^ lax.psum(uo ^ un, axis), po.dtype)


class Qwen35SpmdExecutor:
    def __init__(
        self,
        weights: SpmdStageWeights,
        kv_pool: FullAttnKvCache,
        gmm_fn: Any = None,
        *,
        gdn_pool: Optional[GdnStatePool] = None,
        state_slots: Optional[int] = None,
        gmm_rhs_pre: bool = False,
        cfg_map: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.w = weights
        self.kv = kv_pool
        self.ssot: FixedBlockTableSSOT = kv_pool.ssot
        self.p_max = self.pages_per_seq = int(kv_pool.p_max)
        self.s_max = int(self.ssot.spec.s_max)
        self.t_max = int(self.ssot.spec.t_max)
        self.cfg = weights.cfg
        self.mode_cfg = weights.mode_cfg
        self.stage = weights.stage
        self.stage_devices = weights.stage_devices
        self.gmm_fn = gmm_fn
        self.gmm_rhs_pre = bool(gmm_rhs_pre)
        owned = self.stage.loaded_layers()
        self.stage_gdn_layers = tuple(i for i in owned if self.cfg.layer_kind(i) == LAYER_LINEAR)
        self.stage_full_attn_layers = tuple(i for i in owned if self.cfg.layer_kind(i) == LAYER_FULL)
        self._p_gdn = len(self.stage_gdn_layers)
        self._p_full = len(self.stage_full_attn_layers)
        self.primary_device = self.stage_devices[0]
        self.tp_size = max(1, int(self.mode_cfg.prefill_tp_size), int(self.mode_cfg.decode_tp_size))
        self.local_cfg = local_qwen35_config(self.cfg, self.tp_size)
        self._reuse_cache = bool(rt_meta.resolve_flag(cfg_map, "reuse_cache", default=False).value)
        w_sb.require_worker_jax()
        if gdn_pool is not None:
            self.gdn_pool = gdn_pool
        else:
            nsl = int(state_slots) if state_slots is not None else 64
            self.gdn_pool = build_gdn_state_pool(
                self.cfg, nsl, self.stage_gdn_layers, weights, s_max=self.s_max, t_max=self.t_max
            )
        self.prefill_contract = resolve_qwen35_prefill_contract(
            self.cfg,
            cfg_map,
            pages_per_rank=kv_pool.num_blocks,
            page_tokens=kv_pool.page_tokens,
            cp_size=self.mode_cfg.prefill_cp_size,
            tp_size=self.tp_size,
            gdn_slots=self.gdn_pool.num_slots,
            kv_num_blocks=kv_pool.num_blocks,
        )
        self._pd_role = str(_m(cfg_map, "pd_role") or "").strip().lower()
        self._warmup_capture_aux = bool(
            _m(cfg_map, "warmup_capture_aux", False)
            or _m(cfg_map, "capture_aux_hidden", False)
            or self.cfg.mtp_num_hidden_layers > 0
            or int(_m(cfg_map, "gen_num_per_cycle") or 1) > 1
            or int(_m(cfg_map, "num_nextn_predict_layers") or 0) > 0
            or _m(cfg_map, "mtp_num_blocks") is not None
        )
        self._warmup_verify_rw = max(
            1,
            int(_m(cfg_map, "gen_num_per_cycle") or 1),
            int(_m(cfg_map, "num_nextn_predict_layers") or 0) + 1,
            self.cfg.mtp_num_hidden_layers + 1,
        )
        self._warmed_verify_qs: Tuple[int, ...] = ()
        self._gdn_verify_w = 5
        self._gdn_conv_hist: Optional[List[Any]] = None
        self._gdn_rec_hist: Optional[List[Any]] = None
        self._gdn_slot_hist_base: Dict[int, int] = {}
        self._gdn_slot_kv_len: Dict[int, int] = {}
        self._prefill_buckets = self.prefill_contract.q_buckets
        dec_b = resolve_decode_buckets(cfg_map, dp_size=self.mode_cfg.decode_dp_size)
        self._s_max = self._prefill_seq_cap = int(self.prefill_contract.s_max)
        self._prefill_guard_armed = False
        self._zero_mm_cache: Dict[int, Tuple[Any, Any]] = {}
        self.spmd_plan = SpmdPlanSpec(
            replace(self.mode_cfg, pp_size=1, pp_rank=0),
            (self.stage.layer_start, self.stage.layer_end),
            self.stage.is_first_stage,
            self.stage.is_last_stage,
            self._prefill_buckets,
            dec_b,
        )
        self.step_exec = SpmdStepExecutor(self.spmd_plan, cfg_map, devices=self.stage_devices)
        self.step_exec.prefill_mesh = weights.prefill_mesh
        self.step_exec.decode_mesh = weights.decode_mesh
        self._aot = self.step_exec.aot
        self.precompile_workers = rt_aot.precompile_workers_from(cfg_map)
        self._layer_exec = self.layer_exec = rt_lc.CompiledLayerExecutor(aot_dispatcher=self._aot, label="qwen35")
        self._layer_sigs = tuple((self.cfg.layer_kind(i), self.cfg.is_moe_layer(i)) for i in owned)
        self._layer_groups = rt_lc.plan_layer_groups(self._layer_sigs)
        self._gdn_idx, self._full_idx, gi, fi = [], [], 0, 0
        for i in owned:
            is_gdn = self.cfg.layer_kind(i) == LAYER_LINEAR
            self._gdn_idx.append(gi if is_gdn else -1)
            self._full_idx.append(-1 if is_gdn else fi)
            gi += int(is_gdn)
            fi += int(not is_gdn)
        self._prefill_step_keys: set = set()
        self._decode_step_keys: set = set()
        self.compiled_prefill_keys: List[Any] = []
        self.compiled_decode_keys: List[Any] = []
        self.warmed_prefill_buckets: List[int] = []
        self.warmed_decode_buckets: List[int] = []
        self._rep_pre = rt_mesh.make_sharding(weights.prefill_mesh, ())
        self._rep_dec = rt_mesh.make_sharding(weights.decode_mesh, ())

    def ensure_verify_hist(self) -> Tuple[List[Any], List[Any]]:
        if self._p_gdn <= 0:
            return [], []
        if self._gdn_conv_hist is not None and self._gdn_rec_hist is not None:
            return self._gdn_conv_hist, self._gdn_rec_hist
        _, _, jnp = w_sb.require_worker_jax()
        mesh = self.w.decode_mesh
        tp_ax = "tp" if (self.tp_size > 1 and "tp" in mesh.axis_names) else None
        ch_sp = () if tp_ax is None else (None, None, tp_ax, None)
        rh_sp = () if tp_ax is None else (None, None, tp_ax, None, None)
        cdim, km1 = self.cfg.gdn_conv_dim, max(0, self.cfg.linear_conv_kernel_dim - 1)
        nv, dk, dv = self.cfg.linear_num_value_heads, self.cfg.linear_key_head_dim, self.cfg.linear_value_head_dim
        ns, vw = int(self.gdn_pool.num_slots), int(self._gdn_verify_w)
        self._gdn_conv_hist = [
            rt_mesh.shard_array(jnp.zeros((ns, vw, cdim, km1), jnp.float32), mesh, ch_sp) for _ in range(self._p_gdn)
        ]
        self._gdn_rec_hist = [
            rt_mesh.shard_array(jnp.zeros((ns, vw, nv, dk, dv), jnp.float32), mesh, rh_sp) for _ in range(self._p_gdn)
        ]
        return self._gdn_conv_hist, self._gdn_rec_hist

    def prefill_seq_cap_for(self, n_r: int) -> int:
        del n_r
        return int(self._s_max)

    def zero_mm_buffers(self, tb: int, tok_sh: Any, pos_sh: Any) -> Tuple[Any, Any]:
        key = int(tb)
        if key in self._zero_mm_cache:
            return self._zero_mm_cache[key]
        jax, _, jnp = w_sb.require_worker_jax()
        mm_emb = jax.device_put(jnp.zeros((int(tb), int(self.cfg.hidden_size)), jnp.bfloat16), tok_sh)
        mm_mask = jax.device_put(jnp.zeros((int(tb),), jnp.bool_), pos_sh)
        pair = (mm_emb, mm_mask)
        if len(self._zero_mm_cache) < 16:
            self._zero_mm_cache[key] = pair
        return pair

    def _check_prefill_runtime_compile(self, key: Any) -> None:
        if self._prefill_guard_armed and key not in self._layer_exec._jitted:
            raise RuntimeCompileError(
                f"Unexpected runtime prefill compile after warmup for key={key!r} (warmed={len(self._layer_exec._jitted)})"
            )

    @property
    def _prefill_jitted(self) -> Dict[Any, Any]:
        return {k: v for k, v in self._layer_exec._jitted.items() if k[0] == "prefill"}

    @property
    def _decode_jitted(self) -> Dict[Any, Any]:
        return {k: v for k, v in self._layer_exec._jitted.items() if k[0] in ("decode", "decode_v")}

    def _dec_sharding(self) -> Tuple[Any, int, Optional[str], Any, Any]:
        mesh = self.w.decode_mesh
        dp_s = max(1, int(self.mode_cfg.decode_dp_size))
        dax = "dp" if (dp_s > 1 and "dp" in mesh.axis_names) else None
        return mesh, dp_s, dax, rt_mesh.make_sharding(mesh, (dax,) if dax else ()), rt_mesh.make_sharding(mesh, (dax, None) if dax else ())

    def _mesh_axes(
        self, is_prefill: bool
    ) -> Tuple[Any, Optional[str], Optional[str], Optional[str], int, int, Any, int, Optional[str]]:
        mesh = self.w.prefill_mesh if is_prefill else self.w.decode_mesh
        cp_ax = "cp" if (is_prefill and "cp" in mesh.axis_names and mesh.shape["cp"] > 1) else None
        dp_ax = "dp" if ((not is_prefill) and "dp" in mesh.axis_names and mesh.shape["dp"] > 1) else None
        tp_ax = "tp" if ("tp" in mesh.axis_names and mesh.shape["tp"] > 1) else None
        cp_sz = mesh.shape[cp_ax] if cp_ax else 1
        tp_sz = mesh.shape[tp_ax] if tp_ax else 1
        ep_sz = max(1, int(self.mode_cfg.prefill_ep_size if is_prefill else self.mode_cfg.decode_ep_size))
        return mesh, cp_ax, dp_ax, tp_ax, cp_sz, tp_sz, _ep_axis_for(mesh, ep_sz), ep_sz, (cp_ax if is_prefill else dp_ax)

    def _record_bucket_key(self, is_prefill: bool, bkey: Any) -> None:
        seen, lst = (self._prefill_step_keys, self.compiled_prefill_keys) if is_prefill else (self._decode_step_keys, self.compiled_decode_keys)
        if bkey not in seen:
            seen.add(bkey)
            lst.append(bkey)

    def _get_embed_fn(self, *, is_prefill: bool, tb: int, stage_entry: bool, has_mrope: bool = False) -> Tuple[Any, Any]:
        if is_prefill:
            key: Tuple[Any, ...] = ("prefill", "embed", tb, stage_entry, self._p_full > 0)
            self._check_prefill_runtime_compile(key)
        else:
            key = ("decode", "embed", tb, stage_entry, bool(has_mrope), self._p_full > 0)

        def _build() -> Any:
            jax, _, jnp = w_sb.require_worker_jax()
            from jax.sharding import PartitionSpec as P

            mesh, _, _, _, _, _, _, _, tok_ax = self._mesh_axes(is_prefill)
            rep_sp = P()
            tok_sp = P(tok_ax, None) if tok_ax else P()
            ent_sp = P(tok_ax, None) if (stage_entry and tok_ax) else (P(tok_ax) if tok_ax else rep_sp)
            need_rope = self._p_full > 0
            pos_3d = is_prefill or bool(has_mrope)
            pos_sp = ((P(None, tok_ax) if pos_3d else P(tok_ax)) if tok_ax else rep_sp) if need_rope else None
            pf, theta, sec, hd = self.cfg.partial_rotary_factor, self.cfg.rope_theta, self.cfg.mrope_section, self.cfg.head_dim
            cos_sp = (P(tok_ax, None) if tok_ax else rep_sp) if need_rope else None
            if is_prefill and not stage_entry:
                mask_sp = P(tok_ax) if tok_ax else rep_sp

                def _body_mm(entry: Any, pos_a: Any, mm_emb: Any, mm_mask: Any, emb: Any) -> Any:
                    x = jnp.where(mm_mask[:, None], mm_emb.astype(jnp.bfloat16), emb[entry].astype(jnp.bfloat16))
                    if not need_rope:
                        return x, None, None
                    return (x, *mrope_cos_sin_device(pos_a, hd, pf, theta, sec, jnp))

                return rt_mesh.shard_map_compat(
                    jax, _body_mm, mesh=mesh, in_specs=(ent_sp, pos_sp, tok_sp, mask_sp, rep_sp), out_specs=(tok_sp, cos_sp, cos_sp)
                )

            def _body(entry: Any, pos_a: Any, emb: Any) -> Any:
                x = entry.astype(jnp.bfloat16) if stage_entry else emb[entry].astype(jnp.bfloat16)
                if not need_rope:
                    return x, None, None
                cos, sin = mrope_cos_sin_device(pos_a, hd, pf, theta, sec, jnp) if pos_3d else rope_cos_sin_device(pos_a, hd, pf, theta, jnp)
                return x, cos, sin

            return rt_mesh.shard_map_compat(
                jax, _body, mesh=mesh, in_specs=(ent_sp, pos_sp, None if stage_entry else rep_sp), out_specs=(tok_sp, cos_sp, cos_sp)
            )

        return key, self._layer_exec.get_or_build(key, _build)

    def _get_group_fn(
        self,
        sig: Tuple[Tuple[str, bool], ...],
        *,
        is_prefill: bool,
        tb: int,
        sb: int,
        sample_weights: Tuple[Qwen35LayerWeights, ...],
        q_len: int = 1,
        use_hist: bool = False,
    ) -> Tuple[Any, Any]:
        q_v = 1 if is_prefill else max(1, int(q_len))
        vh = (not is_prefill) and bool(use_hist) and self._p_gdn > 0
        if is_prefill:
            key: Any = ("prefill", sig, tb, sb)
            self._check_prefill_runtime_compile(key)
        elif q_v == 1 and not vh:
            key = ("decode", sig, tb, sb)
        else:
            key = ("decode_v", sig, tb, sb, q_v, vh)

        def _build() -> Any:
            jax, lax, jnp = w_sb.require_worker_jax()
            from jax.sharding import NamedSharding, PartitionSpec as P

            mesh, cp_ax, dp_ax, tp_ax, cp_sz, tp_sz, ep_ax, ep_sz, tok_ax = self._mesh_axes(is_prefill)
            dp_sz = mesh.shape[dp_ax] if dp_ax else 1
            rep_sp, tok_sp = P(), (P(tok_ax, None) if tok_ax else P())
            sm_scale = float(self.cfg.head_dim) ** -0.5
            c_sp = rep_sp if tp_ax is None else P(None, tp_ax, None)
            r_sp = rep_sp if tp_ax is None else P(None, tp_ax, None, None)
            ch_sp = rep_sp if tp_ax is None else P(None, None, tp_ax, None)
            rh_sp = rep_sp if tp_ax is None else P(None, None, tp_ax, None, None)
            kv_raw = self.kv.prefill_spec if is_prefill else self.kv.decode_spec
            kv_sp = rep_sp if (kv_raw is None or all(s is None for s in kv_raw)) else kv_raw
            gdn_sp = (c_sp, r_sp, ch_sp, rh_sp) if vh else (c_sp, r_sp)
            st_sp = tuple((gdn_sp if k == LAYER_LINEAR else kv_sp) for k, _ in sig)
            w_sp = jax.tree_util.tree_map(
                lambda a: (a.sharding.spec if type(a.sharding) is NamedSharding else rep_sp) if (rt_pd.is_jax_array(a) and a.ndim > 0) else rep_sp,
                sample_weights,
            )
            cos_sp = (P(tok_ax, None) if tok_ax else rep_sp) if self._p_full > 0 else None
            if is_prefill:
                cp_s1 = P(cp_ax) if cp_ax else rep_sp
                meta_sp: Any = (cos_sp, cos_sp, rep_sp, rep_sp, rep_sp, rep_sp, rep_sp, rep_sp, cp_s1, rep_sp)
            else:
                dp_s1 = P(dp_ax) if dp_ax else rep_sp
                dp_s2 = (P(dp_ax, None) if dp_ax else rep_sp) if self._p_full > 0 else None
                meta_sp = (
                    cos_sp, cos_sp, dp_s1 if self._p_full > 0 else None, dp_s2, dp_s1, dp_s1, dp_s1,
                    *((dp_s1,) if vh else ()), *((dp_s1,) if q_v > 1 else ()),
                )

            def _body(x: Any, grp_state: Any, grp_w: Any, meta: Any) -> Tuple[Any, Any]:
                i32 = jnp.int32
                rb_a = cu_q_a = None
                if is_prefill:
                    cos, sin, sl_a, cu_a, bt_a, act_a, lin_a, fr_a, sid_a, n_dec = meta
                    t_loc = int(x.shape[0])
                    g_off = (lax.axis_index(cp_ax) * i32(t_loc)) if (cp_ax is not None and cp_sz > 1) else i32(0)
                    tok_idx = g_off + jnp.arange(t_loc, dtype=i32)
                    val_a = tok_idx < cu_a[sb]
                    st_a = val_a & jnp.any(tok_idx[:, None] == cu_a[:sb][None, :], axis=1)
                    nr: Any = jnp.sum(act_a.astype(i32))
                else:
                    cos, sin, sl_a, bt_a, act_a, lin_a, fr_a = meta[:7]
                    idx_m = 7
                    if vh:
                        rb_a = meta[idx_m]
                        idx_m += 1
                    if q_v > 1:
                        cu_q_a = meta[idx_m]
                    val_a, cu_a, st_a, sid_a, nr, n_dec = act_a, None, None, None, 0, 0
                out_st = []
                for j, (kind, is_moe) in enumerate(sig):
                    lw = grp_w[j]
                    if kind == LAYER_LINEAR and (not is_prefill) and q_v > 1:
                        c_l, r_l = grp_state[j][:2]
                        ch_l, rh_l = grp_state[j][2:4] if vh else (None, None)
                        nsl = int(c_l.shape[0])
                        safe_sl = jnp.clip(lin_a, 0, max(0, nsl - 1))
                        cont_ok = act_a & (~fr_a) & (lin_a > 0)
                        if vh and ch_l is not None and rh_l is not None:
                            vw = int(ch_l.shape[1])
                            rb_c = jnp.clip(rb_a, 0, max(0, vw - 1))
                            c_pick = jnp.where((rb_a >= 0)[:, None, None], ch_l[safe_sl, rb_c], c_l[safe_sl])
                            r_pick = jnp.where((rb_a >= 0)[:, None, None, None], rh_l[safe_sl, rb_c], r_l[safe_sl])
                        else:
                            vw, c_pick, r_pick = 0, c_l[safe_sl], r_l[safe_sl]
                        c_in = jnp.where(cont_ok[:, None, None], c_pick, jnp.zeros_like(c_pick))
                        r_in = jnp.where(cont_ok[:, None, None, None], r_pick, jnp.zeros_like(r_pick))
                        v_res = _run_dp_verify_layer(
                            x, lw, kind, is_moe, self.cfg, self.local_cfg, c_in, r_in, None, cos, sin, sl_a, cu_q_a, bt_a,
                            q_v, ep_ax, ep_sz, tp_ax, tp_sz, self.gmm_rhs_pre, sm_scale, jax, jnp, lax, verify_w=vw,
                        )
                        x, c_s, r_s = v_res[0], v_res[1], v_res[2]
                        scat_sl = jnp.where(act_a & (lin_a > 0), safe_sl, i32(nsl))
                        c_n = c_l.at[scat_sl].set(c_s.astype(c_l.dtype), mode="drop")
                        r_n = r_l.at[scat_sl].set(r_s.astype(r_l.dtype), mode="drop")
                        if dp_ax is not None and dp_sz > 1:
                            c_n, r_n = _merge_replicated_f32(lax, jnp, c_l, c_n, dp_ax), _merge_replicated_f32(lax, jnp, r_l, r_n, dp_ax)
                        if vh and ch_l is not None and rh_l is not None:
                            ch_n = ch_l.at[scat_sl].set(v_res[4].astype(ch_l.dtype), mode="drop")
                            rh_n = rh_l.at[scat_sl].set(v_res[5].astype(rh_l.dtype), mode="drop")
                            if dp_ax is not None and dp_sz > 1:
                                ch_n, rh_n = _merge_replicated_f32(lax, jnp, ch_l, ch_n, dp_ax), _merge_replicated_f32(lax, jnp, rh_l, rh_n, dp_ax)
                            out_st.append((c_n, r_n, ch_n, rh_n))
                        else:
                            out_st.append((c_n, r_n))
                        continue
                    if (not is_prefill) and q_v > 1:
                        kv_l = grp_state[j]
                        x, _, _, kv_n = _run_dp_verify_layer(
                            x, lw, kind, is_moe, self.cfg, self.local_cfg, None, None, kv_l, cos, sin, sl_a, cu_q_a, bt_a,
                            q_v, ep_ax, ep_sz, tp_ax, tp_sz, self.gmm_rhs_pre, sm_scale, jax, jnp, lax,
                        )
                        kv_n = kv_n.astype(kv_l.dtype)
                        if dp_ax is not None and dp_sz > 1:
                            kv_n = _merge_replicated_u16(lax, jnp, kv_l, kv_n, dp_ax)
                        out_st.append(kv_n)
                        continue
                    if kind == LAYER_LINEAR:
                        c_l, r_l = grp_state[j][:2]
                        if vh:
                            ch_l, rh_l = grp_state[j][2], grp_state[j][3]
                            nsl = int(c_l.shape[0])
                            safe_sl = jnp.clip(lin_a, 0, max(0, nsl - 1))
                            use_rb = act_a & (~fr_a) & (lin_a > 0) & (rb_a >= 0)
                            rb_c = jnp.clip(rb_a, 0, max(0, int(ch_l.shape[1]) - 1))
                            c_in = c_l.at[safe_sl].set(jnp.where(use_rb[:, None, None], ch_l[safe_sl, rb_c], c_l[safe_sl])).at[0].set(c_l[0])
                            r_in = r_l.at[safe_sl].set(jnp.where(use_rb[:, None, None, None], rh_l[safe_sl, rb_c], r_l[safe_sl])).at[0].set(r_l[0])
                        else:
                            c_in, r_in = c_l, r_l
                        x, c_n, r_n, _ = _run_transformer_layer(
                            x, lw, kind, is_moe, self.cfg, self.local_cfg, c_in, r_in, lin_a, fr_a, act_a, None,
                            cos, sin, is_prefill, n_dec, val_a, st_a, sid_a, sl_a, cu_a, bt_a, nr, sb,
                            tb, cp_ax, cp_sz, ep_ax, ep_sz, tp_ax, tp_sz, self.gmm_rhs_pre, sm_scale, jax, jnp, lax,
                        )
                        c_n, r_n = c_n.astype(c_l.dtype), r_n.astype(r_l.dtype)
                        if (not is_prefill) and dp_ax is not None and dp_sz > 1:
                            c_n, r_n = _merge_replicated_f32(lax, jnp, c_l, c_n, dp_ax), _merge_replicated_f32(lax, jnp, r_l, r_n, dp_ax)
                        out_st.append((c_n, r_n, grp_state[j][2], grp_state[j][3]) if vh else (c_n, r_n))
                    else:
                        kv_l = grp_state[j]
                        x, _, _, kv_n = _run_transformer_layer(
                            x, lw, kind, is_moe, self.cfg, self.local_cfg, None, None, lin_a, fr_a, act_a, kv_l,
                            cos, sin, is_prefill, n_dec, val_a, st_a, sid_a, sl_a, cu_a, bt_a, nr, sb,
                            tb, cp_ax, cp_sz, ep_ax, ep_sz, tp_ax, tp_sz, self.gmm_rhs_pre, sm_scale, jax, jnp, lax,
                        )
                        kv_n = kv_n.astype(kv_l.dtype)
                        if (not is_prefill) and dp_ax is not None and dp_sz > 1:
                            kv_n = _merge_replicated_u16(lax, jnp, kv_l, kv_n, dp_ax)
                        out_st.append(kv_n)
                return x, tuple(out_st)

            return rt_mesh.shard_map_compat(
                jax, _body, mesh=mesh, in_specs=(tok_sp, st_sp, w_sp, meta_sp), out_specs=(tok_sp, st_sp)
            )

        return key, self._layer_exec.get_or_build(key, _build, donate_argnums=(1,))

    def _get_final_fn(
        self, *, is_prefill: bool, tb: int, compute_logits: bool, emit_pre_norm: bool
    ) -> Tuple[Any, Any]:
        key = ("prefill" if is_prefill else "decode", "final_norm", tb, compute_logits, emit_pre_norm, self.stage.is_last_stage)
        if is_prefill:
            self._check_prefill_runtime_compile(key)

        def _build() -> Any:
            jax, lax, jnp = w_sb.require_worker_jax()
            from jax.sharding import PartitionSpec as P

            mesh, cp_ax, _, _, cp_sz, _, _, _, tok_ax = self._mesh_axes(is_prefill)
            rep_sp, tok_sp = P(), (P(tok_ax, None) if tok_ax else P())
            is_last, eps = self.stage.is_last_stage, self.cfg.rms_norm_eps
            lm_sp = (rep_sp, None) if (compute_logits and is_last) else None
            if is_prefill:

                def _body_pre(x: Any, last_tok_idx: Any, fw_pair: Tuple[Any, Any]) -> Tuple[Any, Any, Any, Any, Any, Any]:
                    fn_w, lm_w = fw_pair
                    pre_h = x if emit_pre_norm else None
                    fin = mod_norms.zero_centered_rms_norm(x, fn_w, eps=eps, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax) if (is_last and fn_w is not None) else x

                    def _gather_last(arr: Any) -> Any:
                        t_loc = int(arr.shape[0])
                        if cp_ax is not None and cp_sz > 1:
                            g_start = lax.axis_index(cp_ax).astype(jnp.int32) * jnp.int32(t_loc)
                            in_rank = (last_tok_idx >= g_start) & (last_tok_idx < g_start + jnp.int32(t_loc))
                            gathered = arr[jnp.clip(last_tok_idx - g_start, 0, max(0, t_loc - 1))]
                            return lax.psum(jnp.where(in_rank[:, None], gathered, jnp.zeros_like(gathered)), cp_ax)
                        return arr[jnp.clip(last_tok_idx, 0, max(0, t_loc - 1))]

                    fin_last = _gather_last(fin)
                    pre_last = _gather_last(pre_h) if emit_pre_norm else None
                    lg, lg_last = (_dense_dot(fin, lm_w[0], lm_w[1], lax, jnp), _dense_dot(fin_last, lm_w[0], lm_w[1], lax, jnp)) if (compute_logits and is_last and lm_w is not None) else (None, None)
                    return fin, pre_h, lg, fin_last, lg_last, pre_last

                out_sp_pre = (tok_sp, tok_sp if emit_pre_norm else None, tok_sp if (compute_logits and is_last) else None, rep_sp, rep_sp if (compute_logits and is_last) else None, rep_sp if emit_pre_norm else None)
                return rt_mesh.shard_map_compat(jax, _body_pre, mesh=mesh, in_specs=(tok_sp, rep_sp, (rep_sp if is_last else None, lm_sp)), out_specs=out_sp_pre)

            def _body(x: Any, fw_pair: Tuple[Any, Any]) -> Tuple[Any, Any, Any]:
                fn_w, lm_w = fw_pair
                pre_h = x if emit_pre_norm else None
                fin = mod_norms.zero_centered_rms_norm(x, fn_w, eps=eps, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax) if (is_last and fn_w is not None) else x
                lg = _dense_dot(fin, lm_w[0], lm_w[1], lax, jnp) if (compute_logits and is_last and lm_w is not None) else None
                return fin, pre_h, lg

            out_sp = (tok_sp, tok_sp if emit_pre_norm else None, tok_sp if (compute_logits and is_last) else None)
            return rt_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(tok_sp, (rep_sp if is_last else None, lm_sp)), out_specs=out_sp)

        return key, self._layer_exec.get_or_build(key, _build)

    def _run_groups_and_final(
        self,
        *,
        is_prefill: bool,
        tb: int,
        sb: int,
        se: bool,
        cmp_lg: bool,
        emit_pn: bool,
        has_mr: bool,
        entry: Any,
        pos_a: Any,
        meta_tail: Tuple[Any, ...],
        wv: Tuple[Any, Any, Any, Any, Any],
        mm_emb: Any = None,
        mm_mask: Any = None,
        last_tok_idx: Any = None,
        q_len: int = 1,
        use_hist: bool = False,
    ) -> Tuple[Any, Any, Any, Any, Any, Any]:
        emb, layers_w, fw_pair, _, _ = wv
        q_v = 1 if is_prefill else max(1, int(q_len))
        vh = (not is_prefill) and bool(use_hist) and self._p_gdn > 0 and self._gdn_conv_hist is not None
        tb_tok = tb if is_prefill else (tb * q_v)
        self._record_bucket_key(
            is_prefill,
            ("pre" if is_prefill else ("dec" if q_v == 1 else "dec_mq"), tb, *(() if q_v == 1 else (q_v,)), sb, self.p_max, se, cmp_lg, emit_pn, has_mr),
        )
        ek, _ = self._get_embed_fn(is_prefill=is_prefill, tb=tb_tok, stage_entry=se, has_mrope=has_mr)
        if is_prefill and not se:
            x, cos, sin = self._layer_exec.call_executable(
                ek, (entry, pos_a, mm_emb, mm_mask, emb), aot_head=(entry, pos_a, mm_emb, mm_mask), aot_stable=emb, aot_tail=()
            )
        else:
            x, cos, sin = self._layer_exec.call_executable(ek, (entry, pos_a, emb), aot_head=(entry, pos_a), aot_stable=emb, aot_tail=())
        meta = (cos, sin, *meta_tail)
        kv_lock = self.kv._io_lock if (self.kv is not None and "_io_lock" in dir(self.kv)) else nullcontext()
        gdn_lock = self.gdn_pool._io_lock if (self.gdn_pool is not None and "_io_lock" in dir(self.gdn_pool)) else nullcontext()
        with kv_lock, gdn_lock:
            c_cur = [self.gdn_pool.conv_for_mesh(gi, is_prefill=is_prefill) for gi in range(self._p_gdn)]
            r_cur = [self.gdn_pool.rec_for_mesh(gi, is_prefill=is_prefill) for gi in range(self._p_gdn)]
            ch_cur = list(self._gdn_conv_hist) if vh and self._gdn_conv_hist is not None else []
            rh_cur = list(self._gdn_rec_hist) if vh and self._gdn_rec_hist is not None else []
            kv_cur = [self.kv.layer_for_mesh(fi, is_prefill=is_prefill) for fi in range(self._p_full)]
            for g in self._layer_groups:
                grp_w = tuple(layers_w[li] for li in g.layer_indices)
                grp_st = tuple(
                    (
                        ((c_cur[self._gdn_idx[li]], r_cur[self._gdn_idx[li]], ch_cur[self._gdn_idx[li]], rh_cur[self._gdn_idx[li]]) if vh else (c_cur[self._gdn_idx[li]], r_cur[self._gdn_idx[li]]))
                        if self._gdn_idx[li] >= 0
                        else kv_cur[self._full_idx[li]]
                    )
                    for li in g.layer_indices
                )
                gk, _ = self._get_group_fn(g.sig, is_prefill=is_prefill, tb=tb, sb=sb, sample_weights=grp_w, q_len=q_v, use_hist=vh)
                x, new_st = self._layer_exec.call_executable(gk, (x, grp_st, grp_w, meta))
                for j, li in enumerate(g.layer_indices):
                    gi = self._gdn_idx[li]
                    if gi >= 0:
                        if vh:
                            c_cur[gi], r_cur[gi], ch_cur[gi], rh_cur[gi] = new_st[j]
                        else:
                            c_cur[gi], r_cur[gi] = new_st[j]
                    else:
                        kv_cur[self._full_idx[li]] = new_st[j]
            for gi in range(self._p_gdn):
                self.gdn_pool.replace_layer_pair(gi, c_cur[gi], r_cur[gi])
            if vh and self._gdn_conv_hist is not None and self._gdn_rec_hist is not None:
                self._gdn_conv_hist[:], self._gdn_rec_hist[:] = ch_cur, rh_cur
            for fi in range(self._p_full):
                self.kv.replace_layer(fi, kv_cur[fi])
        fk, _ = self._get_final_fn(is_prefill=is_prefill, tb=tb_tok, compute_logits=cmp_lg, emit_pre_norm=emit_pn)
        if is_prefill:
            return self._layer_exec.call_executable(fk, (x, last_tok_idx, fw_pair), aot_head=(x, last_tok_idx), aot_stable=fw_pair, aot_tail=())
        fin, pre_h, lg = self._layer_exec.call_executable(fk, (x, fw_pair), aot_head=(x,), aot_stable=fw_pair, aot_tail=())
        return fin, pre_h, lg, None, None, None

    def _will_use_dp_verify(
        self,
        seq_lens: Sequence[int],
        cu_q: Sequence[int],
        block_tables: Sequence[Sequence[int]],
        *,
        cfg_map: Optional[Mapping[str, Any]] = None,
        mode: Optional[str] = None,
        mrope_positions: Any = None,
        mm_features: Any = None,
        mm_feature_locs: Any = None,
        is_target_verify: bool = False,
    ) -> int:
        if self._pd_role == "prefill" or (self.mode_cfg.decode_mode == "single" and self.mode_cfg.prefill_mode != "single"):
            return 0
        if (not is_target_verify) and (mode == MODE_PREFILL or not self._warmed_verify_qs):
            return 0
        if mm_features is not None or (mm_feature_locs is not None and len(mm_feature_locs) > 0):
            return 0
        n_s = len(seq_lens)
        if n_s <= 0 or len(cu_q) != n_s + 1 or len(block_tables) != n_s:
            return 0
        dec_b = resolve_decode_buckets(cfg_map, dp_size=max(1, int(self.mode_cfg.decode_dp_size)))
        if not dec_b or n_s > max(dec_b):
            return 0
        q_lens = [int(cu_q[i + 1]) - int(cu_q[i]) for i in range(n_s)]
        max_q = max(q_lens, default=0)
        max_allowed_q = 5 if 5 in self._warmed_verify_qs else 4
        if max_q <= 1 or max_q > max_allowed_q or any(q <= 0 for q in q_lens) or any(int(sl) < 0 for sl in seq_lens):
            return 0
        if not is_target_verify and any(int(sl) <= 0 for sl in seq_lens):
            return 0
        if any(len(r) > self.pages_per_seq for r in block_tables):
            return 0
        if self._warmed_verify_qs:
            if max_q > max(self._warmed_verify_qs):
                return 0
        elif self.warmed_decode_buckets:
            return 0
        if mrope_positions is not None and mod_mm.decode_rope_differs(mrope_positions, seq_lens, bool(self._p_full)):
            return 0
        return max_q

    def _pick_verify_q(self, max_q: int) -> int:
        cand = min((q for q in self._warmed_verify_qs if q >= int(max_q)), default=0)
        return cand if cand > 0 else int(max_q)

    def _resolve_gdn_rollbacks(
        self, slots: Sequence[int], seq_lens: Sequence[int], q_lens: Sequence[int], is_verify: bool
    ) -> List[int]:
        rb_vals = [-1] * len(seq_lens)
        vw = int(self._gdn_verify_w)
        for i, sl_val in enumerate(seq_lens):
            slot = int(slots[i]) if i < len(slots) else 0
            s_cur = int(sl_val)
            if slot <= 0 or s_cur <= 0:
                if slot > 0:
                    self._gdn_slot_hist_base.pop(slot, None)
                    self._gdn_slot_kv_len[slot] = max(0, s_cur) + int(q_lens[i])
                continue
            hb = _m(self._gdn_slot_hist_base, slot)
            he = _m(self._gdn_slot_kv_len, slot)
            if hb is not None and he is not None and hb <= s_cur < he and (s_cur - hb) < vw:
                rb_vals[i] = s_cur - hb
            if is_verify:
                self._gdn_slot_hist_base[slot] = s_cur
            else:
                self._gdn_slot_hist_base.pop(slot, None)
            self._gdn_slot_kv_len[slot] = s_cur + int(q_lens[i])
        return rb_vals

    def _run_verify_decode(
        self,
        token_ids: Sequence[int],
        seq_lens: Sequence[int],
        cu_q: Sequence[int],
        block_tables: Sequence[Sequence[int]],
        cmp_lg: bool,
        emit_pn: bool,
        hidden_in: Any,
        linear_slots: Optional[Sequence[int]],
        mrope_pos: Any,
        q_max: int,
        token_resolver: Optional[Callable[[Any], Any]] = None,
    ) -> SpmdForwardOutput:
        import numpy as np

        jax, _, jnp = w_sb.require_worker_jax()
        mesh, dp_s, dax, tok_sh, bt_sh = self._dec_sharding()
        n_s, q_v, tot = len(seq_lens), max(2, int(q_max)), int(cu_q[-1])
        bb = decode_bucket_of(max(1, n_s), self.spmd_plan.decode_buckets)
        se = hidden_in is not None
        tb_tok, b_loc = bb * q_v, max(1, bb // dp_s)
        lin_fb = linear_slots if linear_slots is not None else resolve_linear_slots_fallback(None, block_tables, self.gdn_pool.num_slots, n_s)
        q_lens_in = [int(cu_q[i + 1]) - int(cu_q[i]) for i in range(n_s)]
        use_hist = self._p_gdn > 0
        if use_hist:
            self.ensure_verify_hist()
        rb_vals = self._resolve_gdn_rollbacks(lin_fb, seq_lens, q_lens_in, is_verify=True) if use_hist else [-1] * n_s
        cu_q_ranks = np.zeros((dp_s * (b_loc + 1),), np.int32)
        dest_tok, packed_orig = [-1] * tot, [0] * tb_tok
        tok_pk, pos_pk = np.zeros((tb_tok,), np.int32), np.zeros((tb_tok,), np.int32)
        for r in range(dp_s):
            cu_off, run = r * (b_loc + 1), 0
            for loc in range(b_loc):
                oi = r * b_loc + loc
                if oi < n_s:
                    qi, c0, db = q_lens_in[oi], int(cu_q[oi]), r * (b_loc * q_v) + run
                    for t in range(qi):
                        dest_tok[c0 + t], packed_orig[db + t] = db + t, c0 + t
                        tok_pk[db + t] = int(token_ids[c0 + t])
                        pos_pk[db + t] = int(mrope_pos[0, c0 + t]) if (mrope_pos is not None and mrope_pos.ndim == 2) else (int(seq_lens[oi]) + t)
                    run += qi
                cu_q_ranks[cu_off + loc + 1] = run
        if se:
            entry = jax.device_put(
                jnp.zeros((tb_tok, int(hidden_in.shape[1])), jnp.bfloat16).at[jnp.asarray(dest_tok, jnp.int32)].set(jnp.asarray(hidden_in[:tot], jnp.bfloat16)),
                bt_sh,
            )
        elif token_resolver is not None:
            t_orig = np.zeros((tb_tok,), np.int32)
            t_orig[:tot] = [int(t) for t in token_ids[:tot]]
            res_o = token_resolver(jax.device_put(t_orig, self.primary_device))
            entry = jax.device_put(res_o, tok_sh) if dest_tok == list(range(tot)) else jax.device_put(_gather_bucketed_jax(jax, res_o, packed_orig, axis=0), tok_sh)
        else:
            entry = jax.device_put(tok_pk, tok_sh)
        sl_np = np.zeros((bb,), np.int32)
        act_np, lin_np, fr_np, rb_np = np.zeros((bb,), np.bool_), np.zeros((bb,), np.int32), np.zeros((bb,), np.bool_), np.full((bb,), -1, np.int32)
        bt_np = np.full((bb, self.p_max), -1, np.int32)
        if n_s > 0:
            sl_np[:n_s] = np.maximum(np.asarray(seq_lens, np.int32), 0)
            act_np[:n_s] = True
            lin_np[:n_s] = np.asarray(lin_fb[:n_s], np.int32)
            fr_np[:n_s] = sl_np[:n_s] == 0
            rb_np[:n_s] = np.asarray(rb_vals, np.int32)
            for i, row in enumerate(block_tables):
                cols = [int(b) for b in row[: self.p_max]]
                if cols:
                    bt_np[i, : len(cols)] = cols
        rp_d = jax.device_put(pos_pk, tok_sh) if self._p_full > 0 else None
        cu_d = jax.device_put(cu_q_ranks, rt_mesh.make_sharding(mesh, (dax,)) if dax else self._rep_dec)
        act_d, lin_d, fr_d = jax.device_put(act_np, tok_sh), jax.device_put(lin_np, tok_sh), jax.device_put(fr_np, tok_sh)
        sl_d = jax.device_put(sl_np, tok_sh) if self._p_full > 0 else None
        bt_d = jax.device_put(bt_np, bt_sh) if self._p_full > 0 else None
        rb_d = (jax.device_put(rb_np, tok_sh),) if use_hist else ()
        meta_tail: Tuple[Any, ...] = (sl_d, bt_d, act_d, lin_d, fr_d, *rb_d, cu_d)
        wv, _ = self.w.stable_view(is_prefill=False, stage_entry=se, compute_logits=cmp_lg)
        fin, pre_h, lg, _, _, _ = self._run_groups_and_final(
            is_prefill=False, tb=bb, sb=bb, se=se, cmp_lg=cmp_lg, emit_pn=emit_pn, has_mr=False,
            entry=entry, pos_a=rp_d, meta_tail=meta_tail, wv=wv, q_len=q_v, use_hist=use_hist,
        )
        if dest_tok == list(range(tot)):
            h_o, l_o, p_o = fin, lg, pre_h
        else:
            full_ix = dest_tok + [0] * (tb_tok - tot)
            gath = lambda a: None if a is None else _gather_bucketed_jax(jax, a, full_ix, axis=0)
            h_o, l_o, p_o = gath(fin), gath(lg), gath(pre_h)
        return SpmdForwardOutput(h_o, l_o, p_o, h_o if self.stage.is_last_stage else None, p_o, n_s, tot)

    def _run_decode(
        self,
        token_ids: Sequence[int],
        seq_lens: Sequence[int],
        block_tables: Sequence[Sequence[int]],
        cmp_lg: bool,
        emit_pn: bool,
        hidden_in: Any,
        linear_slots: Optional[Sequence[int]],
        mrope_pos: Any,
        token_resolver: Optional[Callable[[Any], Any]] = None,
        staged_view: Any = None,
    ) -> SpmdForwardOutput:
        import numpy as np

        jax, _, jnp = w_sb.require_worker_jax()
        mesh, dp_s, dax, tok_sh, bt_sh = self._dec_sharding()
        n_s = len(seq_lens)
        bb = decode_bucket_of(max(1, n_s), self.spmd_plan.decode_buckets)
        se = hidden_in is not None
        lin_fb = linear_slots if linear_slots is not None else resolve_linear_slots_fallback(None, block_tables, self.gdn_pool.num_slots, n_s)
        if staged_view is not None and int(staged_view.seq_lens_d.shape[0]) == bb and int(staged_view.token_ids_d.shape[0]) == bb:
            view = staged_view
            has_mr = bool(self._p_full) and (
                len(view.positions_d.shape) == 2
                or (mrope_pos is not None and mod_mm.decode_rope_differs(mrope_pos, seq_lens, bool(self._p_full)))
            )
        else:
            has_mr = mrope_pos is not None and mod_mm.decode_rope_differs(mrope_pos, seq_lens, bool(self._p_full))
            pos_in = (
                mod_mm.bucket_decode_rope_positions(np.maximum(np.asarray(seq_lens, np.int32), 0), mrope_pos, list(range(n_s)), True)[:, :n_s]
                if has_mr
                else np.maximum(np.asarray(seq_lens, np.int32), 0)
            )
            view = self.ssot.stage_step_inplace(
                token_ids=token_ids[:n_s], positions=pos_in, seq_lens=seq_lens, cu_q=list(range(n_s + 1)),
                block_tables=block_tables, linear_block_tables=list(lin_fb), t_bucket=bb, s_bucket=bb,
            )
        ri = view.ring_idx
        if se:
            h_arr = jnp.asarray(hidden_in, jnp.bfloat16)
            if int(h_arr.shape[0]) != bb:
                h_arr = jnp.pad(h_arr, ((0, max(0, bb - int(h_arr.shape[0]))), (0, 0)))[:bb]
            entry = jax.device_put(h_arr, bt_sh)
        elif token_resolver is not None:
            entry = jax.device_put(token_resolver(jax.device_put(view.token_ids_d, self.primary_device)), tok_sh)
        else:
            entry = jax.device_put(self.ssot._host_tok_ids[ri, :bb], tok_sh)
        if not self._p_full:
            rp_d = None
        elif has_mr:
            rp_d = jax.device_put(self.ssot._host_positions[ri, :, :bb], rt_mesh.make_sharding(mesh, (None, dax) if dax else ()))
        else:
            rp_d = jax.device_put(self.ssot._host_positions[ri, 0, :bb], tok_sh)
        act_d = jax.device_put(self.ssot._host_active_mask[ri, :bb], tok_sh)
        lin_d = jax.device_put(self.ssot._host_linear_slots[ri, :bb], tok_sh)
        fr_d = jax.device_put(self.ssot._host_fresh_mask[ri, :bb], tok_sh)
        use_hist = (self._gdn_conv_hist is not None) and self._p_gdn > 0
        rb_tail: Tuple[Any, ...] = ()
        if use_hist:
            rb_np = np.full((bb,), -1, np.int32)
            rb_vals = self._resolve_gdn_rollbacks(self.ssot._host_linear_slots[ri, :n_s].tolist(), seq_lens, [1] * n_s, is_verify=False)
            if n_s > 0:
                rb_np[:n_s] = np.asarray(rb_vals, np.int32)
            rb_tail = (jax.device_put(rb_np, tok_sh),)
        if self._p_full > 0:
            meta_tail: Tuple[Any, ...] = (
                jax.device_put(self.ssot._host_kv_ends[ri, :bb], tok_sh),
                jax.device_put(self.ssot._host_bt[ri, :bb, : self.p_max], bt_sh),
                act_d, lin_d, fr_d, *rb_tail,
            )
        else:
            meta_tail = (None, None, act_d, lin_d, fr_d, *rb_tail)
        wv, _ = self.w.stable_view(is_prefill=False, stage_entry=se, compute_logits=cmp_lg)
        fin, pre_h, lg, _, _, _ = self._run_groups_and_final(
            is_prefill=False, tb=bb, sb=bb, se=se, cmp_lg=cmp_lg, emit_pn=emit_pn, has_mr=has_mr,
            entry=entry, pos_a=rp_d, meta_tail=meta_tail, wv=wv, use_hist=use_hist,
        )
        return SpmdForwardOutput(fin, lg, pre_h, fin if self.stage.is_last_stage else None, pre_h, n_s, n_s)

    def forward(
        self,
        token_ids: Sequence[int],
        seq_lens: Sequence[int],
        cu_q: Sequence[int],
        block_tables: Sequence[Sequence[int]],
        all_decode: bool = False,
        compute_logits: bool = False,
        collect_router: bool = False,
        emit_pre_norm_hidden: bool = False,
        cfg_map: Optional[Mapping[str, Any]] = None,
        slice_outputs: bool = True,
        hidden_in: Any = None,
        linear_slots: Optional[Sequence[int]] = None,
        mode: Optional[str] = None,
        mm_features: Optional[Sequence[Any]] = None,
        mm_feature_locs: Optional[Sequence[int]] = None,
        mrope_positions: Optional[Any] = None,
        token_resolver: Optional[Callable[[Any], Any]] = None,
        last_only: bool = False,
        staged_view: Any = None,
        is_target_verify: bool = False,
    ) -> SpmdForwardOutput:
        del collect_router, slice_outputs
        if all_decode:
            return self._run_decode(
                token_ids, seq_lens, block_tables, compute_logits, emit_pre_norm_hidden, hidden_in,
                linear_slots, mrope_positions, token_resolver=token_resolver, staged_view=staged_view,
            )
        if (mq := self._will_use_dp_verify(
            seq_lens, cu_q, block_tables, cfg_map=cfg_map, mode=mode, mrope_positions=mrope_positions,
            mm_features=mm_features, mm_feature_locs=mm_feature_locs, is_target_verify=is_target_verify,
        )) > 1:
            return self._run_verify_decode(
                token_ids, seq_lens, cu_q, block_tables, compute_logits, emit_pre_norm_hidden, hidden_in,
                linear_slots, mrope_positions, self._pick_verify_q(mq), token_resolver=token_resolver,
            )
        if linear_slots is not None:
            for s_val in linear_slots:
                if int(s_val) > 0:
                    self._gdn_slot_hist_base.pop(int(s_val), None)
        if len(seq_lens) > self._s_max:
            return forward_split_by_s_max(
                self, token_ids, seq_lens, cu_q, block_tables,
                compute_logits=compute_logits, emit_pre_norm_hidden=emit_pre_norm_hidden, cfg_map=cfg_map,
                hidden_in=hidden_in, linear_slots=linear_slots, mode=mode, mm_features=mm_features,
                mm_feature_locs=mm_feature_locs, mrope_positions=mrope_positions, token_resolver=token_resolver, last_only=last_only,
            )
        plan = resolve_mixed_batch_plan(seq_lens, cu_q, block_tables, mode=mode, linear_slots=linear_slots)
        if not plan.already_canonical:
            staged_view = None
        tok_c, hid_c = permute_mixed_inputs(plan, token_ids, hidden_in)
        if mm_features and not plan.already_canonical:
            mm_f_c, mm_l_c = mod_mm.rebase_mm_features_for_slices(
                mm_features, mm_feature_locs, [(int(cu_q[i]), int(cu_q[i + 1])) for i in plan.perm]
            )
        else:
            mm_f_c, mm_l_c = mm_features, mm_feature_locs
        out = run_prefill_step(
            self, tok_c, plan.canon_seq_lens, plan.canon_cu_q, plan.canon_block_tables,
            compute_logits, emit_pre_norm_hidden, hid_c, plan.canon_linear_slots, plan.n_decode,
            permute_mrope_positions(plan, mrope_positions), token_resolver=token_resolver, last_only=last_only,
            mm_features=mm_f_c, mm_feature_locs=mm_l_c, staged_view=staged_view,
        )
        return unpermute_mixed_output(plan, out)

    def forward_stage(
        self,
        hidden_in: Any,
        seq_lens: Sequence[int],
        cu_q: Sequence[int],
        block_tables: Sequence[Sequence[int]],
        all_decode: bool = False,
        compute_logits: bool = False,
        emit_pre_norm_hidden: bool = False,
        cfg_map: Optional[Mapping[str, Any]] = None,
        linear_slots: Optional[Sequence[int]] = None,
        mrope_positions: Optional[Any] = None,
    ) -> SpmdForwardOutput:
        return self.forward(
            [0] * int(cu_q[-1]), seq_lens, cu_q, block_tables, all_decode=all_decode, compute_logits=compute_logits,
            emit_pre_norm_hidden=emit_pre_norm_hidden, cfg_map=cfg_map, hidden_in=hidden_in,
            linear_slots=linear_slots, mrope_positions=mrope_positions,
        )

    def precompile_buckets(
        self,
        prefill_buckets: Sequence[int],
        decode_buckets: Sequence[int],
        pps: Optional[int] = None,
        warmup_plan: Optional[PrefillWarmupPlan] = None,
        workers: Optional[int] = None,
    ) -> None:
        eff_w = self.precompile_workers if workers is None else int(workers)
        run_qwen35_precompile_plan(
            self, prefill_buckets, decode_buckets, pps=pps, warmup_plan=warmup_plan, workers=eff_w
        )

    def state_summary(self) -> Dict[str, Any]:
        return {
            "stage": [self.stage.layer_start, self.stage.layer_end],
            "is_first_stage": self.stage.is_first_stage,
            "is_last_stage": self.stage.is_last_stage,
            "is_fp8": self.w.is_fp8,
            "gmm_rhs_pre": self.gmm_rhs_pre,
            "devices": [str(d) for d in self.stage_devices],
            "aot": {"enabled": False} if self._aot is None else self._aot.stats(),
            "layer_compile": self._layer_exec.stats(),
            "compiled_prefill_buckets": [list(k[:3]) for k in self.compiled_prefill_keys],
            "compiled_decode_buckets": [list(k[:2]) for k in self.compiled_decode_keys],
            **self.mode_cfg.summary(),
        }
