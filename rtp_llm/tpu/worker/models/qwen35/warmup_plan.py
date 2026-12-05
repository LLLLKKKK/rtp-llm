# -*- coding: utf-8 -*-
"""Parallel, deduplicated, exec-disk-cached warmup planners for Qwen3.5 (SSOT-backed)."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.core.prefill_contract import PrefillWarmupPlan
from rtp_llm.tpu.worker.models.qwen35.batching import prewarm_mixed_gather_for_sds
from rtp_llm.tpu.worker.runtime import aot_compile, layer_compile, spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.weights import spec_bind as w_sb

__all__ = [
    "DecodeBucketWarmupDesc",
    "PrefillBucketWarmupDesc",
    "Qwen35WarmupResult",
    "run_qwen35_precompile_plan",
]


@dataclass(frozen=True)
class DecodeBucketWarmupDesc:
    bb: int
    p_max: int
    stage_entry: bool
    dp_size: int
    dp_axis: Optional[str]


@dataclass(frozen=True)
class PrefillBucketWarmupDesc:
    tb: int
    p_max: int
    stage_entry: bool
    s_max: int
    cp_size: int


@dataclass(frozen=True)
class Qwen35WarmupResult:
    prefill_buckets: Tuple[int, ...]
    decode_buckets: Tuple[int, ...]
    prefill_stage_keys: int
    decode_stage_keys: int
    aot_registered: int


def _eff_workers(workers: int) -> int:
    return int(workers) if int(workers) > 0 else aot_compile.default_precompile_workers()


def _compiled_out_sds(jax: Any, comp: Any) -> Any:
    if "out_info" in dir(comp):
        return comp.out_info
    if "_executable" in dir(comp) and "out_avals" in dir(comp._executable):
        py_exe = comp._executable
        leaves = [
            jax.ShapeDtypeStruct(tuple(int(d) for d in av.shape), av.dtype, sharding=osh)
            for av, osh in zip(py_exe.out_avals, py_exe._out_shardings)
        ]
        return jax.tree_util.tree_unflatten(comp.out_tree, leaves)
    return jax.tree_util.tree_unflatten(
        comp.out_tree,
        [jax.ShapeDtypeStruct(tuple(int(d) for d in av.shape), av.dtype, sharding=osh) for av, osh in zip(comp.out_avals, comp.output_shardings)],
    )


def _warm_decode_branch(
    ex: Any,
    decode_buckets: Sequence[int],
    *,
    p_max: int,
    se: bool,
    eff_w: int,
    use_disk_cache: bool,
    jax: Any,
    jnp: Any,
    np: Any,
) -> Tuple[Tuple[int, ...], int]:
    sds = jax.ShapeDtypeStruct
    mesh, dp_s, dax, tok_sh, bt_sh = ex._dec_sharding()
    wv_d, _ = ex.w.stable_view(is_prefill=False, stage_entry=se, compute_logits=False)
    emb_d, layers_d, fw_d, _, _ = wv_d
    valid_b = tuple(int(b) for b in decode_buckets if not (dp_s > 1 and int(b) % dp_s != 0))
    if not valid_b:
        return (), 0

    tp_ax = "tp" if ("tp" in mesh.axis_names and ex.tp_size > 1) else None
    c_sh = rt_mesh.make_sharding(mesh, (None, tp_ax, None))
    r_sh = rt_mesh.make_sharding(mesh, (None, tp_ax, None, None))
    cdim, km1 = ex.cfg.gdn_conv_dim, max(0, ex.cfg.linear_conv_kernel_dim - 1)
    nvl, dk, dv = ex.cfg.linear_num_value_heads, ex.cfg.linear_key_head_dim, ex.cfg.linear_value_head_dim
    nslots = int(ex.gdn_pool.num_slots)
    c_sds = sds((nslots, cdim, km1), jnp.float32, sharding=c_sh)
    r_sds = sds((nslots, nvl, dk, dv), jnp.float32, sharding=r_sh)
    rw = int(ex._warmup_verify_rw) if "_warmup_verify_rw" in dir(ex) else 1
    warm_aux = "_warmup_capture_aux" in dir(ex) and bool(ex._warmup_capture_aux)
    verify_qs = tuple(sorted({q for q in (min(4, rw), min(4, rw + 1), *((5,) if rw >= 5 else ())) if q > 1})) if (warm_aux and rw >= 2) else ()
    ex._warmed_verify_qs = verify_qs
    use_hist = bool(verify_qs) and ex._p_gdn > 0
    if use_hist:
        ch_arrs, rh_arrs = ex.ensure_verify_hist()
        ch_sds = sds(tuple(int(d) for d in ch_arrs[0].shape), ch_arrs[0].dtype, sharding=ch_arrs[0].sharding)
        rh_sds = sds(tuple(int(d) for d in rh_arrs[0].shape), rh_arrs[0].dtype, sharding=rh_arrs[0].sharding)
        gdn_st_sds: Tuple[Any, ...] = (c_sds, r_sds, ch_sds, rh_sds)
    else:
        gdn_st_sds = (c_sds, r_sds)
    dec_kv_sh = rt_mesh.make_sharding(mesh, tuple(ex.kv.decode_spec))
    kv_sds = [
        sds(tuple(int(d) for d in ex.kv.layer_for_mesh(fi, is_prefill=False).shape), ex.kv.layers[fi].dtype, sharding=dec_kv_sh)
        for fi in range(ex._p_full)
    ]
    has_full = ex._p_full > 0
    s1_jobs: List[layer_compile.StagePrecompileJob] = []
    s1_seen: Set[Any] = set()
    s1_meta: Dict[Tuple[int, int], Tuple[Any, Tuple[Any, Any]]] = {}
    for bb in valid_b:
        for q_v in (1, *verify_qs):
            tb_v = bb * q_v
            ek, efn = ex._get_embed_fn(is_prefill=False, tb=tb_v, stage_entry=se, has_mrope=False)
            s1_meta[(bb, q_v)] = (ek, (None, None))
            if ek in s1_seen:
                continue
            s1_seen.add(ek)
            ent_sds = sds((tb_v, ex.cfg.hidden_size), jnp.bfloat16, sharding=bt_sh) if se else sds((tb_v,), jnp.int32, sharding=tok_sh)
            pos_sds = sds((tb_v,), jnp.int32, sharding=tok_sh) if has_full else None
            s1_meta[(bb, q_v)] = (ek, (ent_sds, pos_sds))
            s1_jobs.append(layer_compile.StagePrecompileJob(ek, efn, (ent_sds, pos_sds, emb_d), aot_split=layer_compile.StageAotSplit((ent_sds, pos_sds), emb_d, ())))
    s1_built = ex._layer_exec.precompile_stage_jobs(s1_jobs, label="qwen35_decode:embed", workers=eff_w, use_exec_disk_cache=use_disk_cache)

    cu_sh = rt_mesh.make_sharding(mesh, (dax,)) if dax else ex._rep_dec
    s2_jobs: List[layer_compile.StagePrecompileJob] = []
    s2_keys: Set[Any] = {j.key for j in s1_jobs}
    for bb in valid_b:
        act_sds = sds((bb,), jnp.bool_, sharding=tok_sh)
        lin_sds = sds((bb,), jnp.int32, sharding=tok_sh)
        fr_sds = sds((bb,), jnp.bool_, sharding=tok_sh)
        rb_sds: Tuple[Any, ...] = (sds((bb,), jnp.int32, sharding=tok_sh),) if use_hist else ()
        for q_v in (1, *verify_qs):
            ek, _ = s1_meta[(bb, q_v)]
            h_info, cos_info, sin_info = _compiled_out_sds(jax, s1_built[ek])
            meta_base: Tuple[Any, ...] = (
                (cos_info, sin_info, sds((bb,), jnp.int32, sharding=tok_sh), sds((bb, p_max), jnp.int32, sharding=bt_sh), act_sds, lin_sds, fr_sds, *rb_sds)
                if has_full
                else (cos_info, sin_info, None, None, act_sds, lin_sds, fr_sds, *rb_sds)
            )
            meta_sds = (*meta_base, sds((dp_s * (max(1, bb // dp_s) + 1),), jnp.int32, sharding=cu_sh)) if q_v > 1 else meta_base
            for g in ex._layer_groups:
                grp_w = tuple(layers_d[li] for li in g.layer_indices)
                grp_st_sds = tuple((gdn_st_sds if ex._gdn_idx[li] >= 0 else kv_sds[ex._full_idx[li]]) for li in g.layer_indices)
                gk, gfn = ex._get_group_fn(g.sig, is_prefill=False, tb=bb, sb=bb, sample_weights=grp_w, q_len=q_v, use_hist=use_hist)
                if gk not in s2_keys:
                    s2_keys.add(gk)
                    s2_jobs.append(layer_compile.StagePrecompileJob(gk, gfn, (h_info, grp_st_sds, grp_w, meta_sds)))
            for epn in ((False, True) if q_v > 1 else (False,)):
                fk, ffn = ex._get_final_fn(is_prefill=False, tb=bb * q_v, compute_logits=False, emit_pre_norm=epn)
                if fk not in s2_keys:
                    s2_keys.add(fk)
                    s2_jobs.append(layer_compile.StagePrecompileJob(fk, ffn, (h_info, fw_d), aot_split=layer_compile.StageAotSplit((h_info,), fw_d, ())))
    ex._layer_exec.precompile_stage_jobs(s2_jobs, label="qwen35_decode:groups", workers=eff_w, use_exec_disk_cache=use_disk_cache)

    ready_vals: List[Any] = []
    for bb in valid_b:
        view = ex.ssot.stage_step_inplace(
            token_ids=[], positions=[], seq_lens=[], cu_q=[0], block_tables=[], linear_block_tables=[], t_bucket=bb, s_bucket=bb
        )
        entry = jax.device_put(jnp.zeros((bb, ex.cfg.hidden_size), jnp.bfloat16), bt_sh) if se else jax.device_put(jnp.asarray(view.token_ids_d, jnp.int32), tok_sh)
        rp_d = jax.device_put(jnp.asarray(view.positions_d, jnp.int32), tok_sh) if has_full else None
        act_d = jax.device_put(jnp.asarray(view.active_mask_d, jnp.bool_), tok_sh)
        lin_d = jax.device_put(jnp.asarray(view.linear_slots_d, jnp.int32), tok_sh)
        fr_d = jax.device_put(jnp.asarray(view.fresh_mask_d, jnp.bool_), tok_sh)
        rb_tail: Tuple[Any, ...] = (jax.device_put(jnp.full((bb,), -1, jnp.int32), tok_sh),) if use_hist else ()
        meta_tail: Tuple[Any, ...] = (
            (jax.device_put(jnp.asarray(view.kv_ends_d, jnp.int32), tok_sh), jax.device_put(jnp.asarray(view.block_table_d, jnp.int32), bt_sh), act_d, lin_d, fr_d, *rb_tail)
            if has_full
            else (None, None, act_d, lin_d, fr_d, *rb_tail)
        )
        dec_out = ex._run_groups_and_final(
            is_prefill=False, tb=bb, sb=bb, se=se, cmp_lg=False, emit_pn=False, has_mr=False,
            entry=entry, pos_a=rp_d, meta_tail=meta_tail, wv=wv_d, use_hist=use_hist,
        )
        ready_vals.extend(x for x in dec_out if x is not None)
        ready_vals.append(jax.device_put(jax.device_put(jnp.zeros((bb,), jnp.int32), ex.primary_device), tok_sh))
        for q_v in verify_qs:
            tb_v, b_loc = bb * q_v, max(1, bb // dp_s)
            ready_vals.append(jax.device_put(jax.device_put(jnp.zeros((tb_v,), jnp.int32), ex.primary_device), tok_sh))
            ent_v = jax.device_put(jnp.zeros((tb_v, ex.cfg.hidden_size), jnp.bfloat16), bt_sh) if se else jax.device_put(jnp.zeros((tb_v,), jnp.int32), tok_sh)
            rp_v = jax.device_put(jnp.zeros((tb_v,), jnp.int32), tok_sh) if has_full else None
            cu_np = np.zeros((dp_s * (b_loc + 1),), np.int32)
            cu_np[1 : b_loc + 1] = q_v
            mt_v = (*meta_tail, jax.device_put(cu_np, cu_sh))
            for epn in (False, True):
                v_out = ex._run_groups_and_final(
                    is_prefill=False, tb=bb, sb=bb, se=se, cmp_lg=False, emit_pn=epn, has_mr=False,
                    entry=ent_v, pos_a=rp_v, meta_tail=mt_v, wv=wv_d, q_len=q_v, use_hist=use_hist,
                )
                ready_vals.extend(x for x in v_out if x is not None)
                if dp_s > 1 and v_out[0] is not None:
                    prewarm_mixed_gather_for_sds(jax, sds(tuple(int(d) for d in v_out[0].shape), v_out[0].dtype, sharding=v_out[0].sharding), axis=0)
                if dp_s > 1 and epn and v_out[1] is not None:
                    prewarm_mixed_gather_for_sds(jax, sds(tuple(int(d) for d in v_out[1].shape), v_out[1].dtype, sharding=v_out[1].sharding), axis=0)
        if bb not in ex.warmed_decode_buckets:
            ex.warmed_decode_buckets.append(bb)
    ready_vals.extend(x for x in ex.kv.layers if x is not None)
    ready_vals.extend(x for x in (*ex.gdn_pool.conv, *ex.gdn_pool.recurrent) if x is not None)
    if use_hist and ex._gdn_conv_hist is not None and ex._gdn_rec_hist is not None:
        ready_vals.extend(x for x in (*ex._gdn_conv_hist, *ex._gdn_rec_hist) if x is not None)
    if ready_vals:
        jax.block_until_ready(ready_vals)
    return valid_b, len(s2_keys)


def _warm_prefill_branch(
    ex: Any,
    prefill_buckets: Sequence[int],
    warmup_plan: Optional[PrefillWarmupPlan],
    *,
    p_max: int,
    se: bool,
    eff_w: int,
    use_disk_cache: bool,
    jax: Any,
    jnp: Any,
    np: Any,
) -> Tuple[Tuple[int, ...], int]:
    sds = jax.ShapeDtypeStruct
    cp_s, mesh_p = max(1, int(ex.mode_cfg.prefill_cp_size)), ex.w.prefill_mesh
    tax_p = "cp" if ("cp" in mesh_p.axis_names and cp_s > 1) else None
    tok_sh_p = rt_mesh.make_sharding(mesh_p, (tax_p, None) if tax_p else ())
    pos_sh_p = rt_mesh.make_sharding(mesh_p, (tax_p,) if tax_p else ())
    mpos_sh_p = rt_mesh.make_sharding(mesh_p, (None, tax_p) if tax_p else ())
    sb = int(ex._s_max)
    wv_p, _ = ex.w.stable_view(is_prefill=True, stage_entry=se, compute_logits=False)
    emb_p, layers_p, fw_p, _, _ = wv_p
    plan = warmup_plan or PrefillWarmupPlan(
        buckets=tuple(int(t) for t in prefill_buckets),
        capture_aux_modes=(False, True) if ex._warmup_capture_aux else (False,),
        last_only_modes=(False, True),
        has_mm_modes=(False,),
        aot_repeat=2 if ex._aot is not None else 1,
    )
    aot_rep = max(1, int(plan.aot_repeat))
    bks = tuple(dict.fromkeys((-(-int(raw_tb) // cp_s)) * cp_s for raw_tb in plan.buckets if (-(-int(raw_tb) // cp_s)) * cp_s <= ex.t_max))
    if not bks:
        return (), 0

    tp_ax_p = "tp" if ("tp" in mesh_p.axis_names and ex.tp_size > 1) else None
    c_sh_p, r_sh_p = rt_mesh.make_sharding(mesh_p, (None, tp_ax_p, None)), rt_mesh.make_sharding(mesh_p, (None, tp_ax_p, None, None))
    cdim, km1 = ex.cfg.gdn_conv_dim, max(0, ex.cfg.linear_conv_kernel_dim - 1)
    nvl, dk, dv = ex.cfg.linear_num_value_heads, ex.cfg.linear_key_head_dim, ex.cfg.linear_value_head_dim
    nslots = int(ex.gdn_pool.num_slots)
    c_sds_p = sds((nslots, cdim, km1), jnp.float32, sharding=c_sh_p)
    r_sds_p = sds((nslots, nvl, dk, dv), jnp.float32, sharding=r_sh_p)
    pre_kv_sh = rt_mesh.make_sharding(mesh_p, tuple(ex.kv.prefill_spec))
    kv_sds_p = [
        sds(tuple(int(d) for d in ex.kv.layer_for_mesh(fi, is_prefill=True).shape), ex.kv.layers[fi].dtype, sharding=pre_kv_sh)
        for fi in range(ex._p_full)
    ]
    has_full = ex._p_full > 0
    s1_jobs: List[layer_compile.StagePrecompileJob] = []
    s1_meta: Dict[int, Tuple[Any, Any, Any, Any, Any]] = {}
    for tb in bks:
        desc = PrefillBucketWarmupDesc(tb, p_max, se, sb, cp_s)
        ek, efn = ex._get_embed_fn(is_prefill=True, tb=desc.tb, stage_entry=desc.stage_entry)
        ent_sds = sds((desc.tb, ex.cfg.hidden_size), jnp.bfloat16, sharding=tok_sh_p) if se else sds((desc.tb,), jnp.int32, sharding=pos_sh_p)
        pos_sds = sds((3, desc.tb), jnp.int32, sharding=mpos_sh_p) if has_full else None
        mm_emb_p, mm_mask_p = (None, None) if se else ex.zero_mm_buffers(desc.tb, tok_sh_p, pos_sh_p)
        head = (ent_sds, pos_sds) if se else (ent_sds, pos_sds, mm_emb_p, mm_mask_p)
        s1_meta[desc.tb] = (ek, desc, pos_sds, mm_emb_p, mm_mask_p)
        s1_jobs.append(layer_compile.StagePrecompileJob(ek, efn, head + (emb_p,), aot_split=layer_compile.StageAotSplit(head, emb_p, ())))
    s1_built = ex._layer_exec.precompile_stage_jobs(s1_jobs, label="qwen35_prefill:embed", workers=eff_w, use_exec_disk_cache=use_disk_cache)

    sl_sds = sds((sb,), jnp.int32, sharding=ex._rep_pre)
    cu_sds = sds((sb + 1,), jnp.int32, sharding=ex._rep_pre)
    bt_sds = sds((sb, p_max), jnp.int32, sharding=ex._rep_pre)
    act_sds_p = sds((sb,), jnp.bool_, sharding=ex._rep_pre)
    lin_sds_p = sds((sb,), jnp.int32, sharding=ex._rep_pre)
    fr_sds_p = sds((sb,), jnp.bool_, sharding=ex._rep_pre)
    last_idx_sds = sds((sb,), jnp.int32, sharding=ex._rep_pre)
    n_dec_s = jnp.int32(0)

    s2_jobs: List[layer_compile.StagePrecompileJob] = []
    s2_keys: Set[Any] = {j.key for j in s1_jobs}
    for tb in bks:
        ek, _, _, _, _ = s1_meta[tb]
        h_info, cos_info, sin_info = _compiled_out_sds(jax, s1_built[ek])
        sid_sds_p = sds((tb,), jnp.int32, sharding=pos_sh_p)
        meta_sds = (cos_info, sin_info, sl_sds, cu_sds, bt_sds, act_sds_p, lin_sds_p, fr_sds_p, sid_sds_p, n_dec_s)
        for g in ex._layer_groups:
            grp_w = tuple(layers_p[li] for li in g.layer_indices)
            grp_st_sds = tuple(((c_sds_p, r_sds_p) if ex._gdn_idx[li] >= 0 else kv_sds_p[ex._full_idx[li]]) for li in g.layer_indices)
            gk, gfn = ex._get_group_fn(g.sig, is_prefill=True, tb=tb, sb=sb, sample_weights=grp_w)
            if gk not in s2_keys:
                s2_keys.add(gk)
                s2_jobs.append(layer_compile.StagePrecompileJob(gk, gfn, (h_info, grp_st_sds, grp_w, meta_sds)))
        for emit_pn in plan.capture_aux_modes:
            epn = bool(emit_pn)
            ex._record_bucket_key(True, ("pre", tb, sb, p_max, se, False, epn, False))
            fk, ffn = ex._get_final_fn(is_prefill=True, tb=tb, compute_logits=False, emit_pre_norm=epn)
            if fk not in s2_keys:
                s2_keys.add(fk)
                s2_jobs.append(layer_compile.StagePrecompileJob(fk, ffn, (h_info, last_idx_sds, fw_p), aot_split=layer_compile.StageAotSplit((h_info, last_idx_sds), fw_p, ())))
    ex._layer_exec.precompile_stage_jobs(s2_jobs, label="qwen35_prefill:groups", workers=eff_w, use_exec_disk_cache=use_disk_cache)
    for tb in bks:
        for emit_pn in plan.capture_aux_modes:
            fk = ("prefill", "final_norm", tb, False, bool(emit_pn), ex.stage.is_last_stage)
            if fk in ex._layer_exec._compiled:
                for out_sds in jax.tree_util.tree_leaves(_compiled_out_sds(jax, ex._layer_exec._compiled[fk])):
                    if "shape" in dir(out_sds) and len(out_sds.shape) == 2:
                        prewarm_mixed_gather_for_sds(jax, out_sds, axis=0)
        if has_full:
            prewarm_mixed_gather_for_sds(jax, sds((3, tb), jnp.int32, sharding=mpos_sh_p), axis=1)

    ready_vals: List[Any] = [jax.device_put(jnp.asarray(np.zeros((sb,), np.int32)), ex._rep_pre)]
    last_idx_p = ready_vals[0]
    for tb in bks:
        ek, _, _, mm_emb_p, mm_mask_p = s1_meta[tb]
        ent_p = (
            jax.device_put(jnp.asarray(np.zeros((tb, ex.cfg.hidden_size), np.float32), jnp.bfloat16), tok_sh_p)
            if se
            else jax.device_put(jax.device_put(np.zeros((tb,), np.int32), ex.primary_device), pos_sh_p)
        )
        pos_p = jax.device_put(jnp.asarray(np.zeros((3, tb), np.int32), jnp.int32), mpos_sh_p) if has_full else None
        ready_vals.extend(v for v in (ent_p, pos_p) if v is not None)
        if ex._aot is not None:
            for _ in range(aot_rep):
                if not se:
                    x_a, _, _ = ex._layer_exec.call_executable(ek, (ent_p, pos_p, mm_emb_p, mm_mask_p, emb_p), aot_head=(ent_p, pos_p, mm_emb_p, mm_mask_p), aot_stable=emb_p, aot_tail=())
                else:
                    x_a, _, _ = ex._layer_exec.call_executable(ek, (ent_p, pos_p, emb_p), aot_head=(ent_p, pos_p), aot_stable=emb_p, aot_tail=())
                for emit_pn in plan.capture_aux_modes:
                    fk, _ = ex._get_final_fn(is_prefill=True, tb=tb, compute_logits=False, emit_pre_norm=bool(emit_pn))
                    fin_out = ex._layer_exec.call_executable(fk, (x_a, last_idx_p, fw_p), aot_head=(x_a, last_idx_p), aot_stable=fw_p, aot_tail=())
                    ready_vals.extend(v for v in fin_out if v is not None)
    for tb in bks:
        if tb not in ex.warmed_prefill_buckets:
            ex.warmed_prefill_buckets.append(tb)
    if ready_vals:
        jax.block_until_ready(ready_vals)
    return bks, len(s2_keys)


def run_qwen35_precompile_plan(
    ex: Any,
    prefill_buckets: Sequence[int],
    decode_buckets: Sequence[int],
    *,
    pps: Optional[int] = None,
    warmup_plan: Optional[PrefillWarmupPlan] = None,
    workers: int = 0,
) -> Qwen35WarmupResult:
    """Parallel, deduplicated warmup across decode and prefill buckets."""
    import numpy as np

    ex._prefill_guard_armed = False
    se = not ex.stage.is_first_stage
    p_max = int(ex.p_max if pps is None else pps)
    can_dec = (
        ex._pd_role != "prefill"
        and bool(decode_buckets)
        and not (ex.mode_cfg.decode_mode == "single" and ex.mode_cfg.prefill_mode != "single")
    )
    can_pre = (
        (ex._pd_role != "decode" or ("_warmup_capture_aux" in dir(ex) and bool(ex._warmup_capture_aux)))
        and bool(prefill_buckets)
        and not (ex.mode_cfg.prefill_mode == "single" and ex.mode_cfg.decode_mode != "single")
    )
    jax, _, jnp = w_sb.require_worker_jax()
    eff_w = _eff_workers(workers)
    use_disk_cache = str(jax.default_backend()) != "cpu"
    dec_b: Tuple[int, ...] = ()
    dec_keys = 0
    if can_dec:
        dec_b, dec_keys = _warm_decode_branch(
            ex, decode_buckets, p_max=p_max, se=se, eff_w=eff_w, use_disk_cache=use_disk_cache, jax=jax, jnp=jnp, np=np
        )
    pre_b: Tuple[int, ...] = ()
    pre_keys = 0
    if can_pre:
        pre_b, pre_keys = _warm_prefill_branch(
            ex, prefill_buckets, warmup_plan, p_max=p_max, se=se, eff_w=eff_w, use_disk_cache=use_disk_cache, jax=jax, jnp=jnp, np=np
        )
    if can_dec or can_pre:
        kv_lk = ex.kv._io_lock if (ex.kv is not None and "_io_lock" in dir(ex.kv)) else nullcontext()
        gp_lk = ex.gdn_pool._io_lock if (ex.gdn_pool is not None and "_io_lock" in dir(ex.gdn_pool)) else nullcontext()
        with kv_lk, gp_lk:
            for fi in range(ex._p_full):
                ex.kv.replace_layer(fi, rt_mesh.zero_array_preserving_sharding(ex.kv.layers[fi]))
            for gi in range(ex._p_gdn):
                ex.gdn_pool.replace_layer_pair(
                    gi,
                    rt_mesh.zero_array_preserving_sharding(ex.gdn_pool.conv[gi]),
                    rt_mesh.zero_array_preserving_sharding(ex.gdn_pool.recurrent[gi]),
                )
            if ex._gdn_conv_hist is not None and ex._gdn_rec_hist is not None:
                for gi in range(ex._p_gdn):
                    ex._gdn_conv_hist[gi] = rt_mesh.zero_array_preserving_sharding(ex._gdn_conv_hist[gi])
                    ex._gdn_rec_hist[gi] = rt_mesh.zero_array_preserving_sharding(ex._gdn_rec_hist[gi])
            ex._gdn_slot_hist_base.clear()
            ex._gdn_slot_kv_len.clear()
            ready_z = [*list(ex.kv.layers), *list(ex.gdn_pool.conv), *list(ex.gdn_pool.recurrent)]
            if ex._gdn_conv_hist is not None and ex._gdn_rec_hist is not None:
                ready_z.extend((*ex._gdn_conv_hist, *ex._gdn_rec_hist))
            if ready_z:
                jax.block_until_ready(ready_z)
    if can_pre and ex.prefill_contract.assert_no_runtime_compile:
        ex._prefill_guard_armed = True
    return Qwen35WarmupResult(
        prefill_buckets=pre_b,
        decode_buckets=dec_b,
        prefill_stage_keys=pre_keys,
        decode_stage_keys=dec_keys,
        aot_registered=len(ex._aot._plans) if ex._aot is not None else 0,
    )
