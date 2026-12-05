# -*- coding: utf-8 -*-
"""Parallel, deduplicated, zero-double-trace warmup planners for Qwen3.8 (L3, typed)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.models.qwen35.warmup_plan import _compiled_out_sds
from rtp_llm.tpu.worker.modules.base import sampling as mod_sampling
from rtp_llm.tpu.worker.runtime import aot_compile, layer_compile, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import ple_device

from . import mtp_bridge, pd_kv_wire, pool_sharding, rs_rollback
from .batch_types import _np, _ple_meta_of
from .pools_store import sync_device_pools

__all__ = [
    "DecodeRsWarmupResult", "MtpWarmupResult", "PrefillWarmupResult",
    "prewarm_runner_future_map", "prewarm_runner_kv_wire", "run_decode_rs_warmup_plan",
    "run_mtp_warmup_plan", "run_prefill_warmup_plan", "run_runner_spmd_warmup",
]


@dataclass(frozen=True)
class PrefillWarmupResult:
    buckets: Tuple[int, ...]
    unique_group_keys: int
    stage_keys: int
    aot_registered: int


@dataclass(frozen=True)
class DecodeRsWarmupResult:
    warmed: Tuple[Tuple[int, int, int, bool], ...]
    group_keys: int
    stage_keys: int
    aot_registered: int


@dataclass(frozen=True)
class MtpWarmupResult:
    warmed: Tuple[Tuple[int, int, int], ...]
    commit_keys: int
    propose_keys: int
    sample_keys: int
    bridge_keys: int


def _eff_workers(workers: int) -> int:
    return int(workers) if int(workers) > 0 else aot_compile.default_precompile_workers()


def _get_or_build_ple_fn(ex: Any, t_pad: int) -> Tuple[Tuple[Any, ...], Any]:
    pk = ("prefill", "ple_lookup", int(t_pad))

    def _build_ple() -> Any:
        P, pax, n_rk, jnp = ex._P, ex._pool_ax, ex._pool_n, ex._jnp
        scales, metas, n_ple = ex._ple_scales, ex._ple_dev_meta, len(ex._ple_layers)

        def _ple_run(shards_in: Any, hids_in: Any) -> Any:
            rows = [
                ple_device.sharded_ple_lookup_body(
                    jnp, ex._lax, shards_in[pi], hids_in[0][pi], scales[pi],
                    rows_per_rank=metas[pi][0], pack_rows=metas[pi][1], head_dim=metas[pi][2],
                    axis_name=pax, n_ranks=n_rk, ple_dtype=metas[pi][3],
                )
                for pi in range(n_ple)
            ]
            return jnp.stack(rows, axis=0)[None, ...]

        return spmd_mesh.shard_map_compat(
            ex._jax, _ple_run, mesh=ex._mesh, in_specs=((P(pax),) * n_ple, P(pax, None)), out_specs=P(pax, None),
        )

    return pk, ex._layer_exec.get_or_build(pk, _build_ple)


def _ple_host_sds(ex: Any, t_pad: int) -> Any:
    jax, jnp, plyrs = ex._jax, ex._jnp, ex._ple_layers
    if not plyrs:
        return jax.ShapeDtypeStruct((1,), jnp.float32, sharding=ex._sharding_repl)
    metas = [_ple_meta_of(ex._layers[l].ple_lookup) for l in plyrs]
    modes = [
        (None if any(s is None for s in m[0].shards) else m[0].ple_dtype)
        if (m is not None and type(m[0]) is ple_device.PleTableDevice)
        else (m[0].ple_dtype if (m is not None and type(m[0]) is ple_device.PleTableMmap) else None)
        for m in metas
    ]
    if all(mode == "BF16" for mode in modes):
        dt = jnp.uint16
    elif all(mode == "F8_E4M3" for mode in modes):
        dt = jnp.uint8
    else:
        w0 = ex._layers[plyrs[0]].ple
        dt = jnp.bfloat16 if ("key_proj" in dir(w0) and jnp.asarray(w0.key_proj).dtype != jnp.float32) else jnp.float32
    dim = int(ex.cfg.ple_embed_dim)
    if ex._pool_ax is not None:
        return jax.ShapeDtypeStruct((ex._pool_n, len(plyrs), t_pad // ex._pool_n, dim), dt, sharding=ex._sharding_tok)
    return jax.ShapeDtypeStruct((len(plyrs), t_pad, dim), dt, sharding=ex._sharding_repl)


def run_prefill_warmup_plan(
    ex: Any, buckets: Optional[Sequence[int]] = None, *, capture_aux: Any = False,
    last_only_modes: Sequence[bool] = (False, True), workers: int = 0,
) -> PrefillWarmupResult:
    """Deduplicated parallel prefill warmup across buckets/modes with zero extra full forwards."""
    jax, jnp, cfg = ex._jax, ex._jnp, ex.cfg
    bks = tuple(dict.fromkeys(int(ex._bucket_for(int(b))) for b in buckets)) if buckets is not None else tuple(int(b) for b in ex._q_buckets)
    modes = (capture_aux,) if type(capture_aux) is bool else tuple(bool(m) for m in capture_aux)
    eff_w, c_rat = _eff_workers(workers), max(1, int(cfg.indexer_compress_ratio))
    ple_on_tpu, pad_page = bool(ex._ple_layers and ex._ple_dev_shards), max(0, ex._kv_num_blocks - 1)
    ex._assert_no_runtime_compile = ex._guard_armed = False

    stage1_jobs: List[layer_compile.StagePrecompileJob] = []
    stage1_meta: Dict[int, Tuple[Any, ...]] = {}
    emb_w = ex._embed_tp if ex._is_tp_sp else ex._embed_bf16
    s_1d, s_tok, s_rep = ex._sharding_1d, ex._sharding_tok, ex._sharding_repl
    sds = jax.ShapeDtypeStruct
    use_mp = bool(ex._opt_flags.meta_pack) if "_opt_flags" in dir(ex) else False
    try:
        for t_pad in bks:
            mm_emb_d, mm_mask_d = ex._zero_mm(t_pad)
            ek, efn = ex._get_embed_fn(t_pad)
            if use_mp:
                from . import prefill_meta_pack

                lay = prefill_meta_pack.build_meta_layout(t_pad, ex._s_max, ex._p_max)
                packed_d = sds((lay.total,), jnp.int32, sharding=s_rep)
                eh_mp = (packed_d, mm_emb_d)
                stage1_jobs.append(layer_compile.StagePrecompileJob(ek, efn, eh_mp + (emb_w,), aot_split=layer_compile.StageAotSplit(eh_mp, emb_w, ())))
                stage1_meta[t_pad] = (ek,)
            else:
                ids_d = sds((t_pad,), jnp.int32, sharding=(s_rep if ex._is_tp_sp else s_1d))
                pos_d, sids_d = sds((t_pad,), jnp.int32, sharding=s_1d), sds((t_pad,), jnp.int32, sharding=s_1d)
                val_d, sts_d = sds((t_pad,), jnp.bool_, sharding=s_1d), sds((t_pad,), jnp.bool_, sharding=s_1d)
                rp_t3_d = sds((t_pad, 3), jnp.int32, sharding=s_tok)
                eh = (ids_d, pos_d, rp_t3_d, sids_d, val_d, sts_d, mm_emb_d, mm_mask_d)
                stage1_jobs.append(layer_compile.StagePrecompileJob(ek, efn, eh + (emb_w,), aot_split=layer_compile.StageAotSplit(eh, emb_w, ())))
                stage1_meta[t_pad] = (ek, pos_d, rp_t3_d, sids_d, val_d, sts_d)
            if ple_on_tpu:
                pk, pfn = _get_or_build_ple_fn(ex, t_pad)
                n_ple, lkp0 = len(ex._ple_layers), ex._layers[ex._ple_layers[0]].ple_lookup
                n_h = int(lkp0.n_heads) if "n_heads" in dir(lkp0) else max(1, int(cfg.ngram_size) - 1) * int(cfg.heads_per_ngram)
                hids_d = sds((ex._pool_n, n_ple, t_pad // ex._pool_n, n_h), jnp.int32, sharding=s_tok)
                stage1_jobs.append(layer_compile.StagePrecompileJob(pk, pfn, (ex._ple_dev_shards, hids_d), aot_split=layer_compile.StageAotSplit((), ex._ple_dev_shards, (hids_d,))))

        use_disk_cache = str(jax.default_backend()) != "cpu"
        stage1_built = ex._layer_exec.precompile_stage_jobs(
            stage1_jobs, label="qwen38_prefill:stages1", workers=eff_w, use_exec_disk_cache=use_disk_cache,
        )
        pt_d, kv_d = sds((ex._s_max, ex._p_max), jnp.int32, sharding=s_rep), sds((ex._s_max,), jnp.int32, sharding=s_rep)
        ob0_d, scal_d = sds((3,), jnp.int32, sharding=s_rep), sds((3,), jnp.int32, sharding=s_rep)
        slots_d, lt_d = sds((ex._s_max,), jnp.int32, sharding=s_rep), sds((ex._s_max,), jnp.int32, sharding=s_rep)
        m_flat = ex._scan_pack.m_flat

        stage2_jobs: List[layer_compile.StagePrecompileJob] = []
        verify_targets: Dict[Any, Any] = {}
        grp_keys_seen: Set[Any] = set()
        stage_keys_seen: Set[Any] = {j.key for j in stage1_jobs}

        for t_pad in bks:
            ek = stage1_meta[t_pad][0]
            if use_mp:
                (
                    h_info, cpm_info, pos_d, rp_t3_d, sids_d, val_d, sts_d,
                    pos_all_d, sids_all_d, val_all_d, rp_all_d,
                    pt_d, kv_d, ob0_d, scal_d, tr_d, sts_all_d, slots_d, lt_d,
                ) = _compiled_out_sds(jax, stage1_built[ek])
            else:
                _, pos_d, rp_t3_d, sids_d, val_d, sts_d = stage1_meta[t_pad]
                h_info, cpm_info = _compiled_out_sds(jax, stage1_built[ek])
                pos_all_d, sids_all_d = sds((t_pad,), jnp.int32, sharding=s_rep), sds((t_pad,), jnp.int32, sharding=s_rep)
                val_all_d, sts_all_d = sds((t_pad,), jnp.bool_, sharding=s_rep), sds((t_pad,), jnp.bool_, sharding=s_rep)
                rp_all_d, tr_d = sds((t_pad, 3), jnp.int32, sharding=s_rep), sds((), jnp.int32, sharding=s_rep)
            ple_info = _compiled_out_sds(jax, stage1_built[("prefill", "ple_lookup", int(t_pad))]) if ple_on_tpu else _ple_host_sds(ex, t_pad)
            base_meta = (pos_d, rp_t3_d, sids_d, val_d, sts_d, ple_info, cpm_info, pos_all_d, sids_all_d, val_all_d, rp_all_d, pt_d, kv_d, ob0_d, scal_d, tr_d)
            nb_pad = (t_pad // c_rat) + 1
            for grp, (ps_g, psc_g, gs_g, qs_g) in zip(ex._head_groups + ex._tail_groups, ex._grp_slot_meta):
                gk, gfn = ex._get_group_fn(grp.sig, tuple(ex._layer_w_specs[i] for i in grp.layer_indices), t_pad, nb_pad=nb_pad)
                if gk not in grp_keys_seen:
                    grp_keys_seen.add(gk)
                    grp_st, grp_w = ex._get_group_store_state(grp), tuple(ex._layer_w[i] for i in grp.layer_indices)
                    verify_targets[gk] = grp_st
                    stage2_jobs.append(layer_compile.StagePrecompileJob(gk, gfn, (h_info, grp_st, grp_w, base_meta + (ps_g, psc_g, gs_g, qs_g, sts_all_d, slots_d))))
            if ex._scan_groups:
                gk_s, gfn_s = ex._get_group_fn(ex._scan_groups[0].sig, ex._scan_w_specs, t_pad, nb_pad=nb_pad, scan_k=len(ex._scan_groups))
                if gk_s not in grp_keys_seen:
                    grp_keys_seen.add(gk_s)
                    scan_st = tuple(ex._get_group_store_state(g) for g in ex._scan_groups)
                    ps_s, psc_s, gs_s, qs_s = ex._scan_slot_meta
                    verify_targets[gk_s] = scan_st
                    stage2_jobs.append(layer_compile.StagePrecompileJob(gk_s, gfn_s, (h_info, scan_st, ex._scan_w, base_meta + (ps_s, psc_s, gs_s, qs_s, sts_all_d, slots_d))))
            for cap in modes:
                lo_list = (False,) if cap else tuple(bool(x) for x in last_only_modes)
                for lo in lo_list:
                    ex._compiled_keys.add((int(t_pad), bool(cap), bool(lo)))
                    fk, ffn = ex._get_final_fn(t_pad, cap, lo)
                    if fk not in stage_keys_seen:
                        stage_keys_seen.add(fk)
                        stage2_jobs.append(layer_compile.StagePrecompileJob(fk, ffn, (h_info, m_flat, lt_d), aot_split=layer_compile.StageAotSplit((h_info,), m_flat, (lt_d,))))
                if cap:
                    fk_s, ffn_s = ex._get_final_fn(t_pad, True, False, last_only_sample=True)
                    if fk_s not in stage_keys_seen:
                        stage_keys_seen.add(fk_s)
                        stage2_jobs.append(layer_compile.StagePrecompileJob(fk_s, ffn_s, (h_info, m_flat, lt_d), aot_split=layer_compile.StageAotSplit((h_info,), m_flat, (lt_d,))))

        stage2_built = ex._layer_exec.precompile_stage_jobs(
            stage2_jobs, label="qwen38_prefill:stages2", workers=eff_w, use_exec_disk_cache=use_disk_cache,
        )
        cur_backend = str(jax.default_backend())
        is_tpu = ex._pool_ax is not None and cur_backend == "tpu"
        for gk, st_tree in verify_targets.items():
            if gk in stage2_built:
                ex._compiled_backend_by_key[gk] = cur_backend
            if gk not in ex._verified_donated_groups:
                if is_tpu and gk in stage2_built and (comp := stage2_built[gk]) is not None and "memory_analysis" in dir(comp):
                    shard_bytes = sum(int(a.addressable_shards[0].data.nbytes) for a in jax.tree_util.tree_leaves(st_tree) if a.addressable_shards)
                    pool_sharding.verify_donated_alias_bytes(comp, shard_bytes)
                ex._verified_donated_groups.add(gk)
        if ex._s_max > 1 and (any(bool(lo) for lo in last_only_modes) or any(bool(m) for m in modes)):
            from rtp_llm.tpu.worker.modules.base import sampling

            dummy_smp = jax.device_put(jnp.zeros((int(ex._s_max), int(cfg.hidden_size)), jnp.float32), s_rep)
            slice_warmed = [sampling._slice_rows(jax, dummy_smp, k) for k in range(1, int(ex._s_max))]
            if slice_warmed:
                jax.block_until_ready(slice_warmed)
    finally:
        np = _np()
        if "warmup_slot_io" in dir(ex.store):
            ex.store.warmup_slot_io(0)
        if ex._pool_ax is not None:
            for grp in (*ex._head_groups, *ex._scan_groups, *ex._tail_groups):
                ex._set_group_store_state(grp, ex._get_group_store_state(grp))
        if "warmup_slot_io" in dir(ex.store):
            ex.store.warmup_slot_io(0)
        ex.store.zero_slot(0)
        for tbl in (ex.store.qsa_k, ex.store.qsa_v, ex.store.indexer_fp8, ex.store.indexer_scale, ex.store.indexer):
            for lyr in list(tbl):
                arr = tbl[lyr]
                if type(arr) is np.ndarray:
                    arr[pad_page] = 0
                elif "at" in dir(arr):
                    tbl[lyr] = arr.at[pad_page].set(0)
        if ex._runner_pools is not None:
            sync_device_pools(ex._runner_pools, ex.store)
        if ex._pool_ax is not None:
            for grp in (*ex._head_groups, *ex._scan_groups, *ex._tail_groups):
                ex._get_group_store_state(grp)
    ex._assert_no_runtime_compile = ex._guard_armed = True
    return PrefillWarmupResult(bks, len(grp_keys_seen), len(stage_keys_seen), len(ex._aot._plans) if ex._aot is not None else 0)


def run_decode_rs_warmup_plan(
    ex: Any, buckets: Optional[Sequence[int]] = None, *, q_ladder: Sequence[int] = (1,),
    capture_aux_modes: Sequence[bool] = (False,), workers: int = 0, pps_ladder: Optional[Sequence[int]] = None,
) -> DecodeRsWarmupResult:
    """Batch ALL decode_rs group + embed + final_norm jobs directly on SSOT store shapes."""
    sync_store = not (
        ex._store is not None
        and ex._store._active_mesh is not None
        and len(list(ex._store._active_mesh.devices.flat)) > int(ex._n)
    )
    ex.ensure_weights_placed(sync_store=sync_store)
    assert ex._scan_pack is not None
    jax, xp = ex._jax, ex._xp
    valid_b = [int(b) for b in (ex._buckets if buckets is None else buckets) if int(b) % ex._n == 0]
    eff_w = _eff_workers(workers if int(workers) > 1 else 0)
    meta_by_sig = {grp.sig: meta for grp, meta in zip(ex._layer_groups, ex._group_meta)}
    n_ple = len(ex._ple_layers)
    lkp0 = ex._layers[ex._ple_layers[0]].ple_lookup if n_ple > 0 else None
    n_h_ple = (int(lkp0.n_heads) if (lkp0 is not None and "n_heads" in dir(lkp0)) else max(1, int(ex._cfg.ngram_size) - 1) * int(ex._cfg.heads_per_ngram)) if n_ple > 0 else 0
    ple_cols = n_h_ple if ex._ple_on_device else int(ex._cfg.ple_embed_dim)
    ple_dt = xp.int32 if ex._ple_on_device else xp.float32
    sh_pool = ex._store_pool_sharded()
    st_sh = ex._shard_b if sh_pool else ex._repl
    pm_sds: Dict[str, Dict[int, Any]] = {}
    for kind, lyr in ex._order:
        arr = ex._store._by_kind[kind][lyr]
        pm_sds.setdefault(kind, {})[lyr] = jax.ShapeDtypeStruct(tuple(int(d) for d in arr.shape), arr.dtype, sharding=st_sh)

    if "_opts" in dir(ex) and ex._opts.kv_len_buckets:
        from . import rs_layout
        raw_pps = {
            rs_layout.select_kv_cap(ex._opts.kv_len_buckets, int(tb), ex._page_tokens, ex._p_max)
            for tb in ex._opts.kv_len_buckets
        } | {int(ex._p_max)}
        if pps_ladder is not None:
            raw_pps |= {min(int(ex._p_max), max(1, int(p))) for p in pps_ladder}
        eff_pps: Tuple[int, ...] = tuple(sorted(raw_pps))
    else:
        del pps_ladder
        eff_pps = (int(ex._p_max),)

    all_jobs: List[layer_compile.StagePrecompileJob] = []
    seen_keys, grp_keys, stage_keys, warmed = set(), set(), set(), []
    use_disk_cache = str(jax.default_backend()) != "cpu"
    sds = jax.ShapeDtypeStruct
    cap_t0_ok = ex._store is not None and rs_rollback.can_capture_tok0(jax, ex._store._by_kind, ex._n)
    try:
        for b in valid_b:
            b_loc = b // ex._n
            kvl_s = sds((b,), xp.int32, sharding=ex._repl)
            sl_s = sds((b,), xp.int32, sharding=ex._repl)
            fr_s = sds((b,), xp.bool_, sharding=ex._repl)
            ob_s = sds((3, b), xp.int32, sharding=ex._repl)
            for qq in (int(q) for q in q_ladder):
                h_sds = sds((b * qq, int(ex._cfg.hc_dim)), xp.float32, sharding=ex._shard_b)
                pd_sds = sds((ex._n, n_ple, b_loc * qq, ple_cols) if n_ple > 0 else (ex._n, 1), ple_dt, sharding=ex._shard_b)
                tok_s = sds((b * qq,), xp.int32, sharding=ex._repl)
                rp_s = sds((3, b, qq), xp.int32, sharding=ex._repl)
                ek, efn = ex._get_embed_fn(b, qq)
                if ek not in seen_keys:
                    seen_keys.add(ek)
                    stage_keys.add(ek)
                    all_jobs.append(layer_compile.StagePrecompileJob(ek, efn, (tok_s, ex._emb_stable), aot_split=layer_compile.StageAotSplit((tok_s,), ex._emb_stable, ())))
                use_ptk = ("_opts" in dir(ex) and ex._opts.verify_rollback == "per_token")
                cap_t0_modes = (False,) if use_ptk else ((False, True) if (qq > 1 and True in (bool(c) for c in capture_aux_modes) and cap_t0_ok) else (False,))
                cap_k_modes = (qq,) if (use_ptk and qq > 1) else (0,)
                for eff_p in eff_pps:
                    bt_s = sds((b, eff_p), xp.int32, sharding=ex._repl)
                    for hf_m in (False, True):
                        for cap_t0 in cap_t0_modes:
                            for cap_k in cap_k_modes:
                                for grp in ex._layer_groups:
                                    w_g, sp_g, p_geom, p_sl_g, p_sc_g = meta_by_sig[grp.sig]
                                    gk, gfn = ex._get_group_fn(grp.sig, sp_g, b, qq, p_geom, has_fresh=hf_m, capture_tok0=cap_t0, sharded_pool=sh_pool, p_max_ov=eff_p, capture_k=cap_k)
                                    if gk not in seen_keys:
                                        seen_keys.add(gk)
                                        grp_keys.add(gk)
                                        all_jobs.append(layer_compile.StagePrecompileJob(gk, gfn, (h_sds, ex._group_state_rs(grp, pm_sds, sharded_pool=False), w_g, (bt_s, kvl_s, sl_s, fr_s, rp_s, ob_s, pd_sds, p_sl_g, p_sc_g))))
                    for cap in (bool(c) for c in capture_aux_modes):
                        fk, ffn = ex._get_final_fn(b, qq, cap)
                        if fk not in seen_keys:
                            seen_keys.add(fk)
                            stage_keys.add(fk)
                            all_jobs.append(layer_compile.StagePrecompileJob(fk, ffn, (h_sds, ex._m_flat_stable), aot_split=layer_compile.StageAotSplit((h_sds,), ex._m_flat_stable, ())))
                        w_item = (b, qq, eff_p, cap)
                        warmed.append(w_item)
                        ex._compiled.setdefault(w_item, 0.0)
        ex._layer_exec.precompile_stage_jobs(
            all_jobs, label="qwen38_decode:warmup", workers=eff_w, use_exec_disk_cache=use_disk_cache,
        )
    finally:
        ex._zero_warmup_kv_and_scratch()
    ex._warmed_keys = list(warmed)
    return DecodeRsWarmupResult(tuple(warmed), len(grp_keys), len(stage_keys), len(ex._aot._plans) if ex._aot is not None else 0)


def run_mtp_warmup_plan(
    face: Any, pps: Optional[int] = None, *, pps_ladder: Optional[Sequence[int]] = None,
    propose_steps: Optional[Sequence[int]] = None, include_propose_modes: Sequence[bool] = (False, True),
    include_prefill_q_buckets: bool = True,
    bridge_prewarm_fn: Optional[Callable[[Any, Sequence[int], Sequence[int], Sequence[int]], Optional[Sequence[Tuple[Any, Any, Tuple[Any, ...]]]]]] = None,
    workers: int = 0,
) -> MtpWarmupResult:
    """Parallelize MTP commit + prefill Q buckets + propose + sampling + optional bridge prewarm on SSOT."""
    del pps, pps_ladder
    jax, xp = face._jax, face._xp
    if propose_steps is not None:
        steps_list = tuple(sorted({max(1, int(s)) for s in propose_steps}))
    elif face._default_propose_steps:
        steps_list = face._default_propose_steps
    else:
        qs = {max(1, int(q) - 1) for q in face.q_buckets if int(q) > 1}
        if 6 in face.q_buckets:
            qs.add(4)
        steps_list = tuple(sorted(qs)) or (1,)

    q_seen: Dict[int, None] = {int(q): None for q in face.q_buckets}
    if include_prefill_q_buckets:
        for q in mtp_bridge._PREFILL_Q_BUCKETS:
            q_seen.setdefault(int(q), None)
    q_list, eff_w, pp = tuple(q_seen.keys()), _eff_workers(workers), int(face.p_max)
    pools_sds = tuple(jax.ShapeDtypeStruct(tuple(int(d) for d in p.shape), p.dtype, sharding=face._repl) for p in face._pools)
    jobs: List[layer_compile.StagePrecompileJob] = []
    commit_aot_splits: List[Tuple[Tuple[Any, ...], Tuple[Any, ...], layer_compile.StageAotSplit]] = []
    propose_aot_splits: List[Tuple[Any, layer_compile.StageAotSplit]] = []
    propose_keys: Set[Any] = set()
    warmed: List[Tuple[int, int, int]] = []
    bridge_jobs: List[Tuple[Any, Any, Tuple[Any, ...]]] = []

    sds = jax.ShapeDtypeStruct
    for b in face.buckets:
        kvl_s = sds((b,), xp.int32, sharding=face._repl)
        ql_s = sds((b,), xp.int32, sharding=face._repl)
        bt_s = sds((b, pp), xp.int32, sharding=face._repl)
        sl_s = sds((b,), xp.int32, sharding=face._repl)
        frz_s = sds((), xp.int32, sharding=face._repl)
        for q in q_list:
            key_step, fn_step = ("mtp_step", int(b), int(q)), face._step_fn(b, q, with_mm=False)
            tok_s = sds((b * q,), xp.int32, sharding=face._repl)
            pos_s = sds((b * q,), xp.int32, sharding=face._repl)
            hi_s = sds((b * q, int(face.cfg.hc_dim)), xp.float32, sharding=face._shard_b)
            tk_s = face._topk_buf(b, q)
            dyn_s = (tok_s, pos_s, kvl_s, ql_s, bt_s, sl_s, frz_s, hi_s, tk_s)
            jobs.append(layer_compile.StagePrecompileJob(key_step, fn_step, dyn_s + (face._jw_stable,) + pools_sds))
            commit_aot_splits.append((key_step, ("mtp_dp_ep", int(b), int(q)), layer_compile.StageAotSplit(dyn_s, face._jw_stable, pools_sds)))
            warmed.append((int(b), int(q), pp))
        tok_p = sds((b,), xp.int32, sharding=face._repl)
        pos_p = sds((b,), xp.int32, sharding=face._repl)
        hi_p = sds((b, int(face.cfg.hc_dim)), xp.float32, sharding=face._shard_b)
        tk_p = face._topk_buf(b, 1)
        dyn_p = (tok_p, pos_p, kvl_s, ql_s, bt_s, sl_s, hi_p, tk_p)
        for st_n in steps_list:
            for inc_seed in (bool(x) for x in include_propose_modes):
                key_p = ("mtp_propose", int(b), int(st_n), True, False, inc_seed)
                fn_p = face._propose_fn(b, st_n, True, False, include_seed_tok=inc_seed)
                propose_keys.add(key_p)
                sp_p = layer_compile.StageAotSplit(dyn_p, face._propose_stable, pools_sds)
                propose_aot_splits.append((key_p, sp_p))
                jobs.append(layer_compile.StagePrecompileJob(key_p, fn_p, dyn_p + (face._propose_stable,) + pools_sds, aot_split=sp_p))

    if bridge_prewarm_fn is not None and (extra := bridge_prewarm_fn(face, face.buckets, q_list, (pp,))):
        for item in extra:
            bridge_jobs.append((item[0], item[1], tuple(item[2])))
            jobs.append(layer_compile.StagePrecompileJob(item[0], item[1], tuple(item[2])))

    built = face._layer_exec.precompile_stage_jobs(
        jobs, label="qwen38_mtp:warmup", workers=eff_w, use_exec_disk_cache=(str(jax.default_backend()) != "cpu"),
    )
    if face._aot is not None:
        for lkey, akey, sp in commit_aot_splits:
            if lkey in built and (comp := built[lkey]) is not None:
                face._aot.register_compiled(akey, comp, sp.head, sp.stable, sp.tail)
        for pkey, sp in propose_aot_splits:
            if pkey in built and (comp := built[pkey]) is not None:
                face._aot.register_compiled(pkey, comp, sp.head, sp.stable, sp.tail)
    def _wrap_upd(comp_fn: Any, jit_fn: Any, sa_shape: Tuple[int, ...]) -> Any:
        return lambda ls, lm, sa, mo, fin2d: comp_fn(ls, lm, sa, mo, fin2d) if tuple(sa.shape) == sa_shape else jit_fn(ls, lm, sa, mo, fin2d)

    for bkey, bfn, bargs in bridge_jobs:
        comp = built[bkey] if bkey in built else None
        if comp is None:
            continue
        if type(bkey) is tuple and bkey[0] == "dev_upd_last_pad":
            face._greedy_jits[bkey] = _wrap_upd(comp, bfn, tuple(int(d) for d in bargs[2].shape))
        elif bkey not in face._greedy_jits or (type(bkey) is tuple and bkey[0] in ("mtp_bridge_single", "mtp_bridge_post")):
            face._greedy_jits[bkey] = comp

    np = _np()
    samp_inputs = [face._place_repl(np.zeros((int(b), int(face.cfg.hidden_size)), np.float32)) for b in face.buckets]
    if len(samp_inputs) > 1 and eff_w > 1:
        with ThreadPoolExecutor(max_workers=min(eff_w, len(samp_inputs)), thread_name_prefix="rtp-tpu-mtp-samp") as pool:
            for fut in [pool.submit(mod_sampling.compiled_greedy_sample_chunked, x_d, face._lm_head_nk) for x_d in samp_inputs]:
                fut.result()
    else:
        for x_d in samp_inputs:
            mod_sampling.compiled_greedy_sample_chunked(x_d, face._lm_head_nk)

    face._warmed_keys = list(warmed)
    return MtpWarmupResult(tuple(warmed), len(commit_aot_splits), len(propose_keys), len(face.buckets), len(bridge_jobs))


def run_runner_spmd_warmup(
    runner: Any, spmd: Any, *, defer_ple: bool, trim_fn: Any,
    pub_key: Any = None, pub_ev: Any = None, peer_clone_mod: Any = None,
) -> Any:
    """Execute PLE materialization, prefill/decode warmups, and consolidated memory trims."""
    cap_aux = bool(runner.mtp_enabled)
    if runner._prefill_spmd is not None:
        runner._release_unstacked_moe_buffers(early_for_shared_rs=True)
        if pub_key is not None and pub_ev is not None and peer_clone_mod is not None:
            peer_clone_mod.register_peer_trunk(pub_key, runner._device_weights, runner._prefill_spmd)
            peer_clone_mod.finish_peer_publish(pub_key, pub_ev)
            pub_ev = None
    elif runner._decode_rs is not None:
        runner._decode_rs.ensure_weights_placed()
        runner._release_unstacked_moe_buffers()
    if defer_ple and runner._device_weights is not None:
        runner._release_unstacked_moe_buffers(early_for_shared_rs=True)
        ex_m = runner._prefill_spmd if runner._prefill_spmd is not None else runner._decode_rs
        m_obj = ex_m._mesh if ex_m is not None else None
        ple_devs = list(m_obj.devices.flat) if m_obj is not None else (runner._decode_rs._devices if runner._decode_rs is not None else None)
        if runner._device_weights.materialize_tpu_ple(devices=ple_devs, preserve_device_order=(m_obj is not None)):
            runner._refresh_ple_lookups()
            trim_fn("after_ple_tpu")
    pc_w = int(spmd.precompile_workers) if int(spmd.precompile_workers) > 0 else aot_compile.precompile_workers_from(runner.config)
    if runner._prefill_spmd is not None and (spmd.spmd_prefill_active or spmd.prefill_token_buckets or spmd.aot_dispatch or spmd.enable_cuda_graph):
        runner._prefill_spmd.warmup(spmd.prefill_token_buckets or None, capture_aux=(False, True) if cap_aux else (False,), workers=pc_w)
    if runner._decode_rs is not None and (spmd.enable_cuda_graph or spmd.aot_dispatch or (runner.features.decode_jit and runner.features.segment_jit)):
        sync_store = not (
            runner._store is not None
            and runner._store._active_mesh is not None
            and len(list(runner._store._active_mesh.devices.flat)) > int(runner._decode_rs._n)
        )
        runner._decode_rs.ensure_weights_placed(sync_store=sync_store)
        runner._release_unstacked_moe_buffers()
        n_rs = runner._decode_rs._n
        raw_bks = (runner.config["decode_buckets"] if "decode_buckets" in runner.config else None) or runner.features.segment_jit_buckets
        bks = tuple(sorted({max(n_rs, ((int(b) + n_rs - 1) // n_rs) * n_rs) for b in raw_bks})) if raw_bks else (tuple(b for b in runner._decode_rs._buckets if b % n_rs == 0)[:2] or (n_rs,))
        gen_c = int((runner.config["gen_num_per_cycle"] if "gen_num_per_cycle" in runner.config else None) or 3)
        q_lad, c_modes = ((1, gen_c + 1), (False, True)) if cap_aux else ((1,), (False,))
        runner._decode_rs.warmup(bks, q_ladder=q_lad, capture_aux_modes=c_modes, workers=pc_w)
        if runner.pools is not None and runner._store is not None:
            sync_device_pools(runner.pools, runner._store)
    runner._release_unstacked_moe_buffers()
    prewarm_runner_kv_wire(runner)
    trim_fn("after_warmup")
    return pub_ev


def prewarm_runner_kv_wire(runner: Any) -> None:
    """Precompile bucketed pd_wire / pd_kv_wire gather kernels for zero runtime kv_read compiles."""
    if runner.pools is None or runner.qwen38_config is None:
        return
    p, st, cfg = runner.pools, runner._store, runner.qwen38_config
    caps = (1, 2, 4, 8, 16, 32, 64)
    kv_arrs: List[Any] = []
    row_specs: List[Tuple[Any, bool]] = []
    for l in cfg.full_attn_layers:
        li = int(l)
        k_a, v_a = p.kv(li)
        idx_a = st.indexer[li] if st is not None else p.indexer(li)
        kv_arrs.extend((k_a, v_a, idx_a))
        row_specs.append((idx_a, True))
        if st is not None and li in st.ring:
            row_specs.append((st.ring[li], False))
    sdt = str((runner.config["ssm_state_dtype"] if "ssm_state_dtype" in runner.config else None) or "float32")
    cdt = str((runner.config["conv_state_dtype"] if "conv_state_dtype" in runner.config else None) or "float32")
    for l in cfg.gdn_layers:
        li = int(l)
        rec_a, conv_a = (st.gdn_recurrent[li], st.gdn_conv[li]) if st is not None else (p.recurrent(li), p.conv(li))
        row_specs.extend(((rec_a, sdt == "bfloat16"), (conv_a, cdt == "bfloat16")))
    for l in cfg.ple_layers:
        li = int(l)
        row_specs.append((st.ple_conv[li] if st is not None else p.ple_conv(li), True))
    pd_wire.prewarm_kv_gather(kv_arrs, caps=caps)
    pd_kv_wire.prewarm_row_slice_jits(row_specs, caps=caps)


def prewarm_runner_future_map(runner: Any) -> None:
    """Prewarm greedy sampling and future-token map helpers when token substitution is active."""
    if not (runner.weights_ready and runner._decode_rs is not None and runner.token_substitutor is not None and runner.token_substitutor.enabled):
        return
    lm_w = None
    if runner._mtp_device_obj is not None:
        lm_w = runner._mtp_device_obj._lm_head_nk
    elif runner._seg_weights is not None and runner._seg_weights.has_lm_head():
        lm_w = runner._lm_head_repl.setdefault(
            id(runner._decode_rs._repl),
            runner._decode_rs._put(runner._seg_weights.lm_head(), runner._decode_rs._repl),
        )
    elif runner.qwen38_config is not None and runner.qwen38_config.tie_word_embeddings:
        lm_w = runner._decode_rs.embed_bf16()
    if lm_w is None:
        return
    eff_bks = tuple(sorted({1, int(runner._decode_rs._n)} | {int(b) for b in (runner.decode_buckets or ()) if int(b) > 0}))
    runner.prewarm_sampling_and_future_map(
        buckets=eff_bks,
        lm_head=lm_w,
        hidden_size=int(runner.qwen38_config.hidden_size),
        sharding_or_device=runner._decode_rs._repl,
        hidden_sharding=runner._decode_rs._repl,
        warm_rows=(int(runner.token_substitutor.layout.row_width) > 1),
        prewarm_pad_rows=True,
    )
