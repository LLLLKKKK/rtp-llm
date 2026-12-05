# -*- coding: utf-8 -*-
"""Extracted SPMD draft commit/propose loop factories for GLM-5.3 MTP & 2-Graph."""
from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

from rtp_llm.tpu.worker.models.glm53.config import (
    TOPK,
    Glm53Geometry,
    Glm53SpmdPlan,
    _phase_axes,
    build_pool_pspecs,
    step_meta_layout,
)
from rtp_llm.tpu.worker.models.glm53.exec_spmd_meta import _unpack_step_meta
from rtp_llm.tpu.worker.modules.base.head_ops import _greedy_sample_head_jax, _head_w_pspec, _hw_shard_info
from rtp_llm.tpu.worker.models.glm53.config import build_jw_pspecs
from rtp_llm.tpu.worker.models.glm53.layer_ops import eval_ep_moe, run_layer_core
from rtp_llm.tpu.worker.models.glm53.types import Glm53DraftJaxWeights
from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.modules.base import norms
from rtp_llm.tpu.worker.modules.speculative import mtp
from rtp_llm.tpu.worker.runtime import aot_compile
from rtp_llm.tpu.worker.weights import spec_bind as sbind
from rtp_llm.tpu.worker.runtime import spmd_mesh

__all__ = [
    "_build_pad_h_fn",
    "_draft_commit_layer",
    "_draft_pspecs",
    "_make_spmd_draft_propose_fn",
    "_make_spmd_draft_step_fn",
    "_make_spmd_round_fn",
    "_propose_loop",
]


def _draft_pspecs(dw: Glm53DraftJaxWeights, *, tp_ax: Optional[str], ep_ax: Any, ep_sz: int) -> Glm53DraftJaxWeights:
    ps = build_jw_pspecs(dw, tp_axis=tp_ax, ep_axis=ep_ax)
    return Glm53DraftJaxWeights(
        layer=ps.layer,
        enorm=ps.enorm,
        hnorm=ps.hnorm,
        eh_proj=ps.eh_proj,
        head_norm=ps.head_norm,
        embed=ps.embed,
        head_w=_head_w_pspec(dw.head_w, ep_ax=ep_ax, ep_sz=ep_sz),
    )


def _draft_commit_layer(
    jnp: Any,
    *,
    geom: Glm53Geometry,
    plan: Glm53SpmdPlan,
    dsa: Any,
    dw: Glm53DraftJaxWeights,
    tok_meta: Any,
    paired_h: Any,
    u: Any,
    mn: Any,
    mr: Any,
    ip: Any,
    s_b: int,
    p_b: int,
    k_scale: float,
    parity: bool,
    use_tpu: bool,
    is_decode: bool,
    tp_ax: Optional[str],
    tp_sz: int,
    ep_ax: Any,
    ep_sz: int,
    p_ax: Optional[str],
    p_sz: int,
    kv_ax: Any,
    ppr: int,
) -> Tuple[Any, Any, Any, Any]:
    x = norms.pin_bf16(
        mtp.mtp_fuse_hidden_embed(
            dw.embed[jnp.clip(tok_meta[:, 0], 0, geom.vocab - 1)],
            paired_h,
            dw.enorm,
            dw.hnorm,
            dw.eh_proj,
            eps=geom.rms_norm_eps,
            embed_first=True,
        ),
        parity and not use_tpu,
    ).astype(jnp.bfloat16 if use_tpu else jnp.float32)
    lw = dw.layer
    x, nmn, nmr, nip, _ = run_layer_core(
        x, lw, lw.indexer, mn, mr, ip, jnp.full((int(x.shape[0]), TOPK), -1, jnp.int32),
        has_idx=True, is_moe=True, eval_ep_moe_fn=eval_ep_moe, geom=geom, dsa=dsa,
        tok_pos=tok_meta[:, 1], tok_seq=tok_meta[:, 2], tok_valid=(tok_meta[:, 3] != 0),
        seq_lens=u.seq_lens, q_lens=u.q_lens, cu_q_lens=u.cu_q_lens, page_indices=u.page_indices, dist=u.distribution,
        s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=is_decode,
        tp_axis=tp_ax, tp_size=tp_sz, ep_axis=ep_ax, ep_size=ep_sz, p_axis=p_ax, p_size=p_sz,
        kv_axis=kv_ax, ppr=ppr, cp_method=plan.cp_method,
    )
    return norms.rms_norm(x, dw.head_norm, geom.rms_norm_eps, pin=parity), nmn, nmr, nip


def _make_spmd_draft_step_fn(
    *,
    geom: Glm53Geometry,
    plan: Glm53SpmdPlan,
    mesh: Any,
    dw_pspec: Glm53DraftJaxWeights,
    phase: str,
    t_b: int,
    s_b: int,
    p_b: int,
    k_scale: float,
    parity: bool,
    use_tpu: bool,
    dsa: Any,
    total_pages: int,
    wrap_jit: bool = True,
) -> Any:
    jax, _, _ = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    is_pf, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(plan, mesh, phase)
    ppr = (int(total_pages) // p_sz) if kv_ax is not None else int(total_pages)
    mn_sp, mr_sp, idx_sp = build_pool_pspecs(plan, phase)
    tok_sp = P(p_ax, None) if p_sz > 1 else P()

    def _body(meta_flat: Any, tok_meta: Any, paired_h: Any, dw: Glm53DraftJaxWeights, mn: Any, mr: Any, ip: Any) -> Tuple[Any, ...]:
        _, _, jnp = sbind.require_worker_jax()
        return _draft_commit_layer(
            jnp, geom=geom, plan=plan, dsa=dsa, dw=dw, tok_meta=tok_meta, paired_h=paired_h,
            u=_unpack_step_meta(meta_flat, t_b, s_b, p_b), mn=mn, mr=mr, ip=ip,
            s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=(not is_pf),
            tp_ax=tp_ax, tp_sz=tp_sz, ep_ax=ep_ax, ep_sz=ep_sz,
            p_ax=(p_ax if p_sz > 1 else None), p_sz=p_sz, kv_ax=kv_ax, ppr=ppr,
        )

    smap = spmd_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(P(), tok_sp, tok_sp, dw_pspec, mn_sp, mr_sp, idx_sp), out_specs=(tok_sp, mn_sp, mr_sp, idx_sp))
    need_unzig = is_pf and p_sz > 1 and plan.cp_zigzag
    raw = (lambda *args: (lambda o: (mla_dsa.unzigzag_cp(o[0], p_sz), o[1], o[2], o[3]))(smap(*args))) if need_unzig else smap
    return aot_compile.step_jit(jax, donate_argnums=(4, 5, 6))(raw) if wrap_jit else raw


def _build_pad_h_fn(t_b: int, hid: int, do_unzig_cp: bool, p_sz: int, *, gather: bool = False) -> Callable[..., Any]:
    _, _, jnp = sbind.require_worker_jax()

    def _pf(a: Any, tot_i: Any, ix: Any = None) -> Any:
        a_f = jnp.asarray(a, jnp.float32)
        sub = (
            a_f[jnp.clip(ix, 0, max(0, int(a_f.shape[0]) - 1))]
            if gather
            else (
                jnp.pad(a_f, ((0, int(t_b) - int(a_f.shape[0])), (0, 0)))
                if int(a_f.shape[0]) < int(t_b)
                else a_f[: int(t_b)]
            )
        )
        padded = jnp.where((jnp.arange(int(t_b), dtype=jnp.int32) < tot_i)[:, None], sub, jnp.float32(0.0))
        if do_unzig_cp and p_sz > 1:
            perm = jnp.asarray([v for r in range(int(p_sz)) for v in (r, 2 * int(p_sz) - 1 - r)], jnp.int32)
            return padded.reshape(2 * int(p_sz), int(t_b) // (2 * int(p_sz)), hid)[perm].reshape(int(t_b), hid)
        return padded

    return (lambda a, ix, tot_i: _pf(a, tot_i, ix)) if gather else _pf


def _propose_loop(
    lax: Any,
    jnp: Any,
    *,
    geom: Glm53Geometry,
    plan: Glm53SpmdPlan,
    dsa: Any,
    dw: Glm53DraftJaxWeights,
    tp_ax: Optional[str],
    tp_sz: int,
    ep_ax: Any,
    ep_sz: int,
    p_ax: str,
    p_sz: int,
    kv_ax: Any,
    ppr: int,
    hw_ax: Any = None,
    hw_sz: int = 1,
    hw_dims: Tuple[Tuple[str, int], ...] = (),
    s_b: int,
    p_b: int,
    k_scale: float,
    parity: bool,
    use_tpu: bool,
    k_steps: int,
    init_t: Any,
    init_h: Any,
    base_sl: Any,
    base_pos: Any,
    ql: Any,
    cql: Any,
    pi: Any,
    dist: Any,
    t_seq: Any,
    t_val: Any,
    mn: Any,
    mr: Any,
    ip: Any,
) -> Tuple[Any, Any, Any, Any, Any]:
    lw, s_loc = dw.layer, int(init_t.shape[0])
    ids_buf = jnp.zeros((s_loc, k_steps), jnp.int32)
    hid_buf = jnp.zeros((s_loc, k_steps, geom.hidden), jnp.float32)
    init_tk = jnp.full((s_loc, TOPK), -1, jnp.int32)
    p_a = p_ax if p_sz > 1 else None

    def _step(si: Any, carry: Tuple[Any, ...]) -> Tuple[Any, ...]:
        cur_t, cur_h, mn_c, mr_c, ip_c, id_b, hd_b = carry
        x = norms.pin_bf16(
            mtp.mtp_fuse_hidden_embed(
                dw.embed[jnp.clip(cur_t, 0, geom.vocab - 1)],
                cur_h,
                dw.enorm,
                dw.hnorm,
                dw.eh_proj,
                eps=geom.rms_norm_eps,
                embed_first=True,
            ),
            parity and not use_tpu,
        ).astype(jnp.bfloat16 if use_tpu else jnp.float32)
        x, mn_n, mr_n, ip_n, _ = run_layer_core(
            x, lw, lw.indexer, mn_c, mr_c, ip_c, init_tk,
            has_idx=True, is_moe=True, eval_ep_moe_fn=eval_ep_moe, geom=geom, dsa=dsa,
            tok_pos=base_pos + si, tok_seq=t_seq, tok_valid=t_val,
            seq_lens=base_sl + si + jnp.int32(1), q_lens=ql, cu_q_lens=cql, page_indices=pi, dist=dist,
            s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=True,
            tp_axis=tp_ax, tp_size=tp_sz, ep_axis=ep_ax, ep_size=ep_sz,
            p_axis=p_a, p_size=p_sz, kv_axis=kv_ax, ppr=ppr, cp_method=plan.cp_method,
        )
        h_s = norms.rms_norm(x, dw.head_norm, geom.rms_norm_eps, pin=parity)
        nxt_t = _greedy_sample_head_jax(
            h_s, dw.head_w, p_ax=p_a, p_sz=p_sz, hw_ax=hw_ax, hw_sz=hw_sz, hw_dims=hw_dims
        )
        return (
            nxt_t,
            h_s.astype(init_h.dtype),
            mn_n,
            mr_n,
            ip_n,
            id_b.at[:, si].set(nxt_t),
            hd_b.at[:, si, :].set(h_s.astype(jnp.float32)),
        )

    _, _, mn_o, mr_o, ip_o, ids_o, hid_o = lax.fori_loop(
        0, k_steps, _step, (init_t, init_h, mn, mr, ip, ids_buf, hid_buf)
    )
    return ids_o, hid_o, mn_o, mr_o, ip_o


def _make_spmd_draft_propose_fn(
    *,
    geom: Glm53Geometry,
    plan: Glm53SpmdPlan,
    mesh: Any,
    dw_pspec: Glm53DraftJaxWeights,
    t_b: int,
    s_b: int,
    p_b: int,
    k_steps: int,
    k_scale: float,
    parity: bool,
    use_tpu: bool,
    dsa: Any,
    total_pages: int,
    wrap_jit: bool = True,
) -> Any:
    jax, lax, jnp = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    _, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(plan, mesh, "decode")
    hw_ax, hw_sz, hw_dims = _hw_shard_info(dw_pspec.head_w, mesh)
    ppr = (int(total_pages) // p_sz) if kv_ax is not None else int(total_pages)
    mn_sp, mr_sp, idx_sp = build_pool_pspecs(plan, "decode")
    tok_sp, hid_sp = (P(p_ax, None) if p_sz > 1 else P()), (P(p_ax, None, None) if p_sz > 1 else P())

    def _body(meta_base: Any, tok_base: Any, seed_h: Any, dw: Glm53DraftJaxWeights, mn: Any, mr: Any, ip: Any) -> Tuple[Any, ...]:
        u = _unpack_step_meta(meta_base, t_b, s_b, p_b)
        return _propose_loop(
            lax, jnp, geom=geom, plan=plan, dsa=dsa, dw=dw, tp_ax=tp_ax, tp_sz=tp_sz,
            ep_ax=ep_ax, ep_sz=ep_sz, p_ax=p_ax, p_sz=p_sz, kv_ax=kv_ax, ppr=ppr,
            hw_ax=hw_ax, hw_sz=hw_sz, hw_dims=hw_dims, s_b=s_b, p_b=p_b,
            k_scale=k_scale, parity=parity, use_tpu=use_tpu, k_steps=k_steps,
            init_t=tok_base[:, 0], init_h=seed_h.astype(jnp.bfloat16 if use_tpu else jnp.float32),
            base_sl=u.seq_lens, base_pos=tok_base[:, 1], ql=u.q_lens, cql=u.cu_q_lens, pi=u.page_indices,
            dist=u.distribution, t_seq=tok_base[:, 2], t_val=(tok_base[:, 3] != 0), mn=mn, mr=mr, ip=ip,
        )

    smap = spmd_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(P(), tok_sp, tok_sp, dw_pspec, mn_sp, mr_sp, idx_sp), out_specs=(tok_sp, hid_sp, mn_sp, mr_sp, idx_sp))
    return aot_compile.step_jit(jax, donate_argnums=(4, 5, 6))(smap) if wrap_jit else smap


def _make_spmd_round_fn(
    *,
    geom: Glm53Geometry,
    plan: Glm53SpmdPlan,
    mesh: Any,
    dw_pspec: Glm53DraftJaxWeights,
    t_b_c: int,
    s_b: int,
    p_b: int,
    n_req: int,
    ph_in_tok: bool,
    k_scale: float,
    parity: bool,
    use_tpu: bool,
    dsa: Any,
    total_pages: int,
    wrap_jit: bool = True,
) -> Any:
    jax, lax, jnp = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    steps = max(0, int(n_req) - 1)
    _, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(plan, mesh, "decode")
    hw_ax, hw_sz, hw_dims = _hw_shard_info(dw_pspec.head_w, mesh)
    ppr = (int(total_pages) // p_sz) if kv_ax is not None else int(total_pages)
    mn_sp, mr_sp, idx_sp = build_pool_pspecs(plan, "decode")
    tok_sp, hid_sp = (P(p_ax, None) if p_sz > 1 else P()), (P(p_ax, None, None) if p_sz > 1 else P())
    ph_sp = tok_sp if (p_sz > 1 and ph_in_tok) else P()
    t_loc = int(t_b_c) // max(1, p_sz)
    mc_n, mp_n = step_meta_layout(t_b_c, s_b, p_b)["_total"][1], step_meta_layout(s_b, s_b, p_b)["_total"][1]

    def _body(round_pack: Any, tok_c: Any, ph_c: Any, ctrl_i: Any, dw: Glm53DraftJaxWeights, mn: Any, mr: Any, ip: Any) -> Tuple[Any, ...]:
        meta_c, meta_p = round_pack[:mc_n], round_pack[mc_n : mc_n + mp_n]
        in_perm, inv_perm = round_pack[mc_n + mp_n : mc_n + mp_n + t_b_c], round_pack[mc_n + mp_n + t_b_c :]
        ph_full = lax.all_gather(ph_c, p_ax, axis=0, tiled=True) if (p_sz > 1 and ph_in_tok) else ph_c
        perm_loc = lax.dynamic_slice_in_dim(in_perm, lax.axis_index(p_ax) * jnp.int32(t_loc), t_loc, axis=0) if p_sz > 1 else in_perm
        ph_raw = ph_full[jnp.clip(perm_loc, 0, max(0, int(ph_full.shape[0]) - 1))]
        ph_use = jnp.where((tok_c[:, 3] != 0)[:, None], ph_raw, jnp.zeros_like(ph_raw))
        h_c, mn1, mr1, ip1 = _draft_commit_layer(
            jnp, geom=geom, plan=plan, dsa=dsa, dw=dw, tok_meta=tok_c, paired_h=ph_use,
            u=_unpack_step_meta(meta_c, t_b_c, s_b, p_b), mn=mn, mr=mr, ip=ip,
            s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=True,
            tp_ax=tp_ax, tp_sz=tp_sz, ep_ax=ep_ax, ep_sz=ep_sz,
            p_ax=(p_ax if p_sz > 1 else None), p_sz=p_sz, kv_ax=kv_ax, ppr=ppr,
        )
        last_loc = h_c[jnp.clip(ctrl_i[:, 0], 0, int(h_c.shape[0]) - 1)]
        first_loc = _greedy_sample_head_jax(
            last_loc, dw.head_w, p_ax=(p_ax if p_sz > 1 else None), p_sz=p_sz, hw_ax=hw_ax, hw_sz=hw_sz, hw_dims=hw_dims
        )
        if steps == 0:
            ids_raw, hid_raw, mn_o, mr_o, ip_o = first_loc[:, None].astype(jnp.int32), None, mn1, mr1, ip1
        else:
            up = _unpack_step_meta(meta_p, s_b, s_b, p_b)
            ids_tail, hid_raw, mn_o, mr_o, ip_o = _propose_loop(
                lax, jnp, geom=geom, plan=plan, dsa=dsa, dw=dw, tp_ax=tp_ax, tp_sz=tp_sz, ep_ax=ep_ax, ep_sz=ep_sz,
                p_ax=p_ax, p_sz=p_sz, kv_ax=kv_ax, ppr=ppr, hw_ax=hw_ax, hw_sz=hw_sz, hw_dims=hw_dims,
                s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu,
                k_steps=steps, init_t=first_loc, init_h=last_loc.astype(jnp.bfloat16 if use_tpu else jnp.float32),
                base_sl=up.seq_lens, base_pos=ctrl_i[:, 1], ql=up.q_lens, cql=up.cu_q_lens, pi=up.page_indices,
                dist=up.distribution, t_seq=ctrl_i[:, 2], t_val=(ctrl_i[:, 3] != 0), mn=mn1, mr=mr1, ip=ip1,
            )
            ids_raw = jnp.concatenate([first_loc[:, None].astype(jnp.int32), ids_tail], axis=1)
        if p_sz > 1:
            first_o = lax.all_gather(first_loc, p_ax, axis=0, tiled=True)[inv_perm]
            last_o = lax.all_gather(last_loc, p_ax, axis=0, tiled=True)[inv_perm]
            ids_o = lax.all_gather(ids_raw, p_ax, axis=0, tiled=True)[inv_perm]
        else:
            first_o, last_o, ids_o = first_loc[inv_perm], last_loc[inv_perm], ids_raw[inv_perm]
            if hid_raw is not None:
                hid_raw = hid_raw[inv_perm]
        return (h_c, first_o, last_o, ids_o, hid_raw, mn_o, mr_o, ip_o) if steps > 0 else (h_c, first_o, last_o, ids_o, mn_o, mr_o, ip_o)

    out_sp = (tok_sp, P(), P(), P(), hid_sp, mn_sp, mr_sp, idx_sp) if steps > 0 else (tok_sp, P(), P(), P(), mn_sp, mr_sp, idx_sp)
    smap = spmd_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(P(), tok_sp, ph_sp, tok_sp, dw_pspec, mn_sp, mr_sp, idx_sp), out_specs=out_sp)
    return aot_compile.step_jit(jax, donate_argnums=(5, 6, 7))(smap) if wrap_jit else smap
