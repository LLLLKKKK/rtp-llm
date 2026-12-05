# -*- coding: utf-8 -*-
"""Composing decode megagraph executor for GLM-5.3 SPMD trunk."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.models.glm53.config import _phase_axes, build_pool_pspecs
from rtp_llm.tpu.worker.models.glm53.decode_contracts import DecodeGraphKey
from rtp_llm.tpu.worker.models.glm53.exec_spmd_meta import _unpack_step_meta
from rtp_llm.tpu.worker.models.glm53.layer_ops import eval_ep_moe, run_layer_core
from rtp_llm.tpu.worker.weights import spec_bind as sbind
from rtp_llm.tpu.worker.runtime import spmd_mesh

__all__ = [
    "Glm53DecodeMegaGraph",
    "compose_groups",
]


def compose_groups(
    ctrl: Any,
    key: DecodeGraphKey,
) -> Callable[..., Tuple[Tuple[Any, Any], Tuple[Any, ...], Optional[Any]]]:
    """Build ONE shard_map callable composing all layer groups for ``key``."""
    jax, _, _ = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    phase, t_b, s_b, p_b, has_aux, _ = key
    mesh = ctrl._meshes.for_phase(phase)
    is_pf, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(ctrl.plan, mesh, phase)
    ppr = (int(ctrl._runner.num_blocks["mla_kv"]) // p_sz) if kv_ax is not None else int(ctrl._runner.num_blocks["mla_kv"])
    mn_sp, mr_sp, idx_sp = build_pool_pspecs(ctrl.plan, phase)
    tok_sp = P(p_ax, None) if p_sz > 1 else P()
    layers_sp = ctrl._jw_pspecs[phase].layers
    backbone = ctrl._backbone
    groups = ctrl._layer_groups
    lid_to_pos = {int(l): i for i, l in enumerate(backbone)}
    aux_pos_set = set(lid_to_pos[int(a)] for a in ctrl.aux_layers if int(a) in lid_to_pos) if has_aux else set()

    st_all_sp = tuple(
        tuple(((mn_sp, mr_sp, idx_sp) if hi else (mn_sp, mr_sp)) for _, hi in grp.sig)
        for grp in groups
    )
    w_all_sp = tuple(
        tuple(layers_sp[backbone[pos_i]] for pos_i in grp.layer_indices)
        for grp in groups
    )
    geom = ctrl.geometry
    dsa = ctrl._dsa
    k_scale = ctrl.k_scale
    parity = ctrl.parity
    use_tpu = ctrl._use_tpu
    cp_method = ctrl.plan.cp_method
    fake_uniform = ctrl.fake_uniform
    tuning = ctrl._decode_tuning if "_decode_tuning" in dir(ctrl) else None

    def _mega_body(
        carry: Tuple[Any, Any],
        states: Tuple[Tuple[Any, ...], ...],
        weights: Tuple[Tuple[Any, ...], ...],
        meta_d: Any,
        tok_d: Any,
    ) -> Tuple[Tuple[Any, Any], Tuple[Tuple[Any, ...], ...]]:
        u = _unpack_step_meta(meta_d, t_b, s_b, p_b)
        cx, ctk = carry[0], carry[1]
        t_pos, t_seq, t_val = tok_d[:, 1], tok_d[:, 2], tok_d[:, 3] != 0
        states_out = []
        for g_idx, grp in enumerate(groups):
            st_g = states[g_idx]
            w_g = weights[g_idx]
            st_g_out = []
            for j, (is_m, hi) in enumerate(grp.sig):
                lw_j, st_j = w_g[j], st_g[j]
                cx, nmn, nmr, nip, ctk = run_layer_core(
                    cx,
                    lw_j,
                    (lw_j.indexer if hi else None),
                    st_j[0],
                    st_j[1],
                    (st_j[2] if hi else None),
                    ctk,
                    has_idx=hi,
                    is_moe=is_m,
                    eval_ep_moe_fn=eval_ep_moe,
                    geom=geom,
                    dsa=dsa,
                    tok_pos=t_pos,
                    tok_seq=t_seq,
                    tok_valid=t_val,
                    seq_lens=u.seq_lens,
                    q_lens=u.q_lens,
                    cu_q_lens=u.cu_q_lens,
                    page_indices=u.page_indices,
                    dist=u.distribution,
                    s_b=s_b,
                    p_b=p_b,
                    k_scale=k_scale,
                    parity=parity,
                    use_tpu=use_tpu,
                    is_decode=(not is_pf),
                    tp_axis=tp_ax,
                    tp_size=tp_sz,
                    ep_axis=ep_ax,
                    ep_size=ep_sz,
                    p_axis=(p_ax if p_sz > 1 else None),
                    p_size=p_sz,
                    kv_axis=kv_ax,
                    ppr=ppr,
                    cp_method=cp_method,
                    fake_uniform=fake_uniform,
                    decode_tuning=tuning,
                )
                st_g_out.append((nmn, nmr, nip) if hi else (nmn, nmr))
            states_out.append(tuple(st_g_out))
        return (cx, ctk), tuple(states_out)

    smap_base = spmd_mesh.shard_map_compat(
        jax,
        _mega_body,
        mesh=mesh,
        in_specs=((tok_sp, tok_sp), st_all_sp, w_all_sp, P(), tok_sp),
        out_specs=((tok_sp, tok_sp), st_all_sp),
    )
    if not aux_pos_set:
        return lambda carry, states, weights, meta_d, tok_d: (*smap_base(carry, states, weights, meta_d, tok_d), None)

    def _mega_body_aux(
        carry: Tuple[Any, Any],
        states: Tuple[Tuple[Any, ...], ...],
        weights: Tuple[Tuple[Any, ...], ...],
        meta_d: Any,
        tok_d: Any,
    ) -> Tuple[Tuple[Any, Any], Tuple[Tuple[Any, ...], ...], Any]:
        u = _unpack_step_meta(meta_d, t_b, s_b, p_b)
        cx, ctk = carry[0], carry[1]
        t_pos, t_seq, t_val = tok_d[:, 1], tok_d[:, 2], tok_d[:, 3] != 0
        states_out = []
        aux_captured: Any = None
        for g_idx, grp in enumerate(groups):
            st_g = states[g_idx]
            w_g = weights[g_idx]
            st_g_out = []
            for j, (is_m, hi) in enumerate(grp.sig):
                pos_global = int(grp.layer_indices[j])
                lw_j, st_j = w_g[j], st_g[j]
                cx, nmn, nmr, nip, ctk = run_layer_core(
                    cx,
                    lw_j,
                    (lw_j.indexer if hi else None),
                    st_j[0],
                    st_j[1],
                    (st_j[2] if hi else None),
                    ctk,
                    has_idx=hi,
                    is_moe=is_m,
                    eval_ep_moe_fn=eval_ep_moe,
                    geom=geom,
                    dsa=dsa,
                    tok_pos=t_pos,
                    tok_seq=t_seq,
                    tok_valid=t_val,
                    seq_lens=u.seq_lens,
                    q_lens=u.q_lens,
                    cu_q_lens=u.cu_q_lens,
                    page_indices=u.page_indices,
                    dist=u.distribution,
                    s_b=s_b,
                    p_b=p_b,
                    k_scale=k_scale,
                    parity=parity,
                    use_tpu=use_tpu,
                    is_decode=(not is_pf),
                    tp_axis=tp_ax,
                    tp_size=tp_sz,
                    ep_axis=ep_ax,
                    ep_size=ep_sz,
                    p_axis=(p_ax if p_sz > 1 else None),
                    p_size=p_sz,
                    kv_axis=kv_ax,
                    ppr=ppr,
                    cp_method=cp_method,
                    fake_uniform=fake_uniform,
                    decode_tuning=tuning,
                )
                st_g_out.append((nmn, nmr, nip) if hi else (nmn, nmr))
                if pos_global in aux_pos_set:
                    aux_captured = cx
            states_out.append(tuple(st_g_out))
        return (cx, ctk), tuple(states_out), aux_captured

    return spmd_mesh.shard_map_compat(
        jax,
        _mega_body_aux,
        mesh=mesh,
        in_specs=((tok_sp, tok_sp), st_all_sp, w_all_sp, P(), tok_sp),
        out_specs=((tok_sp, tok_sp), st_all_sp, tok_sp),
    )


class Glm53DecodeMegaGraph:
    """Single-executable composed decode graph matching ``run_groups`` bit-for-bit."""

    def __init__(self, ctrl: Any) -> None:
        self._ctrl = ctrl
        self._warmed_keys: set[DecodeGraphKey] = set()
        self._compile_counts: Dict[DecodeGraphKey, int] = {}

    def exec_key(self, key: DecodeGraphKey) -> Tuple[Any, ...]:
        return ("megagraph", *key)

    def has_key(self, key: DecodeGraphKey) -> bool:
        return key in self._warmed_keys

    def compile_count(self, key: DecodeGraphKey) -> int:
        return self._compile_counts[key] if key in self._compile_counts else 0

    def ensure(self, key: DecodeGraphKey) -> None:
        lex = self._ctrl.layer_exec
        if lex is None:
            raise RuntimeError("Glm53DecodeMegaGraph requires controller layer_exec to be built")
        ek = self.exec_key(key)
        is_new = key not in self._warmed_keys
        lex.get_or_build(ek, lambda: compose_groups(self._ctrl, key), donate_argnums=(1,))
        self._warmed_keys.add(key)
        if is_new:
            self._compile_counts[key] = self.compile_count(key) + 1

    def run(
        self,
        key: DecodeGraphKey,
        carry: Tuple[Any, Any],
        states: Sequence[Any],
        weights: Sequence[Any],
        meta_d: Any,
        tok_d: Any,
        *,
        fallback_fn: Optional[Callable[[], Tuple[Tuple[Any, Any], Sequence[Any]]]] = None,
    ) -> Tuple[Tuple[Any, Any], Sequence[Any]]:
        new_carry, new_states, _ = self.run_with_aux(
            key,
            carry,
            states,
            weights,
            meta_d,
            tok_d,
            fallback_fn=(None if fallback_fn is None else (lambda: (*fallback_fn(), None))),
        )
        return new_carry, new_states

    def run_with_aux(
        self,
        key: DecodeGraphKey,
        carry: Tuple[Any, Any],
        states: Sequence[Any],
        weights: Sequence[Any],
        meta_d: Any,
        tok_d: Any,
        *,
        fallback_fn: Optional[Callable[[], Tuple[Tuple[Any, Any], Sequence[Any], Optional[Any]]]] = None,
    ) -> Tuple[Tuple[Any, Any], Sequence[Any], Optional[Any]]:
        lex = self._ctrl.layer_exec
        if lex is None or not self.has_key(key):
            if fallback_fn is not None:
                return fallback_fn()
            raise KeyError(f"DecodeGraphKey {key!r} is cold (not warmed)")
        out = lex.call_executable(self.exec_key(key), (carry, tuple(states), tuple(weights), meta_d, tok_d))
        if len(out) == 3:
            return out[0], out[1], out[2]
        return out[0], out[1], None
