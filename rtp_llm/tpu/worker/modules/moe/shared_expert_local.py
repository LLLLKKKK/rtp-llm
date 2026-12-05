# -*- coding: utf-8 -*-
"""Replicated local FP8 shared expert & micro-chunked TP-SP shared MLP overlap."""
from __future__ import annotations

from typing import Any, Dict, NamedTuple, Optional, Sequence

from rtp_llm.tpu.worker.modules.base import linear as lin_mod, norms

_FP8_MAX = 448.0


class SharedExpertPack(NamedTuple):
    """Layer-stacked or 1-layer replicated FP8 shared-expert weights (``P()`` sharded)."""

    gu_q: Any
    gu_s: Any
    gu_qt: Any
    dn_q: Any
    dn_s: Any
    dn_qt: Any


def _quantize_fp8_rowwise(jnp: Any, w_2d: Any) -> tuple:
    wf = jnp.asarray(w_2d, jnp.float32)
    scale = jnp.maximum(jnp.max(jnp.abs(wf), axis=1), jnp.float32(1e-12)) / jnp.float32(_FP8_MAX)
    q = jnp.clip(wf / scale[:, None], jnp.float32(-_FP8_MAX), jnp.float32(_FP8_MAX)).astype(jnp.float8_e4m3fn)
    return q, scale.astype(jnp.float32), jnp.transpose(q, (1, 0))


def build_replicated_shared_pack(
    layers: Sequence[Any], mesh: Any, P: Any, jax: Any, jnp: Any, scache: Dict[Any, Any],
) -> SharedExpertPack:
    """Quantize and replicate shared gate/up/down weights across all layers with ``P()``."""
    cache_key = ("shared_expert_local", tuple(id(l) for l in layers))
    cached = scache[cache_key] if cache_key in scache else None
    if cached is not None:
        return cached
    from jax.sharding import NamedSharding

    repl = NamedSharding(mesh, P())
    gu_qs, gu_ss, gu_qts, dn_qs, dn_ss, dn_qts = [], [], [], [], [], []
    for lyr in layers:
        wg, wu, wd = lyr.moe_w.shared
        gu = jnp.concatenate([jnp.asarray(wg, jnp.float32), jnp.asarray(wu, jnp.float32)], axis=0)
        gq, gs, gqt = _quantize_fp8_rowwise(jnp, gu)
        dq, ds, dqt = _quantize_fp8_rowwise(jnp, wd)
        gu_qs.append(gq)
        gu_ss.append(gs)
        gu_qts.append(gqt)
        dn_qs.append(dq)
        dn_ss.append(ds)
        dn_qts.append(dqt)
    pack = SharedExpertPack(
        gu_q=jax.device_put(jnp.stack(gu_qs, axis=0), repl),
        gu_s=jax.device_put(jnp.stack(gu_ss, axis=0), repl),
        gu_qt=jax.device_put(jnp.stack(gu_qts, axis=0), repl),
        dn_q=jax.device_put(jnp.stack(dn_qs, axis=0), repl),
        dn_s=jax.device_put(jnp.stack(dn_ss, axis=0), repl),
        dn_qt=jax.device_put(jnp.stack(dn_qts, axis=0), repl),
    )
    scache[cache_key] = pack
    return pack


def shared_expert_local_forward(
    jnp: Any, lax: Any, m_local: Any, pk: SharedExpertPack, shared_gate_w: Any, *, inter: int,
) -> Any:
    """Compute local shared-expert SwiGLU MLP with zero AG and zero RS collectives."""
    dt = jnp.bfloat16 if shared_gate_w.dtype != jnp.float32 else jnp.float32
    m_in = jnp.asarray(m_local, dt)
    gu_w = (pk.gu_q.astype(jnp.float32) * pk.gu_s[:, None]).astype(dt)
    gu = lin_mod.fp8_dense_dot(m_in, gu_w, (pk.gu_q, pk.gu_s, pk.gu_qt), lax=lax, jnp=jnp)
    sg, su = gu[:, : int(inter)], gu[:, int(inter) :]
    act = (sg * norms.sigmoid(sg, jnp=jnp)).astype(dt) * su.astype(dt)
    dn_w = (pk.dn_q.astype(jnp.float32) * pk.dn_s[:, None]).astype(dt)
    dn_out = lin_mod.fp8_dense_dot(act, dn_w, (pk.dn_q, pk.dn_s, pk.dn_qt), lax=lax, jnp=jnp)
    gate_sp = norms.sigmoid(lin_mod.bf16_dot(m_in, shared_gate_w, lax=lax, jnp=jnp), jnp=jnp)
    return (dn_out.astype(jnp.float32) * gate_sp.astype(jnp.float32)).astype(jnp.float32)


def tp_sp_shared_mlp_overlap_forward(
    jnp: Any, lax: Any, m_local: Any, tp_layer: Any, shared_gate_w: Any, *,
    inter_loc: int, tp_axis: Optional[str], tp_size: int, use_fp8: bool = True, overlap_chunks: int = 2,
) -> Any:
    """Micro-chunked TP-SP shared MLP overlapping AllGather/compute/ReduceScatter across token chunks."""
    dt = jnp.bfloat16 if tp_layer.shared_dn_w.dtype != jnp.float32 else jnp.float32
    m_in = jnp.asarray(m_local, dt)
    gu_f8 = tp_layer.shared_gu_f8 if use_fp8 else None
    dn_f8 = tp_layer.shared_dn_f8 if use_fp8 else None
    gate_sp = norms.sigmoid(lin_mod.bf16_dot(m_in, shared_gate_w, lax=lax, jnp=jnp), jnp=jnp)

    def _run_chunk(mc: Any) -> Any:
        m_all = lax.all_gather(mc, tp_axis, axis=0, tiled=True) if (tp_axis and int(tp_size) > 1) else mc
        gu = lin_mod.fp8_dense_dot(m_all, tp_layer.shared_gu_w, gu_f8, lax=lax, jnp=jnp)
        sg, su = gu[:, : int(inter_loc)], gu[:, int(inter_loc) :]
        act = (sg * norms.sigmoid(sg, jnp=jnp)).astype(dt) * su.astype(dt)
        dn_part = lin_mod.fp8_dense_dot(act, tp_layer.shared_dn_w, dn_f8, lax=lax, jnp=jnp)
        if tp_axis and int(tp_size) > 1:
            return lax.psum_scatter(dn_part, tp_axis, scatter_dimension=0, tiled=True)
        return dn_part

    t_loc = int(m_in.shape[0])
    k = max(1, int(overlap_chunks))
    if k <= 1 or tp_axis is None or int(tp_size) <= 1 or t_loc < k or (t_loc % k) != 0:
        dn_sp = _run_chunk(m_in)
    else:
        tc = t_loc // k
        dn_sp = jnp.concatenate([_run_chunk(m_in[c * tc : (c + 1) * tc]) for c in range(k)], axis=0)
    return (dn_sp.astype(jnp.float32) * gate_sp.astype(jnp.float32)).astype(jnp.float32)


__all__ = [
    "SharedExpertPack",
    "build_replicated_shared_pack",
    "shared_expert_local_forward",
    "tp_sp_shared_mlp_overlap_forward",
]
