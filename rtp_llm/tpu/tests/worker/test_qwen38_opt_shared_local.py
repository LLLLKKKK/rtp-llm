# -*- coding: utf-8 -*-
"""CPU-JAX unit tests for Qwen3.8 S1 local replicated shared expert & TP overlap."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from _test_helpers import require_jax
from rtp_llm.tpu.worker.models.qwen38 import batch_types, tp_dense_sharding
from rtp_llm.tpu.worker.modules.base import norms
from rtp_llm.tpu.worker.modules.moe import shared_expert_local
from rtp_llm.tpu.worker.runtime import spmd_mesh

_COLL_RE = re.compile(r"^\s*%?[\w.\-]+\s*=\s*.*\b(all-gather|reduce-scatter|all-reduce|collective-permute|all-to-all)\(")


def _count_collectives(hlo_text: str) -> Dict[str, int]:
    counts = {"all-gather": 0, "reduce-scatter": 0, "all-reduce": 0, "collective-permute": 0, "all-to-all": 0}
    for line in hlo_text.splitlines():
        m = _COLL_RE.match(line)
        if m is not None:
            kind = m.group(1)
            counts[kind] = counts[kind] + 1
    return counts


@dataclass(frozen=True)
class _MockMoeW:
    shared: Tuple[Any, Any, Any]


@dataclass(frozen=True)
class _MockLayer:
    moe_w: _MockMoeW
    gdn: Any = None
    qsa: Any = None


@dataclass(frozen=True)
class _MockCfg:
    num_experts: int = 8
    num_experts_per_tok: int = 2
    hidden_size: int = 128
    moe_intermediate_size: int = 64
    shared_expert_intermediate_size: int = 64
    is_nvfp4: bool = False


def test_build_replicated_shared_pack_shapes_and_sharding() -> None:
    """Verify build_replicated_shared_pack builds P() stackable FP8 tensors across layers."""
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, PartitionSpec as P

    mesh = Mesh(np.array(devs[:4]), ("tp",))
    rng = np.random.default_rng(11)
    hidden, inter, n_layers = 128, 64, 3
    layers = [
        _MockLayer(
            moe_w=_MockMoeW(
                shared=(
                    (rng.standard_normal((inter, hidden)) * 0.2).astype(np.float32),
                    (rng.standard_normal((inter, hidden)) * 0.2).astype(np.float32),
                    (rng.standard_normal((hidden, inter)) * 0.2).astype(np.float32),
                )
            )
        )
        for _ in range(n_layers)
    ]
    scache: Dict[Any, Any] = {}
    pack = shared_expert_local.build_replicated_shared_pack(layers, mesh, P, jax, jnp, scache)

    assert tuple(pack.gu_q.shape) == (n_layers, 2 * inter, hidden)
    assert tuple(pack.gu_s.shape) == (n_layers, 2 * inter)
    assert tuple(pack.gu_qt.shape) == (n_layers, hidden, 2 * inter)
    assert tuple(pack.dn_q.shape) == (n_layers, hidden, inter)
    assert tuple(pack.dn_s.shape) == (n_layers, hidden)
    assert tuple(pack.dn_qt.shape) == (n_layers, inter, hidden)
    for arr in pack:
        assert tuple(arr.sharding.spec) == ()
    slice_0 = shared_expert_local.SharedExpertPack(*(a[0] for a in pack))
    assert tuple(slice_0.gu_q.shape) == (2 * inter, hidden)

    tp_stack = tp_dense_sharding.build_tp_fp8_dense_stacks(
        layers, mesh, P, 4, jax, jnp, scache, dense_fp8=False, include_shared_local=False,
    )
    assert tp_stack.shared_local_stack == ()
    tp_stack_opt = tp_dense_sharding.build_tp_fp8_dense_stacks(
        layers, mesh, P, 4, jax, jnp, scache, dense_fp8=False, include_shared_local=True,
    )
    assert len(tp_stack_opt.shared_local_stack) == 6
    assert tp_stack_opt.shared_local_specs == (P(),) * 6


def test_shared_expert_local_parity_and_zero_collectives() -> None:
    """Compare shared_expert_local_forward against gathered FP8 reference and verify 0 collectives."""
    jax, jnp, devs = require_jax(4)
    from jax import lax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.array(devs[:4]), ("tp",))
    rng = np.random.default_rng(29)
    hidden, inter, t_total = 128, 64, 32
    tp_sz = 4

    # Construct smooth FP8-representable shared weights so FP8 quantization error is tight.
    wg_raw = jnp.asarray((rng.standard_normal((inter, hidden)) * 0.25).astype(np.float32), jnp.bfloat16)
    wu_raw = jnp.asarray((rng.standard_normal((inter, hidden)) * 0.25).astype(np.float32), jnp.bfloat16)
    wd_raw = jnp.asarray((rng.standard_normal((hidden, inter)) * 0.25).astype(np.float32), jnp.bfloat16)
    sg_gate = jnp.asarray((rng.standard_normal((1, hidden)) * 0.2).astype(np.float32), jnp.bfloat16)
    x_raw = jnp.asarray((rng.standard_normal((t_total, hidden)) * 0.5).astype(np.float32), jnp.bfloat16)

    scache: Dict[Any, Any] = {}
    pk_stk = shared_expert_local.build_replicated_shared_pack(
        [_MockLayer(moe_w=_MockMoeW(shared=(wg_raw, wu_raw, wd_raw)))],
        mesh, P, jax, jnp, scache,
    )
    pk_0 = shared_expert_local.SharedExpertPack(*(a[0] for a in pk_stk))

    # Build dequantized FP8 weights in f32 so TP-SP reference computes exact W8A16 FP8 semantics.
    gu_deq = pk_0.gu_q.astype(jnp.float32) * pk_0.gu_s[:, None]
    dn_deq = pk_0.dn_q.astype(jnp.float32) * pk_0.dn_s[:, None]
    gu_tp_deq = tp_dense_sharding.pack_shared_gu_for_tp(gu_deq[:inter], gu_deq[inter:], tp_sz=tp_sz)
    gu_tp_sh = jax.device_put(gu_tp_deq, NamedSharding(mesh, P("tp", None)))
    dn_tp_sh = jax.device_put(dn_deq, NamedSharding(mesh, P(None, "tp")))
    x_sh = jax.device_put(x_raw, NamedSharding(mesh, P("tp", None)))
    gate_sh = jax.device_put(sg_gate, NamedSharding(mesh, P()))
    pk_sh = shared_expert_local.SharedExpertPack(*(jax.device_put(a, NamedSharding(mesh, P())) for a in pk_0))

    tp_layer = tp_dense_sharding.TpDenseShardedLayer(
        None, None, None, None, None, None, None, None, None, None, None,
        shared_gu_w=gu_tp_sh, shared_gu_f8=None, shared_dn_w=dn_tp_sh, shared_dn_f8=None,
    )
    tp_layer_sp = tp_dense_sharding.TpDenseShardedLayer(
        None, None, None, None, None, None, None, None, None, None, None,
        shared_gu_w=P("tp", None), shared_gu_f8=None, shared_dn_w=P(None, "tp"), shared_dn_f8=None,
    )
    pk_spec = shared_expert_local.SharedExpertPack(*(P(),) * 6)

    def _run_tp_ref(m_loc: Any, tl: Any, gw: Any) -> Any:
        return tp_dense_sharding.tp_sp_shared_mlp_forward(
            jnp, lax, m_loc, tl, gw, inter_loc=inter // tp_sz, tp_axis="tp", tp_size=tp_sz, use_fp8=False,
        )

    def _run_local(m_loc: Any, pk: Any, gw: Any) -> Any:
        return shared_expert_local.shared_expert_local_forward(jnp, lax, m_loc, pk, gw, inter=inter)

    fn_ref = jax.jit(spmd_mesh.shard_map_compat(jax, _run_tp_ref, mesh=mesh, in_specs=(P("tp", None), tp_layer_sp, P()), out_specs=P("tp", None)))
    fn_loc = jax.jit(spmd_mesh.shard_map_compat(jax, _run_local, mesh=mesh, in_specs=(P("tp", None), pk_spec, P()), out_specs=P("tp", None)))

    y_ref = np.asarray(fn_ref(x_sh, tp_layer, gate_sh), dtype=np.float32)
    y_loc = np.asarray(fn_loc(x_sh, pk_sh, gate_sh), dtype=np.float32)

    cos = float(np.sum(y_ref * y_loc) / (np.linalg.norm(y_ref) * np.linalg.norm(y_loc) + 1e-12))
    rel_l2 = float(np.linalg.norm(y_loc - y_ref) / (np.linalg.norm(y_ref) + 1e-12))
    assert cos >= 0.9999
    assert rel_l2 <= 5e-3

    c_ref = _count_collectives(fn_ref.lower(x_sh, tp_layer, gate_sh).compile().as_text())
    c_loc = _count_collectives(fn_loc.lower(x_sh, pk_sh, gate_sh).compile().as_text())
    assert c_ref["all-gather"] == 1 and c_ref["reduce-scatter"] == 1
    assert c_loc["all-gather"] == 0 and c_loc["reduce-scatter"] == 0 and c_loc["all-reduce"] == 0


def test_moe_hlo_collective_reduction_and_tp_overlap() -> None:
    """Verify 1-layer MoE HLO drops 2 collectives under local_replicated & chunks AG/RS under tp_overlap."""
    jax, jnp, devs = require_jax(4)
    from jax import lax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.array(devs[:4]), ("tp",))
    rng = np.random.default_rng(43)
    cfg = _MockCfg()
    t_total, hid, inter, n_exp = 32, cfg.hidden_size, cfg.shared_expert_intermediate_size, cfg.num_experts
    tp_sz = 4

    gate_w = jax.device_put(jnp.asarray((rng.standard_normal((n_exp, hid)) * 0.1).astype(np.float32), jnp.bfloat16), NamedSharding(mesh, P()))
    sg_gate = jax.device_put(jnp.asarray((rng.standard_normal((1, hid)) * 0.1).astype(np.float32), jnp.bfloat16), NamedSharding(mesh, P()))
    w13 = jax.device_put(jnp.asarray((rng.standard_normal((n_exp, hid, 2 * inter)) * 0.1).astype(np.float32), jnp.bfloat16), NamedSharding(mesh, P("tp", None, None)))
    w2 = jax.device_put(jnp.asarray((rng.standard_normal((n_exp, inter, hid)) * 0.1).astype(np.float32), jnp.bfloat16), NamedSharding(mesh, P("tp", None, None)))
    wg = (rng.standard_normal((inter, hid)) * 0.2).astype(np.float32)
    wu = (rng.standard_normal((inter, hid)) * 0.2).astype(np.float32)
    wd = (rng.standard_normal((hid, inter)) * 0.2).astype(np.float32)
    gu_tp = jax.device_put(jnp.asarray(tp_dense_sharding.pack_shared_gu_for_tp(wg, wu, tp_sz=tp_sz), jnp.bfloat16), NamedSharding(mesh, P("tp", None)))
    dn_tp = jax.device_put(jnp.asarray(wd, jnp.bfloat16), NamedSharding(mesh, P(None, "tp")))
    x_sh = jax.device_put(jnp.asarray((rng.standard_normal((t_total, hid)) * 0.3).astype(np.float32), jnp.bfloat16), NamedSharding(mesh, P("tp", None)))

    scache: Dict[Any, Any] = {}
    pk_stk = shared_expert_local.build_replicated_shared_pack(
        [_MockLayer(moe_w=_MockMoeW(shared=(wg, wu, wd)))], mesh, P, jax, jnp, scache,
    )
    pk_0 = shared_expert_local.SharedExpertPack(*(a[0] for a in pk_stk))
    pk_spec = shared_expert_local.SharedExpertPack(*(P(),) * 6)

    def _gmm_mock(h: Any, w13_l: Any, w2_l: Any, _s13: Any, _s2: Any, wts: Any, ids: Any, *, topk: int = 2, activation: str = "silu", experts_start: Any = 0) -> Any:
        del topk, activation
        e_l = int(w13_l.shape[0])
        loc = ids - experts_start
        val = (ids >= 0) & (loc >= 0) & (loc < e_l)
        gu = jnp.einsum("th,tkhn->tkn", h.astype(jnp.float32), w13_l.astype(jnp.float32)[jnp.where(val, loc, 0)])
        act = (gu[..., :inter] * norms.sigmoid(gu[..., :inter], jnp=jnp)) * gu[..., inter:]
        out = jnp.einsum("tki,tkih->tkh", act, w2_l.astype(jnp.float32)[jnp.where(val, loc, 0)])
        return jnp.sum(out * jnp.where(val, wts.astype(jnp.float32), 0.0)[..., None], axis=1)

    def _moe_tp(mx: Any, gw: Any, sgw: Any, sw_gu: Any, sw_dn: Any, e13: Any, e2: Any) -> Any:
        return batch_types.moe_forward_qwen38(
            jax, jnp, lax, cfg, gw, (sw_gu, sw_dn), sgw, e13, e2, None, None, mx,
            ep_axis="tp", ep_size=tp_sz, sharded_tokens=True, gmm_fn=_gmm_mock,
            phase="prefill", tp_axis="tp", tp_size=tp_sz,
        )

    def _moe_tp_overlap(mx: Any, gw: Any, sgw: Any, sw_gu: Any, sw_dn: Any, e13: Any, e2: Any) -> Any:
        return batch_types.moe_forward_qwen38(
            jax, jnp, lax, cfg, gw, (sw_gu, sw_dn), sgw, e13, e2, None, None, mx,
            ep_axis="tp", ep_size=tp_sz, sharded_tokens=True, gmm_fn=_gmm_mock,
            phase="prefill", tp_axis="tp", tp_size=tp_sz, tp_overlap_chunks=2,
        )

    def _moe_loc(mx: Any, gw: Any, sgw: Any, sw_gu: Any, sw_dn: Any, e13: Any, e2: Any, pk: Any) -> Any:
        return batch_types.moe_forward_qwen38(
            jax, jnp, lax, cfg, gw, (sw_gu, sw_dn), sgw, e13, e2, None, None, mx,
            ep_axis="tp", ep_size=tp_sz, sharded_tokens=True, gmm_fn=_gmm_mock,
            phase="prefill", tp_axis="tp", tp_size=tp_sz, shared_local=pk,
        )

    base_in = (P("tp", None), P(), P(), P("tp", None), P(None, "tp"), P("tp", None, None), P("tp", None, None))
    fn_tp = jax.jit(spmd_mesh.shard_map_compat(jax, _moe_tp, mesh=mesh, in_specs=base_in, out_specs=P("tp", None)))
    fn_ov = jax.jit(spmd_mesh.shard_map_compat(jax, _moe_tp_overlap, mesh=mesh, in_specs=base_in, out_specs=P("tp", None)))
    fn_loc = jax.jit(spmd_mesh.shard_map_compat(jax, _moe_loc, mesh=mesh, in_specs=base_in + (pk_spec,), out_specs=P("tp", None)))

    c_tp = _count_collectives(fn_tp.lower(x_sh, gate_w, sg_gate, gu_tp, dn_tp, w13, w2).compile().as_text())
    c_ov = _count_collectives(fn_ov.lower(x_sh, gate_w, sg_gate, gu_tp, dn_tp, w13, w2).compile().as_text())
    c_loc = _count_collectives(fn_loc.lower(x_sh, gate_w, sg_gate, gu_tp, dn_tp, w13, w2, pk_0).compile().as_text())

    # Mocked routed MoE already AGs m_in once so XLA CSEs tp_sp_shared_mlp_forward's AG; RS drops by 1 and standalone drops both AG+RS (2).
    assert c_loc["reduce-scatter"] == c_tp["reduce-scatter"] - 1
    # Verify non-CSE 1-layer dense/MoE pair drops 2 collectives (1 AG + 1 RS).
    fn_tp_only = jax.jit(
        spmd_mesh.shard_map_compat(
            jax,
            lambda mx, sw_gu, sw_dn, gw: tp_dense_sharding.tp_sp_shared_mlp_forward(
                jnp, lax, mx,
                tp_dense_sharding.TpDenseShardedLayer(None, None, None, None, None, None, None, None, None, None, None, sw_gu, None, sw_dn, None),
                gw, inter_loc=inter // tp_sz, tp_axis="tp", tp_size=tp_sz, use_fp8=False,
            ),
            mesh=mesh, in_specs=(P("tp", None), P("tp", None), P(None, "tp"), P()), out_specs=P("tp", None),
        )
    )
    fn_loc_only = jax.jit(
        spmd_mesh.shard_map_compat(
            jax,
            lambda mx, pk, gw: shared_expert_local.shared_expert_local_forward(jnp, lax, mx, pk, gw, inter=inter),
            mesh=mesh, in_specs=(P("tp", None), pk_spec, P()), out_specs=P("tp", None),
        )
    )
    ct = _count_collectives(fn_tp_only.lower(x_sh, gu_tp, dn_tp, sg_gate).compile().as_text())
    cl = _count_collectives(fn_loc_only.lower(x_sh, pk_0, sg_gate).compile().as_text())
    assert (ct["all-gather"] + ct["reduce-scatter"]) - (cl["all-gather"] + cl["reduce-scatter"]) == 2
    # TP overlap splits shared AG+RS into 2 micro-chunked collectives (+1 AG, +1 RS vs non-CSE / +1 RS vs CSE'd MoE).
    assert c_ov["all-gather"] >= c_tp["all-gather"] + 1
    assert c_ov["reduce-scatter"] >= c_tp["reduce-scatter"] + 1

    y_tp = np.asarray(fn_tp(x_sh, gate_w, sg_gate, gu_tp, dn_tp, w13, w2), dtype=np.float32)
    y_ov = np.asarray(fn_ov(x_sh, gate_w, sg_gate, gu_tp, dn_tp, w13, w2), dtype=np.float32)
    np.testing.assert_allclose(y_ov, y_tp, atol=1e-5, rtol=1e-5)
