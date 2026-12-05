# -*- coding: utf-8 -*-
"""CPU-JAX tests for GLM-5.3 prefill MoE: router parity, pad mask, ragged v2, and TP/EP compute-comm overlap."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _run_4dev(code: str) -> None:
    env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT), XLA_FLAGS="--xla_force_host_platform_device_count=4")
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_router_impl_sort_vs_rowmax_and_pad_mask() -> None:
    import jax.numpy as jnp
    from rtp_llm.tpu.worker.models.glm53.prefill_opts import Glm53PrefillOpts
    from rtp_llm.tpu.worker.modules.moe.prefill_ep import Glm53PrefillMoe

    rng = np.random.default_rng(11)
    h2 = jnp.asarray(rng.normal(scale=0.3, size=(16, 12)).astype(np.float32))
    rw = jnp.asarray(rng.normal(scale=0.2, size=(16, 12)).astype(np.float32))
    rb = jnp.asarray(rng.normal(scale=0.05, size=(16,)).astype(np.float32))
    valid = jnp.asarray([True] * 11 + [False] * 5, dtype=jnp.bool_)

    moe = Glm53PrefillMoe()
    ids_s, w_s = moe.route(h2, rw, rb, tok_valid=valid, topk=4, route_scale=2.5, opts=Glm53PrefillOpts(router_topk_impl="sort"), pin=False)
    ids_r, w_r = moe.route(h2, rw, rb, tok_valid=valid, topk=4, route_scale=2.5, opts=Glm53PrefillOpts(router_topk_impl="rowmax"), pin=False)
    ids_p, w_p = moe.route(h2, rw, rb, tok_valid=valid, topk=4, route_scale=2.5, opts=Glm53PrefillOpts(router_topk_impl="pallas"), pin=False)

    np.testing.assert_array_equal(np.asarray(ids_s), np.asarray(ids_r))
    np.testing.assert_allclose(np.asarray(w_s), np.asarray(w_r), atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(ids_s), np.asarray(ids_p))

    # With moe_pad_mask=True, valid rows are identical and pad rows go to local expert with weight 0.0
    ids_m, w_m = moe.route(h2, rw, rb, tok_valid=valid, topk=4, route_scale=2.5, opts=Glm53PrefillOpts(moe_pad_mask=True), pin=False)
    np.testing.assert_array_equal(np.asarray(ids_m[:11]), np.asarray(ids_s[:11]))
    np.testing.assert_allclose(np.asarray(w_m[:11]), np.asarray(w_s[:11]), atol=1e-6)
    np.testing.assert_array_equal(np.asarray(ids_m[11:]), 0)
    np.testing.assert_array_equal(np.asarray(w_m[11:]), 0.0)


def test_ragged_v2_headroom_inverse_scatter_and_schedule_skew() -> None:
    import jax.numpy as jnp
    from rtp_llm.tpu.worker.modules.moe.prefill_ep import invert_perm_scatter, ragged_m_cap_v2

    c4 = ragged_m_cap_v2(4096, 4, headroom_div=4)
    c8 = ragged_m_cap_v2(4096, 4, headroom_div=8)
    assert c4 % 128 == 0 and c8 % 128 == 0 and c8 <= c4 <= 4096

    rng = np.random.default_rng(23)
    perm = jnp.asarray(rng.permutation(64), dtype=jnp.int32)
    y_sorted = jnp.asarray(rng.normal(size=(64, 16)).astype(np.float32))
    np.testing.assert_array_equal(np.asarray(invert_perm_scatter(y_sorted, perm)), np.asarray(y_sorted[jnp.argsort(perm)]))

    # Mock schedule check for skew (all tokens to expert 0) stays finite inside ep shard_map
    _run_4dev(
        """
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import PartitionSpec as P
from rtp_llm.tpu.worker.kernels.moe_dispatch import _default_r2a_schedule
from rtp_llm.tpu.worker.runtime import spmd_mesh

devs = jax.devices()[:4]
mesh = spmd_mesh.build_stage_mesh(devs, (4,), ("ep",), ring_order=False)
tk_ids = spmd_mesh.put_host_array_to_global_sharding(jax, np.zeros((16, 4), np.int32), (16, 4), spmd_mesh.make_sharding(mesh, ("ep", None)))
tk_w = spmd_mesh.put_host_array_to_global_sharding(jax, np.ones((16, 4), np.float32) * 0.25, (16, 4), spmd_mesh.make_sharding(mesh, ("ep", None)))

def _run(ids, w):
    return _default_r2a_schedule(jnp, lax, ids, w, e_loc=2, ep_axis="ep")

out_sched = jax.jit(spmd_mesh.shard_map_compat(jax, _run, mesh=mesh, in_specs=(P("ep", None), P("ep", None)), out_specs=P()))(tk_ids, tk_w)
assert all(np.all(np.isfinite(np.asarray(jax.device_get(x)))) for x in out_sched if "dtype" in dir(x))
"""
    )


def test_cp_ep_pad_mask_and_tp_ep_microbatch_and_shared_overlap_parity_and_hlo() -> None:
    _run_4dev(
        """
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from rtp_llm.tpu.worker.models.glm53.layer_ops import eval_ep_moe
from rtp_llm.tpu.worker.models.glm53.prefill_opts import Glm53PrefillOpts
from rtp_llm.tpu.worker.modules.moe.prefill_ep import (
    Glm53PrefillMoe, routed_and_shared_overlap, tp_mlp_overlap
)
from rtp_llm.tpu.worker.runtime import spmd_mesh

devs = jax.devices()[:4]
mesh = spmd_mesh.build_stage_mesh(devs, (4,), ("ep",), ring_order=False)
tp_mesh = spmd_mesh.build_stage_mesh(devs, (4,), ("tp",), ring_order=False)

rng = np.random.default_rng(31)
t_all, h_dim, inter, n_exp, e_loc, topk = 32, 16, 24, 8, 2, 2
h_np = rng.normal(scale=0.1, size=(t_all, h_dim)).astype(np.float32)
valid_np = np.array([True] * 22 + [False] * 10, dtype=bool)
rw_np = rng.normal(scale=0.2, size=(n_exp, h_dim)).astype(np.float32)
rb_np = rng.normal(scale=0.05, size=(n_exp,)).astype(np.float32)
w13_np = rng.normal(scale=0.1, size=(n_exp, h_dim, 2 * inter)).astype(np.float32)
w2_np = rng.normal(scale=0.1, size=(n_exp, inter, h_dim)).astype(np.float32)
sh_g_np = rng.normal(scale=0.1, size=(inter, h_dim)).astype(np.float32)
sh_u_np = rng.normal(scale=0.1, size=(inter, h_dim)).astype(np.float32)
sh_d_np = rng.normal(scale=0.1, size=(h_dim, inter)).astype(np.float32)

h_d = spmd_mesh.put_host_array_to_global_sharding(jax, h_np, h_np.shape, spmd_mesh.make_sharding(mesh, ("ep", None)))
v_d = spmd_mesh.put_host_array_to_global_sharding(jax, valid_np, valid_np.shape, spmd_mesh.make_sharding(mesh, ("ep",)))
w13_d = spmd_mesh.put_host_array_to_global_sharding(jax, w13_np, w13_np.shape, spmd_mesh.make_sharding(mesh, ("ep", None, None)))
w2_d = spmd_mesh.put_host_array_to_global_sharding(jax, w2_np, w2_np.shape, spmd_mesh.make_sharding(mesh, ("ep", None, None)))
rw_d = spmd_mesh.put_host_array_to_global_sharding(jax, rw_np, rw_np.shape, spmd_mesh.make_sharding(mesh, ()))
rb_d = spmd_mesh.put_host_array_to_global_sharding(jax, rb_np, rb_np.shape, spmd_mesh.make_sharding(mesh, ()))
shg_d = spmd_mesh.put_host_array_to_global_sharding(jax, sh_g_np, sh_g_np.shape, spmd_mesh.make_sharding(mesh, ()))
shu_d = spmd_mesh.put_host_array_to_global_sharding(jax, sh_u_np, sh_u_np.shape, spmd_mesh.make_sharding(mesh, ()))
shd_d = spmd_mesh.put_host_array_to_global_sharding(jax, sh_d_np, sh_d_np.shape, spmd_mesh.make_sharding(mesh, ()))

moe = Glm53PrefillMoe()
def _sh_mlp(x, sg, su, sd):
    g = jnp.matmul(x, sg.T)
    u = jnp.matmul(x, su.T)
    return jnp.matmul(jax.nn.silu(g) * u, sd.T)

def _build_moe_fn(opts_obj):
    def _fn(h, v, rw, rb, w13, w2, sg, su, sd):
        ids, wts = moe.route(h, rw, rb, tok_valid=v, topk=topk, route_scale=2.5, opts=opts_obj, pin=False, ep_axis="ep", e_loc=e_loc)
        sh_f = lambda x: _sh_mlp(x, sg, su, sd)
        out = routed_and_shared_overlap(h, wts, ids, w13, None, w2, None, sh_f, ep_axis="ep", ep_size=4, opts=opts_obj, use_tpu=False, parity=False)
        return out, ids, wts
    return jax.jit(spmd_mesh.shard_map_compat(
        jax, _fn, mesh=mesh,
        in_specs=(P("ep", None), P("ep"), P(), P(), P("ep", None, None), P("ep", None, None), P(), P(), P()),
        out_specs=(P("ep", None), P("ep", None), P("ep", None)),
    ))

fn_base = _build_moe_fn(Glm53PrefillOpts())
fn_mask = _build_moe_fn(Glm53PrefillOpts(moe_pad_mask=True))
fn_ov = _build_moe_fn(Glm53PrefillOpts(moe_pad_mask=True, shared_expert_overlap=True, tp_overlap=True))

call_args = (h_d, v_d, rw_d, rb_d, w13_d, w2_d, shg_d, shu_d, shd_d)
out_base, _, _ = fn_base(*call_args)
out_mask, ids_m, wts_m = fn_mask(*call_args)
out_ov, _, _ = fn_ov(*call_args)

np.testing.assert_allclose(np.asarray(jax.device_get(out_mask[:22])), np.asarray(jax.device_get(out_base[:22])), atol=1e-5, rtol=1e-5)
np.testing.assert_allclose(np.asarray(jax.device_get(out_ov)), np.asarray(jax.device_get(out_mask)), atol=1e-5, rtol=1e-5)
assert np.all(np.asarray(jax.device_get(wts_m))[22:] == 0.0)
# Verify padded tokens on rank 3 (rows 24..31) stayed on own rank 3 (expert ids >= 6)
ids_m_np = np.asarray(jax.device_get(ids_m))
assert np.all(ids_m_np[24:32] == 3 * e_loc)

low_ov = fn_ov.lower(*call_args).as_text()
hlo_ov = fn_ov.lower(*call_args).compile().as_text()
assert low_ov.count("all_gather") >= 2 and "all-gather" in hlo_ov, f"expected pipelined multi-microbatch all-gather, stablehlo={low_ov.count('all_gather')}"

# Verify TP MLP compute-comm overlap matches monolithic lax.psum + emits multiple all-reduce collectives
tp_h = spmd_mesh.put_host_array_to_global_sharding(jax, h_np, h_np.shape, spmd_mesh.make_sharding(tp_mesh, ()))
tp_w1_loc = spmd_mesh.put_host_array_to_global_sharding(jax, rng.normal(scale=0.1, size=(16, 24)), (16, 24), spmd_mesh.make_sharding(tp_mesh, (None, "tp")))
tp_w2_loc = spmd_mesh.put_host_array_to_global_sharding(jax, rng.normal(scale=0.1, size=(16, 24)), (16, 24), spmd_mesh.make_sharding(tp_mesh, (None, "tp")))
def _tp_fn2(micro):
    def _body(x, w1, w2):
        return tp_mlp_overlap(x, lambda xc: jnp.matmul(jax.nn.silu(jnp.matmul(xc, w1)), w2.T), tp_axis="tp", tp_size=4, micro_batches=micro)
    return jax.jit(spmd_mesh.shard_map_compat(jax, _body, mesh=tp_mesh, in_specs=(P(), P(None, "tp"), P(None, "tp")), out_specs=P()))

f_tp1, f_tp2 = _tp_fn2(1), _tp_fn2(2)
np.testing.assert_allclose(np.asarray(jax.device_get(f_tp2(tp_h, tp_w1_loc, tp_w2_loc))), np.asarray(jax.device_get(f_tp1(tp_h, tp_w1_loc, tp_w2_loc))), atol=1e-5, rtol=1e-5)
low_tp2 = f_tp2.lower(tp_h, tp_w1_loc, tp_w2_loc).as_text()
hlo_tp2 = f_tp2.lower(tp_h, tp_w1_loc, tp_w2_loc).compile().as_text()
assert low_tp2.count("all_reduce") >= 2 and "all-reduce" in hlo_tp2, f"expected microbatched all-reduce ops, stablehlo={low_tp2.count('all_reduce')}"
print("MOE_AND_OVERLAP_OK")
"""
    )
