# -*- coding: utf-8 -*-
"""CPU-JAX tests for GLM-5.3 CP KV write (SparseCore path), unzigzag, single-launch, and CP compute-comm overlap."""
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


def test_unzigzag_permutation_involution() -> None:
    import jax.numpy as jnp
    from rtp_llm.tpu.worker.modules.mla.cp_kv import unzigzag_cp_inverse, zigzag_cp_perm
    from rtp_llm.tpu.worker.runtime import spmd_mesh

    for cp in (1, 2, 4, 8):
        t = 16 * max(1, cp)
        x = np.arange(t * 3, dtype=np.float32).reshape(t, 3)
        if cp > 1:
            zig = spmd_mesh.cp_shard_sequence(x, cp, seq_axis=0, zigzag=True)
            perm = zigzag_cp_perm(t, cp)
            np.testing.assert_array_equal(zig, x[perm])
        else:
            zig = x
        rec = np.asarray(unzigzag_cp_inverse(jnp.asarray(zig), cp))
        np.testing.assert_array_equal(rec, x)


def test_default_vs_sc_writer_and_cp_overlap_parity_and_hlo() -> None:
    _run_4dev(
        """
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from rtp_llm.tpu.worker.models.glm53.config import (
    Glm53Geometry, Glm53StepMeta, PAGE_SIZE, TOPK, build_step_meta, pack_step_meta, step_meta_layout
)
from rtp_llm.tpu.worker.models.glm53.exec_spmd_meta import _pack_tok_meta, _unpack_step_meta
from rtp_llm.tpu.worker.models.glm53.layer_ops import _PureJaxStageDsa
from rtp_llm.tpu.worker.modules.mla.cp_kv import (
    CpOverlapKvWriter, DefaultCpKvWriter, SparseCoreCpKvWriter, cp_overlap_write_and_attend, unzigzag_cp_inverse
)
from rtp_llm.tpu.worker.models.glm53.prefill_opts import Glm53PrefillOpts
from rtp_llm.tpu.worker.runtime import spmd_mesh

devs = jax.devices()[:4]
assert len(devs) == 4
mesh = spmd_mesh.build_stage_mesh(devs, (4,), ("cp",), ring_order=False)
geom = Glm53Geometry(num_layers=4, hidden=16, dense_inter=32, moe_inter=16, n_experts=8, n_heads=4, q_lora=8, kv_lora=512, nope=16, rope=64, v_head=16, topk=2, vocab=64)
dsa = _PureJaxStageDsa(geom)

# 3 seqs with prefix seq_lens>0, partial pages, plus pad rows up to T=24 (cp=4 zigzag -> 3 per half)
s_b, p_b, t_b, n_pages = 4, 2, 24, 6
cu = [0, 6, 11, 18]
# seq0: prefix 2 + 6 = 8; seq1: prefix 1020 + 5 = 1025 (spans page 1 -> 2); seq2: prefix 1 + 7 = 8
kv_lens = [8, 1025, 8]
bts = [[0, -1], [1, 2], [3, -1]]
step_inputs = {"cu_seqlens": cu, "kv_lens": kv_lens, "block_tables": [[0], [1, 2], [3]]}
step = build_step_meta(step_inputs, num_blocks={"mla_kv": n_pages, "indexer_kv": n_pages}, page_size=PAGE_SIZE)
pos = [2,3,4,5,6,7,  1020,1021,1022,1023,1024,  1,2,3,4,5,6,7]
toks = list(range(10, 10 + 18))

meta_np = pack_step_meta(t_b, s_b, p_b, step, toks + [0] * (t_b - 18), pos + [0] * (t_b - 18))
tok_np = _pack_tok_meta(toks + [0] * (t_b - 18), pos + [0] * (t_b - 18), step, t_b, uses_cp=True, cp_size=4, cp_zigzag=True)

rng = np.random.default_rng(7)
kn_seq = rng.uniform(-1.0, 1.0, size=(t_b, 512)).astype(np.float32)
kr_seq = rng.uniform(-1.0, 1.0, size=(t_b, 64)).astype(np.float32)
from rtp_llm.tpu.worker.modules.attention import mla_dsa
kn_f8_seq, kr_f8_seq = mla_dsa.quantize_mla_kv(jnp.asarray(kn_seq), jnp.asarray(kr_seq), 1.0)
kn_zig = spmd_mesh.cp_shard_sequence(np.asarray(kn_f8_seq), 4, seq_axis=0, zigzag=True)
kr_zig = spmd_mesh.cp_shard_sequence(np.asarray(kr_f8_seq), 4, seq_axis=0, zigzag=True)
idx_rows_seq = np.asarray(mla_dsa.pack_indexer_k_rows(jnp.asarray(rng.uniform(-1.0, 1.0, size=(t_b, 128)).astype(np.float32)), 128))
idx_zig = spmd_mesh.cp_shard_sequence(idx_rows_seq, 4, seq_axis=0, zigzag=True)

mn_init = jnp.zeros((n_pages, PAGE_SIZE, 128), jnp.uint32)
mr_init = jnp.zeros((n_pages, PAGE_SIZE // 4, 128), jnp.uint32)
ip_init = jnp.zeros((n_pages, PAGE_SIZE // 4, 4, 256), jnp.uint8)
sentinel_mn = mn_init.at[5].set(jnp.uint32(77))
sentinel_mr = mr_init.at[5].set(jnp.uint32(66))
sentinel_ip = ip_init.at[5].set(jnp.uint8(55))

def _run_writer(writer_cls):
    w = writer_cls()
    def _fn(kn, kr, ir, tm, mf, mn, mr, ip):
        u = _unpack_step_meta(mf, t_b, s_b, p_b)
        step_m = Glm53StepMeta(u.tok, u.pos, u.seq_lens, u.q_lens, u.cu_q_lens, u.page_indices, u.distribution, u.scalars)
        return w.write(kn, kr, ir, tm[:, 1], tm[:, 2], tm[:, 3] != 0, (mn, mr, ip), step_m, cp_axis="cp", cp_size=4, zigzag=True, dsa=dsa)
    sm = spmd_mesh.shard_map_compat(
        jax, _fn, mesh=mesh,
        in_specs=(P("cp", None), P("cp", None), P("cp", None), P("cp", None), P(), P(), P(), P()),
        out_specs=(P(), P(), P()),
    )
    return jax.jit(sm)(
        spmd_mesh.put_host_array_to_global_sharding(jax, kn_zig, kn_zig.shape, spmd_mesh.make_sharding(mesh, ("cp", None))),
        spmd_mesh.put_host_array_to_global_sharding(jax, kr_zig, kr_zig.shape, spmd_mesh.make_sharding(mesh, ("cp", None))),
        spmd_mesh.put_host_array_to_global_sharding(jax, idx_zig, idx_zig.shape, spmd_mesh.make_sharding(mesh, ("cp", None))),
        spmd_mesh.put_host_array_to_global_sharding(jax, tok_np, tok_np.shape, spmd_mesh.make_sharding(mesh, ("cp", None))),
        spmd_mesh.put_host_array_to_global_sharding(jax, meta_np, meta_np.shape, spmd_mesh.make_sharding(mesh, ())),
        sentinel_mn, sentinel_mr, sentinel_ip,
    )

mn_def, mr_def, ip_def = _run_writer(DefaultCpKvWriter)
mn_sc, mr_sc, ip_sc = _run_writer(SparseCoreCpKvWriter)
mn_ov, mr_ov, ip_ov = _run_writer(CpOverlapKvWriter)

for got_m, got_r, got_i in ((mn_sc, mr_sc, ip_sc), (mn_ov, mr_ov, ip_ov)):
    np.testing.assert_array_equal(np.asarray(jax.device_get(got_m)), np.asarray(jax.device_get(mn_def)))
    np.testing.assert_array_equal(np.asarray(jax.device_get(got_r)), np.asarray(jax.device_get(mr_def)))
    np.testing.assert_array_equal(np.asarray(jax.device_get(got_i)), np.asarray(jax.device_get(ip_def)))
    assert got_m.shape == sentinel_mn.shape and got_m.dtype == sentinel_mn.dtype
    assert got_r.shape == sentinel_mr.shape and got_r.dtype == sentinel_mr.dtype
    assert got_i.shape == sentinel_ip.shape and got_i.dtype == sentinel_ip.dtype
    # Unused sentinel page 5 untouched by OOB / pad rows
    assert int(np.asarray(jax.device_get(got_m[5, 0, 0]))) == 77
    assert int(np.asarray(jax.device_get(got_r[5, 0, 0]))) == 66
    assert int(np.asarray(jax.device_get(got_i[5, 0, 0, 0]))) == 55

# Full attention parity & HLO check for cp_overlap and cp_single_launch
qa_seq = rng.normal(scale=0.1, size=(t_b, 4, 512)).astype(np.float32)
qr_seq = rng.normal(scale=0.1, size=(t_b, 4, 64)).astype(np.float32)
iq_seq = rng.normal(scale=0.1, size=(t_b, 32, 128)).astype(np.float32)
iw_seq = rng.normal(scale=0.1, size=(t_b, 32)).astype(np.float32)
qa_zig = spmd_mesh.cp_shard_sequence(qa_seq, 4, seq_axis=0, zigzag=True)
qr_zig = spmd_mesh.cp_shard_sequence(qr_seq, 4, seq_axis=0, zigzag=True)
iq_zig = spmd_mesh.cp_shard_sequence(iq_seq, 4, seq_axis=0, zigzag=True)
iw_zig = spmd_mesh.cp_shard_sequence(iw_seq, 4, seq_axis=0, zigzag=True)
tk_init = jnp.full((t_b, TOPK), -1, jnp.int32)

def _build_attend(opts_obj):
    def _fn(qa, qr, iq, iw, ik, kn, kr, tm, mf, mn, mr, ip, tk):
        u = _unpack_step_meta(mf, t_b, s_b, p_b)
        step_m = Glm53StepMeta(u.tok, u.pos, u.seq_lens, u.q_lens, u.cu_q_lens, u.page_indices, u.distribution, u.scalars)
        return cp_overlap_write_and_attend(
            qa, qr, (iq, iw, ik), kn, kr, (mn, mr, ip), tk, step_m, tm[:, 1], tm[:, 2], tm[:, 3] != 0,
            s_b=s_b, dsa=dsa, geom=geom, k_scale=1.0, cp_axis="cp", cp_size=4, kv_axis=None, ppr=0, zigzag=True, opts=opts_obj,
        )
    return jax.jit(spmd_mesh.shard_map_compat(
        jax, _fn, mesh=mesh,
        in_specs=(P("cp", None, None), P("cp", None, None), P("cp", None, None), P("cp", None), P("cp", None), P("cp", None), P("cp", None), P("cp", None), P(), P(), P(), P(), P("cp", None)),
        out_specs=(P("cp", None, None), P(), P(), P(), P("cp", None)),
    ))

args = (
    spmd_mesh.put_host_array_to_global_sharding(jax, qa_zig, qa_zig.shape, spmd_mesh.make_sharding(mesh, ("cp", None, None))),
    spmd_mesh.put_host_array_to_global_sharding(jax, qr_zig, qr_zig.shape, spmd_mesh.make_sharding(mesh, ("cp", None, None))),
    spmd_mesh.put_host_array_to_global_sharding(jax, iq_zig, iq_zig.shape, spmd_mesh.make_sharding(mesh, ("cp", None, None))),
    spmd_mesh.put_host_array_to_global_sharding(jax, iw_zig, iw_zig.shape, spmd_mesh.make_sharding(mesh, ("cp", None))),
    spmd_mesh.put_host_array_to_global_sharding(jax, idx_zig, idx_zig.shape, spmd_mesh.make_sharding(mesh, ("cp", None))),
    spmd_mesh.put_host_array_to_global_sharding(jax, kn_zig, kn_zig.shape, spmd_mesh.make_sharding(mesh, ("cp", None))),
    spmd_mesh.put_host_array_to_global_sharding(jax, kr_zig, kr_zig.shape, spmd_mesh.make_sharding(mesh, ("cp", None))),
    spmd_mesh.put_host_array_to_global_sharding(jax, tok_np, tok_np.shape, spmd_mesh.make_sharding(mesh, ("cp", None))),
    spmd_mesh.put_host_array_to_global_sharding(jax, meta_np, meta_np.shape, spmd_mesh.make_sharding(mesh, ())),
    mn_init, mr_init, ip_init,
    spmd_mesh.put_host_array_to_global_sharding(jax, np.asarray(tk_init), tk_init.shape, spmd_mesh.make_sharding(mesh, ("cp", None))),
)

fn_ref = _build_attend(Glm53PrefillOpts())
fn_ov = _build_attend(Glm53PrefillOpts(cp_overlap=True))
fn_sl = _build_attend(Glm53PrefillOpts(cp_single_launch=True))

out_ref = fn_ref(*args)
out_ov = fn_ov(*args)
out_sl = fn_sl(*args)

np.testing.assert_allclose(np.asarray(jax.device_get(out_ov[0])), np.asarray(jax.device_get(out_ref[0])), atol=1e-5, rtol=1e-5)
np.testing.assert_allclose(np.asarray(jax.device_get(out_sl[0])), np.asarray(jax.device_get(out_ref[0])), atol=1e-5, rtol=1e-5)

hlo_low = fn_ov.lower(*args).as_text()
hlo_ov = fn_ov.lower(*args).compile().as_text()
assert "collective_permute" in hlo_low and "collective-permute" in hlo_ov, "expected collective-permute in cp_overlap HLO"
print("CP_KV_ALL_OK")
"""
    )
