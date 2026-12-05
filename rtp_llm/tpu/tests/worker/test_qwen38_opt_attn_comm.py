# -*- coding: utf-8 -*-
"""CPU-JAX unit tests for Qwen3.8 S2 FP8-AG, QSA gather/ring comm, and CP/TP overlap."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest

from _test_helpers import require_jax
from rtp_llm.tpu.worker.models.qwen38 import qsa_paged_attn, tp_dense_sharding
from rtp_llm.tpu.worker.modules.attention import qsa_gather
from rtp_llm.tpu.worker.modules.base import fp8_ag, linear as lin_mod
from rtp_llm.tpu.worker.runtime import spmd_mesh

_COLL_RE = re.compile(r"^\s*%?[\w.\-]+\s*=\s*.*\b(all-gather|reduce-scatter|all-reduce|collective-permute|all-to-all)\(")
_AG_BYTES_RE = re.compile(r"^\s*%?[\w.\-]+\s*=\s*([^\(]+)\s+all-gather\(")


def _count_collectives(hlo_text: str) -> Dict[str, int]:
    counts = {"all-gather": 0, "reduce-scatter": 0, "all-reduce": 0, "collective-permute": 0, "all-to-all": 0}
    for line in hlo_text.splitlines():
        m = _COLL_RE.match(line)
        if m is not None:
            k = m.group(1)
            counts[k] = counts[k] + 1
    return counts


_AR_ELEMS_RE = re.compile(r"^\s*%?[\w.\-]+\s*=\s*(.+?)\s+all-reduce\(")


def _max_ar_kv_elems(hlo_text: str) -> int:
    best = 0
    for line in hlo_text.splitlines():
        m = _AR_ELEMS_RE.match(line)
        if m is None:
            continue
        for dt_m in re.finditer(r"([a-z0-9]+)\[([0-9,]+)\]", m.group(1)):
            dims = [int(d) for d in dt_m.group(2).split(",") if d]
            if len(dims) == 4:
                elems = 1
                for d in dims:
                    elems *= d
                if elems > best:
                    best = elems
    return best


def _dtype_bytes(dtype_str: str) -> int:
    if "32" in dtype_str:
        return 4
    if "16" in dtype_str or "bf16" in dtype_str:
        return 2
    if "8" in dtype_str:
        return 1
    return 4


def _sum_ag_bytes(hlo_text: str) -> int:
    total = 0
    for line in hlo_text.splitlines():
        m = _AG_BYTES_RE.match(line)
        if m is None:
            continue
        shape_str = m.group(1).strip()
        # Handle single tensor or tuple return shapes like (u8[...], f32[...]).
        for dt_m in re.finditer(r"([a-z0-9]+)\[([0-9,]+)\]", shape_str):
            dims = [int(d) for d in dt_m.group(2).split(",") if d]
            elems = 1
            for d in dims:
                elems *= d
            total += elems * _dtype_bytes(dt_m.group(1))
    return total


def test_fp8_ag_quant_parity_hlo_bytes_and_tp_overlap() -> None:
    """Verify FP8 row-scaled AllGather + prequant dot parity, ~50% AG byte cut, and TP overlap."""
    jax, jnp, devs = require_jax(4)
    from jax import lax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.array(devs[:4]), ("tp",))
    rng = np.random.default_rng(13)
    t_total, hid, n_out = 32, 128, 256
    tp_sz = 4

    x_raw = jnp.asarray((rng.standard_normal((t_total, hid)) * 0.5).astype(np.float32), jnp.bfloat16)
    w_f = (rng.standard_normal((n_out, hid)) * 0.2).astype(np.float32)
    sc = (np.maximum(np.max(np.abs(w_f), axis=1, keepdims=True), 1e-12) / 448.0).astype(np.float32)
    wq_np = np.clip(w_f / sc, -448.0, 448.0).astype(np.float32)
    wq_arr = jnp.asarray(wq_np, jnp.float8_e4m3fn)
    ws_arr = jnp.asarray(sc.reshape(n_out), jnp.float32)
    w_deq = (wq_arr.astype(jnp.float32) * ws_arr[:, None]).astype(jnp.bfloat16)

    qr_check = fp8_ag.quantize_rows_fp8(jnp, x_raw)
    ref_q, ref_s = lin_mod.quantize_act_fp8(x_raw, jnp=jnp)
    np.testing.assert_array_equal(np.asarray(qr_check.q, dtype=np.float32), np.asarray(ref_q, dtype=np.float32))
    np.testing.assert_array_equal(np.asarray(qr_check.scale), np.asarray(ref_s))

    x_sh = jax.device_put(x_raw, NamedSharding(mesh, P("tp", None)))
    w_sh = jax.device_put(w_deq, NamedSharding(mesh, P("tp", None)))
    wq_sh = jax.device_put(wq_arr, NamedSharding(mesh, P("tp", None)))
    ws_sh = jax.device_put(ws_arr, NamedSharding(mesh, P("tp")))

    def _bf16_ag(x_loc: Any, w_loc: Any) -> Any:
        x_all = tp_dense_sharding.tp_sp_allgather(lax, x_loc, "tp", tp_sz)
        return lin_mod.bf16_dot(x_all, w_loc, lax=lax, jnp=jnp, out_dtype=jnp.float32)

    def _fp8_ag_fn(x_loc: Any, wql: Any, wsl: Any) -> Any:
        qr = fp8_ag.all_gather_quant_rows(lax, fp8_ag.quantize_rows_fp8(jnp, x_loc), "tp")
        return fp8_ag.fp8_dense_dot_prequant(jax, jnp, lax, qr, wql, wsl, out_dtype=jnp.float32)

    def _ov_bf16(x_loc: Any, w_loc: Any) -> Any:
        return fp8_ag.tp_overlap_ag_dot(
            jax, jnp, lax, x_loc, w_loc, None, tp_axis="tp", tp_size=tp_sz, ag_payload="bf16", overlap_chunks=2, out_dtype=jnp.float32,
        )

    fn_bf16 = jax.jit(spmd_mesh.shard_map_compat(jax, _bf16_ag, mesh=mesh, in_specs=(P("tp", None), P("tp", None)), out_specs=P(None, "tp")))
    fn_fp8 = jax.jit(spmd_mesh.shard_map_compat(jax, _fp8_ag_fn, mesh=mesh, in_specs=(P("tp", None), P("tp", None), P("tp")), out_specs=P(None, "tp")))
    fn_ov = jax.jit(spmd_mesh.shard_map_compat(jax, _ov_bf16, mesh=mesh, in_specs=(P("tp", None), P("tp", None)), out_specs=P(None, "tp")))

    y_bf16 = np.asarray(fn_bf16(x_sh, w_sh), dtype=np.float32)
    y_fp8 = np.asarray(fn_fp8(x_sh, wq_sh, ws_sh), dtype=np.float32)
    y_ov = np.asarray(fn_ov(x_sh, w_sh), dtype=np.float32)

    cos = float(np.sum(y_bf16 * y_fp8) / (np.linalg.norm(y_bf16) * np.linalg.norm(y_fp8) + 1e-12))
    assert cos >= 0.999
    np.testing.assert_allclose(y_ov, y_bf16, atol=1e-5, rtol=1e-5)

    hlo_bf16 = fn_bf16.lower(x_sh, w_sh).compile().as_text()
    hlo_fp8 = fn_fp8.lower(x_sh, wq_sh, ws_sh).compile().as_text()
    hlo_ov = fn_ov.lower(x_sh, w_sh).compile().as_text()
    assert _sum_ag_bytes(hlo_fp8) < 0.6 * _sum_ag_bytes(hlo_bf16)
    assert _count_collectives(hlo_ov)["all-gather"] == 2

    # Check tp_row_proj_rs overlap parity and micro-chunked RS count.
    w_row_sh = jax.device_put(w_deq[:hid, :], NamedSharding(mesh, P(None, "tp")))
    x_full_sh = jax.device_put(jnp.asarray((rng.standard_normal((t_total, hid)) * 0.3).astype(np.float32), jnp.bfloat16), NamedSharding(mesh, P(None, "tp")))
    fn_rs_ref = jax.jit(spmd_mesh.shard_map_compat(
        jax, lambda xf, wr: fp8_ag.tp_row_proj_rs(jax, jnp, lax, xf, wr, None, "tp", tp_sz, overlap_chunks=1, out_dtype=jnp.float32),
        mesh=mesh, in_specs=(P(None, "tp"), P(None, "tp")), out_specs=P("tp", None),
    ))
    fn_rs_ov = jax.jit(spmd_mesh.shard_map_compat(
        jax, lambda xf, wr: fp8_ag.tp_row_proj_rs(jax, jnp, lax, xf, wr, None, "tp", tp_sz, overlap_chunks=2, out_dtype=jnp.float32),
        mesh=mesh, in_specs=(P(None, "tp"), P(None, "tp")), out_specs=P("tp", None),
    ))
    np.testing.assert_allclose(np.asarray(fn_rs_ov(x_full_sh, w_row_sh)), np.asarray(fn_rs_ref(x_full_sh, w_row_sh)), atol=1e-5, rtol=1e-5)
    assert _count_collectives(fn_rs_ov.lower(x_full_sh, w_row_sh).compile().as_text())["reduce-scatter"] == 2


def test_choose_attn_comm_and_no_env_in_qsa_paged_attn() -> None:
    """Verify table-driven comm selection and absence of os.environ in qsa_paged_attn.py."""
    for n_pg, thr, exp in [(0, 64, "gather"), (64, 64, "gather"), (65, 64, "ring"), (256, 512, "gather"), (513, 512, "ring")]:
        assert qsa_gather.choose_attn_comm(4096, 3, 256, 512, n_pg, 128, 2, 8, thr) == exp
    assert qsa_gather.choose_attn_comm(4096, 3, 256, 512, 1024, 128, 2, 1, 64) == "gather"
    cfg_default = qsa_paged_attn.QsaPagedAttnConfig(24, 2, 256, 4, 128, 4, 512, 128, 512, 256 ** -0.5, p_buckets=(64,))
    assert qsa_paged_attn._resolve_p_cands(cfg_default, 512, 32) == [64]
    src = Path(qsa_paged_attn.__file__).read_text(encoding="utf-8")
    assert "os.environ" not in src and "os.getenv" not in src


@pytest.mark.parametrize("n_sub", [16, 64, 128, 256])
def test_cp_gather_ring_and_compute_comm_overlap_parity(n_sub: int) -> None:
    """Verify gather_pages_psum, ring, and CP overlap modes produce identical outputs across 4 devices."""
    jax, jnp, devs = require_jax(4)
    from jax import lax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.array(devs[:4]), ("cp",))
    rng = np.random.default_rng(50 + n_sub)
    cp_sz, s_max, pt, c_rat, kvh, rep_loc, d = 4, 2, 128, 4, 1, 2, 128
    p_max = n_sub // s_max
    blocks_per_rank = max(p_max, 4)
    t_total = 128
    t_loc = t_total // cp_sz
    k_top = 16
    ht_loc = kvh * rep_loc

    q_rot = jax.device_put(jnp.asarray((rng.standard_normal((t_total, ht_loc, d)) * 0.4).astype(np.float32), jnp.bfloat16), NamedSharding(mesh, P("cp", None, None)))
    q_idx = jax.device_put(jnp.asarray((rng.standard_normal((t_total, 2, 128)) * 0.3).astype(np.float32), jnp.bfloat16), NamedSharding(mesh, P("cp", None, None)))
    qk_p = jax.device_put(jnp.asarray((rng.standard_normal((cp_sz * blocks_per_rank, pt, kvh, d)) * 0.3).astype(np.float32), jnp.bfloat16), NamedSharding(mesh, P("cp", None, None, None)))
    qv_p = jax.device_put(jnp.asarray((rng.standard_normal((cp_sz * blocks_per_rank, pt, kvh, d)) * 0.3).astype(np.float32), jnp.bfloat16), NamedSharding(mesh, P("cp", None, None, None)))
    qi_fp8 = jax.device_put(jnp.asarray((rng.standard_normal((cp_sz * blocks_per_rank, pt // c_rat, 128)) * 0.2).astype(np.float32), jnp.float8_e4m3fn), NamedSharding(mesh, P("cp", None, None)))
    qi_sc = jax.device_put(jnp.full((cp_sz * blocks_per_rank, pt // c_rat), 1.0, jnp.float32), NamedSharding(mesh, P("cp", None)))

    pt_np = np.full((s_max, p_max), -1, dtype=np.int32)
    kv_lens_np = np.zeros((s_max,), dtype=np.int32)
    for s in range(s_max):
        kv_lens_np[s] = max(pt, (p_max - 1) * pt + 17)
        for p in range(p_max):
            pt_np[s, p] = ((s * p_max + p) * 3) % (cp_sz * blocks_per_rank)
    pos_np = np.tile(np.arange(t_total, dtype=np.int32) % pt, 1)
    seq_np = np.arange(t_total, dtype=np.int32) % s_max
    val_np = np.ones((t_total,), dtype=np.bool_)

    pt_sh = jax.device_put(jnp.asarray(pt_np), NamedSharding(mesh, P()))
    kvl_sh = jax.device_put(jnp.asarray(kv_lens_np), NamedSharding(mesh, P()))
    pos_sh = jax.device_put(jnp.asarray(pos_np), NamedSharding(mesh, P("cp")))
    seq_sh = jax.device_put(jnp.asarray(seq_np), NamedSharding(mesh, P("cp")))
    val_sh = jax.device_put(jnp.asarray(val_np), NamedSharding(mesh, P("cp")))

    def _run_cfg(gather_max_pages: int, cp_overlap: bool) -> Any:
        cfg = qsa_paged_attn.QsaPagedAttnConfig(
            num_attention_heads=ht_loc, num_key_value_heads=kvh, head_dim=d,
            indexer_n_heads=2, indexer_head_dim=128, indexer_compress_ratio=c_rat,
            indexer_block_topk=k_top, page_tokens=pt, p_max=p_max, sm_scale=float(d) ** -0.5,
            p_buckets=(), gather_max_pages=gather_max_pages, qsa_kernel="v1", cp_attn_overlap=cp_overlap,
        )

        def _body(qr: Any, qir: Any, qkp: Any, qvp: Any, qif: Any, qis: Any, pt_a: Any, p: Any, s: Any, v: Any, kvl: Any) -> Any:
            return qsa_paged_attn.qsa_paged_attn_forward(
                jax, jnp, lax, cfg, qr, qir, qkp, qvp, qif, qis, pt_a, p, s, v, kvl,
                jnp.int32(t_total), ring_axis="cp", ring_size=cp_sz, rank_i32=lax.axis_index("cp"),
                blocks_per_rank=blocks_per_rank,
            )

        in_sp = (P("cp", None, None), P("cp", None, None), P("cp", None, None, None), P("cp", None, None, None), P("cp", None, None), P("cp", None), P(), P("cp"), P("cp"), P("cp"), P())
        return jax.jit(spmd_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=in_sp, out_specs=P("cp", None, None)))

    fn_ring = _run_cfg(0, False)
    fn_gather = _run_cfg(512, False)
    fn_gather_ov = _run_cfg(512, True)
    fn_ring_ov = _run_cfg(0, True)

    args = (q_rot, q_idx, qk_p, qv_p, qi_fp8, qi_sc, pt_sh, pos_sh, seq_sh, val_sh, kvl_sh)
    out_ring = np.asarray(fn_ring(*args), dtype=np.float32)
    out_gather = np.asarray(fn_gather(*args), dtype=np.float32)
    out_gather_ov = np.asarray(fn_gather_ov(*args), dtype=np.float32)
    out_ring_ov = np.asarray(fn_ring_ov(*args), dtype=np.float32)

    np.testing.assert_allclose(out_gather, out_ring, atol=2e-3, rtol=1e-3)
    np.testing.assert_allclose(out_gather_ov, out_gather, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(out_ring_ov, out_ring, atol=1e-5, rtol=1e-5)

    if n_sub == 64:
        hlo_ring = fn_ring.lower(*args).compile().as_text()
        hlo_gather = fn_gather.lower(*args).compile().as_text()
        hlo_gov = fn_gather_ov.lower(*args).compile().as_text()
        hlo_rov = fn_ring_ov.lower(*args).compile().as_text()
        c_ring = _count_collectives(hlo_ring)
        c_gather = _count_collectives(hlo_gather)
        c_rov = _count_collectives(hlo_rov)
        assert c_ring["collective-permute"] >= 1
        assert c_gather["collective-permute"] == 0 and c_gather["all-reduce"] >= 2
        assert _max_ar_kv_elems(hlo_gov) <= _max_ar_kv_elems(hlo_gather) // 2
        assert c_rov["collective-permute"] >= 2
