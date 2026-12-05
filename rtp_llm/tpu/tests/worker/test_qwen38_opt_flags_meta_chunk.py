# -*- coding: utf-8 -*-
"""CPU-JAX unit tests for Qwen3.8 S5 opt_flags, meta_pack, chunk planner, and zero-recompile e2e."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import _qwen_test_ckpt as qck
from _test_helpers import require_jax
from rtp_llm.tpu.worker.kernels import gmm as k_gmm
from rtp_llm.tpu.worker.models.qwen38 import (
    config as qcfg,
    opt_flags,
    pools_store,
    prefill_chunking,
    prefill_meta_pack,
    prefill_spmd,
    weights_pools as qwl,
)
from rtp_llm.tpu.worker.runtime import spmd_mesh


def test_prefill_opt_flags_defaults_validation_and_distinct_graph_keys() -> None:
    """Verify default-OFF invariance, bad-value rejection, unknown-key tolerance, and distinct keys."""
    dflt = opt_flags.parse_prefill_opt_flags(None)
    assert dflt == opt_flags.PrefillOptFlags()
    assert dflt.is_default()
    assert dflt.graph_key() == ()

    # Unknown unrelated runner config keys are ignored.
    parsed = opt_flags.parse_prefill_opt_flags({"unrelated_runner_key": 123, "prefill_opt_meta_pack": None})
    assert parsed == dflt

    # Each non-default switch produces a unique, non-empty graph_key.
    variants = [
        opt_flags.parse_prefill_opt_flags({"prefill_opt_shared_expert": "local_replicated"}),
        opt_flags.parse_prefill_opt_flags({"prefill_opt_ag_payload": "fp8_rowscaled"}),
        opt_flags.parse_prefill_opt_flags({"prefill_opt_qsa_gather_pages": 256}),
        opt_flags.parse_prefill_opt_flags({"prefill_opt_qsa_kernel": "v2"}),
        opt_flags.parse_prefill_opt_flags({"prefill_opt_hc_impl": "pallas_fused"}),
        opt_flags.parse_prefill_opt_flags({"prefill_opt_meta_pack": True}),
        opt_flags.parse_prefill_opt_flags({"prefill_opt_chunk_plan": "min_pad"}),
        opt_flags.parse_prefill_opt_flags({"prefill_opt_gdn_state_cond": True}),
        opt_flags.parse_prefill_opt_flags({"prefill_opt_cp_attn_overlap": True}),
        opt_flags.parse_prefill_opt_flags({"prefill_opt_tp_overlap_chunks": 2}),
    ]
    keys = [v.graph_key() for v in variants]
    assert all(k != () for k in keys)
    assert len(set(keys)) == len(variants)

    for bad in [
        {"prefill_opt_shared_expert": "bad"},
        {"prefill_opt_ag_payload": "int8"},
        {"prefill_opt_qsa_kernel": "v3"},
        {"prefill_opt_hc_impl": "triton"},
        {"prefill_opt_chunk_plan": "dp_bad"},
        {"prefill_opt_qsa_gather_pages": -1},
        {"prefill_opt_qsa_gather_pages": True},
        {"prefill_opt_tp_overlap_chunks": 0},
        {"prefill_opt_tp_overlap_chunks": False},
        {"prefill_opt_meta_pack": "maybe"},
    ]:
        with pytest.raises(ValueError):
            opt_flags.parse_prefill_opt_flags(bad)

    src = Path(opt_flags.__file__).read_text(encoding="utf-8")
    assert "os.environ" not in src and "os.getenv" not in src


def test_meta_pack_round_trip_sharded_multi_seq_and_mm() -> None:
    """Verify pack_meta_host + unpack_meta_device matches individual host arrays across ranks."""
    jax, jnp, _ = require_jax(1)
    from jax import lax

    rng = np.random.default_rng(31)
    t_pad, s_max, p_max, cp_sz = 64, 4, 8, 4
    t_loc = t_pad // cp_sz
    lay = prefill_meta_pack.build_meta_layout(t_pad, s_max, p_max)
    arrays = {
        "ids": rng.integers(0, 1000, size=(t_pad,), dtype=np.int32),
        "pos": rng.integers(0, 200, size=(t_pad,), dtype=np.int32),
        "rp_t3": rng.integers(0, 200, size=(t_pad, 3), dtype=np.int32),
        "seq_ids": rng.integers(0, s_max, size=(t_pad,), dtype=np.int32),
        "valid": (rng.random(t_pad) > 0.2),
        "seq_start": (np.arange(t_pad) % 16 == 0),
        "mm_mask": (rng.random(t_pad) > 0.7),
        "pt_arr": rng.integers(-1, 32, size=(s_max, p_max), dtype=np.int32),
        "kv_lens": rng.integers(0, 256, size=(s_max,), dtype=np.int32),
        "ob0_arr": rng.integers(0, 64, size=(3,), dtype=np.int32),
        "c_scal": np.asarray([1, 12, 3], dtype=np.int32),
        "tr_i32": np.asarray(51, dtype=np.int32),
        "slots_arr": np.asarray([1, 2, 3, -1], dtype=np.int32),
        "lt_arr": np.asarray([10, 25, 50, -1], dtype=np.int32),
    }
    packed = jnp.asarray(prefill_meta_pack.pack_meta_host(np, lay, arrays))
    assert tuple(packed.shape) == (lay.total,) and packed.dtype == jnp.int32

    for rk in range(cp_sz):
        mv = prefill_meta_pack.unpack_meta_device(jnp, lax, lay, packed, rank=jnp.int32(rk), t_loc=t_loc)
        lo, hi = rk * t_loc, (rk + 1) * t_loc
        np.testing.assert_array_equal(np.asarray(mv.ids), arrays["ids"][lo:hi])
        np.testing.assert_array_equal(np.asarray(mv.ids_all), arrays["ids"])
        np.testing.assert_array_equal(np.asarray(mv.pos), arrays["pos"][lo:hi])
        np.testing.assert_array_equal(np.asarray(mv.rp_t3), arrays["rp_t3"][lo:hi])
        np.testing.assert_array_equal(np.asarray(mv.seq_ids), arrays["seq_ids"][lo:hi])
        np.testing.assert_array_equal(np.asarray(mv.valid), arrays["valid"][lo:hi])
        np.testing.assert_array_equal(np.asarray(mv.seq_start), arrays["seq_start"][lo:hi])
        np.testing.assert_array_equal(np.asarray(mv.mm_mask), arrays["mm_mask"][lo:hi])
        np.testing.assert_array_equal(np.asarray(mv.pos_all), arrays["pos"])
        np.testing.assert_array_equal(np.asarray(mv.pt_arr), arrays["pt_arr"])
        np.testing.assert_array_equal(np.asarray(mv.kv_lens), arrays["kv_lens"])
        np.testing.assert_array_equal(np.asarray(mv.ob0_arr), arrays["ob0_arr"])
        np.testing.assert_array_equal(np.asarray(mv.c_scal), arrays["c_scal"])
        assert int(mv.tr_i32) == 51
        np.testing.assert_array_equal(np.asarray(mv.slots_arr), arrays["slots_arr"])
        np.testing.assert_array_equal(np.asarray(mv.lt_arr), arrays["lt_arr"])


def test_chunk_planners_fixed_legacy_and_min_pad_properties() -> None:
    """Verify fixed equals legacy for 1..40000 tokens and min_pad improves cost/pad."""
    bucket_sets = [
        (512, 1024, 2048, 4096),
        (512, 1024, 2048, 4096, 8192, 16384),
    ]
    for buckets in bucket_sets:
        for div in (1, 8):
            q_chunk = max(b for b in buckets if b % div == 0)
            for q_len in (1, 511, 512, 513, 1500, 4096, 5000, 12000, 16385, 40000):
                fx = prefill_chunking.plan_chunks_fixed(q_len, buckets, div)
                assert fx[0].lo == 0 and fx[-1].hi == q_len
                assert sum(s.hi - s.lo for s in fx) == q_len
                for a, b in zip(fx, fx[1:]):
                    assert a.hi == b.lo and (a.hi - a.lo) == q_chunk and a.t_pad == q_chunk

                mp_pad = prefill_chunking.plan_chunks_min_pad(q_len, buckets, div, {})
                pad_fx = sum(s.t_pad - (s.hi - s.lo) for s in fx)
                pad_mp = sum(s.t_pad - (s.hi - s.lo) for s in mp_pad)
                assert sum(s.hi - s.lo for s in mp_pad) == q_len
                assert pad_mp <= pad_fx

                # Super-additive monotone cost table vs sub-additive monotone cost table.
                super_cost = {b: float(b) + 1.0 for b in buckets}
                mp_sup = prefill_chunking.plan_chunks_min_pad(q_len, buckets, div, super_cost)
                assert sum(super_cost[s.t_pad] for s in mp_sup) <= sum(super_cost[s.t_pad] for s in fx)

                sub_cost = {b: 100.0 + 0.01 * float(b) for b in buckets}
                mp_sub = prefill_chunking.plan_chunks_min_pad(q_len, buckets, div, sub_cost)
                assert sum(sub_cost[s.t_pad] for s in mp_sub) <= sum(sub_cost[s.t_pad] for s in fx)


def test_zero_recompile_e2e_with_meta_pack_and_min_pad(tmp_path: Path) -> None:
    """Warm buckets with meta_pack=True and chunk_plan=min_pad, verify zero recompile and parity."""
    jax, jnp, devs = require_jax(4)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_s5_e2e"), cfg, seed=37)

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        devs4 = devs[:4]
        dw = qwl.load_qwen38_device_weights(ckpt, cfg, devices=devs4, ple_placement="cpu", verify=False)
        sw = qwl.DeviceLeafSegmentWeights(dw, cfg, projection_merged=True)
        mesh4 = jax.sharding.Mesh(np.asarray(devs4, dtype=object).reshape(4, 1, 1), ("cp", "tp", "ep"))
        store_base = pools_store.Qwen38PoolStore(
            cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=64, page_tokens=16,
            arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax, mesh=mesh4, pool_axis="cp",
        )
        store_opt = pools_store.Qwen38PoolStore(
            cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=64, page_tokens=16,
            arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax, mesh=mesh4, pool_axis="cp",
        )
        spmd_cp = qcfg.parse_spmd_config({"prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [16, 32]}, visible_devices=4)
        pf_base = prefill_spmd.Qwen38SpmdPrefill(cfg, sw, store_base, spmd_cp, devices=devs4, gmm_fn=qck.ep_jax_gmm)
        flags = opt_flags.parse_prefill_opt_flags({"prefill_opt_meta_pack": True, "prefill_opt_chunk_plan": "min_pad", "prefill_opt_gdn_state_cond": True})
        pf_opt = prefill_spmd.Qwen38SpmdPrefill(cfg, sw, store_opt, spmd_cp, devices=devs4, gmm_fn=qck.ep_jax_gmm, opt_flags=flags)

        # Verify default-flag embed key matches legacy key verbatim.
        assert pf_base._get_embed_fn(16)[0] == ("prefill", "embed", 16)
        assert pf_opt._get_embed_fn(16)[0] == ("prefill", "embed", 16) + flags.graph_key()

        pf_base.warmup((16, 32), capture_aux=(False,))
        pf_opt.warmup((16, 32), capture_aux=(False,))
        n_exec = int(pf_opt.stats()["layer_compile"]["unique_executables"])
        assert 0 < n_exec <= 24

        b_cold = qck.q38_batch(tuple(range(1, 13)), tuple(range(12)), (0,), (12,), (0, 12), ((1, 2),), "prefill")
        o_base_cold = np.asarray(pf_base.forward(b_cold, [1], last_only=True))
        o_opt_cold = np.asarray(pf_opt.forward(b_cold, [1], last_only=True))
        np.testing.assert_allclose(o_opt_cold, o_base_cold, atol=1e-5, rtol=1e-5)

        b_cont = qck.q38_batch(tuple(range(20, 27)), tuple(range(12, 19)), (12,), (7,), (0, 7), ((1, 2),), "prefill")
        o_base_cont = np.asarray(pf_base.forward(b_cont, [1], last_only=False))
        o_opt_cont = np.asarray(pf_opt.forward(b_cont, [1], last_only=False))
        np.testing.assert_allclose(o_opt_cont, o_base_cont, atol=1e-5, rtol=1e-5)

        b_multi = qck.q38_batch(tuple((i % 100) + 1 for i in range(44)), tuple(range(44)), (0,), (44,), (0, 44), ((3, 4, 5),), "prefill")
        o_base_multi = np.asarray(pf_base.forward(b_multi, [2], last_only=True))
        o_opt_multi = np.asarray(pf_opt.forward(b_multi, [2], last_only=True))
        np.testing.assert_allclose(o_opt_multi, o_base_multi, atol=1e-5, rtol=1e-5)

        assert int(pf_opt.stats()["layer_compile"]["unique_executables"]) == n_exec


def test_qwen38_prefill_loc_budget() -> None:
    """Assert prefill_spmd.py and qsa_ops.py obey <=999 LOC limit."""
    root = Path(prefill_spmd.__file__).parent
    for name in ("prefill_spmd.py", "qsa_ops.py", "prefill_meta_pack.py", "prefill_chunking.py", "opt_flags.py"):
        assert len((root / name).read_text(encoding="utf-8").splitlines()) <= 999
