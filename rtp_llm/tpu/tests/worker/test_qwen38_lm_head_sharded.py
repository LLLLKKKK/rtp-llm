# -*- coding: utf-8 -*-
"""CPU-JAX unit tests for Shard D: vocab-sharded lm_head argmax, MTP HBM saving, row_valid & default invariance."""
from __future__ import annotations

from pathlib import Path
import types
from unittest.mock import patch

import numpy as np
import pytest

import _qwen_test_ckpt as qck
from _test_helpers import require_jax
from rtp_llm.tpu.protocol import INPUT_COMPUTE_LM_HEAD, INPUT_RETURN_SAMPLED_TOKENS, MODE_DECODE
from rtp_llm.tpu.worker.kernels import gmm as k_gmm
from rtp_llm.tpu.worker.models.qwen38 import batch_types as qbt, decode_opts, decode_rs, mtp_bridge, mtp_exec, pools_store, weights_pools as qwl
from rtp_llm.tpu.worker.modules.base import sharded_head


@pytest.mark.parametrize("n_devs,vocab_size", [(1, 248320), (4, 248320), (8, 248320), (4, 131), (8, 259)])
def test_sharded_greedy_argmax_exact_and_lowest_tie_break(n_devs: int, vocab_size: int) -> None:
    """Verify sharded_greedy_argmax_core matches exact jnp.argmax across large/unpadded V and exact cross-shard ties."""
    jax, jnp, devs = require_jax(n_devs)
    from jax.sharding import NamedSharding, PartitionSpec as P

    sub_devs = devs[:n_devs]
    mesh = jax.sharding.Mesh(np.asarray(sub_devs, dtype=object), ("b",))
    repl = NamedSharding(mesh, P())
    hidden = 16
    rng = np.random.default_rng(101 + n_devs + vocab_size)
    # Build integer weights so cross-shard exact ties happen deterministically at known rows.
    lm_np = rng.integers(-4, 5, size=(vocab_size, hidden)).astype(np.float32) * 0.25
    h_np = rng.integers(-3, 4, size=(4, hidden)).astype(np.float32) * 0.5
    # Force an exact tie across shard boundaries on row 0 by duplicating row 5 onto last active shard index.
    tie_hi = min(vocab_size - 1, (vocab_size // max(1, n_devs)) * max(1, n_devs - 1) + 3)
    lm_np[tie_hi] = lm_np[5]

    sampler = sharded_head.make_head_sampler(
        "vocab_sharded" if n_devs > 1 else "replicated",
        jax, lm_np, mesh=mesh, repl_sharding=repl, axis="b", dtype=jnp.float32,
    )
    h_dev = jax.device_put(h_np, repl)
    got = np.asarray(sampler.sample_greedy(h_dev), dtype=np.int32)
    ref_logits = h_np @ lm_np.T
    # Force pad region to verify mask: Sampler must never emit >= vocab_size.
    ref_toks = np.argmax(ref_logits, axis=-1).astype(np.int32)
    np.testing.assert_array_equal(got, ref_toks)
    assert np.all((got >= 0) & (got < vocab_size))

    # Also test tie breaking explicitly when every element in padded chunk equals max.
    pad_len, shard_w = sharded_head.vocab_pad_len(vocab_size, max(1, n_devs))
    assert pad_len >= vocab_size
    assert pad_len == shard_w * max(1, n_devs)
    tie_lm = np.ones((vocab_size, hidden), dtype=np.float32)
    tie_h = np.ones((2, hidden), dtype=np.float32)
    tie_sampler = sharded_head.make_head_sampler(
        "vocab_sharded" if n_devs > 1 else "replicated",
        jax, tie_lm, mesh=mesh, repl_sharding=repl, axis="b", dtype=jnp.float32,
    )
    np.testing.assert_array_equal(np.asarray(tie_sampler.sample_greedy(jax.device_put(tie_h, repl)), dtype=np.int32), np.array([0, 0], dtype=np.int32))


def test_mtp_and_decode_vocab_sharded_hbm_savings_and_parity(tmp_path: Path) -> None:
    """Verify vocab_sharded drops replicated _lm_head_nk/_lm_head_t and preserves exact propose & step greedy tokens."""
    jax, jnp, devs = require_jax(4)
    devs4 = devs[:4]
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "ckpt_vsh"), cfg, seed=77)
    jw_raw, lm_head = mtp_exec._load_mtp_weights(cfg, ckpt, fp8_weights=False, trunk_embed=None)

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        face_rep = mtp_exec.Qwen38MtpFace(
            cfg, jw_raw, lm_head, num_pages=24, page_tokens=16, n=4, ep=True, gmm_fn=qck.ep_jax_gmm,
            buckets=(4,), q_buckets=(1, 4), propose_steps=(1, 2), devices=devs4,
            opts=decode_opts.parse_decode_opts({"decode_lm_head": "replicated"}),
        )
        face_vsh = mtp_exec.Qwen38MtpFace(
            cfg, jw_raw, lm_head, num_pages=24, page_tokens=16, n=4, ep=True, gmm_fn=qck.ep_jax_gmm,
            buckets=(4,), q_buckets=(1, 4), propose_steps=(1, 2), devices=devs4,
            opts=decode_opts.parse_decode_opts({"decode_lm_head": "vocab_sharded"}),
        )

        # HBM savings verification: no replicated full-V copies kept on device.
        assert face_vsh._lm_head_nk is None
        assert face_vsh._lm_head_t is None
        assert face_rep._lm_head_t is None
        assert face_vsh._head_sampler.mode == "vocab_sharded"
        v_full = int(lm_head.shape[0])
        local_shard_v = int(face_vsh._head_sampler.weight.addressable_shards[0].data.shape[0])
        assert local_shard_v == -(-v_full // 4)
        assert local_shard_v < v_full

        rng = np.random.default_rng(19)
        h_in = rng.standard_normal((4, int(cfg.hidden_size))).astype(np.float32)
        np.testing.assert_array_equal(face_vsh.sample_tokens(h_in), face_rep.sample_tokens(h_in))

        seed_h = rng.standard_normal((4, int(cfg.hc_dim))).astype(np.float32)
        bt = [[0, 1], [2, 3], [4, 5], [6, 7]]
        p_rep = face_rep.propose([11, 22, 33, 44], seed_hiddens=seed_h, block_tables=bt, draft_kv_lens=[0, 0, 0, 0], num_tokens=3)
        p_vsh = face_vsh.propose([11, 22, 33, 44], seed_hiddens=seed_h, block_tables=bt, draft_kv_lens=[0, 0, 0, 0], num_tokens=3)
        np.testing.assert_array_equal(p_vsh.draft_tokens, p_rep.draft_tokens)

        paired = rng.standard_normal((12, int(cfg.hc_dim))).astype(np.float32)
        r_rep = face_rep.commit_and_propose_device([[10, 11, 12], [20, 21, 22], [30, 31, 32], [40, 41, 42]], paired, bt, [2, 2, 2, 2], 3)
        r_vsh = face_vsh.commit_and_propose_device([[10, 11, 12], [20, 21, 22], [30, 31, 32], [40, 41, 42]], paired, bt, [2, 2, 2, 2], 3)
        np.testing.assert_array_equal(np.asarray(r_vsh[0].draft_ids_device), np.asarray(r_rep[0].draft_ids_device))

        # Check decode_rs resolve_head_sampler & mtp_bridge.build_qwen38_step_output want_sampled path.
        dw = qwl.load_qwen38_device_weights(ckpt, cfg, devices=devs4, ple_placement="cpu", verify=False)
        sw = qwl.DeviceLeafSegmentWeights(dw, cfg, projection_merged=True)
        store = pools_store.Qwen38PoolStore(cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=32, page_tokens=16, arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax)
        rs_vsh = decode_rs.Qwen38RegimeSDecode(
            cfg, store, sw, n=4, kv_num_blocks=32, page_tokens=16, state_slots=8, ple_slots=8,
            gmm_fn=qck.ep_jax_gmm, ep=True, buckets=(4,), devices=devs4, p_max=4,
            opts=decode_opts.parse_decode_opts({"decode_lm_head": "vocab_sharded"}),
        )
        fake_runner = types.SimpleNamespace(
            _mtp_device_obj=face_vsh, _decode_rs=rs_vsh, _prefill_spmd=None,
            _seg_weights=sw, qwen38_config=cfg, token_substitutor=None, _lm_head_repl={},
        )
        assert mtp_bridge.resolve_qwen38_lm_head(fake_runner)[0] is not None
        batch = qck.q38_batch((5, 6, 7, 8), (0, 0, 0, 0), (0, 0, 0, 0), (1, 1, 1, 1), (0, 1, 2, 3, 4), bt, "decode")
        h_dev = rs_vsh._put(h_in, rs_vsh._repl)
        fut, _, _ = mtp_bridge.build_qwen38_step_output(
            fake_runner, h_dev, {INPUT_COMPUTE_LM_HEAD: True, INPUT_RETURN_SAMPLED_TOKENS: True},
            batch, types.SimpleNamespace(), capture=False, mode=MODE_DECODE,
        )
        np.testing.assert_array_equal(np.asarray(fut._sampled_tokens_fut.array, dtype=np.int32), face_rep.sample_tokens(h_in))


def test_moe_row_valid_and_decode_opts_default_invariance(tmp_path: Path) -> None:
    """Verify row_valid excludes padded rows in MoE and default decode opts preserve baseline keys/values."""
    jax, jnp, devs = require_jax(1)
    d0 = devs[0]
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "ckpt_rv"), cfg, seed=88)
    dw = qwl.load_qwen38_device_weights(ckpt, cfg, devices=[d0], ple_placement="cpu", verify=False)
    sw = qwl.DeviceLeafSegmentWeights(dw, cfg, projection_merged=True)
    l0 = jax.tree_util.tree_map(lambda x: jax.device_put(np.asarray(x, np.float32), d0) if "shape" in dir(x) else x, sw.layer(0))

    rng = np.random.default_rng(17)
    x_valid = jax.device_put(rng.standard_normal((2, int(cfg.hidden_size))).astype(np.float32), d0)
    x_pad = jax.device_put(np.concatenate([np.asarray(x_valid), np.full((2, int(cfg.hidden_size)), 100.0, np.float32)], axis=0), d0)
    rv_all = jax.device_put(np.array([True, True], dtype=bool), d0)
    rv_mask = jax.device_put(np.array([True, True, False, False], dtype=bool), d0)

    out_ref = np.asarray(
        qbt.moe_forward_qwen38(
            jax, jnp, jax.lax, cfg, l0.moe_w.gate, l0.moe_w.shared, l0.moe_w.shared_gate,
            l0.bound.w13_q, l0.bound.w2_q, l0.bound.w13_scale, l0.bound.w2_scale, x_valid,
            gmm_fn=qck.ep_jax_gmm, phase="decode", row_valid=rv_all, lowtok_max_tokens=24,
        ),
        dtype=np.float32,
    )
    out_pad = np.asarray(
        qbt.moe_forward_qwen38(
            jax, jnp, jax.lax, cfg, l0.moe_w.gate, l0.moe_w.shared, l0.moe_w.shared_gate,
            l0.bound.w13_q, l0.bound.w2_q, l0.bound.w13_scale, l0.bound.w2_scale, x_pad,
            gmm_fn=qck.ep_jax_gmm, phase="decode", row_valid=rv_mask, lowtok_max_tokens=24,
        ),
        dtype=np.float32,
    )
    np.testing.assert_allclose(out_pad[:2], out_ref, atol=1e-5, rtol=1e-5)

    # Default decode opts invariance checks.
    def_opts = decode_opts.parse_decode_opts(None)
    assert def_opts.is_default() is True
    assert def_opts.compile_key_suffix() == ()
    assert def_opts.pool_merge == "legacy"
    assert def_opts.verify_rollback == "legacy"
    assert def_opts.lm_head_mode == "replicated"
    assert def_opts.spec_round == "legacy"
    assert def_opts.launch_fusion == 0
    assert def_opts.mask_pad_rows is False
    assert def_opts.lowtok_max_tokens == 24
    assert def_opts.kv_len_buckets == ()
    assert def_opts.pin_pools_on_decode_mesh is False
    assert def_opts.host_stage_fast is False
