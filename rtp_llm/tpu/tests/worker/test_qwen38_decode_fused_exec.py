# -*- coding: utf-8 -*-
"""CPU-JAX unit tests for Qwen3.8 decode launch fusion, local donating AOT, and fast host staging."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, List, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import pytest

import _qwen_test_ckpt as qck
from _test_helpers import require_jax
from rtp_llm.tpu.worker.kernels import gmm as k_gmm
from rtp_llm.tpu.worker.models.qwen38 import decode_exec, decode_host_stage, decode_opts, decode_rs, pools_store, weights_pools as qwl


def _make_rs(tmp_path: Path, name: str, opt_dict: dict[str, Any], *, buckets: Tuple[int, ...] = (4,), seed: int = 53) -> Tuple[Any, Any, Any, Any]:
    jax, jnp, devs = require_jax(4)
    devs4 = devs[:4]
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / name), cfg, seed=seed)
    dw = qwl.load_qwen38_device_weights(ckpt, cfg, devices=devs4, ple_placement="cpu", verify=False)
    sw = qwl.DeviceLeafSegmentWeights(dw, cfg, projection_merged=True)
    store = pools_store.Qwen38PoolStore(
        cfg, jnp, state_slots=16, ple_slots=16, kv_num_blocks=32, page_tokens=16,
        arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax,
    )
    rs = decode_rs.Qwen38RegimeSDecode(
        cfg, store, sw, n=4, kv_num_blocks=32, page_tokens=16, state_slots=16, ple_slots=16,
        gmm_fn=qck.ep_jax_gmm, ep=True, buckets=buckets, devices=devs4, p_max=4,
        opts=decode_opts.parse_decode_opts(opt_dict),
    )
    return jax, jnp, store, rs


@pytest.mark.parametrize("launch_fusion", [1, 3, -1])
def test_launch_fusion_parity_and_launch_reduction(tmp_path: Path, launch_fusion: int) -> None:
    """Verify FusedDecodeExecutor (K=1,3,-1) matches legacy grouped output and reduces launches."""
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        _, _, _, rs_ref = _make_rs(tmp_path, "ref", {"decode_launch_fusion": 0})
        _, _, _, rs_opt = _make_rs(tmp_path, f"lf_{launch_fusion}", {"decode_launch_fusion": launch_fusion})

        slots = [1, 2, 3, 4]
        bts = ((0, 1), (2, 3), (4, 5), (6, 7))
        b0 = qck.q38_batch((11, 22, 33, 44), (0, 0, 0, 0), (0, 0, 0, 0), (1, 1, 1, 1), (0, 1, 2, 3, 4), bts, "decode")
        b1 = qck.q38_batch((55, 66, 77, 88), (1, 1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1), (0, 1, 2, 3, 4), bts, "decode")
        b2 = qck.q38_batch((91, 92, 93, 94), (2, 2, 2, 2), (2, 2, 2, 2), (1, 1, 1, 1), (0, 1, 2, 3, 4), bts, "decode")

        for batch in (b0, b1, b2):
            y_ref = np.asarray(rs_ref.try_forward(batch, [1, 1, 1, 1], slots), dtype=np.float32)
            y_opt = np.asarray(rs_opt.try_forward(batch, [1, 1, 1, 1], slots), dtype=np.float32)
            np.testing.assert_allclose(y_opt, y_ref, atol=2e-4, rtol=2e-4)

        st_ref = rs_ref._exec.stats()
        st_opt = rs_opt._exec.stats()
        assert st_ref["mode"] == "grouped"
        assert st_opt["steps"] == 3
        if launch_fusion == -1:
            assert st_opt["mode"] == "whole_step"
            assert st_opt["last_launches"] == 1
        elif launch_fusion == 3:
            assert st_opt["last_launches"] <= st_ref["last_launches"]
        assert st_opt["last_launches"] <= st_ref["last_launches"]
        assert st_opt["aot"]["aot_hits"] >= 1


def test_local_donating_aot_registry_donation_and_shape_miss() -> None:
    """Verify LocalDonatingAotRegistry caches, hits AOT, donates argnums, and falls back on shape miss."""
    jax, jnp, devs = require_jax(1)
    d0 = devs[0]
    reg = decode_exec.LocalDonatingAotRegistry(jax)

    def _add_scaled(x: Any, st: Any) -> Tuple[Any, Any]:
        return st + x, st * np.float32(2.0)

    x1 = jax.device_put(jnp.ones((4,), dtype=jnp.float32), d0)
    s1 = jax.device_put(jnp.arange(4, dtype=jnp.float32), d0)
    out1, hit1 = reg.call("k", _add_scaled, (x1, s1), donate_argnums=(1,))
    assert hit1 is False
    np.testing.assert_allclose(np.asarray(out1[0]), np.array([1.0, 2.0, 3.0, 4.0], np.float32))
    # Subsequent call with donated state hits AOT directly.
    out2, hit2 = reg.call("k", _add_scaled, (x1, out1[1]), donate_argnums=(1,))
    assert hit2 is True
    assert bool(out1[1].is_deleted())
    np.testing.assert_allclose(np.asarray(out2[0]), np.array([1.0, 3.0, 5.0, 7.0], np.float32))

    # Mismatched shape triggers shape_misses fallback and still returns exact result.
    x_alt = jax.device_put(jnp.ones((6,), dtype=jnp.float32), d0)
    s_alt = jax.device_put(jnp.arange(6, dtype=jnp.float32), d0)
    out3, hit3 = reg.call("k", _add_scaled, (x_alt, s_alt), donate_argnums=(1,))
    assert hit3 is False
    np.testing.assert_allclose(np.asarray(out3[0]), np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], np.float32))
    st = reg.stats()
    assert st["aot_hits"] == 1
    assert st["shape_misses"] == 1
    assert st["plans"]["k"]["donated_argnums"] == [1]


def test_fast_host_stage_bit_parity_and_throughput(tmp_path: Path) -> None:
    """Verify FastHostStager matches LegacyHostStager bit-for-bit across 50 varied batches."""
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        _, _, st_leg, rs_leg = _make_rs(tmp_path, "hs_leg", {"decode_host_stage_fast": False}, buckets=(4, 8))
        _, _, st_fst, rs_fst = _make_rs(tmp_path, "hs_fst", {"decode_host_stage_fast": True}, buckets=(4, 8))

        assert type(rs_leg._stage) is decode_host_stage.LegacyHostStager
        assert type(rs_fst._stage) is decode_host_stage.FastHostStager

        rng = np.random.default_rng(123)
        slots_pool = list(range(1, 16))
        batches: List[Tuple[Any, List[int], int, int]] = []
        for step in range(50):
            n_s = int((1, 2, 3, 4, 6, 8)[step % 6])
            q_s = 1 if (step % 4) else 2
            bucket = next(b for b in (4, 8) if b >= n_s)
            slots = slots_pool[:n_s]
            slens = tuple(0 if step < 3 else int(rng.integers(1, 18)) for _ in range(n_s))
            toks = tuple(int(v) for v in rng.integers(1, 90, size=(n_s * q_s,)))
            pos = tuple(kvl + off for kvl in slens for off in range(q_s))
            cu = tuple(i * q_s for i in range(n_s + 1))
            bts = tuple(tuple(int((s_i * 2 + blk) % 30) for blk in range(2)) for s_i in range(n_s))
            batches.append((qck.q38_batch(toks, pos, slens, (q_s,) * n_s, cu, bts, "decode"), slots, bucket, q_s))

        t0 = time.perf_counter()
        leg_out = []
        for batch, slots, bucket, q_s in batches:
            s_out = rs_leg._stage.stage_inputs(rs_leg, batch, slots, bucket, q_s)
            f_out = rs_leg._stage.advance_host_state(rs_leg, batch, slots)
            leg_out.append((
                np.array(s_out.rope_cols, copy=True),
                np.array(s_out.open_cols, copy=True),
                np.array(s_out.ple_np, copy=True),
                np.array(s_out.view.seq_lens_d, copy=True),
                np.array(s_out.view.linear_slots_d, copy=True),
                np.array(s_out.view.fresh_mask_d, copy=True),
                f_out,
            ))
        dt_leg = time.perf_counter() - t0

        t1 = time.perf_counter()
        fst_out = []
        for batch, slots, bucket, q_s in batches:
            s_out = rs_fst._stage.stage_inputs(rs_fst, batch, slots, bucket, q_s)
            f_out = rs_fst._stage.advance_host_state(rs_fst, batch, slots)
            fst_out.append((
                np.array(s_out.rope_cols, copy=True),
                np.array(s_out.open_cols, copy=True),
                np.array(s_out.ple_np, copy=True),
                np.array(s_out.view.seq_lens_d, copy=True),
                np.array(s_out.view.linear_slots_d, copy=True),
                np.array(s_out.view.fresh_mask_d, copy=True),
                f_out,
            ))
        dt_fst = time.perf_counter() - t1

        for (rl, ol, pl, sl_d, ll_d, fl_d, fl), (rf, of, pf, sf_d, lf_d, ff_d, ff) in zip(leg_out, fst_out):
            assert fl == ff
            np.testing.assert_array_equal(rf, rl)
            np.testing.assert_array_equal(of, ol)
            np.testing.assert_array_equal(pf, pl)
            np.testing.assert_array_equal(sf_d, sl_d)
            np.testing.assert_array_equal(lf_d, ll_d)
            np.testing.assert_array_equal(ff_d, fl_d)

        np.testing.assert_array_equal(st_fst.open_blk_pos0, st_leg.open_blk_pos0)
        np.testing.assert_array_equal(st_fst.mrope_delta, st_leg.mrope_delta)
        np.testing.assert_array_equal(st_fst.has_mrope_delta, st_leg.has_mrope_delta)
        np.testing.assert_array_equal(st_fst.ple_ngram_ctx, st_leg.ple_ngram_ctx)
        np.testing.assert_array_equal(st_fst.ple_ngram_len, st_leg.ple_ngram_len)
        assert dt_fst >= 0.0 and dt_leg >= 0.0
