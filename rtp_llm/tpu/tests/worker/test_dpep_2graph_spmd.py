# -*- coding: utf-8 -*-
"""8-device CPU-JAX SPMD tests for P(dp, None) 2-Graph Graph 2 + per-rank allow masks."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Any, List

import numpy as np
import pytest

from rtp_llm.tpu.worker.models.glm53.spec_2graph_ops import (
    build_fused_spec_graph2,
    build_sharded_dp_spec_graph2,
)
from rtp_llm.tpu.worker.runtime.on_device_accept import (
    pack_per_rank_allow_mask,
    verify_and_accept_jax,
    verify_and_accept_rank_local_jax,
)
from rtp_llm.tpu.worker.runtime.spec_2graph import TwoGraphSpecCoordinator
from rtp_llm.tpu.worker.runtime.spec_2graph_contracts import (
    BITMASK_ALLOW_ALL,
    Graph2Request,
    MockTwoGraphModel,
    PackedAllowMask,
    SPEC2G_INPUT_DP_PACK_ORDER,
    SPEC2G_INPUT_DP_RANKS,
    SPEC2G_INPUT_DP_SIZE,
    SamplingParams,
    bitmask_word_count,
)


def _make_mesh(dp_size: int) -> Any:
    import jax
    from jax.sharding import Mesh

    devs = jax.devices()
    assert len(devs) >= dp_size, f"expected >= {dp_size} devices, got {len(devs)}"
    return Mesh(np.array(devs[:dp_size], dtype=object), ("dp",))


def _commit_fn(tok: Any, hid: Any, kv: Any, kvl: Any, val: Any) -> Any:
    import jax.numpy as jnp

    upd = kv["buf"].at[jnp.arange(int(tok.shape[0])), kvl].set(tok[:, None].astype(jnp.float32) + hid)
    return {"buf": jnp.where(val[:, None, None], upd, kv["buf"]), "len": jnp.where(val, kv["len"] + 1, kv["len"])}


def _propose_fn(tok: Any, hid: Any, kv: Any, kvl: Any) -> Any:
    import jax.numpy as jnp

    nh = hid + (tok[:, None].astype(jnp.float32) * 0.01 + 0.25)
    return nh, {"buf": kv["buf"].at[jnp.arange(int(tok.shape[0])), kvl].set(nh), "len": kv["len"] + 1}, kvl + 1


def _head_fn(vocab_size: int) -> Any:
    def _head(nh: Any) -> Any:
        import jax.numpy as jnp

        idx = jnp.round(nh[:, 0] * 4.0).astype(jnp.int32) % vocab_size
        return jnp.where(idx < 0, idx + vocab_size, idx)

    return _head


@pytest.mark.parametrize("dp_size,s_loc", [(4, 2), (8, 2)])
def test_per_rank_xgrammar_masks_no_logits_gather_and_single_compile(dp_size: int, s_loc: int) -> None:
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    mesh = _make_mesh(dp_size)
    b, p, k, h, v, max_kv = dp_size * s_loc, 3, 2, 4, 65, 10
    seen_local_rows: List[int] = []

    def _local_accept_spy(lgt: Any, dt: Any, samp_t: Any, mask: Any, rows: Any, cap: Any, key: Any, vocab: int, dp_p: Any) -> Any:
        del rows
        seen_local_rows.append(int(lgt.shape[0]))
        assert int(lgt.shape[0]) == s_loc and int(dt.shape[0]) == s_loc
        acc_t, acc_l, _ = verify_and_accept_rank_local_jax(lgt, dt, dp_p, SamplingParams(*samp_t), mask, cap, key, vocab)
        return acc_t, acc_l

    g2 = build_sharded_dp_spec_graph2(mesh, _local_accept_spy, _commit_fn, _propose_fn, _head_fn(v), dp_size=dp_size, seqs_per_rank=s_loc, propose_steps=k, vocab_size=v, use_ep_mtp=False)
    drafts = np.tile(np.array([10, 11, 12], np.int32), (b, 1))
    hidden = np.arange(b * (p + 1) * h, dtype=np.float32).reshape(b, p + 1, h) * 0.01
    logits = np.full((b, p + 1, v), -10.0, dtype=np.float32)
    for bi in range(b):
        for off in range(p):
            logits[bi, off, drafts[bi, off]] = 8.0
            logits[bi, off, 20 + (bi % 8)] = 5.0
        logits[bi, p, 30 + (bi % 8)] = 8.0

    # Different forbidden tokens & caps per rank (odd ranks unconstrained -1 on mask & cap).
    per_mask = np.full((dp_size, s_loc * (p + 1), bitmask_word_count(v)), BITMASK_ALLOW_ALL, dtype=np.int32)
    per_cap = np.full((dp_size, s_loc), -1, dtype=np.int32)
    for r in range(dp_size):
        if r % 2 == 0:
            forbid_tok = int(drafts[r * s_loc, r % p])
            per_mask[r, r % p, forbid_tok >> 5] &= ~(1 << (forbid_tok & 31))
            per_cap[r, 0], per_cap[r, 1] = r % p, 1

    for step in range(2):
        dkv = {"buf": jnp.zeros((b, max_kv, h), jnp.float32), "len": np.full((b,), step, np.int32)}
        acc_t, acc_l, nxt, out_kv, fmap = g2(hidden, logits, drafts, dkv, np.full((b,), step, np.int32), allow_mask=(per_mask, per_cap))

    sh_a, sh_kw = g2._prep(hidden, logits, drafts, dkv, np.zeros((b,), np.int32), allow_mask=(per_mask, per_cap))
    assert "stablehlo.all_gather" not in g2._jitted.lower(*sh_a, **sh_kw).as_text()
    assert fmap is None and g2.compile_count == 1 and g2.trace_count == 1 and seen_local_rows == [s_loc]
    assert g2.in_specs["logits"] == P("dp", None, None) and g2.out_specs == (P("dp", None), P("dp"), P("dp", None))
    assert tuple(acc_t.sharding.spec)[:1] == ("dp",) and tuple(acc_l.sharding.spec)[:1] == ("dp",) and tuple(nxt.sharding.spec)[:1] == ("dp",)
    assert [tuple(s.data.shape) for s in acc_t.addressable_shards] == [(s_loc, p + 1)] * dp_size
    assert [tuple(s.data.shape) for s in nxt.addressable_shards] == [(s_loc, k)] * dp_size

    acc_np, len_np = np.asarray(acc_t), np.asarray(acc_l)
    for r in range(dp_size):
        s0, s1 = r * s_loc, r * s_loc + 1
        if r % 2 == 0:
            exp_len0 = (r % p) + 1
            assert int(len_np[s0]) == exp_len0 and int(acc_np[s0, exp_len0 - 1]) == 20 + (s0 % 8) and int(len_np[s1]) == 2
        else:
            assert int(len_np[s0]) == p + 1 and int(acc_np[s0, p]) == 30 + (s0 % 8)
            assert int(len_np[s1]) == p + 1 and int(acc_np[s1, p]) == 30 + (s1 % 8)
    assert int(out_kv["len"][0]) == 1 + int(len_np[0]) + k and int(out_kv["len"][1]) == 1 + int(len_np[1]) + k


def test_mixed_accept_len_ep_collective_parity_and_no_deadlock() -> None:
    import jax.numpy as jnp
    from rtp_llm.tpu.worker.runtime import spmd_mesh

    dp_size, s_loc, p, k, h, v, max_kv = 8, 2, 3, 3, 4, 40, 12
    b, mesh = dp_size * s_loc, _make_mesh(dp_size)

    def _ref_accept(lgt: Any, dt: Any, samp_t: Any, mask: Any, rows: Any, cap: Any, key: Any, vocab: int, dp_p: Any) -> Any:
        am = PackedAllowMask(mask, rows, cap, vocab) if mask is not None else None
        return verify_and_accept_jax(lgt, dt, dp_p, SamplingParams(*samp_t), am, key, vocab, spec_cap=cap)[:2]

    drafts = np.tile(np.array([1, 2, 3], np.int32), (b, 1))
    hidden = (np.arange(b * (p + 1) * h, dtype=np.float32).reshape(b, p + 1, h) % 13) * 0.1
    logits = np.full((b, p + 1, v), -10.0, dtype=np.float32)
    target_matches = [2, 0, 3, 1, 2, 0, 1, 3]
    for r, m in enumerate(target_matches):
        for loc in range(s_loc):
            bi = r * s_loc + loc
            for j in range(m):
                logits[bi, j, drafts[bi, j]] = 8.0
            logits[bi, m, 15 + r] = 8.0

    g2_ep = build_sharded_dp_spec_graph2(mesh, verify_and_accept_rank_local_jax, _commit_fn, _propose_fn, _head_fn(v), dp_size=dp_size, seqs_per_rank=s_loc, propose_steps=k, vocab_size=v, ep_axis="dp", use_ep_mtp=True)
    g2_ref = build_fused_spec_graph2(_ref_accept, _commit_fn, _propose_fn, _head_fn(v), propose_steps=k)
    dkv_init = {"buf": np.full((b, max_kv, h), -1.0, np.float32), "len": np.ones((b,), np.int32)}
    sh_args, sh_kw = g2_ep._prep(hidden, logits, drafts, dkv_init, np.ones((b,), np.int32), prev_toks=np.arange(b, dtype=np.int32))
    hlo_txt = g2_ep._jitted.lower(*sh_args, **sh_kw).as_text()
    assert "stablehlo.all_gather" in hlo_txt and "stablehlo.reduce_scatter" in hlo_txt

    for _ in range(2):
        ep_t, ep_l, ep_n, ep_kv, _ = g2_ep(hidden, logits, drafts, dkv_init, np.ones((b,), np.int32), prev_toks=np.arange(b, dtype=np.int32))
    ref_t, ref_l, ref_n, ref_kv, _ = g2_ref(hidden, logits, drafts, dkv_init, np.ones((b,), np.int32), prev_toks=np.arange(b, dtype=np.int32))
    assert g2_ep.compile_count == 1 and np.asarray(ep_l).tolist() == [target_matches[r] + 1 for r in range(dp_size) for _ in range(s_loc)]
    np.testing.assert_array_equal(np.asarray(ep_t), np.asarray(ref_t))
    np.testing.assert_array_equal(np.asarray(ep_l), np.asarray(ref_l))
    np.testing.assert_array_equal(np.asarray(ep_n), np.asarray(ref_n))
    np.testing.assert_allclose(np.asarray(ep_kv["buf"]), np.asarray(ref_kv["buf"]), atol=1e-6)

    def _ep_prop(tok: Any, hid: Any, kv: Any, kvl: Any, *, ep_axis: Any = None) -> Any:
        def _loc_moe(h_all: Any, w_all: Any, id_all: Any, r_id: Any) -> Any:
            return jnp.where((id_all == r_id)[:, None], h_all * w_all[:, None] + 0.5, jnp.float32(0.0))

        w, ids = jnp.ones((int(hid.shape[0]),), jnp.float32), (tok % dp_size).astype(jnp.int32)
        nh = spmd_mesh.ep_moe_allgather_psum_scatter(hid, w, ids, _loc_moe, ep_axis) if ep_axis else (hid + 0.5)
        return nh, {"buf": kv["buf"].at[jnp.arange(int(tok.shape[0])), kvl].set(nh), "len": kv["len"] + 1}, kvl + 1

    g2_moe = build_sharded_dp_spec_graph2(mesh, verify_and_accept_rank_local_jax, _commit_fn, _ep_prop, _head_fn(v), dp_size=dp_size, seqs_per_rank=s_loc, propose_steps=k, vocab_size=v, ep_axis="dp", use_ep_mtp=True)
    g2_moe_ref = build_fused_spec_graph2(_ref_accept, _commit_fn, lambda t, hd, kv_, kl_: _ep_prop(t, hd, kv_, kl_, ep_axis=None), _head_fn(v), propose_steps=k)
    m_t, m_l, m_n, _, _ = g2_moe(hidden, logits, drafts, dkv_init, np.ones((b,), np.int32))
    mr_t, mr_l, mr_n, _, _ = g2_moe_ref(hidden, logits, drafts, dkv_init, np.ones((b,), np.int32))
    assert g2_moe.compile_count == 1
    np.testing.assert_array_equal(np.asarray(m_t), np.asarray(mr_t))
    np.testing.assert_array_equal(np.asarray(m_l), np.asarray(mr_l))
    np.testing.assert_array_equal(np.asarray(m_n), np.asarray(mr_n))


def test_pack_per_rank_allow_mask_roundtrip_and_coordinator_dp_ranks_passthrough() -> None:
    gho_root = str(Path(__file__).resolve().parents[4])
    code = (
        "import sys\n"
        "from rtp_llm.tpu.worker.runtime import on_device_accept as m\n"
        "assert 'jax' not in sys.modules and '__call__' in dir(m.pack_per_rank_allow_mask)\n"
    )
    subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": gho_root}, check=True)

    b, p, v, dp_size, s_loc = 5, 2, 65, 4, 2
    words = bitmask_word_count(v)
    dp_ranks = (2, 0, 3, 1, 0)  # stream 0->(2,0), 1->(0,0), 2->(3,0), 3->(1,0), 4->(0,1)
    # Row 0 (stream 0, off 0): sign bit 31 only + intersect twice; Row 1 (stream 4, off 1): forbid tok 64
    raw_mask = np.array([
        [0, np.int32(-2147483648), 1],          # allow tok 63 & 64
        [0, np.int32(-2147483648), 0],          # intersect -> allow ONLY tok 63
        [BITMASK_ALLOW_ALL, BITMASK_ALLOW_ALL, 0],
    ], dtype=np.int32)
    row_idx = np.array([0 * (p + 1) + 0, 0 * (p + 1) + 0, 4 * (p + 1) + 1], dtype=np.int32)
    per_mask, per_cap = pack_per_rank_allow_mask(raw_mask, row_idx, b, p, v, dp_ranks, dp_size, s_loc, spec_cap=np.array([1, -1, 0, 2, 1], np.int32))
    assert per_mask.shape == (dp_size, s_loc * (p + 1), words) and per_mask.dtype == np.int32
    assert per_cap.tolist() == [[2, 1], [2, 2], [1, 2], [0, 2]]  # pad slots default to p=2, -1 -> p=2
    assert per_mask[2, 0].tolist() == [0, np.int32(-2147483648), 0]
    assert per_mask[0, 1 * (p + 1) + 1].tolist() == [BITMASK_ALLOW_ALL, BITMASK_ALLOW_ALL, 0]
    assert np.all(per_mask[1] == BITMASK_ALLOW_ALL) and np.all(per_mask[2, (p + 1):] == BITMASK_ALLOW_ALL)

    with pytest.raises(ValueError):
        pack_per_rank_allow_mask(raw_mask, row_idx, b, p, v, (0, 0, 0, 1, 2), dp_size, s_loc)  # rank 0 overflow > 2
    with pytest.raises(ValueError):
        pack_per_rank_allow_mask(raw_mask, np.array([0, 0, b * (p + 1)], np.int32), b, p, v, dp_ranks, dp_size, s_loc)

    # Round-trip shard_map verification using packed per_mask & per_cap vs global expectations.
    mesh = _make_mesh(dp_size)
    b_pad = dp_size * s_loc
    packed_order = [1, 4, 3, -1, 0, -1, 2, -1]
    g_lgt = np.full((b, p + 1, v), -10.0, np.float32)
    g_lgt[0, 0, 64] = 9.0
    g_lgt[0, 0, 63] = 5.0
    g_lgt[4, 1, 64] = 9.0
    g_lgt[4, 1, 12] = 5.0
    g_lgt[4, 0, 9] = 9.0
    g_dft = np.full((b, p), 64, np.int32)
    g_dft[4, 0] = 9
    p_lgt = np.stack([g_lgt[s] if s >= 0 else np.zeros((p + 1, v), np.float32) for s in packed_order])
    p_dft = np.stack([g_dft[s] if s >= 0 else np.zeros((p,), np.int32) for s in packed_order])
    g2_rt = build_sharded_dp_spec_graph2(
        mesh, verify_and_accept_rank_local_jax, _commit_fn, _propose_fn, _head_fn(v),
        dp_size=dp_size, seqs_per_rank=s_loc, propose_steps=p, vocab_size=v,
    )
    dkv_rt = {"buf": np.zeros((b_pad, 8, 4), np.float32), "len": np.zeros((b_pad,), np.int32)}
    rt_t, rt_l, _, _, _ = g2_rt(np.zeros((b_pad, p + 1, 4), np.float32), p_lgt, p_dft, dkv_rt, np.zeros((b_pad,), np.int32), allow_mask=(per_mask, per_cap))
    assert int(rt_t[4, 0]) == 63 and int(rt_l[4]) == 1
    assert int(rt_t[1, 0]) == 9 and int(rt_t[1, 1]) == 12 and int(rt_l[1]) == 2

    # Coordinator pass-through: single-host keeps None/1; DP>1 forwards dp_ranks & dp_size onto Graph2Request.
    seen_reqs: List[Graph2Request] = []
    coord = TwoGraphSpecCoordinator(MockTwoGraphModel(vocab_size=v, propose_step=p, on_g2=seen_reqs.append), max_in_flight=2)
    a0 = coord.submit_graph1({"num_seqs": 2, "propose_step": p, "request_slots": [0, 1]})
    coord.submit_graph2({"device_hidden_handle": a0["device_hidden_handle"], "device_logits_handle": a0["device_logits_handle"], "draft_tokens": [[1, 2], [3, 4]], "request_slots": [0, 1], "propose_steps": p})
    assert coord.fetch_graph2(a0["handle"])["ready"] is True
    assert seen_reqs[-1].dp_ranks is None and seen_reqs[-1].dp_size == 1

    a1 = coord.submit_graph1({"num_seqs": 4, "propose_step": p, "request_slots": [0, 1, 2, 3]})
    coord.submit_graph2({
        "device_hidden_handle": a1["device_hidden_handle"], "device_logits_handle": a1["device_logits_handle"],
        "draft_tokens": [[1, 2]] * 4, "request_slots": [0, 1, 2, 3], "propose_steps": p,
        SPEC2G_INPUT_DP_RANKS: [3, 1, 2, 0], SPEC2G_INPUT_DP_SIZE: 4, SPEC2G_INPUT_DP_PACK_ORDER: [3, 1, 2, 0],
    })
    assert coord.fetch_graph2(a1["handle"])["ready"] is True
    assert seen_reqs[-1].dp_ranks == (3, 1, 2, 0) and seen_reqs[-1].dp_size == 4
