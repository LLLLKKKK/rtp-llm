# -*- coding: utf-8 -*-
"""Qwen3.5 SSOT offload/restore, seq_len==0 GDN reset, async+MTP, fixed-step parity, B11 & numerical invariants."""

from __future__ import annotations

import inspect
from multiprocessing import shared_memory
import os
from types import SimpleNamespace

import numpy as np
import pytest

import _qwen_test_ckpt as qck
from _test_helpers import cos_sim, decode_bf16_wire, encode_bf16_wire, mtp_propose_req, require_jax
from rtp_llm.tpu.protocol import (
    DEVICE_HIDDEN_HANDLE_KEY,
    INPUT_CACHE_BLOCK_TABLES,
    INPUT_CACHE_DEVICE_HIDDEN,
    INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_CU_SEQLENS,
    INPUT_FIXED_STEP_ARGS,
    INPUT_FIXED_STEP_HEADER,
    INPUT_IS_TARGET_VERIFY,
    INPUT_LAST_TOKEN_ONLY,
    INPUT_MODE,
    INPUT_Q_LENS,
    INPUT_SEQ_LENS,
    INPUT_SKIP_WIRE_HIDDEN,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    MODE_MIXED,
    MODE_PREFILL,
    MTP_INPUT_ACCEPTED_TOKENS,
    MTP_INPUT_DRAFT_BLOCK_TABLES,
    MTP_INPUT_DRAFT_KV_LENS,
    MTP_INPUT_NUM_TOKENS,
    MTP_INPUT_PAIRED_HIDDENS,
    MTP_INPUT_PAIRED_HIDDEN_ROWS,
    MTP_INPUT_PAIRED_HIDDENS_HANDLE,
    MTP_INPUT_REQUEST_SLOTS,
    MTP_INPUT_SKIP_WIRE_HIDDENS,
    WIRE_HIDDEN_SKIPPED_KEY,
)
from rtp_llm.tpu.protocol_fixed import (
    FixedStepHeader,
    FixedStepWireParams,
    compute_fixed_step_buffer_spec,
    pack_tcp_step_frame,
)
from rtp_llm.tpu.worker.core.prefill_contract import ZeroRecompileGuard
from rtp_llm.tpu.worker.models import qwen35 as q35
from rtp_llm.tpu.worker.modules.base import norms as mod_norms, rope as mod_rope
from rtp_llm.tpu.worker.runtime import batch_meta as bm
from rtp_llm.tpu.worker.server import RunnerBase


def _rcfg(ckpt: str, **kw):
    return {
        "model_path": ckpt,
        "pools": qck.q35_pools(num_blocks=32),
        "decode_buckets": [1, 2, 4],
        "prefill_token_buckets": [8, 16],
        **kw,
    }


def test_qwen35_numerical_invariants_pmax_and_mixed_plan() -> None:
    """Verify lax.rsqrt, exact positions / timescale RoPE, unclipped p_max (>256), and mixed-batch plan."""
    _, jnp, _ = require_jax(1)
    for fn in (mod_norms.rms_norm, mod_norms.zero_centered_rms_norm, mod_norms.gated_rms_norm, q35._gdn_multi_seq_recurrence):
        src = inspect.getsource(fn)
        assert "lax.rsqrt" in src and "/ jnp.sqrt" not in src
    for fn in (mod_rope.rope_cos_sin, mod_rope.mrope_cos_sin_jax):
        src = inspect.getsource(fn)
        assert "/ timescale" in src and "1.0 / timescale" not in src

    big_pos, rot, theta = np.array([0, 100003, 262141], dtype=np.int32), 16, 10000000.0
    ts_j = jnp.float32(theta) ** (2.0 * jnp.arange(rot // 2, dtype=jnp.float32) / float(rot))
    exact_freqs = jnp.asarray(big_pos, jnp.float32)[:, None] / ts_j[None, :]
    c_got, s_got = mod_rope.rope_cos_sin_device(jnp.asarray(big_pos), 64, 0.25, theta, jnp)
    np.testing.assert_array_equal(np.asarray(c_got)[:, : rot // 2], np.asarray(jnp.cos(exact_freqs)))
    np.testing.assert_array_equal(np.asarray(s_got)[:, : rot // 2], np.asarray(jnp.sin(exact_freqs)))

    assert q35.Qwen35Runner.supports_mixed_pd_step is True and q35.Qwen35Runner.supports_fixed_step is True
    assert q35.compute_p_max(qck.q35_config(max_position_embeddings=32768), 4096, 16) == 2048
    assert q35.resolve_fixed_pages_per_seq(qck.q35_config(max_position_embeddings=32768), 4096, 16) == 2048
    assert q35.fresh_request_rows(qck.q35_req([11, 22, 33], [0], [0, 3], [[1]], MODE_PREFILL)) == [0]
    assert q35.fresh_request_rows(qck.q35_req([44], [3], [0, 1], [[1]], MODE_DECODE)) == []
    assert bm.fresh_request_rows({
        "mode": MODE_MIXED, "seq_lens": [0, 5, 0, 3], "q_lens": [4, 1, 1, 2], "cu_seqlens": [0, 4, 5, 6, 8],
    }) == [0, 2]
    rev_plan = q35.resolve_mixed_batch_plan([0, 4, 0, 2], [0, 3, 4, 6, 7], [[10], [20], [30], [40]], mode=MODE_MIXED, linear_slots=[1, 2, 3, 4])
    assert rev_plan.is_mixed and rev_plan.perm == (1, 3, 0, 2) and rev_plan.inv_perm == (2, 0, 3, 1) and rev_plan.canon_linear_slots == [2, 4, 1, 3]


@pytest.mark.parametrize(
    "mode_kw",
    [
        {"prefill_parallel_mode": "single", "decode_parallel_mode": "single"},
        {"prefill_parallel_mode": "tp_ep", "decode_parallel_mode": "tp_ep", "tp_size": 2, "ep_size": 4},
    ],
)
def test_qwen35_ssot_kv_write_offload_restore_and_seq0_gdn_reset(tmp_path, mode_kw) -> None:
    """Verify 1:1 kv_write (full & linear) offload/restore parity and seq_lens==0 in-kernel GDN reset."""
    require_jax(4 if "tp_size" in mode_kw else 1)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "ssot"), qck.q35_config(), shards=2)
    cfg_kw = {**mode_kw, "reuse_cache": True, "enable_memory_cache": True, "enable_disk_cache": True}
    ra, rb, rc = (q35.Qwen35Runner(_rcfg(ckpt, **cfg_kw)) for _ in range(3))
    for r in (ra, rb, rc):
        r.init()

    cbt = {"linear": [[1]]}
    pre1 = qck.q35_req([3, 7, 11], [0], [0, 3], [[1]], MODE_PREFILL, **{INPUT_Q_LENS: [3], INPUT_CACHE_BLOCK_TABLES: cbt})
    ra.forward(dict(pre1))

    rb.kv_write([1], None, ra.kv_read([1], None, tag="full"), tag="full")
    rb.kv_write([1], None, ra.kv_read([1], None, tag="linear"), tag="linear")
    dec = qck.q35_req([15], [3], [0, 1], [[1]], MODE_DECODE, **{INPUT_Q_LENS: [1], INPUT_CACHE_BLOCK_TABLES: cbt})
    assert cos_sim(rb.forward(dict(dec))["hidden_states"], ra.forward(dict(dec))["hidden_states"]) >= 0.999

    pre2 = qck.q35_req([21, 25, 29], [0], [0, 3], [[1]], MODE_PREFILL, **{INPUT_Q_LENS: [3], INPUT_CACHE_BLOCK_TABLES: cbt})
    assert cos_sim(ra.forward(dict(pre2))["hidden_states"], rc.forward(dict(pre2))["hidden_states"]) >= 0.9999


@pytest.mark.parametrize("rev", [False, True])
def test_qwen35_4dev_mixed_pd_parity_fixed_step_and_zero_recompile(tmp_path, rev: bool) -> None:
    """Verify 4-dev mixed P+D parity, SHM/TCP fixed-step parity, and zero runtime recompilation."""
    require_jax(4)
    ckpt = qck.write_q35_ckpt(str(tmp_path / f"mix_{rev}"), qck.q35_config(), shards=2)
    kw = dict(prefill_parallel_mode="tp_ep", decode_parallel_mode="tp_ep", tp_size=2, ep_size=4)
    mix_r, ref_a, ref_b = (q35.Qwen35Runner(_rcfg(ckpt, **kw)) for _ in range(3))
    for r in (mix_r, ref_a, ref_b):
        r.init()

    pa = qck.q35_req([3, 7, 11], [0], [0, 3], [[1]], MODE_PREFILL, **{INPUT_Q_LENS: [3]})
    assert cos_sim(mix_r.forward(pa)["hidden_states"], ref_a.forward(pa)["hidden_states"]) >= 0.9999
    ha = decode_bf16_wire(ref_a.forward(qck.q35_req([15], [3], [0, 1], [[1]], MODE_DECODE, **{INPUT_Q_LENS: [1]}))["hidden_states"])
    hb = decode_bf16_wire(ref_b.forward(qck.q35_req([21, 25, 29, 33], [0], [0, 4], [[2]], MODE_PREFILL, **{INPUT_Q_LENS: [4]}))["hidden_states"])
    req = (
        qck.q35_req([21, 25, 29, 33, 15], [0, 3], [0, 4, 5], [[2], [1]], MODE_MIXED, **{INPUT_Q_LENS: [4, 1]})
        if rev
        else qck.q35_req([15, 21, 25, 29, 33], [3, 0], [0, 1, 5], [[1], [2]], MODE_MIXED, **{INPUT_Q_LENS: [1, 4]})
    )
    hm = decode_bf16_wire(mix_r.forward(req)["hidden_states"])
    assert cos_sim(hm[:4] if rev else hm[1:], hb) >= 0.9999
    assert cos_sim(hm[4:] if rev else hm[:1], ha) >= 0.9999

    mix_r.forward(qck.q35_req([41, 43], [1, 1], [0, 1, 2], [[5], [6]], MODE_DECODE, **{INPUT_Q_LENS: [1, 1]}))
    n_pre, n_dec = len(mix_r._executor._prefill_jitted), len(mix_r._executor._decode_jitted)
    out_d2_b = decode_bf16_wire(
        mix_r.forward(qck.q35_req([41, 43], [4, 4], [0, 1, 2], [[1, 3], [2, 4]], MODE_DECODE, **{INPUT_Q_LENS: [1, 1]}))["hidden_states"]
    )
    ref_d2_a = decode_bf16_wire(ref_a.forward(qck.q35_req([41], [4], [0, 1], [[1]], MODE_DECODE, **{INPUT_Q_LENS: [1]}))["hidden_states"])
    ref_d2_b = decode_bf16_wire(ref_b.forward(qck.q35_req([43], [4], [0, 1], [[2]], MODE_DECODE, **{INPUT_Q_LENS: [1]}))["hidden_states"])
    assert cos_sim(out_d2_b[:1], ref_d2_a) >= 0.9999 and cos_sim(out_d2_b[1:2], ref_d2_b) >= 0.9999
    assert (len(mix_r._executor._prefill_jitted), len(mix_r._executor._decode_jitted)) == (n_pre, n_dec)

    spec = compute_fixed_step_buffer_spec(
        f"q35_ut_{os.getpid()}_{int(rev)}", max_seqs=4, max_blocks_per_seq=32, max_tokens=16, group_tags=("full", "linear"), max_in_flight=2
    )
    shm = shared_memory.SharedMemory(name=spec.shm_name, create=True, size=spec.total_bytes)
    try:
        mix_r.init_fixed_ring(spec)
        hdr = FixedStepHeader(0, 0, 1, MODE_DECODE, 2, 2, 1, 2, 1, False, False, False, False, 1)
        tcp = pack_tcp_step_frame(
            hdr,
            token_ids_bytes=np.array([45, 47], np.int32).tobytes(),
            positions_bytes=np.array([5, 5], np.int32).tobytes(),
            seq_lens_bytes=np.array([5, 5], np.int32).tobytes(),
            q_lens_bytes=np.array([1, 1], np.int32).tobytes(),
            cu_seqlens_bytes=np.array([0, 1, 2], np.int32).tobytes(),
            block_tables_bytes=np.array([[[1], [2]], [[1], [2]]], np.int32).tobytes(),
        )
        wire_in = {INPUT_FIXED_STEP_HEADER: hdr, INPUT_FIXED_STEP_ARGS: FixedStepWireParams(hdr, ("full", "linear"), tcp_frame=tcp)}
        out_tcp = mix_r.forward(wire_in)["hidden_states"]
        out_ref5 = ref_a.forward(qck.q35_req([45], [5], [0, 1], [[1]], MODE_DECODE, **{INPUT_Q_LENS: [1]}))["hidden_states"]
        assert cos_sim(decode_bf16_wire(out_tcp)[:1], decode_bf16_wire(out_ref5)) >= 0.9999

        base = spec.slot_offset(1)
        np.frombuffer(shm.buf, np.int32, count=16, offset=base + spec.off_token_ids)[:2] = [49, 51]
        np.frombuffer(shm.buf, np.int32, count=16, offset=base + spec.off_positions)[:2] = [6, 6]
        np.frombuffer(shm.buf, np.int32, count=4, offset=base + spec.off_seq_lens)[:2] = [6, 6]
        np.frombuffer(shm.buf, np.int32, count=4, offset=base + spec.off_q_lens)[:2] = [1, 1]
        np.frombuffer(shm.buf, np.int32, count=5, offset=base + spec.off_cu_seqlens)[:3] = [0, 1, 2]
        np.frombuffer(shm.buf, np.int32, count=2 * 4 * 32, offset=base + spec.off_block_tables).reshape(2, 4, 32)[:, :2, :1] = [[[1], [2]], [[1], [2]]]
        hdr_shm = FixedStepHeader(0, 1, 1, MODE_DECODE, 2, 2, 1, 2, 1, False, False, False, False, 2)
        out_shm = mix_r.forward({INPUT_FIXED_STEP_HEADER: hdr_shm, INPUT_FIXED_STEP_ARGS: FixedStepWireParams(hdr_shm, ("full", "linear"))})["hidden_states"]
        out_ref6 = ref_a.forward(qck.q35_req([49], [6], [0, 1], [[1]], MODE_DECODE, **{INPUT_Q_LENS: [1]}))["hidden_states"]
        assert cos_sim(decode_bf16_wire(out_shm)[:1], decode_bf16_wire(out_ref6)) >= 0.9999
        assert (len(mix_r._executor._prefill_jitted), len(mix_r._executor._decode_jitted)) == (n_pre, n_dec)
    finally:
        mix_r.close()
        shm.close()
        shm.unlink()


def test_qwen35_async_decode_and_mtp(tmp_path) -> None:
    """Verify Async Decode (async_max_in_flight=2) + MTP propose & commit_and_propose."""
    require_jax(1)
    cfg = qck.q35_config()
    ckpt = qck.write_q35_ckpt(str(tmp_path / "mtp"), cfg, shards=1)
    r = q35.Qwen35Runner({
        "model_path": ckpt,
        "pools": qck.q35_pools(mtp=8, num_blocks=16, page_size=8, slots=8),
        "decode_buckets": [1, 2],
        "prefill_token_buckets": [8],
        "async_max_in_flight": 2,
        "mtp_num_blocks": 8,
    })
    r.init()
    try:
        r.forward(qck.q35_req([1, 2, 3], [0], [0, 3], [[1]], MODE_PREFILL, **{INPUT_Q_LENS: [3], INPUT_CACHE_BLOCK_TABLES: {"linear": [[1]]}}))
        h1 = r.submit_async(qck.q35_req([4], [3], [0, 1], [[1]], MODE_DECODE, **{INPUT_Q_LENS: [1], INPUT_CACHE_BLOCK_TABLES: {"linear": [[1]]}}))
        res1 = r.fetch_async(h1, block=True)
        assert res1["ready"] is True and res1["hidden_states"][2] == [1, cfg.hidden_size]

        seed_w = encode_bf16_wire(np.ones((1, cfg.hidden_size), np.float32))
        prop = r.mtp_propose(mtp_propose_req([4], seed_w, [[1]], [2], num_tokens=3))
        assert len(prop["draft_tokens"][0]) == 3 and prop["kv_lens_after"] == [4]
        rnd = r.mtp_commit_and_propose({
            MTP_INPUT_ACCEPTED_TOKENS: [[4, 5]],
            MTP_INPUT_PAIRED_HIDDENS: encode_bf16_wire(np.ones((2, cfg.hidden_size), np.float32)),
            MTP_INPUT_DRAFT_BLOCK_TABLES: [[1, 2]],
            MTP_INPUT_DRAFT_KV_LENS: [2],
            MTP_INPUT_NUM_TOKENS: 2,
        })
        assert len(rnd["draft_tokens"][0]) == 2 and rnd["kv_lens_after"] == [5]
    finally:
        r.close()


def test_qwen35_copy_blocks_full_linear_and_hybrid_validation(tmp_path) -> None:
    """Verify Qwen35Runner.copy_blocks handles full, linear, both, empty, and invalid inputs."""
    require_jax(2)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "copy"), qck.q35_config(), shards=1)
    runner = q35.Qwen35Runner(
        _rcfg(ckpt, pools=qck.q35_pools(num_blocks=16, page_size=4, slots=8), prefill_token_buckets=[4, 8], decode_buckets=[1, 2], reuse_cache=True)
    )
    runner.init()
    assert runner.supports_copy_blocks is True
    assert type(runner).kv_copy_skip_reason is RunnerBase.kv_copy_skip_reason
    st = runner.state()
    assert st["reuse_cache"] is True
    assert st["pools"]["gdn_state"]["ssm_state_dtype"] == "float32"
    assert st["pools"]["gdn_state"]["conv_state_dtype"] == "bfloat16"

    cbt = {"full": [[1, 2]], "linear": [[1, 2]]}
    runner.forward(qck.q35_req(list(range(11, 19)), [0], [0, 8], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [8], INPUT_CACHE_BLOCK_TABLES: cbt, "request_ids": [71]}))

    full_ls, gdn_ls = list(runner._executor.stage_full_attn_layers), list(runner._executor.stage_gdn_layers)
    pre_lin5 = runner.kv_read([5], gdn_ls, tag="linear")
    assert runner.copy_blocks([1, 2], [5, 6], layers=full_ls) == {"copied_blocks": 2, "completed": True}
    assert runner.kv_read([5, 6], full_ls, tag="full") == runner.kv_read([1, 2], full_ls, tag="full")
    assert runner.kv_read([5], gdn_ls, tag="linear") == pre_lin5

    assert runner.copy_blocks([1, 2], [5, 6], layers=gdn_ls) == {"copied_blocks": 2, "completed": True}
    assert runner.kv_read([5, 6], gdn_ls, tag="linear") == runner.kv_read([1, 2], gdn_ls, tag="linear")

    assert runner.copy_blocks([2], [7]) == {"copied_blocks": 1, "completed": True}
    assert runner.kv_read([7], full_ls, tag="full") == runner.kv_read([2], full_ls, tag="full")
    assert runner.kv_read([7], gdn_ls, tag="linear") == runner.kv_read([2], gdn_ls, tag="linear")
    assert runner.copy_blocks([], []) == {"copied_blocks": 0, "completed": True}

    for bad_fn in (
        lambda: runner.copy_blocks([1], [2, 3]),
        lambda: runner.copy_blocks([1], [2], layers=[]),
        lambda: runner.copy_blocks([1], [2], layers=gdn_ls, tag="full"),
        lambda: runner.copy_blocks([1], [999]),
    ):
        with pytest.raises(ValueError):
            bad_fn()


def test_qwen35_shm_production_tags_epoch_resize_and_var_q_zero_recompile(tmp_path) -> None:
    """Verify Qwen35 SHM step with ('full_attn_kv','gdn_state'), non-zero gdn slot write, epoch resize, and 0 XLA compiles across variable q_len."""
    jax, _, _ = require_jax(1)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "q35_shm_gdn"), qck.q35_config(), shards=1)
    r = q35.Qwen35Runner(_rcfg(ckpt, prefill_token_buckets=[16], reuse_cache=True))
    r.init()

    def _write_shm(shm_obj: shared_memory.SharedMemory, spec, slot_idx: int, toks: list[int], pos: list[int], sl: list[int], ql: list[int], cu: list[int], bt_g: list[list[list[int]]]) -> None:
        base = spec.slot_offset(slot_idx)
        g, s, p, t = spec.max_groups, spec.max_seqs, spec.max_blocks_per_seq, spec.max_tokens
        np.frombuffer(shm_obj.buf, np.int32, count=t, offset=base + spec.off_token_ids)[: len(toks)] = toks
        np.frombuffer(shm_obj.buf, np.int32, count=3 * t, offset=base + spec.off_positions).reshape(3, t)[0, : len(pos)] = pos
        np.frombuffer(shm_obj.buf, np.int32, count=s, offset=base + spec.off_seq_lens)[: len(sl)] = sl
        np.frombuffer(shm_obj.buf, np.int32, count=s, offset=base + spec.off_q_lens)[: len(ql)] = ql
        np.frombuffer(shm_obj.buf, np.int32, count=s + 1, offset=base + spec.off_cu_seqlens)[: len(cu)] = cu
        bt_arr = np.frombuffer(shm_obj.buf, np.int32, count=g * s * p, offset=base + spec.off_block_tables).reshape(g, s, p)
        for gi, rows in enumerate(bt_g):
            for si, row in enumerate(rows):
                bt_arr[gi, si, : len(row)] = row

    spec0 = compute_fixed_step_buffer_spec(f"q35_gdn_e0_{os.getpid()}", epoch=0, max_seqs=4, max_blocks_per_seq=4, max_tokens=16, group_tags=("full_attn_kv", "gdn_state"))
    shm0 = shared_memory.SharedMemory(name=spec0.shm_name, create=True, size=spec0.total_bytes)
    try:
        r.init_fixed_ring(spec0)
        _write_shm(shm0, spec0, 0, [1, 2, 3, 4], [0, 1, 2, 3], [0], [4], [0, 4], [[[0]], [[2]]])
        hdr0 = FixedStepHeader(0, 0, 1, MODE_PREFILL, 1, 4, 1, 2, 1, step_id=1)
        h0 = decode_bf16_wire(r.forward({INPUT_FIXED_STEP_HEADER: hdr0, INPUT_FIXED_STEP_ARGS: FixedStepWireParams(hdr0, ("full_attn_kv", "gdn_state"))})["hidden_states"])
        assert h0.shape == (4, r.qwen35_config.hidden_size)
        assert not bool(np.any(np.asarray(r._executor.gdn_pool.recurrent[0][0]) != 0))
        assert bool(np.any(np.asarray(r._executor.gdn_pool.recurrent[0][2]) != 0))

        r.kv_write([1], None, r.kv_read([0], None, tag="full"), tag="full")
        r.kv_write([3], None, r.kv_read([2], None, tag="linear"), tag="linear")

        with ZeroRecompileGuard(jax, layer_exec=r._executor._layer_exec, strict=True, label="shm_var_q") as guard:
            _write_shm(shm0, spec0, 1, [5, 6, 7], [4, 5, 6], [4], [3], [0, 3], [[[1]], [[3]]])
            hdr1 = FixedStepHeader(0, 1, 1, MODE_PREFILL, 1, 3, 1, 2, 1, step_id=2)
            h_dq3 = decode_bf16_wire(r.forward({INPUT_FIXED_STEP_HEADER: hdr1, INPUT_FIXED_STEP_ARGS: FixedStepWireParams(hdr1, ("full_attn_kv", "gdn_state"))})["hidden_states"])
            assert h_dq3.shape == (3, r.qwen35_config.hidden_size)

            _write_shm(shm0, spec0, 2, [8, 9], [7, 8], [7], [2], [0, 2], [[[1]], [[3]]])
            hdr2 = FixedStepHeader(0, 2, 1, MODE_PREFILL, 1, 2, 1, 2, 1, step_id=3)
            h_dq2 = decode_bf16_wire(r.forward({INPUT_FIXED_STEP_HEADER: hdr2, INPUT_FIXED_STEP_ARGS: FixedStepWireParams(hdr2, ("full_attn_kv", "gdn_state"))})["hidden_states"])
            assert h_dq2.shape == (2, r.qwen35_config.hidden_size)
        assert guard.report.passed and guard.report.executable_delta == 0

        spec1 = compute_fixed_step_buffer_spec(f"q35_gdn_e1_{os.getpid()}", epoch=1, max_seqs=128, max_blocks_per_seq=64, max_tokens=4096, group_tags=("full_attn_kv", "gdn_state"))
        shm1 = shared_memory.SharedMemory(name=spec1.shm_name, create=True, size=spec1.total_bytes)
        try:
            r.init_fixed_ring(spec1)
            assert r._ssot_full.spec.s_max >= 128 and r._ssot_full.spec.p_max >= 64 and r._ssot_full.spec.t_max >= 4096
        finally:
            r._ssot_full.detach_shm_ring()
            r._ssot_linear.detach_shm_ring()
            shm1.close()
            shm1.unlink()
    finally:
        r.close()
        shm0.close()
        shm0.unlink()


@pytest.mark.parametrize("draft_steps", [1, 4])
def test_qwen35_decode_async_mtp_future_map_zero_recompile_and_parity(tmp_path, draft_steps: int) -> None:
    """Verify 8-dev Decode Async (max_in_flight>=2) + MTP future_map + GDN rollback restore + 0 compiles for c=1 & c=4."""
    from rtp_llm.tpu.worker.runtime import async_chain as rt_async

    jax, _, _ = require_jax(8)
    n_tok = draft_steps + 1
    ckpt = qck.write_q35_ckpt(str(tmp_path / f"mtp_async_c{draft_steps}"), qck.q35_config(), seed=11, shards=1)
    pools = qck.q35_pools(mtp=16, num_blocks=64, page_size=8, slots=16)
    common_8 = dict(device_indices=list(range(8)), prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep", cp_size=8, dp_size=8, ep_size=8, pools=pools, prefill_token_buckets=[8, 16])
    ref_r = q35.Qwen35Runner(_rcfg(ckpt, **common_8, decode_buckets=[8], async_max_in_flight=None, async_token_subst=False))
    run = q35.Qwen35Runner(_rcfg(
        ckpt, **common_8, mtp_num_blocks=16, decode_buckets=[4, 8], gen_num_per_cycle=n_tok,
        async_max_in_flight=2, async_token_subst=True, enable_cuda_graph=True, reuse_cache=True,
    ))
    ref_r.init()
    run.init()
    assert run.async_enabled and run.async_chain.max_in_flight >= 2 and run.token_substitutor.enabled
    assert run.token_substitutor.layout.row_width == n_tok
    spec_pipe = rt_async.resolve_runner_spec_pipeline(run)
    assert spec_pipe.max_in_flight >= 2
    layout, lm_vh = run.token_substitutor.layout, np.asarray(jax.device_get(run._dec_lm_vh), np.float32)

    prompt = [3, 7, 11, 15, 19, 23]
    h_pre_ref = decode_bf16_wire(ref_r.forward(qck.q35_req(prompt, [0], [0, 6], [[1]], MODE_PREFILL, **{INPUT_Q_LENS: [6]}))["hidden_states"])
    seed_tok0, a_acc = int(np.argmax(h_pre_ref[-1] @ lm_vh.T)), (1 if draft_steps == 1 else 2)
    run.copy_blocks([8], [9], tag="linear")

    with ZeroRecompileGuard(jax, layer_exec=run._executor._layer_exec, strict=True, label=f"mtp_async_c{draft_steps}") as guard:
        h1 = run.submit_async(qck.q35_req(prompt, [0], [0, 6], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [6], INPUT_CAPTURE_AUX_HIDDEN: True, INPUT_CACHE_DEVICE_HIDDEN: True, INPUT_LAST_TOKEN_ONLY: True}))
        h2 = run.submit_async(qck.q35_req([4, 8, 12, 16, 20, 24], [0], [0, 6], [[3, 4]], MODE_PREFILL, **{INPUT_Q_LENS: [6], INPUT_CAPTURE_AUX_HIDDEN: True, INPUT_CACHE_DEVICE_HIDDEN: True, INPUT_LAST_TOKEN_ONLY: True, INPUT_SKIP_WIRE_HIDDEN: True}))
        assert run.async_chain.stats()["max_observed_in_flight"] >= 2
        ack1, ack2 = run.fetch_async(h1, timeout_ms=30000), run.fetch_async(h2, timeout_ms=30000)
        assert "aux_hidden_states" not in ack1 and ack2[WIRE_HIDDEN_SKIPPED_KEY] is True
        h_p1 = decode_bf16_wire(ack1["hidden_states"])
        assert cos_sim(h_p1[-1], h_pre_ref[-1]) >= 0.9999

        run.copy_blocks([1], [8], tag="linear")

        dh1, dh2 = ack1[DEVICE_HIDDEN_HANDLE_KEY], ack2[DEVICE_HIDDEN_HANDLE_KEY]
        sh1 = spec_pipe.submit({MTP_INPUT_ACCEPTED_TOKENS: [prompt[1:] + [seed_tok0]], MTP_INPUT_PAIRED_HIDDENS_HANDLE: dh1, MTP_INPUT_PAIRED_HIDDEN_ROWS: list(range(6)), MTP_INPUT_DRAFT_BLOCK_TABLES: [[1]], MTP_INPUT_DRAFT_KV_LENS: [0], MTP_INPUT_NUM_TOKENS: n_tok, MTP_INPUT_REQUEST_SLOTS: [0], MTP_INPUT_SKIP_WIRE_HIDDENS: True})
        sh2 = spec_pipe.submit({MTP_INPUT_ACCEPTED_TOKENS: [[8, 12, 16, 20, 24, 5]], MTP_INPUT_PAIRED_HIDDENS_HANDLE: dh2, MTP_INPUT_PAIRED_HIDDEN_ROWS: list(range(6)), MTP_INPUT_DRAFT_BLOCK_TABLES: [[2]], MTP_INPUT_DRAFT_KV_LENS: [0], MTP_INPUT_NUM_TOKENS: n_tok, MTP_INPUT_REQUEST_SLOTS: [1], MTP_INPUT_SKIP_WIRE_HIDDENS: True})
        assert spec_pipe.stats()["max_observed_in_flight"] >= 2 and spec_pipe.spec_cache.stats()["hits"] >= 2
        res1 = spec_pipe.fetch(sh1)["result"]
        _ = spec_pipe.fetch(sh2)["result"]
        fmap_np = np.asarray(jax.device_get(run.ensure_future_token_map(run._executor.primary_device)), np.int32)
        exp_slots = [int(fmap_np[1 + 0 * layout.row_width + c]) for c in range(n_tok)]
        assert res1["draft_tokens"][0] == exp_slots and len(exp_slots) == n_tok

        ph_toks = layout.placeholder_row(0, n_tok)
        vh1 = run.submit_async(qck.q35_req(ph_toks, [6], [0, n_tok], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [n_tok], INPUT_IS_TARGET_VERIFY: True, INPUT_CAPTURE_AUX_HIDDEN: True, INPUT_CACHE_DEVICE_HIDDEN: True, INPUT_LAST_TOKEN_ONLY: False}))
        v_ack1 = run.fetch_async(vh1, timeout_ms=30000)
        vh_arr1 = decode_bf16_wire(v_ack1["hidden_states"])

        sh_rb = spec_pipe.submit({MTP_INPUT_ACCEPTED_TOKENS: [res1["draft_tokens"][0][:a_acc]], MTP_INPUT_PAIRED_HIDDENS_HANDLE: v_ack1[DEVICE_HIDDEN_HANDLE_KEY], MTP_INPUT_PAIRED_HIDDEN_ROWS: list(range(a_acc)), MTP_INPUT_DRAFT_BLOCK_TABLES: [[1]], MTP_INPUT_DRAFT_KV_LENS: [6], MTP_INPUT_NUM_TOKENS: n_tok, MTP_INPUT_REQUEST_SLOTS: [0], MTP_INPUT_SKIP_WIRE_HIDDENS: True})
        res_rb = spec_pipe.fetch(sh_rb)["result"]
        assert res_rb["kv_lens_after"] == [6 + a_acc + draft_steps]

        # Restore pre-verify linear state and advance exact accepted prefix before next verify round.
        run.copy_blocks([8], [1], tag="linear")
        run.fetch_async(run.submit_async(qck.q35_req(res1["draft_tokens"][0][:a_acc], [6], [0, a_acc], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [a_acc], INPUT_LAST_TOKEN_ONLY: True})), timeout_ms=30000)

        vh2 = run.submit_async(qck.q35_req(layout.placeholder_row(0, n_tok), [6 + a_acc], [0, n_tok], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [n_tok], INPUT_IS_TARGET_VERIFY: True, INPUT_CAPTURE_AUX_HIDDEN: True, INPUT_CACHE_DEVICE_HIDDEN: True, INPUT_LAST_TOKEN_ONLY: False}))
        v_ack2 = run.fetch_async(vh2, timeout_ms=30000)
        vh_arr2 = decode_bf16_wire(v_ack2["hidden_states"])

        hs0 = run.async_chain.stats()["host_sync_count"]
        dh_d1 = run.submit_async(qck.q35_req([layout.placeholder(0, 0)], [6 + a_acc + n_tok], [0, 1], [[1, 2]], MODE_DECODE, **{INPUT_Q_LENS: [1], "slot_indices": [0], INPUT_SKIP_WIRE_HIDDEN: True}))
        dh_d2 = run.submit_async(qck.q35_req([layout.placeholder(1, 0)], [6], [0, 1], [[3, 4]], MODE_DECODE, **{INPUT_Q_LENS: [1], "slot_indices": [1], INPUT_SKIP_WIRE_HIDDEN: True}))
        d1, d2 = run.fetch_async(dh_d1, timeout_ms=30000), run.fetch_async(dh_d2, timeout_ms=30000)
        assert d1[WIRE_HIDDEN_SKIPPED_KEY] and d2[WIRE_HIDDEN_SKIPPED_KEY] and run.async_chain.stats()["host_sync_count"] == hs0
    assert guard.report.passed and len(guard.report.compile_events) == 0 and guard.report.executable_delta == 0

    for idx_v, tk in enumerate(res1["draft_tokens"][0]):
        hd = decode_bf16_wire(ref_r.forward(qck.q35_req([tk], [6 + idx_v], [0, 1], [[1, 2]], MODE_DECODE, **{INPUT_Q_LENS: [1]}))["hidden_states"])[0]
        assert cos_sim(vh_arr1[idx_v], hd) >= 0.9999 and int(np.argmax(vh_arr1[idx_v] @ lm_vh.T)) == int(np.argmax(hd @ lm_vh.T))
    ref_r.forward(qck.q35_req(prompt, [0], [0, 6], [[5]], MODE_PREFILL, **{INPUT_Q_LENS: [6]}))
    for step_i, tk in enumerate(res1["draft_tokens"][0][:a_acc] + res_rb["draft_tokens"][0]):
        hd = decode_bf16_wire(ref_r.forward(qck.q35_req([tk], [6 + step_i], [0, 1], [[5, 6]], MODE_DECODE, **{INPUT_Q_LENS: [1]}))["hidden_states"])[0]
        if step_i >= a_acc:
            got = vh_arr2[step_i - a_acc]
            assert cos_sim(got, hd) >= 0.9999 and int(np.argmax(got @ lm_vh.T)) == int(np.argmax(hd @ lm_vh.T))


def test_b11_qwen35_and_batch_meta_regressions(tmp_path) -> None:
    """Regressions for batch_meta and B11 (SSOT pools, MTP MM guard, EP/TP expert sharding)."""
    from jax.sharding import Mesh, PartitionSpec as P
    from rtp_llm.tpu.protocol import WorkerRequestError
    from rtp_llm.tpu.worker.models.qwen35 import pools as qp, state_mtp as qsm, weights as qw

    assert bm.chunk_gate_triggers({INPUT_MODE: MODE_PREFILL, INPUT_Q_LENS: [16]}, 16) is False
    assert bm.chunk_gate_triggers({INPUT_MODE: MODE_PREFILL, INPUT_Q_LENS: [32, 32]}, 16) is True
    assert bm.chunk_gate_triggers({INPUT_MODE: MODE_PREFILL, INPUT_Q_LENS: [32, 8]}, 16) is False
    with pytest.raises(WorkerRequestError, match="uniform"):
        bm.prefill_chunk_rounds([0, 32, 40], [0, 0], 16)

    jax, jnp, _ = require_jax(8)
    devs = jax.devices()[:8]
    pre_m, dec_m = Mesh(np.array(devs), ("cp",)), Mesh(np.array(devs).reshape(1, 8), ("dp", "tp"))
    qcfg = qck.q35_config()
    fake_w = SimpleNamespace(prefill_mesh=pre_m, decode_mesh=dec_m, mode_cfg=SimpleNamespace(uses_dp=False, uses_cp=True, prefill_cp_size=8, decode_dp_size=1, prefill_tp_size=1, decode_tp_size=8), tp_size=8)
    kvp = qp.build_full_attn_kv_cache(qcfg, 32, 8, [3], fake_w)
    assert kvp.prefill_spec == P(None, None, "tp", None, None) and kvp.decode_spec == P(None, None, "tp", None, None)
    assert kvp.kv_shards == 1 and kvp.num_blocks == 32

    prop = object.__new__(qsm.Q35SpmdMtpProposer)
    with pytest.raises(WorkerRequestError, match="multimodal"):
        prop.commit([[1]], np.zeros((1, 4), np.float32), [[1]], [0], mm_features=[1])
    with pytest.raises(WorkerRequestError, match="multimodal"):
        prop.commit_and_propose([[1]], np.zeros((1, 4), np.float32), [[1]], [0], 2, mm_features=[1])

    ckpt = qck.write_q35_ckpt(str(tmp_path / "b11_h7b"), qck.q35_config(), shards=1)
    run = q35.Qwen35Runner(_rcfg(ckpt, pools=qck.q35_pools(num_blocks=64, page_size=8, slots=8), prefill_token_buckets=[8], decode_buckets=[1], reuse_cache=True))
    run.init()
    assert run._p_max >= 1 and run.release_request(71) is False and run.free_blocks([2, 3]) == 0

    tp_m = Mesh(np.array(devs[:2]), ("tp",))
    ne, hm, im = int(qcfg.num_experts), int(qcfg.hidden_size), int(qcfg.moe_intermediate_size)
    buf = {f"model.layers.0.mlp.experts.{e}.{k}_proj.weight": np.ones((hm, im) if k == "down" else (im, hm), np.float32) for e in range(ne) for k in ("gate", "up", "down")}
    src_m = type("_Src", (dict,), {"tensor_spec": lambda _s, _k: SimpleNamespace(dtype="bfloat16")})(buf)
    for is_fp8 in (False, True):
        w13, s13, w2, s2 = qw._pack_experts_layer(src_m, "model.layers.0", buf, qcfg, is_fp8, 1, 2, jax, jnp, devs[0], tp_m, None)
        assert w13.sharding.spec == P(None, None, "tp") and w2.sharding.spec == P(None, "tp", None)
        assert (s13 is None and s2 is None) if not is_fp8 else (s13.sharding.spec == P(None, None, None, "tp") and s2.sharding.spec == P(None, "tp", None, None))


def test_qwen35_lock_order_spmd_write_full_layers_and_draft_copy_blocks() -> None:
    """Verify spmd_write_full_layers keeps pool._io_lock across block_until_ready and copy_blocks holds _draft_lock."""
    from unittest.mock import patch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.models.qwen35 import kv_wire_io, pools, runner as q35_runner

    jax, jnp, devs = require_jax(1)
    mesh = Mesh(np.array(devs[:1]).reshape(1, 1), ("dp", "tp"))
    sh_kv, sh_rep = NamedSharding(mesh, P("dp", None, "tp")), NamedSharding(mesh, P())
    events: list[str] = []

    class _TrackLock:
        def __init__(self, label: str) -> None:
            self._label, self.held = label, False

        def __enter__(self):
            events.append(f"{self._label}:enter")
            self.held = True
            return self

        def __exit__(self, *_a):
            self.held = False
            events.append(f"{self._label}:exit")

    pool_lock = _TrackLock("pool_io")
    layer_arr = jax.device_put(jnp.zeros((4, 2, 1, 2, 16), dtype=jnp.bfloat16), sh_kv)
    pool = pools.FullAttnKvCache(4, 2, 1, 16, (1,), layers=[layer_arr], tp_size=1, prefill_mesh=mesh, decode_mesh=mesh, prefill_spec=P("dp", None, "tp"), decode_spec=P("dp", None, "tp"), local_shape=(4, 2, 1, 2, 16))
    pool._io_lock = pool_lock
    raw_u16 = np.zeros((1, 2, 1, 2, 16), dtype=np.uint16).tobytes()
    with patch.object(kv_wire_io, "_get_scatter_jit", return_value=lambda arr, _ix, _u: (events.append("scatter"), arr)[1]), patch.object(jax, "block_until_ready", side_effect=lambda x: events.append(f"bur:{pool_lock.held}")):
        kv_wire_io.spmd_write_full_layers(pool, [0], [0], raw_u16, wait_for_completion=True)
    assert events == ["pool_io:enter", "scatter", "bur:True", "pool_io:exit"]

    draft_lock, copy_events = _TrackLock("draft_lock"), []
    r = q35_runner.Qwen35Runner({})
    r.qwen35_config = SimpleNamespace()
    r._executor = SimpleNamespace(stage_full_attn_layers=(0,), stage_gdn_layers=())
    r.kv = SimpleNamespace(num_blocks=4)
    r._mtp_proposer = SimpleNamespace(
        pool=SimpleNamespace(kv_pages=jax.device_put(jnp.zeros((4, 2, 2, 16), dtype=jnp.bfloat16), sh_rep), layers=[0], num_pages=4),
        _pool_lock=draft_lock,
    )
    orig_jit = jax.jit
    with patch.object(jax, "jit", side_effect=lambda fn, **kw: lambda *a, **k: (copy_events.append(("copy", draft_lock.held)), orig_jit(fn, **kw)(*a, **k))[1]):
        assert r.copy_blocks([0], [1], layers=[0], tag="draft") == {"copied_blocks": 1, "completed": True}
    assert copy_events == [("copy", True)] and events[-2:] == ["draft_lock:enter", "draft_lock:exit"]
