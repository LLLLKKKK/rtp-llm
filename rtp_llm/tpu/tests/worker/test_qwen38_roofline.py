# -*- coding: utf-8 -*-
"""Unit tests for Qwen3-Next/3.8 decode roofline and DP-aware synthetic runner inputs."""

from __future__ import annotations

import os
import sys

import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from rtp_llm.tpu import protocol  # noqa: E402
from rtp_llm.tpu.worker.bench.contracts import HARDWARE_SPECS, PerfWorkloadSpec  # noqa: E402
from rtp_llm.tpu.worker.bench.metrics import compute_utilization_summary, estimate_step_hbm_bytes_per_chip  # noqa: E402
from rtp_llm.tpu.worker.bench.qwen38_roofline import (  # noqa: E402
    Qwen38RooflineSpec,
    decode_bytes_per_chip,
    effective_active_params_b,
    mtp_round_roofline,
    qwen38_decode_flop_spec,
    roofline_floor_ms,
)
from rtp_llm.tpu.worker.bench.runner_inputs import build_synthetic_runner_inputs, dp_row_ranks  # noqa: E402
from rtp_llm.tpu.worker.runtime.spmd_mesh import resolve_dp_seq_ranks  # noqa: E402


def test_qwen38_decode_bytes_per_chip_matches_o2_table() -> None:
    spec = Qwen38RooflineSpec()
    # O2 §0 table (approximate):
    # n=8,  B=1,  q=1, kv=4k  -> ~5.64 GB -> 1.53 ms (replicated 5.59 GB + ~1*4.915MB*48 + 0.01 GB = ~5.84 GB? Let's check exact!)
    # n=8,  B=16, q=1, kv=4k  -> ~6.18 GB? Let's check exact formula bounds and monotonicity!
    r8_b16_q1 = decode_bytes_per_chip(spec, n_chips=8, bucket=16, q=1, kv_len=4096)
    r8_b16_q4 = decode_bytes_per_chip(spec, n_chips=8, bucket=16, q=4, kv_len=4096)
    r16_b32_q4 = decode_bytes_per_chip(spec, n_chips=16, bucket=32, q=4, kv_len=4096)
    r8_b16_32k = decode_bytes_per_chip(spec, n_chips=8, bucket=16, q=1, kv_len=32768)

    assert r8_b16_q1["dense_bytes"] == pytest.approx(5_593_825_280.0, rel=1e-6)
    assert r8_b16_q1["expert_bytes"] < r8_b16_q4["expert_bytes"]
    assert r8_b16_q1["total_bytes"] - r8_b16_q1["kv_bytes"] == pytest.approx(9.68e9, rel=0.01)
    assert r8_b16_q1["total_bytes"] == pytest.approx(9.78e9, rel=0.01)
    assert r8_b16_q4["total_bytes"] - r8_b16_q4["kv_bytes"] == pytest.approx(16.42e9, rel=0.01)
    assert r16_b32_q4["total_bytes"] - r16_b32_q4["kv_bytes"] == pytest.approx(12.54e9, rel=0.01)
    # QSA sparse KV is capped at qsa_topk_tokens=2052 regardless of 4k vs 32k context.
    assert r8_b16_32k["kv_bytes"] == pytest.approx(r8_b16_q1["kv_bytes"], rel=1e-9)

    assert roofline_floor_ms(r8_b16_q1["total_bytes"]) == pytest.approx(r8_b16_q1["total_bytes"] / (3690.0 * 1e6), rel=1e-9)
    assert effective_active_params_b(spec, n_chips=8, bucket=16, q=1, kv_len=0) == pytest.approx(77.4, rel=0.01)
    assert effective_active_params_b(spec, n_chips=8, bucket=16, q=4, kv_len=0) == pytest.approx(131.4, rel=0.01)
    assert effective_active_params_b(spec, n_chips=16, bucket=32, q=4, kv_len=0) == pytest.approx(200.6, rel=0.01)

    fl_spec = qwen38_decode_flop_spec(n_chips=8, bucket=16, q=1, kv_len=4096)
    wl = PerfWorkloadSpec(
        name="q38-dec",
        runner="qwen38",
        phase="decode",
        batch_size=16,
        prompt_len=1,
        kv_cache_len=4096,
        model_name="qwen38",
        num_chips=8,
        model_flop_override=fl_spec,
    )
    per_chip = estimate_step_hbm_bytes_per_chip(wl, fl_spec, 8)
    assert per_chip == pytest.approx(r8_b16_q1["total_bytes"], rel=1e-4)
    util = compute_utilization_summary(wl, fl_spec, HARDWARE_SPECS["tpu7x"], 2.0, 8)
    assert util.hbm_bw_util_pct == pytest.approx(100.0 * roofline_floor_ms(per_chip) / 2.0, rel=1e-3)


def test_qwen38_mtp_round_roofline_composite() -> None:
    r0 = mtp_round_roofline(n_chips=8, bucket=16, mtp_k=3, accept_rate=0.0, kv_len=4096)
    r7 = mtp_round_roofline(n_chips=8, bucket=16, mtp_k=3, accept_rate=0.7, kv_len=4096)
    r1 = mtp_round_roofline(n_chips=8, bucket=16, mtp_k=3, accept_rate=1.0, kv_len=4096)
    assert r0["expected_tokens"] == pytest.approx(1.0)
    assert r7["expected_tokens"] == pytest.approx(2.533, rel=1e-3)
    assert r1["expected_tokens"] == pytest.approx(4.0)
    assert r1["effective_tpot_floor_ms"] < r7["effective_tpot_floor_ms"] < r0["effective_tpot_floor_ms"]


@pytest.mark.parametrize("dp_size", [1, 2, 4, 8])
def test_dp_aware_block_tables_and_lm_head_flag(dp_size: int) -> None:
    wl_dec = PerfWorkloadSpec(
        name="dp-dec",
        runner="qwen38",
        phase="decode",
        batch_size=16,
        prompt_len=1,
        kv_cache_len=4096,
    )
    max_blocks = 1024
    page_size = 128
    state_slots = 64
    inp = build_synthetic_runner_inputs(
        wl_dec,
        page_size=page_size,
        max_blocks=max_blocks,
        dp_size=dp_size,
        state_slots=state_slots,
    )
    assert inp[protocol.INPUT_COMPUTE_LM_HEAD] is True
    assert inp[protocol.INPUT_RETURN_SAMPLED_TOKENS] is True

    bts = inp[protocol.INPUT_BLOCK_TABLES]
    seq_lens = inp[protocol.INPUT_SEQ_LENS]
    q_lens = inp[protocol.INPUT_Q_LENS]
    ppr = max_blocks // dp_size
    ranks = resolve_dp_seq_ranks(bts, seq_lens, q_lens, page_size, dp_size, ppr, num_blocks=max_blocks)
    expected_ranks = dp_row_ranks(wl_dec.batch_size, dp_size)
    assert ranks == expected_ranks
    assert 0 not in bts[0]  # block 0 remains reserved as padding page

    spr = state_slots // dp_size
    lin_slots = [row[-1] for row in inp[protocol.INPUT_CACHE_BLOCK_TABLES]["linear"]]
    for row_idx, slot in enumerate(lin_slots):
        assert slot > 0
        if dp_size > 1:
            assert (slot // spr) == expected_ranks[row_idx]

    # Prefill should keep compute_lm_head=False.
    wl_pre = PerfWorkloadSpec(
        name="dp-pre",
        runner="qwen38",
        phase="prefill",
        batch_size=8,
        prompt_len=256,
        kv_cache_len=0,
    )
    pre_in = build_synthetic_runner_inputs(wl_pre, page_size=128, max_blocks=1024, dp_size=min(dp_size, 8))
    assert pre_in[protocol.INPUT_COMPUTE_LM_HEAD] is False
