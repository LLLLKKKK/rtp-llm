# -*- coding: utf-8 -*-
"""CPU unit tests for DP rank-aligned batch packing and inferred rank verification."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from rtp_llm.tpu.worker.runtime.dp_batch_pack import (
    DpPackPlan,
    build_dp_pack_plan,
    pack_rows_by_plan,
    remap_token_indices_by_plan,
    unpack_rows_by_plan,
    verify_inferred_dp_ranks,
)
from rtp_llm.tpu.worker.runtime.on_device_accept import apply_packed_allow_mask_jax, verify_and_accept_jax
from rtp_llm.tpu.worker.runtime.spec_2graph_contracts import (
    BITMASK_ALLOW_ALL,
    PackedAllowMask,
    SamplingParams,
    bitmask_word_count,
)


def test_uneven_dp_pack_and_roundtrip_unpack() -> None:
    dp_ranks = [2, 0, 2, 3, 2]
    q_lens = [3, 1, 2, 4, 2]
    seq_lens = [10, 20, 30, 40, 50]
    plan = build_dp_pack_plan(
        dp_ranks, q_lens, seq_lens,
        dp_size=4, seq_buckets=(4, 8, 12, 16), token_buckets=(8, 16, 24, 32),
    )
    assert type(plan) is DpPackPlan
    assert (plan.s_b, plan.s_loc, plan.t_b, plan.t_loc) == (12, 3, 32, 8)
    assert plan.rank_seq_indices == [[1], [], [0, 2, 4], [3]]
    assert np.array_equal(np.diff(plan.packed_cu_q_lens), plan.packed_q_lens)
    assert int(plan.valid_seq_mask.sum()) == 5 and int(plan.valid_tok_mask.sum()) == 12
    for r in range(4):
        s0, s1 = r * plan.s_loc, (r + 1) * plan.s_loc
        loc_cu = plan.packed_cu_q_lens[s0 : s1 + 1] - plan.packed_cu_q_lens[s0]
        assert int(loc_cu[0]) == 0 and int(loc_cu[-1]) <= plan.t_loc

    # Sequence-axis round-trip across dtypes and trailing dims (Graph 2 / SamplingParams)
    draft_tokens = np.arange(5 * 3, dtype=np.int32).reshape(5, 3)
    packed_draft = pack_rows_by_plan(plan, draft_tokens, fill_value=-1, is_token_axis=False)
    assert packed_draft.shape == (12, 3) and packed_draft.dtype == np.int32
    assert np.all(packed_draft[~plan.valid_seq_mask] == -1)
    np.testing.assert_array_equal(unpack_rows_by_plan(plan, packed_draft, is_token_axis=False), draft_tokens)

    # Token-axis round-trip across non-zero axis and float16 (Graph 1 / MTP hidden)
    tok_hid = np.arange(2 * 12 * 4, dtype=np.float16).reshape(2, 12, 4)
    packed_hid = pack_rows_by_plan(plan, tok_hid, axis=1, fill_value=0.0, is_token_axis=True)
    assert packed_hid.shape == (2, 32, 4) and packed_hid.dtype == np.float16
    assert np.all(packed_hid[:, ~plan.valid_tok_mask, :] == 0.0)
    np.testing.assert_array_equal(
        unpack_rows_by_plan(plan, packed_hid, axis=1, is_token_axis=True), tok_hid
    )


def test_xgrammar_mask_and_graph1_token_order_parity() -> None:
    # B=3 uneven DP ranks with P=2 (3 tokens per verify step => T=9)
    b, p, v = 3, 2, 40
    words = bitmask_word_count(v)
    plan = build_dp_pack_plan(
        [1, 0, 1], [p + 1] * b, [8, 12, 16],
        dp_size=2, seq_buckets=(2, 4, 8), token_buckets=(8, 16),
    )
    assert (plan.s_b, plan.t_b) == (4, 16)

    rng = np.random.default_rng(7)
    orig_toks = rng.integers(0, v, size=(b * (p + 1),), dtype=np.int32)
    packed_toks = pack_rows_by_plan(plan, orig_toks, fill_value=0, is_token_axis=True)

    # Simulated Graph 1 logits depend purely on each token row's token_id (order-invariant per token)
    def _mock_g1_logits(toks: np.ndarray) -> np.ndarray:
        out = np.full((len(toks), v), -5.0, dtype=np.float32)
        for idx, tok in enumerate(toks):
            out[idx, int(tok)] = 8.0
            out[idx, (int(tok) + 1) % v] = 4.0
        return out

    logits_orig = _mock_g1_logits(orig_toks)
    logits_packed = _mock_g1_logits(packed_toks)

    # Compact xgrammar bitmask forbidding token_id at selected original token rows (0, 4, 7)
    comp_rows = np.array([0, 4, 7], dtype=np.int32)
    comp_mask = np.full((3, words), BITMASK_ALLOW_ALL, dtype=np.int32)
    for k, row_id in enumerate(comp_rows):
        forbid = int(orig_toks[int(row_id)])
        comp_mask[k, forbid >> 5] &= ~(1 << (forbid & 31))

    # Dense token mask packing parity
    dense_mask = np.full((b * (p + 1), words), BITMASK_ALLOW_ALL, dtype=np.int32)
    dense_mask[comp_rows] = comp_mask
    packed_dense_mask = pack_rows_by_plan(plan, dense_mask, fill_value=BITMASK_ALLOW_ALL, is_token_axis=True)
    masked_packed_dense = np.asarray(
        apply_packed_allow_mask_jax(logits_packed, packed_dense_mask, np.arange(plan.t_b, dtype=np.int32), v)
    )
    masked_orig = np.asarray(apply_packed_allow_mask_jax(logits_orig, comp_mask, comp_rows, v))
    np.testing.assert_array_equal(unpack_rows_by_plan(plan, masked_packed_dense, is_token_axis=True), masked_orig)

    # Compact PackedAllowMask remapped to packed Graph 1 token slots + Graph 2 accept parity
    packed_row_idx = remap_token_indices_by_plan(plan, comp_rows)
    masked_packed_compact = np.asarray(apply_packed_allow_mask_jax(logits_packed, comp_mask, packed_row_idx, v))
    np.testing.assert_array_equal(unpack_rows_by_plan(plan, masked_packed_compact, is_token_axis=True), masked_orig)

    draft = rng.integers(0, v, size=(b, p), dtype=np.int32)
    cap = np.array([2, 1, 2], dtype=np.int32)
    samp = SamplingParams.greedy(b)
    acc_orig, al_orig, _ = verify_and_accept_jax(
        logits_orig, draft, None, samp,
        allow_mask=PackedAllowMask(comp_mask, comp_rows, cap, v), vocab_size=v, spec_cap=cap,
    )
    # Reorder masked packed tokens per-rank into (s_b * (p+1), v) for uniform Graph 2 verification
    g2_logits_in = np.zeros((plan.s_b * (p + 1), v), dtype=np.float32)
    for ds in range(plan.s_b):
        if plan.valid_seq_mask[ds]:
            r = ds // plan.s_loc
            c0 = int(plan.packed_cu_q_lens[ds]) - int(plan.packed_cu_q_lens[r * plan.s_loc])
            g2_logits_in[ds * (p + 1) : (ds + 1) * (p + 1)] = masked_packed_compact[r * plan.t_loc + c0 : r * plan.t_loc + c0 + p + 1]
    samp_p = SamplingParams(
        do_sample=pack_rows_by_plan(plan, samp.do_sample, fill_value=False),
        temperature=pack_rows_by_plan(plan, samp.temperature, fill_value=1.0),
        top_k=pack_rows_by_plan(plan, samp.top_k, fill_value=0),
        top_p=pack_rows_by_plan(plan, samp.top_p, fill_value=1.0),
        prng_seed=pack_rows_by_plan(plan, samp.prng_seed, fill_value=0),
        force_accept=pack_rows_by_plan(plan, samp.force_accept, fill_value=False),
    )
    cap_p = pack_rows_by_plan(plan, cap, fill_value=0)
    acc_p, al_p, _ = verify_and_accept_jax(
        g2_logits_in, pack_rows_by_plan(plan, draft, fill_value=0), None, samp_p,
        vocab_size=v, spec_cap=cap_p,
    )
    np.testing.assert_array_equal(unpack_rows_by_plan(plan, np.asarray(al_p)), np.asarray(al_orig))
    np.testing.assert_array_equal(unpack_rows_by_plan(plan, np.asarray(acc_p)), np.asarray(acc_orig))


def test_bucket_selection_growth_and_overflow_errors() -> None:
    p = build_dp_pack_plan([], [], [], dp_size=2, seq_buckets=(2, 4, 8), min_seqs_per_rank=2)
    assert (p.s_b, p.t_b) == (4, 4)

    # token_buckets=None falls back to seq_buckets when growth is allowed
    p_grow = build_dp_pack_plan([0, 1], [3, 1], [5, 5], dp_size=2, seq_buckets=(2, 4, 8))
    assert (p_grow.s_b, p_grow.t_b, p_grow.t_loc) == (2, 8, 4)

    with pytest.raises(ValueError, match="allow_token_bucket_growth=False"):
        build_dp_pack_plan(
            [0, 1], [3, 1], [5, 5], dp_size=2, seq_buckets=(2, 4, 8), allow_token_bucket_growth=False
        )
    with pytest.raises(ValueError, match="exceeds max DP-aligned bucket"):
        build_dp_pack_plan([0, 0, 0], [1, 1, 1], [4, 4, 4], dp_size=2, seq_buckets=(2, 4))
    with pytest.raises(ValueError, match="exceeds max DP-aligned bucket"):
        build_dp_pack_plan([0, 1], [5, 1], [4, 4], dp_size=2, seq_buckets=(2, 4), token_buckets=(4, 8))
    with pytest.raises(ValueError, match="max_tokens_per_rank"):
        build_dp_pack_plan([0, 1], [5, 1], [4, 4], dp_size=2, seq_buckets=(2, 4), token_buckets=(8, 16), max_tokens_per_rank=4)
    with pytest.raises(ValueError, match="out of range"):
        build_dp_pack_plan([0, 2], [1, 1], [4, 4], dp_size=2, seq_buckets=(2, 4))


def test_verify_inferred_dp_ranks_pass_and_mismatch() -> None:
    # dp_size=2, pages_per_rank=10 => rank 0: [0..9], rank 1: [10..19]; page_size=16
    bt = [[1, 2, -1, 19], [10, 12, -1, -1]]
    assert verify_inferred_dp_ranks([0, 1], bt, [20, 20], [4, 1], page_size=16, dp_size=2, pages_per_rank=10) == (0, 1)
    assert verify_inferred_dp_ranks([0, 1], [[1, 2], [10, -1]], [32, 16], None, page_size=16, dp_size=2, pages_per_rank=10) == (0, 1)

    with pytest.raises(ValueError, match="maps to dp_rank=1 != explicit dp_rank=0"):
        verify_inferred_dp_ranks([0, 1], [[1, 11], [10, -1]], [20, 10], [2, 1], page_size=16, dp_size=2, pages_per_rank=10)
    with pytest.raises(ValueError, match="out of range"):
        verify_inferred_dp_ranks([0], [[25]], [4], [1], page_size=16, dp_size=2, pages_per_rank=10)


def test_lazy_jax_import_dp_batch_pack() -> None:
    gho_root = str(Path(__file__).resolve().parents[4])
    code = (
        "import sys\n"
        "from rtp_llm.tpu.worker.runtime.dp_batch_pack import build_dp_pack_plan, pack_rows_by_plan, unpack_rows_by_plan, verify_inferred_dp_ranks\n"
        "p = build_dp_pack_plan([1, 0], [2, 1], [4, 4], dp_size=2, seq_buckets=(2, 4), token_buckets=(4, 8))\n"
        "x = pack_rows_by_plan(p, [10, 20, 30], is_token_axis=True)\n"
        "assert unpack_rows_by_plan(p, x, is_token_axis=True).tolist() == [10, 20, 30]\n"
        "verify_inferred_dp_ranks([1, 0], [[8], [1]], [4, 4], [0, 0], 16, 2, 8)\n"
        "assert 'jax' not in sys.modules and 'jaxlib' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": gho_root}, check=True)
