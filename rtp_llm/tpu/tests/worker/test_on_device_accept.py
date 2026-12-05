# -*- coding: utf-8 -*-
"""Unit tests for TPU 2-Graph on-device JAX allow-mask and rejection sampling."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np

from rtp_llm.tpu.worker.runtime.on_device_accept import (
    apply_packed_allow_mask_jax,
    filter_logits_to_probs_jax,
    register_jax_pytrees,
    rejection_sample_jax,
    verify_and_accept_jax,
)
from rtp_llm.tpu.worker.runtime.spec_2graph_contracts import (
    BITMASK_ALLOW_ALL,
    PackedAllowMask,
    SamplingParams,
    bitmask_word_count,
)


def _numpy_apply_packed_mask(logits: np.ndarray, mask: np.ndarray | None, row_indices: np.ndarray | None, vocab_size: int) -> np.ndarray:
    out = logits.copy()
    if mask is not None and mask.shape[0] > 0:
        r_idx = np.arange(mask.shape[0], dtype=np.int32) if row_indices is None else row_indices
        for c_row, l_row in enumerate(r_idx):
            if 0 <= int(l_row) < out.shape[0]:
                for tok in range(vocab_size):
                    word = np.uint32(mask[c_row, tok >> 5])
                    if ((word >> np.uint32(tok & 31)) & np.uint32(1)) == 0:
                        out[int(l_row), tok] = -np.inf
    if out.shape[1] > vocab_size:
        out[:, vocab_size:] = -np.inf
    return out


def _numpy_dflash_probs(logits: np.ndarray, temp: float, top_k: int, top_p: float, vocab_size: int) -> np.ndarray:
    scores = logits.astype(np.float32).copy()
    if scores.shape[-1] > vocab_size:
        scores[..., vocab_size:] = -np.inf
    t = temp if (np.isfinite(temp) and temp > 0.0) else 1.0
    t = max(float(t), 1.0e-6)
    scores = scores / np.float32(t)
    k = int(top_k) if 0 < int(top_k) < vocab_size else 0
    p = float(top_p) if (np.isfinite(top_p) and 0.0 < top_p <= 1.0) else 1.0
    out = np.zeros_like(scores, dtype=np.float32)
    for row in range(scores.shape[0]):
        sc = scores[row]
        idx = None
        if k > 0:
            order = np.argsort(-sc, kind="stable")[:k]
            sc = sc[order]
            idx = order
        ex = np.exp(sc - np.max(sc))
        probs = (ex / np.sum(ex)).astype(np.float32)
        if p < 1.0:
            s_ord = np.argsort(-probs, kind="stable")
            sp = probs[s_ord]
            keep = (np.cumsum(sp) - sp) < np.float32(p)
            keep[0] = True
            sp = sp * keep
            probs = np.zeros_like(probs)
            probs[s_ord] = sp / np.sum(sp)
        if idx is not None:
            out[row, idx] = probs
        else:
            out[row] = probs
    return out


def test_lazy_import_zero_top_level_jax() -> None:
    gho_root = str(Path(__file__).resolve().parents[4])
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, rtp_llm.tpu.worker.runtime.on_device_accept\nassert 'jax' not in sys.modules\n"],
        env={"PYTHONPATH": gho_root}, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_apply_packed_allow_mask_bit_exact_and_oob_boundaries() -> None:
    import jax.numpy as jnp

    rng = np.random.default_rng(17)
    num_rows, vocab_size, v_pad = 6, 73, 96
    words = bitmask_word_count(vocab_size)
    assert words == 3

    logits = rng.normal(size=(num_rows, v_pad)).astype(np.float32)
    # Row 0: bit 0 only, bit 31 only (0x80000000 sign bit!), tail bits + unused bit 73 set
    # Row 1: BITMASK_ALLOW_ALL (-1) across all words; Row 2: extra intersection; Row 3: OOB guard
    sign_bit_i32 = np.int32(-2147483648)
    mask = np.array([
        [np.int32(1), sign_bit_i32, np.int32((1 << 8) | (1 << 12))],
        [BITMASK_ALLOW_ALL, BITMASK_ALLOW_ALL, BITMASK_ALLOW_ALL],
        [np.int32(1 | (1 << 5)), BITMASK_ALLOW_ALL, np.int32(1 << 8)],
        [0, 0, 0], [0, 0, 0],
    ], dtype=np.int32)
    row_indices = np.array([4, 1, 4, -1, 99], dtype=np.int32)

    got = np.asarray(apply_packed_allow_mask_jax(logits, mask, row_indices, vocab_size))
    expected = _numpy_apply_packed_mask(logits, mask, row_indices, vocab_size)
    np.testing.assert_array_equal(got, expected)

    # Check bit 0 & bit 31 & boundary 72 allowed on row 4; bit 5 intersected out; >= 73 masked.
    assert np.isfinite(got[4, 0]) and np.isneginf(got[4, 5])
    assert np.isfinite(got[4, 63]) and np.isneginf(got[4, 62])  # word 1 bit 31 -> tok 63
    assert np.isfinite(got[4, 72]) and np.all(np.isneginf(got[4, vocab_size:]))
    assert np.all(np.isfinite(got[1, :vocab_size])) and np.all(np.isneginf(got[1, vocab_size:]))
    assert np.all(np.isfinite(got[0, :vocab_size])) and np.all(np.isneginf(got[0, vocab_size:]))  # unreferenced

    # packed_allow_mask=None and empty R=0 mask still mask padded columns and preserve dtype.
    logits_bf16 = jnp.asarray(logits, dtype=jnp.bfloat16)
    masked_none = apply_packed_allow_mask_jax(logits_bf16, None, None, vocab_size)
    assert masked_none.dtype == jnp.bfloat16
    assert np.all(np.isneginf(np.asarray(masked_none, dtype=np.float32)[:, vocab_size:]))
    masked_empty = apply_packed_allow_mask_jax(logits, np.zeros((0, words), np.int32), np.zeros((0,), np.int32), vocab_size)
    np.testing.assert_array_equal(np.asarray(masked_empty), _numpy_apply_packed_mask(logits, None, None, vocab_size))


def test_greedy_acceptance_spec_cap_grammar_mask_and_zero_tail() -> None:
    batch, p_step, vocab_size, v_pad = 4, 3, 40, 48
    logits = np.full((batch, p_step + 1, v_pad), -10.0, dtype=np.float32)
    drafts = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=np.int32)

    # Row 0: mismatch at step 0 (target=20) -> accept_len=1
    logits[0, 0, 20] = 5.0
    # Row 1: match step 0, mismatch step 1 -> accept_len=2
    logits[1, 0, 4] = 5.0
    logits[1, 1, 21] = 5.0
    # Row 2: match steps 0..2, bonus token 22 at step 3 -> accept_len=4
    for s, tok in enumerate((7, 8, 9, 22)):
        logits[2, s, tok] = 5.0
    # Row 3: all drafts match, but spec_cap=1 caps accept_len=2 with target argmax at slot 1
    for s, tok in enumerate((10, 11, 12, 23)):
        logits[3, s, tok] = 5.0
    logits[3, 1, 25] = 4.0  # runner-up allowed token if 11 gets masked below
    # Also put huge value in padded tail on row 0 to ensure >= vocab_size is never picked
    logits[0, 0, 45] = 999.0

    # Grammar mask forbids token 11 on row 3 step 1 (global row 3*4+1 = 13) -> forces 25
    words = bitmask_word_count(vocab_size)
    row_mask = np.full((1, words), BITMASK_ALLOW_ALL, dtype=np.int32)
    row_mask[0, 0] &= ~np.int32(1 << 11)
    allow = PackedAllowMask(
        packed_allow_mask=row_mask,
        logits_row_indices=np.array([3 * (p_step + 1) + 1], dtype=np.int32),
        spec_cap=np.array([p_step, p_step, p_step, 1], dtype=np.int32),
        vocab_size=vocab_size,
    )
    tokens, acc_len, bonus_probs = verify_and_accept_jax(
        logits.reshape(-1, v_pad), drafts, None, SamplingParams.greedy(batch), allow, None, vocab_size,
        return_bonus_probs=True,
    )
    tok_np, len_np = np.asarray(tokens), np.asarray(acc_len)
    np.testing.assert_array_equal(len_np, [1, 2, 4, 2])
    np.testing.assert_array_equal(tok_np[0], [20, 0, 0, 0])
    np.testing.assert_array_equal(tok_np[1], [4, 21, 0, 0])
    np.testing.assert_array_equal(tok_np[2], [7, 8, 9, 22])
    np.testing.assert_array_equal(tok_np[3], [10, 25, 0, 0])
    assert bonus_probs is not None and float(np.asarray(bonus_probs)[3, 25]) == 1.0

    # Also test cap=0 forces accept_len=1 and picks target[0].
    tokens_c0, len_c0, _ = rejection_sample_jax(logits[:1], drafts[:1], None, SamplingParams.greedy(1), np.array([0], np.int32), None, vocab_size)
    assert int(len_c0[0]) == 1 and np.array_equal(np.asarray(tokens_c0[0]), [20, 0, 0, 0])


def test_filter_logits_to_probs_parity_and_sanitization() -> None:
    rng = np.random.default_rng(99)
    vocab_size, v_pad = 19, 24
    logits = rng.normal(scale=2.0, size=(5, vocab_size)).astype(np.float32)
    padded_logits = np.concatenate([logits, np.full((5, v_pad - vocab_size), 50.0, dtype=np.float32)], axis=1)

    for temp, top_k, top_p in [
        (0.7, 5, 0.85),
        (1e-9, 0, 1.0),       # temperature clamped to 1e-6
        (0.0, -3, 1.5),       # invalid temp/top_k/top_p sanitized -> 1.0 / disabled
        (float("nan"), 0, float("nan")),
        (0.9, 64, 0.6),       # top_k >= vocab_size disabled, nucleus crossing token kept
    ]:
        got = np.asarray(filter_logits_to_probs_jax(padded_logits, temp, top_k, top_p, vocab_size=vocab_size))
        ref = _numpy_dflash_probs(padded_logits, temp, top_k, top_p, vocab_size)
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
        assert np.all(got[:, vocab_size:] == 0.0)

    # Batched dynamic array params across mixed rows
    temps = np.array([0.8, 0.0, float("inf"), 1.2, 0.5], dtype=np.float32)
    top_ks = np.array([4, 0, -1, 6, 3], dtype=np.int32)
    top_ps = np.array([0.75, 1.0, 0.0, 0.9, 2.0], dtype=np.float32)
    got_batch = np.asarray(filter_logits_to_probs_jax(padded_logits, temps, top_ks, top_ps, vocab_size=vocab_size))
    for i in range(5):
        ref_i = _numpy_dflash_probs(padded_logits[i : i + 1], float(temps[i]), int(top_ks[i]), float(top_ps[i]), vocab_size)
        np.testing.assert_allclose(got_batch[i : i + 1], ref_i, rtol=1e-5, atol=1e-6)


def test_stochastic_rejection_residual_force_accept_and_single_jit_compile() -> None:
    import jax
    import jax.numpy as jnp

    register_jax_pytrees()
    vocab_size, v_pad, p_step = 6, 8, 2

    # 1) Point-mass draft_probs=None: accept p[d]==1, reject p[d]==0 (grammar forbidden)
    logits = np.full((2, p_step + 1, v_pad), -30.0, dtype=np.float32)
    logits[0, 0, 2] = 20.0  # p[2] == 1.0 -> accept
    logits[0, 1, 3] = 20.0  # draft=1 has p[1]==0 -> reject & resample 3
    logits[1, 0, 4] = 5.0
    logits[1, 0, 5] = 5.0   # draft=0 rejected, resampled from {4, 5}
    drafts = np.array([[2, 1], [0, 1]], dtype=np.int32)
    sp = SamplingParams(
        do_sample=np.array([True, True]), temperature=np.array([1.0, 1.0], np.float32),
        top_k=np.array([0, 0], np.int32), top_p=np.array([1.0, 1.0], np.float32),
        prng_seed=np.array([11, 22], np.uint32), force_accept=np.array([False, False]),
    )
    toks1, len1, bp1 = rejection_sample_jax(logits, drafts, None, sp, None, jax.random.PRNGKey(5), vocab_size, return_bonus_probs=True)
    toks2, len2, _ = rejection_sample_jax(logits, drafts, None, sp, None, jax.random.PRNGKey(5), vocab_size)
    toks_diff, _, _ = rejection_sample_jax(logits, drafts, None, sp, None, jax.random.PRNGKey(1234), vocab_size)
    np.testing.assert_array_equal(np.asarray(toks1), np.asarray(toks2))
    np.testing.assert_array_equal(np.asarray(len1), np.asarray(len2))
    assert toks_diff.shape == toks1.shape and int(toks_diff[1, 0]) in (4, 5)
    assert np.array_equal(np.asarray(toks1)[0], [2, 3, 0]) and int(len1[0]) == 2
    assert int(toks1[1, 0]) in (4, 5) and int(len1[1]) == 1
    assert np.allclose(np.asarray(bp1)[1, 4:6], [0.5, 0.5], atol=1e-5)

    # 2) Explicit draft_probs: q==0 -> reject, residual max(0, p-q), and fallback when p==q
    t_logits = np.log(np.array([
        [[0.2, 0.5, 0.3, 0.0, 0.0, 0.0], [0.1, 0.1, 0.8, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0, 0.0]],
        [[0.4, 0.6, 0.0, 0.0, 0.0, 0.0], [0.2, 0.8, 0.0, 0.0, 0.0, 0.0], [0.3, 0.7, 0.0, 0.0, 0.0, 0.0]],
    ], dtype=np.float32) + 1e-12)
    d_probs = np.array([
        [[0.0, 0.5, 0.5, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0, 0.0]],  # row 0 step 0: q[0]==0 -> reject!
        [[0.4, 0.6, 0.0, 0.0, 0.0, 0.0], [0.2, 0.8, 0.0, 0.0, 0.0, 0.0]],  # row 1: exact match p==q -> accept all
    ], dtype=np.float32)
    _, len_q, bp_q = rejection_sample_jax(
        t_logits, np.array([[0, 1], [1, 0]], np.int32), d_probs[:, :, :vocab_size], sp, None, jax.random.PRNGKey(9), vocab_size, return_bonus_probs=True
    )
    assert int(len_q[0]) == 1 and int(len_q[1]) == 3
    np.testing.assert_allclose(np.asarray(bp_q)[0, :3], [1.0, 0.0, 0.0], atol=1e-5)
    # Residual sum <= 1e-12 fallback to p_at when q >= p everywhere on a rejected step
    t_fb = np.log(np.array([[[1e-4, 1.0 - 1e-4, 0.0], [0.5, 0.5, 0.0]]], dtype=np.float32) + 1e-12)
    q_fb = np.array([[[0.5, 1.0, 0.0]]], dtype=np.float32)
    sp_fb = SamplingParams(np.array([True]), np.array([1.0], np.float32), np.array([0], np.int32), np.array([1.0], np.float32), np.array([7], np.uint32), np.array([False]))
    _, l_fb, bp_fb = rejection_sample_jax(t_fb, np.array([[0]], np.int32), q_fb, sp_fb, None, jax.random.PRNGKey(0), 3, return_bonus_probs=True)
    assert int(l_fb[0]) == 1
    np.testing.assert_allclose(np.asarray(bp_fb)[0, :2], [1e-4, 1.0 - 1e-4], atol=1e-5)

    # 3) force_accept honors spec_cap under active grammar mask + single-compile jax.jit check
    trace_count = 0

    @jax.jit
    def _jitted_verify(l_arr, d_arr, s_params, mask_obj, key):
        nonlocal trace_count
        trace_count += 1
        return verify_and_accept_jax(l_arr, d_arr, None, s_params, mask_obj, key, vocab_size)

    sp_force = SamplingParams(
        do_sample=jnp.array([True, True]), temperature=jnp.array([1.0, 1.0], jnp.float32),
        top_k=jnp.array([0, 0], jnp.int32), top_p=jnp.array([1.0, 1.0], jnp.float32),
        prng_seed=jnp.array([1, 2], jnp.uint32), force_accept=jnp.array([True, True]),
    )
    mask_obj = PackedAllowMask(
        packed_allow_mask=jnp.array([[1 << 5]], jnp.int32),  # row 1*3+1=4 allows ONLY token 5
        logits_row_indices=jnp.array([4], jnp.int32),
        spec_cap=jnp.array([p_step, 1], jnp.int32),
        vocab_size=vocab_size,
    )
    for seed in (101, 102, 103):
        t_out, l_out, _ = _jitted_verify(jnp.asarray(logits), jnp.asarray(drafts), sp_force, mask_obj, jax.random.PRNGKey(seed))
    assert trace_count == 1
    assert np.array_equal(np.asarray(l_out), [3, 2])
    assert int(t_out[1, 0]) == 0 and int(t_out[1, 1]) == 5 and int(t_out[1, 2]) == 0
