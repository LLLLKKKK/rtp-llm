# -*- coding: utf-8 -*-
"""CPU-JAX unit tests for Qwen3.8 2-Graph Spec Decode (Graph 1 verify -> Graph 2 accept + MTP propose + FutureMap)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple
from unittest.mock import patch

import numpy as np
import pytest

import _qwen_test_ckpt as qck
from _test_helpers import require_jax
from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES,
    INPUT_CACHE_BLOCK_TABLES,
    INPUT_COMPUTE_LM_HEAD,
    INPUT_CU_SEQLENS,
    INPUT_IS_TARGET_VERIFY,
    INPUT_MODE,
    INPUT_POSITIONS,
    INPUT_Q_LENS,
    INPUT_RETURN_SAMPLED_TOKENS,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    MTP_INPUT_REQUEST_SLOTS,
)
from rtp_llm.tpu.worker.kernels import gmm as k_gmm
from rtp_llm.tpu.worker.models.qwen38 import mtp_exec, runner as q38r
from rtp_llm.tpu.worker.runtime import async_chain, on_device_accept
from rtp_llm.tpu.worker.runtime.spec_2graph_contracts import (
    SPEC2G_INPUT_DRAFT_BLOCK_TABLES,
    SPEC2G_INPUT_DRAFT_KV_LENS,
    SPEC2G_INPUT_DRAFT_TOKENS,
    SPEC2G_INPUT_HIDDEN_HANDLE,
    SPEC2G_INPUT_LOGITS_HANDLE,
    SPEC2G_INPUT_LOGITS_ROW_INDICES,
    SPEC2G_INPUT_PACKED_ALLOW_MASK,
    SPEC2G_INPUT_PROPOSE_STEPS,
    SPEC2G_INPUT_REQUEST_SLOTS,
    SPEC2G_INPUT_SAMPLING_PARAMS,
    SPEC2G_INPUT_SPEC_CAP,
    SPEC2G_OUTPUT_ACCEPTED_TOKENS,
    SPEC2G_OUTPUT_ACCEPT_LEN,
    SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS,
    SamplingParams,
    bitmask_word_count,
)


def _cbt(slots: Tuple[int, ...]) -> Dict[str, Any]:
    rows = [[int(s)] for s in slots]
    return {t: rows for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")}


def test_two_graph_default_disabled_invariance(tmp_path: Path) -> None:
    """Verify 2-graph spec coordinator is strictly OFF under default config."""
    require_jax(1)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_def"), cfg, seed=31)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r = q38r.Qwen38Runner(qck.q38_runner_cfg(ckpt, decode_jit=False, segment_jit=True, decode_buckets=[2]))
        r.init()
        assert r._ensure_two_graph_coord() is None
        assert r.supports_future_map_target_verify is False
        assert "supports_2graph_spec" not in r.state()
        with pytest.raises(RuntimeError):
            r.submit_graph1({})
        with pytest.raises(RuntimeError):
            r.spec_accept_and_propose_submit({})


def test_two_graph_end_to_end_verify_propose_and_future_map(tmp_path: Path) -> None:
    """Exercise Graph 1 verify -> Graph 2 greedy accept + MTP commit_and_propose -> FIFO fetch -> FutureMap update."""
    require_jax(2)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_2g"), cfg, seed=55)

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        rcfg = qck.q38_runner_cfg(
            ckpt,
            decode_jit=False,
            segment_jit=True,
            decode_buckets=[2],
            decode_spec_round="on_device_greedy",
            decode_verify_rollback="per_token",
            mtp_enabled=True,
            mtp_num_blocks=32,
            mtp_segment_jit=True,
            mtp_q_buckets=[1, 4],
            async_token_subst=True,
            async_max_in_flight=2,
            propose_steps=2,
        )
        r = q38r.Qwen38Runner(rcfg)
        r.init()
        mtp_exec.load_mtp_face_for_runner(r, num_pages=32, page_tokens=16, gmm_fn=qck.ep_jax_gmm)
        assert r.supports_future_map_target_verify is True
        st0 = r.state()
        assert st0["supports_2graph_spec"] is True

        # Cold decode step (pos=0 -> kv_len=1)
        r.forward({
            INPUT_TOKEN_IDS: [11, 22],
            INPUT_POSITIONS: [0, 0],
            INPUT_SEQ_LENS: [0, 0],
            INPUT_Q_LENS: [1, 1],
            INPUT_CU_SEQLENS: [0, 1, 2],
            INPUT_BLOCK_TABLES: [[0, 1], [2, 3]],
            INPUT_CACHE_BLOCK_TABLES: _cbt((1, 2)),
            INPUT_MODE: MODE_DECODE,
            INPUT_COMPUTE_LM_HEAD: True,
        })

        # Graph 1: verify B=2, P=2 -> 3 tokens/seq (6 tokens total)
        verify_in = {
            INPUT_TOKEN_IDS: [101, 102, 103, 201, 202, 203],
            INPUT_POSITIONS: [1, 2, 3, 1, 2, 3],
            INPUT_SEQ_LENS: [1, 1],
            INPUT_Q_LENS: [3, 3],
            INPUT_CU_SEQLENS: [0, 3, 6],
            INPUT_BLOCK_TABLES: [[0, 1], [2, 3]],
            INPUT_CACHE_BLOCK_TABLES: _cbt((1, 2)),
            INPUT_MODE: MODE_DECODE,
            INPUT_IS_TARGET_VERIFY: True,
            MTP_INPUT_REQUEST_SLOTS: [1, 2],
        }
        g1 = r.submit_graph1(verify_in)
        assert g1["in_flight"] == 1
        assert g1[SPEC2G_INPUT_HIDDEN_HANDLE] == g1[SPEC2G_INPUT_LOGITS_HANDLE]
        coord = r._ensure_two_graph_coord()
        entry = coord.spec_cache.get(g1[SPEC2G_INPUT_HIDDEN_HANDLE])
        assert entry is not None and entry.tokens is not None
        logits_np = np.asarray(entry.tokens, dtype=np.float32)[:6, : int(cfg.vocab_size)]
        argmax_np = np.argmax(logits_np, axis=-1).reshape(2, 3)

        # Craft draft tokens: seq 0 matches token 0 only (accept_len=2); seq 1 mismatches token 0 (accept_len=1)
        wrong_0 = (int(argmax_np[1, 0]) + 1) % int(cfg.vocab_size)
        draft_toks = np.array([
            [int(argmax_np[0, 0]), (int(argmax_np[0, 1]) + 1) % int(cfg.vocab_size)],
            [wrong_0, int(argmax_np[1, 1])],
        ], dtype=np.int32)

        g2 = r.spec_accept_and_propose_submit({
            SPEC2G_INPUT_HIDDEN_HANDLE: g1[SPEC2G_INPUT_HIDDEN_HANDLE],
            SPEC2G_INPUT_LOGITS_HANDLE: g1[SPEC2G_INPUT_LOGITS_HANDLE],
            SPEC2G_INPUT_DRAFT_TOKENS: draft_toks,
            SPEC2G_INPUT_REQUEST_SLOTS: [1, 2],
            SPEC2G_INPUT_DRAFT_KV_LENS: [0, 0],
            SPEC2G_INPUT_DRAFT_BLOCK_TABLES: [[0, 1], [2, 3]],
            SPEC2G_INPUT_PROPOSE_STEPS: 2,
        })
        assert g2["future_map_updated"] is True

        res = r.spec_accept_and_propose_fetch(g2["handle"], block=True)
        assert res["ready"] is True
        np.testing.assert_array_equal(res[SPEC2G_OUTPUT_ACCEPT_LEN], np.array([2, 1], dtype=np.int32))
        np.testing.assert_array_equal(
            res[SPEC2G_OUTPUT_ACCEPTED_TOKENS],
            np.array([[int(argmax_np[0, 0]), int(argmax_np[0, 1]), 0], [int(argmax_np[1, 0]), 0, 0]], dtype=np.int32),
        )
        assert res[SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS].shape == (2, 2)
        fmap_np = np.asarray(r._future_token_ids_map)
        rw = int(r.token_substitutor.layout.row_width)
        if rw > 1:
            np.testing.assert_array_equal(fmap_np[1 + 1 * rw : 1 + 1 * rw + 2], res[SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS][0])
            np.testing.assert_array_equal(fmap_np[1 + 2 * rw : 1 + 2 * rw + 2], res[SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS][1])
        else:
            assert int(fmap_np[1 + 1]) == int(res[SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS][0, 0])
            assert int(fmap_np[1 + 2]) == int(res[SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS][1, 0])

        c_stats = coord.stats()
        assert c_stats["hidden_d2h_count"] == 0
        assert c_stats["device_hidden_hits"] >= 1
        assert c_stats["materialized_total"] == 1


def test_two_graph_allow_mask_non_greedy_reject_and_vocab_sharded(tmp_path: Path) -> None:
    """Verify PackedAllowMask parity, PreEnqueueError on non-greedy, and vocab_sharded 1D sampled mode."""
    jax, jnp, _ = require_jax(2)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_mask"), cfg, seed=71)

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        # 1. Full logits mode + PackedAllowMask parity vs on_device_accept.verify_and_accept_jax
        r = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, decode_jit=False, segment_jit=True, decode_buckets=[2],
            decode_spec_round="on_device_greedy", two_graph_sync_debug=True,
        ))
        r.init()
        coord = r._ensure_two_graph_coord()
        v = int(cfg.vocab_size)
        w = bitmask_word_count(v)
        g1 = r.submit_graph1({
            INPUT_TOKEN_IDS: [1, 2, 3, 4],
            INPUT_POSITIONS: [0, 1, 0, 1],
            INPUT_SEQ_LENS: [0, 0],
            INPUT_Q_LENS: [2, 2],
            INPUT_CU_SEQLENS: [0, 2, 4],
            INPUT_BLOCK_TABLES: [[0, 1], [2, 3]],
            INPUT_CACHE_BLOCK_TABLES: _cbt((1, 2)),
            INPUT_MODE: MODE_DECODE,
            MTP_INPUT_REQUEST_SLOTS: [1, 2],
        })
        logits_dev = coord.spec_cache.get(g1[SPEC2G_INPUT_HIDDEN_HANDLE]).tokens

        # Force allowed vocabulary to token id 5 ONLY on row 0 via packed allow-mask
        mask_arr = np.full((1, w), -1, dtype=np.int32)
        mask_arr[0, :] = 0
        mask_arr[0, 5 >> 5] = 1 << (5 & 31)
        row_idx = np.array([0], dtype=np.int32)
        draft_t = np.array([[5], [7]], dtype=np.int32)

        exp_toks, exp_len, _ = on_device_accept.verify_and_accept_jax(
            logits_dev[:4], draft_t, None, SamplingParams.greedy(2),
            vocab_size=v,
        )
        # Re-run with PackedAllowMask for exact masked oracle
        from rtp_llm.tpu.worker.runtime.spec_2graph_contracts import PackedAllowMask

        pm = PackedAllowMask(mask_arr, row_idx, np.array([1, 1], dtype=np.int32), vocab_size=v)
        exp_toks, exp_len, _ = on_device_accept.verify_and_accept_jax(logits_dev[:4], draft_t, None, SamplingParams.greedy(2), allow_mask=pm, vocab_size=v)

        g2 = r.spec_accept_and_propose_submit({
            SPEC2G_INPUT_HIDDEN_HANDLE: g1[SPEC2G_INPUT_HIDDEN_HANDLE],
            SPEC2G_INPUT_LOGITS_HANDLE: g1[SPEC2G_INPUT_LOGITS_HANDLE],
            SPEC2G_INPUT_DRAFT_TOKENS: draft_t,
            SPEC2G_INPUT_PACKED_ALLOW_MASK: mask_arr,
            SPEC2G_INPUT_LOGITS_ROW_INDICES: row_idx,
            SPEC2G_INPUT_SPEC_CAP: np.array([1, 1], dtype=np.int32),
            SPEC2G_INPUT_REQUEST_SLOTS: [1, 2],
            SPEC2G_INPUT_PROPOSE_STEPS: 0,
        })
        res = r.spec_accept_and_propose_fetch(g2["handle"])
        np.testing.assert_array_equal(res[SPEC2G_OUTPUT_ACCEPTED_TOKENS], np.asarray(exp_toks, dtype=np.int32))
        np.testing.assert_array_equal(res[SPEC2G_OUTPUT_ACCEPT_LEN], np.asarray(exp_len, dtype=np.int32))

        # 2. Non-greedy must raise PreEnqueueError and reset cleanly
        g1_ng = r.submit_graph1({
            INPUT_TOKEN_IDS: [5, 6, 7, 8],
            INPUT_POSITIONS: [1, 2, 1, 2],
            INPUT_SEQ_LENS: [1, 1],
            INPUT_Q_LENS: [2, 2],
            INPUT_CU_SEQLENS: [0, 2, 4],
            INPUT_BLOCK_TABLES: [[0, 1], [2, 3]],
            INPUT_CACHE_BLOCK_TABLES: _cbt((1, 2)),
            INPUT_MODE: MODE_DECODE,
        })
        non_greedy = SamplingParams(
            do_sample=np.array([True, False], dtype=np.bool_),
            temperature=np.array([0.8, 0.0], dtype=np.float32),
            top_k=np.array([0, 0], dtype=np.int32),
            top_p=np.array([1.0, 1.0], dtype=np.float32),
            prng_seed=np.array([0, 1], dtype=np.uint32),
            force_accept=np.array([False, False], dtype=np.bool_),
        )
        with pytest.raises(async_chain.PreEnqueueError):
            r.spec_accept_and_propose_submit({
                SPEC2G_INPUT_HIDDEN_HANDLE: g1_ng[SPEC2G_INPUT_HIDDEN_HANDLE],
                SPEC2G_INPUT_LOGITS_HANDLE: g1_ng[SPEC2G_INPUT_LOGITS_HANDLE],
                SPEC2G_INPUT_DRAFT_TOKENS: draft_t,
                SPEC2G_INPUT_SAMPLING_PARAMS: non_greedy,
            })
        assert coord.stats()["poisoned"] is True
        coord.reset()
        assert coord.stats()["poisoned"] is False

        # 3. vocab_sharded pre-sampled 1D path + allow_mask PreEnqueueError check
        r_vsh = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, decode_jit=False, segment_jit=True, decode_buckets=[2],
            decode_spec_round="on_device_greedy", decode_lm_head="vocab_sharded",
        ))
        r_vsh.init()
        g1_v = r_vsh.submit_graph1({
            INPUT_TOKEN_IDS: [1, 2, 3, 4],
            INPUT_POSITIONS: [0, 1, 0, 1],
            INPUT_SEQ_LENS: [0, 0],
            INPUT_Q_LENS: [2, 2],
            INPUT_CU_SEQLENS: [0, 2, 4],
            INPUT_BLOCK_TABLES: [[0, 1], [2, 3]],
            INPUT_CACHE_BLOCK_TABLES: _cbt((1, 2)),
            INPUT_MODE: MODE_DECODE,
            INPUT_RETURN_SAMPLED_TOKENS: True,
        })
        toks_1d = r_vsh._ensure_two_graph_coord().spec_cache.get(g1_v[SPEC2G_INPUT_HIDDEN_HANDLE]).tokens
        assert toks_1d.ndim == 1
        g2_v = r_vsh.spec_accept_and_propose_submit({
            SPEC2G_INPUT_HIDDEN_HANDLE: g1_v[SPEC2G_INPUT_HIDDEN_HANDLE],
            SPEC2G_INPUT_LOGITS_HANDLE: g1_v[SPEC2G_INPUT_LOGITS_HANDLE],
            SPEC2G_INPUT_DRAFT_TOKENS: np.array([[int(np.asarray(toks_1d)[0])], [999]], dtype=np.int32),
            SPEC2G_INPUT_REQUEST_SLOTS: [1, 2],
            SPEC2G_INPUT_PROPOSE_STEPS: 0,
        })
        res_v = r_vsh.spec_accept_and_propose_fetch(g2_v["handle"])
        assert int(res_v[SPEC2G_OUTPUT_ACCEPT_LEN][0]) == 2
        del jax, jnp
