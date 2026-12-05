# -*- coding: utf-8 -*-
"""Stage 1 end-to-end Phase 2 wiring tests connecting on_device_accept + spec_2graph + glm53 spec_2graph_ops."""
from __future__ import annotations

import numpy as np

from rtp_llm.tpu.worker.models.glm53.spec_2graph_ops import Glm53TwoGraphWiringAdapter
from rtp_llm.tpu.worker.runtime.on_device_accept import verify_and_accept_jax
from rtp_llm.tpu.worker.runtime.spec_2graph import TwoGraphSpecCoordinator
from rtp_llm.tpu.worker.runtime.spec_2graph_contracts import (
    PackedAllowMask,
    SamplingParams,
    bitmask_word_count,
)


def _accept_bridge(
    target_logits, draft_tokens, sampling_tuple, packed_mask, row_indices, spec_cap, prng_key, vocab_size, draft_probs
):
    sampling = SamplingParams(*sampling_tuple)
    allow_mask = PackedAllowMask(packed_mask, row_indices, spec_cap, int(vocab_size)) if packed_mask is not None else None
    accepted, accept_len, _ = verify_and_accept_jax(
        target_logits, draft_tokens, draft_probs, sampling, allow_mask=allow_mask,
        prng_key=prng_key, vocab_size=int(vocab_size), spec_cap=spec_cap,
    )
    return accepted, accept_len


def _make_wired_coordinator(*, hidden_size: int = 4, vocab_size: int = 33, propose_step: int = 2, max_in_flight: int = 2):
    def _lm_head(h):
        import jax.numpy as jnp

        base = jnp.full((h.shape[0], vocab_size), -10.0, jnp.float32)
        return base.at[:, 3].set(10.0).at[:, 4].set(10.0).at[:, 5].set(4.0)

    adapter = Glm53TwoGraphWiringAdapter(
        hidden_size=hidden_size, vocab_size=vocab_size, num_layers=2, propose_steps=propose_step,
        lm_head_fn=_lm_head, accept_fn=_accept_bridge, future_map_capacity=16,
    )
    return TwoGraphSpecCoordinator(adapter, max_in_flight=max_in_flight), adapter


def test_e2e_2deep_fifo_overlap_with_real_accept_and_single_compile() -> None:
    b, p, v = 2, 2, 33
    coord, adapter = _make_wired_coordinator(vocab_size=v, propose_step=p, max_in_flight=2)
    sampling = {"do_sample": [False, True], "temperature": [0.0, 0.7], "top_k": [0, 4], "top_p": [1.0, 0.9], "prng_seed": [0, 77], "force_accept": [False, False]}

    g1_a = coord.submit_graph1({"token_ids": [1, 2, 3, 4, 5, 6], "num_seqs": b, "propose_step": p, "request_slots": [0, 2]})
    g2_a = coord.submit_graph2({
        "device_hidden_handle": g1_a["device_hidden_handle"], "device_logits_handle": g1_a["device_logits_handle"],
        "draft_tokens": [[3, 3], [4, 4]], "sampling_params": sampling, "request_slots": [0, 2],
        "draft_block_tables": [[0], [1]], "draft_kv_lens": [2, 3], "propose_steps": p,
    })
    assert g2_a["future_map_updated"] is True

    # Overlap round 2 Graph 1 before fetching round 1 (max_in_flight == 2)
    g1_b = coord.submit_graph1({"token_ids": [6, 5, 4, 3, 2, 1], "num_seqs": b, "propose_step": p, "request_slots": [0, 2]})
    assert coord.stats()["in_flight"] == 2
    res_a = coord.fetch_graph2(g1_a["handle"])
    g2_b = coord.submit_graph2({
        "device_hidden_handle": g1_b["device_hidden_handle"], "device_logits_handle": g1_b["device_logits_handle"],
        "draft_tokens": [[3, 3], [4, 4]], "sampling_params": sampling, "request_slots": [0, 2],
        "draft_block_tables": [[0], [1]], "draft_kv_lens": [4, 5], "propose_steps": p,
    })
    res_b = coord.fetch_graph2(g2_b["handle"])

    assert res_a["ready"] is True and "hidden_states" not in res_a and "logits" not in res_a
    assert coord.stats()["hidden_d2h_count"] == 0
    assert res_a["accepted_tokens"].shape == (b, p + 1) and res_a["next_draft_tokens"].shape == (b, p)
    assert res_b["accept_len"].dtype == np.int32 and coord.stats()["max_observed_in_flight"] == 2
    assert adapter._g1.compile_count == 1 and adapter._g2_by_k[p].compile_count == 1


def test_e2e_xgrammar_packed_mask_and_reset_recovery() -> None:
    b, p, v = 1, 2, 33
    coord, adapter = _make_wired_coordinator(vocab_size=v, propose_step=p, max_in_flight=2)
    words = np.full((1, bitmask_word_count(v)), -1, dtype=np.int32)
    for forbid in (3, 4):
        words[0, forbid >> 5] &= ~(1 << (forbid & 31))

    g1 = coord.submit_graph1({"token_ids": [1, 2, 3], "num_seqs": b, "propose_step": p, "request_slots": [1]})
    g2 = coord.submit_graph2({
        "device_hidden_handle": g1["device_hidden_handle"], "device_logits_handle": g1["device_logits_handle"],
        "draft_tokens": [[3, 3]], "sampling_params": SamplingParams.greedy(b),
        "packed_allow_mask": words, "logits_row_indices": [0], "spec_cap": [2], "vocab_size": v,
        "request_slots": [1], "draft_block_tables": [[0]], "draft_kv_lens": [2], "propose_steps": p,
    })
    out = coord.fetch_graph2(g2["handle"])
    assert int(out["accept_len"][0]) == 1 and int(out["accepted_tokens"][0, 0]) == 5

    coord.reset()
    assert adapter._kv is None and adapter._dkv is None and coord.stats()["in_flight"] == 0
    g1_after = coord.submit_graph1({"token_ids": [7, 8, 9], "num_seqs": b, "propose_step": p, "request_slots": [1]})
    g2_after = coord.submit_graph2({
        "device_hidden_handle": g1_after["device_hidden_handle"], "device_logits_handle": g1_after["device_logits_handle"],
        "draft_tokens": [[3, 3]], "sampling_params": SamplingParams.greedy(b),
        "request_slots": [1], "draft_block_tables": [[0]], "draft_kv_lens": [2], "propose_steps": p,
    })
    out_after = coord.fetch_graph2(g2_after["handle"])
    assert int(out_after["accept_len"][0]) == 3 and adapter._g2_by_k[p].compile_count == 2
