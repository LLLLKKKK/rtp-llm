# -*- coding: utf-8 -*-
"""Compact unit tests for GLM-5.3 2-Graph wiring skeleton, ITpuTwoGraphModel adapter, and runner hooks."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from rtp_llm.tpu.worker.models.glm53.runner import Glm53Runner
from rtp_llm.tpu.worker.models.glm53.spec_2graph_ops import (
    Glm53TwoGraphWiringAdapter,
    build_fused_spec_graph2,
    build_multi_group_trunk_graph1,
    stack_layer_group_weights,
    stack_layer_kv_states,
    unstack_layer_kv_states,
)
from rtp_llm.tpu.worker.runtime.spec_2graph_contracts import (
    Graph1Output,
    Graph2Request,
    Graph2Result,
    ITpuTwoGraphModel,
    PackedAllowMask,
    SamplingParams,
    bitmask_word_count,
)


def _write_min_glm53_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 6,
                "first_k_dense_replace": 2,
                "hidden_size": 16,
                "intermediate_size": 32,
                "moe_intermediate_size": 16,
                "n_routed_experts": 4,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "vocab_size": 33,
                "q_lora_rank": 8,
                "kv_lora_rank": 16,
                "num_attention_heads": 4,
                "qk_nope_head_dim": 4,
                "qk_rope_head_dim": 4,
                "v_head_dim": 4,
                "index_n_heads": 2,
                "index_head_dim": 8,
                "index_topk_freq": 4,
                "num_nextn_predict_layers": 1,
                "quantization_config": {
                    "quant_method": "fp8",
                    "fmt": "e4m3",
                    "weight_block_size": [128, 128],
                    "activation_scheme": "dynamic",
                },
            }
        ),
        encoding="utf-8",
    )
    return root


def test_lazy_jax_import() -> None:
    gho_root = str(Path(__file__).resolve().parents[4])
    code = (
        "import sys, rtp_llm.tpu.worker.models.glm53.spec_2graph_ops\n"
        "assert 'jax' not in sys.modules and 'jaxlib' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": gho_root}, check=True)


def test_adapter_itpu_contract_shapes_and_reset() -> None:
    b, p, k, h, v = 2, 3, 2, 8, 33
    adapter = Glm53TwoGraphWiringAdapter(hidden_size=h, vocab_size=v, num_layers=2, propose_steps=k)
    assert ITpuTwoGraphModel in type(adapter).__mro__ and all(
        m in dir(adapter) for m in ("run_graph1_verify", "run_graph2_spec", "update_future_map", "on_async_reset")
    )

    g1 = adapter.run_graph1_verify({"token_ids": list(range(b * (p + 1))), "num_seqs": b, "propose_step": p})
    assert type(g1) is Graph1Output and adapter._g1.compile_count == 1
    assert g1.hidden_dev.shape == (b * (p + 1), h)
    assert g1.logits_dev.shape == (b * (p + 1), v)
    g1_again = adapter.run_graph1_verify({"token_ids": list(range(10, 10 + b * (p + 1))), "num_seqs": b, "propose_step": p})
    assert g1_again.hidden_dev.shape == (b * (p + 1), h) and adapter._g1.compile_count == 1

    req = Graph2Request(
        hidden_handle=1, logits_handle=2, draft_tokens=np.zeros((b, p), np.int32),
        sampling=SamplingParams.greedy(b), allow_mask=None, spec_cap=np.full((b,), p, np.int32),
        request_slots=(0, 3), draft_block_tables=np.zeros((b, 2), np.int32),
        draft_kv_lens=np.array([1, 2], np.int32), propose_steps=k,
    )
    g2 = adapter.run_graph2_spec(req, g1.hidden_dev, g1.logits_dev)
    assert type(g2) is Graph2Result
    assert g2.accepted_tokens.shape == (b, p + 1) and str(g2.accepted_tokens.dtype) == "int32"
    assert g2.accept_len.shape == (b,) and str(g2.accept_len.dtype) == "int32"
    assert g2.next_draft_tokens.shape == (b, k) and str(g2.next_draft_tokens.dtype) == "int32"

    adapter.update_future_map((1, 2), g2.accepted_tokens, g2.accept_len, g2.next_draft_tokens)
    adapter.on_async_reset()
    assert adapter._kv is None and adapter._dkv is None and adapter._fmap is None


def test_single_compile_graph1_and_graph2_wiring() -> None:
    import jax.numpy as jnp

    b, p, k, h, v, max_kv = 2, 2, 3, 4, 16, 10
    w_dense = stack_layer_group_weights([{"bias": jnp.full((h,), i + 1.0), "flag": True} for i in range(2)])
    w_moe = stack_layer_group_weights([{"scale": jnp.full((h,), 0.5), "flag": False} for _ in range(3)])
    kv_dense = stack_layer_kv_states([jnp.zeros((b, h), jnp.float32) for _ in range(2)])
    kv_moe = stack_layer_kv_states([jnp.zeros((b, h), jnp.float32) for _ in range(3)])

    g1_fn = build_multi_group_trunk_graph1(
        (lambda x, w, kv, _m: (x + w["bias"], kv + 1.0), lambda x, w, kv, _m: (x * w["scale"], kv + 2.0)),
        lambda x: x * 2.0,
        lambda x: jnp.broadcast_to(x[:, :1], (x.shape[0], v)),
    )
    for i in range(3):
        h_in = jnp.full((b * (p + 1), h), float(i + 1))
        h_out, logits, new_kvs = g1_fn(h_in, (w_dense, w_moe), (kv_dense, kv_moe), None)
    assert g1_fn._cache_size() == 1 and g1_fn.compile_count == 1 and g1_fn.trace_count == 1
    ref_h = ((h_in + 1.0 + 2.0) * (0.5 ** 3)) * 2.0
    assert np.allclose(h_out, ref_h, atol=1e-5)
    assert h_out.shape == (b * (p + 1), h) and logits.shape == (b * (p + 1), v)
    assert len(unstack_layer_kv_states(new_kvs[0])) == 2 and len(unstack_layer_kv_states(new_kvs[1])) == 3

    def _commit(tok, hid, kv, kvl):
        buf, kl = kv["buf"], kv["len"]
        return {"buf": buf.at[jnp.arange(b), kvl].set(tok[:, None].astype(jnp.float32) + hid), "len": kl + 1}

    def _prop(tok, hid, kv, kvl):
        nh = hid + 1.0
        return nh, {"buf": kv["buf"].at[jnp.arange(b), kvl].set(nh), "len": kv["len"] + 1}, kvl + 1

    g2_fn = build_fused_spec_graph2(
        lambda lgt, dt, *_a: (jnp.concatenate([dt, jnp.full((b, 1), 7, jnp.int32)], axis=1), jnp.array([2, 1], jnp.int32)),
        _commit, _prop, lambda nh: jnp.argmax(jnp.broadcast_to(nh[:, :1], (b, v)), axis=-1),
        propose_steps=k, future_map_update_fn=lambda fm, sl, acc, _al, nd: fm.at[sl].set(nd[:, 0]),
    )
    for i in range(3):
        dkv = {"buf": jnp.full((b, max_kv, h), -9.0), "len": jnp.array([1, 2], jnp.int32)}
        acc_t, acc_l, nxt, out_kv, out_fm = g2_fn(
            jnp.full((b * (p + 1), h), float(i + 1)), jnp.zeros((b * (p + 1), v), jnp.float32),
            np.array([[3, 4], [5, 6]], np.int32), dkv, np.array([1, 2], np.int32),
            prev_toks=np.array([9, 8], np.int32), fmap=jnp.zeros((8,), jnp.int32), slots=(1, 4),
        )
    assert g2_fn._cache_size() == 1 and g2_fn.compile_count == 1 and g2_fn.trace_count == 1
    np.testing.assert_array_equal(np.asarray(out_kv["len"]), np.array([1 + 2 + k, 2 + 1 + k], np.int32))
    assert np.all(np.asarray(out_kv["buf"])[0, 6:] == -9.0) and np.all(np.asarray(out_kv["buf"])[1, 6:] == -9.0)
    assert nxt.shape == (b, k) and int(out_fm[1]) == int(nxt[0, 0]) and int(out_fm[4]) == int(nxt[1, 0])


def test_allow_mask_and_spec_cap_passthrough() -> None:
    b, p, k, v = 2, 3, 2, 33
    adapter = Glm53TwoGraphWiringAdapter(hidden_size=4, vocab_size=v, num_layers=1, propose_steps=k)
    logits = np.full((b * (p + 1), v), -10.0, dtype=np.float32)
    draft = np.array([[5, 6, 7], [2, 3, 4]], dtype=np.int32)
    for bi in range(b):
        for off in range(p):
            logits[bi * (p + 1) + off, draft[bi, off]] = 10.0
        logits[bi * (p + 1) + p, 11] = 10.0
    logits[0, 1] = 5.0  # fallback allowed token for stream 0 offset 0
    hidden = np.zeros((b * (p + 1), 4), dtype=np.float32)

    req_full = Graph2Request(1, 2, draft, SamplingParams.greedy(b), None, np.array([3, 3], np.int32), (0, 1), np.zeros((b, 1), np.int32), np.zeros((b,), np.int32), k)
    res_full = adapter.run_graph2_spec(req_full, hidden, logits)
    np.testing.assert_array_equal(np.asarray(res_full.accept_len), np.array([4, 4], np.int32))

    adapter.on_async_reset()
    req_cap = Graph2Request(1, 2, draft, SamplingParams.greedy(b), None, np.array([1, 2], np.int32), (0, 1), np.zeros((b, 1), np.int32), np.zeros((b,), np.int32), k)
    res_cap = adapter.run_graph2_spec(req_cap, hidden, logits)
    np.testing.assert_array_equal(np.asarray(res_cap.accept_len), np.array([2, 3], np.int32))

    adapter.on_async_reset()
    words = np.full((1, bitmask_word_count(v)), -1, dtype=np.int32)
    words[0, 5 >> 5] &= ~(1 << (5 & 31))  # forbid token 5 on stream 0 offset 0
    mask = PackedAllowMask(packed_allow_mask=words, logits_row_indices=np.array([0], np.int32), spec_cap=np.array([3, 3], np.int32), vocab_size=v)
    req_mask = Graph2Request(1, 2, draft, SamplingParams.greedy(b), mask, mask.spec_cap, (0, 1), np.zeros((b, 1), np.int32), np.zeros((b,), np.int32), k)
    res_mask = adapter.run_graph2_spec(req_mask, hidden, logits)
    np.testing.assert_array_equal(np.asarray(res_mask.accept_len), np.array([1, 4], np.int32))
    assert int(res_mask.accepted_tokens[0, 0]) == 1 and adapter._g2_by_k[k]._cache_size() == 2
    res_mask2 = adapter.run_graph2_spec(req_mask, hidden, logits)
    assert adapter._g2_by_k[k]._cache_size() == 2 and np.array_equal(np.asarray(res_mask2.next_draft_tokens), np.asarray(res_mask.next_draft_tokens))


def test_glm53_runner_opt_in_2graph_hooks(tmp_path: Path) -> None:
    mdir = _write_min_glm53_dir(tmp_path / "glm53_min")

    disabled = Glm53Runner({"model_path": str(mdir), "num_blocks": 8})
    disabled.init_plan()
    assert disabled.state()["supports_2graph_spec"] is False
    with pytest.raises(RuntimeError, match="not enabled"):
        disabled.spec_accept_and_propose_submit({})
    with pytest.raises(RuntimeError, match="not enabled"):
        disabled.spec_accept_and_propose_fetch(1)

    enabled = Glm53Runner({"model_path": str(mdir), "num_blocks": 8, "enable_2graph_spec": True, "propose_steps": 2})
    enabled.init_plan()
    assert enabled.state()["supports_2graph_spec"] is True
    g1 = enabled._two_graph_coord.submit_graph1({"token_ids": [1, 2, 3], "num_seqs": 1, "propose_step": 2, "request_slots": [0]})
    g2 = enabled.spec_accept_and_propose_submit({
        "device_hidden_handle": g1["device_hidden_handle"],
        "device_logits_handle": g1["device_logits_handle"],
        "draft_tokens": [[1, 2]],
        "request_slots": [0],
        "draft_block_tables": [[0]],
        "draft_kv_lens": [1],
        "propose_steps": 2,
    })
    res = enabled.spec_accept_and_propose_fetch(g2["handle"])
    assert res["ready"] is True and res["accepted_tokens"].shape == (1, 3) and res["next_draft_tokens"].shape == (1, 2)
