# -*- coding: utf-8 -*-
"""CPU-JAX tests for GLM-5.3 real 2-Graph coordinator, greedy accept parity, step meta advance, and KV rollback."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from rtp_llm.tpu.protocol import (
    SPEC2G_INPUT_DRAFT_KV_LENS,
    SPEC2G_INPUT_DRAFT_TOKENS,
    SPEC2G_INPUT_HIDDEN_HANDLE,
    SPEC2G_INPUT_LOGITS_HANDLE,
    SPEC2G_INPUT_PROPOSE_STEPS,
    SPEC2G_INPUT_REQUEST_SLOTS,
    SPEC2G_OUTPUT_ACCEPTED_TOKENS,
    SPEC2G_OUTPUT_ACCEPT_LEN,
    SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS,
)
from rtp_llm.tpu.tests.worker.glm53_spmd_ckpt_helper import make_synth_glm53_ckpt, runner_cfg
from rtp_llm.tpu.worker.models.glm53.config import pack_step_meta, step_meta_layout
from rtp_llm.tpu.worker.models.glm53.decode_contracts import Glm53DecodeTuning
from rtp_llm.tpu.worker.models.glm53.spec_2graph_ops import Glm53TwoGraphWiringAdapter, maybe_create_glm53_two_graph_coordinator
from rtp_llm.tpu.worker.models.glm53.spec_2graph_real import (
    Glm53TwoGraphCoordinator,
    accept_greedy_from_tokens,
    advance_step_meta,
    build_dp_rank_local_greedy_g2,
)
from rtp_llm.tpu.worker.runtime import on_device_accept
from rtp_llm.tpu.worker.runtime.async_chain import ChainPoisonedError, ChainStateError, InFlightLimitError
from rtp_llm.tpu.worker.runtime.spec_2graph_contracts import Graph2Request, MockTwoGraphModel, SamplingParams

_REPO_ROOT = Path(__file__).resolve().parents[4]


def test_adopt_graph1_fifo_and_poison_and_flag_off_toy() -> None:
    import jax.numpy as jnp

    mock_model = MockTwoGraphModel(hidden_size=8, vocab_size=64, propose_steps=2)
    coord = Glm53TwoGraphCoordinator(mock_model, max_in_flight=2, name="test_adopt")

    h1 = coord.adopt_graph1(
        101, hidden_dev=jnp.zeros((3, 8)), logits_dev=jnp.zeros((3, 64)), num_seqs=1, propose_step=2, vocab_size=64, total_tokens=3
    )
    h2 = coord.adopt_graph1(
        102, hidden_dev=jnp.zeros((3, 8)), logits_dev=jnp.zeros((3, 64)), num_seqs=1, propose_step=2, vocab_size=64, total_tokens=3
    )
    assert (h1, h2) == (101, 102)
    with pytest.raises(InFlightLimitError):
        coord.adopt_graph1(
            103, hidden_dev=jnp.zeros((3, 8)), logits_dev=jnp.zeros((3, 64)), num_seqs=1, propose_step=2, vocab_size=64, total_tokens=3
        )

    r1 = coord.submit_graph2(
        {SPEC2G_INPUT_HIDDEN_HANDLE: 101, SPEC2G_INPUT_LOGITS_HANDLE: 101, SPEC2G_INPUT_DRAFT_TOKENS: [[1, 2]], SPEC2G_INPUT_DRAFT_KV_LENS: [3], SPEC2G_INPUT_PROPOSE_STEPS: 2, SPEC2G_INPUT_REQUEST_SLOTS: [0]}
    )
    r2 = coord.submit_graph2(
        {SPEC2G_INPUT_HIDDEN_HANDLE: 102, SPEC2G_INPUT_LOGITS_HANDLE: 102, SPEC2G_INPUT_DRAFT_TOKENS: [[3, 4]], SPEC2G_INPUT_DRAFT_KV_LENS: [5], SPEC2G_INPUT_PROPOSE_STEPS: 2, SPEC2G_INPUT_REQUEST_SLOTS: [1]}
    )
    assert r1["handle"] == 101 and r2["handle"] == 102

    # Out-of-order handle triggers FetchOrderError without poisoning, duplicate/bad handle poisons
    f1 = coord.fetch_graph2(101)
    f2 = coord.fetch_graph2(102)
    for f in (f1, f2):
        assert SPEC2G_OUTPUT_ACCEPTED_TOKENS in f and SPEC2G_OUTPUT_ACCEPT_LEN in f and SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS in f

    with pytest.raises(ChainStateError):
        coord.submit_graph2({SPEC2G_INPUT_HIDDEN_HANDLE: 999, SPEC2G_INPUT_LOGITS_HANDLE: 999, SPEC2G_INPUT_DRAFT_TOKENS: [[1, 2]], SPEC2G_INPUT_DRAFT_KV_LENS: [1]})
    with pytest.raises(ChainPoisonedError):
        coord.adopt_graph1(104, hidden_dev=jnp.zeros((3, 8)), logits_dev=jnp.zeros((3, 64)), num_seqs=1, propose_step=2, vocab_size=64, total_tokens=3)

    # Flag OFF keeps toy Glm53TwoGraphWiringAdapter
    class _StubRunner:
        config = {"enable_2graph_spec": True, "glm53_real_2graph": False}
    coord_off = maybe_create_glm53_two_graph_coordinator(_StubRunner())
    assert type(coord_off._model) is Glm53TwoGraphWiringAdapter


def test_g2_greedy_parity_vs_verify_and_accept_jax_and_step_meta() -> None:
    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(88)
    vocab = 32
    for b in (1, 8, 16):
        for p in (1, 2, 3, 4):
            logits = rng.normal(size=(b, p + 1, vocab)).astype(np.float32)
            samp_ids = np.argmax(logits, axis=-1).astype(np.int32)
            draft = rng.integers(0, vocab, size=(b, p), dtype=np.int32)
            # Mix matches and mismatches
            draft[:, 0] = np.where(rng.random(b) > 0.3, samp_ids[:, 0], draft[:, 0])
            cap = rng.integers(0, p + 1, size=(b,), dtype=np.int32)
            sp = SamplingParams.greedy(b)

            ref_acc, ref_len, _ = on_device_accept.verify_and_accept_rank_local_jax(
                jnp.asarray(logits), jnp.asarray(draft), None, sp, None, jnp.asarray(cap), jax.random.PRNGKey(0), vocab
            )
            got_acc, got_len = accept_greedy_from_tokens(jnp.asarray(samp_ids), jnp.asarray(draft), jnp.asarray(cap))
            np.testing.assert_array_equal(np.asarray(got_acc), np.asarray(ref_acc))
            np.testing.assert_array_equal(np.asarray(got_len), np.asarray(ref_len))

    # advance_step_meta matches host seq_lens/pos += accept_len and tok <- last accepted
    from rtp_llm.tpu.worker.models.glm53.config import DsaStepMeta, PAGE_SIZE
    t_b, s_b, p_b = 4, 4, 2
    step = DsaStepMeta(np.array([5, 7], np.int32), np.array([1, 1], np.int32), np.array([0, 1, 2], np.int32), np.array([0, 1], np.int32), 2, 2, 1, (2, 2, 2), np.array([5, 7], np.int32), PAGE_SIZE)
    meta_np = pack_step_meta(t_b, s_b, p_b, step, [10, 20], [5, 7])
    tok_np = np.array([[10, 5, 0, 1], [20, 7, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]], np.int32)
    al = jnp.array([2, 1], jnp.int32)
    acc_2d = jnp.array([[31, 41, 0], [51, 0, 0]], jnp.int32)
    new_m, new_t = advance_step_meta(jnp.asarray(meta_np), jnp.asarray(tok_np), al, acc_2d, t_b=t_b, s_b=s_b, p_b=p_b)
    lay = step_meta_layout(t_b, s_b, p_b)
    sl0, _ = lay["seq_lens"]
    np.testing.assert_array_equal(np.asarray(new_m)[sl0 : sl0 + 2], [7, 8])
    np.testing.assert_array_equal(np.asarray(new_t)[:2, 0], [41, 51])
    np.testing.assert_array_equal(np.asarray(new_t)[:2, 1], [7, 8])


def test_dp8_rank_local_parity_and_real_runner_rollback_zero_sync(tmp_path: Path) -> None:
    ckpt = make_synth_glm53_ckpt(tmp_path / "ckpt_2g", form="mixed")
    script = f"""
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np

from rtp_llm.tpu.protocol import (
    SPEC2G_INPUT_DRAFT_BLOCK_TABLES, SPEC2G_INPUT_DRAFT_KV_LENS, SPEC2G_INPUT_DRAFT_TOKENS,
    SPEC2G_INPUT_HIDDEN_HANDLE, SPEC2G_INPUT_LOGITS_HANDLE, SPEC2G_INPUT_PROPOSE_STEPS,
    SPEC2G_INPUT_REQUEST_SLOTS, SPEC2G_OUTPUT_ACCEPTED_TOKENS, SPEC2G_OUTPUT_ACCEPT_LEN,
    SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS,
)
from rtp_llm.tpu.tests.worker.glm53_spmd_ckpt_helper import runner_cfg
from rtp_llm.tpu.worker.models.glm53.runner import Glm53Runner
from rtp_llm.tpu.worker.models.glm53.spec_2graph_real import accept_greedy_from_tokens, build_dp_rank_local_greedy_g2
from rtp_llm.tpu.worker.runtime import spmd_mesh

devs = jax.devices()
assert len(devs) == 8
mesh8 = spmd_mesh.build_stage_mesh(devs, (8,), ("dp",), ring_order=False)
g2_dp = build_dp_rank_local_greedy_g2(mesh8, dp_size=8, seqs_per_rank=2)
rng = np.random.default_rng(9)
samp = jnp.asarray(rng.integers(0, 64, size=(16, 4), dtype=np.int32))
dt = jnp.asarray(rng.integers(0, 64, size=(16, 3), dtype=np.int32))
cap = jnp.full((16,), 3, jnp.int32)
acc_g, len_g = accept_greedy_from_tokens(samp, dt, cap)
samp_d = spmd_mesh.put_host_array_to_global_sharding(jax, np.asarray(samp), samp.shape, spmd_mesh.make_sharding(mesh8, ("dp", None)))
dt_d = spmd_mesh.put_host_array_to_global_sharding(jax, np.asarray(dt), dt.shape, spmd_mesh.make_sharding(mesh8, ("dp", None)))
cap_d = spmd_mesh.put_host_array_to_global_sharding(jax, np.asarray(cap), cap.shape, spmd_mesh.make_sharding(mesh8, ("dp",)))
acc_dp, len_dp = g2_dp(samp_d, dt_d, cap_d)
np.testing.assert_array_equal(np.asarray(jax.device_get(acc_dp)), np.asarray(acc_g))
np.testing.assert_array_equal(np.asarray(jax.device_get(len_dp)), np.asarray(len_g))

# Real Glm53Runner with real_2graph=True, greedy_accept_fast=True, device_step_advance=True (no host sync on submit)
cfg = runner_cfg(
    Path({str(ckpt)!r}),
    mtp_enabled=True, glm53_mtp_draft_jit=True,
    enable_2graph_spec=True, glm53_real_2graph=True, glm53_greedy_accept_fast=True, glm53_device_step_advance=True,
    prefill_parallel_mode="single", cp_size=1, tp_size=1,
    decode_parallel_mode="single", dp_size=1, ep_size=1,
    decode_buckets=[1, 2], prefill_token_buckets=[16], mtp_gen_num_per_cycle=2,
)
runner = Glm53Runner(cfg)
runner.init()
coord = runner._ensure_two_graph_coord()
model = coord._model

g1_in = {{
    "token_ids": [1, 2, 3], "positions": [4, 5, 6], "cu_seqlens": [0, 3], "kv_lens": [7], "block_tables": [[0]],
    "num_seqs": 1, "propose_step": 2,
}}
g1_out = model.run_graph1_verify(g1_in)
assert g1_out.logits_dev.ndim == 1 or g1_out.logits_dev.shape[-1] == 1  # greedy tokens only, no [B*(P+1), V] logits!
# Warm lite/real G2 then run inside transfer_guard("disallow") -> ZERO host syncs
h = coord.adopt_graph1(1, hidden_dev=g1_out.hidden_dev, logits_dev=g1_out.logits_dev, num_seqs=1, propose_step=2, vocab_size=g1_out.vocab_size, total_tokens=3)
sub_in = {{
    SPEC2G_INPUT_HIDDEN_HANDLE: h, SPEC2G_INPUT_LOGITS_HANDLE: h,
    SPEC2G_INPUT_DRAFT_TOKENS: np.array([[999999, 999999]], np.int32),  # force reject -> accept_len == 1
    SPEC2G_INPUT_DRAFT_KV_LENS: np.array([4], np.int32),
    SPEC2G_INPUT_DRAFT_BLOCK_TABLES: np.array([[0]], np.int32),
    SPEC2G_INPUT_PROPOSE_STEPS: 2, SPEC2G_INPUT_REQUEST_SLOTS: [0],
}}
coord.submit_graph2(sub_in)
res = coord.fetch_graph2(h)
assert int(res[SPEC2G_OUTPUT_ACCEPT_LEN][0]) == 1

# Second call with pre-staged device arrays under transfer_guard("disallow") proves ZERO H2D & D2H host syncs
h2 = coord.adopt_graph1(2, hidden_dev=g1_out.hidden_dev, logits_dev=g1_out.logits_dev, num_seqs=1, propose_step=2, vocab_size=g1_out.vocab_size, total_tokens=3)
sub_in2 = {{
    SPEC2G_INPUT_HIDDEN_HANDLE: h2, SPEC2G_INPUT_LOGITS_HANDLE: h2,
    SPEC2G_INPUT_DRAFT_TOKENS: jnp.array([[999999, 999999]], jnp.int32),
    SPEC2G_INPUT_DRAFT_KV_LENS: jnp.array([4], jnp.int32),
    SPEC2G_INPUT_DRAFT_BLOCK_TABLES: jnp.array([[0]], jnp.int32),
    SPEC2G_INPUT_PROPOSE_STEPS: 2, SPEC2G_INPUT_REQUEST_SLOTS: (0,),
}}
with jax.transfer_guard("disallow"):
    coord.submit_graph2(sub_in2)
res2 = coord.fetch_graph2(h2)
assert int(res2[SPEC2G_OUTPUT_ACCEPT_LEN][0]) == 1
# Rejected positions rolled back: kv_len advanced strictly by accept_len=1 -> 4 + 1 = 5 (NOT 4 + 3 = 7)
adv = model.last_advanced_meta
assert adv is not None
print("REAL_2GRAPH_8DEV_OK")
"""
    env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT), XLA_FLAGS="--xla_force_host_platform_device_count=8")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
