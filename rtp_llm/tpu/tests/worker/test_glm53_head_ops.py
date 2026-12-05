# -*- coding: utf-8 -*-
"""CPU-JAX tests for GLM-5.3 vocab-sharded LM/draft heads, tie-breaking parity, FP8 head, and shim imports."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[4]


def test_sharded_argmax_tiebreak_fp8_gather_and_divisibility_8dev() -> None:
    script = """
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rtp_llm.tpu.worker.modules.base.head_ops import make_sharded_head
from rtp_llm.tpu.worker.runtime import spmd_mesh

devs = jax.devices()
assert len(devs) == 8
vocab, hidden, rows = 256, 32, 6
rng = np.random.default_rng(55)
w_np = rng.normal(scale=0.3, size=(vocab, hidden)).astype(np.float32)
# Force exact ties across distinct shard blocks (e.g. rank 1 idx 37 == rank 5 idx 165 -> lowest index 37 wins!)
w_np[165] = w_np[37]
w_np[200] = w_np[12]
h_np = rng.normal(scale=0.4, size=(rows, hidden)).astype(np.float32)
# Guarantee row 0 & row 1 hit forced tie pairs loudly
h_np[0] = w_np[37] * 5.0
h_np[1] = w_np[12] * 5.0
ref_logits = h_np @ w_np.T
ref_toks = np.argmax(ref_logits, axis=-1).astype(np.int32)
assert ref_toks[0] == 37 and ref_toks[1] == 12

for ep in (1, 2, 8):
    mesh = spmd_mesh.build_stage_mesh(devs[:ep], (ep,), ("ep",), ring_order=False) if ep > 1 else None
    ep_ax = "ep" if ep > 1 else None
    sh_bf16 = make_sharded_head(jnp.asarray(w_np), mesh, ep_ax, dtype="bf16")
    got_toks = np.asarray(jax.device_get(sh_bf16.greedy_tokens(jnp.asarray(h_np))))
    np.testing.assert_array_equal(got_toks, ref_toks)
    got_lg = np.asarray(jax.device_get(sh_bf16.logits(jnp.asarray(h_np))))
    np.testing.assert_allclose(got_lg, ref_logits, atol=1e-5, rtol=1e-5)

# Non-divisible vocab rejected strictly
mesh8 = spmd_mesh.build_stage_mesh(devs, (8,), ("ep",), ring_order=False)
with pytest.raises(ValueError, match="divisible by ep_size=8"):
    make_sharded_head(jnp.zeros((250, hidden), jnp.float32), mesh8, "ep", dtype="bf16")

# FP8 sharded head within tol & argmax agrees when top-2 margin exceeds tol
w_margin = rng.normal(scale=0.1, size=(vocab, hidden)).astype(np.float32)
h_margin = rng.normal(scale=0.2, size=(rows, hidden)).astype(np.float32)
for i in range(rows):
    w_margin[10 + i * 20] = h_margin[i] * 2.0  # clear margin
ref_m_lg = h_margin @ w_margin.T
ref_m_tok = np.argmax(ref_m_lg, axis=-1).astype(np.int32)

sh_fp8 = make_sharded_head(jnp.asarray(w_margin), mesh8, "ep", dtype="fp8")
got_fp8_tok = np.asarray(jax.device_get(sh_fp8.greedy_tokens(jnp.asarray(h_margin))))
got_fp8_lg = np.asarray(jax.device_get(sh_fp8.logits(jnp.asarray(h_margin))))
np.testing.assert_array_equal(got_fp8_tok, ref_m_tok)
np.testing.assert_allclose(got_fp8_lg, ref_m_lg, atol=0.15, rtol=0.1)
print("HEAD_OPS_8DEV_OK")
"""
    env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT), XLA_FLAGS="--xla_force_host_platform_device_count=8")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_mtp_draft_legacy_shim_imports() -> None:
    from rtp_llm.tpu.worker.models.glm53 import mtp_draft

    for sym in (
        "_greedy_sample_head_jax",
        "_head_logits_jax",
        "_head_w_pspec",
        "_draft_pspecs",
        "_hw_shard_info",
        "_make_greedy_head_fn",
        "_make_draft_logits_fn",
        "_draft_commit_layer",
        "_make_spmd_draft_step_fn",
        "_build_pad_h_fn",
        "_propose_loop",
        "_make_spmd_draft_propose_fn",
        "_make_spmd_round_fn",
    ):
        assert sym in dir(mtp_draft), f"missing shim export {sym} in mtp_draft.py"
