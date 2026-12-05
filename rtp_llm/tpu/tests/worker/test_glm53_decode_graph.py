# -*- coding: utf-8 -*-
"""CPU-JAX tests for GLM-5.3 composed decode megagraph parity, compile count, and cold fallback."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from rtp_llm.tpu.tests.worker.glm53_spmd_ckpt_helper import make_synth_glm53_ckpt

_REPO_ROOT = Path(__file__).resolve().parents[4]


def test_megagraph_equals_run_groups_and_compile_count_and_cold_fallback(tmp_path: Path) -> None:
    ckpt = make_synth_glm53_ckpt(tmp_path / "ckpt_mg", form="mixed")
    script = f"""
import json
from pathlib import Path
import jax
import numpy as np
import pytest

from rtp_llm.tpu.tests.worker.glm53_spmd_ckpt_helper import runner_cfg
from rtp_llm.tpu.worker.core.prefill_contract import ZeroRecompileGuard
from rtp_llm.tpu.worker.models.glm53.config import DsaStepMeta, PAGE_SIZE
from rtp_llm.tpu.worker.models.glm53.runner import Glm53Runner

base = runner_cfg(
    Path({str(ckpt)!r}),
    hack_layer_num=4,
    prefill_parallel_mode="single", cp_size=1, tp_size=1,
    decode_parallel_mode="dp_ep", kv_pool_layout="page_sharded", dp_size=4, ep_size=4,
    decode_buckets=[4], prefill_token_buckets=[16],
    kv_groups={{"mla_kv": 16, "indexer_kv": 16}},
)
r_ref = Glm53Runner(dict(base, glm53_decode_megagraph=False))
r_ref.init()
r_ref._jax_trunk.warmup(phases=("decode",))

r_mg = Glm53Runner(dict(base, glm53_decode_megagraph=True))
r_mg.init()
r_mg._jax_trunk.warmup(phases=("decode",))

# Assert flag OFF creates no megagraph executables and flag ON compiles once per key
lex_ref_keys = r_ref._jax_trunk.layer_exec.compiled_keys()
lex_mg_keys = r_mg._jax_trunk.layer_exec.compiled_keys()
assert not any(type(k) is tuple and k[0] == "megagraph" for k in lex_ref_keys)
mg_key = ("decode", 4, 4, 16, False, False)
assert r_mg._jax_trunk._megagraph.has_key(mg_key)
assert r_mg._jax_trunk._megagraph.compile_count(mg_key) == 1
assert ("megagraph", *mg_key) in lex_mg_keys

# Cold key raises without fallback_fn and executes fallback_fn cleanly when supplied
cold_key = ("decode", 99, 99, 16, False, False)
with pytest.raises(KeyError):
    r_mg._jax_trunk._megagraph.run(cold_key, (None, None), (), (), None, None)
assert r_mg._jax_trunk._megagraph.run(cold_key, (None, None), (), (), None, None, fallback_fn=lambda: (("fb", None), ())) == (("fb", None), ())

# Run 2 decode steps with donated KV pools under zero-recompile check -> exact bit equality
step1 = DsaStepMeta(np.array([1, 1, 1, 1], np.int32), np.array([1, 1, 1, 1], np.int32), np.array([0, 1, 2, 3, 4], np.int32), np.array([0, 4, 8, 12], np.int32), 4, 4, 1, (4, 4, 4), np.array([1, 1, 1, 1], np.int32), PAGE_SIZE)
step2 = DsaStepMeta(np.array([2, 2, 2, 2], np.int32), np.array([1, 1, 1, 1], np.int32), np.array([0, 1, 2, 3, 4], np.int32), np.array([0, 4, 8, 12], np.int32), 4, 4, 1, (4, 4, 4), np.array([2, 2, 2, 2], np.int32), PAGE_SIZE)

for s_idx, (toks, pos, st) in enumerate((([10, 11, 12, 13], [0, 0, 0, 0], step1), ([20, 21, 22, 23], [1, 1, 1, 1], step2))):
    h_ref, _, _, p_ref = r_ref._jax_trunk.forward_device(toks, pos, st, mode="decode")
    c_before = len(r_mg._jax_trunk.layer_exec.compiled_keys())
    h_mg, _, _, p_mg = r_mg._jax_trunk.forward_device(toks, pos, st, mode="decode")
    assert len(r_mg._jax_trunk.layer_exec.compiled_keys()) == c_before, "unexpected runtime compile during megagraph step"
    np.testing.assert_array_equal(np.asarray(jax.device_get(h_mg)), np.asarray(jax.device_get(h_ref)))
    np.testing.assert_array_equal(np.asarray(jax.device_get(p_mg)), np.asarray(jax.device_get(p_ref)))

# Compare final KV pools across both paths
for lid in r_ref._jax_trunk._backbone:
    mn0, mr0 = r_ref.kv_pools.mla_pair(lid)
    mn1, mr1 = r_mg.kv_pools.mla_pair(lid)
    np.testing.assert_array_equal(np.asarray(jax.device_get(mn1)), np.asarray(jax.device_get(mn0)))
    np.testing.assert_array_equal(np.asarray(jax.device_get(mr1)), np.asarray(jax.device_get(mr0)))
print("MEGAGRAPH_OK")
"""
    env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT), XLA_FLAGS="--xla_force_host_platform_device_count=4")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
