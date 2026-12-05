# -*- coding: utf-8 -*-
"""CPU-JAX and static tests for GLM-5.3 prefill optimization flags and key fingerprints."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest

from rtp_llm.tpu.tests.worker.glm53_spmd_ckpt_helper import make_synth_glm53_ckpt, runner_cfg
from rtp_llm.tpu.worker.models.glm53.config import Glm53Geometry, Glm53SpmdPlan, resolve_glm53_spmd_plan
from rtp_llm.tpu.worker.models.glm53.prefill_opts import Glm53PrefillOpts, resolve_prefill_opts

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _make_plan(tmp_path: Path, **extra: object) -> Glm53SpmdPlan:
    ckpt = make_synth_glm53_ckpt(tmp_path / "ckpt_opts", form="mixed")
    cfg = runner_cfg(
        ckpt,
        prefill_parallel_mode="cp_ep",
        cp_size=4,
        ep_size=4,
        decode_parallel_mode="dp_ep",
        dp_size=4,
        prefill_token_buckets=[128, 256, 512, 1024, 2048, 4096, 8192],
        **extra,
    )
    return resolve_glm53_spmd_plan(cfg, Glm53Geometry(), visible_devices=4)


def test_defaults_inactive_and_empty_fingerprint(tmp_path: Path) -> None:
    opts = Glm53PrefillOpts()
    assert not opts.any_active()
    assert not opts.graph_any_active()
    assert opts.fingerprint() == ""
    assert opts.graph_fingerprint() == ""

    plan = _make_plan(tmp_path)
    resolved = resolve_prefill_opts({}, plan)
    assert resolved == opts
    assert not resolved.any_active()
    assert resolved.fingerprint() == ""


def test_strict_bool_and_invalid_cfg_raises(tmp_path: Path) -> None:
    plan = _make_plan(tmp_path)
    with pytest.raises(ValueError):
        resolve_prefill_opts({"glm53_prefill_cp_sc_kv_write": "maybe"}, plan)
    with pytest.raises(ValueError):
        resolve_prefill_opts({"glm53_prefill_cp_overlap": 2}, plan)
    with pytest.raises(ValueError):
        resolve_prefill_opts({"router_topk": "bogus"}, plan)
    with pytest.raises(ValueError):
        resolve_prefill_opts({"glm53_ep_ragged_headroom_div": 0}, plan)
    with pytest.raises(ValueError):
        resolve_prefill_opts({"glm53_ep_ragged_headroom_div": True}, plan)


def test_ladder_and_idx_block_validation(tmp_path: Path) -> None:
    plan = _make_plan(tmp_path)
    # Empty ok
    assert resolve_prefill_opts({"glm53_prefill_bucket_ladder": ()}, plan).bucket_ladder == ()
    # Valid 2*cp = 8 aligned ladder
    ok = resolve_prefill_opts({"glm53_prefill_bucket_ladder": [128, 192, 256, 512]}, plan)
    assert ok.bucket_ladder == (128, 192, 256, 512)
    assert ok.any_active()
    assert ok.fingerprint().startswith("pf_")

    # Non-monotonic / duplicate
    with pytest.raises(ValueError):
        resolve_prefill_opts({"glm53_prefill_bucket_ladder": [256, 128]}, plan)
    with pytest.raises(ValueError):
        resolve_prefill_opts({"glm53_prefill_bucket_ladder": [128, 128]}, plan)
    # Not divisible by 2 * cp (= 8 under zigzag)
    with pytest.raises(ValueError):
        resolve_prefill_opts({"glm53_prefill_bucket_ladder": [12, 16]}, plan)
    # Exceeds max legacy / q_chunk (8192)
    with pytest.raises(ValueError):
        resolve_prefill_opts({"glm53_prefill_bucket_ladder": [128, 16384]}, plan)
    # Invalid idx blocks
    with pytest.raises(ValueError):
        resolve_prefill_opts({"glm53_dsa_idx_kv_blocks": (0, 1, 1)}, plan)
    with pytest.raises(ValueError):
        resolve_prefill_opts({"glm53_dsa_idx_q_blocks": (16, 0, 16)}, plan)
    with pytest.raises(ValueError):
        resolve_prefill_opts({"glm53_dsa_idx_q_blocks": (3, 3, 3)}, plan)


def test_no_os_environ_and_loc_and_zero_get() -> None:
    glm53_dir = _REPO_ROOT / "rtp_llm" / "tpu" / "worker" / "models" / "glm53"
    extra_files = [
        _REPO_ROOT / "rtp_llm" / "tpu" / "worker" / "modules" / "moe" / "prefill_ep.py",
        _REPO_ROOT / "rtp_llm" / "tpu" / "worker" / "modules" / "mla" / "cp_kv.py",
        _REPO_ROOT / "rtp_llm" / "tpu" / "worker" / "modules" / "mla" / "tuning.py",
        _REPO_ROOT / "rtp_llm" / "tpu" / "worker" / "modules" / "base" / "head_ops.py",
    ]
    checked = sorted(glm53_dir.glob("*.py")) + extra_files
    for p in checked:
        text = p.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= 999, f"{p} has {len(lines)} > 999 LOC"
        assert "os.environ" not in text and "os.getenv" not in text, f"{p} touches os.environ/os.getenv"
        tree = ast.parse(text, filename=str(p))
        for node in ast.walk(tree):
            if p.parent == glm53_dir and p.name != "spec_2graph_ops.py" and type(node) is ast.Call and type(node.func) is ast.Attribute and node.func.attr == "get":
                raise AssertionError(f"forbidden .get() call in {p}:{node.lineno}")
            if p in extra_files:
                if type(node) is ast.Import:
                    for alias in node.names:
                        assert "worker.models" not in alias.name, f"forbidden worker.models import in {p}:{node.lineno}"
                elif type(node) is ast.ImportFrom and node.module is not None:
                    assert "worker.models" not in node.module, f"forbidden worker.models import in {p}:{node.lineno}"


def test_golden_default_compiled_keys_and_fingerprint_suffix(tmp_path: Path) -> None:
    ckpt = make_synth_glm53_ckpt(tmp_path / "ckpt_keys", form="mixed")
    script = f"""
import json
from pathlib import Path
from rtp_llm.tpu.tests.worker.glm53_spmd_ckpt_helper import runner_cfg
from rtp_llm.tpu.worker.models.glm53.runner import Glm53Runner
from rtp_llm.tpu.worker.models.glm53.prefill_opts import resolve_prefill_opts

base_cfg = runner_cfg(
    Path({str(ckpt)!r}),
    prefill_parallel_mode="cp_ep", cp_size=4, ep_size=4, tp_size=1,
    decode_parallel_mode="single", dp_size=1,
    prefill_token_buckets=[16, 32], decode_buckets=[1],
)
r0 = Glm53Runner(base_cfg)
r0.init()
r0._jax_trunk.warmup(phases=("prefill",))
keys0 = r0._jax_trunk.state()["compiled_keys"]
assert keys0, "expected non-empty compiled_keys"
for k in keys0:
    assert not any(type(x) is str and x.startswith("pf_") for x in k), f"unexpected pf_ suffix in default key {{k}}"

cand_cfg = dict(base_cfg, glm53_prefill_cp_sc_kv_write=True)
r1 = Glm53Runner(cand_cfg)
r1.init()
fp = resolve_prefill_opts(cand_cfg, r1._jax_trunk.plan).fingerprint()
assert fp.startswith("pf_")
r1._jax_trunk.warmup(phases=("prefill",))
keys1 = r1._jax_trunk.state()["compiled_keys"]
assert len(keys1) == len(keys0)
for k0, k1 in zip(keys0, keys1):
    assert k1[:-1] == k0 and k1[-1] == fp, f"mismatch {{k0}} vs {{k1}}"
"""
    env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT), XLA_FLAGS="--xla_force_host_platform_device_count=4")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
