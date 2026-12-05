# -*- coding: utf-8 -*-
"""Unit tests for Qwen3-Next/3.8 prefill FLOP/HBM accounting, HLO collective audit, and ICI bench."""

from __future__ import annotations

import json
import math
import os
import sys

import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from rtp_llm.tpu.tests.worker import bench_ici_collectives  # noqa: E402
from rtp_llm.tpu.tests.worker._hlo_collectives import COLLECTIVE_KEYS, count_collectives, count_collectives_detailed  # noqa: E402
from rtp_llm.tpu.worker.bench.contracts import HARDWARE_SPECS, MODEL_FLOP_PRESETS, ModelFlopSpec, PerfWorkloadSpec  # noqa: E402
from rtp_llm.tpu.worker.bench.metrics import compute_utilization_summary, estimate_step_flops, estimate_step_hbm_bytes  # noqa: E402
from rtp_llm.tpu.worker.bench.qwen38_roofline import (  # noqa: E402
    qwen38_flop_spec_from_config,
    qwen38_prefill_flop_spec,
)


def test_qwen38_preset_and_attn_span_cap_flops_and_hbm() -> None:
    preset = MODEL_FLOP_PRESETS["qwen38"]
    assert math.isclose(preset.active_params_b, 6.10, rel_tol=1e-4)
    assert preset.num_layers == 12
    assert preset.hidden_size == 2560
    assert preset.num_q_heads == 24
    assert preset.num_kv_heads == 2
    assert preset.head_dim == 256
    assert preset.attn_span_cap == 2048
    assert preset.prefill_weight_bytes_override == pytest.approx(1.24e11)

    # S <= cap uses dense S/2 average visible keys; S > cap uses cap * (1 - cap / (2*S)).
    dense_4k = qwen38_prefill_flop_spec(precision="fp8")
    wl_4k = PerfWorkloadSpec(name="q38-4k", runner="qwen38", phase="prefill", batch_size=1, prompt_len=4096, model_name="qwen38")
    wl_16k = PerfWorkloadSpec(name="q38-16k", runner="qwen38", phase="prefill", batch_size=1, prompt_len=16384, model_name="qwen38")
    fl_4k = estimate_step_flops(wl_4k, dense_4k)
    fl_16k = estimate_step_flops(wl_16k, dense_4k)
    expected_4k = 2.0 * 6.10e9 * 4096 + 4.0 * 12 * 24 * 256 * 4096 * (2048.0 * (1.0 - 2048.0 / 8192.0))
    expected_16k = 2.0 * 6.10e9 * 16384 + 4.0 * 12 * 24 * 256 * 16384 * (2048.0 * (1.0 - 2048.0 / 32768.0))
    assert fl_4k == pytest.approx(expected_4k, rel=1e-6)
    assert fl_16k == pytest.approx(expected_16k, rel=1e-6)

    # With attn_span_cap=0, reverts to exact dense causal S/2 formula.
    uncapped = ModelFlopSpec(
        model_name="qwen38_uncapped",
        active_params_b=6.10,
        total_params_b=125.4,
        num_layers=12,
        hidden_size=2560,
        num_q_heads=24,
        num_kv_heads=2,
        head_dim=256,
        kv_bytes_per_token_per_layer=2048.0,
        weight_bytes_per_param=1.0,
        precision="fp8",
        attn_span_cap=0,
    )
    expected_dense_16k = 2.0 * 6.10e9 * 16384 + 4.0 * 12 * 24 * 256 * 16384 * (16384 / 2.0)
    assert estimate_step_flops(wl_16k, uncapped) == pytest.approx(expected_dense_16k, rel=1e-9)

    # Prefill weight override overrides active weight bytes in HBM estimation.
    hbm_4k = estimate_step_hbm_bytes(wl_4k, dense_4k)
    assert hbm_4k == pytest.approx(1.24e11 + dense_4k.kv_bytes_per_token * 4096, rel=1e-6)


def test_qwen38_flop_spec_from_reference_config() -> None:
    ref_path = os.path.join(_ROOT, "rtp_llm", "models", "qwen4_exp", "test", "reference", "config.json")
    with open(ref_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    spec = qwen38_flop_spec_from_config(cfg, phase="prefill")
    tcfg = cfg["text_config"]
    assert spec.hidden_size == int(tcfg["hidden_size"])
    assert spec.num_layers == 12
    assert spec.num_q_heads == int(tcfg["num_attention_heads"])
    assert spec.head_dim == int(tcfg["head_dim"])
    assert spec.active_params_b > 0.0 and spec.total_params_b >= spec.active_params_b
    # Scale num_hidden_layers down by 2x -> scales linearly.
    half_cfg = dict(tcfg)
    half_cfg["num_hidden_layers"] = int(tcfg["num_hidden_layers"]) // 2
    half_spec = qwen38_flop_spec_from_config(half_cfg, phase="prefill")
    assert half_spec.num_layers == 6
    assert half_spec.active_params_b < spec.active_params_b


def test_num_chips_mfu_accounting_difference() -> None:
    wl_8 = PerfWorkloadSpec(name="m8", runner="qwen38", phase="prefill", batch_size=1, prompt_len=4096, model_name="qwen38", num_chips=8)
    wl_16 = PerfWorkloadSpec(name="m16", runner="qwen38", phase="prefill", batch_size=1, prompt_len=4096, model_name="qwen38", num_chips=16)
    hw = HARDWARE_SPECS["tpu7x"]
    u8 = compute_utilization_summary(wl_8, MODEL_FLOP_PRESETS["qwen38"], hw, 10.0, 8)
    u16 = compute_utilization_summary(wl_16, MODEL_FLOP_PRESETS["qwen38"], hw, 10.0, 8)
    assert u8.mfu_pct == pytest.approx(2.0 * u16.mfu_pct, rel=1e-6)


def test_hlo_collectives_parser_synthetic_and_cpu_jax() -> None:
    sample_hlo = "\n".join(
        [
            "ENTRY main {",
            "  %p0 = f32[1,16]{1,0} parameter(0), metadata={op_name=\"skip_all-gather_in_metadata\"}",
            "  %ag.1 = bf16[8,16]{1,0} all-gather(%p0), dimensions={0}",
            "  %rs-start = (f32[8,16]{1,0}, f32[1,16]{1,0}) reduce-scatter-start(%ag.1), dimensions={0}",
            "  %rs-done = f32[1,16]{1,0} reduce-scatter-done(%rs-start)",
            "  %ar.1 = f32[1,16]{1,0} all-reduce(%rs-done)",
            "  %cp.1 = f8e4m3fn[4,8]{1,0} collective-permute(%ar.1)",
            "  %a2a.1 = (bf16[2,8]{1,0}, bf16[2,8]{1,0}) all-to-all(%cp.1, %cp.1)",
            "  %ra2a.1 = bf16[4,8]{1,0} ragged-all-to-all(%cp.1)",
            "}",
        ]
    )
    counts = count_collectives(sample_hlo)
    assert tuple(counts.keys()) == COLLECTIVE_KEYS
    assert counts["all-gather"] == (1, 8 * 16 * 2)
    assert counts["reduce-scatter"] == (1, 1 * 16 * 4)
    assert counts["all-reduce"] == (1, 1 * 16 * 4)
    assert counts["collective-permute"] == (1, 4 * 8 * 1)
    assert counts["all-to-all"] == (2, 4 * 8 * 2 + 4 * 8 * 2)
    detailed = count_collectives_detailed(sample_hlo)
    assert detailed["ragged-all-to-all"] == (1, 4 * 8 * 2)

    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.runtime.spmd_mesh import shard_map_compat

    if len(jax.devices()) < 4:
        pytest.skip("needs >= 4 host CPU devices")
    mesh = Mesh(jax.devices()[:4], ("x",))
    sh = NamedSharding(mesh, P("x", None))

    def _fn(x):
        y = lax.all_gather(x, "x", axis=0, tiled=True)
        z = lax.psum_scatter(y, "x", scatter_dimension=0, tiled=True)
        w = lax.psum(z, "x")
        return lax.ppermute(w, "x", [(0, 1), (1, 2), (2, 3), (3, 0)])

    compiled = jax.jit(shard_map_compat(jax, _fn, mesh=mesh, in_specs=sh.spec, out_specs=sh.spec), in_shardings=sh, out_shardings=sh)
    x = jax.device_put(jnp.ones((4, 8), dtype=jnp.float32), sh)
    hlo_text = compiled.lower(x).compile().as_text()
    real_counts = count_collectives(hlo_text)
    assert real_counts["all-gather"][0] >= 1 and real_counts["all-gather"][1] >= 4 * 8 * 4
    assert real_counts["reduce-scatter"][0] >= 1
    assert real_counts["all-reduce"][0] >= 1
    assert real_counts["collective-permute"][0] >= 1


def test_bench_ici_collectives_dry_run_and_probe(tmp_path) -> None:
    out_path = os.path.join(str(tmp_path), "ici.json")
    rc = bench_ici_collectives.main(
        [
            "--devices",
            "8",
            "--sizes-mb",
            "4,16",
            "--collectives",
            "all_gather,psum_scatter,psum",
            "--dry-run",
            "--mock-ranks",
            "2",
            "--ici-probe",
            "--output-json",
            out_path,
        ]
    )
    assert rc == 0
    with open(out_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    assert data["schema"] == "jax_perf_v1"
    assert len(data["ici_collectives"]) == 6
    assert data["topology_probe"]["dry_run"] is True
    for row in data["ici_collectives"]:
        assert row["bw_eff_gb_s"] > 0.0 and row["algo_bytes"] > 0.0
