# -*- coding: utf-8 -*-
"""Unit tests for GLM-5.3 FLOP/roofline models, synthetic MTP driver, trace attribution, and CLI/reuse."""

from __future__ import annotations

import json
import os
import sys

import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from rtp_llm.tpu import protocol  # noqa: E402
from rtp_llm.tpu.worker.bench import cli as bench_cli  # noqa: E402
from rtp_llm.tpu.worker.bench.contracts import HARDWARE_SPECS, MODEL_FLOP_PRESETS, DistributedBenchSpec, PerfWorkloadSpec  # noqa: E402
from rtp_llm.tpu.worker.bench.glm53_flops import (  # noqa: E402
    Glm53DecodeRooflineSpec,
    Glm53ModelFlopSpecFactory,
    decode_bytes_per_chip,
    decode_floor_ms,
    dsa_effective_head_dim,
    full_indexer_layer_count,
    mtp_round_roofline,
    roofline as prefill_roofline,
)
from rtp_llm.tpu.worker.bench.glm53_spec_driver import Glm53SpecPerfDriver, expected_tokens_per_round  # noqa: E402
from rtp_llm.tpu.worker.bench.metrics import compute_utilization_summary, estimate_step_flops, estimate_step_hbm_bytes_per_chip  # noqa: E402
from rtp_llm.tpu.worker.bench.runner_adapters import ReusableRunnerTarget, RunnerPerfAdapter, RunnerSessionCache  # noqa: E402
from rtp_llm.tpu.worker.bench.runner_inputs import build_synthetic_runner_inputs  # noqa: E402
from rtp_llm.tpu.worker.bench.trace_attrib import attribute_events, attribute_trace_file  # noqa: E402


def test_glm53_prefill_flop_factory_and_roofline_tables() -> None:
    assert full_indexer_layer_count(78) == 21
    assert full_indexer_layer_count(19) == 7

    factory = Glm53ModelFlopSpecFactory()
    # O3 §1 exact formula totals (B=1, L=78):
    o3_table = {
        2048: 184.30,
        4096: 392.11,
        8192: 809.90,
        16384: 1654.10,
        32768: 3377.37,
    }
    for s_val, expected_tf in o3_table.items():
        spec = factory.for_prompt_len(s_val, num_layers=78)
        wl = PerfWorkloadSpec(name=f"glm-{s_val}", runner="glm53", phase="prefill", batch_size=1, prompt_len=s_val)
        tflop = estimate_step_flops(wl, spec) / 1e12
        assert tflop == pytest.approx(expected_tf, rel=0.002)

    # 19-layer check at S=4096
    spec_19 = factory.from_config({"num_hidden_layers": 19, "hidden_size": 6144}, phase="prefill", prompt_len=4096)
    wl_4k = PerfWorkloadSpec(name="glm19-4k", runner="glm53", phase="prefill", batch_size=1, prompt_len=4096)
    tflop_19 = estimate_step_flops(wl_4k, spec_19) / 1e12
    assert tflop_19 == pytest.approx(93.65, rel=0.005)
    assert dsa_effective_head_dim(2048) < dsa_effective_head_dim(8192) is False or dsa_effective_head_dim(8192) < dsa_effective_head_dim(2048)

    rf_4k = prefill_roofline("cp_ep", 4096, 8)
    assert rf_4k.step_tflop == pytest.approx(392.11, rel=0.002)
    assert rf_4k.compute_floor_ms == pytest.approx(392.11 / (8 * 2.307), rel=0.01)


def test_glm53_decode_bytes_per_chip_matches_o4_table() -> None:
    spec = Glm53DecodeRooflineSpec()
    b1_8 = decode_bytes_per_chip(spec, n_chips=8, bucket=1, q=1, kv_len=4096)
    b8_8 = decode_bytes_per_chip(spec, n_chips=8, bucket=8, q=1, kv_len=4096)
    b32_8 = decode_bytes_per_chip(spec, n_chips=8, bucket=32, q=1, kv_len=4096)
    b32_32k_8 = decode_bytes_per_chip(spec, n_chips=8, bucket=32, q=1, kv_len=32768)
    b128_8 = decode_bytes_per_chip(spec, n_chips=8, bucket=128, q=1, kv_len=4096)
    b16_16 = decode_bytes_per_chip(spec, n_chips=16, bucket=16, q=1, kv_len=4096)
    b32_q4_8 = decode_bytes_per_chip(spec, n_chips=8, bucket=32, q=4, kv_len=4096)

    # O4 §2.2 table values (within ±1%):
    assert b1_8["total_bytes"] == pytest.approx(20.6e9, rel=0.01)
    assert decode_floor_ms(b1_8["total_bytes"]) == pytest.approx(5.58, rel=0.02)
    assert b8_8["total_bytes"] == pytest.approx(29.9e9, rel=0.01)
    assert decode_floor_ms(b8_8["total_bytes"]) == pytest.approx(8.09, rel=0.02)
    assert b32_8["total_bytes"] == pytest.approx(50.2e9, rel=0.01)
    assert b32_32k_8["total_bytes"] == pytest.approx(50.8e9, rel=0.01)
    assert b128_8["total_bytes"] == pytest.approx(68.2e9, rel=0.01)
    assert b16_16["total_bytes"] == pytest.approx(28.67e9, rel=0.01)
    assert b32_q4_8["total_bytes"] == pytest.approx(68.2e9, rel=0.015)

    # Verify metrics.compute_utilization_summary uses DP+EP per-chip HBM accounting for glm53 decode.
    exact = MODEL_FLOP_PRESETS["glm53"]
    assert exact.active_params_b == pytest.approx(40.3, rel=1e-4)
    assert exact.head_dim == 544
    assert exact.kv_bytes_per_token_per_layer == pytest.approx(708.9, rel=1e-3)
    assert exact.weight_bytes_per_param == pytest.approx(0.77, rel=1e-3)
    wl = PerfWorkloadSpec(name="glm-d", runner="glm53", phase="decode", batch_size=32, prompt_len=1, kv_cache_len=4096, model_name="glm53", num_chips=8)
    per_chip = estimate_step_hbm_bytes_per_chip(wl, exact, 8)
    assert per_chip == pytest.approx(b32_8["total_bytes"], rel=0.02)
    u = compute_utilization_summary(wl, exact, HARDWARE_SPECS["tpu7x"], 20.0, 8)
    assert u.hbm_bw_util_pct == pytest.approx(100.0 * (per_chip / (3690.0 * 1e6)) / 20.0, rel=1e-3)

    mtp_rf = mtp_round_roofline(n_chips=8, bucket=16, mtp_k=3, accept_rate=0.7, kv_len=4096)
    assert mtp_rf["expected_tokens"] == pytest.approx(2.533, rel=1e-3)
    assert mtp_rf["round_floor_ms"] > 0.0 and mtp_rf["effective_tpot_floor_ms"] > 0.0


def test_async_depth_gt_in_flight_rejected() -> None:
    with pytest.raises(ValueError, match="async_max_in_flight"):
        PerfWorkloadSpec(
            name="bad-async",
            runner="glm53",
            phase="decode",
            batch_size=8,
            prompt_len=1,
            async_depth=3,
            runner_config={"async_max_in_flight": 2},
        ).validate()
    with pytest.raises(ValueError, match="two_graph_max_in_flight"):
        PerfWorkloadSpec(
            name="bad-2g",
            runner="glm53",
            phase="spec_2graph",
            batch_size=8,
            prompt_len=1,
            mtp_k=3,
            async_depth=3,
            runner_config={"two_graph_max_in_flight": 2},
        ).validate()
    with pytest.raises(ValueError, match="accept_rate"):
        PerfWorkloadSpec(name="bad-acc", runner="glm53", phase="mtp_round", batch_size=8, prompt_len=1, accept_rate=1.2).validate()


def test_spec_driver_accept_rate_sweep_and_two_graph() -> None:
    class _MockGlmRunner:
        def __init__(self, cfg) -> None:
            self.cfg = cfg
            self.calls = []
            self.page_size = 1024

        def init(self) -> None:
            self.calls.append("init")

        def close(self) -> None:
            self.calls.append("close")

        def forward(self, inputs):
            self.calls.append(("verify", inputs[protocol.INPUT_COMPUTE_LM_HEAD]))
            b = len(inputs[protocol.INPUT_SEQ_LENS])
            q = inputs[protocol.INPUT_Q_LENS][0]
            return {
                "sampled_tokens": [[10 + j for j in range(q)] for _ in range(b)],
                "aux_hidden_states": [[0.1] for _ in range(b * q)],
            }

        def mtp_round_dispatch(self, inputs):
            acc = inputs[protocol.MTP_INPUT_ACCEPTED_TOKENS]
            self.calls.append(("mtp_round", [len(r) for r in acc]))
            return {"hidden_lens": [len(r) for r in acc]}

        def submit_graph1(self, inputs):
            self.calls.append("g1")
            return {"hidden_handle": 7, "logits_handle": 7}

        def spec_accept_and_propose_submit(self, inputs):
            self.calls.append(("g2_sub", inputs[protocol.SPEC2G_INPUT_HIDDEN_HANDLE]))
            return {"handle": 7, "lens": inputs["synthetic_accept_lens"]}

        def spec_accept_and_propose_fetch(self, handle: int, *, block: bool = True):
            self.calls.append(("g2_fetch", handle, block))
            return {"hidden_lens": [3] * 16}

    runner = _MockGlmRunner({})
    wl_mtp = PerfWorkloadSpec(name="m", runner="glm53", phase="mtp_round", batch_size=16, prompt_len=1, kv_cache_len=4096, mtp_k=3)
    driver = Glm53SpecPerfDriver()
    rows = driver.accept_rate_sweep(
        runner,
        lambda i: build_synthetic_runner_inputs(wl_mtp, page_size=1024, max_blocks=1024, dp_size=8, iter_idx=i),
        wl_mtp,
        accept_rates=(0.0, 0.7, 1.0),
        iters_per_rate=8,
    )
    assert len(rows) == 3
    for row, rate in zip(rows, (0.0, 0.7, 1.0)):
        exp = expected_tokens_per_round(3, rate)
        assert abs(row["mean_accept_len"] - exp) <= 0.05

    # Adapter + RunnerPerfAdapter wiring for spec_2graph via async/sync step
    wl_2g = PerfWorkloadSpec(name="g", runner="glm53", phase="spec_2graph", batch_size=16, prompt_len=1, kv_cache_len=4096, mtp_k=3, async_depth=2, accept_rate=0.7)
    ad = RunnerPerfAdapter(runner_factory=lambda cfg: _MockGlmRunner(cfg))
    ad.setup(wl_2g, DistributedBenchSpec(mesh_dp=8, mesh_tp=1, mesh_ep=8, mesh_cp=1))
    inp = ad.build_step_inputs(wl_2g, 0)
    assert inp[protocol.INPUT_COMPUTE_LM_HEAD] is True
    hdl, _, _ = ad.submit_step_async(inp, wl_2g)
    ad.await_step_async(hdl, wl_2g)
    cost = ad.xla_cost_analysis(wl_2g)
    assert "spec_round" in cost and cost["spec_round"]["used_two_graph"] is True
    ad.teardown()


def test_cli_model_flop_json_and_runner_reuse(tmp_path) -> None:
    flop_map = {
        "4096": {"model_name": "glm53_4k", "active_params_b": 40.3, "num_layers": 78, "hidden_size": 6144, "head_dim": 560},
        "default": {"model_name": "glm53_def", "active_params_b": 40.3, "num_layers": 78, "hidden_size": 6144, "head_dim": 544},
    }
    f_path = os.path.join(str(tmp_path), "flops.json")
    with open(f_path, "w", encoding="utf-8") as fh:
        json.dump(flop_map, fh)

    ap = bench_cli.build_arg_parser()
    args = ap.parse_args(
        [
            "--runner",
            "glm53",
            "--phase",
            "prefill",
            "--batch-sizes",
            "1",
            "--prompt-lens",
            "4096,8192",
            "--num-chips",
            "16",
            "--accept-rate",
            "0.7",
            "--reuse-runner",
            "--model-flop-json",
            f"@{f_path}",
        ]
    )
    wls = bench_cli.parse_workloads_from_args(args)
    assert len(wls) == 2
    assert wls[0].model_flop_override is not None and wls[0].model_flop_override.head_dim == 560
    assert wls[1].model_flop_override is not None and wls[1].model_flop_override.head_dim == 544
    assert wls[0].num_chips == 16 and wls[0].accept_rate == pytest.approx(0.7)

    # Mock --dry-run --mock-ranks 2 preserves jax_perf_v1 schema + --model-flop-json works in dry-run too.
    out_json = os.path.join(str(tmp_path), "dry.json")
    rc = bench_cli.main(["--dry-run", "--mock-ranks", "2", "--model-flop-json", json.dumps(flop_map["default"]), "--output-json", out_json])
    assert rc == 0
    with open(out_json, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    assert payload["schema"] == "jax_perf_v1"

    # RunnerSessionCache reuses initialized runner across identical configs & rebuilds on change.
    inits = []

    class _CountingRunner:
        def __init__(self, cfg) -> None:
            self.cfg = cfg
            self.compiles = 0

        def init(self) -> None:
            inits.append(dict(self.cfg))
            self.compiles += 1

        def forward(self, inputs):
            del inputs
            return {}

        def state(self):
            return {"compile_count": self.compiles, "recompile_guard": {"last_executable_delta": 0}, "layer_compile": {"unique_executables": 3}}

        def close(self) -> None:
            inits.append("closed")

    cache = RunnerSessionCache()
    t1 = ReusableRunnerTarget(session_cache=cache, runner_factory=lambda c: _CountingRunner(c))
    wl_a = PerfWorkloadSpec(name="a", runner="glm53", phase="decode", batch_size=8, prompt_len=1, kv_cache_len=4096, runner_config={"x": 1})
    wl_b = PerfWorkloadSpec(name="b", runner="glm53", phase="decode", batch_size=16, prompt_len=1, kv_cache_len=8192, runner_config={"x": 1})
    wl_c = PerfWorkloadSpec(name="c", runner="glm53", phase="decode", batch_size=8, prompt_len=1, kv_cache_len=4096, runner_config={"x": 2})
    dist = DistributedBenchSpec()
    t1.setup(wl_a, dist)
    c1 = t1.compile_count()
    xla_meta = t1.xla_cost_analysis(wl_a)
    assert xla_meta["recompile_guard"]["last_executable_delta"] == 0
    assert xla_meta["layer_compile"]["unique_executables"] == 3
    t1.teardown()
    t1.setup(wl_b, dist)
    assert cache.hits == 1 and cache.misses == 1 and t1.compile_count() == c1
    t1.teardown()
    t1.setup(wl_c, dist)
    assert cache.misses == 2 and len([x for x in inits if type(x) is dict]) == 2
    t1.teardown()
    cache.close()


def test_trace_attrib_categories_and_file(tmp_path) -> None:
    events = [
        {"name": "ragged_all_to_all.1", "ph": "X", "dur": 400.0},
        {"name": "gmm_mxfp4_kernel", "ph": "X", "dur": 300.0},
        {"name": "all_reduce_sync", "ph": "X", "dur": 100.0},
        {"name": "streamindex_topk", "ph": "X", "dur": 50.0},
        {"name": "mla_sparse_kernel", "ph": "X", "dur": 80.0},
        {"name": "qmm_dot_general", "ph": "X", "dur": 40.0},
        {"name": "scatter_update", "ph": "X", "dur": 20.0},
        {"name": "argsort_ids", "ph": "X", "dur": 10.0},
        {"name": "misc_copy", "ph": "i", "dur": 0.0},  # zero duration ignored
    ]
    res = attribute_events(events)
    assert res["total_events"] == 8
    assert res["total_dur_us"] == pytest.approx(1000.0)
    cats = res["categories"]
    assert cats["ragged_all_to_all"]["pct"] == pytest.approx(40.0)
    assert cats["gmm"]["pct"] == pytest.approx(30.0)
    assert cats["all_reduce"]["pct"] == pytest.approx(10.0)
    assert cats["mla_sparse"]["count"] == 1
    assert cats["topk"]["count"] == 1
    assert cats["qmm"]["count"] == 1
    assert cats["scatter"]["count"] == 1
    assert cats["sort"]["count"] == 1

    tr_file = os.path.join(str(tmp_path), "trace.json")
    with open(tr_file, "w", encoding="utf-8") as fh:
        json.dump({"traceEvents": events}, fh)
    loaded = attribute_trace_file(tr_file)
    assert loaded["total_dur_ms"] == pytest.approx(1.0)
