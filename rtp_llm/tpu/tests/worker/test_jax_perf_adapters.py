# -*- coding: utf-8 -*-
"""Tests for worker/bench/runner_adapters.py (synthetic inputs, RunnerPerfAdapter, CallableJaxPerfTarget)."""
from __future__ import annotations

from typing import Any, Dict, List

import pytest

from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES,
    INPUT_CACHE_BLOCK_TABLES,
    INPUT_CU_SEQLENS,
    INPUT_IS_TARGET_VERIFY,
    INPUT_MODE,
    INPUT_POSITIONS,
    INPUT_Q_LENS,
    INPUT_RETURN_SAMPLED_TOKENS,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    MODE_MIXED,
    MODE_PREFILL,
)
from rtp_llm.tpu.worker.bench.contracts import MODEL_FLOP_PRESETS, PHASES, DistributedBenchSpec, PerfWorkloadSpec
from rtp_llm.tpu.worker.bench.runner_adapters import (
    CallableJaxPerfTarget,
    RunnerPerfAdapter,
    build_synthetic_runner_inputs,
    make_perf_target,
)


def _wl(phase: str, **kw: Any) -> PerfWorkloadSpec:
    base: Dict[str, Any] = dict(name="t", runner="qwen38", phase=phase, batch_size=4, prompt_len=40, kv_cache_len=0, q_len=8, mtp_k=3)
    base.update(kw)
    return PerfWorkloadSpec(**base)


class FakeRunner:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.calls: List[str] = []

    def init(self) -> None:
        self.calls.append("init")

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        self.calls.append("forward")
        return {"hidden_states": (b"x", "bf16", [1])}

    def close(self) -> None:
        self.calls.append("close")

    def state(self) -> Dict[str, Any]:
        return {"compile_count": 7}


class FakeChainRunner(FakeRunner):
    async_enabled = True

    def init_plan(self) -> None:
        self.calls.append("init_plan")

    def submit_async(self, inputs: Dict[str, Any]) -> int:
        self.calls.append("submit")
        return 11

    def fetch_async(self, handle: int, *, block: bool = True, timeout_ms: int = 0) -> Dict[str, Any]:
        self.calls.append(f"fetch{handle}")
        return {"hidden_states": None}


@pytest.mark.parametrize("phase", PHASES)
def test_inputs_shapes_and_keys(phase: str) -> None:
    wl = _wl(phase)
    inp = build_synthetic_runner_inputs(wl, page_size=16, max_blocks=512)
    q, s, cu, pos, toks = inp[INPUT_Q_LENS], inp[INPUT_SEQ_LENS], inp[INPUT_CU_SEQLENS], inp[INPUT_POSITIONS], inp[INPUT_TOKEN_IDS]
    assert len(q) == len(s) == wl.batch_size and cu[0] == 0 and cu[-1] == len(toks) == len(pos) == sum(q)
    assert [cu[i + 1] - cu[i] for i in range(len(q))] == q
    bt = inp[INPUT_BLOCK_TABLES]
    flat = [b for row in bt for b in row]
    assert len(flat) == len(set(flat)) and max(flat) < 512 and min(flat) >= 1  # disjoint
    for i, row in enumerate(bt):
        assert len(row) == -(-(s[i] + q[i]) // 16)
    assert INPUT_CACHE_BLOCK_TABLES in inp and INPUT_MODE in inp and INPUT_RETURN_SAMPLED_TOKENS in inp
    if phase == "prefill":
        assert q == [40] * 4 and s == [0] * 4 and inp[INPUT_MODE] == MODE_PREFILL
    elif phase == "decode":
        assert q == [1] * 4 and s == [40] * 4 and inp[INPUT_MODE] == MODE_DECODE
    elif phase == "mixed":
        assert q == [8, 8, 1, 1] and inp[INPUT_MODE] == MODE_MIXED
    else:
        assert q == [4] * 4 and inp[INPUT_IS_TARGET_VERIFY] is True and inp[INPUT_MODE] == MODE_DECODE
    if phase == "mtp_round":
        assert len(inp["request_slots"]) == 4 and inp["num_tokens"] == 4
    if phase == "spec_2graph":
        assert len(inp["draft_tokens"]) == 4 and len(inp["draft_tokens"][0]) == 3 and inp["spec_cap"] == 3 and inp["dp_size"] == 1


def test_inputs_values_vary_shapes_fixed_and_errors() -> None:
    wl = _wl("decode", kv_cache_len=100)
    a, b = build_synthetic_runner_inputs(wl, iter_idx=0), build_synthetic_runner_inputs(wl, iter_idx=1)
    assert a[INPUT_TOKEN_IDS] != b[INPUT_TOKEN_IDS] and len(a[INPUT_TOKEN_IDS]) == len(b[INPUT_TOKEN_IDS])
    assert a[INPUT_SEQ_LENS] == [100] * 4 and a[INPUT_BLOCK_TABLES] == b[INPUT_BLOCK_TABLES]
    assert a == build_synthetic_runner_inputs(wl, iter_idx=0)  # deterministic
    with pytest.raises(ValueError):
        build_synthetic_runner_inputs(_wl("prefill", prompt_len=4096), page_size=16, max_blocks=64)
    with pytest.raises(ValueError):
        build_synthetic_runner_inputs(wl, dp_size=3)
    assert INPUT_CACHE_BLOCK_TABLES not in build_synthetic_runner_inputs(wl, include_cache_block_tables=False)


def test_adapter_sync_and_lifecycle() -> None:
    made: List[FakeRunner] = []

    def factory(cfg: Dict[str, Any]) -> FakeRunner:
        made.append(FakeRunner(cfg))
        return made[-1]

    ad = RunnerPerfAdapter(runner_factory=factory)
    wl = _wl("decode", runner_config={"foo": 1})
    info = ad.setup(wl, DistributedBenchSpec())
    assert info.mode == "single_host" and info.process_count == 1
    assert made[0].config["foo"] == 1 and made[0].config["jax_num_processes"] == 1
    inp = ad.build_step_inputs(wl, 0)
    tokens, disp, wait = ad.run_step_sync(inp, wl)
    assert tokens == 4 and disp >= 0 and wait >= 0
    assert ad.compile_count() == 7
    assert ad.model_flop_spec(wl) is MODEL_FLOP_PRESETS["mock"]
    assert ad.hbm_peak_bytes() is None or ad.hbm_peak_bytes() >= 0
    ad.teardown()
    assert made[0].calls == ["init", "forward", "close"]


def test_adapter_async_chain_and_fallback() -> None:
    chain = FakeChainRunner({})
    ad = RunnerPerfAdapter(runner_factory=lambda cfg: chain)
    wl = _wl("prefill")
    ad.setup(wl, DistributedBenchSpec())
    handle, tokens, disp = ad.submit_step_async(ad.build_step_inputs(wl, 0), wl)
    assert tokens == 160 and disp >= 0 and ad.await_step_async(handle, wl) >= 0
    assert chain.calls == ["init_plan", "init", "submit", "fetch11"]
    plain = FakeRunner({})
    ad2 = RunnerPerfAdapter(runner_factory=lambda cfg: plain)
    ad2.setup(wl, DistributedBenchSpec())
    h2, _, _ = ad2.submit_step_async(ad2.build_step_inputs(wl, 0), wl)
    assert ad2.await_step_async(h2, wl) >= 0 and plain.calls == ["init", "forward"]


def test_adapter_mtp_round_uses_commit_and_propose() -> None:
    class MtpRunner(FakeRunner):
        def mtp_commit_and_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            self.calls.append("round")
            return {}

    r = MtpRunner({})
    ad = RunnerPerfAdapter(runner_factory=lambda cfg: r)
    wl = _wl("mtp_round")
    ad.setup(wl, DistributedBenchSpec())
    ad.run_step_sync(ad.build_step_inputs(wl, 0), wl)
    assert r.calls == ["init", "round"]


def test_spmd_and_multihost_config_wiring() -> None:
    captured: List[Dict[str, Any]] = []
    spmd = DistributedBenchSpec(mode="multihost_spmd_rpc", jax_num_processes=2, spmd_peer_addrs=("10.0.0.2:9790",))
    ad = RunnerPerfAdapter(runner_factory=lambda cfg: captured.append(cfg) or FakeRunner(cfg))
    spec, cfg = ad.build_config(_wl("decode"), spmd)
    assert spec == "spmd" and cfg["inner_runner"] == "qwen38" and cfg["spmd_peer_addrs"] == ["10.0.0.2:9790"]
    ad.setup(_wl("decode"), spmd)
    assert captured[0]["inner_runner"] == "qwen38" and captured[0]["jax_num_processes"] == 2

    order: List[str] = []
    import rtp_llm.tpu.worker.runtime.distributed as dmod

    orig_init = dmod.ensure_jax_distributed_initialized
    dmod.ensure_jax_distributed_initialized = lambda cfg, jax_mod=None: order.append("dist_init") or True
    mh = DistributedBenchSpec(mode="multihost_jax", jax_coordinator_address="h:1234", jax_num_processes=2, jax_process_id=1)

    def factory(cfg: Dict[str, Any]) -> FakeRunner:
        order.append("runner")
        captured.append(cfg)
        return FakeRunner(cfg)

    try:
        RunnerPerfAdapter(runner_factory=factory).setup(_wl("decode"), mh)
    finally:
        dmod.ensure_jax_distributed_initialized = orig_init
    assert order == ["dist_init", "runner"]
    assert captured[-1]["jax_coordinator_address"] == "h:1234" and captured[-1]["jax_process_id"] == 1
    assert "inner_runner" not in captured[-1]


def test_make_perf_target() -> None:
    assert type(make_perf_target(_wl("decode"), DistributedBenchSpec())) is RunnerPerfAdapter


def test_callable_target_cpu_jax_sharded_matmul() -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    if len(jax.devices()) < 8:
        pytest.skip("needs 8 forced host devices")
    mesh = Mesh(jax.devices()[:8], ("x",))
    sx, sw = NamedSharding(mesh, P("x", None)), NamedSharding(mesh, P(None, None))
    fn = jax.jit(lambda a, w: jnp.tanh(a @ w), in_shardings=(sx, sw), out_shardings=sx)

    def args(i: int, rows: int = 64) -> Any:
        a = jax.device_put(jnp.full((rows, 32), 0.01 * (i + 1), jnp.float32), sx)
        w = jax.device_put(jnp.ones((32, 16), jnp.float32), sw)
        return (a, w)

    tgt = CallableJaxPerfTarget(fn, args, tokens_per_step=64, flops_per_step=2.0 * 64 * 32 * 16)
    wl = _wl("decode", model_name="mock")
    info = tgt.setup(wl, DistributedBenchSpec())
    assert info.global_device_count >= 8 and info.process_index == 0
    base = None
    for i in range(5):
        tokens, disp, wait = tgt.run_step_sync(tgt.build_step_inputs(wl, i), wl)
        assert tokens == 64 and disp >= 0 and wait >= 0
        if i == 0:
            base = tgt.compile_count()
    assert tgt.compile_count() == base
    handle, tok, _ = tgt.submit_step_async(tgt.build_step_inputs(wl, 9), wl)
    assert tok == 64 and tgt.await_step_async(handle, wl) >= 0
    assert tgt.compile_count() == base
    tgt._args_factory = lambda i: args(i, rows=128)
    tgt.run_step_sync(tgt.build_step_inputs(wl, 0), wl)
    assert tgt.compile_count() == base + 1
    cost = tgt.xla_cost_analysis(wl)
    assert cost["flops"] == 2.0 * 64 * 32 * 16
    assert tgt.model_flop_spec(wl) is MODEL_FLOP_PRESETS["mock"]
    assert tgt.monitored_compile_count() >= 1
    tgt.teardown()


def test_s6_pool_page_size_family_default_and_num_chips() -> None:
    from rtp_llm.tpu.worker.bench.runner_adapters import resolve_runner_page_size

    wl_g = PerfWorkloadSpec(name="g", runner="glm53", phase="decode", batch_size=8, prompt_len=1, kv_cache_len=4096)
    wl_q = PerfWorkloadSpec(name="q", runner="qwen38", phase="decode", batch_size=8, prompt_len=1, kv_cache_len=4096)
    wl_other = PerfWorkloadSpec(name="o", runner="qwen3", phase="decode", batch_size=8, prompt_len=1, kv_cache_len=4096)
    assert resolve_runner_page_size(wl_g, {}) == 1024
    assert resolve_runner_page_size(wl_q, {}) == 128
    assert resolve_runner_page_size(wl_other, {}) == 16
    assert resolve_runner_page_size(wl_q, {"pools": {"qsa_kv": {"page_size": 256}}}) == 256

    seen = []

    class _PoolRunner(FakeRunner):
        def state(self):
            return {"compile_count": 2, "recompile_guard": {"last_executable_delta": 0}, "layer_compile": {"unique_executables": 4}, "aot_dispatch": True}

    ad = RunnerPerfAdapter(runner_factory=lambda cfg: _PoolRunner(cfg))
    wl_override = PerfWorkloadSpec(
        name="q-chip",
        runner="qwen38",
        phase="decode",
        batch_size=8,
        prompt_len=1,
        kv_cache_len=4096,
        num_chips=16,
        runner_config={"pools": {"qsa_kv": {"page_size": 64, "num_blocks": 1024}}, "dp_size": 4},
    )
    info = ad.setup(wl_override, DistributedBenchSpec(mesh_dp=4, mesh_tp=2))
    assert info.global_device_count == 16
    inp = ad.build_step_inputs(wl_override, 0)
    assert len(inp["block_tables"][0]) == (4096 + 1 + 63) // 64
    meta = ad.xla_cost_analysis(wl_override)
    assert meta["recompile_guard"]["last_executable_delta"] == 0 and meta["aot_dispatch"] is True
    seen.append(inp)
    ad.teardown()
