# -*- coding: utf-8 -*-
"""Tests for GLM-5.3 1.5x prefill bucket ladder, pad waste, chunk split, zero-recompile, and vectorized host meta."""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

from rtp_llm.tpu.tests.worker._prefill_zero_recompile_harness import (
    ALL_REGIMES,
    REGIME_CACHE_REUSE,
    REGIME_LONG_CHUNKED,
    REGIME_PURE_COLD,
    RegimeProbeCase,
    run_three_regime_verification,
)
from rtp_llm.tpu.tests.worker.glm53_spmd_ckpt_helper import make_synth_glm53_ckpt, runner_cfg
from rtp_llm.tpu.worker.core.fixed_block_table import DeviceBlockTableView, FixedBlockTableSSOT, PoolSSOTSpec
from rtp_llm.tpu.worker.core.prefill_contract import PrefillContractSpec
from rtp_llm.tpu.worker.models.glm53.config import (
    DEFAULT_PREFILL_TOKEN_BUCKETS,
    Glm53Geometry,
    PAGE_SIZE,
    pack_step_meta,
    resolve_glm53_spmd_plan,
)
from rtp_llm.tpu.worker.models.glm53.exec_spmd_meta import (
    _pack_step_meta_np,
    _pack_tok_meta,
    _pack_tok_meta_np,
    _unpack_ssot_view,
    _unpack_ssot_view_np,
)
from rtp_llm.tpu.worker.models.glm53.prefill_buckets import (
    Glm53PrefillBucketPlanner,
    make_1_5x_prefill_ladder,
    select_prefill_warmup_buckets,
)
from rtp_llm.tpu.worker.models.glm53.prefill_opts import Glm53PrefillOpts
from rtp_llm.tpu.worker.runtime import spmd_mesh


def test_ladder_validity_all_cp_sizes(tmp_path: Path) -> None:
    ckpt = make_synth_glm53_ckpt(tmp_path / "ckpt_bk", form="mixed")
    planner = Glm53PrefillBucketPlanner()
    for cp in (1, 2, 4, 8, 16):
        align = (2 * cp) if cp > 1 else 1
        ladder = make_1_5x_prefill_ladder(32768, cp_size=cp, cp_zigzag=True)
        assert all(ladder[i] > ladder[i - 1] for i in range(1, len(ladder)))
        assert all((b % align) == 0 for b in ladder)
        cfg = runner_cfg(ckpt, prefill_parallel_mode="single" if cp == 1 else "cp_ep", cp_size=cp, ep_size=cp, q_chunk=32768)
        plan = resolve_glm53_spmd_plan(cfg, Glm53Geometry(), visible_devices=max(1, cp))
        assert planner.ladder(plan, Glm53PrefillOpts(bucket_ladder=ladder)) == ladder
        assert planner.ladder(plan, Glm53PrefillOpts()) == plan.prefill_token_buckets


def test_pad_waste_random_10k_and_split_chunks() -> None:
    planner = Glm53PrefillBucketPlanner()
    rng = np.random.default_rng(77)
    lengths = rng.integers(128, 32769, size=10_000).tolist()
    pow2_ladder = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
    finer_ladder = make_1_5x_prefill_ladder(32768, cp_size=8, cp_zigzag=True)

    w_pow2 = planner.pad_waste(lengths, pow2_ladder, align=16)
    w_finer = planner.pad_waste(lengths, finer_ladder, align=16)
    assert w_finer <= w_pow2
    assert w_finer <= 0.20

    spans = planner.split_chunks(37000, q_chunk=16384, ladder=finer_ladder)
    assert spans[0][0] == 0 and spans[-1][1] == 37000
    assert all(spans[i][0] == spans[i - 1][1] for i in range(1, len(spans)))
    for lo, hi in spans:
        assert 0 < (hi - lo) <= 16384
        b = planner.pick(hi - lo, finer_ladder, align=16)
        assert b in finer_ladder
    assert planner.split_chunks(0, q_chunk=8192, ladder=finer_ladder) == ()
    assert len(select_prefill_warmup_buckets(finer_ladder, max_warmup_buckets=5)) == 5


def test_zero_recompile_across_ladder_three_regimes() -> None:
    import jax
    import jax.numpy as jnp

    planner = Glm53PrefillBucketPlanner()
    ladder = (16, 24, 32, 48, 64)
    q_chunk = 64

    @jax.jit
    def _step_bucket(x):
        return jnp.sum(x * 0.5 + 1.0, axis=-1)

    compiled_shapes = set()

    def _warmup() -> None:
        for b in ladder:
            _step_bucket(jnp.zeros((b, 8), jnp.float32)).block_until_ready()
            compiled_shapes.add(b)

    def _run_case(case: RegimeProbeCase) -> Any:
        tot = sum(case.q_lens)
        outs = []
        for lo, hi in planner.split_chunks(tot, q_chunk, ladder):
            b = planner.pick(hi - lo, ladder, align=8)
            assert b in compiled_shapes
            outs.append(_step_bucket(jnp.ones((b, 8), jnp.float32)))
        return outs

    cases = (
        RegimeProbeCase("cold_nonpow2", REGIME_PURE_COLD, (0,), (20,), (0,)),
        RegimeProbeCase("reuse_mid", REGIME_CACHE_REUSE, (16,), (29,), (0,)),
        RegimeProbeCase("long_chunk", REGIME_LONG_CHUNKED, (0,), (95,), (0,)),
    )
    summary = run_three_regime_verification(
        step_fn=_run_case,
        cases=cases,
        warmup_fn=_warmup,
        jit_fns=(_step_bucket,),
        contract=PrefillContractSpec(q_buckets=ladder, q_chunk=q_chunk),
        require_all_regimes=True,
    )
    assert summary.regimes_covered == ALL_REGIMES
    assert summary.total_compile_events == 0
    assert summary.total_executable_delta == 0
    assert summary.all_passed


def test_vectorized_host_meta_bit_exact() -> None:
    import jax

    rng = np.random.default_rng(101)
    n_blocks = {"mla_kv": 32, "indexer_kv": 32}
    ssot = FixedBlockTableSSOT(PoolSSOTSpec("mla_kv", 32, PAGE_SIZE, 4, 8, 64, kv_ranks=1), jax_mod=jax, use_jax=False)

    for trial in range(15):
        n_seq = int(rng.integers(1, 5))
        q_lens = rng.integers(1, 10, size=n_seq).tolist()
        # Ensure decode-first ordering if any q_len == 1
        q_lens.sort()
        total = int(sum(q_lens))
        cu_q = [0]
        for q in q_lens:
            cu_q.append(cu_q[-1] + q)
        prefix_lens = [int(rng.integers(0, PAGE_SIZE * 2)) for _ in q_lens]
        kv_ends = [p + q for p, q in zip(prefix_lens, q_lens)]
        bts = [[(i * 4 + j) for j in range((kv + PAGE_SIZE - 1) // PAGE_SIZE)] for i, kv in enumerate(kv_ends)]
        tok_ids = rng.integers(1, 200, size=total).tolist()
        positions = list(range(total))
        view = ssot.stage_step_inplace(
            token_ids=tok_ids, positions=positions, seq_lens=prefix_lens, cu_q=cu_q, block_tables=bts, t_bucket=64, s_bucket=8
        )
        tok_ref, pos_ref, step_ref = _unpack_ssot_view(ssot, view, total, n_seq, num_blocks=n_blocks, page_size=PAGE_SIZE, jax_mod=jax)
        tok_np, pos_np, step_np = _unpack_ssot_view_np(ssot, view, total, n_seq, num_blocks=n_blocks, page_size=PAGE_SIZE, jax_mod=jax)

        np.testing.assert_array_equal(tok_np, np.asarray(tok_ref, np.int32))
        np.testing.assert_array_equal(pos_np, np.asarray(pos_ref, np.int32))
        np.testing.assert_array_equal(np.asarray(step_np.seq_lens), np.asarray(step_ref.seq_lens))
        np.testing.assert_array_equal(np.asarray(step_np.q_lens), np.asarray(step_ref.q_lens))
        np.testing.assert_array_equal(np.asarray(step_np.cu_q_lens), np.asarray(step_ref.cu_q_lens))
        np.testing.assert_array_equal(np.asarray(step_np.page_indices), np.asarray(step_ref.page_indices))
        assert step_np.distribution == step_ref.distribution
        assert step_np.pages_per_seq == step_ref.pages_per_seq

        t_b = max(64, ((total + 7) // 8) * 8)
        np.testing.assert_array_equal(
            _pack_step_meta_np(t_b, 8, 4, step_np, tok_np, pos_np),
            pack_step_meta(t_b, 8, 4, step_ref, tok_ref, pos_ref),
        )
        np.testing.assert_array_equal(
            _pack_tok_meta_np(tok_np, pos_np, step_np, t_b, uses_cp=True, cp_size=4, cp_zigzag=True),
            _pack_tok_meta(tok_ref, pos_ref, step_ref, t_b, uses_cp=True, cp_size=4, cp_zigzag=True),
        )
