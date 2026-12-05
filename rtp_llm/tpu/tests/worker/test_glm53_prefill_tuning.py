# -*- coding: utf-8 -*-
"""Tests for GLM-5.3 DSA prefill tile tuner, cost-model monotonicity, and mla_split_q_dispatch parity."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from rtp_llm.tpu.worker.modules.mla.tuning import (
    DsaPrefillTiles,
    Glm53DsaPrefillTuner,
    legacy_dsa_prefill_tiles,
)
from rtp_llm.tpu.worker.modules.attention import mla_dsa

_REPO_ROOT = Path(__file__).resolve().parents[4]


def test_tuner_determinism_and_tile_divisibility() -> None:
    tuner = Glm53DsaPrefillTuner()
    for t_local in (128, 192, 256, 384, 512, 1024, 1536, 2048, 3072, 4096):
        for ctx in (512, 1024, 2048, 4096, 8192, 16384, 32768):
            for cp in (1, 2, 4, 8, 16):
                a = tuner.tiles(t_local, ctx, 64, cp)
                b = tuner.tiles(t_local, ctx, 64, cp)
                assert a == b
                pages = max(1, (ctx + mla_dsa.DEFAULT_MLA_PAGE_SIZE - 1) // mla_dsa.DEFAULT_MLA_PAGE_SIZE)
                for kv_blk in a.idx_kv_pages_per_block:
                    assert kv_blk >= 1 and (pages % kv_blk) == 0
                for q_blk in a.idx_q_per_block:
                    assert q_blk >= 1 and (t_local % q_blk) == 0
                assert a.md_limits == (2048, 6144)

    # TP-sharded heads disable masked-dense cleanly
    tp_tiles = tuner.tiles(512, 4096, 8, 1)
    assert tp_tiles.md_limits == (0, 0)
    assert legacy_dsa_prefill_tiles(64).idx_kv_pages_per_block == (1, 1, 1)


def test_cost_model_monotonicity() -> None:
    import jax.numpy as jnp

    tuner = Glm53DsaPrefillTuner()
    cm = tuner.tiles(1024, 4096, 64, 8).cost_model

    # Short seq (ctx=1024, tokens=1024) -> analytic tier (0)
    t_short = mla_dsa.select_masked_dense_tier(
        jnp,
        jnp.array([1024], jnp.int32),
        jnp.array([0, 0, 1], jnp.int32),
        jnp.array([0, 1024], jnp.int32),
        (2048, 6144),
        cost_model=cm,
    )
    assert int(t_short) == mla_dsa.TIER_ANALYTIC

    # Long seq (ctx=16384, tokens=16384) -> sparse tier (2)
    t_long = mla_dsa.select_masked_dense_tier(
        jnp,
        jnp.array([16384], jnp.int32),
        jnp.array([0, 0, 1], jnp.int32),
        jnp.array([0, 16384], jnp.int32),
        (2048, 6144),
        cost_model=cm,
    )
    assert int(t_long) == mla_dsa.TIER_SPARSE


def test_mla_split_q_dispatch_parity_with_stub() -> None:
    import jax.numpy as jnp

    tuner = Glm53DsaPrefillTuner()
    calls = []

    def _sparse_stub(q_in, cache_n, cache_r, topk_i, page_i, cu_q, dist, **kw):
        calls.append(dict(kw))
        return q_in[:, :, :512] * jnp.float32(0.5)

    q = jnp.ones((64, 64, 576), jnp.float32)
    c_n = jnp.zeros((4, 1024, 128), jnp.uint32)
    c_r = jnp.zeros((4, 256, 32), jnp.uint32)
    topk_i = jnp.zeros((64, 2048), jnp.int32)
    page_i = jnp.arange(4, dtype=jnp.int32)
    cu_q = jnp.array([0, 64], jnp.int32)
    dist = jnp.array([0, 0, 1], jnp.int32)

    tiles = tuner.tiles(64, 1024, 64, 4)
    out = mla_dsa.mla_split_q_dispatch(
        q, c_n, c_r, topk_i, page_i, cu_q, dist,
        sm_scale=0.1, masked_dense_enabled=False, masked_dense_limits=tiles.md_limits,
        cost_model=tiles.cost_model, sparse_call=_sparse_stub,
    )
    np.testing.assert_allclose(np.asarray(out), np.asarray(q[:, :, :512]) * 0.5)
    assert len(calls) == 1


def test_no_worker_models_imports() -> None:
    p = _REPO_ROOT / "rtp_llm" / "tpu" / "worker" / "modules" / "mla" / "tuning.py"
    tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    for node in ast.walk(tree):
        if type(node) is ast.Import:
            for alias in node.names:
                assert "worker.models" not in alias.name
        elif type(node) is ast.ImportFrom and node.module is not None:
            assert "worker.models" not in node.module
