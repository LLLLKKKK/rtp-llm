# -*- coding: utf-8 -*-
"""L2 CPU unit tests for worker HBM auto-sizing ``test_block_num`` engine readback."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from _fakes import kv_cache_cfg
from rtp_llm.tpu.engine.models.base import TpuEngineFaceBase
from rtp_llm.tpu.engine.runtime.hbm_sizing import apply_worker_auto_block_num, extract_worker_kv_num_blocks


def test_extract_worker_kv_num_blocks_across_schemas() -> None:
    assert extract_worker_kv_num_blocks({"hbm_kv_budget": {"num_blocks": 512}, "kv_cache": {"num_blocks": 256}}) == 512
    assert extract_worker_kv_num_blocks({"kv_cache": {"num_blocks": 384}, "num_blocks": 128}) == 384
    assert extract_worker_kv_num_blocks({"num_blocks": 256}) == 256
    assert extract_worker_kv_num_blocks({"num_blocks": {"mla_kv": 192, "indexer_kv": 192}}) == 192
    assert extract_worker_kv_num_blocks({"num_blocks": {"mla_kv": 192, "indexer_kv": 128}}) == 128
    assert extract_worker_kv_num_blocks({"pools": {"full_attn_kv": {"num_blocks": 320}, "draft_kv": {"num_blocks": 64}}}) == 320
    assert extract_worker_kv_num_blocks({"pools": {"qsa_kv": {"num_blocks": 640}, "ple_conv": {"slots": 32}}}) == 640

    assert extract_worker_kv_num_blocks({"num_blocks": True}) is None
    assert extract_worker_kv_num_blocks({"num_blocks": 0}) is None
    assert extract_worker_kv_num_blocks({"num_blocks": -8}) is None
    assert extract_worker_kv_num_blocks({}) is None


def test_apply_worker_auto_block_num_and_dp_divisibility() -> None:
    kv = kv_cache_cfg(test_block_num=0)
    pc = SimpleNamespace(dp_size=8, tp_size=1)
    applied = apply_worker_auto_block_num(kv, {"pools": {"qsa_kv": {"num_blocks": 512}}}, pc)
    assert applied == 512 and kv.test_block_num == 512

    # Explicit override (> 0) is never clobbered by worker state readback
    kv_explicit = kv_cache_cfg(test_block_num=64)
    assert apply_worker_auto_block_num(kv_explicit, {"kv_cache": {"num_blocks": 512}}, pc) is None
    assert kv_explicit.test_block_num == 64

    # Non-divisible auto-sized block count fails loudly under dp_size > 1
    kv_bad = kv_cache_cfg(test_block_num=0)
    with pytest.raises(RuntimeError, match="not divisible by dp_size=8"):
        apply_worker_auto_block_num(kv_bad, {"kv_cache": {"num_blocks": 100}}, pc)
    assert kv_bad.test_block_num == 0

    assert apply_worker_auto_block_num(None, {"num_blocks": 128}, pc) is None


def test_engine_face_on_worker_state_fetched_populates_and_validates_capacity() -> None:
    class _DummyFace:
        _is_draft_face = False
        _last_runner_state = None
        _on_worker_state_fetched = TpuEngineFaceBase._on_worker_state_fetched
        _check_kv_capacity = TpuEngineFaceBase._check_kv_capacity

    # dp_size=8: worker auto-sized 512 -> engine test_block_num=512 -> capacity check exact match passes
    f_dp8 = _DummyFace()
    f_dp8.kv_cache_config = kv_cache_cfg(test_block_num=0)
    f_dp8.parallelism_config = SimpleNamespace(dp_size=8)
    f_dp8._on_worker_state_fetched({"num_blocks": {"mla_kv": 512, "indexer_kv": 512}})
    assert f_dp8.kv_cache_config.test_block_num == 512
    f_dp8._check_kv_capacity(512, tag="mla_kv")

    # dp_size=1 note: TpuEngineFaceBase._check_kv_capacity checks `(eb - 1) >= worker_blocks` when dp_size==1,
    # Wait: let's check _check_kv_capacity(eb, worker_blocks) in base.py!
    # Look at base.py:735: `elif (eb - 1) >= int(worker_blocks): raise RuntimeError(...)`
    # When eb == worker_blocks (both 256), eb - 1 = 255 < 256, so `(255) >= 256` is False -> PASSES!
    f_dp1 = _DummyFace()
    f_dp1.kv_cache_config = kv_cache_cfg(test_block_num=0)
    f_dp1.parallelism_config = SimpleNamespace(dp_size=1)
    f_dp1._on_worker_state_fetched({"kv_cache": {"num_blocks": 256}})
    assert f_dp1.kv_cache_config.test_block_num == 256
    f_dp1._check_kv_capacity(256, tag="full")

    # Draft face skips auto readback on kv_cache_config
    f_draft = _DummyFace()
    f_draft._is_draft_face = True
    f_draft.kv_cache_config = kv_cache_cfg(test_block_num=0)
    f_draft.parallelism_config = SimpleNamespace(dp_size=1)
    f_draft._on_worker_state_fetched({"kv_cache": {"num_blocks": 128}})
    assert f_draft.kv_cache_config.test_block_num == 0
