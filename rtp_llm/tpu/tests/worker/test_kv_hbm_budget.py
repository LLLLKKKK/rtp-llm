# -*- coding: utf-8 -*-
"""CPU unit tests for deterministic TPU HBM KV auto-sizing and override behavior."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest

from rtp_llm.tpu.worker.models import qwen3 as q3_mod
from rtp_llm.tpu.worker.models.glm53.runner import Glm53Runner
from rtp_llm.tpu.worker.models.qwen35.runner import Qwen35Runner
from rtp_llm.tpu.worker.models.qwen38.runner import Qwen38Runner
from rtp_llm.tpu.worker.runtime import kv_hbm_budget as hb
from rtp_llm.tpu.worker.runtime.kv_hbm_budget import (
    HbmDeviceStats,
    KvHbmBudgetError,
    KvPoolEntrySpec,
    compute_auto_kv_num_blocks,
    hbm_budget_state_dict,
    is_auto_num_blocks_requested,
    query_jax_hbm_stats,
    resolve_glm53_auto_num_blocks,
    resolve_kv_num_blocks_from_config,
    resolve_qwen35_auto_num_blocks,
    resolve_qwen38_auto_num_blocks,
    resolve_qwen3_auto_num_blocks,
)

_GIB = 1024 ** 3
_MIB = 1024 ** 2


def test_multihost_multidevice_min_free_hbm_selection() -> None:
    specs = [KvPoolEntrySpec("mla_kv", 16 * _MIB)]
    devs = [
        HbmDeviceStats(device_index=0, process_id=0, bytes_limit=32 * _GIB, bytes_in_use=12 * _GIB),
        HbmDeviceStats(device_index=1, process_id=0, bytes_limit=32 * _GIB, bytes_in_use=16 * _GIB, bytes_reservable_limit=30 * _GIB),
    ]
    res_local = compute_auto_kv_num_blocks(devs, specs, dp_size=2, min_free_reserve_bytes=512 * _MIB, headroom_ratio=0.85)
    res_peer = compute_auto_kv_num_blocks(
        devs, specs, dp_size=2, min_free_reserve_bytes=512 * _MIB, headroom_ratio=0.85,
        peer_min_free_bytes=[18 * _GIB, 10 * _GIB],
    )
    assert res_local.min_free_bytes == 14 * _GIB
    assert res_peer.min_free_bytes == 10 * _GIB
    assert res_peer.num_blocks < res_local.num_blocks
    assert res_peer.estimated_kv_bytes <= res_peer.usable_free_bytes


def test_multipool_bytes_per_block_aggregation() -> None:
    specs = [
        KvPoolEntrySpec("mla_kv", 20 * _MIB),
        KvPoolEntrySpec("indexer_kv", 8 * _MIB),
        KvPoolEntrySpec("gdn_state", 4 * _MIB),
    ]
    devs = [HbmDeviceStats(device_index=0, process_id=0, bytes_limit=16 * _GIB, bytes_in_use=6 * _GIB)]
    res = compute_auto_kv_num_blocks(devs, specs, dp_size=1, min_free_reserve_bytes=0, headroom_ratio=0.80)
    assert res.bytes_per_block == 32 * _MIB
    assert res.num_blocks == 256 and res.estimated_kv_bytes == 256 * 32 * _MIB
    assert dict(res.per_pool_bytes) == {
        "mla_kv": 256 * 20 * _MIB,
        "indexer_kv": 256 * 8 * _MIB,
        "gdn_state": 256 * 4 * _MIB,
    }


def test_cache_stable_lcm_bucket_rounding_ignores_minor_jitter() -> None:
    specs = [KvPoolEntrySpec("mla_kv", 16 * _MIB)]
    for dp, expected_mult in ((2, 64), (4, 64), (6, 192), (16, 128)):
        assert math.lcm(64, dp * 8) == expected_mult
        base = compute_auto_kv_num_blocks(
            [HbmDeviceStats(0, 0, bytes_limit=24 * _GIB, bytes_in_use=4 * _GIB)],
            specs, dp_size=dp, min_free_reserve_bytes=512 * _MIB, headroom_ratio=0.85,
        )
        jittered = compute_auto_kv_num_blocks(
            [HbmDeviceStats(0, 0, bytes_limit=24 * _GIB, bytes_in_use=4 * _GIB + 37 * _MIB)],
            specs, dp_size=dp, min_free_reserve_bytes=512 * _MIB, headroom_ratio=0.85,
        )
        assert base.bucket_multiple == expected_mult
        assert base.num_blocks % expected_mult == 0 and base.num_blocks % dp == 0
        assert base.num_blocks == jittered.num_blocks


def test_explicit_override_num_blocks_bypasses_autosizing() -> None:
    specs = [KvPoolEntrySpec("mla_kv", 16 * _MIB), KvPoolEntrySpec("indexer_kv", 4 * _MIB)]
    res = compute_auto_kv_num_blocks([], specs, dp_size=1, override_num_blocks=16)
    assert res.num_blocks == 16 and res.source == "override" and res.min_free_bytes is None
    assert res.estimated_kv_bytes == 16 * 20 * _MIB

    res_unaligned = compute_auto_kv_num_blocks(
        [HbmDeviceStats(0, 0, bytes_limit=4 * _GIB, bytes_in_use=0)],
        specs, dp_size=4, override_num_blocks=10,
    )
    assert res_unaligned.num_blocks == 10 and res_unaligned.source == "override"
    assert any("not divisible by dp_size=4" in w for w in res_unaligned.warnings)

    with pytest.raises(KvHbmBudgetError, match="override_num_blocks=2 < dp_size=4"):
        compute_auto_kv_num_blocks([], specs, dp_size=4, override_num_blocks=2)
    with pytest.raises(ValueError, match="override_num_blocks must be > 0"):
        compute_auto_kv_num_blocks([], specs, override_num_blocks=0)


def test_insufficient_hbm_raises_clear_error() -> None:
    specs = [KvPoolEntrySpec("mla_kv", 64 * _MIB)]
    tight_dev = [HbmDeviceStats(0, 0, bytes_limit=4 * _GIB, bytes_in_use=3600 * _MIB)]
    with pytest.raises(KvHbmBudgetError, match="Insufficient TPU HBM"):
        compute_auto_kv_num_blocks(tight_dev, specs, dp_size=2, min_free_reserve_bytes=512 * _MIB)

    with pytest.raises(KvHbmBudgetError, match="no local device_stats"):
        compute_auto_kv_num_blocks([], specs)

    small_cap = compute_auto_kv_num_blocks(
        [HbmDeviceStats(0, 0, bytes_limit=32 * _GIB, bytes_in_use=0)],
        specs, dp_size=2, max_blocks=150,
    )
    assert small_cap.num_blocks == 128


def test_injectable_memory_stats_cpu_fallback_and_lazy_jax() -> None:
    class _MockRichDev:
        id = 3
        process_index = 1

        def memory_stats(self):
            return {"bytes_limit": 32 * _GIB, "bytes_in_use": 4 * _GIB, "bytes_reservable_limit": 30 * _GIB}

    class _MockNoneStatsDev:
        id = 0
        process_index = 0

        def memory_stats(self):
            return None

    class _MockBareDev:
        pass

    stats = query_jax_hbm_stats(
        stats_provider=lambda: [_MockRichDev(), _MockNoneStatsDev(), _MockBareDev()],
        fallback_bytes_limit=4 * _GIB,
        fallback_bytes_in_use=512 * _MIB,
    )
    assert len(stats) == 3
    assert (stats[0].device_index, stats[0].process_id, stats[0].free_bytes) == (3, 1, 26 * _GIB)
    assert stats[1].bytes_limit == 4 * _GIB and stats[1].free_bytes == 4 * _GIB - 512 * _MIB
    assert stats[2].device_index == 2 and stats[2].bytes_limit == 4 * _GIB

    cpu_stats = query_jax_hbm_stats(fallback_bytes_limit=2 * _GIB)
    assert len(cpu_stats) >= 1 and all(s.free_bytes > 0 for s in cpu_stats)

    gho_root = str(Path(__file__).resolve().parents[4])
    code = (
        "import sys\n"
        "from rtp_llm.tpu.worker.runtime.kv_hbm_budget import KvPoolEntrySpec, compute_auto_kv_num_blocks, query_jax_hbm_stats\n"
        "st = query_jax_hbm_stats(stats_provider=lambda: [{'bytes_limit': 16<<30, 'bytes_in_use': 2<<30}])\n"
        "res = compute_auto_kv_num_blocks(st, [KvPoolEntrySpec('mla', 16<<20)])\n"
        "assert res.num_blocks > 0\n"
        "assert 'jax' not in sys.modules and 'jaxlib' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": gho_root}, check=True)


def test_resolve_kv_num_blocks_from_config_auto_and_override() -> None:
    specs = [KvPoolEntrySpec("mla_kv", 16 * _MIB)]
    provider = lambda: [{"device_index": 0, "process_id": 0, "bytes_limit": 16 * _GIB, "bytes_in_use": 4 * _GIB}]

    for nb_val in (None, 0, "auto", "AUTO", ""):
        res_auto = resolve_kv_num_blocks_from_config(
            {
                "num_blocks": nb_val,
                "hbm_kv_headroom_ratio": 0.80,
                "hbm_kv_min_free_reserve_bytes": 0,
                "hbm_kv_max_blocks": 512,
            },
            specs,
            dp_size=2,
            stats_provider=provider,
        )
        assert res_auto.source == "auto" and res_auto.num_blocks == 512 and res_auto.blocks_per_dp_rank == 256

    res_ovr = resolve_kv_num_blocks_from_config({"num_blocks": 48}, specs, dp_size=4)
    assert res_ovr.source == "override" and res_ovr.num_blocks == 48 and res_ovr.blocks_per_dp_rank == 12
    res_str_ovr = resolve_kv_num_blocks_from_config({"num_blocks": "64"}, specs, dp_size=2)
    assert res_str_ovr.source == "override" and res_str_ovr.num_blocks == 64


def test_is_auto_num_blocks_requested() -> None:
    assert is_auto_num_blocks_requested("auto") is True
    assert is_auto_num_blocks_requested("  AUTO ") is True
    assert is_auto_num_blocks_requested(None) is False
    assert is_auto_num_blocks_requested(0) is False
    assert is_auto_num_blocks_requested("") is False
    assert is_auto_num_blocks_requested(64, {"auto_kv_num_blocks": True}) is False
    assert is_auto_num_blocks_requested(False, {"auto_kv_num_blocks": True}) is False
    for raw in (None, 0, "", "0"):
        assert is_auto_num_blocks_requested(raw, {"auto_kv_num_blocks": True}) is True
        assert is_auto_num_blocks_requested(raw, {"auto_kv_num_blocks": False}) is False


def test_model_specific_auto_resolvers_and_override_bypass_guard() -> None:
    fake_stats = lambda: [HbmDeviceStats(0, 0, bytes_limit=24 * _GIB, bytes_in_use=4 * _GIB)]
    base_cfg = {"num_blocks": 128, "hbm_kv_headroom_ratio": 0.85, "hbm_kv_min_free_reserve_bytes": 512 * _MIB}

    r_g53_no_idx = resolve_glm53_auto_num_blocks(
        base_cfg, page_size=1024, num_layers=78, kv_lora_rank=512, nope_head_dim=0,
        rope_head_dim=64, tp_size=4, dp_size=2, num_indexer_layers=0, stats_provider=fake_stats,
    )
    r_g53_idx = resolve_glm53_auto_num_blocks(
        base_cfg, page_size=1024, num_layers=78, kv_lora_rank=512, nope_head_dim=0,
        rope_head_dim=64, tp_size=4, dp_size=2, num_indexer_layers=20, indexer_head_dim=128, stats_provider=fake_stats,
    )
    assert r_g53_no_idx.source == "auto" and r_g53_idx.source == "auto"
    assert r_g53_idx.bytes_per_block > r_g53_no_idx.bytes_per_block
    assert r_g53_idx.num_blocks <= r_g53_no_idx.num_blocks

    r_q35_tp1 = resolve_qwen35_auto_num_blocks(
        base_cfg, page_size=128, num_full_layers=16, num_kv_heads=8, head_dim=128,
        tp_size=1, dp_size=1, stats_provider=fake_stats,
    )
    r_q35_tp4 = resolve_qwen35_auto_num_blocks(
        base_cfg, page_size=128, num_full_layers=16, num_kv_heads=8, head_dim=128,
        tp_size=4, dp_size=1, stats_provider=fake_stats,
    )
    assert r_q35_tp1.source == "auto" and r_q35_tp4.bytes_per_block == r_q35_tp1.bytes_per_block // 4

    r_q38 = resolve_qwen38_auto_num_blocks(
        base_cfg, page_size=128, num_full_layers=12, num_kv_heads=4, head_dim=128,
        tp_size=2, dp_size=2, stats_provider=fake_stats,
    )
    assert r_q38.source == "auto" and r_q38.num_blocks % 2 == 0

    r_q3 = resolve_qwen3_auto_num_blocks(
        base_cfg, page_size=128, num_layers=32, num_kv_heads=8, head_dim=128,
        tp_size=4, dp_size=2, stats_provider=fake_stats,
    )
    assert r_q3.source == "auto" and r_q3.num_blocks % 2 == 0
    sd = hbm_budget_state_dict(r_q3)
    assert sd["source"] == "auto" and sd["num_blocks"] == r_q3.num_blocks and "full" in sd["per_pool_bytes"]


def test_runners_auto_num_blocks_wiring_and_explicit_compat(tmp_path: Path) -> None:
    fake_devs = [HbmDeviceStats(0, 0, bytes_limit=24 * _GIB, bytes_in_use=4 * _GIB)]
    with mock.patch.object(hb, "query_jax_hbm_stats", lambda **_kw: list(fake_devs)):
        _verify_runners_auto_wiring(tmp_path)


def _verify_runners_auto_wiring(tmp_path: Path) -> None:

    base_text = {
        "hidden_act": "silu", "rms_norm_eps": 1e-6, "dtype": "bfloat16", "attention_bias": False,
        "linear_conv_kernel_dim": 4, "mamba_ssm_dtype": "float32", "full_attention_interval": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2,
        "tie_word_embeddings": False, "hidden_size": 64, "num_hidden_layers": 8, "vocab_size": 128,
        "max_position_embeddings": 512, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": 8, "linear_value_head_dim": 8, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "num_experts": 8, "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False,
    }

    # 1) Glm53Runner
    g53_dir = tmp_path / "glm53"
    g53_dir.mkdir()
    (g53_dir / "config.json").write_text(json.dumps({
        "num_hidden_layers": 6, "first_k_dense_replace": 2, "hidden_size": 64, "intermediate_size": 128,
        "moe_intermediate_size": 32, "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2,
        "vocab_size": 128, "q_lora_rank": 16, "kv_lora_rank": 512, "num_attention_heads": 4,
        "qk_nope_head_dim": 4, "qk_rope_head_dim": 64, "v_head_dim": 4, "index_n_heads": 2,
        "index_head_dim": 128, "index_topk_freq": 4, "num_nextn_predict_layers": 1,
        "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "activation_scheme": "dynamic"},
    }), encoding="utf-8")
    g53_auto = Glm53Runner({"model_path": str(g53_dir), "num_blocks": "auto"})
    g53_auto.init_plan()
    assert g53_auto.state()["hbm_kv_budget"]["source"] == "auto"
    assert g53_auto.num_blocks["mla_kv"] == g53_auto.state()["hbm_kv_budget"]["num_blocks"]
    g53_exp = Glm53Runner({"model_path": str(g53_dir), "num_blocks": 32})
    g53_exp.init_plan()
    assert g53_exp.num_blocks["mla_kv"] == 32 and "hbm_kv_budget" not in g53_exp.state()

    # 2) Qwen35Runner
    q35_dir = tmp_path / "qwen35"
    q35_dir.mkdir()
    (q35_dir / "config.json").write_text(json.dumps({
        **base_text, "model_type": "qwen3_5_moe_text", "attn_output_gate": True, "mlp_only_layers": [],
        "intermediate_size": 32, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 16, "rope_parameters": {"rope_type": "default", "rope_theta": 1e7},
    }), encoding="utf-8")
    q35_auto = Qwen35Runner({"model_path": str(q35_dir), "pools": {"gdn_state": {"slots": 8}, "full_attn_kv": {"num_blocks": "auto", "page_size": 16}}})
    q35_auto.init_plan()
    assert q35_auto.state()["hbm_kv_budget"]["source"] == "auto"
    assert q35_auto.kv_num_blocks == q35_auto.state()["hbm_kv_budget"]["num_blocks"]
    q35_exp = Qwen35Runner({"model_path": str(q35_dir), "pools": {"gdn_state": {"slots": 8}, "full_attn_kv": {"num_blocks": 24, "page_size": 16}}})
    q35_exp.init_plan()
    assert q35_exp.kv_num_blocks == 24 and "hbm_kv_budget" not in q35_exp.state()

    # 3) Qwen38Runner
    q38_dir = tmp_path / "qwen38"
    q38_dir.mkdir()
    (q38_dir / "config.json").write_text(json.dumps({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "tie_word_embeddings": False,
        "image_token_id": 126,
        "video_token_id": 127,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        "text_config": {
            **base_text, "model_type": "qwen4_exp_text", "bos_token_id": 1, "eos_token_id": 3,
            "output_gate_type": "sigmoid", "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.5, "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
            "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 8,
            "indexer_budget": 8, "indexer_compress_ratio": 2, "hc_count": 4, "hc_lowrank": 16,
            "num_experts_per_tok": 3, "moe_intermediate_size": 128, "shared_expert_intermediate_size": 32,
            "ple_layer_ids": [2], "ple_embed_dim": 64, "ple_conv_kernel_size": 4, "ngram_size": 3,
            "heads_per_ngram": 2, "ngram_vocab_size_base": 100, "make_ngram_vocab_size_divisible_by": 8, "split_ngram_parts": 4,
            "mtp": {"hybrid": True, "layer_types": ["full_attention"], "num_hidden_layers": 1, "mtp_use_hidden_state_from_layer": None, "rope_theta": 1e7},
        },
    }), encoding="utf-8")
    q38_auto = Qwen38Runner({"model_path": str(q38_dir), "pools": {"gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": "auto", "page_size": 16}, "indexer_k": {"num_blocks": "auto"}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 8}}})
    q38_auto.init_plan()
    assert q38_auto.state()["hbm_kv_budget"]["source"] == "auto"
    assert q38_auto.kv_num_blocks == q38_auto.indexer_num_blocks == q38_auto.state()["hbm_kv_budget"]["num_blocks"]

    # 4) Qwen3Runner
    import numpy as np

    q3_dir = tmp_path / "qwen3"
    q3_dir.mkdir()
    (q3_dir / "config.json").write_text(json.dumps({
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 8, "intermediate_size": 64, "vocab_size": 64, "max_position_embeddings": 512,
    }), encoding="utf-8")
    fake_t = {"model.embed_tokens.weight": np.zeros((64, 32), np.float32), "model.norm.weight": np.ones((32,), np.float32)}
    for li in range(2):
        for nm, sh in (("self_attn.q_proj.weight", (32, 32)), ("self_attn.k_proj.weight", (16, 32)), ("self_attn.v_proj.weight", (16, 32)), ("self_attn.o_proj.weight", (32, 32)), ("mlp.gate_proj.weight", (64, 32)), ("mlp.up_proj.weight", (64, 32)), ("mlp.down_proj.weight", (32, 64))):
            fake_t[f"model.layers.{li}.{nm}"] = np.zeros(sh, np.float32)
        for nm in ("self_attn.q_norm.weight", "self_attn.k_norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight"):
            fake_t[f"model.layers.{li}.{nm}"] = np.ones((8 if "self_attn" in nm else 32,), np.float32)
    with mock.patch.object(q3_mod, "load_qwen3_tensors", lambda *_a, **_kw: fake_t), mock.patch.object(q3_mod.Qwen3SpmdEngine, "warmup", lambda self: None):
        q3_auto = q3_mod.Qwen3Runner({"model_path": str(q3_dir), "num_blocks": "auto", "page_size": 16, "device_indices": [0], "mtp_head_weights": "off", "dspark_draft_weights": "off"})
        q3_auto.init()
    assert q3_auto.state()["hbm_kv_budget"]["source"] == "auto"
    assert q3_auto.kv.num_pages == q3_auto.state()["hbm_kv_budget"]["num_blocks"]
