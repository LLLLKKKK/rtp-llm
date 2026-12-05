# -*- coding: utf-8 -*-
"""CPU-JAX and static AST tests for GLM-5.3 decode tuning flags, lowtok plumbing, and zero env reads."""
from __future__ import annotations

import ast
from pathlib import Path
from unittest import mock

import pytest

from rtp_llm.tpu.worker.kernels.moe_decode import lowtok_opts as lowtok_opts_mod
from rtp_llm.tpu.worker.models.glm53.config import Glm53Geometry
from rtp_llm.tpu.worker.models.glm53.decode_contracts import Glm53DecodeTuning, resolve_decode_tuning
from rtp_llm.tpu.worker.models.glm53.layer_ops import eval_ep_moe, run_layer_core
from rtp_llm.tpu.worker.models.glm53.types import Glm53LayerJaxWeights
from rtp_llm.tpu.worker.modules.moe import ep_moe

_REPO_ROOT = Path(__file__).resolve().parents[4]


def test_defaults_equal_legacy_literals() -> None:
    d = Glm53DecodeTuning()
    assert not d.any_active()
    assert not d.graph_any_active()
    assert d.fingerprint() == ""
    assert d.graph_fingerprint() == ""
    assert (d.lowtok_max_tokens, d.lowtok_row_tile, d.lowtok_vmem_fraction, d.lowtok_w13_parts_ring, d.lowtok_in_kernel_topk) == (
        128, 8, 0.75, True, True
    )
    assert resolve_decode_tuning({}) == d


def test_cfg_overrides_validated() -> None:
    ok = resolve_decode_tuning(
        {
            "enable_2graph_spec": True,
            "glm53_real_2graph": True,
            "glm53_sharded_lm_head": True,
            "glm53_head_dtype": "fp8",
            "glm53_lowtok_max_tokens": 256,
            "glm53_lowtok_row_tile": 16,
            "glm53_lowtok_vmem_fraction": 0.6,
            "glm53_lowtok_w13_ring": False,
            "glm53_lowtok_in_kernel_topk": False,
        }
    )
    assert ok.any_active() and ok.graph_any_active()
    assert ok.head_dtype == "fp8"
    assert (ok.lowtok_max_tokens, ok.lowtok_row_tile, ok.lowtok_vmem_fraction, ok.lowtok_w13_parts_ring, ok.lowtok_in_kernel_topk) == (
        256, 16, 0.6, False, False
    )

    with pytest.raises(ValueError, match="enable_2graph_spec"):
        resolve_decode_tuning({"glm53_real_2graph": True})
    with pytest.raises(ValueError, match="glm53_sharded_lm_head"):
        resolve_decode_tuning({"glm53_head_dtype": "fp8"})
    with pytest.raises(ValueError):
        resolve_decode_tuning({"glm53_head_dtype": "int4"})
    with pytest.raises(ValueError):
        resolve_decode_tuning({"glm53_lowtok_max_tokens": 0})
    with pytest.raises(ValueError):
        resolve_decode_tuning({"glm53_lowtok_row_tile": 0})
    with pytest.raises(ValueError):
        resolve_decode_tuning({"glm53_lowtok_vmem_fraction": 1.5})
    with pytest.raises(ValueError):
        resolve_decode_tuning({"glm53_lowtok_vmem_fraction": 0.0})
    with pytest.raises(ValueError):
        resolve_decode_tuning({"glm53_decode_bucket_ladder": [8, 4]})


def test_layer_ops_receives_tuning() -> None:
    import jax.numpy as jnp

    geom = Glm53Geometry(num_layers=4, hidden=16, dense_inter=32, moe_inter=16, n_experts=4, n_heads=2, q_lora=8, kv_lora=16, nope=4, rope=4, v_head=8, topk=2, vocab=64)
    t_loc, h, i_m = 4, 16, 16
    lw = Glm53LayerJaxWeights(
        in_norm=jnp.ones((h,), jnp.float32),
        q_a=jnp.zeros((8, h), jnp.float32),
        q_a_s=None,
        q_a_norm=jnp.ones((8,), jnp.float32),
        q_b=jnp.zeros((2 * 8, 8), jnp.float32),
        q_b_s=None,
        kv_a=jnp.zeros((16 + 4, h), jnp.float32),
        kv_a_s=None,
        kv_a_norm=jnp.ones((16,), jnp.float32),
        w_uk=jnp.zeros((2, 4, 16), jnp.float32),
        w_uk_s=None,
        w_uv=jnp.zeros((2, 16, 8), jnp.float32),
        w_uv_s=None,
        o_proj=jnp.zeros((h, 16), jnp.float32),
        o_proj_s=None,
        post_norm=jnp.ones((h,), jnp.float32),
        router_w=jnp.zeros((4, h), jnp.float32),
        router_b=jnp.zeros((4,), jnp.float32),
        w13=jnp.zeros((2, h, 2 * i_m), jnp.float8_e4m3fn),
        w13_s=jnp.ones((2, 1, 1, 2 * i_m), jnp.float32),
        w2=jnp.zeros((2, i_m, h), jnp.float8_e4m3fn),
        w2_s=jnp.ones((2, 1, 1, h), jnp.float32),
        sh_gate=jnp.zeros((i_m, h), jnp.float32),
        sh_gate_s=None,
        sh_up=jnp.zeros((i_m, h), jnp.float32),
        sh_up_s=None,
        sh_down=jnp.zeros((h, i_m), jnp.float32),
        sh_down_s=None,
        sh_gu_dec=jnp.zeros((2 * i_m, h), jnp.float8_e4m3fn),
        sh_gu_dec_s=jnp.ones((2 * i_m,), jnp.float32),
        sh_down_dec=jnp.zeros((h, i_m), jnp.float8_e4m3fn),
        sh_down_dec_s=jnp.ones((h,), jnp.float32),
    )

    class _MockDsa:
        def mla_kv_update(self, kn, kr, mn, mr, *a): return mn, mr
        def mla_attention(self, qa, qr, mn, mr, *a, **kw): return jnp.zeros_like(qa)

    captured_lt = []
    captured_regime = []
    orig_resolve = lowtok_opts_mod.resolve_lowtok_opts

    def _spy_resolve(**kw):
        captured_lt.append(dict(kw))
        return orig_resolve(**kw)

    def _mock_select(*a, **kw):
        captured_regime.append(int(kw["lowtok_max_tokens"]))
        return "lowtok_fused"

    def _mock_lowtok(*a, **kw):
        return jnp.zeros((t_loc, h), jnp.float32)

    tuning = Glm53DecodeTuning(lowtok_max_tokens=256, lowtok_row_tile=16, lowtok_vmem_fraction=0.6, lowtok_w13_parts_ring=False, lowtok_in_kernel_topk=False)
    x = jnp.zeros((t_loc, h), jnp.float32)
    mn = jnp.zeros((2, 4, 16), jnp.float32)
    mr = jnp.zeros((2, 4, 4), jnp.float32)
    tk = jnp.zeros((t_loc, 2), jnp.int32)
    seq_lens = jnp.ones((t_loc,), jnp.int32)
    q_lens = jnp.ones((t_loc,), jnp.int32)
    cu_q = jnp.arange(t_loc + 1, dtype=jnp.int32)
    pi = jnp.zeros((t_loc,), jnp.int32)
    dist = jnp.array([t_loc, t_loc, t_loc], jnp.int32)

    with (
        mock.patch.object(lowtok_opts_mod, "resolve_lowtok_opts", side_effect=_spy_resolve),
        mock.patch.object(ep_moe, "select_decode_moe_regime", side_effect=_mock_select),
        mock.patch.object(ep_moe, "lowtok_ep_moe_decode_shared", side_effect=_mock_lowtok),
        mock.patch("rtp_llm.tpu.worker.modules.base.linear.quantized_linear_tpu", return_value=None),
        mock.patch("rtp_llm.tpu.worker.modules.base.linear.fp8_decode_linear_w8a16", side_effect=lambda x_i, w_i, *a, **kw: jnp.zeros((int(x_i.shape[0]), int(w_i.shape[0])), jnp.float32)),
        mock.patch("jax.lax.axis_index", return_value=jnp.int32(0)),
    ):
        run_layer_core(
            x, lw, None, mn, mr, None, tk, has_idx=False, is_moe=True, eval_ep_moe_fn=eval_ep_moe, geom=geom, dsa=_MockDsa(),
            tok_pos=jnp.zeros((t_loc,), jnp.int32), tok_seq=jnp.arange(t_loc, dtype=jnp.int32), tok_valid=jnp.ones((t_loc,), jnp.bool_),
            seq_lens=seq_lens, q_lens=q_lens, cu_q_lens=cu_q, page_indices=pi, dist=dist, s_b=t_loc, p_b=1,
            k_scale=1.0, parity=False, use_tpu=True, is_decode=True, tp_axis=None, tp_size=1, ep_axis="dp", ep_size=2,
            p_axis=None, p_size=1, kv_axis=None, ppr=2, cp_method="allgather", fake_uniform=True, decode_tuning=tuning,
        )

    assert captured_regime == [256]
    assert captured_lt == [{"enabled": True, "row_tile": 16, "vmem_fraction": 0.6, "use_w13_parts_ring": False, "in_kernel_topk": False}]


def test_no_env_reads_and_zero_get_in_decode_files() -> None:
    glm53_dir = _REPO_ROOT / "rtp_llm" / "tpu" / "worker" / "models" / "glm53"
    new_decode = [
        glm53_dir / "decode_contracts.py",
        glm53_dir / "decode_meta.py",
        glm53_dir / "decode_graph.py",
        glm53_dir / "spec_2graph_real.py",
        glm53_dir / "draft_round_fn.py",
        glm53_dir / "futures.py",
        _REPO_ROOT / "rtp_llm" / "tpu" / "worker" / "modules" / "base" / "head_ops.py",
    ]
    for p in new_decode:
        text = p.read_text(encoding="utf-8")
        assert "os.environ" not in text and "os.getenv" not in text, f"{p} must not touch env vars"
        tree = ast.parse(text, filename=str(p))
        for node in ast.walk(tree):
            if type(node) is ast.Call and type(node.func) is ast.Attribute and node.func.attr == "get":
                raise AssertionError(f"forbidden .get() call in {p}:{node.lineno}")
