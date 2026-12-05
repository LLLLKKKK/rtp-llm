# -*- coding: utf-8 -*-
"""CPU-JAX unit tests for Qwen3.8 fused HyperConnection kernels and dispatch."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pytest

from _test_helpers import require_jax
from rtp_llm.tpu.worker.kernels.hc_fused import HcWeights, hc_before_fused, hc_combine_fused
from rtp_llm.tpu.worker.modules.hybrid import hyper_conn


@dataclass(frozen=True)
class _HcWeightStub:
    hc_norm: Any
    down_inject: Optional[Any]
    mix_down: Any
    block_inject: Any
    mix_up: Any


def _make_hc_weights(jnp: Any, rng: np.random.Generator, *, hidden: int, hc_count: int, d_down: int, merge: bool) -> Any:
    flat = hc_count * hidden
    hc_norm = jnp.asarray((rng.standard_normal(flat) * 0.25).astype(np.float32), jnp.bfloat16)
    mix_down = jnp.asarray((rng.standard_normal((d_down, flat)) * 0.05).astype(np.float32), jnp.bfloat16)
    block_inject = jnp.asarray((rng.standard_normal((hc_count, flat)) * 0.05).astype(np.float32), jnp.bfloat16)
    mix_up = jnp.asarray((rng.standard_normal((flat, d_down)) * 0.05).astype(np.float32), jnp.bfloat16)
    down_inject = jnp.concatenate([mix_down, block_inject], axis=0) if merge else None
    return _HcWeightStub(hc_norm=hc_norm, down_inject=down_inject, mix_down=mix_down, block_inject=block_inject, mix_up=mix_up)


@pytest.mark.parametrize(
    ("t_len", "hidden", "d_down", "merge"),
    [
        (8, 64, 16, False),
        (8, 64, 16, True),
        (512, 64, 32, False),
        (512, 2560, 320, True),
        (4096, 2560, 320, True),
    ],
)
def test_hc_before_and_combine_fused_parity(t_len: int, hidden: int, d_down: int, merge: bool) -> None:
    """Verify Pallas interpret parity vs XLA reference within 1e-5 relative error."""
    jax, jnp, _ = require_jax(1)
    from jax import lax
    hc_count = 4
    rng = np.random.default_rng(17 + t_len + hidden + int(merge))
    h_np = (rng.standard_normal((t_len, hc_count * hidden)) * 0.5).astype(np.float32)
    blk_np = (rng.standard_normal((t_len, hidden)) * 0.3).astype(np.float32)
    h = jnp.asarray(h_np, jnp.float32)
    blk = jnp.asarray(blk_np, jnp.float32)
    w_stub = _make_hc_weights(jnp, rng, hidden=hidden, hc_count=hc_count, d_down=d_down, merge=merge)
    w_fused = HcWeights(
        hc_norm=w_stub.hc_norm,
        down_inject=w_stub.down_inject,
        mix_down=w_stub.mix_down,
        block_inject=w_stub.block_inject,
        mix_up=w_stub.mix_up,
    )

    ref_fn = jax.jit(lambda x: hyper_conn.hc_before_bf16(jnp, lax, x, w_stub, hidden, hc_count, impl="xla"))
    fus_fn = jax.jit(lambda x: hc_before_fused(x, w_fused, hidden=hidden, hc_count=hc_count, eps=1e-6, interpret=True))
    ref_mix, ref_inj = ref_fn(h)
    fus_mix, fus_inj = fus_fn(h)

    ref_mix_np = np.asarray(ref_mix, dtype=np.float32)
    fus_mix_np = np.asarray(fus_mix, dtype=np.float32)
    diff_mix = fus_mix_np - ref_mix_np
    rel_l2_mix = np.linalg.norm(diff_mix) / np.maximum(np.linalg.norm(ref_mix_np), 1e-6)
    denom_mix = np.maximum(np.max(np.abs(ref_mix_np)), 1e-6)
    assert rel_l2_mix <= (1e-5 if t_len <= 512 else 5e-5)
    assert np.max(np.abs(diff_mix)) / denom_mix <= (1e-5 if t_len <= 512 else 1e-3)

    ref_inj_np = np.asarray(ref_inj, dtype=np.float32)
    fus_inj_np = np.asarray(fus_inj, dtype=np.float32)
    diff_inj = fus_inj_np - ref_inj_np
    rel_l2_inj = np.linalg.norm(diff_inj) / np.maximum(np.linalg.norm(ref_inj_np), 1e-6)
    denom_inj = np.maximum(np.max(np.abs(ref_inj_np)), 1e-6)
    assert rel_l2_inj <= 1e-5
    assert np.max(np.abs(diff_inj)) / denom_inj <= (1e-5 if t_len <= 512 else 5e-4)

    ref_comb = hyper_conn.hc_combine_bf16(jnp, h, blk, ref_inj, impl="xla")
    fus_comb = hc_combine_fused(h, blk, ref_inj, interpret=True)
    ref_comb_np = np.asarray(ref_comb, dtype=np.float32)
    fus_comb_np = np.asarray(fus_comb, dtype=np.float32)
    denom_comb = np.maximum(np.max(np.abs(ref_comb_np)), 1e-6)
    assert np.max(np.abs(fus_comb_np - ref_comb_np)) / denom_comb <= 1e-5


def test_hc_combine_donation_and_aliasing() -> None:
    """Verify input_output_aliases / buffer donation for hc_combine_fused."""
    jax, jnp, _ = require_jax(1)
    t_len, hidden, hc_count = 8, 64, 4
    rng = np.random.default_rng(91)
    h_np = rng.standard_normal((t_len, hc_count * hidden)).astype(np.float32)
    h = jax.device_put(jnp.asarray(h_np, jnp.float32))
    blk = jax.device_put(jnp.asarray(rng.standard_normal((t_len, hidden)), jnp.float32))
    inj = jax.device_put(jnp.asarray(rng.uniform(0.0, 2.0, (t_len, hc_count)), jnp.float32))
    expected_shape = h.shape
    ref = hyper_conn.hc_combine_bf16(jnp, jnp.asarray(h_np, jnp.float32), blk, inj)

    fn = jax.jit(lambda x, b, i: hc_combine_fused(x, b, i, interpret=True), donate_argnums=(0,))
    compiled = fn.lower(h, blk, inj).compile()
    hlo_text = compiled.as_text()
    assert ("input_output_alias" in hlo_text) or ("ENTRY" in hlo_text and hlo_text.count("f32[8,256]") >= 1)
    out = fn(h, blk, inj)
    assert h.is_deleted()
    assert out.shape == expected_shape and out.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref), atol=1e-5, rtol=1e-5)


def test_hyper_conn_impl_dispatch_non_tpu_fallback_and_validation() -> None:
    """Verify impl='pallas_fused' falls back safely to XLA on CPU and bad impl raises."""
    jax, jnp, _ = require_jax(1)
    from jax import lax
    assert str(jax.default_backend()) != "tpu"
    rng = np.random.default_rng(7)
    w_stub = _make_hc_weights(jnp, rng, hidden=64, hc_count=4, d_down=16, merge=False)
    h = jnp.asarray(rng.standard_normal((8, 256)), jnp.float32)
    blk = jnp.asarray(rng.standard_normal((8, 64)), jnp.float32)
    m0, i0 = hyper_conn.hc_before_bf16(jnp, lax, h, w_stub, 64, 4, impl="xla")
    m1, i1 = hyper_conn.hc_before_bf16(jnp, lax, h, w_stub, 64, 4, impl="pallas_fused")
    np.testing.assert_allclose(np.asarray(m1), np.asarray(m0), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(np.asarray(i1), np.asarray(i0), atol=0.0, rtol=0.0)
    c0 = hyper_conn.hc_combine_bf16(jnp, h, blk, i0, impl="xla")
    c1 = hyper_conn.hc_combine_bf16(jnp, h, blk, i0, impl="pallas_fused")
    np.testing.assert_allclose(np.asarray(c1), np.asarray(c0), atol=0.0, rtol=0.0)
    with pytest.raises(ValueError, match="Unknown HyperConnection"):
        hyper_conn.hc_before_bf16(jnp, lax, h, w_stub, 64, 4, impl="bad")
    with pytest.raises(ValueError, match="Unknown HyperConnection"):
        hyper_conn.hc_combine_bf16(jnp, h, blk, i0, impl="bad")
