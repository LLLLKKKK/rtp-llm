# -*- coding: utf-8 -*-
"""CPU-JAX unit tests for Qwen3.8 S3 QSA paged sparse attention Pallas kernel v2."""
from __future__ import annotations

import numpy as np
import pytest

from _test_helpers import require_jax
from rtp_llm.tpu.worker.models.qwen38 import qsa_paged_attn as v1
from rtp_llm.tpu.worker.modules.attention import qsa_pallas_v2 as v2


def _make_sparse_inputs(
    jnp: object,
    rng: np.random.Generator,
    *,
    t_loc: int,
    kvh: int,
    kvh_loc: int,
    rep_loc: int,
    s_max: int,
    p_max: int,
    pt: int,
    c_rat: int,
    k_top: int,
    d: int,
    blocks_per_rank: int,
    hit_mode: str = "normal",
    kv_len_override: int | None = None,
) -> tuple:
    pb = pt // c_rat
    ht_loc = kvh_loc * rep_loc
    cfg = v1.QsaPagedAttnConfig(
        num_attention_heads=kvh * rep_loc,
        num_key_value_heads=kvh,
        head_dim=d,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_compress_ratio=c_rat,
        indexer_block_topk=k_top,
        page_tokens=pt,
        p_max=p_max,
        sm_scale=float(d) ** -0.5,
    )
    q_cur = jnp.asarray((rng.standard_normal((t_loc, ht_loc, d)) * 0.4).astype(np.float32), jnp.bfloat16)
    qk_p = jnp.asarray((rng.standard_normal((blocks_per_rank, pt, kvh, d)) * 0.4).astype(np.float32), jnp.bfloat16)
    qv_p = jnp.asarray((rng.standard_normal((blocks_per_rank, pt, kvh, d)) * 0.4).astype(np.float32), jnp.bfloat16)

    page_table_np = np.full((s_max, p_max), -1, dtype=np.int32)
    kv_lens_np = np.zeros((s_max,), dtype=np.int32)
    cursor = 0
    for s in range(s_max):
        max_tok = p_max * pt
        if kv_len_override is not None:
            kv_len = min(max_tok, kv_len_override)
        else:
            kv_len = max(1, min(max_tok, int(rng.integers(max(2, pt // 2), max_tok + 1))))
        kv_lens_np[s] = kv_len
        n_pg = (kv_len + pt - 1) // pt
        for p in range(n_pg):
            page_table_np[s, p] = cursor % blocks_per_rank
            cursor += 1

    seq_np = np.zeros((t_loc,), dtype=np.int32)
    pos_np = np.zeros((t_loc,), dtype=np.int32)
    val_np = np.ones((t_loc,), dtype=np.bool_)
    sel_np = np.full((t_loc, k_top), -1, dtype=np.int32)
    for t in range(t_loc):
        if t >= int(t_loc * 0.9) and hit_mode != "empty":
            val_np[t] = False
            continue
        s = t % s_max
        seq_np[t] = s
        max_pos = max(0, int(kv_lens_np[s]) - 1)
        pos_np[t] = int(rng.integers(0, max_pos + 1))
        max_blk = max(1, (pos_np[t] // c_rat) + 1)
        if hit_mode == "zero":
            # Force zero selected blocks; only tail blocks are attended.
            continue
        elif hit_mode == "one":
            sel_np[t, 0] = 0
        else:
            pick_n = min(k_top, max_blk)
            sel_np[t, :pick_n] = rng.integers(0, max_blk, size=(pick_n,), dtype=np.int32)
    if hit_mode == "empty":
        val_np[:] = False

    return (
        cfg,
        q_cur,
        jnp.asarray(sel_np, jnp.int32),
        jnp.asarray(pos_np, jnp.int32),
        jnp.asarray(seq_np, jnp.int32),
        jnp.asarray(val_np, jnp.bool_),
        qk_p,
        qv_p,
        jnp.asarray(page_table_np, jnp.int32),
        jnp.asarray(kv_lens_np, jnp.int32),
        pb,
    )


def test_build_row_page_bitmasks_property_vs_python_ref() -> None:
    """Property-test uint32 bitmasks against scalar Python reference including bit 31."""
    jax, jnp, _ = require_jax(1)
    rng = np.random.default_rng(101)
    n_qb, bq, k_top, pb, p_max, n_hit = 3, 128, 32, 32, 8, 5
    sel_np = rng.integers(-2, p_max * pb, size=(n_qb, bq, k_top), dtype=np.int32)
    # Explicitly ensure sub-block 31 and 0 appear cleanly.
    sel_np[0, 5, 0] = 2 * pb + 31
    sel_np[0, 5, 1] = 2 * pb + 0
    hit_np = np.tile(np.arange(n_hit, dtype=np.int32)[None, :], (n_qb, 1))
    hit_np[0, 1] = 2

    masks = np.asarray(v2.build_row_page_bitmasks(jnp, jnp.asarray(sel_np), jnp.asarray(hit_np), pb=pb, bq=bq, p_max=p_max))
    masks_nopmax = np.asarray(v2.build_row_page_bitmasks(jnp, jnp.asarray(sel_np), jnp.asarray(hit_np), pb=pb, bq=bq))
    assert masks.dtype == np.uint32
    np.testing.assert_array_equal(masks, masks_nopmax)

    ref = np.zeros((n_qb, n_hit, bq), dtype=np.uint32)
    for qi in range(n_qb):
        for hi in range(n_hit):
            pg = int(hit_np[qi, hi])
            for r in range(bq):
                m = np.uint32(0)
                for b in range(pb):
                    if np.any(sel_np[qi, r] == (pg * pb + b)):
                        m |= np.uint32(1) << np.uint32(b)
                ref[qi, hi, r] = m
    np.testing.assert_array_equal(masks, ref)


@pytest.mark.parametrize(
    ("name", "t_loc", "kvh", "kvh_loc", "rep_loc", "s_max", "p_max", "blocks_per_rank", "kv_h0", "hit_mode", "kv_ov"),
    [
        ("tp_case", 160, 2, 1, 3, 2, 4, 8, 1, "normal", 390),
        ("cp_case", 128, 2, 2, 12, 1, 4, 8, 0, "normal", 411),
        ("smax_8_ragged", 256, 2, 1, 3, 8, 4, 32, 0, "normal", 275),
        ("zero_hits_tail_only", 64, 2, 1, 3, 2, 4, 8, 0, "zero", 300),
        ("single_hit", 64, 2, 1, 3, 2, 4, 8, 0, "one", 200),
        ("empty_all_invalid", 128, 2, 1, 3, 2, 4, 8, 0, "empty", 200),
        ("gt_128_pages_chunk_boundary", 128, 1, 1, 3, 1, 140, 144, 0, "normal", 140 * 128 - 17),
    ],
)
def test_paged_sparse_attn_v2_vs_v1_and_jax_ref(
    name: str, t_loc: int, kvh: int, kvh_loc: int, rep_loc: int,
    s_max: int, p_max: int, blocks_per_rank: int, kv_h0: int, hit_mode: str, kv_ov: int | None,
) -> None:
    """Compare v2 interpret=True against v1 Pallas and exact pure-JAX sparse reference."""
    del name
    jax, jnp, _ = require_jax(1)
    from jax import lax

    rng = np.random.default_rng(77 + t_loc + kvh_loc + s_max + p_max)
    k_top = 64 if p_max <= 8 else 16
    cfg, q_cur, sel_cur, pos_cur, seq_cur, val_cur, qk_p, qv_p, page_table, kv_lens, _ = _make_sparse_inputs(
        jnp, rng,
        t_loc=t_loc, kvh=kvh, kvh_loc=kvh_loc, rep_loc=rep_loc,
        s_max=s_max, p_max=p_max, pt=128, c_rat=4, k_top=k_top, d=128,
        blocks_per_rank=blocks_per_rank, hit_mode=hit_mode, kv_len_override=kv_ov,
    )
    rank_i32 = jnp.int32(0)

    o_v2, lse_v2 = v2.paged_sparse_attn_v2(
        jax, jnp, lax, cfg, q_cur, sel_cur, pos_cur, seq_cur, val_cur, qk_p, qv_p,
        page_table, kv_lens, rank_i32, jnp.int32(kv_h0),
        blocks_per_rank=blocks_per_rank, kvh_loc=kvh_loc, rep_loc=rep_loc, interpret=True,
    )
    o_v1, lse_v1 = v1._paged_sparse_attn_pallas(
        jax, jnp, lax, cfg, q_cur, sel_cur, pos_cur, seq_cur, val_cur, qk_p, qv_p,
        page_table, kv_lens, rank_i32, jnp.int32(kv_h0),
        blocks_per_rank=blocks_per_rank, kvh_loc=kvh_loc, rep_loc=rep_loc, interpret=True,
    )
    o_jx, lse_jx = v1._paged_sparse_attn_jax(
        jnp, lax, cfg, q_cur, sel_cur, pos_cur, seq_cur, val_cur, qk_p, qv_p,
        page_table, kv_lens, rank_i32, jnp.int32(kv_h0),
        blocks_per_rank=blocks_per_rank, kvh_loc=kvh_loc, rep_loc=rep_loc,
    )

    o_v2_np = np.asarray(o_v2, dtype=np.float32)
    o_v1_np = np.asarray(o_v1, dtype=np.float32)
    o_jx_np = np.asarray(o_jx, dtype=np.float32)
    assert np.max(np.abs(o_v2_np - o_v1_np)) <= 2e-3
    assert np.max(np.abs(o_v2_np - o_jx_np)) <= 2e-3

    lse2 = np.asarray(lse_v2, dtype=np.float32)
    lse1 = np.asarray(lse_v1, dtype=np.float32)
    live = (lse1 > -1e20) | (lse2 > -1e20)
    if np.any(live):
        assert np.max(np.abs(lse2[live] - lse1[live])) <= 2e-3
    else:
        np.testing.assert_array_equal(lse2, lse1)
