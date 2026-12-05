# -*- coding: utf-8 -*-
"""CPU-JAX unit tests for Qwen3.8 decode pool merge (write_set, owner_local), kv_len_buckets, and key invariance."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import numpy as np

import _qwen_test_ckpt as qck
from _test_helpers import require_jax
from rtp_llm.tpu.worker.kernels import gmm as k_gmm
from rtp_llm.tpu.worker.models.qwen38 import (
    decode_opts,
    decode_rs,
    pools_store,
    rs_layout,
    weights_pools as qwl,
)

_COLL_RE = re.compile(r"^\s*%?[\w.\-]+\s*=\s*(.+?)\s+(all-gather|reduce-scatter|all-reduce)\(")


def _collective_stats(hlo_text: str) -> Dict[str, Any]:
    counts = {"all-gather": 0, "reduce-scatter": 0, "all-reduce": 0}
    max_elems = {"all-gather": 0, "reduce-scatter": 0, "all-reduce": 0}
    for line in hlo_text.splitlines():
        m = _COLL_RE.match(line)
        if m is None:
            continue
        kind = m.group(2)
        counts[kind] += 1
        for sm in re.finditer(r"[a-z0-9]+\[([0-9,]+)\]", m.group(1)):
            dims = [int(x) for x in sm.group(1).split(",") if x]
            elems = 1
            for d in dims:
                elems *= d
            if elems > max_elems[kind]:
                max_elems[kind] = elems
    return {"counts": counts, "max_elems": max_elems}


def _make_rs_stack(
    tmp_path: Path, name: str, *, seed: int = 23, sharded_store: bool = False,
    opts_cfg: Any = None, ep: bool = True, kv_blocks: int = 32, state_slots: int = 16, p_max: int = 8,
) -> Tuple[Any, Any, Any, Any, List[Any], Any]:
    jax, jnp, devs = require_jax(4)
    devs4 = devs[:4]
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / name), cfg, seed=seed)
    dw = qwl.load_qwen38_device_weights(ckpt, cfg, devices=devs4, ple_placement="cpu", verify=False)
    sw = qwl.DeviceLeafSegmentWeights(dw, cfg, projection_merged=True)
    mesh4 = jax.sharding.Mesh(np.asarray(devs4, dtype=object), (rs_layout._RS_AXIS,))
    store = pools_store.Qwen38PoolStore(
        cfg, jnp, state_slots=state_slots, ple_slots=state_slots, kv_num_blocks=kv_blocks, page_tokens=16,
        arrays=None, put=jax.device_put, device_of=sw.device_of,
        jax_mod=jax, mesh=(mesh4 if sharded_store else None), pool_axis=(rs_layout._RS_AXIS if sharded_store else None),
    )
    opts = decode_opts.parse_decode_opts(opts_cfg)
    rs = decode_rs.Qwen38RegimeSDecode(
        cfg, store, sw, n=4, kv_num_blocks=kv_blocks, page_tokens=16, state_slots=state_slots, ple_slots=state_slots,
        gmm_fn=qck.ep_jax_gmm, ep=ep, buckets=(4, 8), devices=devs4, p_max=p_max, opts=opts,
    )
    return jax, cfg, sw, store, devs4, rs


def test_default_compile_keys_invariant() -> None:
    """Verify default Qwen38DecodeOpts adds zero suffixes to legacy DecodeCompileKey and warmup."""
    d = decode_opts.Qwen38DecodeOpts()
    assert d.is_default()
    assert d.compile_key_suffix() == ()
    ck = decode_rs.DecodeCompileKey("decode", ((True, True),), 4, 1, 8)
    assert ck.has_fresh and not ck.capture_tok0 and not ck.has_ragged


def test_row_rank_aligned_and_select_kv_cap_properties() -> None:
    """Property-test row_rank_aligned and select_kv_cap across aligned, pad, and misaligned cases."""
    # n=4, blocks_per_rank=8 (0..7, 8..15, 16..23, 24..31), slots_per_rank=4 (0..3, 4..7, 8..11, 12..15)
    assert rs_layout.row_rank_aligned(8, 4, [5, 5, 5, 5], [1, 5, 9, 13], [[1, 31], [9, 31], [17, 31], [25, 31]], 4, pad_page=31)
    # Pad slot==0 is allowed on any rank without reading r*slots_per_rank.
    assert rs_layout.row_rank_aligned(8, 4, [5, 0, 5, 0], [1, 0, 9, 0], [[1, 2], [0], [17], [0]], 4, page_tokens=16, pad_page=31)
    # Misaligned page on rank 0 referencing rank 1 block 9 -> False (kvl=18 makes page index 1 live).
    assert not rs_layout.row_rank_aligned(8, 4, [18, 5, 5, 5], [1, 5, 9, 13], [[1, 9], [10, 31], [17, 31], [25, 31]], 4, page_tokens=16, pad_page=31, q=1)
    # Misaligned slot on rank 1 referencing rank 2 slot 9 -> False.
    assert not rs_layout.row_rank_aligned(8, 4, [5, 5, 5, 5], [1, 9, 9, 13], [[1], [10], [17], [25]], 4, page_tokens=16, pad_page=31)
    # select_kv_cap selects tightest page cap >= ceil(max_kv/pt), capped at p_max.
    assert rs_layout.select_kv_cap((32, 64, 128), 20, 16, 16) == 2
    assert rs_layout.select_kv_cap((32, 64, 128), 50, 16, 16) == 4
    assert rs_layout.select_kv_cap((32, 64, 128), 200, 16, 16) == 16
    assert rs_layout.select_kv_cap((), 20, 16, 16) == 16


def test_decode_pool_merge_six_step_parity_q1_q3_and_fallback(tmp_path: Path) -> None:
    """Verify legacy, write_set, owner_local, and misaligned fallback agree across 6 steps (q=1 and q=3 ragged)."""
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        _, _, _, _, _, rs_leg = _make_rs_stack(tmp_path, "leg", sharded_store=False, opts_cfg={"decode_pool_merge": "legacy"})
        _, _, _, _, _, rs_ws = _make_rs_stack(tmp_path, "ws", sharded_store=False, opts_cfg={"decode_pool_merge": "write_set"})
        _, _, _, _, _, rs_ol = _make_rs_stack(tmp_path, "ol", sharded_store=True, opts_cfg={"decode_pool_merge": "owner_local"})

        # Build aligned 4-rank sequences (slots 1,5,9,13; rank blocks [0..7],[8..15],[16..23],[24..30]).
        slots_al = [1, 5, 9, 13]
        bts_al = ((0, 1), (8, 9), (16, 17), (24, 25))
        outputs: Dict[str, List[np.ndarray]] = {"leg": [], "ws": [], "ol": []}

        for step in range(4):
            pos0 = 2 + step
            b1 = qck.q38_batch(
                (10 + step, 20 + step, 30 + step, 40 + step),
                (pos0, pos0 + 1, pos0, pos0 + 2),
                (pos0, pos0 + 1, pos0, pos0 + 2),
                (1, 1, 1, 1),
                (0, 1, 2, 3, 4),
                bts_al,
                "decode",
            )
            for key, rs in (("leg", rs_leg), ("ws", rs_ws), ("ol", rs_ol)):
                outputs[key].append(np.asarray(rs.try_forward(b1, [1, 1, 1, 1], slots_al), dtype=np.float32))

        # Two ragged q=3 verify steps (ql=[3, 2, 3, 1], 9 active tokens).
        for step in range(2):
            off = 6 + step * 3
            toks = tuple((100 + i + step) for i in range(9))
            poss = (off, off + 1, off + 2, off + 1, off + 2, off, off + 1, off + 2, off + 2)
            b_rag = qck.q38_batch(toks, poss, (off, off + 1, off, off + 2), (3, 2, 3, 1), (0, 3, 5, 8, 9), bts_al, "decode")
            for key, rs in (("leg", rs_leg), ("ws", rs_ws), ("ol", rs_ol)):
                outputs[key].append(np.asarray(rs.try_forward(b_rag, [3, 2, 3, 1], slots_al, enumerating=True), dtype=np.float32))

        for s_idx in range(6):
            np.testing.assert_allclose(outputs["ws"][s_idx], outputs["leg"][s_idx], atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(outputs["ol"][s_idx], outputs["leg"][s_idx], atol=1e-5, rtol=1e-5)

        # Verify legacy key invariance when opts are default.
        k_leg, _ = rs_leg._get_group_fn(rs_leg._layer_groups[0].sig, rs_leg._group_meta[0][1], 4, 1, rs_leg._group_meta[0][2])
        assert k_leg == ("decode", rs_leg._layer_groups[0].sig, (4, 1, 8))

        # Misaligned pages on owner_local (rank 0 reads rank 1 block 10) must fall back safely to write_set & match legacy.
        bts_mis = ((0, 10), (8, 1), (16, 17), (24, 25))
        b_mis = qck.q38_batch((55, 66, 77, 88), (18, 18, 10, 10), (18, 18, 10, 10), (1, 1, 1, 1), (0, 1, 2, 3, 4), bts_mis, "decode")
        assert rs_ol._select_pool_merge_mode(True, [18, 18, 10, 10], slots_al, bts_mis, q=1) == "write_set"
        y_mis_leg = np.asarray(rs_leg.try_forward(b_mis, [1, 1, 1, 1], slots_al), dtype=np.float32)
        y_mis_ol = np.asarray(rs_ol.try_forward(b_mis, [1, 1, 1, 1], slots_al), dtype=np.float32)
        np.testing.assert_allclose(y_mis_ol, y_mis_leg, atol=1e-5, rtol=1e-5)


def test_hlo_collective_bounds_write_set_and_owner_local(tmp_path: Path) -> None:
    """Assert write_set drops full-pool AR and owner_local emits zero pool collectives."""
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        jax, _, _, _, _, rs_leg = _make_rs_stack(tmp_path, "hlo_leg", sharded_store=False, ep=False, kv_blocks=64, state_slots=32, opts_cfg={"decode_pool_merge": "legacy"})
        _, _, _, _, _, rs_ws = _make_rs_stack(tmp_path, "hlo_ws", sharded_store=False, ep=False, kv_blocks=64, state_slots=32, opts_cfg={"decode_pool_merge": "write_set"})
        _, _, _, _, _, rs_ol = _make_rs_stack(tmp_path, "hlo_ol", sharded_store=True, ep=False, kv_blocks=64, state_slots=32, opts_cfg={"decode_pool_merge": "owner_local"})

        for rs in (rs_leg, rs_ws, rs_ol):
            rs.ensure_weights_placed()

        sds = jax.ShapeDtypeStruct
        xp = rs_leg._xp
        h_s = sds((4, int(rs_leg._cfg.hc_dim)), xp.float32, sharding=rs_leg._shard_b)
        bt_s = sds((4, 8), xp.int32, sharding=rs_leg._repl)
        kvl_s = sds((4,), xp.int32, sharding=rs_leg._repl)
        sl_s = sds((4,), xp.int32, sharding=rs_leg._repl)
        fr_s = sds((4,), xp.bool_, sharding=rs_leg._repl)
        rp_s = sds((3, 4, 1), xp.int32, sharding=rs_leg._repl)
        ob_s = sds((3, 4), xp.int32, sharding=rs_leg._repl)
        pd_s = sds((4, len(rs_leg._ple_layers), 1, int(rs_leg._cfg.ple_embed_dim)), xp.float32, sharding=rs_leg._shard_b)

        def _grp_hlo(rs: Any, grp_idx: int, mode: str, sh_p: bool) -> Dict[str, Any]:
            st_sh = rs._shard_b if sh_p else rs._repl
            pm = {k: {l: sds(tuple(int(d) for d in a.shape), a.dtype, sharding=st_sh) for l, a in tbl.items()} for k, tbl in rs._store._by_kind.items()}
            grp = rs._layer_groups[grp_idx]
            w_g, sp_g, p_geom, p_sl_g, p_sc_g = rs._group_meta[grp_idx]
            _, fn = rs._get_group_fn(grp.sig, sp_g, 4, 1, p_geom, sharded_pool=sh_p, pool_merge_mode=mode)
            comp = fn.lower(h_s, rs._group_state_rs(grp, pm, sharded_pool=False), w_g, (bt_s, kvl_s, sl_s, fr_s, rp_s, ob_s, pd_s, p_sl_g, p_sc_g)).compile()
            return _collective_stats(comp.as_text())

        for g_idx in range(len(rs_leg._layer_groups)):
            c_leg = _grp_hlo(rs_leg, g_idx, "legacy", False)
            c_ws = _grp_hlo(rs_ws, g_idx, "write_set", False)
            c_ol = _grp_hlo(rs_ol, g_idx, "owner_local", True)

            assert c_leg["counts"]["all-reduce"] >= 1
            assert c_ws["counts"]["all-reduce"] == 0
            # write_set gathers only O(b=4) rows vs legacy full-pool AR (8x cut on GDN state_slots=32, 256x+ on QSA kv_blocks=64).
            assert c_ws["max_elems"]["all-gather"] * 4 < c_leg["max_elems"]["all-reduce"]
            assert c_ws["max_elems"]["all-gather"] <= c_leg["max_elems"]["all-reduce"] // 8
            assert c_ol["counts"]["all-reduce"] == 0 and c_ol["counts"]["all-gather"] == 0 and c_ol["counts"]["reduce-scatter"] == 0


def test_kv_len_buckets_zero_recompile_and_warmup_ladder(tmp_path: Path) -> None:
    """Verify kv_len_buckets + warmup pps_ladder selects small p_max with zero runtime recompile."""
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        _, _, _, _, _, rs = _make_rs_stack(
            tmp_path, "kvl_bks", sharded_store=False, kv_blocks=64, state_slots=16, p_max=16,
            opts_cfg={"decode_kv_len_buckets": [32, 128], "decode_pin_pools": True},
        )
        warmed = rs.warmup(buckets=(4,), q_ladder=(1,))
        assert warmed
        warm_p_caps = {item[2] for item in warmed}
        assert warm_p_caps == {2, 8, 16}
        n_exec = int(rs._layer_exec.stats()["unique_executables"])

        # Short batch (max kv = 18 -> cap p=2 pages = 32 toks) and medium batch (kv = 90 -> cap p=8 pages = 128 toks).
        b_short = qck.q38_batch((1, 2, 3, 4), (10, 12, 14, 17), (10, 12, 14, 17), (1, 1, 1, 1), (0, 1, 2, 3, 4), ((0,), (4,), (8,), (12,)), "decode")
        b_med = qck.q38_batch((5, 6, 7, 8), (85, 86, 87, 89), (85, 86, 87, 89), (1, 1, 1, 1), (0, 1, 2, 3, 4), (tuple(range(6)), tuple(range(6, 12)), tuple(range(12, 18)), tuple(range(18, 24))), "decode")
        assert rs._effective_p_max(b_short, 1) == 2
        assert rs._effective_p_max(b_med, 1) == 8

        rs.try_forward(b_short, [1, 1, 1, 1], [1, 2, 3, 4])
        rs.try_forward(b_med, [1, 1, 1, 1], [1, 2, 3, 4])
        assert int(rs._layer_exec.stats()["unique_executables"]) == n_exec
        assert Path(decode_rs.__file__).read_text(encoding="utf-8").count("\n") <= 999
