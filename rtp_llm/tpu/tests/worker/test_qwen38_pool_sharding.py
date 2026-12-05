# -*- coding: utf-8 -*-
"""Standalone CPU-JAX unit tests for Qwen3.8 axis-0 pool sharding, mesh alias, and on-device RS sync."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import numpy as np
import pytest

import _fake_jax as fj
import _qwen_test_ckpt as qck
from _test_helpers import require_jax
from rtp_llm.tpu.worker.models.qwen38 import pool_sharding as ps, pools_store
from rtp_llm.tpu.worker.runtime import spmd_mesh


def test_sharded_pool_spec_validation_and_partition_spec() -> None:
    """Verify ShardedPoolSpec divisibility checks, ShardedSlotMeta, and pool_partition_spec."""
    _, _, _ = require_jax(1)
    from jax.sharding import PartitionSpec as P

    spec = ps.ShardedPoolSpec(
        pool_axis="cp",
        num_shards=8,
        kv_num_blocks=64,
        state_slots=64,
        ple_conv_slots=64,
        page_tokens=128,
    )
    meta = spec.slot_meta()
    assert meta == ps.ShardedSlotMeta(slots_per_rank=8, blocks_per_rank=8)
    assert ps.pool_partition_spec(P, "cp") == P("cp")
    assert ps.pool_partition_spec(P, "tp") == P("tp")
    assert ps.pool_partition_spec(P, None) == P()

    with pytest.raises(ValueError, match="kv_num_blocks"):
        ps.ShardedPoolSpec("cp", 8, 63, 64, 64, 128)
    with pytest.raises(ValueError, match="state_slots"):
        ps.ShardedPoolSpec("tp", 8, 64, 65, 64, 128)
    with pytest.raises(ValueError, match="num_shards"):
        ps.ShardedPoolSpec("cp", 0, 64, 64, 64, 128)


def test_alias_pool_on_mesh_zero_copy_pointer_identity() -> None:
    """Verify alias_pool_on_mesh preserves identical shard buffer pointers across cp/tp/b meshes."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    m_cp = Mesh(np.asarray(devs, dtype=object), ("cp",))
    m_tp = Mesh(np.asarray(devs, dtype=object), ("tp",))
    m_b = Mesh(np.asarray(devs, dtype=object), ("b",))

    host = np.arange(64 * 16, dtype=np.float32).reshape(64, 16)
    arr_cp = jax.device_put(jnp.asarray(host), NamedSharding(m_cp, P("cp")))
    arr_tp = ps.alias_pool_on_mesh(jax, arr_cp, m_tp, "tp")
    arr_b = ps.alias_pool_on_mesh(jax, arr_tp, m_b, "b")

    ptrs_cp = [s.data.unsafe_buffer_pointer() for s in arr_cp.addressable_shards]
    ptrs_tp = [s.data.unsafe_buffer_pointer() for s in arr_tp.addressable_shards]
    ptrs_b = [s.data.unsafe_buffer_pointer() for s in arr_b.addressable_shards]
    assert ptrs_cp == ptrs_tp == ptrs_b
    np.testing.assert_array_equal(np.asarray(jax.device_get(arr_b)), host)


def test_sharded_slot_read_write_and_local_page_rows_all_slots() -> None:
    """Verify sharded_slot_read/write and local_page_rows across all 64 slots on 8 CPU devices."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.asarray(devs, dtype=object), ("cp",))
    meta = ps.ShardedSlotMeta(slots_per_rank=8, blocks_per_rank=4)
    pool_sh = NamedSharding(mesh, P("cp"))
    repl_sh = NamedSharding(mesh, P())

    pool = jax.device_put(jnp.zeros((64, 6), dtype=jnp.float32), pool_sh)
    ref = np.zeros((64, 6), dtype=np.float32)

    def _step(pool_shard: Any, slot_arr: Any, val_arr: Any) -> Tuple[Any, Any]:
        rk = jax.lax.axis_index("cp")
        sl = slot_arr.reshape(())
        upd = ps.sharded_slot_write(jnp, pool_shard, val_arr, sl, rk, meta)
        got = ps.sharded_slot_read(jnp, jax.lax, upd, sl, rk, meta, "cp")
        return upd, got

    step_fn = jax.jit(
        spmd_mesh.shard_map_compat(
            jax,
            _step,
            mesh=mesh,
            in_specs=(P("cp"), P(), P()),
            out_specs=(P("cp"), P()),
        )
    )

    for sl in range(64):
        val = np.full((6,), float(sl + 100), dtype=np.float32)
        ref[sl] = val
        pool, got = step_fn(
            pool,
            jax.device_put(jnp.int32(sl), repl_sh),
            jax.device_put(jnp.asarray(val), repl_sh),
        )
        np.testing.assert_allclose(np.asarray(jax.device_get(got)), val, atol=1e-6)

    np.testing.assert_allclose(np.asarray(jax.device_get(pool)), ref, atol=1e-6)

    # Also test single-rank (axis_name=None) read fallback.
    single_got = ps.sharded_slot_read(
        jnp,
        jax.lax,
        jnp.asarray(ref),
        jnp.int32(17),
        jnp.int32(0),
        meta,
        None,
    )
    np.testing.assert_allclose(np.asarray(single_got), ref[17], atol=1e-6)

    # Verify local_page_rows + mode='drop' scatter across 8 ranks (32 blocks x 16 tokens = 512 rows).
    page_tokens = 16
    kv_pool = jax.device_put(jnp.zeros((32, page_tokens, 4), dtype=jnp.float32), pool_sh)
    global_rows = np.array([-1, 0, 15, 64, 65, 255, 511, 512], dtype=np.int32)
    row_vals = np.arange(len(global_rows) * 4, dtype=np.float32).reshape(len(global_rows), 4) + 1.0

    def _write_rows(kv_shard: Any, grows: Any, vals: Any) -> Any:
        rk = jax.lax.axis_index("cp")
        loc_ix = ps.local_page_rows(jnp, grows, page_tokens, rk, meta)
        flat = kv_shard.reshape(-1, 4).at[loc_ix].set(vals, mode="drop")
        return flat.reshape(kv_shard.shape)

    kv_out = jax.jit(
        spmd_mesh.shard_map_compat(
            jax,
            _write_rows,
            mesh=mesh,
            in_specs=(P("cp"), P(), P()),
            out_specs=P("cp"),
        )
    )(kv_pool, jax.device_put(jnp.asarray(global_rows), repl_sh), jax.device_put(jnp.asarray(row_vals), repl_sh))
    kv_flat = np.asarray(jax.device_get(kv_out)).reshape(-1, 4)
    kv_ref = np.zeros((32 * page_tokens, 4), dtype=np.float32)
    for i, gr in enumerate(global_rows):
        if 0 <= gr < 32 * page_tokens:
            kv_ref[gr] = row_vals[i]
    np.testing.assert_allclose(kv_flat, kv_ref, atol=1e-6)


def test_verify_donated_alias_bytes() -> None:
    """Verify verify_donated_alias_bytes passes on donated sharded pool and fails on shortfall."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.asarray(devs, dtype=object), ("cp",))
    sh = NamedSharding(mesh, P("cp"))
    pool = jax.device_put(jnp.zeros((64, 16), dtype=jnp.float32), sh)
    x = jnp.ones((16,), dtype=jnp.float32)

    fn = jax.jit(lambda a, p: (a + 1.0, p.at[0].set(a)), donate_argnums=(1,))
    comp = fn.lower(x, pool).compile()
    expected_shard_bytes = (64 // 8) * 16 * 4

    ps.verify_donated_alias_bytes(comp, expected_shard_bytes)
    with pytest.raises(RuntimeError, match="alias mismatch"):
        ps.verify_donated_alias_bytes(comp, expected_shard_bytes + 1)


def _assert_read_jits_no_collective(jax_mod: Any, store: Any) -> None:
    seen_keys: set[Any] = set()
    for tbl in (store.gdn_conv, store.gdn_recurrent, store.ple_conv, store.ring):
        for arr in tbl.values():
            for sh in arr.addressable_shards:
                ck = (tuple(sh.data.shape), str(sh.data.dtype), sh.device)
                if ck in store._slot_read_jits and ck not in seen_keys:
                    seen_keys.add(ck)
                    hlo = store._slot_read_jits[ck].lower(sh.data, jax_mod.device_put(np.int32(0), sh.device)).as_text().lower()
                    assert "all-gather" not in hlo and "all-to-all" not in hlo and "collective" not in hlo
    assert seen_keys == set(store._slot_read_jits.keys()) and len(seen_keys) > 0


@pytest.mark.parametrize("spec", [(), ("b",), ("cp",), (None, "tp"), ("cp", "tp")])
def test_pool_store_slot_io_no_repl_allgather(spec: Tuple[Any, ...]) -> None:
    """Verify _read_slot_row_host, warmup_slot_io, zero_slot, snapshot_slot, and restore_slot avoid P() all-gather."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.asarray(devs, dtype=object), ("b",)) if spec == ("b",) else Mesh(np.asarray(devs, dtype=object).reshape(4, 2), ("cp", "tp"))
    sh = NamedSharding(mesh, P(*spec))
    cfg = qck.q38_config()
    rng = np.random.default_rng(113 + len(spec))
    store = pools_store.Qwen38PoolStore(
        cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=8, page_tokens=8,
        arrays=None, put=jax.device_put, device_of=lambda _: devs[0], jax_mod=jax,
    )
    refs: Dict[Tuple[str, int], np.ndarray] = {}
    for kind, tbl in (("gdn_conv", store.gdn_conv), ("gdn_recurrent", store.gdn_recurrent), ("ple_conv", store.ple_conv), ("ring", store.ring)):
        for lyr, arr in list(tbl.items()):
            host = rng.normal(0.0, 1.0, tuple(int(d) for d in arr.shape)).astype(np.float32)
            refs[(kind, int(lyr))] = host
            tbl[lyr] = jax.device_put(jnp.asarray(host), sh)

    read_out_sh: List[Any] = []
    warm_out_sh: List[Any] = []
    phase = ["read"]
    orig_jit = jax.jit

    def _spy_jit(fn: Any, *a: Any, **kw: Any) -> Any:
        osh = kw["out_shardings"] if "out_shardings" in kw else None
        if osh is not None:
            (read_out_sh if phase[0] == "read" else warm_out_sh).append(osh)
        return orig_jit(fn, *a, **kw)

    g0 = int(cfg.gdn_layers[0])
    with patch.object(jax, "jit", side_effect=_spy_jit):
        for sl in (0, 1, 7):
            np.testing.assert_allclose(
                pools_store._read_slot_row_host(store.gdn_conv[g0], sl, jit_cache={}),
                refs[("gdn_conv", g0)][sl],
                atol=1e-6,
            )
        phase[0] = "warm"
        store.warmup_slot_io(0)

    assert read_out_sh == []
    if spec != ():
        assert not any(spmd_mesh._is_named_sharding(s) and not any(s.spec) for s in warm_out_sh)
    _assert_read_jits_no_collective(jax, store)

    comp_events: List[str] = []
    listening = [True]
    jax.monitoring.register_event_listener(
        lambda name, **_kw: comp_events.append(name) if (listening[0] and ("compile" in name or "/jax/core/" in name)) else None
    )
    try:
        snap1 = store.snapshot_slot(1)
        snap7 = store.snapshot_slot(7)
        for kind, map_obj in (("gdn_conv", snap1.gdn_conv), ("gdn_recurrent", snap1.gdn_recurrent), ("ple_conv", snap1.ple_conv), ("ring", snap1.qsa_ring)):
            for lyr, row in map_obj.items():
                np.testing.assert_allclose(row, refs[(kind, lyr)][1], atol=1e-6)
        for kind, map_obj in (("gdn_conv", snap7.gdn_conv), ("gdn_recurrent", snap7.gdn_recurrent), ("ple_conv", snap7.ple_conv), ("ring", snap7.qsa_ring)):
            for lyr, row in map_obj.items():
                np.testing.assert_allclose(row, refs[(kind, lyr)][7], atol=1e-6)
        store.restore_slot(0, snap1)
        snap0 = store.snapshot_slot(0)
        for lyr, row in snap0.gdn_conv.items():
            np.testing.assert_allclose(row, refs[("gdn_conv", lyr)][1], atol=1e-6)
        store.restore_slot(1, snap7)
        snap1b = store.snapshot_slot(1)
        for lyr, row in snap1b.gdn_recurrent.items():
            np.testing.assert_allclose(row, refs[("gdn_recurrent", lyr)][7], atol=1e-6)
    finally:
        listening[0] = False
    assert comp_events == []

    read_calls = [0]
    orig_read = pools_store._read_slot_row_host

    def _count_read(*a: Any, **kw: Any) -> Any:
        read_calls[0] += 1
        return orig_read(*a, **kw)

    with patch.object(pools_store, "_read_slot_row_host", side_effect=_count_read):
        store.zero_slot(0)
        store.zero_slot(7)
    assert read_calls[0] == 0
    for kind, tbl in (("gdn_conv", store.gdn_conv), ("gdn_recurrent", store.gdn_recurrent), ("ple_conv", store.ple_conv), ("ring", store.ring)):
        for lyr, arr in tbl.items():
            np.testing.assert_array_equal(pools_store._read_slot_row_host(arr, 0), np.zeros(arr.shape[1:], dtype=np.float32))
            np.testing.assert_array_equal(pools_store._read_slot_row_host(arr, 7), np.zeros(arr.shape[1:], dtype=np.float32))
            np.testing.assert_allclose(pools_store._read_slot_row_host(arr, 2), refs[(kind, int(lyr))][2], atol=1e-6)


def test_read_slot_row_host_fallbacks_and_pre_post_alias_warmup() -> None:
    """Verify SingleDeviceSharding, FakeQ38Array, StrictMultiHostArray, and pre->post alias warmup."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    host = np.arange(8 * 4, dtype=np.float32).reshape(8, 4)
    arr_sd = jax.device_put(jnp.asarray(host), devs[3])
    np.testing.assert_allclose(pools_store._read_slot_row_host(arr_sd, 5, jit_cache={}), host[5], atol=1e-6)
    np.testing.assert_allclose(pools_store._read_slot_row_host(fj.FakeQ38Array(host, devs[0]), 6), host[6], atol=1e-6)

    fake_jax, all_devs, _ = fj.make_strict_jax(process_index=1, num_processes=2, devs_per_proc=4)
    j_mod, jnp_mod, lax_mod = fj.make_jax_modules(fake_jax)
    with fj.patch_sys_modules({"jax": j_mod, "jax.numpy": jnp_mod, "jax.lax": lax_mod}):
        fmesh = fake_jax.sharding.Mesh(np.asarray(all_devs, dtype=object).reshape(2, 4), ("dp", "tp"))
        for fspec in (("dp", None), ()):
            farr = fj.StrictMultiHostArray(host, sharding=fake_jax.sharding.NamedSharding(fmesh, fspec), addressable=False)
            np.testing.assert_array_equal(pools_store._read_slot_row_host(farr, 3, jit_cache={}), host[3])

    # Pre-alias (SingleDeviceSharding) -> post-alias (NamedSharding P("cp")) warmup_slot_io(0) leaves 0 runtime compiles.
    cfg = qck.q38_config()
    store = pools_store.Qwen38PoolStore(
        cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=8, page_tokens=8,
        arrays=None, put=jax.device_put, device_of=lambda _: devs[0], jax_mod=jax,
    )
    store.warmup_slot_io(0)
    mesh_cp = Mesh(np.asarray(devs, dtype=object), ("cp",))
    for tbl in (store.gdn_conv, store.gdn_recurrent, store.ple_conv, store.ring):
        for lyr, arr in list(tbl.items()):
            tbl[lyr] = ps.alias_pool_on_mesh(jax, arr, mesh_cp, "cp")
            assert tbl[lyr].sharding == NamedSharding(mesh_cp, P("cp"))
    store.warmup_slot_io(0)
    comp_events: List[str] = []
    listening = [True]
    jax.monitoring.register_event_listener(
        lambda name, **_kw: comp_events.append(name) if (listening[0] and ("compile" in name or "/jax/core/" in name)) else None
    )
    try:
        for sl in (0, 1, 7):
            snap = store.snapshot_slot(sl)
            store.restore_slot(sl, snap)
    finally:
        listening[0] = False
    assert comp_events == []


def test_qwen38_read_lock_kv_wait_ready_and_strict_lock_order() -> None:
    """Verify Qwen38Runner read_lock, kv_wait_ready under _rs_pool_lock, and deadlock-free _staged_lock -> _rs_pool_lock order."""
    import concurrent.futures
    import threading
    from types import SimpleNamespace
    from rtp_llm.tpu.worker import server_helpers as sh
    from rtp_llm.tpu.worker.models.qwen38 import config as qcfg, pd_kv_wire, runner as q38r

    r = q38r.Qwen38Runner.__new__(q38r.Qwen38Runner)
    r._staged_lock, r._rs_pool_lock = threading.RLock(), threading.RLock()
    r._pd_adapter, r._decode_rs, r._prefill_spmd = None, None, None
    r._mtp_device_obj, r._ssot_qsa, r._ssot_state = None, None, None
    r.config = {"ssm_state_dtype": "float32", "conv_state_dtype": "bfloat16"}
    r.qwen38_config = SimpleNamespace(
        gdn_layers=(0,), ple_layers=(), full_attn_layers=(1,), ngram_size=2, eos_token_id=0,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=4, linear_value_head_dim=4,
        linear_conv_kernel_dim=3, gdn_conv_dim=24, indexer_compress_ratio=4, indexer_head_dim=8,
        ple_conv_state_len=2, hc_dim=8,
    )
    r.kv_num_blocks, r.kv_page_tokens, r.state_slots = 4, 4, 4

    kv_arr = [np.zeros((4, 4, 2, 4), dtype=np.float32), np.zeros((4, 4, 2, 4), dtype=np.float32)]
    idx_arr = np.zeros((4, 1, 8), dtype=np.float32)
    rec_arr = np.zeros((4, 2, 4, 4), dtype=np.float32)
    conv_arr = np.zeros((4, 24, 2), dtype=np.float32)
    ready_calls: list[int] = []

    class _ReadyArr:
        def __init__(self, inner: np.ndarray) -> None:
            self._inner = inner
            self.shape, self.dtype = inner.shape, inner.dtype
        def __getitem__(self, idx): return self._inner[idx]
        def block_until_ready(self) -> None:
            ready_calls.append(1)
            assert r._rs_pool_lock._is_owned()

    ready_idx = _ReadyArr(idx_arr)
    r._store = SimpleNamespace(
        state_slots=4, gdn_recurrent={0: rec_arr}, gdn_conv={0: conv_arr}, ple_conv={}, indexer={1: ready_idx}, ring={},
    )
    r.pools = SimpleNamespace(
        kv_num_blocks=4, _kv={1: 1}, _indexer={1: 1},
        kv=lambda _l: tuple(kv_arr), replace_kv=lambda _l, k, v: kv_arr.__setitem__(slice(None), [k, v]),
        indexer=lambda _l: ready_idx, replace_indexer=lambda _l, a: None,
        recurrent=lambda _l: rec_arr, conv=lambda _l: conv_arr,
    )
    r._sync_store_to_pools = lambda **_kw: None
    r._sync_pools_to_store = lambda *_a, **_kw: None

    adp = r._pd_kv_wire_adapter()
    for tag in (qcfg.TAG_QSA_KV, qcfg.TAG_INDEXER_K):
        assert adp._descs[tag].read_lock is not None
        assert adp._descs[tag].write_lock is not None

    sh._sync_kv_write_completion(r, [1], qcfg.TAG_INDEXER_K)
    assert len(ready_calls) == 1

    errors: list[BaseException] = []

    def _slot_side() -> None:
        try:
            for _ in range(40):
                with r._staged_lock:
                    with r._rs_pool_lock:
                        r._sync_store_to_pools()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _wire_side() -> None:
        try:
            for _ in range(40):
                raw = pd_kv_wire.kv_wire_read(r, [0], [0], "linear")
                assert len(raw) > 0
                r.kv_wait_ready([1], tag=qcfg.TAG_INDEXER_K)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for f in [ex.submit(_slot_side), ex.submit(_wire_side), ex.submit(_slot_side), ex.submit(_wire_side)]:
            f.result(timeout=10.0)
    assert not errors, errors


def test_qwen38_pd_q1_vs_q4_target_verify_8dev_parity(tmp_path) -> None:
    """8-device CPU-JAX PD prefill->wire->decode parity: Q=4 TargetVerify matches Q=1 across 4 repeats."""
    from pathlib import Path
    from rtp_llm.tpu.protocol import (
        INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_COMPUTE_LM_HEAD,
        INPUT_CU_SEQLENS, INPUT_IS_TARGET_VERIFY, INPUT_LAST_TOKEN_ONLY, INPUT_MODE,
        INPUT_POSITIONS, INPUT_Q_LENS, INPUT_RETURN_SAMPLED_TOKENS, INPUT_SEQ_LENS,
        INPUT_TOKEN_IDS, MODE_DECODE, MODE_PREFILL, OUTPUT_SAMPLED_TOKENS,
    )
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import runner as q38r
    from rtp_llm.tpu.worker.runtime.batch_meta import INPUT_REQUEST_IDS

    require_jax(8)
    all_tags = ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")
    cfg = qck.q38_config(num_attention_heads=8, num_key_value_heads=2, linear_num_key_heads=8, linear_num_value_heads=8, shared_expert_intermediate_size=32)
    ckpt = qck.write_q38_ckpt(str(Path(tmp_path) / "q38_pd_q4"), cfg, seed=20261028)
    pools = {"gdn_state": {"slots": 32}, "qsa_kv": {"num_blocks": 64, "page_size": 16}, "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 32}, "draft_kv": {"num_blocks": 64}}

    def _dec_i32(w: object) -> np.ndarray:
        raw, _, shp = w
        return np.frombuffer(bytes(raw), dtype=np.int32).reshape(tuple(shp))

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        common = {"model_path": ckpt, "pools": pools, "prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [16], "ple_placement": "tpu", "mtp_num_blocks": 64, "reuse_cache": False, "decode_buckets": [1, 8], "segment_rs": 8, "segment_rs_pool": True}
        pf_r, dec_r = q38r.Qwen38Runner({**common, "pd_role": "prefill"}), q38r.Qwen38Runner({**common, "pd_role": "decode"})
        pf_r.init()
        dec_r.init()
        prompt = [10, 20, 30, 40, 50, 60, 70, 80]

        def _import(rid: int, blk: int, sblk: int) -> None:
            cbt = {t: [[sblk]] for t in all_tags}
            pf_r.forward({INPUT_TOKEN_IDS: prompt, INPUT_SEQ_LENS: [0], INPUT_CU_SEQLENS: [0, len(prompt)], INPUT_BLOCK_TABLES: [[blk]], INPUT_CACHE_BLOCK_TABLES: cbt, INPUT_REQUEST_IDS: [rid], INPUT_MODE: MODE_PREFILL, INPUT_LAST_TOKEN_ONLY: True})
            for tag in ("qsa_kv", "indexer_kv", *all_tags):
                b_ids = [blk] if tag in ("qsa_kv", "indexer_kv") else [sblk]
                dec_r.kv_write(b_ids, None, pf_r.kv_read(b_ids, None, tag=tag), tag=tag)

        for i in range(5):
            _import(100 + i, 1 + i, 10 + i)

        q1_toks, cur = [], 5
        for step in range(4):
            res = dec_r.forward({INPUT_TOKEN_IDS: [cur], INPUT_SEQ_LENS: [len(prompt) + step], INPUT_CU_SEQLENS: [0, 1], INPUT_POSITIONS: [len(prompt) + step], INPUT_Q_LENS: [1], INPUT_BLOCK_TABLES: [[1]], INPUT_CACHE_BLOCK_TABLES: {t: [[10]] for t in all_tags}, INPUT_REQUEST_IDS: [100], INPUT_MODE: MODE_DECODE, INPUT_COMPUTE_LM_HEAD: True, INPUT_RETURN_SAMPLED_TOKENS: True})
            cur = int(_dec_i32(res[OUTPUT_SAMPLED_TOKENS]).reshape(-1)[0])
            q1_toks.append(cur)

        tv_in = [5] + q1_toks[:3]
        for i in range(1, 5):
            res = dec_r.forward({INPUT_TOKEN_IDS: tv_in, INPUT_SEQ_LENS: [len(prompt)], INPUT_CU_SEQLENS: [0, 4], INPUT_POSITIONS: [len(prompt) + k for k in range(4)], INPUT_Q_LENS: [4], INPUT_BLOCK_TABLES: [[1 + i]], INPUT_CACHE_BLOCK_TABLES: {t: [[10 + i]] for t in all_tags}, INPUT_REQUEST_IDS: [100 + i], INPUT_MODE: MODE_PREFILL, INPUT_IS_TARGET_VERIFY: True, INPUT_COMPUTE_LM_HEAD: True, INPUT_RETURN_SAMPLED_TOKENS: True})
            assert _dec_i32(res[OUTPUT_SAMPLED_TOKENS]).reshape(-1).tolist() == q1_toks

        _import(106, 7, 16)
        _import(107, 5, 17)
        pf_r.close()
        dec_r.close()


def test_validate_forward_batch_allows_decode_target_verify_and_guards_qlen() -> None:
    """Step-C regression: decode mode with is_target_verify=True accepts q_len>=1 and still rejects q_len<1 or non-tv q_len!=1."""
    from rtp_llm.tpu.protocol import (
        INPUT_BLOCK_TABLES, INPUT_CU_SEQLENS, INPUT_IS_TARGET_VERIFY, INPUT_MODE,
        INPUT_Q_LENS, INPUT_SEQ_LENS, INPUT_TOKEN_IDS, MODE_DECODE, WorkerRequestError,
    )
    from rtp_llm.tpu.worker.runtime import batch_meta

    pools = (batch_meta.PoolGeometry(16, 32),)
    tv_ok = {
        INPUT_MODE: MODE_DECODE, INPUT_IS_TARGET_VERIFY: True,
        INPUT_TOKEN_IDS: [1, 2, 3, 4], INPUT_SEQ_LENS: [5],
        INPUT_Q_LENS: [4], INPUT_CU_SEQLENS: [0, 4], INPUT_BLOCK_TABLES: [[1]],
    }
    batch_meta.validate_forward_batch(tv_ok, pools)
    with pytest.raises(WorkerRequestError, match="decode mode requires q_len == 1"):
        batch_meta.validate_forward_batch({**tv_ok, INPUT_IS_TARGET_VERIFY: False}, pools)
    with pytest.raises(WorkerRequestError, match="decode target-verify requires q_len >= 1"):
        batch_meta.validate_forward_batch(
            {**tv_ok, INPUT_TOKEN_IDS: [], INPUT_Q_LENS: [0], INPUT_CU_SEQLENS: [0, 0]}, pools,
        )


def test_qwen38_validate_dp_seq_ranks_skips_pd_prefill_and_enforces_decode() -> None:
    """Step-C regression: _validate_dp_seq_ranks allows multi-rank block tables on PD prefill, enforces on PD decode/colocated."""
    from types import SimpleNamespace
    from rtp_llm.tpu.worker.models.qwen38 import runner as q38r
    from rtp_llm.tpu.worker.runtime import async_chain

    r = q38r.Qwen38Runner.__new__(q38r.Qwen38Runner)
    r.features = SimpleNamespace(segment_rs=8)
    r.kv_num_blocks, r.kv_page_tokens = 256, 128

    r._spmd_cfg = SimpleNamespace(is_pd_prefill=True, dp_decode_rs=None)
    r._validate_dp_seq_ranks([[0, 32]], [0], [4096])

    r._spmd_cfg = SimpleNamespace(is_pd_prefill=False, dp_decode_rs=8)
    with pytest.raises(async_chain.PreEnqueueError, match="spans multiple DP ranks"):
        r._validate_dp_seq_ranks([[0, 32]], [4096], [1])
