# -*- coding: utf-8 -*-
"""L3 CPU + 4-device CPU-JAX unit tests for ``FixedBlockTableSSOT`` and ``IBlockTableSSOT``."""

from __future__ import annotations

import base64
import importlib.util
from multiprocessing import shared_memory
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from _test_helpers import require_jax
from rtp_llm.tpu.protocol_fixed import (
    FixedStepHeader,
    MODE_DECODE,
    MODE_PREFILL,
    NULL_BLOCK_ID,
    compute_fixed_step_buffer_spec,
    pack_fixed_step_buffer_spec,
    pack_fixed_step_header,
    pack_tcp_step_frame,
    unpack_fixed_step_buffer_spec,
    unpack_fixed_step_header,
)
from rtp_llm.tpu.worker.core import (
    DeviceBlockTableView,
    FixedBlockTableSSOT,
    FixedRingRunnerMixin,
    PAD_BLOCK_SLOT,
    PoolAddrMode,
    PoolSSOTSpec,
    TransportCoords,
    stateless_transport_coords,
)

_REPO_ROOT = str(Path(__file__).resolve().parents[4])


def _ring_ptrs(ssot: FixedBlockTableSSOT, r: int) -> tuple:
    return tuple(arr[r].ctypes.data for arr in (ssot._host_bt, ssot._host_seq_lens, ssot._host_kv_ends, ssot._host_q_lens, ssot._host_cu_q, ssot._host_active_mask, ssot._host_linear_slots, ssot._host_fresh_mask, ssot._host_tok_ids, ssot._host_positions, ssot._host_tok_seq_id))


def test_identity_and_stateless_rank_coords_and_bounds() -> None:
    ssot_id = FixedBlockTableSSOT(PoolSSOTSpec(tag="full", num_blocks=64, page_tokens=16, p_max=8, s_max=4, t_max=32, kv_ranks=1))
    assert ssot_id.addr_mode == PoolAddrMode.IDENTITY
    c_id = ssot_id.resolve_transport_coords([1, 5, 63, 0, NULL_BLOCK_ID])
    assert type(c_id) is TransportCoords and c_id.tag == "full"
    assert np.array_equal(c_id.block_ids, [1, 5, 63, 0, 0]) and np.array_equal(c_id.rank_indices, np.zeros(5, np.int32)) and np.array_equal(c_id.local_slots, [1, 5, 63, 0, 0])

    ssot_sh = FixedBlockTableSSOT(PoolSSOTSpec(tag="mla_kv", num_blocks=64, page_tokens=16, p_max=8, s_max=4, t_max=32, kv_ranks=4, blocks_per_rank=16))
    assert ssot_sh.addr_mode == PoolAddrMode.STATELESS_RANK and ssot_sh.blocks_per_rank == 16
    c_sh = ssot_sh.resolve_transport_coords([0, 1, 15, 16, 17, 31, 32, 63, NULL_BLOCK_ID])
    exp_b = np.array([0, 1, 15, 16, 17, 31, 32, 63, 0], dtype=np.int32)
    assert np.array_equal(c_sh.block_ids, exp_b) and np.array_equal(c_sh.rank_indices, exp_b // 16) and np.array_equal(c_sh.local_slots, exp_b % 16)

    ssot_sh.validate_bounds([[1, 16, 63, NULL_BLOCK_ID], [2, 3, 4]])
    for bad, pat in (([[1] * 9], "width"), ([[1, 64]], "out of bounds"), ([[1, -2]], "out of bounds")):
        with pytest.raises(ValueError, match=pat):
            ssot_sh.validate_bounds(bad)
    with pytest.raises(ValueError, match="out of bounds"):
        ssot_sh.resolve_transport_coords([64])


def test_zero_host_alloc_and_fixed_shape_invariance() -> None:
    spec = PoolSSOTSpec(tag="full", num_blocks=256, page_tokens=16, p_max=16, s_max=8, t_max=64, kv_ranks=1, ring_depth=3)
    ssot = FixedBlockTableSSOT(spec)
    init_ptrs = {r: _ring_ptrs(ssot, r) for r in range(spec.ring_depth)}
    rng, s_bucket, t_bucket = np.random.default_rng(12345), 8, 64
    for step in range(100):
        n_act, p_act = int(rng.integers(1, s_bucket + 1)), int(rng.integers(1, spec.p_max + 1))
        q_lens = rng.integers(1, (t_bucket // n_act) + 1, size=(n_act,), dtype=np.int32)
        cu_q = np.concatenate([[0], np.cumsum(q_lens, dtype=np.int32)])
        t_act = int(cu_q[-1])
        seq_lens = rng.integers(0, 100, size=(n_act,), dtype=np.int32)
        bt = rng.integers(-1, spec.num_blocks, size=(n_act, p_act), dtype=np.int32)
        toks = rng.integers(1, 32000, size=(t_act,), dtype=np.int32)
        pos = rng.integers(0, 2048, size=(t_act,), dtype=np.int32)
        view = ssot.stage_step_inplace(token_ids=toks, positions=pos, seq_lens=seq_lens, cu_q=cu_q, block_tables=bt, t_bucket=t_bucket, s_bucket=s_bucket)
        assert type(view) is DeviceBlockTableView and view.ring_idx == step % spec.ring_depth
        assert view.block_table_d.shape == (s_bucket, spec.p_max) and view.cu_q_d.shape == (s_bucket + 1,)
        assert all(a.shape == (s_bucket,) for a in (view.seq_lens_d, view.kv_ends_d, view.q_lens_d, view.active_mask_d, view.linear_slots_d, view.fresh_mask_d))
        assert all(a.shape == (t_bucket,) for a in (view.token_ids_d, view.positions_d, view.tok_seq_id_d))
        assert _ring_ptrs(ssot, view.ring_idx) == init_ptrs[view.ring_idx]
        assert np.all(view.block_table_d[:n_act, :p_act] == np.maximum(bt, PAD_BLOCK_SLOT))
        if p_act < spec.p_max:
            assert np.all(view.block_table_d[:, p_act:] == PAD_BLOCK_SLOT)
        if n_act < s_bucket:
            assert np.all(view.block_table_d[n_act:, :] == PAD_BLOCK_SLOT) and np.all(~view.active_mask_d[n_act:]) and np.all(~view.fresh_mask_d[n_act:])
        if t_act < t_bucket:
            assert np.all(view.token_ids_d[t_act:] == 0)


def test_async_ring_isolation_and_linear_fresh_mask() -> None:
    ssot = FixedBlockTableSSOT(PoolSSOTSpec(tag="full", num_blocks=128, page_tokens=16, p_max=4, s_max=4, t_max=16, ring_depth=3))
    v0 = ssot.stage_step_inplace(token_ids=[10, 11, 12], positions=[0, 1, 0], seq_lens=[0, 16], cu_q=[0, 2, 3], block_tables=[[11, 12], [21, NULL_BLOCK_ID]], linear_block_tables=[[5, NULL_BLOCK_ID], [9, 10]], t_bucket=16, s_bucket=4)
    snap0 = (v0.block_table_d.copy(), v0.linear_slots_d.copy(), v0.fresh_mask_d.copy())
    v1 = ssot.stage_step_inplace(token_ids=[20, 21], positions=[5, 6], seq_lens=[5, 0], cu_q=[0, 1, 2], block_tables=[[31], [41]], linear_block_tables=[[13], [14]], t_bucket=16, s_bucket=4)
    v2 = ssot.stage_step_inplace(token_ids=[30], positions=[9], seq_lens=[9], cu_q=[0, 1], block_tables=[[51, 52, 53]], linear_block_tables=[[17]], t_bucket=16, s_bucket=4)
    assert (v0.ring_idx, v1.ring_idx, v2.ring_idx) == (0, 1, 2)
    assert np.array_equal(v0.block_table_d, snap0[0]) and np.array_equal(v0.linear_slots_d, snap0[1]) and np.array_equal(v0.fresh_mask_d, snap0[2])
    assert np.array_equal(v0.linear_slots_d, [5, 10, 0, 0]) and np.array_equal(v0.fresh_mask_d, [True, False, False, False])
    assert np.array_equal(v0.kv_ends_d, [2, 17, 0, 0]) and np.array_equal(v0.tok_seq_id_d[:4], [0, 0, 1, 0])
    v3 = ssot.stage_step_inplace(token_ids=[99], positions=[0], seq_lens=[0], cu_q=[0, 1], block_tables=[[77]], t_bucket=16, s_bucket=4)
    assert v3.ring_idx == 0 and v3.block_table_d[0, 0] == 77 and v3.block_table_d[1, 0] == 0


def test_shm_attach_and_tcp_fallback_direct_l0() -> None:
    shm_name = f"rtp_ssot_l3_{os.getpid()}"
    shm_spec = compute_fixed_step_buffer_spec(shm_name, epoch=0, max_seqs=4, max_blocks_per_seq=6, max_tokens=16, group_tags=("full", "linear"), max_in_flight=2)
    shm = shared_memory.SharedMemory(name=shm_name, create=True, size=shm_spec.total_bytes)
    try:
        assert shm.buf is not None
        slot, base = 2, shm_spec.slot_offset(2)
        np.frombuffer(shm.buf, np.int32, 16, base + shm_spec.off_token_ids)[:5] = [101, 102, 103, 104, 105]
        np.frombuffer(shm.buf, np.int32, 48, base + shm_spec.off_positions).reshape(3, 16)[:, :5] = np.arange(15, dtype=np.int32).reshape(3, 5)
        np.frombuffer(shm.buf, np.int32, 4, base + shm_spec.off_seq_lens)[:2] = [0, 32]
        np.frombuffer(shm.buf, np.int32, 5, base + shm_spec.off_cu_seqlens)[:3] = [0, 3, 5]
        bt = np.frombuffer(shm.buf, np.int32, 48, base + shm_spec.off_block_tables).reshape(2, 4, 6)
        bt[0, :2, :3], bt[1, :2, :3] = [[7, 8, NULL_BLOCK_ID], [9, 10, 11]], [[3, NULL_BLOCK_ID, NULL_BLOCK_ID], [4, 5, NULL_BLOCK_ID]]
        del bt
        hdr = FixedStepHeader(0, slot, 1, MODE_PREFILL, 2, 5, 3, 2, 3, False, False, False, False, 1)
        ssot = FixedBlockTableSSOT(PoolSSOTSpec(tag="full", num_blocks=64, page_tokens=16, p_max=6, s_max=4, t_max=16, ring_depth=3))
        ssot.attach_shm_ring(shm_spec)
        view = ssot.stage_step_inplace(header=hdr, t_bucket=16, s_bucket=4)
        assert view.positions_d.shape == (3, 16) and np.array_equal(view.positions_d[:, :5], np.arange(15, dtype=np.int32).reshape(3, 5))
        assert np.array_equal(view.block_table_d[:2, :3], [[7, 8, 0], [9, 10, 11]])
        assert np.array_equal(view.linear_slots_d, [3, 5, 0, 0]) and np.array_equal(view.fresh_mask_d, [True, False, False, False])

        tcp_frame = pack_tcp_step_frame(
            FixedStepHeader(1, 0, 2, MODE_DECODE, 2, 2, 1, 2, 2, False, False, False, False, 2),
            token_ids_bytes=np.array([201, 202], np.int32).tobytes(), positions_bytes=np.array([10, 40], np.int32).tobytes(),
            seq_lens_bytes=np.array([10, 40], np.int32).tobytes(), cu_seqlens_bytes=np.array([0, 1, 2], np.int32).tobytes(),
            block_tables_bytes=np.array([[[12, NULL_BLOCK_ID], [13, 14]], [[6, NULL_BLOCK_ID], [7, 8]]], np.int32).tobytes(),
        )
        v_tcp = ssot.stage_step_inplace(tcp_frame=tcp_frame, t_bucket=16, s_bucket=4)
        assert v_tcp.positions_d.shape == (16,) and np.array_equal(v_tcp.token_ids_d[:2], [201, 202])
        assert np.array_equal(v_tcp.block_table_d[:2, :2], [[12, 0], [13, 14]]) and np.array_equal(v_tcp.linear_slots_d, [6, 8, 0, 0])
        ssot.close()
    finally:
        shm.close()
        shm.unlink()


def test_cross_process_l2_writer_to_l3_ssot_shm_integration() -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("ENV-SKIP: torch unavailable in worker env for L2 FixedStepRingWriter subprocess")

    producer_code = (
        "import base64, sys, torch\n"
        "from rtp_llm.tpu.protocol_fixed import MODE_PREFILL, NULL_BLOCK_ID, pack_fixed_step_buffer_spec, pack_fixed_step_header\n"
        "from rtp_llm.tpu.engine.proxy.fixed_step_buffer import FixedStepRingWriter\n"
        "w = FixedStepRingWriter(max_seqs=4, max_blocks_per_seq=6, max_tokens=16, group_tags=('full', 'linear'), max_in_flight=2)\n"
        "bt = torch.tensor([[[5, 6, NULL_BLOCK_ID], [7, 8, 9]], [[2, NULL_BLOCK_ID, NULL_BLOCK_ID], [3, 4, NULL_BLOCK_ID]]], dtype=torch.int32)\n"
        "hdr, tcp = w.write_step_inplace(\n"
        "    step_id=77, mode=MODE_PREFILL,\n"
        "    token_ids=torch.tensor([11, 12, 13, 14], dtype=torch.int32),\n"
        "    positions=torch.arange(12, dtype=torch.int32).view(3, 4),\n"
        "    seq_lens=torch.tensor([0, 16], dtype=torch.int32),\n"
        "    q_lens=torch.tensor([3, 1], dtype=torch.int32),\n"
        "    block_tables=bt,\n"
        ")\n"
        "assert tcp is None\n"
        "sys.stdout.write(base64.b64encode(pack_fixed_step_buffer_spec(w.spec)).decode('ascii') + '\\n')\n"
        "sys.stdout.write(base64.b64encode(pack_fixed_step_header(hdr)).decode('ascii') + '\\n')\n"
        "sys.stdout.flush()\n"
        "sys.stdin.readline()\n"
        "w.retire_slot(hdr.slot_idx, hdr.generation)\n"
        "w.close()\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = _REPO_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.Popen(
        [sys.executable, "-c", producer_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    spec_line = proc.stdout.readline().strip() if proc.stdout else ""
    hdr_line = proc.stdout.readline().strip() if proc.stdout else ""
    if not spec_line or not hdr_line:
        err = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        raise AssertionError(f"L2 producer failed to emit spec/header: {err}")

    spec = unpack_fixed_step_buffer_spec(base64.b64decode(spec_line))
    hdr = unpack_fixed_step_header(base64.b64decode(hdr_line))
    ssot = FixedBlockTableSSOT(
        PoolSSOTSpec(tag="full", num_blocks=64, page_tokens=16, p_max=6, s_max=4, t_max=16, ring_depth=3)
    )
    try:
        ssot.attach_shm_ring(spec)
        view = ssot.stage_step_inplace(header=hdr, t_bucket=16, s_bucket=4)
        assert np.array_equal(view.token_ids_d[:4], np.array([11, 12, 13, 14], dtype=np.int32))
        assert view.positions_d.shape == (3, 16)
        assert np.array_equal(view.block_table_d[:2, :3], np.array([[5, 6, 0], [7, 8, 9]], dtype=np.int32))
        assert np.array_equal(view.linear_slots_d, np.array([2, 4, 0, 0], dtype=np.int32))
        assert np.array_equal(view.fresh_mask_d, np.array([True, False, False, False]))
        ssot.detach_shm_ring()
    finally:
        if proc.stdin:
            proc.stdin.write("ACK\n")
            proc.stdin.flush()
        rc = proc.wait(timeout=10)
        stderr_txt = proc.stderr.read() if proc.stderr else ""
    assert rc == 0, f"L2 producer exited {rc}: {stderr_txt}"
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=spec.shm_name, create=False)


def test_4device_cpu_jax_zero_recompile_delta() -> None:
    jax, jnp, devs = require_jax(min_devices=4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.asarray(devs[:4], dtype=object).reshape(2, 2), ("dp", "tp"))
    num_blocks, p_max, s_bucket, t_bucket = 64, 8, 4, 16
    ssot = FixedBlockTableSSOT(
        PoolSSOTSpec(tag="full", num_blocks=num_blocks, page_tokens=16, p_max=p_max, s_max=s_bucket, t_max=t_bucket, kv_ranks=1, ring_depth=3),
        sharding=NamedSharding(mesh, P("dp", None)), seq_sharding=NamedSharding(mesh, P("dp")), tok_sharding=NamedSharding(mesh, P()), jax_mod=jax,
    )
    tok_sh = NamedSharding(mesh, P())
    kv_pool = jax.device_put(np.arange(num_blocks * 4, dtype=np.float32).reshape(num_blocks, 4), tok_sh)
    lin_pool = jax.device_put(np.ones((32, 4), dtype=np.float32) * 5.0, tok_sh)

    @jax.jit
    def sim_step(kv_p, lin_p, bt_d, seq_d, act_d, lin_slots_d, fresh_d, tok_d):
        kv_sum = jnp.sum(jnp.where(((bt_d > 0) & act_d[:, None])[:, :, None], kv_p[bt_d], 0.0), axis=(1, 2))
        lin_sum = jnp.sum(jnp.where(act_d[:, None], jnp.where(fresh_d[:, None], 0.0, lin_p[lin_slots_d]), 0.0), axis=1)
        return kv_sum + lin_sum + (jnp.sum(tok_d).astype(jnp.float32) * 0.0) + (seq_d.astype(jnp.float32) * 0.0)

    vw = ssot.stage_step_inplace(token_ids=[1, 2, 3, 4], positions=[0, 1, 2, 3], seq_lens=[0, 16], cu_q=[0, 2, 4], block_tables=[[1, 2], [3, 4]], linear_block_tables=[[1], [2]], t_bucket=t_bucket, s_bucket=s_bucket)
    sim_step(kv_pool, lin_pool, vw.block_table_d, vw.seq_lens_d, vw.active_mask_d, vw.linear_slots_d, vw.fresh_mask_d, vw.token_ids_d).block_until_ready()
    base_cache = sim_step._cache_size()
    scenarios = (
        ([0], [0, 1], [[5]], [[3]]),
        ([0, 32, 128], [0, 4, 5, 6], [[6, 7], [8, 9, 10], [11]], [[4], [5], [6]]),
        ([256, 512, 0, 16], [0, 1, 2, 3, 4], [[1, 2, 3, 4], [12, 13], [14], [15, 16]], [[7], [8], [9], [10]]),
        ([0, 0], [0, 8, 16], [[1, 17, 18, 19, 20], [2, 21]], [[11], [12]]),
        ([64], [0, 10], [[30, 31, 32, 33, 34, 35, 36, 37]], [[15]]),
    )
    for idx, (seqs, cu, bt, lin) in enumerate(scenarios):
        tt = cu[-1]
        v = ssot.stage_step_inplace(token_ids=list(range(1, tt + 1)), positions=list(range(tt)), seq_lens=seqs, cu_q=cu, block_tables=bt, linear_block_tables=lin, t_bucket=t_bucket, s_bucket=s_bucket)
        out = sim_step(kv_pool, lin_pool, v.block_table_d, v.seq_lens_d, v.active_mask_d, v.linear_slots_d, v.fresh_mask_d, v.token_ids_d)
        out.block_until_ready()
        assert sim_step._cache_size() - base_cache == 0, f"unexpected recompile at scenario {idx}"
        out_np = np.asarray(jax.device_get(out))
        for r_i, s_val in enumerate(seqs):
            assert np.isclose(out_np[r_i], float(np.sum(np.asarray(kv_pool)[np.asarray(bt[r_i], np.int32)])) + (0.0 if s_val == 0 else 20.0), atol=1e-4)


def _count_xla_compiles(jax_mod, fn):
    events = []
    jax_mod.monitoring.register_event_duration_secs_listener(lambda name, dur, **kw: events.append(name) if "backend_compile_duration" in name else None)
    before = len(events)
    fn()
    return len(events) - before


def test_ssot_stateless_block_loc_and_resolve_into() -> None:
    ssot = FixedBlockTableSSOT(PoolSSOTSpec(tag="full", num_blocks=64, page_tokens=16, p_max=8, s_max=4, t_max=32, kv_ranks=4, blocks_per_rank=16))
    for b in (0, 1, 15, 16, 17, 31, 63):
        assert ssot.rank_for_block(b) == b // 16 and ssot.local_slot_for_block(b) == b % 16 and ssot.block_loc(b) == (b // 16, b % 16)
    assert ssot.block_loc(NULL_BLOCK_ID) == (0, 0)
    with pytest.raises(ValueError, match="out of bounds"):
        ssot.rank_for_block(64)
    with pytest.raises(ValueError, match="out of bounds"):
        ssot.local_slot_for_block(-2)

    out_b, out_r, out_s = np.zeros((8,), np.int32), np.zeros((8,), np.int32), np.zeros((8,), np.int32)
    ptrs = (out_b.ctypes.data, out_r.ctypes.data, out_s.ctypes.data)
    cnt = ssot.resolve_transport_coords_into([3, 19, 35], out_b, out_r, out_s, pad_to=8, pad_rank=4, pad_slot=0)
    assert cnt == 3 and (out_b.ctypes.data, out_r.ctypes.data, out_s.ctypes.data) == ptrs
    assert np.array_equal(out_r, [0, 1, 2, 4, 4, 4, 4, 4]) and np.array_equal(out_s, [3, 3, 3, 0, 0, 0, 0, 0])
    c_dir = stateless_transport_coords("linear", [5, NULL_BLOCK_ID], num_blocks=16, kv_ranks=1)
    assert c_dir.tag == "linear" and np.array_equal(c_dir.local_slots, np.array([5, 0], dtype=np.int32))


def test_pd_wire_ssot_transport_coords_and_bucketed_zero_recompile() -> None:
    jax, jnp, devs = require_jax(min_devices=4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.runtime import kv_pools, pd_wire

    mesh = Mesh(np.asarray(devs[:4], dtype=object).reshape(4, 1), ("dp", "tp"))
    sh_pool = NamedSharding(mesh, P("dp", None, None, None, None))
    ssot = FixedBlockTableSSOT(PoolSSOTSpec(tag="full", num_blocks=32, page_tokens=4, p_max=8, s_max=4, t_max=16, kv_ranks=4, blocks_per_rank=8))

    class _SsotTestPool(kv_pools.SsotBackedPool):
        def __init__(self) -> None:
            self.num_layers, self.physical_ranks, self.pages_per_rank, self.num_pages, self.page_size, self.num_kv_heads, self.head_dim = 2, 4, 8, 32, 4, 2, 8
            self.mesh, self.sharding, self.ssot = mesh, sh_pool, ssot
            self.layers = [jax.device_put(jnp.zeros((4, 8, 4, 4, 8), dtype=jnp.bfloat16), sh_pool) for _ in range(2)]
        def block_shape(self):
            return (4, 2, 2, 8)
        def replace_layer(self, lyr: int, val) -> None:
            self.layers[lyr] = val
        def replace_all(self, vals) -> None:
            self.layers = list(vals)

    pool = _SsotTestPool()
    ps, hg, pk, d_al = pool.block_shape()
    hd = pool.head_dim
    _pay = lambda nb, off: (((np.arange(2 * nb * ps * hg * pk * hd, dtype=np.uint16) + off) % 0x3F00 + 0x3F80).reshape(2, nb, ps, hg, pk, d_al)).tobytes()

    pay4 = _pay(4, 1)
    pd_wire.spmd_write_blocks(pool, [1, 9, 17, 25], [0, 1], pay4, ssot=ssot)
    assert np.array_equal(np.frombuffer(pd_wire.spmd_read_blocks(pool, [1, 9, 17, 25], [0, 1], ssot=ssot), np.uint16), np.frombuffer(pay4, np.uint16))

    pay3 = _pay(3, 7)
    assert _count_xla_compiles(jax, lambda: pd_wire.spmd_write_blocks(pool, [2, 10, 18], [0, 1], pay3, ssot=ssot)) == 0
    assert _count_xla_compiles(jax, lambda: pd_wire.spmd_read_blocks(pool, [2, 10, 18], [0, 1], ssot=ssot)) == 0
    assert np.array_equal(np.frombuffer(pd_wire.spmd_read_blocks(pool, [2, 10, 18], [0, 1], ssot=ssot), np.uint16), np.frombuffer(pay3, np.uint16))

    kv_pools.copy_spmd_blocks(pool, [1, 9, 1, 9], [3, 19, 4, 20])
    assert _count_xla_compiles(jax, lambda: kv_pools.copy_spmd_blocks(pool, [1, 9, 1], [5, 21, 6])) == 0
    kv_pools.zero_spmd_blocks(pool, [3, 19, 5, 21])
    assert _count_xla_compiles(jax, lambda: kv_pools.zero_spmd_blocks(pool, [4, 20, 6])) == 0
    h0 = np.asarray(jax.device_get(pool.layers[0]), dtype=np.float32)
    assert np.all(h0[0, 3] == 0.0) and np.all(h0[2, 3] == 0.0) and np.any(h0[0, 1] != 0.0)

    sh_rep = NamedSharding(mesh, P())
    ssot_id = FixedBlockTableSSOT(PoolSSOTSpec(tag="linear", num_blocks=16, page_tokens=4, p_max=4, s_max=4, t_max=16))
    dev_arr = jax.device_put(jnp.zeros((16, 4, 8), dtype=jnp.bfloat16), sh_rep)
    b4, b3 = np.arange(4 * 4 * 8, dtype=np.uint16).tobytes(), (np.arange(3 * 4 * 8, dtype=np.uint16) + 13).tobytes()
    dev_arr = pd_wire.write_device_blocks(dev_arr, np.array([1, 2, 3, 4], np.int32), b4, ssot=ssot_id)
    assert pd_wire.read_device_blocks(dev_arr, np.array([1, 2, 3, 4], np.int32), ssot=ssot_id) == b4
    def _w3():
        nonlocal dev_arr
        dev_arr = pd_wire.write_device_blocks(dev_arr, np.array([5, 6, 7], np.int32), b3, ssot=ssot_id)
    assert _count_xla_compiles(jax, _w3) == 0 and _count_xla_compiles(jax, lambda: pd_wire.read_device_blocks(dev_arr, np.array([5, 6, 7], np.int32), ssot=ssot_id)) == 0
    dev_arr_box = [dev_arr]
    adapter = pd_wire.PdKvWireAdapter([pd_wire.TagWireDesc(tag="linear", num_blocks=lambda: 16, known_layers=lambda: (0,), get_arrays=lambda _l: (dev_arr_box[0],), set_arrays=lambda _l, a: dev_arr_box.__setitem__(0, a[0]), ssot=ssot_id)])
    saved = adapter.kv_read([5, 6, 7], [0], tag="linear")
    assert saved == b3
    adapter.kv_write([5, 6, 7], [0], bytes(len(saved)), tag="linear")
    assert adapter.kv_read([5, 6, 7], [0], tag="linear") == bytes(len(saved))
    adapter.kv_write([5, 6, 7], [0], saved, tag="linear")
    assert adapter.kv_read([5, 6, 7], [0], tag="linear") == b3


def test_fixed_ring_runner_mixin_lifecycle() -> None:
    shm_name = f"rtp_mixin_{os.getpid()}"
    shm_spec = compute_fixed_step_buffer_spec(shm_name, epoch=3, max_seqs=4, max_blocks_per_seq=4, max_tokens=16, group_tags=("full",), max_in_flight=2)
    shm = shared_memory.SharedMemory(name=shm_name, create=True, size=shm_spec.total_bytes)
    class _Runner(FixedRingRunnerMixin):
        def __init__(self) -> None:
            self.closed = False
            self.ssot = None
        def _ensure_ssots_for_spec(self, spec) -> None:
            if self.ssot is None:
                self.ssot = FixedBlockTableSSOT(PoolSSOTSpec("full", 16, 4, spec.max_blocks_per_seq, spec.max_seqs, spec.max_tokens))
        def _ssot_specs_for(self, spec=None):
            return ((self.ssot, "full"),)
        def _before_close(self) -> None:
            self.closed = True
    r = _Runner()
    try:
        assert r.supports_fixed_step and r._attached_ring() == {}
        r.init_fixed_ring(shm_spec)
        ring = r._attached_ring()
        assert 3 in ring and r.ssot is not None and r.ssot._shm is not None
        r.close()
        assert r.closed and r.ssot._shm is None
    finally:
        shm.close()
        shm.unlink()


def test_batch_meta_fixed_rpa_stager_and_last_token_zero_recompile() -> None:
    jax, jnp, devs = require_jax(min_devices=4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.protocol import INPUT_CU_SEQLENS, INPUT_LAST_TOKEN_ONLY
    from rtp_llm.tpu.worker.runtime import batch_meta

    stager = batch_meta.FixedRpaMetaStager(s_max=4, p_max=6, ring_depth=3)
    ptrs = (stager._bt.ctypes.data, stager._kvl.ctypes.data, stager._valid.ctypes.data, stager._dist.ctypes.data)
    rng = np.random.default_rng(99)
    for _ in range(30):
        n, p = int(rng.integers(1, 5)), int(rng.integers(1, 7))
        bt, kvl = rng.integers(-1, 20, size=(n, p), dtype=np.int32), rng.integers(1, 32, size=(n,), dtype=np.int32)
        meta = stager.stage_inplace(bt, kvl, 16, jnp, s_bucket=4, p_max=6, use_jax=False)
        assert (stager._bt.ctypes.data, stager._kvl.ctypes.data, stager._valid.ctypes.data, stager._dist.ctypes.data) == ptrs
        assert meta.bt_safe.shape == (24,) and meta.valid_row.shape == (4,) and meta.kvl_safe.shape == (4,)
        exp_valid = np.any((bt >= 0) & (bt < 16), axis=-1)
        assert np.array_equal(meta.valid_row[:n], exp_valid) and int(meta.n_valid) == int(exp_valid.sum())

    meta_host = batch_meta.build_rpa_decode_meta(bt, kvl, 16, jnp, s_bucket=4, p_max=6)
    assert meta_host.valid_row.shape == (4,) and meta_host.bt_safe.shape == (24,) and meta_host.kvl_safe.shape == (4,)

    mesh = Mesh(np.asarray(devs[:4], dtype=object).reshape(2, 2), ("dp", "tp"))
    hidden_d = jax.device_put(jnp.arange(16 * 8, dtype=jnp.float32).reshape(16, 8), NamedSharding(mesh, P("dp", None)))
    batch_meta.maybe_slice_last_token_device(hidden_d, {INPUT_LAST_TOKEN_ONLY: True, INPUT_CU_SEQLENS: [0, 3, 7, 10, 16]}, total_rows=16, s_bucket=4).block_until_ready()

    def _run_lt_steps() -> None:
        for cu, tot in (([0, 2], 2), ([0, 1, 5], 5), ([0, 4, 6, 9], 9), ([0, 3, 6, 8, 12], 12)):
            res = batch_meta.maybe_slice_last_token_device(hidden_d, {INPUT_LAST_TOKEN_ONLY: True, INPUT_CU_SEQLENS: cu}, total_rows=tot, s_bucket=4)
            res.block_until_ready()
            assert res.shape == (4, 8)

    assert _count_xla_compiles(jax, _run_lt_steps) == 0


def test_spmd_runner_front_and_future_map_zero_alloc_zero_recompile() -> None:
    jax, jnp, devs = require_jax(min_devices=4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.protocol import INPUT_BLOCK_TABLES, INPUT_CU_SEQLENS, INPUT_POSITIONS, INPUT_Q_LENS, INPUT_SEQ_LENS, INPUT_TOKEN_IDS
    from rtp_llm.tpu.worker.runtime import spmd_runner

    runner = spmd_runner.TpuSpmdRunner({"async_token_subst": True})
    runner._init_async_runner({"async_token_subst": True}, capacity=16, row_width=1)
    sc = runner._front_scratch
    ptrs = (sc.cu_orig.ctypes.data, sc.tok_ids.ctypes.data, sc.pos.ctypes.data, sc.seq_lens.ctypes.data)
    front1, ord1, cu1 = runner.parse_forward_front(
        {INPUT_TOKEN_IDS: [10, 11, 12, 13], INPUT_POSITIONS: [0, 1, 2, 5], INPUT_CU_SEQLENS: [0, 3, 4], INPUT_SEQ_LENS: [0, 5], INPUT_Q_LENS: [3, 1], INPUT_BLOCK_TABLES: [[1, 2], [3]]},
        reorder_decode_first=True,
    )
    assert ord1 == [1, 0] and front1.mode == "prefill" and list(front1.token_ids) == [13, 10, 11, 12]
    assert list(front1.positions) == [5, 0, 1, 2] and list(front1.cu_q) == [0, 1, 4] and list(cu1) == [0, 3, 4]
    assert (sc.cu_orig.ctypes.data, sc.tok_ids.ctypes.data, sc.pos.ctypes.data, sc.seq_lens.ctypes.data) == ptrs

    rep_sh = NamedSharding(Mesh(np.asarray(devs[:4], dtype=object).reshape(4, 1), ("dp", "tp")), P())
    runner.ensure_future_token_map(rep_sh)
    lm_head, hid_d = jax.device_put(jnp.eye(8, dtype=jnp.float32), rep_sh), jax.device_put(jnp.eye(8, dtype=jnp.float32)[:4], rep_sh)
    runner.update_future_map_greedy(hid_d, lm_head, {"slot_indices": [0, 1, 2, 3]}, 4, sharding_or_device=rep_sh, align_hidden=False).block_until_ready()

    def _run_fut_steps() -> None:
        for n, slots in ((1, [5]), (2, [6, 7]), (3, [8, 9, 10]), (4, [11, 12, 13, 14])):
            runner.update_future_map_greedy(hid_d, lm_head, {"slot_indices": slots}, n, sharding_or_device=rep_sh, align_hidden=False).block_until_ready()

    assert _count_xla_compiles(jax, _run_fut_steps) == 0
    fmap_np = np.asarray(jax.device_get(runner._future_token_ids_map))
    assert list(fmap_np[1 + 11 : 1 + 15]) == [0, 1, 2, 3] and fmap_np[1 + 15] == 0
    runner.update_future_map_greedy(hid_d, lm_head, {"slot_indices": [1, 2]}, 2, sharding_or_device=rep_sh, align_hidden=False, next_token_ids=[7, 8]).block_until_ready()
    assert list(np.asarray(jax.device_get(runner._future_token_ids_map))[1 + 1 : 1 + 3]) == [7, 8]


def test_zero_copy_mesh_alias_set_ordered_addressable_devices() -> None:
    """Regression: zero_copy_mesh_alias must order buffers by target.addressable_devices_indices_map (not set iteration order)."""
    import _fake_jax as fj
    from rtp_llm.tpu.worker.runtime import spmd_mesh

    devs = [fj.FakeMultiHostDevice(i, 0) for i in range(8)]
    fjax = fj.FakeMultiHostJax(devs, local_process_index=0)
    j_mod, _, _ = fj.make_jax_modules(fjax)
    sh_mod = fjax.sharding
    m_cp = sh_mod.Mesh(np.asarray(devs, dtype=object).reshape(4, 2), ("cp", "tp"))
    m_dp = sh_mod.Mesh(np.asarray(devs, dtype=object).reshape(4, 2), ("dp", "tp"))
    sh_cp = sh_mod.NamedSharding(m_cp, sh_mod.PartitionSpec("cp", "tp"))
    sh_dp = sh_mod.NamedSharding(m_dp, sh_mod.PartitionSpec("dp", "tp"))
    assert type(sh_dp.addressable_devices) is set
    src_np = np.arange(64, dtype=np.float32).reshape(8, 8)
    idx_cp = sh_cp.addressable_devices_indices_map(src_np.shape)
    arr = fjax.make_array_from_single_device_arrays(src_np.shape, sh_cp, [src_np[idx_cp[d]] for d in idx_cp])
    # Reverse addressable_shards order so list(target.addressable_devices) != [s.device for s in shards].
    arr.addressable_shards = list(reversed(arr.addressable_shards))
    with fj.patch_sys_modules({"jax": j_mod, "jax.sharding": sh_mod}):
        aliased = spmd_mesh.zero_copy_mesh_alias(arr, m_dp, ("dp", "tp"))
    assert len(fjax.device_put_calls) == 0 and len(fjax.make_array_calls) == 2
    assert np.array_equal(aliased._arr, src_np)

    jax, jnp, real_devs = require_jax(min_devices=8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    rm_cp = Mesh(np.asarray(real_devs, dtype=object).reshape(4, 2), ("cp", "tp"))
    rm_dp = Mesh(np.asarray(real_devs, dtype=object).reshape(4, 2), ("dp", "tp"))
    real_in = jax.device_put(jnp.arange(64, dtype=jnp.float32).reshape(8, 8), NamedSharding(rm_cp, P("cp", "tp")))
    box: list = []
    assert _count_xla_compiles(jax, lambda: box.append(spmd_mesh.zero_copy_mesh_alias(real_in, rm_dp, ("dp", "tp")))) == 0
    real_out = box[0]
    assert real_out.sharding == NamedSharding(rm_dp, P("dp", "tp"))
    assert np.array_equal(np.asarray(jax.device_get(real_out)), np.asarray(jax.device_get(real_in)))


def _write_shm_step(shm, spec, *, slot: int, mode: str, toks, pos, seq_lens, cu_q, bt_rows) -> object:
    base = spec.slot_offset(slot)
    nt, ns = len(toks), len(seq_lens)
    bw = max((len(r) for row_g in bt_rows for r in row_g), default=1)
    np.frombuffer(shm.buf, np.int32, spec.max_tokens, base + spec.off_token_ids)[:nt] = toks
    np.frombuffer(shm.buf, np.int32, spec.max_tokens, base + spec.off_positions)[:nt] = pos
    np.frombuffer(shm.buf, np.int32, spec.max_seqs, base + spec.off_seq_lens)[:ns] = seq_lens
    np.frombuffer(shm.buf, np.int32, spec.max_seqs + 1, base + spec.off_cu_seqlens)[: ns + 1] = cu_q
    bt = np.frombuffer(shm.buf, np.int32, len(spec.group_tags) * spec.max_seqs * spec.max_blocks_per_seq, base + spec.off_block_tables).reshape(len(spec.group_tags), spec.max_seqs, spec.max_blocks_per_seq)
    bt.fill(-1)
    for gi, grow in enumerate(bt_rows):
        for si, srow in enumerate(grow):
            bt[gi, si, : len(srow)] = srow
    return FixedStepHeader(spec.epoch, slot, 1, mode, ns, nt, 1, len(bt_rows), bw, False, False, False, False, slot + 1)


def test_fixed_ring_tcp_fallback_without_shm_and_tag_aliases() -> None:
    import dataclasses
    from rtp_llm.tpu.protocol import INPUT_FIXED_STEP_ARGS, INPUT_FIXED_STEP_HEADER, INPUT_FIXED_STEP_SPEC
    from rtp_llm.tpu.protocol_fixed import FixedStepWireParams
    from rtp_llm.tpu.worker import server_helpers

    class _DummyRingRunner(FixedRingRunnerMixin):
        def __init__(self, pairs) -> None:
            self._pairs = pairs
        def _ssot_specs_for(self, spec=None):
            del spec
            return self._pairs

    shm_name = f"rtp_w3_alias_{os.getpid()}"
    spec_gdn = compute_fixed_step_buffer_spec(shm_name, epoch=1, max_seqs=4, max_blocks_per_seq=4, max_tokens=8, group_tags=("qsa_kv", "gdn_state"), max_in_flight=2)
    shm = shared_memory.SharedMemory(name=shm_name, create=True, size=spec_gdn.total_bytes)
    try:
        ssot_full = FixedBlockTableSSOT(PoolSSOTSpec("full", 64, 16, 4, 4, 8))
        ssot_qsa = FixedBlockTableSSOT(PoolSSOTSpec("qsa_kv", 64, 16, 4, 4, 8))
        ssot_lin = FixedBlockTableSSOT(PoolSSOTSpec("linear", 64, 1, 1, 4, 8))
        r_alias = _DummyRingRunner(((ssot_full, None), (ssot_qsa, None), (ssot_lin, "linear")))
        r_alias.init_fixed_ring(spec_gdn)
        assert ssot_full._shm is not None and ssot_full._shm_group_idx == 0 and ssot_full._shm_linear_idx == 1
        assert ssot_qsa._shm is not None and ssot_qsa._shm_group_idx == 0 and ssot_qsa._shm_linear_idx == 1
        assert ssot_lin._shm is not None and ssot_lin._shm_group_idx == 1 and ssot_lin._shm_linear_idx == 1
        hdr = _write_shm_step(shm, spec_gdn, slot=0, mode=MODE_PREFILL, toks=[1, 2], pos=[0, 1], seq_lens=[0], cu_q=[0, 2], bt_rows=[[[3]], [[42]]])
        v = ssot_qsa.stage_step_inplace(header=hdr, t_bucket=8, s_bucket=4)
        assert list(v.linear_slots_d[:2]) == [42, 0] and list(v.block_table_d[0, :1]) == [3]
        r_alias.close()

        spec_kda = compute_fixed_step_buffer_spec(shm_name, epoch=1, max_seqs=4, max_blocks_per_seq=4, max_tokens=8, group_tags=("mla_kv", "kda_state"), max_in_flight=2)
        ssot_mla = FixedBlockTableSSOT(PoolSSOTSpec("mla_kv", 64, 16, 4, 4, 8))
        ssot_mla.attach_shm_ring(spec_kda)
        assert ssot_mla._shm_group_idx == 0 and ssot_mla._shm_linear_idx == 1
        ssot_mla.detach_shm_ring()
    finally:
        shm.close()
        shm.unlink()

    missing_name = f"rtp_w3_no_shm_{os.getpid()}"
    tcp_spec = compute_fixed_step_buffer_spec(missing_name, epoch=2, max_seqs=4, max_blocks_per_seq=4, max_tokens=8, group_tags=("full_attn_kv", "gdn_state"), max_in_flight=2)
    empty_spec = dataclasses.replace(tcp_spec, shm_name="")
    ssot_f = FixedBlockTableSSOT(PoolSSOTSpec("full", 64, 16, 4, 4, 8))
    ssot_l = FixedBlockTableSSOT(PoolSSOTSpec("linear", 64, 1, 1, 4, 8))
    dummy = _DummyRingRunner(((ssot_f, None), (ssot_l, "linear")))
    dummy.init_fixed_ring(tcp_spec)
    assert ssot_f._shm is None and ssot_f._shm_group_idx == 0 and ssot_f._shm_linear_idx == 1
    assert 2 in dummy._attached_ring() and dummy._attached_ring()[2].shm is None
    dummy.init_fixed_ring(empty_spec)
    assert ssot_f._shm is None and ssot_f._shm_group_idx == 0 and ssot_f._shm_linear_idx == 1
    rings: dict = {}
    ready, reason = server_helpers.attach_fixed_ring(tcp_spec, rings, force_tcp=True)
    assert not ready and reason == "force_tcp"
    hdr_t = FixedStepHeader(2, 0, 1, MODE_PREFILL, 1, 2, 1, 2, 1, False, False, False, False, 1)
    frame = pack_tcp_step_frame(
        hdr_t, token_ids_bytes=np.asarray([7, 8], np.int32).tobytes(), positions_bytes=np.asarray([0, 1], np.int32).tobytes(),
        seq_lens_bytes=np.asarray([0], np.int32).tobytes(), cu_seqlens_bytes=np.asarray([0, 2], np.int32).tobytes(),
        block_tables_bytes=np.asarray([[[5]], [[19]]], np.int32).tobytes(),
    )
    v_tcp = ssot_f.stage_step_inplace(header=hdr_t, tcp_frame=frame, t_bucket=8, s_bucket=4)
    assert list(v_tcp.token_ids_d[:2]) == [7, 8] and list(v_tcp.block_table_d[0, :1]) == [5] and list(v_tcp.linear_slots_d[:1]) == [19]
    dec_in = server_helpers._decode_fixed_step_inputs(FixedStepWireParams(header=hdr_t, group_tags=tcp_spec.group_tags, tcp_frame=frame), rings, supports_fixed_step=True)
    assert dec_in[INPUT_FIXED_STEP_HEADER] == hdr_t and dec_in[INPUT_FIXED_STEP_SPEC] == tcp_spec
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=missing_name, create=False)


def test_spmd_runner_single_device_sharding_zero_recompile() -> None:
    from rtp_llm.tpu.worker.runtime import spmd_runner

    jax, jnp, devs = require_jax(min_devices=1)
    dev0 = devs[0]
    r = spmd_runner.TpuSpmdRunner({"async_token_subst": True})
    r._init_async_runner({"async_token_subst": True}, capacity=16, row_width=1)
    r.ensure_future_token_map(dev0)
    lm_head, hid_d = jax.device_put(jnp.eye(8, dtype=jnp.float32), dev0), jax.device_put(jnp.eye(8, dtype=jnp.float32)[:1], dev0)
    r.update_future_map_greedy(hid_d, lm_head, {"slot_indices": [0]}, 1, sharding_or_device=dev0, align_hidden=False).block_until_ready()
    for step_slot in (1, 2):
        assert _count_xla_compiles(jax, lambda s=step_slot: r.update_future_map_greedy(hid_d, lm_head, {"slot_indices": [s]}, 1, sharding_or_device=dev0, align_hidden=False).block_until_ready()) == 0


def test_fixed_ring_ipc_tcp_fallback_kv_header_and_shutdown() -> None:
    import struct
    from typing import Any, Dict, List, Optional, Tuple
    from _test_helpers import ServerHandle
    from rtp_llm.tpu import protocol, protocol_fixed as pf
    from rtp_llm.tpu.worker import server as worker_server

    class _FixedRunner(worker_server.RunnerBase):
        supports_fixed_step = supports_fixed_kv_copy = supports_fixed_kv_transfer = True
        def __init__(self, cfg: Dict[str, Any]) -> None:
            super().__init__(cfg)
            self.attached_epochs, self.fwd_wires, self.copy_hdrs, self.kv_store = [], [], [], {}
        def init_fixed_ring(self, spec: pf.FixedStepBufferSpec) -> None:
            self.attached_epochs.append(spec.epoch)
        def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            self.fwd_wires.append(inputs[protocol.INPUT_FIXED_STEP_ARGS])
            return {"hidden_states": (b"\x01\x02", "bfloat16", [1, 1])}
        def copy_blocks_fixed(self, header: pf.KvCopyBatchHeader, layers: Optional[List[int]] = None) -> Dict[str, Any]:
            del layers
            self.copy_hdrs.append(header)
            return {"copied_blocks": header.num_ops, "completed": True}
        def kv_read_fixed(self, ref: pf.KvTransferBlockRef) -> bytes:
            return self.kv_store[(ref.group_tag, ref.layer_ids)]
        def kv_write_fixed(self, ref: pf.KvTransferBlockRef, payload: bytes, *, wait_for_completion: bool = False) -> int:
            del wait_for_completion
            self.kv_store[(ref.group_tag, ref.layer_ids)] = payload
            return len(payload)

    def _fill_shm_slot(shm_obj: shared_memory.SharedMemory, spec: pf.FixedStepBufferSpec, slot_idx: int, toks: Tuple[int, ...]) -> None:
        mv = memoryview(shm_obj.buf)
        base = spec.slot_offset(slot_idx)
        try:
            for off, fmt, vals in (
                (spec.off_token_ids, f"<{len(toks)}i", toks), (spec.off_positions, f"<{len(toks)}i", tuple(range(len(toks)))),
                (spec.off_seq_lens, "<i", (0,)), (spec.off_q_lens, "<i", (len(toks),)),
                (spec.off_cu_seqlens, "<2i", (0, len(toks))), (spec.off_block_tables, "<2i", (3, 4)),
            ):
                struct.pack_into(fmt, mv, base + off, *vals)
        finally:
            mv.release()

    class _LegacyDictRunner(worker_server.RunnerBase):
        def __init__(self, cfg: Dict[str, Any]) -> None:
            super().__init__(cfg)
            self.calls: List[Dict[str, Any]] = []
        def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            self.calls.append(dict(inputs))
            return {"hidden_states": (b"\x01\x00", "bfloat16", [1, 1])}

    h_fixed, h_legacy = ServerHandle(_FixedRunner), ServerHandle(_LegacyDictRunner)
    shm_name = f"rtp_ws_test_{os.getpid()}"
    spec0 = pf.compute_fixed_step_buffer_spec(shm_name, epoch=0, max_seqs=2, max_blocks_per_seq=4, max_tokens=8, group_tags=("full",))
    shm0 = shared_memory.SharedMemory(name=shm_name, create=True, size=spec0.total_bytes)
    try:
        cf = h_fixed.client()
        cf.init({"test": True})
        assert cf.init_fixed_ring(spec0, force_tcp=True)["shm_ready"] is False
        assert cf.init_fixed_ring(spec0)["shm_ready"] is True and h_fixed.runner().attached_epochs == [0]
        hdr0 = pf.FixedStepHeader(epoch=0, slot_idx=0, generation=1, mode="prefill", num_seqs=1, total_tokens=2, position_ndim=1, active_groups=1, active_block_width=2, step_id=1)
        assert cf.forward_fixed(pf.FixedStepWireParams(header=hdr0, group_tags=("full",)))["hidden_states"][0] == b"\x01\x02"
        assert len(h_fixed.runner().fwd_wires) == 1
        chdr = pf.KvCopyBatchHeader(group_tags=("full",), num_ops=1, mapping_bytes=struct.pack("<3i", 0, 1, 2))
        assert cf.kv_copy_fixed(chdr)["copied_blocks"] == 1 and h_fixed.runner().copy_hdrs[-1] == chdr
        xref = pf.KvTransferBlockRef(request_id="r", group_tag="full", layer_ids=(0,), block_ids_i32=struct.pack("<2i", 1, 2), num_blocks=2, chunk_id=0)
        assert cf.kv_write_fixed(xref, b"xyz")["written"] == 3 and cf.kv_read_fixed(xref) == b"xyz"
        cf.close()

        cl = h_legacy.client()
        cl.init({"test": True})
        _fill_shm_slot(shm0, spec0, 0, (41, 42))
        assert cl.init_fixed_ring(spec0)["shm_ready"] is True
        assert cl.forward_fixed(pf.FixedStepWireParams(header=hdr0, group_tags=("full",)))["hidden_states"] == (b"\x01\x00", "bfloat16", [1, 1])
        assert h_legacy.runner().calls[-1][protocol.INPUT_TOKEN_IDS] == [41, 42] and h_legacy.runner().calls[-1][protocol.INPUT_BLOCK_TABLES] == [[3, 4]]

        spec_missing = pf.compute_fixed_step_buffer_spec(f"{shm_name}_missing", epoch=1, max_seqs=2, max_blocks_per_seq=2, max_tokens=4)
        assert cl.init_fixed_ring(spec_missing)["shm_ready"] is False
        tf = pf.pack_tcp_step_frame(
            pf.FixedStepHeader(epoch=1, slot_idx=0, generation=2, mode="prefill", num_seqs=1, total_tokens=2, position_ndim=1, active_groups=1, active_block_width=1, step_id=2),
            token_ids_bytes=struct.pack("<2i", 51, 52), positions_bytes=struct.pack("<2i", 0, 1),
            seq_lens_bytes=struct.pack("<i", 0), q_lens_bytes=struct.pack("<i", 2), cu_seqlens_bytes=struct.pack("<2i", 0, 2),
            request_ids_bytes=struct.pack("<q", -1), block_tables_bytes=struct.pack("<i", 7), valid_blocks_bytes=struct.pack("<i", 1),
        )
        cl.forward_fixed(pf.FixedStepWireParams(header=pf.unpack_tcp_step_frame(tf).header, group_tags=("full",), tcp_frame=tf))
        assert h_legacy.runner().calls[-1][protocol.INPUT_TOKEN_IDS] == [51, 52]

        class _FixedSpecRunner(_FixedRunner):
            def __init__(self, cfg: Dict[str, Any]) -> None:
                super().__init__(cfg)
                self.async_chain = object()
                self.seen_specs: List[Any] = []
            def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
                self.seen_specs.append(inputs.get(protocol.INPUT_FIXED_STEP_SPEC))
                return super().forward(inputs)
            def mtp_commit_and_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
                hdr = inputs[protocol.INPUT_FIXED_STEP_HEADER]
                k = int(inputs[protocol.INPUT_FIXED_STEP_ARGS].mtp_num_tokens or hdr.total_tokens)
                return {"draft_tokens": [[5 + j for j in range(k)] for _ in range(hdr.num_seqs)], "wire_hiddens_skipped": True}

        h_edge = ServerHandle(_FixedSpecRunner)
        try:
            ce = h_edge.client()
            ce.init({"test": True})
            assert ce.init_fixed_ring(spec_missing)["shm_ready"] is False
            hdr_tcp = pf.unpack_tcp_step_frame(tf).header
            with pytest.raises(protocol.WorkerRequestError, match="async-only"):
                ce.forward_fixed(pf.FixedStepWireParams(header=hdr_tcp, group_tags=("full",), tcp_frame=tf))
            with pytest.raises(protocol.WorkerRequestError, match="async-only"):
                ce.forward_fixed(pf.FixedStepWireParams(header=hdr_tcp, group_tags=("full",), tcp_frame=tf, dspark_phase="propose"))
            sub_ack = protocol.validate_mtp_round_submit_ack(ce.mtp_round_submit_fixed(pf.FixedStepWireParams(header=hdr_tcp, group_tags=("full",), tcp_frame=tf, mtp_num_tokens=3)))
            assert sub_ack.batch == 1 and sub_ack.num_tokens == 3
            fet_ack = protocol.validate_mtp_round_fetch_ack(ce.mtp_round_fetch(sub_ack.handle))
            assert fet_ack.ready and fet_ack.result["draft_tokens"] == [[5, 6, 7]]
            ce.close()
        finally:
            h_edge.close()
        h_sync = ServerHandle(_FixedSpecRunner)
        try:
            cs = h_sync.client()
            cs.init({"test": True, protocol.CFG_SYNC_DEBUG: True})
            assert cs.init_fixed_ring(spec_missing)["shm_ready"] is False
            assert cs.forward_fixed(pf.FixedStepWireParams(header=hdr_tcp, group_tags=("full",), tcp_frame=tf))["hidden_states"][0] == b"\x01\x02"
            assert h_sync.runner().seen_specs[-1] == spec_missing
            cs.close()
        finally:
            h_sync.close()
        cl.close()
        h_legacy.close()
        assert h_legacy.server._fixed_rings == {}
    finally:
        shm0.close()
        shm0.unlink()
        h_fixed.close()
        h_legacy.close()


def test_ple_table_device_sharded_for_mesh_reorders_set_addressable_devices() -> None:
    import types
    from rtp_llm.tpu.worker.weights import ple_device

    devs = [types.SimpleNamespace(id=i, process_index=0) for i in range(4)]
    shards = [np.full((1, 2), i, dtype=np.uint8) for i in range(4)]
    ple = ple_device.PleTableDevice(
        shards, devs, num_rows=4, rows_per_rank=1, packed_rows_per_rank=1, pack_rows=1,
        head_dim=2, scale=1.0, scale_name="s", split_parts=1, real_jax=True,
    )
    mesh = types.SimpleNamespace(devices=np.asarray(devs, dtype=object))
    addr_order = [devs[3], devs[1], devs[2], devs[0]]

    class _SetSharding:
        addressable_devices = addr_order

    seen: list = []
    fake_jax = types.SimpleNamespace(
        make_array_from_single_device_arrays=lambda shape, sh, arrs: seen.append((shape, sh, arrs)) or arrs
    )
    res = ple.sharded_for_mesh(fake_jax, mesh, _SetSharding())
    assert len(seen) == 1 and seen[0][0] == (4, 1, 2)
    assert [int(a[0, 0]) for a in res] == [3, 1, 2, 0]
