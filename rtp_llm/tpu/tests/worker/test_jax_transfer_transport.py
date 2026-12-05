# -*- coding: utf-8 -*-
"""CPU-JAX + Seam unit tests for Track PD-DMA (Merge #4)."""
from __future__ import annotations

import dataclasses
import multiprocessing as mp
import os
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from _test_helpers import free_port, require_jax
from rtp_llm.tpu import protocol
from rtp_llm.tpu.worker import server
from rtp_llm.tpu.worker.runtime import jax_transfer_transport as jtt, pd_dma_ops, pd_wire

os.environ.setdefault("JAX_PLATFORMS", "cpu")
if "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count=8".strip()


def _require_jax_transfer() -> Any:
    jax, _jnp, _devs = require_jax(8)
    from jax.experimental import transfer
    if "start_transfer_server" not in dir(transfer):
        pytest.skip("ENV-SKIP: jax.experimental.transfer.start_transfer_server unavailable")
    return jax


def _prefill_subproc(out_q: Any, cmd_q: Any, spec: Tuple[Tuple[str, ...], Tuple[int, ...], Tuple[Optional[str], ...]], shape: Tuple[int, ...], seed: int) -> None:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    if "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
        os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count=8".strip()
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    axes, mshape, pspec = spec
    mesh = Mesh(np.array(jax.local_devices()[: int(np.prod(mshape))]).reshape(mshape), axes)
    sh, rng = NamedSharding(mesh, P(*pspec)), np.random.default_rng(seed)
    pools = {lyr: (jax.device_put(rng.standard_normal(shape).astype(np.float32), sh), jax.device_put(rng.standard_normal(shape).astype(np.float32), sh)) for lyr in (0, 1)}
    tr = jtt.JaxTransferKvTransport(bind_cfg=jtt.resolve_dma_bind_config({"kv_dma_port": free_port()}, host="127.0.0.1"), jax_mod=jax)
    tr.register_tag_pools("kv", {l: jtt.DmaPoolEntry(arrs) for l, arrs in pools.items()})
    ep = tr.capabilities()
    contract = pd_dma_ops.build_tag_contract("kv", pools, num_blocks=shape[0], page_size=shape[1], tp_size=int(mesh.shape.get("tp", 1)))
    out_q.put({"ep": ep, "contract": contract, "k0": np.asarray(pools[0][0]), "v1": np.asarray(pools[1][1])})
    while (msg := cmd_q.get(timeout=30.0)) is not None:
        if msg["op"] == "stage":
            req_tk = protocol.DmaTransferTicket(uuid=0, request_id=msg["req_id"], tag="kv", endpoint=ep, contract=contract, layers=(0, 1), src_slots=tuple(msg["slots"]), deadline_ms=15000)
            out_q.put({"ticket": tr.stage_await_pull(req_tk, msg["slots"], contract), "pending": tr.pending_count()})
        elif msg["op"] == "cancel":
            tr.cancel_pull(int(msg["uuid"]))
            out_q.put({"pending": tr.pending_count()})
    tr.close()


@pytest.mark.parametrize("bad_port,sp", [(8476, 0), (19000, 19000), (19002, 19000), (19004, 19000)])
def test_port_collision_guard(bad_port: int, sp: int) -> None:
    with pytest.raises(ValueError):
        jtt.validate_dma_port(bad_port, start_port=sp)


def test_port_validation_and_dual_nic_striping() -> None:
    assert jtt.validate_dma_port(19006, start_port=19000) == 19006
    assert jtt.validate_dma_port(0, start_port=19000) == 0
    assert jtt.build_transport_addresses("", None) == ("127.0.0.1:0",)
    assert jtt.build_transport_addresses("10.0.0.1", "10.0.1.10:29621") == ("10.0.1.10:0",)
    assert jtt.build_transport_addresses("10.0.0.1", "10.0.1.10,10.0.2.20", 6) == ("10.0.1.10:0", "10.0.2.20:0")
    cfg_dual = jtt.resolve_dma_bind_config({"start_port": 21000, "kv_dma_nics": "10.1.0.1,10.1.0.2"}, host="10.0.0.5")
    assert cfg_dual.port == 21006 and not cfg_dual.supports_pinned_allocator and not cfg_dual.use_raw_buffers
    assert cfg_dual.max_num_parallel_copies == 16
    cfg_single = jtt.resolve_dma_bind_config({"kv_dma_nics": "10.1.0.1"}, host="10.0.0.5")
    assert cfg_single.max_num_parallel_copies == 8
    cfg_cap = jtt.resolve_dma_bind_config({"kv_dma_nics": "10.1.0.1,10.1.0.2", "kv_dma_max_copies": 64}, host="10.0.0.5")
    assert cfg_cap.max_num_parallel_copies == 31
    cfg_explicit = jtt.resolve_dma_bind_config({
        "dma_host": "10.2.0.9", "start_port": 22000, "kv_dma_port_offset": 8,
        "kv_dma_nics": ["10.2.1.1", "10.2.1.2"], "kv_dma_transfer_size": 16384,
        "kv_dma_pinned_alloc": "true", "kv_dma_raw_buffers": True, "kv_dma_ttl_ms": 5000,
    })
    assert cfg_explicit.host == "10.2.0.9" and cfg_explicit.port == 22008
    assert cfg_explicit.transport_addresses == ("10.2.1.1:0", "10.2.1.2:0")
    assert cfg_explicit.transfer_size == 16384 and cfg_explicit.supports_pinned_allocator and cfg_explicit.use_raw_buffers
    assert cfg_explicit.default_ttl_ms == 5000
    cfg_ovr = jtt.resolve_dma_bind_config(
        {"kv_dma_host": "10.3.0.1", "start_port": 23000, "kv_dma_port": 23010},
        host="10.4.0.1", port=23020, max_copies=4, supports_pinned_allocator=False,
    )
    assert cfg_ovr.host == "10.4.0.1" and cfg_ovr.port == 23020 and cfg_ovr.max_num_parallel_copies == 4 and not cfg_ovr.supports_pinned_allocator


def test_bucketed_ops_prewarm_and_zero_xla_recompile_guard() -> None:
    jax = _require_jax_transfer()
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.array(jax.local_devices()[:8]).reshape(2, 4), ("dp", "tp"))
    arr = jax.device_put(np.arange(16 * 2 * 4 * 8, dtype=np.float32).reshape(16, 2, 4, 8), NamedSharding(mesh, P("dp", None, "tp")))
    pd_dma_ops.prewarm_dma_jits(jax, [arr], buckets=(1, 4, 16), include_shards=True, donate_scatter=True)
    cache_snap = (len(pd_dma_ops._SLICE_JIT_CACHE), len(pd_dma_ops._GATHER_JIT_CACHE), len(pd_dma_ops._SCATTER_JIT_CACHE))

    compiles: List[str] = []
    use_mon = "monitoring" in dir(jax) and "register_event_duration_secs_listener" in dir(jax.monitoring)
    if use_mon:
        jax.monitoring.register_event_duration_secs_listener(lambda name, _d, **_kw: compiles.append(name))
    before = len(compiles)

    for rank in (0, 1):
        for shard_arr in pd_dma_ops.shards_for_axis0_rank(arr, rank, 2):
            assert tuple(pd_dma_ops.slice_contiguous_bucket(jax, shard_arr, 1, 4).shape) == (4, 2, 1, 8)
            g_buf, valid_n, bkt = pd_dma_ops.gather_bucketed_slots(jax, shard_arr, [0, 3, 5])
            assert (valid_n, bkt) == (3, 4)
            scattered = pd_dma_ops.scatter_bucketed_slots(jax, jax.device_put(np.asarray(shard_arr), shard_arr.device), [2, 4, 6], g_buf, donate=True)
            np.testing.assert_allclose(np.asarray(scattered)[[2, 4, 6]], np.asarray(shard_arr)[[0, 3, 5]])

    assert (len(pd_dma_ops._SLICE_JIT_CACHE), len(pd_dma_ops._GATHER_JIT_CACHE), len(pd_dma_ops._SCATTER_JIT_CACHE)) == cache_snap
    if use_mon:
        assert not [e for e in compiles[before:] if "compile" in e.lower()]
    assert pd_dma_ops.coalesce_slot_runs([2, 3, 4, 9, 10, 15]) == ((2, 3), (9, 2), (15, 1))
    assert pd_dma_ops.decompose_run_into_buckets(19) == (16, 1, 1, 1)


@pytest.mark.parametrize("spec,seed", [((("cp",), (2,), ("cp", None, None)), 11), ((("dp", "tp"), (2, 4), ("dp", None, "tp")), 23)])
def test_two_process_dma_sharded_pools(spec: Tuple[Tuple[str, ...], Tuple[int, ...], Tuple[Optional[str], ...]], seed: int) -> None:
    jax = _require_jax_transfer()
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    shape, ctx = (16, 2, 4, 8), mp.get_context("spawn")
    out_q, cmd_q = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=_prefill_subproc, args=(out_q, cmd_q, spec, shape, seed))
    proc.start()
    try:
        info = out_q.get(timeout=30.0)
        axes, mshape, pspec = spec
        mesh = Mesh(np.array(jax.local_devices()[: int(np.prod(mshape))]).reshape(mshape), axes)
        sh = NamedSharding(mesh, P(*pspec))
        dst_pools = {l: (jax.device_put(np.zeros(shape, np.float32), sh), jax.device_put(np.zeros(shape, np.float32), sh)) for l in (0, 1)}
        d_tr = jtt.JaxTransferKvTransport(bind_cfg=jtt.resolve_dma_bind_config({"kv_dma_port": free_port()}, host="127.0.0.1"), jax_mod=jax)
        d_tr.register_tag_pools("kv", {l: jtt.DmaPoolEntry(arrs, setter=lambda na, _l=l: dst_pools.__setitem__(_l, tuple(na))) for l, arrs in dst_pools.items()})
        d_contract = pd_dma_ops.build_tag_contract("kv", dst_pools, num_blocks=shape[0], page_size=shape[1], tp_size=int(mesh.shape.get("tp", 1)))
        try:
            for req_id, src_s, dst_s, exp_modes, chk in [
                (1, [0, 1, 2, 3], [4, 5, 6, 7], ("pull_into_flat",), lambda: np.testing.assert_allclose(np.asarray(dst_pools[0][0])[4:8], info["k0"][0:4])),
                (2, [0, 1, 2, 3], [8, 9, 10, 11], ("pull_into_flat",), lambda: np.testing.assert_allclose(np.asarray(dst_pools[1][1])[8:12], info["v1"][0:4])),
                (3, [1, 3, 5, 9, 11], [2, 6, 7, 13, 15], ("pull_scatter", "hybrid_flat_scatter", "pull_into_flat"), lambda: np.testing.assert_allclose(np.asarray(dst_pools[0][0])[[2, 6, 7, 13, 15]], info["k0"][[1, 3, 5, 9, 11]])),
                (4, [0, 1, 2, 3], [1, 3, 5, 7], ("pull_scatter",), lambda: np.testing.assert_allclose(np.asarray(dst_pools[0][0])[[1, 3, 5, 7]], info["k0"][[0, 1, 2, 3]])),
                (5, list(range(0, 11)), [15, 1, 13, 3, 11, 5, 9, 7, 14, 2, 12], ("pull_scatter", "hybrid_flat_scatter"), lambda: (np.testing.assert_allclose(np.asarray(dst_pools[0][0])[[15, 1, 13, 3, 11, 5, 9, 7, 14, 2, 12]], info["k0"][:11]), np.testing.assert_allclose(np.asarray(dst_pools[1][1])[[15, 1, 13, 3, 11, 5, 9, 7, 14, 2, 12]], info["v1"][:11]))),
            ]:
                cmd_q.put({"op": "stage", "req_id": req_id, "slots": src_s})
                res = d_tr.pull_into_slots(out_q.get(timeout=30.0)["ticket"], dst_s, d_contract)
                assert res.completed, res.fallback_reason
                assert res.mode in exp_modes
                chk()
            for l in (0, 1):
                for a in (0, 1):
                    np.testing.assert_allclose(np.asarray(dst_pools[l][a])[0], 0.0)
        finally:
            d_tr.close()
    finally:
        cmd_q.put(None)
        proc.join(timeout=15.0)
        if proc.is_alive():
            proc.terminate()


def test_a0_shards_cross_rank_135_pull_scatter_and_cancel_timeout() -> None:
    jax = _require_jax_transfer()
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    spec = (("dp", "tp"), (2, 4), ("dp", None, "tp"))
    shape, ctx = (288, 1, 4, 4), mp.get_context("spawn")
    out_q, cmd_q = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=_prefill_subproc, args=(out_q, cmd_q, spec, shape, 31))
    proc.start()
    try:
        info = out_q.get(timeout=30.0)
        mesh = Mesh(np.array(jax.local_devices()[:8]).reshape(2, 4), ("dp", "tp"))
        sh = NamedSharding(mesh, P("dp", None, "tp"))
        dst_pools = {l: (jax.device_put(np.full(shape, -7.0, np.float32), sh), jax.device_put(np.full(shape, -7.0, np.float32), sh)) for l in (0, 1)}
        d_tr = jtt.JaxTransferKvTransport(bind_cfg=jtt.resolve_dma_bind_config({"kv_dma_port": free_port()}, host="127.0.0.1"), jax_mod=jax)
        d_tr.register_tag_pools("kv", {l: jtt.DmaPoolEntry(arrs, setter=lambda na, _l=l: dst_pools.__setitem__(_l, tuple(na))) for l, arrs in dst_pools.items()})
        d_contract = pd_dma_ops.build_tag_contract("kv", dst_pools, num_blocks=shape[0], page_size=shape[1], tp_size=4)
        try:
            src_135, dst_135 = list(range(80, 215)), list(reversed(range(10, 145)))
            cmd_q.put({"op": "stage", "req_id": 101, "slots": src_135})
            res = d_tr.pull_into_slots(out_q.get(timeout=30.0)["ticket"], dst_135, d_contract)
            assert res.completed and res.mode == "pull_scatter", (res.mode, res.fallback_reason)
            np.testing.assert_allclose(np.asarray(dst_pools[0][0])[dst_135], info["k0"][src_135])
            np.testing.assert_allclose(np.asarray(dst_pools[0][0])[[0, 9, 145, 287]], -7.0)

            cmd_q.put({"op": "stage", "req_id": 102, "slots": [0, 1, 2, 3]})
            tk_cancel = out_q.get(timeout=30.0)["ticket"]
            cmd_q.put({"op": "cancel", "uuid": tk_cancel.uuid})
            out_q.get(timeout=15.0)
            tk_short = dataclasses.replace(tk_cancel, deadline_ms=150)
            t0 = time.monotonic()
            res_c = d_tr.pull_into_slots(tk_short, [200, 201, 202, 203], d_contract)
            assert (time.monotonic() - t0) < 3.0
            assert not res_c.completed and res_c.mode == "tcp_fallback"
        finally:
            d_tr.close()
    finally:
        cmd_q.put(None)
        proc.join(timeout=15.0)
        if proc.is_alive():
            proc.terminate()


def test_cancel_pull_and_ttl_reaper() -> None:
    jax = _require_jax_transfer()
    arr = jax.device_put(np.zeros((8, 2, 4), dtype=np.float32))
    tr = jtt.JaxTransferKvTransport(bind_cfg=jtt.resolve_dma_bind_config({"kv_dma_port": free_port()}, host="127.0.0.1"), jax_mod=jax, start_reaper=False)
    try:
        contract = pd_dma_ops.build_tag_contract("kv", {0: (arr,)}, num_blocks=8, page_size=2)
        mk = lambda rid, ddl: protocol.DmaTransferTicket(uuid=0, request_id=rid, tag="kv", endpoint=tr.capabilities(), contract=contract, layers=(0,), src_slots=(0, 1), deadline_ms=ddl)
        tk1 = tr.stage_await_pull(mk(10, 5000), [0, 1], contract, arrays_by_layer={0: (arr,)})
        assert tr.pending_count() == 1
        tr.cancel_pull(tk1.uuid)
        assert tr.pending_count() == 0
        tr.stage_await_pull(mk(11, 80), [2, 3], contract, arrays_by_layer={0: (arr,)})
        assert tr.pending_count() == 1
        time.sleep(0.15)
        assert tr.reap_expired() == 1 and tr.pending_count() == 0
    finally:
        tr.close()


def test_ikv_transport_selector_and_contracts_compatible() -> None:
    assert type(pd_wire.create_kv_transport({"kv_dma_enable": False})) is pd_wire.TcpKvWireTransport
    assert type(pd_wire.create_kv_transport({"kv_dma_enable": "off"})) is pd_wire.TcpKvWireTransport
    assert type(pd_wire.create_kv_transport(enabled=False)) is pd_wire.TcpKvWireTransport
    with pytest.raises(ValueError):
        pd_wire.create_kv_transport({"kv_dma_enable": True, "kv_dma_port": 8476})
    cfg_none = jtt.resolve_dma_bind_config({"kv_dma_max_copies": None, "kv_dma_transfer_size": None, "kv_dma_ttl_ms": None})
    assert cfg_none.max_num_parallel_copies >= 1 and cfg_none.transfer_size >= 4096 and cfg_none.default_ttl_ms >= 100
    jax = _require_jax_transfer()
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    dma = pd_wire.create_kv_transport({"kv_dma_enable": True, "kv_dma_port": free_port()})
    assert type(dma).__name__ == "JaxTransferKvTransport"
    dma.close()

    c_p = protocol.DmaTagContract(tag="kv", num_layers=2, num_blocks=16, page_size=4, block_shape=(4, 2, 8), shard_block_shape=(4, 1, 8), dtype="bfloat16", shard_slot_bytes=64, tp_size=2, array_dtypes=("bfloat16",), array_shard_slot_bytes=(64,), array_shard_shapes=((4, 1, 8),))
    c_bad = protocol.DmaTagContract(tag="kv", num_layers=2, num_blocks=16, page_size=4, block_shape=(4, 2, 8), shard_block_shape=(4, 2, 8), dtype="bfloat16", shard_slot_bytes=128, tp_size=1, array_dtypes=("bfloat16",), array_shard_slot_bytes=(128,), array_shard_shapes=((4, 2, 8),))
    c_host = protocol.DmaTagContract(tag="linear", host_only=True, dma_eligible=False)
    assert pd_dma_ops.contracts_compatible(c_p, c_p) == (True, "")
    assert pd_dma_ops.contracts_compatible(c_p, c_bad) == (False, "tp_mismatch:2!=1")
    assert pd_dma_ops.contracts_compatible(c_host, c_host) == (False, "host_only_tag")

    m_cp2 = Mesh(np.array(jax.local_devices()[:2]), ("cp",))
    m_rep4 = Mesh(np.array(jax.local_devices()[:4]), ("tp",))
    a_cp2 = jax.device_put(np.zeros((8, 2, 4), np.float32), NamedSharding(m_cp2, P("cp", None)))
    a_rep4 = jax.device_put(np.zeros((8, 2, 4), np.float32), NamedSharding(m_rep4, P(None, None)))
    c_cp2 = pd_dma_ops.build_tag_contract("kv", {0: (a_cp2,)}, num_blocks=8, page_size=2, tp_size=1)
    c_rep4 = pd_dma_ops.build_tag_contract("kv", {0: (a_rep4,)}, num_blocks=8, page_size=2, tp_size=1)
    assert not pd_dma_ops.contracts_compatible(c_cp2, c_rep4)[0]
    tr_asym = jtt.JaxTransferKvTransport(bind_cfg=jtt.resolve_dma_bind_config({"kv_dma_port": free_port()}, host="127.0.0.1"), jax_mod=jax)
    try:
        tk_a = tr_asym.stage_await_pull(protocol.DmaTransferTicket(uuid=0, request_id=1, tag="kv", endpoint=tr_asym.capabilities(), contract=c_cp2, layers=(0,), src_slots=(0, 1)), [0, 1], c_cp2, arrays_by_layer={0: (a_cp2,)})
        res_a = tr_asym.pull_into_slots(tk_a, [0, 1], c_rep4, pools_by_layer={0: jtt.DmaPoolEntry((a_rep4,))})
        assert not res_a.completed and res_a.mode == "tcp_fallback"
        # Replicated P() pool with tp_size=4 must not multiply bytes_pulled by tp_size
        c_rep4_tp = dataclasses.replace(c_rep4, tp_size=4)
        tk_r = tr_asym.stage_await_pull(protocol.DmaTransferTicket(uuid=0, request_id=2, tag="kv", endpoint=tr_asym.capabilities(), contract=c_rep4_tp, layers=(0,), src_slots=(0, 1)), [0, 1], c_rep4_tp, arrays_by_layer={0: (a_rep4,)})
        res_r = tr_asym.pull_into_slots(tk_r, [2, 3], c_rep4_tp, pools_by_layer={0: jtt.DmaPoolEntry((a_rep4,))})
        assert res_r.completed and res_r.bytes_pulled == 2 * c_rep4_tp.shard_slot_bytes
    finally:
        tr_asym.close()


def test_l1_shared_lifecycle_slot_concurrency() -> None:
    in_fwd, release_fwd = threading.Event(), threading.Event()
    class _BusyRunner(server.RunnerBase):
        name, supports_concurrent_kv_io = "busy_dma_runner", True
        def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            in_fwd.set()
            release_fwd.wait(timeout=5.0)
            return {"hidden_states": (b"\x00\x00\x00\x00", "float32", [1, 1])}
        def dma_endpoint(self) -> Dict[str, Any]: return {"endpoint": protocol.DmaEndpointInfo(dma_supported=True), "contracts": {}}
        def dma_stage_pull(self, request_id: int, tag: str, blocks: Sequence[int], layers: Optional[Sequence[int]] = None, *, deadline_ms: int = 30000) -> Any:
            return {"staged": True, "request_id": request_id, "tag": tag, "blocks": list(blocks)}
        def dma_exec_pull(self, ticket: Any, dst_blocks: Sequence[int]) -> Any: return {"executed": True, "dst_blocks": list(dst_blocks)}
        def dma_cancel_pull(self, uuid: int) -> Dict[str, Any]: return {"cancelled": True, "uuid": int(uuid)}

    srv = server.WorkerServer(port=0, runner_factory=lambda _c: _BusyRunner(_c))
    srv._runner = _BusyRunner({})
    fwd_th = threading.Thread(target=lambda: srv._dispatch(protocol.METHOD_FORWARD, {"inputs": {}}), daemon=True)
    fwd_th.start()
    assert in_fwd.wait(timeout=2.0)
    try:
        assert srv._dispatch(protocol.METHOD_DMA_ENDPOINT, {})["endpoint"].dma_supported
        assert srv._dispatch(protocol.METHOD_DMA_STAGE_PULL, {"request_id": 1, "tag": "kv", "blocks": [0, 1]})["staged"]
        tk = protocol.DmaTransferTicket(uuid=1, request_id=1, tag="kv", endpoint=protocol.DmaEndpointInfo(dma_supported=True), contract=protocol.DmaTagContract(tag="kv"), layers=(0,), src_slots=(0, 1))
        assert srv._dispatch(protocol.METHOD_DMA_EXEC_PULL, {"ticket": tk, "dst_blocks": [2, 3]})["executed"]
        assert srv._dispatch(protocol.METHOD_DMA_CANCEL_PULL, {"uuid": 99})["cancelled"]
    finally:
        release_fwd.set()
        fwd_th.join(timeout=2.0)


def test_model_dma_contracts_glm53_qwen35_qwen38() -> None:
    from rtp_llm.tpu.worker.models.glm53 import runner as glm_r
    from rtp_llm.tpu.worker.models.qwen35 import runner as q35_r
    from rtp_llm.tpu.worker.models.qwen38 import pd_kv_wire, runner as q38_r

    # GLM-5.3 contract + MTP layer 78 + _logical_to_phys_dp update
    gr = glm_r.Glm53Runner({"num_layers": 2, "tp_size": 1})
    gr.num_blocks, gr.page_size = {glm_r.TAG_MLA_KV: 8, glm_r.TAG_INDEXER_KV: 8}, 4
    gr._jax_trunk = SimpleNamespace(plan=SimpleNamespace(tp_size=1), _logical_to_phys_dp={}, invalidate_dp_blocks=lambda _b: None)
    gr._mtp_draft_jit = SimpleNamespace(_logical_to_phys_dp={}, kv_pool=None, invalidate_dp_blocks=lambda _b: None)
    mla_n, mla_r, idx_p = {0: np.zeros((8, 4, 2, 16), np.float32)}, {0: np.zeros((8, 4, 2, 8), np.float32)}, {0: np.zeros((8, 4, 16), np.float32), 78: np.zeros((8, 4, 16), np.float32)}
    gr.kv_pools = SimpleNamespace(
        mla_nope=mla_n, mla_rope=mla_r, indexer_kv=idx_p,
        mla_pair=lambda l: (mla_n[l], mla_r[l]), indexer_row=lambda l: idx_p[l],
        replace_mla=lambda l, a0, a1: (mla_n.__setitem__(l, a0), mla_r.__setitem__(l, a1)),
        replace_indexer=lambda l, a0: idx_p.__setitem__(l, a0),
    )
    assert gr.supports_concurrent_kv_io and 78 in gr.get_dma_pool_specs()[glm_r.TAG_INDEXER_KV]
    c_g = gr.dma_tag_contracts()
    assert c_g[glm_r.TAG_MLA_KV].dma_eligible and c_g[glm_r.TAG_INDEXER_KV].dma_eligible
    gr.apply_dma_imported_blocks(glm_r.TAG_MLA_KV, [1, 2], [0], phys_map={1: 5, 2: 6})
    assert gr._jax_trunk._logical_to_phys_dp[1] == 5 and gr._mtp_draft_jit._logical_to_phys_dp[2] == 6

    # Qwen3.5 contract: full_attn_kv + draft_kv eligible, linear/gdn_state host_only TCP fallback + stateless KV-SSOT
    q5 = q35_r.Qwen35Runner({})
    q5._executor = SimpleNamespace()
    q5.kv = SimpleNamespace(num_blocks=8, page_tokens=4, tp_size=1, layer_indices=[0], _layers=[np.zeros((8, 4, 2, 8), np.float32)])
    q5._mtp_proposer = SimpleNamespace(pool=SimpleNamespace(num_pages=8, page_tokens=4, kv_pages=np.zeros((8, 4, 2, 8), np.float32)))
    c_q5 = q5.dma_tag_contracts()
    assert q5.supports_concurrent_kv_io and c_q5[q35_r.TAG_FULL_ATTN_KV].dma_eligible and c_q5[q35_r.TAG_DRAFT_KV].dma_eligible
    assert c_q5["linear"].host_only and not c_q5[q35_r.TAG_GDN_STATE].dma_eligible
    q5.apply_dma_imported_blocks(q35_r.TAG_FULL_ATTN_KV, [3], [0], phys_map={3: 5})
    released_q5: List[List[int]] = []
    def _fake_release(bs: Sequence[int]) -> None:
        released_q5.append(list(bs))
        for b in bs:
            for r_i in range(2):
                if (loc_old := fake_om._h2l[r_i].pop(int(b), None)) is not None:
                    fake_om._l2h[r_i].pop(loc_old, None)

    fake_om = SimpleNamespace(
        num_ranks=2,
        pages_per_rank=4,
        _h2l=[{}, {}],
        _l2h=[{}, {}],
        _lru=[[], []],
        release_blocks=_fake_release,
    )
    q5._executor = SimpleNamespace(owner_map=fake_om)
    q5.apply_dma_imported_blocks(q35_r.TAG_FULL_ATTN_KV, [3], [0], phys_map={3: 5})
    assert released_q5 == [[3]] and fake_om._h2l[1][3] == 1 and fake_om._l2h[1][1] == 3
    q5.apply_dma_imported_blocks(q35_r.TAG_FULL_ATTN_KV, [3], [0], phys_map={3: 1})
    assert released_q5 == [[3], [3]] and 3 not in fake_om._h2l[1] and 1 not in fake_om._l2h[1] and fake_om._h2l[0][3] == 1

    # Qwen3.8 contract (draft_kv 2-array + tp_size=1, slot-indexed host_only) + Merge #3 KV-SSOT runner_dma_exec_pull
    jax = _require_jax_transfer()
    q8 = q38_r.Qwen38Runner({"tp_size": 4, "kv_dma_port": free_port()})
    q8._store = SimpleNamespace(
        qsa_k={0: jax.device_put(np.full((8, 4, 2, 8), 99.0, np.float32))},
        qsa_v={0: jax.device_put(np.full((8, 4, 2, 8), 99.0, np.float32))},
        indexer={0: jax.device_put(np.zeros((8, 4, 8), np.float32))},
    )
    q8._mtp_device_obj = SimpleNamespace(
        _pools=[
            jax.device_put(np.zeros((8, 2, 2, 4), np.float32)),
            jax.device_put(np.zeros((8, 2, 2, 4), np.float32)),
            jax.device_put(np.zeros((8, 2, 4), np.float32)),
        ],
        _imported_pages=set(),
    )
    c_q8 = q8.dma_tag_contracts()
    assert q8.supports_concurrent_kv_io
    assert all(c_q8[t].dma_eligible for t in ("qsa_kv", "indexer_kv", "draft_kv", "draft_qsa_kv", "draft_indexer_kv"))
    assert len(q8.get_dma_pool_specs()["draft_kv"][0].arrays) == 2 and c_q8["draft_kv"].tp_size == 1 and c_q8["draft_qsa_kv"].tp_size == 1
    assert all(c_q8[t].host_only and not c_q8[t].dma_eligible for t in ("linear", "ple_conv_state", "indexer_state", "ple_ngram_ctx", "indexer_rope_positions"))

    join_cnt, sync_calls = [0], [0]
    q8._prefill_spmd = SimpleNamespace(join_pending_commit=lambda: join_cnt.__setitem__(0, join_cnt[0] + 1), close=lambda: None)
    q8.pools = SimpleNamespace()
    orig_sync = pd_kv_wire.pools_store.sync_device_pools
    pd_kv_wire.pools_store.sync_device_pools = lambda _p, _s: sync_calls.__setitem__(0, sync_calls[0] + 1)
    p_tr = jtt.JaxTransferKvTransport(bind_cfg=jtt.resolve_dma_bind_config({"kv_dma_port": free_port()}, host="127.0.0.1"), jax_mod=jax)
    try:
        p_pools = {0: (jax.device_put(np.full((8, 4, 2, 8), 42.0, np.float32)), jax.device_put(np.full((8, 4, 2, 8), 42.0, np.float32)))}
        p_c = pd_dma_ops.build_tag_contract("qsa_kv", p_pools, num_blocks=8, page_size=4, tp_size=4)
        for blk in (5, 0):
            tk = p_tr.stage_await_pull(protocol.DmaTransferTicket(uuid=0, request_id=blk + 1, tag="qsa_kv", endpoint=p_tr.capabilities(), contract=p_c, layers=(0,), src_slots=(blk,)), [blk], p_c, arrays_by_layer=p_pools)
            res_q8 = jtt.runner_dma_exec_pull(q8, tk, [blk])
            assert res_q8.completed, res_q8.fallback_reason
            np.testing.assert_allclose(np.asarray(q8._store.qsa_k[0])[blk], 42.0)
        assert join_cnt[0] == 2 and sync_calls[0] == 2

        idx_pools = {0: (jax.device_put(np.full((8, 4, 8), 33.0, np.float32)),)}
        idx_c = pd_dma_ops.build_tag_contract("indexer_kv", idx_pools, num_blocks=8, page_size=4, tp_size=4)
        tk_idx = p_tr.stage_await_pull(protocol.DmaTransferTicket(uuid=0, request_id=20, tag="indexer_kv", endpoint=p_tr.capabilities(), contract=idx_c, layers=(0,), src_slots=(5,)), [5], idx_c, arrays_by_layer=idx_pools)
        res_idx = jtt.runner_dma_exec_pull(q8, tk_idx, [5])
        assert res_idx.completed, res_idx.fallback_reason
        np.testing.assert_allclose(np.asarray(q8._store.indexer[0])[5], 33.0)
        assert join_cnt[0] == 3 and sync_calls[0] == 3

        d_pools = {0: (jax.device_put(np.full((8, 2, 2, 4), 17.0, np.float32)), jax.device_put(np.full((8, 2, 2, 4), 18.0, np.float32)))}
        d_c = pd_dma_ops.build_tag_contract("draft_kv", d_pools, num_blocks=8, page_size=2, tp_size=1)
        tk_dr = p_tr.stage_await_pull(protocol.DmaTransferTicket(uuid=0, request_id=21, tag="draft_kv", endpoint=p_tr.capabilities(), contract=d_c, layers=(0,), src_slots=(2, 3)), [2, 3], d_c, arrays_by_layer=d_pools)
        res_dr = jtt.runner_dma_exec_pull(q8, tk_dr, [2, 3])
        assert res_dr.completed and q8._mtp_device_obj._imported_pages == {2, 3}
        assert join_cnt[0] == 3 and sync_calls[0] == 3
    finally:
        pd_kv_wire.pools_store.sync_device_pools = orig_sync
        p_tr.close()
        q8.close()
        assert q8._kv_transport is None


def test_a0_shards_1_partial_scatter_preserves_live_pool_on_tcp_fallback() -> None:
    jax = _require_jax_transfer()
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    spec = (("tp",), (4,), (None, None, "tp", None))
    shape, ctx = (32, 2, 4, 4), mp.get_context("spawn")
    out_q, cmd_q = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=_prefill_subproc, args=(out_q, cmd_q, spec, shape, 41))
    proc.start()
    try:
        out_q.get(timeout=30.0)
        mesh = Mesh(np.array(jax.local_devices()[:4]), ("tp",))
        sh = NamedSharding(mesh, P(None, None, "tp", None))
        dst_pools = {l: (jax.device_put(np.zeros(shape, np.float32), sh), jax.device_put(np.zeros(shape, np.float32), sh)) for l in (0, 1)}
        d_tr = jtt.JaxTransferKvTransport(bind_cfg=jtt.resolve_dma_bind_config({"kv_dma_port": free_port()}, host="127.0.0.1"), jax_mod=jax)
        d_tr.register_tag_pools("kv", {l: jtt.DmaPoolEntry(arrs, setter=lambda na, _l=l: dst_pools.__setitem__(_l, tuple(na))) for l, arrs in dst_pools.items()})
        d_contract = pd_dma_ops.build_tag_contract("kv", dst_pools, num_blocks=shape[0], page_size=shape[1], tp_size=4)
        assert d_contract.axis0_shards == 1
        try:
            cmd_q.put({"op": "stage", "req_id": 201, "slots": [0, 1, 2, 3, 10, 11, 12, 13]})
            tk = out_q.get(timeout=30.0)["ticket"]
            bad_runs = tuple((r[0] + 99999, *r[1:]) if r[3] == 1 else r for r in tk.run_uuids)
            tk_bad = dataclasses.replace(tk, run_uuids=bad_runs, deadline_ms=150)
            res = d_tr.pull_into_slots(tk_bad, [1, 3, 5, 7, 11, 13, 15, 17], d_contract)
            assert not res.completed and res.mode == "tcp_fallback"
            raw = pd_wire.read_device_blocks(dst_pools[0][0], np.asarray([0, 1, 2, 3], np.int32))
            assert len(raw) == 4 * 2 * 4 * 4 * 4
        finally:
            d_tr.close()
    finally:
        cmd_q.put(None)
        proc.join(timeout=15.0)
        if proc.is_alive():
            proc.terminate()


def test_tpu7x_padded_stride_and_non_axis0_major_layout_guards() -> None:
    jax = _require_jax_transfer()

    # (a) Physical on_device_size_in_bytes() // shape[0] padded stride (4x logical nbytes)
    fake_sh = SimpleNamespace(
        shape=(8, 8, 32, 4, 16), dtype="float8_e4m3fn", nbytes=131072,
        on_device_size_in_bytes=lambda: 524288, _pjrt_layout="{2,4,3,1,0:T(8,128)(4,1)}",
    )
    fake_arr = SimpleNamespace(
        shape=(8, 8, 32, 4, 16), dtype="float8_e4m3fn",
        addressable_shards=[SimpleNamespace(data=fake_sh)],
    )
    assert pd_dma_ops.is_axis0_most_major(fake_arr) is True
    assert pd_dma_ops.shard_slot_bytes_of(fake_arr) == 65536
    c_pad = pd_dma_ops.build_tag_contract("indexer_kv", {0: (fake_arr,)}, num_blocks=8, page_size=8, tp_size=1)
    assert c_pad.shard_slot_bytes == 65536 and c_pad.axis0_most_major is True

    # Verify _pull_into_flat uses 65536-byte physical stride (not 16384 logical)
    captured: List[Any] = []
    class _FakeFlatConn:
        def _pull_into_flat(self, suid: int, d_targets: Any, slices: Any, timeout: Any = None):
            del suid, d_targets, timeout
            captured.extend(slices)
            return []
    tr_fake = jtt.JaxTransferKvTransport(bind_cfg=jtt.resolve_dma_bind_config({"kv_dma_port": free_port()}, host="127.0.0.1"), jax_mod=jax)
    try:
        tr_fake._conns["fake:1"] = _FakeFlatConn()
        tk_pad = protocol.DmaTransferTicket(
            uuid=1, request_id=1, tag="indexer_kv", endpoint=protocol.DmaEndpointInfo(control_address="fake:1", dma_supported=True),
            contract=c_pad, layers=(0,), src_slots=(0, 1), run_uuids=((10, 0, 0, 0, 2, 2),),
            staged_dev_bytes=(2 * 65536,), staged_pjrt_layouts=("{2,4,3,1,0:T(8,128)(4,1)}",),
        )
        res_pad = tr_fake.pull_into_slots(tk_pad, [2, 3], c_pad, pools_by_layer={0: jtt.DmaPoolEntry((fake_arr,))})
        assert res_pad.completed and res_pad.mode == "pull_into_flat"
        assert captured == [slice(2 * 65536, 4 * 65536)] and res_pad.bytes_pulled == 2 * 65536
    finally:
        tr_fake.close()

    # (b) Non-axis-0-major layout routes contiguous sub-slices away from _pull_into_flat to pull_scatter
    nm_pjrt = SimpleNamespace(
        shape=(32, 7, 64), dtype="float32", nbytes=32 * 7 * 64 * 4,
        on_device_size_in_bytes=lambda: 32 * 7 * 64 * 4, _pjrt_layout="{2,0,1:T(4,128)(2,1)}",
    )
    nm_fmt = SimpleNamespace(
        shape=(32, 7, 64), dtype="float32", format=SimpleNamespace(layout=SimpleNamespace(major_to_minor=(1, 0, 2))),
        addressable_shards=[SimpleNamespace(data=nm_pjrt)],
    )
    assert pd_dma_ops.is_axis0_most_major(nm_fmt) is False
    c_nm_meta = pd_dma_ops.build_tag_contract("kv", {0: (nm_fmt,)}, num_blocks=32, page_size=7, tp_size=1)
    assert c_nm_meta.axis0_most_major is False and c_nm_meta.dma_eligible is True

    p_tr2 = jtt.JaxTransferKvTransport(bind_cfg=jtt.resolve_dma_bind_config({"kv_dma_port": free_port()}, host="127.0.0.1"), jax_mod=jax)
    d_tr2 = jtt.JaxTransferKvTransport(bind_cfg=jtt.resolve_dma_bind_config({"kv_dma_port": free_port()}, host="127.0.0.1"), jax_mod=jax)
    try:
        src_a = jax.device_put(np.arange(16 * 7 * 8, dtype=np.float32).reshape(16, 7, 8))
        dst_a = jax.device_put(np.zeros((16, 7, 8), dtype=np.float32))
        c_nm = dataclasses.replace(pd_dma_ops.build_tag_contract("kv", {0: (src_a,)}, num_blocks=16, page_size=7, tp_size=1), axis0_most_major=False)
        tk_nm = p_tr2.stage_await_pull(protocol.DmaTransferTicket(uuid=0, request_id=55, tag="kv", endpoint=p_tr2.capabilities(), contract=c_nm, layers=(0,), src_slots=(0, 1, 2, 3)), [0, 1, 2, 3], c_nm, arrays_by_layer={0: (src_a,)})
        out_pools = {0: [dst_a]}
        res_nm = d_tr2.pull_into_slots(tk_nm, [4, 5, 6, 7], c_nm, pools_by_layer={0: jtt.DmaPoolEntry((dst_a,), setter=lambda na: out_pools.__setitem__(0, list(na)))})
        assert res_nm.completed and res_nm.mode == "pull_scatter"
        np.testing.assert_allclose(np.asarray(out_pools[0][0])[4:8], np.asarray(src_a)[0:4])
    finally:
        p_tr2.close()
        d_tr2.close()


def test_bench_pd_dma_dry_run_cpu() -> None:
    _require_jax_transfer()
    from rtp_llm.tpu.tests.worker import bench_pd_dma
    assert bench_pd_dma.main(["--dry-run", "--contexts", "4096", "--iters", "1", "--warmup", "0"]) == 0


def test_primary_tcp_default_and_auto_select_without_transfer_ext() -> None:
    from rtp_llm.tpu.worker.runtime.kv_transport import AutoSelectKvTransport, TcpKvWireTransport, create_kv_transport

    # Binding Directive #1: unconfigured default creates TcpKvWireTransport (scalable across arbitrary hosts/DCN).
    assert type(create_kv_transport()) is TcpKvWireTransport
    assert type(create_kv_transport({})) is TcpKvWireTransport
    assert type(create_kv_transport({"kv_transport_mode": "tcp"})) is TcpKvWireTransport
    auto = create_kv_transport({"kv_transport_mode": "auto"})
    assert type(auto) is AutoSelectKvTransport
    remote_ep = protocol.DmaEndpointInfo(host="10.99.0.2", control_address="10.99.0.2:19999", dma_supported=True)
    verdict = auto.select_path(remote_ep)
    assert verdict.selected_path == "tcp" and not verdict.dma_eligible
    auto.close()
