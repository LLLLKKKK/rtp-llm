# -*- coding: utf-8 -*-
"""L2 CPU unit tests for PdDmaCoordinator, DmaFallbackPolicy, PrefillDmaExportTracker, and kv_sync pipelining."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from _fakes import patch_engine_cfg
from rtp_llm.tpu import protocol, protocol_fixed
from rtp_llm.tpu.engine.proxy import kv_sync, pd_dma
from rtp_llm.tpu.engine.proxy.fixed_step_buffer import unpack_kv_transfer_blocks_tensor

_EP = protocol.DmaEndpointInfo(host="127.0.0.1", control_address="127.0.0.1:9999", dma_supported=True)
_C_P = protocol.DmaTagContract(
    tag="kv", num_layers=2, num_blocks=16, page_size=128, block_shape=(128, 2, 8),
    shard_block_shape=(128, 1, 8), dtype="bfloat16", shard_slot_bytes=2048, tp_size=2,
    array_dtypes=("bfloat16",), array_shard_slot_bytes=(2048,), array_shard_shapes=((128, 1, 8),),
)
_C_BAD_TP = protocol.DmaTagContract(
    tag="kv", num_layers=2, num_blocks=16, page_size=128, block_shape=(128, 2, 8),
    shard_block_shape=(128, 2, 8), dtype="bfloat16", shard_slot_bytes=4096, tp_size=1,
    array_dtypes=("bfloat16",), array_shard_slot_bytes=(4096,), array_shard_shapes=((128, 2, 8),),
)
_C_CP2 = protocol.DmaTagContract(
    tag="kv", num_layers=2, num_blocks=16, page_size=128, block_shape=(128, 2, 8),
    shard_block_shape=(128, 2, 8), dtype="bfloat16", shard_slot_bytes=4096,
    mesh_axes=("cp",), mesh_shape=(2,), pspec=("cp", None), axis0_shards=2, tp_size=1,
    array_dtypes=("bfloat16",), array_shard_slot_bytes=(4096,), array_shard_shapes=((128, 2, 8),),
)
_C_REP4 = protocol.DmaTagContract(
    tag="kv", num_layers=2, num_blocks=16, page_size=128, block_shape=(128, 2, 8),
    shard_block_shape=(128, 2, 8), dtype="bfloat16", shard_slot_bytes=4096,
    mesh_axes=("tp",), mesh_shape=(4,), pspec=(None, None), axis0_shards=1, tp_size=1,
    array_dtypes=("bfloat16",), array_shard_slot_bytes=(4096,), array_shard_shapes=((128, 2, 8),),
)
_C_HOST = protocol.DmaTagContract(tag="linear", host_only=True, dma_eligible=False)
_ST_P = pd_dma.DmaEndpointState(_EP, {"kv": _C_P, "linear": _C_HOST})
_ST_D_OK = pd_dma.DmaEndpointState(_EP, {"kv": _C_P, "linear": _C_HOST})
_ST_D_BAD_TP = pd_dma.DmaEndpointState(_EP, {"kv": _C_BAD_TP})
_ST_P_CP2 = pd_dma.DmaEndpointState(_EP, {"kv": _C_CP2})
_ST_D_REP4 = pd_dma.DmaEndpointState(_EP, {"kv": _C_REP4})


class _FakeRpcClient:
    def __init__(self, handlers: Dict[str, Any]) -> None:
        self.handlers, self.calls = handlers, []

    def send_request(self, method: str, params: Dict[str, Any], timeout: float = 10.0) -> Any:
        del timeout
        self.calls.append((method, dict(params)))
        return self.handlers[method](params)


@pytest.mark.parametrize(
    "tag,src_st,dst_st,tier,exp_use,exp_reason",
    [
        ("kv", _ST_P, _ST_D_OK, False, True, "zero_repack_dma"),
        ("kv", _ST_P, _ST_D_OK, True, False, "cache_tier_host_io"),
        ("kv", _ST_P, _ST_D_BAD_TP, False, False, "tp_mismatch:2!=1"),
        ("linear", _ST_P, _ST_D_OK, False, False, "host_only_tag"),
        ("kv", None, _ST_D_OK, False, False, "src_dma_unavailable"),
        ("kv", _ST_P_CP2, _ST_D_REP4, False, False, "axis0_shards_mismatch:2!=1"),
    ],
)
def test_fallback_policy_matrix(
    tag: str, src_st: Optional[pd_dma.DmaEndpointState], dst_st: Optional[pd_dma.DmaEndpointState],
    tier: bool, exp_use: bool, exp_reason: str,
) -> None:
    dec = pd_dma.DmaFallbackPolicy.evaluate(tag, src_st, dst_st, host_cache_tier=tier)
    assert (dec.use_dma, dec.reason) == (exp_use, exp_reason)


def test_fallback_policy_and_coordinator_config_gating() -> None:
    with patch_engine_cfg({}):
        assert pd_dma.DmaFallbackPolicy.is_enabled() is True
        assert pd_dma.PdDmaCoordinator().enabled is True
        assert pd_dma.PdDmaCoordinator(cfg={pd_dma.CFG_KV_DMA_ENABLE: False}).enabled is False
        assert pd_dma.PdDmaCoordinator(cfg={pd_dma.CFG_KV_DMA_ENABLE: "off"}).enabled is False
        assert pd_dma.PdDmaCoordinator(cfg={pd_dma.CFG_KV_DMA_ENABLE: "0"}).enabled is False
        assert pd_dma.PdDmaCoordinator(cfg={pd_dma.CFG_KV_DMA_ENABLE: "1"}).enabled is True
    with patch_engine_cfg({pd_dma.CFG_KV_DMA_ENABLE: False}):
        assert pd_dma.DmaFallbackPolicy.is_enabled() is False
        assert pd_dma.PdDmaCoordinator().enabled is False
        assert pd_dma.PdDmaCoordinator(enabled=True).enabled is True
        assert pd_dma.PdDmaCoordinator(cfg={pd_dma.CFG_KV_DMA_ENABLE: True}).enabled is True


def test_chunked_prefill_tracker_and_coordinator_cancel_vs_pull() -> None:
    tracker = pd_dma.PrefillDmaExportTracker()
    assert tracker.plan_incremental(7, "kv", [10, 11], total_tokens=150, page_size=128) == ([10, 11], 0)
    tracker.commit(7, "kv", [10, 11], total_tokens=150, page_size=128)
    assert tracker.plan_incremental(7, "kv", [10, 11, 12], total_tokens=300, page_size=128) == ([11, 12], 1)

    coord = pd_dma.PdDmaCoordinator(enabled=True)
    staged_tk = protocol.DmaTransferTicket(uuid=42, request_id=7, tag="kv", endpoint=_EP, contract=_C_P, layers=(0, 1), src_slots=(10, 11))
    p_cli = _FakeRpcClient({
        protocol.METHOD_DMA_ENDPOINT: lambda _p: {"endpoint": _EP, "contracts": {"kv": _C_P}},
        protocol.METHOD_DMA_STAGE_PULL: lambda _p: staged_tk,
        protocol.METHOD_DMA_CANCEL_PULL: lambda p: {"cancelled": True, "uuid": p["uuid"]},
    })
    d_cli = _FakeRpcClient({
        protocol.METHOD_DMA_ENDPOINT: lambda _p: {"endpoint": _EP, "contracts": {"kv": _C_P}},
        protocol.METHOD_DMA_EXEC_PULL: lambda p: protocol.DmaPullResult(
            uuid=p["ticket"].uuid, tag="kv", blocks_pulled=len(p["dst_blocks"]), bytes_pulled=128, layers_pulled=2, mode="pull_into_flat", completed=True,
        ),
    })
    tk = coord.stage_prefill_tag(p_cli, 7, "kv", [10, 11], total_tokens=256, page_size=128)
    assert tk is not None
    assert coord.pull_or_cancel_tag(p_cli, d_cli, tk, [20, 21], prefix_cache_hit=True).mode == "cancelled"
    assert any(m == protocol.METHOD_DMA_CANCEL_PULL for m, _ in p_cli.calls)
    res_ok = coord.pull_or_cancel_tag(p_cli, d_cli, tk, [20, 21], prefix_cache_hit=False)
    assert res_ok.completed and res_ok.mode == "pull_into_flat"


def test_multitag_kv_sync_layer_publish_barrier() -> None:
    writes: List[int] = []
    bridge = SimpleNamespace(enabled=True, mid_writes=-1, end_writes=-1)

    def _export(_kvc: Any, _blks: Any, _tmo: int, on_layer_staged: Any = None, **_kw: Any) -> None:
        on_layer_staged(0)
        bridge.mid_writes = len(writes)
        on_layer_staged(0)
        bridge.end_writes = len(writes)

    bridge.export_prefill = _export
    fattn = SimpleNamespace(cache_store_inputs=object(), cache_store_writer=SimpleNamespace(write=lambda _i, _l: writes.append(len(writes))), input_lengths=[1], prefix_lengths=[0], kv_cache_block_id=[[0]])
    kvc = SimpleNamespace(layer_count=1, get_seq_size_per_block=None, get_layer_cache_groups=lambda _l: [SimpleNamespace(tag="t1"), SimpleNamespace(tag="t2")])
    fmodel = SimpleNamespace(_native_pd_bridge=bridge, _kv_cache_tag="t1", _native_pd_tags=("t1", "t2"), _native_pd_tag_map={}, _native_pd_layout=None, _kv_cache_head_dim=None, config=None, kv_cache=kvc, _page_size=16)
    assert kv_sync.proxy_forward_store_hook(fmodel, {"t1": fattn, "t2": fattn}, mode=kv_sync.MODE_PREFILL, cfg={kv_sync.CFG_NATIVE_LAYER_PUBLISH: True})
    assert (bridge.mid_writes, bridge.end_writes) == (0, 2)


def test_native_pd_bridge_wires_dma_coordinator_and_tcp_fallback() -> None:
    import torch

    def _mk_cache():
        pools = {"full": torch.zeros(6, 2, 2, 4, 128, dtype=torch.bfloat16), "linear": torch.zeros(6, 64, dtype=torch.uint8)}
        groups = [[SimpleNamespace(tag=t, kv_cache_base=pools[t], kv_scale_base=None) for t in ("full", "linear")]]
        return SimpleNamespace(layer_count=1, get_layer_cache_groups=lambda _l: groups[0], get_seq_size_per_block=lambda _t="": 0)

    c_full = protocol.DmaTagContract(tag="full", num_layers=1, num_blocks=6, page_size=4, block_shape=(4, 2, 8), shard_block_shape=(4, 2, 8), dtype="bfloat16", shard_slot_bytes=128, tp_size=1, array_dtypes=("bfloat16",), array_shard_slot_bytes=(128,), array_shard_shapes=((4, 2, 8),))
    c_lin = protocol.DmaTagContract(tag="linear", host_only=True, dma_eligible=False)
    ep_st = {"endpoint": _EP, "contracts": {"full": c_full, "linear": c_lin}}
    staged_tk = protocol.DmaTransferTicket(uuid=77, request_id=9, tag="full", endpoint=_EP, contract=c_full, layers=(0,), src_slots=(1, 2))
    p_cli = _FakeRpcClient({
        protocol.METHOD_DMA_ENDPOINT: lambda _p: ep_st,
        protocol.METHOD_DMA_STAGE_PULL: lambda _p: staged_tk,
        protocol.METHOD_KV_READ: lambda p: b"\x01" * (p[protocol.INPUT_KV_TRANSFER_REF].ref.num_blocks * 64),
    })
    d_cli = _FakeRpcClient({
        protocol.METHOD_DMA_ENDPOINT: lambda _p: ep_st,
        protocol.METHOD_DMA_EXEC_PULL: lambda p: protocol.DmaPullResult(uuid=p["ticket"].uuid, tag="full", blocks_pulled=len(p["dst_blocks"]), bytes_pulled=256, layers_pulled=1, mode="pull_into_flat", completed=True),
        protocol.METHOD_KV_WRITE: lambda p: {"written": len(p[protocol.INPUT_KV_TRANSFER_REF].payload), "completed": True},
    })
    p_br, d_br = kv_sync.NativePdBridge(("p", 1), client=p_cli), kv_sync.NativePdBridge(("d", 1), client=d_cli)
    p_br.role, p_br.enabled, d_br.role, d_br.enabled = "PREFILL", True, "DECODE", True
    p_br._dma_coordinator = pd_dma.PdDmaCoordinator(enabled=True)
    d_br._dma_coordinator = pd_dma.PdDmaCoordinator(enabled=True)
    staged_layers: List[int] = []
    tickets: Dict[str, Any] = {}
    p_br.export_prefill(_mk_cache(), {"full": [1, 2], "linear": [3]}, 10000, on_layer_staged=staged_layers.append, tags=("full", "linear"), request_id=9, head_dim=128, dma_ticket_sink=tickets)
    assert staged_layers == [0, 0] and "full" in tickets
    assert [m for m, _pr in p_cli.calls if m == protocol.METHOD_KV_READ] == [protocol.METHOD_KV_READ]
    assert any(m == protocol.METHOD_DMA_STAGE_PULL and pr["tag"] == "full" for m, pr in p_cli.calls)
    d_br.import_loaded(_mk_cache(), 9, {"full": [4, 5], "linear": [2]}, 10000, tags=("full", "linear"), dma_tickets=tickets, src_client=p_cli, head_dim=128)
    assert any(m == protocol.METHOD_DMA_EXEC_PULL and pr["ticket"].uuid == 77 for m, pr in d_cli.calls)
    assert [pr[protocol.INPUT_KV_TRANSFER_REF].ref.group_tag for m, pr in d_cli.calls if m == protocol.METHOD_KV_WRITE] == ["linear"]

    d_cli.calls.clear()
    d_br.import_loaded(_mk_cache(), 10, {"full": [4, 5]}, 10000, tags=("full",), dma_tickets={"full": staged_tk}, src_client=p_cli, host_cache_tier=True, head_dim=128)
    assert any(m == protocol.METHOD_KV_WRITE and pr[protocol.INPUT_KV_TRANSFER_REF].ref.group_tag == "full" for m, pr in d_cli.calls)


def test_separate_coordinators_and_worker_servers_default_vs_explicit_ticket_handoff() -> None:
    import contextlib
    import threading
    import torch
    from rtp_llm.tpu.worker.server import RunnerBase, WorkerServer

    class _FakeKvServerRunner(RunnerBase):
        accepts_kv_tag = True
        supports_fixed_kv_transfer = True

        def __init__(self, fill_val: float, lin_val: int) -> None:
            super().__init__({})
            self.full = torch.full((6, 4, 2, 2, 128), fill_val, dtype=torch.bfloat16)
            self.lin = torch.full((6, 64), lin_val, dtype=torch.uint8)
            self.kv_read_tags: List[Optional[str]] = []
            self.kv_write_tags: List[Optional[str]] = []
            self.dma_exec_calls = 0
            self.staged_pins: Dict[int, torch.Tensor] = {}
            self._next_uuid = 100

        def kv_layers(self, tag: Optional[str] = None) -> Any:
            del tag
            return {0: SimpleNamespace(block_until_ready=lambda: None)}

        def kv_read(self, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None) -> bytes:
            del layers
            self.kv_read_tags.append(tag)
            idx = torch.tensor(blocks, dtype=torch.long)
            if tag == "linear":
                return bytes(bytearray(self.lin.index_select(0, idx).contiguous().reshape(-1).tolist()))
            sl = self.full.view(torch.int16).index_select(0, idx).contiguous().reshape(-1)
            out = bytearray(sl.numel() * 2)
            for i, v in enumerate(sl.tolist()):
                out[2 * i : 2 * i + 2] = int(v).to_bytes(2, "little", signed=True)
            return bytes(out)

        def kv_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None) -> int:
            del layers
            self.kv_write_tags.append(tag)
            idx = torch.tensor(blocks, dtype=torch.long)
            if tag == "linear":
                vals = torch.frombuffer(bytearray(payload), dtype=torch.uint8).view(len(blocks), 64)
                self.lin.index_copy_(0, idx, vals)
            else:
                vals = torch.frombuffer(bytearray(payload), dtype=torch.int16).view(len(blocks), 4, 2, 2, 128).view(torch.bfloat16)
                self.full.index_copy_(0, idx, vals)
            return len(payload)

        def kv_read_fixed(self, ref: protocol_fixed.KvTransferBlockRef) -> bytes:
            blocks = unpack_kv_transfer_blocks_tensor(ref).tolist()
            layers = list(ref.layer_ids) if ref.layer_ids else None
            return self.kv_read(blocks, layers, tag=ref.group_tag or None)

        def kv_write_fixed(self, ref: protocol_fixed.KvTransferBlockRef, payload: bytes, *, wait_for_completion: bool = False) -> int:
            del wait_for_completion
            blocks = unpack_kv_transfer_blocks_tensor(ref).tolist()
            layers = list(ref.layer_ids) if ref.layer_ids else None
            return self.kv_write(blocks, layers, payload, tag=ref.group_tag or None)

        def dma_endpoint(self) -> Dict[str, Any]:
            c_full = protocol.DmaTagContract(
                tag="full", num_layers=1, num_blocks=6, page_size=4, block_shape=(4, 2, 128),
                shard_block_shape=(4, 2, 128), dtype="bfloat16", shard_slot_bytes=4096, tp_size=1,
                array_dtypes=("bfloat16",), array_shard_slot_bytes=(4096,), array_shard_shapes=((4, 2, 128),),
            )
            c_lin = protocol.DmaTagContract(tag="linear", host_only=True, dma_eligible=False)
            return {"endpoint": _EP, "contracts": {"full": c_full, "linear": c_lin}}

        def dma_stage_pull(self, request_id: int, tag: str, blocks: List[int], layers: Optional[List[int]] = None, *, deadline_ms: int = 30000) -> protocol.DmaTransferTicket:
            del layers
            self._next_uuid += 1
            uid = self._next_uuid
            idx = torch.tensor(blocks, dtype=torch.long)
            self.staged_pins[uid] = self.full.index_select(0, idx).clone()
            return protocol.DmaTransferTicket(
                uuid=uid, request_id=int(request_id), tag=tag, endpoint=_EP,
                contract=self.dma_endpoint()["contracts"]["full"], layers=(0,),
                src_slots=tuple(int(b) for b in blocks), deadline_ms=int(deadline_ms),
            )

        def dma_exec_pull(self, ticket: protocol.DmaTransferTicket, dst_blocks: List[int]) -> protocol.DmaPullResult:
            self.dma_exec_calls += 1
            src_data = p_runner.staged_pins.pop(int(ticket.uuid))
            self.full.index_copy_(0, torch.tensor(dst_blocks, dtype=torch.long), src_data)
            return protocol.DmaPullResult(
                uuid=ticket.uuid, tag=ticket.tag, blocks_pulled=len(dst_blocks),
                bytes_pulled=len(dst_blocks) * 4096, layers_pulled=1, mode="pull_into_flat", completed=True,
            )

        def dma_cancel_pull(self, uuid: int) -> Dict[str, Any]:
            self.staged_pins.pop(int(uuid), None)
            return {"cancelled": True, "uuid": int(uuid)}

    @contextlib.contextmanager
    def _serve(runner: Any):
        srv = WorkerServer(host="127.0.0.1", port=0, runner_factory=lambda _c: runner)
        srv._runner = runner
        srv._bind()
        port = int(srv._listen_sock.getsockname()[1])
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            yield port
        finally:
            srv.shutdown()
            th.join(timeout=2.0)

    def _mk_host_cache():
        full = torch.zeros(6, 2, 2, 4, 128, dtype=torch.bfloat16)
        lin = torch.zeros(6, 64, dtype=torch.uint8)
        groups = [SimpleNamespace(tag="full", layer_id=0, kv_cache_base=full, kv_scale_base=None), SimpleNamespace(tag="linear", layer_id=0, kv_cache_base=lin, kv_scale_base=None)]
        return SimpleNamespace(full=full, lin=lin, layer_count=1, get_layer_cache_groups=lambda _l: groups, get_seq_size_per_block=lambda _t="": 4)

    p_runner, d_runner = _FakeKvServerRunner(77.0, 5), _FakeKvServerRunner(0.0, 0)
    with _serve(p_runner) as p_port, _serve(d_runner) as d_port:
        p_br = kv_sync.NativePdBridge(("127.0.0.1", p_port))
        d_br = kv_sync.NativePdBridge(("127.0.0.1", d_port))
        p_br.role, p_br.enabled, d_br.role, d_br.enabled = "PREFILL", True, "DECODE", True
        assert p_br.dma_coordinator is not d_br.dma_coordinator
        p_kvc, d_kvc = _mk_host_cache(), _mk_host_cache()
        model_cfg = SimpleNamespace(
            _native_pd_bridge=p_br, _kv_cache_tag="full", _native_pd_tags=("full", "linear"),
            _native_pd_tag_map=None, _native_pd_layout=None, _kv_cache_head_dim=128,
            config=None, kv_cache=p_kvc, _page_size=4,
        )
        d_model_cfg = SimpleNamespace(
            _native_pd_tags=("full", "linear"), _native_pd_tag_map=None, _native_pd_layout=None,
            _kv_cache_head_dim=128, config=None,
        )
        d_spec = kv_sync.resolve_native_pd_layers(d_model_cfg)
        d_kw = {"tag": d_spec.tag, "head_dim": d_spec.head_dim, "tags": d_spec.tags, "layout": d_spec.layout, "tag_map": d_spec.tag_map}
        writer = SimpleNamespace(write=lambda _inp, _lkv: None)
        attn_f = SimpleNamespace(input_lengths=[8], prefix_lengths=[0], kv_cache_block_id=[[1, 2]], kv_cache_kernel_block_id=[[1, 2]], cache_store_inputs=SimpleNamespace(request_id=[999]), cache_store_writer=writer)
        attn_l = SimpleNamespace(input_lengths=[8], prefix_lengths=[0], kv_cache_block_id=[[-1, 3]], kv_cache_kernel_block_id=[[-1, 3]], cache_store_inputs=SimpleNamespace(request_id=[999]), cache_store_writer=writer)

        # (a) Default proxy_forward_store_hook -> CacheStore -> separate d_br.import_loaded (no dma_tickets)
        assert kv_sync.proxy_forward_store_hook(model_cfg, {"full": attn_f, "linear": attn_l}, mode=kv_sync.MODE_PREFILL)
        assert len(p_runner.staged_pins) == 0
        d_kvc.full[4].copy_(p_kvc.full[1])
        d_kvc.full[5].copy_(p_kvc.full[2])
        d_kvc.lin[3].copy_(p_kvc.lin[3])
        d_br.import_loaded(d_kvc, 999, {"full": [4, 5], "linear": [3]}, 10000, **d_kw)
        assert float(d_runner.full[4:6].float().mean()) == 77.0 and int(d_runner.lin[3].min()) == 5
        assert d_runner.dma_exec_calls == 0

        # Also exercise legacy WorkerClient.kv_read + DMA WorkerClient mixin RPC roundtrip over WorkerServer
        with protocol.WorkerClient("127.0.0.1", p_port) as wc:
            assert len(wc.kv_read([1], [0], tag="linear")) == 64
            assert wc.dma_endpoint()["endpoint"] == _EP
            tk_wc = wc.dma_stage_pull(888, "full", [1])
            assert tk_wc.request_id == 888
            assert wc.dma_cancel_pull(tk_wc.uuid)["cancelled"] is True
        p_runner.kv_read_tags.clear()

        # (b) Explicit cross-process ticket handoff across distinct NativePdBridge / PdDmaCoordinator instances
        d_runner.full.zero_()
        d_runner.lin.zero_()
        d_runner.kv_write_tags.clear()
        p_kvc2, d_kvc2 = _mk_host_cache(), _mk_host_cache()
        model_cfg.kv_cache = p_kvc2
        tickets_out: Dict[str, Any] = {}
        attn_f2 = SimpleNamespace(input_lengths=[8], prefix_lengths=[0], kv_cache_block_id=[[1, 2]], kv_cache_kernel_block_id=[[1, 2]], cache_store_inputs=SimpleNamespace(request_id=[1000]), cache_store_writer=writer)
        attn_l2 = SimpleNamespace(input_lengths=[8], prefix_lengths=[0], kv_cache_block_id=[[-1, 3]], kv_cache_kernel_block_id=[[-1, 3]], cache_store_inputs=SimpleNamespace(request_id=[1000]), cache_store_writer=writer)
        assert kv_sync.proxy_forward_store_hook(model_cfg, {"full": attn_f2, "linear": attn_l2}, mode=kv_sync.MODE_PREFILL, dma_ticket_sink=tickets_out)
        assert "full" in tickets_out and p_runner.kv_read_tags == ["linear"]
        assert p_br.dma_coordinator.tracker.plan_incremental(1000, "full", [1, 2], total_tokens=8, page_size=4) == ([], 2)
        d_kvc2.lin[3].copy_(p_kvc2.lin[3])
        d_br.import_loaded(d_kvc2, 1000, {"full": [4, 5], "linear": [3]}, 10000, dma_tickets=tickets_out, src_client=None, **d_kw)
        assert d_runner.dma_exec_calls == 1 and d_runner.kv_write_tags == ["linear"]
        assert float(d_runner.full[4:6].float().mean()) == 77.0 and int(d_runner.lin[3].min()) == 5
