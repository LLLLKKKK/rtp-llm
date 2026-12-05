# -*- coding: utf-8 -*-
"""CPU unit tests for the CUDA-style DP host coordinator (D engine processes -> one host worker)."""
from __future__ import annotations

from array import array
import os
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest
import torch

from _ast_util import load_proxy_class
from _fakes import kv_cache_cfg
from rtp_llm.tpu import protocol as P
from rtp_llm.tpu import protocol_fixed as PF
from rtp_llm.tpu.engine.config.parallel_config import resolve_local_dp
from rtp_llm.tpu.engine.models.base import TpuEngineFaceBase
from rtp_llm.tpu.engine.proxy import dp_proxy_client as DPC
from rtp_llm.tpu.engine.proxy import proxy_2graph_wire as W
from rtp_llm.tpu.engine.proxy.dp_coordinator import DpCoordinatorClient, DpHostCoordinatorServer, coordinator_address, epoch_of
from rtp_llm.tpu.engine.proxy.dp_coordinator_merge import DpMergeError, merge_graph1, slice_rows, translate_kv_params
from rtp_llm.tpu.protocol import WorkerRequestError

BPD, MSPR = 100, 8


def _wire(vals: List[int], k: int = 1, dt: str = "int32") -> Tuple[bytes, str, List[int]]:
    return (array("i", vals).tobytes(), dt, [len(vals) // k, k])


def _decode_i32(w: Tuple[bytes, str, List[int]]) -> List[int]:
    a = array("i")
    a.frombytes(w[0])
    return list(a)


class FakeWorker:
    """Fake host WorkerClient: result rows are keyed by the (global) first block id of each row."""

    def __init__(self, fail_submit: bool = False) -> None:
        self.lock = threading.Lock()
        self.calls: List[Tuple[str, Any]] = []
        self.pending: Dict[int, Dict[str, Any]] = {}
        self._h = 100
        self.fail_submit = fail_submit
        self.fetch_count = 0

    def _new(self, kind: str, wire: Dict[str, Any]) -> int:
        self._h += 1
        self.pending[self._h] = {"kind": kind, "wire": wire}
        return self._h

    def forward_submit(self, wire: Dict[str, Any], client_window: int = 1, timeout: Optional[float] = None) -> Dict[str, Any]:
        with self.lock:
            self.calls.append(("forward_submit", wire))
            if self.fail_submit:
                raise RuntimeError("worker exploded")
            h = self._new("g1", wire)
            return {"handle": h, "in_flight": 1, "queue_ahead": 0, "shape": [1, 2], "dtype": "bfloat16", "device_hidden_handle": (500 + h) if wire.get("cache_device_hidden") else None}

    def _rows(self, wire: Dict[str, Any]) -> List[int]:
        return [int(r[0]) for r in wire["block_tables"]]

    def forward_fetch(self, handle: int, block: bool = True, timeout_ms: int = 1000, timeout: Optional[float] = None) -> Dict[str, Any]:
        with self.lock:
            self.fetch_count += 1
            self.calls.append(("forward_fetch", handle))
            wire = self.pending[handle]["wire"]
            rows = self._rows(wire)
            n_tok = int(wire["total_tokens"])
            return {
                "ready": True, "handle": handle, "sampled_tokens": _wire(rows),
                "logits": (array("f", [float(r) for r in rows for _ in range(4)]).tobytes(), "float32", [len(rows), 4]),
                "hidden_states": _wire(list(range(n_tok))),
            }

    def forward(self, wire: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            self.calls.append(("forward", wire))
            rows = self._rows(wire)
            return {"accepted_tokens": _wire(rows), "accept_len": _wire([1] * len(rows)), "is_spec": False}

    def spec_accept_and_propose_submit(self, wire: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            self.calls.append(("g2_submit", wire))
            return {"rpc_handle": self._new("g2", wire)}

    def spec_accept_and_propose_fetch(self, handle: int, block: bool = True, timeout_ms: int = 1000, timeout: Optional[float] = None) -> Dict[str, Any]:
        with self.lock:
            self.fetch_count += 1
            self.calls.append(("g2_fetch", handle))
            wire = self.pending[handle]["wire"]
            slots = list(wire["request_slots"])
            n = len(slots)
            return {
                "ready": True, "accepted_tokens": _wire([s * 10 for s in slots for _ in range(2)], 2), "accept_len": _wire([2] * n),
                "next_draft_tokens": _wire(slots), "stream_errors": [None] * n,
            }

    def forward_reset(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        with self.lock:
            self.calls.append(("forward_reset", None))
            return {"dropped": 0}

    def send_request(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Any:
        with self.lock:
            self.calls.append((method, dict(params or {})))
            return {"freed_blocks": len((params or {}).get("blocks", [])), "completed": True, "released": True}

    def close(self) -> None:
        return None

    def of(self, name: str) -> List[Any]:
        return [c[1] for c in self.calls if c[0] == name]


def _server(d: int, worker: Optional[FakeWorker] = None, **kw: Any) -> Tuple[DpHostCoordinatorServer, FakeWorker, List[DpCoordinatorClient]]:
    w = worker or FakeWorker()
    kw.setdefault("barrier_timeout_s", 5.0)
    srv = DpHostCoordinatorServer(lambda: w, d, BPD, MSPR, page_size=128, **kw)
    return srv, w, [DpCoordinatorClient(r, server=srv) for r in range(d)]


def _g1(rank: int, n: int, *, spec: bool = False, mode: str = "decode", base: int = 1, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    blocks = [[base + i, base + i + 1] for i in range(n)]
    w: Dict[str, Any] = {
        "step_id": 7 + rank, "token_ids": list(range(n)), "positions": list(range(n)), "seq_lens": [5] * n, "q_lens": [1] * n,
        "cu_seqlens": list(range(n + 1)), "block_tables": blocks, "total_tokens": n, "num_seqs": n, "mode": mode,
        "is_target_verify": spec, "cache_device_hidden": spec, "skip_wire_hidden": True, "compute_lm_head": True,
        "return_sampled_tokens": not spec, "request_slots": list(range(n)), "client_window": 2,
    }
    if spec:
        w["propose_step"] = 2
    w.update(extra or {})
    return w


def _run(d: int, fn: Callable[[int], Any]) -> List[Any]:
    out: List[Any] = [None] * d

    def body(r: int) -> None:
        try:
            out[r] = fn(r)
        except BaseException as exc:  # noqa: BLE001
            out[r] = exc

    ts = [threading.Thread(target=body, args=(r,)) for r in range(d)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    return out


# ---------------------------------------------------------------------------------------------- Graph 1 normal async
@pytest.mark.parametrize("d,counts", [(2, [2, 1]), (4, [1, 2, 3, 1])])
def test_normal_async_depth2_single_host_submit_offsets_and_row_slicing(d: int, counts: List[int]) -> None:
    srv, worker, cl = _server(d)
    acks: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def submit(r: int) -> None:
        for step in range(2):  # async depth 2: both epochs in flight before any fetch
            acks[(step, r)] = cl[r].dp_submit_graph1(_g1(r, counts[r], base=1 + step * 10), step_kind="decode", in_flight=step)

    for e in _run(d, submit):
        assert e is None
    subs = worker.of("forward_submit")
    assert len(subs) == 2  # ONE host submit per epoch
    w0 = subs[0]
    assert w0["dp_size"] == d and w0["num_seqs"] == sum(counts) and w0["total_tokens"] == sum(counts)
    assert w0["dp_ranks"] == [r for r in range(d) for _ in range(counts[r])] and w0["dp_pack_order"] == list(range(sum(counts)))
    assert w0["request_slots"] == [r * MSPR + i for r in range(d) for i in range(counts[r])]
    assert [row[0] for row in w0["block_tables"]] == [r * BPD + 1 + i for r in range(d) for i in range(counts[r])]
    assert w0["cu_seqlens"] == list(range(sum(counts) + 1)) and w0["client_window"] == 2
    start = 0
    for r in range(d):
        assert acks[(0, r)]["row_slice"] == [start, start + counts[r]]
        start += counts[r]

    def fetch(r: int) -> List[Dict[str, Any]]:
        return [cl[r].dp_fetch_normal(acks[(s, r)]["handle"], timeout_ms=1000) for s in range(2)]

    res = _run(d, fetch)
    assert worker.fetch_count == 2  # ONE host fetch per epoch regardless of D
    for r in range(d):
        for s in range(2):
            toks = _decode_i32(res[r][s]["sampled_tokens"])
            assert toks == [r * BPD + 1 + s * 10 + i for i in range(counts[r])]
            assert res[r][s]["logits"][2] == [counts[r], 4] and res[r][s]["handle"] == acks[(s, r)]["handle"]


def test_hidden_states_sliced_by_tokens_and_epochs_advance_per_rank() -> None:
    srv, worker, cl = _server(2)
    for r in (0, 1):
        assert cl[r].epoch == epoch_of(0, 0)
    pre = lambda r: cl[r].dp_submit_graph1(_g1(r, 2, extra={"q_lens": [2, 2], "token_ids": [1, 2, 3, 4], "positions": [0, 1, 0, 1], "total_tokens": 4}))
    acks = _run(2, pre)
    assert cl[0].epoch == epoch_of(0, 1) and cl[1].epoch == epoch_of(0, 1)
    res = _run(2, lambda r: cl[r].dp_fetch_normal(acks[r]["handle"]))
    # 4 sequence rows / 8 tokens: hidden leading dim 8 == total tokens -> sliced by token ranges [0,4) / [4,8)
    for r in (0, 1):
        assert _decode_i32(res[r]["hidden_states"]) == list(range(4 * r, 4 * r + 4))


# ---------------------------------------------------------------------------------------------- Graph 1 + Graph 2 + masks
def _g2(rank: int, g1_ack: Dict[str, Any], n: int, *, mask_rows: int = 0, base: int = 1) -> Dict[str, Any]:
    w: Dict[str, Any] = {
        "step_id": 9, "rpc_handle": g1_ack["handle"], P.SPEC2G_INPUT_HIDDEN_HANDLE: 777, P.SPEC2G_INPUT_LOGITS_HANDLE: 777,
        "draft_tokens": [[rank * 10 + i, rank * 10 + i + 1] for i in range(n)], "spec_cap": [2] * n,
        "sampling_params": {"do_sample": [bool(rank)] * n, "temperature": [0.5 + rank] * n, "top_k": [rank] * n, "top_p": [1.0] * n, "prng_seed": [rank] * n, "force_accept": [False] * n},
        "request_slots": list(range(n)), "draft_block_tables": [[base + i, base + i + 1] for i in range(n)], "draft_kv_lens": [5 + rank] * n,
        "propose_steps": 2, "vocab_size": 64, "update_future_map": True,
    }
    if mask_rows:
        w["packed_allow_mask"] = [[rank + 1, -1] for _ in range(mask_rows)]
        w["logits_row_indices"] = list(range(mask_rows))
        w["has_allow_mask"] = True
    else:
        w["has_allow_mask"] = False
    return w


def test_g1_g2_with_xgrammar_mask_merge_and_g2_row_slicing() -> None:
    d, counts = 2, [2, 3]
    srv, worker, cl = _server(d)
    g1 = _run(d, lambda r: cl[r].dp_submit_graph1(_g1(r, counts[r], spec=True), step_kind="spec"))
    assert len(worker.of("forward_submit")) == 1 and worker.of("forward_submit")[0]["is_target_verify"] is True
    dev_hidden = g1[0]["device_hidden_handle"]
    assert dev_hidden == g1[1]["device_hidden_handle"] and dev_hidden is not None
    masks = [1, 2]
    g2 = _run(d, lambda r: cl[r].dp_submit_graph2(_g2(r, g1[r], counts[r], mask_rows=masks[r])))
    sub = worker.of("g2_submit")
    assert len(sub) == 1
    w = sub[0]
    assert w["draft_tokens"] == [[0, 1], [1, 2], [10, 11], [11, 12], [12, 13]]
    assert w["sampling_params"]["temperature"] == [0.5, 0.5, 1.5, 1.5, 1.5] and w["sampling_params"]["do_sample"] == [False, False, True, True, True]
    assert w["spec_cap"] == [2] * 5 and w["draft_kv_lens"] == [5, 5, 6, 6, 6]
    assert w["request_slots"] == [0, 1, MSPR, MSPR + 1, MSPR + 2]
    assert w["dp_ranks"] == [0, 0, 1, 1, 1] and w["dp_pack_order"] == list(range(5)) and w["dp_size"] == d
    assert [row[0] for row in w["draft_block_tables"]] == [1, 2, BPD + 1, BPD + 2, BPD + 3]
    # xgrammar: rank0 rows [0,2) own 1 mask row, rank1 starts at G1 row 2 -> its two mask rows land at logits rows 2,3
    assert w["packed_allow_mask"] == [[1, -1], [2, -1], [2, -1]] and w["logits_row_indices"] == [0, 2, 3]
    assert w["has_allow_mask"] is True and w[P.SPEC2G_INPUT_HIDDEN_HANDLE] == dev_hidden and w["propose_steps"] == 2
    assert g2[0]["row_slice"] == [0, 2] and g2[1]["row_slice"] == [2, 5]
    res = _run(d, lambda r: cl[r].dp_fetch_graph2(g2[r]["handle"]))
    assert _decode_i32(res[0]["accepted_tokens"]) == [0, 0, 10, 10] and _decode_i32(res[1]["next_draft_tokens"]) == [MSPR, MSPR + 1, MSPR + 2]
    assert len(res[0]["stream_errors"]) == 2 and len(res[1]["stream_errors"]) == 3 and worker.fetch_count == 1


def test_spec_round_with_noop_rank_joins_graph2_with_empty_slice() -> None:
    srv, worker, cl = _server(2)

    def g1(r: int) -> Dict[str, Any]:
        if r == 1:
            return cl[1].dp_submit_graph1(None, step_kind="noop", is_noop=True)
        return cl[0].dp_submit_graph1(_g1(0, 2, spec=True), step_kind="spec")

    a = _run(2, g1)
    assert a[1]["dp_spec_round"] is True and a[1]["row_slice"] == [0, 0] and "dp_spec_round" not in a[0]
    assert worker.of("forward_submit")[0]["num_seqs"] == 2  # noop contributes zero rows
    g2 = _run(2, lambda r: cl[r].dp_submit_graph2(_g2(0, a[0], 2) if r == 0 else {"rpc_handle": a[1]["handle"]}, is_noop=(r == 1)))
    assert g2[1]["row_slice"] == [0, 0]
    res = _run(2, lambda r: cl[r].dp_fetch_graph2(g2[r]["handle"]))
    assert res[1]["accepted_tokens"][2][0] == 0 and res[0]["accepted_tokens"][2][0] == 2


# ---------------------------------------------------------------------------------------------- idle / drain / sync
def test_all_idle_makes_no_worker_call_and_advances_epoch() -> None:
    srv, worker, cl = _server(4)
    res = _run(4, lambda r: cl[r].dp_submit_graph1(None, step_kind="noop", is_noop=True))
    assert all(r == {"dp_all_idle": True} for r in res) and worker.calls == []
    assert all(c.epoch == epoch_of(0, 1) for c in cl)


def test_one_rank_idle_other_rank_runs_and_noop_fetch_is_empty() -> None:
    srv, worker, cl = _server(2)
    a = _run(2, lambda r: cl[r].dp_submit_graph1(None if r == 0 else _g1(1, 2), step_kind="noop" if r == 0 else "decode", is_noop=(r == 0)))
    assert a[0]["row_slice"] == [0, 0] and a[1]["row_slice"] == [0, 2] and "dp_spec_round" not in a[0]
    w = worker.of("forward_submit")[0]
    assert w["dp_ranks"] == [1, 1] and [row[0] for row in w["block_tables"]] == [BPD + 1, BPD + 2]
    res = _run(2, lambda r: cl[r].dp_fetch_normal(a[r]["handle"]))
    assert res[0]["ready"] is True and "sampled_tokens" not in res[0]
    assert _decode_i32(res[1]["sampled_tokens"]) == [BPD + 1, BPD + 2]


def test_drain_first_then_resubmit_same_epoch_next_attempt() -> None:
    srv, worker, cl = _server(2)
    ep = cl[0].epoch
    first = _run(2, lambda r: cl[r].dp_submit_graph1(_g1(r, 1), needs_drain=(r == 1), in_flight=2 if r == 0 else 0, attempt=0))
    assert first == [{"dp_drain_first": True}, {"dp_drain_first": True}] and worker.calls == []
    assert cl[0].epoch == ep and cl[1].epoch == ep  # epoch re-issued, not advanced
    second = _run(2, lambda r: cl[r].dp_submit_graph1(_g1(r, 1), needs_drain=(r == 1), in_flight=0, attempt=1))
    assert all("handle" in a for a in second) and len(worker.of("forward_submit")) == 1
    assert cl[0].epoch == epoch_of(0, 1)


def test_needs_drain_without_inflight_runs_immediately() -> None:
    srv, worker, cl = _server(2)
    res = _run(2, lambda r: cl[r].dp_submit_graph1(_g1(r, 1), needs_drain=True, in_flight=0))
    assert all("handle" in a for a in res)


def test_sync_fallback_merged_single_call_with_per_rank_slices() -> None:
    srv, worker, cl = _server(2)

    def sync(r: int) -> Dict[str, Any]:
        wire = _g1(r, 2, base=1, extra={"is_spec": False, "sync_fallback_reason": "xgrammar", "return_sampled_tokens": True})
        return cl[r].dp_sync_fallback(wire)

    res = _run(2, sync)
    assert len(worker.of("forward")) == 1 and worker.of("forward_submit") == []
    merged = worker.of("forward")[0]
    assert merged["num_seqs"] == 4 and merged["is_spec"] is False and merged["sync_fallback_reason"] == "xgrammar"
    assert _decode_i32(res[0]["accepted_tokens"]) == [1, 2] and _decode_i32(res[1]["accepted_tokens"]) == [BPD + 1, BPD + 2]
    assert res[1]["row_slice"] == [2, 4]


def test_sync_drain_first_when_other_rank_has_rounds_in_flight() -> None:
    srv, worker, cl = _server(2)

    def sync_or_sub(r: int) -> Dict[str, Any]:
        if r == 0:
            return cl[0].dp_sync_fallback(_g1(0, 1, extra={"is_spec": False}), in_flight=0, attempt=0)
        return cl[1].dp_submit_graph1(_g1(1, 1), in_flight=2, attempt=0)

    res = _run(2, sync_or_sub)
    assert res == [{"dp_drain_first": True}] * 2 and worker.calls == []
    res2 = _run(2, lambda r: cl[0].dp_sync_fallback(_g1(0, 1, extra={"is_spec": False}), attempt=1) if r == 0 else cl[1].dp_submit_graph1(_g1(1, 1), in_flight=0, attempt=1))
    # sync rank + normal rank in one epoch: two host calls (sync forward + async submit), each correctly sliced
    assert len(worker.of("forward")) == 1 and len(worker.of("forward_submit")) == 1
    assert _decode_i32(res2[0]["accepted_tokens"]) == [1] and "handle" in res2[1]
    assert worker.of("forward_submit")[0]["dp_ranks"] == [1]


def test_mixed_spec_and_normal_ranks_split_into_two_host_submits() -> None:
    srv, worker, cl = _server(2)
    a = _run(2, lambda r: cl[r].dp_submit_graph1(_g1(r, 1, spec=(r == 0)), step_kind="spec" if r == 0 else "decode"))
    subs = worker.of("forward_submit")
    assert len(subs) == 2 and {s["is_target_verify"] for s in subs} == {True, False}
    res = cl[1].dp_fetch_normal(a[1]["handle"])
    assert _decode_i32(res["sampled_tokens"]) == [BPD + 1]


# ---------------------------------------------------------------------------------------------- KV routing
def test_kv_free_release_and_worker_op_translate_block_ids_per_rank() -> None:
    srv, worker, cl = _server(4)
    for r in range(4):
        cl[r].dp_kv_free([1, 2, 0, -1], tag="mla")
    frees = worker.of(P.METHOD_KV_FREE)
    assert sorted(frees, key=lambda p: p["blocks"][0]) == [{"blocks": [r * BPD + 1, r * BPD + 2, r * BPD, -1], "tag": "mla"} for r in range(4)]
    cl[2].dp_release_request(12345)
    assert worker.of(P.METHOD_RELEASE_REQUEST) == [{"request_id": 12345}]
    cl[3].dp_worker_op(P.METHOD_KV_COPY, {"source_blocks": [1], "target_blocks": [2], "layers": None})
    assert worker.of(P.METHOD_KV_COPY)[0]["source_blocks"] == [3 * BPD + 1] and worker.of(P.METHOD_KV_COPY)[0]["target_blocks"] == [3 * BPD + 2]
    ref = PF.KvTransferBlockRef(request_id="r", group_tag="g", layer_ids=(0,), block_ids_i32=array("i", [1, 2]).tobytes(), num_blocks=2, chunk_id=0)
    p = translate_kv_params(P.METHOD_KV_READ, {P.INPUT_KV_TRANSFER_REF: PF.KvTransferRpcArgs(ref=ref)}, lambda tag: 300)
    assert _decode_i32((p[P.INPUT_KV_TRANSFER_REF].ref.block_ids_i32, "int32", [2, 1])) == [301, 302]
    hdr = PF.KvCopyBatchHeader(group_tags=("g",), num_ops=1, mapping_bytes=array("i", [0, 4, 5]).tobytes())
    p = translate_kv_params(P.METHOD_KV_COPY, {P.INPUT_KV_COPY_HEADER: hdr}, lambda tag: 100)
    assert _decode_i32((p[P.INPUT_KV_COPY_HEADER].mapping_bytes, "int32", [3, 1])) == [0, 104, 105]


def test_rank_worker_client_translates_kv_params_on_the_wire() -> None:
    sent: List[Tuple[str, Dict[str, Any]]] = []
    topo = DPC.DpTopology(3, lambda: SimpleNamespace(dp_init_info=lambda: {"blocks_per_dp": BPD, "blocks_per_dp_by_tag": {"lin": 10}}))
    wc = DPC.DpRankWorkerClient("127.0.0.1", 1, topo)
    wc._dp_topology = topo
    orig = P.WorkerClient.send_request
    P.WorkerClient.send_request = lambda self, m, p=None, timeout=None: sent.append((m, p)) or {}  # type: ignore[assignment]
    try:
        wc.send_request(P.METHOD_KV_FREE, {"blocks": [1, 2], "tag": "lin"})
        wc.send_request(P.METHOD_KV_COPY, {"source_blocks": [1], "target_blocks": [2], "layers": None})
        wc.send_request(P.METHOD_HEALTH, {})
    finally:
        P.WorkerClient.send_request = orig  # type: ignore[assignment]
    assert sent[0][1]["blocks"] == [31, 32] and sent[1][1]["source_blocks"] == [301] and sent[2] == (P.METHOD_HEALTH, {})


# ---------------------------------------------------------------------------------------------- failure model
def test_worker_error_aborts_epoch_resets_once_and_next_epoch_recovers() -> None:
    worker = FakeWorker(fail_submit=True)
    srv, _, cl = _server(2, worker)
    res = _run(2, lambda r: cl[r].dp_submit_graph1(_g1(r, 1)))
    assert all(type(e) is WorkerRequestError and "worker exploded" in str(e) for e in res)
    assert len(worker.of("forward_reset")) == 1 and cl[0].gen == 1 and cl[1].gen == 1
    worker.fail_submit = False
    # every rank's executor recovery then calls reset_async: no extra worker reset, no extra generation bump
    assert [c.dp_reset_async("recover")["reset"] for c in cl] == [False, False]
    assert len(worker.of("forward_reset")) == 1 and cl[0].gen == 1 and cl[1].gen == 1
    ok = _run(2, lambda r: cl[r].dp_submit_graph1(_g1(r, 1)))
    assert all("handle" in a for a in ok) and cl[0].epoch == epoch_of(1, 1)


def test_barrier_timeout_poisons_epoch_stale_rank_realigns_and_recovers() -> None:
    srv, worker, cl = _server(2, barrier_timeout_s=0.3)
    t0 = time.monotonic()
    with pytest.raises(WorkerRequestError, match="timed out"):
        cl[0].dp_submit_graph1(_g1(0, 1))  # rank 1 never arrives
    assert time.monotonic() - t0 < 5 and len(worker.of("forward_reset")) == 1 and cl[0].gen == 1
    with pytest.raises(WorkerRequestError, match="stale DP generation"):
        cl[1].dp_submit_graph1(_g1(1, 1))  # late rank still on generation 0: rejected, then adopts gen 1 / seq 0
    assert cl[1].gen == 1 and cl[1].epoch == epoch_of(1, 0)
    ok = _run(2, lambda r: cl[r].dp_submit_graph1(_g1(r, 1)))
    assert all("handle" in a for a in ok)


def test_blocked_rank_woken_by_peer_reset_async_which_runs_once() -> None:
    srv, worker, cl = _server(2)
    box: Dict[str, Any] = {}

    def waiter() -> None:
        try:
            cl[0].dp_submit_graph1(_g1(0, 1))
        except BaseException as exc:  # noqa: BLE001
            box["err"] = exc

    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.2)
    cl[1].dp_reset_async("executor recover")
    cl[0].dp_reset_async("executor recover")  # second reset of the same generation is a no-op
    t.join(10)
    assert type(box["err"]) is WorkerRequestError and "reset_async" in str(box["err"])
    assert len(worker.of("forward_reset")) == 1
    ok = _run(2, lambda r: cl[r].dp_submit_graph1(_g1(r, 1)))
    assert all("handle" in a for a in ok)


def test_merge_errors_become_epoch_errors_not_hangs() -> None:
    srv, worker, cl = _server(2)
    bad = lambda r: cl[r].dp_submit_graph1(_g1(r, 1, extra={"request_slots": [MSPR + 3]}) if r == 1 else _g1(r, 1))
    res = _run(2, bad)
    assert all(type(e) is WorkerRequestError and "max_seqs_per_rank" in str(e) for e in res)
    with pytest.raises(DpMergeError):
        merge_graph1([(0, _g1(0, 1)), (1, {**_g1(1, 1), "is_target_verify": True, "propose_step": 2})], dp_size=2, blocks_per_dp=BPD, max_seqs_per_rank=MSPR)


def test_unknown_or_foreign_handles_are_rejected() -> None:
    srv, worker, cl = _server(2)
    with pytest.raises(WorkerRequestError, match="unknown fetch handle"):
        cl[0].dp_fetch_normal(1234 * 2)
    a = _run(2, lambda r: cl[r].dp_submit_graph1(_g1(r, 1)))
    with pytest.raises(WorkerRequestError, match="does not belong"):
        cl[0].dp_fetch_normal(a[1]["handle"])


# ---------------------------------------------------------------------------------------------- transport / bring-up
def test_uds_transport_followers_connect_and_init_info_blocks_until_ready() -> None:
    path = os.path.join(tempfile.mkdtemp(prefix="dpcoord"), "c.sock")
    w = FakeWorker()
    srv = DpHostCoordinatorServer(lambda: w, 2, None, MSPR, barrier_timeout_s=5.0)
    addr = ("unix", path)
    box: Dict[str, Any] = {}

    def follower() -> None:
        box["c"] = DPC.connect_dp_follower(1, address=addr, timeout_s=10.0, poll_s=0.05)
        box["info"] = box["c"].dp_init_info()

    DPC.reset_dp_state()
    t = threading.Thread(target=follower)
    t.start()
    time.sleep(0.3)  # follower retries while rank 0 has not started its server yet
    srv.start(addr)
    time.sleep(0.2)
    assert t.is_alive()  # connected, but init_info blocks until the host worker is initialised
    srv.set_ready(BPD, 128, {"max_in_flight": 2})
    t.join(10)
    try:
        assert box["info"]["blocks_per_dp"] == BPD and box["info"]["dp_size"] == 2 and box["info"]["capabilities"]["needs_dp_step_sync"] is True
        rank0 = srv.local_client()
        acks = _run(2, lambda r: (rank0 if r == 0 else box["c"]).dp_submit_graph1(_g1(r, 2), step_kind="decode"))  # follower over the UDS
        assert [a["row_slice"] for a in acks] == [[0, 2], [2, 4]]
        res = box["c"].dp_fetch_normal(acks[1]["handle"])
        assert _decode_i32(res["sampled_tokens"]) == [BPD + 1, BPD + 2]
    finally:
        box["c"].close()
        srv.close()
        DPC.reset_dp_state()
    assert not os.path.exists(path)
    assert coordinator_address(9790) == ("unix", "/tmp/rtp_tpu_dp_coord_9790.sock")


def test_follower_connect_gives_up_after_health_timeout() -> None:
    DPC.reset_dp_state()
    with pytest.raises(Exception, match="unreachable"):
        DPC.connect_dp_follower(1, address=("unix", "/tmp/definitely_missing_dp.sock"), timeout_s=0.2, poll_s=0.05)


def _face(local_rank: int, local_world: int, **kv: Any) -> Any:
    class _Face:
        _is_draft_face = False
        _last_runner_state = None
        _on_worker_state_fetched = TpuEngineFaceBase._on_worker_state_fetched
        _check_kv_capacity = TpuEngineFaceBase._check_kv_capacity

    f = _Face()
    f.kv_cache_config = kv_cache_cfg(**{"test_block_num": 0, **kv})
    f.parallelism_config = SimpleNamespace(tp_size=1, dp_size=local_world, local_world_size=local_world, local_rank=local_rank)
    return f


def test_bring_up_sizes_every_rank_from_blocks_per_dp_and_capacity_check() -> None:
    DPC.reset_dp_state()
    path = os.path.join(tempfile.mkdtemp(prefix="dpcoord"), "c.sock")
    pc0 = SimpleNamespace(tp_size=1, local_world_size=2, local_rank=0)
    try:
        assert resolve_local_dp(pc0) == (2, 0) and resolve_local_dp(SimpleNamespace(tp_size=2, local_world_size=2, local_rank=1)) == (1, 0)
        DPC.start_dp_leader(2, MSPR, factory=FakeWorker, address=("unix", path))
        leader = _face(0, 2)
        leader._on_worker_state_fetched({"num_blocks": 200, "page_size": 128})
        assert leader.kv_cache_config.test_block_num == 100 and DPC.dp_blocks_per_dp() == 100
        follower = _face(1, 2)
        follower._on_worker_state_fetched({"num_blocks": 200})
        assert follower.kv_cache_config.test_block_num == 100
        follower._check_kv_capacity(200, tag="full")  # engine test_block_num == blocks_per_dp
        follower.kv_cache_config.test_block_num = 101
        with pytest.raises(RuntimeError, match="blocks_per_dp=100"):
            follower._check_kv_capacity(200, tag="full")
        solo = _face(0, 1)
        solo._on_worker_state_fetched({"num_blocks": 200})
        assert solo.kv_cache_config.test_block_num == 200  # D == 1: untouched legacy sizing
    finally:
        DPC.reset_dp_state()


# ---------------------------------------------------------------------------------------------- proxy wiring / wire helpers
def _rank_proxy(client: DpCoordinatorClient) -> Any:
    ad = DPC.DpProxyClient(client)
    return SimpleNamespace(
        _rpc_client=lambda: ad, _client=None, _native_pd_bridge=None, config=SimpleNamespace(vocab_size=64), _worker_caps=None,
        _dev_handles_by_rpc={}, _last_device_hidden_handle=None, _local_dp_size=2, _dp_max_seqs_per_rank=MSPR, _parallel_cfg=SimpleNamespace(dp_size=2, max_seqs_per_rank=0),
        _async_forward=SimpleNamespace(pipeline_depth=2, sync_debug=False, _enabled=True), sync_debug=False,
    )


def _cpp_g1(n: int, *, noop: bool = False, spec: bool = False, **dp: Any) -> Dict[str, Any]:
    p: Dict[str, Any] = {"step_id": 1, "client_window": 2, "mode": "decode", "is_target_verify": spec, "propose_step": 2 if spec else 0,
                         "cache_device_hidden": spec, "skip_wire_hidden": True, "compute_lm_head": True, "return_sampled_tokens": not spec,
                         "step_kind": "noop" if noop else ("spec" if spec else "decode"), "is_noop": noop, "needs_drain": False, "in_flight": 0, "attempt": 0}
    if not noop:
        p.update({"token_ids": torch.arange(n, dtype=torch.int32), "positions": torch.zeros(n, dtype=torch.int32), "seq_lens": torch.full((n,), 5, dtype=torch.int32),
                  "q_lens": torch.ones(n, dtype=torch.int32), "cu_seqlens": torch.arange(n + 1, dtype=torch.int32), "block_tables": torch.tensor([[1 + i, 2 + i] for i in range(n)], dtype=torch.int32),
                  "request_slots": list(range(n)), "total_tokens": n, "num_seqs": n})
    p.update(dp)
    return p


def test_wire_helpers_dp_flags_noop_all_idle_and_drain_passthrough() -> None:
    srv, worker, cl = _server(2)
    px = [_rank_proxy(c) for c in cl]
    idle = _run(2, lambda r: W.submit_graph1_wire(px[r], _cpp_g1(0, noop=True)))
    assert all(a["dp_all_idle"] is True and a["rpc_handle"] == -1 for a in idle) and worker.calls == []
    drain = _run(2, lambda r: W.submit_graph1_wire(px[r], _cpp_g1(1, needs_drain=(r == 0), in_flight=1 if r == 1 else 0)))
    assert all(a["dp_drain_first"] is True and a["rpc_handle"] == -1 for a in drain)
    ok = _run(2, lambda r: W.submit_graph1_wire(px[r], _cpp_g1(1, attempt=1)))
    assert all(a["rpc_handle"] >= 0 and a["dp_all_idle"] is False for a in ok)
    res = _run(2, lambda r: W.fetch_normal_wire(px[r], ok[r]["rpc_handle"], timeout_ms=500))
    assert res[0]["sampled_tokens"].tolist() == [[1]] or res[0]["sampled_tokens"].tolist() == [1]
    assert W.reset_async_forward(px[0])["reset"] is True


def test_plain_one_graph_async_across_two_ranks_with_mask_and_host_sampling() -> None:
    """Non-spec 1-graph: Graph 1 submit + fetch only (NO Graph 2); a logits-only worker is sampled on host per rank."""

    class LogitsWorker(FakeWorker):
        def forward_fetch(self, handle: int, block: bool = True, timeout_ms: int = 1000, timeout: Optional[float] = None) -> Dict[str, Any]:
            with self.lock:
                wire = self.pending[handle]["wire"]
                n = int(wire["num_seqs"])
                lg = torch.zeros(n, 64)
                lg[:, 7] = 5.0  # token 7 is the argmax everywhere, the mask will forbid it for masked rows
                return {"ready": True, "handle": handle, "logits": (array("f", lg.reshape(-1).tolist()).tobytes(), "float32", [n, 64])}

    worker = LogitsWorker()
    srv, _, cl = _server(2, worker)
    px = [_rank_proxy(c) for c in cl]
    # rank 0: 2 rows, row 1 masked to ONLY token 3; rank 1: 1 row, sampling params: do_sample False -> argmax = 7
    allow3 = [0, 0]
    allow3[0] = 1 << 3
    pl0 = _cpp_g1(2, sampling_params={"do_sample": [False, False], "temperature": [1.0, 1.0], "top_k": [0, 0], "top_p": [1.0, 1.0], "prng_seed": [1, 2], "force_accept": [False, False]},
                  packed_allow_mask=torch.tensor([allow3], dtype=torch.int32), logits_row_indices=torch.tensor([1], dtype=torch.int32), vocab_size=64, has_allow_mask=True)
    pl1 = _cpp_g1(1, sampling_params={"do_sample": [False], "temperature": [1.0], "top_k": [0], "top_p": [1.0], "prng_seed": [3], "force_accept": [False]}, has_allow_mask=False, vocab_size=64)
    acks = _run(2, lambda r: W.submit_graph1_wire(px[r], pl0 if r == 0 else pl1))
    merged = worker.of("forward_submit")[0]
    assert len(worker.of("forward_submit")) == 1 and "g2_submit" not in [c[0] for c in worker.calls]
    assert merged["packed_allow_mask"] == [[8, 0]] and merged["logits_row_indices"] == [1] and merged["sampling_params"]["prng_seed"] == [1, 2, 3]
    res = _run(2, lambda r: W.fetch_normal_wire(px[r], acks[r]["rpc_handle"], timeout_ms=500))
    assert res[0]["accepted_tokens"].tolist() == [[7], [3]] and res[0]["accept_len"].tolist() == [1, 1]
    assert res[1]["accepted_tokens"].tolist() == [[7]] and res[1]["accept_len"].tolist() == [1]
    # do_sample + top_k=1 is deterministic too
    out = W.apply_host_sampling({"logits": torch.tensor([[0.0, 9.0, 1.0]])}, {"sampling_params": {"do_sample": [True], "temperature": [0.7], "top_k": [1], "top_p": [0.9], "prng_seed": [5]}})
    assert out["accepted_tokens"].tolist() == [[1]]
    untouched = W.apply_host_sampling({"sampled_tokens": torch.tensor([[4]]), "logits": torch.zeros(1, 3)}, {})
    assert "accepted_tokens" not in untouched


def test_wire_helpers_spec_round_g2_dp_and_capabilities_plain_model() -> None:
    srv, worker, cl = _server(2)
    px = [_rank_proxy(c) for c in cl]
    a = _run(2, lambda r: W.submit_graph1_wire(px[r], _cpp_g1(0, noop=True) if r == 1 else _cpp_g1(2, spec=True)))
    assert a[1]["dp_spec_round"] is True and "dp_spec_round" in a[0] and a[0]["dp_spec_round"] is False
    g2 = _run(2, lambda r: W.submit_graph2_wire(px[r], (
        {"step_id": 1, "rpc_handle": a[1]["rpc_handle"], "device_hidden_handle": a[1]["device_hidden_handle"] or -1, "is_noop": True, "request_slots": []} if r == 1 else
        {**_g2(0, {"handle": a[0]["rpc_handle"]}, 2), "device_hidden_handle": a[0]["device_hidden_handle"], "is_noop": False, "rpc_handle": a[0]["rpc_handle"]})))
    f = _run(2, lambda r: W.fetch_graph2_wire(px[r], g2[r]["rpc_handle"], timeout_ms=500))
    assert f[0]["accepted_tokens"].shape[0] == 2 and f[1]["accepted_tokens"].shape[0] == 0
    caps = W.tpu_worker_capabilities(px[0])
    assert caps["needs_dp_step_sync"] is True and caps["max_seqs_per_rank"] == MSPR and caps["future_map_capacity"] == MSPR and caps["supports_async_forward"] is True
    plain = W.tpu_worker_capabilities(SimpleNamespace(_local_dp_size=1))
    assert plain["needs_dp_step_sync"] is False and plain["max_seqs_per_rank"] == 0 and set(plain) >= {"supports_async_forward", "supports_2graph_spec", "sync_debug", "max_in_flight", "needs_dp_step_sync", "max_seqs_per_rank", "vocab_size"}


def test_proxy_rpc_client_dp_adapter_and_d1_bypass() -> None:
    cls = load_proxy_class()
    fake = SimpleNamespace(tag="direct")
    solo = object.__new__(cls)
    solo._native_pd_bridge, solo._client = None, fake
    assert solo._local_dp_size == 1 and solo._rpc_client() is fake  # D == 1: byte-identical direct WorkerClient path
    assert W.tpu_worker_capabilities(solo)["needs_dp_step_sync"] is False

    srv, worker, cl = _server(2)
    DPC.reset_dp_state()
    DPC._STATE.client = cl[1]
    try:
        dp = object.__new__(cls)
        dp._native_pd_bridge, dp._client, dp._local_dp_size, dp._local_dp_rank, dp._dp_max_seqs_per_rank = None, fake, 2, 1, MSPR
        ad = dp._rpc_client()
        assert type(ad) is DPC.DpProxyClient and dp._rpc_client() is ad and ad.coord is cl[1]
        assert dp.tpu_worker_capabilities()["needs_dp_step_sync"] is True
        assert dp.kv_free([1, 2]) == 2 and worker.of(P.METHOD_KV_FREE)[0]["blocks"] == [BPD + 1, BPD + 2]
        assert dp.release_request(7) is True and worker.of(P.METHOD_RELEASE_REQUEST) == [{"request_id": 7}]
        with pytest.raises(WorkerRequestError, match="not available"):
            ad.send_request(P.METHOD_FORWARD_SUBMIT, {})
    finally:
        DPC.reset_dp_state()


def test_slice_rows_handles_wire_tuples_tensors_and_lists_and_source_style() -> None:
    assert slice_rows(_wire([1, 2, 3, 4], 2), 1, 2)[2] == [1, 2] and _decode_i32(slice_rows(_wire([1, 2, 3, 4], 2), 1, 2)) == [3, 4]
    assert slice_rows(torch.arange(6).reshape(3, 2), 1, 3).shape == (2, 2) and slice_rows([1, 2, 3], 0, 2) == [1, 2]
    assert slice_rows(_wire([1, 2], 1), 5, 9)[2][0] == 0
    import ast, io, tokenize
    from pathlib import Path

    root = Path(DPC.__file__).parent
    banned = frozenset(("isinstance", "issubclass", "hasattr", "getattr", "setattr", "delattr", "vars", "callable", "eval", "exec", "_opt"))
    for name in ("dp_coordinator.py", "dp_coordinator_merge.py", "dp_proxy_client.py"):
        src = (root / name).read_text(encoding="utf-8")
        assert len(src.splitlines()) <= 900
        assert "os." + "environ" not in src and "os." + "getenv" not in src
        assert not [t for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type == tokenize.OP and t.string == ";"]
        for node in ast.walk(ast.parse(src)):
            if type(node) is ast.Call and type(node.func) is ast.Name:
                assert node.func.id not in banned, (name, node.func.id)
            elif type(node) is ast.Call and type(node.func) is ast.Attribute:
                assert node.func.attr not in banned, (name, node.func.attr)
            elif type(node) is ast.Import:
                assert not any(a.name.split(".")[0] in ("numpy", "jax", "jaxlib", "torchax", "libtpu") for a in node.names)
            elif type(node) is ast.ImportFrom and node.module:
                assert node.module.split(".")[0] not in ("numpy", "jax", "jaxlib", "torchax", "libtpu") and "rtp_llm.tpu.worker" not in node.module


def test_noop_rank_in_sync_epoch_gets_empty_handle_and_non_spec_sync_masks_are_applied_on_host() -> None:
    class SyncLogitsWorker(FakeWorker):
        def forward(self, wire: Dict[str, Any]) -> Dict[str, Any]:
            with self.lock:
                self.calls.append(("forward", wire))
                n = int(wire["num_seqs"])
                lg = torch.zeros(n, 64)
                lg[:, 7] = 5.0  # greedy device sampling would pick 7 everywhere
                return {"sampled_tokens": _wire([7] * n), "logits": (array("f", lg.reshape(-1).tolist()).tobytes(), "float32", [n, 64])}

    worker = SyncLogitsWorker()
    srv, _, cl = _server(2, worker)
    px = [_rank_proxy(c) for c in cl]

    def go(r: int) -> Dict[str, Any]:
        if r == 1:
            return W.submit_graph1_wire(px[1], _cpp_g1(0, noop=True))
        sync = _cpp_g1(2, step_kind="sync", needs_drain=True, is_spec=False, has_allow_mask=True, vocab_size=64,
                       packed_allow_mask=torch.tensor([[1 << 5, 0], [1 << 9, 0]], dtype=torch.int32), logits_row_indices=torch.tensor([0, 1], dtype=torch.int32))
        return W.run_sync_fallback_wire(px[0], sync)

    out = _run(2, go)
    assert out[0]["accepted_tokens"].tolist() == [[5], [9]] and out[0]["accept_len"].tolist() == [1, 1]  # mask beats device-greedy 7
    assert out[1]["rpc_handle"] >= 0 and out[1]["dp_all_idle"] is False
    noop_res = W.fetch_normal_wire(px[1], out[1]["rpc_handle"], timeout_ms=500)
    assert noop_res["ready"] is True and "accepted_tokens" not in noop_res and "sampled_tokens" not in noop_res
    # drain_first on the sync path is passed through without tensors (executor drains then re-calls with attempt+1)
    drained = _run(2, lambda r: W.run_sync_fallback_wire(px[0], _cpp_g1(1, step_kind="sync", needs_drain=True, is_spec=False)) if r == 0 else W.submit_graph1_wire(px[1], _cpp_g1(1, in_flight=1)))
    assert drained[0]["dp_drain_first"] is True and "accepted_tokens" not in drained[0] and drained[1]["dp_drain_first"] is True
