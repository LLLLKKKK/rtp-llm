# -*- coding: utf-8 -*-
"""CPU unit tests for TwoGraphSpecCoordinator single-FIFO 2-Graph Spec Decode runtime."""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

import jax.numpy as jnp
import numpy as np
import pytest

from rtp_llm.tpu.worker.runtime.async_spec_pipeline import (
    ChainExecutionError,
    ChainPoisonedError,
    ChainStateError,
    DeviceFuture,
    DeviceSpecStateCache,
    FetchOrderError,
    FutureMapLayout,
    InFlightLimitError,
)
from rtp_llm.tpu.worker.runtime.spec_2graph import (
    TwoGraphSpecCoordinator,
    can_enable_2graph_spec,
    validate_2graph_spec_caps,
)
from rtp_llm.tpu.worker.runtime.spec_2graph_contracts import (
    Graph2Request,
    Graph2Result,
    MockTwoGraphModel,
    SPEC2G_INPUT_DRAFT_TOKENS,
    SPEC2G_INPUT_HIDDEN_HANDLE,
    SPEC2G_INPUT_LOGITS_HANDLE,
    SPEC2G_INPUT_LOGITS_ROW_INDICES,
    SPEC2G_INPUT_PACKED_ALLOW_MASK,
    SPEC2G_INPUT_PROPOSE_STEPS,
    SPEC2G_INPUT_REQUEST_SLOTS,
    SPEC2G_INPUT_SPEC_CAP,
    SPEC2G_OUTPUT_ACCEPTED_TOKENS,
    SPEC2G_OUTPUT_ACCEPT_LEN,
    SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS,
    bitmask_word_count,
)

_HIDDEN_WIRE_KEYS = ("hidden", "hidden_states", "logits", "aux_hidden_states")


def _g1_inputs(num_seqs: int = 2, propose_step: int = 2) -> Dict[str, Any]:
    return {
        "num_seqs": num_seqs, "propose_step": propose_step,
        "total_tokens": num_seqs * (propose_step + 1), "seq_lens": [4] * num_seqs,
        SPEC2G_INPUT_REQUEST_SLOTS: list(range(num_seqs)),
    }


def _g2_params(ack1: Dict[str, Any], draft_tokens: List[List[int]], **extra: Any) -> Dict[str, Any]:
    return {
        SPEC2G_INPUT_HIDDEN_HANDLE: ack1[SPEC2G_INPUT_HIDDEN_HANDLE],
        SPEC2G_INPUT_LOGITS_HANDLE: ack1[SPEC2G_INPUT_LOGITS_HANDLE],
        SPEC2G_INPUT_DRAFT_TOKENS: draft_tokens,
        SPEC2G_INPUT_REQUEST_SLOTS: list(range(len(draft_tokens))),
        SPEC2G_INPUT_PROPOSE_STEPS: 2,
        **extra,
    }


class _ControlledFuture(DeviceFuture):
    _future_kind = "test"

    def __init__(self, arr: Any) -> None:
        self._arr, self._ready = arr, threading.Event()

    def mark_ready(self) -> None:
        self._ready.set()

    def is_ready(self) -> bool:
        return self._ready.is_set()

    def block_until_ready(self) -> None:
        self._ready.wait(timeout=5.0)

    def device_get(self) -> Any:
        return self._arr


class _BitmaskMockModel(MockTwoGraphModel):
    """Extends MockTwoGraphModel to enforce PackedAllowMask bits on logits_dev."""

    def run_graph2_spec(
        self, req: Graph2Request, hidden_dev: Any, logits_dev: Any, aux_dev: Optional[Any] = None
    ) -> Graph2Result:
        if req.allow_mask is None:
            return super().run_graph2_spec(req, hidden_dev, logits_dev, aux_dev)
        masked = np.array(logits_dev, copy=True)
        packed = np.asarray(req.allow_mask.packed_allow_mask, dtype=np.int32)
        rows = np.asarray(req.allow_mask.logits_row_indices, dtype=np.int32)
        for r_idx, row_pos in enumerate(rows):
            for tok in range(req.allow_mask.vocab_size):
                if ((int(packed[r_idx, tok >> 5]) >> (tok & 31)) & 1) == 0:
                    masked[int(row_pos), tok] = -1e9
        return super().run_graph2_spec(req, hidden_dev, masked, aux_dev)


def test_strict_fifo_overlap_trace_zero_wire_hiddens_and_lazy_jax() -> None:
    model = MockTwoGraphModel(hidden_size=8, vocab_size=64, propose_step=2, propose_steps=2)
    coord = TwoGraphSpecCoordinator(model, max_in_flight=2)
    trace: List[str] = []

    a1 = coord.submit_graph1(_g1_inputs(num_seqs=2, propose_step=2))
    trace.append("G1(1)")
    assert a1["handle"] == 1 and a1["in_flight"] == 1 and a1["queue_ahead"] == 0
    assert a1["shape"] == [6, 8] and a1["dtype"] == "bfloat16" and len(coord.spec_cache) == 1

    g2_1 = coord.submit_graph2(_g2_params(a1, [[10, 11], [20, 21]]))
    trace.extend(["G2(1)", "FM(1)"])
    assert g2_1["handle"] == 1 and g2_1["future_map_updated"] is True and len(coord.spec_cache) == 0

    a2 = coord.submit_graph1(_g1_inputs(num_seqs=2, propose_step=2))
    trace.append("G1(2)")
    assert a2["handle"] == 2 and a2["in_flight"] == 2 and a2["queue_ahead"] == 1
    assert coord.stats()["max_observed_in_flight"] == 2

    f1 = coord.fetch_graph2(a1["handle"])
    trace.append("fetch(1)")
    assert f1["ready"] is True and f1["in_flight"] == 1 and f1["unconfirmed"] == 1
    assert f1[SPEC2G_OUTPUT_ACCEPT_LEN].dtype == np.int32 and f1[SPEC2G_OUTPUT_ACCEPT_LEN].tolist() == [3, 3]
    assert f1[SPEC2G_OUTPUT_ACCEPTED_TOKENS].tolist() == [[10, 11, 4], [20, 21, 4]]
    assert f1[SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS].tolist() == [[11, 12], [21, 22]]

    g2_2 = coord.submit_graph2(_g2_params(a2, [[30, 31], [40, 41]]))
    trace.extend(["G2(2)", "FM(2)"])
    assert g2_2["handle"] == 2 and g2_2["in_flight"] == 1 and len(coord.spec_cache) == 0

    f2 = coord.fetch_graph2(a2["handle"])
    trace.append("fetch(2)")
    assert trace == ["G1(1)", "G2(1)", "FM(1)", "G1(2)", "fetch(1)", "G2(2)", "FM(2)", "fetch(2)"]
    assert [ev[0] for ev in model.events] == ["g1", "g2", "future_map", "g1", "g2", "future_map"]
    assert f2["in_flight"] == 0 and f2["unconfirmed"] == 0
    assert f2[SPEC2G_OUTPUT_ACCEPTED_TOKENS].tolist() == [[30, 31, 7], [40, 41, 7]]
    assert model.future_map_state[0]["accepted_tokens"] == [30, 31, 7]
    for payload in (a1, g2_1, f1, a2, g2_2, f2):
        assert not any(k in payload for k in _HIDDEN_WIRE_KEYS)
    assert coord.stats()["hidden_d2h_count"] == 0

    # Lazy DeviceFuture + JAX array materialization path.
    fut_acc = _ControlledFuture(jnp.asarray([[5, 6, 7]], dtype=jnp.int32))
    jax_len, jax_next = jnp.asarray([2], dtype=jnp.int32), jnp.asarray([[8, 9]], dtype=jnp.int32)

    class _LazyJaxModel(MockTwoGraphModel):
        def run_graph2_spec(self, req: Graph2Request, hidden_dev: Any, logits_dev: Any, aux_dev: Optional[Any] = None) -> Graph2Result:
            del req, hidden_dev, logits_dev, aux_dev
            return Graph2Result(accepted_tokens=fut_acc, accept_len=jax_len, next_draft_tokens=jax_next)

    jc = TwoGraphSpecCoordinator(_LazyJaxModel(), max_in_flight=1)
    ja = jc.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    jc.submit_graph2(_g2_params(ja, [[5, 6]], update_future_map=False))
    assert jc.fetch_graph2(ja["handle"], block=False)["ready"] is False
    fut_acc.mark_ready()
    jf = jc.fetch_graph2(ja["handle"], block=False)
    assert jf["ready"] is True and type(jf[SPEC2G_OUTPUT_ACCEPTED_TOKENS]) is np.ndarray
    assert jf[SPEC2G_OUTPUT_ACCEPTED_TOKENS].dtype == np.int32 and jf[SPEC2G_OUTPUT_ACCEPTED_TOKENS].tolist() == [[5, 6, 7]]
    assert jf[SPEC2G_OUTPUT_ACCEPT_LEN].tolist() == [2] and jc.stats()["host_sync_count"] == 1


def test_fifo_fetch_order_backpressure_and_sync_debug_clamp() -> None:
    coord = TwoGraphSpecCoordinator(MockTwoGraphModel(), max_in_flight=2)
    a1 = coord.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    coord.submit_graph2(_g2_params(a1, [[1, 2]]))
    a2 = coord.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    coord.submit_graph2(_g2_params(a2, [[3, 4]]))

    with pytest.raises(InFlightLimitError):
        coord.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    with pytest.raises(FetchOrderError):
        coord.fetch_graph2(a2["handle"])
    assert coord.fetch_graph2(a1["handle"])["handle"] == a1["handle"]
    assert coord.fetch_graph2(a2["handle"])["handle"] == a2["handle"]

    dbg = TwoGraphSpecCoordinator(MockTwoGraphModel(), max_in_flight=4, sync_debug=True)
    assert dbg.sync_debug is True and dbg.max_in_flight == 4
    assert dbg.effective_max_in_flight == 1 and dbg.stats()["max_in_flight"] == 1
    d1 = dbg.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    with pytest.raises(InFlightLimitError):
        dbg.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    dbg.submit_graph2(_g2_params(d1, [[1, 2]]))
    assert dbg.fetch_graph2(d1["handle"])["ready"] is True


def test_xgrammar_packed_allow_mask_vs_none_fast_path() -> None:
    model = _BitmaskMockModel(hidden_size=8, vocab_size=64, propose_step=2, propose_steps=2)
    coord = TwoGraphSpecCoordinator(model, max_in_flight=2)

    a1 = coord.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    coord.submit_graph2(_g2_params(a1, [[10, 11]]))
    f1 = coord.fetch_graph2(a1["handle"])
    assert model.events[1] == ("g2", {"hidden_handle": 1, "logits_handle": 1, "has_allow_mask": False, "cap": [2]})
    assert f1[SPEC2G_OUTPUT_ACCEPT_LEN].tolist() == [3] and f1[SPEC2G_OUTPUT_ACCEPTED_TOKENS].tolist() == [[10, 11, 4]]

    packed = np.zeros((1, bitmask_word_count(64)), dtype=np.int32)
    packed[0, 11 >> 5] |= 1 << (11 & 31)
    a2 = coord.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    coord.submit_graph2(_g2_params(a2, [[10, 11]], **{
        SPEC2G_INPUT_PACKED_ALLOW_MASK: packed, SPEC2G_INPUT_LOGITS_ROW_INDICES: [0],
        SPEC2G_INPUT_SPEC_CAP: [0], "vocab_size": 64,
    }))
    f2 = coord.fetch_graph2(a2["handle"])
    assert model.events[4] == ("g2", {"hidden_handle": 2, "logits_handle": 2, "has_allow_mask": True, "cap": [0]})
    assert f2[SPEC2G_OUTPUT_ACCEPT_LEN].tolist() == [1] and f2[SPEC2G_OUTPUT_ACCEPTED_TOKENS][0, 0] == 11


def test_exception_and_eviction_poison_and_reset_recovery() -> None:
    fail_g2 = [True]
    model = MockTwoGraphModel(on_g2=lambda _req: (_ for _ in ()).throw(RuntimeError("xla_g2_fault")) if fail_g2[0] else None)
    coord = TwoGraphSpecCoordinator(model, max_in_flight=2, spec_cache=DeviceSpecStateCache(max_entries=4))

    a1 = coord.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    with pytest.raises(ChainExecutionError) as exc_info:
        coord.submit_graph2(_g2_params(a1, [[1, 2]]))
    assert type(exc_info.value.__cause__) is RuntimeError and coord.stats()["poisoned"] is True
    with pytest.raises(ChainPoisonedError):
        coord.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    with pytest.raises(ChainPoisonedError):
        coord.submit_graph2(_g2_params(a1, [[1, 2]]))

    rst = coord.reset()
    assert rst["dropped"] == [a1["handle"]] and rst["poisoned_before"] is True and rst["stats_before"]["poisoned"] is True
    assert ("reset", None) in model.events and len(coord.spec_cache) == 0 and coord.stats()["poisoned"] is False

    fail_g2[0] = False
    a2 = coord.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    assert coord.spec_cache.evict(a2[SPEC2G_INPUT_HIDDEN_HANDLE]) is True
    with pytest.raises(ChainStateError):
        coord.submit_graph2(_g2_params(a2, [[1, 2]]))
    with pytest.raises(ChainPoisonedError):
        coord.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    assert coord.reset()["dropped"] == [a2["handle"]]

    a3 = coord.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    bad_params = _g2_params(a3, [[1, 2]])
    bad_params[SPEC2G_INPUT_LOGITS_HANDLE] = 9999
    with pytest.raises(ChainStateError):
        coord.submit_graph2(bad_params)
    with pytest.raises(ChainPoisonedError):
        coord.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    assert coord.reset()["dropped"] == [a3["handle"]]

    a4 = coord.submit_graph1(_g1_inputs(num_seqs=1, propose_step=2))
    coord.submit_graph2(_g2_params(a4, [[3, 4]]))
    assert coord.fetch_graph2(a4["handle"])["ready"] is True


def test_future_map_layout_and_can_enable_2graph_spec() -> None:
    layout = FutureMapLayout(capacity=8, row_width=4)
    assert layout.map_size == 33 and layout.placeholder(0, 0) == -1 and layout.placeholder(1, 2) == -7
    assert FutureMapLayout.is_placeholder(-1) is True

    assert can_enable_2graph_spec(True, batch=8, propose_step=3, layout=layout) is True
    assert can_enable_2graph_spec(supports_future_map_target_verify=True, batch=4, propose_step=2, future_map_capacity=8, future_map_row_width=4) is True
    assert can_enable_2graph_spec(False, batch=4, propose_step=2, layout=layout) is False
    assert can_enable_2graph_spec(True, batch=9, propose_step=2, layout=layout) is False
    assert can_enable_2graph_spec(True, batch=4, propose_step=4, layout=layout) is False

    caps = {"supports_future_map_target_verify": True, "future_map_capacity": 4, "future_map_row_width": 3}
    assert validate_2graph_spec_caps(caps, batch=4, propose_step=2) == (True, "ok")
    ok_bad, reason_bad = validate_2graph_spec_caps(caps, batch=4, propose_step=3)
    assert ok_bad is False and "row_width" in reason_bad
