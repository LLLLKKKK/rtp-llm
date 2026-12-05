# -*- coding: utf-8 -*-
"""CPU unit tests for standalone L2 proxy_2graph_wire 7-hook helpers & TpuProxyModel delegation (zero NumPy/L3)."""
from __future__ import annotations

import ast
import io
from pathlib import Path
import struct
import tokenize
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest
import torch

from _ast_util import load_proxy_class
from rtp_llm.tpu import protocol as P
from rtp_llm.tpu.engine.proxy import proxy_2graph_wire as W


def _bf16_wire(t_f32: torch.Tensor) -> Tuple[bytes, str, List[int]]:
    c = t_f32.detach().cpu().to(torch.float32).contiguous()
    u16 = ((c.view(-1).view(torch.int32) >> 16) & 0xFFFF).to(torch.int16)
    raw = struct.pack(f"<{u16.numel()}h", *[int(x) for x in u16.tolist()])
    return (raw, "bfloat16", [int(d) for d in c.shape])


def _tensor_wire(t: torch.Tensor, dt_name: str) -> Tuple[bytes, str, List[int]]:
    c = t.detach().cpu().contiguous()
    if dt_name == "bool":
        raw = bytes(int(bool(x)) for x in c.reshape(-1).tolist())
    else:
        u8 = c.reshape(-1).view(torch.uint8)
        raw = bytes(int(x) for x in u8.tolist())
    return (raw, dt_name, [int(d) for d in c.shape])


class _FakeTwoGraphRpcClient:
    """Self-contained L2 fake RPC client implementing 2-Graph, normal async, sync fallback, and reset."""

    def __init__(self, *, split_logits_hdl: bool = True, wire_g2_outputs: bool = False, use_mixin_methods: bool = False) -> None:
        self.split_logits_hdl = split_logits_hdl
        self.wire_g2_outputs = wire_g2_outputs
        self.use_mixin_methods = use_mixin_methods
        self.calls: List[Tuple[str, Any]] = []
        self._g1_seq = 0
        self._normal_seq = 100
        self._g1_pending: Dict[int, Dict[str, Any]] = {}
        self._g2_pending: Dict[int, Dict[str, Any]] = {}
        self._normal_pending: Dict[int, Dict[str, Any]] = {}
        if use_mixin_methods:
            self.spec_accept_and_propose_submit = self._mixin_submit
            self.spec_accept_and_propose_fetch = self._mixin_fetch

    def _mixin_submit(self, inputs: Dict[str, Any], *, timeout: Optional[float] = None) -> Dict[str, Any]:
        del timeout
        return self.send_request(P.METHOD_SPEC_ACCEPT_AND_PROPOSE_SUBMIT, {"inputs": inputs})

    def _mixin_fetch(self, handle: int, *, block: bool = True, timeout_ms: int = 30000, timeout: Optional[float] = None) -> Dict[str, Any]:
        del timeout
        return self.send_request(P.METHOD_SPEC_ACCEPT_AND_PROPOSE_FETCH, {"handle": int(handle), "block": bool(block), "timeout_ms": int(timeout_ms)})

    def forward_submit(self, inputs: Dict[str, Any], client_window: int = 1) -> Dict[str, Any]:
        self.calls.append(("forward_submit", {"inputs": inputs, "client_window": client_window}))
        if "is_target_verify" in inputs and inputs["is_target_verify"]:
            self._g1_seq += 1
            hdl = self._g1_seq
            self._g1_pending[hdl] = dict(inputs)
            ack: Dict[str, Any] = {
                "handle": hdl, "in_flight": len(self._g1_pending), "queue_ahead": len(self._g1_pending) - 1,
                P.DEVICE_HIDDEN_HANDLE_KEY: hdl, "shape": [len(inputs["token_ids"]), 4], "dtype": "bfloat16",
            }
            if self.split_logits_hdl:
                ack[P.DEVICE_LOGITS_HANDLE_KEY] = hdl
            return ack
        self._normal_seq += 1
        self._normal_pending[self._normal_seq] = dict(inputs)
        b = len(inputs["seq_lens"]) if "seq_lens" in inputs else 1
        return {"handle": self._normal_seq, "in_flight": 1, "queue_ahead": 0, "shape": [b, 4], "dtype": "bfloat16"}

    def forward_fetch(self, handle: int, block: bool = True, timeout_ms: int = 30000) -> Dict[str, Any]:
        self.calls.append(("forward_fetch", {"handle": handle, "block": block, "timeout_ms": timeout_ms}))
        if int(handle) not in self._normal_pending:
            return {"ready": False, "handle": int(handle)}
        b = len(self._normal_pending.pop(int(handle))["seq_lens"])
        return {
            "ready": True, "handle": int(handle),
            "sampled_tokens": _tensor_wire(torch.arange(10, 10 + b, dtype=torch.int32).reshape(b, 1), "int32"),
            "logits": _bf16_wire(torch.full((b, 4), 1.5, dtype=torch.float32)),
            "hidden_states": _bf16_wire(torch.full((b, 4), -2.25, dtype=torch.float32)),
        }

    def send_request(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Any:
        del timeout
        p = dict(params or {})
        self.calls.append((method, p))
        if method == P.METHOD_SPEC_ACCEPT_AND_PROPOSE_SUBMIT:
            inp = p["inputs"]
            hdl = int(inp[P.SPEC2G_INPUT_HIDDEN_HANDLE])
            g1 = self._g1_pending.pop(hdl)
            b = len(g1["seq_lens"])
            k = int(inp[P.SPEC2G_INPUT_PROPOSE_STEPS])
            ps = int(g1["propose_step"])
            acc_tok = torch.arange(1, 1 + b * (ps + 1), dtype=torch.int32).reshape(b, ps + 1)
            acc_len = torch.full((b,), ps + 1, dtype=torch.int32)
            nxt = torch.arange(100, 100 + b * k, dtype=torch.int32).reshape(b, k)
            self._g2_pending[hdl] = {
                P.SPEC2G_OUTPUT_ACCEPTED_TOKENS: acc_tok, P.SPEC2G_OUTPUT_ACCEPT_LEN: acc_len,
                P.SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS: nxt,
            }
            return {"handle": hdl, "g2_handle": hdl, "in_flight": 1, "queue_ahead": 0}
        if method == P.METHOD_SPEC_ACCEPT_AND_PROPOSE_FETCH:
            hdl = int(p["handle"])
            if hdl not in self._g2_pending:
                return {"ready": False, "handle": hdl}
            res = self._g2_pending.pop(hdl)
            if self.wire_g2_outputs:
                acc = res[P.SPEC2G_OUTPUT_ACCEPTED_TOKENS]
                return {
                    "ready": True, "handle": hdl,
                    P.SPEC2G_OUTPUT_ACCEPTED_TOKENS: _tensor_wire(acc, "int32"),
                    P.SPEC2G_OUTPUT_ACCEPT_LEN: _tensor_wire(res[P.SPEC2G_OUTPUT_ACCEPT_LEN], "int32"),
                    P.SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS: _tensor_wire(res[P.SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS], "int32"),
                    P.SPEC2G_OUTPUT_ACCEPTED_LOGPROBS: _tensor_wire(torch.full(tuple(acc.shape), -0.5, dtype=torch.float32), "float32"),
                    "stream_errors": [None, {"code": 500, "message": "warn"}],
                }
            return {"ready": True, "handle": hdl, **res}
        raise AssertionError(f"unexpected method {method!r}")

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        self.calls.append(("forward", inputs))
        b = len(inputs["seq_lens"]) if "seq_lens" in inputs else 1
        return {
            "sampled_tokens": _tensor_wire(torch.arange(20, 20 + b, dtype=torch.int32).reshape(b, 1), "int32"),
            "logits": _bf16_wire(torch.full((b, 4), 0.5, dtype=torch.float32)),
            "hidden_states": _bf16_wire(torch.full((b, 4), 4.0, dtype=torch.float32)),
        }

    def forward_reset(self) -> Dict[str, Any]:
        self.calls.append(("forward_reset", None))
        dropped = sorted(set(self._g1_pending) | set(self._g2_pending) | set(self._normal_pending))
        self._g1_pending.clear()
        self._g2_pending.clear()
        self._normal_pending.clear()
        return {"dropped": dropped, "poisoned_before": False}


def _make_ns_proxy(client: Any, *, caps: Optional[Dict[str, Any]] = None, sync_debug: bool = False) -> Any:
    return SimpleNamespace(
        _rpc_client=lambda: client, _worker_caps=caps,
        _async_forward=SimpleNamespace(pipeline_depth=4, sync_debug=sync_debug, _enabled=True),
        config=SimpleNamespace(vocab_size=64), _parallel_cfg=SimpleNamespace(dp_size=2, max_seqs_per_rank=8),
        sync_debug=sync_debug, _dev_handles_by_rpc={1: 1}, _last_device_hidden_handle=1,
    )


def _make_real_proxy_stub(client: Any, *, caps: Optional[Dict[str, Any]] = None, sync_debug: bool = False) -> Any:
    proxy_cls = load_proxy_class()
    px = object.__new__(proxy_cls)
    px._native_pd_bridge = None
    px._client = client
    px._worker_caps = caps
    px._async_forward = SimpleNamespace(pipeline_depth=4, sync_debug=sync_debug, _enabled=True)
    px.config = SimpleNamespace(vocab_size=64)
    px._parallel_cfg = SimpleNamespace(dp_size=2, max_seqs_per_rank=8)
    px.sync_debug = sync_debug
    px._dev_handles_by_rpc = {1: 1}
    px._last_device_hidden_handle = 1
    return px


def test_tpu_worker_capabilities_11_keys_and_sync_debug_clamp() -> None:
    expected = {
        "supports_async_forward", "supports_2graph_spec", "supports_future_map_target_verify",
        "max_in_flight", "sync_debug", "future_map_capacity", "future_map_row_width",
        "vocab_size", "dp_size", "max_seqs_per_rank", "needs_dp_step_sync",
    }
    empty = W.tpu_worker_capabilities(SimpleNamespace())
    assert set(empty.keys()) == expected and empty["dp_size"] == 1 and empty["max_in_flight"] == 1 and empty["sync_debug"] is False
    caps_in = {"supports_2graph_spec": True, "supports_future_map_target_verify": True, "future_map_capacity": 16, "future_map_row_width": 4}
    for px in (_make_ns_proxy(None, caps=caps_in), _make_real_proxy_stub(None, caps=caps_in)):
        caps = W.tpu_worker_capabilities(px) if type(px) is SimpleNamespace else px.tpu_worker_capabilities()
        assert set(caps.keys()) == expected and caps["supports_async_forward"] is True and caps["supports_2graph_spec"] is True
        assert caps["max_in_flight"] == 4 and caps["vocab_size"] == 64 and caps["dp_size"] == 2 and caps["max_seqs_per_rank"] == 8
    dbg = _make_real_proxy_stub(None, caps={"max_in_flight": 4, "supports_async_forward": True}, sync_debug=True).tpu_worker_capabilities()
    assert dbg["sync_debug"] is True and dbg["max_in_flight"] == 1


@pytest.mark.parametrize("via_proxy,wire_g2", [(False, False), (False, True), (True, True)])
def test_2graph_submit_and_fetch_round_trip_with_dp_and_wire_decoding(via_proxy: bool, wire_g2: bool) -> None:
    client = _FakeTwoGraphRpcClient(split_logits_hdl=wire_g2, wire_g2_outputs=wire_g2, use_mixin_methods=via_proxy)
    proxy = _make_real_proxy_stub(client) if via_proxy else _make_ns_proxy(client)
    g1_payload = {
        "step_id": 7, "token_ids": torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32),
        "positions": torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32), "seq_lens": torch.tensor([8, 4], dtype=torch.int32),
        "q_lens": torch.tensor([3, 3], dtype=torch.int32), "cu_seqlens": torch.tensor([0, 3, 6], dtype=torch.int32),
        "block_tables": torch.tensor([[1, 2], [3, 4]], dtype=torch.int32), "total_tokens": 6, "num_seqs": 2,
        "propose_step": 2, "mode": "decode", "is_target_verify": True, "cache_device_hidden": True,
        "skip_wire_hidden": True, "compute_lm_head": True, "return_sampled_tokens": False,
        "request_slots": [0, 2], "dp_ranks": [0, 1], "dp_pack_order": [1, 0], "dp_size": 2, "client_window": 2,
    }
    g1_ack = proxy.submit_graph1_wire(g1_payload) if via_proxy else W.submit_graph1_wire(proxy, g1_payload)
    assert g1_ack == {"rpc_handle": 1, "device_hidden_handle": 1, "device_logits_handle": 1}
    sent_g1 = client.calls[-1][1]["inputs"]
    assert type(sent_g1["token_ids"]) is list and sent_g1["block_tables"] == [[1, 2], [3, 4]]
    assert sent_g1["dp_size"] == 2 and sent_g1["dp_ranks"] == [0, 1] and sent_g1["dp_pack_order"] == [1, 0] and sent_g1["propose_step"] == 2

    g2_payload = {
        "device_hidden_handle": 1, "device_logits_handle": 1, "draft_tokens": torch.tensor([[10, 11], [20, 21]], dtype=torch.int32),
        "has_allow_mask": True, "packed_allow_mask": torch.tensor([[-1, -1]], dtype=torch.int32), "logits_row_indices": torch.tensor([0], dtype=torch.int32),
        "spec_cap": torch.tensor([2, 2], dtype=torch.int32), "vocab_size": 64, "request_slots": [0, 2],
        "draft_block_tables": torch.tensor([[1], [3]], dtype=torch.int32), "draft_kv_lens": torch.tensor([8, 4], dtype=torch.int32),
        "propose_steps": 2, "dp_ranks": [0, 1], "dp_pack_order": [1, 0], "dp_size": 2,
        "sampling_params": {"do_sample": [False, False], "temperature": [1.0, 1.0], "top_k": [0, 0], "top_p": [1.0, 1.0], "prng_seed": [0, 4294967295], "force_accept": [False, False]},
    }
    g2_ack = proxy.submit_graph2_wire(g2_payload) if via_proxy else W.submit_graph2_wire(proxy, g2_payload)
    assert g2_ack == {"rpc_handle": 1}
    sent_g2 = client.calls[-1][1]["inputs"]
    assert sent_g2["dp_size"] == 2 and sent_g2["sampling_params"]["prng_seed"] == [0, 4294967295]

    res = proxy.fetch_graph2_wire(g2_ack["rpc_handle"], 5000) if via_proxy else W.fetch_graph2_wire(proxy, g2_ack["rpc_handle"], timeout_ms=5000)
    for key in (P.SPEC2G_OUTPUT_ACCEPTED_TOKENS, P.SPEC2G_OUTPUT_ACCEPT_LEN, P.SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS):
        assert torch.is_tensor(res[key]) and res[key].dtype == torch.int32 and res[key].is_contiguous() and res[key].device.type == "cpu"
    if wire_g2:
        assert res[P.SPEC2G_OUTPUT_ACCEPTED_LOGPROBS].dtype == torch.float32 and res["stream_errors"] == [None, {"code": 500, "message": "warn"}]


def test_normal_fetch_sync_fallback_reset_and_worker_client_mixin() -> None:
    client = _FakeTwoGraphRpcClient()
    for via_proxy in (False, True):
        proxy = _make_real_proxy_stub(client, sync_debug=False) if via_proxy else _make_ns_proxy(client, sync_debug=False)
        n_in = {
            "token_ids": torch.tensor([1, 2], dtype=torch.int32), "seq_lens": torch.tensor([4, 5], dtype=torch.int32),
            "q_lens": torch.tensor([1, 1], dtype=torch.int32), "cu_seqlens": torch.tensor([0, 1, 2], dtype=torch.int32),
            "block_tables": torch.tensor([[1], [2]], dtype=torch.int32), "mode": "decode", "is_target_verify": False,
        }
        n_ack = proxy.submit_graph1_wire(n_in) if via_proxy else W.submit_graph1_wire(proxy, n_in)
        n_res = proxy.fetch_normal_wire(n_ack["rpc_handle"], 2000) if via_proxy else W.fetch_normal_wire(proxy, n_ack["rpc_handle"], timeout_ms=2000)
        assert n_res["sampled_tokens"].tolist() == [[10], [11]] and n_res["logits"].dtype == torch.float32
        assert torch.allclose(n_res["logits"], torch.full((2, 4), 1.5)) and torch.allclose(n_res["hidden_states"], torch.full((2, 4), -2.25))

        fb_in = {
            "forward": {
                "token_ids": torch.tensor([3, 4], dtype=torch.int32), "seq_lens": torch.tensor([2, 3], dtype=torch.int32),
                "q_lens": torch.tensor([1, 1], dtype=torch.int32), "cu_seqlens": torch.tensor([0, 1, 2], dtype=torch.int32),
                "block_tables": torch.tensor([[0], [1]], dtype=torch.int32), "mode": "decode",
            },
            "dp_ranks": [0, 1], "dp_size": 2, "request_slots": [0, 1], "sync_fallback_reason": "test",
        }
        fb = proxy.run_sync_fallback_wire(fb_in) if via_proxy else W.run_sync_fallback_wire(proxy, fb_in)
        assert fb["accepted_tokens"].dtype == torch.int32 and fb["accept_len"].dtype == torch.int32 and fb["accept_len"].tolist() == [1, 1]
        assert torch.allclose(fb["host_logits"], torch.full((2, 4), 0.5)) and torch.allclose(fb["host_hidden_states"], torch.full((2, 4), 4.0))

        fb_flat = W.run_sync_fallback_wire(proxy, {
            "token_ids": torch.tensor([5], dtype=torch.int32), "seq_lens": torch.tensor([3], dtype=torch.int32),
            "q_lens": torch.tensor([1], dtype=torch.int32), "cu_seqlens": torch.tensor([0, 1], dtype=torch.int32),
            "block_tables": torch.tensor([[0]], dtype=torch.int32), "mode": "decode", "is_spec": False, "dp_size": 1,
        })
        assert fb_flat["accepted_tokens"].tolist() == [[20]]

        rst = proxy.reset_async_forward() if via_proxy else W.reset_async_forward(proxy)
        assert type(rst) is dict and "dropped" in rst and proxy._dev_handles_by_rpc == {} and proxy._last_device_hidden_handle is None

    # Wire edge cases: 0-element wire decode, uint32/uint64/bool, TimeoutError on ready=False, bad dtype/size.
    empty_t = W._decode_wire_value((b"", "int32", [0, 4]), torch.int32)
    assert empty_t.shape == (0, 4) and empty_t.dtype == torch.int32
    empty_bf = W._decode_wire_value((b"", "bfloat16", [0, 2]))
    assert empty_bf.shape == (0, 2) and empty_bf.dtype == torch.float32
    assert W._decode_wire_value(_tensor_wire(torch.tensor([True, False], dtype=torch.bool), "bool")).tolist() == [True, False]
    assert W._decode_wire_value(_tensor_wire(torch.tensor([4294967295], dtype=torch.uint32), "uint32")).tolist() == [4294967295]
    with pytest.raises(TimeoutError, match="ready=False"):
        W.fetch_graph2_wire(_make_ns_proxy(client), 999)
    with pytest.raises(ValueError, match="unsupported"):
        W._decode_wire_value((b"\x00", "complex99", [1]))
    with pytest.raises(ValueError, match="mismatch"):
        W._decode_wire_value((b"\x00\x00", "int32", [2]))

    # WorkerClient inherits TwoGraphWorkerClientMixin directly from L0 protocol.
    wc = P.WorkerClient("127.0.0.1", 1)
    sent: List[Tuple[str, Any, Optional[float]]] = []
    wc.send_request = lambda m, p=None, timeout=None: sent.append((m, p, timeout)) or {"handle": 3}  # type: ignore[assignment]
    assert wc.spec_accept_and_propose_submit({"k": 1}, timeout=9.0) == {"handle": 3}
    assert wc.spec_accept_and_propose_fetch(3, block=False, timeout_ms=250, timeout=5.0) == {"handle": 3}
    assert sent == [
        (P.METHOD_SPEC_ACCEPT_AND_PROPOSE_SUBMIT, {"inputs": {"k": 1}}, 9.0),
        (P.METHOD_SPEC_ACCEPT_AND_PROPOSE_FETCH, {"handle": 3, "block": False, "timeout_ms": 250}, 5.0),
    ]


def test_l2_ast_isolation_and_zero_numpy_worker_env() -> None:
    banned_pkgs = ("numpy", "jax", "jaxlib", "torchax", "libtpu", "tokamax", "tpu_inference", "rtp_llm.tpu.worker")
    banned_calls = frozenset(("isinstance", "issubclass", "hasattr", "getattr", "setattr", "delattr", "vars", "callable", "eval", "exec", "_opt"))
    env_a, env_b = "os." + "environ", "os." + "getenv"
    for p in (Path(W.__file__), Path(__file__)):
        src = p.read_text(encoding="utf-8")
        assert env_a not in src and env_b not in src
        assert not [tok for tok in tokenize.generate_tokens(io.StringIO(src).readline) if tok.type == tokenize.OP and tok.string == ";"]
        for node in ast.walk(ast.parse(src)):
            if type(node) is ast.Import:
                assert not any(a.name == pkg or a.name.startswith(pkg + ".") for a in node.names for pkg in banned_pkgs)
            elif type(node) is ast.ImportFrom and node.module:
                assert not any(node.module == pkg or node.module.startswith(pkg + ".") for pkg in banned_pkgs)
            elif type(node) is ast.Call and type(node.func) is ast.Name:
                assert node.func.id not in banned_calls
            elif type(node) is ast.Call and type(node.func) is ast.Attribute:
                assert node.func.attr not in banned_calls
