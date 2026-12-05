"""Unit tests for the TPU xgrammar structured-output smoke harness."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import http.server
import json
from pathlib import Path
import sys
import threading
from typing import Any, Dict, Iterator, List, Optional
import pytest

_SMOKE_DIR = str(Path(__file__).resolve().parent)
if _SMOKE_DIR not in sys.path:
    sys.path.insert(0, _SMOKE_DIR)

import tpu_xgrammar_smoke as smoke  # noqa: E402

_VALID_OUTPUTS: Dict[str, Any] = {
    "weather_report": {"city": "Hangzhou", "temp_c": 22, "condition": "sunny"},
    "order_ticket": {"ticket_id": "T-101", "priority": 2, "tags": ["tpu", "xgrammar"]},
    "edge_nested_config": {"mode": 2, "enabled": True, "meta": {"tag": "v1", "retries": 3}},
}


@dataclass
class _MockState:
    inject_mode: Optional[str] = None
    compile_count: int = 5
    compile_increment_on_schema: Optional[str] = None
    expose_metrics: bool = True
    seen_schemas: List[Optional[str]] = field(default_factory=list)
    seen_payloads: List[Dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


@contextmanager
def _mock_openai_server(state: _MockState) -> Iterator[str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover
            return

        def _send(self, code: int, body: str, ctype: str = "application/json") -> None:
            raw = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(200, "ok", "text/plain")
            elif self.path == "/metrics" and state.expose_metrics:
                with state.lock:
                    val = state.compile_count
                self._send(200, f"# TYPE xla_compile_count counter\nxla_compile_count {val}\n", "text/plain")
            else:
                self._send(404, '{"error": "not found"}')

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self._send(404, '{"error": "unknown route"}')
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            rf = req.get("response_format")
            schema_name = (rf.get("json_schema") or {}).get("name") if isinstance(rf, dict) else None
            with state.lock:
                state.seen_schemas.append(schema_name)
                state.seen_payloads.append(req)
                if state.compile_increment_on_schema is not None and state.compile_increment_on_schema == schema_name:
                    state.compile_count += 1
                mode = state.inject_mode
            if schema_name is None:
                content = "TPU stands for Tensor Processing Unit."
            elif mode == "malformed_json" and schema_name == "weather_report":
                content = '{"city": "Hangzhou", "temp_c": '
            elif mode == "wrong_enum" and schema_name == "edge_nested_config":
                content = json.dumps({"mode": 99, "enabled": True, "meta": {"tag": "v1", "retries": 1}})
            elif mode == "missing_required" and schema_name == "weather_report":
                content = json.dumps({"city": "Hangzhou", "temp_c": 22})
            else:
                content = json.dumps(_VALID_OUTPUTS[schema_name])
            resp = {"id": "chat-1", "object": "chat.completion", "model": req.get("model", ""),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]}
            self._send(200, json.dumps(resp))

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_schema_validator_unit_and_bool_int_quirk() -> None:
    assert smoke.validate_json_schema_instance({"a": 1, "b": "x"}, {
        "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
        "required": ["a", "b"], "additionalProperties": False,
    }) == []
    # Python bool is a subclass of int; validator MUST reject True/False for integer/number and enum=[1, 2].
    for bad in (True, False):
        assert any("expected type 'integer'" in e for e in smoke.validate_json_schema_instance(bad, {"type": "integer"}))
        assert any("expected type 'number'" in e for e in smoke.validate_json_schema_instance(bad, {"type": "number"}))
    assert any("not in enum" in e for e in smoke.validate_json_schema_instance(True, {"enum": [1, 2]}))
    assert any("missing required" in e for e in smoke.validate_json_schema_instance({}, {"type": "object", "required": ["x"]}))
    assert any("additionalProperties" in e for e in smoke.validate_json_schema_instance(
        {"a": 1, "extra": 2}, {"type": "object", "properties": {"a": {"type": "integer"}}, "additionalProperties": False}
    ))
    assert any("$[1]" in e for e in smoke.validate_json_schema_instance(["ok", 9], {"type": "array", "items": {"type": "string"}}))
    assert smoke.validate_json_schema_instance(None, {"type": "null"}) == []
    assert any("expected type 'boolean'" in e for e in smoke.validate_json_schema_instance(1, {"type": "boolean"}))


def test_smoke_suite_happy_path_mixed_concurrent_zero_delta() -> None:
    state = _MockState()
    with _mock_openai_server(state) as url:
        report = smoke.run_xgrammar_smoke_suite(url, model="glm-5.3", concurrent_requests=6)
    assert report.passed is True
    assert report.compile_delta == 0
    assert report.failures == []
    assert {"weather_report", "order_ticket", "edge_nested_config", None}.issubset(set(state.seen_schemas))
    structured = [p for p in state.seen_payloads if "response_format" in p]
    assert structured and all(p["response_format"]["type"] == "json_schema" and p["response_format"]["json_schema"]["strict"] is True for p in structured)


@pytest.mark.parametrize("inject_mode,expected_substr", [
    ("malformed_json", "invalid JSON"),
    ("wrong_enum", "not in enum"),
    ("missing_required", "missing required field 'condition'"),
])
def test_smoke_suite_injected_schema_failures(inject_mode: str, expected_substr: str) -> None:
    state = _MockState(inject_mode=inject_mode)
    with _mock_openai_server(state) as url:
        report = smoke.run_xgrammar_smoke_suite(url, concurrent_requests=4)
    assert report.passed is False
    assert any(expected_substr in msg for msg in report.failures), report.failures


def test_smoke_suite_compile_delta_and_optional_metrics_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    with _mock_openai_server(_MockState(compile_increment_on_schema="order_ticket")) as url:
        report = smoke.run_xgrammar_smoke_suite(url, concurrent_requests=4, verify_zero_recompile=True)
        assert report.passed is False
        assert report.compile_delta is not None and report.compile_delta > 0
        assert any("compile_delta" in f for f in report.failures)
        assert smoke.main(["--base-url", url, "--concurrent-requests", "4"]) == 1
        assert json.loads(capsys.readouterr().out)["passed"] is False

    with _mock_openai_server(_MockState(expose_metrics=False)) as url:
        assert smoke.main(["--base-url", url, "--concurrent-requests", "4"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["passed"] is True and out["compile_delta"] is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-p", "no:cacheprovider", *sys.argv[1:]]))
