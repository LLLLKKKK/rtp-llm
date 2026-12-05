"""Reusable TPU xgrammar structured-output smoke harness (stdlib only)."""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import asdict, dataclass, field
import json, math, re, sys, time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error, urllib.request

Schema = Dict[str, Any]

SCHEMA_WEATHER: Schema = {
    "type": "object", "required": ["city", "temp_c", "condition"], "additionalProperties": False,
    "properties": {"city": {"type": "string"}, "temp_c": {"type": "integer"}, "condition": {"type": "string"}},
}
SCHEMA_TICKET: Schema = {
    "type": "object", "required": ["ticket_id", "priority", "tags"], "additionalProperties": False,
    "properties": {"ticket_id": {"type": "string"}, "priority": {"type": "integer", "enum": [1, 2, 3]},
                   "tags": {"type": "array", "items": {"type": "string"}}},
}
SCHEMA_EDGE_NESTED: Schema = {
    "type": "object", "required": ["mode", "enabled", "meta"], "additionalProperties": False,
    "properties": {
        "mode": {"type": "integer", "enum": [1, 2, 3]}, "enabled": {"type": "boolean"},
        "meta": {"type": "object", "required": ["tag", "retries"], "additionalProperties": False,
                 "properties": {"tag": {"type": "string"}, "retries": {"type": "integer"}}},
    },
}
_COMPILE_METRIC_RE = re.compile(r"^xla_compile_count(?:\{[^}]*\})?\s+([0-9]+(?:\.[0-9]+)?)\s*$", re.MULTILINE)
_TYPE_CHECKS: Dict[str, Callable[[Any], bool]] = {
    "object": lambda x: isinstance(x, dict),
    "array": lambda x: isinstance(x, list),
    "string": lambda x: isinstance(x, str),
    "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
    "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)),
    "boolean": lambda x: isinstance(x, bool),
    "null": lambda x: x is None,
}


@dataclass
class CaseResult:
    """Outcome of one smoke HTTP check or chat completion request."""
    name: str
    passed: bool
    latency_ms: float
    schema_name: Optional[str] = None
    errors: List[str] = field(default_factory=list)


@dataclass
class SmokeReport:
    """Structured aggregate report emitted by the TPU xgrammar smoke suite."""
    passed: bool
    cases: List[CaseResult]
    compile_delta: Optional[int]
    failures: List[str]
    baseline_compile_count: Optional[int] = None
    final_compile_count: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_json_schema_instance(obj: Any, schema: Schema, path: str = "$") -> List[str]:
    """Validate *obj* against a JSON Schema subset; return descriptive error messages."""
    if not isinstance(schema, dict):
        return [f"{path}: schema must be a dict, got {type(schema).__name__}"]
    errors: List[str] = []
    schema_type = schema.get("type")
    if schema_type is not None:
        allowed = [schema_type] if isinstance(schema_type, str) else list(schema_type)
        unknown = [t for t in allowed if t not in _TYPE_CHECKS]
        if unknown:
            return [f"{path}: unsupported schema type {unknown[0]!r}"]
        if not any(_TYPE_CHECKS[t](obj) for t in allowed):
            return [f"{path}: expected type {schema_type!r}, got {type(obj).__name__}"]
    if "enum" in schema:
        enum_vals = schema["enum"]
        # Guard against Python's bool-as-int equality (True == 1, False == 0).
        if not any(obj == v and (isinstance(obj, bool) is isinstance(v, bool)) for v in enum_vals):
            errors.append(f"{path}: value {obj!r} not in enum {enum_vals!r}")
    if isinstance(obj, dict):
        props = schema.get("properties") or {}
        for req in schema.get("required") or []:
            if req not in obj:
                errors.append(f"{path}: missing required field {req!r}")
        add_props = schema.get("additionalProperties", True)
        extra_keys = sorted(set(obj.keys()) - set(props.keys()))
        if add_props is False and extra_keys:
            errors.append(f"{path}: unexpected additionalProperties {extra_keys!r}")
        elif isinstance(add_props, dict):
            for key in extra_keys:
                errors.extend(validate_json_schema_instance(obj[key], add_props, f"{path}.{key}"))
        for key, sub_schema in props.items():
            if key in obj:
                errors.extend(validate_json_schema_instance(obj[key], sub_schema, f"{path}.{key}"))
    elif isinstance(obj, list) and isinstance(schema.get("items"), dict):
        for idx, item in enumerate(obj):
            errors.extend(validate_json_schema_instance(item, schema["items"], f"{path}[{idx}]"))
    return errors


def _normalize_base_url(base_url: str) -> str:
    root = base_url.strip().rstrip("/")
    return root[:-3].rstrip("/") if root.endswith("/v1") else root


_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_request(url: str, *, payload: Optional[Dict[str, Any]] = None, timeout_s: float = 10.0) -> Tuple[int, str]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json, text/plain"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method="GET" if body is None else "POST")
    # Bypass shell proxy vars (e.g. socks5h) unsupported by stdlib urllib for direct TPU/local endpoints.
    with _DIRECT_OPENER.open(req, timeout=timeout_s) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def _extract_compile_from_json(data: Any) -> Optional[int]:
    if isinstance(data, dict):
        val = data.get("xla_compile_count")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return int(val)
    children = data.values() if isinstance(data, dict) else (data if isinstance(data, list) else ())
    return next((v for v in (_extract_compile_from_json(x) for x in children) if v is not None), None)


def _fetch_compile_count(root_url: str, timeout_s: float) -> Optional[int]:
    for path in ("/metrics", "/tpu_stats"):
        try:
            status, text = _http_request(f"{root_url}{path}", timeout_s=timeout_s)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
            continue
        if not 200 <= status < 300:
            continue
        if text.lstrip().startswith(("{", "[")):
            try:
                found = _extract_compile_from_json(json.loads(text))
                if found is not None:
                    return found
            except json.JSONDecodeError:
                pass
        matches = _COMPILE_METRIC_RE.findall(text)
        if matches:
            return int(sum(float(m) for m in matches))
    return None


def build_chat_payload(
    model: str, prompt: str, *, schema_name: Optional[str] = None, schema: Optional[Schema] = None,
    temperature: float = 0.0, max_tokens: int = 256, extra_body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build an RTP-LLM OpenAI ``/v1/chat/completions`` JSON request payload."""
    payload: Dict[str, Any] = {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature, "max_tokens": max_tokens, "stream": False, "enable_thinking": False,
    }
    if schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema_name or "structured_output", "strict": True, "schema": schema},
        }
    if extra_body:
        payload.update(extra_body)
    return payload


def _run_chat_case(
    root_url: str, *, name: str, model: str, prompt: str, schema_name: Optional[str],
    schema: Optional[Schema], timeout_s: float, extra_body: Optional[Dict[str, Any]] = None,
) -> CaseResult:
    t0 = time.monotonic()
    payload = build_chat_payload(model, prompt, schema_name=schema_name, schema=schema, extra_body=extra_body)
    errs: List[str] = []
    try:
        status, raw = _http_request(f"{root_url}/v1/chat/completions", payload=payload, timeout_s=timeout_s)
        if not 200 <= status < 300:
            raise RuntimeError(f"HTTP {status}: {raw[:200]}")
        choices = json.loads(raw).get("choices") or []
        content = (choices[0].get("message") or {}).get("content") if isinstance(choices, list) and choices else None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("missing or empty choices[0].message.content")
        if schema is not None:
            errs = validate_json_schema_instance(json.loads(content), schema)
    except json.JSONDecodeError as exc:
        errs = [f"invalid JSON: {exc}"]
    except urllib.error.HTTPError as exc:
        errs = [f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:200]}"]
    except Exception as exc:  # noqa: BLE001
        errs = [str(exc)]
    return CaseResult(name, not errs, (time.monotonic() - t0) * 1000.0, schema_name, errs)


def run_xgrammar_smoke_suite(
    base_url: str, model: str = "default", *, timeout_s: float = 60.0,
    concurrent_requests: int = 8, verify_zero_recompile: bool = True, extra_body: Optional[Dict[str, Any]] = None,
) -> SmokeReport:
    """Execute sequential, concurrent mixed-schema, and edge TPU xgrammar smokes."""
    if concurrent_requests < 4:
        raise ValueError(f"concurrent_requests must be >= 4, got {concurrent_requests}")
    root, cases, t0 = _normalize_base_url(base_url), [], time.monotonic()
    try:
        status, body = _http_request(f"{root}/health", timeout_s=min(timeout_s, 10.0))
        if not 200 <= status < 300:
            raise RuntimeError(f"HTTP {status}: {body[:120]}")
        cases.append(CaseResult("health_check", True, (time.monotonic() - t0) * 1000.0))
    except Exception as exc:  # noqa: BLE001
        msg = f"health check failed: {exc}"
        cases.append(CaseResult("health_check", False, (time.monotonic() - t0) * 1000.0, errors=[msg]))
        return SmokeReport(False, cases, None, [f"health_check: {msg}"])

    baseline_compile = _fetch_compile_count(root, min(timeout_s, 10.0))
    kw: Dict[str, Any] = {"model": model, "timeout_s": timeout_s, "extra_body": extra_body}
    cases.append(_run_chat_case(root, name="seq_weather_schema", prompt="Return weather JSON for Hangzhou.",
                                schema_name="weather_report", schema=SCHEMA_WEATHER, **kw))
    wave_specs: List[Tuple[str, str, Optional[str], Optional[Schema]]] = [
        ("mixed_weather", "Weather report JSON for Beijing.", "weather_report", SCHEMA_WEATHER),
        ("mixed_ticket", "Create support ticket JSON.", "order_ticket", SCHEMA_TICKET),
        ("mixed_unconstrained", "Briefly explain what TPU stands for.", None, None),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(concurrent_requests)) as pool:
        futs = [
            pool.submit(_run_chat_case, root, name=f"{t}_{i}", prompt=p, schema_name=sn, schema=sc, **kw)
            for i in range(int(concurrent_requests)) for t, p, sn, sc in (wave_specs[i % len(wave_specs)],)
        ]
        cases.extend(fut.result() for fut in futs)
    cases.append(_run_chat_case(root, name="edge_nested_schema", prompt="Return edge nested config JSON.",
                                schema_name="edge_nested_config", schema=SCHEMA_EDGE_NESTED, **kw))
    final_compile = _fetch_compile_count(root, min(timeout_s, 10.0))
    compile_delta = None if baseline_compile is None or final_compile is None else final_compile - baseline_compile
    failures = [f"{c.name}: {err}" for c in cases if not c.passed for err in c.errors]
    if verify_zero_recompile and compile_delta is not None and compile_delta != 0:
        failures.append(f"compile_delta: expected 0, got {compile_delta} ({baseline_compile} -> {final_compile})")
    return SmokeReport(not failures, cases, compile_delta, failures, baseline_compile, final_compile)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint returning 0 on pass and 1 on any structured-output failure."""
    p = argparse.ArgumentParser(description="TPU xgrammar structured-output smoke")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="default")
    p.add_argument("--timeout-s", type=float, default=60.0)
    p.add_argument("--concurrent-requests", type=int, default=8)
    p.add_argument("--no-verify-zero-recompile", action="store_false", dest="verify_zero_recompile", default=True)
    args = p.parse_args(argv)
    report = run_xgrammar_smoke_suite(args.base_url, model=args.model, timeout_s=args.timeout_s,
                                      concurrent_requests=args.concurrent_requests, verify_zero_recompile=args.verify_zero_recompile)
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
