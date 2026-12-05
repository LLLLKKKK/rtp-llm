# -*- coding: utf-8 -*-
"""Chrome-trace / Perfetto JSON op-category attribution helper (L3).

Reads Chrome Trace Event JSON (plain ``.json`` or ``.json.gz``), classifies device/host
events into kernel and collective categories, and computes per-category duration totals
and percentages for prefill/decode A/B trace attribution.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "TRACE_CATEGORIES",
    "attribute_events",
    "attribute_trace_file",
    "classify_event_name",
    "main",
]

TRACE_CATEGORIES: Tuple[str, ...] = (
    "ragged_all_to_all",
    "all_reduce",
    "all_gather",
    "reduce_scatter",
    "collective_permute",
    "all_to_all",
    "mla_sparse",
    "gmm",
    "qmm",
    "topk",
    "scatter",
    "sort",
    "other",
)

# Priority matters: more specific ops (e.g. ragged_all_to_all, gmm) precede broader matches (all_to_all, qmm).
_CATEGORY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("ragged_all_to_all", re.compile(r"ragged[-_.\s]?all[-_.\s]?to[-_.\s]?all", re.IGNORECASE)),
    ("all_reduce", re.compile(r"all[-_.\s]?reduce|(?:^|[^a-z0-9])psum(?:$|[^a-z0-9])", re.IGNORECASE)),
    ("all_gather", re.compile(r"all[-_.\s]?gather", re.IGNORECASE)),
    ("reduce_scatter", re.compile(r"reduce[-_.\s]?scatter|psum[-_.\s]?scatter", re.IGNORECASE)),
    ("collective_permute", re.compile(r"collective[-_.\s]?permute|(?:^|[^a-z0-9])ppermute(?:$|[^a-z0-9])", re.IGNORECASE)),
    ("all_to_all", re.compile(r"all[-_.\s]?to[-_.\s]?all", re.IGNORECASE)),
    ("topk", re.compile(r"top[-_.\s]?k|approx[-_.\s]?max[-_.\s]?k", re.IGNORECASE)),
    (
        "mla_sparse",
        re.compile(r"(?:^|[^a-z0-9])mla(?:$|[^a-z0-9])|sparse[-_.\s]?attn|streamindex|qsa[-_.\s]?paged|paged[-_.\s]?sparse", re.IGNORECASE),
    ),
    ("gmm", re.compile(r"(?:^|[^a-z0-9])gmm(?:$|[^a-z0-9])|grouped[-_.\s]?matmul|mxfp4[-_.\s]?moe|w4a8[-_.\s]?moe", re.IGNORECASE)),
    ("qmm", re.compile(r"(?:^|[^a-z0-9])qmm(?:$|[^a-z0-9])|quantized[-_.\s]?matmul|dot[-_.\s]?general|cublas|gemm", re.IGNORECASE)),
    ("scatter", re.compile(r"(?:^|[^a-z0-9])scatter(?:$|[^a-z0-9])|dynamic[-_.\s]?update[-_.\s]?slice", re.IGNORECASE)),
    ("sort", re.compile(r"(?:^|[^a-z0-9])(?:sort|argsort)(?:$|[^a-z0-9])", re.IGNORECASE)),
)


def classify_event_name(
    name: str,
    *,
    cat: str = "",
    args: Optional[Mapping[str, Any]] = None,
) -> str:
    """Classify a Chrome-trace event into a canonical op/collective category."""
    haystack_parts = [str(name or ""), str(cat or "")]
    if args is not None and type(args) is dict:
        for key in ("hlo_op", "op_name", "tf_op", "name", "long_name"):
            val = args.get(key)
            if val is not None:
                haystack_parts.append(str(val))
    text = " ".join(haystack_parts)
    for category, pattern in _CATEGORY_PATTERNS:
        if pattern.search(text):
            return category
    return "other"


def _extract_events(payload: Any) -> List[Mapping[str, Any]]:
    if type(payload) is list:
        return [ev for ev in payload if type(ev) is dict]
    if type(payload) is dict:
        events = payload.get("traceEvents")
        if type(events) is list:
            return [ev for ev in events if type(ev) is dict]
    raise ValueError("Chrome trace JSON must be a list of events or a dict containing 'traceEvents'")


def attribute_events(events: Sequence[Mapping[str, Any]], *, top_k: int = 20) -> Dict[str, Any]:
    """Aggregate duration totals and percentages across ``TRACE_CATEGORIES``."""
    counts: Dict[str, int] = {cat: 0 for cat in TRACE_CATEGORIES}
    dur_us: Dict[str, float] = {cat: 0.0 for cat in TRACE_CATEGORIES}
    op_totals: Dict[Tuple[str, str], List[Any]] = {}

    total_events = 0
    total_us = 0.0
    for ev in events:
        if type(ev) is not dict:
            continue
        raw_dur = ev.get("dur")
        if type(raw_dur) not in (int, float) or float(raw_dur) <= 0.0:
            continue
        dur = float(raw_dur)
        name = str(ev.get("name", ""))
        cat = str(ev.get("cat", ""))
        args = ev.get("args")
        bucket = classify_event_name(name, cat=cat, args=args if type(args) is dict else None)
        counts[bucket] += 1
        dur_us[bucket] += dur
        total_events += 1
        total_us += dur
        op_key = (name, bucket)
        if op_key not in op_totals:
            op_totals[op_key] = [0, 0.0]
        op_totals[op_key][0] += 1
        op_totals[op_key][1] += dur

    categories: Dict[str, Dict[str, Any]] = {}
    for cat in TRACE_CATEGORIES:
        us = dur_us[cat]
        categories[cat] = {
            "count": counts[cat],
            "dur_us": us,
            "dur_ms": us / 1000.0,
            "pct": (100.0 * us / total_us) if total_us > 0.0 else 0.0,
        }

    ranked_ops = sorted(op_totals.items(), key=lambda kv: kv[1][1], reverse=True)
    top_ops = [
        {
            "name": op_name,
            "category": bucket,
            "count": rec[0],
            "dur_ms": rec[1] / 1000.0,
            "pct": (100.0 * rec[1] / total_us) if total_us > 0.0 else 0.0,
        }
        for (op_name, bucket), rec in ranked_ops[: max(0, int(top_k))]
    ]
    return {
        "total_events": total_events,
        "total_dur_us": total_us,
        "total_dur_ms": total_us / 1000.0,
        "categories": categories,
        "top_ops": top_ops,
    }


def attribute_trace_file(path: str, *, top_k: int = 20) -> Dict[str, Any]:
    """Load ``path`` (``.json`` or ``.json.gz``) and return trace attribution summary."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    out = attribute_events(_extract_events(payload), top_k=top_k)
    out["trace_path"] = path
    return out


def format_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        f"Total events: {summary['total_events']}, Total dur: {summary['total_dur_ms']:.3f} ms",
        "| Category | Count | Dur (ms) | Share (%) |",
        "| --- | ---: | ---: | ---: |",
    ]
    cats = summary["categories"]
    for cat in sorted(cats, key=lambda c: cats[c]["dur_us"], reverse=True):
        entry = cats[cat]
        if entry["count"] == 0:
            continue
        lines.append(f"| {cat} | {entry['count']} | {entry['dur_ms']:.3f} | {entry['pct']:.2f}% |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Attribute Chrome trace JSON durations by op category.")
    ap.add_argument("--trace", required=True, help="path to Chrome trace .json or .json.gz")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--output-json", default=None)
    args = ap.parse_args(argv)
    summary = attribute_trace_file(args.trace, top_k=int(args.top_k))
    print(format_markdown(summary))
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, sort_keys=True)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
