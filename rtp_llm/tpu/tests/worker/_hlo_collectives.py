# -*- coding: utf-8 -*-
"""HLO/StableHLO collective counter and byte estimator for XLA static audits (L3).

Parses compiled XLA HLO text (``jax.jit(...).lower(...).compile().as_text()``) or
lowered StableHLO text, ignoring metadata comments and async ``-done`` pairs so each
collective instruction is counted exactly once.
"""

from __future__ import annotations

import re
from typing import Dict, Tuple

__all__ = ["COLLECTIVE_KEYS", "count_collectives", "count_collectives_detailed"]

COLLECTIVE_KEYS: Tuple[str, ...] = (
    "all-gather",
    "reduce-scatter",
    "all-reduce",
    "collective-permute",
    "all-to-all",
)

_DTYPE_BYTES: Dict[str, int] = {
    "pred": 1,
    "i1": 1,
    "i8": 1,
    "u8": 1,
    "s8": 1,
    "si8": 1,
    "ui8": 1,
    "f8e4m3fn": 1,
    "f8e4m3fnuz": 1,
    "f8e4m3b11fnuz": 1,
    "f8e5m2": 1,
    "f8e5m2fnuz": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "bf16": 2,
    "f16": 2,
    "i16": 2,
    "u16": 2,
    "s16": 2,
    "si16": 2,
    "ui16": 2,
    "f32": 4,
    "i32": 4,
    "u32": 4,
    "s32": 4,
    "si32": 4,
    "ui32": 4,
    "f64": 8,
    "i64": 8,
    "u64": 8,
    "s64": 8,
    "si64": 8,
    "ui64": 8,
    "c64": 8,
    "c128": 16,
}

# Match HLO instructions like:
#   %all-gather.1 = f32[8,16]{1,0} all-gather(f32[1,16]{1,0} %arg), ...
#   %all-gather-start = (f32[1,16]{1,0}, f32[8,16]{1,0}) all-gather-start(...), ...
_HLO_INSTR_RE = re.compile(
    r"^\s*(?:ROOT\s+)?%[\w.\-]+\s*=\s*(?P<ty>.+?)\s+"
    r"(?P<op>all-gather|reduce-scatter|all-reduce|collective-permute|all-to-all|ragged-all-to-all)"
    r"(?:-(?P<phase>start|done))?\s*\("
)

# Match StableHLO lowered ops like:
#   %0 = "stablehlo.all_gather"(%arg0) ... : (tensor<1x16xf32>) -> tensor<8x16xf32>
_STABLEHLO_INSTR_RE = re.compile(
    r'^\s*(?:ROOT\s+)?%[\w.\-]+\s*=\s*"?stablehlo\.'
    r"(?P<op>all_gather|reduce_scatter|all_reduce|collective_permute|all_to_all)"
    r'(?:_start)?"?\s*\(.*?\).*?->\s*(?P<ret>[^\s]+(?:\([^\)]*\))?)'
)

_HLO_ARRAY_RE = re.compile(r"\b([a-z][a-z0-9_]*)\[([0-9,\s]*)\]")
_STABLEHLO_TENSOR_RE = re.compile(r"tensor<([^>]+)>")

_STABLEHLO_TO_CANON = {
    "all_gather": "all-gather",
    "reduce_scatter": "reduce-scatter",
    "all_reduce": "all-reduce",
    "collective_permute": "collective-permute",
    "all_to_all": "all-to-all",
}


def _strip_metadata(line: str) -> str:
    idx = line.find(", metadata=")
    if idx >= 0:
        return line[:idx]
    return line


def _hlo_array_bytes(dtype: str, dims_str: str) -> int:
    bpe = _DTYPE_BYTES.get(dtype.lower(), 4)
    elems = 1
    for part in dims_str.split(","):
        tok = part.strip()
        if not tok:
            continue
        elems *= int(tok)
    return elems * bpe


def _parse_hlo_type_bytes(type_expr: str, raw_op: str, phase: str) -> int:
    arrays = _HLO_ARRAY_RE.findall(type_expr)
    if not arrays:
        return 0
    sizes = [_hlo_array_bytes(dt, dims) for dt, dims in arrays]
    # Async *-start tuples are (operand, result, ...); result sits at index 1.
    if phase == "start" and len(sizes) >= 2:
        if raw_op in ("all-to-all", "ragged-all-to-all"):
            return sum(sizes)
        return sizes[1]
    if type_expr.strip().startswith("("):
        return sum(sizes)
    return sizes[0]


def _parse_stablehlo_bytes(ret_expr: str) -> int:
    total = 0
    for spec in _STABLEHLO_TENSOR_RE.findall(ret_expr):
        parts = [p.strip() for p in spec.split("x") if p.strip()]
        if not parts:
            continue
        dtype = parts[-1]
        bpe = _DTYPE_BYTES.get(dtype.lower(), 4)
        elems = 1
        dynamic = False
        for dim in parts[:-1]:
            if dim == "?":
                dynamic = True
                break
            elems *= int(dim)
        if not dynamic:
            total += elems * bpe
    return total


def count_collectives_detailed(compiled_hlo_text: str) -> Dict[str, Tuple[int, int]]:
    """Count all collective ops keeping ``ragged-all-to-all`` separate from ``all-to-all``."""
    counts: Dict[str, int] = {k: 0 for k in COLLECTIVE_KEYS}
    byte_totals: Dict[str, int] = {k: 0 for k in COLLECTIVE_KEYS}
    counts["ragged-all-to-all"] = 0
    byte_totals["ragged-all-to-all"] = 0

    for raw_line in compiled_hlo_text.splitlines():
        line = _strip_metadata(raw_line)
        m = _HLO_INSTR_RE.match(line)
        if m is not None:
            phase = m.group("phase") or ""
            if phase == "done":
                continue
            raw_op = m.group("op")
            nbytes = _parse_hlo_type_bytes(m.group("ty"), raw_op, phase)
            counts[raw_op] += 1
            byte_totals[raw_op] += nbytes
            continue
        ms = _STABLEHLO_INSTR_RE.match(line)
        if ms is not None:
            canon = _STABLEHLO_TO_CANON[ms.group("op")]
            nbytes = _parse_stablehlo_bytes(ms.group("ret"))
            counts[canon] += 1
            byte_totals[canon] += nbytes

    return {k: (counts[k], byte_totals[k]) for k in counts}


def count_collectives(compiled_hlo_text: str) -> Dict[str, Tuple[int, int]]:
    """Return ``{op: (count, total_bytes)}`` over the 5 canonical HLO collective ops.

    ``ragged-all-to-all`` instructions are folded into ``"all-to-all"``.
    """
    detailed = count_collectives_detailed(compiled_hlo_text)
    out = {k: detailed[k] for k in COLLECTIVE_KEYS}
    rag_n, rag_b = detailed["ragged-all-to-all"]
    if rag_n > 0 or rag_b > 0:
        a2a_n, a2a_b = out["all-to-all"]
        out["all-to-all"] = (a2a_n + rag_n, a2a_b + rag_b)
    return out
