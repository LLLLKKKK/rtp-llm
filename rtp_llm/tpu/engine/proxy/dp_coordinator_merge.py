# -*- coding: utf-8 -*-
"""Pure (stdlib-only) merge / slice / id-translation helpers of the DP host coordinator.

Every function here is deterministic and side-effect free: the coordinator server owns locking,
barriers and worker calls, this module owns the *data* contract (CUDA-style DP processes -> one
unified host-worker step):

* Global KV block id  = ``rank * blocks_per_dp + local_block_id`` (every non-negative id; negatives stay).
* Global request slot = ``rank * max_seqs_per_rank + local_slot``.
* Merged row order    = rank 0 rows, rank 1 rows, ... (``dp_ranks`` stamped per row, ``dp_pack_order``
  is therefore the identity permutation).
"""
from __future__ import annotations

from array import array
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ... import protocol as P

__all__ = [
    "DpMergeError",
    "RankRows",
    "merge_graph1",
    "merge_spec_fields",
    "slice_result",
    "slice_rows",
    "translate_kv_params",
]

_BLOCK_TABLES, _SLOTS, _RANKS, _ORDER, _DPSZ = (
    P.INPUT_BLOCK_TABLES, P.SPEC2G_INPUT_REQUEST_SLOTS, P.SPEC2G_INPUT_DP_RANKS,
    P.SPEC2G_INPUT_DP_PACK_ORDER, P.SPEC2G_INPUT_DP_SIZE,
)
# Scalar merge policies for Graph-1 wire flags (ranks of one group already agree on the phase).
_G1_ANY = (
    P.INPUT_CACHE_DEVICE_HIDDEN, P.INPUT_COMPUTE_LM_HEAD, P.INPUT_RETURN_SAMPLED_TOKENS,
    P.INPUT_CAPTURE_AUX_HIDDEN, P.INPUT_NEED_ALL_LOGITS,
)
_G1_ALL = (P.INPUT_SKIP_WIRE_HIDDEN, P.INPUT_LAST_TOKEN_ONLY, "is_last_step")
_G1_EQUAL = (P.INPUT_IS_TARGET_VERIFY, "propose_step")
# Per-row result tensors (leading dim == sequence rows) and "auto" tensors (rows or tokens).
_ROW_KEYS = (
    P.SPEC2G_OUTPUT_ACCEPTED_TOKENS, P.SPEC2G_OUTPUT_ACCEPT_LEN, P.SPEC2G_OUTPUT_NEXT_DRAFT_TOKENS,
    P.SPEC2G_OUTPUT_ACCEPTED_LOGPROBS, P.OUTPUT_SAMPLED_TOKENS, P.OUTPUT_SAMPLED_PROBS, "stream_errors",
)
_AUTO_KEYS = (P.OUTPUT_LOGITS, "host_logits", "hidden_states", "host_hidden_states")


class DpMergeError(ValueError):
    """Per-rank payloads cannot be merged into one host step (fatal for the epoch)."""


@dataclass(frozen=True)
class RankRows:
    """Row / token range one rank owns inside a merged (group-local) batch."""

    seq_start: int
    seq_end: int
    tok_start: int = 0
    tok_end: int = 0


def _ints(val: Any) -> List[int]:
    return [int(x) for x in val]


def _offset_ids(ids: Sequence[Any], off: int) -> List[int]:
    return [int(b) + off if int(b) >= 0 else int(b) for b in ids]


def _offset_table(rows: Sequence[Sequence[Any]], off: int, width: int) -> List[List[int]]:
    out: List[List[int]] = []
    for row in rows:
        r = _offset_ids(row, off)
        out.append(r + [off] * (width - len(r)))
    return out


def _table_width(tables: Sequence[Sequence[Sequence[Any]]]) -> int:
    return max((len(r) for t in tables for r in t), default=0)


def _need(w: Mapping[str, Any], key: str, rank: int) -> Any:
    if key not in w or w[key] is None:
        raise DpMergeError(f"rank {rank} payload is missing {key!r}")
    return w[key]


def _same(vals: List[Any], key: str) -> Any:
    if any(v != vals[0] for v in vals):
        raise DpMergeError(f"DP ranks disagree on {key!r}: {vals!r} (phases must be merged per group)")
    return vals[0]


def _slots(w: Mapping[str, Any], n: int, rank: int, mspr: int) -> Optional[List[int]]:
    if _SLOTS not in w or w[_SLOTS] is None:
        return None
    slots = _ints(w[_SLOTS])
    if len(slots) != n:
        raise DpMergeError(f"rank {rank} request_slots has {len(slots)} entries for {n} rows")
    if mspr > 0 and any(s >= mspr for s in slots):
        raise DpMergeError(f"rank {rank} request slot {max(slots)} >= max_seqs_per_rank {mspr}")
    return [s + rank * mspr if s >= 0 else s for s in slots]


def merge_graph1(
    parts: Sequence[Tuple[int, Mapping[str, Any]]], *, dp_size: int, blocks_per_dp: int, max_seqs_per_rank: int,
) -> Tuple[Dict[str, Any], Dict[int, RankRows]]:
    """Merge real (non-noop) Graph-1 wires of one phase group into ONE host wire + per-rank row ranges."""
    if not parts:
        raise DpMergeError("merge_graph1 requires at least one participant")
    parts = sorted(parts, key=lambda it: it[0])
    wire: Dict[str, Any] = {}
    rows: Dict[int, RankRows] = {}
    tok_ids, poss, seq_lens, q_lens, tables, slots, ranks = [], [], [], [], [], [], []
    seq_cur = tok_cur = 0
    slot_none = 0
    for rank, w in parts:
        sl, ql = _ints(_need(w, P.INPUT_SEQ_LENS, rank)), _ints(_need(w, P.INPUT_Q_LENS, rank))
        n = len(sl)
        if len(ql) != n:
            raise DpMergeError(f"rank {rank} seq_lens/q_lens length mismatch: {n} vs {len(ql)}")
        tk = _ints(_need(w, P.INPUT_TOKEN_IDS, rank))
        if len(tk) != sum(ql):
            raise DpMergeError(f"rank {rank} token_ids has {len(tk)} tokens for q_lens sum {sum(ql)}")
        ps = _ints(w[P.INPUT_POSITIONS]) if (P.INPUT_POSITIONS in w and w[P.INPUT_POSITIONS] is not None) else []
        bt = [list(r) for r in _need(w, _BLOCK_TABLES, rank)]
        if len(bt) != n:
            raise DpMergeError(f"rank {rank} block_tables has {len(bt)} rows for {n} sequences")
        rs = _slots(w, n, rank, max_seqs_per_rank)
        slot_none += rs is None
        tok_ids += tk
        poss += ps
        seq_lens += sl
        q_lens += ql
        tables.append((rank, bt))
        slots += rs if rs is not None else []
        ranks += [rank] * n
        rows[rank] = RankRows(seq_cur, seq_cur + n, tok_cur, tok_cur + len(tk))
        seq_cur, tok_cur = seq_cur + n, tok_cur + len(tk)
    if slot_none not in (0, len(parts)):
        raise DpMergeError("request_slots must be provided by all ranks or none")
    width = _table_width([t for _, t in tables])
    merged_bt: List[List[int]] = []
    for rank, bt in tables:
        merged_bt += _offset_table(bt, rank * blocks_per_dp, width)
    cu = [0]
    for q in q_lens:
        cu.append(cu[-1] + q)
    wire.update({
        P.INPUT_TOKEN_IDS: tok_ids, P.INPUT_SEQ_LENS: seq_lens, P.INPUT_Q_LENS: q_lens, P.INPUT_CU_SEQLENS: cu,
        _BLOCK_TABLES: merged_bt, "total_tokens": tok_cur, "num_seqs": seq_cur,
        _RANKS: ranks, _ORDER: list(range(seq_cur)), _DPSZ: int(dp_size),
    })
    if poss:
        if len(poss) != tok_cur:
            raise DpMergeError("positions must be provided by all ranks or none")
        wire[P.INPUT_POSITIONS] = poss
    if slot_none == 0:
        wire[_SLOTS] = slots
    ws = [w for _, w in parts]
    wire["step_id"] = int(ws[0]["step_id"]) if ("step_id" in ws[0] and ws[0]["step_id"] is not None) else 0
    cws = [int(w[P.INPUT_CLIENT_WINDOW]) for w in ws if P.INPUT_CLIENT_WINDOW in w]
    wire[P.INPUT_CLIENT_WINDOW] = max(1, min(cws)) if cws else 1
    for key in _G1_EQUAL:
        if all(key in w for w in ws):
            wire[key] = _same([w[key] for w in ws], key)
    for key in _G1_ANY:
        if any(key in w for w in ws):
            wire[key] = any(bool(w[key]) for w in ws if key in w)
    for key in _G1_ALL:
        if all(key in w for w in ws):
            wire[key] = all(bool(w[key]) for w in ws)
    modes = [str(w[P.INPUT_MODE]) for w in ws if (P.INPUT_MODE in w and w[P.INPUT_MODE] is not None)]
    if modes:
        wire[P.INPUT_MODE] = modes[0] if all(m == modes[0] for m in modes) else P.MODE_MIXED
    spec_fields, _ = merge_spec_fields(list(parts), rows, blocks_per_dp=blocks_per_dp, max_seqs_per_rank=max_seqs_per_rank, dp_size=dp_size, stamp_dp=False)
    wire.update(spec_fields)
    return wire, rows


def _cat(ws: Sequence[Tuple[int, Mapping[str, Any]]], key: str) -> Optional[List[Any]]:
    have = [(r, w) for r, w in ws if (key in w and w[key] is not None)]
    if not have:
        return None
    if len(have) != len(ws):
        raise DpMergeError(f"{key!r} must be provided by all participating ranks or none")
    out: List[Any] = []
    for _, w in have:
        out += [list(x) if type(x) in (list, tuple) else x for x in w[key]]
    return out


def merge_spec_fields(
    ws: Sequence[Tuple[int, Mapping[str, Any]]], g1_rows: Mapping[int, RankRows], *, blocks_per_dp: int,
    max_seqs_per_rank: int, dp_size: int = 1, stamp_dp: bool = True,
) -> Tuple[Dict[str, Any], Dict[int, Tuple[int, int]]]:
    """Merge the optional sampling / spec / xgrammar fields shared by Graph 1, Graph 2 and sync fallback.

    Returns ``(fields, rows)`` where ``rows[rank] = (start, end)`` is each rank's range in the merged
    per-row arrays. ``logits_row_indices`` are shifted by the rank's row start inside the Graph-1 group
    batch (``g1_rows``); mask rows are concatenated in rank order.
    """
    ws = sorted(ws, key=lambda it: it[0])
    out: Dict[str, Any] = {}
    rows: Dict[int, Tuple[int, int]] = {}
    cur = 0
    for rank, w in ws:
        n = 0
        for key in (P.SPEC2G_INPUT_DRAFT_TOKENS, P.SPEC2G_INPUT_SPEC_CAP, P.SPEC2G_INPUT_DRAFT_KV_LENS, _SLOTS):
            if key in w and w[key] is not None:
                n = len(w[key])
                break
        rows[rank] = (cur, cur + n)
        cur += n
    for key in (P.SPEC2G_INPUT_DRAFT_TOKENS, P.SPEC2G_INPUT_SPEC_CAP, P.SPEC2G_INPUT_DRAFT_KV_LENS):
        if (v := _cat(ws, key)) is not None:
            out[key] = v
    if (v := _cat(ws, P.SPEC2G_INPUT_DRAFT_BLOCK_TABLES)) is not None:
        out[P.SPEC2G_INPUT_DRAFT_BLOCK_TABLES] = _merge_draft_tables(ws, rows, blocks_per_dp)
    sp = [(r, w[P.SPEC2G_INPUT_SAMPLING_PARAMS]) for r, w in ws if (P.SPEC2G_INPUT_SAMPLING_PARAMS in w and w[P.SPEC2G_INPUT_SAMPLING_PARAMS] is not None)]
    if sp:
        if len(sp) != len(ws):
            raise DpMergeError("sampling_params must be provided by all participating ranks or none")
        keys = [k for k in sp[0][1] if all(k in s for _, s in sp)]
        out[P.SPEC2G_INPUT_SAMPLING_PARAMS] = {k: [x for _, s in sp for x in s[k]] for k in keys}
    mask_parts = [(r, w) for r, w in ws if (P.SPEC2G_INPUT_PACKED_ALLOW_MASK in w and w[P.SPEC2G_INPUT_PACKED_ALLOW_MASK] is not None)]
    if mask_parts:
        masks: List[Any] = []
        idx: List[int] = []
        for rank, w in mask_parts:
            base = g1_rows[rank].seq_start if rank in g1_rows else 0
            m = [list(x) for x in w[P.SPEC2G_INPUT_PACKED_ALLOW_MASK]]
            ri = _ints(w[P.SPEC2G_INPUT_LOGITS_ROW_INDICES]) if (P.SPEC2G_INPUT_LOGITS_ROW_INDICES in w and w[P.SPEC2G_INPUT_LOGITS_ROW_INDICES] is not None) else list(range(len(m)))
            if len(ri) != len(m):
                raise DpMergeError(f"rank {rank} logits_row_indices/packed_allow_mask length mismatch: {len(ri)} vs {len(m)}")
            masks += m
            idx += [i + base for i in ri]
        out[P.SPEC2G_INPUT_PACKED_ALLOW_MASK], out[P.SPEC2G_INPUT_LOGITS_ROW_INDICES] = masks, idx
    if any(("has_allow_mask" in w) for _, w in ws):
        out["has_allow_mask"] = bool(mask_parts) and any(bool(w["has_allow_mask"]) for _, w in ws if "has_allow_mask" in w)
    for key in (P.SPEC2G_INPUT_PROPOSE_STEPS, "vocab_size"):
        vals = [int(w[key]) for _, w in ws if (key in w and w[key] is not None)]
        if vals:
            out[key] = _same(vals, key)
    if any("update_future_map" in w for _, w in ws):
        out["update_future_map"] = any(bool(w["update_future_map"]) for _, w in ws if "update_future_map" in w)
    if stamp_dp:
        slots = _cat_slots(ws, max_seqs_per_rank)
        if slots is not None:
            out[_SLOTS] = slots
        out[_RANKS] = [r for r, (s, e) in sorted(rows.items()) for _ in range(e - s)]
        out[_ORDER] = list(range(cur))
        out[_DPSZ] = int(dp_size)
    return out, rows


def _merge_draft_tables(ws: Sequence[Tuple[int, Mapping[str, Any]]], rows: Mapping[int, Tuple[int, int]], bpd: int) -> List[List[int]]:
    tabs = [(r, [list(x) for x in w[P.SPEC2G_INPUT_DRAFT_BLOCK_TABLES]]) for r, w in ws]
    width = _table_width([t for _, t in tabs])
    out: List[List[int]] = []
    for rank, t in tabs:
        out += _offset_table(t, rank * bpd, width)
    return out


def _cat_slots(ws: Sequence[Tuple[int, Mapping[str, Any]]], mspr: int) -> Optional[List[int]]:
    have = [(r, w) for r, w in ws if (_SLOTS in w and w[_SLOTS] is not None)]
    if not have:
        return None
    if len(have) != len(ws):
        raise DpMergeError("request_slots must be provided by all participating ranks or none")
    out: List[int] = []
    for rank, w in have:
        slots = _ints(w[_SLOTS])
        if mspr > 0 and any(s >= mspr for s in slots):
            raise DpMergeError(f"rank {rank} request slot {max(slots)} >= max_seqs_per_rank {mspr}")
        out += [s + rank * mspr if s >= 0 else s for s in slots]
    return out


def _is_wire_tensor(val: Any) -> bool:
    return (
        type(val) in (tuple, list) and len(val) == 3 and type(val[0]) in (bytes, bytearray, memoryview)
        and type(val[1]) is str and type(val[2]) in (list, tuple)
    )


def _lead(val: Any) -> Optional[int]:
    if _is_wire_tensor(val):
        return int(val[2][0]) if len(val[2]) else 0
    if "shape" in dir(val) and "__getitem__" in dir(val):
        return int(val.shape[0]) if len(val.shape) else None
    if type(val) in (list, tuple):
        return len(val)
    return None


def slice_rows(val: Any, start: int, end: int) -> Any:
    """Slice the leading dimension of a wire tensor tuple / tensor-like / list to ``[start, end)``."""
    if _is_wire_tensor(val):
        raw, dt, shape = val
        shp = [int(d) for d in shape]
        n = shp[0] if shp else 0
        s, e = max(0, min(start, n)), max(0, min(end, n))
        inner = 1
        for d in shp[1:]:
            inner *= d
        rb = P.DTYPE_ITEMSIZE[dt] * inner
        return (bytes(raw[s * rb:e * rb]), dt, [max(0, e - s)] + shp[1:])
    if "shape" in dir(val) and "__getitem__" in dir(val):
        return val[start:end]
    if type(val) in (list, tuple):
        return list(val[start:end])
    return val


def _slice_dict(res: Dict[str, Any], rows: Tuple[int, int], toks: Tuple[int, int], n_rows: int, n_toks: int) -> Dict[str, Any]:
    out = dict(res)
    for key in _ROW_KEYS:
        if key in out and out[key] is not None:
            out[key] = slice_rows(out[key], rows[0], rows[1])
    for key in _AUTO_KEYS:
        if key in out and out[key] is not None:
            lead = _lead(out[key])
            by_tok = n_toks != n_rows and lead is not None and (lead == n_toks or (lead > n_rows and lead >= n_toks))
            lo, hi = toks if by_tok else rows
            out[key] = slice_rows(out[key], lo, hi)
    return out


def slice_result(
    res: Mapping[str, Any], rows: Tuple[int, int], *, toks: Optional[Tuple[int, int]] = None,
    n_rows: int = 0, n_toks: int = 0,
) -> Dict[str, Any]:
    """Return one rank's slice of a host fetch result (top level and nested ``result`` mapping)."""
    tk = toks if toks is not None else rows
    out = _slice_dict(dict(res), rows, tk, n_rows, n_toks)
    if "result" in out and type(out["result"]) is dict:
        out["result"] = _slice_dict(out["result"], rows, tk, n_rows, n_toks)
    return out


def _off_ids_bytes(raw: bytes, off: int) -> bytes:
    arr = array("i")
    arr.frombytes(raw)
    return bytes(array("i", [v + off if v >= 0 else v for v in arr]))


def _off_copy_bytes(raw: bytes, off: int) -> bytes:
    arr = array("i")
    arr.frombytes(raw)
    for i in range(1, len(arr), 3):
        arr[i] = arr[i] + off if arr[i] >= 0 else arr[i]
        arr[i + 1] = arr[i + 1] + off if arr[i + 1] >= 0 else arr[i + 1]
    return bytes(arr)


def translate_kv_params(method: str, params: Mapping[str, Any], offset_for_tag: Callable[[Optional[str]], int]) -> Dict[str, Any]:
    """Translate rank-local KV block ids of a worker RPC into global ids (``rank * blocks_per_dp`` offset)."""
    p = dict(params)
    tag = p["tag"] if ("tag" in p and p["tag"] is not None) else None
    if method in (P.METHOD_KV_READ, P.METHOD_KV_WRITE, P.METHOD_KV_FREE):
        off = offset_for_tag(tag)
        if "blocks" in p and p["blocks"] is not None:
            p["blocks"] = _offset_ids(p["blocks"], off)
        if P.INPUT_KV_TRANSFER_REF in p:
            args = p[P.INPUT_KV_TRANSFER_REF]
            ref_off = offset_for_tag(args.ref.group_tag)
            ref = replace(args.ref, block_ids_i32=_off_ids_bytes(args.ref.block_ids_i32, ref_off))
            p[P.INPUT_KV_TRANSFER_REF] = replace(args, ref=ref)
    elif method == P.METHOD_KV_COPY:
        off = offset_for_tag(tag)
        for key in ("source_blocks", "target_blocks"):
            if key in p and p[key] is not None:
                p[key] = _offset_ids(p[key], off)
        if P.INPUT_KV_COPY_HEADER in p:
            hdr = p[P.INPUT_KV_COPY_HEADER]
            p[P.INPUT_KV_COPY_HEADER] = replace(hdr, mapping_bytes=_off_copy_bytes(hdr.mapping_bytes, off))
    return p
