# -*- coding: utf-8 -*-
"""Default-off prefill optimization flags and strict validation for GLM-5.3."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Optional, Tuple

from rtp_llm.tpu.worker.runtime import batch_meta

if TYPE_CHECKING:
    from rtp_llm.tpu.worker.models.glm53.config import Glm53SpmdPlan

__all__ = [
    "Glm53PrefillOpts",
    "VALID_ROUTER_TOPK_IMPLS",
    "resolve_prefill_opts",
]

VALID_ROUTER_TOPK_IMPLS = ("sort", "rowmax", "pallas")


@dataclass(frozen=True)
class Glm53PrefillOpts:
    cp_sc_kv_write: bool = False
    moe_pad_mask: bool = False
    router_topk_impl: str = "sort"
    bucket_ladder: Tuple[int, ...] = ()
    idx_kv_pages_per_block: Tuple[int, int, int] = (1, 1, 1)
    idx_q_per_block: Tuple[int, int, int] = (0, 0, 0)
    ep_ragged_headroom_div: int = 4
    ep_ragged_inverse_scatter: bool = False
    shared_expert_overlap: bool = False
    host_meta_vectorized: bool = False
    cp_overlap: bool = False
    tp_overlap: bool = False
    cp_single_launch: bool = False
    dsa_tuner: bool = False

    def any_active(self) -> bool:
        return self != _DEFAULT_PREFILL_OPTS

    def graph_any_active(self) -> bool:
        return (
            self.cp_sc_kv_write != _DEFAULT_PREFILL_OPTS.cp_sc_kv_write
            or self.moe_pad_mask != _DEFAULT_PREFILL_OPTS.moe_pad_mask
            or self.router_topk_impl != _DEFAULT_PREFILL_OPTS.router_topk_impl
            or self.idx_kv_pages_per_block != _DEFAULT_PREFILL_OPTS.idx_kv_pages_per_block
            or self.idx_q_per_block != _DEFAULT_PREFILL_OPTS.idx_q_per_block
            or self.ep_ragged_headroom_div != _DEFAULT_PREFILL_OPTS.ep_ragged_headroom_div
            or self.ep_ragged_inverse_scatter != _DEFAULT_PREFILL_OPTS.ep_ragged_inverse_scatter
            or self.shared_expert_overlap != _DEFAULT_PREFILL_OPTS.shared_expert_overlap
            or self.cp_overlap != _DEFAULT_PREFILL_OPTS.cp_overlap
            or self.tp_overlap != _DEFAULT_PREFILL_OPTS.tp_overlap
            or self.cp_single_launch != _DEFAULT_PREFILL_OPTS.cp_single_launch
            or self.dsa_tuner != _DEFAULT_PREFILL_OPTS.dsa_tuner
        )

    def fingerprint(self) -> str:
        if not self.any_active():
            return ""
        items = []
        if self.cp_sc_kv_write != _DEFAULT_PREFILL_OPTS.cp_sc_kv_write:
            items.append(("cp_sc_kv_write", self.cp_sc_kv_write))
        if self.moe_pad_mask != _DEFAULT_PREFILL_OPTS.moe_pad_mask:
            items.append(("moe_pad_mask", self.moe_pad_mask))
        if self.router_topk_impl != _DEFAULT_PREFILL_OPTS.router_topk_impl:
            items.append(("router_topk_impl", self.router_topk_impl))
        if self.bucket_ladder != _DEFAULT_PREFILL_OPTS.bucket_ladder:
            items.append(("bucket_ladder", list(self.bucket_ladder)))
        if self.idx_kv_pages_per_block != _DEFAULT_PREFILL_OPTS.idx_kv_pages_per_block:
            items.append(("idx_kv_pages_per_block", list(self.idx_kv_pages_per_block)))
        if self.idx_q_per_block != _DEFAULT_PREFILL_OPTS.idx_q_per_block:
            items.append(("idx_q_per_block", list(self.idx_q_per_block)))
        if self.ep_ragged_headroom_div != _DEFAULT_PREFILL_OPTS.ep_ragged_headroom_div:
            items.append(("ep_ragged_headroom_div", self.ep_ragged_headroom_div))
        if self.ep_ragged_inverse_scatter != _DEFAULT_PREFILL_OPTS.ep_ragged_inverse_scatter:
            items.append(("ep_ragged_inverse_scatter", self.ep_ragged_inverse_scatter))
        if self.shared_expert_overlap != _DEFAULT_PREFILL_OPTS.shared_expert_overlap:
            items.append(("shared_expert_overlap", self.shared_expert_overlap))
        if self.host_meta_vectorized != _DEFAULT_PREFILL_OPTS.host_meta_vectorized:
            items.append(("host_meta_vectorized", self.host_meta_vectorized))
        if self.cp_overlap != _DEFAULT_PREFILL_OPTS.cp_overlap:
            items.append(("cp_overlap", self.cp_overlap))
        if self.tp_overlap != _DEFAULT_PREFILL_OPTS.tp_overlap:
            items.append(("tp_overlap", self.tp_overlap))
        if self.cp_single_launch != _DEFAULT_PREFILL_OPTS.cp_single_launch:
            items.append(("cp_single_launch", self.cp_single_launch))
        if self.dsa_tuner != _DEFAULT_PREFILL_OPTS.dsa_tuner:
            items.append(("dsa_tuner", self.dsa_tuner))
        raw = json.dumps(items, separators=(",", ":"), sort_keys=False).encode("utf-8")
        return "pf_" + hashlib.sha256(raw).hexdigest()[:12]

    def graph_fingerprint(self) -> str:
        if not self.graph_any_active():
            return ""
        items = []
        if self.cp_sc_kv_write != _DEFAULT_PREFILL_OPTS.cp_sc_kv_write:
            items.append(("cp_sc_kv_write", self.cp_sc_kv_write))
        if self.moe_pad_mask != _DEFAULT_PREFILL_OPTS.moe_pad_mask:
            items.append(("moe_pad_mask", self.moe_pad_mask))
        if self.router_topk_impl != _DEFAULT_PREFILL_OPTS.router_topk_impl:
            items.append(("router_topk_impl", self.router_topk_impl))
        if self.idx_kv_pages_per_block != _DEFAULT_PREFILL_OPTS.idx_kv_pages_per_block:
            items.append(("idx_kv_pages_per_block", list(self.idx_kv_pages_per_block)))
        if self.idx_q_per_block != _DEFAULT_PREFILL_OPTS.idx_q_per_block:
            items.append(("idx_q_per_block", list(self.idx_q_per_block)))
        if self.ep_ragged_headroom_div != _DEFAULT_PREFILL_OPTS.ep_ragged_headroom_div:
            items.append(("ep_ragged_headroom_div", self.ep_ragged_headroom_div))
        if self.ep_ragged_inverse_scatter != _DEFAULT_PREFILL_OPTS.ep_ragged_inverse_scatter:
            items.append(("ep_ragged_inverse_scatter", self.ep_ragged_inverse_scatter))
        if self.shared_expert_overlap != _DEFAULT_PREFILL_OPTS.shared_expert_overlap:
            items.append(("shared_expert_overlap", self.shared_expert_overlap))
        if self.cp_overlap != _DEFAULT_PREFILL_OPTS.cp_overlap:
            items.append(("cp_overlap", self.cp_overlap))
        if self.tp_overlap != _DEFAULT_PREFILL_OPTS.tp_overlap:
            items.append(("tp_overlap", self.tp_overlap))
        if self.cp_single_launch != _DEFAULT_PREFILL_OPTS.cp_single_launch:
            items.append(("cp_single_launch", self.cp_single_launch))
        if self.dsa_tuner != _DEFAULT_PREFILL_OPTS.dsa_tuner:
            items.append(("dsa_tuner", self.dsa_tuner))
        raw = json.dumps(items, separators=(",", ":"), sort_keys=False).encode("utf-8")
        return "pfg_" + hashlib.sha256(raw).hexdigest()[:12]


_DEFAULT_PREFILL_OPTS = Glm53PrefillOpts()


def _parse_int_triple(raw: Any, key: str, *, allow_all_zero: bool = False) -> Tuple[int, int, int]:
    if type(raw) not in (list, tuple) or len(raw) != 3:
        raise ValueError(f"{key} must be a 3-element sequence of ints, got {raw!r}")
    out = []
    for item in raw:
        if type(item) is not int:
            raise ValueError(f"{key} elements must be int (not {type(item).__name__}), got {raw!r}")
        out.append(int(item))
    t = (out[0], out[1], out[2])
    if allow_all_zero and t == (0, 0, 0):
        return t
    for v in t:
        if v <= 0:
            raise ValueError(f"{key} entries must be > 0, got {raw!r}")
    return t


def _parse_ladder(raw: Any, plan: "Glm53SpmdPlan") -> Tuple[int, ...]:
    if raw is None or raw == () or raw == []:
        return ()
    if type(raw) not in (list, tuple):
        raise ValueError(f"glm53_prefill_bucket_ladder must be a sequence of ints, got {raw!r}")
    out = []
    for item in raw:
        if type(item) is not int or item <= 0:
            raise ValueError(f"glm53_prefill_bucket_ladder contains invalid entry {item!r}")
        out.append(int(item))
    for i in range(1, len(out)):
        if out[i] <= out[i - 1]:
            raise ValueError(f"glm53_prefill_bucket_ladder must be strictly increasing, got {out!r}")
    cp = max(1, int(plan.cp_size))
    align = (2 * cp) if (cp > 1 and bool(plan.cp_zigzag)) else cp
    for val in out:
        if val % align != 0:
            raise ValueError(f"glm53_prefill_bucket_ladder entry {val} must be divisible by cp align {align}")
    legacy_max = max((int(b) for b in plan.prefill_token_buckets), default=0)
    q_chunk = int(plan.q_chunk) if plan.q_chunk is not None else 0
    max_allowed = max(legacy_max, q_chunk)
    if max_allowed > 0 and out[-1] > max_allowed:
        raise ValueError(f"glm53_prefill_bucket_ladder max={out[-1]} exceeds max legacy/q_chunk={max_allowed}")
    return tuple(out)


def resolve_prefill_opts(cfg_map: Optional[Mapping[str, Any]], plan: "Glm53SpmdPlan") -> Glm53PrefillOpts:
    """Resolve and strictly validate GLM-5.3 prefill optimization flags (zero env reads)."""
    b = lambda k: batch_meta.resolve_flag(cfg_map, k, default=False, env_key=None).value
    cp_sc_kv_write = b("glm53_prefill_cp_sc_kv_write")
    moe_pad_mask = b("glm53_prefill_moe_pad_mask")
    ep_inv_scatter = b("glm53_ep_ragged_inverse_scatter")
    shared_overlap = b("glm53_prefill_shared_overlap")
    host_meta_np = b("glm53_prefill_host_meta_np")
    cp_overlap = b("glm53_prefill_cp_overlap")
    tp_overlap = b("glm53_prefill_tp_overlap")
    cp_single_launch = b("glm53_prefill_cp_single_launch")
    dsa_tuner = b("glm53_prefill_dsa_tuner")

    raw_router = cfg_map["router_topk"] if (cfg_map is not None and "router_topk" in cfg_map) else "sort"
    if raw_router is None:
        raw_router = "sort"
    if type(raw_router) is not str:
        raise ValueError(f"router_topk must be str, got {raw_router!r}")
    router_topk = raw_router.strip().lower()
    if router_topk not in VALID_ROUTER_TOPK_IMPLS:
        raise ValueError(f"router_topk must be one of {VALID_ROUTER_TOPK_IMPLS}, got {raw_router!r}")

    raw_ladder = cfg_map["glm53_prefill_bucket_ladder"] if (cfg_map is not None and "glm53_prefill_bucket_ladder" in cfg_map) else ()
    ladder = _parse_ladder(raw_ladder, plan)

    raw_kv_blk = cfg_map["glm53_dsa_idx_kv_blocks"] if (cfg_map is not None and "glm53_dsa_idx_kv_blocks" in cfg_map) else (1, 1, 1)
    idx_kv = (1, 1, 1) if raw_kv_blk is None else _parse_int_triple(raw_kv_blk, "glm53_dsa_idx_kv_blocks")
    max_pages = int(plan.max_pages_per_seq) if plan.max_pages_per_seq is not None else 0
    for kv_b in idx_kv:
        if max_pages > 0 and kv_b > 1 and max_pages % kv_b != 0:
            raise ValueError(f"glm53_dsa_idx_kv_blocks={idx_kv} must divide max_pages_per_seq={max_pages}")
        if (1024 * kv_b) % 128 != 0:
            raise ValueError(f"glm53_dsa_idx_kv_blocks={idx_kv} violates 128-lane alignment")

    raw_q_blk = cfg_map["glm53_dsa_idx_q_blocks"] if (cfg_map is not None and "glm53_dsa_idx_q_blocks" in cfg_map) else (0, 0, 0)
    idx_q = (0, 0, 0) if raw_q_blk is None else _parse_int_triple(raw_q_blk, "glm53_dsa_idx_q_blocks", allow_all_zero=True)
    if idx_q != (0, 0, 0):
        for qb in idx_q:
            if 1024 % qb != 0:
                raise ValueError(f"glm53_dsa_idx_q_blocks={idx_q} entries must divide 1024-token pages")

    raw_div = cfg_map["glm53_ep_ragged_headroom_div"] if (cfg_map is not None and "glm53_ep_ragged_headroom_div" in cfg_map) else 4
    if raw_div is None:
        raw_div = 4
    if type(raw_div) is not int or raw_div < 1:
        raise ValueError(f"glm53_ep_ragged_headroom_div must be int >= 1, got {raw_div!r}")

    return Glm53PrefillOpts(
        cp_sc_kv_write=cp_sc_kv_write,
        moe_pad_mask=moe_pad_mask,
        router_topk_impl=router_topk,
        bucket_ladder=ladder,
        idx_kv_pages_per_block=idx_kv,
        idx_q_per_block=idx_q,
        ep_ragged_headroom_div=int(raw_div),
        ep_ragged_inverse_scatter=ep_inv_scatter,
        shared_expert_overlap=shared_overlap,
        host_meta_vectorized=host_meta_np,
        cp_overlap=cp_overlap,
        tp_overlap=tp_overlap,
        cp_single_launch=cp_single_launch,
        dsa_tuner=dsa_tuner,
    )
