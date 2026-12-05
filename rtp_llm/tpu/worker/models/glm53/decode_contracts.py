# -*- coding: utf-8 -*-
"""Frozen Stage-0/1 decode optimization contracts and default-off tuning flags for GLM-5.3."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from rtp_llm.tpu.worker.modules.base.head_ops import IShardedHead
from rtp_llm.tpu.worker.runtime import batch_meta

if TYPE_CHECKING:
    from rtp_llm.tpu.worker.models.glm53.config import Glm53SpmdPlan

__all__ = [
    "ACCEPT_MODE_GREEDY_TOKENS",
    "ACCEPT_MODE_LOGITS",
    "DecodeGraphKey",
    "Glm53DecodeTuning",
    "HostStepView",
    "IDecodeGraph",
    "IDecodeMetaPacker",
    "IShardedHead",
    "PackedDecodeStep",
    "VALID_HEAD_DTYPES",
    "resolve_decode_tuning",
]

VALID_HEAD_DTYPES = ("bf16", "fp8")
ACCEPT_MODE_LOGITS = "logits"
ACCEPT_MODE_GREEDY_TOKENS = "greedy_tokens"
DecodeGraphKey = Tuple[str, int, int, int, bool, bool]


@dataclass(frozen=True)
class Glm53DecodeTuning:
    fast_meta: bool = False
    packed_h2d: bool = False
    device_step_advance: bool = False
    real_2graph: bool = False
    greedy_accept_fast: bool = False
    sharded_head: bool = False
    head_dtype: str = "bf16"
    megagraph: bool = False
    lowtok_max_tokens: int = 128
    lowtok_row_tile: int = 8
    lowtok_vmem_fraction: float = 0.75
    lowtok_w13_parts_ring: bool = True
    lowtok_in_kernel_topk: bool = True
    decode_bucket_ladder: Tuple[int, ...] = ()

    def any_active(self) -> bool:
        return self != _DEFAULT_DECODE_TUNING

    def graph_any_active(self) -> bool:
        return (
            self.device_step_advance != _DEFAULT_DECODE_TUNING.device_step_advance
            or self.real_2graph != _DEFAULT_DECODE_TUNING.real_2graph
            or self.greedy_accept_fast != _DEFAULT_DECODE_TUNING.greedy_accept_fast
            or self.sharded_head != _DEFAULT_DECODE_TUNING.sharded_head
            or self.head_dtype != _DEFAULT_DECODE_TUNING.head_dtype
            or self.megagraph != _DEFAULT_DECODE_TUNING.megagraph
            or self.lowtok_max_tokens != _DEFAULT_DECODE_TUNING.lowtok_max_tokens
            or self.lowtok_row_tile != _DEFAULT_DECODE_TUNING.lowtok_row_tile
            or self.lowtok_vmem_fraction != _DEFAULT_DECODE_TUNING.lowtok_vmem_fraction
            or self.lowtok_w13_parts_ring != _DEFAULT_DECODE_TUNING.lowtok_w13_parts_ring
            or self.lowtok_in_kernel_topk != _DEFAULT_DECODE_TUNING.lowtok_in_kernel_topk
        )

    def fingerprint(self) -> str:
        if not self.any_active():
            return ""
        items = self._non_default_items(include_host=True)
        raw = json.dumps(items, separators=(",", ":"), sort_keys=False).encode("utf-8")
        return "dec_" + hashlib.sha256(raw).hexdigest()[:12]

    def graph_fingerprint(self) -> str:
        if not self.graph_any_active():
            return ""
        items = self._non_default_items(include_host=False)
        raw = json.dumps(items, separators=(",", ":"), sort_keys=False).encode("utf-8")
        return "decg_" + hashlib.sha256(raw).hexdigest()[:12]

    def _non_default_items(self, *, include_host: bool) -> list[Tuple[str, Any]]:
        d = _DEFAULT_DECODE_TUNING
        items: list[Tuple[str, Any]] = []
        if include_host and self.fast_meta != d.fast_meta:
            items.append(("fast_meta", self.fast_meta))
        if include_host and self.packed_h2d != d.packed_h2d:
            items.append(("packed_h2d", self.packed_h2d))
        if include_host and self.decode_bucket_ladder != d.decode_bucket_ladder:
            items.append(("decode_bucket_ladder", list(self.decode_bucket_ladder)))
        if self.device_step_advance != d.device_step_advance:
            items.append(("device_step_advance", self.device_step_advance))
        if self.real_2graph != d.real_2graph:
            items.append(("real_2graph", self.real_2graph))
        if self.greedy_accept_fast != d.greedy_accept_fast:
            items.append(("greedy_accept_fast", self.greedy_accept_fast))
        if self.sharded_head != d.sharded_head:
            items.append(("sharded_head", self.sharded_head))
        if self.head_dtype != d.head_dtype:
            items.append(("head_dtype", self.head_dtype))
        if self.megagraph != d.megagraph:
            items.append(("megagraph", self.megagraph))
        if self.lowtok_max_tokens != d.lowtok_max_tokens:
            items.append(("lowtok_max_tokens", self.lowtok_max_tokens))
        if self.lowtok_row_tile != d.lowtok_row_tile:
            items.append(("lowtok_row_tile", self.lowtok_row_tile))
        if self.lowtok_vmem_fraction != d.lowtok_vmem_fraction:
            items.append(("lowtok_vmem_fraction", self.lowtok_vmem_fraction))
        if self.lowtok_w13_parts_ring != d.lowtok_w13_parts_ring:
            items.append(("lowtok_w13_parts_ring", self.lowtok_w13_parts_ring))
        if self.lowtok_in_kernel_topk != d.lowtok_in_kernel_topk:
            items.append(("lowtok_in_kernel_topk", self.lowtok_in_kernel_topk))
        return items


_DEFAULT_DECODE_TUNING = Glm53DecodeTuning()


def _cfg_val(cfg: Optional[Mapping[str, Any]], key: str, default: Any) -> Any:
    if cfg is not None and key in cfg:
        val = cfg[key]
        return default if val is None else val
    return default


def resolve_decode_tuning(cfg: Optional[Mapping[str, Any]], *, dp_size: Optional[int] = None) -> Glm53DecodeTuning:
    """Resolve and strictly validate GLM-5.3 decode tuning flags (zero env reads)."""
    b = lambda k, default=False: batch_meta.resolve_flag(cfg, k, default=default, env_key=None).value
    fast_meta = b("glm53_decode_fast_meta", False)
    packed_h2d = b("glm53_decode_packed_h2d", False)
    device_step_advance = b("glm53_device_step_advance", False)
    real_2graph = b("glm53_real_2graph", False)
    greedy_accept_fast = b("glm53_greedy_accept_fast", False)
    sharded_head = b("glm53_sharded_lm_head", False)
    megagraph = b("glm53_decode_megagraph", False)
    w13_ring = b("glm53_lowtok_w13_ring", True)
    in_kernel_topk = b("glm53_lowtok_in_kernel_topk", True)

    if real_2graph and not b("enable_2graph_spec", False):
        raise ValueError("glm53_real_2graph requires enable_2graph_spec=True")

    raw_dtype = _cfg_val(cfg, "glm53_head_dtype", "bf16")
    if type(raw_dtype) is not str:
        raise ValueError(f"glm53_head_dtype must be str, got {raw_dtype!r}")
    head_dtype = raw_dtype.strip().lower()
    if head_dtype not in VALID_HEAD_DTYPES:
        raise ValueError(f"glm53_head_dtype must be in {VALID_HEAD_DTYPES}, got {raw_dtype!r}")
    if head_dtype == "fp8" and not sharded_head:
        raise ValueError("glm53_head_dtype='fp8' requires glm53_sharded_lm_head=True")

    lowtok_max = _cfg_val(cfg, "glm53_lowtok_max_tokens", 128)
    if type(lowtok_max) is not int or lowtok_max < 1:
        raise ValueError(f"glm53_lowtok_max_tokens must be int >= 1, got {lowtok_max!r}")
    lowtok_row_tile = _cfg_val(cfg, "glm53_lowtok_row_tile", 8)
    if type(lowtok_row_tile) is not int or lowtok_row_tile < 1:
        raise ValueError(f"glm53_lowtok_row_tile must be int >= 1, got {lowtok_row_tile!r}")

    raw_vmem = _cfg_val(cfg, "glm53_lowtok_vmem_fraction", 0.75)
    if type(raw_vmem) not in (int, float) or type(raw_vmem) is bool:
        raise ValueError(f"glm53_lowtok_vmem_fraction must be float in (0, 1], got {raw_vmem!r}")
    lowtok_vmem = float(raw_vmem)
    if not (0.0 < lowtok_vmem <= 1.0):
        raise ValueError(f"glm53_lowtok_vmem_fraction must be in (0, 1], got {raw_vmem!r}")

    raw_ladder = _cfg_val(cfg, "glm53_decode_bucket_ladder", ())
    eff_dp = int(dp_size) if dp_size is not None else int(_cfg_val(cfg, "dp_size", 1))
    if type(eff_dp) is not int or eff_dp < 1:
        eff_dp = max(1, int(eff_dp))
    if raw_ladder == () or raw_ladder == []:
        ladder: Tuple[int, ...] = ()
    else:
        if type(raw_ladder) not in (list, tuple):
            raise ValueError(f"glm53_decode_bucket_ladder must be a sequence of ints, got {raw_ladder!r}")
        items = []
        for x in raw_ladder:
            if type(x) is not int or x <= 0:
                raise ValueError(f"glm53_decode_bucket_ladder contains invalid bucket {x!r}")
            items.append(int(x))
        for i in range(1, len(items)):
            if items[i] <= items[i - 1]:
                raise ValueError(f"glm53_decode_bucket_ladder must be strictly increasing, got {items!r}")
        if eff_dp > 1:
            for val in items:
                if val % eff_dp != 0:
                    raise ValueError(f"glm53_decode_bucket_ladder entry {val} must be divisible by dp_size={eff_dp}")
        ladder = tuple(items)

    return Glm53DecodeTuning(
        fast_meta=fast_meta,
        packed_h2d=packed_h2d,
        device_step_advance=device_step_advance,
        real_2graph=real_2graph,
        greedy_accept_fast=greedy_accept_fast,
        sharded_head=sharded_head,
        head_dtype=head_dtype,
        megagraph=megagraph,
        lowtok_max_tokens=int(lowtok_max),
        lowtok_row_tile=int(lowtok_row_tile),
        lowtok_vmem_fraction=lowtok_vmem,
        lowtok_w13_parts_ring=w13_ring,
        lowtok_in_kernel_topk=in_kernel_topk,
        decode_bucket_ladder=ladder,
    )


@dataclass(frozen=True)
class HostStepView:
    ring_idx: int
    total_tokens: int
    num_seqs: int
    page_size: int
    token_ids: Any
    positions: Any
    cu_q: Any
    kv_ends: Any
    block_table: Any
    p_act: int


@dataclass(frozen=True)
class PackedDecodeStep:
    t_b: int
    s_b: int
    p_b: int
    buf: Any
    layout: Mapping[str, Tuple[int, int]]
    ord_slots: Tuple[int, ...]
    seq_order: Tuple[int, ...]
    dst_idx: Optional[Tuple[int, ...]]


@runtime_checkable
class IDecodeMetaPacker(Protocol):
    def pack(
        self,
        view: HostStepView,
        plan: "Glm53SpmdPlan",
        *,
        slot_indices: Optional[Sequence[int]],
        last_token_indices: Optional[Sequence[int]],
        verify: bool,
    ) -> PackedDecodeStep: ...


@runtime_checkable
class IDecodeGraph(Protocol):
    def ensure(self, key: DecodeGraphKey) -> None: ...
    def run(
        self,
        key: DecodeGraphKey,
        carry: Tuple[Any, Any],
        states: Sequence[Any],
        weights: Sequence[Any],
        meta_d: Any,
        tok_d: Any,
    ) -> Tuple[Tuple[Any, Any], Sequence[Any]]: ...
