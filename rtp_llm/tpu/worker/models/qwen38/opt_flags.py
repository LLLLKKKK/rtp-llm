# -*- coding: utf-8 -*-
"""Immutable prefill optimization flags for Qwen3.8 (all default-OFF)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from rtp_llm.tpu.worker.runtime import batch_meta

SHARED_EXPERT_MODES: Tuple[str, ...] = ("tp_sharded", "local_replicated")
AG_PAYLOAD_MODES: Tuple[str, ...] = ("bf16", "fp8_rowscaled")
QSA_KERNEL_MODES: Tuple[str, ...] = ("v1", "v2")
HC_IMPL_MODES: Tuple[str, ...] = ("xla", "pallas_fused")
CHUNK_PLAN_MODES: Tuple[str, ...] = ("fixed", "min_pad")


@dataclass(frozen=True)
class PrefillOptFlags:
    """Prefill-side Qwen3.8 optimization switches; defaults match baseline behavior."""

    shared_expert_mode: str = "tp_sharded"
    ag_payload: str = "bf16"
    qsa_gather_max_pages: int = 64
    qsa_kernel: str = "v1"
    hc_impl: str = "xla"
    meta_pack: bool = False
    chunk_plan: str = "fixed"
    chunk_cost_json: str = ""
    gdn_state_cond: bool = False
    cp_attn_overlap: bool = False
    tp_overlap_chunks: int = 1

    def is_default(self) -> bool:
        return (
            self.shared_expert_mode == "tp_sharded"
            and self.ag_payload == "bf16"
            and int(self.qsa_gather_max_pages) == 64
            and self.qsa_kernel == "v1"
            and self.hc_impl == "xla"
            and not bool(self.meta_pack)
            and self.chunk_plan == "fixed"
            and self.chunk_cost_json == ""
            and not bool(self.gdn_state_cond)
            and not bool(self.cp_attn_overlap)
            and int(self.tp_overlap_chunks) == 1
        )

    def graph_key(self) -> Tuple[Any, ...]:
        """Return empty tuple for all-default flags so legacy keys stay unchanged."""
        if self.is_default():
            return ()
        return (
            "prefill_flags",
            self.shared_expert_mode,
            self.ag_payload,
            int(self.qsa_gather_max_pages),
            self.qsa_kernel,
            self.hc_impl,
            bool(self.meta_pack),
            self.chunk_plan,
            bool(self.gdn_state_cond),
            bool(self.cp_attn_overlap),
            int(self.tp_overlap_chunks),
        )


def _read_enum(cfg_map: Mapping[str, Any], key: str, allowed: Tuple[str, ...], default: str) -> str:
    if key not in cfg_map or cfg_map[key] is None:
        return default
    raw = cfg_map[key]
    if type(raw) is not str:
        raise ValueError(f"{key} must be a string in {allowed}, got {type(raw).__name__}")
    val = raw.strip()
    if val not in allowed:
        raise ValueError(f"Unknown {key}={val!r}; expected one of {allowed}")
    return val


def _read_int(cfg_map: Mapping[str, Any], key: str, default: int, *, minimum: int) -> int:
    if key not in cfg_map or cfg_map[key] is None:
        return default
    raw = cfg_map[key]
    if type(raw) is bool:
        raise ValueError(f"{key} must be an integer >= {minimum}, got bool {raw!r}")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be an integer >= {minimum}, got {raw!r}") from exc
    if val < minimum:
        raise ValueError(f"{key} must be >= {minimum}, got {val}")
    return val


def _read_bool(cfg_map: Mapping[str, Any], key: str, default: bool = False) -> bool:
    if key not in cfg_map or cfg_map[key] is None:
        return default
    raw = cfg_map[key]
    if type(raw) is str:
        norm = raw.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off", ""):
            return False
        raise ValueError(f"{key} invalid boolean string {raw!r}")
    if type(raw) not in (bool, int):
        raise ValueError(f"{key} must be bool/int/str, got {type(raw).__name__}")
    return bool(batch_meta.resolve_flag(cfg_map, key, env_key=None, default=default).value)


def parse_prefill_opt_flags(cfg_map: Optional[Mapping[str, Any]]) -> PrefillOptFlags:
    """Parse prefill optimization flags from runner config mapping (no env vars)."""
    if cfg_map is None:
        return PrefillOptFlags()
    cost_raw = cfg_map["prefill_opt_chunk_cost_json"] if "prefill_opt_chunk_cost_json" in cfg_map else ""
    if cost_raw is None:
        cost_json = ""
    elif type(cost_raw) is str:
        cost_json = cost_raw.strip()
    else:
        raise ValueError(f"prefill_opt_chunk_cost_json must be str, got {type(cost_raw).__name__}")
    return PrefillOptFlags(
        shared_expert_mode=_read_enum(cfg_map, "prefill_opt_shared_expert", SHARED_EXPERT_MODES, "tp_sharded"),
        ag_payload=_read_enum(cfg_map, "prefill_opt_ag_payload", AG_PAYLOAD_MODES, "bf16"),
        qsa_gather_max_pages=_read_int(cfg_map, "prefill_opt_qsa_gather_pages", 64, minimum=0),
        qsa_kernel=_read_enum(cfg_map, "prefill_opt_qsa_kernel", QSA_KERNEL_MODES, "v1"),
        hc_impl=_read_enum(cfg_map, "prefill_opt_hc_impl", HC_IMPL_MODES, "xla"),
        meta_pack=_read_bool(cfg_map, "prefill_opt_meta_pack", False),
        chunk_plan=_read_enum(cfg_map, "prefill_opt_chunk_plan", CHUNK_PLAN_MODES, "fixed"),
        chunk_cost_json=cost_json,
        gdn_state_cond=_read_bool(cfg_map, "prefill_opt_gdn_state_cond", False),
        cp_attn_overlap=_read_bool(cfg_map, "prefill_opt_cp_attn_overlap", False),
        tp_overlap_chunks=_read_int(cfg_map, "prefill_opt_tp_overlap_chunks", 1, minimum=1),
    )


def load_chunk_cost_table(cost_spec: str) -> Dict[int, float]:
    """Load bucket->microseconds table from inline JSON or '@path' / file path."""
    if not cost_spec:
        return {}
    text = cost_spec.strip()
    if text.startswith("@"):
        raw = json.loads(Path(text[1:]).read_text(encoding="utf-8"))
    elif text.startswith("{"):
        raw = json.loads(text)
    else:
        raw = json.loads(Path(text).read_text(encoding="utf-8"))
    if type(raw) is not dict:
        raise ValueError(f"chunk cost table must decode to object, got {type(raw).__name__}")
    out: Dict[int, float] = {}
    for k, v in raw.items():
        b = int(k)
        c = float(v)
        if b <= 0 or c < 0.0:
            raise ValueError(f"Invalid chunk cost entry {k!r}: {v!r}")
        out[b] = c
    return out


__all__ = [
    "AG_PAYLOAD_MODES",
    "CHUNK_PLAN_MODES",
    "HC_IMPL_MODES",
    "PrefillOptFlags",
    "QSA_KERNEL_MODES",
    "SHARED_EXPERT_MODES",
    "load_chunk_cost_table",
    "parse_prefill_opt_flags",
]
