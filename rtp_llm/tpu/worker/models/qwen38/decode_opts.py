# -*- coding: utf-8 -*-
"""Immutable decode optimization flags for Qwen3.8 (all default-OFF)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

from rtp_llm.tpu.worker.runtime import batch_meta

POOL_MERGE_MODES: Tuple[str, ...] = ("legacy", "write_set", "owner_local")
VERIFY_ROLLBACK_MODES: Tuple[str, ...] = ("legacy", "slot_snapshot", "per_token")
SPEC_ROUND_MODES: Tuple[str, ...] = ("legacy", "on_device_greedy")
LM_HEAD_MODES: Tuple[str, ...] = ("replicated", "vocab_sharded")


@dataclass(frozen=True)
class Qwen38DecodeOpts:
    """Decode-side Qwen3.8 optimization switches; defaults match baseline behavior."""

    pool_merge: str = "legacy"
    verify_rollback: str = "legacy"
    spec_round: str = "legacy"
    lm_head_mode: str = "replicated"
    launch_fusion: int = 0
    mask_pad_rows: bool = False
    lowtok_max_tokens: int = 24
    kv_len_buckets: Tuple[int, ...] = ()
    pin_pools_on_decode_mesh: bool = False
    host_stage_fast: bool = False

    def is_default(self) -> bool:
        return (
            self.pool_merge == "legacy"
            and self.verify_rollback == "legacy"
            and self.spec_round == "legacy"
            and self.lm_head_mode == "replicated"
            and int(self.launch_fusion) == 0
            and not bool(self.mask_pad_rows)
            and int(self.lowtok_max_tokens) == 24
            and tuple(int(x) for x in self.kv_len_buckets) == ()
            and not bool(self.pin_pools_on_decode_mesh)
            and not bool(self.host_stage_fast)
        )

    def compile_key_suffix(self) -> Tuple[Any, ...]:
        """Return empty tuple for all-default opts so legacy compile keys stay untouched."""
        if self.is_default():
            return ()
        return (
            "decode_opts",
            self.pool_merge,
            self.verify_rollback,
            self.spec_round,
            self.lm_head_mode,
            int(self.launch_fusion),
            bool(self.mask_pad_rows),
            int(self.lowtok_max_tokens),
            tuple(int(x) for x in self.kv_len_buckets),
            bool(self.pin_pools_on_decode_mesh),
            bool(self.host_stage_fast),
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


def parse_decode_opts(cfg_map: Optional[Mapping[str, Any]]) -> Qwen38DecodeOpts:
    """Parse decode optimization flags from runner config mapping (no env vars)."""
    if cfg_map is None:
        return Qwen38DecodeOpts()
    raw_bks = cfg_map["decode_kv_len_buckets"] if "decode_kv_len_buckets" in cfg_map else None
    kv_bks: Tuple[int, ...] = ()
    if raw_bks is not None:
        kv_bks = tuple(sorted(set(batch_meta.positive_buckets(raw_bks, "decode_kv_len_buckets"))))
    return Qwen38DecodeOpts(
        pool_merge=_read_enum(cfg_map, "decode_pool_merge", POOL_MERGE_MODES, "legacy"),
        verify_rollback=_read_enum(cfg_map, "decode_verify_rollback", VERIFY_ROLLBACK_MODES, "legacy"),
        spec_round=_read_enum(cfg_map, "decode_spec_round", SPEC_ROUND_MODES, "legacy"),
        lm_head_mode=_read_enum(cfg_map, "decode_lm_head", LM_HEAD_MODES, "replicated"),
        launch_fusion=_read_int(cfg_map, "decode_launch_fusion", 0, minimum=-1),
        mask_pad_rows=_read_bool(cfg_map, "decode_mask_pad_rows", False),
        lowtok_max_tokens=_read_int(cfg_map, "decode_lowtok_max_tokens", 24, minimum=1),
        kv_len_buckets=kv_bks,
        pin_pools_on_decode_mesh=_read_bool(cfg_map, "decode_pin_pools", False),
        host_stage_fast=_read_bool(cfg_map, "decode_host_stage_fast", False),
    )


__all__ = [
    "LM_HEAD_MODES",
    "POOL_MERGE_MODES",
    "Qwen38DecodeOpts",
    "SPEC_ROUND_MODES",
    "VERIFY_ROLLBACK_MODES",
    "parse_decode_opts",
]
