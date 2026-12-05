# -*- coding: utf-8 -*-
"""Deterministic TPU HBM KV auto-sizing to replace mandatory ``--test_block_num``.

Zero top-level JAX imports: ``jax`` is imported lazily inside ``query_jax_hbm_stats``
when no injectable ``stats_provider`` or explicit ``jax_mod`` is given.
"""
from __future__ import annotations

from collections.abc import Mapping as AbcMapping
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "DEFAULT_FALLBACK_BYTES_LIMIT", "DEFAULT_MIN_FREE_RESERVE_BYTES",
    "HbmDeviceStats", "HbmKvBudgetResult", "KvHbmBudgetError",
    "KvPoolEntrySpec", "compute_auto_kv_num_blocks", "hbm_budget_state_dict",
    "is_auto_num_blocks_requested", "query_jax_hbm_stats",
    "resolve_glm53_auto_num_blocks", "resolve_kv_num_blocks_from_config",
    "resolve_qwen35_auto_num_blocks", "resolve_qwen38_auto_num_blocks",
    "resolve_qwen3_auto_num_blocks",
]

DEFAULT_MIN_FREE_RESERVE_BYTES = 512 << 20
DEFAULT_FALLBACK_BYTES_LIMIT = 8 << 30


class KvHbmBudgetError(RuntimeError):
    """Raised when available TPU HBM cannot satisfy minimum KV block requirements."""


def _is_mapping(obj: Any) -> bool:
    mro = type(obj).__mro__
    return dict in mro or AbcMapping in mro or MappingProxyType in mro


def _as_int(val: Any, name: str) -> int:
    mro = type(val).__mro__
    if bool in mro or (int not in mro and "__index__" not in dir(val)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    return int(val)


@dataclass(frozen=True)
class KvPoolEntrySpec:
    """Bytes consumed per global KV block by a single named KV pool."""

    tag: str
    block_bytes: int

    def __post_init__(self) -> None:
        if str not in type(self.tag).__mro__ or not self.tag.strip():
            raise ValueError(f"KvPoolEntrySpec.tag must be non-empty string, got {self.tag!r}")
        if _as_int(self.block_bytes, f"KvPoolEntrySpec({self.tag}).block_bytes") < 0:
            raise ValueError(f"KvPoolEntrySpec({self.tag}).block_bytes must be >= 0, got {self.block_bytes}")


@dataclass(frozen=True)
class HbmDeviceStats:
    """Snapshot of per-device HBM limits and current allocation."""

    device_index: int
    process_id: int
    bytes_limit: int
    bytes_in_use: int
    bytes_reservable_limit: Optional[int] = None

    def __post_init__(self) -> None:
        _as_int(self.device_index, "device_index")
        _as_int(self.process_id, "process_id")
        if _as_int(self.bytes_limit, "bytes_limit") < 0 or _as_int(self.bytes_in_use, "bytes_in_use") < 0:
            raise ValueError(f"bytes_limit and bytes_in_use must be >= 0, got ({self.bytes_limit}, {self.bytes_in_use})")
        if self.bytes_reservable_limit is not None and _as_int(self.bytes_reservable_limit, "bytes_reservable_limit") < 0:
            raise ValueError(f"bytes_reservable_limit must be >= 0, got {self.bytes_reservable_limit}")

    @property
    def effective_limit_bytes(self) -> int:
        if self.bytes_reservable_limit is not None and self.bytes_reservable_limit > 0:
            return min(int(self.bytes_limit), int(self.bytes_reservable_limit)) if self.bytes_limit > 0 else int(self.bytes_reservable_limit)
        return int(self.bytes_limit)

    @property
    def free_bytes(self) -> int:
        return max(0, self.effective_limit_bytes - max(0, int(self.bytes_in_use)))


@dataclass(frozen=True)
class HbmKvBudgetResult:
    """Resolved KV pool capacity and HBM budget breakdown."""

    num_blocks: int
    blocks_per_dp_rank: int
    bytes_per_block: int
    estimated_kv_bytes: int
    usable_free_bytes: int
    min_free_bytes: Optional[int]
    bucket_multiple: int
    source: str
    per_pool_bytes: Tuple[Tuple[str, int], ...]
    warnings: Tuple[str, ...] = ()


def _conservative_fallback_limit(explicit_limit: Optional[int]) -> int:
    if explicit_limit is not None:
        lim = _as_int(explicit_limit, "fallback_bytes_limit")
        if lim <= 0:
            raise ValueError(f"fallback_bytes_limit must be > 0, got {lim}")
        return lim
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:") and len(parts := line.split()) >= 2:
                    return min(int(parts[1]) * 1024, DEFAULT_FALLBACK_BYTES_LIMIT)
    except OSError:
        pass
    return DEFAULT_FALLBACK_BYTES_LIMIT


def _coerce_device_stat(raw: Any, idx: int, fallback_limit: int, fallback_in_use: int) -> HbmDeviceStats:
    if HbmDeviceStats in type(raw).__mro__:
        return raw
    if _is_mapping(raw):
        dev_idx, proc_id, st = _as_int(raw.get("device_index", idx), "device_index"), _as_int(raw.get("process_id", 0), "process_id"), raw
    else:
        raw_attrs = dir(raw)
        dev_idx = int(raw.id if "id" in raw_attrs else (raw.device_index if "device_index" in raw_attrs else idx))
        proc_id = int(raw.process_index if "process_index" in raw_attrs else (raw.process_id if "process_id" in raw_attrs else 0))
        ms_fn = raw.memory_stats if "memory_stats" in raw_attrs else None
        try:
            st = ms_fn() if (ms_fn is not None and "__call__" in dir(ms_fn)) else None
        except Exception:
            st = None
    if st is not None and _is_mapping(st):
        raw_lim, raw_res = st.get("bytes_limit"), st.get("bytes_reservable_limit")
        res_lim = int(raw_res) if (raw_res is not None and int(raw_res) > 0) else None
        lim = int(raw_lim) if (raw_lim is not None and int(raw_lim) > 0) else (res_lim if res_lim is not None else fallback_limit)
        return HbmDeviceStats(dev_idx, proc_id, lim, max(0, int(st.get("bytes_in_use") or 0)), res_lim)
    return HbmDeviceStats(dev_idx, proc_id, fallback_limit, max(0, fallback_in_use), None)


def query_jax_hbm_stats(
    jax_mod: Any = None,
    *,
    stats_provider: Optional[Callable[[], Sequence[Any]]] = None,
    fallback_bytes_limit: Optional[int] = None,
    fallback_bytes_in_use: int = 0,
) -> List[HbmDeviceStats]:
    """Query per-device HBM memory stats via lazy JAX import or injectable provider."""
    fb_limit = _conservative_fallback_limit(fallback_bytes_limit)
    fb_used = _as_int(fallback_bytes_in_use, "fallback_bytes_in_use")
    if stats_provider is not None:
        raw_devices = list(stats_provider())
    else:
        if jax_mod is None:
            import jax as jax_mod
        local_fn = jax_mod.local_devices if "local_devices" in dir(jax_mod) else None
        raw_devices = list(local_fn() if (local_fn is not None and "__call__" in dir(local_fn)) else jax_mod.devices())
    return [_coerce_device_stat(dev, idx, fb_limit, fb_used) for idx, dev in enumerate(raw_devices)]


def _aggregate_pool_bytes(pool_specs: Sequence[KvPoolEntrySpec], num_blocks: int) -> Tuple[Tuple[str, int], ...]:
    totals: Dict[str, int] = {}
    for spec in pool_specs:
        totals[spec.tag] = totals.get(spec.tag, 0) + num_blocks * int(spec.block_bytes)
    return tuple(totals.items())


def compute_auto_kv_num_blocks(
    device_stats: Sequence[HbmDeviceStats],
    pool_specs: Sequence[KvPoolEntrySpec],
    *,
    dp_size: int = 1,
    bucket_multiple: Optional[int] = None,
    headroom_ratio: float = 0.85,
    min_free_reserve_bytes: int = DEFAULT_MIN_FREE_RESERVE_BYTES,
    min_blocks: Optional[int] = None,
    max_blocks: Optional[int] = None,
    override_num_blocks: Optional[int] = None,
    peer_min_free_bytes: Optional[Sequence[int]] = None,
) -> HbmKvBudgetResult:
    """Compute cache-stable global KV block count from HBM headroom or explicit override."""
    if not pool_specs:
        raise ValueError("pool_specs must be non-empty")
    dp = _as_int(dp_size, "dp_size")
    if dp < 1:
        raise ValueError(f"dp_size must be >= 1, got {dp}")
    bytes_per_block = sum(int(spec.block_bytes) for spec in pool_specs)
    if bytes_per_block <= 0:
        raise ValueError(f"total bytes_per_block must be > 0, got {bytes_per_block}")
    ratio = float(headroom_ratio)
    if not math.isfinite(ratio) or not (0.0 < ratio <= 1.0):
        raise ValueError(f"headroom_ratio must be in (0, 1], got {headroom_ratio!r}")
    reserve = _as_int(min_free_reserve_bytes, "min_free_reserve_bytes")
    if reserve < 0:
        raise ValueError(f"min_free_reserve_bytes must be >= 0, got {reserve}")

    if bucket_multiple is not None:
        bm = _as_int(bucket_multiple, "bucket_multiple")
        if bm < 1:
            raise ValueError(f"bucket_multiple must be >= 1, got {bm}")
        align = math.lcm(bm, dp) if dp > 1 else bm
    else:
        align = math.lcm(64, dp * 8)

    peer_frees = [_as_int(x, "peer_min_free_bytes") for x in (peer_min_free_bytes or ())]
    if any(x < 0 for x in peer_frees):
        raise ValueError(f"peer_min_free_bytes must be non-negative, got {peer_frees}")
    all_frees = [int(st.free_bytes) for st in device_stats] + peer_frees
    min_free: Optional[int] = min(all_frees) if all_frees else None

    if override_num_blocks is not None:
        ovr = _as_int(override_num_blocks, "override_num_blocks")
        if ovr <= 0:
            raise ValueError(f"override_num_blocks must be > 0, got {ovr}")
        if dp > 1 and ovr < dp:
            raise KvHbmBudgetError(f"override_num_blocks={ovr} < dp_size={dp}")
        warnings: List[str] = []
        if dp > 1 and ovr % dp != 0:
            warnings.append(f"override_num_blocks={ovr} is not divisible by dp_size={dp}")
        if ovr % align != 0:
            warnings.append(f"override_num_blocks={ovr} is not aligned to bucket_multiple={align}")
        usable = math.floor(max(0, min_free - reserve) * ratio) if min_free is not None else 0
        est_bytes = ovr * bytes_per_block
        if min_free is not None and est_bytes > min_free:
            warnings.append(f"override estimated_kv_bytes={est_bytes} exceeds min_free_bytes={min_free}")
        return HbmKvBudgetResult(
            num_blocks=ovr, blocks_per_dp_rank=ovr // dp, bytes_per_block=bytes_per_block,
            estimated_kv_bytes=est_bytes, usable_free_bytes=usable, min_free_bytes=min_free,
            bucket_multiple=align, source="override", per_pool_bytes=_aggregate_pool_bytes(pool_specs, ovr),
            warnings=tuple(warnings),
        )

    if min_free is None:
        raise KvHbmBudgetError("Cannot auto-size KV cache: no local device_stats or peer_min_free_bytes supplied")
    if min_blocks is not None:
        mb = _as_int(min_blocks, "min_blocks")
        if mb < 1:
            raise ValueError(f"min_blocks must be >= 1, got {mb}")
        eff_min = max(dp, mb)
    else:
        eff_min = dp * 8
    max_b = _as_int(max_blocks, "max_blocks") if max_blocks is not None else None
    if max_b is not None and max_b < eff_min:
        raise ValueError(f"max_blocks={max_b} < effective min_blocks={eff_min}")

    usable = math.floor(max(0, min_free - reserve) * ratio)
    raw_blocks = usable // bytes_per_block
    capped_blocks = min(raw_blocks, max_b) if max_b is not None else raw_blocks
    num_blocks = (capped_blocks // align) * align
    if num_blocks < eff_min:
        raise KvHbmBudgetError(
            f"Insufficient TPU HBM for KV auto-sizing: resolved num_blocks={num_blocks} < min_blocks={eff_min} "
            f"(min_free={min_free}, reserve={reserve}, headroom_ratio={ratio}, usable={usable}, "
            f"bytes_per_block={bytes_per_block}, raw_blocks={raw_blocks}, bucket_multiple={align}, dp_size={dp})"
        )
    return HbmKvBudgetResult(
        num_blocks=num_blocks, blocks_per_dp_rank=num_blocks // dp, bytes_per_block=bytes_per_block,
        estimated_kv_bytes=num_blocks * bytes_per_block, usable_free_bytes=usable, min_free_bytes=min_free,
        bucket_multiple=align, source="auto", per_pool_bytes=_aggregate_pool_bytes(pool_specs, num_blocks),
    )


def _parse_override_blocks(raw_nb: Any) -> Optional[int]:
    if raw_nb is None:
        return None
    if str in type(raw_nb).__mro__:
        tok = raw_nb.strip().lower()
        if tok in ("", "auto", "none"):
            return None
        parsed = _as_int(int(tok), "num_blocks")
        return parsed if parsed > 0 else None
    parsed = _as_int(raw_nb, "num_blocks")
    return parsed if parsed > 0 else None


def resolve_kv_num_blocks_from_config(
    config: Optional[Mapping[str, Any]],
    pool_specs: Sequence[KvPoolEntrySpec],
    *,
    dp_size: int = 1,
    jax_mod: Any = None,
    stats_provider: Optional[Callable[[], Sequence[Any]]] = None,
) -> HbmKvBudgetResult:
    """Resolve explicit override or HBM auto-sized global block count from worker config."""
    cfg = config if (config is not None and _is_mapping(config)) else {}
    ovr = _parse_override_blocks(cfg.get("num_blocks"))
    ratio = float(cfg["hbm_kv_headroom_ratio"]) if ("hbm_kv_headroom_ratio" in cfg and cfg["hbm_kv_headroom_ratio"] is not None) else 0.85
    raw_res = cfg["hbm_kv_min_free_reserve_bytes"] if "hbm_kv_min_free_reserve_bytes" in cfg else None
    reserve = DEFAULT_MIN_FREE_RESERVE_BYTES if raw_res is None else _as_int(raw_res, "hbm_kv_min_free_reserve_bytes")
    bm = cfg["hbm_kv_bucket_multiple"] if "hbm_kv_bucket_multiple" in cfg else None
    min_b = cfg["hbm_kv_min_blocks"] if "hbm_kv_min_blocks" in cfg else None
    max_b = cfg["hbm_kv_max_blocks"] if "hbm_kv_max_blocks" in cfg else None
    fb_lim = cfg["hbm_kv_fallback_bytes_limit"] if "hbm_kv_fallback_bytes_limit" in cfg else None
    peer_frees = cfg["hbm_kv_peer_min_free_bytes"] if "hbm_kv_peer_min_free_bytes" in cfg else None
    stats = (
        query_jax_hbm_stats(jax_mod=jax_mod, stats_provider=stats_provider, fallback_bytes_limit=fb_lim)
        if (ovr is None or stats_provider is not None or jax_mod is not None)
        else []
    )
    return compute_auto_kv_num_blocks(
        stats,
        pool_specs,
        dp_size=dp_size,
        bucket_multiple=bm,
        headroom_ratio=ratio,
        min_free_reserve_bytes=reserve,
        min_blocks=min_b,
        max_blocks=max_b,
        override_num_blocks=ovr,
        peer_min_free_bytes=peer_frees,
    )


def is_auto_num_blocks_requested(raw_val: Any, config: Optional[Mapping[str, Any]] = None) -> bool:
    """Return True when 'auto' is given or auto_kv_num_blocks opts in for empty/zero."""
    if str in type(raw_val).__mro__:
        tok = raw_val.strip().lower()
        if tok == "auto":
            return True
        is_empty_or_zero = tok in ("", "0")
    else:
        mro = type(raw_val).__mro__
        is_empty_or_zero = raw_val is None or (bool not in mro and (int in mro or "__index__" in dir(raw_val)) and int(raw_val) == 0)
    if not is_empty_or_zero or config is None or not _is_mapping(config):
        return False
    return bool(config["auto_kv_num_blocks"]) if "auto_kv_num_blocks" in config else False


def hbm_budget_state_dict(res: HbmKvBudgetResult) -> Dict[str, Any]:
    """Serialize HbmKvBudgetResult into a JSON-safe runner state summary dict."""
    return {
        "source": res.source,
        "num_blocks": int(res.num_blocks),
        "blocks_per_dp_rank": int(res.blocks_per_dp_rank),
        "bytes_per_block": int(res.bytes_per_block),
        "estimated_kv_bytes": int(res.estimated_kv_bytes),
        "usable_free_bytes": int(res.usable_free_bytes),
        "min_free_bytes": None if res.min_free_bytes is None else int(res.min_free_bytes),
        "bucket_multiple": int(res.bucket_multiple),
        "per_pool_bytes": {str(k): int(v) for k, v in res.per_pool_bytes},
        "warnings": list(res.warnings),
    }


def _auto_budget_cfg(config: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    base = dict(config) if (config is not None and _is_mapping(config)) else {}
    return {**base, "num_blocks": "auto"}


def resolve_glm53_auto_num_blocks(
    config: Optional[Mapping[str, Any]], *, page_size: int, num_layers: int, kv_lora_rank: int,
    nope_head_dim: int = 0, rope_head_dim: int = 64, tp_size: int = 1, dp_size: int = 1,
    num_indexer_layers: int = 0, indexer_head_dim: int = 64, jax_mod: Any = None,
    stats_provider: Optional[Callable[[], Sequence[Any]]] = None,
) -> HbmKvBudgetResult:
    """Resolve GLM-5.3 auto block count from MLA BF16 + optional uint8 indexer geometry."""
    ps, nl = max(1, _as_int(page_size, "page_size")), max(1, _as_int(num_layers, "num_layers"))
    tp, dp = max(1, _as_int(tp_size, "tp_size")), max(1, _as_int(dp_size, "dp_size"))
    del tp
    width = max(1, _as_int(kv_lora_rank, "kv_lora_rank") + max(0, _as_int(nope_head_dim, "nope_head_dim")) + max(0, _as_int(rope_head_dim, "rope_head_dim")))
    specs = [KvPoolEntrySpec("mla_kv", max(1, (nl * ps * width * 2) // dp))]
    if (n_idx := max(0, _as_int(num_indexer_layers, "num_indexer_layers"))) > 0:
        specs.append(KvPoolEntrySpec("indexer_kv", max(1, (n_idx * ps * max(1, _as_int(indexer_head_dim, "indexer_head_dim"))) // dp)))
    return resolve_kv_num_blocks_from_config(_auto_budget_cfg(config), specs, dp_size=dp, jax_mod=jax_mod, stats_provider=stats_provider)


def _resolve_gqa_auto_num_blocks(
    config: Optional[Mapping[str, Any]], pool_tag: str, *, page_size: int, num_layers: int, num_kv_heads: int,
    head_dim: int, tp_size: int, dp_size: int, shard_by_dp: bool, jax_mod: Any,
    stats_provider: Optional[Callable[[], Sequence[Any]]],
) -> HbmKvBudgetResult:
    """Shared GQA BF16 KV cache budget sizing across Qwen3 / Qwen3.5 / Qwen3.8."""
    ps, nl = max(1, _as_int(page_size, "page_size")), max(1, _as_int(num_layers, "num_layers"))
    tp, dp = max(1, _as_int(tp_size, "tp_size")), max(1, _as_int(dp_size, "dp_size"))
    eff_kvh = max(1, (max(1, _as_int(num_kv_heads, "num_kv_heads")) + tp - 1) // tp)
    raw_bytes = nl * ps * 2 * eff_kvh * max(1, _as_int(head_dim, "head_dim")) * 2
    specs = [KvPoolEntrySpec(pool_tag, max(1, (raw_bytes // dp) if shard_by_dp else raw_bytes))]
    return resolve_kv_num_blocks_from_config(_auto_budget_cfg(config), specs, dp_size=dp, jax_mod=jax_mod, stats_provider=stats_provider)


def resolve_qwen35_auto_num_blocks(
    config: Optional[Mapping[str, Any]], *, page_size: int, num_full_layers: int, num_kv_heads: int,
    head_dim: int, tp_size: int = 1, dp_size: int = 1, jax_mod: Any = None,
    stats_provider: Optional[Callable[[], Sequence[Any]]] = None,
) -> HbmKvBudgetResult:
    """Resolve Qwen3.5 auto block count from full-attention BF16 KV cache geometry."""
    return _resolve_gqa_auto_num_blocks(
        config, "full_attn_kv", page_size=page_size, num_layers=num_full_layers, num_kv_heads=num_kv_heads,
        head_dim=head_dim, tp_size=tp_size, dp_size=dp_size, shard_by_dp=False, jax_mod=jax_mod, stats_provider=stats_provider,
    )


def resolve_qwen38_auto_num_blocks(
    config: Optional[Mapping[str, Any]], *, page_size: int, num_full_layers: int, num_kv_heads: int,
    head_dim: int, tp_size: int = 1, dp_size: int = 1, jax_mod: Any = None,
    stats_provider: Optional[Callable[[], Sequence[Any]]] = None,
) -> HbmKvBudgetResult:
    """Resolve Qwen3.8 auto block count from QSA full-attention BF16 KV geometry."""
    return _resolve_gqa_auto_num_blocks(
        config, "qsa_kv", page_size=page_size, num_layers=num_full_layers, num_kv_heads=num_kv_heads,
        head_dim=head_dim, tp_size=tp_size, dp_size=dp_size, shard_by_dp=True, jax_mod=jax_mod, stats_provider=stats_provider,
    )


def resolve_qwen3_auto_num_blocks(
    config: Optional[Mapping[str, Any]], *, page_size: int, num_layers: int, num_kv_heads: int,
    head_dim: int, tp_size: int = 1, dp_size: int = 1, jax_mod: Any = None,
    stats_provider: Optional[Callable[[], Sequence[Any]]] = None,
) -> HbmKvBudgetResult:
    """Resolve Qwen3 dense GQA auto block count from BF16 KV cache geometry."""
    return _resolve_gqa_auto_num_blocks(
        config, "full", page_size=page_size, num_layers=num_layers, num_kv_heads=num_kv_heads,
        head_dim=head_dim, tp_size=tp_size, dp_size=dp_size, shard_by_dp=True, jax_mod=jax_mod, stats_provider=stats_provider,
    )
