# -*- coding: utf-8 -*-
"""L2 engine readback helpers for worker HBM auto-sized ``test_block_num`` (Py3.10, zero L3/JAX imports)."""
from __future__ import annotations

from collections.abc import Mapping
import logging
from types import MappingProxyType
from typing import Any, Optional, Tuple

__all__ = [
    "apply_worker_auto_block_num",
    "extract_worker_kv_num_blocks",
]

LOGGER = logging.getLogger(__name__)
_PRIMARY_POOL_TAGS: Tuple[str, ...] = ("mla_kv", "qsa_kv", "full_attn_kv", "default", "indexer_kv")


def _is_mapping(obj: Any) -> bool:
    mro = type(obj).__mro__
    return dict in mro or Mapping in mro or MappingProxyType in mro


def _pos_int(val: Any) -> Optional[int]:
    if val is None or bool in type(val).__mro__:
        return None
    if int not in type(val).__mro__:
        return None
    iv = int(val)
    return iv if iv > 0 else None


def extract_worker_kv_num_blocks(runner_state: Mapping[str, Any]) -> Optional[int]:
    """Extract auto-sized or worker-allocated global KV block count from ``client.state()``."""
    if not _is_mapping(runner_state):
        return None

    for key in ("hbm_kv_budget", "kv_cache"):
        if key in runner_state and _is_mapping(sub := runner_state[key]):
            if (nb := _pos_int(sub["num_blocks"] if "num_blocks" in sub else None)) is not None:
                return nb

    if "num_blocks" in runner_state:
        raw_nb = runner_state["num_blocks"]
        if (nb := _pos_int(raw_nb)) is not None:
            return nb
        if _is_mapping(raw_nb):
            prim = [v for t in _PRIMARY_POOL_TAGS if t in raw_nb and (v := _pos_int(raw_nb[t])) is not None]
            if prim:
                return min(prim)
            all_pos = [v for raw_v in raw_nb.values() if (v := _pos_int(raw_v)) is not None]
            if all_pos:
                return min(all_pos)

    if "pools" in runner_state and _is_mapping(pools := runner_state["pools"]):
        for tag in _PRIMARY_POOL_TAGS[:4]:
            if tag in pools and _is_mapping(entry := pools[tag]):
                if (nb := _pos_int(entry["num_blocks"] if "num_blocks" in entry else None)) is not None:
                    return nb
    return None


def apply_worker_auto_block_num(
    kv_cache_config: Any,
    runner_state: Mapping[str, Any],
    parallelism_config: Any = None,
    blocks_per_dp: Optional[int] = None,
) -> Optional[int]:
    """Populate unset ``kv_cache_config.test_block_num`` from worker HBM auto-sizing readback.

    ``blocks_per_dp`` (CUDA-style host DP, one engine process per DP rank) is the per-process pool size
    published by the DP coordinator and is applied verbatim.
    """
    if kv_cache_config is None:
        return None
    cur_tb = int((kv_cache_config.test_block_num if "test_block_num" in dir(kv_cache_config) else 0) or 0)
    if cur_tb > 0:
        return None
    if blocks_per_dp is not None and int(blocks_per_dp) > 0:
        kv_cache_config.test_block_num = int(blocks_per_dp)
        LOGGER.info("TPU DP kv_cache_config.test_block_num=blocks_per_dp=%d", int(blocks_per_dp))
        return int(blocks_per_dp)
    wb = extract_worker_kv_num_blocks(runner_state)
    if wb is None or wb <= 0:
        return None
    dp_raw = parallelism_config.dp_size if (parallelism_config is not None and "dp_size" in dir(parallelism_config)) else 1
    dp_size = max(1, int(dp_raw or 1))
    if dp_size > 1 and wb % dp_size != 0:
        raise RuntimeError(f"TPU HBM auto-sized num_blocks={wb} is not divisible by dp_size={dp_size}")
    kv_cache_config.test_block_num = int(wb)
    LOGGER.info("TPU HBM auto-sized kv_cache_config.test_block_num=%d (dp_size=%d)", int(wb), dp_size)
    return int(wb)
