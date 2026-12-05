# -*- coding: utf-8 -*-
"""Unified TPU MLA/DSA CP KV exchange, overlap, and tile/cost-model tuning modules."""
from __future__ import annotations

import importlib
from typing import Any, Tuple

_SUBMODULES: Tuple[str, ...] = ("cp_kv", "tuning")
__all__ = list(_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
