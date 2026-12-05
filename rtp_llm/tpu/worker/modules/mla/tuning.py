# -*- coding: utf-8 -*-
"""Deterministic DSA prefill tile & masked-dense cost-model tuner (no worker.models imports)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Tuple, runtime_checkable

from rtp_llm.tpu.worker.modules.attention.mla_dsa import (
    DEFAULT_MLA_PAGE_SIZE,
    MaskedDensePrefillCostModel,
    default_masked_dense_cost_model,
)

__all__ = [
    "DsaPrefillTiles",
    "Glm53DsaPrefillTuner",
    "IDsaPrefillTuner",
    "REFITTED_CP_MD_COST_MODEL",
    "legacy_dsa_prefill_tiles",
    "refit_masked_dense_cost_model",
]

# Calibrated CP/dense-bucket cost model preserving analytic < sparse at short ctx and sparse at long ctx.
REFITTED_CP_MD_COST_MODEL = MaskedDensePrefillCostModel(
    analytic_fixed_ns=205_000,
    analytic_token_ns=230,
    bitmap_fixed_ns=218_000,
    bitmap_token_ns=420,
    q_kv_block_ns=8_100,
    sparse_fixed_ns=259_000,
    sparse_token_ns=2_156,
)


@dataclass(frozen=True)
class DsaPrefillTiles:
    idx_kv_pages_per_block: Tuple[int, int, int]
    idx_q_per_block: Tuple[int, int, int]
    md_limits: Tuple[int, int]
    cost_model: MaskedDensePrefillCostModel


@runtime_checkable
class IDsaPrefillTuner(Protocol):
    def tiles(self, t_local: int, ctx: int, n_heads_local: int, cp_size: int) -> DsaPrefillTiles: ...


def refit_masked_dense_cost_model(cp_size: int = 1) -> MaskedDensePrefillCostModel:
    """Return deterministic cost model adjusted for single- or multi-rank CP prefill."""
    if int(cp_size) <= 1:
        return default_masked_dense_cost_model()
    return REFITTED_CP_MD_COST_MODEL


def legacy_dsa_prefill_tiles(t_local: int) -> DsaPrefillTiles:
    """Return exact legacy baseline tiles matching ``Glm53DsaKernels``."""
    bq = min(128, max(1, int(t_local)))
    return DsaPrefillTiles(
        idx_kv_pages_per_block=(1, 1, 1),
        idx_q_per_block=(min(16, bq), bq, bq),
        md_limits=(2048, 6144),
        cost_model=default_masked_dense_cost_model(),
    )


def _div_q(t_local: int, target: int) -> int:
    t = max(1, int(t_local))
    g = math.gcd(t, int(target))
    return max(1, g)


class Glm53DsaPrefillTuner:
    """Table-driven deterministic prefill tuner respecting tile divisibility invariants."""

    def tiles(self, t_local: int, ctx: int, n_heads_local: int, cp_size: int) -> DsaPrefillTiles:
        t = max(1, int(t_local))
        c = max(1, int(ctx))
        cp = max(1, int(cp_size))
        pages = max(1, (c + DEFAULT_MLA_PAGE_SIZE - 1) // DEFAULT_MLA_PAGE_SIZE)

        if pages % 4 == 0 and pages >= 8 and t >= 512:
            kv_blk = (1, 2, 4)
        elif pages % 2 == 0 and pages >= 4:
            kv_blk = (1, 1, 2)
        else:
            kv_blk = (1, 1, 1)

        q_blk = (_div_q(t, 16), _div_q(t, 64), _div_q(t, 128))
        md_limits = (2048, 6144) if int(n_heads_local) == 64 else (0, 0)
        return DsaPrefillTiles(
            idx_kv_pages_per_block=kv_blk,
            idx_q_per_block=q_blk,
            md_limits=md_limits,
            cost_model=refit_masked_dense_cost_model(cp),
        )
