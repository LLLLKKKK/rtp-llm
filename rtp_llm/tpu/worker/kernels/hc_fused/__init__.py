# -*- coding: utf-8 -*-
"""Fused HyperConnection TPU Pallas kernels for Qwen3.8."""
from __future__ import annotations

from .qwen38_hc import HcWeights, hc_before_fused, hc_combine_fused

__all__ = ["HcWeights", "hc_before_fused", "hc_combine_fused"]
