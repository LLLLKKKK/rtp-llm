# -*- coding: utf-8 -*-
"""Standalone entry: distributed JAX-layer perf benchmark.

Usage: python rtp_llm/tpu/tests/worker/bench_jax_perf.py --help
"""
from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rtp_llm.tpu.worker.bench.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
