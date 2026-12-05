# -*- coding: utf-8 -*-
"""Deferred async future wrappers for GLM-5.3 SPMD forward steps."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from rtp_llm.tpu.worker.runtime import async_chain, bf16_wire, runner_base

__all__ = [
    "_Glm53AsyncFuture",
    "_Glm53SampledAsyncFuture",
    "_expand_last_u16",
    "_hidden_only_device_get",
]


def _expand_last_u16(h_u16: Any, lt_idx: Optional[Sequence[int]], total_tokens: int) -> Any:
    if lt_idx and int(total_tokens) > (n_lt := len(lt_idx)) and int(h_u16.shape[0]) == n_lt:
        import numpy as np

        exp = np.zeros((int(total_tokens), int(h_u16.shape[1])), np.uint16)
        exp[np.asarray(lt_idx, np.int64)] = h_u16
        return exp
    return h_u16


def _hidden_only_device_get(fut: Any, lt_idx: Optional[Sequence[int]]) -> Any:
    with fut._lock:
        if fut._cached_hidden is not None:
            return fut._cached_hidden
    host_h = bf16_wire.as_bf16_u16(fut._hidden_fut.device_get())
    if lt_idx and int(host_h.shape[0]) > len(lt_idx):
        host_h = host_h[: len(lt_idx)]
    with fut._lock:
        fut._cached_hidden = host_h
        return host_h


class _Glm53AsyncFuture(async_chain.MultiTensorFuture):
    """Defers finite-probe read to async fetch so submit/dispatch performs 0 host syncs."""

    def __init__(
        self,
        hidden: Any,
        aux: Any,
        probe: Any,
        *,
        skip_aux_wire: bool = False,
        lt_idx: Optional[Sequence[int]] = None,
        total_tokens: int = 0,
    ) -> None:
        super().__init__(hidden, aux)
        self._probe, self._skip_aux_wire = probe, bool(skip_aux_wire)
        self._lt_idx, self._total_tokens = (list(lt_idx) if lt_idx else None), int(total_tokens)

    def aux_wire(self, total_tokens: int) -> Any:
        return None if self._skip_aux_wire else super().aux_wire(total_tokens)

    def device_get(self) -> Any:
        import numpy as np

        raw_h = _hidden_only_device_get(self, self._lt_idx) if self._skip_aux_wire else super().device_get()
        h_u16 = _expand_last_u16(raw_h, self._lt_idx, self._total_tokens) if self._skip_aux_wire else raw_h
        if self._probe is not None and not bool(np.asarray(async_chain.async_d2h_get(self._probe)).all()):
            raise ValueError("Non-finite hidden_states produced in Glm53SpmdTrunkController")
        return h_u16


class _Glm53SampledAsyncFuture(runner_base.SampledOutputFuture):
    """SampledOutputFuture preserving deferred finite-probe check on fetch."""

    def __init__(
        self,
        hidden: Any,
        aux: Any = None,
        *,
        probe: Any = None,
        lt_idx: Optional[Sequence[int]] = None,
        total_tokens: int = 0,
        **kw: Any,
    ) -> None:
        super().__init__(hidden, aux, **kw)
        self._probe, self._probe_ok = probe, False
        self._lt_idx, self._total_tokens = (list(lt_idx) if lt_idx else None), int(total_tokens)

    def _check_probe(self) -> None:
        if self._probe is not None and not self._probe_ok:
            import numpy as np

            if not bool(np.asarray(async_chain.async_d2h_get(self._probe)).all()):
                raise ValueError("Non-finite hidden_states produced in Glm53SpmdTrunkController")
            self._probe_ok = True

    def device_get(self) -> Any:
        h_u16 = _hidden_only_device_get(self, self._lt_idx) if self._skip_aux_wire else super().device_get()
        if self._skip_aux_wire and self._lt_idx:
            h_u16 = _expand_last_u16(h_u16, self._lt_idx, self._total_tokens)
        self._check_probe()
        return h_u16

    def extra_keys(self) -> Dict[str, Any]:
        self._check_probe()
        return super().extra_keys()
