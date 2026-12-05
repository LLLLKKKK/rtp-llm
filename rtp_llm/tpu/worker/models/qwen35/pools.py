# -*- coding: utf-8 -*-
"""Qwen3.5 SSOT-backed FullAttn KV cache and persistent 1:1 GDN state pools."""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.core.fixed_block_table import FixedBlockTableSSOT, PoolSSOTSpec
from rtp_llm.tpu.worker.models.qwen35.config import Qwen35Config, rpa_kv_cache_shape
from rtp_llm.tpu.worker.models.qwen35.weights import SpmdStageWeights
from rtp_llm.tpu.worker.runtime import kv_pools, spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.weights import spec_bind as w_sb


def _primary_mesh(weights: SpmdStageWeights) -> Any:
    return (
        weights.decode_mesh
        if len(weights.decode_mesh.devices.flat) >= len(weights.prefill_mesh.devices.flat)
        else weights.prefill_mesh
    )


def _same_mesh(a: Any, b: Any) -> bool:
    return a is b or (a is not None and b is not None and str(a.axis_names) == str(b.axis_names) and a == b)


def hasattr_mesh(arr: Any) -> bool:
    return type(arr).__module__.startswith(("jax", "jaxlib")) and type(arr.sharding).__name__ == "NamedSharding"


class FullAttnKvCache(kv_pools.SsotBackedPool):
    """Head-sharded / replicated FullAttn RPA KV pool backed by ``FixedBlockTableSSOT`` (``kv_ranks=1``)."""

    kv_bits: int = 16
    scale_layers: Optional[List[Any]] = None

    def __init__(
        self,
        num_blocks: int,
        page_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        layer_indices: Sequence[int] = (0,),
        *,
        layers: Optional[Sequence[Any]] = None,
        tp_size: int = 1,
        prefill_mesh: Any = None,
        decode_mesh: Any = None,
        primary_mesh: Any = None,
        prefill_spec: Any = None,
        decode_spec: Any = None,
        sharding: Any = None,
        local_shape: Optional[Tuple[int, ...]] = None,
        ssot: Optional[FixedBlockTableSSOT] = None,
        p_max: Optional[int] = None,
        s_max: int = 64,
        t_max: int = 2048,
    ) -> None:
        self.num_blocks = self.num_pages = self.pages_per_rank = int(num_blocks)
        self.page_tokens = self.page_size = int(page_tokens)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.layer_indices = tuple(int(l) for l in layer_indices)
        self.num_layers = len(self.layer_indices)
        self.kv_shards = self.physical_ranks = 1
        self.tp_size = max(1, int(tp_size))
        self.layout = "head_sharded" if self.tp_size > 1 else "replicated"
        self.local_shape = self.shape = tuple(
            int(d)
            for d in (
                local_shape or rpa_kv_cache_shape(self.num_blocks, self.page_tokens, self.num_kv_heads, self.head_dim)
            )
        )
        self.prefill_mesh = prefill_mesh
        self.decode_mesh = decode_mesh
        self.mesh = primary_mesh if primary_mesh is not None else (decode_mesh if decode_mesh is not None else prefill_mesh)
        self.prefill_spec = prefill_spec
        self.decode_spec = decode_spec
        self.sharding = sharding
        self.p_max = max(1, int(p_max) if p_max is not None else self.num_blocks)
        self.ssot = (
            ssot
            if ssot is not None
            else FixedBlockTableSSOT(
                PoolSSOTSpec(
                    tag="full",
                    num_blocks=self.num_blocks,
                    page_tokens=self.page_tokens,
                    p_max=self.p_max,
                    s_max=max(1, int(s_max)),
                    t_max=max(1, int(t_max)),
                    kv_ranks=1,
                )
            )
        )
        self._layers: List[Any] = list(layers) if layers is not None else []
        self._primary_spec = decode_spec if _same_mesh(self.mesh, decode_mesh) else prefill_spec
        self._io_lock = threading.RLock()

    @property
    def layers(self) -> List[Any]:
        return self._layers

    def block_shape(self) -> Tuple[int, ...]:
        return self.local_shape[1:]

    def block_nbytes(self) -> int:
        n = 2
        for d in self.local_shape[1:]:
            n *= int(d)
        return n

    def replace_layer(self, idx: int, arr: Any) -> None:
        li = int(idx)
        arr_mesh = arr.sharding.mesh if hasattr_mesh(arr) else None
        if (
            self.mesh is not None
            and self._primary_spec is not None
            and arr_mesh is not None
            and not _same_mesh(arr_mesh, self.mesh)
        ):
            arr = rt_mesh.zero_copy_mesh_alias(arr, self.mesh, tuple(self._primary_spec))
        self._layers[li] = arr

    def layer_for_mesh(self, idx: int, *, is_prefill: bool) -> Any:
        arr = self._layers[int(idx)]
        mesh, spec = (self.prefill_mesh, self.prefill_spec) if is_prefill else (self.decode_mesh, self.decode_spec)
        if mesh is None or (hasattr_mesh(arr) and _same_mesh(arr.sharding.mesh, mesh)):
            return arr
        return rt_mesh.zero_copy_mesh_alias(arr, mesh, tuple(spec))

    def state_summary(self) -> Dict[str, Any]:
        return {
            "shape": list(self.local_shape),
            "kv_bits": 16,
            "num_blocks": self.num_blocks,
            "page_tokens": self.page_tokens,
            "pages_per_rank": self.pages_per_rank,
            "kv_shards": self.kv_shards,
            "tp_size": self.tp_size,
            "layout": self.layout,
        }


def build_full_attn_kv_cache(
    cfg: Qwen35Config,
    num_blocks: int,
    page_tokens: int,
    layer_indices: Sequence[int],
    weights: SpmdStageWeights,
    *,
    p_max: Optional[int] = None,
    s_max: int = 64,
    t_max: int = 2048,
    ssot: Optional[FixedBlockTableSSOT] = None,
) -> FullAttnKvCache:
    _, _, jnp = w_sb.require_worker_jax()
    from jax.sharding import NamedSharding, PartitionSpec as P

    mc = weights.mode_cfg
    tp = max(1, int(mc.prefill_tp_size), int(mc.decode_tp_size))
    nkv_loc = max(1, cfg.num_key_value_heads // tp) if cfg.num_key_value_heads >= tp else 1
    loc = rpa_kv_cache_shape(num_blocks, page_tokens, nkv_loc, cfg.head_dim)
    pmesh = _primary_mesh(weights)
    tp_a = "tp" if (tp > 1 and "tp" in pmesh.axis_names) else None
    spec = P(None, None, tp_a, None, None)
    arr_spec = () if tp_a is None else tuple(spec)
    sh = NamedSharding(pmesh, P() if tp_a is None else spec)
    layers = [
        rt_mesh.shard_array(
            jnp.zeros((int(num_blocks), loc[1], loc[2] * (tp if tp_a else 1), loc[3], loc[4]), jnp.bfloat16),
            pmesh,
            arr_spec,
        )
        for _ in layer_indices
    ]
    return FullAttnKvCache(
        num_blocks,
        page_tokens,
        cfg.num_key_value_heads,
        cfg.head_dim,
        layer_indices,
        layers=layers,
        tp_size=tp,
        prefill_mesh=weights.prefill_mesh,
        decode_mesh=weights.decode_mesh,
        primary_mesh=pmesh,
        prefill_spec=spec,
        decode_spec=spec,
        sharding=sh,
        local_shape=loc,
        ssot=ssot,
        p_max=p_max,
        s_max=s_max,
        t_max=t_max,
    )


class GdnStatePool(kv_pools.SsotBackedPool):
    """Persistent 1:1 block-indexed GDN ``conv`` & ``recurrent`` device arrays."""

    def __init__(
        self,
        num_slots: int,
        layer_indices: Sequence[int],
        conv: List[Any],
        recurrent: List[Any],
        *,
        tp_size: int = 1,
        primary_mesh: Any = None,
        prefill_mesh: Any = None,
        decode_mesh: Any = None,
        conv_spec: Any = None,
        rec_spec: Any = None,
        ssot: Optional[FixedBlockTableSSOT] = None,
        s_max: int = 64,
        t_max: int = 2048,
    ) -> None:
        self.num_slots = self.num_pages = int(num_slots)
        self.layer_indices = tuple(int(l) for l in layer_indices)
        self.num_layers = len(self.layer_indices)
        self.conv = conv
        self.recurrent = recurrent
        self.tp_size = max(1, int(tp_size))
        self.mesh = primary_mesh
        self.prefill_mesh = prefill_mesh
        self.decode_mesh = decode_mesh
        self.conv_spec = conv_spec
        self.rec_spec = rec_spec
        self.ssot = (
            ssot
            if ssot is not None
            else FixedBlockTableSSOT(
                PoolSSOTSpec(
                    tag="linear",
                    num_blocks=self.num_slots,
                    page_tokens=1,
                    p_max=1,
                    s_max=max(1, int(s_max)),
                    t_max=max(1, int(t_max)),
                    kv_ranks=1,
                )
            )
        )
        self._io_lock = threading.RLock()

    def _for_mesh(self, arr: Any, spec: Any, *, is_prefill: bool) -> Any:
        mesh = self.prefill_mesh if is_prefill else self.decode_mesh
        if mesh is None or (hasattr_mesh(arr) and _same_mesh(arr.sharding.mesh, mesh)):
            return arr
        return rt_mesh.zero_copy_mesh_alias(arr, mesh, tuple(spec))

    def conv_for_mesh(self, idx: int, *, is_prefill: bool) -> Any:
        return self._for_mesh(self.conv[int(idx)], self.conv_spec, is_prefill=is_prefill)

    def rec_for_mesh(self, idx: int, *, is_prefill: bool) -> Any:
        return self._for_mesh(self.recurrent[int(idx)], self.rec_spec, is_prefill=is_prefill)

    def replace_layer_pair(self, idx: int, conv_arr: Any, rec_arr: Any) -> None:
        li = int(idx)
        if (
            self.mesh is not None
            and self.conv_spec is not None
            and hasattr_mesh(conv_arr)
            and not _same_mesh(conv_arr.sharding.mesh, self.mesh)
        ):
            conv_arr = rt_mesh.zero_copy_mesh_alias(conv_arr, self.mesh, tuple(self.conv_spec))
        if (
            self.mesh is not None
            and self.rec_spec is not None
            and hasattr_mesh(rec_arr)
            and not _same_mesh(rec_arr.sharding.mesh, self.mesh)
        ):
            rec_arr = rt_mesh.zero_copy_mesh_alias(rec_arr, self.mesh, tuple(self.rec_spec))
        self.conv[li] = conv_arr
        self.recurrent[li] = rec_arr


def build_gdn_state_pool(
    cfg: Qwen35Config,
    num_slots: int,
    layer_indices: Sequence[int],
    weights: SpmdStageWeights,
    *,
    s_max: int = 64,
    t_max: int = 2048,
    ssot: Optional[FixedBlockTableSSOT] = None,
) -> GdnStatePool:
    _, _, jnp = w_sb.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    mc = weights.mode_cfg
    tp = max(1, int(mc.prefill_tp_size), int(mc.decode_tp_size))
    pmesh = _primary_mesh(weights)
    tp_a = "tp" if (tp > 1 and "tp" in pmesh.axis_names) else None
    c_sp = P() if tp_a is None else P(None, tp_a, None)
    r_sp = P() if tp_a is None else P(None, tp_a, None, None)
    cdim, km1 = cfg.gdn_conv_dim, max(0, cfg.linear_conv_kernel_dim - 1)
    nv, dk, dv = cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    conv = [
        rt_mesh.shard_array(jnp.zeros((int(num_slots), cdim, km1), jnp.float32), pmesh, tuple(c_sp))
        for _ in layer_indices
    ]
    rec = [
        rt_mesh.shard_array(jnp.zeros((int(num_slots), nv, dk, dv), jnp.float32), pmesh, tuple(r_sp))
        for _ in layer_indices
    ]
    return GdnStatePool(
        num_slots,
        layer_indices,
        conv,
        rec,
        tp_size=tp,
        primary_mesh=pmesh,
        prefill_mesh=weights.prefill_mesh,
        decode_mesh=weights.decode_mesh,
        conv_spec=c_sp,
        rec_spec=r_sp,
        ssot=ssot,
        s_max=s_max,
        t_max=t_max,
    )
