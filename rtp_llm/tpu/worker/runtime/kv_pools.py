# -*- coding: utf-8 -*-
"""Shared KV pool protocols, generic multi-tag pool registry, and COW/zero block ops."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

from rtp_llm.tpu.worker.core.fixed_block_table import next_pow2_bucket, stateless_transport_coords
from .runner_base import require_worker_jax

__all__ = [
    "KvPoolLike",
    "LayerReadyGroup",
    "NULL_SLOT",
    "PoolSpec",
    "SsotBackedPool",
    "TagPoolSpec",
    "WireStaging",
    "cached_jit",
    "copy_spmd_blocks",
    "dtype_itemsize",
    "get_spmd_gather_jit",
    "get_spmd_scatter_jit",
    "norm_block_indices",
    "require_worker_jax",
    "spmd_loc_indices",
    "wire_staging",
    "zero_spmd_blocks",
]

NULL_SLOT = 0
_DTYPE_BYTES: Dict[str, int] = {
    "bool": 1, "int8": 1, "uint8": 1, "fp8": 1, "float8_e4m3fn": 1, "float8_e5m2": 1, "i8": 1, "u8": 1,
    "f16": 2, "fp16": 2, "float16": 2, "bf16": 2, "bfloat16": 2, "int16": 2, "uint16": 2, "i16": 2, "u16": 2,
    "f32": 4, "fp32": 4, "float32": 4, "int32": 4, "uint32": 4, "i32": 4, "u32": 4,
    "f64": 8, "fp64": 8, "float64": 8, "int64": 8, "uint64": 8, "i64": 8, "u64": 8,
}


def dtype_itemsize(dtype_name: Any) -> int:
    key = str(dtype_name).strip().lower()
    if key in _DTYPE_BYTES:
        return _DTYPE_BYTES[key]
    for width, tag in ((8, "64"), (4, "32"), (2, "16"), (1, "8")):
        if tag in key:
            return width
    raise ValueError(f"unsupported dtype {dtype_name!r}")


class LayerReadyGroup:
    """Group of device/host arrays synchronized together via ``block_until_ready()``."""

    def __init__(self, arrays: Sequence[Any]) -> None:
        self.arrays = [a for a in arrays if a is not None]

    def block_until_ready(self) -> None:
        import numpy as np

        for arr in self.arrays:
            if type(arr) is np.ndarray:
                continue
            arr.block_until_ready()


class SsotBackedPool:
    """Marker base for worker KV pools backed by an ``IBlockTableSSOT`` instance."""

    ssot: Optional[Any] = None


@runtime_checkable
class KvPoolLike(Protocol):
    num_layers: int
    num_pages: int
    page_size: int
    layers: List[Any]
    kv_bits: int
    scale_layers: Optional[List[Any]]

    def block_shape(self) -> Tuple[int, ...]: ...
    def block_nbytes(self) -> int: ...
    def replace_layer(self, layer: int, updated: Any) -> None: ...


@dataclass(frozen=True)
class PoolSpec:
    pool: str
    layer: int
    kind: str
    shape: Tuple[int, ...]
    dtype: str = "f32"
    _DTYPE_BYTES: ClassVar[Dict[str, int]] = dict(_DTYPE_BYTES)

    @property
    def key(self) -> Tuple[str, int, str]:
        return (self.pool, int(self.layer), self.kind)

    @property
    def nbytes(self) -> int:
        item_sz = self._DTYPE_BYTES.get(str(self.dtype).lower(), dtype_itemsize(self.dtype))
        return math.prod(int(d) for d in self.shape) * item_sz

    @property
    def block_nbytes(self) -> int:
        if not self.shape:
            return self.nbytes
        item_sz = self._DTYPE_BYTES.get(str(self.dtype).lower(), dtype_itemsize(self.dtype))
        return math.prod(int(d) for d in self.shape[1:]) * item_sz

    def as_dict(self) -> Dict[str, Any]:
        return {
            "pool": self.pool,
            "layer": int(self.layer),
            "kind": self.kind,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "nbytes": self.nbytes,
        }


@dataclass(frozen=True)
class TagPoolSpec:
    tag: str
    num_blocks: int
    layers: Tuple[int, ...]
    specs: Tuple[PoolSpec, ...] = field(default_factory=tuple)
    lifetime: str = "full_history"


def norm_block_indices(values: Any, label: str) -> List[int]:
    if type(values) not in (list, tuple):
        raise ValueError(f"{label} must be a list of integers")
    out: List[int] = []
    for v in values:
        if type(v) in (bool, float):
            raise ValueError(f"{label} must contain integers, got {v!r}")
        try:
            out.append(int(v))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must contain integers, got {v!r}") from exc
    return out


def _validate_copy_args(
    pool: Any,
    source_blocks: Sequence[int],
    target_blocks: Sequence[int],
    layers: Optional[Sequence[int]],
) -> Tuple[List[int], List[int], List[int]]:
    src = norm_block_indices(list(source_blocks), "source_blocks")
    dst = norm_block_indices(list(target_blocks), "target_blocks")
    if len(src) != len(dst) or len(set(dst)) != len(dst):
        raise ValueError("source_blocks and unique target_blocks must have equal lengths")
    sel = list(range(pool.num_layers)) if layers is None else norm_block_indices(list(layers), "layers")
    if not sel or len(set(sel)) != len(sel):
        raise ValueError("layers must be non-empty and unique")
    if any(b < 0 or b >= pool.num_pages for b in src + dst):
        raise ValueError("copy block index is outside the KV pool")
    if any(l < 0 or l >= pool.num_layers for l in sel):
        raise ValueError("copy layer index is outside the KV pool")
    return src, dst, sel


class WireStaging:
    """Thread-local pre-allocated coordinate & payload staging buffers (grow only on watermark)."""

    __slots__ = ("coord_cap", "blocks", "ranks", "slots", "payload_cap", "payload_u8")

    def __init__(self, init_cap: int = 64) -> None:
        self.coord_cap, self.payload_cap = 0, 0
        self.blocks = self.ranks = self.slots = self.payload_u8 = None
        self.ensure_coords(init_cap)

    def ensure_coords(self, need: int) -> None:
        if need <= self.coord_cap:
            return
        import numpy as np

        cap = next_pow2_bucket(max(64, int(need)))
        self.blocks, self.ranks, self.slots = (np.zeros((cap,), dtype=np.int32) for _ in range(3))
        if self.payload_u8 is None:
            self.payload_u8 = np.empty((0,), dtype=np.uint8)
        self.coord_cap = cap

    def payload_view(self, shape: Tuple[int, ...], dt: Any) -> Any:
        import numpy as np

        cnt = int(math.prod(shape))
        need = cnt * int(np.dtype(dt).itemsize)
        if need > self.payload_cap:
            cap = next_pow2_bucket(max(4096, need))
            self.payload_u8, self.payload_cap = np.zeros((cap,), dtype=np.uint8), cap
        return np.frombuffer(self.payload_u8.data, dtype=dt, count=cnt).reshape(shape)


_STAGING_BY_TID: Dict[int, Tuple[WireStaging, WireStaging]] = {}
_SPMD_GATHER_JITS: Dict[Tuple[int, bool], Any] = {}
_SPMD_SCATTER_JITS: Dict[Tuple[int, Any, bool, bool, int, int, bool], Any] = {}
_SPMD_ZERO_JITS: Dict[Tuple[int, Any, bool], Any] = {}


def wire_staging_pair() -> Tuple[WireStaging, WireStaging]:
    tid = threading.get_ident()
    pair = _STAGING_BY_TID.get(tid)
    if pair is None:
        if len(_STAGING_BY_TID) >= 64:
            _STAGING_BY_TID.clear()
        pair = _STAGING_BY_TID[tid] = (WireStaging(), WireStaging())
    return pair


def wire_staging() -> WireStaging:
    return wire_staging_pair()[0]


def cached_jit(cache: Dict[Any, Any], key: Any, builder: Callable[[], Any], *, limit: int = 128) -> Any:
    if (fn := cache.get(key)) is None:
        fn = builder()
        if len(cache) < limit:
            cache[key] = fn
    return fn


def get_spmd_gather_jit(jax_mod: Any, bitcast_u16: bool = False) -> Any:
    return cached_jit(
        _SPMD_GATHER_JITS,
        (id(jax_mod), bool(bitcast_u16)),
        lambda: jax_mod.jit(
            (lambda a, ri, pi: jax_mod.lax.bitcast_convert_type(a[ri, pi], jax_mod.numpy.uint16))
            if bitcast_u16
            else (lambda a, ri, pi: a[ri, pi])
        ),
        limit=32,
    )


def get_spmd_scatter_jit(
    jax_mod: Any,
    sharding: Any,
    *,
    use_drop: bool = True,
    slice_heads: bool = False,
    h0: int = 0,
    lh2: int = 0,
    bitcast_bf16: bool = False,
) -> Any:
    def _build() -> Any:
        def _scatter(a: Any, ri: Any, pi: Any, v: Any) -> Any:
            val = jax_mod.lax.bitcast_convert_type(v, jax_mod.numpy.bfloat16) if bitcast_bf16 else v
            target = a.at[ri, pi, :, h0 : h0 + lh2, :] if slice_heads else a.at[ri, pi]
            return target.set(val, mode="drop") if use_drop else target.set(val)

        return jax_mod.jit(_scatter, donate_argnums=(0,), out_shardings=sharding)

    return cached_jit(
        _SPMD_SCATTER_JITS,
        (id(jax_mod), sharding, bool(use_drop), bool(slice_heads), int(h0), int(lh2), bool(bitcast_bf16)),
        _build,
        limit=64,
    )


def _get_spmd_zero_jit(jax_mod: Any, sharding: Any, use_drop: bool) -> Any:
    return cached_jit(
        _SPMD_ZERO_JITS,
        (id(jax_mod), sharding, bool(use_drop)),
        lambda: jax_mod.jit(
            (lambda a, ri, pi: a.at[ri, pi].set(0, mode="drop")) if use_drop else (lambda a, ri, pi: a.at[ri, pi].set(0)),
            donate_argnums=(0,),
            out_shardings=sharding,
        ),
        limit=64,
    )


def spmd_loc_indices(
    spmd_pool: Any,
    blocks: Sequence[int],
    *,
    pad_to: Optional[int] = None,
    pad_oob: bool = False,
    staging: Optional[WireStaging] = None,
    ssot: Optional[Any] = None,
    coords: Optional[Any] = None,
) -> Tuple[Any, Any, Any]:
    import jax
    import numpy as np
    from . import spmd_mesh

    n = len(blocks)
    cap = int(pad_to) if pad_to is not None else n
    buf = staging if staging is not None else wire_staging()
    buf.ensure_coords(max(1, cap))
    phys_ranks = max(1, int(spmd_pool.physical_ranks)) if SsotBackedPool in type(spmd_pool).__mro__ else 1

    if coords is not None:
        if n > 0:
            np.copyto(buf.ranks[:n], coords.rank_indices[:n], casting="unsafe")
            np.copyto(buf.slots[:n], coords.local_slots[:n], casting="unsafe")
    else:
        eff_ssot = ssot if ssot is not None else (spmd_pool.ssot if SsotBackedPool in type(spmd_pool).__mro__ else None)
        if eff_ssot is not None:
            eff_ssot.resolve_transport_coords_into(
                blocks, buf.blocks, buf.ranks, buf.slots, pad_to=cap, pad_rank=0, pad_slot=0
            )
        else:
            bpr = int(spmd_pool.num_pages) // phys_ranks if phys_ranks > 1 else int(spmd_pool.num_pages)
            stateless_transport_coords(
                "full",
                blocks,
                num_blocks=int(spmd_pool.num_pages),
                kv_ranks=phys_ranks,
                blocks_per_rank=bpr,
                out_blocks=buf.blocks,
                out_ranks=buf.ranks,
                out_slots=buf.slots,
                pad_to=cap,
                pad_rank=0,
                pad_slot=0,
            )

    if cap > n and n > 0:
        if pad_oob:
            oob_r = int(spmd_pool.layers[0].shape[0]) if spmd_pool.layers else phys_ranks
            buf.ranks[n:cap].fill(oob_r)
            buf.slots[n:cap].fill(0)
        else:
            buf.ranks[n:cap].fill(int(buf.ranks[0]))
            buf.slots[n:cap].fill(int(buf.slots[0]))

    rep = jax.sharding.NamedSharding(spmd_pool.mesh, jax.sharding.PartitionSpec())
    return (
        rep,
        spmd_mesh.put_to_target(jax, buf.ranks[:cap], rep),
        spmd_mesh.put_to_target(jax, buf.slots[:cap], rep),
    )


def copy_spmd_blocks(
    spmd_pool: Any,
    source_blocks: Sequence[int],
    target_blocks: Sequence[int],
    layers: Optional[Sequence[int]] = None,
    *,
    ssot: Optional[Any] = None,
) -> Dict[str, Any]:
    import jax

    sources, targets, selected = _validate_copy_args(spmd_pool, source_blocks, target_blocks, layers)
    if not sources:
        return {"copied_blocks": 0, "completed": True}
    n = len(sources)
    sample = spmd_pool.layers[selected[0]]
    is_real_jax = type(sample).__module__.startswith(("jax", "jaxlib"))
    cap = next_pow2_bucket(n) if is_real_jax else n
    src_buf, dst_buf = wire_staging_pair()
    _, sr, sp = spmd_loc_indices(spmd_pool, sources, pad_to=cap, pad_oob=False, staging=src_buf, ssot=ssot)
    _, dr, dp = spmd_loc_indices(spmd_pool, targets, pad_to=cap, pad_oob=is_real_jax, staging=dst_buf, ssot=ssot)
    gather = get_spmd_gather_jit(jax)
    scatter = get_spmd_scatter_jit(jax, spmd_pool.sharding, use_drop=is_real_jax)
    snaps = [gather(spmd_pool.layers[lyr], sr, sp) for lyr in selected]
    jax.block_until_ready(snaps)
    updated = [scatter(spmd_pool.layers[lyr], dr, dp, snap) for lyr, snap in zip(selected, snaps)]
    jax.block_until_ready(updated)
    for lyr, val in zip(selected, updated):
        spmd_pool.replace_layer(lyr, val)
    return {"copied_blocks": len(sources), "completed": True}


def zero_spmd_blocks(spmd_pool: Any, block_ids: Sequence[int], *, ssot: Optional[Any] = None) -> None:
    import jax

    ids = norm_block_indices(list(block_ids), "block_ids")
    if not ids:
        return
    sample = spmd_pool.layers[0] if spmd_pool.layers else None
    is_real_jax = sample is not None and type(sample).__module__.startswith(("jax", "jaxlib"))
    cap = next_pow2_bucket(len(ids)) if is_real_jax else len(ids)
    _, r_i, p_i = spmd_loc_indices(spmd_pool, ids, pad_to=cap, pad_oob=is_real_jax, staging=wire_staging(), ssot=ssot)
    zfn = _get_spmd_zero_jit(jax, spmd_pool.sharding, is_real_jax)
    updated = [zfn(spmd_pool.layers[lyr], r_i, p_i) for lyr in range(spmd_pool.num_layers)]
    jax.block_until_ready(updated)
    spmd_pool.replace_all(updated)
