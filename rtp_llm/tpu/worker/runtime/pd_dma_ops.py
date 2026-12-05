# -*- coding: utf-8 -*-
"""Zero-repack DMA slice planning, layout inspection, and pre-warmed bucketed gather/scatter ops (L3)."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from rtp_llm.tpu import protocol
from . import spmd_mesh
from .kv_pools import dtype_itemsize

DMA_BUCKETS: Tuple[int, ...] = (1, 4, 16, 64, 128)
_MAX_BUCKET = DMA_BUCKETS[-1]
_CACHE_CAP = 512
_SLICE_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GATHER_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_SCATTER_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}


def pick_dma_bucket(count: int) -> int:
    n = int(count)
    if n <= 0 or n > _MAX_BUCKET:
        raise ValueError(f"DMA bucket count must be in [1, {_MAX_BUCKET}], got {count}")
    return next(b for b in DMA_BUCKETS if n <= b)


def decompose_run_into_buckets(length: int) -> Tuple[int, ...]:
    rem = int(length)
    if rem <= 0:
        raise ValueError(f"run length must be positive, got {length}")
    out: List[int] = []
    for b in reversed(DMA_BUCKETS):
        q, rem = divmod(rem, b)
        out.extend([b] * q)
    return tuple(out)


def coalesce_slot_runs(slots: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    """Coalesce an ordered sequence of slot IDs into maximal contiguous (start, length) runs."""
    if not slots:
        return ()
    runs: List[Tuple[int, int]] = []
    start = prev = int(slots[0])
    for raw in slots[1:]:
        cur = int(raw)
        if cur != prev + 1:
            runs.append((start, prev - start + 1))
            start = cur
        prev = cur
    runs.append((start, prev - start + 1))
    return tuple(runs)


def _layout_is_axis0_major(lay: Any) -> Optional[bool]:
    if lay is None:
        return None
    if "_xla_layout" in dir(lay):
        try:
            mtm = lay._xla_layout().minor_to_major()
            return int(mtm[-1]) == 0 if mtm else None
        except Exception:  # noqa: BLE001
            pass
    if "major_to_minor" in dir(lay) and type(lay.major_to_minor) in (list, tuple) and lay.major_to_minor:
        return int(lay.major_to_minor[0]) == 0
    if "minor_to_major" in dir(lay) and type(lay.minor_to_major) in (list, tuple) and lay.minor_to_major:
        return int(lay.minor_to_major[-1]) == 0
    txt = str(lay).strip()
    if txt.startswith("{"):
        parts = [p.strip() for p in txt[1:].split(":", 1)[0].split("}", 1)[0].split(",") if p.strip()]
        if parts and parts[-1].isdigit():
            return int(parts[-1]) == 0
    return None


def _first_shard_data(arr: Any) -> Any:
    shards = arr.addressable_shards if "addressable_shards" in dir(arr) else None
    return shards[0].data if shards else arr


def pjrt_layout_str(arr: Any) -> str:
    sh = _first_shard_data(arr)
    if "_pjrt_layout" in dir(sh):
        try:
            if (pj := sh._pjrt_layout) is not None:
                return str(pj)
        except Exception:  # noqa: BLE001
            pass
    if "format" in dir(arr):
        try:
            if (fmt := arr.format) is not None and "layout" in dir(fmt) and fmt.layout is not None:
                return str(fmt.layout)
        except Exception:  # noqa: BLE001
            pass
    return ""


def is_axis0_most_major(arr: Any) -> bool:
    """Return True if axis 0 is most-major in XLA/PJRT layout (or layout metadata absent)."""
    if type(arr) is np.ndarray:
        return bool(arr.flags["C_CONTIGUOUS"])
    if "format" in dir(arr):
        try:
            fmt = arr.format
            lay = fmt.layout if (fmt is not None and "layout" in dir(fmt)) else None
            if (res := _layout_is_axis0_major(lay)) is not None and not res:
                return False
        except Exception:  # noqa: BLE001
            pass
    sh = _first_shard_data(arr)
    if "_pjrt_layout" in dir(sh):
        try:
            if (res := _layout_is_axis0_major(sh._pjrt_layout)) is not None:
                return res
        except Exception:  # noqa: BLE001
            pass
    return True


def shard_shape_of(arr: Any) -> Tuple[int, ...]:
    return tuple(int(d) for d in _first_shard_data(arr).shape)


def shard_device_bytes_of(sh: Any) -> int:
    if "on_device_size_in_bytes" in dir(sh):
        return int(sh.on_device_size_in_bytes())
    if "nbytes" in dir(sh):
        return int(sh.nbytes)
    return math.prod(int(d) for d in sh.shape) * dtype_itemsize(sh.dtype)


def shard_slot_bytes_of(arr: Any) -> int:
    sh = _first_shard_data(arr)
    return shard_device_bytes_of(sh) // max(1, int(sh.shape[0]))


def extract_sharding_info(arr: Any) -> Tuple[Tuple[str, ...], Tuple[int, ...], Tuple[Optional[str], ...], int, int]:
    """Return (mesh_axes, mesh_shape, pspec, axis0_shards, tp_shards)."""
    sh = arr.sharding if (type(arr) is not np.ndarray and "sharding" in dir(arr)) else None
    if sh is None or not spmd_mesh._is_named_sharding(sh):
        return (), (), (), 1, 1
    mesh = sh.mesh
    axes = tuple(str(a) for a in mesh.axis_names)
    mshape = tuple(int(mesh.shape[a]) for a in axes)
    pspec = tuple(None if x is None else str(x) for x in sh.spec)
    ax0 = pspec[0] if pspec else None
    a0_shards = int(mesh.shape[ax0]) if (ax0 is not None and ax0 in mesh.shape) else 1
    tp_shards = int(mesh.shape["tp"]) if ("tp" in pspec and "tp" in mesh.shape) else 1
    return axes, mshape, pspec, max(1, a0_shards), max(1, tp_shards)


def build_tag_contract(
    tag: str,
    arrays_by_layer: Mapping[int, Sequence[Any]],
    *,
    num_blocks: int,
    page_size: int,
    tp_size: int = 1,
    tp_rank: int = 0,
    layout_tag: str = "",
    host_only: bool = False,
    dma_eligible: bool = True,
) -> protocol.DmaTagContract:
    """Inspect a tag's device arrays across layers and build a self-describing L0 DmaTagContract."""
    if host_only or not arrays_by_layer:
        return protocol.DmaTagContract(
            tag=str(tag), num_layers=len(arrays_by_layer), num_blocks=int(num_blocks), page_size=int(page_size),
            dtype="bytes", tp_size=int(tp_size), tp_rank=int(tp_rank), dma_eligible=False,
            host_only=bool(host_only), layout_tag=str(layout_tag),
        )
    arrs = tuple(arrays_by_layer[min(int(l) for l in arrays_by_layer)])
    axes, mshape, pspec, a0_shards, sh_tp = extract_sharding_info(arrs[0])
    arr_dtypes = tuple(str(a.dtype) for a in arrs)
    arr_sbytes = tuple(shard_slot_bytes_of(a) for a in arrs)
    arr_sshapes = tuple(shard_shape_of(a)[1:] for a in arrs)
    arr_layouts = tuple(pjrt_layout_str(a) for a in arrs)
    major_ok = all(is_axis0_most_major(a) for a in arrs)
    return protocol.DmaTagContract(
        tag=str(tag), num_layers=len(arrays_by_layer), num_blocks=int(num_blocks), page_size=int(page_size),
        block_shape=tuple(int(d) for d in arrs[0].shape[1:]), shard_block_shape=arr_sshapes[0],
        dtype=arr_dtypes[0], shard_slot_bytes=sum(arr_sbytes), mesh_axes=axes, mesh_shape=mshape, pspec=pspec,
        axis0_shards=a0_shards, tp_size=max(int(tp_size), sh_tp), tp_rank=int(tp_rank),
        axis0_most_major=major_ok, dma_eligible=bool(dma_eligible), host_only=False,
        layout_tag=str(layout_tag), array_dtypes=arr_dtypes, array_shard_slot_bytes=arr_sbytes,
        array_shard_shapes=arr_sshapes, array_pjrt_layouts=arr_layouts,
    )


def contracts_compatible(src: protocol.DmaTagContract, dst: protocol.DmaTagContract) -> Tuple[bool, str]:
    return src.compatible_with(dst)


def _sharding_cache_key(sh: Any) -> Any:
    if sh is None:
        return None
    if spmd_mesh._is_named_sharding(sh):
        return ("named", sh.mesh.axis_names, tuple(int(d.id) for d in sh.mesh.devices.flat), tuple(sh.spec))
    if "device_set" in dir(sh):
        return ("single", tuple(sorted(int(d.id) for d in sh.device_set)))
    return ("obj", id(sh))


def _array_out_sharding_for_gather(jax_mod: Any, arr: Any) -> Any:
    sh = arr.sharding if "sharding" in dir(arr) else None
    if sh is not None and spmd_mesh._is_named_sharding(sh):
        pspec = tuple(sh.spec)
        if pspec and pspec[0] is not None:
            return jax_mod.sharding.NamedSharding(sh.mesh, jax_mod.sharding.PartitionSpec(None, *pspec[1:]))
    return sh


def _put_indices(jax_mod: Any, arr: Any, idx_np: np.ndarray) -> Any:
    sh = arr.sharding if "sharding" in dir(arr) else None
    if sh is None:
        return jax_mod.device_put(idx_np)
    if spmd_mesh._is_named_sharding(sh):
        rep_sh = jax_mod.sharding.NamedSharding(sh.mesh, jax_mod.sharding.PartitionSpec())
        return spmd_mesh.put_host_array_to_global_sharding(jax_mod, idx_np, idx_np.shape, rep_sh)
    devs = list(sh.device_set) if "device_set" in dir(sh) else []
    return jax_mod.device_put(idx_np, devs[0]) if devs else jax_mod.device_put(idx_np)


def _cached_jit(cache: Dict[Tuple[Any, ...], Any], key: Tuple[Any, ...], build: Callable[[], Any]) -> Any:
    fn = cache.get(key)
    if fn is None:
        fn = build()
        if len(cache) < _CACHE_CAP:
            cache[key] = fn
    return fn


def _padded_bucket_idx(slot_indices: Sequence[int], cap: int) -> Tuple[np.ndarray, int]:
    bucket = pick_dma_bucket(len(slot_indices))
    idx_np = np.full((bucket,), cap, dtype=np.int32)
    idx_np[: len(slot_indices)] = [int(s) for s in slot_indices]
    return idx_np, bucket


def slice_contiguous_bucket(jax_mod: Any, arr: Any, start_idx: int, length: int) -> Any:
    """Zero-repack bucketed dynamic slice along axis 0 for static length in DMA_BUCKETS."""
    n_len = int(length)
    if n_len not in DMA_BUCKETS:
        raise ValueError(f"slice_contiguous_bucket requires length in {DMA_BUCKETS}, got {length}")
    out_sh = _array_out_sharding_for_gather(jax_mod, arr)
    key = (id(jax_mod), tuple(int(d) for d in arr.shape), str(arr.dtype), _sharding_cache_key(out_sh), n_len)
    fn = _cached_jit(
        _SLICE_JIT_CACHE,
        key,
        lambda: jax_mod.jit(lambda a, s, _l=n_len: jax_mod.lax.dynamic_slice_in_dim(a, s, _l, axis=0), out_shardings=out_sh),
    )
    return fn(arr, _put_indices(jax_mod, arr, np.asarray(int(start_idx), dtype=np.int32)))


def gather_bucketed_slots(jax_mod: Any, arr: Any, slot_indices: Sequence[int]) -> Tuple[Any, int, int]:
    """Gather up to 128 slots into a pre-warmed bucketed buffer with OOB sentinel padding."""
    idx_np, bucket = _padded_bucket_idx(slot_indices, int(arr.shape[0]))
    out_sh = _array_out_sharding_for_gather(jax_mod, arr)
    key = (id(jax_mod), tuple(int(d) for d in arr.shape), str(arr.dtype), _sharding_cache_key(out_sh), bucket)
    fn = _cached_jit(_GATHER_JIT_CACHE, key, lambda: jax_mod.jit(lambda a, ix: a.at[ix].get(mode="drop", fill_value=0), out_shardings=out_sh))
    return fn(arr, _put_indices(jax_mod, arr, idx_np)), len(slot_indices), bucket


def scatter_bucketed_slots(
    jax_mod: Any, arr: Any, slot_indices: Sequence[int], values: Any, *, donate: bool = True
) -> Any:
    """Donated shard-local scatter into `arr` padded to DMA_BUCKETS with OOB sentinel drop."""
    idx_np, bucket = _padded_bucket_idx(slot_indices, int(arr.shape[0]))
    sh = arr.sharding if "sharding" in dir(arr) else None
    key = (id(jax_mod), tuple(int(d) for d in arr.shape), str(arr.dtype), _sharding_cache_key(sh), bucket, bool(donate))
    fn = _cached_jit(
        _SCATTER_JIT_CACHE,
        key,
        lambda: jax_mod.jit(lambda a, ix, v: a.at[ix].set(v, mode="drop"), donate_argnums=(0,) if donate else (), out_shardings=sh),
    )
    return fn(arr, _put_indices(jax_mod, arr, idx_np), values)


def prewarm_dma_jits(
    jax_mod: Any,
    sample_arrays: Sequence[Any],
    *,
    buckets: Sequence[int] = DMA_BUCKETS,
    include_shards: bool = True,
    donate_scatter: bool = True,
) -> Dict[int, Any]:
    """Pre-compile bucketed slice/gather/scatter executables using all-OOB sentinel indices."""
    updated: Dict[int, Any] = {}
    targets: List[Tuple[int, Any]] = []
    for arr in sample_arrays:
        if arr is None or type(arr) is np.ndarray:
            continue
        targets.append((id(arr), arr))
        if include_shards and "addressable_shards" in dir(arr) and len(arr.addressable_shards) > 1:
            targets.extend((id(sh.data), sh.data) for sh in arr.addressable_shards)
    for orig_id, target in targets:
        sh = target.sharding if "sharding" in dir(target) else None
        cur = jax_mod.jit(lambda x: jax_mod.numpy.zeros_like(x), out_shardings=sh)(target)
        cap = int(cur.shape[0])
        for bi in (int(b) for b in buckets):
            if bi <= cap:
                _ = slice_contiguous_bucket(jax_mod, cur, 0, bi)
            oob = [cap] * bi
            buf, _, _ = gather_bucketed_slots(jax_mod, cur, oob)
            cur = scatter_bucketed_slots(jax_mod, cur, oob, buf, donate=donate_scatter)
        updated[orig_id] = cur
    return updated


def slot_to_rank_local(slot: int, ppr: int, axis0_shards: int) -> Tuple[int, int]:
    return (0, int(slot)) if axis0_shards <= 1 else (int(slot) // int(ppr), int(slot) % int(ppr))


def _axis0_rank_shards(arr: Any, rank: int, axis0_shards: int) -> List[Any]:
    shards = list(arr.addressable_shards) if "addressable_shards" in dir(arr) else []
    if not shards:
        return []
    if axis0_shards > 1:
        ppr = max(1, int(arr.shape[0]) // int(axis0_shards))
        shards = [s for s in shards if s.index and type(s.index[0]) is slice and ((int(s.index[0].start or 0) // ppr) == int(rank))]
    shards.sort(key=lambda s: tuple((int(ix.start or 0) if type(ix) is slice else 0) for ix in s.index))
    return shards


def shards_for_axis0_rank(arr: Any, rank: int, axis0_shards: int = 1) -> List[Any]:
    matched = _axis0_rank_shards(arr, rank, axis0_shards)
    return [s.data for s in matched] if matched else [arr]


def replace_axis0_rank_shards(
    jax_mod: Any, arr: Any, rank: int, axis0_shards: int, new_shard_datas: Sequence[Any]
) -> Any:
    if axis0_shards <= 1 or "addressable_shards" not in dir(arr):
        return new_shard_datas[0]
    by_dev = {int(s.device.id): s.data for s in arr.addressable_shards}
    for s, new_d in zip(_axis0_rank_shards(arr, rank, axis0_shards), new_shard_datas):
        by_dev[int(s.device.id)] = new_d
    sh = arr.sharding
    return jax_mod.make_array_from_single_device_arrays(arr.shape, sh, [by_dev[int(d.id)] for d in sh.addressable_devices])


def plan_staged_chunks(
    slots: Sequence[int], ppr: int, axis0_shards: int
) -> List[Tuple[int, int, int, Tuple[int, ...], int]]:
    """Group slots into rank-local runs and return (is_bucket, r_src, valid_len, locs, staged_len)."""
    if not slots:
        return []
    runs: List[Tuple[int, List[int]]] = []
    r0, l0 = slot_to_rank_local(int(slots[0]), ppr, axis0_shards)
    cur = [l0]
    for s in slots[1:]:
        rs, ls = slot_to_rank_local(int(s), ppr, axis0_shards)
        if rs == r0 and ls == cur[-1] + 1:
            cur.append(ls)
        else:
            runs.append((r0, cur))
            r0, cur = rs, [ls]
    runs.append((r0, cur))
    chunks: List[Tuple[int, int, int, Tuple[int, ...], int]] = []
    for rs, slocs in runs:
        parts = decompose_run_into_buckets(len(slocs))
        if len(parts) <= 4:
            pos = 0
            for b in parts:
                chunks.append((0, rs, b, tuple(slocs[pos : pos + b]), b))
                pos += b
        else:
            for pos in range(0, len(slocs), _MAX_BUCKET):
                sub = tuple(slocs[pos : pos + _MAX_BUCKET])
                chunks.append((1, rs, len(sub), sub, pick_dma_bucket(len(sub))))
    return chunks


__all__ = [
    "DMA_BUCKETS", "build_tag_contract", "coalesce_slot_runs", "contracts_compatible",
    "decompose_run_into_buckets", "extract_sharding_info", "gather_bucketed_slots", "is_axis0_most_major",
    "pick_dma_bucket", "pjrt_layout_str", "plan_staged_chunks", "prewarm_dma_jits", "replace_axis0_rank_shards",
    "scatter_bucketed_slots", "shard_device_bytes_of", "shard_shape_of", "shard_slot_bytes_of", "shards_for_axis0_rank",
    "slice_contiguous_bucket", "slot_to_rank_local",
]
