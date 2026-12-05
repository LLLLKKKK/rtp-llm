# -*- coding: utf-8 -*-
"""Axis-0 sharded KV/state pools, zero-copy mesh aliasing, and on-device RS gather/scatter."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.runtime import pd_wire, spmd_mesh

from .batch_types import _np

_STAGED_SCATTER_JITS: Dict[Any, Any] = {}


@dataclass(frozen=True)
class ShardedPoolSpec:
    """Geometry & sharding specification for Qwen3.8 axis-0 sharded pools."""

    pool_axis: Optional[str]
    num_shards: int
    kv_num_blocks: int
    state_slots: int
    ple_conv_slots: int
    page_tokens: int

    def __post_init__(self) -> None:
        for name, val in (
            ("num_shards", self.num_shards),
            ("kv_num_blocks", self.kv_num_blocks),
            ("state_slots", self.state_slots),
            ("ple_conv_slots", self.ple_conv_slots),
            ("page_tokens", self.page_tokens),
        ):
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} must be int >= 1, got {val!r}")
        if self.pool_axis is not None and self.num_shards > 1:
            if self.kv_num_blocks % self.num_shards != 0:
                raise ValueError(
                    f"kv_num_blocks={self.kv_num_blocks} must be divisible by num_shards={self.num_shards}"
                )
            if self.state_slots % self.num_shards != 0:
                raise ValueError(
                    f"state_slots={self.state_slots} must be divisible by num_shards={self.num_shards}"
                )

    def slot_meta(self) -> "ShardedSlotMeta":
        return ShardedSlotMeta(
            slots_per_rank=self.state_slots // self.num_shards,
            blocks_per_rank=self.kv_num_blocks // self.num_shards,
        )


@dataclass(frozen=True)
class PoolShardingSpec:
    """Per-layer pool shape, partition spec, and dtype metadata."""

    kind: str
    layer: int
    global_shape: Tuple[int, ...]
    partition_spec: Tuple[Optional[str], ...]
    dtype_name: str


@dataclass(frozen=True)
class DevicePoolView:
    """View of an on-device pool array along with its sharding metadata."""

    spec: PoolShardingSpec
    sharded_array: Any
    is_aliased: bool


class ShardedSlotMeta(NamedTuple):
    """JAX PyTree helper passed inside shard_map for axis-0 sharded pools."""

    slots_per_rank: int
    blocks_per_rank: int


def pool_partition_spec(P: Any, pool_axis: Optional[str]) -> Any:
    """Return ``P(pool_axis)`` when sharded or ``P()`` when replicated."""
    return P(pool_axis) if pool_axis else P()


def alias_pool_on_mesh(jax_mod: Any, arr: Any, mesh: Any, pool_axis: Optional[str]) -> Any:
    """Zero-copy rewrap ``arr`` onto ``mesh`` with ``P(pool_axis)`` or ``P()``."""
    del jax_mod
    if mesh is None:
        return arr
    spec_tuple: Tuple[Any, ...] = (pool_axis,) if pool_axis else ()
    return spmd_mesh.zero_copy_mesh_alias(arr, mesh, spec_tuple)


def sharded_slot_read(
    jnp: Any,
    lax: Any,
    pool_shard: Any,
    slot_i32: Any,
    rank_i32: Any,
    meta: ShardedSlotMeta,
    axis_name: Optional[str],
) -> Any:
    """Read global slot(s) from an axis-0 sharded ``pool_shard`` via owner-masked ``lax.psum``."""
    sl = jnp.asarray(slot_i32, jnp.int32)
    n_loc = max(1, int(pool_shard.shape[0]))
    if not axis_name:
        return pool_shard[jnp.clip(sl, 0, n_loc - 1)]
    spr = jnp.int32(max(1, int(meta.slots_per_rank)))
    rk = jnp.asarray(rank_i32, jnp.int32)
    owner = sl // spr
    loc_sl = jnp.clip(sl - owner * spr, 0, n_loc - 1)
    raw = pool_shard[loc_sl]
    is_own = rk == owner
    mask = is_own if raw.ndim == 0 else is_own.reshape(is_own.shape + (1,) * (raw.ndim - is_own.ndim))
    masked = jnp.where(mask, raw, jnp.zeros_like(raw))
    if str(masked.dtype) == "float8_e4m3fn":
        return lax.psum(masked.astype(jnp.float32), axis_name).astype(raw.dtype)
    return lax.psum(masked, axis_name)


def sharded_slot_write(
    jnp: Any,
    pool_shard: Any,
    val: Any,
    slot_i32: Any,
    rank_i32: Any,
    meta: ShardedSlotMeta,
) -> Any:
    """Write global slot(s) into local ``pool_shard`` using positive-OOB ``mode='drop'``."""
    sl = jnp.asarray(slot_i32, jnp.int32)
    rk = jnp.asarray(rank_i32, jnp.int32)
    spr = jnp.int32(max(1, int(meta.slots_per_rank)))
    owner = sl // spr
    loc_sl = sl - owner * spr
    oob = jnp.int32(pool_shard.shape[0])
    w_idx = jnp.where(rk == owner, loc_sl, oob)
    return pool_shard.at[w_idx].set(jnp.asarray(val, pool_shard.dtype), mode="drop")


def local_page_rows(
    jnp: Any,
    global_rows: Any,
    page_tokens: int,
    rank_i32: Any,
    meta: ShardedSlotMeta,
) -> Any:
    """Map global flattened page-row indices to rank-local rows (OOB ``rank_span`` for drop)."""
    span = int(meta.blocks_per_rank) * int(page_tokens)
    rank_span = jnp.int32(span)
    rank_base = jnp.asarray(rank_i32, jnp.int32) * rank_span
    loc = jnp.asarray(global_rows, jnp.int32) - rank_base
    ok = (loc >= jnp.int32(0)) & (loc < rank_span)
    return jnp.where(ok, loc, rank_span)


def verify_donated_alias_bytes(compiled_exe: Any, expected_shard_bytes: int) -> None:
    """Assert compiled XLA executable aliases at least ``expected_shard_bytes``."""
    ma = compiled_exe.memory_analysis()
    alias_bytes = int(ma.alias_size_in_bytes)
    if alias_bytes < int(expected_shard_bytes):
        raise RuntimeError(
            f"XLA donated alias mismatch: alias_size_in_bytes={alias_bytes} < expected={int(expected_shard_bytes)}"
        )


def batch_scatter_staged_groups(
    jax_mod: Any,
    group_entries: Sequence[Tuple[Any, Sequence[Tuple[Dict[Any, Any], Any]]]],
    coord: Tuple[int, ...],
) -> bool:
    """Place <= 4 stacked group arrays on device and scatter into store/stacked via 1 donated JIT."""
    if not group_entries:
        return False
    np = _np()
    first_tbl, first_key = group_entries[0][1][0]
    first_arr = first_tbl[first_key]
    if type(first_arr) is np.ndarray:
        for payload_np, targets in group_entries:
            for pos, (tbl, key) in enumerate(targets):
                arr = tbl[key]
                if len(coord) == 1:
                    arr[coord[0]] = np.asarray(payload_np[pos], dtype=arr.dtype)
                else:
                    arr[coord[0], coord[1]] = np.asarray(payload_np[pos], dtype=arr.dtype)
        return True
    if jax_mod is None:
        import jax as jax_mod
    jnp = jax_mod.numpy
    flat_targets: List[Tuple[int, int, Dict[Any, Any], Any]] = []
    dev_payloads: List[Any] = []
    for g_idx, (payload_np, targets) in enumerate(group_entries):
        dev_payloads.append(spmd_mesh.put_replicated_for_array(jax_mod, first_arr, np.asarray(payload_np)))
        for l_pos, (tbl, key) in enumerate(targets):
            flat_targets.append((g_idx, l_pos, tbl, key))
    sh_list = [pd_wire.arr_sharding(tbl[key]) for _, _, tbl, key in flat_targets]
    meshes = {pd_wire.sharding_mesh(sh) for sh in sh_list}
    same_mesh = (len(meshes) == 1 and next(iter(meshes)) is not None) or len({id(s) for s in sh_list}) == 1
    if same_mesh:
        groups_to_run: List[List[Tuple[int, int, Dict[Any, Any], Any, Any]]] = [
            [(g_i, l_p, tbl, key, sh) for (g_i, l_p, tbl, key), sh in zip(flat_targets, sh_list)]
        ]
    else:
        by_sh: Dict[Any, List[Tuple[int, int, Dict[Any, Any], Any, Any]]] = {}
        for (g_i, l_p, tbl, key), sh in zip(flat_targets, sh_list):
            by_sh.setdefault(sh, []).append((g_i, l_p, tbl, key, sh))
        groups_to_run = list(by_sh.values())

    is_stacked = len(coord) == 2
    for grp in groups_to_run:
        n_t = len(grp)
        t_arrs = tuple(tbl[key] for _, _, tbl, key, _ in grp)
        out_shs = tuple(sh for _, _, _, _, sh in grp)
        grp_sh0 = out_shs[0]
        pays_g = dev_payloads if same_mesh else [
            (p if pd_wire.arr_sharding(p) == grp_sh0 else jax_mod.device_put(p, grp_sh0)) for p in dev_payloads
        ]
        spec_meta = tuple((g_i, l_p, tuple(int(d) for d in a.shape), str(a.dtype)) for (g_i, l_p, _, _, _), a in zip(grp, t_arrs))
        p_meta = tuple((tuple(int(d) for d in p.shape), str(p.dtype)) for p in pays_g)
        ck = (id(jax_mod), is_stacked, spec_meta, p_meta, out_shs)
        fn = _STAGED_SCATTER_JITS[ck] if ck in _STAGED_SCATTER_JITS else None
        if fn is None:
            g_pos = tuple((g_i, l_p) for g_i, l_p, _, _, _ in grp)

            def _scatter_body(*args: Any) -> Tuple[Any, ...]:
                pools_in = args[:n_t]
                pays = args[n_t : n_t + len(pays_g)]
                c_args = args[n_t + len(pays_g) :]
                if is_stacked:
                    rk_i, j_i = c_args[0], c_args[1]
                    return tuple(
                        p_a.at[rk_i, j_i].set(pays[gi][lp].astype(p_a.dtype))
                        for p_a, (gi, lp) in zip(pools_in, g_pos)
                    )
                sl_i = c_args[0]
                return tuple(
                    p_a.at[sl_i].set(pays[gi][lp].astype(p_a.dtype))
                    for p_a, (gi, lp) in zip(pools_in, g_pos)
                )

            jit_kw: Dict[str, Any] = {"donate_argnums": tuple(range(n_t))}
            if all(s is not None for s in out_shs):
                jit_kw["out_shardings"] = out_shs
            fn = jax_mod.jit(_scatter_body, **jit_kw)
            if len(_STAGED_SCATTER_JITS) < 64:
                _STAGED_SCATTER_JITS[ck] = fn
        dyn_c = (int(coord[0]), int(coord[1])) if is_stacked else (int(coord[0]),)
        updated = fn(*t_arrs, *pays_g, *dyn_c)
        for (_, _, tbl, key, _), new_arr in zip(grp, updated):
            tbl[key] = new_arr
    return True


__all__ = [
    "DevicePoolView",
    "PoolShardingSpec",
    "ShardedPoolSpec",
    "ShardedSlotMeta",
    "alias_pool_on_mesh",
    "batch_scatter_staged_groups",
    "local_page_rows",
    "pool_partition_spec",
    "sharded_slot_read",
    "sharded_slot_write",
    "verify_donated_alias_bytes",
]
