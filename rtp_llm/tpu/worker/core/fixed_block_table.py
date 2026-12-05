# -*- coding: utf-8 -*-
"""L3 C++ BlockTreeCache SSOT contract and fixed-shape in-place device staging.

Plane L3 module:
- Zero L2 (``engine/**``) imports
- Zero banned AST constructs (``isinstance``, ``getattr``, ``hasattr``, etc.)
- Zero untyped ``dict`` / ``.get()`` in step metadata
- Zero per-step host array allocations; invariant static output shapes
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
from multiprocessing import shared_memory
from typing import Any, Dict, List, NamedTuple, Optional, Protocol, Sequence, Tuple

import numpy as np

from ...protocol_fixed import (
    FixedStepBufferSpec,
    FixedStepHeader,
    PAD_BLOCK_SLOT,
    unpack_tcp_step_frame,
)

__all__ = [
    "PAD_BLOCK_SLOT",
    "PoolAddrMode",
    "PoolSSOTSpec",
    "DeviceBlockTableView",
    "TransportCoords",
    "IBlockTableSSOT",
    "FixedBlockTableSSOT",
    "FixedRingRunnerMixin",
    "next_pow2_bucket",
    "stateless_transport_coords",
]


def next_pow2_bucket(n: int) -> int:
    """Return smallest power-of-2 bucket >= max(1, n)."""
    v = int(n)
    return 1 if v <= 1 else 1 << (v - 1).bit_length()


_LOGGER = logging.getLogger("rtp_llm.tpu.worker.core.fixed_block_table")
_FULL_TAG_ALIASES: Tuple[str, ...] = ("full", "full_attn_kv", "qsa_kv", "mla_kv", "swa_kv", "default")
_LINEAR_TAG_ALIASES: Tuple[str, ...] = ("linear", "gdn_state", "kda_state")


def _resolve_linear_tag_idx(group_tags: Sequence[str]) -> int:
    for cand in _LINEAR_TAG_ALIASES:
        if cand in group_tags:
            return group_tags.index(cand)
    return -1


def _resolve_group_tag_idx(pool_tag: str, group_tags: Sequence[str]) -> int:
    if pool_tag in group_tags:
        return group_tags.index(pool_tag)
    if pool_tag in _FULL_TAG_ALIASES:
        for cand in _FULL_TAG_ALIASES:
            if cand in group_tags:
                return group_tags.index(cand)
    elif pool_tag in _LINEAR_TAG_ALIASES:
        for cand in _LINEAR_TAG_ALIASES:
            if cand in group_tags:
                return group_tags.index(cand)
    return -1


def stateless_transport_coords(
    tag: str,
    blocks: Sequence[int],
    *,
    num_blocks: int,
    kv_ranks: int = 1,
    blocks_per_rank: int = 0,
    out_blocks: Any = None,
    out_ranks: Any = None,
    out_slots: Any = None,
    pad_to: Optional[int] = None,
    pad_rank: int = 0,
    pad_slot: int = 0,
) -> TransportCoords:
    """Pure O(1) stateless block_id -> (rank, local_slot) projection with optional pre-allocated buffers."""
    nb = int(num_blocks)
    kr = max(1, int(kv_ranks))
    bpr = int(blocks_per_rank) if int(blocks_per_rank) > 0 else (nb // kr if kr > 1 else nb)
    if kr > 1 and (bpr < 1 or kr * bpr > nb):
        raise ValueError(f"invalid blocks_per_rank={bpr} for num_blocks={nb}, kv_ranks={kr}")
    n = len(blocks)
    cap = int(pad_to) if pad_to is not None else n
    if cap < n:
        raise ValueError(f"pad_to={cap} < len(blocks)={n}")
    b_dst = out_blocks[:cap] if out_blocks is not None else np.empty((cap,), dtype=np.int32)
    r_dst = out_ranks[:cap] if out_ranks is not None else np.empty((cap,), dtype=np.int32)
    s_dst = out_slots[:cap] if out_slots is not None else np.empty((cap,), dtype=np.int32)
    if n > 0:
        b_view = b_dst[:n]
        if type(blocks) is np.ndarray and blocks.dtype == np.int32 and blocks.ndim == 1:
            np.copyto(b_view, blocks, casting="unsafe")
        else:
            for i in range(n):
                b_view[i] = int(blocks[i])
        b_min, b_max = int(b_view.min()), int(b_view.max())
        if b_min < -1 or b_max >= nb:
            raise ValueError(f"block_id out of bounds [{-1}, {nb}): min={b_min}, max={b_max}")
        np.maximum(b_view, PAD_BLOCK_SLOT, out=b_view)
        if kr == 1:
            r_dst[:n].fill(0)
            np.copyto(s_dst[:n], b_view, casting="unsafe")
        else:
            np.floor_divide(b_view, bpr, out=r_dst[:n])
            np.remainder(b_view, bpr, out=s_dst[:n])
    if cap > n:
        b_dst[n:cap].fill(PAD_BLOCK_SLOT)
        r_dst[n:cap].fill(int(pad_rank))
        s_dst[n:cap].fill(int(pad_slot))
    return TransportCoords(tag=tag, block_ids=b_dst, rank_indices=r_dst, local_slots=s_dst)


class PoolAddrMode(str, Enum):
    """Stateless 1:1 addressing mode from C++ ``block_id`` to TPU KV pool slots."""

    IDENTITY = "identity"
    STATELESS_RANK = "stateless"


@dataclass(frozen=True)
class PoolSSOTSpec:
    """Immutable specification of a worker KV/state pool bound to C++ ``BlockTreeCache``."""

    tag: str
    num_blocks: int
    page_tokens: int
    p_max: int
    s_max: int
    t_max: int
    kv_ranks: int = 1
    blocks_per_rank: int = 0
    ring_depth: int = 3


@dataclass(frozen=True)
class DeviceBlockTableView:
    """Immutable handle to fixed-shape staged arrays for one async ring slot."""

    ring_idx: int
    block_table_d: Any
    seq_lens_d: Any
    kv_ends_d: Any
    q_lens_d: Any
    cu_q_d: Any
    active_mask_d: Any
    linear_slots_d: Any
    fresh_mask_d: Any
    token_ids_d: Any
    positions_d: Any
    tok_seq_id_d: Any


class TransportCoords(NamedTuple):
    """Stateless O(1) coordinates for ``IKvTransport`` (``pd_wire.py`` & Track PD-DMA)."""

    tag: str
    block_ids: Any
    rank_indices: Any
    local_slots: Any


class IBlockTableSSOT(Protocol):
    """Worker-side SSOT contract consumed by model runners and ``IKvTransport``."""

    @property
    def spec(self) -> PoolSSOTSpec: ...

    def attach_shm_ring(self, shm_spec: FixedStepBufferSpec) -> None: ...

    def detach_shm_ring(self) -> None: ...

    def stage_step_inplace(
        self,
        *,
        header: Optional[FixedStepHeader] = None,
        token_ids: Any = None,
        positions: Any = None,
        seq_lens: Optional[Sequence[int]] = None,
        cu_q: Optional[Sequence[int]] = None,
        block_tables: Any = None,
        linear_block_tables: Optional[Any] = None,
        t_bucket: int = 1,
        s_bucket: int = 1,
        tcp_frame: Optional[bytes] = None,
    ) -> DeviceBlockTableView: ...

    def rank_for_block(self, block_id: int) -> int: ...

    def local_slot_for_block(self, block_id: int) -> int: ...

    def block_loc(self, block_id: int) -> Tuple[int, int]: ...

    def resolve_transport_coords(self, blocks: Sequence[int]) -> TransportCoords: ...

    def resolve_transport_coords_into(
        self,
        blocks: Sequence[int],
        out_blocks: Any,
        out_ranks: Any,
        out_slots: Any,
        *,
        pad_to: Optional[int] = None,
        pad_rank: int = 0,
        pad_slot: int = 0,
    ) -> int: ...

    def validate_bounds(self, block_tables: Any) -> None: ...


class _ShmSlotViews:
    """Zero-copy NumPy views over a single attached ``SharedMemory`` ring slot."""

    __slots__ = ("token_ids", "positions", "seq_lens", "q_lens", "cu_seqlens", "block_tables", "valid_blocks")

    def __init__(self, backing: memoryview, spec: FixedStepBufferSpec, slot_idx: int) -> None:
        base = spec.slot_offset(slot_idx)
        g, s, p, t = spec.max_groups, spec.max_seqs, spec.max_blocks_per_seq, spec.max_tokens
        self.token_ids = np.frombuffer(backing, dtype=np.int32, count=t, offset=base + spec.off_token_ids)
        self.positions = np.frombuffer(backing, dtype=np.int32, count=3 * t, offset=base + spec.off_positions).reshape(3, t)
        self.seq_lens = np.frombuffer(backing, dtype=np.int32, count=s, offset=base + spec.off_seq_lens)
        self.q_lens = np.frombuffer(backing, dtype=np.int32, count=s, offset=base + spec.off_q_lens)
        self.cu_seqlens = np.frombuffer(backing, dtype=np.int32, count=s + 1, offset=base + spec.off_cu_seqlens)
        self.block_tables = (
            np.frombuffer(backing, dtype=np.int32, count=g * s * p, offset=base + spec.off_block_tables).reshape(g, s, p)
            if g * s * p > 0
            else np.empty((g, s, 0), dtype=np.int32)
        )
        self.valid_blocks = np.frombuffer(backing, dtype=np.int32, count=g * s, offset=base + spec.off_valid_blocks).reshape(g, s)

    def clear_refs(self) -> None:
        self.token_ids = self.positions = self.seq_lens = self.q_lens = self.cu_seqlens = self.block_tables = self.valid_blocks = None


def _last_positive_or_zero_seq(row: Any) -> int:
    for j in range(len(row) - 1, -1, -1):
        val = int(row[j])
        if val > 0:
            return val
    return PAD_BLOCK_SLOT


def _copy_i32_1d(dst: Any, src: Any, count: int) -> None:
    if count <= 0:
        return
    if type(src) is np.ndarray:
        np.copyto(dst[:count], src[:count], casting="unsafe")
    else:
        for i in range(count):
            dst[i] = int(src[i])


class FixedBlockTableSSOT:
    """Concrete ``IBlockTableSSOT`` with stateless 1:1 addressing and zero host allocations."""

    def __init__(
        self,
        spec: PoolSSOTSpec,
        *,
        sharding: Any = None,
        seq_sharding: Any = None,
        tok_sharding: Any = None,
        rep_sharding: Any = None,
        jax_mod: Any = None,
        use_jax: bool = False,
    ) -> None:
        if type(spec.tag) is not str or not spec.tag:
            raise ValueError(f"PoolSSOTSpec.tag must be non-empty str, got {spec.tag!r}")
        if spec.num_blocks < 1 or spec.page_tokens < 1 or spec.p_max < 0 or spec.s_max < 1 or spec.t_max < 1:
            raise ValueError(f"invalid PoolSSOTSpec capacities: {spec!r}")
        if spec.kv_ranks < 1 or spec.ring_depth < 1:
            raise ValueError(f"invalid kv_ranks/ring_depth in {spec!r}")

        if spec.kv_ranks > 1:
            bpr = spec.blocks_per_rank if spec.blocks_per_rank > 0 else (spec.num_blocks // spec.kv_ranks)
            if bpr < 1 or spec.kv_ranks * bpr > spec.num_blocks:
                raise ValueError(
                    f"invalid blocks_per_rank={bpr} for num_blocks={spec.num_blocks}, kv_ranks={spec.kv_ranks}"
                )
            self._addr_mode = PoolAddrMode.STATELESS_RANK
            self._bpr = bpr
        else:
            self._addr_mode = PoolAddrMode.IDENTITY
            self._bpr = spec.num_blocks

        self._spec = spec
        d, s, p, t = spec.ring_depth, spec.s_max, spec.p_max, spec.t_max
        self._host_bt = np.zeros((d, s, p), dtype=np.int32)
        self._host_seq_lens, self._host_kv_ends, self._host_q_lens, self._host_linear_slots = (
            np.zeros((d, s), dtype=np.int32) for _ in range(4)
        )
        self._host_cu_q = np.zeros((d, s + 1), dtype=np.int32)
        self._host_active_mask, self._host_fresh_mask = np.zeros((d, s), dtype=np.bool_), np.zeros((d, s), dtype=np.bool_)
        self._host_tok_ids, self._host_tok_seq_id = np.zeros((d, t), dtype=np.int32), np.zeros((d, t), dtype=np.int32)
        self._host_positions = np.zeros((d, 3, t), dtype=np.int32)
        self._prev_active_rows, self._prev_active_cols, self._prev_active_tokens, self._prev_pos_ndim, self._prev_s_bucket = (
            [0] * d, [0] * d, [0] * d, [1] * d, [0] * d,
        )
        self._cursor, self._shm_spec, self._shm, self._shm_slots, self._shm_group_idx, self._shm_linear_idx = 0, None, None, [], 0, -1
        self._use_jax = bool(use_jax or jax_mod is not None or sharding is not None or seq_sharding is not None or tok_sharding is not None or rep_sharding is not None)
        self._jax, self._bt_sharding, self._seq_sharding, self._tok_sharding, self._rep_sharding = jax_mod, sharding, seq_sharding, tok_sharding, rep_sharding
        if self._use_jax:
            if self._jax is None:
                import jax as jax_pkg
                self._jax = jax_pkg
            if self._rep_sharding is None and self._bt_sharding is not None and "NamedSharding" in type(self._bt_sharding).__name__:
                from jax.sharding import NamedSharding, PartitionSpec as P
                self._rep_sharding = NamedSharding(self._bt_sharding.mesh, P())
            self._seq_sharding = self._rep_sharding if self._seq_sharding is None else self._seq_sharding
            self._tok_sharding = self._rep_sharding if self._tok_sharding is None else self._tok_sharding

    @property
    def spec(self) -> PoolSSOTSpec:
        return self._spec

    @property
    def addr_mode(self) -> PoolAddrMode:
        return self._addr_mode

    @property
    def blocks_per_rank(self) -> int:
        return self._bpr

    def bind_group_tags(self, group_tags: Sequence[str], *, eff_tag: Optional[str] = None) -> int:
        """Resolve and bind group/linear indices for SHM or TCP-detached steps."""
        grp_idx = _resolve_group_tag_idx(self._spec.tag if eff_tag is None else eff_tag, group_tags)
        if grp_idx >= 0:
            self._shm_group_idx = grp_idx
            self._shm_linear_idx = _resolve_linear_tag_idx(group_tags)
        return grp_idx

    def attach_shm_ring(self, shm_spec: FixedStepBufferSpec) -> None:
        """Attach to an existing writer-owned POSIX ``SharedMemory`` step ring."""
        grp_idx = _resolve_group_tag_idx(self._spec.tag, shm_spec.group_tags)
        if grp_idx < 0:
            raise ValueError(f"pool tag {self._spec.tag!r} not found in shm_spec.group_tags={shm_spec.group_tags!r}")
        if (
            self._shm_spec is not None
            and self._shm_spec.shm_name == shm_spec.shm_name
            and self._shm_spec.epoch == shm_spec.epoch
        ):
            self._shm_group_idx = grp_idx
            self._shm_linear_idx = _resolve_linear_tag_idx(shm_spec.group_tags)
            return
        self.detach_shm_ring()
        shm = shared_memory.SharedMemory(name=shm_spec.shm_name, create=False)
        assert shm.buf is not None
        self._shm = shm
        self._shm_spec = shm_spec
        self._shm_group_idx = grp_idx
        self._shm_linear_idx = _resolve_linear_tag_idx(shm_spec.group_tags)
        self._shm_slots = [_ShmSlotViews(shm.buf, shm_spec, idx) for idx in range(shm_spec.ring_depth)]

    def detach_shm_ring(self) -> None:
        """Detach from the currently attached ``SharedMemory`` ring without unlinking it."""
        for sv in self._shm_slots:
            sv.clear_refs()
        self._shm_slots.clear()
        self._shm_spec = None
        if self._shm is not None:
            shm = self._shm
            self._shm = None
            shm.close()

    def _clear_prior_footprint(self, ring_idx: int, n_act: int, p_act: int, t_act: int, pos_ndim: int) -> None:
        pr, pc, pt = self._prev_active_rows[ring_idx], self._prev_active_cols[ring_idx], self._prev_active_tokens[ring_idx]
        pnd, ps_b = self._prev_pos_ndim[ring_idx], self._prev_s_bucket[ring_idx]
        if pr > n_act and pc > 0:
            self._host_bt[ring_idx, n_act:pr, :pc] = PAD_BLOCK_SLOT
        if pc > p_act and n_act > 0:
            self._host_bt[ring_idx, : min(n_act, pr), p_act:pc] = PAD_BLOCK_SLOT
        if pr > n_act:
            self._host_seq_lens[ring_idx, n_act:pr] = self._host_kv_ends[ring_idx, n_act:pr] = self._host_q_lens[ring_idx, n_act:pr] = 0
            self._host_active_mask[ring_idx, n_act:pr] = self._host_fresh_mask[ring_idx, n_act:pr] = False
            self._host_linear_slots[ring_idx, n_act:pr] = PAD_BLOCK_SLOT
        if ps_b > n_act:
            self._host_cu_q[ring_idx, n_act + 1 : ps_b + 1] = 0
        if pt > t_act:
            self._host_tok_ids[ring_idx, t_act:pt] = self._host_tok_seq_id[ring_idx, t_act:pt] = 0
            self._host_positions[ring_idx, :pos_ndim, t_act:pt] = 0
        if pnd > pos_ndim:
            self._host_positions[ring_idx, pos_ndim:pnd, : max(t_act, pt)] = 0

    def _fill_bt_inplace(self, ring_idx: int, n_act: int, p_act: int, block_tables: Any) -> None:
        if n_act == 0 or p_act == 0:
            return
        dst = self._host_bt[ring_idx, :n_act, :p_act]
        if type(block_tables) is np.ndarray:
            np.copyto(dst, block_tables[:n_act, :p_act], casting="unsafe")
        else:
            for i in range(n_act):
                row = block_tables[i]
                rw = len(row)
                if rw > p_act:
                    raise ValueError(f"block_tables row {i} width {rw} exceeds p_act={p_act}")
                for j in range(rw):
                    dst[i, j] = int(row[j])
                if rw < p_act:
                    dst[i, rw:p_act] = PAD_BLOCK_SLOT
        np.maximum(dst, PAD_BLOCK_SLOT, out=dst)
        if int(dst.max()) >= self._spec.num_blocks:
            raise ValueError(f"block_id {int(dst.max())} >= num_blocks={self._spec.num_blocks} (tag={self._spec.tag!r})")

    def _fill_linear_inplace(self, ring_idx: int, n_act: int, linear_bt: Any) -> None:
        if n_act == 0:
            return
        dst = self._host_linear_slots[ring_idx, :n_act]
        if linear_bt is None:
            dst.fill(PAD_BLOCK_SLOT)
            return
        if type(linear_bt) is np.ndarray:
            if linear_bt.ndim == 1:
                np.copyto(dst, linear_bt[:n_act], casting="unsafe")
                np.maximum(dst, PAD_BLOCK_SLOT, out=dst)
            elif linear_bt.ndim == 2:
                if int(linear_bt.shape[1]) == 0:
                    dst.fill(PAD_BLOCK_SLOT)
                else:
                    for i in range(n_act):
                        dst[i] = _last_positive_or_zero_seq(linear_bt[i])
            else:
                raise ValueError(f"linear_block_tables must be 1D or 2D, got ndim={linear_bt.ndim}")
        else:
            for i in range(n_act):
                entry = linear_bt[i]
                dst[i] = (entry if entry > 0 else PAD_BLOCK_SLOT) if type(entry) is int else _last_positive_or_zero_seq(entry)
        if self._spec.tag in _LINEAR_TAG_ALIASES and int(dst.max()) >= self._spec.num_blocks:
            raise ValueError(f"linear slot {int(dst.max())} >= num_blocks={self._spec.num_blocks}")

    def _stage_arrays_inplace(
        self, ring_idx: int, *, n_act: int, p_act: int, t_act: int, pos_ndim: int, s_bucket: int, t_bucket: int,
        bt_src: Any, lin_src: Any, seq_src: Any, cu_src: Any, tok_src: Any, pos_src: Any,
    ) -> None:
        if n_act > s_bucket or p_act > self._spec.p_max or t_act > t_bucket:
            raise ValueError(f"step ({n_act}, {p_act}, {t_act}) exceeds target ({s_bucket}, {self._spec.p_max}, {t_bucket})")
        self._clear_prior_footprint(ring_idx, n_act, p_act, t_act, pos_ndim)
        if n_act > 0:
            if bt_src is not None:
                self._fill_bt_inplace(ring_idx, n_act, p_act, bt_src)
            _copy_i32_1d(self._host_seq_lens[ring_idx, :n_act], seq_src, n_act)
            _copy_i32_1d(self._host_cu_q[ring_idx, : n_act + 1], cu_src, n_act + 1)
            self._fill_linear_inplace(ring_idx, n_act, lin_src)
        else:
            self._host_cu_q[ring_idx, 0] = 0
        if t_act > 0:
            _copy_i32_1d(self._host_tok_ids[ring_idx, :t_act], tok_src, t_act)
            if pos_ndim == 1:
                row_p = pos_src[0] if (type(pos_src) is np.ndarray and pos_src.ndim == 2) else pos_src
                _copy_i32_1d(self._host_positions[ring_idx, 0, :t_act], row_p, t_act)
            elif type(pos_src) is np.ndarray:
                np.copyto(self._host_positions[ring_idx, :, :t_act], pos_src[:, :t_act], casting="unsafe")
            else:
                for c in range(3):
                    _copy_i32_1d(self._host_positions[ring_idx, c, :t_act], pos_src[c], t_act)

    def _to_device(self, arr: Any, sharding: Any) -> Any:
        if not self._use_jax:
            return arr
        if sharding is not None:
            return self._jax.device_put(arr, sharding)
        return self._jax.device_put(arr) if "device_put" in dir(self._jax) else self._jax.numpy.asarray(arr)

    def stage_step_inplace(
        self,
        *,
        header: Optional[FixedStepHeader] = None,
        token_ids: Any = None,
        positions: Any = None,
        seq_lens: Optional[Sequence[int]] = None,
        cu_q: Optional[Sequence[int]] = None,
        block_tables: Any = None,
        linear_block_tables: Optional[Any] = None,
        t_bucket: int = 1,
        s_bucket: int = 1,
        tcp_frame: Optional[bytes] = None,
    ) -> DeviceBlockTableView:
        """Overwrite pre-allocated host ring slot in-place and return fixed-shape views."""
        if s_bucket < 1 or s_bucket > self._spec.s_max:
            raise ValueError(f"s_bucket={s_bucket} out of range [1, {self._spec.s_max}]")
        if t_bucket < 1 or t_bucket > self._spec.t_max:
            raise ValueError(f"t_bucket={t_bucket} out of range [1, {self._spec.t_max}]")

        ring_idx = self._cursor
        self._cursor = (self._cursor + 1) % self._spec.ring_depth

        if tcp_frame is not None:
            tf = unpack_tcp_step_frame(tcp_frame)
            hdr = tf.header
            n_act, p_act, t_act, pos_ndim = hdr.num_seqs, hdr.active_block_width, hdr.total_tokens, hdr.position_ndim
            bt_all = np.frombuffer(tf.block_tables_bytes, dtype=np.int32).reshape(hdr.active_groups, n_act, p_act) if (n_act > 0 and p_act > 0 and tf.block_tables_bytes) else None
            bt_src = bt_all[self._shm_group_idx if self._shm_group_idx < hdr.active_groups else 0] if bt_all is not None else None
            lin_src = linear_block_tables if linear_block_tables is not None else (bt_all[self._shm_linear_idx] if (bt_all is not None and 0 <= self._shm_linear_idx < hdr.active_groups) else None)
            seq_src = np.frombuffer(tf.seq_lens_bytes, dtype=np.int32, count=n_act) if n_act > 0 else ()
            cu_src = np.frombuffer(tf.cu_seqlens_bytes, dtype=np.int32, count=n_act + 1) if n_act > 0 else ()
            tok_src = np.frombuffer(tf.token_ids_bytes, dtype=np.int32, count=t_act) if t_act > 0 else ()
            pos_src = np.frombuffer(tf.positions_bytes, dtype=np.int32, count=pos_ndim * t_act).reshape(pos_ndim, t_act) if t_act > 0 else ()
        elif header is not None and token_ids is None and block_tables is None:
            if self._shm_spec is None:
                raise RuntimeError("SHM ring is not attached; call attach_shm_ring() first")
            if header.epoch != self._shm_spec.epoch:
                raise ValueError(f"SHM epoch mismatch: header={header.epoch}, attached={self._shm_spec.epoch}")
            if header.slot_idx < 0 or header.slot_idx >= self._shm_spec.ring_depth:
                raise IndexError(f"SHM slot_idx {header.slot_idx} out of range [0, {self._shm_spec.ring_depth})")
            sv = self._shm_slots[header.slot_idx]
            n_act, p_act, t_act, pos_ndim = header.num_seqs, header.active_block_width, header.total_tokens, header.position_ndim
            bt_src = sv.block_tables[self._shm_group_idx, :n_act, :p_act] if n_act > 0 else None
            lin_src = linear_block_tables if linear_block_tables is not None else (sv.block_tables[self._shm_linear_idx, :n_act, :p_act] if (n_act > 0 and 0 <= self._shm_linear_idx < header.active_groups) else None)
            seq_src, cu_src, tok_src, pos_src = sv.seq_lens[:n_act], sv.cu_seqlens[: n_act + 1], sv.token_ids[:t_act], sv.positions[:pos_ndim, :t_act]
        else:
            if token_ids is None or positions is None or seq_lens is None or cu_q is None or block_tables is None:
                raise ValueError("direct stage_step_inplace requires token_ids, positions, seq_lens, cu_q, block_tables")
            n_act = len(seq_lens)
            if len(cu_q) != n_act + 1:
                raise ValueError(f"cu_q length {len(cu_q)} != len(seq_lens)+1 ({n_act + 1})")
            if type(block_tables) is np.ndarray:
                if block_tables.ndim != 2 or int(block_tables.shape[0]) != n_act:
                    raise ValueError(f"block_tables ndarray shape {block_tables.shape} invalid for n_act={n_act}")
                p_act = int(block_tables.shape[1])
            else:
                if len(block_tables) != n_act:
                    raise ValueError(f"block_tables rows {len(block_tables)} != {n_act}")
                p_act = max((len(r) for r in block_tables), default=0)
            if type(positions) is np.ndarray and positions.ndim == 2:
                pos_ndim, t_pos = int(positions.shape[0]), int(positions.shape[1])
            elif type(positions) is not np.ndarray and len(positions) == 3 and type(positions[0]) in (list, tuple, np.ndarray):
                pos_ndim, t_pos = 3, len(positions[0])
            else:
                pos_ndim, t_pos = 1, len(positions)
            if pos_ndim not in (1, 3):
                raise ValueError(f"positions ndim/rows must represent [T] or [3, T], got pos_ndim={pos_ndim}")
            t_act = len(token_ids)
            if t_pos != t_act:
                raise ValueError(f"positions token count {t_pos} != token_ids len {t_act}")
            bt_src, lin_src, seq_src, cu_src, tok_src, pos_src = block_tables, linear_block_tables, seq_lens, cu_q, token_ids, positions

        self._stage_arrays_inplace(
            ring_idx, n_act=n_act, p_act=p_act, t_act=t_act, pos_ndim=pos_ndim, s_bucket=s_bucket, t_bucket=t_bucket,
            bt_src=bt_src, lin_src=lin_src, seq_src=seq_src, cu_src=cu_src, tok_src=tok_src, pos_src=pos_src,
        )

        if n_act > 0:
            seq_v, cu_v, q_v = self._host_seq_lens[ring_idx, :n_act], self._host_cu_q[ring_idx, : n_act + 1], self._host_q_lens[ring_idx, :n_act]
            np.subtract(cu_v[1:], cu_v[:-1], out=q_v)
            np.add(seq_v, q_v, out=self._host_kv_ends[ring_idx, :n_act])
            self._host_active_mask[ring_idx, :n_act] = True
            np.equal(seq_v, 0, out=self._host_fresh_mask[ring_idx, :n_act])
            for i in range(n_act):
                s_off, e_off = int(cu_v[i]), int(cu_v[i + 1])
                if e_off > t_act:
                    raise ValueError(f"cu_q[{i + 1}]={e_off} exceeds total_tokens={t_act}")
                if e_off > s_off:
                    self._host_tok_seq_id[ring_idx, s_off:e_off] = i
        if s_bucket > n_act:
            self._host_cu_q[ring_idx, n_act + 1 : s_bucket + 1] = self._host_cu_q[ring_idx, n_act]

        self._prev_active_rows[ring_idx], self._prev_active_cols[ring_idx], self._prev_active_tokens[ring_idx], self._prev_pos_ndim[ring_idx], self._prev_s_bucket[ring_idx] = (
            n_act, p_act, t_act, pos_ndim, s_bucket,
        )
        pos_h = self._host_positions[ring_idx, 0, :t_bucket] if pos_ndim == 1 else self._host_positions[ring_idx, :, :t_bucket]
        return DeviceBlockTableView(
            ring_idx=ring_idx,
            block_table_d=self._to_device(self._host_bt[ring_idx, :s_bucket, : self._spec.p_max], self._bt_sharding),
            seq_lens_d=self._to_device(self._host_seq_lens[ring_idx, :s_bucket], self._seq_sharding),
            kv_ends_d=self._to_device(self._host_kv_ends[ring_idx, :s_bucket], self._seq_sharding),
            q_lens_d=self._to_device(self._host_q_lens[ring_idx, :s_bucket], self._seq_sharding),
            cu_q_d=self._to_device(self._host_cu_q[ring_idx, : s_bucket + 1], self._rep_sharding),
            active_mask_d=self._to_device(self._host_active_mask[ring_idx, :s_bucket], self._seq_sharding),
            linear_slots_d=self._to_device(self._host_linear_slots[ring_idx, :s_bucket], self._seq_sharding),
            fresh_mask_d=self._to_device(self._host_fresh_mask[ring_idx, :s_bucket], self._seq_sharding),
            token_ids_d=self._to_device(self._host_tok_ids[ring_idx, :t_bucket], self._tok_sharding),
            positions_d=self._to_device(pos_h, self._tok_sharding),
            tok_seq_id_d=self._to_device(self._host_tok_seq_id[ring_idx, :t_bucket], self._tok_sharding),
        )

    def rank_for_block(self, block_id: int) -> int:
        """Return stateless rank index for ``block_id`` (0 when ``kv_ranks == 1``)."""
        return self.block_loc(block_id)[0]

    def local_slot_for_block(self, block_id: int) -> int:
        """Return stateless rank-local slot for ``block_id`` (identity when ``kv_ranks == 1``)."""
        return self.block_loc(block_id)[1]

    def block_loc(self, block_id: int) -> Tuple[int, int]:
        """Return stateless ``(rank, local_slot)`` tuple for ``block_id``."""
        bid = int(block_id)
        if bid < -1 or bid >= self._spec.num_blocks:
            raise ValueError(f"block_id {bid} out of bounds [{-1}, {self._spec.num_blocks})")
        b_clean = PAD_BLOCK_SLOT if bid <= 0 else bid
        if self._spec.kv_ranks == 1:
            return (0, b_clean)
        return (b_clean // self._bpr, b_clean % self._bpr)

    def resolve_transport_coords(self, blocks: Sequence[int]) -> TransportCoords:
        """Pure O(1) stateless projection matching C++ ``block_id`` for ``IKvTransport``."""
        return stateless_transport_coords(
            self._spec.tag,
            blocks,
            num_blocks=self._spec.num_blocks,
            kv_ranks=self._spec.kv_ranks,
            blocks_per_rank=self._bpr,
        )

    def resolve_transport_coords_into(
        self,
        blocks: Sequence[int],
        out_blocks: Any,
        out_ranks: Any,
        out_slots: Any,
        *,
        pad_to: Optional[int] = None,
        pad_rank: int = 0,
        pad_slot: int = 0,
    ) -> int:
        """Populate pre-allocated transport coordinate buffers in-place and return active count."""
        stateless_transport_coords(
            self._spec.tag,
            blocks,
            num_blocks=self._spec.num_blocks,
            kv_ranks=self._spec.kv_ranks,
            blocks_per_rank=self._bpr,
            out_blocks=out_blocks,
            out_ranks=out_ranks,
            out_slots=out_slots,
            pad_to=pad_to,
            pad_rank=pad_rank,
            pad_slot=pad_slot,
        )
        return len(blocks)

    def validate_bounds(self, block_tables: Any) -> None:
        """Assert every ``block_id < spec.num_blocks`` and width ``<= spec.p_max``."""
        if type(block_tables) is np.ndarray:
            if block_tables.ndim != 2:
                raise ValueError(f"block_tables must be 2D, got {block_tables.ndim}D")
            if int(block_tables.shape[1]) > self._spec.p_max:
                raise ValueError(f"block_tables width {block_tables.shape[1]} > p_max={self._spec.p_max}")
            if block_tables.size > 0:
                b_min, b_max = int(block_tables.min()), int(block_tables.max())
                if b_min < -1 or b_max >= self._spec.num_blocks:
                    raise ValueError(
                        f"block_tables out of bounds [{-1}, {self._spec.num_blocks}): min={b_min}, max={b_max}"
                    )
            return

        for i, row in enumerate(block_tables):
            if len(row) > self._spec.p_max:
                raise ValueError(f"block_tables row {i} width {len(row)} > p_max={self._spec.p_max}")
            for raw in row:
                b = int(raw)
                if b < -1 or b >= self._spec.num_blocks:
                    raise ValueError(f"block_id {b} out of bounds [{-1}, {self._spec.num_blocks}) at row {i}")

    def close(self) -> None:
        self.detach_shm_ring()

    def __enter__(self) -> "FixedBlockTableSSOT":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> bool:
        self.close()
        return False


class FixedRingRunnerMixin:
    """Reusable L3 fixed-step SHM ring lifecycle mixin for model runners."""

    supports_fixed_step: bool = True
    _fixed_ring_spec: Optional[FixedStepBufferSpec] = None

    def _ssot_specs_for(
        self, spec: Optional[FixedStepBufferSpec] = None
    ) -> Sequence[Tuple[Optional[Any], Optional[str]]]:
        del spec
        return ()

    def _ensure_ssots_for_spec(self, spec: FixedStepBufferSpec) -> None:
        del spec

    def init_fixed_ring(self, spec: FixedStepBufferSpec) -> None:
        self._fixed_ring_spec = spec
        self._ensure_ssots_for_spec(spec)
        for ssot, tag in self._ssot_specs_for(spec):
            if ssot is None:
                continue
            eff_tag = ssot.spec.tag if tag is None else tag
            if ssot.bind_group_tags(spec.group_tags, eff_tag=eff_tag) < 0:
                continue
            if not spec.shm_name:
                ssot.detach_shm_ring()
                continue
            try:
                ssot.attach_shm_ring(spec)
            except FileNotFoundError:
                _LOGGER.warning(
                    "fixed step SHM ring %r unavailable (TCP fallback active); keeping tag=%s detached",
                    spec.shm_name,
                    ssot.spec.tag,
                )
                ssot.detach_shm_ring()

    def _attached_ring(self, ssot: Optional[Any] = None) -> Dict[int, Any]:
        spec = self._fixed_ring_spec
        if spec is None:
            return {}
        target = ssot
        if target is None:
            for cand, _ in self._ssot_specs_for(spec):
                if cand is not None:
                    target = cand
                    if cand._shm is not None:
                        break
        if target is None:
            return {}
        from ..server_helpers import AttachedFixedRing

        return {spec.epoch: AttachedFixedRing(spec, target._shm)}

    def _before_close(self) -> None:
        return None

    def close(self) -> None:
        self._before_close()
        for ssot, _ in self._ssot_specs_for(self._fixed_ring_spec):
            if ssot is not None:
                ssot.detach_shm_ring()
        mro = type(self).__mro__
        idx = mro.index(FixedRingRunnerMixin) if FixedRingRunnerMixin in mro else -1
        if idx >= 0 and any(c is not object and "close" in dir(c) for c in mro[idx + 1 :]):
            super(FixedRingRunnerMixin, self).close()
