# -*- coding: utf-8 -*-
"""L2 pre-allocated POSIX SharedMemory step ring and ctypes zero-copy tensor helpers.

Python 3.10 compatible; strictly zero ``numpy`` / ``jax`` / ``torchax`` / L3 imports,
zero ``.tolist()`` calls, zero Python nested-list allocations, zero untyped ``dict``/``.get()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import shared_memory
import os
import threading
from typing import Any, List, Optional, Sequence, Tuple
import uuid

import torch

from ...protocol_fixed import (
    FixedStepBufferSpec,
    FixedStepHeader,
    KvCopyBatchHeader,
    KvTransferBlockRef,
    PAD_BLOCK_SLOT,
    compute_fixed_step_buffer_spec,
    pack_tcp_step_frame,
)
from .parallel import tensor_to_bytes

__all__ = [
    "FixedStepRingWriter",
    "FixedStepSlotBinding",
    "as_i32_cpu_tensor",
    "build_positions_tensor",
    "pack_kv_copy_batch",
    "pack_kv_transfer_ref",
    "unpack_kv_copy_mapping_tensor",
    "unpack_kv_transfer_blocks_tensor",
    "validate_kv_copy_mapping_tensor",
]


@dataclass(frozen=True)
class FixedStepSlotBinding:
    """Binds an acquired SHM ring ``(slot_idx, generation)`` to a submitted ``step_id``."""

    writer: "FixedStepRingWriter"
    epoch: int
    slot_idx: int
    generation: int
    step_id: int

    def retire(self) -> bool:
        return self.writer.retire_slot_if_active(self.slot_idx, self.generation)


def as_i32_cpu_tensor(raw: Any, label: str = "tensor") -> torch.Tensor:
    """Convert tensor or sequence to contiguous CPU ``torch.int32`` with zero ``.tolist()``."""
    if torch.is_tensor(raw):
        t = raw.detach()
        if t.device.type != "cpu":
            t = t.cpu()
        return t.to(dtype=torch.int32).contiguous() if t.dtype != torch.int32 or not t.is_contiguous() else t
    return torch.as_tensor(raw, dtype=torch.int32).contiguous()


def build_positions_tensor(
    combo_position_ids: Any, total_tokens: int, seq_lens: torch.Tensor, q_lens: torch.Tensor
) -> torch.Tensor:
    """Build 1D ``[T]`` or 3D MRoPE ``[3, T]`` CPU ``int32`` positions with zero ``.tolist()``."""
    t_len = int(total_tokens)
    if t_len <= 0:
        return torch.empty((0,), dtype=torch.int32)
    if combo_position_ids is not None:
        raw = as_i32_cpu_tensor(combo_position_ids, "combo_position_ids")
        if raw.numel() > 0:
            if raw.ndim == 1:
                if int(raw.shape[0]) == t_len:
                    return raw
                if int(raw.shape[0]) == 3 * t_len:
                    return raw.view(t_len, 3).t().contiguous()
            elif raw.ndim == 2:
                r, c = int(raw.shape[0]), int(raw.shape[1])
                if r == 3 and c == t_len and t_len != 3:
                    return raw
                if r == t_len and c == 3 and t_len != 3:
                    return raw.t().contiguous()
                if r == 3 and c == 3:
                    col_text = bool(((raw[0] == raw[1]) & (raw[1] == raw[2])).any().item())
                    row_text = bool(((raw[:, 0] == raw[:, 1]) & (raw[:, 1] == raw[:, 2])).any().item())
                    return raw if (col_text and not row_text) else raw.t().contiguous()
    if int(q_lens.numel()) == 0:
        return torch.empty((0,), dtype=torch.int32)
    ql, sl = q_lens.to(dtype=torch.int64), seq_lens.to(dtype=torch.int64)
    starts = torch.repeat_interleave(sl, ql)
    cu = torch.cumsum(ql, dim=0) - ql
    offsets = torch.arange(t_len, dtype=torch.int64) - torch.repeat_interleave(cu, ql)
    return (starts + offsets).to(dtype=torch.int32)


def _require_cpu_i32(t: torch.Tensor, label: str, *, ndim: Optional[int] = None, last_dim: Optional[int] = None) -> None:
    if t.device.type != "cpu" or t.dtype != torch.int32:
        raise ValueError(f"{label} must be CPU int32, got {t.device}/{t.dtype}")
    if ndim is not None and t.ndim != ndim:
        raise ValueError(f"{label} must be {ndim}D, got shape={tuple(t.shape)}")
    if last_dim is not None and t.shape[-1] != last_dim:
        raise ValueError(f"{label} must have shape [..., {last_dim}], got {tuple(t.shape)}")


def validate_kv_copy_mapping_tensor(mapping: torch.Tensor, capacity: int) -> None:
    """Validate ``[N, 3]`` CPU ``int32`` KV copy mapping with pure ``libtorch`` ops (zero ``.tolist()``)."""
    if mapping.device.type != "cpu" or mapping.dtype != torch.int32 or mapping.ndim != 2 or mapping.shape[1] != 3:
        raise ValueError("KV copy mapping must be CPU int32 [N,3]")
    if mapping.numel() == 0:
        return
    if bool((mapping[:, 0] != 0).any().item()):
        raise ValueError("KV copy mapping has an invalid cache group index")
    src, dst = mapping[:, 1], mapping[:, 2]
    if bool(((src <= 0) | (src >= capacity) | (dst <= 0) | (dst >= capacity)).any().item()):
        raise ValueError("KV copy mapping has a page outside the allocated pool")
    if torch.unique(dst).numel() != dst.numel():
        raise ValueError("KV copy target pages must be unique")


def pack_kv_copy_batch(mapping_tensor: torch.Tensor, group_tags: Sequence[str]) -> KvCopyBatchHeader:
    """Pack C++ ``[N, 3]`` CPU ``int32`` ``mapping`` tensor into ``KvCopyBatchHeader`` via ``ctypes``."""
    _require_cpu_i32(mapping_tensor, "mapping_tensor", ndim=2, last_dim=3)
    tags = tuple(str(t) for t in group_tags)
    if not tags or any(not t for t in tags):
        raise ValueError(f"group_tags must be non-empty strings, got {group_tags!r}")
    return KvCopyBatchHeader(group_tags=tags, num_ops=int(mapping_tensor.shape[0]), mapping_bytes=tensor_to_bytes(mapping_tensor))


def unpack_kv_copy_mapping_tensor(header: KvCopyBatchHeader) -> torch.Tensor:
    return torch.empty((0, 3), dtype=torch.int32) if header.num_ops == 0 else torch.frombuffer(bytearray(header.mapping_bytes), dtype=torch.int32).view(header.num_ops, 3)


def pack_kv_transfer_ref(request_id: str, group_tag: str, layer_ids: Sequence[int], block_ids_tensor: torch.Tensor, chunk_id: int) -> KvTransferBlockRef:
    """Pack C++ 1D CPU ``int32`` ``block_ids`` tensor into ``KvTransferBlockRef`` via ``ctypes``."""
    _require_cpu_i32(block_ids_tensor, "block_ids_tensor", ndim=1)
    if type(group_tag) is not str or not group_tag:
        raise ValueError(f"group_tag must be non-empty str, got {group_tag!r}")
    return KvTransferBlockRef(
        request_id=str(request_id), group_tag=group_tag, layer_ids=tuple(int(lid) for lid in layer_ids),
        block_ids_i32=tensor_to_bytes(block_ids_tensor), num_blocks=int(block_ids_tensor.numel()), chunk_id=int(chunk_id),
    )


def unpack_kv_transfer_blocks_tensor(ref: KvTransferBlockRef) -> torch.Tensor:
    return torch.empty((0,), dtype=torch.int32) if ref.num_blocks == 0 else torch.frombuffer(bytearray(ref.block_ids_i32), dtype=torch.int32, count=ref.num_blocks)


def _frombuffer_or_empty(backing: memoryview, dtype: torch.dtype, shape: Tuple[int, ...], offset: int) -> torch.Tensor:
    total = 1
    for d in shape:
        total *= d
    return torch.empty(shape, dtype=dtype) if total == 0 else torch.frombuffer(backing, dtype=dtype, count=total, offset=offset).view(*shape)


class _SlotTensorViews:
    """Pre-built ``torch.frombuffer`` tensor views for one ring slot (zero per-step alloc)."""

    __slots__ = (
        "token_ids", "positions", "seq_lens", "q_lens", "cu_seqlens", "request_ids", "block_tables",
        "phys_block_tables", "valid_blocks", "mtp_draft_blocks", "mtp_draft_kv_lens", "mtp_accepted_tokens", "mtp_accepted_lens",
    )

    def __init__(self, backing: memoryview, spec: FixedStepBufferSpec, slot_idx: int) -> None:
        b = spec.slot_offset(slot_idx)
        g, s, p, t, wd, k = spec.max_groups, spec.max_seqs, spec.max_blocks_per_seq, spec.max_tokens, spec.max_mtp_draft_blocks, spec.max_mtp_steps
        self.token_ids = _frombuffer_or_empty(backing, torch.int32, (t,), b + spec.off_token_ids)
        self.positions = _frombuffer_or_empty(backing, torch.int32, (3, t), b + spec.off_positions)
        self.seq_lens = _frombuffer_or_empty(backing, torch.int32, (s,), b + spec.off_seq_lens)
        self.q_lens = _frombuffer_or_empty(backing, torch.int32, (s,), b + spec.off_q_lens)
        self.cu_seqlens = _frombuffer_or_empty(backing, torch.int32, (s + 1,), b + spec.off_cu_seqlens)
        self.request_ids = _frombuffer_or_empty(backing, torch.int64, (s,), b + spec.off_request_ids)
        self.block_tables = _frombuffer_or_empty(backing, torch.int32, (g, s, p), b + spec.off_block_tables)
        self.phys_block_tables = _frombuffer_or_empty(backing, torch.int32, (g, s, p), b + spec.off_phys_block_tables)
        self.valid_blocks = _frombuffer_or_empty(backing, torch.int32, (g, s), b + spec.off_valid_blocks)
        self.mtp_draft_blocks = _frombuffer_or_empty(backing, torch.int32, (s, wd), b + spec.off_mtp_draft_blocks)
        self.mtp_draft_kv_lens = _frombuffer_or_empty(backing, torch.int32, (s,), b + spec.off_mtp_draft_kv_lens)
        self.mtp_accepted_tokens = _frombuffer_or_empty(backing, torch.int32, (s, k), b + spec.off_mtp_accepted_tokens)
        self.mtp_accepted_lens = _frombuffer_or_empty(backing, torch.int32, (s,), b + spec.off_mtp_accepted_lens)


class _EpochRing:
    """Single epoch's backing buffer, pre-built slot views, and retirement metadata."""

    __slots__ = (
        "spec", "shm", "local_buf", "backing", "slots", "scratch_bool",
        "slot_active", "slot_gen", "slot_step_id", "active_count", "cursor", "prev_dims", "closed",
    )

    def __init__(self, spec: FixedStepBufferSpec, *, shm_ready: bool) -> None:
        self.spec, self.closed, self.shm, self.local_buf = spec, False, None, None
        if shm_ready:
            self.shm = shared_memory.SharedMemory(name=spec.shm_name, create=True, size=spec.total_bytes)
            assert self.shm.buf is not None
            self.backing = self.shm.buf
        else:
            self.local_buf = bytearray(spec.total_bytes)
            self.backing = memoryview(self.local_buf)
        torch.frombuffer(self.backing, dtype=torch.uint8, count=spec.total_bytes).zero_()
        d = spec.ring_depth
        self.slots: List[_SlotTensorViews] = [_SlotTensorViews(self.backing, spec, idx) for idx in range(d)]
        self.scratch_bool = torch.empty((spec.max_groups, spec.max_seqs, max(1, spec.max_blocks_per_seq)), dtype=torch.bool)
        self.slot_active, self.slot_gen, self.slot_step_id = [False] * d, [0] * d, [-1] * d
        self.active_count, self.cursor = 0, 0
        self.prev_dims: List[Tuple[int, int, int, int, int, int, int, bool]] = [(0, 0, 0, 0, 1, 0, 0, False)] * d

    def close_and_unlink(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.slots.clear()
        if self.backing is not None:
            if self.shm is None:
                self.backing.release()
            self.backing = None  # type: ignore[assignment]
        if self.shm is not None:
            shm, self.shm = self.shm, None
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
        self.local_buf = None


def _make_shm_name(prefix: str, epoch: int) -> str:
    clean = "".join(ch for ch in prefix if ch.isalnum() or ch in ("_", "-"))[:12] or "rtp_kv"
    return f"{clean}_{os.getpid()}_{epoch}_{uuid.uuid4().hex[:6]}"


def _normalize_bt_3d(tensor: torch.Tensor, label: str) -> torch.Tensor:
    if tensor.device.type != "cpu":
        raise ValueError(f"{label} must be on CPU, got {tensor.device}")
    if tensor.ndim in (2, 3):
        return tensor.unsqueeze(0) if tensor.ndim == 2 else tensor
    raise ValueError(f"{label} must be 2D [S, W] or 3D [G, S, W], got shape={tuple(tensor.shape)}")


def _zero_2d_tail(t: torch.Tensor, r: int, c: int, pr: int, pc: int) -> None:
    if pc > c and r > 0:
        t[: min(r, pr), c:pc].zero_()
    if pr > r and pc > 0:
        t[r:pr, :pc].zero_()


def _zero_3d_tail(t: torch.Tensor, g: int, s: int, w: int, pg: int, ps: int, pw: int) -> None:
    if pw > w and g > 0 and s > 0:
        t[: min(g, pg), : min(s, ps), w:pw].zero_()
    if ps > s and pw > 0 and pg > 0:
        t[:pg, s:ps, :pw].zero_()
    if pg > g and ps > 0 and pw > 0:
        t[g:pg, :ps, :pw].zero_()


def _copy_clamped(dst: torch.Tensor, src: torch.Tensor) -> None:
    dst.copy_(src)
    dst.clamp_min_(PAD_BLOCK_SLOT)


def _check_cpu_1d(ten: torch.Tensor, lbl: str) -> None:
    if ten.device.type != "cpu" or ten.ndim != 1:
        raise ValueError(f"{lbl} must be 1D CPU tensor, got {ten.device}/{tuple(ten.shape)}")


def _check_cpu_2d(ten: Optional[torch.Tensor], lbl: str, s_count: int) -> int:
    if ten is None:
        return 0
    if ten.device.type != "cpu" or ten.ndim != 2 or int(ten.shape[0]) != s_count:
        raise ValueError(f"{lbl} must be CPU [S, *], got {tuple(ten.shape)}")
    return int(ten.shape[1])


class FixedStepRingWriter:
    """Owner of a pre-allocated POSIX SharedMemory ring with in-place ``libtorch`` writes."""

    def __init__(
        self, *, max_seqs: int, max_blocks_per_seq: int, max_tokens: int,
        group_tags: Tuple[str, ...] = ("full",), group_kernel_bpk: Optional[Tuple[int, ...]] = None,
        max_mtp_draft_blocks: int = 0, max_mtp_steps: int = 0, max_in_flight: int = 2,
        ring_depth: Optional[int] = None, shm_ready: bool = True, shm_name_prefix: str = "rtp_kv_step",
    ) -> None:
        self._lock, self._shm_ready, self._shm_name_prefix = threading.RLock(), bool(shm_ready), shm_name_prefix
        self._max_in_flight, self._generation_seq, self._closed = int(max_in_flight), 0, False
        self._draining_epochs: List[_EpochRing] = []
        spec = compute_fixed_step_buffer_spec(
            _make_shm_name(shm_name_prefix, 0), epoch=0, ring_depth=ring_depth, max_seqs=max_seqs,
            max_blocks_per_seq=max_blocks_per_seq, max_tokens=max_tokens, group_tags=group_tags,
            group_kernel_bpk=group_kernel_bpk, max_mtp_draft_blocks=max_mtp_draft_blocks,
            max_mtp_steps=max_mtp_steps, max_in_flight=max_in_flight,
        )
        self._ring_depth_cfg, self._ring = spec.ring_depth, _EpochRing(spec, shm_ready=self._shm_ready)

    @property
    def spec(self) -> FixedStepBufferSpec: return self._ring.spec
    @property
    def shm_ready(self) -> bool: return self._shm_ready

    def _swap_epoch_locked(self, *, max_seqs: int, max_blocks_per_seq: int, max_tokens: int, group_tags: Tuple[str, ...], group_kernel_bpk: Tuple[int, ...], max_mtp_draft_blocks: int, max_mtp_steps: int) -> None:
        old = self._ring
        sp = old.spec
        new_spec = compute_fixed_step_buffer_spec(
            _make_shm_name(self._shm_name_prefix, sp.epoch + 1), epoch=sp.epoch + 1, ring_depth=sp.ring_depth,
            max_seqs=max_seqs, max_blocks_per_seq=max_blocks_per_seq, max_tokens=max_tokens,
            group_tags=group_tags, group_kernel_bpk=group_kernel_bpk, max_mtp_draft_blocks=max_mtp_draft_blocks,
            max_mtp_steps=max_mtp_steps, max_in_flight=self._max_in_flight,
        )
        if old.active_count == 0:
            old.close_and_unlink()
        else:
            self._draining_epochs.append(old)
        self._ring = _EpochRing(new_spec, shm_ready=self._shm_ready)

    def set_shm_ready(self, ready: bool) -> None:
        """Toggle SHM vs binary TCP fallback (used after worker handshake)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("FixedStepRingWriter is closed")
            target = bool(ready)
            if target == self._shm_ready:
                return
            self._shm_ready, sp = target, self._ring.spec
            self._swap_epoch_locked(
                max_seqs=sp.max_seqs, max_blocks_per_seq=sp.max_blocks_per_seq, max_tokens=sp.max_tokens,
                group_tags=sp.group_tags, group_kernel_bpk=sp.group_kernel_bpk,
                max_mtp_draft_blocks=sp.max_mtp_draft_blocks, max_mtp_steps=sp.max_mtp_steps,
            )

    def _acquire_from_epoch_locked(self, ep: _EpochRing, step_id: int) -> Tuple[int, int]:
        depth = ep.spec.ring_depth
        for offset in range(depth):
            idx = (ep.cursor + offset) % depth
            if not ep.slot_active[idx]:
                self._generation_seq += 1
                gen = self._generation_seq
                ep.slot_active[idx], ep.slot_gen[idx], ep.slot_step_id[idx] = True, gen, int(step_id)
                ep.active_count += 1
                ep.cursor = (idx + 1) % depth
                return idx, gen
        raise RuntimeError(f"FixedStepRingWriter ring full (ring_depth={depth}, active={ep.active_count}); cannot overwrite unretired active slot")

    def _retire_slot_locked(self, slot_idx: int, generation: int) -> bool:
        for i, ep in enumerate((self._ring, *self._draining_epochs)):
            if 0 <= slot_idx < ep.spec.ring_depth and ep.slot_active[slot_idx] and ep.slot_gen[slot_idx] == generation:
                ep.slot_active[slot_idx], ep.slot_step_id[slot_idx] = False, -1
                ep.active_count -= 1
                if i > 0 and ep.active_count == 0:
                    ep.close_and_unlink()
                    self._draining_epochs.pop(i - 1)
                return True
        return False

    def retire_slot(self, slot_idx: int, generation: int) -> None:
        with self._lock:
            if not self._closed and not self._retire_slot_locked(slot_idx, generation):
                raise ValueError(f"retire_slot mismatch or already retired: slot_idx={slot_idx}, generation={generation}")

    def retire_slot_if_active(self, slot_idx: int, generation: int) -> bool:
        with self._lock:
            return False if self._closed else self._retire_slot_locked(slot_idx, generation)

    def _bump_epoch_locked(self, *, req_g: int, req_s: int, req_w: int, req_t: int, req_wd: int, req_k: int, req_tags: Optional[Tuple[str, ...]] = None) -> None:
        old = self._ring.spec
        tags, bpks = list(old.group_tags), list(old.group_kernel_bpk)
        for tag in req_tags or ():
            if tag not in tags:
                tags.append(tag)
                bpks.append(1)
        new_g = max(old.max_groups, req_g, len(tags))
        while len(tags) < new_g:
            tags.append(f"group_{len(tags)}")
            bpks.append(1)
        self._swap_epoch_locked(
            max_seqs=max(old.max_seqs, req_s), max_blocks_per_seq=max(old.max_blocks_per_seq, req_w),
            max_tokens=max(old.max_tokens, req_t), group_tags=tuple(tags), group_kernel_bpk=tuple(bpks),
            max_mtp_draft_blocks=max(old.max_mtp_draft_blocks, req_wd), max_mtp_steps=max(old.max_mtp_steps, req_k),
        )

    def _clear_stale_tail(self, ep: _EpochRing, slot_idx: int, g: int, s: int, w: int, t: int, pos_ndim: int, wd: int, k: int, has_phys: bool) -> None:
        sv, (pg, ps, pw, pt, pnd, pwd, pk, p_phys) = ep.slots[slot_idx], ep.prev_dims[slot_idx]
        if pt > t:
            sv.token_ids[t:pt].zero_()
            sv.positions[:pos_ndim, t:pt].zero_()
        if pnd > pos_ndim:
            sv.positions[pos_ndim:pnd, : max(t, pt)].zero_()
        if ps > s:
            for arr in (sv.seq_lens, sv.q_lens, sv.request_ids):
                arr[s:ps].zero_()
            sv.cu_seqlens[s + 1 : ps + 1].zero_()
            if pwd > 0:
                sv.mtp_draft_kv_lens[s:ps].zero_()
            if pk > 0:
                sv.mtp_accepted_lens[s:ps].zero_()
        _zero_2d_tail(sv.valid_blocks, g, s, pg, ps)
        _zero_3d_tail(sv.block_tables, g, s, w, pg, ps, pw)
        if p_phys:
            if has_phys:
                _zero_3d_tail(sv.phys_block_tables, g, s, w, pg, ps, pw)
            elif pg > 0 and ps > 0 and pw > 0:
                sv.phys_block_tables[:pg, :ps, :pw].zero_()
        _zero_2d_tail(sv.mtp_draft_blocks, s, wd, ps, pwd)
        if pwd > 0 and wd == 0 and ps > 0:
            sv.mtp_draft_kv_lens[:ps].zero_()
        _zero_2d_tail(sv.mtp_accepted_tokens, s, k, ps, pk)
        if pk > 0 and k == 0 and ps > 0:
            sv.mtp_accepted_lens[:ps].zero_()

    def write_step_inplace(
        self, *, step_id: int, mode: str, token_ids: torch.Tensor, positions: torch.Tensor,
        seq_lens: torch.Tensor, q_lens: torch.Tensor, block_tables: torch.Tensor,
        phys_block_tables: Optional[torch.Tensor] = None, request_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None, mtp_draft_blocks: Optional[torch.Tensor] = None,
        mtp_draft_kv_lens: Optional[torch.Tensor] = None, mtp_accepted_tokens: Optional[torch.Tensor] = None,
        mtp_accepted_lens: Optional[torch.Tensor] = None, extra_group_tables: Optional[Sequence[Tuple[str, torch.Tensor]]] = None,
        slot_idx: Optional[int] = None, generation: Optional[int] = None,
        is_target_verify: bool = False, capture_aux_hidden: bool = False, skip_wire_hiddens: bool = False,
    ) -> Tuple[FixedStepHeader, Optional[bytes]]:
        """Write step tensors in-place into the SHM ring (or produce a binary TCP frame)."""
        _check_cpu_1d(token_ids, "token_ids")
        _check_cpu_1d(seq_lens, "seq_lens")
        _check_cpu_1d(q_lens, "q_lens")
        if positions.device.type != "cpu" or positions.ndim not in (1, 2):
            raise ValueError(f"positions must be 1D or 2D CPU tensor, got {positions.device}/{tuple(positions.shape)}")
        t_count, s_count = int(token_ids.shape[0]), int(seq_lens.shape[0])
        if int(q_lens.shape[0]) != s_count:
            raise ValueError(f"q_lens length {q_lens.shape[0]} != seq_lens length {s_count}")
        pos_ndim = 1 if positions.ndim == 1 else int(positions.shape[0])
        if pos_ndim not in (1, 3) or int(positions.shape[0 if pos_ndim == 1 else 1]) != t_count:
            raise ValueError(f"positions shape {tuple(positions.shape)} incompatible with T={t_count}")

        bt_3d = _normalize_bt_3d(block_tables, "block_tables")
        g_count, bt_s, w_count = int(bt_3d.shape[0]), int(bt_3d.shape[1]), int(bt_3d.shape[2])
        if bt_s != s_count:
            raise ValueError(f"block_tables seq dim {bt_s} != seq_lens len {s_count}")
        extra_norm: List[Tuple[str, torch.Tensor]] = []
        if extra_group_tables:
            if g_count != 1:
                raise ValueError("extra_group_tables requires 2D primary block_tables")
            for etag, e_bt in extra_group_tables:
                et_2d = e_bt if e_bt.ndim == 2 else e_bt.reshape(s_count, -1)
                if et_2d.device.type != "cpu" or int(et_2d.shape[0]) != s_count:
                    raise ValueError(f"extra group {etag!r} block_table shape {tuple(et_2d.shape)} != seqs {s_count}")
                w_count = max(w_count, int(et_2d.shape[1]))
                extra_norm.append((str(etag), et_2d))

        has_phys, phys_3d = phys_block_tables is not None, None
        if phys_block_tables is not None:
            phys_3d = _normalize_bt_3d(phys_block_tables, "phys_block_tables")
            if tuple(phys_3d.shape) != tuple(bt_3d.shape):
                raise ValueError(f"phys_block_tables shape {tuple(phys_3d.shape)} != block_tables shape {tuple(bt_3d.shape)}")
        wd_count, k_count = _check_cpu_2d(mtp_draft_blocks, "mtp_draft_blocks", s_count), _check_cpu_2d(mtp_accepted_tokens, "mtp_accepted_tokens", s_count)

        with self._lock:
            if self._closed:
                raise RuntimeError("FixedStepRingWriter is closed")
            sp = self._ring.spec
            req_tags_tup = tuple(et for et, _ in extra_norm if et not in sp.group_tags)
            eff_g = g_count if not extra_norm else max(1, *(sp.group_tags.index(et) + 1 for et, _ in extra_norm if et in sp.group_tags), len(sp.group_tags) + len(req_tags_tup))
            if eff_g > sp.max_groups or bool(req_tags_tup) or s_count > sp.max_seqs or w_count > sp.max_blocks_per_seq or t_count > sp.max_tokens or wd_count > sp.max_mtp_draft_blocks or k_count > sp.max_mtp_steps:
                if slot_idx is not None and generation is not None:
                    self.retire_slot(slot_idx, generation)
                self._bump_epoch_locked(req_g=eff_g, req_s=s_count, req_w=w_count, req_t=t_count, req_wd=wd_count, req_k=k_count, req_tags=req_tags_tup or None)
                sp = self._ring.spec
                eff_slot, eff_gen = self._acquire_from_epoch_locked(self._ring, step_id)
            elif slot_idx is not None and generation is not None:
                ep_cur = self._ring
                if not 0 <= slot_idx < ep_cur.spec.ring_depth or not ep_cur.slot_active[slot_idx] or ep_cur.slot_gen[slot_idx] != generation:
                    raise ValueError(f"invalid or unacquired slot=({slot_idx}, gen={generation})")
                eff_slot, eff_gen = slot_idx, generation
            else:
                eff_slot, eff_gen = self._acquire_from_epoch_locked(self._ring, step_id)

            g_count = eff_g if not extra_norm else max(1, *(sp.group_tags.index(et) + 1 for et, _ in extra_norm))
            ep = self._ring
            sv = ep.slots[eff_slot]
            self._clear_stale_tail(ep, eff_slot, g_count, s_count, w_count, t_count, pos_ndim, wd_count, k_count, has_phys)
            if t_count > 0:
                sv.token_ids[:t_count].copy_(token_ids)
                (sv.positions[0, :t_count] if pos_ndim == 1 else sv.positions[:, :t_count]).copy_(positions)
            if s_count > 0:
                sv.seq_lens[:s_count].copy_(seq_lens)
                sv.q_lens[:s_count].copy_(q_lens)
                if cu_seqlens is not None:
                    if int(cu_seqlens.shape[0]) != s_count + 1:
                        raise ValueError(f"cu_seqlens length {cu_seqlens.shape[0]} != {s_count + 1}")
                    sv.cu_seqlens[: s_count + 1].copy_(cu_seqlens)
                else:
                    sv.cu_seqlens[0] = 0
                    torch.cumsum(sv.q_lens[:s_count], 0, out=sv.cu_seqlens[1 : s_count + 1])
                if request_ids is not None:
                    if int(request_ids.shape[0]) != s_count:
                        raise ValueError(f"request_ids length {request_ids.shape[0]} != {s_count}")
                    sv.request_ids[:s_count].copy_(request_ids)
                else:
                    sv.request_ids[:s_count].fill_(-1)
                if w_count > 0:
                    w0 = int(bt_3d.shape[2])
                    if not extra_norm:
                        _copy_clamped(sv.block_tables[:g_count, :s_count, :w_count], bt_3d)
                    else:
                        if g_count > 1:
                            sv.block_tables[:g_count, :s_count, :w_count].zero_()
                        if w0 > 0:
                            _copy_clamped(sv.block_tables[0, :s_count, :w0], bt_3d[0])
                        if w0 < w_count:
                            sv.block_tables[0, :s_count, w0:w_count].zero_()
                        for etag, e_2d in extra_norm:
                            gi, wg = sp.group_tags.index(etag), int(e_2d.shape[1])
                            if wg > 0:
                                _copy_clamped(sv.block_tables[gi, :s_count, :wg], e_2d)
                    mask_view = ep.scratch_bool[:g_count, :s_count, :w_count]
                    torch.gt(sv.block_tables[:g_count, :s_count, :w_count], PAD_BLOCK_SLOT, out=mask_view)
                    torch.sum(mask_view, dim=-1, out=sv.valid_blocks[:g_count, :s_count])
                    if phys_3d is not None:
                        pg_n = int(phys_3d.shape[0])
                        _copy_clamped(sv.phys_block_tables[:pg_n, :s_count, :w0], phys_3d)
                        if w0 < w_count:
                            sv.phys_block_tables[:pg_n, :s_count, w0:w_count].zero_()
                        if pg_n < g_count:
                            sv.phys_block_tables[pg_n:g_count, :s_count, :w_count].zero_()
                else:
                    sv.valid_blocks[:g_count, :s_count].zero_()
                if mtp_draft_blocks is not None and wd_count > 0:
                    _copy_clamped(sv.mtp_draft_blocks[:s_count, :wd_count], mtp_draft_blocks)
                if mtp_draft_kv_lens is not None:
                    sv.mtp_draft_kv_lens[:s_count].copy_(mtp_draft_kv_lens)
                elif wd_count > 0:
                    sv.mtp_draft_kv_lens[:s_count].zero_()
                if mtp_accepted_tokens is not None and k_count > 0:
                    sv.mtp_accepted_tokens[:s_count, :k_count].copy_(mtp_accepted_tokens)
                if mtp_accepted_lens is not None:
                    sv.mtp_accepted_lens[:s_count].copy_(mtp_accepted_lens)
                elif k_count > 0:
                    sv.mtp_accepted_lens[:s_count].zero_()
            else:
                sv.cu_seqlens[0] = 0

            ep.prev_dims[eff_slot] = (g_count, s_count, w_count, t_count, pos_ndim, wd_count, k_count, has_phys)
            header = FixedStepHeader(ep.spec.epoch, eff_slot, eff_gen, mode, s_count, t_count, pos_ndim, g_count, w_count, has_phys, bool(is_target_verify), bool(capture_aux_hidden), bool(skip_wire_hiddens), int(step_id))
            if self._shm_ready:
                return header, None
            tcp_bytes = pack_tcp_step_frame(
                header, mtp_draft_width=wd_count, mtp_steps=k_count,
                token_ids_bytes=tensor_to_bytes(sv.token_ids[:t_count]), positions_bytes=tensor_to_bytes(sv.positions[:pos_ndim, :t_count]),
                seq_lens_bytes=tensor_to_bytes(sv.seq_lens[:s_count]), q_lens_bytes=tensor_to_bytes(sv.q_lens[:s_count]),
                cu_seqlens_bytes=tensor_to_bytes(sv.cu_seqlens[: s_count + 1]), request_ids_bytes=tensor_to_bytes(sv.request_ids[:s_count]),
                block_tables_bytes=tensor_to_bytes(sv.block_tables[:g_count, :s_count, :w_count]) if w_count > 0 else b"",
                phys_block_tables_bytes=tensor_to_bytes(sv.phys_block_tables[:g_count, :s_count, :w_count]) if (has_phys and w_count > 0) else b"",
                valid_blocks_bytes=tensor_to_bytes(sv.valid_blocks[:g_count, :s_count]),
                mtp_draft_blocks_bytes=tensor_to_bytes(sv.mtp_draft_blocks[:s_count, :wd_count]) if wd_count > 0 else b"",
                mtp_draft_kv_lens_bytes=tensor_to_bytes(sv.mtp_draft_kv_lens[:s_count]) if wd_count > 0 else b"",
                mtp_accepted_tokens_bytes=tensor_to_bytes(sv.mtp_accepted_tokens[:s_count, :k_count]) if k_count > 0 else b"",
                mtp_accepted_lens_bytes=tensor_to_bytes(sv.mtp_accepted_lens[:s_count]) if k_count > 0 else b"",
            )
            return header, tcp_bytes

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._ring.close_and_unlink()
            for dr_ep in self._draining_epochs:
                dr_ep.close_and_unlink()
            self._draining_epochs.clear()

    def __enter__(self) -> "FixedStepRingWriter": return self
    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> bool:
        self.close()
        return False
    def __del__(self) -> None: self.close()
