# -*- coding: utf-8 -*-
"""L0 stdlib-only fixed-shape IPC buffer contracts and binary struct codecs (Py3.10/Py3.12).

Zero third-party imports, zero ``dict``/``.get()`` step payloads, zero ``pickle``.
"""

from __future__ import annotations

import array
from dataclasses import dataclass
import struct
import sys
from typing import Any, Optional, Sequence, Tuple, Union

FIXED_RING_MAGIC: int = 0x52545031  # "RTP1"
FIXED_RING_MAGIC_BYTES: bytes = b"RTP1"
FIXED_RING_VERSION: int = 1
NULL_BLOCK_ID: int = -1
PAD_BLOCK_SLOT: int = 0
SLOT_ALIGNMENT: int = 64

METHOD_INIT_FIXED_RING: str = "init_fixed_ring"
RPC_KIND_INIT_FIXED_RING: int = 1
RPC_KIND_FIXED_STEP: int = 2
RPC_KIND_KV_COPY: int = 3
RPC_KIND_KV_TRANSFER: int = 4

MODE_PREFILL, MODE_DECODE, MODE_MIXED = "prefill", "decode", "mixed"
_MODE_CODES = {MODE_PREFILL: 0, MODE_DECODE: 1, MODE_MIXED: 2}
_CODE_MODES = (MODE_PREFILL, MODE_DECODE, MODE_MIXED)

_FLAG_BITS = (1 << 0, 1 << 1, 1 << 2, 1 << 3)
_STEP_OPTS = tuple(1 << i for i in range(16))

_RPC_HDR_STRUCT = struct.Struct("!IIBBHqHI")
_STEP_RPC_STRUCT = struct.Struct("!IIqqIIIIIIII")
_KV_XFER_RPC_STRUCT = struct.Struct("!BIII")
_HEADER_STRUCT = struct.Struct("!IIQIQQBBBBIIII")
_SPEC_STRUCT = struct.Struct("!IIQIIIIIIIQQQQQQQQQQQQQQQI")
_KV_COPY_STRUCT = struct.Struct("!IIIII")
_KV_XFER_STRUCT = struct.Struct("!IIqIIIII")
_TCP_FRAME_STRUCT = struct.Struct("!IIIIIIIIIIIIIIIII")
_MM_HDR_STRUCT = struct.Struct("!IIII")
_U16_STRUCT = struct.Struct("!H")
_U32_STRUCT = struct.Struct("!I")

_BytesLike = Union[bytes, bytearray, memoryview]


@dataclass(frozen=True)
class FixedStepBufferSpec:
    """Layout specification for a pre-allocated POSIX SharedMemory step ring."""

    shm_name: str
    epoch: int
    ring_depth: int
    max_groups: int
    max_seqs: int
    max_blocks_per_seq: int
    max_tokens: int
    max_mtp_draft_blocks: int
    max_mtp_steps: int
    group_tags: Tuple[str, ...]
    group_kernel_bpk: Tuple[int, ...]
    slot_bytes: int
    total_bytes: int
    off_token_ids: int
    off_positions: int
    off_seq_lens: int
    off_q_lens: int
    off_cu_seqlens: int
    off_request_ids: int
    off_block_tables: int
    off_phys_block_tables: int
    off_valid_blocks: int
    off_mtp_draft_blocks: int
    off_mtp_draft_kv_lens: int
    off_mtp_accepted_tokens: int
    off_mtp_accepted_lens: int

    def slot_offset(self, slot_idx: int) -> int:
        if not 0 <= slot_idx < self.ring_depth:
            raise IndexError(f"slot_idx {slot_idx} out of range [0, {self.ring_depth})")
        return slot_idx * self.slot_bytes

    def _pack_nums(self) -> Tuple[int, ...]:
        return (
            self.epoch, self.ring_depth, self.max_groups, self.max_seqs, self.max_blocks_per_seq,
            self.max_tokens, self.max_mtp_draft_blocks, self.max_mtp_steps, self.slot_bytes, self.total_bytes,
            self.off_token_ids, self.off_positions, self.off_seq_lens, self.off_q_lens, self.off_cu_seqlens,
            self.off_request_ids, self.off_block_tables, self.off_phys_block_tables, self.off_valid_blocks,
            self.off_mtp_draft_blocks, self.off_mtp_draft_kv_lens, self.off_mtp_accepted_tokens, self.off_mtp_accepted_lens,
        )


@dataclass(frozen=True)
class FixedStepHeader:
    """Fixed-size per-step metadata descriptor passed alongside SHM ring or TCP fallback."""

    epoch: int
    slot_idx: int
    generation: int
    mode: str
    num_seqs: int
    total_tokens: int
    position_ndim: int
    active_groups: int
    active_block_width: int
    has_phys_blocks: bool = False
    is_target_verify: bool = False
    capture_aux_hidden: bool = False
    skip_wire_hiddens: bool = False
    step_id: int = 0


@dataclass(frozen=True)
class KvCopyBatchHeader:
    """Typed binary batch for ``on_kv_cache_copy(mapping [N, 3], group_tags)``."""

    group_tags: Tuple[str, ...]
    num_ops: int
    mapping_bytes: bytes


@dataclass(frozen=True)
class KvTransferBlockRef:
    """Typed binary block reference for PD KV export/import and IKvTransport."""

    request_id: str
    group_tag: str
    layer_ids: Tuple[int, ...]
    block_ids_i32: bytes
    num_blocks: int
    chunk_id: int


@dataclass(frozen=True)
class TcpStepFrame:
    """Decoded contiguous binary TCP fallback step frame (when SHM is unavailable)."""

    header: FixedStepHeader
    mtp_draft_width: int
    mtp_steps: int
    token_ids_bytes: bytes
    positions_bytes: bytes
    seq_lens_bytes: bytes
    q_lens_bytes: bytes
    cu_seqlens_bytes: bytes
    request_ids_bytes: bytes
    block_tables_bytes: bytes
    phys_block_tables_bytes: bytes
    valid_blocks_bytes: bytes
    mtp_draft_blocks_bytes: bytes
    mtp_draft_kv_lens_bytes: bytes
    mtp_accepted_tokens_bytes: bytes
    mtp_accepted_lens_bytes: bytes


@dataclass(frozen=True)
class FixedInitRingArgs:
    """Typed RPC arguments for ``init_fixed_ring``."""

    spec: FixedStepBufferSpec
    force_tcp: bool = False


@dataclass(frozen=True)
class FixedStepWireParams:
    """Typed binary RPC step envelope carrying ``FixedStepHeader`` or ``TcpStepFrame``."""

    header: FixedStepHeader
    group_tags: Tuple[str, ...] = ("full",)
    tcp_frame: Optional[bytes] = None
    omit_outputs: bool = False
    client_window: int = 1
    cache_device_hidden: bool = False
    skip_wire_hidden: bool = False
    last_token_only: bool = False
    dspark_phase: str = ""
    seed_hiddens_handle: Optional[int] = None
    paired_hiddens_handle: Optional[int] = None
    paired_hidden_rows: Tuple[int, ...] = ()
    defer_round_ids: bool = False
    seed_tokens_from_future_map: bool = False
    mtp_num_tokens: int = 0
    hiddens_wire: Optional[Tuple[bytes, str, Tuple[int, ...]]] = None
    request_slots: Tuple[int, ...] = ()
    mm_features: Tuple[Tuple[bytes, str, Tuple[int, ...]], ...] = ()
    mm_feature_locs: Tuple[int, ...] = ()
    mm_extra_input: Tuple[Tuple[int, ...], ...] = ()
    text_tokens_mask: Tuple[int, ...] = ()
    compute_lm_head: bool = False
    return_sampled_tokens: bool = False
    need_all_logits: bool = False
    is_partial_batch: bool = False
    skip_greedy: bool = False
    last_only_rows: bool = False


@dataclass(frozen=True)
class KvTransferRpcArgs:
    """Typed binary RPC arguments for ``kv_read`` and ``kv_write``."""

    ref: KvTransferBlockRef
    payload: bytes = b""
    wait_for_completion: bool = False


def _align64(nbytes: int) -> int:
    return ((nbytes + (SLOT_ALIGNMENT - 1)) // SLOT_ALIGNMENT) * SLOT_ALIGNMENT


def _as_memoryview(data: _BytesLike, label: str) -> memoryview:
    if type(data) not in (bytes, bytearray, memoryview):
        raise TypeError(f"{label} must be bytes-like, got {type(data).__name__}")
    return memoryview(data)


def _check_magic_version(magic: int, version: int, label: str) -> None:
    if magic != FIXED_RING_MAGIC:
        raise ValueError(f"{label}: invalid magic {magic:#x}, expected {FIXED_RING_MAGIC:#x}")
    if version != FIXED_RING_VERSION:
        raise ValueError(f"{label}: unsupported version {version}, expected {FIXED_RING_VERSION}")


def _unpack_hdr(data: _BytesLike, st: struct.Struct, label: str, *, exact: bool = False) -> Tuple[memoryview, Tuple[Any, ...]]:
    mv = _as_memoryview(data, label)
    if (len(mv) != st.size) if exact else (len(mv) < st.size):
        raise ValueError(f"{label} {'expects' if exact else 'truncated:'} {len(mv)} != {st.size}")
    fields = st.unpack_from(mv, 0)
    _check_magic_version(fields[0], fields[1], label)
    return mv, fields[2:]


def _pack_int_seq(vals: Sequence[int]) -> bytes:
    if not vals:
        return b""
    arr = array.array("i", (int(v) for v in vals))
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def _unpack_int_tuple(mv: memoryview, pos: int, count: int) -> Tuple[Tuple[int, ...], int]:
    if count == 0:
        return (), pos
    end = pos + 4 * count
    if sys.byteorder == "little":
        iv = mv[pos:end].cast("i")
        try:
            return tuple(iv), end
        finally:
            iv.release()
    arr = array.array("i")
    arr.frombytes(mv[pos:end])
    arr.byteswap()
    return tuple(arr), end


def _pack_str_len(s: str, len_struct: struct.Struct, label: str) -> bytes:
    b = s.encode("utf-8")
    if not b:
        raise ValueError(f"{label} must be non-empty")
    return len_struct.pack(len(b)) + b


def _unpack_str_len(mv: memoryview, pos: int, len_struct: struct.Struct, label: str) -> Tuple[str, int]:
    if pos + len_struct.size > len(mv):
        raise ValueError(f"{label} truncated reading length")
    (slen,) = len_struct.unpack_from(mv, pos)
    pos += len_struct.size
    if slen < 1 or pos + slen > len(mv):
        raise ValueError(f"{label} truncated reading string")
    return bytes(mv[pos : pos + slen]).decode("utf-8"), pos + slen


def _unpack_u32(mv: memoryview, pos: int, label: str) -> Tuple[int, int]:
    if pos + 4 > len(mv):
        raise ValueError(f"{label} truncated")
    return _U32_STRUCT.unpack_from(mv, pos)[0], pos + 4


def compute_fixed_step_buffer_spec(
    shm_name: str, *, epoch: int = 0, ring_depth: Optional[int] = None,
    max_seqs: int, max_blocks_per_seq: int, max_tokens: int,
    group_tags: Tuple[str, ...] = ("full",), group_kernel_bpk: Optional[Tuple[int, ...]] = None,
    max_mtp_draft_blocks: int = 0, max_mtp_steps: int = 0, max_in_flight: int = 2,
) -> FixedStepBufferSpec:
    """Compute a 64-byte aligned ``FixedStepBufferSpec`` for a SharedMemory ring."""
    if type(shm_name) is not str or not shm_name:
        raise ValueError(f"shm_name must be non-empty str, got {shm_name!r}")
    if epoch < 0 or max_in_flight < 1:
        raise ValueError(f"epoch={epoch} must be >= 0 and max_in_flight={max_in_flight} >= 1")
    min_depth = max(8, max_in_flight + 2)
    eff_depth = min_depth if ring_depth is None else int(ring_depth)
    if eff_depth < min_depth:
        raise ValueError(f"ring_depth={eff_depth} must be >= max(8, max_in_flight + 2)={min_depth}")
    if max_seqs < 1 or max_blocks_per_seq < 0 or max_tokens < 1 or max_mtp_draft_blocks < 0 or max_mtp_steps < 0:
        raise ValueError(f"invalid capacity bounds: {(max_seqs, max_blocks_per_seq, max_tokens, max_mtp_draft_blocks, max_mtp_steps)}")
    tags = tuple(str(t) for t in group_tags)
    if not tags or any(not t for t in tags) or len(set(tags)) != len(tags):
        raise ValueError(f"group_tags must be unique non-empty strings, got {group_tags!r}")
    max_groups = len(tags)
    bpk = (1,) * max_groups if group_kernel_bpk is None else tuple(int(v) for v in group_kernel_bpk)
    if len(bpk) != max_groups or any(v < 1 for v in bpk):
        raise ValueError(f"group_kernel_bpk must have {max_groups} entries >= 1, got {bpk!r}")
    sizes = (
        max_tokens * 4, 3 * max_tokens * 4, max_seqs * 4, max_seqs * 4, (max_seqs + 1) * 4, max_seqs * 8,
        max_groups * max_seqs * max_blocks_per_seq * 4, max_groups * max_seqs * max_blocks_per_seq * 4,
        max_groups * max_seqs * 4, max_seqs * max_mtp_draft_blocks * 4, max_seqs * 4, max_seqs * max_mtp_steps * 4, max_seqs * 4,
    )
    cursor, offs = 0, []
    for sz in sizes:
        off = _align64(cursor)
        cursor = off + max(0, sz)
        offs.append(off)
    slot_bytes = max(SLOT_ALIGNMENT, _align64(cursor))
    return FixedStepBufferSpec(
        shm_name, int(epoch), eff_depth, max_groups, int(max_seqs), int(max_blocks_per_seq),
        int(max_tokens), int(max_mtp_draft_blocks), int(max_mtp_steps), tags, bpk, slot_bytes, slot_bytes * eff_depth, *offs,
    )


def pack_fixed_step_header(hdr: FixedStepHeader) -> bytes:
    """Serialize ``FixedStepHeader`` into a fixed 56-byte binary header."""
    if min(hdr.epoch, hdr.slot_idx, hdr.generation, hdr.step_id, hdr.num_seqs, hdr.total_tokens, hdr.active_block_width) < 0 or hdr.active_groups < 1:
        raise ValueError(f"FixedStepHeader invalid field: {hdr!r}")
    if hdr.position_ndim not in (1, 3):
        raise ValueError(f"position_ndim must be 1 or 3, got {hdr.position_ndim}")
    if hdr.mode not in _MODE_CODES:
        raise ValueError(f"unsupported step mode {hdr.mode!r}; expected prefill/decode/mixed")
    mode_code = _MODE_CODES[hdr.mode]
    flags = sum(bit for bit, cond in zip(_FLAG_BITS, (hdr.has_phys_blocks, hdr.is_target_verify, hdr.capture_aux_hidden, hdr.skip_wire_hiddens)) if cond)
    return _HEADER_STRUCT.pack(
        FIXED_RING_MAGIC, FIXED_RING_VERSION, hdr.epoch, hdr.slot_idx, hdr.generation, hdr.step_id,
        mode_code, hdr.position_ndim, flags, 0, hdr.num_seqs, hdr.total_tokens, hdr.active_groups, hdr.active_block_width,
    )


def unpack_fixed_step_header(data: _BytesLike) -> FixedStepHeader:
    """Deserialize ``FixedStepHeader`` from a 56-byte binary buffer."""
    _mv, (epoch, slot_idx, generation, step_id, mode_code, pos_ndim, flags, _pad, num_seqs, total_tokens, active_groups, active_block_width) = _unpack_hdr(data, _HEADER_STRUCT, "FixedStepHeader", exact=True)
    if not 0 <= mode_code < len(_CODE_MODES):
        raise ValueError(f"invalid step mode code: {mode_code!r}")
    if pos_ndim not in (1, 3) or active_groups < 1:
        raise ValueError(f"FixedStepHeader invalid dims: pos_ndim={pos_ndim}, active_groups={active_groups}")
    return FixedStepHeader(
        epoch, slot_idx, generation, _CODE_MODES[mode_code], num_seqs, total_tokens, pos_ndim,
        active_groups, active_block_width, *(bool(flags & b) for b in _FLAG_BITS), step_id,
    )


def pack_fixed_step_buffer_spec(spec: FixedStepBufferSpec) -> bytes:
    """Serialize ``FixedStepBufferSpec`` into a contiguous binary payload."""
    name_bytes = spec.shm_name.encode("utf-8")
    if not name_bytes:
        raise ValueError("FixedStepBufferSpec.shm_name must be non-empty")
    if len(spec.group_tags) != spec.max_groups or len(spec.group_kernel_bpk) != spec.max_groups:
        raise ValueError("FixedStepBufferSpec group_tags/group_kernel_bpk length mismatch with max_groups")
    parts = [_SPEC_STRUCT.pack(FIXED_RING_MAGIC, FIXED_RING_VERSION, *spec._pack_nums(), len(name_bytes)), name_bytes]
    for tag, bpk in zip(spec.group_tags, spec.group_kernel_bpk):
        parts.extend((_pack_str_len(tag, _U32_STRUCT, "group tag"), _U32_STRUCT.pack(bpk)))
    return b"".join(parts)


def unpack_fixed_step_buffer_spec(data: _BytesLike) -> FixedStepBufferSpec:
    """Deserialize ``FixedStepBufferSpec`` from a binary payload."""
    mv, fields = _unpack_hdr(data, _SPEC_STRUCT, "FixedStepBufferSpec")
    *nums, name_len = fields
    pos = _SPEC_STRUCT.size
    if name_len < 1 or pos + name_len > len(mv):
        raise ValueError("FixedStepBufferSpec invalid shm_name length")
    shm_name = bytes(mv[pos : pos + name_len]).decode("utf-8")
    pos += name_len
    tags, bpks = [], []
    for _ in range(nums[2]):
        tag, pos = _unpack_str_len(mv, pos, _U32_STRUCT, "FixedStepBufferSpec group")
        bpk, pos = _unpack_u32(mv, pos, "FixedStepBufferSpec bpk")
        tags.append(tag)
        bpks.append(bpk)
    if pos != len(mv):
        raise ValueError(f"FixedStepBufferSpec trailing bytes: {len(mv) - pos}")
    return FixedStepBufferSpec(shm_name, *nums[:8], tuple(tags), tuple(bpks), *nums[8:])


def pack_kv_copy_batch_header(hdr: KvCopyBatchHeader) -> bytes:
    """Serialize ``KvCopyBatchHeader`` into binary wire bytes."""
    expected_bytes = hdr.num_ops * 12
    if len(hdr.mapping_bytes) != expected_bytes:
        raise ValueError(f"KvCopyBatchHeader mapping_bytes length {len(hdr.mapping_bytes)} != {expected_bytes}")
    parts = [_KV_COPY_STRUCT.pack(FIXED_RING_MAGIC, FIXED_RING_VERSION, len(hdr.group_tags), hdr.num_ops, expected_bytes)]
    parts.extend(_pack_str_len(tag, _U32_STRUCT, "KvCopyBatchHeader group tag") for tag in hdr.group_tags)
    parts.append(hdr.mapping_bytes)
    return b"".join(parts)


def unpack_kv_copy_batch_header(data: _BytesLike) -> KvCopyBatchHeader:
    """Deserialize ``KvCopyBatchHeader`` from binary wire bytes."""
    mv, (num_groups, num_ops, mapping_len) = _unpack_hdr(data, _KV_COPY_STRUCT, "KvCopyBatchHeader")
    if mapping_len != num_ops * 12:
        raise ValueError(f"KvCopyBatchHeader mapping_len={mapping_len} != num_ops*12 ({num_ops * 12})")
    pos, tags = _KV_COPY_STRUCT.size, []
    for _ in range(num_groups):
        tag, pos = _unpack_str_len(mv, pos, _U32_STRUCT, "KvCopyBatchHeader tag")
        tags.append(tag)
    if pos + mapping_len != len(mv):
        raise ValueError(f"KvCopyBatchHeader payload size mismatch: expected {pos + mapping_len}, got {len(mv)}")
    return KvCopyBatchHeader(group_tags=tuple(tags), num_ops=num_ops, mapping_bytes=bytes(mv[pos : pos + mapping_len]))


def pack_kv_transfer_block_ref(ref: KvTransferBlockRef) -> bytes:
    """Serialize ``KvTransferBlockRef`` into binary wire bytes."""
    if len(ref.block_ids_i32) != ref.num_blocks * 4:
        raise ValueError(f"block_ids_i32 length {len(ref.block_ids_i32)} != num_blocks*4 ({ref.num_blocks * 4})")
    req_b, tag_b = ref.request_id.encode("utf-8"), ref.group_tag.encode("utf-8")
    hdr = _KV_XFER_STRUCT.pack(FIXED_RING_MAGIC, FIXED_RING_VERSION, ref.chunk_id, ref.num_blocks, len(ref.layer_ids), len(req_b), len(tag_b), len(ref.block_ids_i32))
    return b"".join((hdr, req_b, tag_b, _pack_int_seq(ref.layer_ids), ref.block_ids_i32))


def unpack_kv_transfer_block_ref(data: _BytesLike) -> KvTransferBlockRef:
    """Deserialize ``KvTransferBlockRef`` from binary wire bytes."""
    mv, (chunk_id, num_blocks, num_layers, req_len, tag_len, blk_len) = _unpack_hdr(data, _KV_XFER_STRUCT, "KvTransferBlockRef")
    if blk_len != num_blocks * 4:
        raise ValueError(f"KvTransferBlockRef blk_len={blk_len} != num_blocks*4 ({num_blocks * 4})")
    pos = _KV_XFER_STRUCT.size
    if len(mv) != pos + req_len + tag_len + num_layers * 4 + blk_len:
        raise ValueError(f"KvTransferBlockRef size mismatch: got {len(mv)}")
    req_id = bytes(mv[pos : pos + req_len]).decode("utf-8")
    group_tag = bytes(mv[pos + req_len : pos + req_len + tag_len]).decode("utf-8")
    layers, pos = _unpack_int_tuple(mv, pos + req_len + tag_len, num_layers)
    return KvTransferBlockRef(req_id, group_tag, layers, bytes(mv[pos : pos + blk_len]), num_blocks, chunk_id)


def pack_tcp_step_frame(
    header: FixedStepHeader, *, mtp_draft_width: int = 0, mtp_steps: int = 0,
    token_ids_bytes: _BytesLike = b"", positions_bytes: _BytesLike = b"", seq_lens_bytes: _BytesLike = b"",
    q_lens_bytes: _BytesLike = b"", cu_seqlens_bytes: _BytesLike = b"", request_ids_bytes: _BytesLike = b"",
    block_tables_bytes: _BytesLike = b"", phys_block_tables_bytes: _BytesLike = b"", valid_blocks_bytes: _BytesLike = b"",
    mtp_draft_blocks_bytes: _BytesLike = b"", mtp_draft_kv_lens_bytes: _BytesLike = b"",
    mtp_accepted_tokens_bytes: _BytesLike = b"", mtp_accepted_lens_bytes: _BytesLike = b"",
) -> bytes:
    """Pack a contiguous binary TCP fallback step frame (header + raw array slices)."""
    sections = (
        token_ids_bytes, positions_bytes, seq_lens_bytes, q_lens_bytes, cu_seqlens_bytes, request_ids_bytes,
        block_tables_bytes, phys_block_tables_bytes, valid_blocks_bytes, mtp_draft_blocks_bytes,
        mtp_draft_kv_lens_bytes, mtp_accepted_tokens_bytes, mtp_accepted_lens_bytes,
    )
    prefix = _TCP_FRAME_STRUCT.pack(FIXED_RING_MAGIC, FIXED_RING_VERSION, int(mtp_draft_width), int(mtp_steps), *(len(s) for s in sections))
    return b"".join((prefix, pack_fixed_step_header(header), *(bytes(s) if type(s) is not bytes else s for s in sections)))


def unpack_tcp_step_frame(data: _BytesLike) -> TcpStepFrame:
    """Unpack a binary TCP fallback step frame into ``TcpStepFrame``."""
    mv, (mtp_draft_width, mtp_steps, *lengths) = _unpack_hdr(data, _TCP_FRAME_STRUCT, "TcpStepFrame")
    pos = _TCP_FRAME_STRUCT.size
    if len(mv) < pos + _HEADER_STRUCT.size:
        raise ValueError(f"TcpStepFrame truncated: {len(mv)}")
    header = unpack_fixed_step_header(mv[pos : pos + _HEADER_STRUCT.size])
    pos += _HEADER_STRUCT.size
    if pos + sum(lengths) != len(mv):
        raise ValueError(f"TcpStepFrame size mismatch: expected {pos + sum(lengths)}, got {len(mv)}")
    slices = []
    for n in lengths:
        slices.append(bytes(mv[pos : pos + n]))
        pos += n
    return TcpStepFrame(header, mtp_draft_width, mtp_steps, *slices)


def _pack_wire_tensor(wire: Tuple[bytes, str, Sequence[int]]) -> bytes:
    data, dt, shape = wire
    dt_b = dt.encode("utf-8")
    raw = bytes(data) if type(data) is not bytes else data
    return b"".join((_U32_STRUCT.pack(len(dt_b)), dt_b, _U32_STRUCT.pack(len(shape)), _pack_int_seq(shape), _U32_STRUCT.pack(len(raw)), raw))


def _unpack_wire_tensor(mv: memoryview, pos: int) -> Tuple[Tuple[bytes, str, Tuple[int, ...]], int]:
    dt, pos = _unpack_str_len(mv, pos, _U32_STRUCT, "wire_tensor dtype")
    ndim, pos = _unpack_u32(mv, pos, "wire_tensor ndim")
    shp, pos = _unpack_int_tuple(mv, pos, ndim)
    dlen, pos = _unpack_u32(mv, pos, "wire_tensor dlen")
    return (bytes(mv[pos : pos + dlen]), dt, shp), pos + dlen


def _pack_mm_blob(args: FixedStepWireParams) -> bytes:
    if not (args.mm_features or args.mm_feature_locs or args.mm_extra_input or args.text_tokens_mask):
        return b""
    parts = [_MM_HDR_STRUCT.pack(len(args.mm_features), len(args.mm_feature_locs), len(args.mm_extra_input), len(args.text_tokens_mask))]
    for f in args.mm_features:
        fb = _pack_wire_tensor(f)
        parts.extend((_U32_STRUCT.pack(len(fb)), fb))
    parts.append(_pack_int_seq(args.mm_feature_locs))
    for ex in args.mm_extra_input:
        parts.extend((_U32_STRUCT.pack(len(ex)), _pack_int_seq(ex)))
    parts.append(_pack_int_seq(args.text_tokens_mask))
    return b"".join(parts)


def _unpack_mm_blob(mv: memoryview) -> Tuple[Tuple[Tuple[bytes, str, Tuple[int, ...]], ...], Tuple[int, ...], Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
    if not len(mv):
        return (), (), (), ()
    nf, nl, ne, nt = _MM_HDR_STRUCT.unpack_from(mv, 0)
    pos, feats, extras = _MM_HDR_STRUCT.size, [], []
    for _ in range(nf):
        flen, pos = _unpack_u32(mv, pos, "mm_feature len")
        wt, end_p = _unpack_wire_tensor(mv, pos)
        if end_p != pos + flen:
            raise ValueError("mm_feature blob length mismatch")
        feats.append(wt)
        pos = end_p
    locs, pos = _unpack_int_tuple(mv, pos, nl)
    for _ in range(ne):
        elen, pos = _unpack_u32(mv, pos, "mm_extra len")
        ex, pos = _unpack_int_tuple(mv, pos, elen)
        extras.append(ex)
    tmask, pos = _unpack_int_tuple(mv, pos, nt)
    if pos != len(mv):
        raise ValueError("mm blob trailing bytes")
    return tuple(feats), locs, tuple(extras), tmask


def _pack_rpc_envelope(req_id: int, method: str, kind: int, flags: int, meta: bytes, payload: bytes) -> bytes:
    m_b = method.encode("utf-8")
    return b"".join((_RPC_HDR_STRUCT.pack(FIXED_RING_MAGIC, FIXED_RING_VERSION, kind, flags, len(m_b), int(req_id), len(meta), len(payload)), m_b, meta, payload))


def pack_rpc_init_fixed_ring(req_id: int, args: FixedInitRingArgs, method: str = METHOD_INIT_FIXED_RING) -> bytes:
    return _pack_rpc_envelope(req_id, method, RPC_KIND_INIT_FIXED_RING, int(bool(args.force_tcp)), b"", pack_fixed_step_buffer_spec(args.spec))


def pack_rpc_fixed_step(req_id: int, method: str, args: FixedStepWireParams) -> bytes:
    conds = (
        args.omit_outputs, args.cache_device_hidden, args.skip_wire_hidden, args.last_token_only,
        args.defer_round_ids, args.seed_tokens_from_future_map, args.tcp_frame is not None,
        args.seed_hiddens_handle is not None, args.paired_hiddens_handle is not None, args.hiddens_wire is not None,
        args.compute_lm_head, args.return_sampled_tokens, args.need_all_logits, args.is_partial_batch,
        args.skip_greedy, args.last_only_rows,
    )
    opts = sum(bit for bit, cond in zip(_STEP_OPTS, conds) if cond)
    tcp_b, hw_b = args.tcp_frame or b"", (_pack_wire_tensor(args.hiddens_wire) if args.hiddens_wire is not None else b"")
    mm_b, dspark_b = _pack_mm_blob(args), args.dspark_phase.encode("utf-8")
    tags_b = b"".join(_pack_str_len(t, _U16_STRUCT, "group_tag") for t in args.group_tags)
    meta = _STEP_RPC_STRUCT.pack(
        opts, int(args.client_window), int(args.seed_hiddens_handle or 0), int(args.paired_hiddens_handle or 0),
        int(args.mtp_num_tokens), len(args.group_tags), len(dspark_b), len(tcp_b),
        len(args.paired_hidden_rows), len(args.request_slots), len(hw_b), len(mm_b),
    )
    payload = b"".join((pack_fixed_step_header(args.header), tags_b, dspark_b, tcp_b, _pack_int_seq(args.paired_hidden_rows), _pack_int_seq(args.request_slots), hw_b, mm_b))
    return _pack_rpc_envelope(req_id, method, RPC_KIND_FIXED_STEP, 0, meta, payload)


def pack_rpc_kv_copy(req_id: int, method: str, hdr: KvCopyBatchHeader, layers: Tuple[int, ...] = ()) -> bytes:
    return _pack_rpc_envelope(req_id, method, RPC_KIND_KV_COPY, 0, _U32_STRUCT.pack(len(layers)), pack_kv_copy_batch_header(hdr) + _pack_int_seq(layers))


def pack_rpc_kv_transfer(req_id: int, method: str, args: KvTransferRpcArgs) -> bytes:
    ref_b = pack_kv_transfer_block_ref(args.ref)
    return _pack_rpc_envelope(req_id, method, RPC_KIND_KV_TRANSFER, 0, _KV_XFER_RPC_STRUCT.pack(int(bool(args.wait_for_completion)), len(ref_b), len(args.payload), 0), ref_b + args.payload)


def unpack_rpc_envelope(data: _BytesLike) -> Tuple[int, str, int, Any]:
    """Decode a ``FIXED_RING_MAGIC`` binary RPC frame into ``(req_id, method, kind, typed_args)``."""
    mv, (kind, flags, m_len, req_id, meta_len, pay_len) = _unpack_hdr(data, _RPC_HDR_STRUCT, "RpcEnvelope")
    pos = _RPC_HDR_STRUCT.size
    if pos + m_len + meta_len + pay_len != len(mv):
        raise ValueError("RpcEnvelope size mismatch")
    method = bytes(mv[pos : pos + m_len]).decode("utf-8")
    meta_mv, pay_mv = mv[pos + m_len : pos + m_len + meta_len], mv[pos + m_len + meta_len :]
    if kind == RPC_KIND_INIT_FIXED_RING:
        return req_id, method, kind, FixedInitRingArgs(spec=unpack_fixed_step_buffer_spec(pay_mv), force_tcp=bool(flags & 1))
    if kind == RPC_KIND_FIXED_STEP:
        if len(meta_mv) != _STEP_RPC_STRUCT.size:
            raise ValueError("RpcEnvelope step meta size mismatch")
        opts, cwin, seed_hdl, paired_hdl, mtp_nt, n_tags, ds_len, tcp_len, n_pr, n_rs, hw_len, mm_len = _STEP_RPC_STRUCT.unpack_from(meta_mv, 0)
        hdr = unpack_fixed_step_header(pay_mv[: _HEADER_STRUCT.size])
        p, tags = _HEADER_STRUCT.size, []
        for _ in range(n_tags):
            tag, p = _unpack_str_len(pay_mv, p, _U16_STRUCT, "RpcEnvelope group_tag")
            tags.append(tag)
        dspark_phase = bytes(pay_mv[p : p + ds_len]).decode("utf-8")
        p += ds_len
        tcp_frame = bytes(pay_mv[p : p + tcp_len]) if (opts & _STEP_OPTS[6]) else None
        paired_rows, p = _unpack_int_tuple(pay_mv, p + tcp_len, n_pr)
        req_slots, p = _unpack_int_tuple(pay_mv, p, n_rs)
        hiddens_wire: Optional[Tuple[bytes, str, Tuple[int, ...]]] = None
        if opts & _STEP_OPTS[9]:
            hiddens_wire, end_hw = _unpack_wire_tensor(pay_mv, p)
            if end_hw != p + hw_len:
                raise ValueError("RpcEnvelope hiddens_wire size mismatch")
            p = end_hw
        mm_f, mm_l, mm_e, mm_t = _unpack_mm_blob(pay_mv[p : p + mm_len])
        if p + mm_len != len(pay_mv):
            raise ValueError("RpcEnvelope step payload trailing bytes")
        return req_id, method, kind, FixedStepWireParams(
            header=hdr, group_tags=tuple(tags), tcp_frame=tcp_frame, omit_outputs=bool(opts & _STEP_OPTS[0]),
            client_window=cwin, cache_device_hidden=bool(opts & _STEP_OPTS[1]), skip_wire_hidden=bool(opts & _STEP_OPTS[2]),
            last_token_only=bool(opts & _STEP_OPTS[3]), dspark_phase=dspark_phase,
            seed_hiddens_handle=seed_hdl if (opts & _STEP_OPTS[7]) else None,
            paired_hiddens_handle=paired_hdl if (opts & _STEP_OPTS[8]) else None,
            paired_hidden_rows=paired_rows, defer_round_ids=bool(opts & _STEP_OPTS[4]),
            seed_tokens_from_future_map=bool(opts & _STEP_OPTS[5]), mtp_num_tokens=mtp_nt,
            hiddens_wire=hiddens_wire, request_slots=req_slots, mm_features=mm_f, mm_feature_locs=mm_l,
            mm_extra_input=mm_e, text_tokens_mask=mm_t,
            compute_lm_head=bool(opts & _STEP_OPTS[10]), return_sampled_tokens=bool(opts & _STEP_OPTS[11]),
            need_all_logits=bool(opts & _STEP_OPTS[12]), is_partial_batch=bool(opts & _STEP_OPTS[13]),
            skip_greedy=bool(opts & _STEP_OPTS[14]), last_only_rows=bool(opts & _STEP_OPTS[15]),
        )
    if kind == RPC_KIND_KV_COPY:
        if len(meta_mv) != 4:
            raise ValueError("RpcEnvelope kv_copy meta size mismatch")
        (nl,) = _U32_STRUCT.unpack_from(meta_mv, 0)
        cut = len(pay_mv) - nl * 4
        layers, end_p = _unpack_int_tuple(pay_mv, cut, nl)
        if end_p != len(pay_mv):
            raise ValueError("RpcEnvelope kv_copy trailing bytes")
        return req_id, method, kind, (unpack_kv_copy_batch_header(pay_mv[:cut]), layers)
    if kind == RPC_KIND_KV_TRANSFER:
        if len(meta_mv) != _KV_XFER_RPC_STRUCT.size:
            raise ValueError("RpcEnvelope kv_transfer meta size mismatch")
        wfc, ref_len, kv_len, _ = _KV_XFER_RPC_STRUCT.unpack_from(meta_mv, 0)
        if ref_len + kv_len != len(pay_mv):
            raise ValueError("RpcEnvelope kv_transfer payload size mismatch")
        return req_id, method, kind, KvTransferRpcArgs(ref=unpack_kv_transfer_block_ref(pay_mv[:ref_len]), payload=bytes(pay_mv[ref_len:]), wait_for_completion=bool(wfc))
    raise ValueError(f"unsupported RpcEnvelope kind={kind}")
