# -*- coding: utf-8 -*-
"""L0/L2 CPU unit tests for ``protocol_fixed.py`` and ``FixedStepRingWriter``."""

from __future__ import annotations

from multiprocessing import shared_memory
from unittest.mock import patch

import pytest
import torch

from rtp_llm.tpu.engine.proxy.fixed_step_buffer import (
    FixedStepRingWriter, build_positions_tensor, pack_kv_copy_batch, pack_kv_transfer_ref,
    unpack_kv_copy_mapping_tensor, unpack_kv_transfer_blocks_tensor, validate_kv_copy_mapping_tensor,
)
from rtp_llm.tpu.protocol_fixed import (
    FIXED_RING_MAGIC, FIXED_RING_MAGIC_BYTES, FIXED_RING_VERSION, FixedInitRingArgs, FixedStepHeader,
    FixedStepWireParams, KvCopyBatchHeader, KvTransferBlockRef, KvTransferRpcArgs, MODE_DECODE, MODE_PREFILL,
    NULL_BLOCK_ID, PAD_BLOCK_SLOT, RPC_KIND_FIXED_STEP, RPC_KIND_INIT_FIXED_RING, RPC_KIND_KV_COPY,
    RPC_KIND_KV_TRANSFER, SLOT_ALIGNMENT, compute_fixed_step_buffer_spec, pack_fixed_step_buffer_spec,
    pack_fixed_step_header, pack_kv_copy_batch_header, pack_kv_transfer_block_ref, pack_rpc_fixed_step,
    pack_rpc_init_fixed_ring, pack_rpc_kv_copy, pack_rpc_kv_transfer, unpack_fixed_step_buffer_spec,
    unpack_fixed_step_header, unpack_kv_copy_batch_header, unpack_kv_transfer_block_ref,
    unpack_rpc_envelope, unpack_tcp_step_frame,
)

_i32 = lambda v: torch.tensor(v, dtype=torch.int32)


def _acquire_slot(writer: FixedStepRingWriter, step_id: int):
    with writer._lock:
        if writer._closed:
            raise RuntimeError("FixedStepRingWriter is closed")
        return writer._acquire_from_epoch_locked(writer._ring, step_id)


def _retire_all_active(writer: FixedStepRingWriter) -> int:
    with writer._lock:
        if writer._closed:
            return 0
        ep, retired = writer._ring, 0
        for idx in range(ep.spec.ring_depth):
            if ep.slot_active[idx]:
                ep.slot_active[idx], ep.slot_step_id[idx] = False, -1
                retired += 1
        ep.active_count = 0
        for dr_ep in writer._draining_epochs:
            retired += dr_ep.active_count
            dr_ep.close_and_unlink()
        writer._draining_epochs.clear()
        return retired


def _read_shm_slot_views(shm: shared_memory.SharedMemory, spec, slot_idx: int):
    base = spec.slot_offset(slot_idx)
    g, s, p, t = spec.max_groups, spec.max_seqs, spec.max_blocks_per_seq, spec.max_tokens
    wd, k = spec.max_mtp_draft_blocks, spec.max_mtp_steps
    buf = shm.buf
    assert buf is not None
    return {
        "token_ids": torch.frombuffer(buf, dtype=torch.int32, count=t, offset=base + spec.off_token_ids).clone(),
        "positions": torch.frombuffer(buf, dtype=torch.int32, count=3 * t, offset=base + spec.off_positions).view(3, t).clone(),
        "seq_lens": torch.frombuffer(buf, dtype=torch.int32, count=s, offset=base + spec.off_seq_lens).clone(),
        "q_lens": torch.frombuffer(buf, dtype=torch.int32, count=s, offset=base + spec.off_q_lens).clone(),
        "cu_seqlens": torch.frombuffer(buf, dtype=torch.int32, count=s + 1, offset=base + spec.off_cu_seqlens).clone(),
        "request_ids": torch.frombuffer(buf, dtype=torch.int64, count=s, offset=base + spec.off_request_ids).clone(),
        "block_tables": torch.frombuffer(buf, dtype=torch.int32, count=g * s * p, offset=base + spec.off_block_tables).view(g, s, p).clone(),
        "phys_block_tables": torch.frombuffer(buf, dtype=torch.int32, count=g * s * p, offset=base + spec.off_phys_block_tables).view(g, s, p).clone(),
        "valid_blocks": torch.frombuffer(buf, dtype=torch.int32, count=g * s, offset=base + spec.off_valid_blocks).view(g, s).clone(),
        "mtp_draft_blocks": torch.frombuffer(buf, dtype=torch.int32, count=s * wd, offset=base + spec.off_mtp_draft_blocks).view(s, wd).clone() if wd > 0 else torch.empty((s, 0), dtype=torch.int32),
        "mtp_draft_kv_lens": torch.frombuffer(buf, dtype=torch.int32, count=s, offset=base + spec.off_mtp_draft_kv_lens).clone(),
        "mtp_accepted_tokens": torch.frombuffer(buf, dtype=torch.int32, count=s * k, offset=base + spec.off_mtp_accepted_tokens).view(s, k).clone() if k > 0 else torch.empty((s, 0), dtype=torch.int32),
        "mtp_accepted_lens": torch.frombuffer(buf, dtype=torch.int32, count=s, offset=base + spec.off_mtp_accepted_lens).clone(),
    }


def test_spec_layout_alignment_and_struct_roundtrips() -> None:
    spec = compute_fixed_step_buffer_spec(
        "rtp_test_ring_0", epoch=3, max_seqs=16, max_blocks_per_seq=64, max_tokens=512,
        group_tags=("full", "linear"), group_kernel_bpk=(2, 1), max_mtp_draft_blocks=8, max_mtp_steps=5, max_in_flight=4,
    )
    assert spec.ring_depth == 8 and spec.max_groups == 2 and spec.slot_bytes % SLOT_ALIGNMENT == 0 and spec.total_bytes == spec.slot_bytes * spec.ring_depth
    offsets = (
        spec.off_token_ids, spec.off_positions, spec.off_seq_lens, spec.off_q_lens, spec.off_cu_seqlens,
        spec.off_request_ids, spec.off_block_tables, spec.off_phys_block_tables, spec.off_valid_blocks,
        spec.off_mtp_draft_blocks, spec.off_mtp_draft_kv_lens, spec.off_mtp_accepted_tokens, spec.off_mtp_accepted_lens,
    )
    assert all(off % SLOT_ALIGNMENT == 0 for off in offsets) and offsets == tuple(sorted(offsets))

    assert compute_fixed_step_buffer_spec("rtp_test_ring_1", max_seqs=4, max_blocks_per_seq=8, max_tokens=16, max_in_flight=10).ring_depth == 12
    with pytest.raises(ValueError, match="ring_depth"):
        compute_fixed_step_buffer_spec("bad", ring_depth=4, max_seqs=4, max_blocks_per_seq=8, max_tokens=16, max_in_flight=2)
    assert unpack_fixed_step_buffer_spec(pack_fixed_step_buffer_spec(spec)) == spec

    hdr = FixedStepHeader(
        epoch=3, slot_idx=5, generation=42, mode=MODE_PREFILL, num_seqs=4, total_tokens=128, position_ndim=3,
        active_groups=2, active_block_width=17, has_phys_blocks=True, is_target_verify=True, capture_aux_hidden=False,
        skip_wire_hiddens=True, step_id=999,
    )
    assert unpack_fixed_step_header(pack_fixed_step_header(hdr)) == hdr
    bad_hdr = bytearray(pack_fixed_step_header(hdr))
    bad_hdr[0] ^= 0xFF
    with pytest.raises(ValueError, match="invalid magic"):
        unpack_fixed_step_header(bytes(bad_hdr))

    copy_hdr = KvCopyBatchHeader(group_tags=("full", "linear"), num_ops=2, mapping_bytes=pack_kv_copy_batch(_i32([[0, 3, 7], [1, 4, 8]]), ("full", "linear")).mapping_bytes)
    assert unpack_kv_copy_batch_header(pack_kv_copy_batch_header(copy_hdr)) == copy_hdr
    xfer_ref = pack_kv_transfer_ref("req-42", "full", (0, 2, 4), _i32([11, 22, 33]), chunk_id=7)
    assert unpack_kv_transfer_block_ref(pack_kv_transfer_block_ref(xfer_ref)) == xfer_ref
    assert FIXED_RING_MAGIC == 0x52545031 and FIXED_RING_VERSION == 1


def test_ring_wraparound_and_retirement_safety() -> None:
    with FixedStepRingWriter(max_seqs=4, max_blocks_per_seq=8, max_tokens=32, group_tags=("full",), max_in_flight=2) as writer:
        assert writer.spec.ring_depth == 8
        acquired = [_acquire_slot(writer, 100 + i) for i in range(8)]
        assert len({s for s, _ in acquired}) == 8 and writer._ring.active_count == 8
        with pytest.raises(RuntimeError, match="unretired active slot"):
            _acquire_slot(writer, 200)

        writer.retire_slot(*acquired[3])
        writer.retire_slot(*acquired[0])
        assert writer._ring.active_count == 6
        s_a, g_a = _acquire_slot(writer, 201)
        s_b, g_b = _acquire_slot(writer, 202)
        assert {s_a, s_b} == {0, 3}
        with pytest.raises(ValueError, match="retire_slot mismatch"):
            writer.retire_slot(*acquired[0])
        with pytest.raises(ValueError, match="retire_slot mismatch"):
            writer.retire_slot(s_a, g_a + 999)

        writer.retire_slot(s_a, g_a)
        writer.retire_slot(s_b, g_b)
        for idx in (1, 2, 4, 5, 6, 7):
            writer.retire_slot(*acquired[idx])
        assert writer._ring.active_count == 0

        shm_r = shared_memory.SharedMemory(name=writer.spec.shm_name, create=False)
        try:
            in_flight = []
            for step in range(25):
                hdr, tcp = writer.write_step_inplace(
                    step_id=step, mode=MODE_DECODE, token_ids=torch.full((4,), 1000 + step, dtype=torch.int32),
                    positions=torch.arange(4, dtype=torch.int32), seq_lens=_i32([step, step + 1]),
                    q_lens=_i32([2, 2]), block_tables=_i32([[step + 1, step + 2], [step + 3, NULL_BLOCK_ID]]),
                )
                assert tcp is None
                in_flight.append((hdr, step))
                for fh, fstep in in_flight:
                    assert torch.equal(_read_shm_slot_views(shm_r, writer.spec, fh.slot_idx)["token_ids"][:4], torch.full((4,), 1000 + fstep, dtype=torch.int32))
                if len(in_flight) >= 3:
                    oldest_hdr, _ = in_flight.pop(0)
                    writer.retire_slot(oldest_hdr.slot_idx, oldest_hdr.generation)
            for fh, _ in in_flight:
                writer.retire_slot(fh.slot_idx, fh.generation)
        finally:
            shm_r.close()


def test_inplace_copy_clamping_tail_clear_mrope_mtp_and_zero_tolist() -> None:
    with FixedStepRingWriter(max_seqs=6, max_blocks_per_seq=8, max_tokens=24, group_tags=("full", "linear"), group_kernel_bpk=(2, 1), max_mtp_draft_blocks=4, max_mtp_steps=3, max_in_flight=2) as writer:
        shm_r = shared_memory.SharedMemory(name=writer.spec.shm_name, create=False)
        try:
            with patch.object(torch.Tensor, "tolist", side_effect=AssertionError(".tolist() is forbidden")):
                slot0, gen0 = _acquire_slot(writer, 1)
                bt_3d = _i32([[[5, 6, NULL_BLOCK_ID, NULL_BLOCK_ID], [9, 10, 11, 12], [1, NULL_BLOCK_ID, NULL_BLOCK_ID, NULL_BLOCK_ID]], [[2, NULL_BLOCK_ID, NULL_BLOCK_ID, NULL_BLOCK_ID], [4, 5, NULL_BLOCK_ID, NULL_BLOCK_ID], [NULL_BLOCK_ID] * 4]])
                phys_3d, mrope_pos, tok_ids = bt_3d.clone(), torch.arange(30, dtype=torch.int32).view(3, 10), torch.arange(100, 110, dtype=torch.int32)
                seq_lens, q_lens, rids = _i32([128, 256, 0]), _i32([3, 5, 2]), torch.tensor([7001, 7002, 7003], dtype=torch.int64)
                mtp_db, mtp_dkl, mtp_acc, mtp_al = _i32([[1, 2, NULL_BLOCK_ID], [3, 4, 5], [NULL_BLOCK_ID] * 3]), _i32([10, 20, 0]), _i32([[11, 12], [21, 22], [31, 0]]), _i32([2, 2, 1])

                hdr, tcp = writer.write_step_inplace(
                    step_id=1, mode=MODE_PREFILL, token_ids=tok_ids, positions=mrope_pos, seq_lens=seq_lens, q_lens=q_lens,
                    block_tables=bt_3d, phys_block_tables=phys_3d, request_ids=rids, mtp_draft_blocks=mtp_db,
                    mtp_draft_kv_lens=mtp_dkl, mtp_accepted_tokens=mtp_acc, mtp_accepted_lens=mtp_al, slot_idx=slot0,
                    generation=gen0, is_target_verify=True, capture_aux_hidden=True, skip_wire_hiddens=True,
                )
                assert tcp is None and (hdr.slot_idx, hdr.generation) == (slot0, gen0)
                assert (hdr.position_ndim, hdr.active_groups, hdr.active_block_width) == (3, 2, 4)
                assert hdr.has_phys_blocks and hdr.is_target_verify and hdr.capture_aux_hidden and hdr.skip_wire_hiddens

                snap, expected_bt = _read_shm_slot_views(shm_r, writer.spec, slot0), bt_3d.clamp_min(PAD_BLOCK_SLOT)
                assert snap["token_ids"][:10].eq(tok_ids).all() and snap["positions"][:, :10].eq(mrope_pos).all()
                assert snap["cu_seqlens"][:4].eq(_i32([0, 3, 8, 10])).all() and snap["request_ids"][:3].eq(rids).all()
                assert snap["block_tables"][:2, :3, :4].eq(expected_bt).all() and snap["phys_block_tables"][:2, :3, :4].eq(expected_bt).all()
                assert snap["valid_blocks"][:2, :3].eq(_i32([[2, 4, 1], [1, 2, 0]])).all()
                assert snap["mtp_draft_blocks"][:3, :3].eq(mtp_db.clamp_min(0)).all() and snap["mtp_draft_kv_lens"][:3].eq(mtp_dkl).all()
                assert snap["mtp_accepted_tokens"][:3, :2].eq(mtp_acc).all() and snap["mtp_accepted_lens"][:3].eq(mtp_al).all()

                writer.retire_slot(slot0, gen0)
                for k_step in range(writer.spec.ring_depth - 1):
                    sh, _ = writer.write_step_inplace(step_id=10 + k_step, mode=MODE_DECODE, token_ids=_i32([55]), positions=_i32([0]), seq_lens=_i32([1]), q_lens=_i32([1]), block_tables=_i32([[1]]))
                    writer.retire_slot(sh.slot_idx, sh.generation)

                hdr2, _ = writer.write_step_inplace(step_id=99, mode=MODE_DECODE, token_ids=_i32([77, 88]), positions=_i32([5, 6]), seq_lens=_i32([5]), q_lens=_i32([2]), block_tables=_i32([[15]]))
                assert hdr2.slot_idx == slot0
                snap2 = _read_shm_slot_views(shm_r, writer.spec, slot0)
                assert snap2["token_ids"][:2].eq(_i32([77, 88])).all() and snap2["token_ids"][2:10].eq(0).all()
                assert snap2["positions"][0, :2].eq(_i32([5, 6])).all() and snap2["positions"][1:, :10].eq(0).all()
                assert snap2["block_tables"][:2, :3, :4].sum().item() == 15 and snap2["phys_block_tables"][:2, :3, :4].eq(0).all()
                assert snap2["mtp_draft_blocks"][:3, :3].eq(0).all() and snap2["mtp_accepted_tokens"][:3, :2].eq(0).all()
                writer.retire_slot(hdr2.slot_idx, hdr2.generation)

                pack_kv_copy_batch(_i32([[0, 1, 2]]), ("full",))
                pack_kv_transfer_ref("r1", "full", (0, 1), _i32([3, 4]), 0)
        finally:
            shm_r.close()


def test_epoch_resize_drains_old_shm_after_retirement() -> None:
    writer = FixedStepRingWriter(max_seqs=2, max_blocks_per_seq=4, max_tokens=8, group_tags=("full",), max_in_flight=2)
    try:
        old_shm_name = writer.spec.shm_name
        assert writer.spec.epoch == 0
        hdr0, _ = writer.write_step_inplace(step_id=1, mode=MODE_DECODE, token_ids=_i32([1, 2]), positions=_i32([0, 1]), seq_lens=_i32([1, 1]), q_lens=_i32([1, 1]), block_tables=_i32([[1, 2], [3, 4]]))
        assert hdr0.epoch == 0

        hdr1, _ = writer.write_step_inplace(step_id=2, mode=MODE_PREFILL, token_ids=torch.arange(16, dtype=torch.int32), positions=torch.arange(16, dtype=torch.int32), seq_lens=_i32([0, 0, 0]), q_lens=_i32([6, 5, 5]), block_tables=torch.arange(1, 19, dtype=torch.int32).view(3, 6))
        assert (hdr1.epoch, writer.spec.epoch) == (1, 1) and writer.spec.max_tokens >= 16 and writer.spec.max_blocks_per_seq >= 6 and writer.spec.max_seqs >= 3 and len(writer._draining_epochs) == 1

        old_attach = shared_memory.SharedMemory(name=old_shm_name, create=False)
        old_attach.close()
        writer.retire_slot(hdr0.slot_idx, hdr0.generation)
        assert len(writer._draining_epochs) == 0
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=old_shm_name, create=False)
        writer.retire_slot(hdr1.slot_idx, hdr1.generation)
    finally:
        writer.close()


def test_tcp_fallback_and_ctypes_helpers_and_unlink() -> None:
    writer = FixedStepRingWriter(max_seqs=4, max_blocks_per_seq=6, max_tokens=16, group_tags=("full", "linear"), max_mtp_draft_blocks=2, max_mtp_steps=2, shm_ready=False)
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=writer.spec.shm_name, create=False)

    with patch.object(torch.Tensor, "tolist", side_effect=AssertionError(".tolist() forbidden")):
        bt, toks, pos = _i32([[[10, NULL_BLOCK_ID], [20, 30]], [[5, NULL_BLOCK_ID], [6, 7]]]), _i32([11, 22, 33, 44]), torch.arange(12, dtype=torch.int32).view(3, 4)
        hdr, frame_bytes = writer.write_step_inplace(
            step_id=7, mode=MODE_PREFILL, token_ids=toks, positions=pos, seq_lens=_i32([0, 4]), q_lens=_i32([2, 2]),
            block_tables=bt, mtp_draft_blocks=_i32([[1, 2], [3, NULL_BLOCK_ID]]), mtp_accepted_tokens=_i32([[9, 8], [7, 6]]),
        )
    assert frame_bytes is not None
    frame = unpack_tcp_step_frame(frame_bytes)
    assert frame.header == hdr and torch.frombuffer(bytearray(frame.token_ids_bytes), dtype=torch.int32).eq(toks).all()
    assert torch.frombuffer(bytearray(frame.positions_bytes), dtype=torch.int32).view(3, 4).eq(pos).all()
    assert torch.frombuffer(bytearray(frame.block_tables_bytes), dtype=torch.int32).view(2, 2, 2).eq(bt.clamp_min(PAD_BLOCK_SLOT)).all()
    writer.retire_slot(hdr.slot_idx, hdr.generation)
    writer.close()

    strided_map = _i32([[0, 1, 2, 99], [1, 3, 4, 99], [0, 5, 6, 99]])[:, :3]
    assert not strided_map.is_contiguous() and unpack_kv_copy_mapping_tensor(pack_kv_copy_batch(strided_map, ("full", "linear"))).eq(strided_map.contiguous()).all()
    assert unpack_kv_copy_mapping_tensor(pack_kv_copy_batch(torch.empty((0, 3), dtype=torch.int32), ("full",))).shape == (0, 3)
    assert unpack_kv_transfer_blocks_tensor(pack_kv_transfer_ref("req-9", "linear", (1, 3, 5), _i32([8, 9, 10]), 2)).eq(_i32([8, 9, 10])).all()

    shm_writer = FixedStepRingWriter(max_seqs=2, max_blocks_per_seq=4, max_tokens=8, shm_ready=True)
    live_name = shm_writer.spec.shm_name
    shared_memory.SharedMemory(name=live_name, create=False).close()
    shm_writer.close()
    shm_writer.close()
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=live_name, create=False)


@pytest.mark.parametrize("kind", ["init", "step", "kv_copy", "kv_xfer"])
def test_rpc_envelopes_roundtrip(kind: str) -> None:
    if kind == "init":
        spec = compute_fixed_step_buffer_spec("rtp_rpc_spec", epoch=2, max_seqs=4, max_blocks_per_seq=4, max_tokens=8)
        raw_init = pack_rpc_init_fixed_ring(11, FixedInitRingArgs(spec=spec, force_tcp=True))
        assert raw_init[:4] == FIXED_RING_MAGIC_BYTES
        assert unpack_rpc_envelope(raw_init) == (11, "init_fixed_ring", RPC_KIND_INIT_FIXED_RING, FixedInitRingArgs(spec=spec, force_tcp=True))
    elif kind == "step":
        hdr = FixedStepHeader(epoch=2, slot_idx=1, generation=9, mode=MODE_DECODE, num_seqs=1, total_tokens=1, position_ndim=1, active_groups=1, active_block_width=2, step_id=5)
        wire = FixedStepWireParams(
            header=hdr, group_tags=("full",), tcp_frame=b"tcp", client_window=2, cache_device_hidden=True,
            dspark_phase="commit", seed_hiddens_handle=77, hiddens_wire=(b"\x01\x02", "bfloat16", (1, 1)),
            mm_features=((b"\x03\x04", "float32", (1, 1)),), mm_feature_locs=(0,), mm_extra_input=((1, 2),), text_tokens_mask=(1,),
        )
        assert unpack_rpc_envelope(pack_rpc_fixed_step(12, "forward_submit", wire)) == (12, "forward_submit", RPC_KIND_FIXED_STEP, wire)
    elif kind == "kv_copy":
        chdr = KvCopyBatchHeader(group_tags=("full",), num_ops=1, mapping_bytes=b"\x00\x00\x00\x00\x01\x00\x00\x00\x02\x00\x00\x00")
        assert unpack_rpc_envelope(pack_rpc_kv_copy(13, "kv_copy", chdr, (0, 2))) == (13, "kv_copy", RPC_KIND_KV_COPY, (chdr, (0, 2)))
    else:
        xref = KvTransferBlockRef(request_id="r1", group_tag="linear", layer_ids=(1,), block_ids_i32=b"\x05\x00\x00\x00", num_blocks=1, chunk_id=0)
        xargs = KvTransferRpcArgs(ref=xref, payload=b"kv", wait_for_completion=True)
        assert unpack_rpc_envelope(pack_rpc_kv_transfer(14, "kv_write", xargs)) == (14, "kv_write", RPC_KIND_KV_TRANSFER, xargs)


def test_tensor_builders_and_ring_retire_helpers() -> None:
    pos_1d = build_positions_tensor(None, 5, torch.tensor([4, 0], dtype=torch.int32), torch.tensor([3, 2], dtype=torch.int32))
    assert pos_1d.tolist() == [4, 5, 6, 0, 1]
    pos_3d = build_positions_tensor(torch.arange(15, dtype=torch.int32), 5, torch.tensor([0], dtype=torch.int32), torch.tensor([5], dtype=torch.int32))
    assert pos_3d.shape == (3, 5)
    validate_kv_copy_mapping_tensor(torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32), 4)
    with pytest.raises(ValueError, match="unique"):
        validate_kv_copy_mapping_tensor(torch.tensor([[0, 1, 2], [0, 3, 2]], dtype=torch.int32), 4)

    with FixedStepRingWriter(max_seqs=2, max_blocks_per_seq=4, max_tokens=8, shm_ready=False) as w:
        s0, g0 = _acquire_slot(w, 1)
        assert w.retire_slot_if_active(s0, g0) is True and w.retire_slot_if_active(s0, g0) is False
        _acquire_slot(w, 2)
        assert _retire_all_active(w) == 1 and w._ring.active_count == 0
