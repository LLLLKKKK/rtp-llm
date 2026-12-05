# -*- coding: utf-8 -*-
"""Host metadata packing and SSOT unpacking helpers for GLM-5.3 SPMD trunk."""
from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.runtime import bf16_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind
from rtp_llm.tpu.worker.models.glm53.config import (
    OOB_PAGE,
    PAGE_SIZE,
    TAG_INDEXER_KV,
    TAG_MLA_KV,
    TOPK,
    BindingError,
    DsaStepMeta,
    Glm53StepMeta,
    build_step_meta,
    pack_step_meta,
    step_meta_layout,
)
# spmd_mesh imported above

__all__ = [
    "_i32_wire",
    "_pack_step_meta_np",
    "_pack_tok_meta",
    "_pack_tok_meta_np",
    "_reorder_step_and_slots",
    "_slotted_step_for_pack",
    "_unpack_ssot_view",
    "_unpack_ssot_view_np",
    "_unpack_step_meta",
]


def _i32_wire(arr: Any, rows: int) -> Tuple[bytes, str, List[int]]:
    import numpy as np

    host_a = np.asarray(spmd_mesh.to_host_np(sbind.require_worker_jax()[0], arr), np.int32)[: int(rows)]
    return (np.ascontiguousarray(host_a).tobytes(), "int32", [int(host_a.shape[0]), TOPK])


def _unpack_step_meta(meta_flat: Any, t_b: int, s_b: int, p_b: int) -> Glm53StepMeta:
    lay = step_meta_layout(t_b, s_b, p_b)
    return Glm53StepMeta(
        *(
            meta_flat[lay[k][0] : lay[k][1]]
            for k in ("tok", "pos", "seq_lens", "q_lens", "cu_q_lens", "page_indices", "distribution", "scalars")
        )
    )


def _pack_tok_meta(
    token_ids: Sequence[int],
    positions: Sequence[int],
    step: DsaStepMeta,
    t_b: int,
    *,
    uses_cp: bool,
    cp_size: int,
    cp_zigzag: bool,
) -> Any:
    import numpy as np

    arr, total = np.zeros((int(t_b), 4), np.int32), int(step.total_tokens)
    cu, seq_ids = np.asarray(step.cu_q_lens, np.int32), np.zeros((total,), np.int32)
    for s in range(int(step.num_seqs)):
        seq_ids[int(cu[s]) : int(cu[s + 1])] = s
    arr[:total, 0] = np.asarray(token_ids[:total], np.int32)
    arr[:total, 1] = np.asarray(positions[:total], np.int32)
    arr[:total, 2] = seq_ids
    arr[:total, 3] = 1
    return (
        spmd_mesh.cp_shard_sequence(arr, cp_size, seq_axis=0, zigzag=True)
        if (uses_cp and cp_size > 1 and cp_zigzag)
        else arr
    )


def _pack_tok_meta_np(
    token_ids: Any,
    positions: Any,
    step: DsaStepMeta,
    t_b: int,
    *,
    uses_cp: bool,
    cp_size: int,
    cp_zigzag: bool,
) -> Any:
    """Vectorized numpy implementation matching ``_pack_tok_meta`` byte-for-byte."""
    import numpy as np

    arr = np.zeros((int(t_b), 4), np.int32)
    total = int(step.total_tokens)
    n_seq = int(step.num_seqs)
    if total > 0 and n_seq > 0:
        cu = np.asarray(step.cu_q_lens, np.int32)
        q_counts = np.maximum(0, cu[1 : n_seq + 1] - cu[:n_seq])
        sum_q = int(np.sum(q_counts))
        if int(cu[0]) == 0 and sum_q == total:
            seq_ids = np.repeat(np.arange(n_seq, dtype=np.int32), q_counts)
        else:
            seq_ids = np.zeros((total,), np.int32)
            for s in range(n_seq):
                seq_ids[int(cu[s]) : int(cu[s + 1])] = s
        tok_arr = np.asarray(token_ids, np.int32)[:total]
        pos_arr = np.asarray(positions, np.int32)[:total]
        arr[:total, 0] = tok_arr
        arr[:total, 1] = pos_arr
        arr[:total, 2] = seq_ids
        arr[:total, 3] = 1
    if uses_cp and cp_size > 1 and cp_zigzag:
        return spmd_mesh.cp_shard_sequence(arr, cp_size, seq_axis=0, zigzag=True)
    return arr


def _pack_step_meta_np(
    t_b: int,
    s_b: int,
    p_b: int,
    step: DsaStepMeta,
    token_ids: Any,
    positions: Any,
) -> Any:
    """Vectorized host step-meta pack matching ``config.pack_step_meta`` byte-for-byte."""
    return pack_step_meta(t_b, s_b, p_b, step, token_ids, positions)


def _extract_ssot_raw(
    ssot: Any,
    view: Any,
    tot: int,
    n_s: int,
    jax_mod: Any,
) -> Tuple[Any, Any, Any, Any, Any, int]:
    import numpy as np

    if ssot is not None:
        ri = int(view.ring_idx)
        toks_np = np.asarray(ssot._host_tok_ids[ri, :tot], dtype=np.int32)
        pos_row = ssot._host_positions[ri, 0, :tot] if len(ssot._host_positions.shape) == 3 else ssot._host_positions[ri, :tot]
        pos_np = np.asarray(pos_row, dtype=np.int32)
        cu_np = np.asarray(ssot._host_cu_q[ri, : n_s + 1], dtype=np.int32)
        kv_np = np.asarray(ssot._host_kv_ends[ri, :n_s], dtype=np.int32)
        p_act = max(1, min(int(ssot.spec.p_max), int(ssot._prev_active_cols[ri])))
        raw_bt = np.asarray(ssot._host_bt[ri, :n_s, :p_act], dtype=np.int32)
        return toks_np, pos_np, cu_np, kv_np, raw_bt, p_act

    toks_np = np.asarray(spmd_mesh.to_host_np(jax_mod, view.token_ids_d[:tot]), dtype=np.int32)
    pos_d = view.positions_d[0] if len(view.positions_d.shape) == 2 else view.positions_d
    pos_np = np.asarray(spmd_mesh.to_host_np(jax_mod, pos_d[:tot]), dtype=np.int32)
    cu_np = np.asarray(spmd_mesh.to_host_np(jax_mod, view.cu_q_d[: n_s + 1]), dtype=np.int32)
    kv_np = np.asarray(spmd_mesh.to_host_np(jax_mod, view.kv_ends_d[:n_s]), dtype=np.int32)
    raw_bt = np.asarray(spmd_mesh.to_host_np(jax_mod, view.block_table_d[:n_s]), dtype=np.int32)
    p_act = int(raw_bt.shape[1]) if raw_bt.ndim == 2 else 1
    return toks_np, pos_np, cu_np, kv_np, raw_bt, p_act


def _unpack_ssot_view_np(
    ssot: Any,
    view: Any,
    total_tokens: int,
    num_seqs: int,
    *,
    num_blocks: Mapping[str, int],
    page_size: int,
    jax_mod: Any,
) -> Tuple[Any, Any, DsaStepMeta]:
    """Vectorized SSOT host unpack (no ``.tolist()`` / per-seq Python loops)."""
    import numpy as np

    tot, n_s, ps = int(total_tokens), int(num_seqs), int(page_size)
    toks_np, pos_np, cu_np, kv_np, raw_bt, p_act = _extract_ssot_raw(ssot, view, tot, n_s, jax_mod)
    if int(cu_np.shape[0]) != n_s + 1 or (n_s >= 0 and int(cu_np[0]) != 0):
        raise BindingError(f"inconsistent cu_seqlens({int(cu_np.shape[0])}) / kv_lens({n_s})")
    q_lens = np.diff(cu_np).astype(np.int32) if n_s > 0 else np.zeros((0,), np.int32)
    if n_s > 0 and bool(np.any(q_lens <= 0)):
        raise BindingError(f"non-positive q_lens: {q_lens.tolist()}")
    lim_m, lim_i = int(num_blocks[TAG_MLA_KV]), int(num_blocks[TAG_INDEXER_KV])
    if n_s == 0:
        pi_flat = np.full((0,), OOB_PAGE, np.int32)
        return toks_np, pos_np, DsaStepMeta(kv_np, q_lens, cu_np, pi_flat, 0, int(cu_np[0]), 1, (0, 0, 0), kv_np, ps)

    need = (kv_np + ps - 1) // ps
    if bool(np.any(need > p_act)):
        bad_i = int(np.argmax(need > p_act))
        raise BindingError(f"seq {bad_i}: block_table len {p_act} < required pages {int(need[bad_i])}")
    raw_2d = raw_bt.reshape(n_s, p_act)
    col_idx = np.arange(1, p_act + 1, dtype=np.int32)[None, :]
    last_v = np.max(np.where(raw_2d >= 0, col_idx, 0), axis=1)
    end_c = np.maximum(need, last_v)
    pps = max(1, int(np.max(end_c)))
    sub = raw_2d[:, :pps] if pps <= p_act else np.pad(raw_2d, ((0, 0), (0, pps - p_act)), constant_values=OOB_PAGE)
    in_row = np.arange(pps, dtype=np.int32)[None, :] < end_c[:, None]
    bad_id = in_row & ((sub < 0) | (sub >= lim_m) | (sub >= lim_i))
    if bool(np.any(bad_id)):
        bi, bj = np.argwhere(bad_id)[0]
        raise BindingError(f"seq {int(bi)}: block id {int(sub[bi, bj])} out of range ({lim_m}, {lim_i})")
    is_dec = q_lens == 1
    n_dec = int(np.sum(is_dec))
    if n_s > n_dec and bool(np.any(is_dec[n_dec:])):
        raise BindingError("decode sequences (q_len==1) must precede prefill sequences")
    pi = np.where(in_row, sub, OOB_PAGE).astype(np.int32)
    step = DsaStepMeta(kv_np, q_lens, cu_np, pi.reshape(-1), n_s, int(cu_np[-1]), pps, (n_dec, n_dec, n_s), kv_np, ps)
    return toks_np, pos_np, step


def _unpack_ssot_view(
    ssot: Any,
    view: Any,
    total_tokens: int,
    num_seqs: int,
    *,
    num_blocks: Mapping[str, int],
    page_size: int,
    jax_mod: Any,
) -> Tuple[List[int], List[int], DsaStepMeta]:
    tot, n_s = int(total_tokens), int(num_seqs)
    toks_np, pos_np, cu_np, kv_np, raw_bt, p_act = _extract_ssot_raw(ssot, view, tot, n_s, jax_mod)
    toks = [int(x) for x in toks_np.tolist()]
    pos = [int(x) for x in pos_np.tolist()]
    cu = [int(x) for x in cu_np.tolist()]
    kv = [int(x) for x in kv_np.tolist()]
    bt: List[List[int]] = []
    for i in range(n_s):
        need = (int(kv[i]) + int(page_size) - 1) // int(page_size)
        last_v = max((j + 1 for j in range(p_act) if int(raw_bt[i, j]) >= 0), default=0)
        end_c = max(need, last_v)
        bt.append([int(raw_bt[i, j]) for j in range(end_c)] if end_c > 0 else [])
    step = build_step_meta({"cu_seqlens": cu, "kv_lens": kv, "block_tables": bt}, num_blocks=num_blocks, page_size=page_size)
    return toks, pos, step


def _reorder_step_and_slots(step: DsaStepMeta, raw_slots: Sequence[int]) -> Tuple[DsaStepMeta, List[int], List[int]]:
    n_seq, pps = int(step.num_seqs), int(step.pages_per_seq)
    slots = [int(s) for s in raw_slots]
    if slots == list(range(n_seq)):
        return step, slots, list(range(n_seq))
    import numpy as np

    seq_order = sorted(range(n_seq), key=lambda i: slots[i])
    ord_slots = [slots[i] for i in seq_order]
    sl = np.asarray([int(step.seq_lens[i]) for i in seq_order], np.int32)
    ql = np.asarray([int(step.q_lens[i]) for i in seq_order], np.int32)
    cu = np.concatenate([np.zeros((1,), np.int32), np.cumsum(ql, dtype=np.int32)])
    pi = np.asarray(step.page_indices, np.int32).reshape(n_seq, pps)[seq_order].reshape(-1)
    kv = np.asarray([int(step.kv_lens[i]) for i in seq_order], np.int32)
    return DsaStepMeta(sl, ql, cu, pi, n_seq, int(step.total_tokens), pps, step.distribution, kv, step.page_size), ord_slots, seq_order


def _slotted_step_for_pack(step: DsaStepMeta, ord_slots: Sequence[int], s_b: int) -> DsaStepMeta:
    n_seq, pps = int(step.num_seqs), int(step.pages_per_seq)
    if list(ord_slots) == list(range(n_seq)):
        return step
    import numpy as np

    sl, ql = np.zeros((s_b,), np.int32), np.zeros((s_b,), np.int32)
    pi = np.full((s_b, pps), OOB_PAGE, np.int32)
    pi_in = np.asarray(step.page_indices, np.int32).reshape(n_seq, pps)
    for k, s in enumerate(ord_slots):
        sl[s], ql[s], pi[s] = int(step.seq_lens[k]), int(step.q_lens[k]), pi_in[k]
    cu = np.concatenate([np.zeros((1,), np.int32), np.cumsum(ql, dtype=np.int32)])
    return DsaStepMeta(sl, ql, cu, pi.reshape(-1), s_b, int(step.total_tokens), pps, step.distribution, sl, step.page_size)
