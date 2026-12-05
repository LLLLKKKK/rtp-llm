# -*- coding: utf-8 -*-
"""Vectorized host metadata packing, single-buffer H2D, and DP verify/ladder helpers for GLM-5.3."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.models.glm53.config import (
    OOB_PAGE,
    TAG_INDEXER_KV,
    TAG_MLA_KV,
    BindingError,
    DsaStepMeta,
    Glm53SpmdPlan,
    pack_step_meta,
    step_meta_layout,
)
from rtp_llm.tpu.worker.models.glm53.decode_contracts import (
    Glm53DecodeTuning,
    HostStepView,
    PackedDecodeStep,
)
from rtp_llm.tpu.worker.models.glm53.exec_spmd_meta import (
    _pack_tok_meta_np,
    _reorder_step_and_slots,
    _slotted_step_for_pack,
)
from rtp_llm.tpu.worker.runtime import spmd_mesh
from rtp_llm.tpu.worker.runtime.async_chain import PreEnqueueError

if TYPE_CHECKING:
    pass

__all__ = [
    "NumpyDecodeMetaPacker",
    "apply_decode_bucket_ladder",
    "packed_decode_layout",
    "pack_dp_verify_batch",
    "resolve_dp_step_stateless",
]

_PACKED_DECODE_LAYOUT_CACHE: Dict[Tuple[int, int, int], Dict[str, Tuple[int, int]]] = {}


def packed_decode_layout(t_b: int, s_b: int, p_b: int) -> Dict[str, Tuple[int, int]]:
    """Return cached slice offsets ``{meta, tok_meta, last_tok}`` in one flat int32 buffer."""
    key = (int(t_b), int(s_b), int(p_b))
    if key in _PACKED_DECODE_LAYOUT_CACHE:
        return _PACKED_DECODE_LAYOUT_CACHE[key]
    m_len = int(step_meta_layout(key[0], key[1], key[2])["_total"][1])
    t_len = key[0] * 4
    lt_len = key[1]
    out = {
        "meta": (0, m_len),
        "tok_meta": (m_len, m_len + t_len),
        "last_tok": (m_len + t_len, m_len + t_len + lt_len),
        "_total": (0, m_len + t_len + lt_len),
    }
    if len(_PACKED_DECODE_LAYOUT_CACHE) < 256:
        _PACKED_DECODE_LAYOUT_CACHE[key] = out
    return out


def apply_decode_bucket_ladder(plan: Glm53SpmdPlan, tuning: Optional[Glm53DecodeTuning]) -> Tuple[int, ...]:
    """Return DP-aligned decode bucket ladder when configured, else baseline buckets."""
    if tuning is None or not tuning.decode_bucket_ladder:
        return tuple(int(b) for b in plan.decode_buckets)
    dp = max(1, int(plan.dp_size)) if plan.uses_dp else 1
    out = tuple(sorted({int(b) for b in tuning.decode_bucket_ladder if int(b) > 0 and (int(b) % dp) == 0}))
    if not out:
        raise ValueError(f"decode_bucket_ladder={tuning.decode_bucket_ladder!r} yielded no valid buckets for dp={dp}")
    return out


def _resolve_dp_seq_ranks_np(
    bt_2d: Any,
    rank_sl: Any,
    page_size: int,
    dp: int,
    ppr: int,
    total_pages: int,
) -> Tuple[Any, List[int]]:
    import numpy as np

    n_seq, pps = int(bt_2d.shape[0]), int(bt_2d.shape[1])
    if n_seq == 0:
        return np.zeros((0,), np.int32), [0] * dp
    ps = max(1, int(page_size))
    cap = int(total_pages) if int(total_pages) > 0 else dp * ppr
    active_end = np.clip((np.asarray(rank_sl, np.int32) + ps - 1) // ps, 0, pps)
    col_idx = np.arange(pps, dtype=np.int32)[None, :]
    act_mask = (col_idx < active_end[:, None]) & (bt_2d >= 0)
    if bool(np.any(act_mask & (bt_2d >= cap))):
        bad_s, bad_c = np.argwhere(act_mask & (bt_2d >= cap))[0]
        raise PreEnqueueError(f"seq {int(bad_s)} block_id={int(bt_2d[bad_s, bad_c])} out of range [0, {cap})")
    page_r = (bt_2d // ppr) if dp > 1 else np.zeros_like(bt_2d)
    if dp > 1 and bool(np.any(act_mask & (page_r >= dp))):
        bad_s, bad_c = np.argwhere(act_mask & (page_r >= dp))[0]
        raise PreEnqueueError(
            f"seq {int(bad_s)} block_id={int(bt_2d[bad_s, bad_c])} maps to rank {int(page_r[bad_s, bad_c])} >= dp_size={dp}"
        )
    min_r = np.min(np.where(act_mask, page_r, dp + 1), axis=1)
    max_r = np.max(np.where(act_mask, page_r, -1), axis=1)
    span_bad = (max_r >= 0) & (min_r != max_r)
    if bool(np.any(span_bad)):
        bad_s = int(np.argmax(span_bad))
        raise PreEnqueueError(f"seq {bad_s} block_table spans multiple DP ranks [{int(min_r[bad_s])}, {int(max_r[bad_s])}]")
    ranks_np = np.where(max_r >= 0, max_r, 0).astype(np.int32)
    counts = np.bincount(ranks_np, minlength=dp).tolist()
    return ranks_np, [int(c) for c in counts[:dp]]


def resolve_dp_step_stateless(
    plan: Glm53SpmdPlan,
    phase: str,
    step: DsaStepMeta,
    s_b: int,
    total_pages: int,
    *,
    decode_buckets: Optional[Sequence[int]] = None,
    slot_indices: Optional[Sequence[int]] = None,
    extra_bt: Optional[Sequence[Sequence[int]]] = None,
    rank_seq_lens: Optional[Sequence[int]] = None,
) -> Tuple[DsaStepMeta, List[int], List[int], int, Any]:
    import numpy as np

    n_seq = int(step.num_seqs)
    dp = max(1, int(plan.dp_size))
    eff_sb = max(dp, int(s_b or n_seq)) if phase == "decode" else int(s_b or max(1, n_seq))
    ord_slots, seq_order = list(range(n_seq)), list(range(n_seq))
    if phase != "decode" or not (plan.uses_dp and plan.kv_layout == spmd_mesh.KV_LAYOUT_PAGE_SHARDED):
        return step, ord_slots, seq_order, eff_sb, extra_bt
    ppr = int(total_pages) // dp
    if ppr < 1:
        raise PreEnqueueError(f"GLM-5.3 DP decode pages_per_rank={ppr} < 1 (total_pages={total_pages}, dp={dp})")
    bt_2d = np.asarray(step.page_indices, np.int32).reshape(n_seq, int(step.pages_per_seq))
    rank_sl = np.asarray(rank_seq_lens if rank_seq_lens is not None else step.seq_lens, np.int32)
    ranks_np, counts = _resolve_dp_seq_ranks_np(bt_2d, rank_sl, int(step.page_size), dp, ppr, int(total_pages))
    max_per_r = max(counts, default=0)
    if max_per_r * dp > eff_sb:
        picked = next((int(b) for b in sorted(int(x) for x in (decode_buckets or ())) if b >= max_per_r * dp and b % dp == 0), None)
        if picked is None:
            raise PreEnqueueError(f"GLM-5.3 DP decode seqs/rank={max_per_r} exceeds bucket={eff_sb} (dp={dp})")
        eff_sb = picked
    s_loc = max(1, eff_sb // dp)
    ranks = ranks_np.tolist()
    if (
        slot_indices is not None
        and len(slot_indices) == n_seq
        and len({int(s) for s in slot_indices}) == n_seq
        and all(0 <= int(s) < eff_sb and spmd_mesh.dp_kv_rank_for_slot(int(s), eff_sb, dp) == r for s, r in zip(slot_indices, ranks))
    ):
        raw_slots = [int(s) for s in slot_indices]
    else:
        offs, raw_slots = [0] * dp, []
        for r in ranks:
            raw_slots.append(r * s_loc + offs[r])
            offs[r] += 1
    eff_step, ord_slots, seq_order = _reorder_step_and_slots(step, raw_slots)
    return eff_step, ord_slots, seq_order, eff_sb, extra_bt


def pack_dp_verify_batch(
    eff_step: DsaStepMeta,
    token_ids: Sequence[int],
    positions: Sequence[int],
    s_b: int,
    n_seq: int,
    p_sz: int,
    plan: Glm53SpmdPlan,
    *,
    slot_indices: Optional[Sequence[int]] = None,
    seq_order: Optional[Sequence[int]] = None,
    orig_cu_q: Optional[Sequence[int]] = None,
    allow_raise: bool = True,
) -> Tuple[Optional[int], Any, Optional[List[int]]]:
    import numpy as np

    s_loc = s_b // p_sz
    ord_slots = list(range(n_seq)) if slot_indices is None else [int(s) for s in slot_indices]
    ord_seq = list(range(n_seq)) if seq_order is None else [int(i) for i in seq_order]
    q_l = np.asarray(eff_step.q_lens, np.int32)
    rank_reqs: List[List[Tuple[int, int, int]]] = [[] for _ in range(p_sz)]
    for k, sl in enumerate(ord_slots):
        rank_reqs[sl // s_loc].append((ord_seq[k], sl, int(q_l[k])))
    max_rq = max((sum(x[2] for x in reqs) for reqs in rank_reqs), default=1)
    if max_rq <= s_loc and ord_slots == list(range(n_seq)) and ord_seq == list(range(n_seq)):
        return None, None, None
    t_b = s_b if max_rq <= s_loc else plan.decode_verify_token_bucket(p_sz * max_rq, allow_raise=allow_raise)
    assert t_b is not None
    t_loc = t_b // p_sz
    cu = np.asarray(eff_step.cu_q_lens if orig_cu_q is None else orig_cu_q, np.int32)
    tok_src = np.asarray(token_ids, np.int32)
    pos_src = np.asarray(positions, np.int32)
    tok_meta_np = np.zeros((t_b, 4), np.int32)
    dst_idx: List[int] = [0] * int(eff_step.total_tokens)
    for r in range(p_sz):
        cur = r * t_loc
        for orig_i, sl, cnt in rank_reqs[r]:
            if cnt <= 0:
                continue
            s0, s1 = int(cu[orig_i]), int(cu[orig_i + 1])
            tok_meta_np[cur : cur + cnt, 0] = tok_src[s0:s1]
            tok_meta_np[cur : cur + cnt, 1] = pos_src[s0:s1]
            tok_meta_np[cur : cur + cnt, 2] = sl
            tok_meta_np[cur : cur + cnt, 3] = 1
            dst_idx[s0:s1] = range(cur, cur + cnt)
            cur += cnt
    return t_b, tok_meta_np, dst_idx


def _step_from_host_view(view: HostStepView, num_blocks: Mapping[str, int]) -> DsaStepMeta:
    import numpy as np

    n_s, ps = int(view.num_seqs), int(view.page_size)
    cu_np = np.asarray(view.cu_q[: n_s + 1], np.int32)
    kv_np = np.asarray(view.kv_ends[:n_s], np.int32)
    if int(cu_np.shape[0]) != n_s + 1 or int(cu_np[0]) != 0:
        raise BindingError(f"inconsistent cu_seqlens({int(cu_np.shape[0])}) / kv_lens({n_s})")
    q_lens = np.diff(cu_np).astype(np.int32) if n_s > 0 else np.zeros((0,), np.int32)
    if n_s > 0 and bool(np.any(q_lens <= 0)):
        raise BindingError(f"non-positive q_lens: {q_lens.tolist()}")
    lim_m, lim_i = int(num_blocks[TAG_MLA_KV]), int(num_blocks[TAG_INDEXER_KV])
    if n_s == 0:
        return DsaStepMeta(kv_np, q_lens, cu_np, np.zeros((0,), np.int32), 0, int(cu_np[0]), 1, (0, 0, 0), kv_np, ps)
    p_act = max(1, int(view.p_act))
    raw_2d = np.asarray(view.block_table[:n_s, :p_act], np.int32)
    need = (kv_np + ps - 1) // ps
    if bool(np.any(need > p_act)):
        bi = int(np.argmax(need > p_act))
        raise BindingError(f"seq {bi}: block_table len {p_act} < required pages {int(need[bi])}")
    col_idx = np.arange(1, p_act + 1, dtype=np.int32)[None, :]
    last_v = np.max(np.where(raw_2d >= 0, col_idx, 0), axis=1)
    end_c = np.maximum(need, last_v)
    pps = max(1, int(np.max(end_c)))
    sub = raw_2d[:, :pps] if pps <= p_act else np.pad(raw_2d, ((0, 0), (0, pps - p_act)), constant_values=OOB_PAGE)
    in_row = np.arange(pps, dtype=np.int32)[None, :] < end_c[:, None]
    bad = in_row & ((sub < 0) | (sub >= lim_m) | (sub >= lim_i))
    if bool(np.any(bad)):
        bi, bj = np.argwhere(bad)[0]
        raise BindingError(f"seq {int(bi)}: block id {int(sub[bi, bj])} out of range ({lim_m}, {lim_i})")
    is_dec = q_lens == 1
    n_dec = int(np.sum(is_dec))
    if n_s > n_dec and bool(np.any(is_dec[n_dec:])):
        raise BindingError("decode sequences (q_len==1) must precede prefill sequences")
    pi = np.where(in_row, sub, OOB_PAGE).astype(np.int32)
    return DsaStepMeta(kv_np, q_lens, cu_np, pi.reshape(-1), n_s, int(cu_np[-1]), pps, (n_dec, n_dec, n_s), kv_np, ps)


class NumpyDecodeMetaPacker:
    """Vectorized host meta packer producing a single int32 buffer bit-exact to legacy pack."""

    def __init__(
        self,
        num_blocks: Mapping[str, int],
        *,
        decode_buckets: Optional[Sequence[int]] = None,
    ) -> None:
        self._num_blocks = {TAG_MLA_KV: int(num_blocks[TAG_MLA_KV]), TAG_INDEXER_KV: int(num_blocks[TAG_INDEXER_KV])}
        self._decode_buckets = None if decode_buckets is None else tuple(int(b) for b in decode_buckets)

    def pack(
        self,
        view: HostStepView,
        plan: Glm53SpmdPlan,
        *,
        slot_indices: Optional[Sequence[int]],
        last_token_indices: Optional[Sequence[int]],
        verify: bool,
    ) -> PackedDecodeStep:
        import numpy as np

        step = _step_from_host_view(view, self._num_blocks)
        n_seq, total = int(step.num_seqs), int(step.total_tokens)
        dp = max(1, int(plan.dp_size))
        buckets = self._decode_buckets if self._decode_buckets is not None else plan.decode_buckets
        t_b, s_b, p_b = plan.bucket_decode_shape(n_seq, int(step.pages_per_seq))
        total_pages = int(self._num_blocks[TAG_MLA_KV])
        eff_step, ord_slots, seq_order, s_b, _ = resolve_dp_step_stateless(
            plan, "decode", step, s_b, total_pages, decode_buckets=buckets, slot_indices=slot_indices,
        )
        if total <= s_b:
            t_b = max(t_b, s_b)
        dst_idx: Optional[List[int]] = None
        tok_meta_np: Any = None
        if dp <= 1:
            if total > t_b or (verify and total > t_b):
                t_v = plan.decode_verify_token_bucket(total, allow_raise=True)
                assert t_v is not None
                t_b = t_v
        else:
            t_v, tok_meta_np, dst_idx = pack_dp_verify_batch(
                eff_step, view.token_ids, view.positions, s_b, n_seq, dp, plan,
                slot_indices=ord_slots, seq_order=seq_order, orig_cu_q=step.cu_q_lens, allow_raise=True,
            )
            if t_v is not None:
                t_b = t_v

        slotted = _slotted_step_for_pack(eff_step, ord_slots, s_b)
        meta_flat = pack_step_meta(t_b, s_b, p_b, slotted, view.token_ids, view.positions)
        if tok_meta_np is None:
            tok_meta_np = _pack_tok_meta_np(
                view.token_ids, view.positions, eff_step, t_b, uses_cp=False, cp_size=dp, cp_zigzag=False
            )

        lay = packed_decode_layout(t_b, s_b, p_b)
        buf = np.empty((lay["_total"][1],), dtype=np.int32)
        m0, m1 = lay["meta"]
        t0, t1 = lay["tok_meta"]
        l0, l1 = lay["last_tok"]
        buf[m0:m1] = meta_flat
        buf[t0:t1] = tok_meta_np.reshape(-1)
        lt_slice = buf[l0:l1]
        lt_slice.fill(-1)
        if last_token_indices is not None:
            raw_lt = [dst_idx[int(ix)] for ix in last_token_indices] if dst_idx is not None else [int(ix) for ix in last_token_indices]
            src_lt = np.asarray(raw_lt, np.int32).reshape(-1)[:s_b]
            lt_slice[: int(src_lt.shape[0])] = src_lt

        return PackedDecodeStep(
            t_b=int(t_b),
            s_b=int(s_b),
            p_b=int(p_b),
            buf=buf,
            layout={"meta": lay["meta"], "tok_meta": lay["tok_meta"], "last_tok": lay["last_tok"]},
            ord_slots=tuple(int(s) for s in ord_slots),
            seq_order=tuple(int(i) for i in seq_order),
            dst_idx=None if dst_idx is None else tuple(int(i) for i in dst_idx),
        )
