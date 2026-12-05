# -*- coding: utf-8 -*-
"""Host staging strategies for Qwen3.8 Regime-S decode (legacy exact vs vectorized zero-alloc fast path)."""
from __future__ import annotations

from typing import Any, Dict, NamedTuple, Optional, Protocol, Sequence, Tuple

from rtp_llm.tpu.worker.modules.base import ple as ple_mod

from .batch_types import _np, ple_batch_token_ids
from .rs_layout import _pack_ple


class StagedDecodeInputs(NamedTuple):
    """Host-prepared device-ready buffers for one Regime-S decode/verify step."""

    view: Any
    rope_cols: Any
    open_cols: Any
    mm_emb: Any
    mm_mask: Any
    ple_np: Any


class HostStager(Protocol):
    """Contract for host input packing & metadata advancement in Qwen38RegimeSDecode."""

    mode: str

    def stage_inputs(
        self,
        rs: Any,
        batch: Any,
        slots: Sequence[int],
        bucket: int,
        q: int,
        *,
        staged_view: Any = None,
    ) -> StagedDecodeInputs: ...

    def advance_host_state(self, rs: Any, adv_batch: Any, slots: Sequence[int]) -> bool: ...


class LegacyHostStager:
    """Bit-identical default host staging delegating to legacy per-sequence loops."""

    mode = "legacy"

    def stage_inputs(
        self,
        rs: Any,
        batch: Any,
        slots: Sequence[int],
        bucket: int,
        q: int,
        *,
        staged_view: Any = None,
    ) -> StagedDecodeInputs:
        from .decode_rs import _pack_rs_mm

        view, rope_cols, open_cols = (
            rs._stage_batch_view(batch, slots, bucket, q)
            if staged_view is None
            else (staged_view, *rs._pack_rope_open(batch, slots, bucket, q))
        )
        mm_emb, mm_mask = _pack_rs_mm(batch, bucket, q, rs._n, int(rs._cfg.hidden_size))
        ple_np = _pack_ple(
            rs._cfg,
            rs._layers,
            rs._resolve_ple_prefix,
            batch,
            slots,
            bucket,
            q,
            rs._n,
            on_device=rs._ple_on_device,
        )
        return StagedDecodeInputs(
            view=view,
            rope_cols=rope_cols,
            open_cols=open_cols,
            mm_emb=mm_emb,
            mm_mask=mm_mask,
            ple_np=ple_np,
        )

    def advance_host_state(self, rs: Any, adv_batch: Any, slots: Sequence[int]) -> bool:
        c_rat = int(rs._cfg.indexer_compress_ratio)
        has_fresh = False
        for s_i in range(len(adv_batch.seq_lens)):
            lo, hi, sl = int(adv_batch.cu_q[s_i]), int(adv_batch.cu_q[s_i + 1]), int(slots[s_i])
            kvl_i = int(adv_batch.seq_lens[s_i])
            if kvl_i == 0:
                has_fresh = True
            rp_s, _ = rs._store.resolve_seq_rope_positions(adv_batch, s_i, sl)
            rs._store.advance_seq_rope_state(adv_batch, s_i, sl, rp_s, compress_ratio=c_rat)
            rs._store.advance_ple_ctx(sl, adv_batch.token_ids[lo:hi], fresh=(kvl_i == 0))
        return has_fresh


class FastHostStager:
    """Pre-allocated vectorized NumPy host stager matching LegacyHostStager bit-for-bit."""

    mode = "fast"

    def __init__(self) -> None:
        self._bufs: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        self._empty_ple: Dict[Tuple[int, bool], Any] = {}

    def _get_bufs(self, bucket: int, q: int, p_max: int) -> Dict[str, Any]:
        np = _np()
        key = (int(bucket), int(q), int(p_max))
        buf = self._bufs[key] if key in self._bufs else None
        if buf is None:
            buf = {
                "tok_ids": np.zeros((bucket * q,), dtype=np.int32),
                "pos_1d": np.zeros((bucket * q,), dtype=np.int32),
                "seq_lens": np.zeros((bucket,), dtype=np.int32),
                "sl_arr": np.zeros((bucket, 1), dtype=np.int32),
                "cu_q": np.arange(0, (bucket + 1) * q, q, dtype=np.int32),
                "bt_arr": np.empty((bucket, p_max), dtype=np.int32),
                "rope_cols": np.zeros((3, bucket, q), dtype=np.int32),
                "open_cols": np.zeros((3, bucket), dtype=np.int32),
            }
            self._bufs[key] = buf
        return buf

    def _pack_ple_fast(self, rs: Any, batch: Any, slots: Sequence[int], bucket: int, q: int) -> Any:
        np, n, on_dev = _np(), int(rs._n), bool(rs._ple_on_device)
        if not rs._ple_layers:
            ekey = (n, on_dev)
            z = self._empty_ple[ekey] if ekey in self._empty_ple else None
            if z is None:
                z = np.zeros((n, 1), dtype=(np.int32 if on_dev else np.float32))
                self._empty_ple[ekey] = z
            return z
        return _pack_ple(
            rs._cfg,
            rs._layers,
            rs._resolve_ple_prefix,
            batch,
            slots,
            bucket,
            q,
            n,
            on_device=on_dev,
        )

    def stage_inputs(
        self,
        rs: Any,
        batch: Any,
        slots: Sequence[int],
        bucket: int,
        q: int,
        *,
        staged_view: Any = None,
    ) -> StagedDecodeInputs:
        from .decode_rs import _pack_rs_mm

        np = _np()
        num_seqs, p_max, st = len(batch.seq_lens), int(rs._p_max), rs._store
        buf = self._get_bufs(bucket, q, p_max)
        tok_ids = buf["tok_ids"]
        pos_1d = buf["pos_1d"]
        seq_lens = buf["seq_lens"]
        sl_arr = buf["sl_arr"]
        bt_arr = buf["bt_arr"]
        rope_cols = buf["rope_cols"]
        open_cols = buf["open_cols"]

        if staged_view is None:
            tok_ids.fill(0)
            pos_1d.fill(0)
            seq_lens.fill(0)
            sl_arr.fill(0)
            bt_arr.fill(rs._pad_page)
            n_tok = num_seqs * q
            if len(batch.token_ids) == n_tok:
                tok_ids[:n_tok] = np.asarray(batch.token_ids, dtype=np.int32)
            else:
                for s in range(num_seqs):
                    lo, hi = int(batch.cu_q[s]), int(batch.cu_q[s + 1])
                    tok_ids[s * q : (s + 1) * q] = np.asarray(batch.token_ids[lo:hi], dtype=np.int32)
            if batch.positions is not None and len(batch.positions) == n_tok:
                pos_1d[:n_tok] = np.asarray(batch.positions, dtype=np.int32)
            elif batch.positions is not None:
                for s in range(num_seqs):
                    lo, hi = int(batch.cu_q[s]), int(batch.cu_q[s + 1])
                    pos_1d[s * q : (s + 1) * q] = np.asarray(batch.positions[lo:hi], dtype=np.int32)
            kvl_np = np.asarray(batch.seq_lens, dtype=np.int32)
            sl_np = np.asarray(slots[:num_seqs], dtype=np.int32)
            seq_lens[:num_seqs] = kvl_np
            sl_arr[:num_seqs, 0] = sl_np
            bts = batch.block_tables
            if num_seqs > 0:
                len0 = len(bts[0])
                if len0 > 0 and all(len(bts[s]) == len0 for s in range(1, num_seqs)):
                    c_len = min(len0, p_max)
                    bt_arr[:num_seqs, :c_len] = np.asarray(bts[:num_seqs], dtype=np.int32)[:, :c_len]
                else:
                    for s in range(num_seqs):
                        if (row_bt := bts[s][:p_max]):
                            bt_arr[s, : len(row_bt)] = np.asarray(row_bt, dtype=np.int32)
            view = rs._ssot.stage_step_inplace(
                token_ids=tok_ids,
                positions=pos_1d,
                seq_lens=seq_lens,
                cu_q=buf["cu_q"],
                block_tables=bt_arr,
                linear_block_tables=sl_arr,
                t_bucket=bucket * q,
                s_bucket=bucket,
            )
        else:
            view = staged_view
            kvl_np = np.asarray(batch.seq_lens, dtype=np.int32)
            sl_np = np.asarray(slots[:num_seqs], dtype=np.int32)
            n_tok = num_seqs * q
            if batch.positions is not None and len(batch.positions) == n_tok:
                pos_1d[:n_tok] = np.asarray(batch.positions, dtype=np.int32)

        rope_cols.fill(0)
        open_cols.fill(0)
        if num_seqs > 0:
            if batch.rope_positions is not None:
                for s in range(num_seqs):
                    rope_cols[:, s, :], open_cols[:, s] = st.resolve_seq_rope_positions(batch, s, int(sl_np[s]))
            else:
                valid_sl = (sl_np >= 0) & (sl_np < st.state_slots)
                safe_sl = np.where(valid_sl, sl_np, 0)
                if batch.positions:
                    pos_mat = pos_1d[:n_tok].reshape(num_seqs, q)
                else:
                    pos_mat = kvl_np[:, None] + np.arange(q, dtype=np.int32)[None, :]
                has_d = valid_sl & st.has_mrope_delta[safe_sl] & (kvl_np > 0)
                if bool(np.any(has_d)):
                    delta_mat = kvl_np[:, None] + np.arange(q, dtype=np.int32)[None, :] + st.mrope_delta[safe_sl, None]
                    rp_base = np.where(has_d[:, None], delta_mat, pos_mat)
                else:
                    rp_base = pos_mat
                rope_cols[:, :num_seqs, :] = rp_base[None, :, :]
                st_open = np.where(valid_sl[:, None], st.open_blk_pos0[safe_sl], 0).T
                open_cols[:, :num_seqs] = np.where((kvl_np == 0)[None, :], rp_base[None, :, 0], st_open)

        if batch.mm_features:
            mm_emb, mm_mask = _pack_rs_mm(batch, bucket, q, rs._n, int(rs._cfg.hidden_size))
        else:
            mm_emb, mm_mask = None, None
        ple_np = self._pack_ple_fast(rs, batch, slots, bucket, q)
        return StagedDecodeInputs(
            view=view,
            rope_cols=rope_cols,
            open_cols=open_cols,
            mm_emb=mm_emb,
            mm_mask=mm_mask,
            ple_np=ple_np,
        )

    def advance_host_state(self, rs: Any, adv_batch: Any, slots: Sequence[int]) -> bool:
        np, st = _np(), rs._store
        num_seqs = len(adv_batch.seq_lens)
        if num_seqs == 0:
            return False
        kvl_np = np.asarray(adv_batch.seq_lens, dtype=np.int32)
        has_fresh = bool(np.any(kvl_np == 0))
        if adv_batch.rope_positions is not None:
            c_rat = int(rs._cfg.indexer_compress_ratio)
            for s_i in range(num_seqs):
                lo, hi, sl = int(adv_batch.cu_q[s_i]), int(adv_batch.cu_q[s_i + 1]), int(slots[s_i])
                rp_s, _ = st.resolve_seq_rope_positions(adv_batch, s_i, sl)
                st.advance_seq_rope_state(adv_batch, s_i, sl, rp_s, compress_ratio=c_rat)
                st.advance_ple_ctx(sl, adv_batch.token_ids[lo:hi], fresh=(int(kvl_np[s_i]) == 0))
            return has_fresh

        sl_np = np.asarray(slots[:num_seqs], dtype=np.int32)
        valid_sl = (sl_np >= 0) & (sl_np < st.state_slots)
        fresh_sl = sl_np[valid_sl & (kvl_np == 0)]
        if fresh_sl.size > 0:
            st.open_blk_pos0[fresh_sl] = 0
            st.mrope_delta[fresh_sl] = 0
            st.has_mrope_delta[fresh_sl] = False

        keep = int(st.ple_ngram_keep)
        if keep > 0:
            cu_q = adv_batch.cu_q
            tok_ids = adv_batch.token_ids
            if len(tok_ids) == num_seqs and int(cu_q[num_seqs]) == num_seqs:
                t_arr = np.asarray(tok_ids, dtype=np.int32)
                for idx in np.flatnonzero(valid_sl).tolist():
                    s_i = int(sl_np[idx])
                    tv = int(t_arr[idx])
                    if kvl_np[idx] == 0 or int(st.ple_ngram_len[s_i]) == 0:
                        st.ple_ngram_ctx[s_i] = 0
                        st.ple_ngram_ctx[s_i, 0] = tv
                        st.ple_ngram_len[s_i] = np.int32(1)
                    elif int(st.ple_ngram_len[s_i]) < keep:
                        pl = int(st.ple_ngram_len[s_i])
                        st.ple_ngram_ctx[s_i, pl] = tv
                        st.ple_ngram_len[s_i] = np.int32(pl + 1)
                    else:
                        if keep > 1:
                            st.ple_ngram_ctx[s_i, : keep - 1] = st.ple_ngram_ctx[s_i, 1:keep]
                        st.ple_ngram_ctx[s_i, keep - 1] = tv
            else:
                for s_i in range(num_seqs):
                    lo, hi = int(cu_q[s_i]), int(cu_q[s_i + 1])
                    st.advance_ple_ctx(int(slots[s_i]), tok_ids[lo:hi], fresh=(int(kvl_np[s_i]) == 0))
        return has_fresh


def make_host_stager(fast: bool) -> HostStager:
    """Create host staging strategy: ``FastHostStager`` when ``fast`` else ``LegacyHostStager``."""
    return FastHostStager() if bool(fast) else LegacyHostStager()


__all__ = [
    "FastHostStager",
    "HostStager",
    "LegacyHostStager",
    "StagedDecodeInputs",
    "make_host_stager",
]
