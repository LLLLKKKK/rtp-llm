# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next Regime-S speculative verify snapshot, rollback, and q=1 replay on unified SSOT pools."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.attention import gdn_kda
from rtp_llm.tpu.worker.modules.base import linear as lin_mod, norms, ple as ple_mod
from rtp_llm.tpu.worker.modules.gdn import state_rollback as gdn_rb
from rtp_llm.tpu.worker.runtime import pd_wire, spmd_mesh

from .batch_types import SegmentBatch, _linear, _np
from .config import Qwen38FlashNextConfig

_STATE_KINDS = ("gdn_conv", "gdn_recurrent", "ple_conv", "ring")


@dataclass(frozen=True)
class _SlotVerifyRec:
    pre_kv: int
    pre_q: int
    token_ids: Tuple[int, ...]
    block_table: Tuple[int, ...]
    pre_ple_ctx: Tuple[int, ...]
    pre_ple_len: int
    pre_open_blk_pos0: Tuple[int, int, int] = (0, 0, 0)
    pre_mrope_delta: int = 0
    pre_has_mrope_delta: bool = False
    rope_positions: Optional[Tuple[Tuple[int, ...], ...]] = None


def _mask_sharding(rs: Any, sh: Any) -> Any:
    mesh = pd_wire.sharding_mesh(sh)
    if spmd_mesh._is_named_sharding(sh) and mesh is not None:
        return rs._jax.sharding.NamedSharding(mesh, rs._P())
    if sh is not None and "device_set" in dir(sh) and len(sh.device_set) == 1:
        return rs._jax.sharding.SingleDeviceSharding(spmd_mesh.ensure_local_device(rs._jax, next(iter(sh.device_set))))
    return rs._repl


class RsVerifyRollback:
    """Snapshot and rollback unified SSOT-indexed recurrent/mRoPE/PLE states across rejected verify tokens."""

    def __init__(self) -> None:
        self._snap: Any = None
        self._copy_cache: Dict[Any, Any] = {}
        self._sel_cache: Dict[Any, Any] = {}
        self._last_snap_bytes: int = 0
        self._replay_count: int = 0

    def snapshot_bytes(self) -> int:
        return int(self._last_snap_bytes)

    def replay_calls(self) -> int:
        return int(self._replay_count)

    def snapshot(self, rs: Any, batch: Any, slots: Sequence[int], bucket: int, q: int) -> None:
        xp, st = rs._xp, rs._store
        b_rope, per = batch.rope_positions, {}
        for s, sl in enumerate(slots):
            sli, lo, hi = int(sl), int(batch.cu_q[s]), int(batch.cu_q[s + 1])
            rp_sl = tuple(tuple(int(v) for v in row[lo:hi]) for row in b_rope) if b_rope is not None else None
            in_st = 0 <= sli < st.state_slots
            ple_len = min(int(st.ple_ngram_len[sli]), st.ple_ngram_keep) if (in_st and st.ple_ngram_keep > 0) else 0
            ple_ctx = tuple(int(v) for v in st.ple_ngram_ctx[sli, :ple_len].tolist()) if ple_len > 0 else ()
            per[sli] = _SlotVerifyRec(
                int(batch.seq_lens[s]), int(q), tuple(int(t) for t in batch.token_ids[lo:hi]),
                tuple(int(p) for p in batch.block_tables[s]), ple_ctx, ple_len,
                tuple(int(v) for v in st.open_blk_pos0[sli].tolist()) if in_st else (0, 0, 0),
                int(st.mrope_delta[sli]) if in_st else 0, bool(st.has_mrope_delta[sli]) if in_st else False, rp_sl,
            )
        s_keys = tuple((knd, int(lyr)) for knd in _STATE_KINDS for lyr in sorted(st._by_kind[knd]))
        if s_keys:
            s_arrs = tuple(st._by_kind[k][l] for k, l in s_keys)
            out_shs = tuple(pd_wire.arr_sharding(a) for a in s_arrs)
            sig = (s_keys, tuple((tuple(a.shape), str(a.dtype)) for a in s_arrs), out_shs)
            cfn = self._copy_cache[sig] if sig in self._copy_cache else None
            if cfn is None:
                kw: Dict[str, Any] = {"out_shardings": out_shs} if all(s is not None for s in out_shs) else {}
                cfn = self._copy_cache[sig] = rs._jax.jit(lambda *xs: tuple(xp.array(a, copy=True) for a in xs), **kw)
            snaps = dict(zip(s_keys, cfn(*s_arrs)))
        else:
            snaps = {}
        self._last_snap_bytes = sum(int(a.size) * int(a.dtype.itemsize) for a in snaps.values())
        self._snap = (int(bucket), per, snaps, None)

    def attach_post_tok0(self, post_tok0: Optional[Dict[Tuple[str, int], Any]]) -> None:
        if self._snap is not None and post_tok0 is not None:
            s_bk, per, snaps, _ = self._snap
            self._snap = (s_bk, per, snaps, post_tok0)

    def attach_post_k(self, post_k: Optional[Dict[Tuple[str, int], Any]], slot_order: Sequence[int]) -> None:
        del post_k, slot_order
        return None

    def _replay_q1(
        self, rs: Any, bucket: int, rejected: Dict[int, Tuple[_SlotVerifyRec, int]], slots: Sequence[int], batch: Any,
    ) -> None:
        if (max_d := max((d for _, d in rejected.values()), default=0)) <= 0:
            return
        np = _np()
        rs.ensure_weights_placed()
        on_dev, st, n = rs._ple_on_device, rs._store, rs._n
        b_loc, c_rat = int(bucket) // n, int(rs._cfg.indexer_compress_ratio)
        bt_ov = {int(slots[s]): tuple(int(p) for p in batch.block_tables[s]) for s in range(len(slots)) if int(slots[s]) in rejected}
        ordered = sorted(rejected)
        ple_lyrs = tuple(sorted(int(l) for l in rs._cfg.ple_layers))
        dt = np.int32 if on_dev else np.float32
        for sk in range(max_d):
            active = [(sl, rejected[sl][0]) for sl in ordered if sk < rejected[sl][1]]
            if not active:
                continue
            by_r = [active[r * b_loc : (r + 1) * b_loc] for r in range(n)]
            ents = [(r * b_loc + lane, int(rec.token_ids[sk]), int(sl)) for r, rr in enumerate(by_r) for lane, (sl, rec) in enumerate(rr)]
            if not ple_lyrs:
                ple_st = np.zeros((n, 1), dt)
            else:
                ple_rows = []
                for lyr in ple_lyrs:
                    vals = (ple_mod.batch_ple_hash_ids if on_dev else ple_mod.batch_ple_lookup)(
                        rs._layers[lyr].ple_lookup, [e[1] for e in ents], list(range(len(ents) + 1)), [1] * len(ents),
                        [e[2] for e in ents], lambda sl, fresh=False: rs._resolve_ple_prefix(sl, fresh=False),
                    )
                    mat = np.full((bucket, int(vals.shape[1])), -1, np.int32) if on_dev else np.zeros((bucket, int(vals.shape[1])), np.float32)
                    for pos_i, (ri, _, _) in enumerate(ents):
                        mat[ri] = vals[pos_i]
                    ple_rows.append(mat.reshape(n, b_loc, -1))
                ple_st = np.ascontiguousarray(np.stack(ple_rows, axis=1), dt)
            tok_ids = np.zeros((bucket,), np.int32)
            pos_1d = np.zeros((bucket,), np.int32)
            seq_lens = np.zeros((bucket,), np.int32)
            bt_arr = np.full((bucket, rs._p_max), rs._pad_page, np.int32)
            sl_arr = np.zeros((bucket,), np.int32)
            rope_cols = np.zeros((3, bucket), np.int32)
            open_cols = np.zeros((3, bucket), np.int32)
            for idx, (sl, rec) in enumerate(active):
                prev_k, now_k = int(rec.pre_kv + sk), int(rec.pre_kv + sk + 1)
                tok_ids[idx], pos_1d[idx], seq_lens[idx], sl_arr[idx] = int(rec.token_ids[sk]), prev_k, prev_k, int(sl)
                row_bt = (bt_ov[sl] if sl in bt_ov else rec.block_table)[: rs._p_max]
                if row_bt:
                    bt_arr[idx, : len(row_bt)] = np.asarray(row_bt, dtype=np.int32)
                if rec.rope_positions is not None:
                    rp_1 = np.asarray([row[sk] for row in rec.rope_positions], dtype=np.int32)
                elif 0 <= sl < st.state_slots and bool(st.has_mrope_delta[sl]):
                    rp_1 = np.full((3,), int(prev_k + int(st.mrope_delta[sl])), dtype=np.int32)
                else:
                    rp_1 = np.full((3,), prev_k, dtype=np.int32)
                rope_cols[:, idx] = rp_1
                open_cols[:, idx] = st.open_blk_pos0[sl] if 0 <= sl < st.state_slots else 0
                if 0 <= sl < st.state_slots:
                    if (now_k % c_rat) != 0 and ((now_k // c_rat) * c_rat) >= prev_k:
                        st.open_blk_pos0[sl] = rp_1
                    if rec.rope_positions is not None and ((dk := int(np.max(rp_1)) + 1 - now_k) != 0 or bool(st.has_mrope_delta[sl])):
                        st.mrope_delta[sl], st.has_mrope_delta[sl] = np.int32(dk), True
                    st.advance_ple_ctx(sl, (int(rec.token_ids[sk]),), fresh=False)
            view = rs._ssot.stage_step_inplace(
                token_ids=tok_ids, positions=pos_1d, seq_lens=seq_lens, cu_q=np.arange(bucket + 1, dtype=np.int32),
                block_tables=bt_arr, linear_block_tables=sl_arr[:, None], t_bucket=bucket, s_bucket=bucket,
            )
            has_fr = any((int(rec.pre_kv) + sk) == 0 for _, rec in active)
            rep_out = rs._run_whole(bucket, 1, view, ple_st, rope_cols, open_cols, capture_aux=False, has_fresh=has_fr)
            if "block_until_ready" in dir(rep_out):
                rep_out.block_until_ready()

    def before_step(self, rs: Any, batch: Any, slots: Sequence[int], *, enumerating: bool) -> None:
        if self._snap is None:
            return
        np = _np()
        s_bk, per_slot, snaps, post_tok0 = self._snap
        if not enumerating and not ({int(s) for s in slots} & set(per_slot)):
            return
        rejected = {
            int(sl): (rec, int(batch.seq_lens[s]) - rec.pre_kv)
            for s, sl in enumerate(slots)
            if (rec := (per_slot[int(sl)] if int(sl) in per_slot else None)) is not None and rec.pre_kv <= int(batch.seq_lens[s]) < rec.pre_kv + rec.pre_q
        }
        self._snap = None
        if not rejected:
            return
        st, xp, c_rat = rs._store, rs._xp, int(rs._cfg.indexer_compress_ratio)
        for sl, (rec, _) in rejected.items():
            if 0 <= int(sl) < st.state_slots:
                st.open_blk_pos0[int(sl)] = np.asarray(rec.pre_open_blk_pos0, dtype=np.int32)
                st.mrope_delta[int(sl)] = np.int32(rec.pre_mrope_delta)
                st.has_mrope_delta[int(sl)] = bool(rec.pre_has_mrope_delta)
                if st.ple_ngram_keep > 0:
                    st.ple_ngram_ctx[int(sl)] = 0
                    st.ple_ngram_len[int(sl)] = np.int32(rec.pre_ple_len)
                    if rec.pre_ple_len > 0:
                        st.ple_ngram_ctx[int(sl), : rec.pre_ple_len] = np.asarray(rec.pre_ple_ctx, dtype=np.int32)
        tok0_ok = post_tok0 is not None and all(k in post_tok0 for k in snaps)
        tok0_slots = {sl: rd for sl, rd in rejected.items() if rd[1] == 1} if tok0_ok else {}
        replay_slots = {sl: rd for sl, rd in rejected.items() if sl not in tok0_slots}
        if snaps:
            s_keys = tuple(snaps.keys())
            s_arrs = tuple(snaps[k] for k in s_keys)
            c_arrs = tuple(st._by_kind[k[0]][k[1]] for k in s_keys)
            out_shs = tuple(pd_wire.arr_sharding(ca) for ca in c_arrs)
            m_pre = np.zeros((st.state_slots,), bool)
            for sl in replay_slots:
                if 0 <= int(sl) < st.state_slots:
                    m_pre[int(sl)] = True
            m_t0: Any = None
            t0_arrs: Tuple[Any, ...] = ()
            if tok0_slots:
                assert post_tok0 is not None
                t0_arrs = tuple(post_tok0[k] for k in s_keys)
                m_t0 = np.zeros((st.state_slots,), bool)
                for sl in tok0_slots:
                    if 0 <= int(sl) < st.state_slots:
                        m_t0[int(sl)] = True
            groups: Dict[Any, List[int]] = {}
            for idx, sh in enumerate(out_shs):
                groups.setdefault(_mask_sharding(rs, sh), []).append(idx)
            for mask_sh, idxs in groups.items():
                g_keys = tuple(s_keys[i] for i in idxs)
                g_s = tuple(s_arrs[i] for i in idxs)
                g_c = tuple(c_arrs[i] for i in idxs)
                g_shs = tuple(out_shs[i] for i in idxs)
                g_ndims = tuple(a.ndim for a in g_c)
                m_pre_dev = spmd_mesh.put_host_array_to_global_sharding(rs._jax, m_pre, m_pre.shape, mask_sh)
                if tok0_slots:
                    g_t0 = tuple(t0_arrs[i] for i in idxs)
                    m_t0_dev = spmd_mesh.put_host_array_to_global_sharding(rs._jax, m_t0, m_t0.shape, mask_sh)
                    sig = ("t0", g_keys, tuple((tuple(a.shape), str(a.dtype)) for a in g_c), g_shs)
                    fn = self._sel_cache[sig] if sig in self._sel_cache else None
                    if fn is None:
                        def _sel_tree_t0(mp: Any, mt: Any, sa_t: Any, t0_t: Any, ca_t: Any, _nd: Any = g_ndims) -> Tuple[Any, ...]:
                            m0 = mp.shape[0]
                            return tuple(
                                xp.where(mt.reshape((m0,) + (1,) * (nd - 1)), t0a, xp.where(mp.reshape((m0,) + (1,) * (nd - 1)), sa, ca))
                                for sa, t0a, ca, nd in zip(sa_t, t0_t, ca_t, _nd)
                            )

                        kw = {"out_shardings": g_shs} if all(s is not None for s in g_shs) else {}
                        fn = self._sel_cache[sig] = rs._jax.jit(_sel_tree_t0, **kw)
                    out_arrs = fn(m_pre_dev, m_t0_dev, g_s, g_t0, g_c)
                else:
                    sig = ("pre", g_keys, tuple((tuple(a.shape), str(a.dtype)) for a in g_c), g_shs)
                    fn = self._sel_cache[sig] if sig in self._sel_cache else None
                    if fn is None:
                        def _sel_tree_pre(mp: Any, sa_t: Any, ca_t: Any, _nd: Any = g_ndims) -> Tuple[Any, ...]:
                            m0 = mp.shape[0]
                            return tuple(xp.where(mp.reshape((m0,) + (1,) * (nd - 1)), sa, ca) for sa, ca, nd in zip(sa_t, ca_t, _nd))

                        kw = {"out_shardings": g_shs} if all(s is not None for s in g_shs) else {}
                        fn = self._sel_cache[sig] = rs._jax.jit(_sel_tree_pre, **kw)
                    out_arrs = fn(m_pre_dev, g_s, g_c)
                for (knd, lyr), oa in zip(g_keys, out_arrs):
                    st._by_kind[knd][lyr] = oa
        for sl, (rec, _) in tok0_slots.items():
            if 0 <= int(sl) < st.state_slots:
                if rec.rope_positions is not None:
                    rp_1 = np.asarray([row[0] for row in rec.rope_positions], dtype=np.int32)
                elif bool(st.has_mrope_delta[int(sl)]):
                    rp_1 = np.full((3,), int(rec.pre_kv + int(st.mrope_delta[int(sl)])), dtype=np.int32)
                else:
                    rp_1 = np.full((3,), int(rec.pre_kv), dtype=np.int32)
                prev_k, now_k = int(rec.pre_kv), int(rec.pre_kv + 1)
                if (now_k % c_rat) != 0 and ((now_k // c_rat) * c_rat) >= prev_k:
                    st.open_blk_pos0[int(sl)] = rp_1
                if rec.rope_positions is not None and ((dk := int(np.max(rp_1)) + 1 - now_k) != 0 or bool(st.has_mrope_delta[int(sl)])):
                    st.mrope_delta[int(sl)], st.has_mrope_delta[int(sl)] = np.int32(dk), True
                st.advance_ple_ctx(int(sl), (int(rec.token_ids[0]),), fresh=False)
        if replay_slots:
            self._replay_count += 1
            need_bk = max(s_bk, max(1, -(-len(replay_slots) // rs._n)) * rs._n)
            self._replay_q1(rs, need_bk, replay_slots, slots, batch)


def make_verify_rollback(mode: str) -> Any:
    """Construct verification rollback strategy: ``legacy``, ``slot_snapshot``, or ``per_token``."""
    m = str(mode)
    if m == "legacy":
        return RsVerifyRollback()
    if m == "slot_snapshot":
        return gdn_rb.SlotSnapshotRollback(RsVerifyRollback())
    if m == "per_token":
        return gdn_rb.PerTokenVerifyRollback()
    raise ValueError(f"Unknown decode_verify_rollback={mode!r}")


def can_capture_tok0(jax_mod: Any, store_by_kind: Optional[Mapping[str, Mapping[int, Any]]], n: int) -> bool:
    if not store_by_kind:
        return False
    non_page_bytes = sum(
        int(a.size) * int(a.dtype.itemsize)
        for knd in _STATE_KINDS
        for a in (store_by_kind[knd].values() if knd in store_by_kind else ())
    ) // max(1, int(n))
    devs = list(jax_mod.devices())
    if devs and "memory_stats" in dir(devs[0]):
        st = devs[0].memory_stats()
        if type(st) is dict and int(st["bytes_limit"] if "bytes_limit" in st else 0) > 0:
            free = int(st["bytes_limit"]) - int(st["bytes_in_use"] if "bytes_in_use" in st else 0)
            return non_page_bytes * 2 < free
    return True


def build_ragged_pad_batch(
    batch: SegmentBatch, q_all: Sequence[int], q_pad: int, pt: int, c: int, pb: int, pad_page: int,
) -> Optional[SegmentBatch]:
    num_seqs = len(batch.seq_lens)
    if str(batch.mode) == "prefill" and min(int(p) for p in batch.seq_lens) == 0:
        return None
    toks: List[int] = []
    poss: List[int] = []
    rp_rows: Optional[List[List[int]]] = [[] for _ in range(len(batch.rope_positions))] if batch.rope_positions is not None else None
    mm_locs: Optional[List[int]] = [] if batch.mm_feature_locs is not None else None
    mm_per_s: List[List[int]] = [[] for _ in range(num_seqs)]
    if batch.mm_feature_locs is not None:
        s_idx = 0
        for orig_loc in batch.mm_feature_locs:
            ol = int(orig_loc)
            while s_idx + 1 < num_seqs and ol >= int(batch.cu_q[s_idx + 1]):
                s_idx += 1
            mm_per_s[s_idx].append(ol - int(batch.cu_q[s_idx]))
    for s in range(num_seqs):
        ps, qs = int(batch.seq_lens[s]), int(q_all[s])
        lo, hi = int(batch.cu_q[s]), int(batch.cu_q[s + 1])
        if qs < 1 or qs > q_pad or hi - lo != qs:
            return None
        hi_blk = max(-(-(ps + q_pad) // pt), (((ps + q_pad) // c - 1) // pb) + 1)
        row = batch.block_tables[s]
        if any(not 0 <= int(p) < pad_page for p in row) or len(row) < hi_blk:
            return None
        if list(batch.positions[lo:hi]) != list(range(ps, ps + qs)):
            return None
        toks.extend(int(t) for t in batch.token_ids[lo:hi])
        toks.extend([0] * (q_pad - qs))
        poss.extend(int(p) for p in batch.positions[lo:hi])
        poss.extend(range(ps + qs, ps + q_pad))
        if rp_rows is not None and batch.rope_positions is not None:
            for r_i, rp_row in enumerate(batch.rope_positions):
                rp_rows[r_i].extend(int(v) for v in rp_row[lo:hi])
                last_rp = int(rp_row[hi - 1])
                rp_rows[r_i].extend([last_rp] * (q_pad - qs))
        if mm_locs is not None:
            for off in mm_per_s[s]:
                mm_locs.append(s * q_pad + off)
    rp_out = tuple(tuple(r) for r in rp_rows) if rp_rows is not None else None
    tt_mask: Optional[Tuple[int, ...]] = None
    if batch.text_tokens_mask is not None:
        m_list: List[int] = []
        for s in range(num_seqs):
            qs = int(q_all[s])
            lo, hi = int(batch.cu_q[s]), int(batch.cu_q[s + 1])
            m_list.extend(int(v) for v in batch.text_tokens_mask[lo:hi])
            m_list.extend([1] * (q_pad - qs))
        tt_mask = tuple(m_list)
    return SegmentBatch(
        tuple(toks), tuple(poss), tuple(int(p) for p in batch.seq_lens), (q_pad,) * num_seqs,
        tuple(q_pad * i for i in range(num_seqs + 1)), tuple(batch.block_tables), batch.mode,
        rope_positions=rp_out, mm_features=batch.mm_features,
        mm_feature_locs=(tuple(mm_locs) if mm_locs is not None else batch.mm_feature_locs),
        text_tokens_mask=tt_mask, mm_extra_input=batch.mm_extra_input,
    )


def pack_q_lens_direct(n: int, bucket: int, q_all: Sequence[int]) -> Any:
    np = _np()
    b_loc = int(bucket) // int(n)
    out = np.zeros((int(n), b_loc), np.int32)
    for s, qv in enumerate(q_all):
        out[s // b_loc, s % b_loc] = int(qv)
    return out


def _gdn_core_step(
    jax: Any, jnp: Any, lax: Any, wg: Any, qkv_b: Any, br_b: Any, ar_b: Any,
    conv_p: Any, rec_p: Any, slots: Any, *, b: int, q_len: int, nk: int, nv: int, dk: int, dv: int, ker: int, cdim: int, v3: bool, gdn_meta: Any,
) -> Tuple[Any, Any, Any]:
    if gdn_kda.can_use_pallas_gdn_decode(q_len, conv_p, rec_p, cdim, dk, dv, jax):
        gm = gdn_meta if (gdn_meta is not None and q_len == 1) else gdn_kda.build_gdn_decode_meta(b, jnp, slots=slots)
        return gdn_kda.gdn_decode_pallas_step(qkv_b.astype(jnp.float32), br_b.astype(jnp.float32), ar_b.astype(jnp.float32), conv_p, rec_p, wg.conv1d, wg.A_log, wg.dt_bias, gm, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, jnp=jnp, v3_layout=v3)
    return gdn_kda.gdn_decode_xla_step(qkv_b, br_b, ar_b, conv_p, rec_p, wg.conv1d, wg.A_log, wg.dt_bias, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, q=q_len, slots=slots, v3_layout=v3, jnp=jnp, lax=lax)


def _gdn_step(
    jax: Any, jnp: Any, lax: Any, cfg: Qwen38FlashNextConfig, wg: Any, mixed: Any, conv_p: Any, rec_p: Any,
    slots: Any, *, b: int, q: int, f8_qz: Any, f8_o: Any, gdn_meta: Any,
    capture_tok0: bool = False, q_valid: Any = None, capture_k: int = 0,
) -> Any:
    nk, nv = int(cfg.linear_num_key_heads), int(cfg.linear_num_value_heads)
    dk, dv, ker = int(cfg.linear_key_head_dim), int(cfg.linear_value_head_dim), int(cfg.linear_conv_kernel_dim)
    cdim, vdim = 2 * nk * dk + nv * dv, nv * dv
    if wg.in_proj_qkvz is not None:
        if f8_qz is not None:
            fqz = _linear(lax, jnp, mixed, wg.in_proj_qkvz, f8_qz)
            qkv, zr = fqz[:, :cdim], fqz[:, cdim:]
        else:
            qkv, zr = lin_mod.merged_linear_bf16(mixed, wg.in_proj_qkvz, (cdim, vdim), lax=lax, jnp=jnp)
    else:
        qkv, zr = lin_mod.bf16_dot(mixed, wg.in_proj_qkv, lax=lax, jnp=jnp), lin_mod.bf16_dot(mixed, wg.in_proj_z, lax=lax, jnp=jnp)
    br, ar = (
        lin_mod.merged_linear_bf16(mixed, wg.in_proj_ba, (nv, nv), lax=lax, jnp=jnp) if wg.in_proj_ba is not None
        else (lin_mod.bf16_dot(mixed, wg.in_proj_b, lax=lax, jnp=jnp), lin_mod.bf16_dot(mixed, wg.in_proj_a, lax=lax, jnp=jnp))
    )
    v3 = conv_p.ndim == 3 and int(conv_p.shape[-1]) == cdim
    cn_t0, rn_t0 = conv_p, rec_p
    cap_k = int(capture_k)
    if cap_k > 1 and q > 1:
        core, cn, rn, cn_t0, rn_t0 = gdn_rb.capture_per_token_gdn_step(
            _gdn_core_step, jax, jnp, lax, wg, qkv, br, ar, conv_p, rec_p, slots,
            b=b, q=q, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, cdim=cdim, v3=v3, q_valid=q_valid,
        )
    elif q_valid is not None:
        qkv_3, br_3, ar_3, qv_32 = qkv.reshape(b, q, cdim), br.reshape(b, q, nv), ar.reshape(b, q, nv), jnp.asarray(q_valid, jnp.int32)
        cn_cur, rn_cur, core_l = conv_p, rec_p, []
        for s_t in range(q):
            sl_t = jnp.where(jnp.int32(s_t) < qv_32, slots, jnp.int32(0))
            c_s, cn_cur, rn_cur = _gdn_core_step(jax, jnp, lax, wg, qkv_3[:, s_t : s_t + 1].reshape(b, cdim), br_3[:, s_t : s_t + 1].reshape(b, nv), ar_3[:, s_t : s_t + 1].reshape(b, nv), cn_cur, rn_cur, sl_t, b=b, q_len=1, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, cdim=cdim, v3=v3, gdn_meta=None)
            core_l.append(c_s.reshape(b, 1, nv, dv))
            if s_t == 0:
                cn_t0, rn_t0 = cn_cur, rn_cur
        core, cn, rn = (core_l[0] if q == 1 else jnp.concatenate(core_l, axis=1)), cn_cur, rn_cur
    elif capture_tok0 and q > 1:
        qkv_3, br_3, ar_3 = qkv.reshape(b, q, cdim), br.reshape(b, q, nv), ar.reshape(b, q, nv)
        core0, cn_t0, rn_t0 = _gdn_core_step(jax, jnp, lax, wg, qkv_3[:, :1].reshape(b, cdim), br_3[:, :1].reshape(b, nv), ar_3[:, :1].reshape(b, nv), conv_p, rec_p, slots, b=b, q_len=1, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, cdim=cdim, v3=v3, gdn_meta=None)
        core_r, cn, rn = _gdn_core_step(jax, jnp, lax, wg, qkv_3[:, 1:].reshape(b * (q - 1), cdim), br_3[:, 1:].reshape(b * (q - 1), nv), ar_3[:, 1:].reshape(b * (q - 1), nv), cn_t0, rn_t0, slots, b=b, q_len=q - 1, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, cdim=cdim, v3=v3, gdn_meta=None)
        core = jnp.concatenate([core0.reshape(b, 1, nv, dv), core_r.reshape(b, q - 1, nv, dv)], axis=1)
    else:
        core, cn, rn = _gdn_core_step(jax, jnp, lax, wg, qkv, br, ar, conv_p, rec_p, slots, b=b, q_len=q, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, cdim=cdim, v3=v3, gdn_meta=gdn_meta)
    gn = norms.gated_rms_norm(core.reshape(b * q, nv, dv), zr.reshape(b * q, nv, dv), wg.norm, gate_type=cfg.output_gate_type, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    out = _linear(lax, jnp, gn.reshape(b * q, vdim), wg.out_proj, f8_o)
    return (out, cn, rn, cn_t0, rn_t0) if (capture_tok0 or (cap_k > 1 and q > 1)) else (out, cn, rn)


__all__ = [
    "RsVerifyRollback",
    "_SlotVerifyRec",
    "_gdn_core_step",
    "_gdn_step",
    "build_ragged_pad_batch",
    "can_capture_tok0",
    "make_verify_rollback",
    "pack_q_lens_direct",
]
