# -*- coding: utf-8 -*-
"""O(active) slot-snapshot & zero-replay per-token verify state rollback for GDN/PLE/ring pools."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

STATE_KINDS: Tuple[str, ...] = ("gdn_conv", "gdn_recurrent", "ple_conv", "ring")


@dataclass(frozen=True)
class SlotVerifyRecord:
    """Host metadata snapshot per active sequence slot prior to speculative verify."""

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


def capture_per_token_gdn_step(
    core_step_fn: Callable[..., Tuple[Any, Any, Any]],
    jax: Any, jnp: Any, lax: Any, wg: Any, qkv: Any, br: Any, ar: Any,
    conv_p: Any, rec_p: Any, slots: Any, *,
    b: int, q: int, nk: int, nv: int, dk: int, dv: int, ker: int, cdim: int, v3: bool,
    q_valid: Any = None,
) -> Tuple[Any, Any, Any, Any, Any]:
    """Run GDN q=1 steps for t=0..q-1 and capture ``[b, q, ...]`` active-slot states."""
    qkv_3 = qkv.reshape(b, q, cdim)
    br_3 = br.reshape(b, q, nv)
    ar_3 = ar.reshape(b, q, nv)
    qv_32 = jnp.asarray(q_valid, jnp.int32) if q_valid is not None else None
    cn_cur, rn_cur = conv_p, rec_p
    core_l, cn_hist, rn_hist = [], [], []
    for s_t in range(q):
        sl_t = jnp.where(jnp.int32(s_t) < qv_32, slots, jnp.int32(0)) if qv_32 is not None else slots
        c_s, cn_cur, rn_cur = core_step_fn(
            jax, jnp, lax, wg,
            qkv_3[:, s_t : s_t + 1].reshape(b, cdim),
            br_3[:, s_t : s_t + 1].reshape(b, nv),
            ar_3[:, s_t : s_t + 1].reshape(b, nv),
            cn_cur, rn_cur, sl_t,
            b=b, q_len=1, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, cdim=cdim, v3=v3, gdn_meta=None,
        )
        core_l.append(c_s.reshape(b, 1, nv, dv))
        cn_hist.append(cn_cur[slots])
        rn_hist.append(rn_cur[slots])
    core = core_l[0] if q == 1 else jnp.concatenate(core_l, axis=1)
    cn_k = jnp.stack(cn_hist, axis=1)
    rn_k = jnp.stack(rn_hist, axis=1)
    return core, cn_cur, rn_cur, cn_k, rn_k


def select_captured_states(jnp: Any, pre_rows: Any, post_k_rows: Any, accept_counts: Any) -> Any:
    """Select exact state per sequence: ``pre_rows`` when accept==0 else ``post_k_rows[i, accept-1]``."""
    b = int(pre_rows.shape[0])
    q = int(post_k_rows.shape[1])
    acc = jnp.asarray(accept_counts, jnp.int32).reshape(b)
    row_ix = jnp.arange(b, dtype=jnp.int32)
    tok_ix = jnp.clip(acc - jnp.int32(1), 0, max(0, q - 1))
    picked = post_k_rows[row_ix, tok_ix]
    use_pre = (acc <= jnp.int32(0)).reshape((b,) + (1,) * (pre_rows.ndim - 1))
    return jnp.where(use_pre, jnp.asarray(pre_rows, picked.dtype), picked)


def _repl_sharding(jax_mod: Any, ref_arr: Any, default_repl: Any) -> Any:
    from jax.sharding import NamedSharding, PartitionSpec as P

    sh = ref_arr.sharding if "sharding" in dir(ref_arr) else None
    mesh = sh.mesh if (sh is not None and "mesh" in dir(sh)) else None
    if mesh is not None:
        return NamedSharding(mesh, P())
    return default_repl


def _place_on_sharding(jax_mod: Any, host_np: Any, sh: Any) -> Any:
    import numpy as np

    mesh = sh.mesh if (sh is not None and "mesh" in dir(sh)) else None
    if mesh is not None and "spec" in dir(sh) and len(sh.spec) == 0:
        devs = list(sh.addressable_devices)
        return jax_mod.make_array_from_single_device_arrays(
            tuple(host_np.shape), sh, [jax_mod.device_put(host_np, d) for d in devs]
        )
    if sh is not None and "device_set" in dir(sh) and len(sh.device_set) == 1:
        dev = next(iter(sh.device_set))
        return jax_mod.device_put(np.asarray(host_np), dev)
    return jax_mod.device_put(host_np)


def _gather_active_rows(
    jax_mod: Any, xp: Any, copy_cache: Dict[Any, Any], store_by_kind: Mapping[str, Mapping[int, Any]],
    active_slots: Sequence[int], default_repl: Any, state_kinds: Tuple[str, ...] = STATE_KINDS,
) -> Dict[Tuple[str, int], Any]:
    """Gather ONLY ``O(len(active_slots))`` rows per pool on device (replaces full-pool copies)."""
    import numpy as np

    s_keys = tuple((knd, int(lyr)) for knd in state_kinds for lyr in sorted(store_by_kind[knd]) if knd in store_by_kind)
    if not s_keys or not active_slots:
        return {}
    s_arrs = tuple(store_by_kind[k][l] for k, l in s_keys)
    repl_shs = tuple(_repl_sharding(jax_mod, a, default_repl) for a in s_arrs)
    ix_np = np.asarray([int(s) for s in active_slots], dtype=np.int32)
    sig = ("slot_snap", s_keys, tuple((tuple(a.shape), str(a.dtype)) for a in s_arrs), len(active_slots), repl_shs)
    fn = copy_cache[sig] if sig in copy_cache else None
    if fn is None:
        out_kw: Dict[str, Any] = {"out_shardings": repl_shs} if all(s is not None for s in repl_shs) else {}
        fn = copy_cache[sig] = jax_mod.jit(lambda ix, *xs: tuple(xp.array(a[ix], copy=True) for a in xs), **out_kw)
    ix_dev = _place_on_sharding(jax_mod, ix_np, repl_shs[0])
    return dict(zip(s_keys, fn(ix_dev, *s_arrs)))


def _scatter_slot_rows(
    jax_mod: Any, xp: Any, sel_cache: Dict[Any, Any], store_by_kind: Mapping[str, Dict[int, Any]],
    rows_by_key: Mapping[Tuple[str, int], Any], slot_indices: Sequence[int], default_repl: Any,
    *, mask_rows: Optional[Sequence[bool]] = None,
) -> None:
    """Scatter updated/restored active slot rows directly back into ``store_by_kind``."""
    import numpy as np

    if not rows_by_key or not slot_indices:
        return
    s_keys = tuple(k for k in rows_by_key if k[0] in store_by_kind and k[1] in store_by_kind[k[0]])
    if not s_keys:
        return
    c_arrs = tuple(store_by_kind[k][l] for k, l in s_keys)
    r_arrs = tuple(rows_by_key[k] for k in s_keys)
    out_shs = tuple((a.sharding if "sharding" in dir(a) else None) for a in c_arrs)
    repl0 = _repl_sharding(jax_mod, c_arrs[0], default_repl)
    sl_np = np.asarray(
        [int(sl) if (mask_rows is None or mask_rows[i]) else -1 for i, sl in enumerate(slot_indices)],
        dtype=np.int32,
    )
    sig = ("slot_scatter", s_keys, tuple((tuple(a.shape), str(a.dtype)) for a in c_arrs), tuple((tuple(r.shape), str(r.dtype)) for r in r_arrs), out_shs)
    fn = sel_cache[sig] if sig in sel_cache else None
    if fn is None:
        n_k = len(s_keys)

        def _scatter(ix: Any, *both: Any) -> Tuple[Any, ...]:
            cur = both[:n_k]
            upd = both[n_k:]
            out = []
            for ca, ra in zip(cur, upd):
                oob = xp.int32(int(ca.shape[0]))
                w_ix = xp.where(ix >= xp.int32(0), ix, oob)
                out.append(ca.at[w_ix].set(xp.asarray(ra, ca.dtype), mode="drop"))
            return tuple(out)

        out_kw: Dict[str, Any] = {"out_shardings": out_shs} if all(s is not None for s in out_shs) else {}
        fn = sel_cache[sig] = jax_mod.jit(_scatter, **out_kw)
    ix_dev = _place_on_sharding(jax_mod, sl_np, repl0)
    res = fn(ix_dev, *c_arrs, *r_arrs)
    for (knd, lyr), oa in zip(s_keys, res):
        store_by_kind[knd][lyr] = oa


def _record_slots(rs: Any, batch: Any, slots: Sequence[int], q: int) -> Tuple[List[int], Dict[int, SlotVerifyRecord]]:
    st = rs._store
    b_rope = batch.rope_positions
    active: List[int] = []
    per: Dict[int, SlotVerifyRecord] = {}
    for s, sl in enumerate(slots):
        sli, lo, hi = int(sl), int(batch.cu_q[s]), int(batch.cu_q[s + 1])
        if sli > 0:
            active.append(sli)
        rp_sl = tuple(tuple(int(v) for v in row[lo:hi]) for row in b_rope) if b_rope is not None else None
        in_st = 0 <= sli < st.state_slots
        ple_len = min(int(st.ple_ngram_len[sli]), st.ple_ngram_keep) if (in_st and st.ple_ngram_keep > 0) else 0
        ple_ctx = tuple(int(v) for v in st.ple_ngram_ctx[sli, :ple_len].tolist()) if ple_len > 0 else ()
        per[sli] = SlotVerifyRecord(
            int(batch.seq_lens[s]), int(q), tuple(int(t) for t in batch.token_ids[lo:hi]),
            tuple(int(p) for p in batch.block_tables[s]), ple_ctx, ple_len,
            tuple(int(v) for v in st.open_blk_pos0[sli].tolist()) if in_st else (0, 0, 0),
            int(st.mrope_delta[sli]) if in_st else 0, bool(st.has_mrope_delta[sli]) if in_st else False, rp_sl,
        )
    return active, per


def _reset_host_slot_meta(np_mod: Any, st: Any, sl: int, rec: SlotVerifyRecord) -> None:
    if not (0 <= int(sl) < st.state_slots):
        return
    st.open_blk_pos0[int(sl)] = np_mod.asarray(rec.pre_open_blk_pos0, dtype=np_mod.int32)
    st.mrope_delta[int(sl)] = np_mod.int32(rec.pre_mrope_delta)
    st.has_mrope_delta[int(sl)] = bool(rec.pre_has_mrope_delta)
    if st.ple_ngram_keep > 0:
        st.ple_ngram_ctx[int(sl)] = 0
        st.ple_ngram_len[int(sl)] = np_mod.int32(rec.pre_ple_len)
        if rec.pre_ple_len > 0:
            st.ple_ngram_ctx[int(sl), : rec.pre_ple_len] = np_mod.asarray(rec.pre_ple_ctx, dtype=np_mod.int32)


def _advance_host_slot_meta_k(np_mod: Any, st: Any, sl: int, rec: SlotVerifyRecord, accept_d: int, c_rat: int) -> None:
    if not (0 <= int(sl) < st.state_slots):
        return
    for sk in range(int(accept_d)):
        prev_k, now_k = int(rec.pre_kv + sk), int(rec.pre_kv + sk + 1)
        if rec.rope_positions is not None:
            rp_1 = np_mod.asarray([row[sk] for row in rec.rope_positions], dtype=np_mod.int32)
        elif bool(st.has_mrope_delta[int(sl)]):
            rp_1 = np_mod.full((3,), int(prev_k + int(st.mrope_delta[int(sl)])), dtype=np_mod.int32)
        else:
            rp_1 = np_mod.full((3,), prev_k, dtype=np_mod.int32)
        if (now_k % c_rat) != 0 and ((now_k // c_rat) * c_rat) >= prev_k:
            st.open_blk_pos0[int(sl)] = rp_1
        if rec.rope_positions is not None:
            dk = int(np_mod.max(rp_1)) + 1 - now_k
            if dk != 0 or bool(st.has_mrope_delta[int(sl)]):
                st.mrope_delta[int(sl)] = np_mod.int32(dk)
                st.has_mrope_delta[int(sl)] = True
        st.advance_ple_ctx(int(sl), (int(rec.token_ids[sk]),), fresh=False)


class SlotSnapshotRollback:
    """O(active_slots) gather snapshot + fast tok0-restore + replay fallback for d>1."""

    def __init__(self, replay_cls_fn: Callable[..., Any]) -> None:
        self.mode = "slot_snapshot"
        self._replay_helper = replay_cls_fn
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
        active_slots, per = _record_slots(rs, batch, slots, q)
        snaps = _gather_active_rows(rs._jax, rs._xp, self._copy_cache, rs._store._by_kind, active_slots, rs._repl)
        self._last_snap_bytes = sum(int(a.size) * int(a.dtype.itemsize) for a in snaps.values())
        self._snap = (int(bucket), list(active_slots), per, snaps, None)

    def attach_post_tok0(self, post_tok0: Optional[Dict[Tuple[str, int], Any]]) -> None:
        if self._snap is not None and post_tok0 is not None:
            s_bk, act_slots, per, snaps, _ = self._snap
            self._snap = (s_bk, act_slots, per, snaps, post_tok0)

    def attach_post_k(self, post_k: Optional[Dict[Tuple[str, int], Any]], slot_order: Sequence[int]) -> None:
        del post_k, slot_order
        return None

    def before_step(self, rs: Any, batch: Any, slots: Sequence[int], *, enumerating: bool) -> None:
        if self._snap is None:
            return
        import numpy as np

        s_bk, act_slots, per_slot, snaps, post_tok0 = self._snap
        if not enumerating and not ({int(s) for s in slots} & set(per_slot)):
            return
        rejected = {
            int(sl): (per_slot[int(sl)], int(batch.seq_lens[s]) - per_slot[int(sl)].pre_kv)
            for s, sl in enumerate(slots)
            if int(sl) in per_slot and per_slot[int(sl)].pre_kv <= int(batch.seq_lens[s]) < per_slot[int(sl)].pre_kv + per_slot[int(sl)].pre_q
        }
        self._snap = None
        if not rejected:
            return
        st, c_rat = rs._store, int(rs._cfg.indexer_compress_ratio)
        for sl, (rec, _) in rejected.items():
            _reset_host_slot_meta(np, st, sl, rec)

        tok0_ok = post_tok0 is not None and all(k in post_tok0 for k in snaps)
        tok0_slots = {sl: rd for sl, rd in rejected.items() if rd[1] == 1} if tok0_ok else {}
        replay_slots = {sl: rd for sl, rd in rejected.items() if sl not in tok0_slots}
        slot_to_row = {int(sl): idx for idx, sl in enumerate(act_slots)}

        if snaps and act_slots:
            if replay_slots:
                r_idxs = np.asarray([slot_to_row[sl] for sl in replay_slots if sl in slot_to_row], dtype=np.int32)
                r_slots = [sl for sl in replay_slots if sl in slot_to_row]
                if r_slots:
                    r_rows = {k: (snaps[k] if len(r_idxs) == len(act_slots) and r_idxs.tolist() == list(range(len(act_slots))) else snaps[k][r_idxs]) for k in snaps}
                    _scatter_slot_rows(rs._jax, rs._xp, self._sel_cache, st._by_kind, r_rows, r_slots, rs._repl)
            if tok0_slots and post_tok0 is not None:
                t_slots = list(tok0_slots.keys())
                # post_tok0 may hold full pool (legacy tok0 snapshot) or O(B) active rows.
                t_sample = next(iter(post_tok0.values()))
                is_full = int(t_sample.shape[0]) == int(st.state_slots)
                t_ix = np.asarray(t_slots if is_full else [slot_to_row[sl] for sl in t_slots if sl in slot_to_row], dtype=np.int32)
                t_rows = {k: post_tok0[k][t_ix] for k in snaps}
                _scatter_slot_rows(rs._jax, rs._xp, self._sel_cache, st._by_kind, t_rows, t_slots, rs._repl)

        for sl, (rec, _) in tok0_slots.items():
            _advance_host_slot_meta_k(np, st, sl, rec, 1, c_rat)
        if replay_slots:
            self._replay_count += 1
            need_bk = max(s_bk, max(1, -(-len(replay_slots) // rs._n)) * rs._n)
            self._replay_helper._replay_q1(rs, need_bk, replay_slots, slots, batch)


class PerTokenVerifyRollback:
    """Zero-replay verify rollback capturing per-token states [B, q, ...] and restoring directly."""

    def __init__(self) -> None:
        self.mode = "per_token"
        self._snap: Any = None
        self._copy_cache: Dict[Any, Any] = {}
        self._sel_cache: Dict[Any, Any] = {}
        self._sel_k_cache: Dict[Any, Any] = {}
        self._last_snap_bytes: int = 0
        self._replay_count: int = 0

    def snapshot_bytes(self) -> int:
        return int(self._last_snap_bytes)

    def replay_calls(self) -> int:
        return int(self._replay_count)

    def snapshot(self, rs: Any, batch: Any, slots: Sequence[int], bucket: int, q: int) -> None:
        active_slots, per = _record_slots(rs, batch, slots, q)
        snaps = _gather_active_rows(rs._jax, rs._xp, self._copy_cache, rs._store._by_kind, active_slots, rs._repl)
        self._last_snap_bytes = sum(int(a.size) * int(a.dtype.itemsize) for a in snaps.values())
        self._snap = (int(bucket), list(active_slots), per, snaps, None, ())

    def attach_post_tok0(self, post_tok0: Optional[Dict[Tuple[str, int], Any]]) -> None:
        del post_tok0
        return None

    def attach_post_k(self, post_k: Optional[Dict[Tuple[str, int], Any]], slot_order: Sequence[int]) -> None:
        if self._snap is not None and post_k is not None:
            s_bk, act_slots, per, snaps, _, _ = self._snap
            self._last_snap_bytes = sum(int(a.size) * int(a.dtype.itemsize) for a in snaps.values()) + sum(
                int(a.size) * int(a.dtype.itemsize) for a in post_k.values()
            )
            self._snap = (s_bk, act_slots, per, snaps, post_k, tuple(int(s) for s in slot_order))

    def before_step(self, rs: Any, batch: Any, slots: Sequence[int], *, enumerating: bool) -> None:
        if self._snap is None:
            return
        import numpy as np

        _s_bk, act_slots, per_slot, snaps, post_k, slot_order = self._snap
        if not enumerating and not ({int(s) for s in slots} & set(per_slot)):
            return
        rejected = {
            int(sl): (per_slot[int(sl)], int(batch.seq_lens[s]) - per_slot[int(sl)].pre_kv)
            for s, sl in enumerate(slots)
            if int(sl) in per_slot and per_slot[int(sl)].pre_kv <= int(batch.seq_lens[s]) < per_slot[int(sl)].pre_kv + per_slot[int(sl)].pre_q
        }
        self._snap = None
        if not rejected:
            return
        st, c_rat = rs._store, int(rs._cfg.indexer_compress_ratio)
        pre_pos = {int(sl): idx for idx, sl in enumerate(act_slots)}
        cap_pos = {int(sl): idx for idx, sl in enumerate(slot_order) if int(sl) > 0}
        rej_slots = [sl for sl in rejected if sl in pre_pos and (post_k is None or sl in cap_pos)]
        if snaps and rej_slots:
            xp = rs._xp
            pre_idx = np.asarray([pre_pos[sl] for sl in rej_slots], dtype=np.int32)
            acc_np = np.asarray([int(rejected[sl][1]) for sl in rej_slots], dtype=np.int32)
            if post_k is not None and all(k in post_k for k in snaps):
                cap_idx = np.asarray([cap_pos[sl] for sl in rej_slots], dtype=np.int32)
                picked_rows: Dict[Tuple[str, int], Any] = {}
                for k in snaps:
                    pre_r = snaps[k][pre_idx]
                    pk_r = post_k[k][cap_idx]
                    repl_k = _repl_sharding(rs._jax, pre_r, rs._repl)
                    acc_dev = _place_on_sharding(rs._jax, acc_np, repl_k)
                    sel_sig = ("sel_k", tuple(pre_r.shape), tuple(pk_r.shape), str(pre_r.dtype), repl_k)
                    sfn = self._sel_k_cache[sel_sig] if sel_sig in self._sel_k_cache else None
                    if sfn is None:
                        sfn = self._sel_k_cache[sel_sig] = rs._jax.jit(
                            lambda pr, pkr, ac: select_captured_states(xp, pr, pkr, ac),
                            out_shardings=repl_k,
                        )
                    picked_rows[k] = sfn(pre_r, pk_r, acc_dev)
                _scatter_slot_rows(rs._jax, xp, self._sel_cache, st._by_kind, picked_rows, rej_slots, rs._repl)
            else:
                r_rows = {k: snaps[k][pre_idx] for k in snaps}
                _scatter_slot_rows(rs._jax, xp, self._sel_cache, st._by_kind, r_rows, rej_slots, rs._repl)
        for sl, (rec, d_acc) in rejected.items():
            _reset_host_slot_meta(np, st, sl, rec)
            _advance_host_slot_meta_k(np, st, sl, rec, d_acc, c_rat)


__all__ = [
    "PerTokenVerifyRollback",
    "STATE_KINDS",
    "SlotSnapshotRollback",
    "SlotVerifyRecord",
    "capture_per_token_gdn_step",
    "select_captured_states",
]
