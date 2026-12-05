# -*- coding: utf-8 -*-
"""Decode execution strategies (grouped legacy vs K-group / whole-step fused with local donating AOT)."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from rtp_llm.tpu.worker.runtime import pd_wire

from .rs_layout import _RS_AXIS


class _DonatingAotEntry:
    """Local Qwen3.8 donate-aware compiled executable with shape-guard fallback."""

    def __init__(self, key: Any, jitted_fn: Any, compiled_fn: Any, expect_sig: Tuple[Tuple[Tuple[int, ...], str], ...], donate_nums: Tuple[int, ...]) -> None:
        self.key = key
        self.jitted_fn = jitted_fn
        self.compiled_fn = compiled_fn
        self.expect_sig = expect_sig
        self.donate_nums = donate_nums
        self.jit_calls: int = 1
        self.aot_calls: int = 0
        self.shape_misses: int = 0


class LocalDonatingAotRegistry:
    """Standalone Qwen3.8 group-composition & donate-aware AOT dispatch helper (Stage 1)."""

    def __init__(self, jax_mod: Any) -> None:
        self._jax = jax_mod
        self._entries: Dict[Any, _DonatingAotEntry] = {}

    def _leaf_sig(self, args: Tuple[Any, ...]) -> Tuple[Tuple[Tuple[int, ...], str], ...]:
        leaves = self._jax.tree_util.tree_leaves(args)
        sig: List[Tuple[Tuple[int, ...], str]] = []
        for x in leaves:
            if "shape" in dir(x) and "dtype" in dir(x):
                sig.append((tuple(int(d) for d in x.shape), str(x.dtype)))
            else:
                sig.append(((), type(x).__name__))
        return tuple(sig)

    def call(
        self,
        key: Any,
        fn: Callable[..., Any],
        args: Tuple[Any, ...],
        *,
        in_shardings: Optional[Tuple[Any, ...]] = None,
        out_shardings: Optional[Any] = None,
        donate_argnums: Tuple[int, ...] = (),
        enable_aot: bool = True,
    ) -> Tuple[Any, bool]:
        """Execute compiled donated plan when shape matches; compile or fallback cleanly otherwise."""
        sig = self._leaf_sig(args)
        entry = self._entries[key] if key in self._entries else None
        if entry is None:
            jit_kw: Dict[str, Any] = {}
            if in_shardings is not None:
                jit_kw["in_shardings"] = in_shardings
            if out_shardings is not None:
                jit_kw["out_shardings"] = out_shardings
            if donate_argnums:
                jit_kw["donate_argnums"] = donate_argnums
            jitted = self._jax.jit(fn, **jit_kw)
            if enable_aot:
                compiled = jitted.lower(*args).compile()
                entry = _DonatingAotEntry(key, jitted, compiled, sig, tuple(donate_argnums))
                self._entries[key] = entry
                return compiled(*args), False
            entry = _DonatingAotEntry(key, jitted, jitted, sig, tuple(donate_argnums))
            self._entries[key] = entry
            return jitted(*args), False

        if enable_aot and sig == entry.expect_sig:
            entry.aot_calls += 1
            return entry.compiled_fn(*args), True

        entry.shape_misses += 1
        entry.jit_calls += 1
        return entry.jitted_fn(*args), False

    def clear(self) -> None:
        self._entries.clear()

    def stats(self) -> Dict[str, Any]:
        return {
            "plans": {
                str(k): {
                    "jit_calls": e.jit_calls,
                    "aot_calls": e.aot_calls,
                    "shape_misses": e.shape_misses,
                    "donated_argnums": list(e.donate_nums),
                }
                for k, e in self._entries.items()
            },
            "aot_hits": sum(e.aot_calls for e in self._entries.values()),
            "jit_calls": sum(e.jit_calls for e in self._entries.values()),
            "shape_misses": sum(e.shape_misses for e in self._entries.values()),
        }


class DecodeStepExecutor(Protocol):
    """Execution strategy for Qwen3.8 Regime-S step dispatch."""

    mode: str

    def run_step(
        self,
        rs: Any,
        *,
        bucket: int,
        q: int,
        eff_p: int,
        eff_merge: str,
        sh_pool: bool,
        has_fresh: bool,
        cap_t0: bool,
        cap_k: int,
        has_rag: bool,
        capture_aux: bool,
        has_fmap: bool,
        has_mm: bool,
        e_head: Tuple[Any, ...],
        mm_embeds_stack: Any,
        mm_mask_stack: Any,
        bt_dev: Any,
        view: Any,
        rp_dev: Any,
        ob_dev: Any,
        p_dev: Any,
        ql_dev: Any,
        tok0_snaps: Optional[Dict[Tuple[str, int], Any]],
    ) -> Tuple[Any, Any]: ...

    def stats(self) -> Dict[str, Any]: ...

    def reset(self) -> None: ...


class GroupedDecodeExecutor:
    """Default per-group launch strategy identical to legacy Regime-S execution."""

    mode = "grouped"

    def __init__(self) -> None:
        self._steps: int = 0
        self._launch_count: int = 0
        self._last_launches: int = 0

    def run_step(
        self,
        rs: Any,
        *,
        bucket: int,
        q: int,
        eff_p: int,
        eff_merge: str,
        sh_pool: bool,
        has_fresh: bool,
        cap_t0: bool,
        cap_k: int,
        has_rag: bool,
        capture_aux: bool,
        has_fmap: bool,
        has_mm: bool,
        e_head: Tuple[Any, ...],
        mm_embeds_stack: Any,
        mm_mask_stack: Any,
        bt_dev: Any,
        view: Any,
        rp_dev: Any,
        ob_dev: Any,
        p_dev: Any,
        ql_dev: Any,
        tok0_snaps: Optional[Dict[Tuple[str, int], Any]],
    ) -> Tuple[Any, Any]:
        put_b = lambda a: rs._put(a, rs._shard_b)
        ek, _ = rs._get_embed_fn(bucket, q, has_fmap=has_fmap, has_mm=has_mm)
        if has_mm:
            h = rs._layer_exec.call_executable(ek, e_head + (put_b(mm_embeds_stack), put_b(mm_mask_stack), rs._emb_stable))
        else:
            h = rs._layer_exec.call_executable(ek, e_head + (rs._emb_stable,), aot_head=e_head, aot_stable=rs._emb_stable, aot_tail=())
        launches = 1
        for grp, (grp_w, grp_sp, p_geom, p_sl_g, p_sc_g) in zip(rs._layer_groups, rs._group_meta):
            gk, _ = rs._get_group_fn(
                grp.sig, grp_sp, bucket, q, p_geom, has_fresh=has_fresh, capture_tok0=cap_t0,
                has_ragged=has_rag, sharded_pool=sh_pool, pool_merge_mode=eff_merge, p_max_ov=eff_p, capture_k=cap_k,
            )
            base_meta = (bt_dev, view.seq_lens_d, view.linear_slots_d, view.fresh_mask_d, rp_dev, ob_dev, p_dev, p_sl_g, p_sc_g)
            meta_arg = base_meta + (ql_dev,) if has_rag else base_meta
            gres = rs._layer_exec.call_executable(gk, (h, rs._group_state_rs(grp, rs._store._by_kind, sharded_pool=sh_pool), grp_w, meta_arg))
            launches += 1
            h = gres[0]
            rs._put_group_state_rs(grp, gres[1], rs._store._by_kind)
            if tok0_snaps is not None:
                rs._put_group_t0_rs(grp, gres[2], tok0_snaps)
        fk, _ = rs._get_final_fn(bucket, q, capture_aux)
        sample, aux = rs._layer_exec.call_executable(fk, (h, rs._m_flat_stable), aot_head=(h,), aot_stable=rs._m_flat_stable, aot_tail=())
        launches += 1
        self._steps += 1
        self._launch_count += launches
        self._last_launches = launches
        return sample, aux

    def stats(self) -> Dict[str, Any]:
        return {"mode": self.mode, "steps": self._steps, "launch_count": self._launch_count, "last_launches": self._last_launches}

    def reset(self) -> None:
        self._steps = self._launch_count = self._last_launches = 0


class FusedDecodeExecutor:
    """Coalesce K consecutive groups (`launch_fusion > 0`) or whole step (`launch_fusion == -1`) into donated XLA executables."""

    def __init__(self, jax_mod: Any, *, k_fuse: int, donate_enabled: bool = True) -> None:
        self._jax = jax_mod
        self.k_fuse = int(k_fuse)
        self.mode = "whole_step" if self.k_fuse == -1 else f"chunk_{self.k_fuse}"
        self._donate_enabled = bool(donate_enabled)
        self._aot_reg = LocalDonatingAotRegistry(jax_mod)
        self._builders: Dict[Any, Tuple[Callable[..., Any], Tuple[Any, ...], Any]] = {}
        self._steps: int = 0
        self._launch_count: int = 0
        self._last_launches: int = 0

    def _tree_sharding(self, rs: Any, tree: Any) -> Any:
        return self._jax.tree_util.tree_map(lambda x: pd_wire.arr_sharding(x) or rs._repl, tree)

    def _meta_sharding(self, rs: Any, meta_arg: Tuple[Any, ...]) -> Tuple[Any, ...]:
        return tuple(pd_wire.arr_sharding(x) or rs._repl for x in meta_arg)

    def _run_whole_fused(
        self,
        rs: Any,
        *,
        bucket: int,
        q: int,
        eff_p: int,
        eff_merge: str,
        sh_pool: bool,
        has_fresh: bool,
        cap_t0: bool,
        cap_k: int,
        has_rag: bool,
        capture_aux: bool,
        has_fmap: bool,
        has_mm: bool,
        e_head: Tuple[Any, ...],
        mm_embeds_stack: Any,
        mm_mask_stack: Any,
        bt_dev: Any,
        view: Any,
        rp_dev: Any,
        ob_dev: Any,
        p_dev: Any,
        ql_dev: Any,
        tok0_snaps: Optional[Dict[Tuple[str, int], Any]],
    ) -> Tuple[Any, Any]:
        put_b = lambda a: rs._put(a, rs._shard_b)
        e_args = e_head + ((put_b(mm_embeds_stack), put_b(mm_mask_stack), rs._emb_stable) if has_mm else (rs._emb_stable,))
        _, e_fn = rs._get_embed_fn(bucket, q, has_fmap=has_fmap, has_mm=has_mm)
        _, f_fn = rs._get_final_fn(bucket, q, capture_aux)
        has_cap = cap_t0 or (cap_k > 1)
        all_st = tuple(rs._group_state_rs(grp, rs._store._by_kind, sharded_pool=sh_pool) for grp in rs._layer_groups)
        all_w = tuple(meta[0] for meta in rs._group_meta)
        base_meta = (bt_dev, view.seq_lens_d, view.linear_slots_d, view.fresh_mask_d, rp_dev, ob_dev, p_dev)
        p_sl_tuple = tuple(meta[3] for meta in rs._group_meta)
        p_sc_tuple = tuple(meta[4] for meta in rs._group_meta)
        w_key = (
            "whole_step", int(bucket), int(q), int(eff_p), str(eff_merge), bool(sh_pool), bool(has_fresh),
            bool(cap_t0), int(cap_k), bool(has_rag), bool(capture_aux), bool(has_fmap), bool(has_mm),
            rs._opts.compile_key_suffix(),
        )
        args = (e_args, all_st, all_w, p_sl_tuple, p_sc_tuple, base_meta, rs._m_flat_stable, ql_dev) if has_rag else (e_args, all_st, all_w, p_sl_tuple, p_sc_tuple, base_meta, rs._m_flat_stable, p_dev)
        if w_key not in self._builders:
            grp_fns = tuple(
                rs._build_group_raw(
                    grp.sig, meta[1], bucket, q, meta[2], has_fresh=has_fresh, capture_tok0=cap_t0,
                    has_ragged=has_rag, sharded_pool=sh_pool, pool_merge_mode=eff_merge, p_max_ov=eff_p, capture_k=cap_k,
                )
                for grp, meta in zip(rs._layer_groups, rs._group_meta)
            )
            e_sp = tuple(pd_wire.arr_sharding(x) or rs._repl for x in e_args)
            st_sp = self._tree_sharding(rs, all_st)
            w_sp = self._tree_sharding(rs, all_w)
            psl_sp = self._tree_sharding(rs, p_sl_tuple)
            psc_sp = self._tree_sharding(rs, p_sc_tuple)
            bm_sp = self._meta_sharding(rs, base_meta)
            m_sp = self._tree_sharding(rs, rs._m_flat_stable)
            tail_sp = pd_wire.arr_sharding(ql_dev if has_rag else p_dev) or rs._repl
            in_sp = (e_sp, st_sp, w_sp, psl_sp, psc_sp, bm_sp, m_sp, tail_sp)
            sample_sh = self._jax.sharding.NamedSharding(rs._mesh, rs._P(_RS_AXIS))
            aux_sh = sample_sh if capture_aux else self._jax.sharding.NamedSharding(rs._mesh, rs._P())

            def _whole_body(ea: Any, sts: Any, ws: Any, psls: Any, pscs: Any, bmeta: Any, mf: Any, qld: Any) -> Tuple[Any, ...]:
                h = e_fn(*ea)
                out_sts: List[Any] = []
                out_t0s: List[Any] = []
                for gf, st_j, w_j, psl_j, psc_j in zip(grp_fns, sts, ws, psls, pscs):
                    m_full = bmeta + (psl_j, psc_j) + ((qld,) if has_rag else ())
                    gres = gf(h, st_j, w_j, m_full)
                    h = gres[0]
                    out_sts.append(gres[1])
                    if has_cap:
                        out_t0s.append(gres[2])
                samp, ax = f_fn(h, mf)
                return (samp, ax, tuple(out_sts), tuple(out_t0s)) if has_cap else (samp, ax, tuple(out_sts))

            if has_cap:
                t0_sp = tuple(
                    tuple(
                        tuple(
                            self._jax.sharding.NamedSharding(rs._mesh, rs._P(_RS_AXIS)) if cap_k > 1 else pd_wire.arr_sharding(st_l[0]) or rs._repl
                            for _ in range((1 if pl else 0) + (2 if gd else 1))
                        )
                        for gd, pl in grp.sig
                    )
                    for grp, st_l in zip(rs._layer_groups, all_st)
                )
                out_sp: Any = (sample_sh, aux_sh, st_sp, t0_sp)
            else:
                out_sp = (sample_sh, aux_sh, st_sp)
            self._builders[w_key] = (_whole_body, in_sp, out_sp)

        fn_body, _in_sp, out_sp = self._builders[w_key]
        res, _ = self._aot_reg.call(
            w_key, fn_body, args, in_shardings=None, out_shardings=out_sp,
            donate_argnums=((1,) if self._donate_enabled else ()),
        )
        sample, aux, out_sts = res[0], res[1], res[2]
        for grp, st_j in zip(rs._layer_groups, out_sts):
            rs._put_group_state_rs(grp, st_j, rs._store._by_kind)
        if tok0_snaps is not None and has_cap:
            for grp, t0_j in zip(rs._layer_groups, res[3]):
                rs._put_group_t0_rs(grp, t0_j, tok0_snaps)
        self._steps += 1
        self._launch_count += 1
        self._last_launches = 1
        return sample, aux

    def run_step(
        self,
        rs: Any,
        *,
        bucket: int,
        q: int,
        eff_p: int,
        eff_merge: str,
        sh_pool: bool,
        has_fresh: bool,
        cap_t0: bool,
        cap_k: int,
        has_rag: bool,
        capture_aux: bool,
        has_fmap: bool,
        has_mm: bool,
        e_head: Tuple[Any, ...],
        mm_embeds_stack: Any,
        mm_mask_stack: Any,
        bt_dev: Any,
        view: Any,
        rp_dev: Any,
        ob_dev: Any,
        p_dev: Any,
        ql_dev: Any,
        tok0_snaps: Optional[Dict[Tuple[str, int], Any]],
    ) -> Tuple[Any, Any]:
        if self.k_fuse == -1:
            return self._run_whole_fused(
                rs, bucket=bucket, q=q, eff_p=eff_p, eff_merge=eff_merge, sh_pool=sh_pool,
                has_fresh=has_fresh, cap_t0=cap_t0, cap_k=cap_k, has_rag=has_rag, capture_aux=capture_aux,
                has_fmap=has_fmap, has_mm=has_mm, e_head=e_head, mm_embeds_stack=mm_embeds_stack,
                mm_mask_stack=mm_mask_stack, bt_dev=bt_dev, view=view, rp_dev=rp_dev, ob_dev=ob_dev,
                p_dev=p_dev, ql_dev=ql_dev, tok0_snaps=tok0_snaps,
            )

        put_b = lambda a: rs._put(a, rs._shard_b)
        ek, _ = rs._get_embed_fn(bucket, q, has_fmap=has_fmap, has_mm=has_mm)
        if has_mm:
            h = rs._layer_exec.call_executable(ek, e_head + (put_b(mm_embeds_stack), put_b(mm_mask_stack), rs._emb_stable))
        else:
            h = rs._layer_exec.call_executable(ek, e_head + (rs._emb_stable,), aot_head=e_head, aot_stable=rs._emb_stable, aot_tail=())
        launches = 1
        has_cap = cap_t0 or (cap_k > 1)
        base_meta = (bt_dev, view.seq_lens_d, view.linear_slots_d, view.fresh_mask_d, rp_dev, ob_dev, p_dev)
        k_stride = max(1, int(self.k_fuse))
        n_groups = len(rs._layer_groups)
        for start in range(0, n_groups, k_stride):
            stop = min(n_groups, start + k_stride)
            c_grps = rs._layer_groups[start:stop]
            c_meta = rs._group_meta[start:stop]
            c_st = tuple(rs._group_state_rs(g, rs._store._by_kind, sharded_pool=sh_pool) for g in c_grps)
            c_w = tuple(m[0] for m in c_meta)
            c_psl = tuple(m[3] for m in c_meta)
            c_psc = tuple(m[4] for m in c_meta)
            ckey = (
                "chunk", int(start), int(stop), int(bucket), int(q), int(eff_p), str(eff_merge),
                bool(sh_pool), bool(has_fresh), bool(cap_t0), int(cap_k), bool(has_rag), rs._opts.compile_key_suffix(),
            )
            args = (h, c_st, c_w, c_psl, c_psc, base_meta, ql_dev if has_rag else p_dev)
            if ckey not in self._builders:
                gfns = tuple(
                    rs._build_group_raw(
                        grp.sig, m[1], bucket, q, m[2], has_fresh=has_fresh, capture_tok0=cap_t0,
                        has_ragged=has_rag, sharded_pool=sh_pool, pool_merge_mode=eff_merge, p_max_ov=eff_p, capture_k=cap_k,
                    )
                    for grp, m in zip(c_grps, c_meta)
                )
                h_sh = self._jax.sharding.NamedSharding(rs._mesh, rs._P(_RS_AXIS))
                st_sp = self._tree_sharding(rs, c_st)
                in_sp = (h_sh, st_sp, self._tree_sharding(rs, c_w), self._tree_sharding(rs, c_psl), self._tree_sharding(rs, c_psc), self._meta_sharding(rs, base_meta), pd_wire.arr_sharding(ql_dev if has_rag else p_dev) or rs._repl)

                def _chunk_body(hc_in: Any, sts: Any, ws: Any, psls: Any, pscs: Any, bmeta: Any, qld: Any, _gf: Tuple[Any, ...] = gfns) -> Tuple[Any, ...]:
                    cur = hc_in
                    ost, ot0 = [], []
                    for gf, st_j, w_j, psl_j, psc_j in zip(_gf, sts, ws, psls, pscs):
                        mf = bmeta + (psl_j, psc_j) + ((qld,) if has_rag else ())
                        gr = gf(cur, st_j, w_j, mf)
                        cur = gr[0]
                        ost.append(gr[1])
                        if has_cap:
                            ot0.append(gr[2])
                    return (cur, tuple(ost), tuple(ot0)) if has_cap else (cur, tuple(ost))

                if has_cap:
                    t0_sp = tuple(
                        tuple(
                            tuple(
                                self._jax.sharding.NamedSharding(rs._mesh, rs._P(_RS_AXIS)) if cap_k > 1 else pd_wire.arr_sharding(st_l[0]) or rs._repl
                                for _ in range((1 if pl else 0) + (2 if gd else 1))
                            )
                            for gd, pl in grp.sig
                        )
                        for grp, st_l in zip(c_grps, c_st)
                    )
                    out_sp: Any = (h_sh, st_sp, t0_sp)
                else:
                    out_sp = (h_sh, st_sp)
                self._builders[ckey] = (_chunk_body, in_sp, out_sp)

            fn_body, _in_sp, out_sp = self._builders[ckey]
            cres, _ = self._aot_reg.call(
                ckey, fn_body, args, in_shardings=None, out_shardings=out_sp,
                donate_argnums=((1,) if self._donate_enabled else ()),
            )
            launches += 1
            h = cres[0]
            for grp, st_j in zip(c_grps, cres[1]):
                rs._put_group_state_rs(grp, st_j, rs._store._by_kind)
            if tok0_snaps is not None and has_cap:
                for grp, t0_j in zip(c_grps, cres[2]):
                    rs._put_group_t0_rs(grp, t0_j, tok0_snaps)
        fk, _ = rs._get_final_fn(bucket, q, capture_aux)
        sample, aux = rs._layer_exec.call_executable(fk, (h, rs._m_flat_stable), aot_head=(h,), aot_stable=rs._m_flat_stable, aot_tail=())
        launches += 1
        self._steps += 1
        self._launch_count += launches
        self._last_launches = launches
        return sample, aux

    def stats(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "k_fuse": self.k_fuse,
            "steps": self._steps,
            "launch_count": self._launch_count,
            "last_launches": self._last_launches,
            "aot": self._aot_reg.stats(),
        }

    def reset(self) -> None:
        self._aot_reg.clear()
        self._builders.clear()
        self._steps = self._launch_count = self._last_launches = 0


def make_decode_executor(launch_fusion: int, jax_mod: Any, *, donate_enabled: bool = True) -> DecodeStepExecutor:
    """Create decode step executor: ``GroupedDecodeExecutor`` when 0 else ``FusedDecodeExecutor``."""
    lf = int(launch_fusion)
    if lf == 0:
        return GroupedDecodeExecutor()
    return FusedDecodeExecutor(jax_mod, k_fuse=lf, donate_enabled=donate_enabled)


__all__ = [
    "DecodeStepExecutor",
    "FusedDecodeExecutor",
    "GroupedDecodeExecutor",
    "LocalDonatingAotRegistry",
    "make_decode_executor",
]
