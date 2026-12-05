# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next stateless COW block copy, fixed-shape RS metadata helpers, and PLE packing."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.base import ple as ple_mod
from rtp_llm.tpu.worker.runtime import kv_pools, pd_wire, spmd_mesh, spmd_runner
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .batch_types import _np, ple_batch_token_ids
from .config import Qwen38FlashNextConfig
from .pools_store import sync_device_pools

_RS_AXIS = "b"
_BUCKETS = (1, 2, 4, 8, 16, 32, 64)
_MAX_TOKS = 1024 * 1024
_MODE_SPLIT = 64
_COPY_POOL_JITS: Dict[Any, Any] = {}


def copy_pool_arrays(
    arrays: Sequence[Any], sources: Sequence[int], targets: Sequence[int], *, is_np: bool = False, setter: Optional[Any] = None,
) -> List[Any]:
    if not sources or not arrays:
        return list(arrays)
    np = _np()
    s_np, d_np = np.asarray(list(sources), np.int32), np.asarray(list(targets), np.int32)
    if is_np:
        snaps = [np.array(a[s_np], copy=True) for a in arrays]
        for i, (a, sn) in enumerate(zip(arrays, snaps)):
            a[d_np] = sn
            if setter is not None:
                setter(i, a)
        return list(arrays)
    jax, _, _ = sbind.require_worker_jax()
    m_pad = 1
    while m_pad < len(s_np):
        m_pad <<= 1
    if m_pad > len(s_np):
        pad_c = m_pad - len(s_np)
        s_pad = np.concatenate([s_np, np.full((pad_c,), int(s_np[-1]), dtype=np.int32)])
        d_pad = np.concatenate([d_np, np.full((pad_c,), int(d_np[-1]), dtype=np.int32)])
    else:
        s_pad, d_pad = s_np, d_np
    p_dev: Dict[Any, Tuple[Any, Any]] = {}
    upd = []
    for a in arrays:
        single_dev = sbind.arr_single_device(a)
        sh = pd_wire.arr_sharding(a)
        if single_dev is not None and spmd_mesh.is_fully_addressable(a):
            dev = spmd_mesh.ensure_local_device(jax, single_dev)
            ckey: Any = ("dev", dev)
            out_sh = None
            if ckey not in p_dev:
                p_dev[ckey] = (jax.device_put(s_pad, dev), jax.device_put(d_pad, dev))
        else:
            ckey = ("sh", spmd_runner._sharding_key(sh))
            out_sh = sh
            if ckey not in p_dev:
                p_dev[ckey] = (spmd_mesh.put_replicated_for_array(jax, a, s_pad), spmd_mesh.put_replicated_for_array(jax, a, d_pad))
        s_ix, d_ix = p_dev[ckey]
        j_ck = (id(jax), tuple(int(d) for d in a.shape), str(a.dtype), spmd_runner._sharding_key(out_sh), m_pad)
        fn = _COPY_POOL_JITS[j_ck] if j_ck in _COPY_POOL_JITS else None
        if fn is None:
            if len(_COPY_POOL_JITS) >= 128:
                _COPY_POOL_JITS.clear()
            fn = jax.jit(lambda x, sx, dx: x.at[dx].set(x[sx]), **({"out_shardings": out_sh} if out_sh is not None else {}))
            _COPY_POOL_JITS[j_ck] = fn
        upd.append(fn(a, s_ix, d_ix))
    jax.block_until_ready(upd)
    if setter is not None:
        for i, v in enumerate(upd):
            setter(i, v)
    return upd


def runner_copy_blocks(
    runner: Any, source_blocks: List[int], target_blocks: List[int], layers: Optional[List[int]] = None,
) -> Dict[str, Any]:
    np = _np()
    if (cfg := runner.qwen38_config) is None:
        raise RuntimeError("Qwen38Runner.copy_blocks requires init_plan()")
    lim, full = int(runner.kv_num_blocks), sorted(int(l) for l in cfg.full_attn_layers)
    srcs, dsts = kv_pools.norm_block_indices(source_blocks, "source_blocks"), kv_pools.norm_block_indices(target_blocks, "target_blocks")
    if len(srcs) != len(dsts) or len(set(dsts)) != len(dsts) or any(not 0 <= b < lim for b in srcs + dsts):
        raise ValueError(f"invalid source_blocks/target_blocks for [0, {lim})")
    if layers is None:
        sel = full
    else:
        ls = kv_pools.norm_block_indices(layers, "layers")
        if not ls or len(set(ls)) != len(ls) or any(not 0 <= l < int(cfg.num_hidden_layers) for l in ls):
            raise ValueError(f"invalid layers {layers!r}")
        sel = [l for l in full if l in set(ls)]
    if not srcs:
        return {"copied_blocks": 0, "completed": True}
    store, pools = runner._store, runner.pools
    if store is not None:
        owners = [(tbl, l) for l in sel for tbl in (store.qsa_k, store.qsa_v, store.indexer) if l in tbl]
        arrs = [tbl[l] for tbl, l in owners]
        for (tbl, l), v in zip(owners, copy_pool_arrays(arrs, srcs, dsts, is_np=(type(arrs[0]) is np.ndarray) if arrs else True)):
            tbl[l] = v
        if pools is not None:
            sync_device_pools(pools, store)
    elif pools is not None:
        arrs = [x for l in sel for x in (*pools.kv(l), pools.indexer(l))]
        upd = copy_pool_arrays(arrs, srcs, dsts, is_np=(type(arrs[0]) is np.ndarray) if arrs else True)
        for i, l in enumerate(sel):
            pools.replace_kv(l, upd[3 * i], upd[3 * i + 1])
            pools.replace_indexer(l, upd[3 * i + 2])
    return {"copied_blocks": len(srcs), "completed": True}


def _pack_ple(
    cfg: Qwen38FlashNextConfig, layers: Sequence[Any], ple_prefix: Any,
    batch: Any, slots: Sequence[int], bucket: int, q: int, n: int, *, on_device: bool,
) -> Any:
    np, ple_lyrs = _np(), tuple(sorted(int(l) for l in cfg.ple_layers))
    dt, b_loc, rows = (np.int32 if on_device else np.float32), bucket // n, []
    if not ple_lyrs:
        return np.zeros((n, 1), dt)
    ple_toks = ple_batch_token_ids(batch, cfg.eos_token_id)
    for lyr in ple_lyrs:
        if (lkp := layers[lyr].ple_lookup) is None:
            raise RuntimeError(f"PLE layer {lyr} missing lookup")
        arr = (ple_mod.batch_ple_hash_ids if on_device else ple_mod.batch_ple_lookup)(lkp, ple_toks, batch.cu_q, batch.seq_lens, slots, ple_prefix)
        if (pad := bucket * q - int(arr.shape[0])) > 0:
            fill = np.full((pad, int(arr.shape[1])), -1, np.int32) if on_device else np.zeros((pad, int(arr.shape[1])), np.float32)
            arr = np.concatenate([arr, fill], axis=0)
        rows.append(np.asarray(arr, dt).reshape(n, b_loc * q, -1))
    return np.ascontiguousarray(np.stack(rows, axis=1), dtype=dt)


def gather_local_shards_to_repl(
    jax_mod: Any, repl_sh: Any, cache: Dict[Any, Any], arr: Any, row_tup: Tuple[int, ...],
) -> Any:
    np = _np()
    shards = list(arr.addressable_shards)
    n_rows, ranges = int(arr.shape[0]), []
    for s_i, sh in enumerate(shards):
        sl0 = sh.index[0]
        if type(sl0) is not slice:
            return None
        st, sp, step = sl0.indices(n_rows)
        if step != 1 or sp <= st:
            return None
        ranges.append((s_i, st, sp, sh))
    by_shard: Dict[int, List[Tuple[int, int]]] = {}
    for pos, g_idx in enumerate(row_tup):
        gi = int(g_idx)
        owner = next((s_i for s_i, st, sp, _ in ranges if st <= gi < sp), -1)
        if owner < 0:
            return None
        by_shard.setdefault(owner, []).append((pos, gi - ranges[owner][1]))
    out_np = np.empty((len(row_tup),) + tuple(int(d) for d in arr.shape[1:]), dtype=np.dtype(str(arr.dtype)))
    pieces = []
    for s_i, items in by_shard.items():
        sh = ranges[s_i][3]
        dev = spmd_mesh.ensure_local_device(jax_mod, sh.device)
        s_ck = (tuple(int(d) for d in sh.data.shape), str(arr.dtype), len(items), id(dev))
        s_fn = cache[s_ck] if s_ck in cache else None
        if s_fn is None:
            if len(cache) >= 64:
                cache.clear()
            s_fn = jax_mod.jit(lambda x, ix: x[ix])
            cache[s_ck] = s_fn
        ix_dev = jax_mod.device_put(np.asarray([li for _, li in items], np.int32), dev)
        sub = s_fn(sh.data, ix_dev)
        if "copy_to_host_async" in dir(sub):
            sub.copy_to_host_async()
        pieces.append((items, sub))
    for items, sub in pieces:
        sub_np = np.asarray(jax_mod.device_get(sub))
        for k, (pos, _) in enumerate(items):
            out_np[pos] = sub_np[k]
    return jax_mod.device_put(out_np, repl_sh)


def row_rank_aligned(
    blocks_per_rank: int, slots_per_rank: int, kvl_rows: Sequence[Any],
    slots_rows: Sequence[Any], pages2_rows: Sequence[Any], n: int, *,
    page_tokens: Optional[int] = None, pad_page: Optional[int] = None, q: int = 1,
) -> bool:
    """Return True iff every active row's state slot and KV pages reside on its owning DP rank."""
    n_dp = int(n)
    if n_dp <= 1:
        return True
    bpr, spr, n_rows = int(blocks_per_rank), int(slots_per_rank), len(slots_rows)
    if bpr <= 0 or spr <= 0 or n_rows <= 0 or (n_rows % n_dp) != 0:
        return False
    b_loc = n_rows // n_dp
    total_blocks = bpr * n_dp
    eff_pad = (total_blocks - 1) if pad_page is None else int(pad_page)
    pt = int(page_tokens) if (page_tokens is not None and int(page_tokens) > 0) else 0
    for i in range(n_rows):
        rk = i // b_loc
        sl = int(slots_rows[i])
        if sl == 0:
            continue
        if sl < 0 or (sl // spr) != rk:
            return False
        pgs = pages2_rows[i]
        if pt > 0:
            n_live = max(1, (int(kvl_rows[i]) + max(1, int(q)) + pt - 1) // pt)
            check_pgs = pgs[:n_live]
            for p in check_pgs:
                pi = int(p)
                if pi < 0 or pi >= total_blocks or (pi // bpr) != rk:
                    return False
        else:
            for p in pgs:
                pi = int(p)
                if pi == eff_pad:
                    continue
                if pi < 0 or pi >= total_blocks or (pi // bpr) != rk:
                    return False
    return True


def select_kv_cap(kv_len_buckets: Sequence[int], max_kv_toks: int, page_tokens: int, p_max: int) -> int:
    """Select smallest configured KV page capacity >= ceil(max_kv_toks / page_tokens), capped at ``p_max``."""
    p_lim = max(1, int(p_max))
    if not kv_len_buckets or int(page_tokens) <= 0:
        return p_lim
    pt = int(page_tokens)
    need_p = max(1, (int(max_kv_toks) + pt - 1) // pt)
    caps = sorted({min(p_lim, max(1, (int(tb) + pt - 1) // pt)) for tb in kv_len_buckets if int(tb) > 0})
    for c in caps:
        if c >= need_p:
            return c
    return p_lim


__all__ = [
    "_BUCKETS", "_MAX_TOKS", "_MODE_SPLIT", "_RS_AXIS", "_pack_ple", "copy_pool_arrays",
    "gather_local_shards_to_repl", "row_rank_aligned", "runner_copy_blocks", "select_kv_cap",
]
