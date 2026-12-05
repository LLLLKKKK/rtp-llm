# -*- coding: utf-8 -*-
"""Native-layout bucketed KV/GDN wire scatter/gather, LM head dispatch, and SSOT helpers."""
from __future__ import annotations

from contextlib import nullcontext
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from rtp_llm.tpu.protocol import (
    INPUT_CACHE_DEVICE_HIDDEN,
    INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_COMPUTE_LM_HEAD,
    INPUT_CU_SEQLENS,
    INPUT_FIXED_STEP_ARGS,
    INPUT_FIXED_STEP_HEADER,
    INPUT_FIXED_STEP_SPEC,
    INPUT_LAST_TOKEN_ONLY,
    INPUT_NEED_ALL_LOGITS,
    INPUT_RETURN_SAMPLED_TOKENS,
    MODE_DECODE,
    MODE_PREFILL,
)
from rtp_llm.tpu.protocol_fixed import unpack_tcp_step_frame
from rtp_llm.tpu.worker.core.fixed_block_table import FixedBlockTableSSOT, PoolSSOTSpec
from rtp_llm.tpu.worker.models.qwen35.batching import decode_bucket_of, resolve_linear_slots_fallback
from rtp_llm.tpu.worker.models.qwen35.config import (
    DEFAULT_PREFILL_TOKEN_BUCKETS,
    TAG_DRAFT_KV,
    TAG_FULL_ATTN_KV,
    TAG_GDN_STATE,
    _m,
)
from rtp_llm.tpu.worker.models.qwen35.pools import FullAttnKvCache, GdnStatePool
from rtp_llm.tpu.worker.modules.base import multimodal as mod_mm, sampling as mod_sampling
from rtp_llm.tpu.worker.modules.speculative import mtp as mod_mtp
from rtp_llm.tpu.worker.runtime import (
    kv_pools as rt_kv,
    pd_wire as rt_pd,
    runner_base as rt_rb,
    spmd_mesh as rt_mesh,
)
from rtp_llm.tpu.worker.weights import spec_bind as w_sb

_WIRE_BUCKETS = rt_pd._WIRE_BUCKETS
_IO_JIT_LOCK = threading.Lock()
_GATHER_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_SCATTER_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_LIN_GATHER_CACHE: Dict[Tuple[Any, ...], Any] = {}
wire_bucket_cap = rt_pd._wire_bucket_cap


def _resolve_flat_slots(pool: FullAttnKvCache, blocks: Sequence[int]) -> np.ndarray:
    cap = int(pool.num_blocks)
    for raw_b in blocks:
        b = int(raw_b)
        if not 0 <= b < cap:
            raise ValueError(f"full block {b} out of bounds [0, {cap})")
    if "ssot" in dir(pool) and pool.ssot is not None and int(pool.kv_shards) <= 1:
        return pool.ssot.resolve_transport_coords(blocks).local_slots
    return np.asarray([int(b) for b in blocks], dtype=np.int32)


def _full_geom(
    pool: FullAttnKvCache,
    blocks: Sequence[int],
    lyr_idxs: Optional[Sequence[int]],
    tp_rank: int,
    tp_size: int,
    slice_heads: bool,
) -> Tuple[List[int], List[int], int, int, int, int, int, int, int, int, Any, Any, Tuple[Any, ...], Any]:
    nb = rt_pd.validate_block_ids(list(blocks), int(pool.num_blocks))
    nl = rt_pd.validate_layer_indices(
        None if lyr_idxs is None else list(lyr_idxs), range(len(pool.layer_indices)), "qwen35_full"
    )
    _, ps, hg_loc, pk, da = (int(x) for x in pool.local_shape)
    mesh = pool.mesh if pool.mesh is not None else pool.decode_mesh
    raw_spec = pool._primary_spec if pool._primary_spec is not None else pool.decode_spec
    spec = () if raw_spec is None else tuple(raw_spec)
    tp_m = int(pool.tp_size) if (int(pool.tp_size) > 1 and mesh is not None and "tp" in mesh.axis_names) else 1
    h_g = hg_loc * tp_m
    kvh, hd = int(pool.num_kv_heads), da
    if slice_heads and int(tp_size) > 1 and kvh % int(tp_size) != 0:
        raise ValueError(f"num_kv_heads={kvh} not divisible by tp_size={tp_size}")
    lh2, h0 = (2 * (kvh // int(tp_size)), 2 * int(tp_rank) * (kvh // int(tp_size))) if slice_heads else (2 * kvh, 0)
    h_pad = ((lh2 + pk - 1) // pk) * pk if slice_heads else h_g * pk
    eff_spec = () if (not spec or all(s is None for s in spec)) else spec
    pool_sh = rt_mesh.make_sharding(mesh, eff_spec)
    rep_sh = rt_mesh.make_sharding(mesh, ())
    return nb, nl, ps, h_g, pk, da, hd, lh2, h0, h_pad, pool_sh, rep_sh, eff_spec, mesh


def _get_gather_jit(jax_mod: Any, rep_sh: Any, h0: int, lh2: int, hd: int, full_fast: bool) -> Any:
    key = (id(jax_mod), rep_sh, int(h0), int(lh2), int(hd), bool(full_fast))
    with _IO_JIT_LOCK:
        fn = _GATHER_JIT_CACHE[key] if key in _GATHER_JIT_CACHE else None
        if fn is None:
            import jax.numpy as jnp

            def _gather(arr: Any, flat_idx: Any) -> Any:
                sub = arr.at[flat_idx].get(mode="drop", fill_value=0)
                if not full_fast:
                    cap, ps, hg, pk, da = sub.shape
                    sub = sub.reshape(cap, ps, hg * pk, da)[:, :, h0 : h0 + lh2, :hd]
                return jax_mod.lax.bitcast_convert_type(sub, jnp.uint16)

            fn = jax_mod.jit(_gather, out_shardings=rep_sh)
            if len(_GATHER_JIT_CACHE) < 128:
                _GATHER_JIT_CACHE[key] = fn
        return fn


def _get_scatter_jit(jax_mod: Any, pool_sh: Any, h0: int, lh2: int, hd: int, full_fast: bool) -> Any:
    key = (id(jax_mod), pool_sh, int(h0), int(lh2), int(hd), bool(full_fast))
    with _IO_JIT_LOCK:
        fn = _SCATTER_JIT_CACHE[key] if key in _SCATTER_JIT_CACHE else None
        if fn is None:
            import jax.numpy as jnp
            from jax.sharding import PartitionSpec as P

            mesh = pool_sh.mesh if (pool_sh is not None and "mesh" in dir(pool_sh)) else None
            pool_sp = tuple(pool_sh.spec) if (pool_sh is not None and "spec" in dir(pool_sh)) else ()
            dp_ax = pool_sp[0] if (len(pool_sp) > 0 and pool_sp[0] is not None) else None
            tp_ax = pool_sp[2] if (len(pool_sp) > 2 and pool_sp[2] is not None) else None
            if mesh is not None and (full_fast or tp_ax is None):
                pool_p = P(*pool_sp)
                upd_p = P(None, *pool_sp[1:]) if (full_fast and len(pool_sp) > 1) else P()

                def _local_scatter(local_arr: Any, flat_idx: Any, upd_u16: Any) -> Any:
                    ppr = int(local_arr.shape[0])
                    if dp_ax is not None:
                        lo = jax_mod.lax.axis_index(dp_ax).astype(jnp.int32) * jnp.int32(ppr)
                        loc_ix = flat_idx - lo
                        valid = (flat_idx >= lo) & (flat_idx < lo + jnp.int32(ppr))
                    else:
                        loc_ix = flat_idx
                        valid = (flat_idx >= 0) & (flat_idx < jnp.int32(ppr))
                    safe_ix = jnp.where(valid, loc_ix, jnp.int32(ppr))
                    upd_bf = jax_mod.lax.bitcast_convert_type(upd_u16, jnp.bfloat16)
                    if full_fast:
                        patched = upd_bf.reshape((int(flat_idx.shape[0]),) + tuple(int(d) for d in local_arr.shape[1:]))
                    else:
                        cur = local_arr.at[safe_ix].get(mode="drop", fill_value=0)
                        cap, ps, hg, pk, da = cur.shape
                        cur_f = cur.reshape(cap, ps, hg * pk, da).at[:, :, h0 : h0 + lh2, :hd].set(upd_bf)
                        patched = cur_f.reshape(cap, ps, hg, pk, da)
                    return local_arr.at[safe_ix].set(patched, mode="drop")

                sm = rt_mesh.shard_map_compat(
                    jax_mod, _local_scatter, mesh=mesh, in_specs=(pool_p, P(), upd_p), out_specs=pool_p
                )
                fn = jax_mod.jit(sm, donate_argnums=(0,))
            else:

                def _scatter(arr: Any, flat_idx: Any, upd_u16: Any) -> Any:
                    upd_bf = jax_mod.lax.bitcast_convert_type(upd_u16, jnp.bfloat16)
                    if full_fast:
                        patched = upd_bf.reshape((int(flat_idx.shape[0]),) + tuple(int(d) for d in arr.shape[1:]))
                    else:
                        cur = arr.at[flat_idx].get(mode="drop", fill_value=0)
                        cap, ps, hg, pk, da = cur.shape
                        cur_f = cur.reshape(cap, ps, hg * pk, da).at[:, :, h0 : h0 + lh2, :hd].set(upd_bf)
                        patched = cur_f.reshape(cap, ps, hg, pk, da)
                    return arr.at[flat_idx].set(patched, mode="drop")

                fn = jax_mod.jit(_scatter, donate_argnums=(0,), out_shardings=pool_sh)
            if len(_SCATTER_JIT_CACHE) < 128:
                _SCATTER_JIT_CACHE[key] = fn
        return fn


def spmd_read_full_layers(
    pool: FullAttnKvCache,
    blocks: Sequence[int],
    lyr_idxs: Optional[Sequence[int]],
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    slice_heads: bool = False,
) -> bytes:
    import jax

    nb, nl, ps, h_g, pk, da, hd, lh2, h0, h_pad, _, rep_sh, _, _ = _full_geom(
        pool, blocks, lyr_idxs, tp_rank, tp_size, slice_heads
    )
    n_b = len(nb)
    cap = wire_bucket_cap(n_b)
    full_fast = (not slice_heads) and (hd == da) and (lh2 == h_g * pk)
    gather = _get_gather_jit(jax, rep_sh, h0, lh2, hd, full_fast)
    pool_lock = pool._io_lock if "_io_lock" in dir(pool) else nullcontext()
    with pool_lock:
        flat_slots = _resolve_flat_slots(pool, nb)
        padded_idx = np.full((cap,), int(pool.num_blocks), dtype=np.int32)
        padded_idx[:n_b] = flat_slots
        idx_dev = rt_mesh.put_to_target(jax, padded_idx, rep_sh)
        snaps = [gather(pool._layers[li], idx_dev) for li in nl]
    host_snaps = jax.device_get(snaps)
    parts: List[bytes] = []
    for raw_h in host_snaps:
        raw = np.asarray(raw_h, dtype=np.uint16)[:n_b]
        if full_fast:
            parts.append(np.ascontiguousarray(raw).tobytes())
        else:
            pad = np.zeros((n_b, ps, h_pad, da), dtype=np.uint16)
            pad[:, :, :lh2, :hd] = raw
            parts.append(np.ascontiguousarray(pad if slice_heads else pad.reshape(n_b, ps, h_g, pk, da)).tobytes())
    return b"".join(parts)


def spmd_write_full_layers(
    pool: FullAttnKvCache,
    blocks: Sequence[int],
    lyr_idxs: Optional[Sequence[int]],
    payload: bytes,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    slice_heads: bool = False,
    stripe_cp: bool = False,
    wait_for_completion: bool = True,
) -> int:
    del stripe_cp
    import jax

    nb, nl, ps, h_g, pk, da, hd, lh2, h0, h_pad, pool_sh, rep_sh, eff_spec, mesh = _full_geom(
        pool, blocks, lyr_idxs, tp_rank, tp_size, slice_heads
    )
    n_b = len(nb)
    seg = n_b * ps * h_pad * da * 2
    exp = len(nl) * seg
    mv = memoryview(payload)
    if len(mv) != exp:
        raise ValueError(f"payload size mismatch: got {len(mv)}, expected {exp}")
    cap = wire_bucket_cap(n_b)
    full_fast = (not slice_heads) and (hd == da) and (lh2 == h_g * pk)
    scatter = _get_scatter_jit(jax, pool_sh, h0, lh2, hd, full_fast)
    upd_shape = (cap, ps, h_g, pk, da) if full_fast else (cap, ps, lh2, hd)
    has_tail_spec = full_fast and len(eff_spec) > 1 and any(s is not None for s in eff_spec[1:])
    upd_sh = rt_mesh.make_sharding(mesh, (None, *eff_spec[1:])) if has_tail_spec else rep_sh
    upd_devs: List[Any] = []
    for idx in range(len(nl)):
        sub_np = np.zeros(upd_shape, dtype=np.uint16)
        raw_blk = np.frombuffer(mv[idx * seg : (idx + 1) * seg], dtype=np.uint16)
        if full_fast:
            sub_np[:n_b] = raw_blk.reshape(n_b, ps, h_g, pk, da)
        else:
            sub_np[:n_b] = raw_blk.reshape(n_b, ps, h_pad, da)[:, :, :lh2, :hd]
        upd_devs.append(rt_mesh.put_to_target(jax, sub_np, upd_sh))
    pool_lock = pool._io_lock if "_io_lock" in dir(pool) else nullcontext()
    with pool_lock:
        flat_slots = _resolve_flat_slots(pool, nb)
        padded_idx = np.full((cap,), int(pool.num_blocks), dtype=np.int32)
        padded_idx[:n_b] = flat_slots
        idx_dev = rt_mesh.put_to_target(jax, padded_idx, rep_sh)
        updated: List[Any] = []
        for idx, li in enumerate(nl):
            new_arr = scatter(pool._layers[li], idx_dev, upd_devs[idx])
            pool.replace_layer(li, new_arr)
            updated.append(new_arr)
        if wait_for_completion and updated:
            jax.block_until_ready(updated)
    return exp


def prewarm_full_kv_wire(
    pool: Optional[FullAttnKvCache], buckets: Sequence[int] = _WIRE_BUCKETS, *, draft_pool: Any = None
) -> None:
    if draft_pool is not None and "kv_pages" in dir(draft_pool) and draft_pool.kv_pages is not None:
        d_lim = wire_bucket_cap(int(draft_pool.kv_pages.shape[0]))
        d_bks = tuple(int(b) for b in buckets if int(b) <= d_lim) or (1,)
        draft_pool.kv_pages = rt_pd.prewarm_device_blocks_write(draft_pool.kv_pages, buckets=d_bks)
    if pool is None or not pool._layers:
        return
    import jax

    p_lim = wire_bucket_cap(int(pool.num_blocks))
    p_bks = tuple(int(b) for b in buckets if int(b) <= p_lim) or (1,)
    modes: List[Tuple[int, int, bool]] = [(1, 0, False)]
    if int(pool.tp_size) > 1 and int(pool.num_kv_heads) % int(pool.tp_size) == 0:
        modes.extend((int(pool.tp_size), r, True) for r in range(int(pool.tp_size)))
    pool_lock = pool._io_lock if "_io_lock" in dir(pool) else nullcontext()
    ready_outs: List[Any] = []
    for tp_sz, tp_rk, sl_h in modes:
        _, _, ps, h_g, pk, da, hd, lh2, h0, _, pool_sh, rep_sh, eff_spec, mesh = _full_geom(
            pool, [0], [0], tp_rk, tp_sz, sl_h
        )
        full_fast = (not sl_h) and (hd == da) and (lh2 == h_g * pk)
        has_tail_spec = full_fast and len(eff_spec) > 1 and any(s is not None for s in eff_spec[1:])
        upd_sh = rt_mesh.make_sharding(mesh, (None, *eff_spec[1:])) if has_tail_spec else rep_sh
        gather = _get_gather_jit(jax, rep_sh, h0, lh2, hd, full_fast)
        scatter = _get_scatter_jit(jax, pool_sh, h0, lh2, hd, full_fast)
        for cap in p_bks:
            c = max(1, int(cap))
            idx_dev = rt_mesh.put_to_target(jax, np.full((c,), int(pool.num_blocks), dtype=np.int32), rep_sh)
            upd_shape = (c, ps, h_g, pk, da) if full_fast else (c, ps, lh2, hd)
            upd_dev = rt_mesh.put_to_target(jax, np.zeros(upd_shape, dtype=np.uint16), upd_sh)
            with pool_lock:
                g_out = gather(pool._layers[0], idx_dev)
                s_out = scatter(pool._layers[0], idx_dev, upd_dev)
                pool.replace_layer(0, s_out)
            ready_outs.append(g_out)
    ready_outs.append(pool._layers[0])
    if ready_outs:
        jax.block_until_ready(ready_outs)


def _get_linear_gather_jit(jax_mod: Any, rep_sh: Any) -> Any:
    key = (id(jax_mod), rep_sh)
    with _IO_JIT_LOCK:
        fn = _LIN_GATHER_CACHE[key] if key in _LIN_GATHER_CACHE else None
        if fn is None:
            fn = jax_mod.jit(lambda a, ix: a[ix], out_shardings=rep_sh) if rep_sh is not None else jax_mod.jit(lambda a, ix: a[ix])
            if len(_LIN_GATHER_CACHE) < 64:
                _LIN_GATHER_CACHE[key] = fn
        return fn


def read_linear_wire_bytes(
    cfg: Any,
    gp: GdnStatePool,
    sdt: str,
    cdt: str,
    blocks: Sequence[int],
    layers: Optional[Sequence[int]],
    tpr: int,
    tps: int,
) -> bytes:
    nb = rt_pd.validate_block_ids(list(blocks), gp.num_slots, label="linear_block", unique=False)
    nl = rt_pd.validate_layer_indices(layers, gp.layer_indices, "linear")
    if not nb or not nl:
        return b""
    nk, nv, dk, dv = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    cdim, km1 = int(cfg.gdn_conv_dim), max(0, cfg.linear_conv_kernel_dim - 1)
    idx_np = np.asarray(nb, np.int32)
    glock = gp._io_lock if "_io_lock" in dir(gp) else nullcontext()
    n_b, n_l = len(nb), len(nl)
    if rt_pd.is_jax_array(gp.recurrent[0]):
        jax, _, _ = w_sb.require_worker_jax()
        cap = wire_bucket_cap(n_b)
        pad_ix = np.zeros((cap,), dtype=np.int32)
        pad_ix[:n_b] = idx_np
        g_mesh = gp.mesh if gp.mesh is not None else gp.decode_mesh
        rep_sh = rt_mesh.make_sharding(g_mesh, ()) if g_mesh is not None else None
        idx_dev = rt_mesh.put_to_target(jax, pad_ix, rep_sh) if rep_sh is not None else jax.device_put(pad_ix)
        gather = _get_linear_gather_jit(jax, rep_sh)
        with glock:
            rec_devs = [gather(gp.recurrent[gp.layer_indices.index(l)], idx_dev) for l in nl]
            conv_devs = [gather(gp.conv[gp.layer_indices.index(l)], idx_dev) for l in nl]
        rec_hosts, conv_hosts = jax.device_get((rec_devs, conv_devs))
    else:
        with glock:
            rec_hosts = [np.asarray(gp.recurrent[gp.layer_indices.index(l)])[idx_np] for l in nl]
            conv_hosts = [np.asarray(gp.conv[gp.layer_indices.index(l)])[idx_np] for l in nl]
    if tps <= 1 and sdt in ("float32", "bfloat16") and cdt in ("float32", "bfloat16"):
        sb_n = nv * dv * dk * (4 if sdt == "float32" else 2)
        cb_n = km1 * cdim * (4 if cdt == "float32" else 2)
        buf = np.empty((n_l * n_b, sb_n + cb_n), dtype=np.uint8)
        s_view = buf[:, :sb_n].view(np.float32 if sdt == "float32" else np.uint16).reshape(n_l * n_b, nv, dv, dk) if sb_n > 0 else None
        c_view = buf[:, sb_n:].view(np.float32 if cdt == "float32" else np.uint16).reshape(n_l * n_b, km1, cdim) if cb_n > 0 else None
        for idx in range(n_l):
            s_arr = np.asarray(rec_hosts[idx], dtype=np.float32)[:n_b].swapaxes(-1, -2)
            c_arr = np.asarray(conv_hosts[idx], dtype=np.float32)[:n_b].swapaxes(-1, -2)
            r0, r1 = idx * n_b, (idx + 1) * n_b
            if s_view is not None:
                s_view[r0:r1] = s_arr if sdt == "float32" else rt_pd.as_bf16_u16(s_arr)
            if c_view is not None:
                c_view[r0:r1] = c_arr if cdt == "float32" else rt_pd.as_bf16_u16(c_arr)
        return buf.tobytes()
    parts: List[bytes] = []
    for idx in range(n_l):
        s_rows = np.asarray(rec_hosts[idx], dtype=np.float32)[:n_b]
        c_rows = np.asarray(conv_hosts[idx], dtype=np.float32)[:n_b]
        for j in range(n_b):
            sw, cw = rt_pd.slice_linear_tp_shard(
                np.ascontiguousarray(s_rows[j].swapaxes(-1, -2)),
                np.ascontiguousarray(c_rows[j].T),
                tpr,
                tps,
                num_k_heads=nk,
                num_v_heads=nv,
                k_dim=dk,
                v_dim=dv,
            )
            parts.append(rt_pd.pack_linear_block(sw, cw, ssm_dtype=sdt, conv_dtype=cdt))
    return b"".join(parts)


def write_linear_wire_bytes(
    cfg: Any,
    gp: GdnStatePool,
    sdt: str,
    cdt: str,
    blocks: Sequence[int],
    layers: Optional[Sequence[int]],
    mv: memoryview,
    tpr: int,
    tps: int,
    *,
    wait_for_completion: bool = False,
) -> int:
    nb = rt_pd.validate_block_ids(list(blocks), gp.num_slots, label="linear_block", unique=True)
    nl = rt_pd.validate_layer_indices(layers, gp.layer_indices, "linear")
    tot = len(nl) * len(nb)
    if tot == 0:
        if len(mv) != 0:
            raise ValueError(f"linear payload size {len(mv)} != 0 for empty blocks/layers")
        return 0
    if len(mv) % tot != 0:
        raise ValueError(f"linear payload size {len(mv)} not divisible by layers*blocks={tot}")
    bb, idx_np = len(mv) // tot, np.asarray(nb, np.int32)
    nk, nv, dk, dv = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    km1 = max(0, cfg.linear_conv_kernel_dim - 1)
    lk, lv = nk // tps, nv // tps
    qkv_l = 2 * lk * dk + lv * dv
    exp_bb = (lv * dv * dk) * rt_kv.dtype_itemsize(sdt) + (km1 * qkv_l) * rt_kv.dtype_itemsize(cdt)
    if bb != exp_bb:
        raise ValueError(
            f"linear block byte size {bb} != expected {exp_bb} for ssm_state_dtype={sdt!r}, conv_state_dtype={cdt!r}"
        )
    parsed: List[Tuple[int, List[np.ndarray], List[np.ndarray]]] = []
    pos = 0
    for l in nl:
        li = gp.layer_indices.index(l)
        s_rows: List[np.ndarray] = []
        c_rows: List[np.ndarray] = []
        for _ in range(len(nb)):
            sw, cw = rt_pd.unpack_linear_block(
                mv[pos : pos + bb], ssm_shape=(lv, dv, dk), conv_shape=(km1, qkv_l), ssm_dtype=sdt, conv_dtype=cdt
            )
            pos += bb
            s_rows.append(np.ascontiguousarray(sw.astype(np.float32).swapaxes(-1, -2)))
            c_rows.append(np.ascontiguousarray(cw.astype(np.float32).T))
        parsed.append((li, s_rows, c_rows))
    glock = gp._io_lock if "_io_lock" in dir(gp) else nullcontext()
    updated: List[Any] = []
    with glock:
        for li, s_rows, c_rows in parsed:
            if tps > 1:
                cur_s = np.frombuffer(rt_pd.read_device_blocks(gp.recurrent[li], idx_np, ssot=gp.ssot), np.float32).reshape(
                    len(nb), nv, dk, dv
                ).copy()
                cur_c = np.frombuffer(rt_pd.read_device_blocks(gp.conv[li], idx_np, ssot=gp.ssot), np.float32).reshape(
                    len(nb), cfg.gdn_conv_dim, km1
                ).copy()
                for j in range(len(nb)):
                    s_rows[j], c_rows[j] = rt_pd.reassemble_linear_tp_shard(
                        cur_s[j], cur_c[j], s_rows[j], c_rows[j], tpr, tps,
                        num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv, conv_channel_first=True,
                    )
            nc = rt_pd.write_device_blocks(gp.conv[li], idx_np, np.ascontiguousarray(np.stack(c_rows, 0), np.float32).tobytes(), ssot=gp.ssot)
            nr = rt_pd.write_device_blocks(gp.recurrent[li], idx_np, np.ascontiguousarray(np.stack(s_rows, 0), np.float32).tobytes(), ssot=gp.ssot)
            gp.replace_layer_pair(li, nc, nr)
            updated.extend((gp.conv[li], gp.recurrent[li]))
        if wait_for_completion and updated:
            jax, _, _ = w_sb.require_worker_jax()
            jax.block_until_ready([x for x in updated if rt_pd.is_jax_array(x)])
    return len(mv)


class SafeLayerReadyGroup(rt_pd.LayerReadyGroup):
    def __init__(self, arrays: Sequence[Any], refresh: Any, lock: Any) -> None:
        super().__init__(arrays)
        self._refresh, self._lock = refresh, lock

    def block_until_ready(self) -> None:
        for arr in list(self.arrays):
            if type(arr) is np.ndarray:
                continue
            try:
                arr.block_until_ready()
            except RuntimeError as exc:
                if "deleted" not in str(exc).lower():
                    raise
                with self._lock:
                    for cur in self._refresh():
                        if cur is not None and type(cur) is not np.ndarray:
                            cur.block_until_ready()
                return


def dispatch_qwen35_lm_head(
    runner: Any,
    hid: Any,
    aux: Any,
    eff: Mapping[str, Any],
    sl: Sequence[int],
    cu: Sequence[int],
    tot: int,
    mode: str,
    is_tv: bool,
    all_decode: bool,
    out_last_only: bool,
) -> rt_rb.SampledOutputFuture:
    want_lm = bool(_m(eff, INPUT_COMPUTE_LM_HEAD, False))
    want_sm = bool(_m(eff, INPUT_RETURN_SAMPLED_TOKENS, False))
    jax_m = w_sb.require_worker_jax()[0] if (mod_sampling._is_jax_array(hid) or mod_sampling._is_jax_array(runner._dec_lm_vh)) else None
    hid_lm = mod_mtp.align_array_to_ref(hid, runner._dec_lm_vh, jax_m)
    lm_sh = runner._dec_lm_vh.sharding if mod_sampling._is_jax_array(runner._dec_lm_vh) else None
    if not mod_sampling._is_jax_array(hid_lm) and lm_sh is not None and jax_m is not None:
        hid_lm = jax_m.device_put(hid_lm, lm_sh)
    ex = runner._executor
    vqs = tuple(ex._warmed_verify_qs) if (ex is not None and "_warmed_verify_qs" in dir(ex)) else ()
    if all_decode and runner.decode_buckets:
        samp_b = runner.decode_buckets
    elif is_tv and runner.mtp_enabled and vqs:
        vq_b = {bb * q_v for bb in (runner.decode_buckets or ()) for q_v in vqs}
        samp_b = tuple(sorted(set(mod_sampling.DEFAULT_SAMPLE_BUCKETS) | vq_b))
    else:
        samp_b = tuple(sorted(set(mod_sampling.DEFAULT_SAMPLE_BUCKETS) | ({int(ex._s_max)} if ex is not None else set())))
    if all_decode or out_last_only or int(hid_lm.shape[0]) == len(sl):
        sample_lm, valid_rows = hid_lm, len(sl)
    elif mode == MODE_PREFILL and not bool(_m(eff, INPUT_NEED_ALL_LOGITS, False)) and not is_tv and tot > len(sl) > 0:
        idx_list = [int(cu[i + 1]) - 1 for i in range(len(sl))]
        sample_lm = mod_sampling.compiled_gather_rows_bucketed(hid_lm, idx_list, buckets=samp_b, out_sharding=lm_sh)
        valid_rows = len(sl)
    else:
        sample_lm, valid_rows = hid_lm, tot
    sampled_out = (
        mod_sampling.compiled_greedy_sample_chunked(sample_lm, runner._dec_lm_vh, buckets=samp_b, out_sharding=lm_sh, return_bucketed=True)
        if want_sm
        else None
    )
    logits_out = (
        mod_sampling.compiled_lm_head_logits(sample_lm, runner._dec_lm_vh, buckets=samp_b, out_sharding=lm_sh, return_bucketed=True)
        if (want_lm and not want_sm)
        else None
    )
    return rt_rb.SampledOutputFuture(
        hid,
        aux,
        logits=logits_out,
        sampled_tokens=sampled_out,
        skip_aux_wire=bool(_m(eff, INPUT_CACHE_DEVICE_HIDDEN, False)),
        logits_rows=valid_rows,
        sampled_rows=valid_rows,
    )


def prewarm_qwen35_lm_head(runner: Any, pd_role: str) -> None:
    jax, _, jnp = w_sb.require_worker_jax()
    lm_vh = runner._dec_lm_vh
    ex = runner._executor
    lm_sh = lm_vh.sharding if mod_sampling._is_jax_array(lm_vh) else jax.sharding.SingleDeviceSharding(ex.primary_device)
    act_dt = jnp.bfloat16 if lm_vh.dtype in (jnp.bfloat16, jnp.uint16) else jnp.float32
    h_dim = int(lm_vh.shape[1])
    ready_lm: List[Any] = []
    vqs = tuple(ex._warmed_verify_qs) if (ex is not None and "_warmed_verify_qs" in dir(ex)) else ()
    if pd_role == "prefill":
        s_cap = max(8, int(ex._s_max))
        bks_ref = tuple(sorted(set(mod_sampling.DEFAULT_SAMPLE_BUCKETS) | {int(ex._s_max)}))
        lm_b = tuple(sorted({1, *(b for b in bks_ref if b <= s_cap)}))
        for b in lm_b:
            dh = jax.device_put(jnp.zeros((b, h_dim), dtype=act_dt), lm_sh)
            if runner.supports_device_lm_head:
                ready_lm.append(mod_sampling.compiled_lm_head_logits(dh, lm_vh, buckets=bks_ref, out_sharding=lm_sh, return_bucketed=True))
            if runner.supports_device_sampling:
                ready_lm.append(mod_sampling.compiled_greedy_sample_chunked(dh, lm_vh, buckets=bks_ref, out_sharding=lm_sh, return_bucketed=True))
        for in_b in (ex._prefill_buckets if ex is not None else ()):
            dh_in = jax.device_put(jnp.zeros((int(in_b), h_dim), dtype=act_dt), lm_sh)
            for b_s in lm_b:
                if int(b_s) <= int(in_b):
                    ready_lm.append(mod_sampling.compiled_gather_rows_bucketed(dh_in, np.zeros((int(b_s),), dtype=np.int32), buckets=bks_ref, out_sharding=lm_sh))
    else:
        vq_b = {bb * q_v for bb in (runner.decode_buckets or ()) for q_v in vqs} if (ex is not None and runner.mtp_enabled) else set()
        bks_dec = tuple(sorted(set(runner.decode_buckets or mod_sampling.DEFAULT_SAMPLE_BUCKETS)))
        s_cap = max([8, *bks_dec, *vq_b])
        for b in (x for x in bks_dec if x <= s_cap):
            dh = jax.device_put(jnp.zeros((b, h_dim), dtype=act_dt), lm_sh)
            if runner.supports_device_lm_head:
                ready_lm.append(mod_sampling.compiled_lm_head_logits(dh, lm_vh, buckets=bks_dec, out_sharding=lm_sh, return_bucketed=True))
            if runner.supports_device_sampling:
                ready_lm.append(mod_sampling.compiled_greedy_sample_chunked(dh, lm_vh, buckets=bks_dec, out_sharding=lm_sh, return_bucketed=True))
        if vq_b:
            bks_tv = tuple(sorted(set(mod_sampling.DEFAULT_SAMPLE_BUCKETS) | vq_b))
            for b in sorted(x for x in vq_b if x <= s_cap):
                dh = jax.device_put(jnp.zeros((b, h_dim), dtype=act_dt), lm_sh)
                if runner.supports_device_lm_head:
                    ready_lm.append(mod_sampling.compiled_lm_head_logits(dh, lm_vh, buckets=bks_tv, out_sharding=lm_sh, return_bucketed=True))
                if runner.supports_device_sampling:
                    ready_lm.append(mod_sampling.compiled_greedy_sample_chunked(dh, lm_vh, buckets=bks_tv, out_sharding=lm_sh, return_bucketed=True))
    if ready_lm:
        jax.block_until_ready(ready_lm)


def ssot_tags_for_q35(spec: Any = None) -> Tuple[str, str]:
    if spec is None:
        return "full", "linear"
    tags = spec.group_tags
    return (TAG_FULL_ATTN_KV if TAG_FULL_ATTN_KV in tags else "full"), (TAG_GDN_STATE if TAG_GDN_STATE in tags else "linear")


def stage_qwen35_fixed_step(runner: Any, inputs: Mapping[str, Any]) -> Tuple[Any, List[int], List[int], List[int], List[List[int]], str, bool, Any, Any, Any, Any, int, Any]:
    wire, hdr = inputs[INPUT_FIXED_STEP_ARGS], inputs[INPUT_FIXED_STEP_HEADER]
    if (spec := (inputs[INPUT_FIXED_STEP_SPEC] if INPUT_FIXED_STEP_SPEC in inputs else None)) is not None and runner._fixed_ring_spec is not spec:
        runner.init_fixed_ring(spec)
    ex, mode, n_act, t_act = runner._executor, str(hdr.mode), int(hdr.num_seqs), int(hdr.total_tokens)
    all_dec = (mode == MODE_DECODE) and (t_act == n_act)
    if all_dec:
        s_b = decode_bucket_of(max(1, n_act), ex.spmd_plan.decode_buckets)
        t_b = s_b
    else:
        cp_s = max(1, int(ex.mode_cfg.prefill_cp_size))
        s_b = int(ex.prefill_seq_cap_for(n_act))
        t_b = (-(-ex.step_exec.pick_prefill_bucket(max(1, t_act)) // cp_s)) * cp_s
    ssot = runner._ssot_full
    lin_bt = None
    if ssot._shm_linear_idx < 0 and n_act > 0 and hdr.active_block_width > 0:
        if wire.tcp_frame is not None:
            lin_idx = next((i for i, gt in enumerate(wire.group_tags) if gt in ("linear", TAG_GDN_STATE)), -1)
            if 0 <= lin_idx < hdr.active_groups:
                tf = unpack_tcp_step_frame(wire.tcp_frame)
                if tf.block_tables_bytes:
                    lin_bt = np.frombuffer(tf.block_tables_bytes, np.int32).reshape(hdr.active_groups, n_act, hdr.active_block_width)[lin_idx]
        elif ssot._shm_spec is not None and 0 <= hdr.slot_idx < len(ssot._shm_slots):
            lin_idx = next((i for i, gt in enumerate(ssot._shm_spec.group_tags) if gt in ("linear", TAG_GDN_STATE)), -1)
            if 0 <= lin_idx < hdr.active_groups:
                lin_bt = ssot._shm_slots[hdr.slot_idx].block_tables[lin_idx, :n_act, :hdr.active_block_width]
    view = ssot.stage_step_inplace(header=hdr, tcp_frame=wire.tcp_frame, linear_block_tables=lin_bt, t_bucket=t_b, s_bucket=s_b)
    ri = view.ring_idx
    toks = [int(v) for v in ssot._host_tok_ids[ri, :t_act]]
    slens = [int(v) for v in ssot._host_seq_lens[ri, :n_act]]
    cu_q = [int(v) for v in ssot._host_cu_q[ri, : n_act + 1]]
    p_act = int(hdr.active_block_width)
    bts = [[int(b) for b in ssot._host_bt[ri, s, :p_act]] for s in range(n_act)]
    lin_slots = [int(v) for v in ssot._host_linear_slots[ri, :n_act]]
    if all(s == 0 for s in lin_slots):
        lin_slots = resolve_linear_slots_fallback(None, bts, runner.state_slots, n_act)
        ssot._host_linear_slots[ri, :n_act] = np.asarray(lin_slots, np.int32)
    mr = ssot._host_positions[ri, :, :t_act].copy() if int(hdr.position_ndim) == 3 else None
    mmf, mml = (
        mod_mm.decode_mm_features({"mm_features": [(b, dt, list(sh)) for b, dt, sh in wire.mm_features], "mm_feature_locs": list(wire.mm_feature_locs)})
        if wire.mm_features
        else ([], [])
    )
    tok_res = None
    if runner.token_substitutor is not None and runner.token_substitutor.enabled and any(t < 0 for t in toks):
        runner.ensure_future_token_map(ex.primary_device)
        tok_res = runner.resolve_device_input_ids
    slice_in = {
        INPUT_CU_SEQLENS: cu_q,
        INPUT_LAST_TOKEN_ONLY: bool(wire.last_token_only),
        INPUT_CAPTURE_AUX_HIDDEN: bool(hdr.capture_aux_hidden),
        INPUT_CACHE_DEVICE_HIDDEN: bool(wire.cache_device_hidden),
    }
    return view, toks, slens, cu_q, bts, mode, all_dec, lin_slots, mmf, mml, mr, t_act, (tok_res, slice_in)


def ensure_qwen35_ssots(runner: Any, spec: Any = None) -> None:
    if runner._ssot_full is not None and runner._ssot_linear is not None:
        return
    from rtp_llm.tpu.worker.runtime import batch_meta as rt_meta

    sp = runner._fixed_ring_spec if spec is None else spec
    pre_bks = (
        rt_meta.positive_buckets(_m(runner.config, "prefill_token_buckets"), "prefill_token_buckets")
        if _m(runner.config, "prefill_token_buckets")
        else DEFAULT_PREFILL_TOKEN_BUCKETS
    )
    s_max = max([64, *runner.decode_buckets])
    t_max = max(s_max * 16, max(pre_bks))
    p_max = runner._p_max
    if sp is not None:
        s_max = max(s_max, int(sp.max_seqs))
        p_max = max(p_max, int(sp.max_blocks_per_seq))
        t_max = max(t_max, int(sp.max_tokens))
    full_tag, lin_tag = ssot_tags_for_q35(sp)
    runner._ssot_full = FixedBlockTableSSOT(
        PoolSSOTSpec(tag=full_tag, num_blocks=runner.kv_num_blocks, page_tokens=runner.kv_page_tokens, p_max=p_max, s_max=s_max, t_max=t_max, kv_ranks=1)
    )
    runner._ssot_linear = FixedBlockTableSSOT(
        PoolSSOTSpec(tag=lin_tag, num_blocks=runner.state_slots, page_tokens=1, p_max=1, s_max=s_max, t_max=t_max, kv_ranks=1)
    )


def build_qwen35_dma_pool_specs(runner: Any) -> Dict[str, Dict[int, Any]]:
    from rtp_llm.tpu.worker.runtime.jax_transfer_transport import DmaPoolEntry

    out: Dict[str, Dict[int, Any]] = {}
    if runner._executor is not None and runner.kv is not None:
        pool = runner.kv
        plk = pool._io_lock if ("_io_lock" in dir(pool) and pool._io_lock is not None) else nullcontext()

        def _set_full(a: Sequence[Any], _i: int, _p: Any = pool, _lk: Any = plk) -> None:
            with _lk:
                if "replace_layer" in dir(_p):
                    _p.replace_layer(_i, a[0])
                else:
                    _p._layers[_i] = a[0]

        full_map = {
            int(l): DmaPoolEntry((pool._layers[i],), setter=lambda a, _i=i: _set_full(a, _i))
            for i, l in enumerate(pool.layer_indices)
        }
        out["full"] = out[TAG_FULL_ATTN_KV] = full_map
    if runner._mtp_proposer is not None:
        dp = runner._mtp_proposer.pool
        dlk = runner._draft_lock() if "_draft_lock" in dir(runner) else nullcontext()

        def _set_draft(a: Sequence[Any], _dp: Any = dp, _lk: Any = dlk) -> None:
            with _lk:
                _dp.kv_pages = a[0]

        d_map = {0: DmaPoolEntry((dp.kv_pages,), setter=_set_draft)}
        out["draft"] = out[TAG_DRAFT_KV] = d_map
    return out


def build_qwen35_dma_tag_contracts(runner: Any) -> Dict[str, Any]:
    import dataclasses
    from rtp_llm.tpu.worker.runtime import pd_dma_ops

    specs, out = build_qwen35_dma_pool_specs(runner), {}
    if "full" in specs and runner.kv is not None:
        c_full = pd_dma_ops.build_tag_contract(
            TAG_FULL_ATTN_KV,
            {l: ent.arrays for l, ent in specs["full"].items()},
            num_blocks=runner.kv.num_blocks,
            page_size=runner.kv.page_tokens,
            tp_size=runner.kv.tp_size,
            layout_tag="rpa_5d",
        )
        out[TAG_FULL_ATTN_KV], out["full"] = c_full, dataclasses.replace(c_full, tag="full")
    if TAG_DRAFT_KV in specs and runner._mtp_proposer is not None:
        dp = runner._mtp_proposer.pool
        c_draft = pd_dma_ops.build_tag_contract(
            TAG_DRAFT_KV,
            {0: specs[TAG_DRAFT_KV][0].arrays},
            num_blocks=dp.num_pages,
            page_size=dp.page_tokens,
            tp_size=1,
            layout_tag="rpa_5d",
        )
        out[TAG_DRAFT_KV], out["draft"] = c_draft, dataclasses.replace(c_draft, tag="draft")
    for lin_t in ("linear", TAG_GDN_STATE):
        out[lin_t] = pd_dma_ops.build_tag_contract(
            lin_t,
            {},
            num_blocks=int(runner.state_slots or 0),
            page_size=1,
            tp_size=runner.tp_size,
            layout_tag="host_ordered_dict",
            host_only=True,
            dma_eligible=False,
        )
    return out


def apply_qwen35_dma_imported_blocks(
    runner: Any,
    tag: str,
    blocks: Sequence[int],
    layers: Optional[Sequence[int]] = None,
    *,
    phys_map: Optional[Mapping[int, int]] = None,
) -> None:
    del layers
    if (
        tag not in ("full", TAG_FULL_ATTN_KV)
        or runner._executor is None
        or "owner_map" not in dir(runner._executor)
        or (om := runner._executor.owner_map) is None
        or om.num_ranks <= 1
    ):
        return
    for raw_b in blocks:
        hb = int(raw_b)
        if hb <= 0:
            continue
        pb = int(phys_map.get(hb, hb)) if phys_map else hb
        r, loc = divmod(pb, om.pages_per_rank)
        if 0 <= r < om.num_ranks:
            om.release_blocks([hb])
            if (prev := om._l2h[r].get(loc)) is not None and prev != hb:
                om._h2l[r].pop(prev, None)
                if prev in om._lru[r]:
                    om._lru[r].remove(prev)
            om._h2l[r][hb] = loc
            om._l2h[r][loc] = hb
            if hb in om._lru[r]:
                om._lru[r].remove(hb)
            om._lru[r].append(hb)


__all__ = [
    "SafeLayerReadyGroup",
    "TAG_DRAFT_KV",
    "TAG_FULL_ATTN_KV",
    "TAG_GDN_STATE",
    "apply_qwen35_dma_imported_blocks",
    "build_qwen35_dma_pool_specs",
    "build_qwen35_dma_tag_contracts",
    "dispatch_qwen35_lm_head",
    "ensure_qwen35_ssots",
    "prewarm_full_kv_wire",
    "prewarm_qwen35_lm_head",
    "read_linear_wire_bytes",
    "spmd_read_full_layers",
    "spmd_write_full_layers",
    "ssot_tags_for_q35",
    "stage_qwen35_fixed_step",
    "wire_bucket_cap",
    "write_linear_wire_bytes",
]
