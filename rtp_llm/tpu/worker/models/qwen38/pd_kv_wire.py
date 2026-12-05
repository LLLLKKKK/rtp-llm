# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next native PD KV wire serialization directly at 1:1 HBM block coordinates."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.runtime import bf16_wire, kv_pools, pd_wire, spmd_mesh, spmd_runner

from . import pools_store, qsa_paged_attn
from .batch_types import _np
from .config import TAG_GDN_STATE, TAG_INDEXER_K, TAG_QSA_KV
from .mtp_exec import TAG_DRAFT_KV

_MROPE_TAG_MAGIC = 0x4D525031
_STATE_TAGS: Tuple[str, ...] = ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")
_DRAFT_TAGS = frozenset({TAG_DRAFT_KV, "draft_indexer_kv", "draft_indexer_state"})
_NATIVE_TAGS = frozenset(set(_STATE_TAGS) | {TAG_GDN_STATE, "indexer_kv"} | set(_DRAFT_TAGS))
_IDX_FP8_WRITE_JITS: Dict[Any, Any] = {}
_ROW_SLICE_JITS: "OrderedDict[Any, Any]" = OrderedDict()
_ROW_SLICE_JITS_MAX = 1024
_ZERO_LINEAR_BLK_CACHE: Dict[Any, bytes] = {}
_IDX_FP8_WRITE_JITS_LOCK = threading.Lock()


def _mv(m: Any, k: Any, default: Any = None) -> Any:
    return m[k] if (m is not None and k in m) else default


def _slice_raw(a: Any, ix: Any) -> Any:
    return a[ix]


def _slice_bf16_u16(a: Any, ix: Any) -> Any:
    import jax
    from jax import numpy as jnp

    return jax.lax.bitcast_convert_type(a[ix], jnp.uint16)


def _slice_fp8_u8(a: Any, ix: Any) -> Any:
    import jax
    from jax import numpy as jnp

    return jax.lax.bitcast_convert_type(a[ix], jnp.uint8)


def _slice_cast_bf16_u16(a: Any, ix: Any) -> Any:
    import jax
    from jax import numpy as jnp

    return jax.lax.bitcast_convert_type(a[ix].astype(jnp.bfloat16), jnp.uint16)


_SLICE_KERNELS: Dict[str, Any] = {"raw": _slice_raw, "bf16_u16": _slice_bf16_u16, "fp8_u8": _slice_fp8_u8, "cast_bf16_u16": _slice_cast_bf16_u16}


def _slice_mode_for(arr_dt: str, cast_bf16: bool) -> Tuple[str, str]:
    mode = "bf16_u16" if arr_dt == "bfloat16" else ("fp8_u8" if arr_dt == "float8_e4m3fn" else ("cast_bf16_u16" if cast_bf16 else "raw"))
    out_dt = "uint16" if mode in ("bf16_u16", "cast_bf16_u16") else ("uint8" if mode == "fp8_u8" else arr_dt)
    return mode, out_dt


def _get_row_slice_jit(ck: Any, jax_mod: Any, mode: str, *, dev: Any = None, out_sharding: Any = None) -> Any:
    with _IDX_FP8_WRITE_JITS_LOCK:
        fn = _ROW_SLICE_JITS[ck] if ck in _ROW_SLICE_JITS else None
        if fn is not None:
            _ROW_SLICE_JITS.move_to_end(ck)
            return fn
        kernel = _SLICE_KERNELS[mode]
        tgt_sh = jax_mod.sharding.SingleDeviceSharding(dev) if dev is not None else out_sharding
        fn = jax_mod.jit(kernel, out_shardings=tgt_sh) if tgt_sh is not None else jax_mod.jit(kernel)
        _ROW_SLICE_JITS[ck] = fn
        while len(_ROW_SLICE_JITS) > _ROW_SLICE_JITS_MAX:
            _ROW_SLICE_JITS.popitem(last=False)
        return fn


def prewarm_row_slice_jits(arr_specs: Sequence[Tuple[Any, bool]], caps: Sequence[int] = (1, 2, 4, 8, 16, 32, 64)) -> int:
    """Precompile bucketed ``_ROW_SLICE_JITS`` shard/global slice kernels for ``kv_wire_read``."""
    np = _np()
    seen_arr, seen_loc, futs, jax = set(), set(), [], None
    for arr, cast_bf16 in arr_specs:
        if not pd_wire.is_jax_array(arr):
            continue
        if jax is None:
            import jax
        arr_dt, sh = str(arr.dtype), pd_wire.arr_sharding(arr)
        mode, _ = _slice_mode_for(arr_dt, bool(cast_bf16))
        ak = (tuple(int(d) for d in arr.shape), arr_dt, spmd_runner._sharding_key(sh), mode)
        if ak in seen_arr:
            continue
        seen_arr.add(ak)
        if spmd_mesh.is_fully_addressable(arr):
            dim0, repl_done = int(arr.shape[0]), False
            for sh_d in arr.addressable_shards:
                sl0 = sh_d.index[0]
                if type(sl0) is not slice or int(sh_d.data.shape[0]) <= 0:
                    continue
                is_repl = sl0.indices(dim0) == (0, dim0, 1) and all(sl == slice(None) for sl in sh_d.index[1:])
                if is_repl and repl_done:
                    continue
                if is_repl:
                    repl_done = True
                dev = spmd_mesh.ensure_local_device(jax, sh_d.device)
                sh_shape = tuple(int(d) for d in sh_d.data.shape)
                lk_base = (id(jax), sh_shape, arr_dt, dev, mode)
                if lk_base in seen_loc:
                    continue
                seen_loc.add(lk_base)
                max_cap = 1 << (sh_shape[0] - 1).bit_length()
                for cap in caps:
                    c_i = int(cap)
                    if c_i <= max_cap:
                        ck_loc = ("local_sh", id(jax), sh_shape, arr_dt, c_i, dev, mode)
                        fn_loc = _get_row_slice_jit(ck_loc, jax, mode, dev=dev)
                        futs.append(fn_loc(sh_d.data, jax.device_put(np.zeros((c_i,), dtype=np.int32), dev)))
        else:
            n_pg = int(arr.shape[0])
            for cap in caps:
                c_i = int(cap)
                if c_i <= n_pg:
                    ck = (id(jax), tuple(int(d) for d in arr.shape), arr_dt, spmd_runner._sharding_key(sh), mode, c_i)
                    fn = _get_row_slice_jit(ck, jax, mode, out_sharding=sh)
                    futs.append(fn(arr, spmd_mesh.put_replicated_for_array(jax, arr, np.zeros((c_i,), dtype=np.int32))))
    if futs:
        assert jax is not None
        jax.block_until_ready(futs)
    return len(futs)


def _snapshot_rows_device(arr: Any, idx_np: Any, *, cast_bf16: bool = False) -> Tuple[Any, str]:
    """Slice rows on device locally per shard (zero P() collective) into a non-donated buffer."""
    np = _np()
    if not pd_wire.is_jax_array(arr):
        return np.asarray(arr[idx_np]).copy(), str(arr.dtype)
    import jax

    arr_dt = str(arr.dtype)
    mode, out_dt = _slice_mode_for(arr_dt, cast_bf16)
    idx_1d = np.asarray(idx_np, dtype=np.int32).reshape(-1)
    if idx_1d.size == 0:
        return np.empty((0,) + tuple(int(d) for d in arr.shape[1:]), dtype=np.dtype(out_dt)), out_dt
    if spmd_mesh.is_fully_addressable(arr):
        idx_list, dim0, seen, pieces = [int(v) for v in idx_1d], int(arr.shape[0]), set(), []
        for sh_d in arr.addressable_shards:
            sl0 = sh_d.index[0]
            if type(sl0) is not slice:
                pieces = []
                break
            start, stop, step = sl0.indices(dim0)
            pos_list = [(out_i, (g - start) // step) for out_i, g in enumerate(idx_list) if start <= g < stop and (g - start) % step == 0]
            tail = sh_d.index[1:]
            tail_key = tuple((sl.start, sl.stop, sl.step) if type(sl) is slice else sl for sl in tail)
            s_key = (tail_key, tuple(p for p, _ in pos_list))
            if not pos_list or s_key in seen:
                continue
            seen.add(s_key)
            dev = spmd_mesh.ensure_local_device(jax, sh_d.device)
            b_loc, _ = pd_wire._bucket_idx_np(np.asarray([li for _, li in pos_list], dtype=np.int32))
            cap_loc = int(b_loc.size)
            ck_loc = ("local_sh", id(jax), tuple(int(d) for d in sh_d.data.shape), arr_dt, cap_loc, dev, mode)
            fn_loc = _get_row_slice_jit(ck_loc, jax, mode, dev=dev)
            sub_p = fn_loc(sh_d.data, jax.device_put(b_loc, dev))
            if "copy_to_host_async" in dir(sub_p):
                sub_p.copy_to_host_async()
            pieces.append(([p for p, _ in pos_list], tail, sub_p))
        if pieces:
            if len(pieces) == 1 and all(sl == slice(None) for sl in pieces[0][1]) and pieces[0][0] == list(range(len(idx_list))):
                p0 = pieces[0][2]
                return (p0 if int(p0.shape[0]) == len(idx_list) else ("slice", p0, len(idx_list))), out_dt
            return ("shards", len(idx_list), tuple(int(d) for d in arr.shape[1:]), pieces), out_dt

    sh = pd_wire.arr_sharding(arr)
    b_idx, n_valid = pd_wire._bucket_idx_np(idx_1d)
    cap = int(b_idx.size)
    idx_dev = spmd_mesh.put_replicated_for_array(jax, arr, b_idx)
    ck = (id(jax), tuple(int(d) for d in arr.shape), arr_dt, spmd_runner._sharding_key(sh), mode, cap)
    fn = _get_row_slice_jit(ck, jax, mode, out_sharding=sh)
    sub = fn(arr, idx_dev)
    if spmd_mesh.is_fully_addressable(sub) and "copy_to_host_async" in dir(sub):
        sub.copy_to_host_async()
    return (sub if cap == n_valid else ("slice", sub, n_valid)), out_dt


def _snapshot_to_host_np(sub: Any, out_dt: str) -> Any:
    np = _np()
    if type(sub) is np.ndarray:
        return np.asarray(sub, dtype=np.dtype(out_dt)) if str(sub.dtype) != out_dt else sub
    import jax

    if type(sub) is tuple and len(sub) == 3 and sub[0] == "slice":
        host = np.asarray(spmd_mesh.to_host_np(jax, sub[1]))[: int(sub[2])]
        return np.asarray(host, dtype=np.dtype(out_dt)) if str(host.dtype) != out_dt else host
    if type(sub) is tuple and len(sub) == 4 and sub[0] == "shards":
        _, n_out, tail_shape, pieces = sub
        out = np.empty((int(n_out),) + tuple(tail_shape), dtype=np.dtype(out_dt))
        for out_pos, tail_sl, piece_dev in pieces:
            p_np = np.asarray(jax.device_get(piece_dev))[: len(out_pos)]
            if str(p_np.dtype) != out_dt:
                p_np = np.asarray(p_np, dtype=np.dtype(out_dt))
            out[(np.asarray(out_pos, dtype=np.intp),) + tuple(tail_sl)] = p_np
        return out
    host = np.asarray(spmd_mesh.to_host_np(jax, sub))
    return np.asarray(host, dtype=np.dtype(out_dt)) if str(host.dtype) != out_dt else host


def _lock_ctx(obj: Any, attr: str) -> Any:
    if attr in dir(obj):
        lk = obj._staged_lock if attr == "_staged_lock" else obj._rs_pool_lock
        if lk is not None:
            return lk
    return nullcontext()


def read_rows(arr: Any, indices: Any, *, ssot: Any = None) -> Any:
    np = _np()
    ix = np.asarray(indices, np.int32)
    raw = pd_wire.read_device_blocks(arr, ix, ssot=ssot)
    if str(arr.dtype) == "bfloat16":
        import ml_dtypes

        dt = np.dtype(ml_dtypes.bfloat16)
    else:
        dt = np.dtype(str(arr.dtype))
    return np.frombuffer(raw, dtype=dt).reshape((int(ix.size),) + tuple(int(d) for d in arr.shape[1:])).copy()


def put_rows(arr: Any, idx: Any, rows: Any, *, ssot: Any = None) -> Any:
    np, rnp = _np(), _np().asarray(rows)
    ix, r_arr = (np.asarray([idx], np.int32), rnp[None, ...]) if type(idx) is int else (np.asarray(idx, np.int32), rnp)
    if str(arr.dtype) == "bfloat16":
        u16 = np.ascontiguousarray(r_arr).view(np.uint16) if str(r_arr.dtype) == "bfloat16" else np.ascontiguousarray(bf16_wire.f32_to_bf16_u16(np.asarray(r_arr, np.float32)), np.uint16)
        raw = u16.tobytes()
    elif str(arr.dtype) == "float8_e4m3fn":
        if r_arr.dtype == np.uint8:
            raw = np.ascontiguousarray(r_arr, dtype=np.uint8).tobytes()
        else:
            import ml_dtypes

            raw = np.ascontiguousarray(r_arr, dtype=np.dtype(ml_dtypes.float8_e4m3fn)).view(np.uint8).tobytes()
    else:
        raw = np.ascontiguousarray(r_arr, dtype=np.dtype(str(arr.dtype))).tobytes()
    return pd_wire.write_device_blocks(arr, ix, raw, count=int(ix.size), ssot=ssot)


def parse_native_tag(tag: Optional[str]) -> Optional[pd_wire.WireTag]:
    if tag is None or tag.strip().split("@", 1)[0] not in _NATIVE_TAGS:
        return None
    return pd_wire.parse_wire_tag(tag, _NATIVE_TAGS, aliases={TAG_GDN_STATE: "linear"}, label="qwen38")


def opaque_spec(
    cfg: Any, base: str, *, ple_conv_dtype: Optional[str] = None
) -> Tuple[Tuple[int, ...], Tuple[int, ...], str]:
    return {
        "ple_conv_state": (cfg.ple_layers, (cfg.ple_conv_state_len, cfg.hc_dim), str(ple_conv_dtype or "float32")),
        "ple_ngram_ctx": (cfg.ple_layers, (cfg.ngram_size - 1,), "int64"),
        "indexer_state": (cfg.full_attn_layers, (2 * cfg.indexer_compress_ratio, cfg.indexer_head_dim), "float32"),
        "indexer_rope_positions": (cfg.full_attn_layers, (2 * cfg.indexer_compress_ratio, 3), "int32"),
    }[base]


def draft_wire_target(runner: Any, base: str, blocks: List[int], layers: Optional[List[int]]) -> Tuple[Any, List[int]]:
    face = runner._mtp_face()
    pd_wire.validate_layer_indices(layers, (0,), base)
    nb = pd_wire.validate_linear_blocks(blocks, unique=True) if base == "draft_indexer_state" else pd_wire.validate_block_ids(blocks, face.num_pages)
    return face, nb


def _validate_state_blocks(blocks: List[int], st: Any) -> List[int]:
    nb = pd_wire.validate_linear_blocks(blocks, unique=True)
    if any(b >= st.state_slots for b in nb):
        raise ValueError(f"state block id out of range [0, {st.state_slots}): {nb}")
    return nb


def _split_layer_segs(mv: memoryview, nl: Sequence[int], base: str) -> int:
    if len(mv) % len(nl):
        raise ValueError(f"{base} payload size {len(mv)} not divisible by {len(nl)} layers")
    return len(mv) // len(nl)


def kv_wire_read(runner: Any, blocks: List[int], layers: Optional[List[int]], tag: Optional[str]) -> bytes:
    if (wt := parse_native_tag(tag)) is None:
        return runner._pd_kv_wire_adapter().kv_read(blocks, layers, tag=tag)
    np, cfg, base = _np(), runner.qwen38_config, wt.base
    if base in _DRAFT_TAGS:
        face, nb_d = draft_wire_target(runner, base, blocks, layers)
        return face.kv_read_draft(nb_d, base, tp_rank=wt.tp_rank, tp_size=wt.tp_size)
    st, pl, ssot_st = runner._store, runner.pools, runner._ssot_state
    if base == "indexer_kv":
        nb = pd_wire.validate_block_ids(blocks, pl.kv_num_blocks)
        nl = pd_wire.validate_layer_indices(layers, cfg.full_attn_layers, base)
        idx_np = np.asarray(nb, np.int32)
        snapshots_idx: List[Tuple[Any, str]] = []
        for l in nl:
            li = int(l)
            with pd_wire.get_layer_io_lock(TAG_INDEXER_K, li):
                with _lock_ctx(runner, "_rs_pool_lock"):
                    runner._sync_store_to_pools(tag=TAG_INDEXER_K, layers=[li])
                    arr_i = st.indexer[li] if st is not None else pl.indexer(li)
                    snapshots_idx.append(_snapshot_rows_device(arr_i, idx_np, cast_bf16=True))
        return b"".join(
            pd_wire.pack_opaque_blocks(_snapshot_to_host_np(sub, out_dt), dtype="bfloat16")
            for sub, out_dt in snapshots_idx
        )
    nb = _validate_state_blocks(blocks, st)
    idx_np = np.asarray(nb, np.int32)
    if base == "linear":
        nl = pd_wire.validate_layer_indices(layers, cfg.gdn_layers, base)
        rcfg = runner.config
        sdt = str((rcfg["ssm_state_dtype"] if "ssm_state_dtype" in rcfg else None) or "float32")
        cdt = str((rcfg["conv_state_dtype"] if "conv_state_dtype" in rcfg else None) or "float32")
        nk, nv, dk, dv = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
        km1 = cfg.linear_conv_kernel_dim - 1
        z_key = (nv, dk, dv, int(cfg.gdn_conv_dim), km1, nk, int(wt.tp_rank), int(wt.tp_size), sdt, cdt)
        with _IDX_FP8_WRITE_JITS_LOCK:
            zero_blk = _ZERO_LINEAR_BLK_CACHE[z_key] if z_key in _ZERO_LINEAR_BLK_CACHE else None
            if zero_blk is None:
                if wt.tp_size <= 1:
                    z_sw, z_cw = np.zeros((nv, dv, dk), np.float32), np.zeros((km1, int(cfg.gdn_conv_dim)), np.float32)
                else:
                    z_sw, z_cw = pd_wire.slice_linear_tp_shard(
                        np.zeros((nv, dv, dk), np.float32), np.zeros((km1, int(cfg.gdn_conv_dim)), np.float32),
                        wt.tp_rank, wt.tp_size, num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv,
                    )
                zero_blk = pd_wire.pack_linear_block(z_sw, z_cw, ssm_dtype=sdt, conv_dtype=cdt)
                if len(_ZERO_LINEAR_BLK_CACHE) < 64:
                    _ZERO_LINEAR_BLK_CACHE[z_key] = zero_blk
        snaps_lin: List[Tuple[Tuple[Any, str], Tuple[Any, str]]] = []
        with _lock_ctx(runner, "_staged_lock"), _lock_ctx(runner, "_rs_pool_lock"):
            for l in nl:
                snaps_lin.append((
                    _snapshot_rows_device(st.gdn_recurrent[l], idx_np, cast_bf16=(sdt == "bfloat16")),
                    _snapshot_rows_device(st.gdn_conv[l], idx_np, cast_bf16=(cdt == "bfloat16")),
                ))
        parts: List[bytes] = []
        for rec_s, conv_s in snaps_lin:
            r_batch, c_batch = _snapshot_to_host_np(rec_s[0], rec_s[1]), _snapshot_to_host_np(conv_s[0], conv_s[1])
            for bi in range(len(nb)):
                sr, cr = r_batch[bi], c_batch[bi]
                if not np.any(sr) and not np.any(cr):
                    parts.append(zero_blk)
                    continue
                sw, cw = (sr.swapaxes(-1, -2), cr.T) if wt.tp_size <= 1 else pd_wire.slice_linear_tp_shard(
                    np.ascontiguousarray(sr.swapaxes(-1, -2)), np.ascontiguousarray(cr.T),
                    wt.tp_rank, wt.tp_size, num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv,
                )
                parts.append(pd_wire.pack_linear_block(sw, cw, ssm_dtype=sdt, conv_dtype=cdt))
        return b"".join(parts)
    rcfg = runner.config
    ple_dt = str((rcfg["ple_conv_state_dtype"] if "ple_conv_state_dtype" in rcfg else None) or "float32")
    known_l, esh, edt = opaque_spec(cfg, base, ple_conv_dtype=ple_dt)
    nl = pd_wire.validate_layer_indices(layers, known_l, base)
    if base == "ple_ngram_ctx":
        keep, eos = cfg.ngram_size - 1, int(cfg.eos_token_id)
        rows = [
            np.asarray([eos] * (keep - len(h)) + h, np.int64)
            for b in nb
            for cnt in (min(int(st.ple_ngram_len[b]), keep) if 0 <= b < st.state_slots else 0,)
            for h in (st.ple_ngram_ctx[b, :cnt].tolist() if cnt > 0 else [],)
        ]
        return pd_wire.pack_opaque_blocks(rows, dtype=edt) * len(nl)
    if base == "indexer_rope_positions":
        rows_rp = []
        for b in nb:
            arr_rp = np.zeros(esh, np.int32)
            arr_rp[0] = st.open_blk_pos0[b]
            if int(arr_rp.shape[0]) >= 2:
                arr_rp[1] = (int(st.mrope_delta[b]), int(bool(st.has_mrope_delta[b])), _MROPE_TAG_MAGIC)
            rows_rp.append(arr_rp)
        return pd_wire.pack_opaque_blocks(rows_rp, dtype=edt) * len(nl)
    if base == "ple_conv_state":
        snaps_ple = []
        with _lock_ctx(runner, "_staged_lock"), _lock_ctx(runner, "_rs_pool_lock"):
            for l in nl:
                snaps_ple.append(_snapshot_rows_device(st.ple_conv[l], idx_np, cast_bf16=(edt == "bfloat16")))
        return b"".join(pd_wire.pack_opaque_blocks([np.ascontiguousarray(r.T) for r in _snapshot_to_host_np(s[0], s[1])], dtype=edt) for s in snaps_ple)
    snaps_ring = []
    with _lock_ctx(runner, "_staged_lock"), _lock_ctx(runner, "_rs_pool_lock"):
        for l in nl:
            snaps_ring.append(_snapshot_rows_device(st.ring[l], idx_np))
    out_p: List[bytes] = []
    c = cfg.indexer_compress_ratio
    for s in snaps_ring:
        arr_i = np.zeros((len(nb),) + esh, np.float32)
        arr_i[:, :c] = _snapshot_to_host_np(s[0], s[1])
        out_p.append(pd_wire.pack_opaque_blocks(arr_i, dtype=edt))
    return b"".join(out_p)


def _write_indexer_on_device(
    jax: Any, jnp: Any, pools: Any, lyr: int, idx_np: Any, unp: Any, *, has_fp8: bool, idx_cache: Dict[Any, Any],
    commit_lock: Any = None, pre_commit: Any = None, post_commit: Any = None, ssot: Any = None,
) -> None:
    np = _np()
    lk = nullcontext() if commit_lock is None else commit_lock
    with lk:
        if pre_commit is not None:
            pre_commit()
        idx_a = pools.indexer(lyr)
        if not has_fp8 or not pd_wire.is_jax_array(idx_a):
            qf_u8 = qs_u8 = None
            if has_fp8:
                qf, qs = qsa_paged_attn.quantize_indexer_blocks_fp8(jnp, jax.lax, jnp.asarray(unp.astype(np.float32), jnp.float32))
                qf_u8 = np.asarray(jax.lax.bitcast_convert_type(qf, jnp.uint8), dtype=np.uint8)
                qs_u8 = np.asarray(qs, dtype=np.uint8)
            pools.replace_indexer(lyr, put_rows(pools.indexer(lyr), idx_np, unp.astype(np.float32), ssot=ssot))
            if has_fp8:
                pools.replace_indexer_fp8(lyr, put_rows(pools.indexer_fp8(lyr), idx_np, qf_u8, ssot=ssot))
                pools.replace_indexer_scale(lyr, put_rows(pools.indexer_scale(lyr), idx_np, qs_u8, ssot=ssot))
            if post_commit is not None:
                post_commit()
            return
        fp8_a, scl_a = pools.indexer_fp8(lyr), pools.indexer_scale(lyr)
        sh_i, sh_f, sh_s = pd_wire.arr_sharding(idx_a), pd_wire.arr_sharding(fp8_a), pd_wire.arr_sharding(scl_a)
        ix_dev = idx_cache[sh_i] if sh_i in idx_cache else None
        if ix_dev is None:
            ix_dev = spmd_mesh.put_replicated_for_array(jax, idx_a, idx_np)
            idx_cache[sh_i] = ix_dev
        is_bf16 = str(unp.dtype) == "bfloat16"
        val_host = np.ascontiguousarray(unp).view(np.uint16) if is_bf16 else np.ascontiguousarray(unp, dtype=np.float32)
        val_dev = spmd_mesh.put_replicated_for_array(jax, idx_a, val_host)
        ck = (id(jax), is_bf16, tuple(int(d) for d in idx_a.shape), str(idx_a.dtype), sh_i, sh_f, sh_s)
        with _IDX_FP8_WRITE_JITS_LOCK:
            fn = _IDX_FP8_WRITE_JITS[ck] if ck in _IDX_FP8_WRITE_JITS else None
            if fn is None:
                def _body(ia: Any, fa: Any, sa: Any, ix: Any, raw_v: Any) -> Tuple[Any, Any, Any]:
                    v = jax.lax.bitcast_convert_type(raw_v, jnp.bfloat16) if is_bf16 else raw_v
                    qf, qs = qsa_paged_attn.quantize_indexer_blocks_fp8(jnp, jax.lax, v)
                    return ia.at[ix].set(v.astype(ia.dtype)), fa.at[ix].set(qf.astype(fa.dtype)), sa.at[ix].set(qs.astype(sa.dtype))

                kw: Dict[str, Any] = {"donate_argnums": (0, 1, 2)}
                if sh_i is not None and sh_f is not None and sh_s is not None:
                    kw["out_shardings"] = (sh_i, sh_f, sh_s)
                fn = jax.jit(_body, **kw)
                if len(_IDX_FP8_WRITE_JITS) < 64:
                    _IDX_FP8_WRITE_JITS[ck] = fn
        n_i, n_f, n_s = fn(pools.indexer(lyr), pools.indexer_fp8(lyr), pools.indexer_scale(lyr), ix_dev, val_dev)
        pools.replace_indexer(lyr, n_i)
        pools.replace_indexer_fp8(lyr, n_f)
        pools.replace_indexer_scale(lyr, n_s)
        if post_commit is not None:
            post_commit()


def kv_wire_write(runner: Any, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str]) -> int:
    if (wt := parse_native_tag(tag)) is None:
        return runner._pd_kv_wire_adapter().kv_write(blocks, layers, payload, tag=tag)
    if type(payload) not in (bytes, bytearray, memoryview):
        raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
    np, cfg, base, mv = _np(), runner.qwen38_config, wt.base, memoryview(payload)
    if base in _DRAFT_TAGS:
        face, nb_d = draft_wire_target(runner, base, blocks, layers)
        return face.kv_write_draft(nb_d, bytes(mv), base, tp_rank=wt.tp_rank, tp_size=wt.tp_size)
    st, pl, ssot_kv, ssot_st = runner._store, runner.pools, runner._ssot_qsa, runner._ssot_state
    if base == "indexer_kv":
        nb = pd_wire.validate_block_ids(blocks, pl.kv_num_blocks)
        nl = pd_wire.validate_layer_indices(layers, cfg.full_attn_layers, base)
        lseg, pb, di = _split_layer_segs(mv, nl, base), int(runner.kv_page_tokens) // cfg.indexer_compress_ratio, cfg.indexer_head_dim
        has_fp8 = "indexer_fp8" in dir(pl) and "indexer_scale" in dir(pl)
        import jax
        import jax.numpy as jnp

        idx_np, idx_cache = np.asarray(nb, np.int32), {}
        for i, l in enumerate(nl):
            li = int(l)
            unp = pd_wire.unpack_opaque_blocks(mv[i * lseg : (i + 1) * lseg], count=len(nb), elem_shape=(pb, di), dtype="bfloat16")
            with pd_wire.get_layer_io_lock(TAG_INDEXER_K, li):
                def _pre(lyr_i: int = li) -> None:
                    runner._sync_store_to_pools(tag=TAG_INDEXER_K, layers=[lyr_i])

                def _post(lyr_i: int = li) -> None:
                    runner._sync_pools_to_store(nb, tag=TAG_INDEXER_K, layers=[lyr_i])

                _write_indexer_on_device(
                    jax, jnp, pl, li, idx_np, unp, has_fp8=has_fp8, idx_cache=idx_cache,
                    commit_lock=_lock_ctx(runner, "_rs_pool_lock"), pre_commit=_pre, post_commit=_post, ssot=ssot_kv,
                )
        return len(mv)
    nb = _validate_state_blocks(blocks, st)
    if base == "linear":
        nl = pd_wire.validate_layer_indices(layers, cfg.gdn_layers, base)
        rcfg = runner.config
        sdt = str((rcfg["ssm_state_dtype"] if "ssm_state_dtype" in rcfg else None) or "float32")
        cdt = str((rcfg["conv_state_dtype"] if "conv_state_dtype" in rcfg else None) or "float32")
        tb = len(nl) * len(nb)
        if len(mv) % tb:
            raise ValueError(f"linear payload size {len(mv)} not divisible by {tb}")
        bb, nk, nv, dk, dv, km1 = len(mv) // tb, cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim - 1
        lk, lv = nk // wt.tp_size, nv // wt.tp_size
        qkv_l = 2 * lk * dk + lv * dv
        eff_sdt, pos = pd_wire.resolve_linear_ssm_dtype(bb, lv * dv * dk, km1 * qkv_l * kv_pools.dtype_itemsize(cdt), ssm_dtype=sdt), 0
        with _lock_ctx(runner, "_rs_pool_lock"):
            for l in nl:
                cur_s = read_rows(st.gdn_recurrent[l], nb, ssot=ssot_st) if wt.tp_size > 1 else None
                cur_c = read_rows(st.gdn_conv[l], nb, ssot=ssot_st) if wt.tp_size > 1 else None
                s_rows, c_rows = [], []
                for j, _b in enumerate(nb):
                    sw, cw = pd_wire.unpack_linear_block(mv[pos : pos + bb], ssm_shape=(lv, dv, dk), conv_shape=(km1, qkv_l), ssm_dtype=eff_sdt, conv_dtype=cdt)
                    pos += bb
                    sr, cr = np.ascontiguousarray(sw.astype(np.float32).swapaxes(-1, -2)), np.ascontiguousarray(cw.astype(np.float32).T)
                    if wt.tp_size > 1 and cur_s is not None and cur_c is not None:
                        sr, cr = pd_wire.reassemble_linear_tp_shard(cur_s[j], cur_c[j], sr, cr, wt.tp_rank, wt.tp_size, num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv, conv_channel_first=True)
                    s_rows.append(sr)
                    c_rows.append(cr)
                st.gdn_recurrent[l] = put_rows(st.gdn_recurrent[l], nb, np.stack(s_rows, axis=0), ssot=ssot_st)
                st.gdn_conv[l] = put_rows(st.gdn_conv[l], nb, np.stack(c_rows, axis=0), ssot=ssot_st)
                if pl is not None:
                    pl.replace_recurrent(int(l), st.gdn_recurrent[l])
                    pl.replace_conv(int(l), st.gdn_conv[l])
        return len(mv)
    rcfg = runner.config
    ple_dt = str((rcfg["ple_conv_state_dtype"] if "ple_conv_state_dtype" in rcfg else None) or "float32")
    known_l, esh, edt = opaque_spec(cfg, base, ple_conv_dtype=ple_dt)
    nl = pd_wire.validate_layer_indices(layers, known_l, base)
    lseg = _split_layer_segs(mv, nl, base)
    with _lock_ctx(runner, "_rs_pool_lock"):
        for i, l in enumerate(nl):
            vals = pd_wire.unpack_opaque_blocks(mv[i * lseg : (i + 1) * lseg], count=len(nb), elem_shape=esh, dtype=edt)
            if base == "ple_ngram_ctx":
                if (keep := st.ple_ngram_keep) > 0:
                    for j, b in enumerate(nb):
                        st.ple_ngram_ctx[b], st.ple_ngram_len[b] = np.asarray(vals[j, -keep:], dtype=np.int32), np.int32(keep)
                break
            if base == "ple_conv_state":
                st.ple_conv[l] = put_rows(st.ple_conv[l], nb, np.ascontiguousarray(vals.astype(np.float32).swapaxes(-1, -2)), ssot=ssot_st)
                if pl is not None:
                    pl.replace_ple_conv(int(l), st.ple_conv[l])
            elif base == "indexer_rope_positions":
                for j, b in enumerate(nb):
                    rnp = np.asarray(vals[j], np.int32)
                    if rnp.ndim == 2 and rnp.shape[0] >= 1 and rnp.shape[1] >= 3:
                        st.open_blk_pos0[b] = rnp[0, :3]
                    has_magic = rnp.ndim == 2 and rnp.shape[0] >= 2 and rnp.shape[1] >= 3 and int(rnp[1, 2]) == _MROPE_TAG_MAGIC
                    st.mrope_delta[b], st.has_mrope_delta[b] = (np.int32(int(rnp[1, 0])) if has_magic else np.int32(0)), (bool(int(rnp[1, 1])) if has_magic else False)
                break
            else:
                st.ring[l] = put_rows(st.ring[l], nb, np.ascontiguousarray(vals[:, : cfg.indexer_compress_ratio].astype(np.float32)), ssot=ssot_st)
                if pl is not None and "replace_ring" in dir(pl):
                    pl.replace_ring(int(l), st.ring[l])
    return len(mv)


class _SafeLayerReadyGroup(kv_pools.LayerReadyGroup):
    def __init__(self, arrays: Sequence[Any], lock_key: Any, layer: int, refresh: Any, *, lock: Any = None) -> None:
        super().__init__(arrays)
        self._lock_key, self._layer, self._refresh, self._lock = lock_key, int(layer), refresh, lock

    def block_until_ready(self) -> None:
        np = _np()
        for arr in list(self.arrays):
            if type(arr) is np.ndarray:
                continue
            try:
                arr.block_until_ready()
            except RuntimeError as exc:
                if "deleted" not in str(exc).lower():
                    raise
                if self._lock is not None:
                    with self._lock:
                        cur_arrs = [a for a in self._refresh(self._layer) if a is not None]
                        for cur in cur_arrs:
                            if type(cur) is not np.ndarray:
                                cur.block_until_ready()
                    return
                with pd_wire.get_layer_io_lock(self._lock_key, self._layer):
                    cur_arrs = [a for a in self._refresh(self._layer) if a is not None]
                for cur in cur_arrs:
                    if type(cur) is not np.ndarray:
                        cur.block_until_ready()
                return


def _pick_indexer_arrays(st: Any, pl: Any, li: int, base: str) -> Tuple[Any, ...]:
    has_fp8_st = st is not None and "indexer_fp8" in dir(st) and "indexer_scale" in dir(st)
    has_fp8_pl = pl is not None and "indexer_fp8" in dir(pl) and "indexer_scale" in dir(pl)
    if st is not None:
        if base == "indexer_kv" and has_fp8_st:
            return (_mv(st.indexer, li), _mv(st.indexer_fp8, li), _mv(st.indexer_scale, li), _mv(st.ring, li))
        return (_mv(st.indexer, li), _mv(st.ring, li))
    if pl is not None:
        if base == "indexer_kv" and has_fp8_pl:
            return (pl.indexer(li), pl.indexer_fp8(li), pl.indexer_scale(li))
        return (pl.indexer(li),)
    return ()


def _collect_desc_arrays(desc: Any, st: Any, li: int) -> List[Any]:
    arrs = list(desc.get_arrays(li))
    if st is not None:
        if desc.tag == TAG_QSA_KV:
            extras: Tuple[Any, ...] = (_mv(st.qsa_k, li), _mv(st.qsa_v, li))
        elif "indexer_fp8" in dir(st) and "indexer_scale" in dir(st):
            extras = (_mv(st.indexer, li), _mv(st.indexer_fp8, li), _mv(st.indexer_scale, li))
        else:
            extras = (_mv(st.indexer, li),)
        arrs.extend(ex for ex in extras if ex is not None and not any(ex is a for a in arrs))
    return arrs


def _native_layer_ids(cfg: Any, base: str) -> Tuple[int, ...]:
    if base == "linear":
        return tuple(int(l) for l in cfg.gdn_layers)
    if base in ("ple_conv_state", "ple_ngram_ctx"):
        return tuple(int(l) for l in cfg.ple_layers)
    return tuple(int(l) for l in cfg.full_attn_layers)


def _pick_native_arrays(st: Any, pl: Any, li: int, base: str) -> List[Any]:
    if base == "linear":
        raw: Tuple[Any, ...] = (_mv(st.gdn_recurrent, li), _mv(st.gdn_conv, li)) if st is not None else ((pl.recurrent(li), pl.conv(li)) if pl is not None else ())
    elif base in ("ple_conv_state", "ple_ngram_ctx"):
        raw = (_mv(st.ple_conv, li),) if st is not None else ((pl.ple_conv(li),) if pl is not None else ())
    else:
        raw = _pick_indexer_arrays(st, pl, li, base)
    return [a for a in raw if a is not None]


def kv_wire_layers(runner: Any, tag: Optional[str]) -> Dict[int, kv_pools.LayerReadyGroup]:
    if (wt := parse_native_tag(tag)) is not None:
        cfg, st, pl, base = runner.qwen38_config, runner._store, runner.pools, wt.base
        if base in _DRAFT_TAGS:
            face = runner._mtp_device_obj
            if face is None:
                return {0: kv_pools.LayerReadyGroup([])}
            with face._pool_lock:
                return {0: _SafeLayerReadyGroup(list(face._pools), TAG_DRAFT_KV, 0, lambda _li, _f=face: list(_f._pools), lock=face._pool_lock)}
        rs_lock, out_n = _lock_ctx(runner, "_rs_pool_lock"), {}
        is_idx = base not in ("linear", "ple_conv_state", "ple_ngram_ctx")
        pick_n, ltag = (lambda x: _pick_native_arrays(st, pl, x, base)), (TAG_INDEXER_K if is_idx else base)
        for li in _native_layer_ids(cfg, base):
            if is_idx:
                with pd_wire.get_layer_io_lock(TAG_INDEXER_K, li), rs_lock:
                    out_n[li] = _SafeLayerReadyGroup(pick_n(li), ltag, li, pick_n, lock=rs_lock)
            else:
                with rs_lock:
                    out_n[li] = _SafeLayerReadyGroup(pick_n(li), ltag, li, pick_n, lock=rs_lock)
        return out_n
    desc, _ = runner._pd_kv_wire_adapter().parse(tag)
    st, rs_lock, out = runner._store, _lock_ctx(runner, "_rs_pool_lock"), {}
    for li in (int(l) for l in desc.known_layers()):
        with pd_wire.get_layer_io_lock(desc.tag, li), rs_lock:
            out[li] = _SafeLayerReadyGroup(_collect_desc_arrays(desc, st, li), desc.tag, li, lambda x: _collect_desc_arrays(desc, st, x), lock=rs_lock)
    return out


def kv_wait_ready(runner: Any, layers: Optional[List[int]] = None, tag: Optional[str] = None) -> None:
    if (wt := parse_native_tag(tag)) is not None:
        cfg, st, pl, base = runner.qwen38_config, runner._store, runner.pools, wt.base
        if base in _DRAFT_TAGS:
            face = runner._mtp_device_obj
            if face is not None:
                with face._pool_lock:
                    kv_pools.LayerReadyGroup(list(face._pools)).block_until_ready()
            return
        nl = pd_wire.validate_layer_indices(layers, _native_layer_ids(cfg, base), base)
        with _lock_ctx(runner, "_rs_pool_lock"):
            for li in nl:
                kv_pools.LayerReadyGroup(_pick_native_arrays(st, pl, int(li), base)).block_until_ready()
        return
    if runner.pools is None:
        return
    desc, _ = runner._pd_kv_wire_adapter().parse(tag)
    nl, st = pd_wire.validate_layer_indices(layers, desc.known_layers(), desc.tag), runner._store
    with _lock_ctx(runner, "_rs_pool_lock"):
        for li in nl:
            kv_pools.LayerReadyGroup(_collect_desc_arrays(desc, st, int(li))).block_until_ready()


def _qwen38_dma_arrays_by_tag(runner: Any) -> Dict[str, Tuple[Dict[int, Tuple[Any, ...]], Any]]:
    st, pools, out = runner._store, runner.pools, {}
    rs_lk = _lock_ctx(runner, "_rs_pool_lock")
    if st is not None:
        has_fp8 = "indexer_fp8" in dir(st) and "indexer_scale" in dir(st) and bool(st.indexer_fp8)

        def _reg(tag: str, tbls: Tuple[Dict[int, Any], ...]) -> None:
            keys = sorted(tbls[0]) if tbls and tbls[0] else []
            if not keys:
                return

            def _set_tbl(li: int, arrs: Sequence[Any], _t: Tuple[Dict[int, Any], ...] = tbls) -> None:
                with rs_lk:
                    for i, tbl in enumerate(_t):
                        if i < len(arrs):
                            tbl[li] = arrs[i]

            out[tag] = ({int(li): tuple(t[li] for t in tbls) for li in keys if all(li in t for t in tbls)}, _set_tbl)

        _reg(TAG_QSA_KV, (st.qsa_k, st.qsa_v))
        _reg("indexer_kv", (st.indexer, st.indexer_fp8, st.indexer_scale) if has_fp8 else (st.indexer,))
    elif pools is not None:
        if "_kv" in dir(pools) and pools._kv:
            def _set_pool_kv(li: int, arrs: Sequence[Any]) -> None:
                with rs_lk:
                    pools.replace_kv(li, arrs[0], arrs[1])

            out[TAG_QSA_KV] = ({int(li): tuple(pools.kv(li)) for li in sorted(pools._kv)}, _set_pool_kv)
        if "_indexer" in dir(pools) and pools._indexer:
            def _set_pool_idx(li: int, arrs: Sequence[Any]) -> None:
                with rs_lk:
                    pools.replace_indexer(li, arrs[0])

            out["indexer_kv"] = ({int(li): (pools.indexer(li),) for li in sorted(pools._indexer)}, _set_pool_idx)
    mtp_obj = runner._mtp_device_obj if "_mtp_device_obj" in dir(runner) else None
    if mtp_obj is not None and "_pools" in dir(mtp_obj) and len(mtp_obj._pools) >= 3:
        dp = mtp_obj._pools
        dlk = mtp_obj._pool_lock if ("_pool_lock" in dir(mtp_obj) and mtp_obj._pool_lock is not None) else nullcontext()

        def _set_draft_kv(_li: int, arrs: Sequence[Any]) -> None:
            with dlk:
                dp[0], dp[1] = arrs[0], arrs[1]

        def _set_draft_idx(_li: int, arrs: Sequence[Any]) -> None:
            with dlk:
                dp[2] = arrs[0]

        draft_kv_entry = ({0: (dp[0], dp[1])}, _set_draft_kv)
        out["draft_kv"] = out["draft_qsa_kv"] = draft_kv_entry
        out["draft_indexer_kv"] = ({0: (dp[2],)}, _set_draft_idx)
    return out


def build_dma_pool_specs(runner: Any) -> Dict[str, Dict[int, Any]]:
    from rtp_llm.tpu.worker.runtime import jax_transfer_transport as jtt

    return {
        t: {int(li): jtt.DmaPoolEntry(arrs, setter=lambda new_a, _li=int(li), _s=s: _s(_li, new_a)) for li, arrs in m.items()}
        for t, (m, s) in _qwen38_dma_arrays_by_tag(runner).items()
        if m
    }


def build_dma_tag_contracts(runner: Any) -> Dict[str, Any]:
    from rtp_llm.tpu.worker.runtime import pd_dma_ops

    tp = int(runner.tp_size) if "tp_size" in dir(runner) else 1
    out = {
        t: pd_dma_ops.build_tag_contract(
            t,
            m,
            num_blocks=int(m[min(m)][0].shape[0]),
            page_size=(int(m[min(m)][0].shape[1]) if m[min(m)][0].ndim >= 4 else 1),
            tp_size=(1 if (t in _DRAFT_TAGS or t == "draft_qsa_kv") else tp),
            host_only=False,
        )
        for t, (m, _s) in _qwen38_dma_arrays_by_tag(runner).items()
        if m
    }
    for host_tag in ("linear", TAG_GDN_STATE, "ple_conv_state", "indexer_state", "ple_ngram_ctx", "indexer_rope_positions"):
        out[host_tag] = pd_dma_ops.build_tag_contract(
            host_tag, {}, num_blocks=0, page_size=1, tp_size=1, host_only=True, dma_eligible=False
        )
    return out


def prepare_dma_import(runner: Any, tag: str, blocks: Sequence[int], layers: Optional[Sequence[int]] = None) -> None:
    del blocks, layers
    if tag in (TAG_QSA_KV, "full", "default", TAG_INDEXER_K, "indexer_kv"):
        if "_prefill_spmd" in dir(runner) and runner._prefill_spmd is not None and "join_pending_commit" in dir(runner._prefill_spmd):
            runner._prefill_spmd.join_pending_commit()


def apply_dma_imported_blocks(
    runner: Any, tag: str, blocks: Sequence[int], layers: Optional[Sequence[int]] = None, phys_map: Optional[Mapping[int, int]] = None,
) -> None:
    del layers, phys_map
    if tag in (TAG_QSA_KV, "full", "default", TAG_INDEXER_K, "indexer_kv"):
        with _lock_ctx(runner, "_rs_pool_lock"):
            if "_store" in dir(runner) and runner._store is not None and "pools" in dir(runner) and runner.pools is not None:
                pools_store.sync_device_pools(runner.pools, runner._store)
    elif tag in (TAG_DRAFT_KV, "draft_qsa_kv") and "_mtp_device_obj" in dir(runner) and runner._mtp_device_obj is not None:
        if "_imported_pages" in dir(runner._mtp_device_obj):
            runner._mtp_device_obj._imported_pages.update(int(b) for b in blocks)


__all__ = [
    "_DRAFT_TAGS", "_MROPE_TAG_MAGIC", "_NATIVE_TAGS", "_STATE_TAGS", "apply_dma_imported_blocks",
    "build_dma_pool_specs", "build_dma_tag_contracts", "draft_wire_target",
    "kv_wait_ready", "kv_wire_layers", "kv_wire_read", "kv_wire_write", "opaque_spec",
    "parse_native_tag", "prepare_dma_import", "prewarm_row_slice_jits", "put_rows", "read_rows",
]
