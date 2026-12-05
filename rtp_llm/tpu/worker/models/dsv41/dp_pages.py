# -*- coding: utf-8 -*-
"""DeepSeek V4.1 stateless DP slot helpers, MXFP4 wire codecs, and 5-tag PD KV wire helpers."""
from __future__ import annotations

from collections import Counter
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.core.fixed_block_table import stateless_transport_coords
from rtp_llm.tpu.worker.quant import mxfp as q_mxfp
from rtp_llm.tpu.worker.runtime import aot_compile as aot, bf16_wire as bfw, pd_wire as pdw, spmd_mesh as sp
from rtp_llm.tpu.worker.runtime.async_spec_pipeline import PreEnqueueError
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .config import (
    ArraySpec,
    DsaCacheSet,
    HOST_CSA_STATE_ENTRIES,
    HOST_GLOBAL_KV_BYTES_PER_ENTRY,
    HOST_INDEXER_BYTES_PER_ENTRY,
    HOST_SWA_BYTES_PER_TOKEN,
    TAG_CSA_STATE,
    TAG_GLOBAL_KV1,
    TAG_GLOBAL_KV2,
    TAG_INDEXER,
    TAG_SWA,
    _SPMD_COMP_TAGS,
    _SPMD_SWA_TAGS,
    _mval,
    is_spmd_active,
)
from .spmd_plan import Dsv41SpmdPlan, Dsv41SpmdPools


def resolve_dsv41_dp_ranks(
    block_tables: Sequence[Sequence[int]], seq_lens: Optional[Sequence[int]], q_lens: Optional[Sequence[int]],
    page_size: int, kv_ranks: int, ppr: int,
) -> List[int]:
    return sp.resolve_dp_seq_ranks(
        block_tables, seq_lens, q_lens, page_size, kv_ranks, ppr,
        num_blocks=max(1, int(ppr)) * max(1, int(kv_ranks)), exc_type=PreEnqueueError,
    )


def pack_dp_rank_slots(
    ranks: Sequence[int], dp_size: int, min_total: int, *, unit: int = 1, max_per_rank: Optional[int] = None,
) -> Tuple[List[Tuple[int, int]], int, int]:
    dp = max(1, int(dp_size))
    cnts, locs = [0] * dp, []
    for r_raw in ranks:
        r = int(r_raw) % dp if dp > 1 else 0
        locs.append((r, cnts[r]))
        cnts[r] += 1
    max_c = max(cnts) if cnts else 0
    if max_per_rank is not None and max_c > int(max_per_rank):
        raise PreEnqueueError(f"DP rank overflow: max_per_rank={max_c} > cap={int(max_per_rank)}")
    per_r = max(1, max_c, -(-int(min_total) // max(1, dp * unit)))
    return locs, per_r, per_r * dp


def resolve_decode_bucket_tokens(n_tok: int, ranks: Optional[Sequence[int]], dp_size: int) -> int:
    n, dp_sz = max(1, int(n_tok)), max(1, int(dp_size))
    if dp_sz <= 1:
        return n
    if not ranks:
        return max(n, dp_sz)
    max_per_rank = max(Counter(int(r) % dp_sz for r in ranks).values())
    return max(n, max_per_rank * dp_sz)


def _pack_u16_bf16(arr: Any) -> Any:
    import numpy as np
    if str(arr.dtype) == "bfloat16":
        return np.ascontiguousarray(arr).view(np.uint16)
    return bfw.f32_to_bf16_u16(np.asarray(arr, dtype=np.float32))


def _unpack_u16_to_dtype(u16: Any, dtype_str: str) -> Any:
    import numpy as np
    if dtype_str == "bfloat16":
        return np.ascontiguousarray(u16, dtype=np.uint16)
    return bfw.bf16_u16_to_f32(np.asarray(u16, dtype=np.uint16))


def pack_mxfp4_rows(vals: Any, wire_b: int, group_sz: int) -> Any:
    import numpy as np
    f32 = np.asarray(vals, dtype=np.float32)
    n_blk, n_rows, dim = f32.shape
    if dim * 2 <= wire_b:
        out = np.zeros((n_blk, n_rows, wire_b), dtype=np.uint8)
        out[:, :, : dim * 2] = _pack_u16_bf16(vals).view(np.uint8).reshape(n_blk, n_rows, dim * 2)
        return out
    flat = f32.reshape(-1, dim)
    n_g = dim // group_sz
    grp = flat.reshape(-1, n_g, group_sz)
    amax = np.max(np.abs(grp), axis=-1, keepdims=True)
    sc_u8, _ = q_mxfp.encode_ue8m0_scale_host(amax[..., 0] / 6.0, dtype_max=1.0)
    sc_f = q_mxfp.e8m0_to_fp32_host_bits(sc_u8)[..., None]
    q = np.clip(grp / np.where(sc_f > 0, sc_f, 1.0), -6.0, 6.0)
    idx_map = np.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    sign = (q < 0).astype(np.uint8) << 3
    mag = np.argmin(np.abs(np.abs(q)[..., None] - idx_map), axis=-1).astype(np.uint8)
    codes = (sign | mag).reshape(-1, dim // 2, 2)
    packed = (codes[..., 0] & 0x0F) | ((codes[..., 1] & 0x0F) << 4)
    row = np.concatenate([packed, sc_u8], axis=-1).reshape(n_blk, n_rows, -1)
    if row.shape[-1] == wire_b:
        return row
    out = np.zeros((n_blk, n_rows, wire_b), dtype=np.uint8)
    w = min(wire_b, int(row.shape[-1]))
    out[:, :, :w] = row[:, :, :w]
    return out


def unpack_mxfp4_rows(raw_u8: Any, dim: int, group_sz: int, dtype_str: str) -> Any:
    import numpy as np
    n_blk, n_rows, wire_b = raw_u8.shape
    if dim * 2 <= wire_b:
        u16 = np.ascontiguousarray(raw_u8[:, :, : dim * 2]).view(np.uint16).reshape(n_blk, n_rows, dim)
        return _unpack_u16_to_dtype(u16, dtype_str)
    n_nib, n_g = dim // 2, dim // group_sz
    lut = np.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    flat = raw_u8.reshape(-1, wire_b)
    nib = flat[:, :n_nib]
    sc = q_mxfp.e8m0_to_fp32_host_bits(flat[:, n_nib : n_nib + n_g])[..., None]
    codes = np.stack([nib & 0x0F, (nib >> 4) & 0x0F], axis=-1).reshape(-1, n_g, group_sz)
    out = (lut[codes] * sc).reshape(n_blk, n_rows, dim)
    return _pack_u16_bf16(out) if dtype_str == "bfloat16" else out.astype(np.float32)


def pack_spmd_wire_entry(tag: str, arr_dtype: Any, sub: Any, bs: int, n_blk: int, *, csa_entries: int, swa_b: int, glob_b: int, idx_b: int) -> bytes:
    import numpy as np
    if tag == "indexer_kv":
        if int(sub.shape[1]) < bs:
            sub = np.pad(np.asarray(sub), [(0, 0), (0, bs - int(sub.shape[1])), (0, 0)])
        f32 = bfw.bf16_u16_to_f32(sub.view(np.uint16)) if str(arr_dtype) == "bfloat16" else sub
        return np.ascontiguousarray(pack_mxfp4_rows(f32, idx_b, 32)).tobytes()
    if tag in ("global_kv_2", "global_kv_1"):
        f32 = bfw.bf16_u16_to_f32(sub.view(np.uint16)) if str(arr_dtype) == "bfloat16" else sub
        return np.ascontiguousarray(pack_mxfp4_rows(f32, glob_b, 16)).tobytes()
    if tag == "swa_kv":
        f32 = bfw.bf16_u16_to_f32(sub.view(np.uint16)) if str(arr_dtype) == "bfloat16" else sub
        return np.ascontiguousarray(pack_mxfp4_rows(f32, swa_b, 64)).tobytes()
    out = np.zeros((n_blk, csa_entries * 4096), dtype=np.uint8)
    raw_b = np.ascontiguousarray(sub, dtype=np.float32).reshape(n_blk, -1).view(np.uint8)
    w = min(out.shape[1], int(raw_b.shape[1]))
    out[:, :w] = raw_b[:, :w]
    return out.tobytes()


def unpack_spmd_wire_entry(tag: str, seg: bytes, n_blk: int, rows: int, arr_shape: Tuple[int, ...], dtype_str: str, *, idx_b: int, glob_b: int, swa_b: int = 528) -> Any:
    import numpy as np
    if tag == "csa_state":
        flat_f32 = np.zeros((n_blk, int(np.prod(arr_shape[2:]))), dtype=np.float32)
        raw_u8 = np.frombuffer(seg, dtype=np.uint8).reshape(n_blk, -1)
        f32_in = np.ascontiguousarray(raw_u8[:, : (raw_u8.shape[1] // 4) * 4]).view(np.float32)
        w = min(flat_f32.shape[1], int(f32_in.shape[1]))
        flat_f32[:, :w] = f32_in[:, :w]
        return flat_f32.reshape((n_blk,) + tuple(int(d) for d in arr_shape[2:]))
    if tag == "swa_kv":
        wb, gsz = int(swa_b), 64
    elif tag == "indexer_kv":
        wb, gsz = int(idx_b), 32
    elif tag in ("global_kv_2", "global_kv_1"):
        wb, gsz = int(glob_b), 16
    else:
        raise ValueError(f"unsupported spmd wire tag {tag!r}")
    u8 = np.frombuffer(seg, dtype=np.uint8).reshape(n_blk, rows, wb)
    row_cap = int(arr_shape[2]) if len(arr_shape) >= 4 else int(arr_shape[1])
    return np.ascontiguousarray(unpack_mxfp4_rows(u8, int(arr_shape[-1]), gsz, dtype_str)[:, :row_cap, :])


def _spec_bb(spec: ArraySpec) -> int:
    return (1 if spec.dtype == "uint8" else 4) * math.prod(spec.shape[1:])


def _norm_tag(pools: DsaCacheSet, tag: Optional[str]) -> str:
    if tag is None:
        raise NotImplementedError("dsv41 multi-tag DsaCacheSet requires an explicit cache-group 'tag'")
    if type(tag) is not str or not tag.strip():
        raise TypeError(f"kv 'tag' must be a non-empty str, got {tag!r}")
    if (base := tag.strip().split("@", 1)[0].strip()) not in pools.tag_specs:
        raise KeyError(f"unknown dsv41 kv tag {base!r} (available: {pools.tags})")
    return base


def layer_block_nbytes(pools: DsaCacheSet, tag: str, layer: int) -> int:
    return sum(_spec_bb(s) for s in pools.arrays_of(_norm_tag(pools, tag), layer))


def _tag_blks_lyrs(pools: DsaCacheSet, blocks: List[int], layers: Optional[List[int]], tag: Optional[str]) -> Tuple[str, List[int], List[int]]:
    nt = _norm_tag(pools, tag)
    nb = pdw.validate_block_ids(blocks, pools.num_blocks(nt), "block")
    nl = list(pools.tag_spec(nt).layers) if layers is None else pdw.validate_layer_indices(layers, pools.tag_spec(nt).layers, nt)
    return nt, nb, nl


def read_blocks(pools: DsaCacheSet, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None, *, ssots: Optional[Mapping[str, Any]] = None) -> bytes:
    import numpy as np

    nt, nb, nl = _tag_blks_lyrs(pools, blocks, layers, tag)
    idx = np.asarray(nb, dtype=np.int32)
    ssot = ssots[nt] if (ssots is not None and nt in ssots) else None
    return b"".join(pdw.read_device_blocks(pools.array(nt, l, s.sub), idx, ssot=ssot) for l in nl for s in pools.arrays_of(nt, l))


def write_blocks(pools: DsaCacheSet, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None, *, ssots: Optional[Mapping[str, Any]] = None) -> int:
    import numpy as np

    if type(payload) not in (bytes, bytearray, memoryview):
        raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
    raw, (nt, nb, nl) = bytes(payload), _tag_blks_lyrs(pools, blocks, layers, tag)
    exp = len(nb) * sum(layer_block_nbytes(pools, nt, l) for l in nl)
    if len(raw) != exp:
        raise ValueError(f"payload size mismatch (tag {nt!r}): got {len(raw)}, expected {exp}")
    idx, off = np.asarray(nb, dtype=np.int32), 0
    ssot = ssots[nt] if (ssots is not None and nt in ssots) else None
    for l in nl:
        for s in pools.arrays_of(nt, l):
            seg = len(nb) * _spec_bb(s)
            pools.replace_array(nt, l, s.sub, pdw.write_device_blocks(pools.array(nt, l, s.sub), idx, raw[off : off + seg], s.shape[1:], ssot=ssot))
            off += seg
    return exp


def kv_layers(pools: DsaCacheSet, tag: Optional[str] = None) -> Dict[Any, pdw.LayerReadyGroup]:
    if tag is None:
        return {t: pdw.LayerReadyGroup([pools._arrays[s.key] for s in pools.tag_spec(t).arrays if s.key in pools._arrays]) for t in pools.tags}
    nt = _norm_tag(pools, tag)
    return pdw.layer_ready_groups({int(l): [pools.array(nt, int(l), s.sub) for s in pools.arrays_of(nt, int(l))] for l in pools.tag_spec(nt).layers})


def _active_spmd(runner: Any, tag: Optional[str]) -> Optional[Tuple[Dsv41SpmdPlan, str]]:
    plan = runner._spmd_plan
    if plan is None or plan.spmd_pools is None:
        if bool(_mval(runner.config, "dry_run", False)) and not runner._weights_ready:
            return None
        if runner._weights_ready or runner._extract_weights() is not None or is_spmd_active(runner.config):
            runner._ensure_ready()
            plan = runner._spmd_plan
        if plan is None or plan.spmd_pools is None:
            if bool(_mval(runner.config, "dry_run", False)):
                return None
            raise RuntimeError("dsv41 SPMD KV pools not initialized; refusing fallback to DsaCacheSet")
    if tag is None:
        return plan, TAG_SWA
    if type(tag) is not str or not tag.strip():
        raise TypeError(f"kv 'tag' must be a non-empty str, got {tag!r}")
    base = tag.strip().split("@", 1)[0].strip().lower()
    if base in _SPMD_SWA_TAGS:
        return plan, TAG_SWA
    if base in _SPMD_COMP_TAGS:
        return plan, base
    raise KeyError(f"unknown dsv41 spmd kv tag {base!r}")


def _spmd_tag_entries(plan: Dsv41SpmdPlan, tag: str, layers: Optional[List[int]]) -> List[Tuple[int, str, int]]:
    if tag == TAG_SWA:
        known = list(plan.layer_ids)
        pos = {l: i for i, l in enumerate(known)}
        sel = known if layers is None else pdw.validate_layer_indices(layers, known, "spmd")
        return [(l, k, pos[l]) for l in sel for k in ("k", "v")]
    gm, gp = plan.global_meta, (None if plan.spmd_pools is None else plan.spmd_pools.global_pools)
    if gm is None or gp is None:
        raise NotImplementedError(f"active dsv41 SPMD plan has no compressed pools for tag {tag!r}")
    r2, r1 = [int(l) for l in gm.r2_comp_lids], [int(l) for l in gm.r1_comp_lids]
    if tag == TAG_GLOBAL_KV2:
        raw = [(l, "g0", i) for i, l in enumerate(r2)]
    elif tag == TAG_GLOBAL_KV1:
        raw = [(l, "g1", i) for i, l in enumerate(r1)]
    elif tag == TAG_CSA_STATE:
        raw = [(l, "g4", i) for i, l in enumerate(r2)]
    else:
        raw = sorted([(l, "g2", i) for i, l in enumerate(r2)] + [(l, "g3", i) for i, l in enumerate(r1)])
    by_l = {l: (pk, li) for l, pk, li in raw}
    sel = [l for l, _, _ in raw] if layers is None else pdw.validate_layer_indices(layers, by_l.keys(), tag)
    return [(l, by_l[l][0], by_l[l][1]) for l in sel]


def _spmd_arr(pools: Dsv41SpmdPools, pk: str, li: int, val: Any = None) -> Any:
    if pk == "k":
        lst = pools.k
    elif pk == "v":
        lst = pools.v
    else:
        assert pools.global_pools is not None
        lst = pools.global_pools[int(pk[1:])]
    if val is None:
        return lst[li]
    lst[li] = val


def _spmd_locs(plan: Dsv41SpmdPlan, pools: Dsv41SpmdPools, blocks: Sequence[int]) -> Tuple[List[int], List[int]]:
    ppr, kvr = int(pools.blocks_per_rank), int(pools.kv_ranks)
    nb = pdw.validate_block_ids(blocks, ppr * kvr, "spmd block")
    coords = (
        plan.ssot.resolve_transport_coords(nb)
        if plan.ssot is not None
        else stateless_transport_coords(TAG_SWA, nb, num_blocks=ppr * kvr, kv_ranks=kvr, blocks_per_rank=ppr)
    )
    return [int(x) for x in coords.rank_indices], [int(x) for x in coords.local_slots]


def _spmd_target(arr: Any) -> Tuple[Any, Any, Any]:
    sh = pdw.arr_sharding(arr)
    mesh = pdw.sharding_mesh(sh)
    return sh, mesh, (sp.make_sharding(mesh, ()) if mesh is not None else (sh or pdw.arr_device(arr)))


def _spmd_read(plan: Dsv41SpmdPlan, blocks: List[int], layers: Optional[List[int]], tag: str) -> bytes:
    import numpy as np

    jax, lax, jnp = sbind.require_worker_jax()
    pools = plan.spmd_pools
    assert pools is not None
    (ri, pi), bs, parts = _spmd_locs(plan, pools, blocks), int(pools.block_size), []
    r_np, p_np = np.asarray(ri, np.int32), np.asarray(pi, np.int32)
    entries = _spmd_tag_entries(plan, tag, layers)
    if tag == TAG_SWA:
        for i in range(0, len(entries), 2):
            ak, av = _spmd_arr(pools, entries[i][1], entries[i][2]), _spmd_arr(pools, entries[i + 1][1], entries[i + 1][2])
            _, _, tgt = _spmd_target(ak)
            rj, pj = (jax.device_put(r_np, tgt), jax.device_put(p_np, tgt)) if tgt is not None else (r_np, p_np)
            k_h = jax.device_get(lax.bitcast_convert_type(ak[rj, pj], jnp.uint16) if ak.dtype == jnp.bfloat16 else ak[rj, pj])
            v_h = jax.device_get(lax.bitcast_convert_type(av[rj, pj], jnp.uint16) if av.dtype == jnp.bfloat16 else av[rj, pj])
            kv_h = np.concatenate([bfw.bf16_u16_to_f32(k_h) if ak.dtype == jnp.bfloat16 else k_h, bfw.bf16_u16_to_f32(v_h) if av.dtype == jnp.bfloat16 else v_h], axis=-1)
            parts.append(np.ascontiguousarray(pack_mxfp4_rows(kv_h, HOST_SWA_BYTES_PER_TOKEN, 64)).tobytes())
        return b"".join(parts)
    for _, pk, li in entries:
        arr = _spmd_arr(pools, pk, li)
        _, _, tgt = _spmd_target(arr)
        sub = jax.device_get(arr[jax.device_put(r_np, tgt) if tgt is not None else r_np, jax.device_put(p_np, tgt) if tgt is not None else p_np])
        parts.append(pack_spmd_wire_entry(tag, arr.dtype, sub, bs, len(ri), csa_entries=HOST_CSA_STATE_ENTRIES, swa_b=HOST_SWA_BYTES_PER_TOKEN, glob_b=HOST_GLOBAL_KV_BYTES_PER_ENTRY, idx_b=HOST_INDEXER_BYTES_PER_ENTRY))
    return b"".join(parts)


def _spmd_write(plan: Dsv41SpmdPlan, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: str) -> int:
    import numpy as np

    if type(payload) not in (bytes, bytearray, memoryview):
        raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
    jax, lax, jnp = sbind.require_worker_jax()
    pools, raw = plan.spmd_pools, bytes(payload)
    assert pools is not None
    ri, pi = _spmd_locs(plan, pools, blocks)
    r_np, p_np, bs = np.asarray(ri, np.int32), np.asarray(pi, np.int32), int(pools.block_size)
    entries = _spmd_tag_entries(plan, tag, layers)
    if tag == TAG_SWA:
        seg_b = len(ri) * bs * HOST_SWA_BYTES_PER_TOKEN
        exp = (len(entries) // 2) * seg_b
        if len(raw) != exp:
            raise ValueError(f"spmd payload size (tag {tag!r}) {len(raw)} != expected {exp}")
        off = 0
        for i in range(0, len(entries), 2):
            _, pk_k, li_k = entries[i]
            _, pk_v, li_v = entries[i + 1]
            ak, av = _spmd_arr(pools, pk_k, li_k), _spmd_arr(pools, pk_v, li_v)
            hd = int(ak.shape[-1])
            u8 = np.frombuffer(raw[off : off + seg_b], dtype=np.uint8).reshape(len(ri), bs, HOST_SWA_BYTES_PER_TOKEN)
            off += seg_b
            dec = unpack_mxfp4_rows(u8, 2 * hd, 64, str(ak.dtype))
            for arr, pk, li, sl in ((ak, pk_k, li_k, dec[:, :, :hd]), (av, pk_v, li_v, dec[:, :, hd:])):
                sh, mesh, tgt = _spmd_target(arr)
                t = lax.bitcast_convert_type(jax.device_put(np.ascontiguousarray(sl), tgt), jnp.bfloat16) if arr.dtype == jnp.bfloat16 else jax.device_put(np.ascontiguousarray(sl), tgt)
                rj, pj = jax.device_put(r_np, tgt), jax.device_put(p_np, tgt)
                upd = aot.step_jit(jax, donate_argnums=(0,), out_shardings=sh)(lambda a, r_i, p_i, v: a.at[r_i, p_i].set(v))(arr, rj, pj, t) if mesh is not None else arr.at[rj, pj].set(t)
                _spmd_arr(pools, pk, li, upd)
        return exp
    segs = []
    for _, pk, li in entries:
        arr = _spmd_arr(pools, pk, li)
        rows = bs if tag == TAG_INDEXER else int(arr.shape[2])
        wb = HOST_INDEXER_BYTES_PER_ENTRY if tag == TAG_INDEXER else (HOST_GLOBAL_KV_BYTES_PER_ENTRY if tag in (TAG_GLOBAL_KV2, TAG_GLOBAL_KV1) else HOST_CSA_STATE_ENTRIES * 4096)
        segs.append((pk, li, rows, len(ri) * (wb if tag == TAG_CSA_STATE else rows * wb)))
    exp = sum(s[3] for s in segs)
    if len(raw) != exp:
        raise ValueError(f"spmd payload size (tag {tag!r}) {len(raw)} != expected {exp}")
    off = 0
    for pk, li, rows, sl in segs:
        arr, seg = _spmd_arr(pools, pk, li), raw[off : off + sl]
        off += sl
        sh, mesh, tgt = _spmd_target(arr)
        dec = unpack_spmd_wire_entry(tag, seg, len(ri), rows, tuple(map(int, arr.shape)), str(arr.dtype), idx_b=HOST_INDEXER_BYTES_PER_ENTRY, glob_b=HOST_GLOBAL_KV_BYTES_PER_ENTRY)
        t = lax.bitcast_convert_type(jax.device_put(dec, tgt), jnp.bfloat16) if arr.dtype == jnp.bfloat16 else jax.device_put(dec, tgt)
        rj, pj = jax.device_put(r_np, tgt), jax.device_put(p_np, tgt)
        upd = aot.step_jit(jax, donate_argnums=(0,), out_shardings=sh)(lambda a, r_i, p_i, v: a.at[r_i, p_i].set(v))(arr, rj, pj, t) if mesh is not None else arr.at[rj, pj].set(t)
        _spmd_arr(pools, pk, li, upd)
    return exp


def runner_kv_read(runner: Any, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None) -> bytes:
    if (act := _active_spmd(runner, tag)) is not None:
        return _spmd_read(act[0], blocks, layers, act[1])
    return read_blocks(runner.pools, blocks, layers, tag, ssots=runner._ssots)


def runner_kv_write(runner: Any, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None) -> int:
    if (act := _active_spmd(runner, tag)) is not None:
        return _spmd_write(act[0], blocks, layers, payload, act[1])
    return write_blocks(runner.pools, blocks, layers, payload, tag, ssots=runner._ssots)


def runner_kv_layers(runner: Any, tag: Optional[str] = None) -> Dict[Any, pdw.LayerReadyGroup]:
    if (act := _active_spmd(runner, tag)) is None:
        return kv_layers(runner.pools, tag)
    plan, nt = act
    pools = plan.spmd_pools
    assert pools is not None
    if tag is None:
        out = {TAG_SWA: pdw.LayerReadyGroup(list(pools.k) + list(pools.v))}
        if pools.global_pools is not None:
            for t in _SPMD_COMP_TAGS:
                out[t] = pdw.LayerReadyGroup([_spmd_arr(pools, pk, li) for _, pk, li in _spmd_tag_entries(plan, t, None)])
        return out
    by_l: Dict[int, List[Any]] = {}
    for l, pk, li in _spmd_tag_entries(plan, nt, None):
        by_l.setdefault(l, []).append(_spmd_arr(pools, pk, li))
    return pdw.layer_ready_groups(by_l)


class Dsv41PdKvWireMixin(pdw.PdKvWireMixinBase):
    _spmd_plan: Any = None

    def _kv_wire_read(self, blocks: List[int], layers: Optional[List[int]], tag: Optional[str]) -> bytes:
        return runner_kv_read(self, blocks, layers, tag=tag)

    def _kv_wire_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str]) -> int:
        return runner_kv_write(self, blocks, layers, payload, tag=tag)

    def _kv_wire_layers(self, tag: Optional[str]) -> Dict[Any, pdw.LayerReadyGroup]:
        return runner_kv_layers(self, tag=tag)
