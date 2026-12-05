# -*- coding: utf-8 -*-
"""Host-to-device metadata buffer packing and on-device sharded unpacking for Qwen3.8 prefill."""
from __future__ import annotations

from typing import Any, Mapping, NamedTuple, Tuple


class MetaField(NamedTuple):
    """Contiguous slice in the packed int32 metadata buffer."""

    name: str
    offset: int
    length: int


class MetaPackLayout(NamedTuple):
    """Fixed schema mapping per-(t_pad, s_max, p_max) prefill host metadata to one int32 buffer."""

    t_pad: int
    s_max: int
    p_max: int
    fields: Tuple[MetaField, ...]
    total: int


class MetaViews(NamedTuple):
    """Device tensor views unpacked inside JIT matching prefill embed/group inputs."""

    ids: Any
    ids_all: Any
    pos: Any
    rp_t3: Any
    seq_ids: Any
    valid: Any
    seq_start: Any
    mm_mask: Any
    pos_all: Any
    seq_all: Any
    val_all: Any
    rp_all_t3: Any
    sts_all: Any
    pt_arr: Any
    kv_lens: Any
    ob0_arr: Any
    c_scal: Any
    tr_i32: Any
    slots_arr: Any
    lt_arr: Any


def build_meta_layout(t_pad: int, s_max: int, p_max: int) -> MetaPackLayout:
    """Build deterministic int32 metadata buffer layout for ``(t_pad, s_max, p_max)``."""
    tp, sm, pm = int(t_pad), int(s_max), int(p_max)
    if tp <= 0 or sm <= 0 or pm <= 0:
        raise ValueError(f"Expected positive (t_pad, s_max, p_max), got {(tp, sm, pm)}")
    specs = (
        ("ids", tp),
        ("pos", tp),
        ("rp_t3", 3 * tp),
        ("seq_ids", tp),
        ("valid", tp),
        ("seq_start", tp),
        ("mm_mask", tp),
        ("pt_arr", sm * pm),
        ("kv_lens", sm),
        ("ob0_arr", 3),
        ("c_scal", 3),
        ("tr_i32", 1),
        ("slots_arr", sm),
        ("lt_arr", sm),
    )
    fields = []
    off = 0
    for name, ln in specs:
        fields.append(MetaField(name=name, offset=off, length=int(ln)))
        off += int(ln)
    return MetaPackLayout(t_pad=tp, s_max=sm, p_max=pm, fields=tuple(fields), total=off)


def pack_meta_host(np: Any, lay: MetaPackLayout, arrays: Mapping[str, Any]) -> Any:
    """Pack host prefill integer/bool metadata arrays into one contiguous ``int32[total]`` vector."""
    buf = np.zeros((int(lay.total),), dtype=np.int32)
    for f in lay.fields:
        if f.name == "mm_mask" and "mm_mask" not in arrays:
            continue
        raw = arrays[f.name]
        flat = np.asarray(raw, dtype=np.int32).reshape(-1)
        if flat.shape[0] != int(f.length):
            raise ValueError(f"Meta field {f.name!r} expected length {f.length}, got {flat.shape[0]}")
        buf[f.offset : f.offset + f.length] = flat
    return buf


def _field_map(lay: MetaPackLayout) -> Mapping[str, MetaField]:
    return {f.name: f for f in lay.fields}


def unpack_meta_device(
    jnp: Any,
    lax: Any,
    lay: MetaPackLayout,
    packed: Any,
    *,
    rank: Any,
    t_loc: int,
) -> MetaViews:
    """Unpack ``packed`` int32 vector inside JIT, slicing local token shards when ``t_loc < t_pad``."""
    fmap = _field_map(lay)
    tp, sm, pm = int(lay.t_pad), int(lay.s_max), int(lay.p_max)
    tl = int(t_loc)
    sharded = tl < tp
    tok_off = lax.convert_element_type(rank, jnp.int32) * jnp.int32(tl)

    def _vec(name: str) -> Any:
        f = fmap[name]
        return lax.dynamic_slice(packed, (f.offset,), (f.length,))

    def _slice_tok(arr: Any) -> Any:
        if not sharded:
            return arr
        return lax.dynamic_slice(arr, (tok_off,), (tl,))

    ids_all = _vec("ids").astype(jnp.int32)
    pos_all = _vec("pos").astype(jnp.int32)
    rp_all = _vec("rp_t3").astype(jnp.int32).reshape(tp, 3)
    seq_all = _vec("seq_ids").astype(jnp.int32)
    val_all = _vec("valid") != jnp.int32(0)
    sts_all = _vec("seq_start") != jnp.int32(0)
    mm_all = _vec("mm_mask") != jnp.int32(0)

    rp_loc = lax.dynamic_slice(rp_all, (tok_off, 0), (tl, 3)) if sharded else rp_all
    return MetaViews(
        ids=_slice_tok(ids_all),
        ids_all=ids_all,
        pos=_slice_tok(pos_all),
        rp_t3=rp_loc,
        seq_ids=_slice_tok(seq_all),
        valid=_slice_tok(val_all),
        seq_start=_slice_tok(sts_all),
        mm_mask=_slice_tok(mm_all),
        pos_all=pos_all,
        seq_all=seq_all,
        val_all=val_all,
        rp_all_t3=rp_all,
        sts_all=sts_all,
        pt_arr=_vec("pt_arr").astype(jnp.int32).reshape(sm, pm),
        kv_lens=_vec("kv_lens").astype(jnp.int32),
        ob0_arr=_vec("ob0_arr").astype(jnp.int32),
        c_scal=_vec("c_scal").astype(jnp.int32),
        tr_i32=_vec("tr_i32")[0].astype(jnp.int32),
        slots_arr=_vec("slots_arr").astype(jnp.int32),
        lt_arr=_vec("lt_arr").astype(jnp.int32),
    )


__all__ = [
    "MetaField",
    "MetaPackLayout",
    "MetaViews",
    "build_meta_layout",
    "pack_meta_host",
    "unpack_meta_device",
]
