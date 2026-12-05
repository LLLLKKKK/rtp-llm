# -*- coding: utf-8 -*-
"""Fused TPU Pallas HyperConnection kernels for Qwen3.8 prefill/decode."""
from __future__ import annotations

from typing import Any, NamedTuple, Tuple


class HcWeights(NamedTuple):
    """HyperConnection layer weights consumed by fused HC pre-mix."""

    hc_norm: Any
    down_inject: Any
    mix_down: Any
    block_inject: Any
    mix_up: Any


def _align_up(val: int, align: int) -> int:
    return ((int(val) + align - 1) // align) * align


def _pick_row_tile(t_len: int) -> int:
    for bt in (64, 32, 16, 8):
        if t_len >= bt and t_len % bt == 0:
            return bt
    return 8


def _hc_grouped_norm_pallas(h: Any, scale: Any, *, hidden: int, hc_count: int, eps: float, interpret: bool) -> Any:
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    t_len, flat_dim = int(h.shape[0]), int(h.shape[1])
    if flat_dim != int(hc_count) * int(hidden):
        raise ValueError(f"Expected h.shape[1]={hc_count * hidden}, got {flat_dim}")
    t_pad = _align_up(max(1, t_len), 8)
    bt = _pick_row_tile(t_pad)
    h_pad = _align_up(int(hidden), 128)
    bt_rows = bt * int(hc_count)
    h_2d = jnp.asarray(h, jnp.float32).reshape(t_len, int(hc_count), int(hidden))
    scale_2d = jnp.asarray(scale, jnp.float32).reshape(int(hc_count), int(hidden))
    if t_pad != t_len:
        h_2d = jnp.pad(h_2d, ((0, t_pad - t_len), (0, 0), (0, 0)))
    h_flat = h_2d.reshape(t_pad * int(hc_count), int(hidden))
    if h_pad != int(hidden):
        h_flat = jnp.pad(h_flat, ((0, 0), (0, h_pad - int(hidden))))
        scale_in = jnp.pad(scale_2d, ((0, 0), (0, h_pad - int(hidden))))
    else:
        scale_in = scale_2d
    scale_flat = jnp.broadcast_to(scale_in[None, :, :], (t_pad, int(hc_count), h_pad)).reshape(t_pad * int(hc_count), h_pad)
    h_dim_f = float(hidden)
    eps_f = float(eps)
    exact_w = (h_pad == int(hidden))

    def _kernel(x_ref: Any, s_ref: Any, out_ref: Any) -> None:
        x_f = jnp.asarray(x_ref[...], jnp.float32)
        s_f = jnp.asarray(s_ref[...], jnp.float32)
        if exact_w:
            ms = jnp.mean(jnp.square(x_f), axis=1, keepdims=True)
        else:
            ms = jnp.sum(jnp.square(x_f), axis=1, keepdims=True) / jnp.float32(h_dim_f)
        rsq = lax.rsqrt(ms + jnp.float32(eps_f))
        out_ref[...] = (x_f * rsq) * (jnp.float32(1.0) + s_f)

    out_flat = pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bt_rows, h_pad), lambda bi: (bi, 0)),
                pl.BlockSpec((bt_rows, h_pad), lambda bi: (bi, 0)),
            ],
            out_specs=pl.BlockSpec((bt_rows, h_pad), lambda bi: (bi, 0)),
            grid=((t_pad * int(hc_count)) // bt_rows,),
        ),
        out_shape=jax.ShapeDtypeStruct((t_pad * int(hc_count), h_pad), jnp.float32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",), disable_bounds_checks=True),
        interpret=interpret,
        name="qwen38_hc_grouped_norm",
    )(h_flat, scale_flat)
    return out_flat[:, : int(hidden)].reshape(t_pad, flat_dim)[:t_len]


def _hc_mix_reduce_pallas(normed: Any, up_logits: Any, *, hidden: int, hc_count: int, interpret: bool) -> Any:
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    t_len, flat_dim = int(normed.shape[0]), int(normed.shape[1])
    t_pad = _align_up(max(1, t_len), 8)
    bt = _pick_row_tile(t_pad)
    hc_i, hid_i = int(hc_count), int(hidden)
    n_in = jnp.asarray(normed, jnp.float32)
    u_in = jnp.asarray(up_logits, jnp.float32)
    if t_pad != t_len:
        n_in = jnp.pad(n_in, ((0, t_pad - t_len), (0, 0)))
        u_in = jnp.pad(u_in, ((0, t_pad - t_len), (0, 0)))
    h_pad = _align_up(hid_i, 128)
    pad_tail = _align_up(flat_dim, 128)
    use_flat_tiling = (hid_i % 128 == 0)
    if not use_flat_tiling:
        # Reshape per stream so each (bt * hc, h_pad) block fits TPU/interpret alignment.
        n_block = jnp.pad(n_in.reshape(t_pad, hc_i, hid_i), ((0, 0), (0, 0), (0, h_pad - hid_i)))
        u_block = jnp.pad(u_in.reshape(t_pad, hc_i, hid_i), ((0, 0), (0, 0), (0, h_pad - hid_i)))
        inv_hc = 1.0 / float(hc_i)

        def _kernel_small(n_ref: Any, u_ref: Any, o_ref: Any) -> None:
            n_f = jnp.asarray(n_ref[...], jnp.float32).reshape(bt, hc_i, h_pad)
            u_f = jnp.asarray(u_ref[...], jnp.float32).reshape(bt, hc_i, h_pad)
            w_up = jnp.float32(1.0) / (jnp.float32(1.0) + jnp.exp(-u_f))
            o_ref[...] = jnp.sum(w_up * n_f, axis=1) * jnp.float32(inv_hc)

        out = pl.pallas_call(
            _kernel_small,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=[
                    pl.BlockSpec((bt * hc_i, h_pad), lambda bi: (bi, 0)),
                    pl.BlockSpec((bt * hc_i, h_pad), lambda bi: (bi, 0)),
                ],
                out_specs=pl.BlockSpec((bt, h_pad), lambda bi: (bi, 0)),
                grid=(t_pad // bt,),
            ),
            out_shape=jax.ShapeDtypeStruct((t_pad, h_pad), jnp.float32),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",), disable_bounds_checks=True),
            interpret=interpret,
            name="qwen38_hc_mix_reduce_small",
        )(n_block.reshape(t_pad * hc_i, h_pad), u_block.reshape(t_pad * hc_i, h_pad))
        return out[:t_len, :hid_i]

    inv_hc = 1.0 / float(hc_i)
    n_2d = jnp.pad(n_in, ((0, 0), (0, pad_tail - flat_dim))) if pad_tail != flat_dim else n_in
    u_2d = jnp.pad(u_in, ((0, 0), (0, pad_tail - flat_dim))) if pad_tail != flat_dim else u_in

    def _kernel_wide(n_ref: Any, u_ref: Any, o_ref: Any) -> None:
        n_f = jnp.asarray(n_ref[...], jnp.float32)
        u_f = jnp.asarray(u_ref[...], jnp.float32)
        w_up = jnp.float32(1.0) / (jnp.float32(1.0) + jnp.exp(-u_f))
        prod = w_up * n_f
        slices = [prod[:, c * hid_i : (c + 1) * hid_i] for c in range(hc_i)]
        o_ref[...] = jnp.mean(jnp.stack(slices, axis=1), axis=1)

    out_wide = pl.pallas_call(
        _kernel_wide,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bt, pad_tail), lambda bi: (bi, 0)),
                pl.BlockSpec((bt, pad_tail), lambda bi: (bi, 0)),
            ],
            out_specs=pl.BlockSpec((bt, hid_i), lambda bi: (bi, 0)),
            grid=(t_pad // bt,),
        ),
        out_shape=jax.ShapeDtypeStruct((t_pad, hid_i), jnp.float32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",), disable_bounds_checks=True),
        interpret=interpret,
        name="qwen38_hc_mix_reduce",
    )(n_2d, u_2d)
    return out_wide[:t_len]


def hc_before_fused(
    h: Any,
    w: HcWeights,
    *,
    hidden: int,
    hc_count: int,
    eps: float = 1e-6,
    interpret: bool = False,
) -> Tuple[Any, Any]:
    """Fused Qwen3.8 HyperConnection pre-block mixing matching ``hc_before_bf16``."""
    import jax.numpy as jnp
    from jax import lax

    f32 = jnp.float32
    normed = _hc_grouped_norm_pallas(h, w.hc_norm, hidden=hidden, hc_count=hc_count, eps=eps, interpret=interpret)

    def _dot_bf16(x: Any, mat: Any) -> Any:
        mat_arr = jnp.asarray(mat)
        dt = jnp.bfloat16 if mat_arr.dtype != f32 else f32
        return lax.dot_general(
            jnp.asarray(x, dt),
            jnp.asarray(mat_arr, dt),
            (((x.ndim - 1,), (1,)), ((), ())),
            preferred_element_type=f32,
        )

    down_inject = w.down_inject
    if down_inject is not None:
        d_down = int(w.mix_down.shape[0]) if w.mix_down is not None else (int(down_inject.shape[0]) - int(hc_count))
        d_inj = int(w.block_inject.shape[0]) if w.block_inject is not None else int(hc_count)
        merged = _dot_bf16(normed, down_inject)
        down_out = merged[..., :d_down]
        inj_raw = merged[..., d_down : d_down + d_inj]
    else:
        down_out = _dot_bf16(normed, w.mix_down)
        inj_raw = _dot_bf16(normed, w.block_inject)

    hc_f = f32(hc_count)
    w_down = down_out / hc_f
    w_down = w_down * (f32(1.0) / (f32(1.0) + jnp.exp(-w_down)))
    up_logits = _dot_bf16(w_down, w.mix_up)
    mixed = _hc_mix_reduce_pallas(normed, up_logits, hidden=hidden, hc_count=hc_count, interpret=interpret)
    inject = f32(2.0) / (f32(1.0) + jnp.exp(-(inj_raw / hc_f)))
    return mixed, inject


def hc_combine_fused(
    h: Any,
    block_out: Any,
    inject: Any,
    *,
    interpret: bool = False,
) -> Any:
    """Fused Qwen3.8 HyperConnection residual injection with in-out alias on ``h``."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    f32 = jnp.float32
    t_len, flat_dim = int(h.shape[0]), int(h.shape[1])
    hc_i = int(inject.shape[1])
    hid_i = flat_dim // hc_i
    if hc_i * hid_i != flat_dim:
        raise ValueError(f"h.shape[1]={flat_dim} not divisible by inject.shape[1]={hc_i}")
    can_alias_direct = (t_len >= 8) and (t_len % 8 == 0) and (flat_dim % 128 == 0) and (
        hid_i % 128 == 0 or interpret
    )
    if can_alias_direct:
        bt = _pick_row_tile(t_len)
        inj_pad_cols = _align_up(hc_i, 128)
        inj_2d = jnp.pad(jnp.asarray(inject, f32), ((0, 0), (0, inj_pad_cols - hc_i))) if inj_pad_cols != hc_i else jnp.asarray(inject, f32)
        blk_in = jnp.asarray(block_out, f32)
        blk_pad_cols = _align_up(hid_i, 128)
        if blk_pad_cols != hid_i:
            blk_in = jnp.pad(blk_in, ((0, 0), (0, blk_pad_cols - hid_i)))

        def _combine_kernel(h_ref: Any, blk_ref: Any, inj_ref: Any, out_ref: Any) -> None:
            hv = jnp.asarray(h_ref[...], f32)
            bv = jnp.asarray(blk_ref[...], f32)[:, :hid_i]
            iv = jnp.asarray(inj_ref[...], f32)[:, :hc_i]
            upd_chunks = [bv * iv[:, c : c + 1] for c in range(hc_i)]
            upd = upd_chunks[0] if hc_i == 1 else jnp.concatenate(upd_chunks, axis=1)
            out_ref[...] = hv + upd

        h_f32 = jnp.asarray(h, f32)
        return pl.pallas_call(
            _combine_kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=[
                    pl.BlockSpec((bt, flat_dim), lambda bi: (bi, 0)),
                    pl.BlockSpec((bt, blk_pad_cols), lambda bi: (bi, 0)),
                    pl.BlockSpec((bt, inj_pad_cols), lambda bi: (bi, 0)),
                ],
                out_specs=pl.BlockSpec((bt, flat_dim), lambda bi: (bi, 0)),
                grid=(t_len // bt,),
            ),
            out_shape=jax.ShapeDtypeStruct((t_len, flat_dim), f32),
            input_output_aliases={0: 0},
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",), disable_bounds_checks=True),
            interpret=interpret,
            name="qwen38_hc_combine",
        )(h_f32, blk_in, inj_2d)

    # Padded/small fallback preserving exact numerics when unaligned dimensions are passed.
    t_pad = _align_up(max(1, t_len), 8)
    bt = _pick_row_tile(t_pad)
    hid_pad = _align_up(hid_i, 128)
    flat_pad = hc_i * hid_pad
    h_3d = jnp.asarray(h, f32).reshape(t_len, hc_i, hid_i)
    h_p = jnp.pad(h_3d, ((0, t_pad - t_len), (0, 0), (0, hid_pad - hid_i))).reshape(t_pad, flat_pad)
    blk_p = jnp.pad(jnp.asarray(block_out, f32), ((0, t_pad - t_len), (0, hid_pad - hid_i)))
    inj_pad_cols = _align_up(hc_i, 128)
    inj_p = jnp.pad(jnp.asarray(inject, f32), ((0, t_pad - t_len), (0, inj_pad_cols - hc_i)))

    def _combine_padded_kernel(h_ref: Any, blk_ref: Any, inj_ref: Any, out_ref: Any) -> None:
        hv = jnp.asarray(h_ref[...], f32)
        bv = jnp.asarray(blk_ref[...], f32)
        iv = jnp.asarray(inj_ref[...], f32)[:, :hc_i]
        upd_chunks = [bv * iv[:, c : c + 1] for c in range(hc_i)]
        upd = upd_chunks[0] if hc_i == 1 else jnp.concatenate(upd_chunks, axis=1)
        out_ref[...] = hv + upd

    out_p = pl.pallas_call(
        _combine_padded_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bt, flat_pad), lambda bi: (bi, 0)),
                pl.BlockSpec((bt, hid_pad), lambda bi: (bi, 0)),
                pl.BlockSpec((bt, inj_pad_cols), lambda bi: (bi, 0)),
            ],
            out_specs=pl.BlockSpec((bt, flat_pad), lambda bi: (bi, 0)),
            grid=(t_pad // bt,),
        ),
        out_shape=jax.ShapeDtypeStruct((t_pad, flat_pad), f32),
        input_output_aliases={0: 0},
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",), disable_bounds_checks=True),
        interpret=interpret,
        name="qwen38_hc_combine_padded",
    )(h_p, blk_p, inj_p)
    return out_p[:t_len].reshape(t_len, hc_i, hid_pad)[:, :, :hid_i].reshape(t_len, flat_dim)


__all__ = ["HcWeights", "hc_before_fused", "hc_combine_fused"]
