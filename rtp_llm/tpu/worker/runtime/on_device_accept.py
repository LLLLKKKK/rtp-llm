# -*- coding: utf-8 -*-
"""On-device JAX allow-mask & speculative rejection sampler for TPU 2-Graph Spec Decode.

Zero top-level JAX imports: ``jax`` is imported lazily inside JAX helpers so
control-plane / CPU-only imports never trigger backend initialization.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .spec_2graph_contracts import BITMASK_ALLOW_ALL, PackedAllowMask, SamplingParams, bitmask_word_count

__all__ = [
    "apply_packed_allow_mask_jax", "filter_logits_to_probs_jax", "pack_per_rank_allow_mask",
    "register_jax_pytrees", "rejection_sample_jax", "verify_and_accept_jax", "verify_and_accept_rank_local_jax",
]

_PYTREE_STATE: Dict[str, bool] = {"registered": False}


def register_jax_pytrees() -> None:
    """Lazily register stage-0 contract dataclasses as JAX PyTrees."""
    if _PYTREE_STATE["registered"]:
        return
    import jax
    for cls, flt, unf in (
        (SamplingParams, lambda s: ((s.do_sample, s.temperature, s.top_k, s.top_p, s.prng_seed, s.force_accept), None), lambda _, c: SamplingParams(*c)),
        (PackedAllowMask, lambda m: ((m.packed_allow_mask, m.logits_row_indices, m.spec_cap), int(m.vocab_size)), lambda v, c: PackedAllowMask(c[0], c[1], c[2], vocab_size=v)),
    ):
        try:
            jax.tree_util.register_pytree_node(cls, flt, unf)
        except ValueError:
            pass
    _PYTREE_STATE["registered"] = True


def _validate_int(val: Any, name: str, min_val: int = 1) -> int:
    mro = type(val).__mro__
    if bool in mro or (int not in mro and np.integer not in mro and "__index__" not in dir(val)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    out = int(val)
    if out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")
    return out


def _resolve_cap(spec_cap: Any, batch_size: int, propose_step: int, jnp: Any) -> Any:
    raw = jnp.reshape(jnp.asarray(spec_cap, dtype=jnp.int32), (batch_size,))
    return jnp.clip(jnp.where(raw < jnp.int32(0), jnp.int32(propose_step), raw), 0, propose_step)


def _mask_padded_tail(logits: Any, vocab_size: int, jnp: Any) -> Any:
    v_pad = int(logits.shape[-1])
    if v_pad <= vocab_size:
        return logits
    return jnp.where(jnp.arange(v_pad, dtype=jnp.int32) < jnp.int32(vocab_size), logits, jnp.asarray(-jnp.inf, logits.dtype))


def _broadcast_param(param: Any, leading_shape: Tuple[int, ...], dtype: Any, jnp: Any) -> Any:
    arr = jnp.asarray(param, dtype=dtype)
    if not leading_shape:
        return jnp.reshape(arr, ())
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, leading_shape)
    if arr.ndim == 1 and len(leading_shape) >= 2 and arr.shape[0] == leading_shape[0]:
        arr = jnp.reshape(arr, (leading_shape[0],) + (1,) * (len(leading_shape) - 1))
    return jnp.broadcast_to(arr, leading_shape)


def _is_static_scalar(val: Any) -> bool:
    mro = type(val).__mro__
    if bool in mro or int in mro or float in mro:
        return True
    return type(val).__module__ == "numpy" and type(val).__name__.startswith(("bool", "int", "uint", "float"))


def apply_packed_allow_mask_jax(logits: Any, packed_allow_mask: Any, logits_row_indices: Any, vocab_size: int) -> Any:
    """Apply bit-packed allow-mask and mask padded tail ``v >= vocab_size`` to ``-inf``.

    Bit layout matches ``SpecLogitsVerifyRunner``: ``int32 [R, ceil(V/32)]`` where bit
    ``v & 31`` of word ``v >> 5`` is ``1``=allow, ``0``=forbid (``-1``=allow all).
    Only valid row indices in ``[0, T)`` are updated; ``v >= vocab_size`` is always ``-inf``.
    """
    register_jax_pytrees()
    import jax.lax as lax
    import jax.numpy as jnp

    v, logits_arr = _validate_int(vocab_size, "vocab_size"), jnp.asarray(logits)
    if logits_arr.ndim < 2:
        raise ValueError(f"logits must have ndim >= 2, got shape {logits_arr.shape}")
    orig_shape, v_pad = logits_arr.shape, int(logits_arr.shape[-1])
    if v > v_pad:
        raise ValueError(f"vocab_size={v} exceeds logits trailing dim {v_pad}")
    logits_2d = logits_arr if logits_arr.ndim == 2 else jnp.reshape(logits_arr, (-1, v_pad))
    num_rows = int(logits_2d.shape[0])
    if packed_allow_mask is None:
        out = _mask_padded_tail(logits_2d, v, jnp)
        return out if logits_arr.ndim == 2 else jnp.reshape(out, orig_shape)

    mask_arr = jnp.asarray(packed_allow_mask, dtype=jnp.int32)
    if mask_arr.ndim == 3 and int(mask_arr.shape[0]) == 1:
        mask_arr = jnp.reshape(mask_arr, (int(mask_arr.shape[1]), int(mask_arr.shape[2])))
    req_words = bitmask_word_count(v)
    if mask_arr.ndim != 2 or int(mask_arr.shape[1]) < req_words:
        raise ValueError(f"packed_allow_mask shape {mask_arr.shape} invalid for vocab_size={v} (need W>={req_words})")
    num_mask_rows = int(mask_arr.shape[0])
    if num_mask_rows == 0:
        out = _mask_padded_tail(logits_2d, v, jnp)
        return out if logits_arr.ndim == 2 else jnp.reshape(out, orig_shape)
    if logits_row_indices is None:
        if num_mask_rows > num_rows:
            raise ValueError(f"identity-mapped mask rows {num_mask_rows} > logits rows {num_rows}")
        row_idx = jnp.arange(num_mask_rows, dtype=jnp.int32)
    else:
        row_idx = jnp.asarray(logits_row_indices, dtype=jnp.int32)
        if row_idx.ndim == 2 and int(row_idx.shape[0]) == 1:
            row_idx = jnp.reshape(row_idx, (int(row_idx.shape[1]),))
        if row_idx.ndim != 1 or int(row_idx.shape[0]) != num_mask_rows:
            raise ValueError(f"logits_row_indices shape {row_idx.shape} != mask rows {num_mask_rows}")

    cols = jnp.arange(v, dtype=jnp.int32)
    words_u32 = lax.bitcast_convert_type(mask_arr[:, cols >> jnp.int32(5)], jnp.uint32)
    allow_bits = ((words_u32 >> (cols & jnp.int32(31)).astype(jnp.uint32)[None, :]) & jnp.uint32(1)) != jnp.uint32(0)

    # Guard negative indices before `.at[...].min(..., mode="drop")` because JAX wraps negatives.
    valid_row = (row_idx >= jnp.int32(0)) & (row_idx < jnp.int32(num_rows))
    allow_vocab = jnp.ones((num_rows, v), dtype=jnp.bool_).at[jnp.where(valid_row, row_idx, jnp.int32(num_rows))].min(
        jnp.where(valid_row[:, None], allow_bits, True), mode="drop"
    )
    allow_all = allow_vocab if v_pad == v else jnp.concatenate([allow_vocab, jnp.zeros((num_rows, v_pad - v), jnp.bool_)], 1)
    masked_2d = jnp.where(allow_all, logits_2d, jnp.asarray(-jnp.inf, dtype=logits_2d.dtype))
    return masked_2d if logits_arr.ndim == 2 else jnp.reshape(masked_2d, orig_shape)


def _apply_top_p_sorted(sorted_probs: Any, eff_top_p: Any, jnp: Any) -> Any:
    cumsum = jnp.cumsum(sorted_probs, axis=-1)
    keep = (eff_top_p[:, None] >= jnp.float32(1.0)) | ((cumsum - sorted_probs) < eff_top_p[:, None])
    kept = jnp.where(keep.at[:, 0].set(True), sorted_probs, jnp.float32(0.0))
    return kept / jnp.maximum(jnp.sum(kept, axis=-1, keepdims=True), jnp.float32(1.0e-30))


def filter_logits_to_probs_jax(
    logits: Any, temperature: Any, top_k: Any, top_p: Any, vocab_size: Optional[int] = None
) -> Any:
    """Convert logits to filtered probabilities matching ``SpeculativeSampler::dflashDraftProbabilities``."""
    register_jax_pytrees()
    import jax
    import jax.lax as lax
    import jax.numpy as jnp

    scores = jnp.asarray(logits, dtype=jnp.float32)
    if scores.ndim < 1 or int(scores.shape[-1]) <= 0:
        raise ValueError(f"logits must have ndim >= 1 and positive vocab dim, got {scores.shape}")
    orig_shape, v_pad = scores.shape, int(scores.shape[-1])
    v_eff = v_pad if vocab_size is None else _validate_int(vocab_size, "vocab_size")
    if v_eff > v_pad:
        raise ValueError(f"vocab_size={v_eff} exceeds logits trailing dim {v_pad}")
    scores = _mask_padded_tail(scores, v_eff, jnp)

    lead_shape = orig_shape[:-1]
    t_arr = _broadcast_param(temperature, lead_shape, jnp.float32, jnp)
    eff_temp = jnp.maximum(jnp.where(jnp.isfinite(t_arr) & (t_arr > 0.0), t_arr, jnp.float32(1.0)), jnp.float32(1.0e-6))
    scaled = scores / eff_temp[..., None]
    scaled_2d = jnp.reshape(scaled, (-1, v_pad))
    num_rows = int(scaled_2d.shape[0])
    row_grid = jnp.arange(num_rows, dtype=jnp.int32)[:, None]

    static_scalars = _is_static_scalar(top_k) and _is_static_scalar(top_p)
    if static_scalars:
        k_eff, p_raw = (int(top_k) if 0 < int(top_k) < v_eff else 0), float(top_p)
        p_eff = p_raw if (math.isfinite(p_raw) and 0.0 < p_raw <= 1.0) else 1.0
        if k_eff == 0 and p_eff == 1.0:
            return jax.nn.softmax(scaled, axis=-1)
        if k_eff > 0:
            top_vals, top_idx = lax.top_k(scaled_2d, k_eff)
            probs_k = jax.nn.softmax(top_vals, axis=-1)
            if p_eff < 1.0:
                probs_k = _apply_top_p_sorted(probs_k, jnp.full((num_rows,), p_eff, dtype=jnp.float32), jnp)
            return jnp.reshape(jnp.zeros_like(scaled_2d).at[row_grid, top_idx].set(probs_k), orig_shape)

    k_arr = _broadcast_param(top_k, lead_shape, jnp.int32, jnp)
    eff_k = jnp.reshape(jnp.where((k_arr > 0) & (k_arr < v_eff), k_arr, jnp.int32(v_eff)), (-1,))
    p_arr = _broadcast_param(top_p, lead_shape, jnp.float32, jnp)
    eff_p = jnp.reshape(jnp.where(jnp.isfinite(p_arr) & (p_arr > 0.0) & (p_arr <= 1.0), p_arr, jnp.float32(1.0)), (-1,))

    def _sort_filter(s: Any) -> Any:
        idx_grid = jnp.broadcast_to(jnp.arange(v_pad, dtype=jnp.int32), s.shape)
        neg_sorted, sorted_idx = lax.sort([-s, idx_grid], dimension=-1, num_keys=2)
        masked_sorted = jnp.where(jnp.arange(v_pad, dtype=jnp.int32)[None, :] < eff_k[:, None], -neg_sorted, -jnp.inf)
        sorted_probs = _apply_top_p_sorted(jax.nn.softmax(masked_sorted, axis=-1), eff_p, jnp)
        return jnp.zeros_like(s).at[row_grid, sorted_idx].set(sorted_probs)

    if static_scalars:
        return jnp.reshape(_sort_filter(scaled_2d), orig_shape)
    need_sort = jnp.any((eff_k < jnp.int32(v_eff)) | (eff_p < jnp.float32(1.0)))
    return jnp.reshape(lax.cond(need_sort, _sort_filter, lambda s: jax.nn.softmax(s, axis=-1), scaled_2d), orig_shape)


def _derive_stream_keys(prng_key: Any, prng_seed: Any, batch_size: int, jax: Any, jnp: Any) -> Any:
    if prng_key is None:
        base_key = jax.random.PRNGKey(0)
    else:
        key_arr = jnp.asarray(prng_key)
        base_key = jax.random.PRNGKey(key_arr.astype(jnp.uint32)) if (not jax.dtypes.issubdtype(key_arr.dtype, jax.dtypes.prng_key) and key_arr.ndim == 0) else prng_key
    seeds = jnp.reshape(jnp.asarray(prng_seed, dtype=jnp.uint32), (batch_size,))
    return jax.vmap(lambda s, i: jax.random.fold_in(jax.random.fold_in(base_key, s), i))(seeds, jnp.arange(batch_size, dtype=jnp.uint32))


def _parse_verify_shapes(target_logits: Any, draft_tokens: Any, vocab_size: Optional[int], *, allow_row_overage: bool, jnp: Any) -> Tuple[Any, Any, int, int, int, int]:
    draft_i32 = jnp.asarray(draft_tokens, dtype=jnp.int32)
    if draft_i32.ndim != 2:
        raise ValueError(f"draft_tokens must be 2D [B, P], got shape {draft_i32.shape}")
    batch_size, propose_step, logits_arr = int(draft_i32.shape[0]), int(draft_i32.shape[1]), jnp.asarray(target_logits)
    if logits_arr.ndim == 4 and int(logits_arr.shape[0]) == 1:
        logits_arr = jnp.reshape(logits_arr, logits_arr.shape[1:])
    if logits_arr.ndim < 2:
        raise ValueError(f"target_logits must have ndim >= 2, got shape {logits_arr.shape}")
    v_pad = int(logits_arr.shape[-1])
    v = v_pad if vocab_size is None else _validate_int(vocab_size, "vocab_size")
    if v > v_pad:
        raise ValueError(f"vocab_size={v} exceeds target_logits trailing dim {v_pad}")
    req_rows = batch_size * (propose_step + 1)
    if logits_arr.ndim == 3 and int(logits_arr.shape[0]) == 1 and batch_size != 1 and int(logits_arr.shape[1]) >= req_rows:
        logits_arr = jnp.reshape(logits_arr, (int(logits_arr.shape[1]), v_pad))
    if logits_arr.ndim == 2:
        rows = int(logits_arr.shape[0])
        if (rows < req_rows) if allow_row_overage else (rows != req_rows):
            raise ValueError(f"2D target_logits rows {rows} incompatible with B*(P+1)={req_rows}")
        return logits_arr, draft_i32, batch_size, propose_step, v, v_pad
    if logits_arr.ndim == 3 and tuple(int(d) for d in logits_arr.shape[:2]) == (batch_size, propose_step + 1):
        return jnp.reshape(logits_arr, (req_rows, v_pad)), draft_i32, batch_size, propose_step, v, v_pad
    raise ValueError(f"target_logits shape {logits_arr.shape} incompatible with B={batch_size}, P={propose_step}")


def rejection_sample_jax(
    target_logits: Any, draft_tokens: Any, draft_probs: Optional[Any], sampling: SamplingParams,
    spec_cap: Optional[Any], prng_key: Optional[Any], vocab_size: int, *, return_bonus_probs: bool = False,
) -> Tuple[Any, Any, Optional[Any]]:
    """Speculative verification & rejection sampling on device in pure JAX.

    When ``spec_cap`` is active (e.g. from async CPU ``xgrammar``), ``force_accept``
    also obeys ``accept_len <= spec_cap + 1`` and replaces slot ``spec_cap`` with a
    lawful masked target token so grammar invariants never break. Trailing slots ``>= accept_len`` are ``0``.
    """
    register_jax_pytrees()
    import jax
    import jax.numpy as jnp

    logits_2d, draft_i32, batch_size, propose_step, v, v_pad = _parse_verify_shapes(target_logits, draft_tokens, vocab_size, allow_row_overage=False, jnp=jnp)
    masked_logits = _mask_padded_tail(jnp.reshape(logits_2d, (batch_size, propose_step + 1, v_pad)), v, jnp)
    do_sample, temp, force_accept = jnp.reshape(jnp.asarray(sampling.do_sample, jnp.bool_), (batch_size,)), jnp.reshape(jnp.asarray(sampling.temperature, jnp.float32), (batch_size,)), jnp.reshape(jnp.asarray(sampling.force_accept, jnp.bool_), (batch_size,))
    greedy_row = (~do_sample) | (temp == jnp.float32(0.0))
    cap = jnp.full((batch_size,), propose_step, dtype=jnp.int32) if spec_cap is None else _resolve_cap(spec_cap, batch_size, propose_step, jnp)
    target_argmax = jnp.argmax(masked_logits, axis=-1).astype(jnp.int32)
    target_probs = filter_logits_to_probs_jax(masked_logits, sampling.temperature, sampling.top_k, sampling.top_p, vocab_size=v)
    split_keys = jax.vmap(lambda k: jax.random.split(k, 2))(_derive_stream_keys(prng_key, sampling.prng_seed, batch_size, jax, jnp))
    k_u, k_bonus = split_keys[:, 0], split_keys[:, 1]
    draft_valid = (draft_i32 >= jnp.int32(0)) & (draft_i32 < jnp.int32(v))
    safe_draft = jnp.where(draft_valid, draft_i32, jnp.int32(0))
    within_cap = jnp.arange(propose_step, dtype=jnp.int32)[None, :] < cap[:, None]
    greedy_step = (target_argmax[:, :propose_step] == safe_draft) & draft_valid
    p_draft = jnp.take_along_axis(target_probs[:, :propose_step, :], safe_draft[..., None], axis=-1)[..., 0]
    u_accept = jax.vmap(lambda k: jax.random.uniform(k, (propose_step,), dtype=jnp.float32))(k_u)

    q_padded = None
    if draft_probs is None:
        stoch_step = (u_accept < p_draft) & draft_valid
    else:
        q_raw = jnp.asarray(draft_probs, dtype=jnp.float32)
        if q_raw.ndim != 3 or tuple(int(d) for d in q_raw.shape[:2]) != (batch_size, propose_step):
            raise ValueError(f"draft_probs must have shape [B={batch_size}, P={propose_step}, V_d], got {q_raw.shape}")
        v_draft = int(q_raw.shape[2])
        if v_draft > v_pad:
            raise ValueError(f"draft_probs vocab {v_draft} exceeds target padded vocab {v_pad}")
        q_padded = q_raw if v_draft == v_pad else jnp.pad(q_raw, ((0, 0), (0, 0), (0, v_pad - v_draft)))
        q_padded = q_padded if v >= v_pad else jnp.where(jnp.arange(v_pad, dtype=jnp.int32) < jnp.int32(v), q_padded, jnp.float32(0.0))
        q_draft = jnp.take_along_axis(q_padded, safe_draft[..., None], axis=-1)[..., 0]
        accept_prob = jnp.where(q_draft > 0.0, jnp.minimum(1.0, p_draft / jnp.where(q_draft > 0.0, q_draft, 1.0)), 0.0)
        stoch_step = (u_accept < accept_prob) & (q_draft > jnp.float32(0.0)) & draft_valid

    step_accept = (force_accept[:, None] | jnp.where(greedy_row[:, None], greedy_step, stoch_step)) & within_cap
    cnt = jnp.sum(jnp.cumprod(step_accept.astype(jnp.int32), axis=-1), axis=-1)
    accept_len = (cnt + jnp.int32(1)).astype(jnp.int32)

    b_idx = jnp.arange(batch_size, dtype=jnp.int32)
    p_at = target_probs[b_idx, cnt]
    if q_padded is not None and propose_step > 0:
        q_at = q_padded[b_idx, jnp.minimum(cnt, jnp.int32(propose_step - 1))]
        residual = jnp.maximum(jnp.float32(0.0), p_at - q_at)
        res_sum = jnp.sum(residual, axis=-1, keepdims=True)
        bonus_dist = jnp.where((cnt < cap)[:, None] & (res_sum > 1.0e-12), residual / jnp.maximum(res_sum, 1.0e-12), p_at)
    else:
        bonus_dist = p_at

    safe_dist = jnp.where(jnp.any(bonus_dist > 0.0, -1, keepdims=True), bonus_dist, jnp.zeros_like(bonus_dist).at[:, 0].set(1.0))
    bonus_logits = jnp.where(safe_dist > 0.0, jnp.log(jnp.where(safe_dist > 0.0, safe_dist, 1.0)), -jnp.inf)
    stoch_bonus = jax.vmap(lambda k, lg: jax.random.categorical(k, lg, axis=-1))(k_bonus, bonus_logits).astype(jnp.int32)
    greedy_bonus = target_argmax[b_idx, cnt]
    bonus_token = jnp.where(greedy_row, greedy_bonus, stoch_bonus)
    pos_grid = jnp.arange(propose_step + 1, dtype=jnp.int32)[None, :]
    padded_draft = jnp.concatenate([draft_i32, jnp.zeros((batch_size, 1), dtype=jnp.int32)], axis=-1)
    accepted_tokens = jnp.where(pos_grid < cnt[:, None], padded_draft, jnp.where(pos_grid == cnt[:, None], bonus_token[:, None], jnp.int32(0))).astype(jnp.int32)
    bonus_out = jnp.where(greedy_row[:, None], jax.nn.one_hot(greedy_bonus, v_pad, dtype=jnp.float32), bonus_dist) if return_bonus_probs else None
    return accepted_tokens, accept_len, bonus_out


def verify_and_accept_jax(
    target_logits: Any, draft_tokens: Any, draft_probs: Optional[Any], sampling: SamplingParams,
    allow_mask: Optional[PackedAllowMask] = None, prng_key: Optional[Any] = None,
    vocab_size: Optional[int] = None, *, spec_cap: Optional[Any] = None, return_bonus_probs: bool = False,
) -> Tuple[Any, Any, Optional[Any]]:
    """Top-level JIT-friendly helper applying optional ``PackedAllowMask`` then rejection sampling."""
    register_jax_pytrees()
    import jax.numpy as jnp

    req_v = int(allow_mask.vocab_size) if (vocab_size is None and allow_mask is not None) else vocab_size
    logits_2d, draft_arr, batch_size, propose_step, v, v_pad = _parse_verify_shapes(target_logits, draft_tokens, req_v, allow_row_overage=True, jnp=jnp)
    if allow_mask is not None and int(allow_mask.vocab_size) != v:
        raise ValueError(f"allow_mask.vocab_size={allow_mask.vocab_size} != vocab_size={v}")
    req_rows, effective_cap = batch_size * (propose_step + 1), (None if spec_cap is None else _resolve_cap(spec_cap, batch_size, propose_step, jnp))
    if allow_mask is not None:
        logits_2d = apply_packed_allow_mask_jax(logits_2d, allow_mask.packed_allow_mask, allow_mask.logits_row_indices, v)
        if allow_mask.spec_cap is not None:
            mask_cap = _resolve_cap(allow_mask.spec_cap, batch_size, propose_step, jnp)
            effective_cap = mask_cap if effective_cap is None else jnp.minimum(effective_cap, mask_cap)
    return rejection_sample_jax(jnp.reshape(logits_2d[:req_rows], (batch_size, propose_step + 1, v_pad)), draft_arr, draft_probs, sampling, effective_cap, prng_key, v, return_bonus_probs=return_bonus_probs)


def _as_int_arr(val: Any, name: str, *, ndim: Optional[int] = None, shape: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    arr = np.asarray(val)
    if not np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_ or (ndim is not None and arr.ndim != ndim) or (shape is not None and arr.shape != shape):
        raise ValueError(f"{name} invalid shape/dtype {(arr.shape, arr.dtype)}")
    return arr


def pack_per_rank_allow_mask(
    packed_allow_mask: Any, logits_row_indices: Any, batch_size: int, propose_step: int,
    vocab_size: int, dp_ranks: Optional[Sequence[int]], dp_size: int, seqs_per_rank: int, spec_cap: Any = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice global ``PackedAllowMask`` onto per-rank ``[dp_size, s_loc*(P+1), W]`` & ``[dp_size, s_loc]`` (pure CPU/NumPy)."""
    b, p, v, d, s_loc = _validate_int(batch_size, "batch_size", 0), _validate_int(propose_step, "propose_step", 0), _validate_int(vocab_size, "vocab_size"), _validate_int(dp_size, "dp_size"), _validate_int(seqs_per_rank, "seqs_per_rank")
    if b > d * s_loc:
        raise ValueError(f"batch_size={b} exceeds dp_size*seqs_per_rank={d * s_loc}")
    if type(packed_allow_mask) is PackedAllowMask:
        if int(packed_allow_mask.vocab_size) != v:
            raise ValueError(f"allow_mask.vocab_size={packed_allow_mask.vocab_size} != vocab_size={v}")
        logits_row_indices = packed_allow_mask.logits_row_indices if logits_row_indices is None else logits_row_indices
        spec_cap = packed_allow_mask.spec_cap if spec_cap is None else spec_cap
        packed_allow_mask = packed_allow_mask.packed_allow_mask
    ranks = [i // s_loc for i in range(b)] if dp_ranks is None else [_validate_int(r, "dp_rank", 0) for r in dp_ranks]
    if len(ranks) != b or any(r >= d for r in ranks):
        raise ValueError(f"dp_ranks={ranks!r} invalid for batch_size={b}, dp_size={d}")
    counts, stream_slot = [0] * d, []
    for s_idx, r in enumerate(ranks):
        if counts[r] >= s_loc:
            raise ValueError(f"DP rank {r} overflow at stream {s_idx}: >= seqs_per_rank={s_loc}")
        stream_slot.append((r, counts[r]))
        counts[r] += 1
    words, mask_i32 = bitmask_word_count(v), None
    if packed_allow_mask is not None:
        m_raw = _as_int_arr(packed_allow_mask, "packed_allow_mask", ndim=2)
        if int(m_raw.shape[1]) < words or (m_raw.size > 0 and (int(m_raw.min()) < -(1 << 31) or int(m_raw.max()) >= (1 << 32))):
            raise ValueError(f"packed_allow_mask shape/range {(m_raw.shape, m_raw.dtype)} invalid for vocab_size={v} (W>={words})")
        mask_i32 = m_raw if m_raw.dtype == np.int32 else m_raw.astype(np.int64, copy=False).astype(np.uint32).view(np.int32)
    per_rank_mask = np.full((d, s_loc * (p + 1), words if mask_i32 is None else int(mask_i32.shape[1])), BITMASK_ALLOW_ALL, dtype=np.int32)
    per_rank_cap = np.full((d, s_loc), p, dtype=np.int32)
    if spec_cap is not None and b > 0:
        cap_raw = _as_int_arr(spec_cap, "spec_cap", shape=(b,))
        per_rank_cap[[s[0] for s in stream_slot], [s[1] for s in stream_slot]] = np.where(cap_raw < 0, p, np.minimum(cap_raw, p)).astype(np.int32)
    elif spec_cap is not None:
        _as_int_arr(spec_cap, "spec_cap", shape=(0,))
    if mask_i32 is not None and int(mask_i32.shape[0]) > 0:
        r_rows, total_rows = int(mask_i32.shape[0]), b * (p + 1)
        if logits_row_indices is None and r_rows > total_rows:
            raise ValueError(f"identity logits_row_indices overflow: {r_rows} > {total_rows}")
        row_idx = np.arange(r_rows, dtype=np.int32) if logits_row_indices is None else _as_int_arr(logits_row_indices, "logits_row_indices", shape=(r_rows,)).astype(np.int32, copy=False)
        for c_idx, g_row in enumerate(row_idx.tolist()):
            if not 0 <= g_row < total_rows:
                raise ValueError(f"logits_row_indices[{c_idx}]={g_row} out of bounds [0, {total_rows})")
            s_idx, off = divmod(g_row, p + 1)
            r, loc = stream_slot[s_idx]
            per_rank_mask[r, loc * (p + 1) + off, :] &= mask_i32[c_idx]
    return per_rank_mask, per_rank_cap


def verify_and_accept_rank_local_jax(
    target_logits: Any, draft_tokens: Any, draft_probs: Optional[Any], sampling: SamplingParams,
    per_rank_mask: Optional[Any] = None, per_rank_cap: Optional[Any] = None, prng_key: Optional[Any] = None,
    vocab_size: Optional[int] = None, *, row_indices: Optional[Any] = None, return_bonus_probs: bool = False,
) -> Tuple[Any, Any, Optional[Any]]:
    """Rank-local ``verify_and_accept_jax`` wrapper for ``shard_map(..., P('dp', None))``."""
    req_v = int(target_logits.shape[-1]) if vocab_size is None else _validate_int(vocab_size, "vocab_size")
    allow_mask = None if per_rank_mask is None else PackedAllowMask(per_rank_mask, row_indices, per_rank_cap, req_v)
    return verify_and_accept_jax(target_logits, draft_tokens, draft_probs, sampling, allow_mask=allow_mask, prng_key=prng_key, vocab_size=req_v, spec_cap=per_rank_cap, return_bonus_probs=return_bonus_probs)
