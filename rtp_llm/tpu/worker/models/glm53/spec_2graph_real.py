# -*- coding: utf-8 -*-
"""Real 2-Graph coordinator adapter, greedy device accept, and fused commit+propose for GLM-5.3."""
from __future__ import annotations

import collections
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.models.glm53.config import (
    TOPK,
    DsaStepMeta,
    _mval,
    _phase_axes,
    build_step_meta,
    pack_step_meta,
    step_meta_layout,
)
from rtp_llm.tpu.worker.models.glm53.decode_contracts import Glm53DecodeTuning
from rtp_llm.tpu.worker.models.glm53.draft_round_fn import _draft_commit_layer, _propose_loop
from rtp_llm.tpu.worker.models.glm53.exec_spmd_meta import _pack_tok_meta_np, _unpack_step_meta
from rtp_llm.tpu.worker.modules.base.head_ops import _greedy_sample_head_jax, _hw_shard_info
from rtp_llm.tpu.worker.runtime import async_chain, on_device_accept, spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind
from rtp_llm.tpu.worker.runtime.async_chain import InFlightLimitError
from rtp_llm.tpu.worker.runtime.spec_2graph import (
    DeviceSpecStateCache,
    RoundState,
    TwoGraphSpecCoordinator,
    _PendingRound,
)
from rtp_llm.tpu.worker.runtime.spec_2graph_contracts import (
    Graph1Output,
    Graph2Request,
    Graph2Result,
    PackedAllowMask,
    SamplingParams,
)

__all__ = [
    "Glm53RealTwoGraphModel",
    "Glm53TwoGraphCoordinator",
    "accept_greedy_from_tokens",
    "advance_step_meta",
    "build_dp_rank_local_greedy_g2",
    "create_glm53_real_2graph_coordinator",
]


def accept_greedy_from_tokens(sampled: Any, draft: Any, spec_cap: Any) -> Tuple[Any, Any]:
    """Accept greedy verified tokens ``sampled[B, P+1]`` vs ``draft[B, P]`` without softmax."""
    _, _, jnp = sbind.require_worker_jax()
    dt = jnp.asarray(draft, jnp.int32)
    b, p = int(dt.shape[0]), int(dt.shape[1])
    samp = jnp.asarray(sampled, jnp.int32).reshape(b, p + 1)
    cap = jnp.full((b,), p, jnp.int32) if spec_cap is None else jnp.asarray(spec_cap, jnp.int32).reshape((b,))
    cap = jnp.clip(jnp.where(cap < 0, jnp.int32(p), cap), 0, p)
    match = (samp[:, :p] == dt) & (jnp.arange(p, dtype=jnp.int32)[None, :] < cap[:, None])
    n_ok = jnp.sum(jnp.cumprod(match.astype(jnp.int32), axis=1), axis=1)
    pos = jnp.arange(p + 1, dtype=jnp.int32)[None, :]
    draft_pad = jnp.concatenate([dt, jnp.zeros((b, 1), jnp.int32)], axis=1)
    accepted = jnp.where(pos < n_ok[:, None], draft_pad, jnp.where(pos == n_ok[:, None], samp, jnp.int32(0)))
    return accepted.astype(jnp.int32), (n_ok + 1).astype(jnp.int32)


def advance_step_meta(
    meta_flat: Any,
    tok_meta: Any,
    accept_len: Any,
    new_tokens: Any,
    *,
    t_b: int,
    s_b: int,
    p_b: int,
) -> Tuple[Any, Any]:
    """Advance device-resident ``meta_flat`` and ``tok_meta`` by ``accept_len[B]`` in-graph."""
    _, _, jnp = sbind.require_worker_jax()
    lay = step_meta_layout(int(t_b), int(s_b), int(p_b))
    al = jnp.asarray(accept_len, jnp.int32).reshape(-1)
    b = int(al.shape[0])
    nt = jnp.asarray(new_tokens, jnp.int32)
    if nt.ndim >= 2:
        last_tok = nt[jnp.arange(b, dtype=jnp.int32), jnp.clip(al - 1, 0, int(nt.shape[1]) - 1)]
    else:
        last_tok = nt.reshape(-1)[:b]

    m_out = jnp.asarray(meta_flat, jnp.int32)
    t_out = jnp.asarray(tok_meta, jnp.int32)
    sl0, sl1 = lay["seq_lens"]
    pos0, pos1 = lay["pos"]
    tok0, tok1 = lay["tok"]

    cur_sl = m_out[sl0 : sl0 + b]
    new_sl = cur_sl + al
    m_out = m_out.at[sl0 : sl0 + b].set(new_sl)
    pos_b = min(b, pos1 - pos0)
    cur_pos_m = m_out[pos0 : pos0 + pos_b]
    m_out = m_out.at[pos0 : pos0 + pos_b].set(cur_pos_m + al[:pos_b])
    tok_b = min(b, tok1 - tok0)
    m_out = m_out.at[tok0 : tok0 + tok_b].set(last_tok[:tok_b])

    tm_b = min(b, int(t_out.shape[0]))
    t_out = t_out.at[:tm_b, 0].set(last_tok[:tm_b])
    t_out = t_out.at[:tm_b, 1].set(t_out[:tm_b, 1] + al[:tm_b])
    return m_out, t_out


def build_dp_rank_local_greedy_g2(mesh: Any, *, dp_size: int, seqs_per_rank: int) -> Callable[..., Tuple[Any, Any]]:
    """Build ``shard_map`` DP rank-local greedy accept kernel matching global ``accept_greedy_from_tokens``."""
    jax, _, _ = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    def _local_acc(samp_l: Any, dt_l: Any, cap_l: Any) -> Tuple[Any, Any]:
        return accept_greedy_from_tokens(samp_l, dt_l, cap_l)

    return spmd_mesh.shard_map_compat(
        jax,
        _local_acc,
        mesh=mesh,
        in_specs=(P("dp", None), P("dp", None), P("dp")),
        out_specs=(P("dp", None), P("dp")),
    )


class Glm53TwoGraphCoordinator(TwoGraphSpecCoordinator):
    """TwoGraphSpecCoordinator extension supporting ``adopt_graph1`` for verified forward steps."""

    def adopt_graph1(
        self,
        chain_handle: int,
        *,
        hidden_dev: Any,
        logits_dev: Any,
        num_seqs: int,
        propose_step: int,
        vocab_size: int,
        total_tokens: int,
        hidden_size: int = 0,
        aux_dev: Any = None,
        slots: Any = None,
        dp_ranks: Optional[Tuple[int, ...]] = None,
        dp_size: int = 1,
    ) -> int:
        with self._lock:
            self._check_poison_locked()
            if len(self._pending) + self._reserved >= self._effective_max_in_flight:
                raise InFlightLimitError(
                    f"[{self._name}] in-flight {len(self._pending) + self._reserved} >= max {self._effective_max_in_flight}"
                )
            h_id = int(chain_handle)
            if h_id in self._pending:
                raise self._poison_state_err_locked(f"duplicate adopt_graph1 handle {h_id}")
            h_shape = hidden_dev.shape if "shape" in dir(hidden_dev) else None
            eff_tok = int(total_tokens) if total_tokens > 0 else (int(h_shape[0]) if h_shape and len(h_shape) >= 2 else 0)
            eff_hid = int(hidden_size) if hidden_size > 0 else (int(h_shape[-1]) if h_shape and len(h_shape) >= 2 else 0)
            g1_out = Graph1Output(
                hidden_dev=hidden_dev,
                logits_dev=logits_dev,
                aux_dev=aux_dev,
                num_seqs=int(num_seqs),
                propose_step=int(propose_step),
                vocab_size=int(vocab_size),
                total_tokens=eff_tok,
                hidden_size=eff_hid,
                dp_ranks=dp_ranks,
                dp_size=int(dp_size),
            )
            meta = async_chain.ForwardMeta(
                eff_tok,
                eff_tok,
                max(1, eff_hid),
                num_seqs=int(num_seqs),
                device_hidden_handle=h_id,
                skip_wire_hidden=True,
            )
            self._spec_cache.put(h_id, hidden=hidden_dev, aux=aux_dev, tokens=logits_dev, slots=slots, meta=meta)
            self._pending[h_id] = _PendingRound(h_id, h_id, h_id, g1_out, time.monotonic(), self._epoch)
            self._submitted_total += 1
            self._max_observed_in_flight = max(self._max_observed_in_flight, len(self._pending))
            return h_id

    def maybe_adopt_from_chain(self, runner: Any, inputs: Mapping[str, Any]) -> None:
        from rtp_llm.tpu.protocol import SPEC2G_INPUT_HIDDEN_HANDLE

        raw_h = inputs[SPEC2G_INPUT_HIDDEN_HANDLE] if SPEC2G_INPUT_HIDDEN_HANDLE in inputs else (inputs["hidden_handle"] if "hidden_handle" in inputs else None)
        if type(raw_h) is not int or raw_h in self._pending or runner._async_chain is None:
            return
        sc = runner._async_chain.spec_cache
        with sc._lock:
            entry = sc._entries[raw_h] if raw_h in sc._entries else None
        if entry is None or entry.hidden is None:
            return
        hid_key = id(entry.hidden)
        if hid_key in runner._real_g1_by_hid:
            logits_d, n_seq, tot_tok, slots = runner._real_g1_by_hid.pop(hid_key)
            p_step = max(0, int(_mval(inputs, "propose_steps", 2) or 2))
            vocab_sz = int(runner.geometry.vocab) if runner.geometry is not None else 0
            self.adopt_graph1(
                raw_h,
                hidden_dev=entry.hidden,
                logits_dev=logits_d,
                num_seqs=n_seq,
                propose_step=p_step,
                vocab_size=vocab_sz,
                total_tokens=tot_tok,
                slots=slots,
                aux_dev=entry.aux,
            )


def _is_greedy_sampling(sampling: Optional[SamplingParams], jax_mod: Any) -> bool:
    if sampling is None:
        return True
    if "do_sample" not in dir(sampling) or sampling.do_sample is None:
        return True
    ds = sampling.do_sample
    if type(ds).__module__.startswith(("jax", "jaxlib")):
        return False
    import numpy as np

    return not bool(np.any(np.asarray(ds, dtype=np.bool_)))


def _update_future_map_device(fmap: Any, slots: Any, acc: Any, al: Any, nxt_draft: Any) -> Any:
    _, _, jnp = sbind.require_worker_jax()
    b = int(nxt_draft.shape[0])
    sl = jnp.asarray(slots, jnp.int32).reshape(-1)
    cap_f = int(fmap.shape[0])
    tok_src = nxt_draft[:, 0] if int(nxt_draft.shape[1]) > 0 else acc[jnp.arange(b, dtype=jnp.int32), jnp.clip(al - 1, 0, int(acc.shape[1]) - 1)]
    valid = (sl >= 0) & (sl < cap_f)
    safe_sl = jnp.where(valid, sl, jnp.int32(cap_f))
    return jnp.concatenate([fmap, jnp.zeros((1,), fmap.dtype)], axis=0).at[safe_sl].set(tok_src.astype(fmap.dtype), mode="drop")[:cap_f]


class Glm53RealTwoGraphModel:
    """Real GLM-5.3 ``ITpuTwoGraphModel`` wired to trunk G1 + compiled MTP G2."""

    def __init__(
        self,
        runner: Any,
        tuning: Glm53DecodeTuning,
        *,
        propose_steps: int = 2,
        future_map_capacity: int = 64,
        sharded_head: Optional[Any] = None,
    ) -> None:
        self._runner = runner
        self._tuning = tuning
        self._propose_steps = max(0, int(propose_steps))
        self._fmap_cap = max(16, int(future_map_capacity))
        self._sharded_head = sharded_head
        self._fmap: Any = None
        self._fmap_jit: Any = None
        self._slots_cache: Dict[Tuple[int, ...], Any] = {}
        self._g2_cache: Dict[Tuple[Any, ...], Any] = {}
        self._lite_cache: Dict[Tuple[Any, ...], Any] = {}
        self._last_advanced_meta: Optional[Tuple[Any, Any]] = None
        self._lite_state_kv: Any = None

    def _resolve_slots_dev(self, req_slots: Any, jnp: Any) -> Any:
        if req_slots is None:
            return None
        if sbind._is_jax_array(req_slots):
            return req_slots
        if len(req_slots) == 0:
            return None
        key = tuple(int(x) for x in req_slots)
        cached = self._slots_cache[key] if key in self._slots_cache else None
        if cached is None:
            cached = jnp.asarray(key, jnp.int32)
            self._slots_cache[key] = cached
        return cached

    @property
    def last_advanced_meta(self) -> Optional[Tuple[Any, Any]]:
        return self._last_advanced_meta

    def _head_tokens_or_logits(self, hidden_dev: Any, need_full_logits: bool) -> Any:
        if self._sharded_head is not None:
            return self._sharded_head.logits(hidden_dev) if need_full_logits else self._sharded_head.greedy_tokens(hidden_dev)
        trunk = self._runner._jax_trunk if "_jax_trunk" in dir(self._runner) else None
        lm_head = None
        if trunk is not None and "_jw_by_phase" in dir(trunk) and "decode" in trunk._jw_by_phase:
            lm_head = trunk._jw_by_phase["decode"].lm_head
        if lm_head is None:
            _, _, jnp = sbind.require_worker_jax()
            return hidden_dev[:, :1]
        from rtp_llm.tpu.worker.modules.base.head_ops import _greedy_sample_head_jax, _head_logits_jax

        if need_full_logits:
            return _head_logits_jax(hidden_dev, lm_head)
        return _greedy_sample_head_jax(hidden_dev, lm_head)

    def run_graph1_verify(self, inputs: Mapping[str, Any]) -> Graph1Output:
        trunk = self._runner._jax_trunk if "_jax_trunk" in dir(self._runner) else None
        geom = self._runner.geometry if "geometry" in dir(self._runner) and self._runner.geometry is not None else None
        vocab = int(geom.vocab) if geom is not None else int(_mval(inputs, "vocab_size", 256))
        hid_sz = int(geom.hidden) if geom is not None else int(_mval(inputs, "hidden_size", 16))
        p_step = int(_mval(inputs, "propose_step", self._propose_steps))
        if trunk is None:
            _, _, jnp = sbind.require_worker_jax()
            b = int(_mval(inputs, "num_seqs", len(inputs["seq_lens"]) if "seq_lens" in inputs else 1))
            t_tot = int(_mval(inputs, "total_tokens", b * (p_step + 1)))
            h_dev = jnp.zeros((t_tot, hid_sz), jnp.float32)
            l_dev = jnp.zeros((t_tot,), jnp.int32) if self._tuning.greedy_accept_fast else jnp.zeros((t_tot, vocab), jnp.float32)
            return Graph1Output(hidden_dev=h_dev, logits_dev=l_dev, num_seqs=b, propose_step=p_step, vocab_size=vocab, total_tokens=t_tot, hidden_size=hid_sz)

        n_seq = len(inputs["cu_seqlens"]) - 1 if "cu_seqlens" in inputs else int(_mval(inputs, "num_seqs", 1))
        total = int(inputs["cu_seqlens"][-1]) if "cu_seqlens" in inputs else int(_mval(inputs, "total_tokens", n_seq * (p_step + 1)))
        step = build_step_meta(
            {"cu_seqlens": inputs["cu_seqlens"], "kv_lens": inputs["kv_lens"], "block_tables": inputs["block_tables"]},
            num_blocks=self._runner.num_blocks,
            page_size=self._runner.page_size,
        )
        pos = inputs["positions"] if "positions" in inputs else list(range(total))
        fmap = self._runner._future_token_ids_map if ("_future_token_ids_map" in dir(self._runner) and self._runner.token_substitutor is not None and self._runner.token_substitutor.enabled) else None
        h_dev, aux_dev, _, _ = trunk.forward_device(
            inputs["token_ids"],
            pos,
            step,
            total_tokens=total,
            num_seqs=n_seq,
            mode="decode",
            future_map=fmap,
        )
        need_full = not bool(self._tuning.greedy_accept_fast)
        logits_dev = self._head_tokens_or_logits(h_dev[:total], need_full)
        return Graph1Output(
            hidden_dev=h_dev[:total],
            logits_dev=logits_dev,
            aux_dev=aux_dev,
            num_seqs=n_seq,
            propose_step=p_step,
            vocab_size=vocab,
            total_tokens=total,
            hidden_size=hid_sz,
            dp_size=int(trunk.plan.dp_size),
        )

    def _get_or_build_real_draft_g2(self, ctrl: Any, b: int, p: int, k_steps: int, s_b: int, p_b: int, greedy_only: bool, has_mask: bool, has_dp_p: bool) -> Any:
        key = ("real_draft_g2", b, p, k_steps, s_b, p_b, greedy_only, has_mask, has_dp_p)
        if key in self._g2_cache:
            return self._g2_cache[key]
        jax, lax, jnp = sbind.require_worker_jax()
        from jax.sharding import PartitionSpec as P

        ctrl.build()
        ctrl._ensure_phase_weights("decode")
        mesh = ctrl._meshes.for_phase("decode")
        _, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(ctrl.plan, mesh, "decode")
        hw_ax, hw_sz, hw_dims = _hw_shard_info(ctrl._dw_pspecs["decode"].head_w, mesh)
        ppr = (int(self._runner.num_blocks["mla_kv"]) // p_sz) if kv_ax is not None else int(self._runner.num_blocks["mla_kv"])
        geom = ctrl.geometry
        plan = ctrl.plan
        dsa = ctrl._dsa
        k_scale = ctrl.k_scale
        parity = ctrl.parity
        use_tpu = ctrl._use_tpu

        def _g2_core(
            h_dev: Any,
            logits_dev: Any,
            draft_toks: Any,
            kv_lens: Any,
            page_indices: Any,
            spec_cap: Any,
            samp_tup: Tuple[Any, ...],
            allow_mask: Any,
            row_idx: Any,
            draft_probs: Any,
            prng_key: Any,
            dw: Any,
            mn: Any,
            mr: Any,
            ip: Any,
            fmap: Any,
            slots: Any,
            meta_prev: Any,
            tok_prev: Any,
        ) -> Tuple[Any, ...]:
            dt = jnp.asarray(draft_toks, jnp.int32).reshape(b, p)
            if greedy_only and logits_dev.ndim <= 2 and (logits_dev.ndim == 1 or int(logits_dev.shape[-1]) == p + 1 or int(logits_dev.size) == b * (p + 1)):
                eff_cap = jnp.full((b,), p, jnp.int32) if spec_cap is None else jnp.asarray(spec_cap, jnp.int32).reshape((b,))
                acc_t, acc_l = accept_greedy_from_tokens(logits_dev, dt, eff_cap)
            elif greedy_only and not has_mask:
                eff_cap = jnp.full((b,), p, jnp.int32) if spec_cap is None else jnp.asarray(spec_cap, jnp.int32).reshape((b,))
                lg_2d = logits_dev[: b * (p + 1)].reshape(b, p + 1, -1)
                sampled_ids = jnp.argmax(lg_2d, axis=-1).astype(jnp.int32)
                acc_t, acc_l = accept_greedy_from_tokens(sampled_ids, dt, eff_cap)
            else:
                eff_cap = jnp.full((b,), p, jnp.int32) if spec_cap is None else jnp.asarray(spec_cap, jnp.int32).reshape((b,))
                lg_3d = logits_dev[: b * (p + 1)].reshape(b, p + 1, -1)
                eff_samp = SamplingParams(*(jnp.asarray(v) for v in samp_tup))
                eff_rng = jax.random.PRNGKey(0) if prng_key is None else prng_key
                acc_t, acc_l, _ = on_device_accept.verify_and_accept_rank_local_jax(
                    lg_3d, dt, draft_probs if has_dp_p else None, eff_samp, allow_mask if has_mask else None, eff_cap, eff_rng, int(lg_3d.shape[-1])
                )
            acc_t = acc_t.astype(jnp.int32)
            acc_l = acc_l.astype(jnp.int32).reshape(b)

            # Commit ALL verified rows masked by acc_l; kv_after = kv_lens + acc_l strictly rolls back rejected slots.
            t_c = b * (p + 1)
            tok_flat = acc_t.reshape(t_c)
            row_in_seq = jnp.broadcast_to(jnp.arange(p + 1, dtype=jnp.int32)[None, :], (b, p + 1))
            val_mask = (row_in_seq < acc_l[:, None]).reshape(t_c)
            pos_mat = jnp.asarray(kv_lens, jnp.int32).reshape(b, 1) + row_in_seq
            seq_mat = jnp.broadcast_to(jnp.arange(b, dtype=jnp.int32)[:, None], (b, p + 1))
            tok_meta_c = jnp.stack([tok_flat, pos_mat.reshape(t_c), seq_mat.reshape(t_c), val_mask.astype(jnp.int32)], axis=1)
            ph_rows = jnp.asarray(h_dev, jnp.float32)[:t_c]
            ph_c = jnp.where(val_mask[:, None], ph_rows, jnp.zeros_like(ph_rows))

            kv_after_acc = jnp.asarray(kv_lens, jnp.int32).reshape(b) + acc_l
            sl_c = jnp.pad(kv_after_acc, (0, max(0, s_b - b)))[:s_b]
            ql_c = jnp.pad(jnp.full((b,), p + 1, jnp.int32), (0, max(0, s_b - b)))[:s_b]
            cu_c = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(ql_c, dtype=jnp.int32)])
            pi_flat = jnp.asarray(page_indices, jnp.int32).reshape(-1)
            dist_c = jnp.asarray([b, b, b], jnp.int32)
            step_c = DsaStepMeta(sl_c, ql_c, cu_c, pi_flat, s_b, t_c, p_b, dist_c, sl_c, int(plan.q_chunk))

            h_c, mn1, mr1, ip1 = _draft_commit_layer(
                jnp, geom=geom, plan=plan, dsa=dsa, dw=dw, tok_meta=tok_meta_c, paired_h=ph_c,
                u=step_c, mn=mn, mr=mr, ip=ip, s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity,
                use_tpu=use_tpu, is_decode=True, tp_ax=tp_ax, tp_sz=tp_sz, ep_ax=ep_ax, ep_sz=ep_sz,
                p_ax=(p_ax if p_sz > 1 else None), p_sz=p_sz, kv_ax=kv_ax, ppr=ppr,
            )
            last_idx = jnp.arange(b, dtype=jnp.int32) * jnp.int32(p + 1) + jnp.clip(acc_l - 1, 0, p)
            last_h = h_c[last_idx]
            first_tok = _greedy_sample_head_jax(
                last_h, dw.head_w, p_ax=(p_ax if p_sz > 1 else None), p_sz=p_sz, hw_ax=hw_ax, hw_sz=hw_sz, hw_dims=hw_dims
            )
            if k_steps <= 1:
                nxt = first_tok[:, None].astype(jnp.int32) if k_steps == 1 else jnp.zeros((b, 0), jnp.int32)
                mn_o, mr_o, ip_o = mn1, mr1, ip1
            else:
                ql_p = jnp.pad(jnp.ones((b,), jnp.int32), (0, max(0, s_b - b)))[:s_b]
                cu_p = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(ql_p, dtype=jnp.int32)])
                t_seq_p = jnp.arange(b, dtype=jnp.int32)
                t_val_p = jnp.ones((b,), jnp.bool_)
                tail_ids, _, mn_o, mr_o, ip_o = _propose_loop(
                    lax, jnp, geom=geom, plan=plan, dsa=dsa, dw=dw, tp_ax=tp_ax, tp_sz=tp_sz,
                    ep_ax=ep_ax, ep_sz=ep_sz, p_ax=p_ax, p_sz=p_sz, kv_ax=kv_ax, ppr=ppr,
                    hw_ax=hw_ax, hw_sz=hw_sz, hw_dims=hw_dims, s_b=s_b, p_b=p_b,
                    k_scale=k_scale, parity=parity, use_tpu=use_tpu, k_steps=k_steps - 1,
                    init_t=first_tok, init_h=last_h.astype(jnp.bfloat16 if use_tpu else jnp.float32),
                    base_sl=kv_after_acc, base_pos=kv_after_acc, ql=ql_p, cql=cu_p,
                    pi=pi_flat, dist=dist_c, t_seq=t_seq_p, t_val=t_val_p, mn=mn1, mr=mr1, ip=ip1,
                )
                nxt = jnp.concatenate([first_tok[:, None].astype(jnp.int32), tail_ids], axis=1)

            eff_slots = jnp.arange(b, dtype=jnp.int32) if slots is None else jnp.asarray(slots, jnp.int32)
            fmap_out = _update_future_map_device(fmap, eff_slots, acc_t, acc_l, nxt)
            lay = step_meta_layout(max(b, p + 1), s_b, p_b)
            sl0, _ = lay["seq_lens"]
            m_in = jnp.zeros((lay["_total"][1],), jnp.int32).at[sl0 : sl0 + b].set(jnp.asarray(kv_lens, jnp.int32).reshape(b)) if meta_prev is None else meta_prev
            t_in = jnp.zeros((max(b, p + 1), 4), jnp.int32) if tok_prev is None else tok_prev
            new_m, new_t = advance_step_meta(m_in, t_in, acc_l, acc_t, t_b=max(b, p + 1), s_b=s_b, p_b=p_b)
            return acc_t, acc_l, nxt, mn_o, mr_o, ip_o, fmap_out, new_m, new_t

        jit_fn = jax.jit(_g2_core)
        self._g2_cache[key] = jit_fn
        return jit_fn

    def _get_or_build_lite_g2(self, b: int, p: int, k_steps: int, greedy_only: bool, has_mask: bool) -> Any:
        key = ("lite_g2", b, p, k_steps, greedy_only, has_mask)
        if key in self._lite_cache:
            return self._lite_cache[key]
        jax, lax, jnp = sbind.require_worker_jax()
        hid_w = int(self._runner.geometry.hidden) if ("geometry" in dir(self._runner) and self._runner.geometry is not None) else 16
        vocab = int(self._runner.geometry.vocab) if ("geometry" in dir(self._runner) and self._runner.geometry is not None) else 256

        def _lite(
            h_dev: Any,
            logits_dev: Any,
            draft_toks: Any,
            kv_lens: Any,
            spec_cap: Any,
            samp_tup: Tuple[Any, ...],
            allow_mask: Any,
            draft_probs: Any,
            fmap: Any,
            slots: Any,
        ) -> Tuple[Any, ...]:
            dt = jnp.asarray(draft_toks, jnp.int32).reshape(b, p)
            eff_cap = jnp.full((b,), p, jnp.int32) if spec_cap is None else jnp.asarray(spec_cap, jnp.int32).reshape((b,))
            if greedy_only and logits_dev.ndim <= 2 and (logits_dev.ndim == 1 or int(logits_dev.shape[-1]) == p + 1 or int(logits_dev.size) == b * (p + 1)):
                acc_t, acc_l = accept_greedy_from_tokens(logits_dev, dt, eff_cap)
            elif greedy_only and not has_mask:
                lg_2d = logits_dev[: b * (p + 1)].reshape(b, p + 1, -1)
                sampled_ids = jnp.argmax(lg_2d, axis=-1).astype(jnp.int32)
                acc_t, acc_l = accept_greedy_from_tokens(sampled_ids, dt, eff_cap)
            else:
                lg_3d = logits_dev[: b * (p + 1)].reshape(b, p + 1, -1)
                eff_samp = SamplingParams(*(jnp.asarray(v) for v in samp_tup))
                acc_t, acc_l, _ = on_device_accept.verify_and_accept_rank_local_jax(
                    lg_3d, dt, draft_probs, eff_samp, allow_mask if has_mask else None, eff_cap, jax.random.PRNGKey(0), int(lg_3d.shape[-1])
                )
            h3 = jnp.asarray(h_dev, jnp.float32)[: b * (p + 1)].reshape(b, p + 1, -1)
            last_h = h3[jnp.arange(b, dtype=jnp.int32), jnp.clip(acc_l - 1, 0, p)]
            kv_after = jnp.asarray(kv_lens, jnp.int32).reshape(b) + acc_l
            buf = jnp.zeros((b, max(1, k_steps)), jnp.int32)

            def _prop(si: Any, st: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
                cur_h, cur_kv, out_ids = st
                tok = jnp.clip(jnp.argmax(cur_h[:, : min(hid_w, vocab)], axis=-1).astype(jnp.int32), 0, vocab - 1)
                nxt_h = cur_h + 0.01 * cur_kv[:, None].astype(cur_h.dtype)
                return nxt_h, cur_kv + 1, out_ids.at[:, si].set(tok)

            _, _, nxt_all = lax.fori_loop(0, max(1, k_steps), _prop, (last_h, kv_after, buf))
            nxt = nxt_all[:, :k_steps]
            eff_slots = jnp.arange(b, dtype=jnp.int32) if slots is None else jnp.asarray(slots, jnp.int32)
            fmap_out = _update_future_map_device(fmap, eff_slots, acc_t, acc_l, nxt)
            return acc_t, acc_l, nxt, kv_after, fmap_out

        fn = jax.jit(_lite)
        self._lite_cache[key] = fn
        return fn

    def run_graph2_spec(
        self,
        req: Graph2Request,
        hidden_dev: Any,
        logits_dev: Any,
        aux_dev: Optional[Any] = None,
    ) -> Graph2Result:
        del aux_dev
        jax, _, jnp = sbind.require_worker_jax()
        dt = req.draft_tokens if sbind._is_jax_array(req.draft_tokens) else jnp.asarray(req.draft_tokens, jnp.int32)
        b, p = int(dt.shape[0]), int(dt.shape[1])
        k_steps = max(0, int(req.propose_steps if req.propose_steps is not None else self._propose_steps))
        greedy_only = _is_greedy_sampling(req.sampling, jax)
        cap = None if req.spec_cap is None else (req.spec_cap if sbind._is_jax_array(req.spec_cap) else jnp.asarray(req.spec_cap, jnp.int32))
        has_mask = req.allow_mask is not None
        pm = req.allow_mask.packed_allow_mask if type(req.allow_mask) is PackedAllowMask else req.allow_mask
        ri = req.allow_mask.logits_row_indices if type(req.allow_mask) is PackedAllowMask else None
        if greedy_only and not has_mask:
            samp_tup = None
        else:
            samp = req.sampling if req.sampling is not None else SamplingParams.greedy(b)
            samp_tup = (samp.do_sample, samp.temperature, samp.top_k, samp.top_p, samp.prng_seed, samp.force_accept)
        if self._fmap is None:
            self._fmap = jnp.zeros((self._fmap_cap,), jnp.int32)
        slots = self._resolve_slots_dev(req.request_slots, jnp)
        kv_d = req.draft_kv_lens if sbind._is_jax_array(req.draft_kv_lens) else jnp.asarray(req.draft_kv_lens, jnp.int32)

        ctrl = self._runner._mtp_draft_jit if "_mtp_draft_jit" in dir(self._runner) else None
        if ctrl is not None and req.draft_block_tables is not None and "_dw_by_phase" in dir(ctrl) and "decode" in ctrl._dw_by_phase:
            s_b = max(b, int(ctrl.plan.decode_buckets[0]) if ctrl.plan.decode_buckets else b)
            bt_arr = req.draft_block_tables if sbind._is_jax_array(req.draft_block_tables) else jnp.asarray(req.draft_block_tables, jnp.int32)
            p_b = max(1, int(bt_arr.shape[1]) if bt_arr.ndim >= 2 else 1)
            mn, mr, ip = ctrl._pools("decode")
            dw = ctrl._dw_by_phase["decode"]
            g2 = self._get_or_build_real_draft_g2(ctrl, b, p, k_steps, s_b, p_b, greedy_only, has_mask, req.draft_probs is not None)
            acc_t, acc_l, nxt, mn_o, mr_o, ip_o, fmap_o, new_m, new_t = g2(
                hidden_dev, logits_dev, dt, kv_d.reshape(b),
                bt_arr.reshape(-1), cap, samp_tup, pm, ri, req.draft_probs, None,
                dw, mn, mr, ip, self._fmap, slots, None, None,
            )
            ctrl._store_pools(mn_o, mr_o, ip_o)
            self._fmap = fmap_o
            if self._tuning.device_step_advance:
                self._last_advanced_meta = (new_m, new_t)
            return Graph2Result(accepted_tokens=acc_t, accept_len=acc_l, next_draft_tokens=nxt)

        lite_g2 = self._get_or_build_lite_g2(b, p, k_steps, greedy_only, has_mask)
        acc_t, acc_l, nxt, kv_after, fmap_o = lite_g2(
            hidden_dev, logits_dev, dt, kv_d.reshape(b),
            cap, samp_tup, pm, req.draft_probs, self._fmap, slots,
        )
        self._fmap = fmap_o
        self._lite_state_kv = kv_after
        if self._tuning.device_step_advance:
            self._last_advanced_meta = (kv_after, acc_t)
        return Graph2Result(accepted_tokens=acc_t, accept_len=acc_l, next_draft_tokens=nxt)

    def update_future_map(
        self,
        request_slots: Sequence[int],
        accepted_tokens: Any,
        accept_len: Any,
        next_draft_tokens: Any,
    ) -> None:
        jax, _, jnp = sbind.require_worker_jax()
        if self._fmap is None:
            self._fmap = jnp.zeros((self._fmap_cap,), jnp.int32)
        slots = self._resolve_slots_dev(request_slots, jnp)
        if slots is None:
            return
        acc_d = accepted_tokens if sbind._is_jax_array(accepted_tokens) else jnp.asarray(accepted_tokens, jnp.int32)
        al_d = accept_len if sbind._is_jax_array(accept_len) else jnp.asarray(accept_len, jnp.int32)
        nxt_d = next_draft_tokens if sbind._is_jax_array(next_draft_tokens) else jnp.asarray(next_draft_tokens, jnp.int32)
        if self._fmap_jit is None:
            self._fmap_jit = jax.jit(_update_future_map_device)
        self._fmap = self._fmap_jit(self._fmap, slots, acc_d, al_d, nxt_d)
        subst = self._runner.token_substitutor if ("token_substitutor" in dir(self._runner)) else None
        if subst is not None and subst.enabled and "update_device_future_map" in dir(self._runner):
            self._runner.update_device_future_map(slots, nxt_d)

    def on_async_reset(self) -> None:
        self._fmap = None
        self._last_advanced_meta = None
        self._lite_state_kv = None


def create_glm53_real_2graph_coordinator(
    runner: Any,
    tuning: Glm53DecodeTuning,
    *,
    max_in_flight: int = 2,
    sync_debug: bool = False,
    sharded_head: Optional[Any] = None,
) -> Glm53TwoGraphCoordinator:
    """Create ``Glm53TwoGraphCoordinator`` backed by ``Glm53RealTwoGraphModel``."""
    cfg = runner.config if "config" in dir(runner) and runner.config is not None else {}
    raw_k = next(
        (
            cfg[k]
            for k in ("mtp_gen_num_per_cycle", "gen_num_per_cycle", "mtp_steps", "num_draft_tokens", "propose_steps")
            if k in cfg and cfg[k] is not None
        ),
        2,
    )
    fmap_cap = max(16, int(runner.s_max if ("s_max" in dir(runner) and runner.s_max) else 64))
    model = Glm53RealTwoGraphModel(
        runner,
        tuning,
        propose_steps=max(0, int(raw_k)),
        future_map_capacity=fmap_cap,
        sharded_head=sharded_head,
    )
    return Glm53TwoGraphCoordinator(model, max_in_flight=max_in_flight, sync_debug=sync_debug, name="glm53_real_2graph")
