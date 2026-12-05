# -*- coding: utf-8 -*-
"""Qwen3.8 TPU 2-Graph Spec Decode adapter (Graph 1 verify -> Graph 2 greedy accept + MTP propose + FutureMap)."""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.gdn import state_rollback as gdn_rb
from rtp_llm.tpu.worker.modules.speculative import mtp as q_mtp
from rtp_llm.tpu.worker.runtime import async_chain, on_device_accept, spmd_mesh
from rtp_llm.tpu.protocol import (
    INPUT_CACHE_DEVICE_HIDDEN,
    INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_COMPUTE_LM_HEAD,
    INPUT_CU_SEQLENS,
    INPUT_IS_TARGET_VERIFY,
    INPUT_MODE,
    INPUT_RETURN_SAMPLED_TOKENS,
    INPUT_SEQ_LENS,
    INPUT_SKIP_WIRE_HIDDEN,
    MODE_DECODE,
    MTP_INPUT_REQUEST_SLOTS,
)
from rtp_llm.tpu.worker.runtime.runner_base import SampledOutputFuture
from rtp_llm.tpu.worker.runtime.spec_2graph_contracts import (
    Graph1Output,
    Graph2Request,
    Graph2Result,
    ITpuTwoGraphModel,
)

from . import batch_types as qbt, decode_opts


def _map_val(mapping: Any, key: str, default: Any = None) -> Any:
    if mapping is None:
        return default
    return mapping[key] if key in mapping else default


def _extract_g1_slots(runner: Any, inputs: Mapping[str, Any], num_seqs: int) -> List[int]:
    if MTP_INPUT_REQUEST_SLOTS in inputs and inputs[MTP_INPUT_REQUEST_SLOTS] is not None:
        raw = [int(s) for s in inputs[MTP_INPUT_REQUEST_SLOTS]]
        if len(raw) == num_seqs:
            return raw
    return runner._extract_state_slots(inputs, num_seqs)


def _infer_propose_step(runner: Any, num_seqs: int, total_tokens: int) -> int:
    cfg = runner.config if "config" in dir(runner) else None
    if cfg is not None:
        for k in ("propose_step", "propose_steps", "num_draft_tokens", "mtp_num_draft_tokens", "mtp_gen_num_per_cycle", "gen_num_per_cycle", "mtp_steps"):
            if k in cfg and cfg[k] is not None:
                val = int(cfg[k])
                if k in ("mtp_gen_num_per_cycle", "gen_num_per_cycle", "mtp_steps") and val > 0:
                    return max(0, val)
                return max(0, val)
    if num_seqs > 0 and total_tokens >= num_seqs and (total_tokens % num_seqs) == 0:
        return max(0, (total_tokens // num_seqs) - 1)
    return 1


def _validate_greedy_request(req: Graph2Request) -> None:
    np = qbt._np()
    if req.draft_probs is not None:
        raise async_chain.PreEnqueueError("Qwen3.8 2-graph greedy spec rejects non-None draft_probs")
    samp = req.sampling
    do_s = np.asarray(samp.do_sample, dtype=np.bool_)
    temp = np.asarray(samp.temperature, dtype=np.float32)
    if bool(np.any(do_s & (temp > np.float32(0.0)))):
        raise async_chain.PreEnqueueError("Qwen3.8 2-graph spec requires greedy sampling (do_sample=False or temperature=0)")


def _greedy_accept_jax(
    logits_or_toks: Any,
    draft_tokens: Any,
    spec_cap: Any,
    force_accept: Any,
    vocab_size: int,
    allow_mask: Any,
    row_indices: Any,
) -> Tuple[Any, Any, Any]:
    import jax.numpy as jnp

    batch_size = int(draft_tokens.shape[0])
    propose_step = int(draft_tokens.shape[1])
    req_rows = batch_size * (propose_step + 1)
    if logits_or_toks.ndim == 1:
        tgt_argmax = jnp.reshape(logits_or_toks[:req_rows].astype(jnp.int32), (batch_size, propose_step + 1))
    else:
        v_pad = int(logits_or_toks.shape[-1])
        logits_2d = logits_or_toks[:req_rows]
        if allow_mask is not None:
            logits_2d = on_device_accept.apply_packed_allow_mask_jax(logits_2d, allow_mask, row_indices, vocab_size)
        elif v_pad > vocab_size:
            logits_2d = jnp.where(
                jnp.arange(v_pad, dtype=jnp.int32) < jnp.int32(vocab_size),
                logits_2d,
                jnp.asarray(-jnp.inf, logits_2d.dtype),
            )
        tgt_argmax = jnp.argmax(jnp.reshape(logits_2d, (batch_size, propose_step + 1, v_pad)), axis=-1).astype(jnp.int32)

    draft_i32 = jnp.asarray(draft_tokens, dtype=jnp.int32)
    raw_cap = jnp.reshape(jnp.asarray(spec_cap, dtype=jnp.int32), (batch_size,))
    cap = jnp.clip(jnp.where(raw_cap < jnp.int32(0), jnp.int32(propose_step), raw_cap), 0, propose_step)
    f_acc = jnp.reshape(jnp.asarray(force_accept, dtype=jnp.bool_), (batch_size,))
    draft_valid = (draft_i32 >= jnp.int32(0)) & (draft_i32 < jnp.int32(vocab_size))
    within_cap = jnp.arange(propose_step, dtype=jnp.int32)[None, :] < cap[:, None]
    step_match = (f_acc[:, None] | ((tgt_argmax[:, :propose_step] == draft_i32) & draft_valid)) & within_cap
    cnt = jnp.sum(jnp.cumprod(step_match.astype(jnp.int32), axis=-1), axis=-1).astype(jnp.int32)
    accept_len = (cnt + jnp.int32(1)).astype(jnp.int32)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)
    bonus_tok = tgt_argmax[b_idx, cnt]
    pos_grid = jnp.arange(propose_step + 1, dtype=jnp.int32)[None, :]
    draft_pad = jnp.concatenate([draft_i32, jnp.zeros((batch_size, 1), dtype=jnp.int32)], axis=-1)
    accepted_tokens = jnp.where(
        pos_grid < cnt[:, None],
        draft_pad,
        jnp.where(pos_grid == cnt[:, None], bonus_tok[:, None], jnp.int32(0)),
    ).astype(jnp.int32)
    return accepted_tokens, accept_len, bonus_tok


class Qwen38TwoGraphAdapter:
    """``ITpuTwoGraphModel`` implementation bridging Qwen3.8 verify and MTP propose."""

    def __init__(self, runner: Any, *, sync_debug: bool = False) -> None:
        self._runner = runner
        self._sync_debug = bool(sync_debug)
        self._lock = threading.RLock()
        self._g1_meta: Dict[int, Dict[str, Any]] = {}
        self._accept_jits: Dict[Tuple[Any, ...], Any] = {}

    def _run_greedy_accept(
        self,
        logits_dev: Any,
        req: Graph2Request,
        vocab_size: int,
    ) -> Tuple[Any, Any, Any]:
        import jax
        import jax.numpy as jnp

        if logits_dev.ndim == 1 and req.allow_mask is not None:
            raise async_chain.PreEnqueueError(
                "Qwen3.8 2-graph packed allow_mask requires full logits in Graph 1 (set return_sampled_tokens=False)"
            )
        has_mask = req.allow_mask is not None
        pm_arr = jnp.asarray(req.allow_mask.packed_allow_mask, dtype=jnp.int32) if has_mask else None
        ri_arr = jnp.asarray(req.allow_mask.logits_row_indices, dtype=jnp.int32) if has_mask else None
        am_cap = req.allow_mask.spec_cap if has_mask else None
        eff_cap = req.spec_cap if am_cap is None else (am_cap if req.spec_cap is None else qbt._np().minimum(qbt._np().asarray(req.spec_cap, qbt._np().int32), qbt._np().asarray(am_cap, qbt._np().int32)))
        if eff_cap is None:
            eff_cap = qbt._np().full((int(req.draft_tokens.shape[0]),), int(req.draft_tokens.shape[1]), dtype=qbt._np().int32)

        key = (
            tuple(int(d) for d in logits_dev.shape),
            str(logits_dev.dtype),
            tuple(int(d) for d in req.draft_tokens.shape),
            int(vocab_size),
            has_mask,
            (tuple(int(d) for d in pm_arr.shape) if pm_arr is not None else ()),
            (tuple(int(d) for d in ri_arr.shape) if ri_arr is not None else ()),
        )
        fn = self._accept_jits[key] if key in self._accept_jits else None
        if fn is None:
            def _fn(lg: Any, dt: Any, sc: Any, fa: Any, pm: Any, ri: Any, _v: int = int(vocab_size)) -> Tuple[Any, Any, Any]:
                return _greedy_accept_jax(lg, dt, sc, fa, _v, pm, ri)

            fn = jax.jit(_fn)
            self._accept_jits[key] = fn

        repl = self._runner._decode_rs._repl if self._runner._decode_rs is not None else None
        put_r = (lambda a: self._runner._decode_rs._put(a, repl)) if self._runner._decode_rs is not None else (lambda a: jnp.asarray(a))
        dt_d = put_r(qbt._np().asarray(req.draft_tokens, dtype=qbt._np().int32))
        sc_d = put_r(qbt._np().asarray(eff_cap, dtype=qbt._np().int32))
        fa_d = put_r(qbt._np().asarray(req.sampling.force_accept, dtype=qbt._np().bool_))
        return fn(logits_dev, dt_d, sc_d, fa_d, pm_arr, ri_arr)

    def _commit_per_token_gdn_if_ready(self, rs: Any, slots: Sequence[int], accept_len_list: Sequence[int]) -> None:
        if rs is None or "_verify_rb" not in dir(rs) or rs._verify_rb is None:
            return
        vrb = rs._verify_rb
        if "mode" not in dir(vrb) or vrb.mode != "per_token" or "_rb" not in dir(vrb):
            return
        rb = vrb._rb
        if type(rb) is not gdn_rb.PerTokenVerifyRollback:
            return
        import jax.numpy as jnp

        records = rb._tok_records if "_tok_records" in dir(rb) else {}
        if not records:
            return
        for s_i, slot in enumerate(slots):
            sl = int(slot)
            if sl <= 0 or sl not in records:
                continue
            acc_i = max(0, int(accept_len_list[s_i]))
            rec = records.pop(sl)
            acc_d = jnp.asarray([acc_i], dtype=jnp.int32)
            for knd, lyr, pre_a, post_a in rec.entries:
                tgt = rs._store._by_kind[knd][int(lyr)]
                chosen = gdn_rb.select_captured_states(jnp, pre_a[None, ...], post_a[None, ...], acc_d)[0]
                rs._store._by_kind[knd][int(lyr)] = tgt.at[sl].set(chosen.astype(tgt.dtype))

    def run_graph1_verify(self, inputs: Mapping[str, Any]) -> Graph1Output:
        """Run Graph 1 target verify pass, keeping hidden/aux/logits strictly on device."""
        runner = self._runner
        if not runner._plan_ready:
            raise RuntimeError("Qwen38TwoGraphAdapter.run_graph1_verify before runner.init_plan()")
        runner._ensure_executors()
        g1_in: Dict[str, Any] = dict(inputs)
        if INPUT_MODE not in g1_in:
            g1_in[INPUT_MODE] = MODE_DECODE
        g1_in[INPUT_CAPTURE_AUX_HIDDEN] = True
        g1_in[INPUT_CACHE_DEVICE_HIDDEN] = True
        g1_in[INPUT_SKIP_WIRE_HIDDEN] = True
        g1_in[INPUT_COMPUTE_LM_HEAD] = True
        g1_in[INPUT_IS_TARGET_VERIFY] = True
        if INPUT_RETURN_SAMPLED_TOKENS not in g1_in:
            g1_in[INPUT_RETURN_SAMPLED_TOKENS] = False

        fut, dev_out, meta = runner._dispatch_step(g1_in)
        if SampledOutputFuture in type(fut).__mro__:
            hidden_dev = fut.hidden_device
            aux_dev = fut.aux_device
            if fut._logits_fut is not None:
                logits_fut = fut._logits_fut
                logits_dev = logits_fut.array if "array" in dir(logits_fut) else logits_fut.device_get()
            elif fut._sampled_tokens_fut is not None:
                s_fut = fut._sampled_tokens_fut
                logits_dev = s_fut.array if "array" in dir(s_fut) else s_fut.device_get()
            else:
                raise RuntimeError("Graph 1 SampledOutputFuture produced neither logits nor sampled_tokens")
        else:
            hidden_dev = fut
            aux_dev = dev_out
            logits_dev = dev_out

        num_seqs = int(meta.num_seqs) if int(meta.num_seqs) > 0 else len(_map_val(g1_in, INPUT_SEQ_LENS, _map_val(g1_in, "seq_lens", ())))
        total_tokens = int(meta.total_tokens)
        cu_q = _map_val(g1_in, INPUT_CU_SEQLENS, _map_val(g1_in, "cu_seqlens", None))
        if cu_q is None and num_seqs > 0 and (total_tokens % num_seqs) == 0:
            step_q = total_tokens // num_seqs
            cu_q = [i * step_q for i in range(num_seqs + 1)]
        slots = _extract_g1_slots(runner, g1_in, num_seqs) if num_seqs > 0 else []
        p_step = _infer_propose_step(runner, num_seqs, total_tokens)
        vocab_sz = int(runner.qwen38_config.vocab_size)
        dp_sz = int(runner._decode_rs._n) if runner._decode_rs is not None else 1
        with self._lock:
            self._g1_meta[id(hidden_dev)] = {
                "num_seqs": num_seqs,
                "total_tokens": total_tokens,
                "cu_q": list(int(x) for x in (cu_q or ())),
                "slots": list(int(s) for s in slots),
                "vocab_size": vocab_sz,
            }
        return Graph1Output(
            hidden_dev=hidden_dev,
            logits_dev=logits_dev,
            aux_dev=aux_dev,
            propose_step=p_step,
            vocab_size=vocab_sz,
            num_seqs=num_seqs,
            total_tokens=total_tokens,
            dp_size=dp_sz,
            dp_ranks=None,
        )

    def run_graph2_spec(
        self,
        req: Graph2Request,
        hidden_dev: Any,
        logits_dev: Any,
        aux_dev: Optional[Any] = None,
    ) -> Graph2Result:
        """Run Graph 2 on-device greedy verification + accepted-prefix MTP proposal."""
        _validate_greedy_request(req)
        runner = self._runner
        with self._lock:
            meta_g1 = self._g1_meta.pop(id(hidden_dev), None)
        batch = int(req.draft_tokens.shape[0])
        p = int(req.draft_tokens.shape[1])
        vocab_sz = (
            int(req.allow_mask.vocab_size)
            if req.allow_mask is not None
            else (int(meta_g1["vocab_size"]) if meta_g1 is not None else int(runner.qwen38_config.vocab_size))
        )
        accepted_dev, accept_len_dev, bonus_dev = self._run_greedy_accept(logits_dev, req, vocab_sz)

        rs = runner._decode_rs
        slots = (
            [int(s) for s in req.request_slots]
            if req.request_slots
            else ([int(s) for s in meta_g1["slots"]] if meta_g1 is not None else [i + 1 for i in range(batch)])
        )
        cu_q = meta_g1["cu_q"] if (meta_g1 is not None and len(meta_g1["cu_q"]) == batch + 1) else [s * (p + 1) for s in range(batch + 1)]

        can_mtp = bool(
            runner.mtp_enabled
            and int(req.propose_steps) >= 1
            and req.draft_block_tables is not None
            and req.draft_kv_lens is not None
            and aux_dev is not None
        )
        if not can_mtp:
            np = qbt._np()
            if rs is not None and "_verify_rb" in dir(rs):
                al_np = np.asarray(spmd_mesh.to_host_np(None, accept_len_dev), dtype=np.int32).reshape(batch)
                self._commit_per_token_gdn_if_ready(rs, slots, al_np.tolist())
            next_draft = bonus_dev[:, None]
            return Graph2Result(accepted_tokens=accepted_dev, accept_len=accept_len_dev, next_draft_tokens=next_draft)

        np = qbt._np()
        acc_np = np.asarray(spmd_mesh.to_host_np(None, accepted_dev), dtype=np.int32)
        al_np = np.asarray(spmd_mesh.to_host_np(None, accept_len_dev), dtype=np.int32).reshape(batch)
        if rs is not None and "_verify_rb" in dir(rs):
            self._commit_per_token_gdn_if_ready(rs, slots, al_np.tolist())

        acc_rows: List[List[int]] = []
        src_rows: List[int] = []
        for s in range(batch):
            k_acc = max(1, int(al_np[s]))
            acc_rows.append([int(v) for v in acc_np[s, :k_acc]])
            base_s = int(cu_q[s])
            src_rows.extend(base_s + k for k in range(k_acc))

        paired = q_mtp.DevicePairedHiddens(aux_dev, rows=tuple(src_rows))
        face = runner._mtp_face()
        d_bts = [[int(b) for b in row] for row in req.draft_block_tables]
        d_kvl = [int(k) for k in req.draft_kv_lens]
        res, _first, _, _ = face.commit_and_propose_device(
            acc_rows,
            paired,
            d_bts,
            d_kvl,
            int(req.propose_steps),
            skip_topk=True,
            state_slots=slots,
        )
        next_draft = res.draft_ids_device if res.draft_ids_device is not None else bonus_dev[:, None]
        return Graph2Result(accepted_tokens=accepted_dev, accept_len=accept_len_dev, next_draft_tokens=next_draft)

    def update_future_map(
        self,
        request_slots: Sequence[int],
        accepted_tokens: Any,
        accept_len: Any,
        next_draft_tokens: Any,
    ) -> None:
        del accepted_tokens, accept_len
        runner = self._runner
        sub = runner.token_substitutor if "token_substitutor" in dir(runner) else None
        if sub is None or not sub.enabled or not request_slots:
            return
        import jax

        np = qbt._np()
        sl_np = np.asarray([int(s) for s in request_slots], dtype=np.int32).reshape(-1)
        toks = next_draft_tokens
        if "ndim" in dir(toks) and int(toks.ndim) == 2 and int(sub.layout.row_width) == 1:
            toks = toks[:, 0]
        sh = runner._mtp_round_future_map_sharding()
        sl_arg = spmd_mesh.put_to_target(jax, sl_np, sh) if sh is not None else sl_np
        runner.update_device_future_map(sl_arg, toks, sharding_or_device=sh)

    def on_async_reset(self) -> None:
        with self._lock:
            self._g1_meta.clear()
            self._accept_jits.clear()


def maybe_create_qwen38_two_graph_coordinator(
    runner: Any,
    opts: Optional[decode_opts.Qwen38DecodeOpts] = None,
) -> Any:
    """Create ``TwoGraphSpecCoordinator`` for Qwen3.8 when ``decode_spec_round='on_device_greedy'`` or ``enable_2graph_spec=True``."""
    cfg = runner.config if "config" in dir(runner) and runner.config is not None else {}
    d_opts = opts if opts is not None else decode_opts.parse_decode_opts(cfg)
    raw_en = _map_val(cfg, "enable_2graph_spec", False)
    enabled = (d_opts.spec_round == "on_device_greedy") or bool(raw_en)
    if not enabled:
        return None
    from rtp_llm.tpu.worker.runtime.spec_2graph import TwoGraphSpecCoordinator

    raw_if = _map_val(cfg, "two_graph_max_in_flight", 2)
    max_if = max(1, int(2 if raw_if is None else raw_if))
    sync_dbg = bool(_map_val(cfg, "two_graph_sync_debug", runner._sync_debug if "_sync_debug" in dir(runner) else False))
    adapter = Qwen38TwoGraphAdapter(runner, sync_debug=sync_dbg)
    return TwoGraphSpecCoordinator(adapter, max_in_flight=max_if, sync_debug=sync_dbg, name="qwen38_2graph_spec")


__all__ = [
    "Qwen38TwoGraphAdapter",
    "maybe_create_qwen38_two_graph_coordinator",
]
