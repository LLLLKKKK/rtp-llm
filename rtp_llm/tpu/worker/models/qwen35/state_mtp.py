# -*- coding: utf-8 -*-
"""Qwen3.5 MTP draft proposer bound to ``FixedBlockTableSSOT`` and hybrid dispatch helpers."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import MODE_PREFILL, WorkerRequestError
from rtp_llm.tpu.worker.core.fixed_block_table import FixedBlockTableSSOT, PoolSSOTSpec
from rtp_llm.tpu.worker.models.qwen35.config import Qwen35Config, TAG_DRAFT_KV, _m, rope_cos_sin_device
from rtp_llm.tpu.worker.models.qwen35.exec_prefill import _eval_ffn_layer, _full_attn_block
from rtp_llm.tpu.worker.models.qwen35.weights import (
    MtpFaceWeights,
    SpmdDraftKvPool,
    SpmdStageWeights,
    build_draft_kv_pool,
    load_mtp_face_weights,
)
from rtp_llm.tpu.worker.modules.base import linear as mod_linear, norms as mod_norms, sampling as mod_sampling
from rtp_llm.tpu.worker.modules.speculative import mtp as mod_mtp
from rtp_llm.tpu.worker.runtime import (
    aot_compile as rt_aot,
    batch_meta as rt_meta,
    layer_compile as rt_lc,
    spmd_mesh as rt_mesh,
)
from rtp_llm.tpu.worker.runtime.spmd_runner import resolve_spmd_plan
from rtp_llm.tpu.worker.weights import spec_bind as w_sb

fresh_request_rows = rt_meta.fresh_request_rows
request_row_keys = rt_meta.request_row_keys


def _pick_mtp_bucket(val: int, buckets: Sequence[int]) -> int:
    for b in sorted(int(x) for x in buckets if int(x) > 0):
        if b >= val:
            return b
    p = 1
    while p < val:
        p <<= 1
    return p


class Q35SpmdMtpProposer(mod_mtp.MtpDraftRunnerBase):
    def __init__(
        self,
        weights: MtpFaceWeights,
        pool: SpmdDraftKvPool,
        mesh: Any,
        *,
        ep_size: int = 1,
        p_max: Optional[int] = None,
        pool_lock: Any = None,
    ) -> None:
        self.w, self.pool, self.cfg, self.mesh = weights, pool, weights.cfg, mesh
        self.ep_size = max(1, int(ep_size))
        self._p_max = max(
            1,
            int(p_max)
            if p_max is not None
            else min(pool.num_pages, -(-self.cfg.max_position_embeddings // max(1, pool.page_tokens))),
        )
        self._ssot = FixedBlockTableSSOT(
            PoolSSOTSpec(
                tag=TAG_DRAFT_KV,
                num_blocks=max(1, pool.num_pages),
                page_tokens=max(1, pool.page_tokens),
                p_max=self._p_max,
                s_max=256,
                t_max=4096,
                kv_ranks=1,
            )
        )
        self.compiled_propose_buckets: List[Any] = []
        self.compiled_commit_buckets: List[Any] = []
        self._step_jits: Dict[Any, Any] = {}
        self._logit_jit: Any = None
        self._layer_exec = self.layer_exec = rt_lc.CompiledLayerExecutor(label="qwen35_mtp")
        self._batch_buckets: Tuple[int, ...] = (1, 2, 4, 8, 16, 32)
        self._tok_buckets: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
        self._pool_lock: Any = threading.RLock() if pool_lock is None else pool_lock
        kv = pool.kv_pages if pool is not None else None
        devs = (
            tuple(kv.devices())
            if (kv is not None and mod_mtp._is_jax_array(kv))
            else (tuple(mesh.devices.flat) if (mesh is not None and "devices" in dir(mesh)) else ())
        )
        self._kv_ref_devs, self._primary_dev_cached = devs, (devs[0] if devs else None)
        self._kv_ref_sharding = kv.sharding if (kv is not None and mod_mtp._is_jax_array(kv) and "sharding" in dir(kv)) else None
        npages = max(1, int(pool.num_pages))
        self._pps_buckets: Tuple[int, ...] = tuple(sorted({min(npages, p) for p in (8, 32, 128, npages) if p > 0})) or (npages,)

    def _lock(self) -> Any:
        lk = self._pool_lock if "_pool_lock" in dir(self) else None
        return lk if lk is not None else nullcontext()

    def pack_block_tables(self, block_tables: Sequence[Sequence[int]]) -> Any:
        n_seq = len(block_tables)
        p_act = max((len(r) for r in block_tables), default=0)
        if p_act > self._p_max:
            raise ValueError(f"draft block_tables width {p_act} > p_max={self._p_max}")
        self._ssot._clear_prior_footprint(0, n_seq, p_act, 0, 1)
        if n_seq > 0 and p_act > 0:
            self._ssot._fill_bt_inplace(0, n_seq, p_act, block_tables)
        self._ssot._prev_active_rows[0] = n_seq
        self._ssot._prev_active_cols[0] = p_act
        return self._ssot._host_bt[0, :n_seq, : self._p_max]

    def _w_tuple(self) -> Tuple[Any, ...]:
        return (self.w.embed, self.w.enorm, self.w.hnorm, self.w.fc_t, self.w.layer, self.w.final_norm)

    def _draft_layer_jax(
        self,
        tok_ids: Any,
        positions: Any,
        paired_h: Any,
        cu_q: Any,
        kv_lens: Any,
        bt: Any,
        kv_pages: Any,
        wt: Tuple[Any, ...],
        *,
        is_prefill: bool,
    ) -> Tuple[Any, Any]:
        jax, lax, jnp = w_sb.require_worker_jax()
        emb, enorm, hnorm, fc_t, ld, fn_w = wt
        fused = mod_mtp.mtp_fuse_hidden_embed(
            emb[jnp.asarray(tok_ids, jnp.int32)].astype(jnp.bfloat16),
            jnp.asarray(paired_h, jnp.bfloat16),
            enorm,
            hnorm,
            fc_t,
            eps=self.cfg.rms_norm_eps,
            embed_first=True,
            zero_centered=True,
            jnp=jnp,
            lax=lax,
        )
        n_tok, n_seq = int(fused.shape[0]), int(bt.shape[0])
        cos, sin = rope_cos_sin_device(
            jnp.asarray(positions, jnp.int32), self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta, jnp
        )
        xn = mod_norms.zero_centered_rms_norm(fused, ld.ln1, eps=self.cfg.rms_norm_eps, out_dtype=fused.dtype, jnp=jnp, lax=lax)
        sl_in = (
            jnp.asarray(kv_lens, jnp.int32) - (jnp.asarray(cu_q, jnp.int32)[1:] - jnp.asarray(cu_q, jnp.int32)[:-1])
            if is_prefill
            else jnp.asarray(kv_lens, jnp.int32)
        )
        attn_o, kv_u = _full_attn_block(
            xn,
            ld,
            self.cfg,
            self.cfg,
            kv_pages,
            cos,
            sin,
            is_prefill,
            0 if is_prefill else n_seq,
            sl_in,
            jnp.asarray(cu_q, jnp.int32) if is_prefill else None,
            jnp.asarray(bt, jnp.int32),
            n_seq,
            n_tok,
            None,
            1,
            None,
            1,
            float(self.cfg.head_dim) ** -0.5,
            jnp,
            lax,
        )
        h = fused + attn_o
        out = h + _eval_ffn_layer(
            mod_norms.zero_centered_rms_norm(h, ld.ln2, eps=self.cfg.rms_norm_eps, out_dtype=h.dtype, jnp=jnp, lax=lax),
            ld,
            self.cfg.is_moe,
            self.cfg.num_experts_per_tok,
            self.cfg.num_experts,
            None,
            1,
            None,
            1,
            True,
            jax,
            jnp,
            lax,
        )
        return mod_norms.zero_centered_rms_norm(out, fn_w, eps=self.cfg.rms_norm_eps, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax), kv_u

    def _step_body_jax(self, tok_ids: Any, positions: Any, paired_h: Any, kv_lens: Any, bt: Any, kv_pages: Any, wt: Tuple[Any, ...]) -> Tuple[Any, Any]:
        import jax.numpy as jnp

        h_out, kv_u = self._draft_layer_jax(tok_ids, positions, paired_h, None, kv_lens, bt, kv_pages, wt, is_prefill=False)
        return h_out.astype(jnp.asarray(paired_h).dtype), kv_u

    def _commit_body_jax(self, tok_ids: Any, positions: Any, paired_h: Any, cu_q: Any, kv_lens: Any, bt: Any, kv_pages: Any, wt: Tuple[Any, ...]) -> Tuple[Any, Any]:
        return self._draft_layer_jax(tok_ids, positions, paired_h, cu_q, kv_lens, bt, kv_pages, wt, is_prefill=True)

    def _step(self, token_ids: Sequence[int], positions: Sequence[int], paired_hiddens: Any, cu_q: Sequence[int], kv_lens: Sequence[int], block_tables: Sequence[Sequence[int]], tag: str) -> Any:
        import numpy as np

        jax, _, _ = w_sb.require_worker_jax()
        n_tok, n_seq, bt_np = len(token_ids), len(kv_lens), self.pack_block_tables(block_tables)
        all_dec = all((int(cu_q[i + 1]) - int(cu_q[i])) == 1 for i in range(n_seq))
        ph_in = paired_hiddens if mod_mtp._is_jax_array(paired_hiddens) else np.asarray(paired_hiddens, np.float32)
        ck = (tag, n_seq, n_tok, int(bt_np.shape[1]), all_dec)
        if (fn := _m(self._step_jits, ck)) is None:
            fn = self._step_jits.setdefault(
                ck,
                rt_aot.step_jit(jax, donate_argnums=(6,))(
                    lambda t, p, ph, cq, kl, bt, kv, wt, _pre=(not all_dec): self._draft_layer_jax(t, p, ph, cq, kl, bt, kv, wt, is_prefill=_pre)
                ),
            )
        with self._lock():
            out, self.pool.kv_pages = fn(
                np.asarray(list(token_ids), np.int32),
                np.asarray(list(positions), np.int32),
                ph_in,
                np.asarray(list(cu_q), np.int32),
                np.asarray(list(kv_lens), np.int32),
                bt_np,
                self.pool.kv_pages,
                self._w_tuple(),
            )
            bl = self.compiled_propose_buckets if tag == "prop" else self.compiled_commit_buckets
            if (bk := (tag, n_seq, n_tok)) not in bl:
                bl.append(bk)
        return out

    def draft_step_forward(self, tids: Sequence[int], pos: Sequence[int], ph: Any, cu: Sequence[int], kvl: Sequence[int], bt: Sequence[Sequence[int]], step: int) -> Any:
        del step
        return self._step(tids, pos, ph, cu, kvl, bt, "prop")

    def draft_commit_forward(self, tids: Sequence[int], pos: Sequence[int], ph: Any, cu: Sequence[int], kvl: Sequence[int], bt: Sequence[Sequence[int]], de: int) -> Any:
        del de
        return self._step(tids, pos, ph, cu, kvl, bt, "comm")

    def compute_logits(self, h: Any) -> Any:
        if self._logit_jit is None:
            jax, lax, jnp = w_sb.require_worker_jax()
            self._logit_jit = rt_aot.step_jit(jax)(
                lambda x, lm: mod_linear.bf16_dot(jnp.asarray(x, jnp.bfloat16), lm, transpose_rhs=True, out_dtype=jnp.float32, lax=lax, jnp=jnp)
            )
        return self._logit_jit(h, self.w.lm_head)

    def greedy_sample(self, h: Any) -> List[int]:
        return mod_mtp.mtp_greedy_sample_chunked(h, self.w.lm_head)

    def sample_tokens(self, h: Any, *, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, rng_key: Any = None, chunk_rows: int = 4096) -> Any:
        return self.sample_tokens_with_lm_head(h, self.w.lm_head, temperature=temperature, top_k=top_k, top_p=top_p, rng_key=rng_key, chunk_rows=chunk_rows)

    def _primary_dev(self) -> Any:
        if "_primary_dev_cached" in dir(self) and self._primary_dev_cached is not None:
            return self._primary_dev_cached
        return next(iter(self.pool.kv_pages.devices()))

    def _align_arr(self, arr: Any, jax: Any) -> Any:
        if not mod_mtp._is_jax_array(arr):
            return arr
        if "_kv_ref_devs" in dir(self) and self._kv_ref_devs:
            if len(self._kv_ref_devs) != 1:
                return arr
            d0 = self._kv_ref_devs[0]
            a_devs = tuple(arr.devices())
            if len(a_devs) == 1 and a_devs[0] == d0:
                return arr
            shards = arr.addressable_shards
            if shards and tuple(int(d) for d in shards[0].data.shape) == tuple(int(d) for d in arr.shape):
                hit = next((s.data for s in shards if s.device == d0), shards[0].data)
                return hit if hit.device == d0 else jax.device_put(hit, d0)
            return jax.device_put(arr, d0)
        return mod_mtp.align_array_to_ref(arr, self.pool.kv_pages, jax)

    def _gather_pad_2d(self, arr: Any, rows: Optional[Sequence[int]], n_real: int, t_pad: int, jax: Any) -> Any:
        import numpy as np

        _, _, jnp = w_sb.require_worker_jax()
        aligned = self._align_arr(arr, jax)
        src_n, h_dim = int(aligned.shape[0]), int(aligned.shape[1])
        idx_list = list(range(n_real)) if rows is None else [int(r) for r in rows[:n_real]]
        if rows is None and src_n == t_pad == n_real:
            return aligned
        idx_np = np.zeros((t_pad,), dtype=np.int32)
        msk_np = np.zeros((t_pad,), dtype=np.bool_)
        idx_np[:n_real] = idx_list
        msk_np[:n_real] = True
        ck = ("gp2d", src_n, h_dim, str(aligned.dtype), t_pad)
        if (fn := _m(self._step_jits, ck)) is None:
            fn = self._step_jits.setdefault(
                ck,
                rt_aot.step_jit(jax)(lambda a, ix, mk: jnp.where(mk[:, None], a[ix], jnp.zeros((1, h_dim), a.dtype))),
            )
        d0 = self._primary_dev()
        return fn(aligned, jax.device_put(idx_np, d0), jax.device_put(msk_np, d0))

    def _slice_batch_arr(self, jax: Any, arr: Any, n: int) -> Any:
        return arr if int(arr.shape[0]) == n else mod_sampling._slice_rows(jax, arr, n)

    def _pack_bt_padded(self, block_tables: Sequence[Sequence[int]], b_pad: int, pps_pad: int) -> Any:
        import numpy as np

        n_seq = len(block_tables)
        p_act = max((len(r) for r in block_tables), default=0)
        if b_pad <= self._ssot.spec.s_max and pps_pad <= self._p_max:
            self._ssot._clear_prior_footprint(0, b_pad, pps_pad, 0, 1)
            if n_seq > 0 and p_act > 0:
                self._ssot._fill_bt_inplace(0, n_seq, min(pps_pad, p_act), block_tables)
            self._ssot._prev_active_rows[0] = b_pad
            self._ssot._prev_active_cols[0] = pps_pad
            return self._ssot._host_bt[0, :b_pad, :pps_pad]
        out = np.full((b_pad, pps_pad), -1, dtype=np.int32)
        for i, row in enumerate(block_tables):
            cols = [int(b) for b in row[:pps_pad]]
            out[i, : len(cols)] = cols
        return out

    def _prepare_commit_inputs(
        self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], jax: Any,
    ) -> Tuple[Any, Any, Any, Any, Any, Any, Any, List[int], List[int], List[int], int, int, int, int]:
        import numpy as np

        flat_t, pos, cu_q, kv_lens, last_i, a_lens = mod_mtp.build_commit_batch_meta(accepted_tokens, draft_kv_lens)
        batch, sum_real = len(a_lens), len(flat_t)
        b_pad = _pick_mtp_bucket(batch, self._batch_buckets)
        t_pad = _pick_mtp_bucket(max(sum_real, b_pad), self._tok_buckets)
        pps_pad = _pick_mtp_bucket(max(1, max((len(r) for r in block_tables), default=1)), self._pps_buckets)
        if type(paired_hiddens) is mod_mtp.DevicePairedHiddens:
            ph_in = self._gather_pad_2d(paired_hiddens.tensor, paired_hiddens.rows, sum_real, t_pad, jax)
        elif mod_mtp._is_jax_array(paired_hiddens):
            ph_in = self._gather_pad_2d(paired_hiddens, None, sum_real, t_pad, jax)
        else:
            _, _, jnp = w_sb.require_worker_jax()
            paired = np.asarray(mod_mtp.flatten_paired_hiddens(paired_hiddens), np.float32)
            ph_pad = np.zeros((t_pad, int(paired.shape[1])), dtype=np.float32)
            ph_pad[:sum_real] = paired[:sum_real]
            ph_in = jax.device_put(ph_pad.astype(jnp.bfloat16.dtype), self._primary_dev())
        ft_pad, pos_pad = np.zeros((t_pad,), dtype=np.int32), np.zeros((t_pad,), dtype=np.int32)
        ft_pad[:sum_real], pos_pad[:sum_real] = flat_t, pos
        cu_pad = list(cu_q) + [sum_real] * (b_pad - batch)
        kvl_pad = list(kv_lens) + [0] * (b_pad - batch)
        li_pad = list(last_i) + [0] * (b_pad - batch)
        bt_np = self._pack_bt_padded(block_tables, b_pad, pps_pad)
        return (
            ft_pad, ph_in, pos_pad, np.asarray(cu_pad, np.int32),
            np.asarray(kvl_pad, np.int32), np.asarray(li_pad, np.int32), bt_np,
            cu_q, kv_lens, a_lens, batch, b_pad, t_pad, sum_real,
        )

    def propose(self, tokens: Sequence[int], kv_state: Any, num_tokens: int, return_logits: bool = False) -> mod_mtp.MtpProposalResult:
        import numpy as np

        jax, _, _ = w_sb.require_worker_jax()
        ks = kv_state if type(kv_state) is mod_mtp.DraftKVState else mod_mtp.DraftKVState(kv_state.block_tables, kv_state.draft_kv_lens, kv_state.seed_hiddens)
        p, batch = int(num_tokens), len(tokens)
        if p < 1:
            raise ValueError(f"num_tokens must be >= 1, got {num_tokens!r}")
        tables, base = [[int(b) for b in r] for r in ks.block_tables], [int(x) for x in ks.draft_kv_lens]
        if len(tables) != batch or len(base) != batch or ks.seed_hiddens is None:
            raise ValueError(f"invalid kv_state for batch={batch}")
        b_pad = _pick_mtp_bucket(batch, self._batch_buckets)
        pps_pad = _pick_mtp_bucket(max(1, max((len(r) for r in tables), default=1)), self._pps_buckets)
        tok_pad = np.zeros((b_pad,), np.int32)
        tok_pad[:batch] = [int(t) for t in tokens]
        base_pad = np.zeros((b_pad,), np.int32)
        base_pad[:batch] = base
        bt_np, steps = self._pack_bt_padded(tables, b_pad, pps_pad), p - 1
        with self._lock():
            if mod_mtp._is_jax_array(ks.seed_hiddens):
                sh_in = self._gather_pad_2d(ks.seed_hiddens, None, batch, b_pad, jax)
            else:
                sh_raw = np.asarray(ks.seed_hiddens, np.float32)
                sh_in = np.zeros((b_pad, int(sh_raw.shape[1])), np.float32)
                sh_in[:batch] = sh_raw[:batch]
            ids_out, hid_out, self.pool.kv_pages = mod_mtp.compiled_mtp_propose_steps(
                self._step_body_jax, self.w.lm_head, tok_pad, sh_in,
                self.pool.kv_pages, base_pad, bt_np, steps,
                weights=self._w_tuple(), donate_kv=True, cache_key=("q35_mtp", id(self), b_pad, pps_pad),
            )
            if (bk := ("prop", b_pad, b_pad)) not in self.compiled_propose_buckets:
                self.compiled_propose_buckets.append(bk)
        ids_b, hid_b = self._slice_batch_arr(jax, ids_out, batch), self._slice_batch_arr(jax, hid_out, batch)
        step_logits = self.compute_logits(hid_b) if (return_logits and steps > 0) else None
        return mod_mtp.MtpProposalResult(ids_b, hid_b, [base[i] + steps for i in range(batch)], step_logits)

    def commit(
        self,
        accepted_tokens: Sequence[Sequence[int]],
        paired_hiddens: Any,
        block_tables: Sequence[Sequence[int]],
        draft_kv_lens: Sequence[int],
        *,
        mm_features: Any = None,
        mm_feature_locs: Any = None,
        last_only_rows: bool = False,
    ) -> mod_mtp.MtpCommitResult:
        if mm_features is not None or (mm_feature_locs is not None and len(mm_feature_locs) > 0):
            raise WorkerRequestError("Qwen3.5 MTP draft commit does not support multimodal features")
        import numpy as np

        jax, _, _ = w_sb.require_worker_jax()
        with self._lock():
            ft_a, ph_in, pos_a, cu_a, kvl_a, li_a, bt_np, cu_q, _, a_lens, batch, b_pad, t_pad, sum_real = self._prepare_commit_inputs(
                accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, jax,
            )
            ck = ("commit_g", t_pad, b_pad, int(bt_np.shape[1]), str(ph_in.dtype))
            if (fn := _m(self._step_jits, ck)) is None:
                def _cg(acc_t: Any, p_hid: Any, p_a: Any, c_a: Any, kl_a: Any, l_a: Any, kv_in: Any, tbl_a: Any, lm_w: Any, wt: Tuple[Any, ...]) -> Tuple[Any, Any, Any, Any]:
                    import jax.numpy as jnp

                    c_hid, kv_u = self._commit_body_jax(acc_t, p_a, p_hid, c_a, kl_a, tbl_a, kv_in, wt)
                    lh = c_hid[jnp.asarray(l_a, jnp.int32)]
                    return c_hid, mod_sampling.greedy_sample_chunked_jax(lh, lm_w), lh, kv_u
                fn = self._step_jits.setdefault(ck, rt_aot.step_jit(jax, donate_argnums=(6,))(_cg))
            c_hid, first_t, last_h, self.pool.kv_pages = fn(ft_a, ph_in, pos_a, cu_a, kvl_a, li_a, self.pool.kv_pages, bt_np, self.w.lm_head, self._w_tuple())
            if (bk := ("comm", b_pad, t_pad)) not in self.compiled_commit_buckets:
                self.compiled_commit_buckets.append(bk)
        ft_list = [int(v) for v in np.asarray(jax.device_get(first_t)).tolist()[:batch]]
        lh_host = np.ascontiguousarray(np.asarray(rt_mesh.to_host_np(jax, last_h))[:batch])
        if last_only_rows:
            h_rows = [np.ascontiguousarray(lh_host[i : i + 1]) for i in range(batch)]
        else:
            c_host = np.asarray(rt_mesh.to_host_np(jax, c_hid))[:sum_real]
            h_rows = [np.ascontiguousarray(c_host[cu_q[i] : cu_q[i + 1]]) for i in range(batch)]
        return mod_mtp.MtpCommitResult(h_rows, ft_list, lh_host, None, a_lens)

    def prewarm_commit(self, *, batch_buckets: Sequence[int], tok_buckets: Sequence[int], src_row_buckets: Sequence[int] = ()) -> None:
        import numpy as np

        jax, _, jnp = w_sb.require_worker_jax()
        bks = tuple(sorted({int(b) for b in batch_buckets if int(b) > 0} or {1}))
        tks = tuple(sorted({int(t) for t in tok_buckets if int(t) > 0} or {128}))
        npages = max(1, int(self.pool.num_pages))
        self._batch_buckets, self._tok_buckets, self._pps_buckets = bks, tks, (npages,)
        d0, h_dim = self._primary_dev(), int(self.cfg.hidden_size)
        for sb in sorted({int(s) for s in (*src_row_buckets, *bks, *tks) if int(s) > 0}):
            dummy_s = jax.device_put(jnp.zeros((sb, h_dim), jnp.bfloat16), d0)
            for tk in tks:
                if tk <= sb:
                    self._gather_pad_2d(dummy_s, [0], min(1, sb), tk, jax)
        max_pre_tok = max(src_row_buckets) if src_row_buckets else max(tks)
        for bp in bks:
            bt_d = np.zeros((bp, npages), dtype=np.int32)
            for tk in tks:
                if tk < bp or (bp > 4 and tk > max_pre_tok):
                    continue
                ph_d = jax.device_put(jnp.zeros((tk, h_dim), jnp.bfloat16), d0)
                qb, rem = divmod(tk, bp)
                _ = self.commit([[0] * (qb + (1 if i < rem else 0)) for i in range(bp)], ph_d, bt_d.tolist(), [0] * bp)

    def commit_and_propose(
        self,
        accepted_tokens: Sequence[Sequence[int]],
        paired_hiddens: Any,
        block_tables: Sequence[Sequence[int]],
        draft_kv_lens: Sequence[int],
        num_tokens: int,
        *,
        defer_ids: bool = False,
        mm_features: Any = None,
        mm_feature_locs: Any = None,
    ) -> mod_mtp.MtpRoundResult:
        if mm_features is not None or (mm_feature_locs is not None and len(mm_feature_locs) > 0):
            raise WorkerRequestError("Qwen3.5 MTP draft commit_and_propose does not support multimodal features")
        jax, _, _ = w_sb.require_worker_jax()
        with self._lock():
            ft_a, ph_in, pos_a, cu_a, kvl_a, li_a, bt_np, cu_q, kv_lens, a_lens, batch, b_pad, t_pad, sum_real = self._prepare_commit_inputs(
                accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, jax,
            )
            c_hid, first_t, last_h, ids_out, hid_out, self.pool.kv_pages = mod_mtp.compiled_mtp_commit_and_propose(
                self._commit_body_jax, self._step_body_jax, self.w.lm_head,
                ft_a, ph_in, pos_a, cu_a, kvl_a, li_a, self.pool.kv_pages, bt_np, int(num_tokens),
                weights=self._w_tuple(), donate_kv=True,
                cache_key=("q35_mtp_cap", id(self), t_pad, b_pad, int(bt_np.shape[1]), str(ph_in.dtype)),
            )
            if (bk := ("comm", b_pad, t_pad)) not in self.compiled_commit_buckets:
                self.compiled_commit_buckets.append(bk)
            if (bk := ("prop", b_pad, b_pad)) not in self.compiled_propose_buckets:
                self.compiled_propose_buckets.append(bk)
        if defer_ids:
            ids_b, hid_b, last_b = ids_out, hid_out, last_h
            h_res, first_list = [], []
        else:
            ids_b = self._slice_batch_arr(jax, ids_out, batch)
            hid_b = self._slice_batch_arr(jax, hid_out, batch)
            last_b = self._slice_batch_arr(jax, last_h, batch)
            h_res = self.split_rows_compiled(self._slice_batch_arr(jax, c_hid, sum_real), cu_q)
            first_list = [int(v) for v in jax.device_get(self._slice_batch_arr(jax, first_t, batch)).tolist()]
        return mod_mtp.MtpRoundResult(
            h_res, first_list, last_b, ids_b, hid_b,
            [kv_lens[i] + max(0, int(num_tokens) - 1) for i in range(batch)],
            draft_ids_device=(ids_b if defer_ids else None), hidden_lens=a_lens,
        )

    def prewarm(self, *, batch_buckets: Sequence[int], num_tokens: int, src_row_buckets: Sequence[int] = (), pps_hint: int = 8) -> None:
        import numpy as np

        jax, _, jnp = w_sb.require_worker_jax()
        n_tok = max(2, int(num_tokens))
        max_acc = n_tok + 1
        bks = tuple(sorted({int(b) for b in batch_buckets if int(b) > 0} or {1}))
        tks_s = {1} | set(bks) | {b * n_tok for b in bks} | {b * max_acc for b in bks}
        if n_tok == 4:
            tks_s |= {b * 4 for b in bks}
        tks = tuple(sorted(tks_s))
        npages = max(1, int(self.pool.num_pages))
        pps_bks = tuple(sorted({min(npages, max(1, int(pps_hint))), npages}))
        self._batch_buckets, self._tok_buckets, self._pps_buckets = bks, tks, pps_bks
        d0, h_dim = self._primary_dev(), int(self.cfg.hidden_size)
        src_bks = tuple(sorted({int(s) for s in (1, *src_row_buckets, *bks, *(b * 2 for b in bks), *(b * 3 for b in bks)) if int(s) > 0}))
        commit_tks = tuple(tk for tk in tks if any(bp <= tk <= bp * max_acc for bp in bks))
        for sb in src_bks:
            dummy_s = jax.device_put(jnp.zeros((sb, h_dim), jnp.bfloat16), d0)
            for tk in commit_tks:
                if sb <= tk or sb in src_row_buckets or sb in bks:
                    self._gather_pad_2d(dummy_s, [0], min(1, sb), tk, jax)
        for pps_p in pps_bks:
            for bp in bks:
                bt_d = np.full((bp, pps_p), -1, dtype=np.int32)
                bt_d[:, 0] = 0
                seed_d = jax.device_put(jnp.zeros((bp, h_dim), jnp.bfloat16), d0)
                for nt_p in (1, n_tok):
                    _ = self.propose([0] * bp, mod_mtp.DraftKVState(bt_d.tolist(), [0] * bp, seed_d), nt_p)
                for tk in tks:
                    if not (bp <= tk <= bp * max_acc):
                        continue
                    ph_d = jax.device_put(jnp.zeros((tk, h_dim), jnp.bfloat16), d0)
                    qb, rem = divmod(tk, bp)
                    acc_d = [[0] * (qb + (1 if i < rem else 0)) for i in range(bp)]
                    for nt_c in ((1, n_tok) if 1 != n_tok else (n_tok,)):
                        res = self.commit_and_propose(acc_d, ph_d, bt_d.tolist(), [0] * bp, nt_c, defer_ids=True)
                        del res


def load_spmd_mtp_proposer(
    cfg: Qwen35Config,
    model_path: str,
    mode_cfg: Any,
    num_pages: int,
    page_tokens: int,
    *,
    devices: Optional[Sequence[Any]] = None,
    main_weights: Optional[SpmdStageWeights] = None,
    p_max: Optional[int] = None,
    pool_lock: Any = None,
) -> Q35SpmdMtpProposer:
    del mode_cfg
    jax, _, jnp = w_sb.require_worker_jax()
    devs = [devices[0]] if devices else [jax.devices()[0]]
    mc = resolve_spmd_plan({}, is_moe=cfg.is_moe, supports_pp=True, visible_devices=1).mode
    mesh = rt_mesh.build_stage_mesh(devs, mc.decode_mesh_shape, mc.decode_mesh_axes, pp_size=1, pp_rank=0, ring_order=False)
    return Q35SpmdMtpProposer(
        load_mtp_face_weights(cfg, model_path, mesh, main_weights),
        build_draft_kv_pool(cfg, num_pages, page_tokens, mesh, jax, jnp, cfg.num_key_value_heads),
        mesh,
        p_max=p_max,
        pool_lock=pool_lock,
    )


@dataclass(frozen=True)
class DispatchStep:
    index: int
    layer_kind: str
    is_moe: bool
    mode: str


def hybrid_dispatch_plan(cfg: Qwen35Config, mode: str = MODE_PREFILL) -> Tuple[DispatchStep, ...]:
    return tuple(DispatchStep(i, cfg.layer_kind(i), cfg.is_moe_layer(i), mode) for i in range(cfg.num_hidden_layers))


def plan_sequence_chunks(seq_len: int, q_len: int, page_size: int) -> List[Tuple[int, int, int, int]]:
    ps, cur, rem, out, off = max(1, int(page_size)), int(seq_len), int(q_len), [], 0
    while off < rem:
        room = ps - (cur % ps)
        step = min(rem - off, room)
        out.append((off, off + step, cur, cur + step))
        cur, off = cur + step, off + step
    return out
