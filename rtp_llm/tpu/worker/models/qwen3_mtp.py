# -*- coding: utf-8 -*-
"""Qwen3 MTP and DSpARK draft proposer and factory helpers."""
from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.speculative import dspark as mod_dspark, mtp as mod_mtp
from rtp_llm.tpu.worker.modules.base import norms as mod_norms, rope as mod_rope
from rtp_llm.tpu.worker.runtime import aot_compile, layer_compile
from rtp_llm.tpu.worker.runtime.runner_base import require_worker_jax
from rtp_llm.tpu.worker.weights import safetensors_io

if TYPE_CHECKING:
    from rtp_llm.tpu.worker.models.qwen3 import Qwen3Config, Qwen3MtpWeights

__all__ = [
    "_MTP_CANDS",
    "Qwen3MtpProposer",
    "build_qwen3_dspark_proposer",
    "build_qwen3_mtp_proposer",
]

_LMAP_LOCAL: Dict[str, str] = {
    "q_proj": "self_attn.q_proj.weight",
    "k_proj": "self_attn.k_proj.weight",
    "v_proj": "self_attn.v_proj.weight",
    "o_proj": "self_attn.o_proj.weight",
    "q_norm": "self_attn.q_norm.weight",
    "k_norm": "self_attn.k_norm.weight",
    "gate_proj": "mlp.gate_proj.weight",
    "up_proj": "mlp.up_proj.weight",
    "down_proj": "mlp.down_proj.weight",
    "ln1": "input_layernorm.weight",
    "ln2": "post_attention_layernorm.weight",
}
_MTP_CANDS: Dict[str, Tuple[str, ...]] = {
    **{k: (f"model.layers.{{L}}.{v}",) for k, v in _LMAP_LOCAL.items()},
    "enorm": ("model.layers.{L}.enorm.weight", "model.layers.{L}.multi_tokens_predict_enorm.weight"),
    "hnorm": ("model.layers.{L}.hnorm.weight", "model.layers.{L}.multi_tokens_predict_hnorm.weight"),
    "eh_proj": ("model.layers.{L}.eh_proj.weight", "model.layers.{L}.multi_tokens_predict_eh_proj.weight"),
    "final_norm": (
        "model.layers.{L}.shared_head.norm.weight",
        "model.layers.{L}.norm.weight",
        "model.layers.{L}.multi_tokens_predict_final_layernorm.gamma",
    ),
}


class Qwen3MtpProposer(mod_mtp.MtpDraftRunnerBase):
    def __init__(self, m_cfg: "Qwen3Config", weights: "Qwen3MtpWeights | Mapping[str, Any]", pool: mod_dspark.DsparkJaxPool) -> None:
        from rtp_llm.tpu.worker.models.qwen3 import Qwen3MtpWeights

        self.m_cfg = m_cfg
        self.w: Qwen3MtpWeights = (
            weights
            if Qwen3MtpWeights in type(weights).__mro__
            else Qwen3MtpWeights(
                qkv=weights["qkv"],
                o=weights["o"],
                gate_up=weights["gate_up"],
                down=weights["down"],
                q_norm=weights["q_norm"],
                k_norm=weights["k_norm"],
                ln1=weights["ln1"],
                ln2=weights["ln2"],
                enorm=weights["enorm"],
                hnorm=weights["hnorm"],
                eh_proj=weights["eh_proj"],
                final_norm=weights["final_norm"],
                embed=weights["embed"],
                lm_head=weights["lm_head"],
            )
        )
        self.pool, self.sm_scale = pool, 1.0 / math.sqrt(m_cfg.head_dim)
        self._step_jits: Dict[Any, Any] = {}
        self._logit_jit: Any = None
        self._layer_exec = self.layer_exec = layer_compile.CompiledLayerExecutor(label="qwen3_mtp")

    def _step_body_jax(self, tok_ids: Any, positions: Any, paired_h: Any, kv_lens: Any, block_tables: Any, kv_cache: Any, w: "Qwen3MtpWeights") -> Tuple[Any, Any]:
        import jax
        import jax.lax as lax
        import jax.numpy as jnp
        from rtp_llm.tpu.worker.models.qwen3 import _qwen3_post_attn, _qwen3_qkv

        c, ps = self.m_cfg, int(self.pool.page_size)
        qh, kvh, hd, eps = c.num_heads, c.num_kv_heads, c.head_dim, c.rms_norm_eps
        batch, max_pps = int(tok_ids.shape[0]), int(block_tables.shape[1])
        x = mod_mtp.mtp_fuse_hidden_embed(w.embed[jnp.asarray(tok_ids, jnp.int32)], jnp.asarray(paired_h, w.embed.dtype), w.enorm, w.hnorm, w.eh_proj, eps=eps, jnp=jnp, lax=lax)
        cos, sin = mod_rope.rope_cos_sin(jnp.asarray(positions, jnp.int32), hd, c.rope_theta, out_dtype=jnp.bfloat16, jnp=jnp)
        q, k, v = _qwen3_qkv(x, w, cos, sin, qh, kvh, hd, eps, jnp, lax)
        cu_q = jnp.arange(batch + 1, dtype=jnp.int32)
        w_pos = jnp.maximum(jnp.asarray(kv_lens, jnp.int32) - jnp.int32(1), jnp.int32(0))
        w_slots = block_tables[jnp.arange(batch, dtype=jnp.int32), jnp.clip(w_pos // ps, 0, max_pps - 1)] * ps + (w_pos % ps)
        ao, upd = mod_dspark._dspark_noncausal_attn_traceable(q, k, v, kv_cache, jnp.asarray(kv_lens, jnp.int32), cu_q, block_tables, w_slots, ps, self.sm_scale, decode_only=True, use_rpa_kernel=False)
        h_out = mod_norms.rms_norm(_qwen3_post_attn(x, ao.reshape(batch, qh * hd), w, eps, 1, jax, jnp, lax), w.final_norm, eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax)
        return h_out.astype(jnp.asarray(paired_h).dtype), upd

    def _commit_body_jax(self, tok_ids: Any, positions: Any, paired_h: Any, cu_q: Any, kv_lens: Any, block_tables: Any, kv_cache: Any, w: "Qwen3MtpWeights") -> Tuple[Any, Any]:
        import jax
        import jax.lax as lax
        import jax.numpy as jnp
        from rtp_llm.tpu.worker.models.qwen3 import _qwen3_post_attn, _qwen3_qkv

        c, ps = self.m_cfg, int(self.pool.page_size)
        qh, kvh, hd, eps = c.num_heads, c.num_kv_heads, c.head_dim, c.rms_norm_eps
        n_tok, max_pps = int(tok_ids.shape[0]), int(block_tables.shape[1])
        n_seq = int(kv_lens.shape[0])
        x = mod_mtp.mtp_fuse_hidden_embed(w.embed[jnp.asarray(tok_ids, jnp.int32)], jnp.asarray(paired_h, w.embed.dtype), w.enorm, w.hnorm, w.eh_proj, eps=eps, jnp=jnp, lax=lax)
        cos, sin = mod_rope.rope_cos_sin(jnp.asarray(positions, jnp.int32), hd, c.rope_theta, out_dtype=jnp.bfloat16, jnp=jnp)
        q, k, v = _qwen3_qkv(x, w, cos, sin, qh, kvh, hd, eps, jnp, lax)
        t_idx = jnp.arange(n_tok, dtype=jnp.int32)
        in_s = (t_idx[None, :] >= cu_q[:n_seq, None]) & (t_idx[None, :] < cu_q[1 : n_seq + 1, None])
        s_of_t = jnp.argmax(in_s, axis=0)
        q_start = cu_q[s_of_t]
        q_len = cu_q[s_of_t + 1] - q_start
        w_pos = (kv_lens[s_of_t] - q_len) + (t_idx - q_start)
        w_slots = block_tables[s_of_t, jnp.clip(w_pos // ps, 0, max_pps - 1)] * ps + (w_pos % ps)
        ao, upd = mod_dspark._dspark_noncausal_attn_traceable(q, k, v, kv_cache, jnp.asarray(kv_lens, jnp.int32), jnp.asarray(cu_q, jnp.int32), block_tables, w_slots, ps, self.sm_scale, decode_only=False, use_rpa_kernel=False)
        h_out = mod_norms.rms_norm(_qwen3_post_attn(x, ao.reshape(n_tok, qh * hd), w, eps, 1, jax, jnp, lax), w.final_norm, eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax)
        return h_out, upd

    def greedy_sample(self, hiddens: Any) -> List[int]:
        return mod_mtp.mtp_greedy_sample_chunked(hiddens, self.w.lm_head)

    def sample_tokens(self, hiddens: Any, *, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, rng_key: Any = None, chunk_rows: int = 4096) -> Any:
        return self.sample_tokens_with_lm_head(hiddens, self.w.lm_head, temperature=temperature, top_k=top_k, top_p=top_p, rng_key=rng_key, chunk_rows=chunk_rows)

    def compute_logits(self, hiddens: Any) -> Any:
        if self._logit_jit is None:
            import jax
            import jax.numpy as jnp

            self._logit_jit = aot_compile.step_jit(jax)(lambda h, lm: jnp.asarray(h, jnp.float32) @ jnp.asarray(lm, jnp.float32).T)
        return self._logit_jit(hiddens, self.w.lm_head)

    def draft_step_forward(self, token_ids: Sequence[int], positions: Sequence[int], paired_hiddens: Any, cu_q: Sequence[int], kv_lens: Sequence[int], block_tables: Sequence[Sequence[int]], step: int) -> Any:
        del step
        import jax
        import numpy as np

        t_np, p_np, cu_np, kvl_np, bt_np = np.asarray(list(token_ids), np.int32), np.asarray(list(positions), np.int32), np.asarray(list(cu_q), np.int32), np.asarray(list(kv_lens), np.int32), self.pack_block_tables(block_tables)
        ph_in = paired_hiddens if mod_mtp._is_jax_array(paired_hiddens) else np.asarray(paired_hiddens, np.float32)
        ck = ("step", int(t_np.shape[0]), tuple(int(d) for d in bt_np.shape))
        if ck not in self._step_jits:
            self._step_jits[ck] = aot_compile.step_jit(jax, donate_argnums=(6,))(self._commit_body_jax)
        fn = self._step_jits[ck]
        h_out, upd = fn(t_np, p_np, ph_in, cu_np, kvl_np, bt_np, self.pool.layers[0], self.w)
        self.pool.replace_layer(0, upd)
        return h_out

    def propose(self, tokens: Sequence[int], kv_state: mod_mtp.DraftKVState, num_tokens: int, return_logits: bool = False) -> mod_mtp.MtpProposalResult:
        import numpy as np

        p, batch = int(num_tokens), len(tokens)
        if p < 1:
            raise ValueError(f"num_tokens must be >= 1, got {num_tokens!r}")
        tables, base = [[int(b) for b in r] for r in kv_state.block_tables], [int(x) for x in kv_state.draft_kv_lens]
        if len(tables) != batch or len(base) != batch or kv_state.seed_hiddens is None:
            raise ValueError(f"invalid kv_state for batch={batch}")
        if kv_state.num_pages is not None and any(not 0 <= b < int(kv_state.num_pages) for r in tables for b in r):
            raise ValueError(f"draft block out of range [0, {kv_state.num_pages})")
        sh = kv_state.seed_hiddens
        sh_in = mod_mtp.align_array_to_ref(sh, self.pool.layers[0], require_worker_jax("qwen3_mtp", "propose")) if mod_mtp._is_jax_array(sh) else np.asarray(sh, np.float32)
        steps, bt_np = p - 1, self.pack_block_tables(tables)
        ids_out, hid_out, kv_out = mod_mtp.compiled_mtp_propose_steps(
            self._step_body_jax, self.w.lm_head, np.asarray([int(t) for t in tokens], np.int32), sh_in,
            self.pool.layers[0], np.asarray(base, np.int32), bt_np, steps,
            weights=self.w, donate_kv=True, cache_key=("qwen3_mtp", id(self), batch, int(bt_np.shape[1])),
        )
        self.pool.replace_layer(0, kv_out)
        step_logits = self.compute_logits(hid_out) if (return_logits and steps > 0) else None
        return mod_mtp.MtpProposalResult(ids_out, hid_out, [base[i] + steps for i in range(batch)], step_logits)

    def _prepare_commit_inputs(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], jax_mod: Any) -> Tuple[Any, Any, Any, Any, Any, Any, Any, List[int], List[int], List[int]]:
        import numpy as np

        flat_t, pos, cu_q, kv_lens, last_i, a_lens = mod_mtp.build_commit_batch_meta(accepted_tokens, draft_kv_lens)
        tables = [[int(b) for b in r] for r in block_tables]
        if len(tables) != len(a_lens):
            raise ValueError("block_tables/draft_kv_lens batch mismatch")
        paired = mod_mtp.flatten_paired_hiddens(paired_hiddens)
        ph_in = mod_mtp.align_array_to_ref(paired, self.pool.layers[0], jax_mod) if mod_mtp._is_jax_array(paired) else np.asarray(paired, np.float32)
        return np.asarray(flat_t, np.int32), ph_in, np.asarray(pos, np.int32), np.asarray(cu_q, np.int32), np.asarray(kv_lens, np.int32), np.asarray(last_i, np.int32), self.pack_block_tables(tables), cu_q, kv_lens, a_lens

    def commit(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int]) -> mod_mtp.MtpCommitResult:
        import jax
        import jax.numpy as jnp
        from rtp_llm.tpu.worker.modules.base import sampling as mod_sampling

        t_a, ph_in, p_a, cu_a, kvl_a, li_a, bt_np, cu_q, _kv_lens, a_lens = self._prepare_commit_inputs(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, jax)
        ck = ("commit", int(t_a.shape[0]), len(a_lens), int(bt_np.shape[1]))
        if ck not in self._step_jits:
            def _commit_graph(acc_t: Any, p_hid: Any, pos_a: Any, cu_in: Any, kvl_in: Any, li_in: Any, kv_in: Any, tbl_a: Any, lm_w: Any, w_in: Any) -> Tuple[Any, Any, Any, Any]:
                c_hid, kv_u = self._commit_body_jax(acc_t, pos_a, p_hid, cu_in, kvl_in, tbl_a, kv_in, w_in)
                last_h = c_hid[jnp.asarray(li_in, jnp.int32)]
                return c_hid, mod_sampling.greedy_sample_chunked_jax(last_h, lm_w), last_h, kv_u
            self._step_jits[ck] = aot_compile.step_jit(jax, donate_argnums=(6,))(_commit_graph)
        fn = self._step_jits[ck]
        c_hid, first_t, last_h, kv_u = fn(t_a, ph_in, p_a, cu_a, kvl_a, li_a, self.pool.layers[0], bt_np, self.w.lm_head, self.w)
        self.pool.replace_layer(0, kv_u)
        return mod_mtp.MtpCommitResult(self.split_rows_compiled(c_hid, cu_q), [int(v) for v in jax.device_get(first_t).tolist()], last_h, None, a_lens)

    def commit_and_propose(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], num_tokens: int, *, defer_ids: bool = False) -> mod_mtp.MtpRoundResult:
        import jax

        t_a, ph_in, p_a, cu_a, kvl_a, li_a, bt_np, cu_q, kv_lens, a_lens = self._prepare_commit_inputs(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, jax)
        c_hid, first_t, last_h, ids_out, hid_out, kv_out = mod_mtp.compiled_mtp_commit_and_propose(
            self._commit_body_jax, self._step_body_jax, self.w.lm_head,
            t_a, ph_in, p_a, cu_a, kvl_a, li_a, self.pool.layers[0], bt_np, int(num_tokens),
            weights=self.w, donate_kv=True, cache_key=("qwen3_mtp_cap", id(self), int(t_a.shape[0]), len(a_lens), int(bt_np.shape[1])),
        )
        self.pool.replace_layer(0, kv_out)
        first_list = [] if defer_ids else [int(v) for v in jax.device_get(first_t).tolist()]
        return mod_mtp.MtpRoundResult(self.split_rows_compiled(c_hid, cu_q), first_list, last_h, ids_out, hid_out, [kv_lens[i] + max(0, int(num_tokens) - 1) for i in range(len(a_lens))], draft_ids_device=(ids_out if defer_ids else None), hidden_lens=a_lens)


def build_qwen3_mtp_proposer(m_cfg: "Qwen3Config", cfg_map: Mapping[str, Any], model_dir: str, *, embed_w: Any, page_size: int) -> Tuple[Optional[int], str, Optional[Qwen3MtpProposer]]:
    if (num_blocks := mod_mtp.parse_draft_pool_config(cfg_map, "mtp_num_blocks")) is None:
        return None, "off", None
    import jax
    import jax.numpy as jnp
    from rtp_llm.tpu.worker.models.qwen3 import Qwen3MtpWeights, load_qwen3_tensors

    kset = {k for fn in safetensors_io.resolve_st_files(model_dir) for k in safetensors_io.read_shard_header(os.path.join(model_dir, fn))[0]}
    lm_w = load_qwen3_tensors(model_dir, ["lm_head.weight"])["lm_head.weight"] if "lm_head.weight" in kset else embed_w
    d_idx = next((idx for idx in range(m_cfg.num_layers, m_cfg.num_layers + 8) if any(c.format(L=idx) in kset for c in _MTP_CANDS["eh_proj"])), None)
    raw = {}
    kind = "random"
    if d_idx is not None and all((ch := {k: next((c.format(L=d_idx) for c in cs if c.format(L=d_idx) in kset), None) for k, cs in _MTP_CANDS.items()}).values()):
        ld = load_qwen3_tensors(model_dir, list(ch.values()))
        raw = {
            **{k: ld[ch[k]] for k in ("enorm", "hnorm", "eh_proj", "final_norm", "q_norm", "k_norm", "ln1", "ln2")},
            "o": jnp.asarray(ld[ch["o_proj"]], jnp.bfloat16).T,
            "down": jnp.asarray(ld[ch["down_proj"]], jnp.bfloat16).T,
            "qkv": jnp.concatenate([jnp.asarray(ld[ch[k]], jnp.bfloat16) for k in ("q_proj", "k_proj", "v_proj")], axis=0).T,
            "gate_up": jnp.concatenate([jnp.asarray(ld[ch[k]], jnp.bfloat16) for k in ("gate_proj", "up_proj")], axis=0).T,
        }
        kind = "checkpoint"
    if not raw:
        key, h, d, inter = jax.random.PRNGKey(0), m_cfg.hidden_size, m_cfg.head_dim, m_cfg.intermediate_size
        rn = lambda s, sh: (jax.random.normal(jax.random.fold_in(key, s), sh, jnp.float32) * 0.02).astype(jnp.bfloat16)
        raw = {
            **{k: jnp.ones((h,), jnp.bfloat16) for k in ("enorm", "hnorm", "final_norm", "ln1", "ln2")},
            "q_norm": jnp.ones((d,), jnp.bfloat16),
            "k_norm": jnp.ones((d,), jnp.bfloat16),
            "eh_proj": rn(1, (h, 2 * h)),
            "qkv": rn(2, (h, (m_cfg.num_heads + 2 * m_cfg.num_kv_heads) * d)),
            "o": rn(3, (m_cfg.num_heads * d, h)),
            "gate_up": rn(4, (h, 2 * inter)),
            "down": rn(5, (inter, h)),
        }
    mtp_w = Qwen3MtpWeights(
        qkv=jnp.asarray(raw["qkv"], jnp.bfloat16), o=jnp.asarray(raw["o"], jnp.bfloat16),
        gate_up=jnp.asarray(raw["gate_up"], jnp.bfloat16), down=jnp.asarray(raw["down"], jnp.bfloat16),
        q_norm=jnp.asarray(raw["q_norm"], jnp.bfloat16), k_norm=jnp.asarray(raw["k_norm"], jnp.bfloat16),
        ln1=jnp.asarray(raw["ln1"], jnp.bfloat16), ln2=jnp.asarray(raw["ln2"], jnp.bfloat16),
        enorm=jnp.asarray(raw["enorm"], jnp.bfloat16), hnorm=jnp.asarray(raw["hnorm"], jnp.bfloat16),
        eh_proj=jnp.asarray(raw["eh_proj"], jnp.bfloat16), final_norm=jnp.asarray(raw["final_norm"], jnp.bfloat16),
        embed=jnp.asarray(embed_w, jnp.bfloat16), lm_head=jnp.asarray(lm_w, jnp.bfloat16),
    )
    return int(num_blocks), kind, Qwen3MtpProposer(m_cfg, mtp_w, mod_dspark.DsparkJaxPool(1, int(num_blocks), int(page_size), m_cfg.num_kv_heads, m_cfg.head_dim))


def build_qwen3_dspark_proposer(m_cfg: "Qwen3Config", cfg_map: Mapping[str, Any], model_dir: str, *, embed_w: Any, page_size: int) -> Tuple[Optional[mod_dspark.DsparkDraftPoolSpec], Optional[List[int]], Optional[mod_dspark.DsparkJaxProposer]]:
    if (spec := mod_dspark.DsparkDraftPoolSpec.from_config(cfg_map, int(page_size), m_cfg.num_kv_heads, m_cfg.head_dim)) is None:
        return None, None, None
    if (tids := mod_dspark.dspark_target_layer_ids(cfg_map, m_cfg.num_layers)) is None:
        raise NotImplementedError("DSpARK requires dspark_target_layer_ids in config")
    dcfg = mod_dspark.DsparkConfig.from_model_dir(model_dir, num_layers=spec.num_layers, target_layer_ids=tids)
    return spec, tids, mod_dspark.DsparkJaxProposer(dcfg, mod_dspark.random_dspark_weights_jax(dcfg, seed=0, include_embed=False), mod_dspark.DsparkJaxPool.from_spec(spec), embed_weight=embed_w)
