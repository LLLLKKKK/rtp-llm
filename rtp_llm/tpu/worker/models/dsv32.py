# -*- coding: utf-8 -*-
"""Flat DeepSeek-V3.2 TPU worker model (config, weights, KV pools, JIT runtime, runner)."""
from __future__ import annotations
import dataclasses, json, os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple
from rtp_llm.tpu.protocol import INPUT_CU_SEQLENS, INPUT_FIXED_STEP_ARGS, INPUT_FIXED_STEP_HEADER, INPUT_FIXED_STEP_SPEC, INPUT_MODE, INPUT_POSITIONS, INPUT_SEQ_LENS, INPUT_TOKEN_IDS, MODE_DECODE
from rtp_llm.tpu.worker.core.fixed_block_table import DeviceBlockTableView, FixedBlockTableSSOT, FixedRingRunnerMixin, PoolSSOTSpec, next_pow2_bucket
from rtp_llm.tpu.worker.modules.attention.mla_dsa import mla_attention_scale
from rtp_llm.tpu.worker.modules.base import norms, rope
from rtp_llm.tpu.worker.modules.moe import router
from rtp_llm.tpu.worker.runtime import async_chain as achain, batch_meta as bmeta, bf16_wire as bfw, layer_compile as lcomp, pd_wire as pdw
from rtp_llm.tpu.worker.runtime.runner_base import PendingEntry as Dsv32Pending, pending_by_segment, positive_pool_field
from rtp_llm.tpu.worker.runtime.spmd_runner import TpuSpmdRunner
from rtp_llm.tpu.worker.weights import pp_stage_slice as pps, remote_cache as rcache, spec_bind as sbind

__all__ = ["CONTEXT_MAX", "DEFAULT_PAGE_TOKENS", "Dsv32Config", "Dsv32ConfigError", "Dsv32KvLayerState", "Dsv32KvPools", "Dsv32LayerTensors", "Dsv32LayerWeights", "Dsv32MemoryModel", "Dsv32Pending", "Dsv32PendingError", "Dsv32QuantConfig", "Dsv32Runner", "Dsv32Runtime", "Dsv32Weights", "FACES", "FULL_MODEL_LAYERS", "Fp8Weight", "KV_TAGS", "PENDING", "TAG_INDEXER", "TAG_INDEXER_KV", "TAG_MLA_KV", "act_quant_jax", "apply_rope_jax", "load_dsv32_weights", "normalize_dsv32_tag", "route_dsv32_jax", "runner_factory"]

CONTEXT_MAX, FULL_MODEL_LAYERS, DEFAULT_PAGE_TOKENS, TAG_MLA_KV, TAG_INDEXER = 163840, 61, 128, "mla_kv", "indexer_kv"
TAG_INDEXER_KV, KV_TAGS, _ATTN_Q_BLOCK, _IDX_KV_BLOCK = TAG_INDEXER, (TAG_MLA_KV, TAG_INDEXER), 32, 1024
FACES: Tuple[Dsv32Pending, ...] = tuple(Dsv32Pending(*x) for x in (("mla_paged_attention_sparse", "prefill/decode sparse MLA", "M1"), ("indexer_score_kernel", "DSA fp8_index scoring", "M1"), ("indexer_topk_select", "indexer pool top-k selection", "M1"), ("mla_latent_write", "dual-pool KV write and PD wire", "M1"), ("moe_grouped_exec", "noaux grouped routing + MoE GMM", "M1"), ("fp8_weight_bind", "FP8 [128,128] streaming load/bind", "M1")))
PENDING: Tuple[Dsv32Pending, ...] = (Dsv32Pending("mtp_draft_pool", "MTP draft pool not yet wired on dsv32_runner", "full ckpt"), Dsv32Pending("engine_registration", "handled in engine plane", "M2"))
_INT_KEYS = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "index_n_heads", "index_head_dim", "index_topk", "first_k_dense_replace", "moe_layer_freq", "n_routed_experts", "n_shared_experts", "num_experts_per_tok", "n_group", "topk_group", "intermediate_size", "moe_intermediate_size", "vocab_size", "max_position_embeddings", "num_nextn_predict_layers", "bos_token_id", "eos_token_id", "ep_size")
_STR_KEYS, _BOOL_KEYS, _FLT_KEYS = ("model_type", "scoring_func", "topk_method", "hidden_act"), ("norm_topk_prob", "tie_word_embeddings"), ("routed_scaling_factor", "rms_norm_eps", "rope_theta")
_BASE_F32 = (("ln_input", "input_layernorm.weight"), ("ln_post", "post_attention_layernorm.weight"), ("q_a_layernorm", "self_attn.q_a_layernorm.weight"), ("kv_a_layernorm", "self_attn.kv_a_layernorm.weight"), ("k_norm_weight", "self_attn.indexer.k_norm.weight"), ("k_norm_bias", "self_attn.indexer.k_norm.bias"))
_BASE_LIN = (("q_a_proj", "self_attn.q_a_proj.weight"), ("q_b_proj", "self_attn.q_b_proj.weight"), ("kv_a_proj_with_mqa", "self_attn.kv_a_proj_with_mqa.weight"), ("kv_b_proj", "self_attn.kv_b_proj.weight"), ("o_proj", "self_attn.o_proj.weight"), ("wq_b", "self_attn.indexer.wq_b.weight"), ("wk", "self_attn.indexer.wk.weight"), ("weights_proj", "self_attn.indexer.weights_proj.weight"))
class Dsv32ConfigError(ValueError): pass
class Dsv32PendingError(NotImplementedError): pass
def _req(raw: Dict[str, Any], key: str, types: Tuple[type, ...]) -> Any:
    if key not in raw or type(raw[key]) not in types: raise Dsv32ConfigError(f"config.json invalid/missing key {key!r}")
    return raw[key]

@dataclass(frozen=True)
class Dsv32QuantConfig:
    quant_method: str
    fmt: str
    scale_fmt: str
    weight_block_size: Tuple[int, int]
    @classmethod
    def from_dict(cls, raw: Any) -> "Dsv32QuantConfig":
        if type(raw) is not dict: raise Dsv32ConfigError(f"quantization_config must be dict, got {type(raw).__name__}")
        blk = _req(raw, "weight_block_size", (list,))
        if len(blk) != 2 or not all(type(b) is int and b > 0 for b in blk): raise Dsv32ConfigError(f"invalid weight_block_size {blk!r}")
        return cls(_req(raw, "quant_method", (str,)), _req(raw, "fmt", (str,)), _req(raw, "scale_fmt", (str,)), (int(blk[0]), int(blk[1])))

@dataclass(frozen=True)
class Dsv32Config:
    architectures: Tuple[str, ...]
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    first_k_dense_replace: int
    moe_layer_freq: int
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    n_group: int
    topk_group: int
    norm_topk_prob: bool
    scoring_func: str
    topk_method: str
    routed_scaling_factor: float
    intermediate_size: int
    moe_intermediate_size: int
    hidden_act: str
    rms_norm_eps: float
    vocab_size: int
    tie_word_embeddings: bool
    dtype: str
    max_position_embeddings: int
    num_nextn_predict_layers: int
    rope_theta: float
    rope_scaling: Dict[str, Any]
    bos_token_id: int
    eos_token_id: int
    ep_size: int
    quant: Dsv32QuantConfig
    extra_keys: Tuple[str, ...] = field(default=())
    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Dsv32Config":
        if type(raw) is not dict: raise Dsv32ConfigError(f"config.json top level must be dict, got {type(raw).__name__}")
        rs = raw["rope_scaling"] if "rope_scaling" in raw else None
        qc = raw["quantization_config"] if "quantization_config" in raw else None
        cfg = cls(**{k: _req(raw, k, (int,)) for k in _INT_KEYS}, **{k: _req(raw, k, (str,)) for k in _STR_KEYS}, **{k: _req(raw, k, (bool,)) for k in _BOOL_KEYS}, **{k: float(_req(raw, k, (int, float))) for k in _FLT_KEYS}, architectures=tuple(_req(raw, "architectures", (list,))), dtype=_req(raw, "torch_dtype", (str,)), rope_scaling=(rs if type(rs) is dict else {}), quant=Dsv32QuantConfig.from_dict(qc), extra_keys=tuple(sorted(set(raw) - set(cls.__dataclass_fields__) - {"quantization_config"})))
        cfg.validate()
        return cfg
    @classmethod
    def from_config_json(cls, path: str) -> "Dsv32Config":
        with open(path, "r", encoding="utf-8") as f: return cls.from_dict(json.load(f))
    @classmethod
    def from_checkpoint(cls, model_dir: str) -> "Dsv32Config": return cls.from_config_json(os.path.join(model_dir, "config.json"))
    moe_layers = property(lambda s: tuple(i for i in range(s.num_hidden_layers) if i >= s.first_k_dense_replace and i % s.moe_layer_freq == 0))
    dense_layers = property(lambda s: tuple(i for i in range(s.num_hidden_layers) if i not in set(s.moe_layers)))
    mla_layers = property(lambda s: tuple(range(s.num_hidden_layers)))
    qk_head_dim = property(lambda s: s.qk_nope_head_dim + s.qk_rope_head_dim)
    mla_softmax_scale = property(lambda s: s.qk_head_dim ** -0.5)
    indexer_softmax_scale = property(lambda s: s.index_head_dim ** -0.5)
    def validate(self) -> None:
        for ok, msg in (("DeepseekV32ForCausalLM" in self.architectures and self.model_type == "deepseek_v32", "invalid DeepseekV32 arch/type"), (self.q_lora_rank > 0 and self.num_key_value_heads == self.num_attention_heads, "invalid MLA head/rank"), (self.scoring_func == "sigmoid" and self.topk_method == "noaux_tc" and self.norm_topk_prob, "router requires sigmoid/noaux_tc/norm_topk_prob"), ((self.quant.quant_method, self.quant.fmt, self.quant.scale_fmt) == ("fp8", "e4m3", "ue8m0"), "quant requires fp8/e4m3/ue8m0"), (self.dtype == "bfloat16" and not self.tie_word_embeddings and self.hidden_act == "silu", "requires bfloat16/untied/silu"), (0 < self.first_k_dense_replace <= self.num_hidden_layers and self.n_routed_experts % self.n_group == 0 and 0 < self.topk_group <= self.n_group, "invalid layer/MoE group"), (0 < self.num_experts_per_tok <= self.n_routed_experts and self.index_topk > 0 and self.index_n_heads > 0, "invalid topk/indexer")):
            if not ok: raise Dsv32ConfigError(msg)
    def summary(self) -> Dict[str, Any]: return {"architectures": list(self.architectures), "model_type": self.model_type, "hidden_size": self.hidden_size, "num_hidden_layers": self.num_hidden_layers, "mla_layers": list(self.mla_layers), "dense_layers": list(self.dense_layers), "moe_layers": list(self.moe_layers), "mla_geometry": {"num_attention_heads": self.num_attention_heads, "q_lora_rank": self.q_lora_rank, "kv_lora_rank": self.kv_lora_rank, "qk_nope_head_dim": self.qk_nope_head_dim, "qk_rope_head_dim": self.qk_rope_head_dim, "v_head_dim": self.v_head_dim, "softmax_scale": self.mla_softmax_scale}, "indexer_geometry": {"index_n_heads": self.index_n_heads, "index_head_dim": self.index_head_dim, "index_topk": self.index_topk, "softmax_scale": self.indexer_softmax_scale}, "moe": {"n_routed_experts": self.n_routed_experts, "num_experts_per_tok": self.num_experts_per_tok, "n_shared_experts": self.n_shared_experts, "moe_intermediate_size": self.moe_intermediate_size, "n_group": self.n_group, "topk_group": self.topk_group, "routed_scaling_factor": self.routed_scaling_factor}, "quant": {"quant_method": self.quant.quant_method, "fmt": self.quant.fmt, "scale_fmt": self.quant.scale_fmt, "weight_block_size": list(self.quant.weight_block_size)}, "vocab_size": self.vocab_size, "dtype": self.dtype, "max_position_embeddings": self.max_position_embeddings, "num_nextn_predict_layers": self.num_nextn_predict_layers, "ep_size": self.ep_size, "extra_keys": list(self.extra_keys)}

class Dsv32MemoryModel:
    def __init__(self, cfg: Dsv32Config) -> None: self.cfg = cfg
    def mla_latent_bytes_per_token_per_layer(self) -> int: return (self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim) * 2
    def indexer_bytes_per_token_per_layer(self, scale_bytes: int = 1) -> int:
        if scale_bytes not in (1, 4): raise ValueError(f"scale_bytes must be 1 or 4, got {scale_bytes}")
        return self.cfg.index_head_dim + scale_bytes
    def pool_bytes(self, tag: str, num_blocks: int, block_size: int, scale_bytes: int = 1) -> int:
        per = {TAG_MLA_KV: self.mla_latent_bytes_per_token_per_layer(), TAG_INDEXER: self.indexer_bytes_per_token_per_layer(scale_bytes)}
        if tag not in per or num_blocks <= 0 or block_size <= 0: raise ValueError(f"invalid pool_bytes({tag!r}, {num_blocks}, {block_size})")
        return per[tag] * self.cfg.num_hidden_layers * block_size * int(num_blocks)
    def summary(self) -> Dict[str, Any]:
        ml, il, nl = self.mla_latent_bytes_per_token_per_layer(), self.indexer_bytes_per_token_per_layer(1), self.cfg.num_hidden_layers
        return {"mla_latent_bytes_per_token_per_layer": ml, "indexer_bytes_per_token_per_layer_compact": il, "mla_latent_bytes_per_token": ml * nl, "indexer_bytes_per_token_compact": il * nl, "kv_bytes_per_token_compact": (ml + il) * nl, "kv_tags": list(KV_TAGS)}

class Fp8Weight(NamedTuple):
    w: Any
    scale: Optional[Any] = None
class Dsv32LayerTensors(NamedTuple):
    ln_input: Any
    ln_post: Any
    q_a_proj: Fp8Weight
    q_a_layernorm: Any
    q_b_proj: Fp8Weight
    kv_a_proj_with_mqa: Fp8Weight
    kv_a_layernorm: Any
    kv_b_proj: Fp8Weight
    o_proj: Fp8Weight
    wq_b: Fp8Weight
    wk: Fp8Weight
    k_norm_weight: Any
    k_norm_bias: Any
    weights_proj: Fp8Weight
    dense_gate: Optional[Fp8Weight] = None
    dense_up: Optional[Fp8Weight] = None
    dense_down: Optional[Fp8Weight] = None
    moe_gate: Optional[Any] = None
    moe_bias: Optional[Any] = None
    shared_gate: Optional[Fp8Weight] = None
    shared_up: Optional[Fp8Weight] = None
    shared_down: Optional[Fp8Weight] = None
    routed_w13: Optional[Any] = None
    routed_w13_scale: Optional[Any] = None
    routed_w2: Optional[Any] = None
    routed_w2_scale: Optional[Any] = None
@dataclass(frozen=True)
class Dsv32LayerWeights:
    layer_id: int
    device: Any
    is_moe: bool
    block_size: Tuple[int, int]
    tensors: Dsv32LayerTensors
@dataclass
class Dsv32Weights:
    stage: pps.StageSelection
    layer_devices: Dict[int, Any]
    device0: Any
    embed_tokens: Optional[Any]
    final_norm: Optional[Any]
    lm_head: Optional[Fp8Weight]
    layers: Dict[int, Dsv32LayerWeights]
    rope_cos: Dict[Any, Any]
    rope_sin: Dict[Any, Any]
    hadamard: Dict[Any, Any]
class Dsv32KvLayerState(NamedTuple):
    mla_latent: Any
    idx_k: Any
    idx_scale: Any
def normalize_dsv32_tag(tag: Optional[str]) -> str: return pdw.parse_wire_tag(tag, KV_TAGS, aliases={"default": TAG_MLA_KV}, default_tag=TAG_MLA_KV, label="dsv32 kv").base

class Dsv32KvPools:
    def __init__(self, cfg: Dsv32Config, stage: pps.StageSelection, num_blocks: Mapping[str, int], page_tokens: Mapping[str, int], *, layer_devices: Mapping[int, Any], device0: Any, ssot_mla: Optional[FixedBlockTableSSOT] = None, ssot_idx: Optional[FixedBlockTableSSOT] = None) -> None:
        jax, _, jnp = sbind.require_worker_jax()
        self.stage, self.layer_ids, self.device0, self.layer_devices = stage, tuple(stage.loaded_layers()), device0, dict(layer_devices)
        self.num_layers, self.num_blocks, self.page_tokens, self.mla_dim, self.idx_dim = len(self.layer_ids), {t: int(num_blocks[t]) for t in KV_TAGS}, {t: int(page_tokens[t]) for t in KV_TAGS}, cfg.kv_lora_rank + cfg.qk_rope_head_dim, cfg.index_head_dim
        ms, iks, iss = (self.num_blocks[TAG_MLA_KV], self.page_tokens[TAG_MLA_KV], self.mla_dim), (self.num_blocks[TAG_INDEXER], self.page_tokens[TAG_INDEXER], self.idx_dim), (self.num_blocks[TAG_INDEXER], self.page_tokens[TAG_INDEXER])
        self.state: Dict[int, Dsv32KvLayerState] = {}
        self._ms, self._iks, self._iss = ms, iks, iss
        self.reset_all()
        self.wire_descs = (pdw.TagWireDesc(TAG_MLA_KV, lambda: self.num_blocks[TAG_MLA_KV], lambda: self.layer_ids, lambda l: (self.state[l].mla_latent,), lambda l, a: self.replace_layer(l, self.state[l]._replace(mla_latent=a[0])), ssot=ssot_mla), pdw.TagWireDesc(TAG_INDEXER, lambda: self.num_blocks[TAG_INDEXER], lambda: self.layer_ids, lambda l: (self.state[l].idx_k, self.state[l].idx_scale), lambda l, a: self.replace_layer(l, self.state[l]._replace(idx_k=a[0], idx_scale=a[1])), ssot=ssot_idx))
        self._wire = pdw.PdKvWireAdapter(self.wire_descs, aliases={"default": TAG_MLA_KV}, default_tag=TAG_MLA_KV, label="dsv32 kv")
    def reset_all(self) -> None:
        jax, _, jnp = sbind.require_worker_jax()
        for lyr in self.layer_ids:
            dev = self.layer_devices[lyr] if lyr in self.layer_devices else self.device0
            with jax.default_device(dev): self.state[lyr] = Dsv32KvLayerState(jax.device_put(jnp.zeros(self._ms, jnp.bfloat16), dev), jax.device_put(jnp.zeros(self._iks, jnp.uint8), dev), jax.device_put(jnp.zeros(self._iss, jnp.float32), dev))
    def layer_state(self, layer_id: int) -> Dsv32KvLayerState: return self.state[int(layer_id)]
    def replace_layer(self, layer_id: int, new_state: Dsv32KvLayerState) -> None: self.state[int(layer_id)] = new_state
    def block_bytes(self, tag: str = TAG_MLA_KV) -> int:
        n = normalize_dsv32_tag(tag)
        return self.page_tokens[n] * (self.mla_dim * 2 if n == TAG_MLA_KV else self.idx_dim + 4)
    block_nbytes = block_bytes
    def kv_layers(self, tag: Optional[str] = TAG_MLA_KV) -> Dict[int, Any]: return self._wire.kv_layers(tag=tag)
    def read_blocks(self, tag: Optional[str], blocks: List[int], layers: Optional[List[int]] = None) -> bytes: return self._wire.kv_read(blocks, layers, tag=tag)
    def write_blocks(self, tag: Optional[str], blocks: List[int], layers: Optional[List[int]], payload: bytes) -> int: return self._wire.kv_write(blocks, layers, payload, tag=tag)

def _read_f32(src: Any, buf: Mapping[str, Any], name: str, dev: Any) -> Any:
    import numpy as np
    jax, _, jnp = sbind.require_worker_jax()
    return sbind.bf16_u16_to_jax(buf[name], dev).astype(jnp.float32) if src.tensor_spec(name).dtype == "BF16" else jax.device_put(np.asarray(buf[name], np.float32), dev)
def _bind_linear(src: Any, buf: Mapping[str, Any], name: str, dev: Any) -> Fp8Weight:
    import numpy as np
    jax, _, jnp = sbind.require_worker_jax()
    dt, raw = src.tensor_spec(name).dtype, buf[name]
    if dt == "F8_E4M3": return Fp8Weight(*sbind.fp8_e4m3_to_jax_and_scale(np.ascontiguousarray(raw.T), np.ascontiguousarray(buf[name[:-7] + ".weight_scale_inv"].T), dev))
    return Fp8Weight(sbind.bf16_u16_to_jax(np.ascontiguousarray(raw.T), dev) if dt == "BF16" else jax.device_put(np.asarray(raw.T, np.float32), dev).astype(jnp.bfloat16), None)
def _stack_routed_experts(src: Any, buf: Mapping[str, Any], layer_idx: int, num_experts: int, dev: Any, *, consume_buf: bool = False) -> Tuple[Any, Optional[Any], Any, Optional[Any]]:
    import numpy as np
    jax, _, jnp = sbind.require_worker_jax()
    pfx = f"model.layers.{layer_idx}.mlp.experts"
    gs, us, ds = (src.tensor_spec(f"{pfx}.0.{p}.weight") for p in ("gate_proj", "up_proj", "down_proj"))
    k13, ng, nu, k2, n2 = int(gs.shape[1]), int(gs.shape[0]), int(us.shape[0]), int(ds.shape[1]), int(ds.shape[0])
    if gs.dtype == "F8_E4M3":
        gss, uss, dss = (src.tensor_spec(f"{pfx}.0.{p}.weight_scale_inv") for p in ("gate_proj", "up_proj", "down_proj"))
        sk13, sng, snu, sk2, sn2, sdt = int(gss.shape[1]), int(gss.shape[0]), int(uss.shape[0]), int(dss.shape[1]), int(dss.shape[0]), (np.uint16 if gss.dtype == "BF16" else np.float32)
        take, parts = (buf.pop if (consume_buf and type(buf) is dict) else buf.__getitem__), ([], [], [], [])
        for e0 in range(0, num_experts, min(num_experts, 64)):
            e1 = min(num_experts, e0 + 64)
            m = e1 - e0
            w13c, s13c, w2c, s2c = np.empty((m, ng + nu, k13), np.uint8), np.empty((m, sng + snu, sk13), sdt), np.empty((m, n2, k2), np.uint8), np.empty((m, sn2, sk2), sdt)
            for j, e in enumerate(range(e0, e1)):
                ep = f"{pfx}.{e}"
                w13c[j, :ng], w13c[j, ng:], s13c[j, :sng], s13c[j, sng:], w2c[j], s2c[j] = take(f"{ep}.gate_proj.weight"), take(f"{ep}.up_proj.weight"), take(f"{ep}.gate_proj.weight_scale_inv"), take(f"{ep}.up_proj.weight_scale_inv"), take(f"{ep}.down_proj.weight"), take(f"{ep}.down_proj.weight_scale_inv")
            for lst, v in zip(parts, (*sbind.fp8_e4m3_to_jax_and_scale(w13c, s13c, dev, transpose_last2=True), *sbind.fp8_e4m3_to_jax_and_scale(w2c, s2c, dev, transpose_last2=True))): lst.append(v)
        with jax.default_device(dev): return tuple(p[0] if len(p) == 1 else jnp.concatenate(p, axis=0) for p in parts)  # type: ignore[return-value]
    to_u16, w13h, w2h = (lambda a: a.T if (gs.dtype == "BF16" and a.dtype == np.uint16) else bfw.f32_to_bf16_u16(a.T)), np.empty((num_experts, k13, ng + nu), np.uint16), np.empty((num_experts, k2, n2), np.uint16)
    for e in range(num_experts):
        ep = f"{pfx}.{e}"
        w13h[e, :, :ng], w13h[e, :, ng:], w2h[e] = to_u16(buf[f"{ep}.gate_proj.weight"]), to_u16(buf[f"{ep}.up_proj.weight"]), to_u16(buf[f"{ep}.down_proj.weight"])
    return sbind.bf16_u16_to_jax(w13h, dev), None, sbind.bf16_u16_to_jax(w2h, dev), None

def load_dsv32_weights(cfg: Dsv32Config, cfg_map: Mapping[str, Any], stage: pps.StageSelection, devices: Sequence[Any]) -> Dsv32Weights:
    import numpy as np
    jax, _, jnp = sbind.require_worker_jax()
    mid = str(cfg_map["model_id"]) if "model_id" in cfg_map else "dsv32"
    load_lm = stage.is_last_stage and bool(cfg_map["load_lm_head"] if "load_lm_head" in cfg_map else False)
    src, dev0, bsize = rcache.TensorSource.from_config(cfg_map, model_id=mid), devices[0], cfg.quant.weight_block_size
    gbuf = dict(src.iter_tensors((["model.embed_tokens.weight"] if stage.is_first_stage else []) + (["model.norm.weight"] if stage.is_last_stage else []) + ((["lm_head.weight"] + (["lm_head.weight_scale_inv"] if "lm_head.weight_scale_inv" in src else [])) if load_lm else []), allow_lru=False))
    embed, fnorm, lm_head = (sbind.bf16_u16_to_jax(gbuf["model.embed_tokens.weight"], dev0) if stage.is_first_stage else None), (_read_f32(src, gbuf, "model.norm.weight", dev0) if stage.is_last_stage else None), (_bind_linear(src, gbuf, "lm_head.weight", dev0) if load_lm else None)
    del gbuf
    moe_set, layer_devs, layers, all_k = set(cfg.moe_layers), {}, {}, src.keys()
    for lyr, buf in rcache.iter_layer_buffers(src, [(l, [k for k in all_k if k.startswith(f"model.layers.{l}.")]) for l in stage.loaded_layers()], allow_lru=False):
        dev = pps.stage_layer_device(lyr, stage.layer_start, devices)
        layer_devs[lyr] = dev
        lp, is_moe = f"model.layers.{lyr}", lyr in moe_set
        kw: Dict[str, Any] = {**{f: _read_f32(src, buf, f"{lp}.{s}", dev) for f, s in _BASE_F32}, **{f: _bind_linear(src, buf, f"{lp}.{s}", dev) for f, s in _BASE_LIN}}
        if not is_moe: kw.update({f"dense_{p}": _bind_linear(src, buf, f"{lp}.mlp.{p}_proj.weight", dev) for p in ("gate", "up", "down")})
        else:
            w13, s13, w2, s2 = _stack_routed_experts(src, buf, lyr, cfg.n_routed_experts, dev, consume_buf=True)
            kw.update(moe_gate=_read_f32(src, buf, f"{lp}.mlp.gate.weight", dev), moe_bias=_read_f32(src, buf, f"{lp}.mlp.gate.e_score_correction_bias", dev), routed_w13=w13, routed_w13_scale=s13, routed_w2=w2, routed_w2_scale=s2, **{f"shared_{p}": _bind_linear(src, buf, f"{lp}.mlp.shared_experts.{p}_proj.weight", dev) for p in ("gate", "up", "down")})
        layers[lyr] = Dsv32LayerWeights(lyr, dev, is_moe, bsize, Dsv32LayerTensors(**kw))
        del buf
    max_seq, rs = min(int(cfg_map["max_cache_seq_len"] if "max_cache_seq_len" in cfg_map else cfg.max_position_embeddings), cfg.max_position_embeddings), cfg.rope_scaling
    cis = sbind.yarn_freqs_cis(cfg.qk_rope_head_dim, max_seq, theta=float(cfg.rope_theta), factor=float(rs["factor"]), original_seq_len=int(rs["original_max_position_embeddings"]), beta_fast=int(rs["beta_fast"]), beta_slow=int(rs["beta_slow"]))
    cos_np, sin_np, had_np, devs = np.ascontiguousarray(cis.real, np.float32), np.ascontiguousarray(cis.imag, np.float32), sbind.walsh_hadamard_matrix(cfg.index_head_dim).astype(np.float32), list(dict.fromkeys([dev0, *layer_devs.values()]))
    return Dsv32Weights(stage, layer_devs, dev0, embed, fnorm, lm_head, layers, {d: jax.device_put(jnp.asarray(cos_np), d) for d in devs}, {d: jax.device_put(jnp.asarray(sin_np), d) for d in devs}, {d: jax.device_put(jnp.asarray(had_np), d) for d in devs})

def apply_rope_jax(x: Any, cos: Any, sin: Any, *, interleaved: bool) -> Any:
    _, _, jnp = sbind.require_worker_jax()
    return rope.apply_rope(jnp.asarray(x, jnp.float32), cos, sin, interleaved=interleaved)
def act_quant_jax(x: Any, block: int = 128, *, ue8m0: bool = True) -> Tuple[Any, Any, Any]:
    _, lax, jnp = sbind.require_worker_jax()
    xf = jnp.asarray(x, jnp.float32)
    grp = xf.reshape(*xf.shape[:-1], xf.shape[-1] // block, block)
    sc = jnp.maximum(jnp.max(jnp.abs(grp), axis=-1), jnp.float32(1e-4)) / jnp.float32(448.0)
    sc = jnp.exp2(jnp.ceil(jnp.log2(sc))) if ue8m0 else sc
    q8 = jnp.clip(grp / sc[..., None], -448.0, 448.0).astype(jnp.float8_e4m3fn)
    return lax.bitcast_convert_type(q8, jnp.uint8).reshape(xf.shape), q8.astype(jnp.float32).reshape(xf.shape), sc.reshape(*xf.shape[:-1], xf.shape[-1] // block)
def route_dsv32_jax(x: Any, gate_w: Any, gate_bias: Any, *, topk: int, n_group: int, topk_group: int, route_scale: float) -> Tuple[Any, Any]:
    _, lax, jnp = sbind.require_worker_jax()
    logits = lax.dot_general(jnp.asarray(x, jnp.float32), jnp.asarray(gate_w, jnp.float32), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    return router.noaux_group_topk(logits, topk=int(topk), gate_bias=gate_bias, num_expert_group=int(n_group), topk_group=int(topk_group), route_scale=float(route_scale), scoring_fn="sigmoid", renormalize=True, pad_to_expert0=False, use_pallas=False)
def _layer_forward_core(h_in: Any, t: Dsv32LayerTensors, kv_st: Dsv32KvLayerState, cos: Any, sin: Any, had: Any, tok_seq: Any, kv_slot: Any, kv_lens: Any, dst_mla: Any, dst_idx: Any, mla_rows: Any, idx_rows: Any, *, is_moe: bool, scfg: Tuple[Any, ...]) -> Tuple[Any, Dsv32KvLayerState]:
    jax, lax, jnp = sbind.require_worker_jax()
    eps, nh, qkn, qkr, vd, kvl, ih, idim, itk, msm, ism, bsz, (mtk, ng, tkg, rsc), use_gmm = scfg
    T, B, M = int(h_in.shape[0]), int(kv_lens.shape[0]), int(idx_rows.shape[1])
    deq = lambda lin, dt="bfloat16": lin.w.astype(jnp.bfloat16 if dt == "bfloat16" else jnp.float32) if lin.scale is None else sbind.blockwise_dequant_fp8_to_bf16_jax(lin.w, lin.scale, bsz, out_dtype=dt)
    dot, rn = (lambda x, wb: lax.dot_general(jnp.asarray(x, jnp.bfloat16), wb, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)), (lambda x, w: norms.rms_norm(x, w, eps, out_dtype=jnp.float32, jnp=jnp, lax=lax))
    xn = rn(h_in, t.ln_input)
    kva = dot(xn, deq(t.kv_a_proj_with_mqa))
    kvc = rn(kva[..., :kvl], t.kv_a_layernorm)
    mla_2d = kv_st.mla_latent.reshape(-1, kvl + qkr).at[dst_mla].set(jnp.concatenate([kvc, apply_rope_jax(kva[..., kvl:], cos, sin, interleaved=True)], axis=-1).astype(jnp.bfloat16), mode="drop")
    ik = norms.layer_norm(dot(xn, deq(t.wk)), t.k_norm_weight, t.k_norm_bias, eps, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    ik_u8, _, ik_s = act_quant_jax(jnp.concatenate([apply_rope_jax(ik[..., :qkr], cos, sin, interleaved=False), ik[..., qkr:]], axis=-1) @ had.T, block=idim, ue8m0=True)
    idx_k_f, idx_s_f = kv_st.idx_k.reshape(-1, idim).at[dst_idx].set(ik_u8, mode="drop"), kv_st.idx_scale.reshape(-1).at[dst_idx].set(ik_s.reshape(-1), mode="drop")
    qaw, qbw, wqbw, wpw, opw = deq(t.q_a_proj), deq(t.q_b_proj), deq(t.wq_b), deq(t.weights_proj), deq(t.o_proj)
    kvb = deq(t.kv_b_proj, "float32").reshape(kvl, nh, qkn + vd).transpose(1, 0, 2)
    w_uk, w_uv, k_take, pos_cols = kvb[..., :qkn], kvb[..., qkn:], min(itk, M), jnp.arange(M, dtype=jnp.int32)[None, :]
    def _score_rows(iqc: Any, hwc: Any, rb: Any) -> Any:
        blk = lambda r: jnp.einsum("thm,th->tm", jnp.maximum(jnp.einsum("thd,md->thm", iqc, lax.bitcast_convert_type(idx_k_f[r], jnp.float8_e4m3fn).astype(jnp.float32)), jnp.float32(0.0)), hwc) * idx_s_f[r][None, :]
        if M <= _IDX_KV_BLOCK: return blk(rb)
        pm = (-M) % _IDX_KV_BLOCK
        rp = jnp.pad(rb, (0, pm)) if pm else rb
        nkb = int(rp.shape[0]) // _IDX_KV_BLOCK
        return jnp.transpose(lax.scan(lambda _, r: (None, blk(r)), None, rp.reshape(nkb, _IDX_KV_BLOCK))[1], (1, 0, 2)).reshape(int(iqc.shape[0]), nkb * _IDX_KV_BLOCK)[:, :M]
    def _attn_chunk(xc: Any, cc: Any, sc: Any, seqc: Any, slc: Any) -> Any:
        ql = int(xc.shape[0])
        qr = rn(dot(xc, qaw), t.q_a_layernorm)
        qa = dot(qr, qbw).reshape(ql, nh, qkn + qkr)
        qn, qp, iq = qa[..., :qkn], apply_rope_jax(qa[..., qkn:], cc, sc, interleaved=True), dot(qr, wqbw).reshape(ql, ih, idim)
        _, iqf, iqs = act_quant_jax(jnp.concatenate([apply_rope_jax(iq[..., :qkr], cc, sc, interleaved=False), iq[..., qkr:]], axis=-1) @ had.T, block=idim, ue8m0=True)
        hw = dot(xc, wpw) * jnp.float32(ih ** -0.5) * iqs[..., 0] * jnp.float32(ism)
        sidx = lax.fori_loop(0, B, lambda b, acc: lax.cond(jnp.any(seqc == b), lambda _: jnp.where((seqc == b)[:, None], _score_rows(iqf, hw, idx_rows[b]), acc), lambda _: acc, None), jnp.zeros((ql, M), jnp.float32))
        vis = (pos_cols <= slc[:, None]) & (pos_cols < kv_lens[seqc][:, None])
        _, tkp = lax.top_k(jnp.where(vis, sidx, -jnp.inf), k=k_take)
        tkv, kvg = jnp.take_along_axis(vis, tkp, axis=-1), mla_2d[mla_rows[seqc[:, None], tkp]].astype(jnp.float32)
        kct, kpt = kvg[..., :kvl], kvg[..., kvl:]
        logits = (jnp.einsum("thc,tkc->thk", jnp.einsum("thd,hcd->thc", qn, w_uk), kct) + jnp.einsum("thr,tkr->thk", qp, kpt)) * jnp.float32(msm)
        probs = jnp.where(jnp.any(tkv, axis=-1, keepdims=True)[:, None, :], jax.nn.softmax(jnp.where(tkv[:, None, :], logits, -jnp.inf), axis=-1), jnp.float32(0.0))
        return dot(jnp.einsum("thc,hcv->thv", jnp.einsum("thk,tkc->thc", probs, kct), w_uv).reshape(ql, nh * vd), opw)
    if T <= _ATTN_Q_BLOCK: aout = _attn_chunk(xn, cos, sin, tok_seq, kv_slot)
    else:
        pt = (-T) % _ATTN_Q_BLOCK
        nqb = (T + pt) // _ATTN_Q_BLOCK
        p2, p1 = (lambda a: (jnp.pad(a, ((0, pt), (0, 0))) if pt else a).reshape(nqb, _ATTN_Q_BLOCK, -1)), (lambda a: (jnp.pad(a, (0, pt)) if pt else a).reshape(nqb, _ATTN_Q_BLOCK))
        aout = lax.scan(lambda _, it: (None, _attn_chunk(*it)), None, (p2(xn), p2(cos), p2(sin), p1(tok_seq), p1(kv_slot)))[1].reshape(nqb * _ATTN_Q_BLOCK, int(h_in.shape[1]))[:T]
    h_attn = jnp.asarray(h_in, jnp.float32) + aout
    hp = rn(h_attn, t.ln_post)
    if not is_moe: ffn = dot(jax.nn.silu(dot(hp, deq(t.dense_gate))) * dot(hp, deq(t.dense_up)), deq(t.dense_down))
    else:
        sh = dot(jax.nn.silu(dot(hp, deq(t.shared_gate))) * dot(hp, deq(t.shared_up)), deq(t.shared_down))
        tw, tid = route_dsv32_jax(hp, t.moe_gate, t.moe_bias, topk=mtk, n_group=ng, topk_group=tkg, route_scale=rsc)
        w13, s13, w2, s2 = t.routed_w13, t.routed_w13_scale, t.routed_w2, t.routed_w2_scale
        hd, two_i, n_exp = int(w13.shape[1]), int(w13.shape[2]), int(w13.shape[0])
        inter = two_i // 2
        if use_gmm and jax.default_backend() == "tpu" and hd % 512 == 0 and inter % 128 == 0:
            from rtp_llm.tpu.worker.kernels.gmm import fused_moe_gmm
            routed = fused_moe_gmm(hp.astype(jnp.bfloat16), w13, w2, (None if s13 is None else jnp.repeat(s13, bsz[1], axis=-1)[:, :, :two_i]), (None if s2 is None else jnp.repeat(s2, bsz[1], axis=-1)[:, :, :hd]), tw, tid, topk=mtk, activation="silu").astype(jnp.float32)
        else:
            def _ebody(e: Any, acc: Any) -> Any:
                mk = tid == e
                def _hit(_: None) -> Any:
                    e13 = w13[e].astype(jnp.bfloat16) if s13 is None else jnp.concatenate([sbind.blockwise_dequant_fp8_to_bf16_jax(w13[e, :, :inter], s13[e, :, : int(s13.shape[2]) // 2], bsz, out_dtype="bfloat16"), sbind.blockwise_dequant_fp8_to_bf16_jax(w13[e, :, inter:], s13[e, :, int(s13.shape[2]) // 2 :], bsz, out_dtype="bfloat16")], axis=-1)
                    h13 = dot(hp, e13)
                    return acc + dot(jax.nn.silu(h13[:, :inter]) * h13[:, inter:], w2[e].astype(jnp.bfloat16) if s2 is None else sbind.blockwise_dequant_fp8_to_bf16_jax(w2[e], s2[e], bsz, out_dtype="bfloat16")) * jnp.sum(jnp.where(mk, tw, jnp.float32(0.0)), axis=-1)[:, None]
                return lax.cond(jnp.any(mk), _hit, lambda _: acc, None)
            routed = lax.fori_loop(0, n_exp, _ebody, jnp.zeros_like(hp))
        ffn = sh + routed
    return (h_attn + ffn).astype(jnp.bfloat16), Dsv32KvLayerState(mla_2d.reshape(kv_st.mla_latent.shape), idx_k_f.reshape(kv_st.idx_k.shape), idx_s_f.reshape(kv_st.idx_scale.shape))

class Dsv32Runtime:
    def __init__(self, cfg: Dsv32Config, weights: Dsv32Weights, kv: Dsv32KvPools, stage: pps.StageSelection, *, use_gmm_v2: bool = True) -> None:
        jax, _, _ = sbind.require_worker_jax()
        self.cfg, self.weights, self.kv, self.stage = cfg, weights, kv, stage
        self._loaded_layers = tuple(stage.loaded_layers())
        self._scfg = (float(cfg.rms_norm_eps), int(cfg.num_attention_heads), int(cfg.qk_nope_head_dim), int(cfg.qk_rope_head_dim), int(cfg.v_head_dim), int(cfg.kv_lora_rank), int(cfg.index_n_heads), int(cfg.index_head_dim), int(cfg.index_topk), mla_attention_scale(cfg), float(cfg.indexer_softmax_scale), tuple(cfg.quant.weight_block_size), (int(cfg.num_experts_per_tok), int(cfg.n_group), int(cfg.topk_group), float(cfg.routed_scaling_factor)), bool(use_gmm_v2))
        self._layer_exec = lcomp.CompiledLayerExecutor(jax=jax, label="dsv32")
        self.layer_exec = self._layer_exec
        sigs = tuple("moe" if weights.layers[l].is_moe else "dense" for l in self._loaded_layers)
        self._layer_groups = lcomp.plan_layer_groups(sigs)
        self._device_spans: List[Tuple[Any, Tuple[lcomp.LayerGroupSpec, ...]]] = []
        for grp in self._layer_groups:
            dev = weights.layers[self._loaded_layers[grp.layer_indices[0]]].device
            if self._device_spans and self._device_spans[-1][0] == dev:
                self._device_spans[-1] = (dev, self._device_spans[-1][1] + (grp,))
            else:
                self._device_spans.append((dev, (grp,)))
        for sig in lcomp.unique_group_sigs(self._layer_groups):
            self._layer_exec.get_or_build(("layer", sig, None), lambda _s=sig: self._build_layer_fn_for_sig(_s), donate_argnums=(1,))
    def _build_layer_fn_for_sig(self, sig: Tuple[Any, ...]) -> Any:
        is_moe, scfg = (sig[0] == "moe"), self._scfg
        return lambda h_in, kv_st, lw_t, *shared: _layer_forward_core(h_in, lw_t, kv_st, *shared, is_moe=is_moe, scfg=scfg)
    def _build_layer_fn(self, grp: lcomp.LayerGroupSpec) -> Any:
        return self._build_layer_fn_for_sig(grp.sig)
    @property
    def _dense_jit(self) -> Any:
        return self._layer_exec.get_or_build(("layer", ("dense",), None), lambda: self._build_layer_fn_for_sig(("dense",)), donate_argnums=(1,))
    @property
    def _moe_jit(self) -> Any:
        return self._layer_exec.get_or_build(("layer", ("moe",), None), lambda: self._build_layer_fn_for_sig(("moe",)), donate_argnums=(1,))
    def _prep_step_device(self, view: DeviceBlockTableView, T: int, dev: Any) -> Tuple[Any, ...]:
        jax, _, jnp = sbind.require_worker_jax()
        p_b, mpt, ipt = int(view.block_table_d.shape[1]), int(self.kv.page_tokens[TAG_MLA_KV]), int(self.kv.page_tokens[TAG_INDEXER])
        M, n_ms, n_is = p_b * mpt, int(self.kv.num_blocks[TAG_MLA_KV]) * mpt, int(self.kv.num_blocks[TAG_INDEXER]) * ipt
        def _build() -> Any:
            def _fn(bt: Any, sl: Any, kva: Any, cu: Any, ts: Any, ps: Any) -> Tuple[Any, ...]:
                j = jnp.arange(M, dtype=jnp.int32)
                mrows = bt[:, j // mpt] * mpt + (j % mpt)
                irows = bt[:, jnp.clip(j // ipt, 0, p_b - 1)] * ipt + (j % ipt)
                kslot = jnp.arange(T, dtype=jnp.int32) - cu[ts] + sl[ts]
                tv = jnp.arange(T, dtype=jnp.int32) < cu[-1]
                dmla = jnp.where(tv & (kslot >= 0) & (kslot < M), mrows[ts, jnp.clip(kslot, 0, M - 1)], jnp.int32(n_ms))
                didx = jnp.where(tv & (kslot >= 0) & (kslot < M), irows[ts, jnp.clip(kslot, 0, M - 1)], jnp.int32(n_is))
                return ts, ps, kslot, kva, dmla, didx, mrows, irows
            return _fn
        puts = tuple(jax.device_put(a, dev) for a in (view.block_table_d, view.seq_lens_d, view.kv_ends_d, view.cu_q_d, view.tok_seq_id_d[:T], view.positions_d[:T]))
        return self._layer_exec.run_stage(("step_idx", int(view.block_table_d.shape[0]), p_b, T), _build, puts)
    def embed_tokens(self, token_ids: Any, *, resolve_ids_fn: Any = None) -> Any:
        jax, _, _ = sbind.require_worker_jax()
        if self.weights.embed_tokens is None: raise RuntimeError("embed_tokens absent (is_first_stage=False)")
        ids = jax.device_put(token_ids, self.weights.device0)
        if resolve_ids_fn is not None: ids = resolve_ids_fn(ids)
        return self._layer_exec.run_stage(("embed", "embed", None), lambda: (lambda w, idx: w[idx]), (self.weights.embed_tokens, ids))
    def forward_hidden(self, h: Any, view: DeviceBlockTableView, *, is_last_stage: bool) -> Any:
        jax, lax, jnp = sbind.require_worker_jax()
        T = int(h.shape[0])
        cache: Dict[Any, Tuple[Any, ...]] = {}
        cur = h
        for dev, dev_groups in self._device_spans:
            if dev not in cache:
                tseq, tpos, kslot, kva, dmla, didx, mrows, irows = self._prep_step_device(view, T, dev)
                rc, rs = self._layer_exec.run_stage(("rope", "gather", None), lambda: (lambda c, s, idx: (c[idx], s[idx])), (self.weights.rope_cos[dev], self.weights.rope_sin[dev], tpos))
                cache[dev] = (rc, rs, self.weights.hadamard[dev], tseq, kslot, kva, dmla, didx, mrows, irows)
            cur, _ = self._layer_exec.run_groups(
                jax.device_put(cur, dev), dev_groups, phase="layer", bucket_key=None,
                get_group_weights=lambda g: self.weights.layers[self._loaded_layers[g.layer_indices[0]]].tensors,
                get_group_state=lambda g: self.kv.layer_state(self._loaded_layers[g.layer_indices[0]]),
                set_group_state=lambda g, st: self.kv.replace_layer(self._loaded_layers[g.layer_indices[0]], st),
                build_group_fn=self._build_layer_fn, shared_args=cache[dev], donate_argnums=(1,),
            )
        if is_last_stage and self.weights.final_norm is not None:
            eps = float(self.cfg.rms_norm_eps)
            return self._layer_exec.run_stage(("final_norm", "final_norm", None), lambda: (lambda x, w, _e=eps: norms.rms_norm(x, w, _e, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax)), (jax.device_put(cur, self.weights.device0), self.weights.final_norm))
        return cur

def _hidden_to_wire_host_crop(arr: Any, rows: int) -> Tuple[bytes, str, List[int]]:
    data, dt, shp = bfw.jax_to_wire(arr)
    if int(shp[0]) == int(rows):
        return data, dt, shp
    import numpy as np
    u16 = np.frombuffer(data, dtype=np.uint16).reshape(tuple(shp))[: int(rows)]
    return np.ascontiguousarray(u16).tobytes(), dt, [int(rows), int(shp[1])]


def _apply_hack_layer_num(mcfg: Any, hack: Any) -> Any:
    if hack is None:
        return mcfg
    if type(hack) is not int or not 1 <= hack <= mcfg.num_hidden_layers:
        raise ValueError(f"hack_layer_num out of [1, {mcfg.num_hidden_layers}]: {hack!r}")
    if hack < mcfg.num_hidden_layers:
        mcfg = dataclasses.replace(mcfg, num_hidden_layers=hack, first_k_dense_replace=min(mcfg.first_k_dense_replace, hack))
        mcfg.validate()
    return mcfg


def _ensure_mla_idx_ssots_for_spec(runner: Any, spec: Any) -> None:
    if not runner._plan_ready:
        return
    if runner._ssot_mla is not None and (
        int(spec.max_seqs) > runner._ssot_mla.spec.s_max
        or int(spec.max_blocks_per_seq) > runner._ssot_mla.spec.p_max
        or int(spec.max_tokens) > runner._ssot_mla.spec.t_max
    ):
        runner._ssot_mla.detach_shm_ring()
        if runner._ssot_idx is not None:
            runner._ssot_idx.detach_shm_ring()
        runner._ssot_mla = runner._ssot_idx = None
    runner._ensure_ssots()


def _pick_mla_step_buckets(prefill_buckets: Sequence[int], mode: str, total: int, n_seq: int) -> Tuple[int, int]:
    s_b = next_pow2_bucket(n_seq)
    if mode == "decode":
        return max(s_b, next_pow2_bucket(total)), s_b
    t_b = next((b for b in prefill_buckets if b >= max(1, int(total))), next_pow2_bucket(max(1, int(total))))
    return t_b, s_b


class Dsv32Runner(FixedRingRunnerMixin, TpuSpmdRunner):
    name = "dsv32_runner"
    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.model_path, self.mtp_enabled, self._plan_ready, self.p_max, self.s_max, self.t_max = "", False, False, 16, 64, 4096
        self.dsv32_config = self.memory = self.kv = self.weights = self.runtime = self.stage = self._layer_exec = self._lm_head_2d = None
        self._prefill_buckets: Tuple[int, ...] = ()
        self._ssot_mla: Optional[FixedBlockTableSSOT] = None
        self._ssot_idx: Optional[FixedBlockTableSSOT] = None
        self.pool_num_blocks: Dict[str, int] = {}
        self.pool_page_tokens: Dict[str, int] = {}
        self.pool_bytes: Dict[str, int] = {}
    @property
    def layer_exec(self) -> Any: return self._layer_exec
    def init_plan(self) -> None:
        mp = self.config["model_path"] if "model_path" in self.config else None
        if type(mp) is not str or not mp: raise ValueError("init config requires model_path (str)")
        self.model_path = mp
        cfg = _apply_hack_layer_num(Dsv32Config.from_checkpoint(mp), self.config["hack_layer_num"] if "hack_layer_num" in self.config else None)
        self.dsv32_config, self.memory, self.stage = cfg, Dsv32MemoryModel(cfg), pps.resolve_pp_stage(self.config, cfg.num_hidden_layers, respect_hack_layer_num=True)
        self.layers, self.is_first_stage, self.is_last_stage = tuple(self.stage.loaded_layers()), self.stage.is_first_stage, self.stage.is_last_stage
        self.mtp_enabled = bool(self.stage.is_last_stage and (self.config["mtp_enabled"] if "mtp_enabled" in self.config else False))
        raw = self.config["pools"] if "pools" in self.config else None
        if type(raw) is not dict or set(raw) != set(KV_TAGS): raise ValueError("init config requires pools dict {mla_kv, indexer_kv}")
        self.pool_num_blocks, self.pool_page_tokens, self.pool_bytes = {}, {}, {}
        for tag in KV_TAGS:
            e = raw[tag] if type(raw[tag]) is dict else {"num_blocks": raw[tag]}
            nb_v = e["num_blocks"] if "num_blocks" in e else None
            ps_v = e["page_size"] if "page_size" in e else None
            self.pool_num_blocks[tag], self.pool_page_tokens[tag] = positive_pool_field(tag, "num_blocks", nb_v), positive_pool_field(tag, "page_size", ps_v, DEFAULT_PAGE_TOKENS)
            self.pool_bytes[tag] = self.memory.pool_bytes(tag, self.pool_num_blocks[tag], self.pool_page_tokens[tag])
        self.page_size = self.pool_page_tokens[TAG_MLA_KV]
        raw_mbps = self.config["max_blocks_per_seq"] if ("max_blocks_per_seq" in self.config and self.config["max_blocks_per_seq"] is not None) else self.pool_num_blocks[TAG_MLA_KV]
        self.p_max = max(1, int(raw_mbps))
        max_bt = int(self.config["max_num_batched_tokens"] if ("max_num_batched_tokens" in self.config and self.config["max_num_batched_tokens"] is not None) else 4096)
        raw_pb = self.config["prefill_token_buckets"] if ("prefill_token_buckets" in self.config and self.config["prefill_token_buckets"] is not None) else None
        self._prefill_buckets = bmeta.positive_buckets(raw_pb, "prefill_token_buckets") if raw_pb is not None else (tuple(b for b in (64, 128, 256, 512, 1024, 2048) if b <= max_bt) or (next_pow2_bucket(max_bt),))
        self.t_max = max(2048, max_bt)
        raw_mns = self.config["max_num_seqs"] if ("max_num_seqs" in self.config and self.config["max_num_seqs"] is not None) else 64
        self.s_max = max(64, int(raw_mns), next_pow2_bucket(self.t_max))
        self._plan_ready = True
    def _ensure_ssots(self, dev0: Any = None) -> None:
        if self._ssot_mla is not None: return
        jax, _, _ = sbind.require_worker_jax()
        if self._fixed_ring_spec is not None:
            self.p_max = max(self.p_max, int(self._fixed_ring_spec.max_blocks_per_seq))
            self.s_max = max(self.s_max, int(self._fixed_ring_spec.max_seqs))
            self.t_max = max(self.t_max, int(self._fixed_ring_spec.max_tokens))
        self._ssot_mla = FixedBlockTableSSOT(PoolSSOTSpec(TAG_MLA_KV, self.pool_num_blocks[TAG_MLA_KV], self.pool_page_tokens[TAG_MLA_KV], self.p_max, self.s_max, self.t_max, kv_ranks=1), sharding=dev0, rep_sharding=dev0, jax_mod=jax, use_jax=True)
        self._ssot_idx = FixedBlockTableSSOT(PoolSSOTSpec(TAG_INDEXER, self.pool_num_blocks[TAG_INDEXER], self.pool_page_tokens[TAG_INDEXER], self.p_max, self.s_max, self.t_max, kv_ranks=1), sharding=dev0, rep_sharding=dev0, jax_mod=jax, use_jax=True)
    def _ssot_specs_for(self, spec: Any = None) -> Tuple[Tuple[Optional[Any], Optional[str]], ...]:
        del spec
        return ((self._ssot_mla, TAG_MLA_KV), (self._ssot_idx, TAG_INDEXER))
    def _ensure_ssots_for_spec(self, spec: Any) -> None:
        _ensure_mla_idx_ssots_for_spec(self, spec)
    def _before_close(self) -> None: self.on_async_reset([])
    def init(self) -> None:
        if not self._plan_ready: self.init_plan()
        jax, _, _ = sbind.require_worker_jax()
        rot = self.config["stage_device_rotate"] if "stage_device_rotate" in self.config else None
        devs = list(jax.devices())[:1] if rot is False else list(jax.devices())
        assert self.dsv32_config is not None and self.stage is not None
        self._lm_head_2d = None
        self.weights = load_dsv32_weights(self.dsv32_config, self.config, self.stage, devs)
        self._ensure_ssots(devs[0])
        if self._fixed_ring_spec is not None: self.init_fixed_ring(self._fixed_ring_spec)
        self.kv = Dsv32KvPools(self.dsv32_config, self.stage, self.pool_num_blocks, self.pool_page_tokens, layer_devices=self.weights.layer_devices, device0=devs[0], ssot_mla=self._ssot_mla, ssot_idx=self._ssot_idx)
        self.register_kv_wire(self.kv.wire_descs, aliases={"default": TAG_MLA_KV}, default_tag=TAG_MLA_KV, label="dsv32 kv")
        gmm_v2 = bool(self.config["use_gmm_v2"] if "use_gmm_v2" in self.config else True)
        self.runtime, self._weights_ready = Dsv32Runtime(self.dsv32_config, self.weights, self.kv, self.stage, use_gmm_v2=gmm_v2), True
        self._layer_exec = self.runtime._layer_exec
        cap = int(self.config["max_num_seqs"] if "max_num_seqs" in self.config else 64)
        self._init_async_runner(self.config, chain_name="dsv32_async", capacity=cap, row_width=1, reset_fn=self._on_async_reset)
    def _on_async_reset(self, _dropped: List[int]) -> None:
        if self.kv is not None: self.kv.reset_all()
        self._future_token_ids_map = None
    def _pick_step_buckets(self, mode: str, total: int, n_seq: int) -> Tuple[int, int]:
        return _pick_mla_step_buckets(self._prefill_buckets, mode, total, n_seq)
    def _stage_inputs(self, inputs: Mapping[str, Any]) -> Tuple[DeviceBlockTableView, int, int, str]:
        self._ensure_ssots()
        assert self._ssot_mla is not None and self.weights is not None
        lim = int(self.weights.rope_cos[self.weights.device0].shape[0])
        if INPUT_FIXED_STEP_ARGS in inputs:
            wire, hdr = inputs[INPUT_FIXED_STEP_ARGS], inputs[INPUT_FIXED_STEP_HEADER]
            if INPUT_FIXED_STEP_SPEC in inputs and (spec := inputs[INPUT_FIXED_STEP_SPEC]) is not None and self._fixed_ring_spec is not spec: self.init_fixed_ring(spec)
            tot, n_seq, mode = int(hdr.total_tokens), int(hdr.num_seqs), ("decode" if str(hdr.mode) == MODE_DECODE else "prefill")
            t_b, s_b = self._pick_step_buckets(mode, tot, n_seq)
            return self._ssot_mla.stage_step_inplace(header=hdr, tcp_frame=wire.tcp_frame, t_bucket=t_b, s_bucket=s_b), tot, n_seq, mode
        bmeta.validate_forward_batch(inputs, tuple(bmeta.PoolGeometry(self.pool_page_tokens[t], self.pool_num_blocks[t], t) for t in KV_TAGS), error=ValueError)
        sl, cu = inputs[INPUT_SEQ_LENS], inputs[INPUT_CU_SEQLENS]
        pos = inputs[INPUT_POSITIONS] if INPUT_POSITIONS in inputs else None
        if any(int(s) < 0 for s in sl) or (lim > 0 and (any(int(s) + (int(cu[i + 1]) - int(cu[i])) > lim for i, s in enumerate(sl)) or (pos is not None and (len(pos) != len(inputs[INPUT_TOKEN_IDS]) or any(not 0 <= int(p) < lim for p in pos))))): raise ValueError(f"seq_lens/kv_after/positions invalid for limit {lim}")
        front = self.parse_forward_front(inputs, reorder_decode_first=False)[0]
        tot, n_seq = int(front.cu_q[-1]), len(front.seq_lens)
        t_b, s_b = self._pick_step_buckets(front.mode, tot, n_seq)
        view = self._ssot_mla.stage_step_inplace(token_ids=front.token_ids, positions=front.positions, seq_lens=front.seq_lens, cu_q=front.cu_q, block_tables=front.block_tables, t_bucket=t_b, s_bucket=s_b)
        return view, tot, n_seq, front.mode
    def _run_hidden(self, inputs: Dict[str, Any], hidden_in: Any = None, *, use_device_ids: bool = True) -> Tuple[Any, int, int, str]:
        if not self._plan_ready or not self._weights_ready or self.runtime is None or self.stage is None or self.weights is None: raise RuntimeError("Dsv32Runner forward before init()")
        view, tot, n_seq, mode = self._stage_inputs(inputs)
        if hidden_in is None:
            if not self.stage.is_first_stage: raise ValueError("is_first_stage=False requires hidden_states")
            h0 = self.runtime.embed_tokens(view.token_ids_d, resolve_ids_fn=self.resolve_device_input_ids if use_device_ids else None)
        else:
            jax, _, jnp = sbind.require_worker_jax()
            h0 = bfw.wire_to_jax(hidden_in, self.weights.layer_devices[self.stage.layer_start] if self.stage.num_stage_layers > 0 else self.weights.device0).astype(jnp.bfloat16)
            if int(h0.shape[0]) < int(view.token_ids_d.shape[0]):
                h0 = jax.jit(lambda a, _t=int(view.token_ids_d.shape[0]): jnp.pad(a, ((0, _t - int(a.shape[0])), (0, 0))))(h0)
        return self.runtime.forward_hidden(h0, view, is_last_stage=self.stage.is_last_stage), tot, n_seq, mode
    def _lm_head_matrix(self) -> Any:
        if self._lm_head_2d is not None: return self._lm_head_2d
        if self.weights is None or self.weights.lm_head is None: return None
        lm = self.weights.lm_head
        if lm.scale is None: self._lm_head_2d = lm.w.T
        else:
            assert self.dsv32_config is not None
            self._lm_head_2d = sbind.blockwise_dequant_fp8_to_bf16_jax(lm.w, lm.scale, self.dsv32_config.quant.weight_block_size, out_dtype="bfloat16").T
        return self._lm_head_2d
    def _update_future_tokens(self, inputs: Mapping[str, Any], out_dev: Any, n_seq: Optional[int] = None, mode: Optional[str] = None) -> None:
        eff_mode = str(mode) if mode is not None else str(inputs[INPUT_MODE] if INPUT_MODE in inputs else "prefill")
        if self.token_substitutor is None or not self.token_substitutor.enabled or self.weights is None or self.stage is None or not self.stage.is_last_stage or eff_mode != MODE_DECODE:
            return
        eff_n_seq = int(n_seq) if n_seq is not None else len(inputs["slot_indices"])
        self.update_future_map_greedy(out_dev, self._lm_head_matrix(), inputs, eff_n_seq, sharding_or_device=self.weights.device0)
    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, achain.ForwardMeta]:
        hin = (inputs["hidden_states"] if "hidden_states" in inputs else None) if (self.stage is not None and not self.stage.is_first_stage) else None
        try: out, tot, n_seq, mode = self._run_hidden(inputs, hin)
        except (RuntimeError, ValueError, TypeError, KeyError) as exc: raise achain.PreEnqueueError(str(exc)) from exc
        assert self.dsv32_config is not None
        fut_in: Mapping[str, Any] = {"slot_indices": list(inputs[INPUT_FIXED_STEP_ARGS].request_slots)} if (INPUT_FIXED_STEP_ARGS in inputs and inputs[INPUT_FIXED_STEP_ARGS].request_slots) else inputs
        self._update_future_tokens(fut_in, out, n_seq, mode)
        return out, None, achain.make_forward_meta(total_tokens=tot, bucket_rows=int(out.shape[0]), hidden_size=int(self.dsv32_config.hidden_size), mode=mode, num_seqs=n_seq)
    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if self.async_enabled: return super().forward(inputs)
        hin = (inputs["hidden_states"] if "hidden_states" in inputs else None) if (self.stage is not None and not self.stage.is_first_stage) else None
        out, tot, _, _ = self._run_hidden(inputs, hin)
        return {"hidden_states": _hidden_to_wire_host_crop(out, tot)}
    def forward_stage(self, hidden_or_inputs: Any, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if inputs is None and type(hidden_or_inputs) is not dict: raise TypeError("Dsv32Runner.forward_stage requires inputs dict")
        eff_in, hin = (dict(hidden_or_inputs), hidden_or_inputs["hidden_states"] if "hidden_states" in hidden_or_inputs else None) if inputs is None else (inputs, hidden_or_inputs)
        out, tot, _, _ = self._run_hidden(eff_in, hin, use_device_ids=False)
        return {"hidden_states": _hidden_to_wire_host_crop(out, tot)}
    def _mtp_pending(self, op: str) -> Dict[str, Any]:
        p = pending_by_segment(PENDING, "mtp_draft_pool")
        raise Dsv32PendingError(f"[{p.segment}] {op} pending ({p.trigger}; {p.milestone})")
    def mtp_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        del inputs
        return self._mtp_pending("mtp_propose")
    def mtp_commit(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        del inputs
        return self._mtp_pending("mtp_commit")
    def state(self) -> Dict[str, Any]:
        extra: Dict[str, Any] = {"plan_ready": bool(self._plan_ready), "mtp_enabled": bool(self.mtp_enabled), "tp_size": 1, "loaded_layers": list(self.layers), "faces": [f.as_dict() for f in FACES], "pending": [p.as_dict() for p in PENDING], **({"config": self.dsv32_config.summary()} if self.dsv32_config is not None else {}), **({"memory": self.memory.summary(), "pools": {t: {"num_blocks": self.pool_num_blocks[t] if t in self.pool_num_blocks else None, "page_tokens": self.pool_page_tokens[t] if t in self.pool_page_tokens else None, "bytes": self.pool_bytes[t] if t in self.pool_bytes else None} for t in KV_TAGS}} if self.memory is not None else {}), **({"layer_compile": self._layer_exec.stats()} if self._layer_exec is not None else {})}
        return self.base_state_panel(extra)
def runner_factory(config: Dict[str, Any]) -> Dsv32Runner: return Dsv32Runner(config)
