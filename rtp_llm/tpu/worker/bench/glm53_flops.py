# -*- coding: utf-8 -*-
"""GLM-5.3 exact ModelFlopSpec factory, prefill roofline, and DP+EP decode HBM model (L3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from typing import Dict, Optional, Protocol

from rtp_llm.tpu.worker.bench.contracts import HardwarePeakSpec, ModelFlopSpec, TPU7X_SPEC

__all__ = [
    "Glm53DecodeRooflineSpec",
    "Glm53ModelFlopSpecFactory",
    "IModelFlopSpecFactory",
    "PrefillRoofline",
    "decode_bytes_per_chip",
    "decode_floor_ms",
    "dsa_effective_head_dim",
    "full_indexer_layer_count",
    "mtp_round_roofline",
    "roofline",
]

_DEFAULT_LAYERS = 78
_DENSE_LAYERS = 3
_MLA_PROJ_PARAMS = 165_019_648
_INDEXER_PROJ_PARAMS = 9_371_648
_ROUTED_ACTIVE_PARAMS = 301_989_888
_SHARED_EXPERT_PARAMS = 37_748_736
_ROUTER_PARAMS = 1_572_864
_DENSE_MLP_PARAMS = 226_492_416
_MOE_LAYER_PARAMS = _MLA_PROJ_PARAMS + _ROUTED_ACTIVE_PARAMS + _SHARED_EXPERT_PARAMS + _ROUTER_PARAMS
_DENSE_LAYER_PARAMS = _MLA_PROJ_PARAMS + _DENSE_MLP_PARAMS
_N_HEADS = 64
_DSA_TOPK = 2048
_ABSORBED_HEAD_DIM = 544.0
_INDEXER_HEAD_DIM = 128
_INDEXER_HEADS = 32
_MLA_KV_BYTES_PER_TOK = 640.0
_IDX_KV_BYTES_PER_TOK = 256.0
_DEFAULT_PREFILL_WEIGHT_BYTES_78L = 401.3e9


def full_indexer_layer_count(num_layers: int = _DEFAULT_LAYERS, freq: int = 4, offset: int = 3) -> int:
    """Count full-indexer layers matching ``glm53/config.py:full_indexer_layer_ids``."""
    return sum(1 for i in range(int(num_layers)) if max(i - int(offset) + 1, 0) % int(freq) == 0)


def dsa_effective_head_dim(seq_len: int, *, num_layers: int = _DEFAULT_LAYERS, include_indexer: bool = True) -> float:
    """Effective ``head_dim`` reproducing DSA top-2048 causal score FLOPs plus optional indexer cost."""
    s = max(1, int(seq_len))
    k = float(_DSA_TOPK)
    if s <= _DSA_TOPK:
        d_attn = _ABSORBED_HEAD_DIM
    else:
        d_attn = (2.0 * _ABSORBED_HEAD_DIM) * (k / float(s) - (k * k) / (2.0 * float(s) * float(s)))
    if not include_indexer:
        return d_attn
    n_idx = full_indexer_layer_count(num_layers)
    d_idx = float(n_idx * _INDEXER_HEADS * _INDEXER_HEAD_DIM) / (2.0 * float(num_layers) * float(_N_HEADS))
    return d_attn + d_idx


class IModelFlopSpecFactory(Protocol):
    def spec(self, *, num_layers: int, seq_len: int, include_indexer: bool = True) -> ModelFlopSpec: ...


class Glm53ModelFlopSpecFactory:
    """Exact prefill ``ModelFlopSpec`` factory implementing GLM-5.3 Stage-0 Section 1 formulas."""

    def spec(
        self,
        *,
        num_layers: int = _DEFAULT_LAYERS,
        seq_len: int = 4096,
        include_indexer: bool = True,
        precision: str = "fp8",
    ) -> ModelFlopSpec:
        n_layers = int(num_layers)
        if n_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        n_dense = min(_DENSE_LAYERS, n_layers)
        n_moe = max(0, n_layers - n_dense)
        n_idx = full_indexer_layer_count(n_layers) if include_indexer else 0
        active_params = n_moe * _MOE_LAYER_PARAMS + n_dense * _DENSE_LAYER_PARAMS + n_idx * _INDEXER_PROJ_PARAMS
        active_b = float(active_params) / 1e9
        routed_total = float(n_moe * 256 * _SHARED_EXPERT_PARAMS)
        non_routed = float(n_dense * _DENSE_LAYER_PARAMS + n_moe * (_MLA_PROJ_PARAMS + _SHARED_EXPERT_PARAMS + _ROUTER_PARAMS) + n_idx * _INDEXER_PROJ_PARAMS)
        total_b = (routed_total + non_routed + 1.90e9) / 1e9
        head_dim = dsa_effective_head_dim(seq_len, num_layers=n_layers, include_indexer=include_indexer)
        kv_bytes_per_layer = (float(n_layers) * _MLA_KV_BYTES_PER_TOK + float(n_idx) * _IDX_KV_BYTES_PER_TOK) / float(n_layers)
        scale_w = float(n_layers) / float(_DEFAULT_LAYERS)
        weight_bytes_total = _DEFAULT_PREFILL_WEIGHT_BYTES_78L * scale_w
        weight_bpp = weight_bytes_total / float(active_params) if active_params > 0 else 1.0
        return ModelFlopSpec(
            model_name="glm53_dsa_full" if n_layers == _DEFAULT_LAYERS else f"glm53_dsa_{n_layers}l",
            active_params_b=round(active_b, 4),
            total_params_b=round(total_b, 1),
            num_layers=n_layers,
            hidden_size=6144,
            num_q_heads=_N_HEADS,
            num_kv_heads=1,
            head_dim=head_dim,
            kv_bytes_per_token_per_layer=kv_bytes_per_layer,
            weight_bytes_per_param=round(weight_bpp, 3),
            precision=precision,
            attn_span_cap=0,
            prefill_weight_bytes_override=weight_bytes_total,
        )

    def for_prompt_len(
        self,
        seq_len: int,
        *,
        num_layers: int = _DEFAULT_LAYERS,
        include_indexer: bool = True,
        precision: str = "fp8",
    ) -> ModelFlopSpec:
        return self.spec(
            num_layers=num_layers,
            seq_len=seq_len,
            include_indexer=include_indexer,
            precision=precision,
        )

    def from_config(
        self,
        cfg: Any,
        *,
        phase: str = "prefill",
        prompt_len: int = 4096,
        include_indexer: bool = True,
        precision: str = "fp8",
    ) -> ModelFlopSpec:
        del phase
        if type(cfg) is dict:
            cmap = cfg["text_config"] if ("text_config" in cfg and type(cfg["text_config"]) is dict) else cfg
        elif is_dataclass(cfg):
            cmap = asdict(cfg)
        else:
            raise TypeError(f"unsupported config type for Glm53ModelFlopSpecFactory.from_config: {type(cfg).__name__}")
        n_layers = int(cmap.get("num_hidden_layers", cmap.get("num_layers", _DEFAULT_LAYERS)))
        return self.spec(
            num_layers=n_layers,
            seq_len=prompt_len,
            include_indexer=include_indexer,
            precision=precision,
        )


@dataclass(frozen=True)
class PrefillRoofline:
    """Per-MoE-layer prefill roofline breakdown matching GLM-5.3 Stage-0 Section 3."""

    cfg: str
    seq_len: int
    n_dev: int
    gemm_ms: float
    attn_ms: float
    idx_ms: float
    ici_ms: float
    hbm_w_ms: float
    num_layers: int = _DEFAULT_LAYERS
    fp8_tflops_per_chip: float = TPU7X_SPEC.fp8_tflops_per_chip
    active_flops_per_step: float = 0.0

    def serial_ms(self) -> float:
        compute_or_w = max(self.gemm_ms, self.hbm_w_ms) if self.hbm_w_ms > self.gemm_ms else self.gemm_ms
        return compute_or_w + self.attn_ms + self.idx_ms + self.ici_ms

    def total_serial_ms(self) -> float:
        return self.serial_ms() * float(self.num_layers)

    def mfu_ceiling(self, overlap_ici: bool = False) -> float:
        step_per_layer = max(self.gemm_ms, self.hbm_w_ms) + self.attn_ms + self.idx_ms + (0.0 if overlap_ici else self.ici_ms)
        step_s = step_per_layer * float(self.num_layers) / 1000.0
        if step_s <= 0.0 or self.n_dev < 1 or self.fp8_tflops_per_chip <= 0.0:
            return 0.0
        peak_flops = float(self.n_dev) * float(self.fp8_tflops_per_chip) * 1e12 * step_s
        return (self.active_flops_per_step / peak_flops) * 100.0

    @property
    def step_tflop(self) -> float:
        return self.active_flops_per_step / 1e12

    @property
    def compute_floor_ms(self) -> float:
        if self.n_dev < 1 or self.fp8_tflops_per_chip <= 0.0:
            return 0.0
        return (self.active_flops_per_step / (float(self.n_dev) * float(self.fp8_tflops_per_chip) * 1e12)) * 1000.0


def roofline(
    cfg: str,
    seq_len: int,
    n_dev: int,
    hw: HardwarePeakSpec = TPU7X_SPEC,
    *,
    dcn_gbs: Optional[float] = None,
) -> PrefillRoofline:
    """Analytic per-layer prefill roofline for ``cfg`` in ``('tp_ep', 'cp_ep')``."""
    mode = str(cfg).strip().lower()
    if mode not in ("tp_ep", "cp_ep"):
        raise ValueError(f"cfg must be 'tp_ep' or 'cp_ep', got {cfg!r}")
    s = int(seq_len)
    n = int(n_dev)
    if s < 1 or n < 1:
        raise ValueError(f"seq_len and n_dev must be >= 1, got {seq_len}, {n_dev}")
    fp8_tf = float(hw.fp8_tflops_per_chip)
    bf16_tf = float(hw.bf16_tflops_per_chip)
    hbm_gbs = float(hw.hbm_bw_gb_s_per_chip)
    ici_gbs = float(hw.ici_bw_gb_s_per_chip)
    comm_gbs = float(dcn_gbs) if (dcn_gbs is not None and dcn_gbs > 0.0 and n > 8) else ici_gbs

    # Sparse KV gather bytes across sequence causal tokens (for sparse attention tiers)
    k = min(s, _DSA_TOPK)
    causal_sparse_toks = float(k * (k + 1)) / 2.0 + float(max(0, s - k) * _DSA_TOPK)
    if mode == "tp_ep":
        # Replicated q_a/kv_a/router (35.3 MF) + sharded attn/shared/routed divided by n
        gemm_mf_per_tok = 35.3 + (1012.7 - 35.3) / float(n)
        gemm_ms = (gemm_mf_per_tok * 1e6 * float(s)) / (fp8_tf * 1e12) * 1000.0
        attn_bytes = causal_sparse_toks * _MLA_KV_BYTES_PER_TOK
        attn_ms = attn_bytes / (hbm_gbs * 1e9) * 1000.0
        idx_flops = (21.0 / 78.0) * float(_INDEXER_HEADS * _INDEXER_HEAD_DIM) * float(s) * float(s) / 2.0
        idx_ms = idx_flops / (bf16_tf * 1e12) * 1000.0
        ici_bytes = 86e3 * float(s)
        ici_ms = ici_bytes / (comm_gbs * 1e9) * 1000.0
        w_bytes = (165.0 + 38.0 + 6.0 + 75.0 / 78.0 * 256.0 / float(n) * 20.05) * 1e6
        hbm_w_ms = w_bytes / (hbm_gbs * 1e9) * 1000.0
    else:
        gemm_ms = (1012.7e6 * float(s) / float(n)) / (fp8_tf * 1e12) * 1000.0
        if s <= 6144:
            # Masked-dense MLA compute bound when seq_len <= 6144
            d_eff = _ABSORBED_HEAD_DIM if s <= _DSA_TOPK else (2.0 * _ABSORBED_HEAD_DIM) * (float(_DSA_TOPK) / float(s) - float(_DSA_TOPK ** 2) / (2.0 * float(s * s)))
            attn_flops_chip = 2.0 * float(_N_HEADS) * d_eff * float(s) * float(s) / float(n)
            attn_ms = attn_flops_chip / (bf16_tf * 1e12) * 1000.0
        else:
            attn_bytes_chip = float(s) / float(n) * float(_DSA_TOPK) * _MLA_KV_BYTES_PER_TOK
            attn_ms = attn_bytes_chip / (hbm_gbs * 1e9) * 1000.0
        idx_flops_chip = (21.0 / 78.0) * float(_INDEXER_HEADS * _INDEXER_HEAD_DIM) * (float(s) * float(s) / 2.0) / float(n)
        idx_ms = idx_flops_chip / (bf16_tf * 1e12) * 1000.0
        ici_bytes_chip = 129e3 * (float(s) / float(n))
        ici_ms = ici_bytes_chip / (comm_gbs * 1e9) * 1000.0
        # Replicated attn+shared+router (209 MB) + EP experts (256/n * 20.05 MB * 75/78)
        w_bytes = (209.0 + (256.0 / float(n)) * 18.875) * 1e6
        hbm_w_ms = w_bytes / (hbm_gbs * 1e9) * 1000.0

    spec = Glm53ModelFlopSpecFactory().spec(num_layers=_DEFAULT_LAYERS, seq_len=s, include_indexer=True)
    dense_flops = 2.0 * spec.active_params_b * 1e9 * float(s)
    attn_flops = 2.0 * float(spec.num_layers * spec.num_q_heads) * spec.head_dim * float(s * s)
    return PrefillRoofline(
        cfg=mode,
        seq_len=s,
        n_dev=n,
        gemm_ms=gemm_ms,
        attn_ms=attn_ms,
        idx_ms=idx_ms,
        ici_ms=ici_ms,
        hbm_w_ms=hbm_w_ms,
        num_layers=_DEFAULT_LAYERS,
        fp8_tflops_per_chip=fp8_tf,
        active_flops_per_step=dense_flops + attn_flops,
    )


@dataclass(frozen=True)
class Glm53DecodeRooflineSpec:
    """Exact GLM-5.3 DP+EP decode HBM byte model constants (Stage-0 O4 Section 2.1)."""

    num_layers: int = 78
    num_moe_layers: int = 75
    num_indexer_layers: int = 21
    n_experts: int = 256
    topk: int = 8
    replicated_bytes_per_chip: float = 18.95e9
    expert_bytes_per_expert_all_layers: float = 1.504e9
    mla_kv_bytes_per_tok_layer: float = 640.0
    idx_kv_bytes_per_tok_layer: float = 256.0
    dsa_topk_tokens: int = 2048


def decode_bytes_per_chip(
    spec: Glm53DecodeRooflineSpec = Glm53DecodeRooflineSpec(),
    *,
    n_chips: int,
    batch_size: Optional[int] = None,
    bucket: Optional[int] = None,
    q: int = 1,
    ctx: Optional[int] = None,
    kv_len: Optional[int] = None,
    ep: Optional[int] = None,
) -> Dict[str, float]:
    """Per-chip HBM traffic (bytes) for GLM-5.3 DP+EP decode (replicated + EP experts + sparse KV)."""
    chips = int(n_chips)
    raw_bs = batch_size if batch_size is not None else bucket
    if raw_bs is None:
        raise TypeError("decode_bytes_per_chip requires batch_size or bucket")
    bs = int(raw_bs)
    q_steps = int(q)
    kv_ctx = int(ctx if ctx is not None else (kv_len if kv_len is not None else 4096))
    ep_size = chips if ep is None else int(ep)
    if chips < 1 or ep_size < 1 or bs < 1 or q_steps < 1 or kv_ctx < 0:
        raise ValueError("n_chips/ep/batch_size/q must be >= 1 and ctx >= 0")
    t_tot = bs * q_steps
    e_loc = float(spec.n_experts) / float(ep_size)
    p_hit = 1.0 - (1.0 - float(spec.topk) / float(spec.n_experts)) ** t_tot
    experts_touched = e_loc * p_hit
    expert_bytes = experts_touched * float(spec.expert_bytes_per_expert_all_layers)
    replicated_bytes = float(spec.replicated_bytes_per_chip)
    local_seqs = max(1.0, float(bs) / float(chips)) if bs < chips else float(bs) / float(chips)
    kv_per_seq_query = (
        float(kv_ctx) * float(spec.idx_kv_bytes_per_tok_layer) * float(spec.num_indexer_layers)
        + float(min(kv_ctx, spec.dsa_topk_tokens)) * float(spec.mla_kv_bytes_per_tok_layer) * float(spec.num_layers)
    )
    kv_bytes = local_seqs * float(q_steps) * kv_per_seq_query
    total_bytes = replicated_bytes + expert_bytes + kv_bytes
    return {
        "replicated_bytes": replicated_bytes,
        "expert_bytes": expert_bytes,
        "kv_bytes": kv_bytes,
        "total_bytes": total_bytes,
        "experts_per_chip": experts_touched,
    }


def decode_floor_ms(bytes_per_chip: float, hbm_gb_s: float = 3690.0, eff: float = 1.0) -> float:
    """Memory-bandwidth floor time (ms) for GLM-5.3 decode."""
    if float(hbm_gb_s) <= 0.0 or float(eff) <= 0.0:
        raise ValueError(f"hbm_gb_s and eff must be > 0, got {hbm_gb_s}, {eff}")
    return float(bytes_per_chip) / (float(hbm_gb_s) * 1e9 * float(eff)) * 1000.0


def mtp_round_roofline(
    spec: Glm53DecodeRooflineSpec = Glm53DecodeRooflineSpec(),
    *,
    n_chips: int,
    batch_size: Optional[int] = None,
    bucket: Optional[int] = None,
    propose_steps: Optional[int] = None,
    mtp_k: Optional[int] = None,
    ctx: Optional[int] = None,
    kv_len: Optional[int] = None,
    accept_rate: float = 0.7,
    hbm_gb_s: float = 3690.0,
    eff: float = 1.0,
) -> Dict[str, float]:
    """GLM-5.3 MTP round HBM roofline matching Stage-0 O4 Section 2.3."""
    raw_bs = batch_size if batch_size is not None else bucket
    if raw_bs is None:
        raise TypeError("mtp_round_roofline requires batch_size or bucket")
    bs = int(raw_bs)
    raw_p = propose_steps if propose_steps is not None else (mtp_k if mtp_k is not None else 0)
    p = max(0, int(raw_p))
    kv_ctx = int(ctx if ctx is not None else (kv_len if kv_len is not None else 4096))
    a = float(accept_rate)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"accept_rate must be in [0, 1], got {accept_rate}")
    v_bytes = decode_bytes_per_chip(spec, n_chips=n_chips, batch_size=bs, q=p + 1, ctx=kv_ctx)
    verify_ms = decode_floor_ms(v_bytes["total_bytes"], hbm_gb_s=hbm_gb_s, eff=eff)
    # Draft commit+propose: ~0.21 GB draft layer + EP experts(T=B) + (p+1)*1.90 GB replicated draft head
    d_exp = decode_bytes_per_chip(spec, n_chips=n_chips, batch_size=bs, q=1, ctx=kv_ctx)["expert_bytes"] / 75.0
    draft_bytes = (0.21e9 + d_exp + 1.90e9) * float(p) + (1.90e9 if p > 0 else 0.0)
    draft_ms = decode_floor_ms(draft_bytes, hbm_gb_s=hbm_gb_s, eff=eff)
    round_ms = verify_ms + draft_ms
    e_len = sum(a ** i for i in range(p + 1))
    tpot_ms = round_ms / max(e_len, 1e-9)
    return {
        "verify_ms": verify_ms,
        "draft_ms": draft_ms,
        "round_ms": round_ms,
        "round_floor_ms": round_ms,
        "expected_accept_len": e_len,
        "expected_tokens": e_len,
        "tpot_ms": tpot_ms,
        "effective_tpot_floor_ms": tpot_ms,
    }
