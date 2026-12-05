# -*- coding: utf-8 -*-
"""Analytic roofline, per-chip HBM accounting, and ModelFlopSpec builders for Qwen3.8 (L3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Dict, Optional

from rtp_llm.tpu.worker.bench.contracts import ModelFlopSpec

__all__ = [
    "Qwen38RooflineSpec",
    "decode_bytes_per_chip",
    "effective_active_params_b",
    "mtp_round_roofline",
    "qwen38_decode_flop_spec",
    "qwen38_flop_spec_from_config",
    "qwen38_prefill_flop_spec",
    "roofline_floor_ms",
]


@dataclass(frozen=True)
class Qwen38RooflineSpec:
    """Exact Qwen3.8 architecture constants for DP+EP decode and prefill rooflines."""

    layers: int = 48
    gdn: int = 36
    qsa: int = 12
    hidden: int = 2560
    n_experts: int = 512
    topk: int = 10
    expert_params: int = 4_915_200
    dense_fp8_params: int = 2_938_306_560
    dense_bf16_bytes: int = 2_655_518_720
    qsa_topk_tokens: int = 2052
    kv_bytes_per_token_layer: int = 1024
    num_q_heads: int = 24
    num_kv_heads: int = 2
    head_dim: int = 256
    prefill_active_params_b: float = 6.10
    decode_active_params_b: float = 6.625
    total_params_b: float = 125.7
    prefill_weight_bytes: float = 1.24e11


def decode_bytes_per_chip(
    spec: Qwen38RooflineSpec = Qwen38RooflineSpec(),
    *,
    n_chips: int,
    bucket: int,
    q: int,
    kv_len: int,
    kv_elem_bytes: int = 2,
    ep: Optional[int] = None,
) -> Dict[str, float]:
    """Per-chip HBM traffic (bytes) for Regime-S DP+EP decode (replicated dense + EP experts + sparse KV)."""
    chips = int(n_chips)
    bkt = int(bucket)
    q_steps = int(q)
    ctx = int(kv_len)
    elem_b = int(kv_elem_bytes)
    ep_size = chips if ep is None else int(ep)
    if chips < 1 or ep_size < 1 or bkt < 1 or q_steps < 1 or ctx < 0 or elem_b < 1:
        raise ValueError("n_chips/ep/bucket/q/kv_elem_bytes must be >= 1 and kv_len >= 0")
    t_tot = bkt * q_steps
    e_loc = float(spec.n_experts) / float(ep_size)
    p_hit = 1.0 - (1.0 - float(spec.topk) / float(spec.n_experts)) ** t_tot
    experts_per_chip = e_loc * p_hit
    dense_bytes = float(spec.dense_fp8_params) + float(spec.dense_bf16_bytes)
    expert_bytes = experts_per_chip * float(spec.expert_params) * float(spec.layers)
    eff_kv = min(ctx, int(spec.qsa_topk_tokens))
    local_seqs = float(bkt) / float(chips)
    kv_bytes = local_seqs * float(q_steps) * float(eff_kv) * float(spec.kv_bytes_per_token_layer) * float(spec.qsa) * float(elem_b)
    total_bytes = dense_bytes + expert_bytes + kv_bytes
    eff_active_b = total_bytes * float(chips) / 1e9
    return {
        "dense_bytes": dense_bytes,
        "expert_bytes": expert_bytes,
        "kv_bytes": kv_bytes,
        "total_bytes": total_bytes,
        "experts_per_chip": experts_per_chip,
        "effective_active_params_b": eff_active_b,
    }


def effective_active_params_b(
    spec: Qwen38RooflineSpec = Qwen38RooflineSpec(),
    *,
    n_chips: int,
    bucket: int,
    q: int,
    kv_len: int = 0,
    kv_elem_bytes: int = 2,
    ep: Optional[int] = None,
) -> float:
    """Return effective ``active_params_b`` (GB/chip * n_chips) for HBM%-accurate accounting."""
    return decode_bytes_per_chip(
        spec, n_chips=n_chips, bucket=bucket, q=q, kv_len=kv_len, kv_elem_bytes=kv_elem_bytes, ep=ep
    )["effective_active_params_b"]


def roofline_floor_ms(bytes_per_chip: float, hbm_gb_s: float = 3690.0, eff: float = 1.0) -> float:
    """Memory-bandwidth floor time in milliseconds for ``bytes_per_chip`` at ``hbm_gb_s * eff``."""
    if float(hbm_gb_s) <= 0.0 or float(eff) <= 0.0:
        raise ValueError(f"hbm_gb_s and eff must be > 0, got {hbm_gb_s}, {eff}")
    return float(bytes_per_chip) / (float(hbm_gb_s) * 1e9 * float(eff)) * 1000.0


def qwen38_prefill_flop_spec(*, precision: str = "fp8", fp8_kv: bool = False) -> ModelFlopSpec:
    """Exact prefill ``ModelFlopSpec`` for Qwen3.8 (12 QSA layers, 6.10B active, cap=2048)."""
    kv_bytes = 1120.0 if fp8_kv else 2144.0
    return ModelFlopSpec(
        model_name="qwen38",
        active_params_b=6.10,
        total_params_b=125.7,
        num_layers=12,
        hidden_size=2560,
        num_q_heads=24,
        num_kv_heads=2,
        head_dim=256,
        kv_bytes_per_token_per_layer=kv_bytes,
        weight_bytes_per_param=1.0,
        precision=precision,
        attn_span_cap=2048,
        prefill_weight_bytes_override=1.24e11,
    )


def qwen38_decode_flop_spec(
    *,
    n_chips: int = 8,
    bucket: int = 16,
    q: int = 1,
    kv_len: int = 4096,
    kv_elem_bytes: int = 2,
    ep: Optional[int] = None,
    precision: str = "fp8",
) -> ModelFlopSpec:
    """Exact DP+EP decode ``ModelFlopSpec`` for Qwen3.8 with per-chip HBM override."""
    spec = Qwen38RooflineSpec()
    b_info = decode_bytes_per_chip(
        spec, n_chips=n_chips, bucket=bucket, q=q, kv_len=kv_len, kv_elem_bytes=kv_elem_bytes, ep=ep
    )
    kv_bytes = float(spec.kv_bytes_per_token_layer * kv_elem_bytes)
    return ModelFlopSpec(
        model_name="qwen38",
        active_params_b=spec.decode_active_params_b,
        total_params_b=spec.total_params_b,
        num_layers=spec.qsa,
        hidden_size=spec.hidden,
        num_q_heads=spec.num_q_heads,
        num_kv_heads=spec.num_kv_heads,
        head_dim=spec.head_dim,
        kv_bytes_per_token_per_layer=kv_bytes,
        weight_bytes_per_param=1.0,
        precision=precision,
        attn_span_cap=spec.qsa_topk_tokens,
        replicated_weight_bytes_per_chip=b_info["dense_bytes"],
        per_chip_hbm_bytes_override=b_info["total_bytes"],
    )


def _config_to_map(cfg: Any) -> Dict[str, Any]:
    if type(cfg) is dict:
        raw = cfg["text_config"] if ("text_config" in cfg and type(cfg["text_config"]) is dict) else cfg
        return dict(raw)
    if is_dataclass(cfg):
        return asdict(cfg)
    raise TypeError(f"unsupported config type for qwen38_flop_spec_from_config: {type(cfg).__name__}")


def qwen38_flop_spec_from_config(
    cfg: Any,
    *,
    phase: str = "prefill",
    precision: str = "fp8",
    fp8_kv: bool = False,
) -> ModelFlopSpec:
    """Derive a Qwen3.8 ``ModelFlopSpec`` programmatically from a config object or JSON dict."""
    cmap = _config_to_map(cfg)
    h = int(cmap["hidden_size"])
    n_layers = int(cmap["num_hidden_layers"])
    if "full_attn_layers" in cmap and cmap["full_attn_layers"]:
        n_qsa = len(tuple(cmap["full_attn_layers"]))
    elif "layer_types" in cmap and cmap["layer_types"]:
        n_qsa = max(1, sum(1 for t in cmap["layer_types"][:n_layers] if t == "full_attention"))
    else:
        n_qsa = max(1, n_layers // int(cmap.get("full_attention_interval", 4)))
    n_gdn = max(0, n_layers - n_qsa)
    nq = int(cmap["num_attention_heads"])
    nkv = int(cmap["num_key_value_heads"])
    hd = int(cmap["head_dim"])
    topk = int(cmap["num_experts_per_tok"])
    moe_i = int(cmap["moe_intermediate_size"])
    sh_i = int(cmap["shared_expert_intermediate_size"])
    n_exp = int(cmap["num_experts"])
    gdn_k_dim = int(cmap["linear_num_key_heads"]) * int(cmap["linear_key_head_dim"])
    gdn_v_dim = int(cmap["linear_num_value_heads"]) * int(cmap["linear_value_head_dim"])
    gdn_proj_mac = h * (2 * gdn_k_dim + 2 * gdn_v_dim + int(cmap["linear_num_value_heads"]) * 2) + gdn_v_dim * h
    qsa_proj_mac = h * (
        2 * nq * hd
        + 2 * nkv * hd
        + (int(cmap["indexer_n_heads"]) + int(cmap["indexer_kv_heads"])) * int(cmap["indexer_head_dim"])
    ) + nq * hd * h
    moe_routed_mac = topk * (3 * moe_i * h)
    moe_shared_mac = 3 * sh_i * h
    router_mac = h * n_exp
    hc_lr = int(cmap.get("hc_lowrank", 320))
    hc_cnt = int(cmap.get("hc_count", 4))
    hc_mac = 2 * ((h * hc_cnt) * hc_lr * 2 + (h * hc_cnt) * hc_cnt)
    trunk_params = n_gdn * gdn_proj_mac + n_qsa * qsa_proj_mac + n_layers * (moe_routed_mac + moe_shared_mac + router_mac + hc_mac)
    lm_head_params = int(cmap["vocab_size"]) * h
    active_b = (float(trunk_params) + (0.0 if phase == "prefill" else float(lm_head_params))) / 1e9
    if phase == "prefill":
        active_b += 0.11 * (float(n_gdn) / 36.0)
    routed_total = float(n_layers) * float(n_exp) * float(3 * moe_i * h)
    total_b = (routed_total + float(trunk_params - n_layers * moe_routed_mac) + 2.0 * float(lm_head_params)) / 1e9
    idx_bytes = (int(cmap["indexer_kv_heads"]) * int(cmap["indexer_head_dim"]) * 1) + 64
    kv_bytes = float((2 * nkv * hd * (1 if fp8_kv else 2)) + idx_bytes)
    cap = int(cmap.get("indexer_budget", 2048))
    routed_all_bytes = routed_total + float(n_gdn * gdn_proj_mac + n_qsa * qsa_proj_mac + n_layers * moe_shared_mac)
    return ModelFlopSpec(
        model_name="qwen38",
        active_params_b=round(active_b, 4),
        total_params_b=round(total_b, 3),
        num_layers=n_qsa,
        hidden_size=h,
        num_q_heads=nq,
        num_kv_heads=nkv,
        head_dim=hd,
        kv_bytes_per_token_per_layer=kv_bytes,
        weight_bytes_per_param=1.0,
        precision=precision,
        attn_span_cap=cap,
        prefill_weight_bytes_override=routed_all_bytes if phase == "prefill" else 0.0,
    )


def mtp_round_roofline(
    spec: Qwen38RooflineSpec = Qwen38RooflineSpec(),
    *,
    n_chips: int,
    bucket: int,
    propose_steps: Optional[int] = None,
    mtp_k: Optional[int] = None,
    kv_len: int,
    accept_rate: float = 0.7,
    kv_elem_bytes: int = 2,
    hbm_gb_s: float = 3690.0,
    eff: float = 1.0,
    host_rtt_ms: float = 0.0,
) -> Dict[str, float]:
    """Composite MTP round roofline (verify + draft commit/propose + optional host RTT) -> TPOT floor."""
    raw_p = propose_steps if propose_steps is not None else (mtp_k if mtp_k is not None else 0)
    p = max(0, int(raw_p))
    a = float(accept_rate)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"accept_rate must be in [0, 1], got {accept_rate}")
    verify_info = decode_bytes_per_chip(spec, n_chips=n_chips, bucket=bucket, q=p + 1, kv_len=kv_len, kv_elem_bytes=kv_elem_bytes)
    verify_ms = roofline_floor_ms(verify_info["total_bytes"], hbm_gb_s=hbm_gb_s, eff=eff)
    # Draft layer is ~1 QSA+MoE layer (~0.12 B) + replicated bf16 lm_head (1.27 GB) per call.
    lm_head_bytes = 248320.0 * float(spec.hidden) * 2.0
    draft_layer_bytes = 0.12e9
    commit_propose_bytes = (p + 1) * lm_head_bytes + p * draft_layer_bytes
    draft_ms = roofline_floor_ms(commit_propose_bytes, hbm_gb_s=hbm_gb_s, eff=eff)
    round_ms = verify_ms + draft_ms + float(host_rtt_ms)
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
