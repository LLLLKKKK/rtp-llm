# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next compiled MTP proposer on 1:1 draft SSOT (NVFP4/FP8 EP, MM commit, p=5)."""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.core.fixed_block_table import FixedBlockTableSSOT, PoolSSOTSpec
from rtp_llm.tpu.worker.modules.base import linear as lin_mod, multimodal, norms, sampling as mod_sampling, sharded_head
from rtp_llm.tpu.worker.modules.hybrid import hyper_conn
from rtp_llm.tpu.worker.modules.speculative import mtp as mtp_mod
from rtp_llm.tpu.worker.runtime import aot_compile, batch_meta, layer_compile, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import ple_device, quant_bind, safetensors_io as stio, spec_bind

from . import batch_types as qbt, config as qcfg, decode_opts, mtp_bridge, pools_store, qsa_ops, warmup_plan, weight_patterns as qwp, weights_pools as qwl

__all__ = [
    "DeviceQsaPools", "MTP_SEGMENT_JIT_CONFIG_KEY", "MtpDeviceError", "MtpHcWeights",
    "MtpHeadWeights", "MtpMoeWeights", "MtpSegmentJitError", "Qwen38MtpFace", "Qwen38MtpWeights",
    "TAG_DRAFT_KV", "_BUCKETS", "_DP_AXIS", "_Q_BUCKETS", "_load_mtp_weights",
    "_mtp_step_core", "arm_mtp_if_gated", "load_mtp_face_for_runner", "resolve_mtp_segment_jit",
]


class MtpHcWeights(NamedTuple):
    hc_norm: Any
    mix_down: Any
    mix_up: Any
    block_inject: Any = None


class MtpHeadWeights(NamedTuple):
    pre_fc_norm_embedding: Any
    pre_fc_norm_hidden: Any
    fc_embedding: Any
    fc_hidden: Any
    mixer: MtpHcWeights


class MtpMoeWeights(NamedTuple):
    gate: Any
    shared: Tuple[Any, Any, Any]
    shared_gate: Any
    bound: Tuple[Any, Any, Any, Any]


class Qwen38MtpWeights(NamedTuple):
    embed: Any
    head: MtpHeadWeights
    attn_hc: MtpHcWeights
    mlp_hc: MtpHcWeights
    qsa: qbt.QsaLayerWeights
    moe: MtpMoeWeights


@dataclass
class _MtpExpertRefs:
    q: Optional[stio.TensorRef] = None
    scale: Optional[stio.TensorRef] = None
    ws: Optional[stio.TensorRef] = None
    ws2: Optional[stio.TensorRef] = None
    inp: Optional[stio.TensorRef] = None


MTP_SEGMENT_JIT_CONFIG_KEY = "qwen38_mtp_segment_jit"
_MTP_JIT_KEY, _DP_AXIS, TAG_DRAFT_KV = "mtp_jit", "b", "draft_kv"
_BUCKETS, _Q_BUCKETS, _NEG, _ATOL = (1, 2, 4, 8, 16, 32, 64), (1, 2, 4, 6, 8, 16), -1e9, -1e8


class MtpDeviceError(ValueError):
    """Fail-fast MTP device geometry or draft state error."""


class MtpSegmentJitError(RuntimeError):
    """Fail-fast MTP segment-JIT gate configuration error."""


class DeviceQsaPools:
    def __init__(
        self, num_pages: int, page_tokens: int, kv_heads: int, head_dim: int, indexer_head_dim: int,
        compress_ratio: int, xp: Any = None, *, arrays: Optional[List[Any]] = None,
    ) -> None:
        if min(num_pages, page_tokens, kv_heads, head_dim, indexer_head_dim, compress_ratio) < 1 or page_tokens % compress_ratio:
            raise MtpDeviceError("invalid draft pool geometry")
        self.num_pages, self.page_tokens = int(num_pages), int(page_tokens)
        self.compress_ratio, self.page_blocks = int(compress_ratio), int(page_tokens) // int(compress_ratio)
        self.xp = qbt._np() if xp is None else xp
        if arrays is not None:
            self._ref = arrays
        else:
            k_arr = self.xp.zeros((self.num_pages, self.page_tokens, int(kv_heads), int(head_dim)), self.xp.float32)
            self._ref = [k_arr, self.xp.zeros_like(k_arr), self.xp.zeros((self.num_pages, self.page_blocks, int(indexer_head_dim)), self.xp.float32)]

    k = property(lambda s: s._ref[0], lambda s, v: s._ref.__setitem__(0, v))
    v = property(lambda s: s._ref[1], lambda s, v: s._ref.__setitem__(1, v))
    blocks = property(lambda s: s._ref[2], lambda s, v: s._ref.__setitem__(2, v))


def resolve_mtp_segment_jit(
    cfg_map: Optional[Mapping[str, Any]], *, device_on: bool, mtp_enabled: bool, segment_jit_on: bool,
) -> bool:
    jit_on = batch_meta.resolve_flag(cfg_map, _MTP_JIT_KEY, default=False).value
    if jit_on and not device_on:
        raise RuntimeError("mtp_jit requires mtp_device=True")
    if not batch_meta.resolve_flag(cfg_map, MTP_SEGMENT_JIT_CONFIG_KEY, default=False).value:
        return False
    if not mtp_enabled or not device_on or not segment_jit_on or (cfg_map is not None and _MTP_JIT_KEY in cfg_map and cfg_map[_MTP_JIT_KEY] is not None and not jit_on):
        raise MtpSegmentJitError(f"{MTP_SEGMENT_JIT_CONFIG_KEY} invalid gate combination")
    return True


def _hc_obj(d: MtpHcWeights) -> qbt.HyperConnectionWeights:
    bi = None if (d.block_inject is None or int(d.block_inject.shape[0]) == 0) else d.block_inject
    return qbt.HyperConnectionWeights(d.hc_norm, d.mix_down, d.mix_up, bi)


def _rebuild_jw(jw_rb: Any, jw_s: Sequence[Any], ep_idxs: Set[int]) -> Qwen38MtpWeights:
    return jw_rb([jw_s[i].reshape(jw_s[i].shape[1:]) if i in ep_idxs else jw_s[i] for i in range(len(jw_s))])


def _mtp_step_core(
    jax: Any, lax: Any, jnp: Any, cfg: qcfg.Qwen38FlashNextConfig, jw: Qwen38MtpWeights,
    ids: Any, pos: Any, kvl: Any, qlen: Any, pages2: Any, slots: Any, freeze: Any, pad_page: int,
    multi: Any, topk_buf: Any, pools: Sequence[Any], *, bucket: int, q: int, pps: int, gmm_fn: Any,
    ep_axis: str, ep_size: int, mm_embeds: Any = None, mm_mask: Any = None, return_writes: bool = False,
    kv_span_cap: Optional[int] = None,
) -> Tuple[Any, ...]:
    b, qq, pp = int(bucket), int(q), int(pps)
    h_n, kvh, d, di, hidden, hc = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.head_dim), int(cfg.indexer_head_dim), int(cfg.hidden_size), int(cfg.hc_count)
    c, k_top, pt = int(cfg.indexer_compress_ratio), int(cfg.indexer_block_topk), int(pools[0].shape[1])
    pb, ar_bq, head = pt // c, jnp.arange(b * qq, dtype=jnp.int32), jw.head
    tok = jnp.where((ar_bq % qq) >= qlen[ar_bq // qq], pad_page * pt + ar_bq % pt, pages2[ar_bq // qq, pos // pt] * pt + pos % pt)

    emb_w = jw.embed
    emb_tok = jnp.asarray(emb_w, jnp.float32)[jnp.clip(ids, 0, max(int(emb_w.shape[0]) - 1, 0))]
    if mm_embeds is not None and mm_mask is not None:
        emb_tok = jnp.where(mm_mask.reshape(-1)[:, None], jnp.asarray(mm_embeds, jnp.float32).reshape(-1, hidden), emb_tok)
    branch = lin_mod.bf16_dot(norms.zero_centered_rms_norm(emb_tok, head.pre_fc_norm_embedding, out_dtype=jnp.float32, jnp=jnp, lax=lax), head.fc_embedding, lax=lax, jnp=jnp)
    h_nrm = norms.zero_centered_rms_norm(multi, head.pre_fc_norm_hidden, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    h = lin_mod.bf16_dot(h_nrm.reshape(-1, hc, hidden), head.fc_hidden, lax=lax, jnp=jnp).reshape(-1, hc * hidden) + jnp.concatenate([branch] * hc, axis=-1)

    mixed, inj = hyper_conn.hc_before_bf16(jnp, lax, h, _hc_obj(jw.attn_hc), hidden, hc)
    qw = jw.qsa
    _, q_idx, q_attn, gate, k_n, v_n, r_n = qsa_ops._qsa_project(jax, jnp, lax, cfg, qw, mixed)
    w_k, w_v, w_r = k_n.astype(pools[0].dtype), v_n.astype(pools[1].dtype), r_n.astype(pools[3].dtype)
    p_k, p_v = pools[0].reshape(-1, kvh, d).at[tok].set(w_k), pools[1].reshape(-1, kvh, d).at[tok].set(w_v)
    p_b, p_r, p_ring = pools[2].reshape(-1, di), pools[3].reshape(-1, di).at[tok].set(w_r), pools[4]
    if b <= 1:
        o_s, tk_s, wb_r, wb_v, p_b, p_ring, rv_s = mtp_bridge.mtp_seq_attn_chunked(
            lax, jnp, cfg, qw, q_idx, q_attn, gate, pos, kvl[0], qlen[0], pages2[0],
            p_k, p_v, p_b, p_r, topk_buf, freeze, pad_page,
            qq=qq, pp=pp, pt=pt, pb=pb, c=c, k_top=k_top, h_n=h_n, kvh=kvh, d=d, di=di,
            neg_val=_NEG, atol_val=_ATOL, p_ring=p_ring, sl=slots[0], kv_span_cap=kv_span_cap,
        )
        attn_cat, tk_cat, w_rv = o_s, tk_s, rv_s[None, :]
    else:
        def _seq_attn(qi_1: Any, qa_1: Any, gt_1: Any, po_1: Any, kv_1: Any, ql_1: Any, pg_1: Any, tk_1: Any, sl_1: Any) -> Tuple[Any, ...]:
            return mtp_bridge.mtp_seq_attn_chunked(
                lax, jnp, cfg, qw, qi_1, qa_1, gt_1, po_1, kv_1, ql_1, pg_1,
                p_k, p_v, p_b, p_r, tk_1, freeze, pad_page,
                qq=qq, pp=pp, pt=pt, pb=pb, c=c, k_top=k_top, h_n=h_n, kvh=kvh, d=d, di=di,
                neg_val=_NEG, atol_val=_ATOL, p_ring=p_ring, sl=sl_1, kv_span_cap=kv_span_cap, return_pools=False,
            )

        outs_v, tks_v, brs_v, bvs_v, w_rv = jax.vmap(_seq_attn)(
            q_idx.reshape(b, qq, int(q_idx.shape[1]), di),
            q_attn.reshape(b, qq, int(q_attn.shape[1]), d),
            gate.reshape(b, qq, -1),
            pos.reshape(b, qq),
            kvl, qlen, pages2,
            topk_buf.reshape(b, qq, -1),
            slots,
        )
        wb_r, wb_v = brs_v.reshape(-1), bvs_v.reshape(-1, di)
        p_b = p_b.at[wb_r].set(wb_v)
        p_ring = p_ring.at[slots].set(w_rv)
        attn_cat = outs_v.reshape(b * qq, -1)
        tk_cat = tks_v.reshape(b * qq, -1)

    p_ring = p_ring.at[0].set(0)
    h2 = hyper_conn.hc_combine_bf16(jnp, h, attn_cat, inj)
    mixed2, inj2 = hyper_conn.hc_before_bf16(jnp, lax, h2, _hc_obj(jw.mlp_hc), hidden, hc)
    md = jw.moe
    s13 = None if int(md.bound[2].shape[0]) == 0 else md.bound[2]
    s2 = None if int(md.bound[3].shape[0]) == 0 else md.bound[3]
    moe_o = qbt.moe_forward_qwen38(
        jax, jnp, lax, cfg, md.gate, md.shared, md.shared_gate, md.bound[0], md.bound[1], s13, s2, mixed2,
        ep_axis=ep_axis, ep_size=ep_size, gmm_fn=gmm_fn, quant_mode=("nvfp4" if (cfg.is_nvfp4 and s13 is not None and s2 is not None) else None), phase="mtp",
    )
    multi_out = hyper_conn.hc_combine_bf16(jnp, h2, moe_o, inj2)
    res = (
        qbt.hc_final_mix(jnp, lax, multi_out, _hc_obj(head.mixer), hc, hidden), multi_out,
        tk_cat,
        p_k.reshape(pools[0].shape), p_v.reshape(pools[1].shape), p_b.reshape(pools[2].shape), p_r.reshape(pools[3].shape), p_ring,
    )
    if not return_writes:
        return res
    return res + (tok, w_k, w_v, w_r, wb_r, wb_v, slots, w_rv)


class Qwen38MtpFace:
    """Compiled DP/EP MTP draft proposer with fixed p_max SSOT and direct 1:1 HBM wire."""

    _err_cls = MtpDeviceError

    def __init__(
        self, cfg: qcfg.Qwen38FlashNextConfig, jw_raw: Qwen38MtpWeights, lm_head: Any, *,
        num_pages: int, page_tokens: int, n: int = 1, ep: bool = True, gmm_fn: Any = None,
        aot_on: bool = False, buckets: Sequence[int] = _BUCKETS, q_buckets: Sequence[int] = _Q_BUCKETS,
        devices: Optional[Sequence[Any]] = None, propose_steps: Optional[Sequence[int]] = None,
        p_max: Optional[int] = None, ssot: Optional[Any] = None, opts: Optional[Any] = None,
    ) -> None:
        if min(int(num_pages), int(page_tokens), int(n)) < 1:
            raise MtpDeviceError("invalid MTP geometry")
        jax, lax, jnp = spec_bind.require_worker_jax()
        from jax.sharding import NamedSharding, PartitionSpec as P

        self.cfg, self._jax, self._lax, self._xp, self._P = cfg, jax, lax, jnp, P
        self._opts = opts if type(opts) is decode_opts.Qwen38DecodeOpts else decode_opts.parse_decode_opts(opts)
        self.num_pages, self.page_tokens, self.pad_page, self._n = int(num_pages), int(page_tokens), int(num_pages), int(n)
        self.buckets = tuple(int(b) for b in buckets if int(b) % self._n == 0) or (self._n,)
        self.q_buckets = tuple(int(q) for q in q_buckets) or _Q_BUCKETS
        self.p_max = int(p_max) if p_max is not None else (int(ssot.spec.p_max) if ssot is not None else self.num_pages)
        self._default_propose_steps = tuple(sorted({int(s) for s in propose_steps if int(s) >= 1})) if propose_steps else ()
        self._ep_active = bool(ep) and self._n >= 2 and (int(cfg.num_experts) % self._n == 0)
        self._e_l = int(cfg.num_experts) // self._n if self._ep_active else int(cfg.num_experts)
        self._is_nvfp4 = bool(cfg.is_nvfp4) and int(jw_raw.moe.bound[2].shape[0]) > 0

        devs = list(devices) if devices is not None else list(jax.devices())
        if len(devs) < self._n:
            raise RuntimeError(f"MTP needs {self._n} devices, found {len(devs)}")
        self._mesh = spmd_mesh.build_stage_mesh(devs, (self._n,), (_DP_AXIS,))
        self._devices = list(self._mesh.devices.flat)
        self._local_dev = pools_store._local_devices_for(jax, self._devices)[0]
        self._shard_b, self._repl = NamedSharding(self._mesh, P(_DP_AXIS)), NamedSharding(self._mesh, P())
        self._ssot = ssot if ssot is not None else FixedBlockTableSSOT(
            PoolSSOTSpec(
                tag=TAG_DRAFT_KV, num_blocks=self.num_pages + 1, page_tokens=self.page_tokens,
                p_max=self.p_max, s_max=max(self.buckets),
                t_max=max(self.buckets) * max(max(self.q_buckets), max(mtp_bridge._PREFILL_Q_BUCKETS)),
            ),
            sharding=self._repl, rep_sharding=self._repl, jax_mod=jax, use_jax=True,
        )
        is_tpu = str(jax.default_backend()) == "tpu"
        if self._is_nvfp4:
            self._gmm_fn = None
        else:
            if gmm_fn is None and is_tpu:
                from rtp_llm.tpu.worker.kernels.gmm import fused_moe_gmm
                gmm_fn = fused_moe_gmm
            self._gmm_fn = quant_bind.make_ep_gmm(gmm_fn, jax, lax, jnp, self._n, self._e_l) if (self._ep_active and gmm_fn is not None) else gmm_fn
        self._lm_head_host = lm_head
        with jax.default_device(self._local_dev):
            lm_dt = jnp.bfloat16 if is_tpu else jnp.float32
            self._lm_head_t = None
            if self._opts.lm_head_mode == "vocab_sharded" and self._n > 1:
                self._head_sampler = sharded_head.make_head_sampler(
                    "vocab_sharded", jax, lm_head, mesh=self._mesh, repl_sharding=self._repl, axis=_DP_AXIS, dtype=lm_dt,
                )
                self._lm_head_nk = None
                self._lm_head_stable = self._head_sampler.weight
            else:
                self._lm_head_nk = self._place_repl(lm_head, dtype=lm_dt)
                self._head_sampler = sharded_head.make_head_sampler(
                    "replicated", jax, self._lm_head_nk, repl_sharding=self._repl, axis=_DP_AXIS,
                )
                self._lm_head_stable = self._lm_head_nk
            spec_bind.block_ready_tree((self._lm_head_stable,))
            self._jw_flat, self._jw_rb = qwl.flatten_segment_layer(jw_raw)
            self._place_weights(jw_raw, is_tpu)
            self._jw_flat, self._propose_stable = (), (self._jw_stable, self._lm_head_stable)
            pgs, pt, c, p_dt = self.num_pages + 1, self.page_tokens, int(cfg.indexer_compress_ratio), (jnp.bfloat16 if is_tpu else jnp.float32)
            specs = (((pgs, pt, int(cfg.num_key_value_heads), int(cfg.head_dim)), p_dt),) * 2 + (
                ((pgs, pt // c, int(cfg.indexer_head_dim)), jnp.float32),
                ((pgs, pt, int(cfg.indexer_head_dim)), jnp.float32),
                ((pgs, c, int(cfg.indexer_head_dim)), jnp.float32),
            )
            self._pools: List[Any] = [jax.jit(lambda _sh=sh, _dt=dt: jnp.zeros(_sh, _dt), out_shardings=self._repl)() for sh, dt in specs]
        self.pool = DeviceQsaPools(self.num_pages, self.page_tokens, int(cfg.num_key_value_heads), int(cfg.head_dim), int(cfg.indexer_head_dim), int(cfg.indexer_compress_ratio), jnp, arrays=self._pools[:3])
        self._topk: Dict[Tuple[int, int], Any] = {}
        self._greedy_jits: Dict[Any, Any] = {}
        self._warmed_keys: List[Tuple[int, int, int]] = []
        self._pd_role: str = "both"
        self._prefill_token_buckets: Tuple[int, ...] = ()
        self._precompile_workers: int = 0
        self._aot = aot_compile.AotDispatcher() if bool(aot_on) else None
        self._layer_exec = self.layer_exec = layer_compile.CompiledLayerExecutor(jax=jax, aot_dispatcher=self._aot, label="qwen38_mtp")
        self._pool_lock = threading.RLock()
        self._clone_pools_fn = jax.jit(lambda *ps: tuple(jnp.array(p, copy=True) for p in ps), out_shardings=(self._repl,) * len(specs))

    def _place_repl(self, leaf: Any, *, dtype: Any = None) -> Any:
        np, jax, jnp = qbt._np(), self._jax, self._xp
        if type(leaf) is np.ndarray:
            return spmd_mesh.put_host_array_to_global_sharding(jax, leaf, leaf.shape, self._repl, dtype=dtype)
        if not spmd_mesh.is_fully_addressable(leaf):
            h_np = spmd_mesh.to_host_np(jax, leaf)
            return spmd_mesh.put_host_array_to_global_sharding(jax, h_np, h_np.shape, self._repl, dtype=dtype)
        arr = jnp.asarray(leaf, dtype) if dtype is not None else jnp.asarray(leaf)
        return jax.make_array_from_single_device_arrays(tuple(arr.shape), self._repl, [jax.device_put(arr, d) for d in self._repl.addressable_devices])

    def _put_sharded(self, host_arr: Any, *, dtype: Any = None) -> Any:
        return spmd_mesh.put_host_array_to_global_sharding(self._jax, host_arr, qbt._np().shape(host_arr), self._shard_b, dtype=dtype)

    def _place_weights(self, jw_raw: Qwen38MtpWeights, is_tpu: bool) -> None:
        np, jax, lax, jnp, P, mb = qbt._np(), self._jax, self._lax, self._xp, self._P, jw_raw.moe.bound
        nv4_q, nv4_s = ({id(mb[0]), id(mb[1])}, {id(mb[2]), id(mb[3])}) if self._is_nvfp4 else (set(), set())
        exp_ids = {id(mb[0]), id(mb[1])} | {id(mb[k]) for k in (2, 3) if int(mb[k].shape[0]) > 0}
        emb_id, sc_dt = id(jw_raw.embed), (jnp.bfloat16 if is_tpu else jnp.float32)
        rank_by_id = {spmd_mesh.device_id(d, i): i for i, d in enumerate(self._devices)}
        loc_pairs = [(d, rank_by_id[did] if (did := spmd_mesh.device_id(d, i)) in rank_by_id else i) for i, d in enumerate(self._shard_b.addressable_devices)]
        addr_r = list(self._repl.addressable_devices)
        pack_nv4 = None
        if self._is_nvfp4:
            from rtp_llm.tpu.worker.kernels.nvfp4_moe.quantize import pack_nvfp4_to_tpu_rhs as pack_nv4
        placed, specs, ep_pos = [], [], []
        for idx, leaf in enumerate(self._jw_flat):
            lid = id(leaf)
            if self._ep_active and lid in exp_ids:
                lnp = np.asarray(leaf)
                st = lnp.reshape((self._n, self._e_l) + lnp.shape[1:]) if (lnp.flags.c_contiguous and int(lnp.shape[0]) == self._n * self._e_l) else quant_bind.stack_expert_leaf_host(lnp, self._n, self._e_l)
                if lid in nv4_q:
                    pcs = [pack_nv4(jax.device_put(st[r : r + 1], dev), allow_native_fp4=is_tpu) for dev, r in loc_pairs]
                    placed.append(jax.make_array_from_single_device_arrays((self._n,) + tuple(pcs[0].shape[1:]), self._shard_b, pcs))
                elif lid in nv4_s:
                    placed.append(self._put_sharded(st, dtype=sc_dt))
                elif st.dtype == np.uint8:
                    pcs = [lax.bitcast_convert_type(jax.device_put(st[r : r + 1], dev), jnp.float8_e4m3fn) for dev, r in loc_pairs]
                    placed.append(jax.make_array_from_single_device_arrays(st.shape, self._shard_b, pcs))
                else:
                    placed.append(self._put_sharded(st))
                specs.append(P(_DP_AXIS))
                ep_pos.append(idx)
            else:
                if lid in nv4_q:
                    pcs = [pack_nv4(jax.device_put(leaf, d), allow_native_fp4=is_tpu) for d in addr_r]
                    placed.append(jax.make_array_from_single_device_arrays(tuple(pcs[0].shape), self._repl, pcs))
                elif lid in nv4_s or lid == emb_id:
                    placed.append(self._place_repl(np.asarray(leaf) if lid in nv4_s else leaf, dtype=sc_dt))
                elif leaf.dtype in (np.uint8, jnp.uint8):
                    pcs = [lax.bitcast_convert_type(jax.device_put(leaf, d), jnp.float8_e4m3fn) for d in addr_r]
                    placed.append(jax.make_array_from_single_device_arrays(tuple(pcs[0].shape), self._repl, pcs))
                elif leaf.dtype.kind in ("f", "V") or str(leaf.dtype) == "bfloat16":
                    placed.append(self._place_repl(leaf, dtype=(jnp.bfloat16 if (is_tpu and int(leaf.ndim) >= 2) else jnp.float32)))
                else:
                    placed.append(self._place_repl(leaf))
                specs.append(P())
        spec_bind.block_ready_tree(placed)
        self._jw_stable, self._jw_specs, self._ep_indices = tuple(placed), tuple(specs), tuple(ep_pos)

    def release_host_lm_head(self) -> None:
        if self._lm_head_nk is not None or self._head_sampler is not None:
            self._lm_head_host = None

    def _validate_draft_state_blocks(self, blocks: Sequence[int]) -> None:
        if any(not 0 <= int(b) <= self.num_pages for b in blocks):
            raise ValueError(f"draft_indexer_state block id out of range [0, {self.num_pages}]: {blocks}")

    def kv_read_draft(self, blocks: Sequence[int], tag: str, *, tp_rank: int = 0, tp_size: int = 1) -> bytes:
        with self._pool_lock:
            np, idx_np = qbt._np(), qbt._np().asarray(blocks, qbt._np().int32)
            c, di, pt = int(self.cfg.indexer_compress_ratio), int(self.cfg.indexer_head_dim), self.page_tokens
            if tag == "draft_kv":
                return pd_wire.read_mha_pair_rpa_bf16(self._pools[0], self._pools[1], idx_np, tp_rank, tp_size)
            if tag == "draft_indexer_kv":
                return pd_wire.pack_opaque_blocks(np.frombuffer(pd_wire.read_device_blocks(self._pools[2], idx_np, ssot=self._ssot), dtype=np.float32).reshape(len(blocks), pt // c, di), dtype="bfloat16")
            if tag != "draft_indexer_state":
                raise ValueError(f"unsupported draft kv tag {tag!r}")
            self._validate_draft_state_blocks(blocks)
            out = np.zeros((len(blocks), 2 * c, di), np.float32)
            out[:, :c] = np.frombuffer(pd_wire.read_device_blocks(self._pools[4], idx_np), dtype=np.float32).reshape(len(blocks), c, di)
            return pd_wire.pack_opaque_blocks(out, dtype="float32")

    def kv_write_draft(self, blocks: Sequence[int], payload: bytes, tag: str, *, tp_rank: int = 0, tp_size: int = 1) -> int:
        with self._pool_lock:
            np, idx_np = qbt._np(), qbt._np().asarray(blocks, qbt._np().int32)
            c, di, pt = int(self.cfg.indexer_compress_ratio), int(self.cfg.indexer_head_dim), self.page_tokens
            if tag == "draft_kv":
                self._pools[0], self._pools[1] = pd_wire.write_mha_pair_rpa_bf16(self._pools[0], self._pools[1], idx_np, payload, tp_rank, tp_size)
            elif tag == "draft_indexer_kv":
                unp = pd_wire.unpack_opaque_blocks(payload, count=len(blocks), elem_shape=(pt // c, di), dtype="bfloat16")
                self._pools[2] = pd_wire.write_device_blocks(self._pools[2], idx_np, np.ascontiguousarray(unp, np.float32).tobytes(), (pt // c, di), count=len(blocks), ssot=self._ssot)
            elif tag == "draft_indexer_state":
                self._validate_draft_state_blocks(blocks)
                arr = pd_wire.unpack_opaque_blocks(payload, count=len(blocks), elem_shape=(2 * c, di), dtype="float32")
                self._pools[4] = pd_wire.write_device_blocks(self._pools[4], idx_np, np.ascontiguousarray(arr[:, :c], np.float32).tobytes(), (c, di), count=len(blocks))
            else:
                raise ValueError(f"unsupported draft kv tag {tag!r}")
            return len(payload)

    def _call_aot(self, key: Any, fn: Any, dyn: Tuple[Any, ...], stable: Any, pools: Tuple[Any, ...]) -> Any:
        if self._aot is not None:
            return self._aot.call(key, fn, dyn, stable, pools)
        lkey = ("mtp_step", *key[1:]) if (type(key) is tuple and len(key) == 3 and key[0] == "mtp_dp_ep") else key
        if (comp := (self._layer_exec._compiled[lkey] if lkey in self._layer_exec._compiled else None)) is not None:
            return comp(*dyn, stable, *pools)
        return fn(*dyn, stable, *pools)

    def _slice_dp(self, r: Any, b_loc: int, q: int, pp: int, tok_d: Any, pos_d: Any, kvl_d: Any, ql_d: Any, bt_d: Any, sl_d: Any) -> Tuple[Any, ...]:
        lax, jnp = self._lax, self._xp
        return (
            lax.dynamic_slice(tok_d, (r * jnp.int32(b_loc * q),), (b_loc * q,)),
            lax.dynamic_slice(pos_d, (r * jnp.int32(b_loc * q),), (b_loc * q,)),
            lax.dynamic_slice(kvl_d, (r * jnp.int32(b_loc),), (b_loc,)),
            lax.dynamic_slice(ql_d, (r * jnp.int32(b_loc),), (b_loc,)),
            lax.dynamic_slice(bt_d, (r * jnp.int32(b_loc), 0), (b_loc, pp)),
            lax.dynamic_slice(sl_d, (r * jnp.int32(b_loc),), (b_loc,)),
        )

    def _step_fn(self, bucket: int, q: int, *, with_mm: bool = False) -> Any:
        key = ("mtp_step_mm" if with_mm else "mtp_step", int(bucket), int(q))

        def _build() -> Any:
            P, lax, jax, jnp = self._P, self._lax, self._jax, self._xp
            b_loc, qq, pp, pad_pg = int(bucket) // self._n, int(q), self.p_max, self.pad_page
            ep_idxs, jw_rb, cfg, gmm, n = set(self._ep_indices), self._jw_rb, self.cfg, self._gmm_fn, self._n
            ep_ax, ep_sz = (_DP_AXIS if self._ep_active else ""), (self._n if self._ep_active else 1)

            def _exec(tok_d, pos_d, kvl_d, ql_d, bt_d, sl_d, frz_d, multi_l, topk_l, jw_s, p0, p1, p2, p3, p4, mm_e=None, mm_m=None):
                r = lax.axis_index(_DP_AXIS) if n > 1 else jnp.int32(0)
                ids_l, pos_l, kvl_l, ql_l, pg_l, sl_l = self._slice_dp(r, b_loc, qq, pp, tok_d, pos_d, kvl_d, ql_d, bt_d, sl_d)
                s_l, m_o, tk_o, p0o, p1o, p2o, p3o, p4o, wt, wk, wv, wr, wbr, wbv, wsl, wrv = _mtp_step_core(
                    jax, lax, jnp, cfg, _rebuild_jw(jw_rb, jw_s, ep_idxs),
                    ids_l, pos_l, kvl_l, ql_l, pg_l, sl_l, frz_d, pad_pg,
                    multi_l, topk_l, (p0, p1, p2, p3, p4),
                    bucket=b_loc, q=qq, pps=pp, gmm_fn=gmm, ep_axis=ep_ax, ep_size=ep_sz,
                    mm_embeds=mm_e, mm_mask=mm_m, return_writes=True,
                )
                return (s_l, m_o, tk_o, *mtp_bridge.merge_pools_slices(lax, jnp, n, (p0, p1, p2, p3, p4), (p0o, p1o, p2o, p3o, p4o), wt, wk, wv, wr, wbr, wbv, wsl, wrv))

            body = (lambda td, pd, kd, qd, bd, sd, fz, h, tk, me, mk, jw, p0, p1, p2, p3, p4: _exec(td, pd, kd, qd, bd, sd, fz, h, tk, jw, p0, p1, p2, p3, p4, me, mk)) if with_mm else (lambda td, pd, kd, qd, bd, sd, fz, h, tk, jw, p0, p1, p2, p3, p4: _exec(td, pd, kd, qd, bd, sd, fz, h, tk, jw, p0, p1, p2, p3, p4))
            in_sp = (P(),) * 7 + (P(_DP_AXIS), P(_DP_AXIS)) + ((P(_DP_AXIS), P(_DP_AXIS)) if with_mm else ()) + (self._jw_specs, P(), P(), P(), P(), P())
            return spmd_mesh.shard_map_compat(jax, body, mesh=self._mesh, in_specs=in_sp, out_specs=(P(_DP_AXIS), P(_DP_AXIS), P(_DP_AXIS), P(), P(), P(), P(), P()))

        return self._layer_exec.get_or_build(key, _build, donate_argnums=((12, 13, 14, 15, 16) if with_mm else (10, 11, 12, 13, 14)))

    def _propose_fn(self, bucket: int, steps: int, skip_topk: bool, return_logits: bool, include_seed_tok: bool = False) -> Any:
        lm_mode = str(self._opts.lm_head_mode)
        key: Tuple[Any, ...] = ("mtp_propose", int(bucket), int(steps), bool(skip_topk), bool(return_logits), bool(include_seed_tok))
        if lm_mode != "replicated" and self._head_sampler.mode == "vocab_sharded":
            key = key + (lm_mode,)

        def _build() -> Any:
            P, lax, jax, jnp = self._P, self._lax, self._jax, self._xp
            b_loc, st_n, pp, pad_pg = int(bucket) // self._n, int(steps), self.p_max, self.pad_page
            ep_idxs, jw_rb, cfg, gmm, n = set(self._ep_indices), self._jw_rb, self.cfg, self._gmm_fn, self._n
            ep_ax, ep_sz = (_DP_AXIS if self._ep_active else ""), (self._n if self._ep_active else 1)
            use_vsh = (not return_logits) and self._head_sampler.mode == "vocab_sharded" and self._head_sampler.axis is not None
            orig_v = int(self._head_sampler._orig_vocab) if use_vsh else 0

            def body(tok_d, pos_d, kvl_d, ql_d, bt_d, sl_d, multi_l, topk_l, w_st, p0, p1, p2, p3, p4):
                jw_s, lm_w = w_st
                jw, m_cur, tk_cur = _rebuild_jw(jw_rb, jw_s, ep_idxs), multi_l, topk_l
                r = lax.axis_index(_DP_AXIS) if n > 1 else jnp.int32(0)
                ids_c, pos_c, kvl_c, ql_c, pg_l, sl_l = self._slice_dp(r, b_loc, 1, pp, tok_d, pos_d, kvl_d, ql_d, bt_d, sl_d)
                seed_toks = ids_c.astype(jnp.int32)
                act = ql_c > 0
                act_i, frz_c, tok_steps, m_steps, lg_steps = act.astype(jnp.int32), jnp.int32(0), [], [], []
                for si in range(st_n):
                    s_l, m_o, tk_cur, p0o, p1o, p2o, p3o, p4o, wt, wk, wv, wr, wbr, wbv, wsl, wrv = _mtp_step_core(
                        jax, lax, jnp, cfg, jw, ids_c, pos_c, kvl_c, ql_c, pg_l, sl_l, frz_c, pad_pg,
                        m_cur, tk_cur, (p0, p1, p2, p3, p4), bucket=b_loc, q=1, pps=pp, gmm_fn=gmm, ep_axis=ep_ax, ep_size=ep_sz, return_writes=True,
                    )
                    p0, p1, p2, p3, p4 = mtp_bridge.merge_pools_slices(lax, jnp, n, (p0, p1, p2, p3, p4), (p0o, p1o, p2o, p3o, p4o), wt, wk, wv, wr, wbr, wbv, wsl, wrv)
                    if return_logits:
                        lg = lax.dot_general(s_l.astype(lm_w.dtype), lm_w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                        nxt_tok = jnp.argmax(lg, axis=-1).astype(jnp.int32)
                        lg_steps.append(lg)
                    elif use_vsh:
                        s_all = lax.all_gather(s_l, _DP_AXIS, axis=0, tiled=True)
                        tok_all = sharded_head.sharded_greedy_argmax_core(jnp, lax, s_all, lm_w, axis=_DP_AXIS, orig_vocab=orig_v).astype(jnp.int32)
                        nxt_tok = lax.dynamic_slice(tok_all, (r * jnp.int32(b_loc),), (b_loc,))
                    else:
                        nxt_tok = mod_sampling.greedy_sample_chunked_jax(s_l, lm_w).astype(jnp.int32)
                    tok_steps.append(nxt_tok)
                    m_steps.append(m_o)
                    if si + 1 < st_n:
                        ids_c, pos_c, kvl_c = jnp.where(act, nxt_tok, jnp.int32(0)), pos_c + act_i, kvl_c + act_i
                        frz_c = jnp.int32(1 if skip_topk else 0)
                        m_cur = jnp.where(act[:, None], m_o, jnp.float32(0.0))
                tok_out = jnp.stack([seed_toks] + tok_steps, axis=1) if include_seed_tok else jnp.stack(tok_steps, axis=1)
                return (tok_out, jnp.stack(m_steps, axis=1), (jnp.stack(lg_steps, axis=1) if return_logits else jnp.zeros((1,), jnp.float32)), tk_cur, p0, p1, p2, p3, p4)

            lm_sp = P(_DP_AXIS, None) if self._head_sampler.mode == "vocab_sharded" else P()
            return spmd_mesh.shard_map_compat(
                jax, body, mesh=self._mesh,
                in_specs=(P(),) * 6 + (P(_DP_AXIS), P(_DP_AXIS), (self._jw_specs, lm_sp), P(), P(), P(), P(), P()),
                out_specs=(P(_DP_AXIS), P(_DP_AXIS), (P(_DP_AXIS) if return_logits else P()), P(_DP_AXIS), P(), P(), P(), P(), P()),
            )

        return self._layer_exec.get_or_build(key, _build, donate_argnums=(9, 10, 11, 12, 13))

    def _topk_buf(self, b: int, qq: int) -> Any:
        key = (int(b), int(qq))
        if key not in self._topk:
            self._topk[key] = self._put_sharded(qbt._np().zeros((b * qq, int(self.cfg.indexer_block_topk)), qbt._np().int32))
        return self._topk[key]

    def _stage_view(
        self, bucket: int, q: int, ids: Sequence[int], pos: Sequence[int], kv_lens: Sequence[int],
        q_lens: Sequence[int], tables: Sequence[Sequence[int]], slots: Optional[Sequence[int]] = None,
    ) -> Any:
        np, num_s, t_b, s_b = qbt._np(), len(kv_lens), int(bucket) * int(q), int(bucket)
        tok_a, pos_a, kvl_a, ql_a, sl_a = np.zeros((t_b,), np.int32), np.zeros((t_b,), np.int32), np.zeros((s_b,), np.int32), np.zeros((s_b,), np.int32), np.zeros((s_b, 1), np.int32)
        bt_a = np.full((s_b, self.p_max), self.pad_page, np.int32)
        tok_a[: num_s * q], pos_a[: num_s * q] = np.asarray(ids[: num_s * q], np.int32), np.asarray(pos[: num_s * q], np.int32)
        kvl_a[:num_s], ql_a[:num_s] = np.asarray(kv_lens, np.int32), np.asarray(q_lens, np.int32)
        for i, pages in enumerate(tables[:num_s]):
            if (row := np.asarray(pages[: self.p_max], np.int32)).size:
                bt_a[i, : row.size] = row
            sl_a[i, 0] = int(slots[i]) if (slots is not None and i < len(slots)) else (int(pages[0]) if pages else 0)
        return self._ssot.stage_step_inplace(
            token_ids=tok_a, positions=pos_a, seq_lens=kvl_a, cu_q=np.arange(0, (s_b + 1) * int(q), int(q), dtype=np.int32),
            block_tables=bt_a, linear_block_tables=sl_a, t_bucket=t_b, s_bucket=s_b,
        )

    def _run(
        self, bucket: int, q: int, view: Any, freeze: int, multi: Any, *,
        adopt: bool = True, pools_in: Optional[Sequence[Any]] = None, mm_embeds: Any = None, mm_mask: Any = None,
    ) -> Tuple[Any, Any, Any, Tuple[Any, ...]]:
        with self._pool_lock:
            np, b, qq = qbt._np(), int(bucket), int(q)
            tk, frz_d = self._topk_buf(b, qq), self._place_repl(np.asarray(int(freeze), np.int32))
            hi = self._jax.device_put(multi.astype(self._xp.float32), self._shard_b) if mtp_mod._is_jax_array(multi) else self._put_sharded(np.asarray(multi, np.float32))
            p_arg = tuple(pools_in) if pools_in is not None else (tuple(self._pools) if adopt else self._clone_pools_fn(*self._pools))
            has_mm = mm_embeds is not None and mm_mask is not None
            fn = self._step_fn(b, qq, with_mm=has_mm)
            q_lens_d = self._place_repl(view.q_lens_d) if not mtp_mod._is_jax_array(view.q_lens_d) else view.q_lens_d
            base = (view.token_ids_d, view.positions_d, view.seq_lens_d, q_lens_d, view.block_table_d, view.linear_slots_d, frz_d, hi, tk)
            dyn = base + (self._put_sharded(np.asarray(mm_embeds, np.float32)), self._put_sharded(np.asarray(mm_mask, bool))) if has_mm else base
            out = self._call_aot(("mtp_dp_ep_mm" if has_mm else "mtp_dp_ep", b, qq), fn, dyn, self._jw_stable, p_arg)
            if adopt and pools_in is None:
                self._pools[:], self._topk[(b, qq)] = list(out[3:]), out[2]
            return out[0], out[1], out[2], tuple(out[3:])

    def _greedy(self, sample_rows: Any, *, return_logits: bool = False) -> Tuple[Any, Optional[Any]]:
        np, xp, lax, jax = qbt._np(), self._xp, self._lax, self._jax
        rows_np = np.asarray(sample_rows, np.float32)
        n_r = int(rows_np.shape[0])
        b_pad = self._pick_bucket(max(1, n_r))
        if n_r < b_pad:
            pad_r = np.zeros((b_pad, int(rows_np.shape[1])), np.float32)
            pad_r[:n_r] = rows_np
            rows_np = pad_r
        x_dev = self._place_repl(rows_np)
        if not return_logits:
            if self._head_sampler.mode == "vocab_sharded":
                return spmd_mesh.to_host_np(jax, self._head_sampler.sample_greedy(x_dev), dtype=np.int64)[:n_r], None
            return spmd_mesh.to_host_np(jax, mod_sampling.compiled_greedy_sample_chunked(x_dev, self._lm_head_nk), dtype=np.int64)[:n_r], None
        lm_full = self._place_repl(self._lm_head_host, dtype=xp.float32) if self._lm_head_nk is None else self._lm_head_nk
        fn = self._greedy_jits.setdefault(
            (True, b_pad),
            jax.jit(lambda x, w: (lambda lg: (lg, xp.argmax(lg, axis=-1)))(lax.dot_general(x.astype(w.dtype), w, (((1,), (1,)), ((), ())), preferred_element_type=xp.float32)), out_shardings=(self._repl, self._repl)),
        )
        lg, arg = fn(x_dev, lm_full)
        return spmd_mesh.to_host_np(jax, arg, dtype=np.int64)[:n_r], spmd_mesh.to_host_np(jax, lg, dtype=np.float32)[:n_r]

    def sample_tokens(
        self, hidden_or_logits: Any, *, temperatures: Any = None, top_ks: Any = None, top_ps: Any = None,
        rng_key: Any = None, is_logits: bool = False,
    ) -> Any:
        if temperatures is None and top_ks is None and top_ps is None and not is_logits:
            if self._head_sampler.mode == "vocab_sharded":
                return self._head_sampler.sample_greedy(hidden_or_logits)
            return mod_sampling.compiled_greedy_sample_chunked(hidden_or_logits, self._lm_head_nk)
        lm_w = self._place_repl(self._lm_head_host, dtype=self._xp.float32) if (not is_logits and self._lm_head_nk is None) else self._lm_head_nk
        return mod_sampling.compiled_sample_tokens(hidden_or_logits, None if is_logits else lm_w, temperatures=temperatures, top_ks=top_ks, top_ps=top_ps, rng_key=rng_key)

    def _pick_bucket(self, batch: int) -> int:
        return next((b for b in self.buckets if b >= batch), ((batch + self._n - 1) // self._n) * self._n)

    def _validate_tables(self, tables: Sequence[Sequence[int]], kv_lens: Optional[Sequence[int]] = None) -> None:
        if not tables or any(not r or any(not 0 <= int(b) < self.num_pages for b in r) for r in tables):
            raise MtpDeviceError("draft block_table invalid")
        if kv_lens is not None and any(int(k) < 0 for k in kv_lens):
            raise MtpDeviceError("draft_kv_lens must be non-negative")

    def _prep_commit(
        self, accepted_tokens: Sequence[Sequence[int]], block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int],
    ) -> Tuple[List[List[int]], int, int, List[int], List[List[int]], List[int], List[int]]:
        acc = [[int(t) for t in r] for r in accepted_tokens]
        batch, expect, ql = len(acc), int(self.cfg.hc_dim), [len(r) for r in acc]
        if not acc or any(not r for r in acc) or len(block_tables) != batch or len(draft_kv_lens) != batch:
            raise MtpDeviceError("invalid commit accepted_tokens/block_tables")
        tables, dkl = [[int(b) for b in r] for r in block_tables], [int(k) for k in draft_kv_lens]
        self._validate_tables(tables, dkl)
        seq_base, cu = [], 0
        for q_i in ql:
            seq_base.append(cu)
            cu += q_i
        return acc, batch, expect, ql, tables, dkl, seq_base

    def _next_commit_chunk(
        self, offs: Sequence[int], ql: Sequence[int], dkl: Sequence[int], tables: Sequence[Sequence[int]],
        acc: Sequence[Sequence[int]], chunk_q: int, *, q_buckets: Optional[Sequence[int]] = None,
    ) -> Tuple[List[int], List[int], int, int, List[int], List[Sequence[int]], List[int], List[int]]:
        act = [s for s in range(len(ql)) if offs[s] < ql[s]]
        cql = [min(chunk_q, ql[s] - offs[s]) for s in act]
        qb_list = self.q_buckets if q_buckets is None else q_buckets
        cqb, cb = next(qb for qb in qb_list if qb >= max(cql)), self._pick_bucket(len(act))
        cdkl, ctbl = [dkl[s] + offs[s] for s in act], [tables[s] for s in act]
        id_p, po_p = [0] * (len(act) * cqb), [0] * (len(act) * cqb)
        for j, s in enumerate(act):
            o, qs = offs[s], cql[j]
            id_p[j * cqb : j * cqb + qs], po_p[j * cqb : j * cqb + qs] = acc[s][o : o + qs], [cdkl[j] + t for t in range(qs)]
        return act, cql, cqb, cb, cdkl, ctbl, id_p, po_p

    def _build_chunk_mm(
        self, act: Sequence[int], offs: Sequence[int], cql: Sequence[int], cqb: int, cb: int, seq_base: Sequence[int],
        mm_features: Optional[Sequence[Any]], mm_feature_locs: Optional[Sequence[int]],
    ) -> Tuple[Optional[Any], Optional[Any]]:
        if not mm_features:
            return None, None
        np, hidden, locs = qbt._np(), int(self.cfg.hidden_size), list(mm_feature_locs or ())
        if len(locs) != len(mm_features):
            raise MtpDeviceError(f"mm_feature_locs length {len(locs)} != mm_features count {len(mm_features)}")
        feats_np = [np.asarray(feat, np.float32) for feat in mm_features]
        for f_arr in feats_np:
            if f_arr.ndim != 2 or int(f_arr.shape[1]) != hidden:
                raise MtpDeviceError(f"mm_feature shape {f_arr.shape} incompatible with hidden={hidden}")
        placements = [(seq_base[s] + offs[s], seq_base[s] + offs[s] + cql[j], (j * cqb,)) for j, s in enumerate(act)]
        emb, msk = multimodal.scatter_mm_slices_np(feats_np, locs, (cb * cqb,), hidden, placements)
        return (emb, msk) if bool(msk.any()) else (None, None)

    def _exec_propose(
        self, bucket: int, steps: int, view: Any, hi: Any, skip_topk: bool, return_logits: bool,
        *, include_seed_tok: bool = False,
    ) -> Any:
        with self._pool_lock:
            tk = self._topk_buf(bucket, 1)
            fn = self._propose_fn(bucket, steps, bool(skip_topk), bool(return_logits), include_seed_tok=bool(include_seed_tok))
            q_lens_d = self._place_repl(view.q_lens_d) if not mtp_mod._is_jax_array(view.q_lens_d) else view.q_lens_d
            dyn = (view.token_ids_d, view.positions_d, view.seq_lens_d, q_lens_d, view.block_table_d, view.linear_slots_d, hi, tk)
            out = self._call_aot(("mtp_propose", bucket, steps, bool(skip_topk), bool(return_logits), bool(include_seed_tok)), fn, dyn, self._propose_stable, tuple(self._pools))
            self._pools[:], self._topk[(bucket, 1)] = list(out[4:]), out[3]
            return out

    def warmup(
        self, pps: Optional[int] = None, *, pps_ladder: Optional[Sequence[int]] = None,
        propose_steps: Optional[Sequence[int]] = None, include_propose_modes: Sequence[bool] = (False, True),
        workers: int = 0,
    ) -> List[Tuple[int, int, int]]:
        del pps, pps_ladder
        aot_compile.prewarm_tpu_wheel_imports()
        with self._pool_lock:
            eff_w = int(workers) if int(workers) > 0 else int(self._precompile_workers)
            return list(warmup_plan.run_mtp_warmup_plan(
                self, propose_steps=propose_steps, include_propose_modes=include_propose_modes,
                include_prefill_q_buckets=(self._pd_role != "decode"), bridge_prewarm_fn=_prewarm_mtp_bridge_jobs, workers=eff_w,
            ).warmed)

    def propose(
        self, seed_tokens: Sequence[int], kv_or_hiddens: Any = None, num_or_tables: Any = None,
        draft_kv_lens: Any = None, num_tokens: Optional[int] = None, *, seed_hiddens: Any = None,
        block_tables: Any = None, return_logits: bool = False, skip_topk: bool = True,
        state_slots: Optional[Sequence[int]] = None,
    ) -> mtp_mod.MtpProposalResult:
        with self._pool_lock:
            np = qbt._np()
            if type(kv_or_hiddens) is mtp_mod.DraftKVState or (draft_kv_lens is None and block_tables is None and num_tokens is None):
                sh, bt, dkl_raw, n_tok = kv_or_hiddens.seed_hiddens, kv_or_hiddens.block_tables, kv_or_hiddens.draft_kv_lens, int(num_or_tables)
            else:
                sh, bt = (seed_hiddens if seed_hiddens is not None else kv_or_hiddens), (block_tables if block_tables is not None else num_or_tables)
                dkl_raw, n_tok = draft_kv_lens, int(num_tokens or 1)
            batch, expect, steps = len(seed_tokens), int(self.cfg.hc_dim), n_tok - 1
            seed = (spmd_mesh.to_host_np(self._jax, sh, dtype=np.float32) if mtp_mod._is_jax_array(sh) else np.asarray(sh, np.float32)).reshape(batch, -1)
            if n_tok < 1 or seed.shape != (batch, expect):
                raise MtpDeviceError("invalid propose args")
            tables, dkl = [[int(b) for b in r] for r in bt], [int(k) for k in dkl_raw]
            self._validate_tables(tables, dkl)
            cur = [int(t) for t in seed_tokens]
            if steps == 0:
                return mtp_mod.MtpProposalResult(np.asarray([[t] for t in cur], np.int64), np.zeros((batch, 0, expect), np.float32), list(dkl), None)
            bucket = self._pick_bucket(batch)
            cur_m = np.zeros((bucket, expect), np.float32)
            cur_m[:batch] = seed
            view = self._stage_view(bucket, 1, cur, dkl, dkl, [1] * batch, tables, slots=state_slots)
            out = self._exec_propose(bucket, steps, view, self._put_sharded(cur_m), skip_topk, return_logits)
            toks_np = spmd_mesh.to_host_np(self._jax, out[0], dtype=np.int64)[:batch]
            shs_np = spmd_mesh.to_host_np(self._jax, out[1], dtype=np.float32)[:batch]
            logs_np = spmd_mesh.to_host_np(self._jax, out[2], dtype=np.float32)[:batch] if return_logits else None
            return mtp_mod.MtpProposalResult(np.concatenate([np.asarray(cur, np.int64)[:, None], toks_np], axis=1), shs_np, [k + steps for k in dkl], logs_np)

    def commit(
        self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]],
        draft_kv_lens: Sequence[int], *, mm_features: Optional[Sequence[Any]] = None, mm_feature_locs: Optional[Sequence[int]] = None,
        skip_greedy: bool = False, state_slots: Optional[Sequence[int]] = None,
    ) -> mtp_mod.MtpCommitResult:
        res, _ = mtp_bridge.commit_fast(
            self, accepted_tokens, paired_hiddens, block_tables, draft_kv_lens,
            mm_features=mm_features, mm_feature_locs=mm_feature_locs, skip_greedy=skip_greedy, last_only_rows=False, state_slots=state_slots,
        )
        return res

    def commit_and_propose_device(
        self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]],
        draft_kv_lens: Sequence[int], num_tokens: int, *, skip_topk: bool = True,
        mm_features: Optional[Sequence[Any]] = None, mm_feature_locs: Optional[Sequence[int]] = None,
        state_slots: Optional[Sequence[int]] = None,
    ) -> Tuple[Any, Any, Any, Any]:
        return mtp_bridge.commit_and_propose_device(
            self, accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, num_tokens,
            skip_topk=skip_topk, mm_features=mm_features, mm_feature_locs=mm_feature_locs, state_slots=state_slots,
        )

    def stats(self) -> Dict[str, Any]:
        return {"dp_size": self._n, "ep_active": self._ep_active, "e_local": self._e_l, "nvfp4": self._is_nvfp4, "p_max": self.p_max, "warmed_keys": list(self._warmed_keys), "aot": self._aot.stats() if self._aot is not None else None, "layer_compile": self._layer_exec.stats()}


def _load_mtp_weights(cfg: qcfg.Qwen38FlashNextConfig, model_dir: str, *, fp8_weights: bool, trunk_embed: Any) -> Tuple[Qwen38MtpWeights, Any]:
    np, refs = qbt._np(), qwp.load_shard_refs(model_dir)
    keep = ("lm_head.weight",) if trunk_embed is not None else ("lm_head.weight", "model.language_model.embed_tokens.weight")
    main_refs: List[stio.TensorRef] = []
    exp_pairs: Dict[str, _MtpExpertRefs] = {}
    nv_sufs = ((".weight_scale_2", "ws2"), (".weight_scale", "ws"), (".input_scale", "inp"), (".weight", "q"))
    for name in sorted(refs):
        if not (name.startswith("mtp.") or name in keep):
            continue
        ref, m = refs[name], qwp.map_weight_name(name, cfg)
        if ((exp_sh := m.expected_shape(cfg)) is not None and tuple(ref.shape) != tuple(exp_sh)) or ref.dtype not in m.expected_dtype:
            raise qwp.Qwen38WeightError(f"{name!r} shape/dtype mismatch")
        if m.family == "mtp_moe" and m.pattern.per_expert:
            if cfg.is_nvfp4:
                if name.endswith(".weight_scale_inv"):
                    raise qwp.Qwen38WeightError(f"NVFP4 MTP received FP8 scale {name!r}")
                if (hit := next(((name[: -len(suf)], slot) for suf, slot in nv_sufs if name.endswith(suf)), None)) is None:
                    raise qwp.Qwen38WeightError(f"unexpected NVFP4 MTP expert tensor {name!r}")
                er = exp_pairs.setdefault(hit[0], _MtpExpertRefs())
                if hit[1] == "ws2":
                    er.ws2 = ref
                elif hit[1] == "ws":
                    er.ws = ref
                elif hit[1] == "inp":
                    er.inp = ref
                else:
                    er.q = ref
            else:
                base_k = name[:-17] if name.endswith(".weight_scale_inv") else name[:-7]
                er = exp_pairs.setdefault(base_k, _MtpExpertRefs())
                if name.endswith(".weight_scale_inv"):
                    er.scale = ref
                else:
                    er.q = ref
        else:
            main_refs.append(ref)

    brefs = list(main_refs)
    for base, pr in sorted(exp_pairs.items()):
        if cfg.is_nvfp4:
            if pr.q is None or pr.ws is None or pr.ws2 is None or pr.inp is None:
                raise qwp.Qwen38WeightError(f"MTP expert bundle incomplete for {base!r}")
            brefs.extend((pr.q, pr.ws, pr.ws2, pr.inp))
        else:
            if pr.q is None or pr.scale is None:
                raise qwp.Qwen38WeightError(f"MTP expert bundle incomplete for {base!r}")
            brefs.extend((pr.q, pr.scale))
    from rtp_llm.tpu.worker.weights import remote_cache as _rc

    t_lru, t_write = _rc.resolve_trunk_lru_policy(ple_allow_lru=ple_device.resolve_ple_allow_lru())
    arrs = stio.read_tensors_batch(model_dir, brefs, native_bf16=True, allow_lru=t_lru, allow_lru_write=t_write, error=qwp.Qwen38WeightError)
    flat = {qwp.map_weight_name(r.name, cfg).runner_key: arrs.pop(r.name) for r in main_refs}
    if cfg.is_nvfp4:
        from rtp_llm.tpu.worker.kernels.nvfp4_moe.quantize import validate_nvfp4_scales

        nv_exps: Dict[str, quant_bind.ExpertNvfp4Block] = {}
        for base, pr in sorted(exp_pairs.items()):
            assert pr.q is not None and pr.ws is not None and pr.ws2 is not None and pr.inp is not None
            q_u8, ws, ws2, inp = arrs.pop(pr.q.name), arrs.pop(pr.ws.name), arrs.pop(pr.ws2.name), arrs.pop(pr.inp.name)
            want_nk = (cfg.moe_intermediate_size, cfg.hidden_size) if base.rsplit(".", 1)[-1] in ("gate_proj", "up_proj") else (cfg.hidden_size, cfg.moe_intermediate_size)
            validate_nvfp4_scales(q_u8, ws, ws2, input_scale=inp, expected_nk=want_nk)
            nv_exps[base] = quant_bind.ExpertNvfp4Block(base, q_u8, ws, ws2, inp)
        bound = quant_bind.bind_moe_nvfp4(nv_exps, prefix="mtp.layers.0.mlp", num_experts=cfg.num_experts, inter=cfg.moe_intermediate_size, hidden=cfg.hidden_size, pop_from=nv_exps)
    else:
        fp8_exps: Dict[str, quant_bind.ExpertFp8Block] = {}
        for base, pr in sorted(exp_pairs.items()):
            assert pr.q is not None and pr.scale is not None
            fp8_exps[base] = quant_bind.ExpertFp8Block(base, arrs.pop(pr.q.name), arrs.pop(pr.scale.name).astype(np.float32))
        bound = quant_bind.bind_moe_fp8(fp8_exps, prefix="mtp.layers.0.mlp", num_experts=cfg.num_experts, inter=cfg.moe_intermediate_size, hidden=cfg.hidden_size, pop_from=fp8_exps)
    if not fp8_weights:
        ref_e = quant_bind.bound_reference_experts(bound)
        bound = quant_bind.MoeFp8Bound(np.stack([np.concatenate([ref_e[e][0].T, ref_e[e][1].T], -1) for e in range(cfg.num_experts)]), np.stack([ref_e[e][2].T for e in range(cfg.num_experts)]), None, None, cfg.moe_intermediate_size, cfg.hidden_size, cfg.num_experts, fp8=False, quant_mode="bf16")

    def _take(k: str) -> Any:
        if k not in flat:
            raise qwp.Qwen38WeightError(f"MTP missing {k!r}")
        v = flat.pop(k)
        return np.asarray(v, np.float32) if v.ndim <= 1 else v

    _hc = lambda p: MtpHcWeights(
        hc_norm=_take(f"{p}.hc_norm"), mix_down=_take(f"{p}.mix_down"), mix_up=_take(f"{p}.mix_up"),
        block_inject=_take(f"{p}.block_inject") if f"{p}.block_inject" in flat else np.zeros((0,), np.float32),
    )
    a, m_p = "mtp.layers.0.attn", "mtp.layers.0.moe"
    jw = Qwen38MtpWeights(
        embed=trunk_embed if trunk_embed is not None else _take("model.embed_tokens"),
        head=MtpHeadWeights(
            pre_fc_norm_embedding=_take("mtp.pre_fc_norm_embedding"),
            pre_fc_norm_hidden=_take("mtp.pre_fc_norm_hidden"),
            fc_embedding=_take("mtp.fc_embedding"),
            fc_hidden=_take("mtp.fc_hidden"),
            mixer=_hc("mtp.mixer"),
        ),
        attn_hc=_hc("mtp.layers.0.attn_hc"),
        mlp_hc=_hc("mtp.layers.0.mlp_hc"),
        qsa=qbt.QsaLayerWeights(
            q_proj=_take(f"{a}.q_proj"), k_proj=_take(f"{a}.k_proj"), v_proj=_take(f"{a}.v_proj"),
            o_proj=_take(f"{a}.o_proj"), q_norm=_take(f"{a}.q_norm"), k_norm=_take(f"{a}.k_norm"),
            indexer=qbt.QsaIndexerWeights(
                index_qk_proj=_take(f"{a}.indexer.index_qk"),
                q_layernorm=_take(f"{a}.indexer.q_norm"),
                k_layernorm=_take(f"{a}.indexer.k_norm"),
            ),
        ),
        moe=MtpMoeWeights(
            gate=_take(f"{m_p}.gate"),
            shared=(_take(f"{m_p}.shared.gate_proj"), _take(f"{m_p}.shared.up_proj"), _take(f"{m_p}.shared.down_proj")),
            shared_gate=_take(f"{m_p}.shared_gate"),
            bound=(
                bound.w13_q, bound.w2_q,
                bound.w13_scale if bound.w13_scale is not None else np.zeros((0,), np.float32),
                bound.w2_scale if bound.w2_scale is not None else np.zeros((0,), np.float32),
            ),
        ),
    )
    return jw, _take("lm_head")


def _prewarm_mtp_bridge_jobs(
    face: Any, buckets: Sequence[int], q_list: Sequence[int], pps_list: Sequence[int],
) -> List[Tuple[Any, Any, Tuple[Any, ...]]]:
    del pps_list
    if "_lm_head_stable" not in dir(face) or "_mesh" not in dir(face) or "_greedy_jits" not in dir(face):
        return []
    jax, xp, np = face._jax, face._xp, qbt._np()
    hidden, expect = int(face.cfg.hidden_size), int(face.cfg.hc_dim)
    rep_s = lambda sh, dt=xp.float32: jax.ShapeDtypeStruct(sh, dt, sharding=face._repl)
    shb_s = lambda sh, dt=xp.int32: jax.ShapeDtypeStruct(sh, dt, sharding=face._shard_b)
    jobs: List[Tuple[Any, Any, Tuple[Any, ...]]] = []
    pf_bks = tuple(int(t) for t in face._prefill_token_buckets if int(t) > 0)
    b_list = tuple(int(b) for b in buckets)
    upd_bs = tuple(sorted(set(b_list) | {1}))
    for cb in b_list:
        for cqb in (int(q) for q in q_list):
            pk_fn = mtp_bridge.get_pack_fn(face, cb, cqb, expect)
            ix_s = rep_s((2, cb * cqb), xp.int32)
            jobs.append((("dev_pack_pad", cb, cqb, expect), pk_fn, (rep_s((cb * cqb, expect)), ix_s)))
            src_lens = [cb * cqb] + ([t for t in pf_bks if t != cb * cqb] if cqb in mtp_bridge._PREFILL_Q_BUCKETS else [])
            try:
                ix_d = face._place_repl(np.full((2, cb * cqb), -1, np.int32))
                for slen in src_lens:
                    pk_fn(face._place_repl(np.zeros((slen, expect), np.float32)), ix_d)
            except (ValueError, KeyError, IndexError):
                pass
    for cb_u in upd_bs:
        cb_samp = face._pick_bucket(cb_u)
        for cqb in (int(q) for q in q_list):
            upd_fn = mtp_bridge._get_upd_last_pad_fn(face, cb_u, cqb, hidden, expect)
            jobs.append((
                ("dev_upd_last_pad", cb_u, cqb, hidden, expect), upd_fn,
                (rep_s((cb_u, hidden)), rep_s((cb_u, expect)), shb_s((cb_samp * cqb, hidden), xp.float32), shb_s((cb_samp * cqb, expect), xp.float32), rep_s((2, cb_samp), xp.int32)),
            ))
    if face._pd_role != "prefill":
        for cb in b_list:
            for cqb in (int(q) for q in face.q_buckets):
                for wp in (False, True):
                    br_fn = mtp_bridge.get_single_bridge_fn(face, cb, cqb, cb, face.p_max, with_propose=wp)
                    jobs.append((("mtp_bridge_single", cb, cqb, cb, wp), br_fn, (shb_s((cb * cqb, hidden), xp.float32), shb_s((cb * cqb, expect), xp.float32), rep_s((cb,), xp.int32), rep_s((cb,), xp.int32), face._lm_head_stable)))
                    post_fn = mtp_bridge._get_post_bridge_fn(face, cb, cb, expect, with_propose=wp)
                    ql_s = rep_s((cb,), xp.int32)
                    jobs.append((("mtp_bridge_post", cb, cb, expect, wp), post_fn, (rep_s((cb, hidden)), rep_s((cb, expect)), ql_s, face._lm_head_stable)))
    return jobs


def load_mtp_face_for_runner(runner: Any, *, num_pages: int, page_tokens: int, gmm_fn: Any = None) -> Qwen38MtpFace:
    spmd, dw, rdevs, rcfg = runner._spmd_cfg, runner._device_weights, runner.devices, (runner.config or {})
    jw_raw, lm_head = _load_mtp_weights(runner.qwen38_config, runner.model_path, fp8_weights=(bool(runner.features.fp8_weights) if runner.features is not None else True), trunk_embed=(dw.main_leaf("model.embed_tokens") if (dw is not None and "model.embed_tokens" in dw) else None))
    use_dp = bool(spmd is not None and spmd.dp_decode_rs is not None and spmd.mtp_dp_ep and len(rdevs) >= int(spmd.dp_decode_rs))
    n_dp = int(spmd.dp_decode_rs) if use_dp else 1
    has_dec_bks = "decode_buckets" in rcfg and bool(rcfg["decode_buckets"])
    bks = (tuple(sorted({max(n_dp, ((int(b) + n_dp - 1) // n_dp) * n_dp) for b in rcfg["decode_buckets"] if int(b) >= 1})) or _BUCKETS) if has_dec_bks else _BUCKETS
    gen_n = int((rcfg["gen_num_per_cycle"] if "gen_num_per_cycle" in rcfg else None) or 3)
    qbks = (1, min(16, max(4, gen_n + 1))) if has_dec_bks else _Q_BUCKETS
    face = Qwen38MtpFace(
        runner.qwen38_config, jw_raw, lm_head, num_pages=num_pages, page_tokens=page_tokens, n=n_dp,
        ep=bool(spmd.dp_decode_ep) if use_dp else False, gmm_fn=gmm_fn,
        aot_on=bool(spmd is not None and (spmd.aot_dispatch or spmd.enable_cuda_graph)),
        buckets=bks, q_buckets=qbks, devices=rdevs or None,
        propose_steps=tuple(sorted({1, max(1, gen_n - 1), max(1, gen_n)})),
        opts=decode_opts.parse_decode_opts(rcfg),
    )
    if spmd is not None:
        face._pd_role = "prefill" if spmd.is_pd_prefill else ("decode" if spmd.is_pd_decode else "both")
        face._prefill_token_buckets = tuple(int(b) for b in spmd.prefill_token_buckets)
        face._precompile_workers = aot_compile.precompile_workers_of(spmd)
    if use_dp or (spmd is not None and (spmd.aot_dispatch or spmd.enable_cuda_graph)):
        face.warmup()
    return face


def arm_mtp_if_gated(runner: Any, *, gmm_fn: Any = None) -> bool:
    if not bool(runner.mtp_enabled) or not bool(runner.weights_ready) or not runner._mtp_device_face():
        return False
    resolve_mtp_segment_jit(runner.config, device_on=True, mtp_enabled=True, segment_jit_on=bool(runner.features.segment_jit))
    runner._mtp_device_obj = load_mtp_face_for_runner(runner, num_pages=int(runner.draft_num_blocks), page_tokens=int(runner.kv_page_tokens), gmm_fn=gmm_fn)
    return True
