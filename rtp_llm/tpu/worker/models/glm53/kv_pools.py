# -*- coding: utf-8 -*-
"""GLM-5.3 ABI checks, DSA kernel wrappers, and KV pools."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.runtime import batch_meta, kv_pools, spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .config import (
    ABIError, INDEXER_HEAD_DIM, OOB_PAGE, PAGE_SIZE, TAG_INDEXER_KV, TAG_MLA_KV, TAGS, TOPK,
    ArraySpec, Glm53KvPlan, Glm53TopkBufferPlan, LayerRoleError, indexer_record_width, normalize_glm53_tag,
)


def assert_distribution_abi(dist: Any) -> None:
    if len(dist.shape) != 1 or int(dist.shape[0]) != 3:
        raise ABIError(f"distribution shape {tuple(dist.shape)} != (3,)")


def assert_indexer_q_abi(q: Any, n_heads: int = 32, head_dim: int = INDEXER_HEAD_DIM) -> None:
    if len(q.shape) != 3 or int(q.shape[1]) != int(n_heads) or int(q.shape[2]) != int(head_dim):
        raise ABIError(f"indexer q shape {tuple(q.shape)}")


def assert_indexer_k_rows_abi(k_rows: Any, head_dim: int = INDEXER_HEAD_DIM) -> None:
    if len(k_rows.shape) != 2 or int(k_rows.shape[1]) != indexer_record_width(head_dim):
        raise ABIError(f"indexer k_rows shape {tuple(k_rows.shape)}")


def assert_folded_weights_abi(weights: Any, n_heads: int = 32) -> None:
    if len(weights.shape) != 2 or int(weights.shape[1]) != int(n_heads):
        raise ABIError(f"indexer weights shape {tuple(weights.shape)}")


def assert_mla_kv_abi(k_nope: Any, k_rope: Any, kv_lora: int = 512, rope_dim: int = 64) -> None:
    if len(k_nope.shape) != 2 or int(k_nope.shape[1]) != int(kv_lora) or len(k_rope.shape) != 2 or int(k_rope.shape[1]) != int(rope_dim):
        raise ABIError("mla kv shape mismatch")


@dataclass(frozen=True)
class DsaBlockConfig:
    split_q_enabled: bool = False
    masked_dense_enabled: bool = False
    masked_dense_limits: Tuple[int, int] = (2048, 6144)
    idx_kv_pages_per_block: Tuple[int, int, int] = (1, 1, 1)
    idx_q_per_block: Tuple[int, int, int] = (0, 0, 0)
    enable_early_exit: bool = False
    dsa_tuner_enabled: bool = False


def resolve_dsa_block_config(cfg_map: Optional[Mapping[str, Any]] = None, *, use_tpu: Optional[bool] = None) -> DsaBlockConfig:
    cfg = cfg_map or {}
    if use_tpu is None:
        try:
            use_tpu = str(sbind.require_worker_jax()[0].default_backend()) == "tpu"
        except Exception:
            use_tpu = False
    raw_lim = cfg["mla_masked_dense_limits"] if "mla_masked_dense_limits" in cfg else None
    limits = (int(raw_lim[0]), int(raw_lim[1])) if raw_lim is not None else (2048, 6144)
    raw_kvb = cfg["glm53_dsa_idx_kv_blocks"] if "glm53_dsa_idx_kv_blocks" in cfg and cfg["glm53_dsa_idx_kv_blocks"] is not None else (1, 1, 1)
    kvb = (int(raw_kvb[0]), int(raw_kvb[1]), int(raw_kvb[2]))
    raw_qb = cfg["glm53_dsa_idx_q_blocks"] if "glm53_dsa_idx_q_blocks" in cfg and cfg["glm53_dsa_idx_q_blocks"] is not None else (0, 0, 0)
    qb = (int(raw_qb[0]), int(raw_qb[1]), int(raw_qb[2]))
    early_exit = batch_meta.resolve_flag(cfg, "glm53_idx_early_exit", default=False, env_key=None).value
    dsa_tuner = batch_meta.resolve_flag(cfg, "glm53_prefill_dsa_tuner", default=False, env_key=None).value
    return DsaBlockConfig(
        batch_meta.resolve_flag(cfg, "mla_split_q", default=bool(use_tpu)).value,
        batch_meta.resolve_flag(cfg, "mla_masked_dense_prefill", default=bool(use_tpu)).value,
        limits,
        idx_kv_pages_per_block=kvb,
        idx_q_per_block=qb,
        enable_early_exit=early_exit,
        dsa_tuner_enabled=dsa_tuner,
    )


class Glm53DsaKernels:
    def __init__(self, block_cfg: Optional[DsaBlockConfig] = None, *, topk: int = TOPK, kv_lora: int = 512, rope_dim: int = 64) -> None:
        self.block_cfg = block_cfg or DsaBlockConfig()
        self.topk, self.kv_lora, self.rope_dim = int(topk), int(kv_lora), int(rope_dim)

    def kv_append_indexer(self, cache_kv: Any, k_rows: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Any:
        del dist
        from rtp_llm.tpu.worker.kernels.glm53 import coalesced_kv_append

        return coalesced_kv_append(cache_kv, k_rows, seq_lens, page_indices, cu_q_lens, kv_layout="head_along_sublane")

    def streamindex_topk(self, q: Any, weights: Any, cache_kv: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Any:
        from rtp_llm.tpu.worker.kernels.glm53 import streamindex_topk

        t_q = max(1, int(q.shape[0]))
        bq = min(128, t_q)
        if self.block_cfg.dsa_tuner_enabled:
            from rtp_llm.tpu.worker.modules.mla.tuning import Glm53DsaPrefillTuner

            ctx_approx = int(cache_kv.shape[0]) * int(page_indices.shape[0] // max(1, int(seq_lens.shape[0])))
            tiles = Glm53DsaPrefillTuner().tiles(t_q, max(1024, ctx_approx), 64, 1)
            kv_b = tiles.idx_kv_pages_per_block
            q_b = tiles.idx_q_per_block
        else:
            kv_b = self.block_cfg.idx_kv_pages_per_block
            q_b = self.block_cfg.idx_q_per_block if self.block_cfg.idx_q_per_block != (0, 0, 0) else (min(16, bq), bq, bq)
        extra_kw: Dict[str, Any] = {}
        if self.block_cfg.enable_early_exit:
            extra_kw["enable_early_exit"] = True
        return streamindex_topk(
            q, weights, cache_kv, seq_lens, page_indices, cu_q_lens, dist, k=self.topk, compression_ratio=1,
            num_kv_pages_per_block=kv_b, num_queries_per_block=q_b, kv_layout="head_along_sublane", **extra_kw,
        )

    def mla_kv_update(self, k_nope: Any, k_rope: Any, cache_nope: Any, cache_rope: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Tuple[Any, Any]:
        del dist
        from rtp_llm.tpu.worker.kernels.glm53 import KVCacheLayout, KVCacheType, SparseMLAKVCacheSpec, update_sparse_mla_kv_cache

        n_pages, p_size = int(cache_nope.shape[0]), int(cache_nope.shape[1])
        ns = SparseMLAKVCacheSpec.create(KVCacheType.NOPE, KVCacheLayout.SPARSECORE, num_pages=n_pages, page_size=p_size, head_dim=self.kv_lora)
        rs = SparseMLAKVCacheSpec.create(KVCacheType.ROPE, KVCacheLayout.SPARSECORE, num_pages=n_pages, page_size=p_size, head_dim=self.rope_dim * 2)
        return update_sparse_mla_kv_cache(cache_nope, cache_rope, k_nope, k_rope, seq_lens, page_indices, cu_q_lens, nope_spec=ns, rope_spec=rs)

    def mla_attention(
        self, q_nope: Any, q_rope: Any, cache_nope: Any, cache_rope: Any, topk_indices: Any, page_indices: Any, cu_q_lens: Any, dist: Any, *, sm_scale: float, k_scale: float = 1.0, seq_lens: Any = None
    ) -> Any:
        _, _, jnp = sbind.require_worker_jax()
        sq = self.block_cfg.split_q_enabled
        extra_md: Dict[str, Any] = {}
        md_limits = self.block_cfg.masked_dense_limits
        if self.block_cfg.dsa_tuner_enabled:
            from rtp_llm.tpu.worker.modules.mla.tuning import Glm53DsaPrefillTuner

            tiles = Glm53DsaPrefillTuner().tiles(max(1, int(q_nope.shape[0])), max(1024, int(cache_nope.shape[0])), int(q_nope.shape[1]), 1)
            md_limits = tiles.md_limits
            extra_md["cost_model"] = tiles.cost_model
        out = mla_dsa.mla_split_q_dispatch(
            (q_nope if sq else jnp.concatenate([q_nope, q_rope], axis=-1)),
            cache_nope,
            cache_rope,
            topk_indices,
            page_indices,
            cu_q_lens,
            dist,
            sm_scale=sm_scale,
            k_scale=k_scale,
            q_pe=(q_rope if sq else None),
            seq_lens=seq_lens,
            split_q_enabled=sq,
            masked_dense_enabled=self.block_cfg.masked_dense_enabled,
            masked_dense_limits=md_limits,
            sparse_kwargs={"cache_layout": "sparsecore"},
            **extra_md,
        )
        return out[..., : int(q_nope.shape[-1])]


class Glm53KvPools:
    def __init__(self, kv_plan: Glm53KvPlan, num_blocks: Mapping[str, int], *, device: Any = None, layer_devices: Optional[Mapping[int, Any]] = None, mla_sharding: Tuple[Any, Any] = (None, None), indexer_sharding: Any = None) -> None:
        jax, _, jnp = sbind.require_worker_jax()
        self.kv_plan, self._copy_jit_cache = kv_plan, {}
        self.num_blocks = {TAG_MLA_KV: int(num_blocks[TAG_MLA_KV]), TAG_INDEXER_KV: int(num_blocks[TAG_INDEXER_KV])}
        alloc_jits: Dict[Any, Any] = {}

        def _alloc(sp: ArraySpec, nb: int, dev: Any, sh: Any) -> Any:
            dt, shp = (jnp.uint32 if sp.dtype == "uint32" else jnp.uint8), sp.shape(nb)
            if sh is not None and spmd_mesh.is_sharding_target(sh):
                ak = (sh, shp, str(dt))
                if ak not in alloc_jits: alloc_jits[ak] = jax.jit(lambda _s=shp, _d=dt: jnp.zeros(_s, dtype=_d), out_shardings=sh)
                return alloc_jits[ak]()
            a = jnp.zeros(shp, dtype=dt)
            return jax.device_put(a, dev) if dev is not None else a

        dev_of = lambda l: layer_devices[l] if (layer_devices and l in layer_devices) else device
        self.mla_nope = {l: _alloc(kv_plan.mla_kv.arrays[0], self.num_blocks[TAG_MLA_KV], dev_of(l), mla_sharding[0]) for l in kv_plan.mla_kv.layer_ids}
        self.mla_rope = {l: _alloc(kv_plan.mla_kv.arrays[1], self.num_blocks[TAG_MLA_KV], dev_of(l), mla_sharding[1]) for l in kv_plan.mla_kv.layer_ids}
        self.indexer_kv = {l: _alloc(kv_plan.indexer_kv.arrays[0], self.num_blocks[TAG_INDEXER_KV], dev_of(l), indexer_sharding) for l in kv_plan.indexer_kv.layer_ids}

    def mla_pair(self, layer: int) -> Tuple[Any, Any]:
        return self.mla_nope[int(layer)], self.mla_rope[int(layer)]

    def replace_mla(self, layer: int, nope: Any, rope: Any) -> None:
        self.mla_nope[int(layer)], self.mla_rope[int(layer)] = nope, rope

    def indexer_row(self, layer: int) -> Any:
        if int(layer) not in self.indexer_kv:
            raise LayerRoleError(f"layer {layer} has no indexer_kv pool row")
        return self.indexer_kv[int(layer)]

    def replace_indexer(self, layer: int, arr: Any) -> None:
        if int(layer) not in self.indexer_kv:
            raise LayerRoleError(f"layer {layer} has no indexer_kv pool row")
        self.indexer_kv[int(layer)] = arr

    def _copy_arr(self, arr: Any, srcs: Sequence[int], dsts: Sequence[int], tok_lens: Optional[Sequence[int]], idx_cache: Dict[Any, Any]) -> Any:
        import numpy as np

        jax, _, jnp = sbind.require_worker_jax()
        is_part = tok_lens is not None and any(int(t) < PAGE_SIZE for t in tok_lens)
        single_dev = sbind.arr_single_device(arr)
        is_sh = not (single_dev is not None and spmd_mesh.is_fully_addressable(arr))
        sh = arr.sharding if (is_sh and spmd_mesh.is_sharding_target(arr.sharding)) else None
        sh_key = ("sh", sh) if sh is not None else ("dev", spmd_mesh.ensure_local_device(jax, single_dev))
        ik = (sh_key, tuple(srcs), tuple(dsts), is_part)
        if ik not in idx_cache:
            s_np, d_np = np.asarray(srcs, np.int32), np.asarray(dsts, np.int32)
            t_np = np.asarray(tok_lens, np.int32) if is_part else None
            if sh is not None:
                put = lambda v: spmd_mesh.put_replicated_for_array(jax, arr, v)
            else:
                dv = sh_key[1]
                put = (lambda v, _d=dv: jax.device_put(v, _d)) if dv is not None else (lambda v: jnp.asarray(v))
            idx_cache[ik] = (put(s_np), put(d_np), None if t_np is None else put(t_np))
        s_dev, d_dev, t_dev = idx_cache[ik]
        ck = (sh_key[0], sh if sh is not None else sh_key[1], tuple(arr.shape), str(arr.dtype), is_part)
        if ck not in self._copy_jit_cache:
            jkw: Dict[str, Any] = {"donate_argnums": (0,), **({"out_shardings": sh} if sh is not None else {})}
            if is_part:
                def _cp_part(a: Any, s: Any, d: Any, t: Any) -> Any:
                    fl = a.reshape(int(a.shape[0]), PAGE_SIZE, -1)
                    msk = (jnp.arange(PAGE_SIZE, dtype=jnp.int32)[None, :] < t[:, None])[:, :, None]
                    return fl.at[d].set(jnp.where(msk, fl[s], fl[d])).reshape(a.shape)

                self._copy_jit_cache[ck] = jax.jit(_cp_part, **jkw)
            else:
                self._copy_jit_cache[ck] = jax.jit(lambda a, s, d: a.at[d].set(a[s]), **jkw)
        fn = self._copy_jit_cache[ck]
        return fn(arr, s_dev, d_dev, t_dev) if is_part else fn(arr, s_dev, d_dev)

    def copy_blocks(self, source_blocks: Sequence[int], target_blocks: Sequence[int], *, mla_layers: Optional[Sequence[int]] = None, indexer_layers: Optional[Sequence[int]] = None, token_lengths: Optional[Sequence[int]] = None) -> None:
        srcs, dsts = list(source_blocks), list(target_blocks)
        if token_lengths is not None:
            if len(token_lengths) != len(srcs): raise ValueError(f"token_lengths len {len(token_lengths)} != source_blocks len {len(srcs)}")
            if any(int(t) < 0 or int(t) > PAGE_SIZE for t in token_lengths): raise ValueError(f"token_lengths must be in [0, {PAGE_SIZE}], got {list(token_lengths)!r}")
        if not srcs: return
        idx_cache: Dict[Any, Any] = {}
        for l in (sorted(self.mla_nope) if mla_layers is None else mla_layers):
            mn, mr = self.mla_pair(l)
            self.replace_mla(l, self._copy_arr(mn, srcs, dsts, token_lengths, idx_cache), self._copy_arr(mr, srcs, dsts, token_lengths, idx_cache))
        for l in (sorted(self.indexer_kv) if indexer_layers is None else indexer_layers):
            self.replace_indexer(l, self._copy_arr(self.indexer_row(l), srcs, dsts, token_lengths, idx_cache))

    def zero_blocks(self, block_ids: Sequence[int], tag: Optional[str] = None) -> None:
        if not (ids := kv_pools.norm_block_indices(block_ids, "block_ids")): return
        _, _, jnp = sbind.require_worker_jax()
        idx, tags = jnp.asarray(ids, jnp.int32), (TAGS if tag is None else (normalize_glm53_tag(tag),))
        if TAG_MLA_KV in tags:
            for l in list(self.mla_nope): self.mla_nope[l], self.mla_rope[l] = self.mla_nope[l].at[idx].set(0), self.mla_rope[l].at[idx].set(0)
        if TAG_INDEXER_KV in tags:
            for l in list(self.indexer_kv): self.indexer_kv[l] = self.indexer_kv[l].at[idx].set(0)

    def summary(self) -> Dict[str, Any]:
        return {"num_blocks": dict(self.num_blocks), "mla_layers": sorted(self.mla_nope), "indexer_layers": sorted(self.indexer_kv)}


class Glm53TopkBuffer:
    def __init__(self, plan: Glm53TopkBufferPlan, *, device: Any = None, sharding: Any = None, lazy: bool = False) -> None:
        self.plan = plan
        self._device = device
        self._sharding = sharding
        self._phase_bufs: Dict[Any, Any] = {}
        if lazy:
            self.array: Any = None
            return
        jax, _, jnp = sbind.require_worker_jax()
        if sharding is not None and spmd_mesh.is_sharding_target(sharding):
            arr = jax.jit(lambda _s=plan.shape(): jnp.full(_s, -1, jnp.int32), out_shardings=sharding)()
            self._phase_bufs[sharding] = arr
        else:
            arr = jnp.full(plan.shape(), -1, jnp.int32)
            if device is not None:
                arr = jax.device_put(arr, device)
        self.array = arr

    def slice_rows(self, t_b: int, sharding: Any = None) -> Any:
        t = int(t_b)
        max_t = int(self.plan.shape()[0])
        if t > max_t:
            raise ValueError(f"topk slice rows {t} exceeds static buffer {max_t}")
        if self.array is None:
            jax, _, jnp = sbind.require_worker_jax()
            arr = jnp.full(self.plan.shape(), -1, jnp.int32)
            self.array = jax.device_put(arr, self._device) if self._device is not None else arr
        sh = sharding if sharding is not None else self._sharding
        if sh is not None:
            pk = (sh, t)
            buf = self._phase_bufs[pk] if pk in self._phase_bufs else None
            if buf is None:
                jax, _, jnp = sbind.require_worker_jax()
                shp = (t, int(self.plan.topk))
                if spmd_mesh.is_sharding_target(sh):
                    buf = jax.jit(lambda _s=shp: jnp.full(_s, -1, jnp.int32), out_shardings=sh)()
                else:
                    buf = jax.device_put(jnp.full(shp, -1, jnp.int32), sh)
                self._phase_bufs[pk] = buf
            return buf
        return self.array if t == int(self.array.shape[0]) else self.array[:t]

    def replace(self, arr: Any) -> None:
        if tuple(int(d) for d in arr.shape) == self.plan.shape():
            self.array = arr
