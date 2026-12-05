"""Worker test file classification catalog (single-source registry for CPU and device lanes)."""

from typing import NamedTuple

LANES = ("cpu", "device")


class CatalogEntry(NamedTuple):
    path: str
    lane: str
    remote_target: str
    note: str


def _cpu(path):
    return CatalogEntry(path, "cpu", "", "")


def _device(path, note):
    return CatalogEntry(path, "device", "worker_device_remote_test", note)


CATALOG = (
    # ---- CPU / CPU-JAX tests (worker_cpu_test) ----
    _cpu("test_all_models_pd_cpep_dpep_handoff.py"),
    _cpu("test_aot_dispatch.py"),
    _cpu("test_async_chain.py"),
    _cpu("test_catalog.py"),
    _cpu("test_common_shard_stream.py"),
    _cpu("test_compile_cache.py"),
    _cpu("test_dp_batch_pack.py"),
    _cpu("test_dpep_2graph_spmd.py"),
    _cpu("test_dspark_draft.py"),
    _cpu("test_dsv41_zero_recompile.py"),
    _cpu("test_exec_disk_cache.py"),
    _cpu("test_fixed_block_table.py"),
    _cpu("test_fp8_kv_pool.py"),
    _cpu("test_glm53_2graph_ops.py"),
    _cpu("test_glm53_decode_graph.py"),
    _cpu("test_glm53_decode_meta.py"),
    _cpu("test_glm53_decode_tuning.py"),
    _cpu("test_glm53_flops_spec.py"),
    _cpu("test_glm53_head_ops.py"),
    _cpu("test_glm53_pd_and_weights.py"),
    _cpu("test_glm53_prefill_buckets.py"),
    _cpu("test_glm53_prefill_cp_kv.py"),
    _cpu("test_glm53_prefill_moe.py"),
    _cpu("test_glm53_prefill_opts.py"),
    _cpu("test_glm53_prefill_tuning.py"),
    _cpu("test_glm53_real_2graph.py"),
    _cpu("test_gmm_counting_sort.py"),
    _cpu("test_jax_perf_adapters.py"),
    _cpu("test_jax_perf_e2e.py"),
    _cpu("test_jax_perf_harness.py"),
    _cpu("test_jax_perf_metrics_and_dist.py"),
    _cpu("test_jax_perf_qwen38_flops.py"),
    _cpu("test_jax_transfer_transport.py"),
    _cpu("test_kv_hbm_budget.py"),
    _cpu("test_layer_compile_and_sampling.py"),
    _cpu("test_models_common.py"),
    _cpu("test_moe_dispatch.py"),
    _cpu("test_multi_node_pipeline.py"),
    _cpu("test_multihost_spmd_placement.py"),
    _cpu("test_mxfp_moe.py"),
    _cpu("test_nvfp4_moe.py"),
    _cpu("test_on_device_accept.py"),
    _cpu("test_pd_kv_wire_formats.py"),
    _cpu("test_pd_transport_probe.py"),
    _cpu("test_phase2_e2e_wiring.py"),
    _cpu("test_pr1804_wave1a_b1_b3.py"),
    _cpu("test_pr1804_wave1a_b4_b5.py"),
    _cpu("test_qwen35_slo.py"),
    _cpu("test_qwen35_state_and_mixed.py"),
    _cpu("test_qwen35_zero_recompile.py"),
    _cpu("test_qwen38_c3_decode_rs.py"),
    _cpu("test_qwen38_critical.py"),
    _cpu("test_qwen38_decode_fused_exec.py"),
    _cpu("test_qwen38_decode_pool_merge.py"),
    _cpu("test_qwen38_hc_fused.py"),
    _cpu("test_qwen38_lm_head_sharded.py"),
    _cpu("test_qwen38_opt_attn_comm.py"),
    _cpu("test_qwen38_opt_flags_meta_chunk.py"),
    _cpu("test_qwen38_opt_shared_local.py"),
    _cpu("test_qwen38_pool_sharding.py"),
    _cpu("test_qwen38_qsa_kernel_v2.py"),
    _cpu("test_qwen38_qsa_paged_attn.py"),
    _cpu("test_qwen38_roofline.py"),
    _cpu("test_qwen38_spmd_scan_ple_wire.py"),
    _cpu("test_qwen38_tp_dense_sharding.py"),
    _cpu("test_qwen38_two_graph.py"),
    _cpu("test_qwen38_verify_rollback.py"),
    _cpu("test_qwen38_zero_recompile_e2e.py"),
    _cpu("test_secondary_zero_recompile.py"),
    _cpu("test_spmd_coordinator_runner.py"),
    _cpu("test_tpu_2graph_spec_pipeline.py"),
    _cpu("test_trackb_worker_sampling.py"),
    _cpu("test_worker_server_seams.py"),
    # ---- TPU device pytest suites (worker_device_remote_test) ----
    _device("test_aot_dispatch_device_node.py", "requires jax/TPU (require_tpu); worker_device_remote_test (SPMD AotDispatcher)"),
    _device("test_dpep_decode_trio_device_node.py", "requires jax/TPU (require_tpu); worker_device_remote_test (DP+EP decode + async + MTP/DSpARK)"),
    _device("test_gmm_on_node.py", "requires TPU hardware (require_tpu); worker_device_remote_test (GMM control-plane + EP parity)"),
    _device("test_kimi_mega_fused_node.py", "requires jax/TPU (require_tpu); worker_device_remote_test (KDA Pallas mega-fused parity)"),
    _device("test_nvfp4_pallas_device_node.py", "requires TPU7x hardware (require_tpu); worker_device_remote_test (NVFP4 Pallas g16 + BF16 PLE)"),
    _device("test_qwen38_vit_mrope_device_node.py", "requires TPU7x hardware (require_tpu); worker_device_remote_test (3D mRoPE YaRN + Qwen4ViT)"),
)

CPU_FILES = tuple(entry.path for entry in CATALOG if entry.lane == "cpu")
DEVICE_FILES = tuple(entry.path for entry in CATALOG if entry.lane == "device")
EXCLUDED = {entry.path: entry.note for entry in CATALOG if entry.lane != "cpu"}
