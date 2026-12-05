# Unified TPU UT suite aggregating CPU and remote/local TPU device tests.

package(default_visibility = ["//visibility:public"])

exports_files(["_lane_main.py"])

test_suite(
    name = "tpu_ut_suite",
    tags = ["manual"],
    tests = [
        "//rtp_llm/cpp/normal_engine/tpu:tpu_batch_and_commit_test",
        "//rtp_llm/cpp/normal_engine/tpu:tpu_executor_test",
        "//rtp_llm/cpp/normal_engine/tpu:tpu_worker_bridge_test",
        "//rtp_llm/cpp/normal_engine/tpu:tpu_xgrammar_overlap_test",
        "//rtp_llm/test/smoke:tpu_support_test",
        "//rtp_llm/test/smoke:tpu_xgrammar_smoke_test",
        "//rtp_llm/tpu/tests/engine:engine_cpu_test",
        "//rtp_llm/tpu/tests/worker:worker_cpu_test",
        "//rtp_llm/tpu/tests/worker:worker_device_remote_test",
        "//rtp_llm/tpu/tests/worker:worker_fp8_kv_pool_remote_test",
        "//rtp_llm/tpu/tests/worker:worker_mxfp_moe_remote_test",
    ],
)
