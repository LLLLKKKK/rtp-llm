load("//:def.bzl", "cc_test_wrapper", "copts")
load("@arch_config//:arch_select.bzl", "torch_deps")

cc_test = cc_test_wrapper

test_copts = [
    "-fno-access-control",
] + copts()

cc_import(
    name = "cuda13_torch_nvshmem",
    shared_library = "@pip_gpu_cuda13_torch_torch//:site-packages/torch/lib/libtorch_nvshmem.so",
    tags = ["manual"],
)

cuda13_torch_link_deps = select({
    "@//:using_cuda13_x86": [
        ":cuda13_torch_nvshmem",
    ],
    "//conditions:default": [],
})

_tpu_exec_ops_deps = select({
    "@//:using_cpu": [
        "//rtp_llm/models_py/bindings/core:exec_ctx_cpu_stubs",
        "//rtp_llm/models_py/bindings/core:exec_ops_cache_store",
        "//rtp_llm/models_py/bindings/core:generic_sampler_fallback",
    ],
    "@//:using_rocm": [
        "//rtp_llm/models_py/bindings/core:exec_ctx_rocm",
    ],
    "//conditions:default": [
        "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
    ],
})

_tpu_test_env = select({
    "@//:using_cpu": {
        "JAX_PLATFORMS": "cpu",
        "TPU_NO_PY312_BUNDLE": "1",
    },
    "@//:using_rocm": {"TEST_USING_DEVICE": "ROCM"},
    "//conditions:default": {"TEST_USING_DEVICE": "CUDA"},
})

# Omit `tags`: Bazel 6.4 treats `tags` on native rules (cc_test_wrapper -> sh_test)
# as nonconfigurable, so `tags = select(...)` fails analysis. Match `pp_cpu_smoke_test`
# and route CPU/ROCm/CUDA13 workers via `exec_properties`.
_tpu_test_exec_props = select({
    "@//:using_cpu": {},
    "@//:using_rocm": {"gpu": "MI308X-ROCM7"},
    "//conditions:default": {"gpu": "L20_CU13"},
})

cc_library(
    name = "tpu_contracts",
    hdrs = [
        "TpuInterfaces.h",
        "TpuRouting.h",
        "TpuStepTypes.h",
    ],
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/engine_base/stream:stream",
        "//rtp_llm/cpp/models:logits_processor",
        "//rtp_llm/cpp/utils:error_code",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ] + torch_deps(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "tpu_helpers",
    hdrs = [
        "TpuBatchBuilder.h",
        "TpuStreamCommitter.h",
        "TpuWorkerBridge.h",
        "TpuXgrammarOverlap.h",
    ],
    srcs = [
        "TpuBatchBuilder.cc",
        "TpuPyTransport.cc",
        "TpuStreamCommitter.cc",
        "TpuWorkerBridge.cc",
        "TpuXgrammarOverlap.cc",
    ],
    copts = copts(),
    deps = [
        ":tpu_contracts",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/engine_base/stream:generate_config",
        "//rtp_llm/cpp/engine_base/stream:generate_types",
        "//rtp_llm/cpp/engine_base/stream:stream",
        "//rtp_llm/cpp/models:logits_processor",
        "//rtp_llm/cpp/pybind:py_utils",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:error_code",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ] + torch_deps(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "tpu_executor",
    hdrs = [
        "TpuExecutor.h",
    ],
    srcs = [
        "TpuExecutor.cc",
    ],
    copts = copts(),
    deps = [
        ":tpu_contracts",
        "//rtp_llm/cpp/engine_base:executor",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/models:logits_processor",
        "//rtp_llm/cpp/models:model_types",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:error_code",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ] + torch_deps(),
    visibility = ["//visibility:public"],
)

cc_test(
    name = "tpu_batch_and_commit_test",
    srcs = [
        "test/TpuBatchAndCommitTest.cc",
    ],
    copts = test_copts,
    deps = [
        ":tpu_contracts",
        ":tpu_helpers",
        "//rtp_llm/cpp/cache:cache",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/config:model_config",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/engine_base/stream:generate_config",
        "//rtp_llm/cpp/engine_base/stream:generate_types",
        "//rtp_llm/cpp/models:logits_processor",
        "//rtp_llm/cpp/normal_engine:normal_engine",
        "//rtp_llm/cpp/utils:error_code",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + _tpu_exec_ops_deps + torch_deps() + cuda13_torch_link_deps,
    env = _tpu_test_env,
    exec_properties = _tpu_test_exec_props,
    visibility = ["//visibility:public"],
)

cc_test(
    name = "tpu_xgrammar_overlap_test",
    srcs = [
        "test/TpuXgrammarOverlapTest.cc",
    ],
    copts = test_copts,
    deps = [
        ":tpu_contracts",
        ":tpu_helpers",
        "//rtp_llm/cpp/models:logits_processor",
        "//rtp_llm/cpp/utils:error_code",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + _tpu_exec_ops_deps + torch_deps() + cuda13_torch_link_deps,
    env = _tpu_test_env,
    exec_properties = _tpu_test_exec_props,
    visibility = ["//visibility:public"],
)

cc_test(
    name = "tpu_worker_bridge_test",
    srcs = [
        "test/TpuWorkerBridgeTest.cc",
    ],
    copts = test_copts,
    deps = [
        ":tpu_contracts",
        ":tpu_helpers",
        "//rtp_llm/cpp/utils:error_code",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + _tpu_exec_ops_deps + torch_deps() + cuda13_torch_link_deps,
    env = _tpu_test_env,
    exec_properties = _tpu_test_exec_props,
    visibility = ["//visibility:public"],
)

cc_test(
    name = "tpu_executor_test",
    srcs = [
        "test/TpuExecutorMocks.h",
        "test/TpuExecutorTest.cc",
    ],
    copts = test_copts,
    deps = [
        ":tpu_contracts",
        ":tpu_executor",
        "//rtp_llm/cpp/models:model_types",
        "//rtp_llm/cpp/engine_base:executor",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/engine_base/stream:stream",
        "//rtp_llm/cpp/utils:error_code",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + _tpu_exec_ops_deps + torch_deps() + cuda13_torch_link_deps,
    env = _tpu_test_env,
    exec_properties = _tpu_test_exec_props,
    visibility = ["//visibility:public"],
)

cc_test(
    name = "tpu_executor_dp_sync_test",
    srcs = [
        "test/TpuExecutorMocks.h",
        "test/TpuExecutorDpSyncTest.cc",
    ],
    copts = test_copts,
    deps = [
        ":tpu_contracts",
        ":tpu_executor",
        "//rtp_llm/cpp/models:model_types",
        "//rtp_llm/cpp/engine_base:executor",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/engine_base/stream:stream",
        "//rtp_llm/cpp/utils:error_code",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + _tpu_exec_ops_deps + torch_deps() + cuda13_torch_link_deps,
    env = _tpu_test_env,
    exec_properties = _tpu_test_exec_props,
    visibility = ["//visibility:public"],
)

cc_test(
    name = "tpu_executor_nonspec_test",
    srcs = [
        "test/TpuExecutorMocks.h",
        "test/TpuExecutorNonSpecTest.cc",
    ],
    copts = test_copts,
    deps = [
        ":tpu_contracts",
        ":tpu_executor",
        "//rtp_llm/cpp/models:model_types",
        "//rtp_llm/cpp/engine_base:executor",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/engine_base/stream:stream",
        "//rtp_llm/cpp/utils:error_code",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + _tpu_exec_ops_deps + torch_deps() + cuda13_torch_link_deps,
    env = _tpu_test_env,
    exec_properties = _tpu_test_exec_props,
    visibility = ["//visibility:public"],
)
