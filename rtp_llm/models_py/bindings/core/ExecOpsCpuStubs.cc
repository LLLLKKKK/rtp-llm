// CPU/TPU ExecOps host implementations: when building without CUDA/ROCm,
// provide deterministic host queries, no-op sync/profiler calls, generic
// PyTorch sampler/mask/copy fallbacks, and explicit errors for GPU-only ops
// that are not supported without a CUDA/ROCm device backend.
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/models_py/bindings/core/ExecOpsPackedMask.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#if !USING_CUDA && !USING_ROCM

namespace rtp_llm {

namespace {
thread_local int g_cuda_graph_warmup_forward_depth = 0;
}  // anonymous namespace

// Generic PyTorch fallbacks implemented in CudaSampleOp.cc (#else branch).
GreedyOutput  sampleGreedy(const GreedyParams& params);
torch::Tensor sampleFromProbs(const torch::Tensor& probabilities);
void          rejectionSampling(const RejectionSamplingParams& params);
bool          rejectionSamplingSupportsFinalize();
void          markovSoftmaxStep(const MarkovSoftmaxStepParams& params);
torch::Tensor markovArgmaxStep(const MarkovArgmaxStepParams& params);
void          mappingDraft2Target(const MappingDraft2TargetParams& params);

static void failCpuOnly(const char* name) {
    throw std::runtime_error(std::string("CUDA-only op `") + name +
                             "` is not available in CPU/TPU build; the CPU path must use its torch fallback");
}

// ---- Query / state ----

void initRuntime(size_t device_id) {
    (void)device_id;
}

int64_t getDeviceId() {
    return 0;
}

bool isRuntimeInitialized() {
    return true;
}

ExecStatus getGpuExecStatus() {
    return ExecStatus{};
}

torch::Device getTorchCudaDevice() {
    return torch::Device(torch::kCPU);
}

std::shared_ptr<torch::Event> runtimeCreateEvent() {
    // No GPU stream to synchronize in CPU/TPU builds; callers guard against nullptr.
    return nullptr;
}

std::shared_ptr<torch::Event> runtimeTryCreateEvent() {
    // No GPU stream to synchronize in CPU/TPU builds; callers guard against nullptr.
    return nullptr;
}

// ---- Synchronization / profiler (no-ops without a GPU runtime) ----

void runtimeSyncAndCheck() {}
void cudaSyncAndCheck() {}
void cudaCheckLastError() {}
void cudaProfilerBegin() {}
void cudaProfilerEnd() {}
void pushCudaGraphWarmupForwardFlag() {
    ++g_cuda_graph_warmup_forward_depth;
}
void popCudaGraphWarmupForwardFlag() {
    if (g_cuda_graph_warmup_forward_depth > 0) {
        --g_cuda_graph_warmup_forward_depth;
    }
}
bool cudaGraphWarmupForwardEnabled() {
    const char* value       = std::getenv("RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD");
    const bool  env_enabled = value && *value && std::string(value) != "0";
    return env_enabled || g_cuda_graph_warmup_forward_depth > 0;
}

// ---- GPU-only kernels and host fallbacks ----

void runtimeMaskLogits(torch::Tensor& logits, const torch::Tensor& mask) {
    (void)logits;
    (void)mask;
    failCpuOnly("runtimeMaskLogits");
}
void runtimeApplyPackedMaskLogits(const torch::Tensor& logits,
                                  const torch::Tensor& packed_allow_mask,
                                  const torch::Tensor& row_indices,
                                  size_t               vocab_size,
                                  const torch::Tensor& dense_to_packed) {
    RTP_LLM_CHECK_WITH_INFO(!dense_to_packed.defined(),
                            "runtimeApplyPackedMaskLogits: dense_to_packed is CUDA-only");
    applyPackedMaskLogitsCpuFallback(logits, packed_allow_mask, row_indices, vocab_size);
}
void runtimeApplyPackedMaskLogits(const torch::Tensor& logits,
                                  const torch::Tensor& packed_allow_mask,
                                  size_t               vocab_size) {
    applyPackedMaskLogitsCpuFallback(logits, packed_allow_mask, torch::Tensor{}, vocab_size);
}
void execNoBlockCopy(const CopyParams& params) {
    // Synchronous host copy for CPU/TPU cache-store transfers.
    params.check();
    const_cast<torch::Tensor&>(params.dst).copy_(params.src);
}
void execBatchCopy(const BatchCopyParams& params) {
    (void)params;
    failCpuOnly("execBatchCopy");
}
void execMultiMergeCopy(const MultiMergeCopyParams& params) {
    (void)params;
    failCpuOnly("execMultiMergeCopy");
}
torch::Tensor execSampleFromProbs(const torch::Tensor& probabilities) {
    return sampleFromProbs(probabilities);
}
GreedyOutput execSampleGreedy(const GreedyParams& params) {
    // Cropping padded vocabulary can leave strided rows. Penalty kernels
    // consume dense rows, so normalize layout at the sampling boundary.
    auto contiguous_params   = params;
    contiguous_params.logits = params.logits.contiguous();
    auto output              = sampleGreedy(contiguous_params);
    if (!params.logits.is_contiguous() && !params.skip_logits_probs_restore) {
        params.logits.copy_(contiguous_params.logits);
    }
    return output;
}
BeamSearchOutput execSampleBeamSearch(BeamSearchParams params) {
    (void)params;
    failCpuOnly("execSampleBeamSearch");
    return BeamSearchOutput{};
}
void execRejectionSampling(const RejectionSamplingParams& params) {
    rejectionSampling(params);
}
bool execRejectionSamplingSupportsFinalize() {
    return rejectionSamplingSupportsFinalize();
}
void execMarkovSoftmaxStep(const MarkovSoftmaxStepParams& params) {
    markovSoftmaxStep(params);
}
torch::Tensor execMarkovArgmaxStep(const MarkovArgmaxStepParams& params) {
    return markovArgmaxStep(params);
}
void execMappingDraft2Target(const MappingDraft2TargetParams& params) {
    mappingDraft2Target(params);
}

}  // namespace rtp_llm

#endif  // !USING_CUDA && !USING_ROCM
