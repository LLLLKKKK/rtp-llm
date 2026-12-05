#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <pybind11/pybind11.h>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuInterfaces.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuStepTypes.h"

namespace rtp_llm {
namespace tpu {

struct TpuWireSamplingParams {
    std::vector<bool>     do_sample;
    std::vector<float>    temperature;
    std::vector<int32_t>  top_k;
    std::vector<float>    top_p;
    std::vector<uint32_t> prng_seed;
    std::vector<bool>     force_accept;
};

// Pure-C++ wire payload for Graph 1 (or normal async forward) RPC submission.
struct TpuWireGraph1Request {
    uint64_t             step_id               = 0;
    std::string          mode                  = "decode";
    bool                 is_target_verify      = false;
    int32_t              propose_step          = 0;
    bool                 cache_device_hidden   = false;
    bool                 skip_wire_hidden      = true;
    bool                 compute_lm_head       = true;
    bool                 return_sampled_tokens = true;
    int32_t              client_window         = 1;
    // DP step-sync fields; emitted on the wire only when `dp_step_sync` (needs_dp_step_sync
    // capability) so the D == 1 wire stays unchanged.
    bool                 dp_step_sync          = false;
    bool                 is_noop               = false;
    bool                 needs_drain           = false;
    int32_t              in_flight             = 0;
    int32_t              attempt               = 0;
    std::string          step_kind;  // noop | sync | spec | prefill | decode | mixed
    // Non-spec stochastic sampling (Graph 1 and sync fallback); spec rounds sample in Graph 2.
    bool                 has_sampling_params = false;
    TpuWireSamplingParams sampling_params;  // used only when has_sampling_params
    torch::Tensor        token_ids;     // [T] int32 CPU
    torch::Tensor        positions;     // [T] int32 CPU
    torch::Tensor        seq_lens;      // [B] int32 CPU
    torch::Tensor        q_lens;        // [B] int32 CPU
    torch::Tensor        cu_seqlens;    // [B+1] int32 CPU
    torch::Tensor        block_tables;  // [B, M] int32 CPU
    std::vector<int32_t> request_slots;
};

// Pure-C++ wire payload for Graph 2 (on-device accept + draft propose) RPC.
struct TpuWireGraph2Request {
    uint64_t              step_id              = 0;
    int64_t               rpc_handle           = -1;
    int64_t               device_hidden_handle = -1;
    int64_t               device_logits_handle = -1;
    int32_t               propose_steps        = 0;
    int32_t               vocab_size           = 0;
    bool                  update_future_map    = false;
    bool                  has_allow_mask       = false;
    bool                  dp_step_sync         = false;
    bool                  is_noop              = false;  // noop rank joining a spec epoch's Graph 2 barrier
    torch::Tensor         draft_tokens;        // [B, P] int32 CPU
    torch::Tensor         packed_allow_mask;   // [R, ceil(V/32)] int32 CPU
    torch::Tensor         logits_row_indices;  // [R] int32 CPU
    torch::Tensor         spec_cap;            // [B] int32 CPU
    TpuWireSamplingParams sampling_params;
    std::vector<int32_t>  request_slots;
    torch::Tensor         draft_block_tables;  // [B, M] int32 CPU
    torch::Tensor         draft_kv_lens;       // [B] int32 CPU
};

// Pure-C++ wire payload for synchronous fallback RPC.
struct TpuWireSyncFallbackRequest {
    TpuWireGraph1Request  forward;
    bool                  is_spec        = false;
    int32_t               propose_steps  = 0;
    int32_t               vocab_size     = 0;
    bool                  has_allow_mask = false;
    torch::Tensor         draft_tokens;
    torch::Tensor         packed_allow_mask;
    torch::Tensor         logits_row_indices;
    torch::Tensor         spec_cap;
    TpuWireSamplingParams sampling_params;
};

struct TpuWireStreamError {
    ErrorCode   code = ErrorCode::EXECUTION_EXCEPTION;
    std::string message;
};

// Pure-C++ wire response before validation and normalization into TpuStepResult.
struct TpuWireStepResponse {
    uint64_t                                       step_id = 0;
    bool                                           is_spec = false;
    std::optional<std::string>                     error;
    ErrorCode                                      error_code = ErrorCode::NONE_ERROR;
    StepSyncInfo                                   sync;  // dp_drain_first on sync-fallback responses
    torch::Tensor                                  accepted_tokens;
    torch::Tensor                                  sampled_tokens;  // alias used by normal fetch/fallback
    torch::Tensor                                  accept_len;
    torch::Tensor                                  next_draft_tokens;
    torch::Tensor                                  accepted_logprobs;
    torch::Tensor                                  host_logits;
    torch::Tensor                                  host_hidden_states;
    std::vector<std::optional<TpuWireStreamError>> stream_errors;
};

// Abstract transport seam allowing pure-C++ mock unit testing without a Python worker.
class ITpuWorkerTransport {
public:
    virtual ~ITpuWorkerTransport() = default;

    virtual TpuWorkerCapabilities                   capabilities() const                                          = 0;
    virtual absl::StatusOr<TpuGraph1Handle>         submitGraph1(const TpuWireGraph1Request& req)                 = 0;
    virtual absl::StatusOr<TpuWireStepResponse>     fetchNormal(const TpuGraph1Handle& handle, int64_t timeout_ms) = 0;
    virtual absl::StatusOr<TpuGraph2Handle>         submitGraph2(const TpuWireGraph2Request& req)                 = 0;
    virtual absl::StatusOr<TpuWireStepResponse>     fetchGraph2(const TpuGraph2Handle& handle, int64_t timeout_ms) = 0;
    virtual absl::StatusOr<TpuWireStepResponse>     runSyncFallback(const TpuWireSyncFallbackRequest& req)        = 0;
    virtual absl::Status                            reset()                                                       = 0;
};

// Pure-C++ codec translating between TpuStepBatch/TpuStepResult and wire structs.
class TpuWireCodec {
public:
    static const char* modeToWireString(TpuStepMode mode);

    static TpuWorkerCapabilities parseCapabilities(const std::unordered_map<std::string, int64_t>& int_fields,
                                                   const std::unordered_map<std::string, bool>&    bool_fields);

    static absl::StatusOr<TpuWireGraph1Request> encodeGraph1Request(const TpuStepBatch& batch,
                                                                    int32_t             client_window = 1,
                                                                    bool                dp_step_sync  = false);

    static absl::StatusOr<TpuWireGraph2Request> encodeGraph2Request(const TpuStepBatch&     batch,
                                                                    const TpuGraph1Handle&  g1,
                                                                    const TpuXgrammarMasks& masks,
                                                                    bool                    dp_step_sync = false);

    static absl::StatusOr<TpuWireSyncFallbackRequest> encodeSyncFallbackRequest(const TpuStepBatch&     batch,
                                                                                const TpuXgrammarMasks& masks,
                                                                                bool dp_step_sync = false);

    // A submit ack without a handle is only valid when it carries `all_idle` or `drain_first`.
    static absl::StatusOr<TpuGraph1Handle> decodeGraph1Ack(int64_t             rpc_handle,
                                                           int64_t             device_hidden_handle = -1,
                                                           int64_t             device_logits_handle = -1,
                                                           const StepSyncInfo& sync                 = {});

    static absl::StatusOr<TpuGraph2Handle> decodeGraph2Ack(int64_t rpc_handle);

    // `allow_empty` (noop DP rows): a 0-row / tensor-less response decodes to an empty result.
    static absl::StatusOr<TpuStepResult> decodeStepResult(const TpuWireStepResponse& resp,
                                                          bool                       expected_is_spec,
                                                          uint64_t                   fallback_step_id = 0,
                                                          bool                       allow_empty      = false);
};

// Pybind11 transport wrapping a Python TpuProxyModel (GIL-guarded); defined in TpuPyTransport.cc.
std::shared_ptr<ITpuWorkerTransport> makePyTpuWorkerTransport(pybind11::object py_model);

// Bridge adapter connecting ITpuWorkerBridge either to a Python TpuProxyModel
// (GIL-guarded inside transport methods) or an injectable C++ ITpuWorkerTransport.
class TpuWorkerBridge final : public ITpuWorkerBridge {
public:
    explicit TpuWorkerBridge(std::shared_ptr<ITpuWorkerTransport> transport);
    TpuWorkerBridge(std::shared_ptr<ITpuWorkerTransport> transport, TpuWorkerCapabilities caps_override);
    explicit TpuWorkerBridge(pybind11::object py_model);
    ~TpuWorkerBridge() override = default;

    TpuWorkerCapabilities           capabilities() const override;
    absl::StatusOr<TpuGraph1Handle> submitGraph1(const TpuStepBatch& batch) override;
    absl::StatusOr<TpuStepResult>   fetchNormal(const TpuGraph1Handle& handle, int64_t timeout_ms) override;
    absl::StatusOr<TpuGraph2Handle>
    submitGraph2(const TpuStepBatch& batch, const TpuGraph1Handle& g1, const TpuXgrammarMasks& masks) override;
    absl::StatusOr<TpuStepResult> fetchGraph2(const TpuGraph2Handle& handle, int64_t timeout_ms) override;
    absl::StatusOr<TpuStepResult> runSyncFallback(const TpuStepBatch&     batch,
                                                  const TpuXgrammarMasks& masks) override;
    absl::Status                  reset() override;

private:
    void     recordHandleStep(int64_t rpc_handle, uint64_t step_id);
    uint64_t consumeHandleStep(int64_t rpc_handle);

    std::shared_ptr<ITpuWorkerTransport>    transport_;
    TpuWorkerCapabilities                   capabilities_;
    mutable std::mutex                      step_map_mutex_;
    std::unordered_map<int64_t, uint64_t>   handle_step_ids_;
};

}  // namespace tpu
}  // namespace rtp_llm
