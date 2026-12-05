#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <torch/torch.h>

#include "absl/status/status.h"

#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/models/logits_processor/BaseLogitsProcessor.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"

namespace rtp_llm {
namespace tpu {

// Recoverable per-request failures (ModelRequestError / the python model's
// `recoverable_forward_error_type`): TpuExecutor fails only the current batch's streams, resets the
// worker FIFO and keeps the engine running (returns OK). Any other error status stays fatal.
inline constexpr std::string_view kRecoverableStatusPrefix = "[tpu-recoverable] ";

inline absl::Status markRecoverable(const absl::Status& status) {
    if (status.ok()) {
        return status;
    }
    return absl::Status(status.code(), std::string(kRecoverableStatusPrefix) + std::string(status.message()));
}

inline bool isRecoverableStatus(const absl::Status& status) {
    return !status.ok()
           && std::string(status.message()).compare(0, kRecoverableStatusPrefix.size(), kRecoverableStatusPrefix.data())
                  == 0;
}

// Execution mode classified purely from CPU stream metadata and worker capabilities.
enum class TpuStepMode : uint8_t {
    NORMAL_PREFILL = 0,
    NORMAL_DECODE  = 1,
    NORMAL_MIXED   = 2,
    SPEC_2GRAPH    = 3,
    SYNC_FALLBACK  = 4,
};

struct TpuWorkerCapabilities {
    bool    supports_async_forward            = false;
    bool    supports_2graph_spec              = false;
    bool    supports_future_map_target_verify = false;
    int32_t max_in_flight                     = 1;
    bool    sync_debug                        = false;
    int32_t future_map_capacity               = 0;
    int32_t future_map_row_width              = 0;
    int32_t vocab_size                        = 0;
    // Per-process (single-DP-rank) request slot budget; 0 = derived from future_map_capacity.
    int32_t max_seqs_per_rank                 = 0;
    // True when several DP processes share one worker and must run the per-step
    // barrier (host-local coordinator). False for D == 1: no noop / sync protocol.
    bool    needs_dp_step_sync                = false;

    int32_t effectiveMaxInFlight() const {
        if (sync_debug || !supports_async_forward || max_in_flight < 1) {
            return 1;
        }
        return max_in_flight;
    }
};

struct TpuSamplingParams {
    std::vector<uint8_t>  do_sample;     // [B], 0 or 1
    std::vector<float>    temperature;   // [B]
    std::vector<int32_t>  top_k;         // [B]
    std::vector<float>    top_p;         // [B]
    std::vector<uint32_t> prng_seed;     // [B]
    std::vector<uint8_t>  force_accept;  // [B], 0 or 1
};

struct TpuStreamSlice {
    GenerateStreamPtr                   stream;
    int64_t                             stream_id    = 0;
    int32_t                             request_slot = -1;
    bool                                is_context   = false;
    // Context stream whose current chunk is not the final prompt chunk (chunked prefill): the row
    // produces no token; the committer only advances the chunk (num_new_tokens = 0).
    bool                                is_middle_chunk = false;
    int32_t                             seq_len      = 0;
    int32_t                             q_len        = 0;
    int32_t                             propose_step = 0;
    std::vector<int32_t>                block_table;
    std::vector<int32_t>                draft_tokens;           // [propose_step]
    std::vector<BaseLogitsProcessorPtr> spec_verify_processors; // MtpProcessorMode::SPEC_VERIFY only
};

struct TpuStepBatch {
    uint64_t                    step_id         = 0;
    TpuStepMode                 mode            = TpuStepMode::NORMAL_DECODE;
    std::string                 fallback_reason;
    int32_t                     propose_step    = 0;  // P (0 for normal steps)
    int32_t                     vocab_size      = 0;
    bool                        use_future_map  = false;
    // Any row samples stochastically (do_sample). Non-spec Graph 1 / sync requests then carry
    // `sampling_params`; all-greedy batches keep the wire unchanged (worker argmax).
    bool                        has_stochastic_sampling = false;
    std::vector<TpuStreamSlice> streams;

    // DP step-sync metadata (only meaningful when TpuWorkerCapabilities::needs_dp_step_sync).
    // `streams`, `sampling`, and all packed batch tensors are in schedule order.
    //
    // True iff the schedule consisted solely of fake/min streams: the batch then has 0 real
    // rows (no streams, no KV blocks, no xgrammar work) and the executor never commits it.
    bool is_dp_noop_step = false;
    // Hint sent with the submit so the host coordinator can decide `drain_first` consistently
    // across ranks: SYNC_FALLBACK, or a spec <-> non-spec phase switch with rounds in flight.
    bool needs_drain = false;
    // Executor-provided: rounds still in flight on this rank when the batch is submitted, and
    // which re-submit attempt of the same step this is (0 = first, +1 per `drain_first`).
    int32_t in_flight_rounds = 0;
    int32_t submit_attempt   = 0;

    // CPU-only flat execution inputs; zero CUDA dependencies.
    torch::Tensor token_ids;     // [T] int32 CPU
    torch::Tensor positions;     // [T] int32 CPU
    torch::Tensor seq_lens;      // [B] int32 CPU
    torch::Tensor q_lens;        // [B] int32 CPU
    torch::Tensor cu_q_lens;     // [B + 1] int32 CPU
    torch::Tensor block_tables;  // [B, max_blocks] int32 CPU
    torch::Tensor draft_tokens;  // [B, P] int32 CPU when mode == SPEC_2GRAPH

    TpuSamplingParams sampling;

    bool empty() const {
        return streams.empty();
    }

    size_t batchSize() const {
        return streams.size();
    }
};

struct TpuXgrammarMasks {
    bool has_active_processor = false;
    // Owned contiguous CPU snapshots (safe across async overlap & multi-flight).
    // packed_allow_mask: [R, ceil(V/32)] int32; bit (v & 31) of word (v >> 5): 1=allow, 0=forbid.
    torch::Tensor                         packed_allow_mask;
    torch::Tensor                         logits_row_indices;  // [R] int32 CPU
    torch::Tensor                         spec_cap;            // [B] int32 CPU clamped to [0, P]
    std::vector<std::optional<ErrorInfo>> processor_errors;    // [B]
};

// Host-barrier verdict parsed from a submit ack (`dp_all_idle` / `dp_drain_first` /
// `dp_spec_round`; absent keys mean false).
struct StepSyncInfo {
    // Every DP rank was a noop this epoch: nothing was submitted to the worker, no handle.
    bool all_idle    = false;
    // Some rank needs all ranks to drain in-flight rounds first; resubmit the same step after.
    bool drain_first = false;
    // Other ranks run SPEC_2GRAPH this epoch: a noop rank must also join the Graph 2 barrier.
    bool spec_round  = false;
};

struct TpuGraph1Handle {
    int64_t      rpc_handle           = -1;
    int64_t      device_hidden_handle = -1;
    int64_t      device_logits_handle = -1;
    StepSyncInfo sync;
    // Set by the bridge for noop batches: the fetched slice has 0 rows and nothing is committed.
    bool         is_noop              = false;

    bool valid() const {
        return rpc_handle >= 0;
    }
};

struct TpuGraph2Handle {
    int64_t rpc_handle = -1;
    bool    is_noop    = false;

    bool valid() const {
        return rpc_handle >= 0;
    }
};

struct TpuStepResult {
    uint64_t                              step_id = 0;
    bool                                  is_spec = false;
    // SYNC_FALLBACK only: coordinator asked for drain_first; no tensors are populated.
    StepSyncInfo                          sync;
    torch::Tensor                         accepted_tokens;     // [B, P+1] or [B, 1] int32 CPU
    torch::Tensor                         accept_len;          // [B] int32 CPU in [1, P+1]
    torch::Tensor                         next_draft_tokens;   // [B, K] int32 CPU when is_spec
    torch::Tensor                         accepted_logprobs;   // optional [B, P+1] fp32 CPU
    torch::Tensor                         host_logits;         // optional, SYNC_FALLBACK only
    torch::Tensor                         host_hidden_states;  // optional, SYNC_FALLBACK only
    std::vector<std::optional<ErrorInfo>> stream_errors;       // optional per-stream errors [B]
};

}  // namespace tpu
}  // namespace rtp_llm
