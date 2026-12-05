#include "rtp_llm/cpp/normal_engine/tpu/TpuWorkerBridge.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/stl.h>
#include <torch/python.h>

namespace py = pybind11;

namespace rtp_llm {
namespace tpu {
namespace {

torch::Tensor ensureCpuInt32(const torch::Tensor& tensor) {
    if (!tensor.defined()) {
        return torch::Tensor();
    }
    torch::Tensor cpu = tensor.device().is_cpu() ? tensor : tensor.to(torch::kCPU);
    if (cpu.scalar_type() != torch::kInt32) {
        cpu = cpu.to(torch::kInt32);
    }
    return cpu.contiguous();
}

torch::Tensor ensureCpuFloat32(const torch::Tensor& tensor) {
    if (!tensor.defined()) {
        return torch::Tensor();
    }
    torch::Tensor cpu = tensor.device().is_cpu() ? tensor : tensor.to(torch::kCPU);
    if (cpu.scalar_type() != torch::kFloat32) {
        cpu = cpu.to(torch::kFloat32);
    }
    return cpu.contiguous();
}

torch::Tensor ensureCpuTensor(const torch::Tensor& tensor) {
    if (!tensor.defined()) {
        return torch::Tensor();
    }
    torch::Tensor cpu = tensor.device().is_cpu() ? tensor : tensor.to(torch::kCPU);
    return cpu.contiguous();
}

TpuWireSamplingParams toWireSampling(const TpuSamplingParams& src, size_t batch_size) {
    TpuWireSamplingParams out;
    out.do_sample.reserve(batch_size);
    out.force_accept.reserve(batch_size);
    for (size_t i = 0; i < batch_size; ++i) {
        out.do_sample.push_back(i < src.do_sample.size() && src.do_sample[i] != 0);
        out.force_accept.push_back(i < src.force_accept.size() && src.force_accept[i] != 0);
    }
    out.temperature = src.temperature;
    out.top_k       = src.top_k;
    out.top_p       = src.top_p;
    out.prng_seed   = src.prng_seed;
    return out;
}

std::vector<int32_t> extractRequestSlots(const TpuStepBatch& batch) {
    std::vector<int32_t> slots;
    slots.reserve(batch.streams.size());
    for (const auto& slice : batch.streams) {
        slots.push_back(slice.request_slot);
    }
    return slots;
}

const char* stepKindString(const TpuStepBatch& batch) {
    if (batch.is_dp_noop_step) {
        return "noop";
    }
    switch (batch.mode) {
        case TpuStepMode::SYNC_FALLBACK:
            return "sync";
        case TpuStepMode::SPEC_2GRAPH:
            return "spec";
        case TpuStepMode::NORMAL_PREFILL:
            return "prefill";
        case TpuStepMode::NORMAL_MIXED:
            return "mixed";
        case TpuStepMode::NORMAL_DECODE:
        default:
            return "decode";
    }
}

bool readBoolMap(const std::unordered_map<std::string, bool>& bool_fields, const char* key, bool fallback) {
    auto it = bool_fields.find(key);
    return it != bool_fields.end() ? it->second : fallback;
}

int32_t readIntMap(const std::unordered_map<std::string, int64_t>& int_fields, const char* key, int32_t fallback) {
    auto it = int_fields.find(key);
    return it != int_fields.end() ? static_cast<int32_t>(it->second) : fallback;
}

}  // namespace

const char* TpuWireCodec::modeToWireString(TpuStepMode mode) {
    switch (mode) {
        case TpuStepMode::NORMAL_PREFILL:
            return "prefill";
        case TpuStepMode::NORMAL_MIXED:
            return "mixed";
        case TpuStepMode::NORMAL_DECODE:
        case TpuStepMode::SPEC_2GRAPH:
        case TpuStepMode::SYNC_FALLBACK:
        default:
            return "decode";
    }
}

TpuWorkerCapabilities TpuWireCodec::parseCapabilities(const std::unordered_map<std::string, int64_t>& int_fields,
                                                      const std::unordered_map<std::string, bool>&    bool_fields) {
    TpuWorkerCapabilities caps;
    caps.supports_async_forward = readBoolMap(bool_fields, "supports_async_forward", false);
    caps.supports_2graph_spec   = readBoolMap(bool_fields, "supports_2graph_spec", false);
    caps.supports_future_map_target_verify =
        readBoolMap(bool_fields, "supports_future_map_target_verify", false);
    caps.sync_debug            = readBoolMap(bool_fields, "sync_debug", false);
    caps.max_in_flight         = std::max<int32_t>(1, readIntMap(int_fields, "max_in_flight", 1));
    caps.future_map_capacity   = std::max<int32_t>(0, readIntMap(int_fields, "future_map_capacity", 0));
    caps.future_map_row_width  = std::max<int32_t>(0, readIntMap(int_fields, "future_map_row_width", 0));
    caps.vocab_size            = std::max<int32_t>(0, readIntMap(int_fields, "vocab_size", 0));
    caps.max_seqs_per_rank     = std::max<int32_t>(0, readIntMap(int_fields, "max_seqs_per_rank", 0));
    caps.needs_dp_step_sync    = readBoolMap(bool_fields, "needs_dp_step_sync", false);
    return caps;
}

absl::StatusOr<TpuWireGraph1Request>
TpuWireCodec::encodeGraph1Request(const TpuStepBatch& batch, int32_t client_window, bool dp_step_sync) {
    const bool is_noop = batch.is_dp_noop_step;
    if (is_noop) {
        if (!dp_step_sync) {
            return absl::InvalidArgumentError(
                "TpuWireCodec::encodeGraph1Request: noop batch requires the DP step-sync protocol");
        }
    } else {
        if (batch.empty()) {
            return absl::InvalidArgumentError("TpuWireCodec::encodeGraph1Request: batch must not be empty");
        }
        if (!batch.token_ids.defined() || !batch.positions.defined() || !batch.seq_lens.defined()
            || !batch.q_lens.defined() || !batch.cu_q_lens.defined() || !batch.block_tables.defined()) {
            return absl::InvalidArgumentError(
                "TpuWireCodec::encodeGraph1Request: required CPU metadata tensors missing");
        }
    }

    const bool is_spec = !is_noop && (batch.mode == TpuStepMode::SPEC_2GRAPH);
    TpuWireGraph1Request req;
    req.step_id               = batch.step_id;
    req.mode                  = modeToWireString(batch.mode);
    req.is_target_verify      = is_spec;
    req.propose_step          = is_spec ? batch.propose_step : 0;
    req.cache_device_hidden   = is_spec;
    req.skip_wire_hidden      = true;
    req.compute_lm_head       = true;
    req.return_sampled_tokens = !is_spec;
    req.client_window         = std::max<int32_t>(1, client_window);
    req.dp_step_sync          = dp_step_sync;
    req.is_noop               = is_noop;
    req.needs_drain           = batch.needs_drain;
    req.in_flight             = batch.in_flight_rounds;
    req.attempt               = batch.submit_attempt;
    req.step_kind             = stepKindString(batch);
    if (is_noop) {
        return req;  // 0 real rows: no tensors, no slots.
    }
    if (!is_spec && batch.has_stochastic_sampling) {
        // Non-spec stochastic rows: the worker samples inside Graph 1 with these params.
        req.has_sampling_params = true;
        req.sampling_params     = toWireSampling(batch.sampling, batch.batchSize());
    }
    req.token_ids     = ensureCpuInt32(batch.token_ids);
    req.positions     = ensureCpuInt32(batch.positions);
    req.seq_lens      = ensureCpuInt32(batch.seq_lens);
    req.q_lens        = ensureCpuInt32(batch.q_lens);
    req.cu_seqlens    = ensureCpuInt32(batch.cu_q_lens);
    req.block_tables  = ensureCpuInt32(batch.block_tables);
    req.request_slots = extractRequestSlots(batch);
    return req;
}

absl::StatusOr<TpuWireGraph2Request> TpuWireCodec::encodeGraph2Request(const TpuStepBatch&     batch,
                                                                       const TpuGraph1Handle&  g1,
                                                                       const TpuXgrammarMasks& masks,
                                                                       bool                    dp_step_sync) {
    if (batch.is_dp_noop_step) {
        // Noop rank joining a spec epoch's Graph 2 barrier with an empty slice.
        if (!g1.valid()) {
            return absl::FailedPreconditionError("TpuWireCodec::encodeGraph2Request: invalid Graph1 handle");
        }
        TpuWireGraph2Request req;
        req.step_id              = batch.step_id;
        req.rpc_handle           = g1.rpc_handle;
        req.device_hidden_handle = g1.device_hidden_handle;
        req.device_logits_handle = g1.device_logits_handle;
        req.dp_step_sync         = dp_step_sync;
        req.is_noop              = true;
        return req;
    }
    if (batch.empty()) {
        return absl::InvalidArgumentError("TpuWireCodec::encodeGraph2Request: batch must not be empty");
    }
    if (!g1.valid()) {
        return absl::FailedPreconditionError("TpuWireCodec::encodeGraph2Request: invalid Graph1 handle");
    }
    if (batch.mode != TpuStepMode::SPEC_2GRAPH || batch.propose_step <= 0 || !batch.draft_tokens.defined()) {
        return absl::InvalidArgumentError("TpuWireCodec::encodeGraph2Request: batch is not SPEC_2GRAPH");
    }

    const int64_t B = static_cast<int64_t>(batch.batchSize());
    TpuWireGraph2Request req;
    req.step_id              = batch.step_id;
    req.rpc_handle           = g1.rpc_handle;
    req.device_hidden_handle = g1.device_hidden_handle;
    req.device_logits_handle = g1.device_logits_handle;
    req.propose_steps        = batch.propose_step;
    req.vocab_size           = batch.vocab_size;
    req.update_future_map    = batch.use_future_map;
    req.dp_step_sync         = dp_step_sync;
    req.draft_tokens         = ensureCpuInt32(batch.draft_tokens);
    req.sampling_params      = toWireSampling(batch.sampling, batch.batchSize());
    req.request_slots        = extractRequestSlots(batch);
    req.draft_block_tables   = ensureCpuInt32(batch.block_tables);
    req.draft_kv_lens        = ensureCpuInt32(batch.seq_lens);

    if (masks.has_active_processor) {
        req.has_allow_mask     = true;
        req.packed_allow_mask  = ensureCpuInt32(masks.packed_allow_mask);
        req.logits_row_indices = ensureCpuInt32(masks.logits_row_indices);
        req.spec_cap =
            masks.spec_cap.defined() ? ensureCpuInt32(masks.spec_cap) : torch::full({B}, batch.propose_step, torch::kInt32);
    } else {
        req.has_allow_mask = false;
        req.spec_cap       = torch::full({B}, batch.propose_step, torch::kInt32);
    }
    return req;
}

absl::StatusOr<TpuWireSyncFallbackRequest> TpuWireCodec::encodeSyncFallbackRequest(const TpuStepBatch&     batch,
                                                                                   const TpuXgrammarMasks& masks,
                                                                                   bool                    dp_step_sync) {
    auto fwd_or = encodeGraph1Request(batch, /*client_window=*/1, dp_step_sync);
    if (!fwd_or.ok()) {
        return fwd_or.status();
    }
    TpuWireSyncFallbackRequest req;
    req.forward                       = std::move(fwd_or.value());
    req.forward.skip_wire_hidden      = false;
    req.forward.cache_device_hidden   = false;
    req.forward.return_sampled_tokens = true;
    req.is_spec               = (batch.propose_step > 0 && batch.draft_tokens.defined());
    req.propose_steps         = batch.propose_step;
    req.vocab_size            = batch.vocab_size;

    if (!req.is_spec) {
        // Non-spec sync step: stochastic params + grammar masks for the single sampled row per
        // sequence (`logits_row_indices` index the [B, V] logits rows; no spec_cap/draft keys).
        if (batch.has_stochastic_sampling) {
            req.forward.has_sampling_params = true;
            req.forward.sampling_params     = toWireSampling(batch.sampling, batch.batchSize());
        }
        if (masks.has_active_processor) {
            req.has_allow_mask     = true;
            req.packed_allow_mask  = ensureCpuInt32(masks.packed_allow_mask);
            req.logits_row_indices = ensureCpuInt32(masks.logits_row_indices);
        }
    }

    if (req.is_spec) {
        const int64_t B     = static_cast<int64_t>(batch.batchSize());
        req.draft_tokens    = ensureCpuInt32(batch.draft_tokens);
        req.sampling_params = toWireSampling(batch.sampling, batch.batchSize());
        if (masks.has_active_processor) {
            req.has_allow_mask     = true;
            req.packed_allow_mask  = ensureCpuInt32(masks.packed_allow_mask);
            req.logits_row_indices = ensureCpuInt32(masks.logits_row_indices);
            req.spec_cap = masks.spec_cap.defined() ? ensureCpuInt32(masks.spec_cap)
                                                    : torch::full({B}, batch.propose_step, torch::kInt32);
        } else {
            req.has_allow_mask = false;
            req.spec_cap       = torch::full({B}, batch.propose_step, torch::kInt32);
        }
    }
    return req;
}

absl::StatusOr<TpuGraph1Handle>
TpuWireCodec::decodeGraph1Ack(int64_t             rpc_handle,
                              int64_t             device_hidden_handle,
                              int64_t             device_logits_handle,
                              const StepSyncInfo& sync) {
    if (rpc_handle < 0 && !sync.all_idle && !sync.drain_first) {
        return absl::InternalError("TpuWireCodec: invalid Graph1 rpc_handle < 0");
    }
    TpuGraph1Handle handle;
    handle.sync                 = sync;
    handle.rpc_handle           = rpc_handle;
    handle.device_hidden_handle = device_hidden_handle;
    handle.device_logits_handle = device_logits_handle;
    return handle;
}

absl::StatusOr<TpuGraph2Handle> TpuWireCodec::decodeGraph2Ack(int64_t rpc_handle) {
    if (rpc_handle < 0) {
        return absl::InternalError("TpuWireCodec: invalid Graph2 rpc_handle < 0");
    }
    TpuGraph2Handle handle;
    handle.rpc_handle = rpc_handle;
    return handle;
}

absl::StatusOr<TpuStepResult>
TpuWireCodec::decodeStepResult(const TpuWireStepResponse& resp,
                               bool                       expected_is_spec,
                               uint64_t                   fallback_step_id,
                               bool                       allow_empty) {
    if (resp.error.has_value() && !resp.error->empty()) {
        return absl::InternalError("TPU worker RPC error: " + *resp.error);
    }

    TpuStepResult out;
    out.step_id = resp.step_id != 0 ? resp.step_id : fallback_step_id;
    out.is_spec = expected_is_spec || resp.is_spec;
    out.sync    = resp.sync;
    if (resp.sync.drain_first) {
        return out;  // coordinator asked to drain first; caller drains and resubmits.
    }

    torch::Tensor tokens_raw = resp.accepted_tokens.defined() ? resp.accepted_tokens : resp.sampled_tokens;
    if (allow_empty && (!tokens_raw.defined() || tokens_raw.numel() == 0)) {
        return out;  // noop DP row: 0-row slice, nothing to commit.
    }
    if (!tokens_raw.defined()) {
        return absl::InvalidArgumentError("TPU worker response missing accepted_tokens / sampled_tokens");
    }
    torch::Tensor tokens_cpu = ensureCpuInt32(tokens_raw);
    if (tokens_cpu.dim() == 1) {
        tokens_cpu = tokens_cpu.unsqueeze(1);
    }
    if (tokens_cpu.dim() != 2 || tokens_cpu.size(0) <= 0 || tokens_cpu.size(1) <= 0) {
        return absl::InvalidArgumentError("TPU worker accepted_tokens must be 2-D [B, >=1]");
    }
    out.accepted_tokens = std::move(tokens_cpu);

    const int64_t B = out.accepted_tokens.size(0);
    if (resp.accept_len.defined()) {
        torch::Tensor len_cpu = ensureCpuInt32(resp.accept_len).reshape({-1});
        if (len_cpu.numel() != B) {
            return absl::InvalidArgumentError("TPU worker accept_len length mismatch against batch size");
        }
        out.accept_len = std::move(len_cpu);
    } else if (!out.is_spec) {
        out.accept_len = torch::ones({B}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
    } else {
        return absl::InvalidArgumentError("TPU Graph2 speculative response missing accept_len");
    }

    if (resp.next_draft_tokens.defined()) {
        torch::Tensor draft_cpu = ensureCpuInt32(resp.next_draft_tokens);
        if (draft_cpu.dim() == 1 && draft_cpu.numel() % B == 0) {
            draft_cpu = draft_cpu.reshape({B, draft_cpu.numel() / B});
        }
        if (draft_cpu.dim() != 2 || draft_cpu.size(0) != B) {
            return absl::InvalidArgumentError("TPU worker next_draft_tokens batch dimension mismatch");
        }
        out.next_draft_tokens = std::move(draft_cpu);
    }

    if (resp.accepted_logprobs.defined()) {
        out.accepted_logprobs = ensureCpuFloat32(resp.accepted_logprobs);
    }
    if (resp.host_logits.defined()) {
        out.host_logits = ensureCpuTensor(resp.host_logits);
    }
    if (resp.host_hidden_states.defined()) {
        out.host_hidden_states = ensureCpuTensor(resp.host_hidden_states);
    }

    if (!resp.stream_errors.empty()) {
        out.stream_errors.resize(resp.stream_errors.size());
        for (size_t i = 0; i < resp.stream_errors.size(); ++i) {
            if (resp.stream_errors[i].has_value()) {
                out.stream_errors[i] = ErrorInfo(resp.stream_errors[i]->code, resp.stream_errors[i]->message);
            }
        }
    }

    return out;
}

TpuWorkerBridge::TpuWorkerBridge(std::shared_ptr<ITpuWorkerTransport> transport):
    transport_(std::move(transport)),
    capabilities_(transport_ ? transport_->capabilities() : TpuWorkerCapabilities{}) {}

TpuWorkerBridge::TpuWorkerBridge(std::shared_ptr<ITpuWorkerTransport> transport, TpuWorkerCapabilities caps_override):
    transport_(std::move(transport)), capabilities_(caps_override) {}

TpuWorkerBridge::TpuWorkerBridge(pybind11::object py_model):
    transport_(makePyTpuWorkerTransport(std::move(py_model))),
    capabilities_(transport_->capabilities()) {}

TpuWorkerCapabilities TpuWorkerBridge::capabilities() const {
    return capabilities_;
}

void TpuWorkerBridge::recordHandleStep(int64_t rpc_handle, uint64_t step_id) {
    std::lock_guard<std::mutex> lock(step_map_mutex_);
    handle_step_ids_[rpc_handle] = step_id;
}

uint64_t TpuWorkerBridge::consumeHandleStep(int64_t rpc_handle) {
    std::lock_guard<std::mutex> lock(step_map_mutex_);
    auto                        it = handle_step_ids_.find(rpc_handle);
    if (it == handle_step_ids_.end()) {
        return 0;
    }
    const uint64_t step_id = it->second;
    handle_step_ids_.erase(it);
    return step_id;
}

absl::StatusOr<TpuGraph1Handle> TpuWorkerBridge::submitGraph1(const TpuStepBatch& batch) {
    if (!transport_) {
        return absl::FailedPreconditionError("TpuWorkerBridge has null transport");
    }
    auto req_or = TpuWireCodec::encodeGraph1Request(
        batch, capabilities_.effectiveMaxInFlight(), capabilities_.needs_dp_step_sync);
    if (!req_or.ok()) {
        return req_or.status();
    }
    auto hdl_or = transport_->submitGraph1(req_or.value());
    if (!hdl_or.ok()) {
        return hdl_or.status();
    }
    hdl_or->is_noop = batch.is_dp_noop_step;
    if (!hdl_or->valid()) {
        // all_idle / drain_first acks carry no worker handle (nothing was submitted).
        if (capabilities_.needs_dp_step_sync && (hdl_or->sync.all_idle || hdl_or->sync.drain_first)) {
            return hdl_or;
        }
        return absl::InternalError("TpuWorkerBridge: submitGraph1 returned invalid handle");
    }
    recordHandleStep(hdl_or->rpc_handle, batch.step_id);
    return hdl_or;
}

absl::StatusOr<TpuStepResult> TpuWorkerBridge::fetchNormal(const TpuGraph1Handle& handle, int64_t timeout_ms) {
    if (!transport_) {
        return absl::FailedPreconditionError("TpuWorkerBridge has null transport");
    }
    if (!handle.valid()) {
        return absl::InvalidArgumentError("TpuWorkerBridge::fetchNormal: invalid Graph1 handle");
    }
    const uint64_t step_id = consumeHandleStep(handle.rpc_handle);
    auto           resp_or = transport_->fetchNormal(handle, timeout_ms);
    if (!resp_or.ok()) {
        return resp_or.status();
    }
    return TpuWireCodec::decodeStepResult(
        resp_or.value(), /*expected_is_spec=*/false, step_id, /*allow_empty=*/handle.is_noop);
}

absl::StatusOr<TpuGraph2Handle>
TpuWorkerBridge::submitGraph2(const TpuStepBatch& batch, const TpuGraph1Handle& g1, const TpuXgrammarMasks& masks) {
    if (!transport_) {
        return absl::FailedPreconditionError("TpuWorkerBridge has null transport");
    }
    consumeHandleStep(g1.rpc_handle);
    auto req_or = TpuWireCodec::encodeGraph2Request(batch, g1, masks, capabilities_.needs_dp_step_sync);
    if (!req_or.ok()) {
        return req_or.status();
    }
    auto hdl_or = transport_->submitGraph2(req_or.value());
    if (!hdl_or.ok()) {
        return hdl_or.status();
    }
    if (!hdl_or->valid()) {
        return absl::InternalError("TpuWorkerBridge: submitGraph2 returned invalid handle");
    }
    hdl_or->is_noop = batch.is_dp_noop_step;
    recordHandleStep(hdl_or->rpc_handle, batch.step_id);
    return hdl_or;
}

absl::StatusOr<TpuStepResult> TpuWorkerBridge::fetchGraph2(const TpuGraph2Handle& handle, int64_t timeout_ms) {
    if (!transport_) {
        return absl::FailedPreconditionError("TpuWorkerBridge has null transport");
    }
    if (!handle.valid()) {
        return absl::InvalidArgumentError("TpuWorkerBridge::fetchGraph2: invalid Graph2 handle");
    }
    const uint64_t step_id = consumeHandleStep(handle.rpc_handle);
    auto           resp_or = transport_->fetchGraph2(handle, timeout_ms);
    if (!resp_or.ok()) {
        return resp_or.status();
    }
    return TpuWireCodec::decodeStepResult(
        resp_or.value(), /*expected_is_spec=*/true, step_id, /*allow_empty=*/handle.is_noop);
}

absl::StatusOr<TpuStepResult> TpuWorkerBridge::runSyncFallback(const TpuStepBatch&     batch,
                                                               const TpuXgrammarMasks& masks) {
    if (!transport_) {
        return absl::FailedPreconditionError("TpuWorkerBridge has null transport");
    }
    auto req_or = TpuWireCodec::encodeSyncFallbackRequest(batch, masks, capabilities_.needs_dp_step_sync);
    if (!req_or.ok()) {
        return req_or.status();
    }
    const bool is_spec = req_or->is_spec;
    auto       resp_or = transport_->runSyncFallback(req_or.value());
    if (!resp_or.ok()) {
        return resp_or.status();
    }
    return TpuWireCodec::decodeStepResult(resp_or.value(), is_spec, batch.step_id);
}

absl::Status TpuWorkerBridge::reset() {
    {
        std::lock_guard<std::mutex> lock(step_map_mutex_);
        handle_step_ids_.clear();
    }
    if (!transport_) {
        return absl::OkStatus();
    }
    return transport_->reset();
}

}  // namespace tpu
}  // namespace rtp_llm
