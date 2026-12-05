#include "rtp_llm/cpp/normal_engine/tpu/TpuStreamCommitter.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace rtp_llm {
namespace tpu {
namespace {

inline torch::TensorOptions cpuInt32Options() {
    return torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
}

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

torch::Tensor ensureCpuTensor(const torch::Tensor& tensor) {
    if (!tensor.defined()) {
        return torch::Tensor();
    }
    torch::Tensor cpu = tensor.device().is_cpu() ? tensor : tensor.to(torch::kCPU);
    return cpu.contiguous();
}

bool isStreamTerminal(const GenerateStreamPtr& stream) {
    return !stream || stream->isFinished() || stream->hasError() || !stream->isActive();
}

std::optional<ErrorInfo> findStreamError(size_t                  idx,
                                         const TpuStepResult&    result,
                                         const TpuXgrammarMasks& masks) {
    if (idx < masks.processor_errors.size() && masks.processor_errors[idx].has_value()
        && masks.processor_errors[idx]->hasError()) {
        return masks.processor_errors[idx];
    }
    if (idx < result.stream_errors.size() && result.stream_errors[idx].has_value()
        && result.stream_errors[idx]->hasError()) {
        return result.stream_errors[idx];
    }
    return std::nullopt;
}

// Chunked prefill, non-final chunk: advance the chunk window without emitting a token. The stream's
// update() advances the chunk and returns before touching `new_tokens` for middle chunks.
void commitMiddleChunk(const GenerateStreamPtr& stream) {
    StreamUpdateInfo update_info{
        /*new_tokens=*/torch::empty({1, 0}, cpuInt32Options()),
        /*num_new_tokens=*/0,
        /*hidden_states=*/torch::Tensor(),
        /*logits=*/torch::Tensor(),
        /*softmax_probs=*/torch::Tensor(),
        /*cum_log_probs=*/torch::Tensor(),
        /*all_probs=*/torch::Tensor(),
        /*loss=*/torch::Tensor(),
        /*src_batch_indices=*/torch::Tensor(),
        /*all_hidden_states=*/torch::Tensor(),
        /*update_remote_generate=*/true,
        /*force_update_info=*/false,
        /*prompt_logits=*/std::nullopt,
        /*error_info=*/std::nullopt,
        /*generation_prefill_cuda_graph_status=*/GenerationPrefillCudaGraphStatus::NOT_REQUESTED,
        /*custom_output=*/torch::Tensor(),
        /*token_logprobs=*/torch::Tensor(),
        /*top_logprob_token_ids=*/torch::Tensor(),
        /*top_logprobs=*/torch::Tensor(),
        /*logprobs_offset=*/0,
        /*kv_ready_token_count=*/-1};
    stream->update(update_info);
}

void ensureSpecBufferCapacity(const GenerateStreamPtr& stream, int64_t draft_count) {
    auto sp_buf = stream->getSPOutputBuffer();
    if (!sp_buf) {
        sp_buf = std::make_shared<SpeculativeExecutorStreamOutput>();
        stream->setSPOutputBuffer(sp_buf);
    }
    const int64_t required_slots = draft_count + 1;
    if (!sp_buf->tokens.defined() || sp_buf->tokens.numel() < required_slots || !sp_buf->tokens.device().is_cpu()
        || sp_buf->tokens.scalar_type() != torch::kInt32) {
        sp_buf->tokens = torch::zeros({1, required_slots}, cpuInt32Options());
    }
    if (draft_count > 0) {
        sp_buf->propose_step = static_cast<size_t>(draft_count);
    }
}

torch::Tensor sliceHostRow(const torch::Tensor& tensor, int64_t row_idx, int64_t expected_batch_size) {
    if (!tensor.defined() || tensor.dim() < 2 || tensor.size(0) != expected_batch_size) {
        return torch::Tensor();
    }
    return tensor.narrow(0, row_idx, 1).contiguous().clone();
}

}  // namespace

void TpuStreamCommitter::beginAsyncBookkeeping(const TpuStepBatch& batch) {
    for (const auto& slice : batch.streams) {
        if (slice.stream) {
            slice.stream->incPendingAsyncBookkeeping();
        }
    }
}

void TpuStreamCommitter::endAsyncBookkeeping(const TpuStepBatch& batch) {
    for (const auto& slice : batch.streams) {
        if (slice.stream) {
            slice.stream->decPendingAsyncBookkeepingAndMaybeRelease();
        }
    }
}

void TpuStreamCommitter::abortBatch(const TpuStepBatch& batch, const ErrorInfo& error) {
    const ErrorCode   code = error.hasError() ? error.code() : ErrorCode::EXECUTION_EXCEPTION;
    const std::string msg  = error.hasError() ? error.ToString() : std::string("TPU async batch aborted");
    for (const auto& slice : batch.streams) {
        if (isStreamTerminal(slice.stream)) {
            continue;
        }
        slice.stream->reportError(code, msg);
    }
}

absl::Status TpuStreamCommitter::commit(const TpuStepBatch&     batch,
                                        const TpuStepResult&    result,
                                        const TpuXgrammarMasks& masks) {
    if (batch.empty()) {
        return absl::OkStatus();
    }

    const size_t  B     = batch.batchSize();
    const int64_t B_i64 = static_cast<int64_t>(B);

    // If every active stream already carries an explicit processor or worker error,
    // propagate those errors directly even when result tensors were not materialized.
    if (!result.accepted_tokens.defined()) {
        bool all_terminal_or_errored = true;
        for (size_t i = 0; i < B; ++i) {
            const auto& stream = batch.streams[i].stream;
            if (isStreamTerminal(stream)) {
                continue;
            }
            if (auto err = findStreamError(i, result, masks); err.has_value()) {
                stream->reportError(err->code(), err->ToString());
            } else if (batch.streams[i].is_middle_chunk) {
                commitMiddleChunk(stream);  // needs no sampled token
            } else {
                all_terminal_or_errored = false;
            }
        }
        return all_terminal_or_errored
                   ? absl::OkStatus()
                   : absl::InvalidArgumentError("TpuStreamCommitter::commit: result.accepted_tokens is undefined");
    }

    torch::Tensor accepted_cpu = ensureCpuInt32(result.accepted_tokens);
    if (accepted_cpu.dim() == 1) {
        accepted_cpu = accepted_cpu.unsqueeze(1);
    }
    if (accepted_cpu.dim() != 2 || accepted_cpu.size(0) != B_i64 || accepted_cpu.size(1) < 1) {
        return absl::InvalidArgumentError("TpuStreamCommitter::commit: accepted_tokens shape mismatch");
    }

    const bool    is_spec_step = (batch.mode == TpuStepMode::SPEC_2GRAPH) || result.is_spec;
    torch::Tensor accept_len_cpu;
    if (result.accept_len.defined()) {
        accept_len_cpu = ensureCpuInt32(result.accept_len).reshape({-1});
        if (accept_len_cpu.numel() != B_i64) {
            return absl::InvalidArgumentError("TpuStreamCommitter::commit: accept_len size mismatch");
        }
    } else if (is_spec_step) {
        bool all_handled = true;
        for (size_t i = 0; i < B; ++i) {
            const auto& stream = batch.streams[i].stream;
            if (isStreamTerminal(stream)) {
                continue;
            }
            if (auto err = findStreamError(i, result, masks); err.has_value()) {
                stream->reportError(err->code(), err->ToString());
            } else {
                all_handled = false;
            }
        }
        return all_handled ? absl::OkStatus()
                           : absl::InvalidArgumentError("TpuStreamCommitter::commit: speculative step requires accept_len");
    }

    torch::Tensor next_draft_cpu;
    if (result.next_draft_tokens.defined()) {
        next_draft_cpu = ensureCpuInt32(result.next_draft_tokens);
        if (next_draft_cpu.dim() == 1 && (next_draft_cpu.numel() % B_i64) == 0) {
            next_draft_cpu = next_draft_cpu.reshape({B_i64, next_draft_cpu.numel() / B_i64});
        }
        if (next_draft_cpu.dim() != 2 || next_draft_cpu.size(0) != B_i64) {
            return absl::InvalidArgumentError("TpuStreamCommitter::commit: next_draft_tokens shape mismatch");
        }
    }

    const torch::Tensor host_logits_cpu = ensureCpuTensor(result.host_logits);
    const torch::Tensor host_hidden_cpu = ensureCpuTensor(result.host_hidden_states);
    const int32_t*      accept_len_ptr  = accept_len_cpu.defined() ? accept_len_cpu.data_ptr<int32_t>() : nullptr;

    for (size_t i = 0; i < B; ++i) {
        const auto& slice  = batch.streams[i];
        const auto& stream = slice.stream;

        // Gate R1: never mutate terminal, errored, or already finished streams.
        if (isStreamTerminal(stream)) {
            continue;
        }

        if (auto err = findStreamError(i, result, masks); err.has_value()) {
            stream->reportError(err->code(), err->ToString());
            continue;
        }

        if (slice.is_middle_chunk) {
            commitMiddleChunk(stream);
            continue;
        }

        const int64_t row_idx      = static_cast<int64_t>(i);
        const bool    dispatch_spec = is_spec_step && !slice.is_context && (slice.propose_step > 0 || batch.propose_step > 0 || result.is_spec);

        if (dispatch_spec) {
            const int32_t acc_len = accept_len_ptr != nullptr ? accept_len_ptr[i] : 1;
            if (acc_len < 1 || static_cast<int64_t>(acc_len) > accepted_cpu.size(1)) {
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION,
                                    "TpuStreamCommitter: invalid speculative accept_len=" + std::to_string(acc_len));
                continue;
            }

            torch::Tensor new_tokens = accepted_cpu.narrow(0, row_idx, 1).narrow(1, 0, acc_len).contiguous().clone();
            torch::Tensor draft_tokens;
            if (next_draft_cpu.defined() && next_draft_cpu.size(1) > 0) {
                draft_tokens = next_draft_cpu.narrow(0, row_idx, 1).reshape({next_draft_cpu.size(1)}).contiguous().clone();
            }

            const int64_t draft_count = draft_tokens.defined() ? draft_tokens.numel() : 0;
            ensureSpecBufferCapacity(stream, draft_count);

            const int32_t propose_step = slice.propose_step > 0 ? slice.propose_step : batch.propose_step;
            const int32_t accepted_draft_tokens = std::max<int32_t>(0, acc_len - 1);
            const int32_t kv_ready_tokens       = std::max<int32_t>(0, stream->seqLength() + acc_len - 1);

            StreamSpecUpdateInfo spec_info{
                /*new_tokens=*/std::move(new_tokens),
                /*num_new_tokens=*/acc_len,
                /*draft_tokens=*/std::move(draft_tokens),
                /*draft_hidden_states=*/torch::Tensor(),
                /*draft_token_probs=*/torch::Tensor(),
                /*draft_token_gpu=*/torch::Tensor(),
                /*update_remote_generate=*/true,
                /*force_update_info=*/false,
                /*error_info=*/std::nullopt,
                /*speculative_propose_step=*/propose_step,
                /*accepted_draft_tokens=*/accepted_draft_tokens,
                /*token_logprobs=*/torch::Tensor(),
                /*top_logprob_token_ids=*/torch::Tensor(),
                /*top_logprobs=*/torch::Tensor(),
                /*logprobs_offset=*/0,
                /*kv_ready_token_count=*/kv_ready_tokens};
            stream->specUpdate(spec_info);
            continue;
        }

        torch::Tensor new_token = accepted_cpu.narrow(0, row_idx, 1).narrow(1, 0, 1).contiguous().clone();
        torch::Tensor stream_hidden =
            (stream->generateConfig() && stream->generateConfig()->return_hidden_states)
                ? sliceHostRow(host_hidden_cpu, row_idx, B_i64)
                : torch::Tensor();
        torch::Tensor stream_logits =
            stream->returnLogits() ? sliceHostRow(host_logits_cpu, row_idx, B_i64) : torch::Tensor();
        torch::Tensor stream_all_hidden =
            stream->needReturnHiddenStates() ? sliceHostRow(host_hidden_cpu, row_idx, B_i64) : torch::Tensor();

        StreamUpdateInfo update_info{
            /*new_tokens=*/std::move(new_token),
            /*num_new_tokens=*/1,
            /*hidden_states=*/std::move(stream_hidden),
            /*logits=*/std::move(stream_logits),
            /*softmax_probs=*/torch::Tensor(),
            /*cum_log_probs=*/torch::Tensor(),
            /*all_probs=*/torch::Tensor(),
            /*loss=*/torch::Tensor(),
            /*src_batch_indices=*/torch::Tensor(),
            /*all_hidden_states=*/std::move(stream_all_hidden),
            /*update_remote_generate=*/true,
            /*force_update_info=*/false,
            /*prompt_logits=*/std::nullopt,
            /*error_info=*/std::nullopt,
            /*generation_prefill_cuda_graph_status=*/GenerationPrefillCudaGraphStatus::NOT_REQUESTED,
            /*custom_output=*/torch::Tensor(),
            /*token_logprobs=*/torch::Tensor(),
            /*top_logprob_token_ids=*/torch::Tensor(),
            /*top_logprobs=*/torch::Tensor(),
            /*logprobs_offset=*/0,
            /*kv_ready_token_count=*/stream->seqLength()};
        stream->update(update_info);
    }

    return absl::OkStatus();
}

}  // namespace tpu
}  // namespace rtp_llm
