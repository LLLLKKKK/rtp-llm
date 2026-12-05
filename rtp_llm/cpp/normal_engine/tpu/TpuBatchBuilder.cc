#include "rtp_llm/cpp/normal_engine/tpu/TpuBatchBuilder.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "absl/status/status.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateConfig.h"
#include "rtp_llm/cpp/models/logits_processor/BaseLogitsProcessor.h"

namespace rtp_llm {
namespace tpu {
namespace {

inline torch::TensorOptions cpuInt32Options() {
    return torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
}

inline torch::Tensor toCpuInt32Contiguous(const torch::Tensor& tensor) {
    if (!tensor.defined()) {
        return torch::Tensor();
    }
    torch::Tensor cpu = tensor.device().is_cpu() ? tensor : tensor.to(torch::kCPU);
    if (cpu.scalar_type() != torch::kInt32) {
        cpu = cpu.to(torch::kInt32);
    }
    return cpu.contiguous();
}

// Inspects GenerateConfig and stream flags that require full host materialization
// or beam/multi-seq expansion not handled by the 2-Graph TPU fast path.
std::string detectStreamFallbackReason(const GenerateStreamPtr& stream) {
    if (stream->hasNumBeams()) {
        return "beam_search_num_beams_gt_1";
    }
    if (stream->maxBatchSize() > 1) {
        return "multi_seq_max_batch_size_gt_1";
    }
    if (stream->getReturnAllProbs() != ReturnAllProbsMode::NONE) {
        return "return_all_probs_requested";
    }
    if (stream->returnLogits() || stream->returnPromptLogits()) {
        return "return_logits_requested";
    }
    if (stream->calculateLoss()) {
        return "calculate_loss_requested";
    }
    const auto& cfg = stream->generateConfig();
    if (stream->needReturnHiddenStates() || (cfg && (cfg->return_hidden_states || cfg->return_all_hidden_states))) {
        return "return_hidden_states_requested";
    }
    return {};
}

// Extracts speculative target anchor + draft tokens onto CPU without touching GPU state.
// Expects sp_output_buffer_->tokens shaped [1, P+1] (anchor + P drafts) or fallback [P].
bool extractSpecTokens(const GenerateStreamPtr& stream,
                       bool                     is_context,
                       std::vector<int32_t>&    exec_tokens_out,
                       std::vector<int32_t>&    draft_tokens_out,
                       int32_t&                 propose_step_out) {
    propose_step_out = 0;
    draft_tokens_out.clear();
    if (is_context || stream->disableSpRun()) {
        return false;
    }
    auto sp_buf = stream->getSPOutputBuffer();
    if (!sp_buf || sp_buf->propose_step == 0 || !sp_buf->tokens.defined()) {
        return false;
    }
    const int32_t p_step = static_cast<int32_t>(sp_buf->propose_step);
    torch::Tensor flat   = toCpuInt32Contiguous(sp_buf->tokens).reshape({-1});
    if (flat.numel() < p_step) {
        return false;
    }
    const int32_t* ptr = flat.data_ptr<int32_t>();
    exec_tokens_out.clear();
    draft_tokens_out.resize(static_cast<size_t>(p_step));

    if (flat.numel() >= static_cast<int64_t>(p_step) + 1) {
        exec_tokens_out.reserve(static_cast<size_t>(p_step) + 1);
        exec_tokens_out.push_back(ptr[0]);
        for (int32_t j = 0; j < p_step; ++j) {
            exec_tokens_out.push_back(ptr[1 + j]);
            draft_tokens_out[static_cast<size_t>(j)] = ptr[1 + j];
        }
    } else {
        auto anchor_vec = stream->currentExecuteTokens(0);
        if (anchor_vec.empty()) {
            return false;
        }
        exec_tokens_out.reserve(static_cast<size_t>(p_step) + 1);
        exec_tokens_out.push_back(static_cast<int32_t>(anchor_vec.back()));
        for (int32_t j = 0; j < p_step; ++j) {
            exec_tokens_out.push_back(ptr[j]);
            draft_tokens_out[static_cast<size_t>(j)] = ptr[j];
        }
    }
    propose_step_out = p_step;
    return true;
}

uint32_t resolveSeed(const std::shared_ptr<GenerateConfig>& cfg, uint64_t step_id, int64_t stream_id, size_t row) {
    if (cfg && cfg->random_seed.has_value()) {
        return static_cast<uint32_t>(cfg->random_seed.value());
    }
    uint64_t mix = (step_id + 1ULL) * 0x9e3779b97f4a7c15ULL;
    mix ^= static_cast<uint64_t>(stream_id) * 0xbf58476d1ce4e5b9ULL;
    mix ^= static_cast<uint64_t>(row + 1) * 0x94d049bb133111ebULL;
    return static_cast<uint32_t>(mix ^ (mix >> 32));
}

}  // namespace

TpuBatchBuilder::TpuBatchBuilder(TpuBatchBuilderConfig config): config_(std::move(config)) {}

void TpuBatchBuilder::releaseSlot(int64_t stream_id) {
    std::lock_guard<std::mutex> lock(slot_mutex_);
    auto                        it = stream_slots_.find(stream_id);
    if (it == stream_slots_.end()) {
        return;
    }
    const int32_t slot = it->second;
    if (slot >= 0 && static_cast<size_t>(slot) < slot_in_use_.size()) {
        slot_in_use_[static_cast<size_t>(slot)] = false;
    }
    stream_slots_.erase(it);
}

void TpuBatchBuilder::resetSlots() {
    std::lock_guard<std::mutex> lock(slot_mutex_);
    stream_slots_.clear();
    slot_in_use_.clear();
}

size_t TpuBatchBuilder::activeSlotCount() const {
    std::lock_guard<std::mutex> lock(slot_mutex_);
    return stream_slots_.size();
}

void TpuBatchBuilder::reclaimFinishedSlotsLocked(const ScheduleOutput& schedule_output, int32_t capacity) {
    const size_t target_cap = capacity > 0 ? static_cast<size_t>(capacity) : 0U;
    if (slot_in_use_.size() != target_cap) {
        // Capacity changed or dropped to 0: drop stale mappings cleanly.
        slot_in_use_.assign(target_cap, false);
        for (auto it = stream_slots_.begin(); it != stream_slots_.end();) {
            if (it->second < 0 || static_cast<size_t>(it->second) >= target_cap) {
                it = stream_slots_.erase(it);
            } else {
                slot_in_use_[static_cast<size_t>(it->second)] = true;
                ++it;
            }
        }
    }

    for (const int64_t finished_id : schedule_output.finished_request_ids) {
        auto it = stream_slots_.find(finished_id);
        if (it == stream_slots_.end()) {
            continue;
        }
        const int32_t slot = it->second;
        if (slot >= 0 && static_cast<size_t>(slot) < slot_in_use_.size()) {
            slot_in_use_[static_cast<size_t>(slot)] = false;
        }
        stream_slots_.erase(it);
    }
}

int32_t TpuBatchBuilder::assignSlotLocked(int64_t                                  stream_id,
                                          int32_t                                  capacity,
                                          const std::unordered_map<int64_t, bool>& active_ids) {
    if (capacity <= 0 || static_cast<size_t>(capacity) > slot_in_use_.size()) {
        return -1;
    }

    auto existing = stream_slots_.find(stream_id);
    if (existing != stream_slots_.end()) {
        if (existing->second >= 0 && existing->second < capacity) {
            return existing->second;
        }
        if (existing->second >= 0 && static_cast<size_t>(existing->second) < slot_in_use_.size()) {
            slot_in_use_[static_cast<size_t>(existing->second)] = false;
        }
        stream_slots_.erase(existing);
    }

    auto find_free_slot = [this, capacity]() -> int32_t {
        for (int32_t s = 0; s < capacity; ++s) {
            if (!slot_in_use_[static_cast<size_t>(s)]) {
                return s;
            }
        }
        return -1;
    };

    int32_t free_slot = find_free_slot();
    if (free_slot < 0) {
        // Evict slots belonging to streams no longer scheduled if finished_request_ids missed any.
        for (auto it = stream_slots_.begin(); it != stream_slots_.end();) {
            if (active_ids.find(it->first) == active_ids.end()) {
                if (it->second >= 0 && static_cast<size_t>(it->second) < slot_in_use_.size()) {
                    slot_in_use_[static_cast<size_t>(it->second)] = false;
                }
                it = stream_slots_.erase(it);
            } else {
                ++it;
            }
        }
        free_slot = find_free_slot();
    }

    if (free_slot < 0) {
        return -1;
    }
    slot_in_use_[static_cast<size_t>(free_slot)] = true;
    stream_slots_[stream_id]                     = free_slot;
    return free_slot;
}

std::vector<int32_t> TpuBatchBuilder::extractBlockTable(const GenerateStreamPtr& stream) const {
    if (!stream || stream->curBlocksNum() == 0) {
        return {};
    }
    const auto& kv_cache = stream->kvCache();
    if (kv_cache.batchSize() <= 0) {
        return {};
    }
    const auto& res = kv_cache.cacheResource(0);
    if (res.groupNums() <= 0) {
        return {};
    }
    const auto tags = res.groupTags();
    if (tags.empty()) {
        return {};
    }
    std::string chosen_tag = tags.front();
    if (std::find(tags.begin(), tags.end(), config_.primary_kv_tag) != tags.end()) {
        chosen_tag = config_.primary_kv_tag;
    }
    const auto& blocks = res.kernelBlocks(chosen_tag);
    return std::vector<int32_t>(blocks.begin(), blocks.end());
}

absl::StatusOr<TpuStepBatch>
TpuBatchBuilder::build(const ScheduleOutput& schedule_output, const TpuWorkerCapabilities& caps, uint64_t step_id) {
    TpuStepBatch batch;
    batch.step_id    = step_id;
    batch.vocab_size = caps.vocab_size;

    // Per-process request slot budget: local slots are [0, slot_capacity); the DP host coordinator
    // offsets them into the global slot space.
    int32_t slot_capacity = caps.future_map_capacity;
    if (caps.max_seqs_per_rank > 0 && caps.future_map_capacity > 0) {
        slot_capacity = std::min<int32_t>(caps.max_seqs_per_rank, caps.future_map_capacity);
    }

    const size_t B_sched = schedule_output.streams.size();
    if (B_sched == 0) {
        batch.mode = TpuStepMode::NORMAL_DECODE;
        std::lock_guard<std::mutex> lock(slot_mutex_);
        reclaimFinishedSlotsLocked(schedule_output, slot_capacity);
        return batch;
    }

    // ScheduleOutput::streams is a std::list; materialize once for O(1) indexed access.
    std::vector<GenerateStreamPtr> streams_vec;
    streams_vec.reserve(B_sched);
    bool has_real_stream = false;
    for (const auto& stream : schedule_output.streams) {
        if (!stream) {
            return absl::InvalidArgumentError("TpuBatchBuilder: ScheduleOutput contains null stream");
        }
        if (!stream->isFakeStream()) {
            has_real_stream = true;
        }
        streams_vec.push_back(stream);
    }

    if (caps.needs_dp_step_sync) {
        // DP lockstep: fake/min streams exist only to keep every DP process entering the step. They
        // never become worker rows; a fake-only schedule becomes a noop step.
        streams_vec.erase(std::remove_if(streams_vec.begin(),
                                         streams_vec.end(),
                                         [](const GenerateStreamPtr& s) { return s->isFakeStream(); }),
                          streams_vec.end());
        if (!has_real_stream) {
            batch.mode            = TpuStepMode::NORMAL_DECODE;
            batch.is_dp_noop_step = true;
            std::lock_guard<std::mutex> lock(slot_mutex_);
            reclaimFinishedSlotsLocked(schedule_output, slot_capacity);
            return batch;
        }
    }
    const size_t B = streams_vec.size();

    std::unordered_map<int64_t, bool> active_ids;
    active_ids.reserve(B);
    for (const auto& stream : streams_vec) {
        active_ids[stream->streamId()] = true;
    }

    std::vector<int32_t> assigned_slots(B, -1);
    {
        std::lock_guard<std::mutex> lock(slot_mutex_);
        reclaimFinishedSlotsLocked(schedule_output, slot_capacity);
        for (size_t row = 0; row < B; ++row) {
            assigned_slots[row] = assignSlotLocked(streams_vec[row]->streamId(), slot_capacity, active_ids);
        }
    }

    batch.streams.reserve(B);
    batch.sampling.do_sample.reserve(B);
    batch.sampling.temperature.reserve(B);
    batch.sampling.top_k.reserve(B);
    batch.sampling.top_p.reserve(B);
    batch.sampling.prng_seed.reserve(B);
    batch.sampling.force_accept.reserve(B);

    bool        has_context             = false;
    bool        has_decode              = false;
    bool        has_spec                = false;
    bool        all_decode_have_spec    = true;
    bool        uniform_propose_step    = true;
    int32_t     common_propose_step     = 0;
    bool        has_fallback_feature    = false;
    std::string fallback_reason;
    bool        has_unsupported_proc    = false;
    bool        has_stateful_mask_proc  = false;
    std::string unsupported_proc_reason;
    bool        has_unassigned_slot     = false;
    size_t      max_blocks              = 0;
    int64_t     total_tokens            = 0;
    int32_t     inferred_vocab_size     = caps.vocab_size;

    std::vector<std::vector<int32_t>> per_stream_tokens;
    per_stream_tokens.reserve(B);

    for (size_t packed_row = 0; packed_row < B; ++packed_row) {
        const auto& stream = streams_vec[packed_row];

        if (inferred_vocab_size <= 0) {
            const int64_t stream_vocab =
                stream->outputVocabSize() > 0 ? static_cast<int64_t>(stream->outputVocabSize()) : stream->vocabSize();
            if (stream_vocab > 0) {
                inferred_vocab_size = static_cast<int32_t>(stream_vocab);
            }
        }

        if (!has_fallback_feature) {
            std::string reason = detectStreamFallbackReason(stream);
            if (!reason.empty()) {
                has_fallback_feature = true;
                fallback_reason      = std::move(reason);
            }
        }

        TpuStreamSlice slice;
        slice.stream       = stream;
        slice.stream_id    = stream->streamId();
        slice.request_slot = assigned_slots[packed_row];
        if (slice.request_slot < 0) {
            has_unassigned_slot = true;
        }
        slice.is_context = stream->isContextStream();
        // Chunked prefill: a non-final chunk yields no token (evaluated at build time, since the
        // chunk advances when the round is committed).
        slice.is_middle_chunk = slice.is_context && stream->isMiddleChunk();
        if (slice.is_context) {
            has_context = true;
        } else {
            has_decode = true;
        }

        std::vector<int32_t> exec_tokens;
        int32_t              p_step = 0;
        const bool is_spec = extractSpecTokens(stream, slice.is_context, exec_tokens, slice.draft_tokens, p_step);
        if (is_spec) {
            has_spec         = true;
            slice.propose_step = p_step;
            if (common_propose_step == 0) {
                common_propose_step = p_step;
            } else if (common_propose_step != p_step) {
                uniform_propose_step = false;
            }
        } else {
            if (!slice.is_context) {
                all_decode_have_spec = false;
            }
            auto raw_tokens = stream->currentExecuteTokens(0);
            if (raw_tokens.empty()) {
                return absl::InvalidArgumentError(
                    "TpuBatchBuilder: stream has no execute tokens, stream_id=" + std::to_string(slice.stream_id));
            }
            exec_tokens.reserve(raw_tokens.size());
            for (const int tok : raw_tokens) {
                exec_tokens.push_back(static_cast<int32_t>(tok));
            }
        }

        slice.seq_len = slice.is_context ? stream->prefixLength() : std::max(0, stream->seqLength() - 1);
        slice.q_len   = static_cast<int32_t>(exec_tokens.size());
        slice.block_table = extractBlockTable(stream);
        max_blocks        = std::max(max_blocks, slice.block_table.size());
        total_tokens += static_cast<int64_t>(exec_tokens.size());

        for (const auto& proc : stream->getAllLogitsProcessorPtr()) {
            if (!proc) {
                continue;
            }
            const auto cap = proc->mtpCapability();
            if (cap.mode == MtpProcessorMode::SPEC_VERIFY) {
                // Middle chunks sample nothing: their processors neither mask nor advance.
                if (slice.is_middle_chunk) {
                    continue;
                }
                has_stateful_mask_proc = true;
                slice.spec_verify_processors.push_back(proc);
            } else if (!has_unsupported_proc) {
                has_unsupported_proc    = true;
                unsupported_proc_reason = std::string(cap.reason);
            }
        }

        const auto& cfg = stream->generateConfig();
        if (cfg && cfg->stochastic()) {
            batch.has_stochastic_sampling = true;
        }
        batch.sampling.do_sample.push_back((cfg && cfg->stochastic()) ? 1U : 0U);
        batch.sampling.temperature.push_back(cfg ? cfg->temperature : 1.0f);
        batch.sampling.top_k.push_back(cfg ? static_cast<int32_t>(cfg->top_k) : 0);
        batch.sampling.top_p.push_back(cfg ? cfg->top_p : 1.0f);
        batch.sampling.prng_seed.push_back(resolveSeed(cfg, step_id, slice.stream_id, packed_row));
        batch.sampling.force_accept.push_back((cfg && cfg->force_sp_accept) ? 1U : 0U);

        per_stream_tokens.push_back(std::move(exec_tokens));
        batch.streams.push_back(std::move(slice));
    }

    batch.vocab_size = inferred_vocab_size;

    // Classify execution mode and absorb Stage 2 capability / FutureMap / processor gates.
    if (has_fallback_feature) {
        batch.mode            = TpuStepMode::SYNC_FALLBACK;
        batch.fallback_reason = std::move(fallback_reason);
    } else if (has_spec) {
        if (has_context || !all_decode_have_spec || !uniform_propose_step || common_propose_step <= 0) {
            batch.mode            = TpuStepMode::SYNC_FALLBACK;
            batch.fallback_reason = "mixed_or_non_uniform_speculative_batch";
        } else if (has_unsupported_proc) {
            batch.mode            = TpuStepMode::SYNC_FALLBACK;
            batch.fallback_reason = "unsupported_logits_processor_in_spec_mode: " + unsupported_proc_reason;
        } else if (!caps.supports_2graph_spec) {
            batch.mode            = TpuStepMode::SYNC_FALLBACK;
            batch.fallback_reason = "worker_missing_supports_2graph_spec";
        } else if (!caps.supports_future_map_target_verify) {
            batch.mode            = TpuStepMode::SYNC_FALLBACK;
            batch.fallback_reason = "worker_missing_supports_future_map_target_verify";
        } else if (slot_capacity <= 0 || static_cast<int32_t>(B) > slot_capacity
                   || has_unassigned_slot) {
            batch.mode            = TpuStepMode::SYNC_FALLBACK;
            batch.fallback_reason = "future_map_capacity_exceeded";
        } else if ((common_propose_step + 1) > caps.future_map_row_width) {
            batch.mode            = TpuStepMode::SYNC_FALLBACK;
            batch.fallback_reason = "future_map_row_width_exceeded";
        } else {
            batch.mode           = TpuStepMode::SPEC_2GRAPH;
            batch.propose_step   = common_propose_step;
            batch.use_future_map = (caps.effectiveMaxInFlight() > 1);
        }
    } else if (has_unsupported_proc) {
        // Non-spec 1-graph path: a processor the worker cannot apply is never run async.
        batch.mode            = TpuStepMode::SYNC_FALLBACK;
        batch.fallback_reason = "unsupported_logits_processor: " + unsupported_proc_reason;
    } else if (!caps.supports_async_forward) {
        // Plain sync model: every step runs through runSyncFallback inside TpuExecutor.
        batch.mode            = TpuStepMode::SYNC_FALLBACK;
        batch.fallback_reason = "worker_missing_supports_async_forward";
    } else if (has_stateful_mask_proc) {
        // Grammar masks depend on committed tokens; async depth >= 2 would use a stale state, so the
        // executor drains first and runs the step synchronously (masks sent with the sync request).
        batch.mode            = TpuStepMode::SYNC_FALLBACK;
        batch.fallback_reason = "grammar_mask_requires_committed_state";
    } else if (has_context && has_decode) {
        batch.mode = TpuStepMode::NORMAL_MIXED;
    } else if (has_context) {
        batch.mode = TpuStepMode::NORMAL_PREFILL;
    } else {
        batch.mode = TpuStepMode::NORMAL_DECODE;
    }

    if (batch.mode != TpuStepMode::SPEC_2GRAPH && has_spec && !has_context && all_decode_have_spec
        && uniform_propose_step) {
        batch.propose_step = common_propose_step;
    }

    // Materialize contiguous CPU int32 packed execution tensors.
    const auto opts = cpuInt32Options();
    batch.token_ids = torch::empty({total_tokens}, opts);
    batch.positions = torch::empty({total_tokens}, opts);
    batch.seq_lens  = torch::empty({static_cast<int64_t>(B)}, opts);
    batch.q_lens    = torch::empty({static_cast<int64_t>(B)}, opts);
    batch.cu_q_lens = torch::empty({static_cast<int64_t>(B) + 1}, opts);
    batch.block_tables =
        torch::zeros({static_cast<int64_t>(B), static_cast<int64_t>(max_blocks)}, opts);

    int32_t* tok_ptr    = batch.token_ids.data_ptr<int32_t>();
    int32_t* pos_ptr    = batch.positions.data_ptr<int32_t>();
    int32_t* seq_ptr    = batch.seq_lens.data_ptr<int32_t>();
    int32_t* q_ptr      = batch.q_lens.data_ptr<int32_t>();
    int32_t* cu_ptr     = batch.cu_q_lens.data_ptr<int32_t>();
    int32_t* bt_ptr     = max_blocks > 0 ? batch.block_tables.data_ptr<int32_t>() : nullptr;
    cu_ptr[0]           = 0;

    int32_t tok_offset = 0;
    for (size_t i = 0; i < B; ++i) {
        const auto& slice  = batch.streams[i];
        const auto& tokens = per_stream_tokens[i];
        seq_ptr[i]         = slice.seq_len;
        q_ptr[i]           = slice.q_len;
        for (int32_t j = 0; j < slice.q_len; ++j) {
            tok_ptr[tok_offset + j] = tokens[static_cast<size_t>(j)];
            pos_ptr[tok_offset + j] = slice.seq_len + j;
        }
        tok_offset += slice.q_len;
        cu_ptr[i + 1] = tok_offset;

        if (bt_ptr != nullptr && !slice.block_table.empty()) {
            std::copy(slice.block_table.begin(), slice.block_table.end(), bt_ptr + i * max_blocks);
        }
    }

    if (batch.propose_step > 0 && uniform_propose_step && all_decode_have_spec && !has_context) {
        batch.draft_tokens =
            torch::empty({static_cast<int64_t>(B), static_cast<int64_t>(batch.propose_step)}, opts);
        int32_t* draft_ptr = batch.draft_tokens.data_ptr<int32_t>();
        for (size_t i = 0; i < B; ++i) {
            const auto& d = batch.streams[i].draft_tokens;
            if (static_cast<int32_t>(d.size()) == batch.propose_step) {
                std::copy(d.begin(), d.end(), draft_ptr + i * static_cast<size_t>(batch.propose_step));
            }
        }
    }

    return batch;
}

}  // namespace tpu
}  // namespace rtp_llm
