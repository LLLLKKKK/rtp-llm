#include "rtp_llm/cpp/normal_engine/tpu/TpuXgrammarOverlap.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <c10/util/Exception.h>

#include "absl/status/status.h"
#include "rtp_llm/cpp/models/logits_processor/BitmaskUtils.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"

namespace rtp_llm {
namespace tpu {
namespace {

// Always allocates independent contiguous CPU storage so consecutive runs on
// SpecLogitsVerifyRunner can reuse internal scratch buffers without data races.
torch::Tensor deepCloneOwnedCpu(const torch::Tensor& tensor) {
    if (!tensor.defined()) {
        return torch::Tensor();
    }
    torch::Tensor cpu = tensor.device().is_cpu() ? tensor : tensor.to(torch::kCPU);
    return cpu.contiguous().clone();
}

void bitwiseAndBitmaskInplace(int32_t* dst, const int32_t* src, size_t words) {
    for (size_t i = 0; i < words; ++i) {
        dst[i] &= src[i];
    }
}

TpuXgrammarMasks makeFailureMasksForActiveStreams(const std::vector<size_t>& stream_indices,
                                                  size_t                     total_streams,
                                                  const ErrorInfo&           error) {
    TpuXgrammarMasks result;
    result.has_active_processor = !stream_indices.empty();
    result.processor_errors.resize(total_streams);
    for (const size_t stream_idx : stream_indices) {
        if (stream_idx < total_streams && !result.processor_errors[stream_idx].has_value()) {
            result.processor_errors[stream_idx] = error;
        }
    }
    return result;
}

}  // namespace

TpuXgrammarOverlap::TpuXgrammarOverlap(size_t num_threads, size_t parallel_stream_threshold):
    num_threads_(std::max<size_t>(1, num_threads)),
    parallel_stream_threshold_(std::max<size_t>(1, parallel_stream_threshold)) {
    helper_threads_.reserve(num_threads_ - 1);
    for (size_t i = 0; i + 1 < num_threads_; ++i) {
        helper_threads_.emplace_back(&TpuXgrammarOverlap::helperLoop, this, i);
    }
    coordinator_thread_ = std::thread(&TpuXgrammarOverlap::coordinatorLoop, this);
}

TpuXgrammarOverlap::~TpuXgrammarOverlap() {
    stopWorkers();
}

void TpuXgrammarOverlap::stopWorkers() {
    {
        std::unique_lock<std::mutex> lock(mu_);
        stopping_ = true;
        while (!work_queue_.empty()) {
            auto item = std::move(work_queue_.front());
            work_queue_.pop_front();
            item.promise.set_value(absl::CancelledError("TpuXgrammarOverlap stopped"));
        }
        pending_.clear();
    }
    worker_cv_.notify_all();
    if (coordinator_thread_.joinable()) {
        coordinator_thread_.join();
    }

    {
        std::lock_guard<std::mutex> pool_lock(pool_mu_);
        pool_stopping_ = true;
    }
    helper_cv_.notify_all();
    for (auto& helper : helper_threads_) {
        if (helper.joinable()) {
            helper.join();
        }
    }
    helper_threads_.clear();
}

namespace {

// Dummy-P == 1 masks have 2 rows per active stream (row = stream_idx * 2 + offset): keep offset 0
// only and re-index rows to the stream index; non-spec rounds have no spec cap.
void keepOffsetZeroRows(TpuXgrammarMasks& masks) {
    constexpr int64_t kRowsPerStream = 2;
    masks.spec_cap                   = torch::Tensor();
    if (!masks.has_active_processor || !masks.logits_row_indices.defined() || !masks.packed_allow_mask.defined()) {
        return;
    }
    const torch::Tensor idx = masks.logits_row_indices.to(torch::kInt32).contiguous();
    std::vector<int64_t> keep;
    std::vector<int32_t> stream_rows;
    for (int64_t r = 0; r < idx.numel(); ++r) {
        const int32_t row = idx.data_ptr<int32_t>()[r];
        if (row % kRowsPerStream == 0) {
            keep.push_back(r);
            stream_rows.push_back(static_cast<int32_t>(row / kRowsPerStream));
        }
    }
    if (keep.empty()) {
        masks.has_active_processor = false;
        masks.packed_allow_mask    = torch::Tensor();
        masks.logits_row_indices   = torch::Tensor();
        return;
    }
    masks.packed_allow_mask  = masks.packed_allow_mask.index_select(0, torch::tensor(keep, torch::kInt64)).contiguous();
    masks.logits_row_indices = torch::tensor(stream_rows, torch::kInt32);
}

}  // namespace

void TpuXgrammarOverlap::launchAsync(const TpuStepBatch& batch) {
    // Collect active SPEC_VERIFY processors in `batch.streams` (schedule order) so compact
    // output rows always align 1-to-1 with batch rows. Noop DP batches have no streams.
    std::vector<SpecLogitsVerifyRunner::ActiveProcessor> active;
    size_t                                               active_stream_count = 0;
    const size_t                                         B                   = batch.streams.size();
    for (size_t i = 0; i < B; ++i) {
        bool stream_has_active = false;
        for (const auto& proc : batch.streams[i].spec_verify_processors) {
            if (proc && proc->mtpCapability().mode == MtpProcessorMode::SPEC_VERIFY) {
                active.push_back(SpecLogitsVerifyRunner::ActiveProcessor{proc, i});
                stream_has_active = true;
            }
        }
        if (stream_has_active) {
            ++active_stream_count;
        }
    }

    // Non-spec batch with active processors: build offset-0 masks via a dummy P == 1 task.
    const bool non_spec_masks = !active.empty() && B > 0 && batch.propose_step <= 0;

    // Zero-cost fast path: avoid touching worker threads, promise allocation, or masks.
    if (active.empty() || B == 0 || (!non_spec_masks && (batch.propose_step <= 0 || !batch.draft_tokens.defined()))) {
        PendingEntry entry;
        entry.is_immediate     = true;
        entry.immediate_result = TpuXgrammarMasks{};
        std::lock_guard<std::mutex> lock(mu_);
        pending_.push_back(std::move(entry));
        return;
    }

    if (batch.vocab_size <= 0) {
        PendingEntry entry;
        entry.is_immediate = true;
        entry.immediate_result =
            absl::InvalidArgumentError("TpuXgrammarOverlap: positive vocab_size required for SPEC_VERIFY");
        std::lock_guard<std::mutex> lock(mu_);
        pending_.push_back(std::move(entry));
        return;
    }

    SpecLogitsVerifyRunner::LaunchTask task;
    task.active        = std::move(active);
    task.total_streams = B;
    task.vocab_size    = static_cast<size_t>(batch.vocab_size);
    if (non_spec_masks) {
        task.propose_step = 1;
        task.draft_tokens = torch::zeros({static_cast<int64_t>(B), 1}, torch::kInt32);
    } else {
        task.propose_step = batch.propose_step;
        task.draft_tokens = deepCloneOwnedCpu(batch.draft_tokens).to(torch::kInt32);
    }

    std::promise<absl::StatusOr<TpuXgrammarMasks>> promise;
    PendingEntry                                   entry;
    entry.is_immediate = false;
    entry.offset0_only = non_spec_masks;
    entry.future       = promise.get_future();

    {
        std::lock_guard<std::mutex> lock(mu_);
        pending_.push_back(std::move(entry));
        work_queue_.push_back(WorkItem{std::move(task), active_stream_count, std::move(promise)});
    }
    worker_cv_.notify_one();
}

absl::StatusOr<TpuXgrammarMasks> TpuXgrammarOverlap::awaitResult() {
    PendingEntry entry;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (pending_.empty()) {
            return absl::FailedPreconditionError("TpuXgrammarOverlap::awaitResult called with no pending launch");
        }
        entry = std::move(pending_.front());
        pending_.pop_front();
    }

    if (entry.is_immediate) {
        return std::move(entry.immediate_result);
    }
    absl::StatusOr<TpuXgrammarMasks> result = entry.future.get();
    if (result.ok() && entry.offset0_only) {
        keepOffsetZeroRows(result.value());
    }
    return result;
}

void TpuXgrammarOverlap::cancelAndDrain() {
    std::unique_lock<std::mutex> lock(mu_);
    while (!work_queue_.empty()) {
        auto item = std::move(work_queue_.front());
        work_queue_.pop_front();
        item.promise.set_value(absl::CancelledError("TpuXgrammarOverlap cancelled"));
    }
    pending_.clear();
    idle_cv_.wait(lock, [this]() { return !worker_busy_; });
}

void TpuXgrammarOverlap::coordinatorLoop() {
    while (true) {
        WorkItem item;
        {
            std::unique_lock<std::mutex> lock(mu_);
            worker_cv_.wait(lock, [this]() { return stopping_ || !work_queue_.empty(); });
            if (stopping_ && work_queue_.empty()) {
                break;
            }
            item = std::move(work_queue_.front());
            work_queue_.pop_front();
            worker_busy_ = true;
        }

        absl::StatusOr<TpuXgrammarMasks> result = executeTask(item);
        item.promise.set_value(std::move(result));

        {
            std::lock_guard<std::mutex> lock(mu_);
            worker_busy_ = false;
        }
        idle_cv_.notify_all();
    }
}

void TpuXgrammarOverlap::helperLoop(size_t helper_idx) {
    std::vector<int32_t> scratch_mask;
    uint64_t             seen_epoch = 0;

    while (true) {
        ParallelJobState* job = nullptr;
        {
            std::unique_lock<std::mutex> lock(pool_mu_);
            helper_cv_.wait(lock, [this, helper_idx, seen_epoch]() {
                return pool_stopping_
                       || (active_job_ != nullptr && job_epoch_ != seen_epoch && helper_idx < active_helper_limit_);
            });
            if (pool_stopping_) {
                break;
            }
            seen_epoch = job_epoch_;
            job        = active_job_;
        }

        processParallelShards(*job, scratch_mask);

        {
            std::lock_guard<std::mutex> lock(pool_mu_);
            if (pending_helpers_ > 0) {
                --pending_helpers_;
            }
            if (pending_helpers_ == 0) {
                helpers_done_cv_.notify_one();
            }
        }
    }
}

void TpuXgrammarOverlap::processParallelShards(ParallelJobState& job, std::vector<int32_t>& scratch_mask) {
    const size_t num_active = job.stream_indices->size();
    if (scratch_mask.size() < job.words_per_stream) {
        scratch_mask.resize(job.words_per_stream);
    }

    try {
        while (true) {
            const size_t compact_idx = job.next_compact_stream.fetch_add(1, std::memory_order_relaxed);
            if (compact_idx >= num_active) {
                break;
            }

            const size_t stream_idx = (*job.stream_indices)[compact_idx];
            int32_t*     merged_row = job.merged_ptr + compact_idx * job.words_per_stream;
            int32_t      stream_cap = static_cast<int32_t>(job.propose_step);

            for (const auto& proc : (*job.procs_by_compact_stream)[compact_idx]) {
                std::fill_n(scratch_mask.data(), job.words_per_stream, SpecLogitsProcessorRequest::kBitmaskAllowAll);

                SpecLogitsProcessorRequest request;
                request.draft_tokens = job.draft_ptr + stream_idx * static_cast<size_t>(job.propose_step);
                request.propose_step = job.propose_step;
                request.bitmask_cpu_out    = scratch_mask.data();
                request.bitmask_size_int32 = job.bitmask_words;
                request.vocab_size         = job.vocab_size;

                int32_t cap    = 0;
                auto    cap_or = proc->prepareSpeculative(request);
                if (!cap_or.ok()) {
                    if (!(*job.processor_errors)[stream_idx].has_value()) {
                        (*job.processor_errors)[stream_idx] = cap_or.status();
                    }
                } else {
                    cap = std::max<int32_t>(0, std::min<int32_t>(cap_or.value(), job.propose_step));
                }

                bitwiseAndBitmaskInplace(merged_row, scratch_mask.data(), job.words_per_stream);
                stream_cap = std::min<int32_t>(stream_cap, cap);
            }

            job.spec_cap_ptr[stream_idx] = stream_cap;
        }
    } catch (const std::bad_alloc& e) {
        std::lock_guard<std::mutex> lock(job.err_mu);
        if (!job.has_mask_build_error) {
            job.has_mask_build_error = true;
            job.mask_build_error     = detail::grammarMaskBuildError("MTP verify", e);
        }
    } catch (const c10::Error& e) {
        std::lock_guard<std::mutex> lock(job.err_mu);
        if (!job.has_mask_build_error) {
            job.has_mask_build_error = true;
            job.mask_build_error     = detail::grammarMaskBuildError("MTP verify", e);
        }
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lock(job.err_mu);
        if (!job.has_fatal_exception) {
            job.has_fatal_exception = true;
            job.fatal_error_msg     = std::string("TpuXgrammarOverlap worker exception: ") + e.what();
        }
    } catch (...) {
        std::lock_guard<std::mutex> lock(job.err_mu);
        if (!job.has_fatal_exception) {
            job.has_fatal_exception = true;
            job.fatal_error_msg     = "TpuXgrammarOverlap unknown worker exception";
        }
    }
}

absl::StatusOr<TpuXgrammarMasks> TpuXgrammarOverlap::executeTask(const WorkItem& item) {
    const bool use_parallel =
        (num_threads_ > 1) && (item.active_stream_count >= parallel_stream_threshold_) && (item.active_stream_count > 1);
    if (use_parallel) {
        return runParallel(item.task);
    }

    try {
        auto raw = runner_.run(item.task);
        TpuXgrammarMasks owned;
        owned.has_active_processor = raw.has_active_processor;
        if (raw.has_active_processor) {
            owned.packed_allow_mask  = deepCloneOwnedCpu(raw.packed_allow_mask_cpu_lifetime);
            owned.logits_row_indices = deepCloneOwnedCpu(raw.logits_row_indices_cpu_lifetime);
            owned.spec_cap           = deepCloneOwnedCpu(raw.spec_cap_cpu);
            owned.processor_errors   = std::move(raw.processor_errors);
        } else {
            owned.processor_errors = std::move(raw.processor_errors);
        }
        return owned;
    } catch (const std::exception& ex) {
        return absl::InternalError(std::string("TpuXgrammarOverlap worker exception: ") + ex.what());
    } catch (...) {
        return absl::InternalError("TpuXgrammarOverlap unknown worker exception");
    }
}

absl::StatusOr<TpuXgrammarMasks> TpuXgrammarOverlap::runParallel(const SpecLogitsVerifyRunner::LaunchTask& task) {
    const size_t B = task.total_streams;
    const int    P = task.propose_step;
    const size_t V = task.vocab_size;

    if (B == 0 || P <= 0 || V == 0) {
        return absl::InvalidArgumentError("TpuXgrammarOverlap::runParallel: invalid batch/propose_step/vocab_size");
    }
    if (P >= std::numeric_limits<int32_t>::max()
        || V > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return absl::InvalidArgumentError("TpuXgrammarOverlap::runParallel: propose_step or vocab_size exceeds int32");
    }
    const size_t rows_per_stream = static_cast<size_t>(P) + 1;
    if (B > static_cast<size_t>(std::numeric_limits<int32_t>::max()) / rows_per_stream) {
        return absl::InvalidArgumentError("TpuXgrammarOverlap::runParallel: row count exceeds int32 capacity");
    }
    if (!task.draft_tokens.defined() || task.draft_tokens.numel() % static_cast<int64_t>(B) != 0) {
        return absl::InvalidArgumentError("TpuXgrammarOverlap::runParallel: draft_tokens shape mismatch");
    }
    const int64_t draft_cols   = task.draft_tokens.numel() / static_cast<int64_t>(B);
    const int64_t draft_offset = (draft_cols == static_cast<int64_t>(P) + 1) ? 1 : 0;
    if (draft_cols != static_cast<int64_t>(P) && draft_cols != static_cast<int64_t>(P) + 1) {
        return absl::InvalidArgumentError("TpuXgrammarOverlap::runParallel: unexpected draft_tokens columns");
    }

    // Build deterministic compact stream layout ordered by packed batch row index.
    std::vector<int32_t>                             compact_slot_by_stream(B, -1);
    std::vector<size_t>                              stream_indices;
    std::vector<std::vector<BaseLogitsProcessorPtr>> procs_by_compact_stream;
    stream_indices.reserve(task.active.size());
    procs_by_compact_stream.reserve(task.active.size());

    for (const auto& ap : task.active) {
        if (!ap.processor || ap.stream_idx >= B) {
            return absl::InvalidArgumentError("TpuXgrammarOverlap::runParallel: invalid active processor entry");
        }
        int32_t slot = compact_slot_by_stream[ap.stream_idx];
        if (slot < 0) {
            slot = static_cast<int32_t>(stream_indices.size());
            compact_slot_by_stream[ap.stream_idx] = slot;
            stream_indices.push_back(ap.stream_idx);
            procs_by_compact_stream.emplace_back();
        }
        procs_by_compact_stream[static_cast<size_t>(slot)].push_back(ap.processor);
    }

    try {
        torch::Tensor draft_bp = task.draft_tokens
                                     .reshape({static_cast<int64_t>(B), draft_cols})
                                     .narrow(1, draft_offset, static_cast<int64_t>(P))
                                     .contiguous();
        if (draft_bp.scalar_type() != torch::kInt32) {
            draft_bp = draft_bp.to(torch::kInt32).contiguous();
        }

        const size_t W                = SpecLogitsProcessorRequest::bitmaskWordCount(V);
        const size_t M                = stream_indices.size();
        const size_t compact_rows     = M * rows_per_stream;
        const size_t words_per_stream = rows_per_stream * W;

        const auto       cpu_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
        TpuXgrammarMasks owned;
        owned.has_active_processor = true;
        owned.packed_allow_mask    = torch::full(
            {static_cast<int64_t>(compact_rows), static_cast<int64_t>(W)},
            SpecLogitsProcessorRequest::kBitmaskAllowAll,
            cpu_i32);
        owned.logits_row_indices = torch::empty({static_cast<int64_t>(compact_rows)}, cpu_i32);
        owned.spec_cap           = torch::full({static_cast<int64_t>(B)}, static_cast<int32_t>(P), cpu_i32);
        owned.processor_errors.resize(B);

        int32_t* row_idx_ptr = owned.logits_row_indices.data_ptr<int32_t>();
        for (size_t c = 0; c < M; ++c) {
            const size_t stream_idx = stream_indices[c];
            for (int offset = 0; offset <= P; ++offset) {
                row_idx_ptr[c * rows_per_stream + static_cast<size_t>(offset)] =
                    static_cast<int32_t>(stream_idx * rows_per_stream + static_cast<size_t>(offset));
            }
        }

        ParallelJobState job;
        job.stream_indices          = &stream_indices;
        job.procs_by_compact_stream = &procs_by_compact_stream;
        job.draft_ptr               = draft_bp.data_ptr<int32_t>();
        job.merged_ptr              = owned.packed_allow_mask.data_ptr<int32_t>();
        job.spec_cap_ptr            = owned.spec_cap.data_ptr<int32_t>();
        job.processor_errors        = &owned.processor_errors;
        job.propose_step            = P;
        job.vocab_size              = V;
        job.bitmask_words           = W;
        job.words_per_stream        = words_per_stream;

        const size_t helpers_to_use = M > 1 ? std::min<size_t>(helper_threads_.size(), M - 1) : 0U;
        if (helpers_to_use > 0) {
            {
                std::lock_guard<std::mutex> lock(pool_mu_);
                active_job_          = &job;
                active_helper_limit_ = helpers_to_use;
                pending_helpers_     = helpers_to_use;
                ++job_epoch_;
            }
            helper_cv_.notify_all();
        }

        processParallelShards(job, coordinator_scratch_);

        if (helpers_to_use > 0) {
            std::unique_lock<std::mutex> lock(pool_mu_);
            helpers_done_cv_.wait(lock, [this]() { return pending_helpers_ == 0; });
            active_job_          = nullptr;
            active_helper_limit_ = 0;
        }

        if (job.has_fatal_exception) {
            return absl::InternalError(job.fatal_error_msg);
        }
        if (job.has_mask_build_error) {
            return makeFailureMasksForActiveStreams(stream_indices, B, job.mask_build_error);
        }
        return owned;
    } catch (const std::bad_alloc& e) {
        return makeFailureMasksForActiveStreams(stream_indices, B, detail::grammarMaskBuildError("MTP verify", e));
    } catch (const c10::Error& e) {
        return makeFailureMasksForActiveStreams(stream_indices, B, detail::grammarMaskBuildError("MTP verify", e));
    } catch (const std::exception& e) {
        return absl::InternalError(std::string("TpuXgrammarOverlap worker exception: ") + e.what());
    } catch (...) {
        return absl::InternalError("TpuXgrammarOverlap unknown worker exception");
    }
}

}  // namespace tpu
}  // namespace rtp_llm
