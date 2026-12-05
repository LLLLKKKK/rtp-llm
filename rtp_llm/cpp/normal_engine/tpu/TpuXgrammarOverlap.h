#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "absl/status/statusor.h"
#include "rtp_llm/cpp/models/logits_processor/BaseLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsVerifyRunner.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuInterfaces.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuStepTypes.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"

namespace rtp_llm {
namespace tpu {

// Non-spec batches (propose_step == 0) with active SPEC_VERIFY processors are supported too:
// masks for the single sampled row of each stream are returned (`logits_row_indices[r]` is the
// stream index, `spec_cap` is left undefined). Used by the SYNC_FALLBACK non-spec path.
//
// Asynchronous CPU overlap engine for speculative grammar / logits verify.
// Supports configurable worker pool parallelism (`num_threads`):
// - Short-circuits batches with zero SPEC_VERIFY processors in ~0 us without
//   waking any worker thread.
// - Runs small batches (< parallel_stream_threshold or num_threads == 1) on a
//   dedicated overlap coordinator thread via SpecLogitsVerifyRunner.
// - Fans out larger batches across a persistent worker pool at per-stream
//   granularity, deterministically assembling owned contiguous CPU tensors
//   aligned 1-to-1 with `batch.streams` (schedule order).
class TpuXgrammarOverlap final : public ITpuXgrammarOverlap {
public:
    static constexpr size_t kDefaultParallelStreamThreshold = 4;

    explicit TpuXgrammarOverlap(size_t num_threads               = 1,
                                size_t parallel_stream_threshold = kDefaultParallelStreamThreshold);
    ~TpuXgrammarOverlap() override;

    TpuXgrammarOverlap(const TpuXgrammarOverlap&)            = delete;
    TpuXgrammarOverlap& operator=(const TpuXgrammarOverlap&) = delete;

    void                             launchAsync(const TpuStepBatch& batch) override;
    absl::StatusOr<TpuXgrammarMasks> awaitResult() override;
    void                             cancelAndDrain() override;

    size_t numThreads() const noexcept {
        return num_threads_;
    }

    size_t parallelStreamThreshold() const noexcept {
        return parallel_stream_threshold_;
    }

    size_t queuedWorkCount() const {
        std::lock_guard<std::mutex> lock(mu_);
        return work_queue_.size();
    }

private:
    struct WorkItem {
        SpecLogitsVerifyRunner::LaunchTask             task;
        size_t                                         active_stream_count = 0;
        std::promise<absl::StatusOr<TpuXgrammarMasks>> promise;
    };

    struct PendingEntry {
        // Non-spec batch: masks were built with a dummy propose_step == 1 task; awaitResult keeps
        // only the offset-0 rows (the single sampled position per stream).
        bool                                          offset0_only = false;
        bool                                          is_immediate = true;
        absl::StatusOr<TpuXgrammarMasks>              immediate_result;
        std::future<absl::StatusOr<TpuXgrammarMasks>> future;
    };

    struct ParallelJobState {
        const std::vector<size_t>*                              stream_indices          = nullptr;
        const std::vector<std::vector<BaseLogitsProcessorPtr>>* procs_by_compact_stream = nullptr;
        const int32_t*                                          draft_ptr               = nullptr;
        int32_t*                                                merged_ptr              = nullptr;
        int32_t*                                                spec_cap_ptr            = nullptr;
        std::vector<std::optional<ErrorInfo>>*                  processor_errors        = nullptr;
        int                                                     propose_step            = 0;
        size_t                                                  vocab_size              = 0;
        size_t                                                  bitmask_words           = 0;
        size_t                                                  words_per_stream        = 0;
        std::atomic<size_t>                                     next_compact_stream{0};

        std::mutex  err_mu;
        bool        has_fatal_exception = false;
        std::string fatal_error_msg;
        bool        has_mask_build_error = false;
        ErrorInfo   mask_build_error;
    };

    void                             coordinatorLoop();
    void                             helperLoop(size_t helper_idx);
    void                             stopWorkers();
    absl::StatusOr<TpuXgrammarMasks> executeTask(const WorkItem& item);
    absl::StatusOr<TpuXgrammarMasks> runParallel(const SpecLogitsVerifyRunner::LaunchTask& task);
    static void                      processParallelShards(ParallelJobState& job, std::vector<int32_t>& scratch_mask);

    const size_t num_threads_;
    const size_t parallel_stream_threshold_;

    // Accessed solely by coordinator_thread_ after start.
    SpecLogitsVerifyRunner runner_;
    std::vector<int32_t>   coordinator_scratch_;

    mutable std::mutex       mu_;
    std::condition_variable  worker_cv_;
    std::condition_variable  idle_cv_;
    std::deque<WorkItem>     work_queue_;
    std::deque<PendingEntry> pending_;
    bool                     worker_busy_ = false;
    bool                     stopping_    = false;

    std::mutex               pool_mu_;
    std::condition_variable  helper_cv_;
    std::condition_variable  helpers_done_cv_;
    ParallelJobState*        active_job_          = nullptr;
    uint64_t                 job_epoch_           = 0;
    size_t                   active_helper_limit_ = 0;
    size_t                   pending_helpers_     = 0;
    bool                     pool_stopping_       = false;

    std::thread              coordinator_thread_;
    std::vector<std::thread> helper_threads_;
};

}  // namespace tpu
}  // namespace rtp_llm
