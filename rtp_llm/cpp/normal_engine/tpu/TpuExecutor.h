#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>

#include "absl/status/status.h"
#include "rtp_llm/cpp/engine_base/Executor.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuInterfaces.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuStepTypes.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"

namespace rtp_llm {
namespace tpu {

// RAII guard balancing ITpuStreamCommitter::{begin,end}AsyncBookkeeping across
// normal commit, error abort, and early-return/exception unwinding.
class AsyncBookkeepingGuard {
public:
    AsyncBookkeepingGuard() = default;
    AsyncBookkeepingGuard(ITpuStreamCommitter* committer, const TpuStepBatch* batch);

    AsyncBookkeepingGuard(const AsyncBookkeepingGuard&)            = delete;
    AsyncBookkeepingGuard& operator=(const AsyncBookkeepingGuard&) = delete;

    AsyncBookkeepingGuard(AsyncBookkeepingGuard&& other) noexcept;
    AsyncBookkeepingGuard& operator=(AsyncBookkeepingGuard&& other) noexcept;

    ~AsyncBookkeepingGuard();

    // Rebinds the tracked batch pointer after moving the owning InFlightRound.
    void rebindBatch(const TpuStepBatch* batch) noexcept {
        batch_ = batch;
    }

    // Explicitly releases bookkeeping after commit() or abortBatch(). Safe to
    // call multiple times; subsequent calls are no-ops.
    void release() noexcept;

    bool active() const noexcept {
        return active_;
    }

private:
    ITpuStreamCommitter* committer_ = nullptr;
    const TpuStepBatch*  batch_     = nullptr;
    bool                 active_    = false;
};

// Pure-CPU TPU executor driving two-phase FIFO execution (Graph 1 + overlapped
// CPU xgrammar + Graph 2) with bounded in-flight pipelining, safe SYNC_FALLBACK
// draining, and worker FIFO poison recovery. Zero CUDA/ROCm dependencies.
class TpuExecutor final : public Executor {
public:
    using StepCallback = std::function<void()>;

    TpuExecutor(std::unique_ptr<ITpuBatchBuilder>    builder,
                std::unique_ptr<ITpuXgrammarOverlap> xgrammar,
                std::unique_ptr<ITpuWorkerBridge>    bridge,
                std::unique_ptr<ITpuStreamCommitter> committer,
                StepCallback                         model_forward_begin_cb = nullptr,
                StepCallback                         model_forward_done_cb  = nullptr,
                int64_t                              fetch_timeout_ms       = 30000);

    ~TpuExecutor() override;

    TpuExecutor(const TpuExecutor&)            = delete;
    TpuExecutor& operator=(const TpuExecutor&) = delete;

    absl::Status process(const ScheduleOutput& schedule_output, int64_t schedule_time_us = 0) override;
    absl::Status finish() override;

    bool hasPendingAsyncWork() const override {
        return !in_flight_rounds_.empty();
    }

    size_t pendingRoundCount() const {
        return in_flight_rounds_.size();
    }

private:
    struct InFlightRound {
        TpuStepBatch                   batch;
        TpuGraph1Handle                g1_handle;
        std::optional<TpuGraph2Handle> g2_handle;
        TpuXgrammarMasks               masks;
        AsyncBookkeepingGuard          bookkeeping;

        InFlightRound() = default;
        InFlightRound(TpuStepBatch                   batch_in,
                      TpuGraph1Handle                g1_in,
                      std::optional<TpuGraph2Handle> g2_in,
                      TpuXgrammarMasks               masks_in,
                      AsyncBookkeepingGuard          bookkeeping_in);

        InFlightRound(const InFlightRound&)            = delete;
        InFlightRound& operator=(const InFlightRound&) = delete;
        InFlightRound(InFlightRound&& other) noexcept;
        InFlightRound& operator=(InFlightRound&& other) noexcept;
    };

    // process()/finish() bodies; recoverable failures (isRecoverableStatus) are mapped to OK by the
    // public wrappers after recoverFromError() already failed the affected streams.
    absl::Status processImpl(const ScheduleOutput& schedule_output);
    absl::Status drainOneOldest();
    absl::Status drainAll(const TpuStepBatch* pending_current_batch = nullptr);

    void recoverFromError(const ErrorInfo&       error,
                          const TpuStepBatch*    failed_current_batch = nullptr,
                          AsyncBookkeepingGuard* failed_current_guard = nullptr) noexcept;

    static ErrorInfo statusToErrorInfo(const absl::Status& status);

    std::unique_ptr<ITpuBatchBuilder>    builder_;
    std::unique_ptr<ITpuXgrammarOverlap> xgrammar_;
    std::unique_ptr<ITpuWorkerBridge>    bridge_;
    std::unique_ptr<ITpuStreamCommitter> committer_;
    StepCallback                         model_forward_begin_cb_;
    StepCallback                         model_forward_done_cb_;
    int64_t                              fetch_timeout_ms_ = 30000;
    uint64_t                             next_step_id_     = 1;

    // Declared last so any surviving rounds release bookkeeping before
    // committer_ is destroyed.
    std::deque<InFlightRound> in_flight_rounds_;
};

}  // namespace tpu
}  // namespace rtp_llm
