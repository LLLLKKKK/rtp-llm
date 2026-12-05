#include "rtp_llm/cpp/normal_engine/tpu/TpuExecutor.h"

#include <algorithm>
#include <exception>
#include <string>
#include <utility>

#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace tpu {

namespace {

// Bound on same-epoch resubmits after `dp_drain_first` (coordinator keys barriers by (epoch, attempt)).
constexpr int32_t kMaxDrainFirstAttempts = 8;

class ScopedStepCallback {
public:
    explicit ScopedStepCallback(const TpuExecutor::StepCallback& begin_cb, const TpuExecutor::StepCallback& end_cb):
        end_cb_(end_cb) {
        if (begin_cb) {
            begin_cb();
            started_ = true;
        }
    }

    ScopedStepCallback(const ScopedStepCallback&)            = delete;
    ScopedStepCallback& operator=(const ScopedStepCallback&) = delete;

    ~ScopedStepCallback() {
        if (started_ && end_cb_) {
            try {
                end_cb_();
            } catch (const std::exception& e) {
                RTP_LLM_LOG_WARNING("TpuExecutor model_forward_done_cb failed: %s", e.what());
            } catch (...) {
                RTP_LLM_LOG_WARNING("TpuExecutor model_forward_done_cb failed with unknown exception");
            }
        }
    }

private:
    const TpuExecutor::StepCallback& end_cb_;
    bool                             started_ = false;
};

}  // namespace

AsyncBookkeepingGuard::AsyncBookkeepingGuard(ITpuStreamCommitter* committer, const TpuStepBatch* batch):
    committer_(committer), batch_(batch), active_(committer != nullptr && batch != nullptr) {
    if (active_) {
        committer_->beginAsyncBookkeeping(*batch_);
    }
}

AsyncBookkeepingGuard::AsyncBookkeepingGuard(AsyncBookkeepingGuard&& other) noexcept:
    committer_(other.committer_), batch_(other.batch_), active_(other.active_) {
    other.active_    = false;
    other.batch_     = nullptr;
    other.committer_ = nullptr;
}

AsyncBookkeepingGuard& AsyncBookkeepingGuard::operator=(AsyncBookkeepingGuard&& other) noexcept {
    if (this != &other) {
        release();
        committer_       = other.committer_;
        batch_           = other.batch_;
        active_          = other.active_;
        other.active_    = false;
        other.batch_     = nullptr;
        other.committer_ = nullptr;
    }
    return *this;
}

AsyncBookkeepingGuard::~AsyncBookkeepingGuard() {
    release();
}

void AsyncBookkeepingGuard::release() noexcept {
    if (active_ && committer_ != nullptr && batch_ != nullptr) {
        try {
            committer_->endAsyncBookkeeping(*batch_);
        } catch (const std::exception& e) {
            RTP_LLM_LOG_WARNING("TpuExecutor endAsyncBookkeeping failed: %s", e.what());
        } catch (...) {
            RTP_LLM_LOG_WARNING("TpuExecutor endAsyncBookkeeping failed with unknown exception");
        }
    }
    active_ = false;
}

TpuExecutor::InFlightRound::InFlightRound(TpuStepBatch                   batch_in,
                                          TpuGraph1Handle                g1_in,
                                          std::optional<TpuGraph2Handle> g2_in,
                                          TpuXgrammarMasks               masks_in,
                                          AsyncBookkeepingGuard          bookkeeping_in):
    batch(std::move(batch_in)),
    g1_handle(std::move(g1_in)),
    g2_handle(std::move(g2_in)),
    masks(std::move(masks_in)),
    bookkeeping(std::move(bookkeeping_in)) {
    bookkeeping.rebindBatch(&batch);
}

TpuExecutor::InFlightRound::InFlightRound(InFlightRound&& other) noexcept:
    batch(std::move(other.batch)),
    g1_handle(std::move(other.g1_handle)),
    g2_handle(std::move(other.g2_handle)),
    masks(std::move(other.masks)),
    bookkeeping(std::move(other.bookkeeping)) {
    bookkeeping.rebindBatch(&batch);
}

TpuExecutor::InFlightRound& TpuExecutor::InFlightRound::operator=(InFlightRound&& other) noexcept {
    if (this != &other) {
        // Release old bookkeeping before overwriting batch.
        bookkeeping.release();
        batch       = std::move(other.batch);
        g1_handle   = std::move(other.g1_handle);
        g2_handle   = std::move(other.g2_handle);
        masks       = std::move(other.masks);
        bookkeeping = std::move(other.bookkeeping);
        bookkeeping.rebindBatch(&batch);
    }
    return *this;
}

TpuExecutor::TpuExecutor(std::unique_ptr<ITpuBatchBuilder>    builder,
                         std::unique_ptr<ITpuXgrammarOverlap> xgrammar,
                         std::unique_ptr<ITpuWorkerBridge>    bridge,
                         std::unique_ptr<ITpuStreamCommitter> committer,
                         StepCallback                         model_forward_begin_cb,
                         StepCallback                         model_forward_done_cb,
                         int64_t                              fetch_timeout_ms):
    Executor(),
    builder_(std::move(builder)),
    xgrammar_(std::move(xgrammar)),
    bridge_(std::move(bridge)),
    committer_(std::move(committer)),
    model_forward_begin_cb_(std::move(model_forward_begin_cb)),
    model_forward_done_cb_(std::move(model_forward_done_cb)),
    fetch_timeout_ms_(fetch_timeout_ms) {
    RTP_LLM_CHECK_WITH_INFO(builder_ != nullptr, "TpuExecutor requires non-null ITpuBatchBuilder");
    RTP_LLM_CHECK_WITH_INFO(xgrammar_ != nullptr, "TpuExecutor requires non-null ITpuXgrammarOverlap");
    RTP_LLM_CHECK_WITH_INFO(bridge_ != nullptr, "TpuExecutor requires non-null ITpuWorkerBridge");
    RTP_LLM_CHECK_WITH_INFO(committer_ != nullptr, "TpuExecutor requires non-null ITpuStreamCommitter");
}

TpuExecutor::~TpuExecutor() {
    if (!in_flight_rounds_.empty()) {
        recoverFromError(ErrorInfo(ErrorCode::CANCELLED, "TpuExecutor destroyed with pending async work"));
    }
}

absl::Status TpuExecutor::process(const ScheduleOutput& schedule_output, int64_t schedule_time_us) {
    (void)schedule_time_us;
    absl::Status status = processImpl(schedule_output);
    if (isRecoverableStatus(status)) {
        // Per-request failure (ModelRequestError / recoverable python error): the batch's streams are
        // already failed and the worker reset; keep the engine loop running.
        RTP_LLM_LOG_WARNING("TpuExecutor recovered from request error: %s", status.ToString().c_str());
        return absl::OkStatus();
    }
    return status;
}

absl::Status TpuExecutor::processImpl(const ScheduleOutput& schedule_output) {
    // Declared outside the try block: the catch handlers abort/release them after unwinding.
    TpuStepBatch           batch;
    AsyncBookkeepingGuard  guard;
    const TpuStepBatch*    active_batch_ptr = nullptr;
    AsyncBookkeepingGuard* active_guard_ptr = nullptr;

    try {
        if (schedule_output.streams.empty()) {
            return drainAll();
        }

        const TpuWorkerCapabilities caps          = bridge_->capabilities();
        const int32_t               effective_win = caps.sync_debug ? 1 : std::max<int32_t>(1, caps.effectiveMaxInFlight());

        auto batch_or = builder_->build(schedule_output, caps, next_step_id_++);
        if (!batch_or.ok()) {
            recoverFromError(statusToErrorInfo(batch_or.status()));
            return batch_or.status();
        }
        batch = std::move(batch_or.value());
        // A DP noop batch (fake-only schedule) has no real rows but must still join the host barrier.
        const bool is_noop = batch.is_dp_noop_step;
        if (batch.empty() && !is_noop) {
            return drainAll();
        }
        active_batch_ptr = &batch;

        // Hint for the host coordinator: drains must be agreed by all ranks (see TpuStepBatch).
        if (caps.needs_dp_step_sync && !is_noop) {
            batch.needs_drain =
                batch.mode == TpuStepMode::SYNC_FALLBACK
                || (!in_flight_rounds_.empty()
                    && (in_flight_rounds_.back().batch.mode == TpuStepMode::SPEC_2GRAPH)
                           != (batch.mode == TpuStepMode::SPEC_2GRAPH));
        }

        if (batch.mode == TpuStepMode::SYNC_FALLBACK) {
            // Drain all pending async rounds strictly before executing sync fallback.
            absl::Status drain_status = drainAll(&batch);
            if (!drain_status.ok()) {
                return drain_status;
            }

            ScopedStepCallback forward_cb(model_forward_begin_cb_, model_forward_done_cb_);
            xgrammar_->launchAsync(batch);
            auto masks_or = xgrammar_->awaitResult();
            if (!masks_or.ok()) {
                recoverFromError(statusToErrorInfo(masks_or.status()), &batch, nullptr);
                return masks_or.status();
            }
            TpuXgrammarMasks masks = std::move(masks_or.value());

            for (int32_t attempt = 0;; ++attempt) {
                batch.submit_attempt = attempt;
                batch.in_flight_rounds = 0;
                auto result_or = bridge_->runSyncFallback(batch, masks);
                if (!result_or.ok()) {
                    recoverFromError(statusToErrorInfo(result_or.status()), &batch, nullptr);
                    return result_or.status();
                }
                TpuStepResult result = std::move(result_or.value());
                if (result.sync.drain_first) {
                    // Another rank still had rounds in flight; our rounds are already drained.
                    // Drain again defensively (no-op) and resubmit the same epoch.
                    if (attempt + 1 >= kMaxDrainFirstAttempts) {
                        absl::Status st = absl::InternalError("TpuExecutor: dp drain_first retry budget exhausted");
                        recoverFromError(statusToErrorInfo(st), &batch, nullptr);
                        return st;
                    }
                    absl::Status st = drainAll(&batch);
                    if (!st.ok()) {
                        return st;
                    }
                    continue;
                }

                absl::Status commit_status = committer_->commit(batch, result, masks);
                if (!commit_status.ok()) {
                    recoverFromError(statusToErrorInfo(commit_status), &batch, nullptr);
                    return commit_status;
                }
                return absl::OkStatus();
            }
        }

        // Ensure worker FIFO stays below effective_win before submitting Graph 1
        // (handles capability shrink between rounds).
        while (in_flight_rounds_.size() >= static_cast<size_t>(effective_win)) {
            absl::Status drain_status = drainOneOldest();
            if (!drain_status.ok()) {
                recoverFromError(statusToErrorInfo(drain_status), &batch, nullptr);
                return drain_status;
            }
        }

        ScopedStepCallback    forward_cb(model_forward_begin_cb_, model_forward_done_cb_);
        // Noop batches own no streams: no async bookkeeping to balance.
        if (!is_noop) {
            guard = AsyncBookkeepingGuard(committer_.get(), &batch);
        }
        active_guard_ptr = &guard;

        TpuGraph1Handle g1;
        for (int32_t attempt = 0;; ++attempt) {
            batch.submit_attempt   = attempt;
            batch.in_flight_rounds = static_cast<int32_t>(in_flight_rounds_.size());
            auto g1_or             = bridge_->submitGraph1(batch);
            if (!g1_or.ok()) {
                recoverFromError(statusToErrorInfo(g1_or.status()), &batch, &guard);
                return g1_or.status();
            }
            g1 = std::move(g1_or.value());
            if (!g1.sync.drain_first) {
                break;
            }
            // Host barrier requires every rank to drain before re-issuing this epoch.
            if (attempt + 1 >= kMaxDrainFirstAttempts) {
                absl::Status st = absl::InternalError("TpuExecutor: dp drain_first retry budget exhausted");
                recoverFromError(statusToErrorInfo(st), &batch, &guard);
                return st;
            }
            absl::Status st = drainAll(&batch);
            if (!st.ok()) {
                guard.release();
                return st;
            }
        }

        if (g1.sync.all_idle) {
            if (!is_noop) {
                absl::Status st = absl::InternalError("TpuExecutor: dp_all_idle ack for a batch with real rows");
                recoverFromError(statusToErrorInfo(st), &batch, &guard);
                return st;
            }
            // Every rank was idle: no worker work, no InFlightRound. Keep pipelining progress.
            active_batch_ptr = nullptr;
            active_guard_ptr = nullptr;
            absl::Status drain_status = drainOneOldest();
            if (!drain_status.ok()) {
                recoverFromError(statusToErrorInfo(drain_status));
                return drain_status;
            }
            return absl::OkStatus();
        }

        std::optional<TpuGraph2Handle> g2;
        TpuXgrammarMasks               masks;

        if (is_noop && g1.sync.spec_round) {
            // Other ranks run Graph 1 + Graph 2 this epoch: join the Graph 2 barrier with 0 rows.
            batch.mode = TpuStepMode::SPEC_2GRAPH;
            auto g2_or = bridge_->submitGraph2(batch, g1, masks);
            if (!g2_or.ok()) {
                recoverFromError(statusToErrorInfo(g2_or.status()), &batch, &guard);
                return g2_or.status();
            }
            g2 = std::move(g2_or.value());
        } else if (batch.mode == TpuStepMode::SPEC_2GRAPH) {
            // Overlap CPU xgrammar mask computation with TPU Graph 1 execution.
            xgrammar_->launchAsync(batch);
            auto masks_or = xgrammar_->awaitResult();
            if (!masks_or.ok()) {
                recoverFromError(statusToErrorInfo(masks_or.status()), &batch, &guard);
                return masks_or.status();
            }
            masks = std::move(masks_or.value());

            auto g2_or = bridge_->submitGraph2(batch, g1, masks);
            if (!g2_or.ok()) {
                recoverFromError(statusToErrorInfo(g2_or.status()), &batch, &guard);
                return g2_or.status();
            }
            g2 = std::move(g2_or.value());
        }

        in_flight_rounds_.emplace_back(
            std::move(batch), std::move(g1), std::move(g2), std::move(masks), std::move(guard));
        active_batch_ptr = nullptr;
        active_guard_ptr = nullptr;

        // Keep at most (effective_win - 1) rounds pending at step exit:
        // - win == 1 (or sync_debug): fetches & commits immediately before return.
        // - win == 2: round 1 remains in flight so round 2 overlaps on TPU, then
        //   round 2 drains round 1 while round 2 executes concurrently.
        while (in_flight_rounds_.size() >= static_cast<size_t>(effective_win)) {
            absl::Status drain_status = drainOneOldest();
            if (!drain_status.ok()) {
                recoverFromError(statusToErrorInfo(drain_status));
                return drain_status;
            }
        }

        return absl::OkStatus();
    } catch (const ModelRequestError& e) {
        recoverFromError(ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, e.what()), active_batch_ptr, active_guard_ptr);
        return markRecoverable(absl::InternalError(e.what()));
    } catch (const std::exception& e) {
        recoverFromError(ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, e.what()), active_batch_ptr, active_guard_ptr);
        return absl::InternalError(e.what());
    } catch (...) {
        recoverFromError(
            ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "unknown exception in TpuExecutor::process"),
            active_batch_ptr,
            active_guard_ptr);
        return absl::InternalError("unknown exception in TpuExecutor::process");
    }
}

absl::Status TpuExecutor::finish() {
    absl::Status status = drainAll();
    if (isRecoverableStatus(status)) {
        status = absl::OkStatus();
    }
    RTP_LLM_CHECK_WITH_INFO(
        in_flight_rounds_.empty(), "TpuExecutor::finish() left %zu in-flight rounds", in_flight_rounds_.size());
    return status;
}

absl::Status TpuExecutor::drainOneOldest() {
    if (in_flight_rounds_.empty()) {
        return absl::OkStatus();
    }

    InFlightRound& oldest = in_flight_rounds_.front();
    if (oldest.batch.mode == TpuStepMode::SPEC_2GRAPH) {
        RTP_LLM_CHECK_WITH_INFO(oldest.g2_handle.has_value(),
                                "SPEC_2GRAPH in-flight round missing Graph 2 handle (step_id=%lu)",
                                static_cast<unsigned long>(oldest.batch.step_id));
    }
    absl::StatusOr<TpuStepResult> res_or = (oldest.batch.mode == TpuStepMode::SPEC_2GRAPH)
                                               ? bridge_->fetchGraph2(*oldest.g2_handle, fetch_timeout_ms_)
                                               : bridge_->fetchNormal(oldest.g1_handle, fetch_timeout_ms_);
    if (!res_or.ok()) {
        return res_or.status();
    }

    // Noop DP rounds only exist to free the coordinator's per-epoch entry: nothing to commit.
    if (!oldest.batch.is_dp_noop_step) {
        absl::Status commit_status = committer_->commit(oldest.batch, res_or.value(), oldest.masks);
        if (!commit_status.ok()) {
            return commit_status;
        }
    }

    // Release bookkeeping strictly after commit() succeeds.
    oldest.bookkeeping.release();
    in_flight_rounds_.pop_front();
    return absl::OkStatus();
}

absl::Status TpuExecutor::drainAll(const TpuStepBatch* pending_current_batch) {
    try {
        while (!in_flight_rounds_.empty()) {
            absl::Status status = drainOneOldest();
            if (!status.ok()) {
                recoverFromError(statusToErrorInfo(status), pending_current_batch, nullptr);
                return status;
            }
        }
        return absl::OkStatus();
    } catch (const ModelRequestError& e) {
        recoverFromError(ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, e.what()), pending_current_batch, nullptr);
        return markRecoverable(absl::InternalError(e.what()));
    } catch (const std::exception& e) {
        recoverFromError(ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, e.what()), pending_current_batch, nullptr);
        return absl::InternalError(e.what());
    } catch (...) {
        recoverFromError(
            ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "unknown exception in TpuExecutor::drainAll"),
            pending_current_batch,
            nullptr);
        return absl::InternalError("unknown exception in TpuExecutor::drainAll");
    }
}

void TpuExecutor::recoverFromError(const ErrorInfo&       error,
                                   const TpuStepBatch*    failed_current_batch,
                                   AsyncBookkeepingGuard* failed_current_guard) noexcept {
    try {
        xgrammar_->cancelAndDrain();
    } catch (const std::exception& e) {
        RTP_LLM_LOG_WARNING("TpuXgrammarOverlap::cancelAndDrain() failed during recovery: %s", e.what());
    } catch (...) {
        RTP_LLM_LOG_WARNING("TpuXgrammarOverlap::cancelAndDrain() failed with unknown exception");
    }

    while (!in_flight_rounds_.empty()) {
        InFlightRound& round = in_flight_rounds_.front();
        try {
            if (!round.batch.is_dp_noop_step) {
                committer_->abortBatch(round.batch, error);
            }
        } catch (const std::exception& e) {
            RTP_LLM_LOG_WARNING("TpuStreamCommitter::abortBatch() failed during recovery: %s", e.what());
        } catch (...) {
            RTP_LLM_LOG_WARNING("TpuStreamCommitter::abortBatch() failed with unknown exception");
        }
        round.bookkeeping.release();
        in_flight_rounds_.pop_front();
    }

    if (failed_current_batch != nullptr && !failed_current_batch->is_dp_noop_step) {
        try {
            committer_->abortBatch(*failed_current_batch, error);
        } catch (const std::exception& e) {
            RTP_LLM_LOG_WARNING("TpuStreamCommitter::abortBatch() for current batch failed: %s", e.what());
        } catch (...) {
            RTP_LLM_LOG_WARNING("TpuStreamCommitter::abortBatch() for current batch failed with unknown exception");
        }
    }

    if (failed_current_guard != nullptr) {
        failed_current_guard->release();
    }

    try {
        absl::Status reset_status = bridge_->reset();
        if (!reset_status.ok()) {
            RTP_LLM_LOG_ERROR("TpuWorkerBridge::reset() failed during recovery: %s", reset_status.ToString().c_str());
        }
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("TpuWorkerBridge::reset() threw during recovery: %s", e.what());
    } catch (...) {
        RTP_LLM_LOG_ERROR("TpuWorkerBridge::reset() threw unknown exception during recovery");
    }
}

ErrorInfo TpuExecutor::statusToErrorInfo(const absl::Status& status) {
    ErrorCode code = ErrorCode::EXECUTION_EXCEPTION;
    switch (status.code()) {
        case absl::StatusCode::kDeadlineExceeded:
            code = ErrorCode::DEADLINE_EXCEEDED;
            break;
        case absl::StatusCode::kCancelled:
            code = ErrorCode::CANCELLED;
            break;
        case absl::StatusCode::kInvalidArgument:
            code = ErrorCode::INVALID_PARAMS;
            break;
        default:
            code = ErrorCode::EXECUTION_EXCEPTION;
            break;
    }
    std::string msg = status.message().empty() ? status.ToString() : std::string(status.message());
    if (isRecoverableStatus(status)) {
        msg.erase(0, kRecoverableStatusPrefix.size());  // internal marker, not user-facing
    }
    return ErrorInfo(code, msg);
}

}  // namespace tpu
}  // namespace rtp_llm
