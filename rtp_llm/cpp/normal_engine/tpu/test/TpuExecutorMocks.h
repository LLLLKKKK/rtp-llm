#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <torch/torch.h>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerBase.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuExecutor.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuInterfaces.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuStepTypes.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"

// Shared mocks for the TpuExecutor unit tests (plain and DP step-sync).
namespace rtp_llm {
namespace tpu {
namespace testing_mocks {

// What the executor handed to submitGraph1 / runSyncFallback (DP step-sync assertions).
struct SubmitCall {
    uint64_t step_id     = 0;
    bool     is_noop     = false;
    bool     needs_drain = false;
    int32_t  in_flight   = 0;
    int32_t  attempt     = 0;
};

struct SharedTestState {
    std::vector<SubmitCall>  g1_calls;
    std::vector<SubmitCall>  sync_calls;
    std::vector<std::string> events;
    int                      active_bookkeeping   = 0;
    int                      peak_bookkeeping     = 0;
    int                      begin_count          = 0;
    int                      end_count            = 0;
    int                      in_flight_on_worker  = 0;
    int                      peak_worker_inflight = 0;
    int                      xgrammar_launch_cnt  = 0;
    int                      xgrammar_cancel_cnt  = 0;
    int                      bridge_reset_cnt     = 0;
    bool                     bookkeeping_order_ok = true;

    std::vector<uint64_t>                              committed_steps;
    std::vector<std::pair<uint64_t, ErrorCode>>        aborted_steps;
    std::unordered_map<uint64_t, TpuXgrammarMasks>     g2_masks_by_step;
    std::unordered_map<int64_t, uint64_t>              g1_handle_to_step;
    std::unordered_map<int64_t, uint64_t>              g2_handle_to_step;
    std::unordered_map<uint64_t, int64_t>              fetch_timeouts_by_step;

    void record(const std::string& ev) {
        events.push_back(ev);
    }

    void onWorkerSubmit() {
        ++in_flight_on_worker;
        peak_worker_inflight = std::max(peak_worker_inflight, in_flight_on_worker);
    }

    void onWorkerFetch() {
        --in_flight_on_worker;
    }

    void onBookkeepingBegin() {
        ++begin_count;
        ++active_bookkeeping;
        peak_bookkeeping = std::max(peak_bookkeeping, active_bookkeeping);
    }

    void onBookkeepingEnd() {
        ++end_count;
        --active_bookkeeping;
        if (active_bookkeeping < 0) {
            bookkeeping_order_ok = false;
        }
    }
};

ScheduleOutput makeNonEmptySchedule(size_t num_streams = 1) {
    ScheduleOutput out;
    for (size_t i = 0; i < num_streams; ++i) {
        out.streams.push_back(nullptr);
    }
    return out;
}

class MockBatchBuilder final : public ITpuBatchBuilder {
public:
    explicit MockBatchBuilder(std::deque<TpuStepMode> modes) {
        for (auto m : modes) {
            steps_.push_back({m, false});
        }
    }

    void pushMode(TpuStepMode mode) {
        steps_.push_back({mode, false});
    }

    // Next build() yields a DP noop batch (fake-only schedule: 0 real rows).
    void pushNoop() {
        steps_.push_back({TpuStepMode::NORMAL_DECODE, true});
    }

    void setBuildError(absl::Status status) {
        build_error_ = std::move(status);
    }

    absl::StatusOr<TpuStepBatch>
    build(const ScheduleOutput& schedule_output, const TpuWorkerCapabilities& caps, uint64_t step_id) override {
        if (!build_error_.ok()) {
            absl::Status err = std::move(build_error_);
            build_error_     = absl::OkStatus();
            return err;
        }

        TpuStepBatch batch;
        batch.step_id    = step_id;
        batch.vocab_size = caps.vocab_size;
        batch.mode       = TpuStepMode::SPEC_2GRAPH;
        bool noop        = false;
        if (!steps_.empty()) {
            batch.mode = steps_.front().first;
            noop       = steps_.front().second;
            steps_.pop_front();
        }
        if (noop) {
            batch.mode            = TpuStepMode::NORMAL_DECODE;
            batch.is_dp_noop_step = true;
            return batch;
        }
        if (batch.mode == TpuStepMode::SPEC_2GRAPH) {
            batch.propose_step   = 3;
            batch.use_future_map = caps.supports_future_map_target_verify;
        }

        const size_t n = std::max<size_t>(1, schedule_output.streams.size());
        for (size_t i = 0; i < n; ++i) {
            TpuStreamSlice slice;
            slice.stream_id    = static_cast<int64_t>(step_id * 100 + i);
            slice.request_slot = static_cast<int32_t>(i);
            slice.propose_step = batch.propose_step;
            batch.streams.push_back(std::move(slice));
        }
        return batch;
    }

private:
    std::deque<std::pair<TpuStepMode, bool>> steps_;
    absl::Status                             build_error_ = absl::OkStatus();
};

class MockXgrammarOverlap final : public ITpuXgrammarOverlap {
public:
    explicit MockXgrammarOverlap(SharedTestState* state): state_(state) {}

    void setHasActiveProcessor(bool active) {
        has_active_processor_ = active;
    }

    void setAwaitError(absl::Status err) {
        await_error_ = std::move(err);
    }

    void launchAsync(const TpuStepBatch& batch) override {
        last_step_id_ = batch.step_id;
        ++state_->xgrammar_launch_cnt;
        state_->record("xgrammarLaunch(" + std::to_string(batch.step_id) + ")");
    }

    absl::StatusOr<TpuXgrammarMasks> awaitResult() override {
        state_->record("xgrammarAwait(" + std::to_string(last_step_id_) + ")");
        if (!await_error_.ok()) {
            absl::Status err = std::move(await_error_);
            await_error_     = absl::OkStatus();
            return err;
        }
        TpuXgrammarMasks masks;
        masks.has_active_processor = has_active_processor_;
        if (has_active_processor_) {
            masks.packed_allow_mask  = torch::full({4, 2}, static_cast<int32_t>(last_step_id_ + 10), torch::kInt32);
            masks.logits_row_indices = torch::tensor({0, 1, 2, 3}, torch::kInt32);
            masks.spec_cap           = torch::tensor({3}, torch::kInt32);
        }
        return masks;
    }

    void cancelAndDrain() override {
        ++state_->xgrammar_cancel_cnt;
        state_->record("xgrammarCancelAndDrain");
    }

private:
    SharedTestState* state_;
    uint64_t         last_step_id_         = 0;
    bool             has_active_processor_ = true;
    absl::Status     await_error_          = absl::OkStatus();
};

class MockWorkerBridge final : public ITpuWorkerBridge {
public:
    MockWorkerBridge(SharedTestState* state, TpuWorkerCapabilities caps): state_(state), caps_(caps) {}

    void setCapabilities(const TpuWorkerCapabilities& caps) {
        caps_ = caps;
    }

    void setSubmitG1Error(absl::Status err) {
        submit_g1_error_ = std::move(err);
    }
    void setSubmitG2Error(absl::Status err) {
        submit_g2_error_ = std::move(err);
    }
    void setFetchNormalError(absl::Status err) {
        fetch_normal_error_ = std::move(err);
    }
    void setFetchG2Error(absl::Status err) {
        fetch_g2_error_ = std::move(err);
    }
    void setSyncFallbackError(absl::Status err) {
        sync_fallback_error_ = std::move(err);
    }

    // Scripted Graph 1 acks, consumed one per submitGraph1 call (default: plain valid handle).
    // all_idle / drain_first acks carry no handle and no worker work.
    void pushG1Sync(StepSyncInfo sync) {
        g1_sync_script_.push_back(sync);
    }
    // The next submitGraph1 / fetchNormal throws ModelRequestError (recoverable per-request failure).
    void setSubmitG1ThrowOnce(bool v) {
        throw_submit_g1_ = v;
    }
    void setFetchNormalThrowOnce(bool v) {
        throw_fetch_normal_ = v;
    }
    // Every submitGraph1 answers drain_first (retry-budget exhaustion).
    void setAlwaysDrainFirst(bool v) {
        always_drain_first_ = v;
    }
    // The next `n` runSyncFallback calls answer drain_first.
    void setSyncFallbackDrainFirstCount(int n) {
        sync_drain_first_left_ = n;
    }

    TpuWorkerCapabilities capabilities() const override {
        return caps_;
    }

    absl::StatusOr<TpuGraph1Handle> submitGraph1(const TpuStepBatch& batch) override {
        state_->record("submitG1(" + std::to_string(batch.step_id) + ")");
        state_->g1_calls.push_back({batch.step_id,
                                    batch.is_dp_noop_step,
                                    batch.needs_drain,
                                    batch.in_flight_rounds,
                                    batch.submit_attempt});
        if (throw_submit_g1_) {
            throw_submit_g1_ = false;
            throw ModelRequestError("injected model request error");
        }
        if (!submit_g1_error_.ok()) {
            absl::Status err = std::move(submit_g1_error_);
            submit_g1_error_ = absl::OkStatus();
            return err;
        }
        StepSyncInfo sync;
        if (!g1_sync_script_.empty()) {
            sync = g1_sync_script_.front();
            g1_sync_script_.pop_front();
        }
        if (always_drain_first_) {
            sync.drain_first = true;
        }
        if (sync.all_idle || sync.drain_first) {
            TpuGraph1Handle none;  // invalid handle: nothing was submitted to the worker
            none.sync    = sync;
            none.is_noop = batch.is_dp_noop_step;
            return none;
        }
        state_->onWorkerSubmit();
        TpuGraph1Handle h;
        h.sync    = sync;
        h.is_noop = batch.is_dp_noop_step;
        h.rpc_handle                     = next_handle_++;
        h.device_hidden_handle           = h.rpc_handle * 10;
        h.device_logits_handle           = h.rpc_handle * 10 + 1;
        state_->g1_handle_to_step[h.rpc_handle] = batch.step_id;
        return h;
    }

    absl::StatusOr<TpuStepResult> fetchNormal(const TpuGraph1Handle& handle, int64_t timeout_ms) override {
        const uint64_t step_id = state_->g1_handle_to_step.at(handle.rpc_handle);
        state_->record("fetchNormal(" + std::to_string(step_id) + ")");
        state_->fetch_timeouts_by_step[step_id] = timeout_ms;
        if (throw_fetch_normal_) {
            throw_fetch_normal_ = false;
            throw ModelRequestError("injected model request error");
        }
        if (!fetch_normal_error_.ok()) {
            absl::Status err    = std::move(fetch_normal_error_);
            fetch_normal_error_ = absl::OkStatus();
            return err;
        }
        state_->onWorkerFetch();
        TpuStepResult res;
        res.step_id = step_id;
        res.is_spec = false;
        return res;
    }

    absl::StatusOr<TpuGraph2Handle>
    submitGraph2(const TpuStepBatch& batch, const TpuGraph1Handle& g1, const TpuXgrammarMasks& masks) override {
        state_->record(std::string(batch.is_dp_noop_step ? "submitG2Noop(" : "submitG2(")
                       + std::to_string(batch.step_id) + ")");
        state_->g2_masks_by_step[batch.step_id] = masks;
        EXPECT_EQ(state_->g1_handle_to_step.at(g1.rpc_handle), batch.step_id);
        if (!submit_g2_error_.ok()) {
            absl::Status err = std::move(submit_g2_error_);
            submit_g2_error_ = absl::OkStatus();
            return err;
        }
        TpuGraph2Handle h;
        h.is_noop                        = batch.is_dp_noop_step;
        h.rpc_handle                     = next_handle_++;
        state_->g2_handle_to_step[h.rpc_handle] = batch.step_id;
        return h;
    }

    absl::StatusOr<TpuStepResult> fetchGraph2(const TpuGraph2Handle& handle, int64_t timeout_ms) override {
        const uint64_t step_id = state_->g2_handle_to_step.at(handle.rpc_handle);
        state_->record("fetchG2(" + std::to_string(step_id) + ")");
        state_->fetch_timeouts_by_step[step_id] = timeout_ms;
        if (!fetch_g2_error_.ok()) {
            absl::Status err = std::move(fetch_g2_error_);
            fetch_g2_error_  = absl::OkStatus();
            return err;
        }
        state_->onWorkerFetch();
        TpuStepResult res;
        res.step_id = step_id;
        res.is_spec = true;
        return res;
    }

    absl::StatusOr<TpuStepResult> runSyncFallback(const TpuStepBatch& batch, const TpuXgrammarMasks& masks) override {
        (void)masks;
        state_->record("runSyncFallback(" + std::to_string(batch.step_id) + ")");
        state_->sync_calls.push_back({batch.step_id,
                                      batch.is_dp_noop_step,
                                      batch.needs_drain,
                                      batch.in_flight_rounds,
                                      batch.submit_attempt});
        if (!sync_fallback_error_.ok()) {
            absl::Status err     = std::move(sync_fallback_error_);
            sync_fallback_error_ = absl::OkStatus();
            return err;
        }
        TpuStepResult res;
        res.step_id = batch.step_id;
        res.is_spec = false;
        if (sync_drain_first_left_ > 0) {
            --sync_drain_first_left_;
            res.sync.drain_first = true;
        }
        return res;
    }

    absl::Status reset() override {
        ++state_->bridge_reset_cnt;
        state_->in_flight_on_worker = 0;
        state_->record("bridgeReset");
        return absl::OkStatus();
    }

private:
    SharedTestState*      state_;
    TpuWorkerCapabilities caps_;
    int64_t               next_handle_         = 1;
    std::deque<StepSyncInfo> g1_sync_script_;
    bool                  throw_submit_g1_       = false;
    bool                  throw_fetch_normal_    = false;
    bool                  always_drain_first_    = false;
    int                   sync_drain_first_left_ = 0;
    absl::Status          submit_g1_error_     = absl::OkStatus();
    absl::Status          submit_g2_error_     = absl::OkStatus();
    absl::Status          fetch_normal_error_  = absl::OkStatus();
    absl::Status          fetch_g2_error_      = absl::OkStatus();
    absl::Status          sync_fallback_error_ = absl::OkStatus();
};

class MockStreamCommitter final : public ITpuStreamCommitter {
public:
    explicit MockStreamCommitter(SharedTestState* state): state_(state) {}

    void beginAsyncBookkeeping(const TpuStepBatch& batch) override {
        active_steps_.insert(batch.step_id);
        state_->onBookkeepingBegin();
    }

    void endAsyncBookkeeping(const TpuStepBatch& batch) override {
        // Must happen strictly after commit() or abortBatch() for this step.
        if (finalized_steps_.count(batch.step_id) == 0 || active_steps_.count(batch.step_id) == 0) {
            state_->bookkeeping_order_ok = false;
        }
        active_steps_.erase(batch.step_id);
        state_->onBookkeepingEnd();
    }

    absl::Status
    commit(const TpuStepBatch& batch, const TpuStepResult& result, const TpuXgrammarMasks& masks) override {
        (void)masks;
        EXPECT_EQ(batch.step_id, result.step_id);
        finalized_steps_.insert(batch.step_id);
        state_->committed_steps.push_back(batch.step_id);
        state_->record("commit(" + std::to_string(batch.step_id) + ")");
        return absl::OkStatus();
    }

    void abortBatch(const TpuStepBatch& batch, const ErrorInfo& error) override {
        finalized_steps_.insert(batch.step_id);
        state_->aborted_steps.emplace_back(batch.step_id, error.code());
        state_->record("abortBatch(" + std::to_string(batch.step_id) + ")");
    }

private:
    SharedTestState*           state_;
    std::unordered_set<uint64_t> active_steps_;
    std::unordered_set<uint64_t> finalized_steps_;
};

}  // namespace testing_mocks
}  // namespace tpu
}  // namespace rtp_llm
