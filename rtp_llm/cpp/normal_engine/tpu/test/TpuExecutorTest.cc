#include <algorithm>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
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
#include "rtp_llm/cpp/normal_engine/tpu/TpuStepTypes.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include "rtp_llm/cpp/normal_engine/tpu/test/TpuExecutorMocks.h"

namespace rtp_llm {
namespace tpu {
namespace {

using namespace testing_mocks;


TEST(TpuExecutorTest, NormalInFlight2Overlap) {
    SharedTestState       state;
    TpuWorkerCapabilities caps;
    caps.supports_async_forward = true;
    caps.max_in_flight          = 2;
    caps.sync_debug             = false;
    caps.vocab_size             = 32;

    TpuExecutor executor(std::make_unique<MockBatchBuilder>(
                             std::deque<TpuStepMode>{TpuStepMode::NORMAL_PREFILL, TpuStepMode::NORMAL_DECODE}),
                         std::make_unique<MockXgrammarOverlap>(&state),
                         std::make_unique<MockWorkerBridge>(&state, caps),
                         std::make_unique<MockStreamCommitter>(&state));

    // Step 1 submits and remains in flight while win == 2.
    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    EXPECT_TRUE(executor.hasPendingAsyncWork());
    EXPECT_EQ(state.active_bookkeeping, 1);
    EXPECT_EQ(state.in_flight_on_worker, 1);
    EXPECT_EQ(state.events, (std::vector<std::string>{"submitG1(1)"}));

    // Step 2 overlaps R2 with R1 on the worker, then drains R1.
    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    EXPECT_TRUE(executor.hasPendingAsyncWork());
    EXPECT_EQ(state.peak_worker_inflight, 2);
    EXPECT_EQ(state.in_flight_on_worker, 1);
    EXPECT_EQ(state.active_bookkeeping, 1);
    EXPECT_EQ(state.events,
              (std::vector<std::string>{"submitG1(1)", "submitG1(2)", "fetchNormal(1)", "commit(1)"}));

    // Empty schedule drains R2 cleanly.
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    EXPECT_FALSE(executor.hasPendingAsyncWork());
    EXPECT_EQ(state.active_bookkeeping, 0);
    EXPECT_EQ(state.in_flight_on_worker, 0);
    EXPECT_EQ(state.xgrammar_launch_cnt, 0);
    EXPECT_TRUE(state.bookkeeping_order_ok);
    EXPECT_EQ(state.committed_steps, (std::vector<uint64_t>{1, 2}));
    EXPECT_EQ(
        state.events,
        (std::vector<std::string>{
            "submitG1(1)", "submitG1(2)", "fetchNormal(1)", "commit(1)", "fetchNormal(2)", "commit(2)"}));
}

TEST(TpuExecutorTest, Spec2GraphWithXgrammarOverlapOrderAndSteady2Deep) {
    SharedTestState       state;
    TpuWorkerCapabilities caps;
    caps.supports_async_forward            = true;
    caps.supports_2graph_spec              = true;
    caps.supports_future_map_target_verify = true;
    caps.max_in_flight                     = 2;
    caps.sync_debug                        = false;
    caps.vocab_size                        = 64;

    int begin_cb_count = 0;
    int done_cb_count  = 0;

    TpuExecutor executor(std::make_unique<MockBatchBuilder>(
                             std::deque<TpuStepMode>{
                                 TpuStepMode::SPEC_2GRAPH, TpuStepMode::SPEC_2GRAPH, TpuStepMode::SPEC_2GRAPH}),
                         std::make_unique<MockXgrammarOverlap>(&state),
                         std::make_unique<MockWorkerBridge>(&state, caps),
                         std::make_unique<MockStreamCommitter>(&state),
                         [&]() { ++begin_cb_count; },
                         [&]() { ++done_cb_count; },
                         /*fetch_timeout_ms=*/12345);

    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());

    const std::vector<std::string> expected_events = {
        "submitG1(1)",
        "xgrammarLaunch(1)",
        "xgrammarAwait(1)",
        "submitG2(1)",
        "submitG1(2)",
        "xgrammarLaunch(2)",
        "xgrammarAwait(2)",
        "submitG2(2)",
        "fetchG2(1)",
        "commit(1)",
        "submitG1(3)",
        "xgrammarLaunch(3)",
        "xgrammarAwait(3)",
        "submitG2(3)",
        "fetchG2(2)",
        "commit(2)",
        "fetchG2(3)",
        "commit(3)",
    };
    EXPECT_EQ(state.events, expected_events);
    EXPECT_EQ(state.peak_worker_inflight, 2);
    EXPECT_EQ(state.active_bookkeeping, 0);
    EXPECT_EQ(state.begin_count, 3);
    EXPECT_EQ(state.end_count, 3);
    EXPECT_TRUE(state.bookkeeping_order_ok);
    EXPECT_FALSE(executor.hasPendingAsyncWork());
    EXPECT_EQ(begin_cb_count, 3);
    EXPECT_EQ(done_cb_count, 3);

    for (uint64_t step_id : {uint64_t{1}, uint64_t{2}, uint64_t{3}}) {
        ASSERT_TRUE(state.g2_masks_by_step.count(step_id) > 0);
        const auto& masks = state.g2_masks_by_step.at(step_id);
        EXPECT_TRUE(masks.has_active_processor);
        ASSERT_TRUE(masks.packed_allow_mask.defined());
        EXPECT_EQ(masks.packed_allow_mask[0][0].item<int32_t>(), static_cast<int32_t>(step_id + 10));
        EXPECT_EQ(state.fetch_timeouts_by_step.at(step_id), 12345);
    }
}

TEST(TpuExecutorTest, Spec2GraphWithoutXgrammarAndSyncDebugClamp) {
    SharedTestState       state;
    TpuWorkerCapabilities caps;
    caps.supports_async_forward            = true;
    caps.supports_2graph_spec              = true;
    caps.supports_future_map_target_verify = true;
    caps.max_in_flight                     = 4;
    caps.sync_debug                        = true;  // Must clamp effective_win to 1.
    caps.vocab_size                        = 64;

    auto xgrammar = std::make_unique<MockXgrammarOverlap>(&state);
    xgrammar->setHasActiveProcessor(false);

    TpuExecutor executor(std::make_unique<MockBatchBuilder>(
                             std::deque<TpuStepMode>{TpuStepMode::SPEC_2GRAPH, TpuStepMode::SPEC_2GRAPH}),
                         std::move(xgrammar),
                         std::make_unique<MockWorkerBridge>(&state, caps),
                         std::make_unique<MockStreamCommitter>(&state));

    // Step 1 must fetch & commit before returning because sync_debug clamps win -> 1.
    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    EXPECT_FALSE(executor.hasPendingAsyncWork());
    EXPECT_EQ(state.active_bookkeeping, 0);
    EXPECT_EQ(state.peak_worker_inflight, 1);

    // Step 2 also drains immediately.
    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    EXPECT_FALSE(executor.hasPendingAsyncWork());
    EXPECT_EQ(state.active_bookkeeping, 0);
    EXPECT_EQ(state.peak_worker_inflight, 1);
    EXPECT_TRUE(state.bookkeeping_order_ok);

    const std::vector<std::string> expected_events = {
        "submitG1(1)",
        "xgrammarLaunch(1)",
        "xgrammarAwait(1)",
        "submitG2(1)",
        "fetchG2(1)",
        "commit(1)",
        "submitG1(2)",
        "xgrammarLaunch(2)",
        "xgrammarAwait(2)",
        "submitG2(2)",
        "fetchG2(2)",
        "commit(2)",
    };
    EXPECT_EQ(state.events, expected_events);
    for (uint64_t step_id : {uint64_t{1}, uint64_t{2}}) {
        const auto& masks = state.g2_masks_by_step.at(step_id);
        EXPECT_FALSE(masks.has_active_processor);
        EXPECT_FALSE(masks.packed_allow_mask.defined());
    }
}

TEST(TpuExecutorTest, SyncFallbackDrainsFirstAndErrorTriggersReset) {
    SharedTestState       state;
    TpuWorkerCapabilities caps;
    caps.supports_async_forward            = true;
    caps.supports_2graph_spec              = true;
    caps.supports_future_map_target_verify = true;
    caps.max_in_flight                     = 2;
    caps.sync_debug                        = false;
    caps.vocab_size                        = 64;

    auto builder_ptr = std::make_unique<MockBatchBuilder>(
        std::deque<TpuStepMode>{TpuStepMode::SPEC_2GRAPH,
                                TpuStepMode::SYNC_FALLBACK,
                                TpuStepMode::SPEC_2GRAPH,
                                TpuStepMode::SPEC_2GRAPH,
                                TpuStepMode::SPEC_2GRAPH,
                                TpuStepMode::SPEC_2GRAPH,
                                TpuStepMode::SPEC_2GRAPH});
    auto bridge_ptr = std::make_unique<MockWorkerBridge>(&state, caps);
    MockWorkerBridge* bridge_raw = bridge_ptr.get();

    TpuExecutor executor(std::move(builder_ptr),
                         std::make_unique<MockXgrammarOverlap>(&state),
                         std::move(bridge_ptr),
                         std::make_unique<MockStreamCommitter>(&state));

    // Phase A: Step 1 stays in flight; Step 2 (SYNC_FALLBACK) must drain Step 1 before runSyncFallback.
    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    EXPECT_TRUE(executor.hasPendingAsyncWork());

    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    EXPECT_FALSE(executor.hasPendingAsyncWork());
    EXPECT_EQ(state.active_bookkeeping, 0);
    EXPECT_EQ(
        state.events,
        (std::vector<std::string>{
            "submitG1(1)",
            "xgrammarLaunch(1)",
            "xgrammarAwait(1)",
            "submitG2(1)",
            "fetchG2(1)",
            "commit(1)",
            "xgrammarLaunch(2)",
            "xgrammarAwait(2)",
            "runSyncFallback(2)",
            "commit(2)",
        }));

    // Phase B: Enqueue Step 3, then inject submitGraph2 failure on Step 4.
    state.events.clear();
    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    EXPECT_TRUE(executor.hasPendingAsyncWork());
    EXPECT_EQ(state.active_bookkeeping, 1);

    bridge_raw->setSubmitG2Error(absl::InternalError("injected submitG2 error"));
    absl::Status s4 = executor.process(makeNonEmptySchedule());
    EXPECT_FALSE(s4.ok());
    EXPECT_FALSE(executor.hasPendingAsyncWork());
    EXPECT_EQ(state.active_bookkeeping, 0);
    EXPECT_EQ(state.in_flight_on_worker, 0);
    EXPECT_EQ(state.xgrammar_cancel_cnt, 1);
    EXPECT_EQ(state.bridge_reset_cnt, 1);
    EXPECT_TRUE(state.bookkeeping_order_ok);
    EXPECT_EQ(
        state.events,
        (std::vector<std::string>{
            "submitG1(3)",
            "xgrammarLaunch(3)",
            "xgrammarAwait(3)",
            "submitG2(3)",
            "submitG1(4)",
            "xgrammarLaunch(4)",
            "xgrammarAwait(4)",
            "submitG2(4)",
            "xgrammarCancelAndDrain",
            "abortBatch(3)",
            "abortBatch(4)",
            "bridgeReset",
        }));

    // Subsequent step recovers and commits cleanly.
    state.events.clear();
    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    EXPECT_FALSE(executor.hasPendingAsyncWork());
    EXPECT_EQ(state.active_bookkeeping, 0);
    EXPECT_EQ(
        state.events,
        (std::vector<std::string>{
            "submitG1(5)",
            "xgrammarLaunch(5)",
            "xgrammarAwait(5)",
            "submitG2(5)",
            "fetchG2(5)",
            "commit(5)",
        }));

    // Phase C: Inject fetchGraph2 failure while draining Step 6, verify recovery & error code mapping.
    state.events.clear();
    state.aborted_steps.clear();
    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    EXPECT_TRUE(executor.hasPendingAsyncWork());

    bridge_raw->setFetchG2Error(absl::DeadlineExceededError("injected fetchG2 timeout"));
    absl::Status s_drain = executor.process(ScheduleOutput{});
    EXPECT_FALSE(s_drain.ok());
    EXPECT_EQ(s_drain.code(), absl::StatusCode::kDeadlineExceeded);
    EXPECT_FALSE(executor.hasPendingAsyncWork());
    EXPECT_EQ(state.active_bookkeeping, 0);
    EXPECT_EQ(state.in_flight_on_worker, 0);
    EXPECT_EQ(state.xgrammar_cancel_cnt, 2);
    EXPECT_EQ(state.bridge_reset_cnt, 2);
    EXPECT_TRUE(state.bookkeeping_order_ok);
    ASSERT_EQ(state.aborted_steps.size(), 1u);
    EXPECT_EQ(state.aborted_steps[0].first, 6u);
    EXPECT_EQ(state.aborted_steps[0].second, ErrorCode::DEADLINE_EXCEEDED);

    // Step 7 executes cleanly after fetch failure recovery.
    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(executor.finish().ok());
    EXPECT_FALSE(executor.hasPendingAsyncWork());
    EXPECT_EQ(state.active_bookkeeping, 0);
}

TEST(TpuExecutorTest, FinishDrainsAndBalancesBookkeeping) {
    SharedTestState       state;
    TpuWorkerCapabilities caps;
    caps.supports_async_forward            = true;
    caps.supports_2graph_spec              = true;
    caps.supports_future_map_target_verify = true;
    caps.max_in_flight                     = 3;
    caps.sync_debug                        = false;
    caps.vocab_size                        = 64;

    TpuExecutor executor(std::make_unique<MockBatchBuilder>(
                             std::deque<TpuStepMode>{TpuStepMode::NORMAL_DECODE, TpuStepMode::SPEC_2GRAPH}),
                         std::make_unique<MockXgrammarOverlap>(&state),
                         std::make_unique<MockWorkerBridge>(&state, caps),
                         std::make_unique<MockStreamCommitter>(&state));

    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(executor.process(makeNonEmptySchedule()).ok());
    EXPECT_TRUE(executor.hasPendingAsyncWork());
    EXPECT_EQ(executor.pendingRoundCount(), 2u);
    EXPECT_EQ(state.active_bookkeeping, 2);
    EXPECT_EQ(state.in_flight_on_worker, 2);

    ASSERT_TRUE(executor.finish().ok());
    EXPECT_FALSE(executor.hasPendingAsyncWork());
    EXPECT_EQ(executor.pendingRoundCount(), 0u);
    EXPECT_EQ(state.active_bookkeeping, 0);
    EXPECT_EQ(state.in_flight_on_worker, 0);
    EXPECT_TRUE(state.bookkeeping_order_ok);
    EXPECT_EQ(state.committed_steps, (std::vector<uint64_t>{1, 2}));
    EXPECT_EQ(
        state.events,
        (std::vector<std::string>{
            "submitG1(1)",
            "submitG1(2)",
            "xgrammarLaunch(2)",
            "xgrammarAwait(2)",
            "submitG2(2)",
            "fetchNormal(1)",
            "commit(1)",
            "fetchG2(2)",
            "commit(2)",
        }));
}

}  // namespace
}  // namespace tpu
}  // namespace rtp_llm
