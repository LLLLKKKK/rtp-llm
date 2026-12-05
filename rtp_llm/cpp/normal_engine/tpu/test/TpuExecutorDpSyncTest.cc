// DP step-sync protocol tests for TpuExecutor (mock bridge): noop skip, all_idle, drain_first +
// resubmit, depth-2 spec pipelining, xgrammar only for real rows, and D == 1 unchanged.
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "rtp_llm/cpp/normal_engine/tpu/test/TpuExecutorMocks.h"

namespace rtp_llm {
namespace tpu {
namespace {

using namespace testing_mocks;
using Events = std::vector<std::string>;

TpuWorkerCapabilities dpCaps(int32_t max_in_flight = 2) {
    TpuWorkerCapabilities caps;
    caps.supports_async_forward            = true;
    caps.supports_2graph_spec              = true;
    caps.supports_future_map_target_verify = true;
    caps.max_in_flight                     = max_in_flight;
    caps.vocab_size                        = 64;
    caps.needs_dp_step_sync                = true;
    return caps;
}

struct Harness {
    SharedTestState   state;
    MockBatchBuilder* builder = nullptr;
    MockWorkerBridge* bridge  = nullptr;
    MockXgrammarOverlap* xgrammar = nullptr;
    std::unique_ptr<TpuExecutor> executor;

    explicit Harness(const TpuWorkerCapabilities& caps) {
        auto b = std::make_unique<MockBatchBuilder>(std::deque<TpuStepMode>{});
        auto x = std::make_unique<MockXgrammarOverlap>(&state);
        auto w = std::make_unique<MockWorkerBridge>(&state, caps);
        builder  = b.get();
        xgrammar = x.get();
        bridge   = w.get();
        executor = std::make_unique<TpuExecutor>(
            std::move(b), std::move(x), std::move(w), std::make_unique<MockStreamCommitter>(&state));
    }
};

TEST(TpuExecutorDpSyncTest, NoopAllIdleWithoutInFlightSubmitsNothingAndCommitsNothing) {
    Harness h(dpCaps());
    h.builder->pushNoop();
    h.bridge->pushG1Sync(StepSyncInfo{/*all_idle=*/true, false, false});

    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());

    EXPECT_EQ(h.state.events, (Events{"submitG1(1)"}));
    ASSERT_EQ(h.state.g1_calls.size(), 1u);
    EXPECT_TRUE(h.state.g1_calls[0].is_noop);
    EXPECT_FALSE(h.executor->hasPendingAsyncWork());  // no InFlightRound for an idle epoch
    EXPECT_EQ(h.state.in_flight_on_worker, 0);
    EXPECT_EQ(h.state.xgrammar_launch_cnt, 0);
    EXPECT_EQ(h.state.begin_count, 0);  // noop owns no streams: no async bookkeeping
    EXPECT_TRUE(h.state.committed_steps.empty());
    EXPECT_EQ(h.state.bridge_reset_cnt, 0);
}

TEST(TpuExecutorDpSyncTest, NoopAllIdleDrainsOldestInFlightRound) {
    Harness h(dpCaps());
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);
    h.builder->pushNoop();
    h.builder->pushNoop();
    h.bridge->pushG1Sync(StepSyncInfo{});                                 // step 1: real round
    h.bridge->pushG1Sync(StepSyncInfo{/*all_idle=*/true, false, false});  // step 2: all idle
    h.bridge->pushG1Sync(StepSyncInfo{/*all_idle=*/true, false, false});  // step 3: all idle, nothing left

    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    EXPECT_EQ(h.executor->pendingRoundCount(), 1u);

    // all_idle keeps pipelining progress: the oldest round is fetched + committed, none is added.
    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    EXPECT_EQ(h.executor->pendingRoundCount(), 0u);
    EXPECT_EQ(h.state.committed_steps, (std::vector<uint64_t>{1}));
    EXPECT_EQ(h.state.events, (Events{"submitG1(1)", "submitG1(2)", "fetchNormal(1)", "commit(1)"}));

    // all_idle with nothing in flight is a pure OK.
    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    EXPECT_EQ(h.state.events.size(), 5u);
    EXPECT_EQ(h.state.active_bookkeeping, 0);
    EXPECT_TRUE(h.state.bookkeeping_order_ok);
}

TEST(TpuExecutorDpSyncTest, NoopInNonIdleEpochJoinsPipelineButNeverCommits) {
    Harness h(dpCaps());
    h.builder->pushNoop();
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);
    // Step 1: another rank has rows -> real handle, 0-row slice for us.

    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    EXPECT_EQ(h.executor->pendingRoundCount(), 1u);
    EXPECT_EQ(h.state.begin_count, 0);
    EXPECT_EQ(h.state.in_flight_on_worker, 1);

    // Step 2 (real) overlaps; the noop round is fetched (frees the coordinator entry) but not committed.
    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(h.executor->finish().ok());
    EXPECT_EQ(h.state.events,
              (Events{"submitG1(1)", "submitG1(2)", "fetchNormal(1)", "fetchNormal(2)", "commit(2)"}));
    EXPECT_EQ(h.state.committed_steps, (std::vector<uint64_t>{2}));
    EXPECT_EQ(h.state.xgrammar_launch_cnt, 0);
    EXPECT_EQ(h.state.active_bookkeeping, 0);
    EXPECT_EQ(h.state.in_flight_on_worker, 0);
}

TEST(TpuExecutorDpSyncTest, NoopRankJoinsGraph2BarrierOfSpecEpochWithoutXgrammar) {
    Harness h(dpCaps());
    h.builder->pushNoop();
    h.bridge->pushG1Sync(StepSyncInfo{false, false, /*spec_round=*/true});

    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(h.executor->finish().ok());

    EXPECT_EQ(h.state.events, (Events{"submitG1(1)", "submitG2Noop(1)", "fetchG2(1)"}));
    EXPECT_EQ(h.state.xgrammar_launch_cnt, 0);
    EXPECT_TRUE(h.state.committed_steps.empty());
    EXPECT_TRUE(h.state.aborted_steps.empty());
    EXPECT_EQ(h.state.in_flight_on_worker, 0);
}

TEST(TpuExecutorDpSyncTest, DrainFirstDrainsAllThenResubmitsSameEpoch) {
    Harness h(dpCaps());
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);
    h.builder->pushMode(TpuStepMode::SPEC_2GRAPH);
    h.bridge->pushG1Sync(StepSyncInfo{});                                 // step 1: plain
    h.bridge->pushG1Sync(StepSyncInfo{false, /*drain_first=*/true, false});  // step 2 attempt 0
    // step 2 attempt 1: default ack

    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());

    EXPECT_EQ(h.state.events,
              (Events{"submitG1(1)",
                      "submitG1(2)",   // attempt 0 -> drain_first
                      "fetchNormal(1)",
                      "commit(1)",     // drainAll before the resubmit
                      "submitG1(2)",   // attempt 1, same epoch/step
                      "xgrammarLaunch(2)",
                      "xgrammarAwait(2)",
                      "submitG2(2)"}));
    ASSERT_EQ(h.state.g1_calls.size(), 3u);
    EXPECT_EQ(h.state.g1_calls[1].step_id, 2u);
    EXPECT_EQ(h.state.g1_calls[2].step_id, 2u);
    EXPECT_EQ(h.state.g1_calls[1].attempt, 0);
    EXPECT_EQ(h.state.g1_calls[2].attempt, 1);
    // Phase switch (normal -> spec) with a round in flight is hinted via needs_drain.
    EXPECT_TRUE(h.state.g1_calls[1].needs_drain);
    EXPECT_EQ(h.state.g1_calls[1].in_flight, 1);
    EXPECT_EQ(h.state.g1_calls[2].in_flight, 0);
    EXPECT_EQ(h.state.begin_count, 2);  // bookkeeping begun once per step, not per attempt
    EXPECT_EQ(h.executor->pendingRoundCount(), 1u);
    ASSERT_TRUE(h.executor->finish().ok());
    EXPECT_EQ(h.state.committed_steps, (std::vector<uint64_t>{1, 2}));
    EXPECT_EQ(h.state.active_bookkeeping, 0);
    EXPECT_TRUE(h.state.bookkeeping_order_ok);
}

TEST(TpuExecutorDpSyncTest, DrainFirstOnNoopRankDrainsThenResubmitsNoop) {
    Harness h(dpCaps());
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);
    h.builder->pushNoop();
    h.bridge->pushG1Sync(StepSyncInfo{});
    h.bridge->pushG1Sync(StepSyncInfo{false, /*drain_first=*/true, false});
    h.bridge->pushG1Sync(StepSyncInfo{/*all_idle=*/true, false, false});  // after drain: all idle

    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());

    EXPECT_EQ(h.state.events,
              (Events{"submitG1(1)", "submitG1(2)", "fetchNormal(1)", "commit(1)", "submitG1(2)"}));
    EXPECT_FALSE(h.executor->hasPendingAsyncWork());
    EXPECT_EQ(h.state.committed_steps, (std::vector<uint64_t>{1}));
}

TEST(TpuExecutorDpSyncTest, DrainFirstRetryBudgetExhaustionIsRecoverable) {
    Harness h(dpCaps());
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);
    h.bridge->setAlwaysDrainFirst(true);

    absl::Status st = h.executor->process(makeNonEmptySchedule());
    EXPECT_FALSE(st.ok());
    EXPECT_FALSE(h.executor->hasPendingAsyncWork());
    EXPECT_EQ(h.state.bridge_reset_cnt, 1);
    ASSERT_EQ(h.state.aborted_steps.size(), 1u);
    EXPECT_EQ(h.state.aborted_steps[0].first, 1u);
    EXPECT_EQ(h.state.active_bookkeeping, 0);
    EXPECT_TRUE(h.state.bookkeeping_order_ok);
    EXPECT_GE(h.state.g1_calls.size(), 2u);
}

TEST(TpuExecutorDpSyncTest, SyncFallbackIsHintedAndResubmitsOnDrainFirst) {
    Harness h(dpCaps());
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);
    h.builder->pushMode(TpuStepMode::SYNC_FALLBACK);
    h.bridge->setSyncFallbackDrainFirstCount(1);

    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());

    EXPECT_FALSE(h.executor->hasPendingAsyncWork());
    EXPECT_EQ(h.state.events,
              (Events{"submitG1(1)",
                      "fetchNormal(1)",
                      "commit(1)",  // SYNC_FALLBACK drains strictly first
                      "xgrammarLaunch(2)",
                      "xgrammarAwait(2)",
                      "runSyncFallback(2)",
                      "runSyncFallback(2)",  // drain_first -> same epoch, attempt 1
                      "commit(2)"}));
    ASSERT_EQ(h.state.sync_calls.size(), 2u);
    EXPECT_TRUE(h.state.sync_calls[0].needs_drain);
    EXPECT_EQ(h.state.sync_calls[0].attempt, 0);
    EXPECT_EQ(h.state.sync_calls[1].attempt, 1);
    EXPECT_EQ(h.state.sync_calls[1].in_flight, 0);
    EXPECT_EQ(h.state.committed_steps, (std::vector<uint64_t>{1, 2}));
    EXPECT_EQ(h.state.active_bookkeeping, 0);
}

TEST(TpuExecutorDpSyncTest, SpecDepth2PipelinePreservedAndXgrammarOnlyForRealRows) {
    Harness h(dpCaps(/*max_in_flight=*/2));
    h.builder->pushMode(TpuStepMode::SPEC_2GRAPH);
    h.builder->pushNoop();  // another rank runs spec this epoch
    h.builder->pushMode(TpuStepMode::SPEC_2GRAPH);
    h.bridge->pushG1Sync(StepSyncInfo{});
    h.bridge->pushG1Sync(StepSyncInfo{false, false, /*spec_round=*/true});
    h.bridge->pushG1Sync(StepSyncInfo{});

    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    EXPECT_EQ(h.state.peak_worker_inflight, 2);  // Graph1+Graph2 of two epochs overlap (depth 2)
    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(h.executor->finish().ok());

    EXPECT_EQ(h.state.events,
              (Events{"submitG1(1)",
                      "xgrammarLaunch(1)",
                      "xgrammarAwait(1)",
                      "submitG2(1)",
                      "submitG1(2)",
                      "submitG2Noop(2)",  // noop epoch: no xgrammar work
                      "fetchG2(1)",
                      "commit(1)",
                      "submitG1(3)",
                      "xgrammarLaunch(3)",
                      "xgrammarAwait(3)",
                      "submitG2(3)",
                      "fetchG2(2)",  // noop round: fetched, never committed
                      "fetchG2(3)",
                      "commit(3)"}));
    EXPECT_EQ(h.state.xgrammar_launch_cnt, 2);  // real rows only
    EXPECT_EQ(h.state.committed_steps, (std::vector<uint64_t>{1, 3}));
    // spec -> spec never asks the coordinator to drain.
    for (const auto& call : h.state.g1_calls) {
        EXPECT_FALSE(call.needs_drain);
    }
    EXPECT_EQ(h.state.begin_count, 2);
    EXPECT_EQ(h.state.active_bookkeeping, 0);
    EXPECT_TRUE(h.state.bookkeeping_order_ok);
}

TEST(TpuExecutorDpSyncTest, PoisonRecoveryDoesNotAbortNoopRounds) {
    Harness h(dpCaps());
    h.builder->pushNoop();
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);
    h.bridge->setFetchNormalError(absl::DeadlineExceededError("injected fetch timeout"));

    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());  // noop round in flight
    // Step 2 overlaps; draining the oldest (noop) round hits the injected error.
    absl::Status st = h.executor->process(makeNonEmptySchedule());
    EXPECT_FALSE(st.ok());
    EXPECT_FALSE(h.executor->hasPendingAsyncWork());
    EXPECT_EQ(h.state.bridge_reset_cnt, 1);
    ASSERT_EQ(h.state.aborted_steps.size(), 1u);  // only the real round is aborted
    EXPECT_EQ(h.state.aborted_steps[0].first, 2u);
    EXPECT_EQ(h.state.active_bookkeeping, 0);
    EXPECT_TRUE(h.state.bookkeeping_order_ok);

    // Next step recovers cleanly.
    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(h.executor->finish().ok());
    EXPECT_EQ(h.state.committed_steps, (std::vector<uint64_t>{3}));
}

TEST(TpuExecutorDpSyncTest, SingleDpBehaviourUnchangedWhenStepSyncNotNeeded) {
    TpuWorkerCapabilities caps = dpCaps();
    caps.needs_dp_step_sync    = false;  // D == 1
    Harness h(caps);
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);
    h.builder->pushMode(TpuStepMode::SPEC_2GRAPH);
    h.builder->pushMode(TpuStepMode::SYNC_FALLBACK);

    for (int i = 0; i < 3; ++i) {
        ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    }
    ASSERT_TRUE(h.executor->finish().ok());

    EXPECT_EQ(h.state.events,
              (Events{"submitG1(1)",
                      "submitG1(2)",
                      "xgrammarLaunch(2)",
                      "xgrammarAwait(2)",
                      "submitG2(2)",
                      "fetchNormal(1)",
                      "commit(1)",
                      "fetchG2(2)",
                      "commit(2)",
                      "xgrammarLaunch(3)",
                      "xgrammarAwait(3)",
                      "runSyncFallback(3)",
                      "commit(3)"}));
    // No drain hints / barrier metadata are produced without the DP protocol.
    for (const auto& call : h.state.g1_calls) {
        EXPECT_FALSE(call.needs_drain);
        EXPECT_FALSE(call.is_noop);
        EXPECT_EQ(call.attempt, 0);
    }
    for (const auto& call : h.state.sync_calls) {
        EXPECT_FALSE(call.needs_drain);
    }
}

}  // namespace
}  // namespace tpu
}  // namespace rtp_llm
