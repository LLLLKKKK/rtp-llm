// Non-spec 1-graph path inside TpuExecutor (mock bridge): async depth 2 with zero Graph 2 calls,
// plain sync models via SYNC_FALLBACK, xgrammar only where required, recoverable request errors,
// and the TPU routing predicate.
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "rtp_llm/cpp/normal_engine/tpu/TpuRouting.h"
#include "rtp_llm/cpp/normal_engine/tpu/test/TpuExecutorMocks.h"

namespace rtp_llm {
namespace tpu {
namespace {

using namespace testing_mocks;
using Events = std::vector<std::string>;

TpuWorkerCapabilities asyncCaps(int32_t max_in_flight = 2) {
    TpuWorkerCapabilities caps;
    caps.supports_async_forward = true;
    caps.max_in_flight          = max_in_flight;
    caps.vocab_size             = 64;
    return caps;
}

struct Harness {
    SharedTestState              state;
    MockBatchBuilder*            builder  = nullptr;
    MockWorkerBridge*            bridge   = nullptr;
    MockXgrammarOverlap*         xgrammar = nullptr;
    std::unique_ptr<TpuExecutor> executor;

    explicit Harness(const TpuWorkerCapabilities& caps) {
        auto b   = std::make_unique<MockBatchBuilder>(std::deque<TpuStepMode>{});
        auto x   = std::make_unique<MockXgrammarOverlap>(&state);
        auto w   = std::make_unique<MockWorkerBridge>(&state, caps);
        builder  = b.get();
        xgrammar = x.get();
        bridge   = w.get();
        executor = std::make_unique<TpuExecutor>(
            std::move(b), std::move(x), std::move(w), std::make_unique<MockStreamCommitter>(&state));
    }
};

TEST(TpuExecutorNonSpecTest, AsyncOneGraphDecodeKeepsDepth2WithoutGraph2) {
    Harness h(asyncCaps(2));
    for (int i = 0; i < 4; ++i) {
        h.builder->pushMode(i == 0 ? TpuStepMode::NORMAL_PREFILL : TpuStepMode::NORMAL_DECODE);
    }

    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    }
    EXPECT_EQ(h.executor->pendingRoundCount(), 1u);  // depth 2: one round stays in flight
    EXPECT_EQ(h.state.peak_worker_inflight, 2);
    ASSERT_TRUE(h.executor->finish().ok());

    EXPECT_EQ(h.state.events,
              (Events{"submitG1(1)",
                      "submitG1(2)",
                      "fetchNormal(1)",
                      "commit(1)",
                      "submitG1(3)",
                      "fetchNormal(2)",
                      "commit(2)",
                      "submitG1(4)",
                      "fetchNormal(3)",
                      "commit(3)",
                      "fetchNormal(4)",
                      "commit(4)"}));
    EXPECT_TRUE(h.state.g2_handle_to_step.empty());  // zero Graph 2 submits
    EXPECT_EQ(h.state.xgrammar_launch_cnt, 0);       // no mask work on the greedy async path
    EXPECT_EQ(h.state.committed_steps, (std::vector<uint64_t>{1, 2, 3, 4}));
    EXPECT_EQ(h.state.active_bookkeeping, 0);
    EXPECT_TRUE(h.state.bookkeeping_order_ok);
}

TEST(TpuExecutorNonSpecTest, PlainSyncModelRunsEveryStepThroughSyncFallback) {
    TpuWorkerCapabilities caps;  // supports_async_forward == false -> effective window 1
    caps.vocab_size = 64;
    Harness h(caps);
    h.builder->pushMode(TpuStepMode::SYNC_FALLBACK);
    h.builder->pushMode(TpuStepMode::SYNC_FALLBACK);

    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    EXPECT_FALSE(h.executor->hasPendingAsyncWork());
    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    EXPECT_FALSE(h.executor->hasPendingAsyncWork());

    EXPECT_EQ(h.state.events,
              (Events{"xgrammarLaunch(1)",
                      "xgrammarAwait(1)",
                      "runSyncFallback(1)",
                      "commit(1)",
                      "xgrammarLaunch(2)",
                      "xgrammarAwait(2)",
                      "runSyncFallback(2)",
                      "commit(2)"}));
    EXPECT_EQ(h.state.peak_worker_inflight, 0);  // never touched the async FIFO
    EXPECT_TRUE(h.state.g1_calls.empty());
    EXPECT_EQ(h.state.committed_steps, (std::vector<uint64_t>{1, 2}));
}

TEST(TpuExecutorNonSpecTest, SyncFallbackAmongAsyncNormalRoundsDrainsFirst) {
    Harness h(asyncCaps(2));
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);
    h.builder->pushMode(TpuStepMode::SYNC_FALLBACK);  // e.g. grammar mask needs committed state
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);

    for (int i = 0; i < 3; ++i) {
        ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    }
    ASSERT_TRUE(h.executor->finish().ok());
    EXPECT_EQ(h.state.events,
              (Events{"submitG1(1)",
                      "fetchNormal(1)",
                      "commit(1)",
                      "xgrammarLaunch(2)",
                      "xgrammarAwait(2)",
                      "runSyncFallback(2)",
                      "commit(2)",
                      "submitG1(3)",
                      "fetchNormal(3)",
                      "commit(3)"}));
}

TEST(TpuExecutorNonSpecTest, ModelRequestErrorFailsOnlyCurrentBatchAndKeepsEngineRunning) {
    Harness h(asyncCaps(2));
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);
    h.builder->pushMode(TpuStepMode::NORMAL_DECODE);

    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());  // round 1 in flight
    h.bridge->setSubmitG1ThrowOnce(true);
    // Step 2 throws ModelRequestError at submit: both batches fail, the engine loop keeps going.
    absl::Status st = h.executor->process(makeNonEmptySchedule());
    EXPECT_TRUE(st.ok()) << st;
    EXPECT_FALSE(h.executor->hasPendingAsyncWork());
    EXPECT_EQ(h.state.bridge_reset_cnt, 1);
    EXPECT_EQ(h.state.xgrammar_cancel_cnt, 1);
    ASSERT_EQ(h.state.aborted_steps.size(), 2u);
    EXPECT_EQ(h.state.aborted_steps[0].first, 1u);
    EXPECT_EQ(h.state.aborted_steps[1].first, 2u);
    EXPECT_EQ(h.state.active_bookkeeping, 0);
    EXPECT_TRUE(h.state.bookkeeping_order_ok);

    // The next step runs cleanly.
    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    ASSERT_TRUE(h.executor->finish().ok());
    EXPECT_EQ(h.state.committed_steps, (std::vector<uint64_t>{3}));
}

TEST(TpuExecutorNonSpecTest, RecoverableStatusAndFetchTimeThrowAreRecoverableOthersFatal) {
    Harness h(asyncCaps(2));
    for (int i = 0; i < 6; ++i) {
        h.builder->pushMode(TpuStepMode::NORMAL_DECODE);
    }

    // Recoverable status from the bridge (python recoverable_forward_error_type): engine continues.
    h.bridge->setSubmitG1Error(markRecoverable(absl::InternalError("WorkerRequestError: bad request")));
    EXPECT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    ASSERT_EQ(h.state.aborted_steps.size(), 1u);
    EXPECT_EQ(h.state.bridge_reset_cnt, 1);

    // ModelRequestError thrown while draining an older round (fetch): all rounds failed, OK.
    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    h.bridge->setFetchNormalThrowOnce(true);
    EXPECT_TRUE(h.executor->process(ScheduleOutput{}).ok());
    EXPECT_FALSE(h.executor->hasPendingAsyncWork());
    EXPECT_EQ(h.state.bridge_reset_cnt, 2);
    EXPECT_EQ(h.state.active_bookkeeping, 0);

    // finish() maps a recoverable drain failure to OK as well.
    ASSERT_TRUE(h.executor->process(makeNonEmptySchedule()).ok());
    h.bridge->setFetchNormalError(markRecoverable(absl::DeadlineExceededError("recoverable timeout")));
    EXPECT_TRUE(h.executor->finish().ok());
    EXPECT_FALSE(h.executor->hasPendingAsyncWork());

    // A non-recoverable error keeps its status (fatal for the engine) after cleaning up.
    h.bridge->setSubmitG1Error(absl::InternalError("fifo poisoned"));
    absl::Status fatal = h.executor->process(makeNonEmptySchedule());
    EXPECT_FALSE(fatal.ok());
    EXPECT_FALSE(isRecoverableStatus(fatal));
    EXPECT_FALSE(h.executor->hasPendingAsyncWork());
    EXPECT_EQ(h.state.active_bookkeeping, 0);
    EXPECT_TRUE(h.state.bookkeeping_order_ok);
}

TEST(TpuExecutorNonSpecTest, RecoverableMarkerRoundTripAndPpFailFastPredicate) {
    EXPECT_FALSE(isRecoverableStatus(absl::OkStatus()));
    EXPECT_FALSE(isRecoverableStatus(absl::InternalError("plain")));
    absl::Status marked = markRecoverable(absl::DeadlineExceededError("slow"));
    EXPECT_TRUE(isRecoverableStatus(marked));
    EXPECT_EQ(marked.code(), absl::StatusCode::kDeadlineExceeded);
    EXPECT_TRUE(markRecoverable(absl::OkStatus()).ok());

    // NormalEngine::initExecutor fails fast on TPU when pp_size > 1.
    EXPECT_TRUE(tpuPipelineParallelismSupported(0));
    EXPECT_TRUE(tpuPipelineParallelismSupported(1));
    EXPECT_FALSE(tpuPipelineParallelismSupported(2));
    EXPECT_FALSE(tpuPipelineParallelismSupported(8));
}

}  // namespace
}  // namespace tpu
}  // namespace rtp_llm
