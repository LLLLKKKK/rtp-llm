#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_set>
#include <vector>

#include "gtest/gtest.h"
#include "torch/torch.h"

#include "rtp_llm/cpp/models/logits_processor/BaseLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuStepTypes.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuXgrammarOverlap.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"

namespace rtp_llm {
namespace tpu {
namespace {

class MockSpecVerifyProcessor final : public BaseLogitsProcessor {
public:
    MockSpecVerifyProcessor(int32_t masked_token, int32_t cap, bool fail = false):
        masked_token_(masked_token), cap_(cap), fail_(fail) {}

    std::optional<ErrorInfo> process(const SamplerInputs&, size_t, size_t) override {
        return std::nullopt;
    }
    void                     updateMultiSeqStatus(const std::vector<int>&) override {}
    std::optional<ErrorInfo> updateStatus(const torch::Tensor&, int32_t) override {
        return std::nullopt;
    }

    MtpProcessorCapability mtpCapability() const override {
        return {MtpProcessorMode::SPEC_VERIFY, "mock spec verify"};
    }

    ErrorResult<int> prepareSpeculative(const SpecLogitsProcessorRequest& request) override {
        last_thread_id_.store(std::this_thread::get_id(), std::memory_order_release);
        calls_.fetch_add(1, std::memory_order_acq_rel);

        if (start_promise_ != nullptr) {
            start_promise_->set_value();
            start_promise_ = nullptr;
        }
        if (gate_future_.valid()) {
            gate_future_.wait();
        }

        if (fail_) {
            return ErrorResult<int>(ErrorCode::INVALID_PARAMS, "mock processor failure");
        }
        if (masked_token_ >= 0 && static_cast<size_t>(masked_token_) < request.vocab_size) {
            for (int row = 0; row <= request.propose_step; ++row) {
                int32_t* row_ptr = request.bitmask_cpu_out + static_cast<size_t>(row) * request.bitmask_size_int32;
                row_ptr[masked_token_ / 32] &= ~(1 << (masked_token_ % 32));
            }
        }
        return ErrorResult<int>(int(cap_));
    }

    void blockUntilReleased(std::promise<void>& started, std::shared_future<void> release_gate) {
        start_promise_ = &started;
        gate_future_   = std::move(release_gate);
    }

    std::thread::id lastThreadId() const {
        return last_thread_id_.load(std::memory_order_acquire);
    }
    int calls() const {
        return calls_.load(std::memory_order_acquire);
    }

private:
    int32_t                       masked_token_;
    int32_t                       cap_;
    bool                          fail_;
    std::promise<void>*           start_promise_ = nullptr;
    std::shared_future<void>      gate_future_;
    std::atomic<std::thread::id>  last_thread_id_{};
    std::atomic<int>              calls_{0};
};

bool isBitAllowed(const torch::Tensor& packed_mask, int64_t row, int32_t token_id) {
    const uint32_t word = static_cast<uint32_t>(packed_mask[row][token_id / 32].item<int32_t>());
    return ((word >> (token_id % 32)) & 1U) != 0U;
}

TpuStepBatch makeSpecBatch(size_t                                               num_streams,
                           int32_t                                              propose_step,
                           int32_t                                              vocab_size,
                           const std::vector<std::vector<BaseLogitsProcessorPtr>>& processors_per_stream) {
    TpuStepBatch batch;
    batch.step_id      = 1;
    batch.mode         = TpuStepMode::SPEC_2GRAPH;
    batch.propose_step = propose_step;
    batch.vocab_size   = vocab_size;
    batch.draft_tokens =
        torch::arange(static_cast<int64_t>(num_streams) * propose_step, torch::kInt32)
            .reshape({static_cast<int64_t>(num_streams), propose_step});
    batch.streams.resize(num_streams);
    for (size_t i = 0; i < num_streams; ++i) {
        batch.streams[i].stream_id              = static_cast<int64_t>(100 + i);
        batch.streams[i].propose_step           = propose_step;
        batch.streams[i].spec_verify_processors = processors_per_stream[i];
    }
    return batch;
}

TEST(TpuXgrammarOverlapTest, ZeroActiveProcessorsUsesFastPath) {
    TpuXgrammarOverlap overlap;
    TpuStepBatch       batch = makeSpecBatch(/*num_streams=*/2, /*propose_step=*/2, /*vocab_size=*/64, {{}, {}});

    overlap.launchAsync(batch);
    auto result_or = overlap.awaitResult();
    ASSERT_TRUE(result_or.ok()) << result_or.status();

    const auto& masks = result_or.value();
    EXPECT_FALSE(masks.has_active_processor);
    EXPECT_FALSE(masks.packed_allow_mask.defined());
    EXPECT_FALSE(masks.logits_row_indices.defined());
    EXPECT_FALSE(masks.spec_cap.defined());
    EXPECT_TRUE(masks.processor_errors.empty());
}

TEST(TpuXgrammarOverlapTest, ExecutesOffCallerThreadAndComputesBitmaskAndSpecCap) {
    TpuXgrammarOverlap overlap;
    const auto         caller_tid = std::this_thread::get_id();

    auto proc  = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/35, /*cap=*/1);
    auto batch = makeSpecBatch(/*num_streams=*/2, /*propose_step=*/2, /*vocab_size=*/48, {{}, {proc}});

    overlap.launchAsync(batch);
    auto masks_or = overlap.awaitResult();
    ASSERT_TRUE(masks_or.ok()) << masks_or.status();
    const auto& masks = masks_or.value();

    EXPECT_EQ(proc->calls(), 1);
    EXPECT_NE(proc->lastThreadId(), caller_tid);
    EXPECT_TRUE(masks.has_active_processor);
    ASSERT_TRUE(masks.packed_allow_mask.defined());
    ASSERT_TRUE(masks.logits_row_indices.defined());
    ASSERT_TRUE(masks.spec_cap.defined());
    EXPECT_TRUE(masks.packed_allow_mask.device().is_cpu());
    EXPECT_TRUE(masks.packed_allow_mask.is_contiguous());

    // Stream 1 occupies compact rows 0..2 mapped to global verify rows 3..5.
    EXPECT_EQ(masks.packed_allow_mask.sizes().vec(), (std::vector<int64_t>{3, 2}));
    EXPECT_EQ(masks.logits_row_indices.sizes().vec(), (std::vector<int64_t>{3}));
    EXPECT_EQ(masks.logits_row_indices[0].item<int32_t>(), 3);
    EXPECT_EQ(masks.logits_row_indices[1].item<int32_t>(), 4);
    EXPECT_EQ(masks.logits_row_indices[2].item<int32_t>(), 5);

    for (int64_t r = 0; r < 3; ++r) {
        EXPECT_FALSE(isBitAllowed(masks.packed_allow_mask, r, 35));
        EXPECT_TRUE(isBitAllowed(masks.packed_allow_mask, r, 34));
    }
    EXPECT_EQ(masks.spec_cap[0].item<int32_t>(), 2);
    EXPECT_EQ(masks.spec_cap[1].item<int32_t>(), 1);
}

TEST(TpuXgrammarOverlapTest, DeepClonesAcrossConsecutiveOverlappedLaunches) {
    TpuXgrammarOverlap overlap;

    auto proc_a = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/5, /*cap=*/1);
    auto proc_b = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/19, /*cap=*/2);

    auto batch_a = makeSpecBatch(/*num_streams=*/1, /*propose_step=*/2, /*vocab_size=*/64, {{proc_a}});
    auto batch_b = makeSpecBatch(/*num_streams=*/2, /*propose_step=*/2, /*vocab_size=*/64, {{proc_b}, {}});

    // Queue both back-to-back before awaiting so worker runs B directly after A.
    overlap.launchAsync(batch_a);
    overlap.launchAsync(batch_b);

    auto a_or = overlap.awaitResult();
    auto b_or = overlap.awaitResult();
    ASSERT_TRUE(a_or.ok());
    ASSERT_TRUE(b_or.ok());

    const auto& a = a_or.value();
    const auto& b = b_or.value();

    EXPECT_NE(a.packed_allow_mask.data_ptr(), b.packed_allow_mask.data_ptr());
    EXPECT_NE(a.logits_row_indices.data_ptr(), b.logits_row_indices.data_ptr());
    EXPECT_NE(a.spec_cap.data_ptr(), b.spec_cap.data_ptr());

    // Batch A's cloned snapshot must remain completely intact despite batch B reuse.
    EXPECT_FALSE(isBitAllowed(a.packed_allow_mask, 0, 5));
    EXPECT_TRUE(isBitAllowed(a.packed_allow_mask, 0, 19));
    EXPECT_EQ(a.spec_cap[0].item<int32_t>(), 1);

    EXPECT_FALSE(isBitAllowed(b.packed_allow_mask, 0, 19));
    EXPECT_TRUE(isBitAllowed(b.packed_allow_mask, 0, 5));
    EXPECT_EQ(b.spec_cap[0].item<int32_t>(), 2);
}

TEST(TpuXgrammarOverlapTest, ForwardsProcessorErrorsPerStream) {
    TpuXgrammarOverlap overlap;
    auto               bad_proc  = std::make_shared<MockSpecVerifyProcessor>(-1, 2, /*fail=*/true);
    auto               good_proc = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/3, /*cap=*/2);

    auto batch = makeSpecBatch(/*num_streams=*/2, /*propose_step=*/2, /*vocab_size=*/32, {{bad_proc}, {good_proc}});
    overlap.launchAsync(batch);

    auto masks_or = overlap.awaitResult();
    ASSERT_TRUE(masks_or.ok());
    const auto& masks = masks_or.value();

    ASSERT_EQ(masks.processor_errors.size(), 2U);
    ASSERT_TRUE(masks.processor_errors[0].has_value());
    EXPECT_EQ(masks.processor_errors[0]->code(), ErrorCode::INVALID_PARAMS);
    EXPECT_FALSE(masks.processor_errors[1].has_value());
    EXPECT_EQ(masks.spec_cap[0].item<int32_t>(), 0);
    EXPECT_EQ(masks.spec_cap[1].item<int32_t>(), 2);
}

TEST(TpuXgrammarOverlapTest, CancelAndDrainSynchronizesInFlightAndRecovers) {
    TpuXgrammarOverlap overlap;

    std::promise<void>       started;
    std::promise<void>       release;
    std::shared_future<void> release_future = release.get_future().share();

    auto slow_proc   = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/2, /*cap=*/1);
    auto queued_proc = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/4, /*cap=*/1);
    slow_proc->blockUntilReleased(started, release_future);

    overlap.launchAsync(makeSpecBatch(1, 1, 32, {{slow_proc}}));
    started.get_future().wait();

    // Enqueue a second task behind the busy worker, then cancelAndDrain.
    overlap.launchAsync(makeSpecBatch(1, 1, 32, {{queued_proc}}));

    std::atomic<bool> drained{false};
    std::thread       drainer([&]() {
        overlap.cancelAndDrain();
        drained.store(true, std::memory_order_release);
    });

    while (overlap.queuedWorkCount() > 0) {
        std::this_thread::yield();
    }

    // Release the in-flight worker task; drainer must finish without running queued_proc.
    release.set_value();
    drainer.join();
    EXPECT_TRUE(drained.load(std::memory_order_acquire));
    EXPECT_EQ(slow_proc->calls(), 1);
    EXPECT_EQ(queued_proc->calls(), 0);

    // Instance remains healthy after cancelAndDrain().
    auto recovery_proc = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/7, /*cap=*/1);
    overlap.launchAsync(makeSpecBatch(1, 1, 32, {{recovery_proc}}));
    auto res_or = overlap.awaitResult();
    ASSERT_TRUE(res_or.ok());
    EXPECT_TRUE(res_or->has_active_processor);
    EXPECT_FALSE(isBitAllowed(res_or->packed_allow_mask, 0, 7));
}

class BarrierSpecVerifyProcessor final : public BaseLogitsProcessor {
public:
    BarrierSpecVerifyProcessor(std::mutex*              mu,
                               std::condition_variable* cv,
                               size_t*                  arrived,
                               size_t                   expected_parties,
                               int32_t                  masked_token,
                               int32_t                  cap):
        mu_(mu),
        cv_(cv),
        arrived_(arrived),
        expected_parties_(expected_parties),
        masked_token_(masked_token),
        cap_(cap) {}

    std::optional<ErrorInfo> process(const SamplerInputs&, size_t, size_t) override {
        return std::nullopt;
    }
    void                     updateMultiSeqStatus(const std::vector<int>&) override {}
    std::optional<ErrorInfo> updateStatus(const torch::Tensor&, int32_t) override {
        return std::nullopt;
    }
    MtpProcessorCapability mtpCapability() const override {
        return {MtpProcessorMode::SPEC_VERIFY, "barrier spec verify"};
    }

    ErrorResult<int> prepareSpeculative(const SpecLogitsProcessorRequest& request) override {
        tid_.store(std::this_thread::get_id(), std::memory_order_release);
        {
            std::unique_lock<std::mutex> lock(*mu_);
            ++(*arrived_);
            if (*arrived_ >= expected_parties_) {
                cv_->notify_all();
            } else {
                cv_->wait(lock, [this]() { return *arrived_ >= expected_parties_; });
            }
        }
        if (masked_token_ >= 0 && static_cast<size_t>(masked_token_) < request.vocab_size) {
            for (int row = 0; row <= request.propose_step; ++row) {
                int32_t* row_ptr = request.bitmask_cpu_out + static_cast<size_t>(row) * request.bitmask_size_int32;
                row_ptr[masked_token_ / 32] &= ~(1 << (masked_token_ % 32));
            }
        }
        return ErrorResult<int>(int(cap_));
    }

    std::thread::id threadId() const {
        return tid_.load(std::memory_order_acquire);
    }

private:
    std::mutex*                  mu_;
    std::condition_variable*     cv_;
    size_t*                      arrived_;
    size_t                       expected_parties_;
    int32_t                      masked_token_;
    int32_t                      cap_;
    std::atomic<std::thread::id> tid_{};
};

TEST(TpuXgrammarOverlapTest, MultiThreadPoolMatchesSingleThreadBitExactAcrossMixedRanks) {
    TpuXgrammarOverlap single(/*num_threads=*/1);
    TpuXgrammarOverlap pool(/*num_threads=*/4);
    EXPECT_EQ(pool.numThreads(), 4U);
    EXPECT_EQ(pool.parallelStreamThreshold(), 4U);

    constexpr size_t  kBatchSize   = 16;
    constexpr int32_t kProposeStep = 3;
    constexpr int32_t kVocabSize   = 130;  // Non-multiple of 32 exercises partial tail word.

    std::vector<std::vector<BaseLogitsProcessorPtr>> procs(kBatchSize);
    for (size_t i = 0; i < kBatchSize; ++i) {
        if (i % 5 == 0) {
            // Unconstrained stream.
            continue;
        }
        if (i == 11) {
            procs[i].push_back(std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/12, /*cap=*/2));
            procs[i].push_back(std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/129, /*cap=*/1));
            continue;
        }
        if (i == 7) {
            procs[i].push_back(std::make_shared<MockSpecVerifyProcessor>(-1, 2, /*fail=*/true));
            procs[i].push_back(std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/33, /*cap=*/3));
            continue;
        }
        const int32_t tok = static_cast<int32_t>((i * 11 + 3) % kVocabSize);
        const int32_t cap = static_cast<int32_t>(i % static_cast<size_t>(kProposeStep + 1));
        procs[i].push_back(std::make_shared<MockSpecVerifyProcessor>(tok, cap));
    }

    auto batch = makeSpecBatch(kBatchSize, kProposeStep, kVocabSize, procs);

    single.launchAsync(batch);
    pool.launchAsync(batch);

    auto single_or = single.awaitResult();
    auto pool_or   = pool.awaitResult();
    ASSERT_TRUE(single_or.ok()) << single_or.status();
    ASSERT_TRUE(pool_or.ok()) << pool_or.status();

    const auto& s_masks = single_or.value();
    const auto& p_masks = pool_or.value();

    EXPECT_EQ(p_masks.has_active_processor, s_masks.has_active_processor);
    ASSERT_TRUE(p_masks.packed_allow_mask.defined());
    ASSERT_TRUE(p_masks.logits_row_indices.defined());
    ASSERT_TRUE(p_masks.spec_cap.defined());
    EXPECT_TRUE(p_masks.packed_allow_mask.device().is_cpu());
    EXPECT_TRUE(p_masks.packed_allow_mask.is_contiguous());
    EXPECT_TRUE(torch::equal(p_masks.packed_allow_mask, s_masks.packed_allow_mask));
    EXPECT_TRUE(torch::equal(p_masks.logits_row_indices, s_masks.logits_row_indices));
    EXPECT_TRUE(torch::equal(p_masks.spec_cap, s_masks.spec_cap));

    ASSERT_EQ(p_masks.processor_errors.size(), s_masks.processor_errors.size());
    for (size_t i = 0; i < kBatchSize; ++i) {
        EXPECT_EQ(p_masks.processor_errors[i].has_value(), s_masks.processor_errors[i].has_value());
        if (s_masks.processor_errors[i].has_value()) {
            EXPECT_EQ(p_masks.processor_errors[i]->code(), s_masks.processor_errors[i]->code());
            EXPECT_EQ(p_masks.processor_errors[i]->ToString(), s_masks.processor_errors[i]->ToString());
        }
    }

    // Verify consecutive launch on multi-threaded pool produces independent owned tensors.
    pool.launchAsync(batch);
    auto pool2_or = pool.awaitResult();
    ASSERT_TRUE(pool2_or.ok());
    EXPECT_NE(pool2_or->packed_allow_mask.data_ptr(), p_masks.packed_allow_mask.data_ptr());
    EXPECT_TRUE(torch::equal(pool2_or->packed_allow_mask, s_masks.packed_allow_mask));
}

TEST(TpuXgrammarOverlapTest, MultiThreadPoolExecutesConcurrentlyAndDrainsCleanly) {
    TpuXgrammarOverlap pool(/*num_threads=*/4, /*parallel_stream_threshold=*/4);
    const auto         caller_tid = std::this_thread::get_id();

    std::mutex              barrier_mu;
    std::condition_variable barrier_cv;
    size_t                  arrived = 0;

    std::vector<std::shared_ptr<BarrierSpecVerifyProcessor>> barrier_procs;
    std::vector<std::vector<BaseLogitsProcessorPtr>>         per_stream(4);
    for (size_t i = 0; i < 4; ++i) {
        auto p = std::make_shared<BarrierSpecVerifyProcessor>(
            &barrier_mu, &barrier_cv, &arrived, /*expected_parties=*/4, static_cast<int32_t>(i + 10), 2);
        barrier_procs.push_back(p);
        per_stream[i].push_back(p);
    }

    pool.launchAsync(makeSpecBatch(/*num_streams=*/4, /*propose_step=*/2, /*vocab_size=*/64, per_stream));
    auto res_or = pool.awaitResult();
    ASSERT_TRUE(res_or.ok()) << res_or.status();

    std::unordered_set<std::thread::id> worker_tids;
    for (const auto& p : barrier_procs) {
        EXPECT_NE(p->threadId(), caller_tid);
        worker_tids.insert(p->threadId());
    }
    EXPECT_EQ(worker_tids.size(), 4U);

    // Also verify cancelAndDrain() synchronizes in-flight parallel workers and queued work.
    std::promise<void>       started;
    std::promise<void>       release;
    std::shared_future<void> release_future = release.get_future().share();

    auto slow_proc   = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/2, /*cap=*/1);
    auto fast1       = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/3, /*cap=*/1);
    auto fast2       = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/4, /*cap=*/1);
    auto fast3       = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/5, /*cap=*/1);
    auto queued_proc = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/6, /*cap=*/1);
    slow_proc->blockUntilReleased(started, release_future);

    pool.launchAsync(makeSpecBatch(4, 1, 32, {{slow_proc}, {fast1}, {fast2}, {fast3}}));
    started.get_future().wait();
    pool.launchAsync(makeSpecBatch(1, 1, 32, {{queued_proc}}));

    std::atomic<bool> drained{false};
    std::thread       drainer([&]() {
        pool.cancelAndDrain();
        drained.store(true, std::memory_order_release);
    });

    while (pool.queuedWorkCount() > 0) {
        std::this_thread::yield();
    }

    release.set_value();
    drainer.join();
    EXPECT_TRUE(drained.load(std::memory_order_acquire));
    EXPECT_EQ(queued_proc->calls(), 0);

    // Pool stays healthy after cancelAndDrain().
    std::vector<std::shared_ptr<MockSpecVerifyProcessor>> rec_procs;
    std::vector<std::vector<BaseLogitsProcessorPtr>>     rec_per_stream(4);
    for (size_t i = 0; i < 4; ++i) {
        auto p = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/static_cast<int32_t>(9 + i), /*cap=*/1);
        rec_procs.push_back(p);
        rec_per_stream[i].push_back(p);
    }
    pool.launchAsync(makeSpecBatch(4, 1, 32, rec_per_stream));
    auto rec_or = pool.awaitResult();
    ASSERT_TRUE(rec_or.ok());
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(rec_procs[i]->calls(), 1);
        EXPECT_FALSE(isBitAllowed(rec_or->packed_allow_mask, static_cast<int64_t>(i * 2), static_cast<int32_t>(9 + i)));
    }
}

TEST(TpuXgrammarOverlapTest, NonSpecBatchBuildsOffsetZeroMasksPerStream) {
    TpuXgrammarOverlap overlap;
    constexpr int32_t  kVocab = 48;

    auto proc_a = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/35, /*cap=*/1);
    auto proc_c = std::make_shared<MockSpecVerifyProcessor>(/*masked_token=*/7, /*cap=*/1);
    auto batch  = makeSpecBatch(/*num_streams=*/3, /*propose_step=*/1, kVocab, {{proc_a}, {}, {proc_c}});
    // Non-spec: no drafts, propose_step == 0, normal decode.
    batch.mode         = TpuStepMode::NORMAL_DECODE;
    batch.propose_step = 0;
    batch.draft_tokens = torch::Tensor();
    for (auto& slice : batch.streams) {
        slice.propose_step = 0;
    }

    overlap.launchAsync(batch);
    auto masks_or = overlap.awaitResult();
    ASSERT_TRUE(masks_or.ok()) << masks_or.status();
    const auto& masks = masks_or.value();
    ASSERT_TRUE(masks.has_active_processor);
    EXPECT_FALSE(masks.spec_cap.defined());
    // One row per active stream; rows index the [B, V] logits by stream index.
    ASSERT_EQ(masks.logits_row_indices.numel(), 2);
    EXPECT_EQ(masks.logits_row_indices[0].item<int32_t>(), 0);
    EXPECT_EQ(masks.logits_row_indices[1].item<int32_t>(), 2);
    ASSERT_EQ(masks.packed_allow_mask.size(0), 2);
    EXPECT_FALSE(isBitAllowed(masks.packed_allow_mask, 0, 35));
    EXPECT_TRUE(isBitAllowed(masks.packed_allow_mask, 0, 7));
    EXPECT_FALSE(isBitAllowed(masks.packed_allow_mask, 1, 7));
    EXPECT_TRUE(isBitAllowed(masks.packed_allow_mask, 1, 35));

    // Non-spec without any active processor stays on the zero-cost fast path.
    auto idle_batch         = makeSpecBatch(/*num_streams=*/2, /*propose_step=*/1, kVocab, {{}, {}});
    idle_batch.propose_step = 0;
    idle_batch.draft_tokens = torch::Tensor();
    overlap.launchAsync(idle_batch);
    auto idle_or = overlap.awaitResult();
    ASSERT_TRUE(idle_or.ok());
    EXPECT_FALSE(idle_or->has_active_processor);
}

}  // namespace
}  // namespace tpu
}  // namespace rtp_llm
