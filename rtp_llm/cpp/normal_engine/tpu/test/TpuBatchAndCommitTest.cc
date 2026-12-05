#include <cstdint>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "torch/torch.h"

#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/config/ModelConfig.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerBase.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateConfig.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/models/logits_processor/BaseLogitsProcessor.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuBatchBuilder.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuStepTypes.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuStreamCommitter.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"

namespace rtp_llm {
namespace tpu {
namespace {

class UnsupportedLogitsProcessor final : public BaseLogitsProcessor {
public:
    std::optional<ErrorInfo> process(const SamplerInputs&, size_t, size_t) override {
        return std::nullopt;
    }
    void                     updateMultiSeqStatus(const std::vector<int>&) override {}
    std::optional<ErrorInfo> updateStatus(const torch::Tensor&, int32_t) override {
        return std::nullopt;
    }
    MtpProcessorCapability mtpCapability() const override {
        return {MtpProcessorMode::UNSUPPORTED, "custom non-spec processor"};
    }
};

class SpecVerifyStubProcessor final : public BaseLogitsProcessor {
public:
    std::optional<ErrorInfo> process(const SamplerInputs&, size_t, size_t) override {
        return std::nullopt;
    }
    void                     updateMultiSeqStatus(const std::vector<int>&) override {}
    std::optional<ErrorInfo> updateStatus(const torch::Tensor& new_tokens, int32_t num_new_tokens) override {
        (void)new_tokens;
        status_updates_ += num_new_tokens;
        return std::nullopt;
    }
    MtpProcessorCapability mtpCapability() const override {
        return {MtpProcessorMode::SPEC_VERIFY, "stub spec verify"};
    }
    int32_t statusUpdates() const {
        return status_updates_;
    }

private:
    int32_t status_updates_ = 0;
};

class TestableStream final : public NormalGenerateStream {
public:
    using NormalGenerateStream::NormalGenerateStream;

    void attachProcessor(BaseLogitsProcessorPtr processor) {
        sampling_state_.logits_processors.push_back(std::move(processor));
    }

    void markFinishedForTest() {
        generate_status_->status.store(StreamState::FINISHED, std::memory_order_release);
    }
};

class TpuBatchAndCommitTest : public ::testing::Test {
protected:
    void SetUp() override {
        model_config_.vocab_size                 = 128;
        model_config_.max_seq_len                = 64;
        model_config_.num_layers                 = 2;
        model_config_.hidden_size                = 8;
        model_config_.attn_config.head_num       = 1;
        model_config_.attn_config.kv_head_num    = 1;
        model_config_.attn_config.size_per_head  = 8;
        model_config_.attn_config.tokens_per_block = 4;

        auto cache_cfg = test::makeSimpleMhaCacheConfig(
            /*layer_num=*/2, /*block_num=*/32, /*tokens_per_block=*/4, DataType::TYPE_INT8);
        cache_manager_ = std::make_shared<KVCacheManager>(cache_cfg);
        ASSERT_TRUE(cache_manager_->init());
        resource_context_.cache_manager = cache_manager_;
    }

    std::shared_ptr<TestableStream> makeStream(int64_t                         stream_id,
                                               const std::vector<int32_t>&     prompt_ids,
                                               std::shared_ptr<GenerateConfig> cfg = nullptr,
                                               bool                            allocate_kv = true) {
        auto input            = std::make_shared<GenerateInput>();
        input->request_id     = stream_id;
        input->begin_time_us  = 1000;
        input->input_ids      = torch::tensor(prompt_ids, torch::kInt32);
        input->generate_config = cfg ? std::move(cfg) : std::make_shared<GenerateConfig>();
        auto stream           = std::make_shared<TestableStream>(
            input, model_config_, runtime_config_, resource_context_, nullptr);
        if (allocate_kv) {
            EXPECT_TRUE(stream->initKVBlock().ok());
        }
        return stream;
    }

    void attachSpecDrafts(const GenerateStreamPtr&      stream,
                          int32_t                       anchor_token,
                          const std::vector<int32_t>&   draft_tokens) {
        stream->setIsContextStream(false);
        auto sp_buf          = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_buf->propose_step = draft_tokens.size();
        std::vector<int32_t> flat;
        flat.reserve(1 + draft_tokens.size());
        flat.push_back(anchor_token);
        flat.insert(flat.end(), draft_tokens.begin(), draft_tokens.end());
        sp_buf->tokens = torch::tensor(flat, torch::kInt32).reshape({1, static_cast<int64_t>(flat.size())});
        stream->setSPOutputBuffer(sp_buf);
    }

    static TpuWorkerCapabilities makeSpecCaps(int32_t capacity          = 8,
                                              int32_t row_width         = 4,
                                              int32_t max_in_flight     = 2,
                                              int32_t max_seqs_per_rank = 0) {
        TpuWorkerCapabilities caps;
        caps.supports_async_forward            = true;
        caps.supports_2graph_spec              = true;
        caps.supports_future_map_target_verify = true;
        caps.max_in_flight                     = max_in_flight;
        caps.sync_debug                        = false;
        caps.future_map_capacity               = capacity;
        caps.future_map_row_width              = row_width;
        caps.vocab_size                        = 128;
        caps.max_seqs_per_rank                 = max_seqs_per_rank;
        return caps;
    }

    ModelConfig                     model_config_;
    RuntimeConfig                   runtime_config_;
    ResourceContext                 resource_context_;
    std::shared_ptr<KVCacheManager> cache_manager_;
};

TEST_F(TpuBatchAndCommitTest, ClassifiesNormalPrefillDecodeAndMixedOnCpu) {
    TpuBatchBuilder       builder;
    TpuWorkerCapabilities caps = makeSpecCaps();

    auto s_ctx = makeStream(101, {3, 4, 5});
    {
        ScheduleOutput sched;
        sched.streams.push_back(s_ctx);
        auto batch_or = builder.build(sched, caps, /*step_id=*/1);
        ASSERT_TRUE(batch_or.ok()) << batch_or.status();
        const auto& batch = batch_or.value();
        EXPECT_EQ(batch.mode, TpuStepMode::NORMAL_PREFILL);
        EXPECT_TRUE(batch.token_ids.device().is_cpu());
        EXPECT_EQ(batch.token_ids.scalar_type(), torch::kInt32);
        EXPECT_EQ(batch.token_ids.numel(), 3);
        EXPECT_EQ(batch.q_lens[0].item<int32_t>(), 3);
        EXPECT_EQ(batch.seq_lens[0].item<int32_t>(), 0);
        EXPECT_EQ(batch.cu_q_lens[0].item<int32_t>(), 0);
        EXPECT_EQ(batch.cu_q_lens[1].item<int32_t>(), 3);
        EXPECT_EQ(batch.positions[2].item<int32_t>(), 2);
        EXPECT_FALSE(batch.draft_tokens.defined());
    }

    auto s_dec = makeStream(102, {7, 8});
    s_dec->setIsContextStream(false);
    {
        ScheduleOutput sched;
        sched.streams.push_back(s_dec);
        auto batch_or = builder.build(sched, caps, /*step_id=*/2);
        ASSERT_TRUE(batch_or.ok());
        EXPECT_EQ(batch_or->mode, TpuStepMode::NORMAL_DECODE);
        EXPECT_EQ(batch_or->token_ids[0].item<int32_t>(), 8);
        EXPECT_EQ(batch_or->seq_lens[0].item<int32_t>(), 1);
        EXPECT_EQ(batch_or->positions[0].item<int32_t>(), 1);
        EXPECT_EQ(batch_or->q_lens[0].item<int32_t>(), 1);
    }

    {
        ScheduleOutput sched;
        sched.streams.push_back(s_ctx);
        sched.streams.push_back(s_dec);
        auto batch_or = builder.build(sched, caps, /*step_id=*/3);
        ASSERT_TRUE(batch_or.ok());
        EXPECT_EQ(batch_or->mode, TpuStepMode::NORMAL_MIXED);
        EXPECT_EQ(batch_or->batchSize(), 2U);
        EXPECT_EQ(batch_or->token_ids.numel(), 4);
    }
}

TEST_F(TpuBatchAndCommitTest, ClassifiesSpec2GraphAndManagesFutureMapSlots) {
    TpuBatchBuilder       builder;
    TpuWorkerCapabilities caps = makeSpecCaps(/*capacity=*/2, /*row_width=*/3, /*max_in_flight=*/2);

    auto cfg = std::make_shared<GenerateConfig>();
    cfg->do_sample   = true;
    cfg->top_k       = 16;
    cfg->top_p       = 0.9f;
    cfg->temperature = 0.7f;
    cfg->random_seed = 42;

    auto s0 = makeStream(1, {10, 11}, cfg);
    auto s1 = makeStream(2, {20, 21});
    s0->attachProcessor(std::make_shared<SpecVerifyStubProcessor>());
    attachSpecDrafts(s0, /*anchor=*/11, /*draft_tokens=*/{12, 13});
    attachSpecDrafts(s1, /*anchor=*/21, /*draft_tokens=*/{22, 23});

    ScheduleOutput sched1;
    sched1.streams.push_back(s0);
    sched1.streams.push_back(s1);
    auto b1_or = builder.build(sched1, caps, /*step_id=*/10);
    ASSERT_TRUE(b1_or.ok()) << b1_or.status();
    const auto& b1 = b1_or.value();
    EXPECT_EQ(b1.mode, TpuStepMode::SPEC_2GRAPH);
    EXPECT_TRUE(b1.use_future_map);
    EXPECT_EQ(b1.propose_step, 2);
    EXPECT_EQ(b1.streams[0].request_slot, 0);
    EXPECT_EQ(b1.streams[1].request_slot, 1);
    EXPECT_EQ(b1.streams[0].spec_verify_processors.size(), 1U);
    EXPECT_EQ(b1.draft_tokens.sizes().vec(), (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(b1.draft_tokens[0][0].item<int32_t>(), 12);
    EXPECT_EQ(b1.draft_tokens[1][1].item<int32_t>(), 23);
    EXPECT_EQ(b1.sampling.do_sample[0], 1U);
    EXPECT_EQ(b1.sampling.prng_seed[0], 42U);

    // Finish stream 1 and admit stream 3: slot 0 must be reclaimed and reused.
    auto s2 = makeStream(3, {30, 31});
    attachSpecDrafts(s2, /*anchor=*/31, /*draft_tokens=*/{32, 33});
    ScheduleOutput sched2;
    sched2.finished_request_ids = {1};
    sched2.streams.push_back(s2);
    sched2.streams.push_back(s1);
    auto b2_or = builder.build(sched2, caps, /*step_id=*/11);
    ASSERT_TRUE(b2_or.ok());
    EXPECT_EQ(b2_or->mode, TpuStepMode::SPEC_2GRAPH);
    EXPECT_EQ(b2_or->streams[0].request_slot, 0);
    EXPECT_EQ(b2_or->streams[1].request_slot, 1);

    // sync_debug clamps effectiveMaxInFlight() to 1 and disables FutureMap usage.
    TpuWorkerCapabilities debug_caps = caps;
    debug_caps.sync_debug            = true;
    auto b3_or                       = builder.build(sched2, debug_caps, /*step_id=*/12);
    ASSERT_TRUE(b3_or.ok());
    EXPECT_EQ(b3_or->mode, TpuStepMode::SPEC_2GRAPH);
    EXPECT_FALSE(b3_or->use_future_map);
}

TEST_F(TpuBatchAndCommitTest, TriggersSyncFallbackOnFeaturesCapabilitiesAndBounds) {
    TpuBatchBuilder       builder;
    TpuWorkerCapabilities caps = makeSpecCaps(/*capacity=*/2, /*row_width=*/3, /*max_in_flight=*/2);

    // 1. num_beams > 1
    {
        auto cfg       = std::make_shared<GenerateConfig>();
        cfg->num_beams = 2;
        auto s         = makeStream(10, {1, 2}, cfg);
        ScheduleOutput sched;
        sched.streams.push_back(s);
        auto b = builder.build(sched, caps, 1);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::SYNC_FALLBACK);
        EXPECT_FALSE(b->fallback_reason.empty());
    }

    // 2. maxBatchSize() > 1 (num_return_sequences = 2)
    {
        auto cfg                  = std::make_shared<GenerateConfig>();
        cfg->num_return_sequences = 2;
        auto s                    = makeStream(11, {1, 2}, cfg);
        ScheduleOutput sched;
        sched.streams.push_back(s);
        auto b = builder.build(sched, caps, 2);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::SYNC_FALLBACK);
    }

    // 3. return_all_probs / return_logits / return_hidden_states
    {
        auto cfg             = std::make_shared<GenerateConfig>();
        cfg->return_all_probs = ReturnAllProbsMode::DEFAULT;
        auto s               = makeStream(12, {1, 2}, cfg);
        ScheduleOutput sched;
        sched.streams.push_back(s);
        auto b = builder.build(sched, caps, 3);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::SYNC_FALLBACK);
    }
    {
        auto cfg          = std::make_shared<GenerateConfig>();
        cfg->return_logits = true;
        auto s            = makeStream(13, {1, 2}, cfg);
        ScheduleOutput sched;
        sched.streams.push_back(s);
        auto b = builder.build(sched, caps, 4);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::SYNC_FALLBACK);
    }
    {
        auto cfg                  = std::make_shared<GenerateConfig>();
        cfg->return_hidden_states = true;
        auto s                    = makeStream(14, {1, 2}, cfg);
        ScheduleOutput sched;
        sched.streams.push_back(s);
        auto b = builder.build(sched, caps, 5);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::SYNC_FALLBACK);
    }

    // 4. UNSUPPORTED logits processor in spec mode
    {
        auto s = makeStream(15, {1, 2});
        attachSpecDrafts(s, 2, {3, 4});
        s->attachProcessor(std::make_shared<UnsupportedLogitsProcessor>());
        ScheduleOutput sched;
        sched.streams.push_back(s);
        auto b = builder.build(sched, caps, 6);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::SYNC_FALLBACK);
        EXPECT_NE(b->fallback_reason.find("unsupported_logits_processor"), std::string::npos);
    }

    // 5. FutureMap capacity overflow (B = 2 > capacity = 1)
    {
        builder.resetSlots();
        auto s0 = makeStream(16, {1, 2});
        auto s1 = makeStream(17, {3, 4});
        attachSpecDrafts(s0, 2, {5, 6});
        attachSpecDrafts(s1, 4, {7, 8});
        ScheduleOutput sched;
        sched.streams.push_back(s0);
        sched.streams.push_back(s1);
        auto small_cap_caps               = caps;
        small_cap_caps.future_map_capacity = 1;
        auto b                            = builder.build(sched, small_cap_caps, 7);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::SYNC_FALLBACK);
        EXPECT_NE(b->fallback_reason.find("future_map_capacity"), std::string::npos);
    }

    // 6. FutureMap row_width overflow (P + 1 = 3 > row_width = 2)
    {
        builder.resetSlots();
        auto s = makeStream(18, {1, 2});
        attachSpecDrafts(s, 2, {5, 6});
        ScheduleOutput sched;
        sched.streams.push_back(s);
        auto narrow_caps                = caps;
        narrow_caps.future_map_row_width = 2;
        auto b                          = builder.build(sched, narrow_caps, 8);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::SYNC_FALLBACK);
        EXPECT_NE(b->fallback_reason.find("future_map_row_width"), std::string::npos);
    }
}

TEST_F(TpuBatchAndCommitTest, CommitsSpecUpdatesAndFiltersTerminalStreamsR1) {
    TpuBatchBuilder       builder;
    TpuStreamCommitter    committer;
    TpuWorkerCapabilities caps = makeSpecCaps();

    auto active   = makeStream(201, {1, 2});
    auto terminal = makeStream(202, {3, 4});
    auto proc     = std::make_shared<SpecVerifyStubProcessor>();
    active->attachProcessor(proc);
    attachSpecDrafts(active, /*anchor=*/2, /*draft_tokens=*/{10, 11});
    attachSpecDrafts(terminal, /*anchor=*/4, /*draft_tokens=*/{20, 21});

    ScheduleOutput sched;
    sched.streams.push_back(active);
    sched.streams.push_back(terminal);
    auto batch_or = builder.build(sched, caps, /*step_id=*/20);
    ASSERT_TRUE(batch_or.ok());
    const auto& batch = batch_or.value();
    ASSERT_EQ(batch.mode, TpuStepMode::SPEC_2GRAPH);

    // Terminal event occurs between batch build and async result commit (Gate R1).
    const int terminal_seq_before = terminal->seqLength();
    terminal->markFinishedForTest();
    ASSERT_TRUE(terminal->isFinished());

    TpuStepResult result;
    result.step_id           = batch.step_id;
    result.is_spec           = true;
    result.accepted_tokens   = torch::tensor({10, 11, 12, 20, 21, 22}, torch::kInt32).reshape({2, 3});
    result.accept_len        = torch::tensor({3, 2}, torch::kInt32);
    result.next_draft_tokens = torch::tensor({31, 32, 41, 42}, torch::kInt32).reshape({2, 2});

    TpuXgrammarMasks masks;
    ASSERT_TRUE(committer.commit(batch, result, masks).ok());

    EXPECT_EQ(active->seqLength(), 5);
    EXPECT_EQ(active->completeTokenIdsVec(0), (std::vector<int>{1, 2, 10, 11, 12}));
    EXPECT_EQ(proc->statusUpdates(), 3);
    ASSERT_NE(active->getSPOutputBuffer(), nullptr);
    EXPECT_EQ(active->getSPOutputBuffer()->tokens[0][0].item<int32_t>(), 12);
    EXPECT_EQ(active->getSPOutputBuffer()->tokens[0][1].item<int32_t>(), 31);
    EXPECT_EQ(active->getSPOutputBuffer()->tokens[0][2].item<int32_t>(), 32);

    // Terminal stream must remain untouched.
    EXPECT_EQ(terminal->seqLength(), terminal_seq_before);

    // Also verify normal decode and SYNC_FALLBACK host output updates.
    auto norm_cfg          = std::make_shared<GenerateConfig>();
    norm_cfg->return_logits = true;
    auto norm_stream       = makeStream(203, {7, 8}, norm_cfg);
    norm_stream->setIsContextStream(false);
    ScheduleOutput norm_sched;
    norm_sched.streams.push_back(norm_stream);
    auto norm_batch_or = builder.build(norm_sched, caps, /*step_id=*/21);
    ASSERT_TRUE(norm_batch_or.ok());
    EXPECT_EQ(norm_batch_or->mode, TpuStepMode::SYNC_FALLBACK);

    TpuStepResult norm_res;
    norm_res.step_id         = 21;
    norm_res.is_spec         = false;
    norm_res.accepted_tokens = torch::tensor({55}, torch::kInt32).reshape({1, 1});
    norm_res.host_logits     = torch::ones({1, 128}, torch::kFloat32);
    ASSERT_TRUE(committer.commit(norm_batch_or.value(), norm_res, TpuXgrammarMasks{}).ok());
    EXPECT_EQ(norm_stream->seqLength(), 3);
    EXPECT_EQ(norm_stream->completeTokenIdsVec(0), (std::vector<int>{7, 8, 55}));
}

TEST_F(TpuBatchAndCommitTest, PropagatesProcessorErrorsWithoutAppendingTokens) {
    TpuBatchBuilder       builder;
    TpuStreamCommitter    committer;
    TpuWorkerCapabilities caps = makeSpecCaps();

    auto s_proc_err   = makeStream(301, {1, 2});
    auto s_worker_err = makeStream(302, {3, 4});
    auto s_ok         = makeStream(303, {5, 6});
    attachSpecDrafts(s_proc_err, 2, {10, 11});
    attachSpecDrafts(s_worker_err, 4, {20, 21});
    attachSpecDrafts(s_ok, 6, {30, 31});

    ScheduleOutput sched;
    sched.streams = {s_proc_err, s_worker_err, s_ok};
    auto batch_or = builder.build(sched, caps, /*step_id=*/30);
    ASSERT_TRUE(batch_or.ok());

    TpuStepResult result;
    result.step_id           = 30;
    result.is_spec           = true;
    result.accepted_tokens   = torch::tensor({99, 98, 97, 89, 88, 87, 30, 39, 0}, torch::kInt32).reshape({3, 3});
    result.accept_len        = torch::tensor({2, 2, 2}, torch::kInt32);
    result.next_draft_tokens = torch::tensor({1, 2, 3, 4, 40, 41}, torch::kInt32).reshape({3, 2});
    result.stream_errors     = {
        std::nullopt,
        ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "worker rejected slot"),
        std::nullopt,
    };

    TpuXgrammarMasks masks;
    masks.has_active_processor = true;
    masks.processor_errors     = {
        ErrorInfo(ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN, "grammar mismatch"),
        std::nullopt,
        std::nullopt,
    };

    ASSERT_TRUE(committer.commit(batch_or.value(), result, masks).ok());

    EXPECT_TRUE(s_proc_err->hasError());
    EXPECT_EQ(s_proc_err->statusInfo().code(), ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN);
    EXPECT_EQ(s_proc_err->seqLength(), 2);

    EXPECT_TRUE(s_worker_err->hasError());
    EXPECT_EQ(s_worker_err->statusInfo().code(), ErrorCode::EXECUTION_EXCEPTION);
    EXPECT_EQ(s_worker_err->seqLength(), 2);

    EXPECT_FALSE(s_ok->hasError());
    EXPECT_EQ(s_ok->seqLength(), 4);
    EXPECT_EQ(s_ok->completeTokenIdsVec(0), (std::vector<int>{5, 6, 30, 39}));
}

TEST_F(TpuBatchAndCommitTest, AsyncBookkeepingSymmetryAndAbortBatchR1) {
    TpuBatchBuilder       builder;
    TpuStreamCommitter    committer;
    TpuWorkerCapabilities caps = makeSpecCaps();

    auto active   = makeStream(401, {1, 2});
    auto finished = makeStream(402, {3, 4});

    ScheduleOutput sched;
    sched.streams = {active, finished};
    auto batch_or = builder.build(sched, caps, /*step_id=*/40);
    ASSERT_TRUE(batch_or.ok());
    const auto& batch = batch_or.value();

    committer.beginAsyncBookkeeping(batch);
    EXPECT_TRUE(active->hasPendingAsyncBookkeeping());
    EXPECT_TRUE(active->deferResourceReleaseIfBusy());
    EXPECT_TRUE(active->isDeferredReleasePending());

    committer.endAsyncBookkeeping(batch);
    EXPECT_FALSE(active->hasPendingAsyncBookkeeping());
    EXPECT_FALSE(active->isDeferredReleasePending());

    // Simulate normal update on a fresh stream + abortBatch Gate R1.
    auto active2 = makeStream(403, {7, 8});
    finished->markFinishedForTest();
    ScheduleOutput sched2;
    sched2.streams = {active2, finished};
    auto b2_or     = builder.build(sched2, caps, /*step_id=*/41);
    ASSERT_TRUE(b2_or.ok());

    committer.abortBatch(b2_or.value(), ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "tpu fifo poisoned"));
    EXPECT_TRUE(active2->hasError());
    EXPECT_EQ(active2->statusInfo().code(), ErrorCode::EXECUTION_EXCEPTION);
    EXPECT_FALSE(finished->hasError());
    EXPECT_TRUE(finished->isFinished());
}

TEST_F(TpuBatchAndCommitTest, KeepsScheduleOrderAndAssignsLocalSlots) {
    TpuBatchBuilder       builder;
    TpuWorkerCapabilities caps = makeSpecCaps(/*capacity=*/8, /*row_width=*/4, /*max_in_flight=*/2);

    auto s0 = makeStream(500, {10, 11});
    auto s1 = makeStream(501, {20, 21});
    auto s2 = makeStream(502, {30, 31});
    attachSpecDrafts(s0, /*anchor=*/11, /*draft_tokens=*/{112, 113});
    attachSpecDrafts(s1, /*anchor=*/21, /*draft_tokens=*/{122, 123});
    attachSpecDrafts(s2, /*anchor=*/31, /*draft_tokens=*/{132, 133});

    ScheduleOutput sched;
    sched.streams = {s2, s0, s1};
    auto b1_or    = builder.build(sched, caps, /*step_id=*/100);
    ASSERT_TRUE(b1_or.ok()) << b1_or.status();
    const auto& b1 = b1_or.value();

    EXPECT_EQ(b1.mode, TpuStepMode::SPEC_2GRAPH);
    EXPECT_FALSE(b1.is_dp_noop_step);
    // Rows are in schedule order; slots are process-local (the DP coordinator offsets them).
    ASSERT_EQ(b1.streams.size(), 3U);
    EXPECT_EQ(b1.streams[0].stream_id, 502);
    EXPECT_EQ(b1.streams[1].stream_id, 500);
    EXPECT_EQ(b1.streams[2].stream_id, 501);
    EXPECT_EQ(b1.streams[0].request_slot, 0);
    EXPECT_EQ(b1.streams[1].request_slot, 1);
    EXPECT_EQ(b1.streams[2].request_slot, 2);
    EXPECT_EQ(b1.draft_tokens[0][0].item<int32_t>(), 132);
    EXPECT_EQ(b1.draft_tokens[1][0].item<int32_t>(), 112);
    EXPECT_EQ(b1.draft_tokens[2][0].item<int32_t>(), 122);
    EXPECT_EQ(b1.token_ids[0].item<int32_t>(), 31);
    EXPECT_EQ(b1.token_ids[3].item<int32_t>(), 11);
    EXPECT_EQ(b1.token_ids[6].item<int32_t>(), 21);
    EXPECT_FALSE(b1.needs_drain);  // executor-owned hint
    EXPECT_EQ(b1.submit_attempt, 0);

    // Reclaim s0 (slot 1) and add s3: the freed lowest slot is reused.
    auto s3 = makeStream(503, {60, 61});
    attachSpecDrafts(s3, /*anchor=*/61, /*draft_tokens=*/{162, 163});
    ScheduleOutput sched2;
    sched2.finished_request_ids = {500};
    sched2.streams              = {s3, s1, s2};
    auto b2_or                  = builder.build(sched2, caps, /*step_id=*/101);
    ASSERT_TRUE(b2_or.ok()) << b2_or.status();
    EXPECT_EQ(b2_or->streams[0].request_slot, 1);  // s3 reclaims slot 1
    EXPECT_EQ(b2_or->streams[1].request_slot, 2);  // s1 keeps its slot
    EXPECT_EQ(b2_or->streams[2].request_slot, 0);  // s2 keeps its slot
}

TEST_F(TpuBatchAndCommitTest, PerProcessSlotBudgetUsesMaxSeqsPerRank) {
    TpuBatchBuilder builder;
    // Worker-wide future map holds 16 rows but this process may only use 2 local slots.
    TpuWorkerCapabilities caps = makeSpecCaps(
        /*capacity=*/16, /*row_width=*/4, /*max_in_flight=*/2, /*max_seqs_per_rank=*/2);

    auto a = makeStream(600, {1, 2});
    auto b = makeStream(601, {3, 4});
    auto c = makeStream(602, {5, 6});
    attachSpecDrafts(a, 2, {10, 11});
    attachSpecDrafts(b, 4, {12, 13});
    attachSpecDrafts(c, 6, {14, 15});

    {
        ScheduleOutput sched;
        sched.streams = {a, b};
        auto batch_or = builder.build(sched, caps, /*step_id=*/200);
        ASSERT_TRUE(batch_or.ok());
        EXPECT_EQ(batch_or->mode, TpuStepMode::SPEC_2GRAPH);
        EXPECT_EQ(batch_or->streams[0].request_slot, 0);
        EXPECT_EQ(batch_or->streams[1].request_slot, 1);
    }
    {
        builder.resetSlots();
        ScheduleOutput sched;
        sched.streams = {a, b, c};
        auto batch_or = builder.build(sched, caps, /*step_id=*/201);
        ASSERT_TRUE(batch_or.ok());
        EXPECT_EQ(batch_or->mode, TpuStepMode::SYNC_FALLBACK);
        EXPECT_EQ(batch_or->fallback_reason, "future_map_capacity_exceeded");
        EXPECT_EQ(batch_or->streams[2].request_slot, -1);
    }
    {
        // max_seqs_per_rank == 0 keeps the single-process default (whole future map).
        builder.resetSlots();
        TpuWorkerCapabilities d1_caps = makeSpecCaps(/*capacity=*/16, /*row_width=*/4, /*max_in_flight=*/2);
        ScheduleOutput        sched;
        sched.streams = {a, b, c};
        auto batch_or = builder.build(sched, d1_caps, /*step_id=*/202);
        ASSERT_TRUE(batch_or.ok());
        EXPECT_EQ(batch_or->mode, TpuStepMode::SPEC_2GRAPH);
        EXPECT_EQ(batch_or->streams[2].request_slot, 2);
    }
}

TEST_F(TpuBatchAndCommitTest, FakeOnlyScheduleBecomesNoopStepOnlyWithDpStepSync) {
    TpuBatchBuilder       builder;
    TpuWorkerCapabilities caps = makeSpecCaps();
    caps.needs_dp_step_sync    = true;

    auto fake = makeStream(700, {1, 2});
    fake->setIsFakeStream(true);

    {
        ScheduleOutput sched;
        sched.streams = {fake};
        auto batch_or = builder.build(sched, caps, /*step_id=*/300);
        ASSERT_TRUE(batch_or.ok()) << batch_or.status();
        const auto& batch = batch_or.value();
        EXPECT_TRUE(batch.is_dp_noop_step);
        EXPECT_TRUE(batch.empty());  // 0 real rows
        EXPECT_EQ(batch.batchSize(), 0U);
        EXPECT_FALSE(batch.token_ids.defined());
        EXPECT_FALSE(batch.block_tables.defined());
        EXPECT_FALSE(batch.draft_tokens.defined());
        EXPECT_TRUE(batch.sampling.do_sample.empty());
        EXPECT_EQ(batch.step_id, 300U);
        EXPECT_EQ(builder.activeSlotCount(), 0U);  // no slot spent on a fake stream
    }

    // finished_request_ids are still reclaimed on a noop step.
    {
        auto real = makeStream(701, {3, 4});
        real->setIsFakeStream(false);
        ScheduleOutput sched_real;
        sched_real.streams = {real};
        ASSERT_TRUE(builder.build(sched_real, caps, /*step_id=*/301).ok());
        EXPECT_EQ(builder.activeSlotCount(), 1U);

        ScheduleOutput sched_noop;
        sched_noop.finished_request_ids = {701};
        sched_noop.streams              = {fake};
        auto noop_or                    = builder.build(sched_noop, caps, /*step_id=*/302);
        ASSERT_TRUE(noop_or.ok());
        EXPECT_TRUE(noop_or->is_dp_noop_step);
        EXPECT_EQ(builder.activeSlotCount(), 0U);
    }

    // A fake stream next to real work never becomes a row.
    {
        auto real = makeStream(702, {5, 6});
        ScheduleOutput sched;
        sched.streams = {fake, real};
        auto batch_or = builder.build(sched, caps, /*step_id=*/303);
        ASSERT_TRUE(batch_or.ok());
        EXPECT_FALSE(batch_or->is_dp_noop_step);
        ASSERT_EQ(batch_or->batchSize(), 1U);
        EXPECT_EQ(batch_or->streams[0].stream_id, 702);
    }

    // Without the DP step-sync capability (D == 1) behaviour is unchanged: no noop batches.
    {
        TpuWorkerCapabilities d1_caps = makeSpecCaps();
        ScheduleOutput        sched;
        sched.streams = {fake};
        auto batch_or = builder.build(sched, d1_caps, /*step_id=*/304);
        ASSERT_TRUE(batch_or.ok());
        EXPECT_FALSE(batch_or->is_dp_noop_step);
        EXPECT_EQ(batch_or->batchSize(), 1U);
    }
}

TEST_F(TpuBatchAndCommitTest, NonSpecOneGraphClassificationAndFallbacks) {
    TpuBatchBuilder       builder;
    TpuWorkerCapabilities caps = makeSpecCaps();

    // A. Greedy decode on an async worker: async 1-graph, wire carries no sampling params.
    {
        auto greedy_cfg       = std::make_shared<GenerateConfig>();
        greedy_cfg->do_sample = false;
        auto s                = makeStream(800, {1, 2}, greedy_cfg);
        s->setIsContextStream(false);
        ScheduleOutput sched;
        sched.streams = {s};
        auto b        = builder.build(sched, caps, 1);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::NORMAL_DECODE);
        EXPECT_FALSE(b->has_stochastic_sampling);
        EXPECT_FALSE(b->streams[0].is_middle_chunk);
        EXPECT_EQ(b->propose_step, 0);
    }
    // B. Stochastic rows stay async; sampling params travel with Graph 1.
    {
        auto cfg         = std::make_shared<GenerateConfig>();
        cfg->do_sample   = true;
        cfg->temperature = 0.7f;
        auto s           = makeStream(801, {1, 2}, cfg);
        s->setIsContextStream(false);
        ScheduleOutput sched;
        sched.streams = {s};
        auto b        = builder.build(sched, caps, 2);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::NORMAL_DECODE);
        EXPECT_TRUE(b->has_stochastic_sampling);
        EXPECT_EQ(b->sampling.do_sample[0], 1U);
    }
    // C. Plain sync worker (no async forward): every non-spec step is SYNC_FALLBACK.
    {
        auto sync_caps                  = caps;
        sync_caps.supports_async_forward = false;
        auto s                          = makeStream(802, {1, 2});
        ScheduleOutput sched;
        sched.streams = {s};
        auto b        = builder.build(sched, sync_caps, 3);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::SYNC_FALLBACK);
        EXPECT_EQ(b->fallback_reason, "worker_missing_supports_async_forward");
    }
    // D. A processor the worker cannot apply never runs async.
    {
        auto s = makeStream(803, {1, 2});
        s->setIsContextStream(false);
        s->attachProcessor(std::make_shared<UnsupportedLogitsProcessor>());
        ScheduleOutput sched;
        sched.streams = {s};
        auto b        = builder.build(sched, caps, 4);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::SYNC_FALLBACK);
        EXPECT_NE(b->fallback_reason.find("unsupported_logits_processor"), std::string::npos);
    }
    // E. Grammar/think processors need committed state: drain + SYNC_FALLBACK with masks.
    {
        auto s = makeStream(804, {1, 2});
        s->setIsContextStream(false);
        s->attachProcessor(std::make_shared<SpecVerifyStubProcessor>());
        ScheduleOutput sched;
        sched.streams = {s};
        auto b        = builder.build(sched, caps, 5);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::SYNC_FALLBACK);
        EXPECT_EQ(b->fallback_reason, "grammar_mask_requires_committed_state");
        EXPECT_EQ(b->streams[0].spec_verify_processors.size(), 1U);
        EXPECT_EQ(b->propose_step, 0);
        EXPECT_FALSE(b->draft_tokens.defined());
    }
    // F. Beam search is covered by SYNC_FALLBACK with an explicit reason.
    {
        auto cfg       = std::make_shared<GenerateConfig>();
        cfg->num_beams = 2;
        auto s         = makeStream(805, {1, 2}, cfg);
        ScheduleOutput sched;
        sched.streams = {s};
        auto b        = builder.build(sched, caps, 6);
        ASSERT_TRUE(b.ok());
        EXPECT_EQ(b->mode, TpuStepMode::SYNC_FALLBACK);
        EXPECT_EQ(b->fallback_reason, "beam_search_num_beams_gt_1");
    }
}

TEST_F(TpuBatchAndCommitTest, ChunkedPrefillMiddleChunksCommitWithZeroNewTokens) {
    TpuBatchBuilder       builder;
    TpuStreamCommitter    committer;
    TpuWorkerCapabilities caps = makeSpecCaps();

    auto stream = makeStream(900, {1, 2, 3, 4, 5});
    stream->setChunkSize(2);
    stream->enableWarmupChunkWindow();
    stream->attachProcessor(std::make_shared<SpecVerifyStubProcessor>());

    // Chunk 1 of 3: a middle chunk executes 2 prompt tokens, produces no token and no mask work.
    ScheduleOutput sched;
    sched.streams = {stream};
    auto b1_or    = builder.build(sched, caps, /*step_id=*/1);
    ASSERT_TRUE(b1_or.ok()) << b1_or.status();
    const auto& b1 = b1_or.value();
    EXPECT_EQ(b1.mode, TpuStepMode::NORMAL_PREFILL);  // processors of middle chunks are ignored
    ASSERT_EQ(b1.streams.size(), 1U);
    EXPECT_TRUE(b1.streams[0].is_middle_chunk);
    EXPECT_TRUE(b1.streams[0].spec_verify_processors.empty());
    EXPECT_EQ(b1.q_lens[0].item<int32_t>(), 2);
    EXPECT_EQ(b1.token_ids[0].item<int32_t>(), 1);
    EXPECT_EQ(b1.token_ids[1].item<int32_t>(), 2);

    // The worker still returns a (meaningless) sampled row; the committer must not append it.
    TpuStepResult res1;
    res1.step_id         = 1;
    res1.accepted_tokens = torch::tensor({99}, torch::kInt32).reshape({1, 1});
    ASSERT_TRUE(committer.commit(b1, res1, TpuXgrammarMasks{}).ok());
    EXPECT_EQ(stream->seqLength(), 5);
    EXPECT_TRUE(stream->hasAdvancedChunk());
    EXPECT_TRUE(stream->isContextStream());

    // Chunk 2 of 3: still a middle chunk; an all-middle batch needs no result tensors at all.
    auto b2_or = builder.build(sched, caps, /*step_id=*/2);
    ASSERT_TRUE(b2_or.ok());
    EXPECT_TRUE(b2_or->streams[0].is_middle_chunk);
    EXPECT_EQ(b2_or->token_ids[0].item<int32_t>(), 3);
    EXPECT_EQ(b2_or->token_ids[1].item<int32_t>(), 4);
    TpuStepResult res2;
    res2.step_id = 2;
    ASSERT_TRUE(committer.commit(b2_or.value(), res2, TpuXgrammarMasks{}).ok());
    EXPECT_EQ(stream->seqLength(), 5);

    // Chunk 3 of 3 is the final chunk: it samples (grammar processors apply again).
    auto b3_or = builder.build(sched, caps, /*step_id=*/3);
    ASSERT_TRUE(b3_or.ok());
    EXPECT_FALSE(b3_or->streams[0].is_middle_chunk);
    EXPECT_EQ(b3_or->q_lens[0].item<int32_t>(), 1);
    EXPECT_EQ(b3_or->token_ids[0].item<int32_t>(), 5);
    EXPECT_EQ(b3_or->streams[0].spec_verify_processors.size(), 1U);
}

}  // namespace
}  // namespace tpu
}  // namespace rtp_llm
