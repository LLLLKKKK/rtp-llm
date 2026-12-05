#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"
#include "torch/torch.h"

#include "absl/status/status.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuStepTypes.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuWorkerBridge.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"

namespace rtp_llm {
namespace tpu {
namespace {

class MockTpuWorkerTransport final : public ITpuWorkerTransport {
public:
    explicit MockTpuWorkerTransport(TpuWorkerCapabilities caps = {}): caps_(caps) {}

    TpuWorkerCapabilities capabilities() const override {
        return caps_;
    }

    absl::StatusOr<TpuGraph1Handle> submitGraph1(const TpuWireGraph1Request& req) override {
        last_g1_req = req;
        if (fail_next_submit_g1) {
            return absl::UnavailableError("mock g1 rpc failure");
        }
        return next_g1_handle;
    }

    absl::StatusOr<TpuWireStepResponse> fetchNormal(const TpuGraph1Handle& handle, int64_t timeout_ms) override {
        last_fetched_g1_rpc_handle = handle.rpc_handle;
        last_timeout_ms            = timeout_ms;
        if (fail_next_fetch) {
            return absl::DeadlineExceededError("mock normal fetch timeout");
        }
        return next_normal_response;
    }

    absl::StatusOr<TpuGraph2Handle> submitGraph2(const TpuWireGraph2Request& req) override {
        last_g2_req = req;
        if (fail_next_submit_g2) {
            return absl::InternalError("mock g2 rpc failure");
        }
        return next_g2_handle;
    }

    absl::StatusOr<TpuWireStepResponse> fetchGraph2(const TpuGraph2Handle& handle, int64_t timeout_ms) override {
        last_fetched_g2_rpc_handle = handle.rpc_handle;
        last_timeout_ms            = timeout_ms;
        if (fail_next_fetch) {
            return absl::DeadlineExceededError("mock g2 fetch timeout");
        }
        return next_g2_response;
    }

    absl::StatusOr<TpuWireStepResponse> runSyncFallback(const TpuWireSyncFallbackRequest& req) override {
        last_sync_req = req;
        return next_sync_response;
    }

    absl::Status reset() override {
        ++reset_calls;
        return absl::OkStatus();
    }

    TpuWorkerCapabilities caps_;
    TpuGraph1Handle       next_g1_handle{101, 2001, 3001};
    TpuGraph2Handle       next_g2_handle{202};
    TpuWireStepResponse   next_normal_response;
    TpuWireStepResponse   next_g2_response;
    TpuWireStepResponse   next_sync_response;

    bool fail_next_submit_g1 = false;
    bool fail_next_submit_g2 = false;
    bool fail_next_fetch     = false;

    std::optional<TpuWireGraph1Request>       last_g1_req;
    std::optional<TpuWireGraph2Request>       last_g2_req;
    std::optional<TpuWireSyncFallbackRequest> last_sync_req;
    int64_t                                   last_fetched_g1_rpc_handle = -1;
    int64_t                                   last_fetched_g2_rpc_handle = -1;
    int64_t                                   last_timeout_ms            = 0;
    int                                       reset_calls                = 0;
};

TpuStepBatch makeSampleBatch(TpuStepMode mode, uint64_t step_id) {
    TpuStepBatch batch;
    batch.step_id        = step_id;
    batch.mode           = mode;
    batch.vocab_size     = 64;
    batch.propose_step   = (mode == TpuStepMode::SPEC_2GRAPH) ? 2 : 0;
    batch.use_future_map = (mode == TpuStepMode::SPEC_2GRAPH);

    const size_t B = 2;
    batch.streams.resize(B);
    batch.streams[0].stream_id    = 10;
    batch.streams[0].request_slot = 0;
    batch.streams[1].stream_id    = 11;
    batch.streams[1].request_slot = 3;

    if (mode == TpuStepMode::SPEC_2GRAPH) {
        batch.token_ids    = torch::tensor({1, 2, 3, 4, 5, 6}, torch::kInt32);
        batch.positions    = torch::tensor({8, 9, 10, 4, 5, 6}, torch::kInt32);
        batch.seq_lens     = torch::tensor({8, 4}, torch::kInt32);
        batch.q_lens       = torch::tensor({3, 3}, torch::kInt32);
        batch.cu_q_lens    = torch::tensor({0, 3, 6}, torch::kInt32);
        batch.block_tables = torch::tensor({7, 8, 9, 0}, torch::kInt32).reshape({2, 2});
        batch.draft_tokens = torch::tensor({2, 3, 5, 6}, torch::kInt32).reshape({2, 2});
    } else {
        batch.token_ids    = torch::tensor({1, 4}, torch::kInt32);
        batch.positions    = torch::tensor({8, 4}, torch::kInt32);
        batch.seq_lens     = torch::tensor({8, 4}, torch::kInt32);
        batch.q_lens       = torch::tensor({1, 1}, torch::kInt32);
        batch.cu_q_lens    = torch::tensor({0, 1, 2}, torch::kInt32);
        batch.block_tables = torch::tensor({7, 9}, torch::kInt32).reshape({2, 1});
    }

    batch.sampling.do_sample    = {0, 1};
    batch.sampling.temperature  = {1.0f, 0.8f};
    batch.sampling.top_k        = {0, 20};
    batch.sampling.top_p        = {1.0f, 0.95f};
    batch.sampling.prng_seed    = {111U, 222U};
    batch.sampling.force_accept = {0, 1};
    return batch;
}

TEST(TpuWorkerBridgeTest, ParsesCapabilitiesAndEffectiveWindow) {
    const std::unordered_map<std::string, int64_t> ints = {
        {"max_in_flight", 2},
        {"future_map_capacity", 16},
        {"future_map_row_width", 5},
        {"vocab_size", 32000},
    };
    const std::unordered_map<std::string, bool> bools = {
        {"supports_async_forward", true},
        {"supports_2graph_spec", true},
        {"supports_future_map_target_verify", true},
        {"sync_debug", false},
    };
    auto caps = TpuWireCodec::parseCapabilities(ints, bools);
    EXPECT_TRUE(caps.supports_async_forward);
    EXPECT_TRUE(caps.supports_2graph_spec);
    EXPECT_TRUE(caps.supports_future_map_target_verify);
    EXPECT_EQ(caps.max_in_flight, 2);
    EXPECT_EQ(caps.effectiveMaxInFlight(), 2);
    EXPECT_EQ(caps.future_map_capacity, 16);
    EXPECT_EQ(caps.future_map_row_width, 5);
    EXPECT_EQ(caps.vocab_size, 32000);

    auto debug_bools        = bools;
    debug_bools["sync_debug"] = true;
    auto debug_caps         = TpuWireCodec::parseCapabilities(ints, debug_bools);
    EXPECT_EQ(debug_caps.effectiveMaxInFlight(), 1);
}

TEST(TpuWorkerBridgeTest, NormalRoundTripEncodesRequestAndDecodesResult) {
    TpuWorkerCapabilities caps;
    caps.supports_async_forward = true;
    caps.max_in_flight          = 2;
    auto transport              = std::make_shared<MockTpuWorkerTransport>(caps);
    transport->next_normal_response.sampled_tokens = torch::tensor({42, 77}, torch::kInt32);

    TpuWorkerBridge bridge(transport);
    auto            batch = makeSampleBatch(TpuStepMode::NORMAL_DECODE, /*step_id=*/55);

    auto g1_or = bridge.submitGraph1(batch);
    ASSERT_TRUE(g1_or.ok()) << g1_or.status();
    ASSERT_TRUE(transport->last_g1_req.has_value());
    EXPECT_EQ(transport->last_g1_req->mode, "decode");
    EXPECT_FALSE(transport->last_g1_req->is_target_verify);
    EXPECT_EQ(transport->last_g1_req->propose_step, 0);
    EXPECT_TRUE(transport->last_g1_req->return_sampled_tokens);
    EXPECT_TRUE(transport->last_g1_req->skip_wire_hidden);
    EXPECT_EQ(transport->last_g1_req->client_window, 2);
    EXPECT_FALSE(transport->last_g1_req->dp_step_sync);  // D == 1: wire carries no DP step-sync fields

    auto res_or = bridge.fetchNormal(g1_or.value(), /*timeout_ms=*/5000);
    ASSERT_TRUE(res_or.ok()) << res_or.status();
    const auto& res = res_or.value();
    EXPECT_EQ(res.step_id, 55U);
    EXPECT_FALSE(res.is_spec);
    EXPECT_EQ(res.accepted_tokens.sizes().vec(), (std::vector<int64_t>{2, 1}));
    EXPECT_EQ(res.accepted_tokens[0][0].item<int32_t>(), 42);
    EXPECT_EQ(res.accepted_tokens[1][0].item<int32_t>(), 77);
    EXPECT_EQ(res.accept_len[0].item<int32_t>(), 1);
    EXPECT_EQ(res.accept_len[1].item<int32_t>(), 1);
}

TEST(TpuWorkerBridgeTest, TwoGraphSpecRoundTripPreservesHandlesMasksAndStreams) {
    TpuWorkerCapabilities caps;
    caps.supports_async_forward            = true;
    caps.supports_2graph_spec              = true;
    caps.supports_future_map_target_verify = true;
    caps.max_in_flight                     = 2;
    caps.future_map_capacity               = 8;
    caps.future_map_row_width              = 4;
    caps.vocab_size                        = 64;

    auto transport = std::make_shared<MockTpuWorkerTransport>(caps);
    transport->next_g2_response.accepted_tokens   = torch::tensor({2, 3, 9, 5, 14, 0}, torch::kInt32).reshape({2, 3});
    transport->next_g2_response.accept_len        = torch::tensor({3, 2}, torch::kInt32);
    transport->next_g2_response.next_draft_tokens = torch::tensor({15, 16, 25, 26}, torch::kInt32).reshape({2, 2});
    transport->next_g2_response.stream_errors     = {
        std::nullopt,
        TpuWireStreamError{ErrorCode::EXECUTION_EXCEPTION, "stream 1 warning"},
    };

    TpuWorkerBridge bridge(transport);
    auto            batch = makeSampleBatch(TpuStepMode::SPEC_2GRAPH, /*step_id=*/77);

    auto g1_or = bridge.submitGraph1(batch);
    ASSERT_TRUE(g1_or.ok());
    ASSERT_TRUE(transport->last_g1_req.has_value());
    EXPECT_TRUE(transport->last_g1_req->is_target_verify);
    EXPECT_EQ(transport->last_g1_req->propose_step, 2);
    EXPECT_TRUE(transport->last_g1_req->cache_device_hidden);
    EXPECT_FALSE(transport->last_g1_req->return_sampled_tokens);
    EXPECT_FALSE(transport->last_g1_req->dp_step_sync);  // D == 1: wire carries no DP step-sync fields
    EXPECT_EQ(transport->last_g1_req->request_slots, (std::vector<int32_t>{0, 3}));

    TpuXgrammarMasks masks;
    masks.has_active_processor = true;
    masks.packed_allow_mask    = torch::full({3, 2}, -1, torch::kInt32);
    masks.logits_row_indices   = torch::tensor({3, 4, 5}, torch::kInt32);
    masks.spec_cap             = torch::tensor({2, 1}, torch::kInt32);

    auto g2_or = bridge.submitGraph2(batch, g1_or.value(), masks);
    ASSERT_TRUE(g2_or.ok()) << g2_or.status();
    ASSERT_TRUE(transport->last_g2_req.has_value());
    EXPECT_EQ(transport->last_g2_req->device_hidden_handle, 2001);
    EXPECT_EQ(transport->last_g2_req->device_logits_handle, 3001);
    EXPECT_EQ(transport->last_g2_req->propose_steps, 2);
    EXPECT_TRUE(transport->last_g2_req->has_allow_mask);
    EXPECT_TRUE(transport->last_g2_req->update_future_map);
    EXPECT_EQ(transport->last_g2_req->request_slots, (std::vector<int32_t>{0, 3}));
    EXPECT_EQ(transport->last_g2_req->sampling_params.do_sample, (std::vector<bool>{false, true}));
    EXPECT_EQ(transport->last_g2_req->sampling_params.force_accept, (std::vector<bool>{false, true}));

    auto res_or = bridge.fetchGraph2(g2_or.value(), /*timeout_ms=*/8000);
    ASSERT_TRUE(res_or.ok()) << res_or.status();
    const auto& res = res_or.value();
    EXPECT_EQ(res.step_id, 77U);
    EXPECT_TRUE(res.is_spec);
    EXPECT_EQ(res.accept_len[0].item<int32_t>(), 3);
    EXPECT_EQ(res.next_draft_tokens[1][1].item<int32_t>(), 26);
    ASSERT_EQ(res.stream_errors.size(), 2U);
    EXPECT_FALSE(res.stream_errors[0].has_value());
    ASSERT_TRUE(res.stream_errors[1].has_value());
    EXPECT_EQ(res.stream_errors[1]->code(), ErrorCode::EXECUTION_EXCEPTION);
}

TEST(TpuWorkerBridgeTest, SyncFallbackErrorsInvalidHandlesAndReset) {
    auto transport = std::make_shared<MockTpuWorkerTransport>();
    transport->next_sync_response.accepted_tokens    = torch::tensor({7, 8}, torch::kInt32).reshape({2, 1});
    transport->next_sync_response.host_logits        = torch::zeros({2, 64}, torch::kFloat32);
    transport->next_sync_response.host_hidden_states = torch::ones({2, 16}, torch::kFloat32);

    TpuWorkerBridge bridge(transport);
    auto            batch = makeSampleBatch(TpuStepMode::SYNC_FALLBACK, /*step_id=*/88);
    TpuXgrammarMasks masks;

    auto sync_or = bridge.runSyncFallback(batch, masks);
    ASSERT_TRUE(sync_or.ok()) << sync_or.status();
    ASSERT_TRUE(transport->last_sync_req.has_value());
    EXPECT_FALSE(transport->last_sync_req->forward.skip_wire_hidden);
    EXPECT_TRUE(sync_or->host_logits.defined());
    EXPECT_TRUE(sync_or->host_hidden_states.defined());

    // Error propagation from response error string.
    transport->next_sync_response.error = "tpu worker OOM";
    auto err_or                         = bridge.runSyncFallback(batch, masks);
    EXPECT_FALSE(err_or.ok());
    EXPECT_EQ(err_or.status().code(), absl::StatusCode::kInternal);

    // Invalid handles fail cleanly before touching transport.
    EXPECT_EQ(bridge.fetchNormal(TpuGraph1Handle{-1, -1, -1}, 1000).status().code(),
              absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(bridge.fetchGraph2(TpuGraph2Handle{-1}, 1000).status().code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(bridge.submitGraph2(batch, TpuGraph1Handle{-1, -1, -1}, masks).status().code(),
              absl::StatusCode::kFailedPrecondition);

    // Reset clears bookkeeping and delegates to transport.
    ASSERT_TRUE(bridge.reset().ok());
    EXPECT_EQ(transport->reset_calls, 1);
}

TpuWorkerCapabilities makeDpSyncCaps() {
    TpuWorkerCapabilities caps;
    caps.supports_async_forward            = true;
    caps.supports_2graph_spec              = true;
    caps.supports_future_map_target_verify = true;
    caps.max_in_flight                     = 2;
    caps.future_map_capacity               = 8;
    caps.future_map_row_width              = 4;
    caps.vocab_size                        = 64;
    caps.needs_dp_step_sync                = true;
    return caps;
}

TpuStepBatch makeNoopBatch(uint64_t step_id) {
    TpuStepBatch batch;
    batch.step_id         = step_id;
    batch.mode            = TpuStepMode::NORMAL_DECODE;
    batch.is_dp_noop_step = true;
    return batch;
}

TEST(TpuWorkerBridgeTest, ParsesDpStepSyncCapabilityAndPerProcessSlotBudget) {
    {
        auto defaults = TpuWireCodec::parseCapabilities({}, {});
        EXPECT_FALSE(defaults.needs_dp_step_sync);
        EXPECT_EQ(defaults.max_seqs_per_rank, 0);
    }
    auto caps = TpuWireCodec::parseCapabilities({{"max_seqs_per_rank", 16}, {"max_in_flight", 2}},
                                                {{"needs_dp_step_sync", true}, {"supports_async_forward", true}});
    EXPECT_TRUE(caps.needs_dp_step_sync);
    EXPECT_EQ(caps.max_seqs_per_rank, 16);

    TpuWorkerBridge bridge(std::make_shared<MockTpuWorkerTransport>(caps));
    EXPECT_TRUE(bridge.capabilities().needs_dp_step_sync);
}

TEST(TpuWorkerBridgeTest, DpStepSyncWireCarriesBarrierInputsOnlyWhenEnabled) {
    auto transport = std::make_shared<MockTpuWorkerTransport>(makeDpSyncCaps());
    transport->next_g2_response.accepted_tokens = torch::tensor({2, 3, 9, 5, 14, 0}, torch::kInt32).reshape({2, 3});
    transport->next_g2_response.accept_len      = torch::tensor({3, 2}, torch::kInt32);
    transport->next_sync_response.accepted_tokens = torch::tensor({7, 8}, torch::kInt32).reshape({2, 1});
    TpuWorkerBridge bridge(transport);

    auto spec           = makeSampleBatch(TpuStepMode::SPEC_2GRAPH, /*step_id=*/91);
    spec.needs_drain    = true;
    spec.in_flight_rounds = 1;
    spec.submit_attempt = 2;
    auto g1_or          = bridge.submitGraph1(spec);
    ASSERT_TRUE(g1_or.ok()) << g1_or.status();
    ASSERT_TRUE(transport->last_g1_req.has_value());
    const auto& g1 = *transport->last_g1_req;
    EXPECT_TRUE(g1.dp_step_sync);
    EXPECT_FALSE(g1.is_noop);
    EXPECT_TRUE(g1.needs_drain);
    EXPECT_EQ(g1.in_flight, 1);
    EXPECT_EQ(g1.attempt, 2);
    EXPECT_EQ(g1.step_kind, "spec");
    EXPECT_EQ(g1.request_slots, (std::vector<int32_t>{0, 3}));  // local slots; coordinator offsets
    EXPECT_FALSE(g1_or->sync.all_idle);
    EXPECT_FALSE(g1_or->sync.drain_first);

    TpuXgrammarMasks masks;
    auto             g2_or = bridge.submitGraph2(spec, g1_or.value(), masks);
    ASSERT_TRUE(g2_or.ok()) << g2_or.status();
    EXPECT_TRUE(transport->last_g2_req->dp_step_sync);
    EXPECT_FALSE(transport->last_g2_req->is_noop);
    ASSERT_TRUE(bridge.fetchGraph2(g2_or.value(), 1000).ok());

    auto sync_batch = makeSampleBatch(TpuStepMode::SYNC_FALLBACK, /*step_id=*/92);
    ASSERT_TRUE(bridge.runSyncFallback(sync_batch, masks).ok());
    EXPECT_EQ(transport->last_sync_req->forward.step_kind, "sync");
    EXPECT_TRUE(transport->last_sync_req->forward.dp_step_sync);

    // D == 1 bridge never emits the DP barrier fields.
    auto d1_transport = std::make_shared<MockTpuWorkerTransport>(TpuWorkerCapabilities{});
    TpuWorkerBridge d1_bridge(d1_transport);
    ASSERT_TRUE(d1_bridge.submitGraph1(makeSampleBatch(TpuStepMode::NORMAL_DECODE, 1)).ok());
    EXPECT_FALSE(d1_transport->last_g1_req->dp_step_sync);
}

TEST(TpuWorkerBridgeTest, NoopBatchEncodesEmptyGraph1AndRequiresDpStepSync) {
    TpuWorkerCapabilities caps      = makeDpSyncCaps();
    auto                  transport = std::make_shared<MockTpuWorkerTransport>(caps);
    TpuWorkerBridge       bridge(transport);

    auto g1_or = bridge.submitGraph1(makeNoopBatch(/*step_id=*/5));
    ASSERT_TRUE(g1_or.ok()) << g1_or.status();
    const auto& req = *transport->last_g1_req;
    EXPECT_TRUE(req.is_noop);
    EXPECT_EQ(req.step_kind, "noop");
    EXPECT_FALSE(req.token_ids.defined());
    EXPECT_FALSE(req.block_tables.defined());
    EXPECT_TRUE(req.request_slots.empty());
    EXPECT_TRUE(g1_or->is_noop);

    // Without the capability a noop batch must never reach the wire.
    TpuWorkerBridge d1_bridge(std::make_shared<MockTpuWorkerTransport>(TpuWorkerCapabilities{}));
    EXPECT_EQ(d1_bridge.submitGraph1(makeNoopBatch(6)).status().code(), absl::StatusCode::kInvalidArgument);
    // A real empty batch is still rejected.
    TpuStepBatch empty_real;
    EXPECT_EQ(bridge.submitGraph1(empty_real).status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(TpuWorkerBridgeTest, ParsesAllIdleDrainFirstAndSpecRoundAcks) {
    auto transport = std::make_shared<MockTpuWorkerTransport>(makeDpSyncCaps());
    TpuWorkerBridge bridge(transport);
    const auto      noop = makeNoopBatch(7);

    // all_idle: no worker handle, nothing recorded, ack accepted.
    transport->next_g1_handle      = TpuGraph1Handle{};
    transport->next_g1_handle.sync = StepSyncInfo{/*all_idle=*/true, false, false};
    auto idle_or                   = bridge.submitGraph1(noop);
    ASSERT_TRUE(idle_or.ok()) << idle_or.status();
    EXPECT_FALSE(idle_or->valid());
    EXPECT_TRUE(idle_or->sync.all_idle);

    // drain_first: no handle, executor drains then resubmits.
    transport->next_g1_handle.sync = StepSyncInfo{false, /*drain_first=*/true, false};
    auto drain_or                  = bridge.submitGraph1(makeSampleBatch(TpuStepMode::NORMAL_DECODE, 8));
    ASSERT_TRUE(drain_or.ok()) << drain_or.status();
    EXPECT_FALSE(drain_or->valid());
    EXPECT_TRUE(drain_or->sync.drain_first);

    // spec_round on a noop rank: valid handle plus the flag.
    transport->next_g1_handle      = TpuGraph1Handle{303, -1, -1};
    transport->next_g1_handle.sync = StepSyncInfo{false, false, /*spec_round=*/true};
    auto spec_or                   = bridge.submitGraph1(noop);
    ASSERT_TRUE(spec_or.ok());
    EXPECT_TRUE(spec_or->valid());
    EXPECT_TRUE(spec_or->sync.spec_round);

    // An ack without handle and without sync flags is still an error.
    transport->next_g1_handle = TpuGraph1Handle{};
    EXPECT_EQ(bridge.submitGraph1(noop).status().code(), absl::StatusCode::kInternal);

    // Without needs_dp_step_sync a handle-less ack is never accepted (D == 1 unchanged).
    auto d1_transport = std::make_shared<MockTpuWorkerTransport>(TpuWorkerCapabilities{});
    d1_transport->next_g1_handle.rpc_handle = -1;
    d1_transport->next_g1_handle.sync       = StepSyncInfo{true, false, false};
    TpuWorkerBridge d1_bridge(d1_transport);
    EXPECT_EQ(d1_bridge.submitGraph1(makeSampleBatch(TpuStepMode::NORMAL_DECODE, 9)).status().code(),
              absl::StatusCode::kInternal);

    // Codec level.
    EXPECT_FALSE(TpuWireCodec::decodeGraph1Ack(-1).ok());
    EXPECT_TRUE(TpuWireCodec::decodeGraph1Ack(-1, -1, -1, StepSyncInfo{true, false, false}).ok());
    EXPECT_TRUE(TpuWireCodec::decodeGraph1Ack(-1, -1, -1, StepSyncInfo{false, true, false}).ok());
}

TEST(TpuWorkerBridgeTest, NoopRoundsFetchEmptySlicesAndSyncFallbackParsesDrainFirst) {
    auto transport = std::make_shared<MockTpuWorkerTransport>(makeDpSyncCaps());
    TpuWorkerBridge bridge(transport);
    const auto      noop = makeNoopBatch(11);

    // Noop normal round: the response slice has 0 rows.
    transport->next_g1_handle = TpuGraph1Handle{404, -1, -1};
    auto g1_or                = bridge.submitGraph1(noop);
    ASSERT_TRUE(g1_or.ok());
    transport->next_normal_response.sampled_tokens = torch::empty({0, 1}, torch::kInt32);
    auto res_or                                    = bridge.fetchNormal(g1_or.value(), 1000);
    ASSERT_TRUE(res_or.ok()) << res_or.status();
    EXPECT_EQ(res_or->step_id, 11U);
    EXPECT_FALSE(res_or->accepted_tokens.defined());

    // Tensor-less response is also an empty noop result.
    transport->next_g1_handle = TpuGraph1Handle{405, -1, -1};
    transport->next_normal_response = TpuWireStepResponse{};
    auto g1b_or = bridge.submitGraph1(noop);
    ASSERT_TRUE(g1b_or.ok());
    EXPECT_TRUE(bridge.fetchNormal(g1b_or.value(), 1000).ok());

    // Noop Graph 2 request: empty slice, carries handles + is_noop only.
    transport->next_g1_handle = TpuGraph1Handle{406, 4060, 4061};
    auto g1c_or = bridge.submitGraph1(noop);
    ASSERT_TRUE(g1c_or.ok());
    auto g2_or = bridge.submitGraph2(noop, g1c_or.value(), TpuXgrammarMasks{});
    ASSERT_TRUE(g2_or.ok()) << g2_or.status();
    EXPECT_TRUE(transport->last_g2_req->is_noop);
    EXPECT_EQ(transport->last_g2_req->rpc_handle, 406);
    EXPECT_FALSE(transport->last_g2_req->draft_tokens.defined());
    EXPECT_TRUE(g2_or->is_noop);
    transport->next_g2_response = TpuWireStepResponse{};
    EXPECT_TRUE(bridge.fetchGraph2(g2_or.value(), 1000).ok());

    // A real (non-noop) round with an empty response is still an error.
    auto real_g1_or = bridge.submitGraph1(makeSampleBatch(TpuStepMode::NORMAL_DECODE, 12));
    ASSERT_TRUE(real_g1_or.ok());
    transport->next_normal_response = TpuWireStepResponse{};
    EXPECT_FALSE(bridge.fetchNormal(real_g1_or.value(), 1000).ok());

    // SYNC_FALLBACK response asking to drain first: no tensors, flag surfaced to the executor.
    transport->next_sync_response = TpuWireStepResponse{};
    transport->next_sync_response.sync.drain_first = true;
    auto sync_or = bridge.runSyncFallback(makeSampleBatch(TpuStepMode::SYNC_FALLBACK, 13), TpuXgrammarMasks{});
    ASSERT_TRUE(sync_or.ok()) << sync_or.status();
    EXPECT_TRUE(sync_or->sync.drain_first);
    EXPECT_FALSE(sync_or->accepted_tokens.defined());
}

TEST(TpuWorkerBridgeTest, NonSpecGraph1CarriesSamplingParamsOnlyForStochasticRows) {
    TpuWorkerCapabilities caps;
    caps.supports_async_forward = true;
    caps.max_in_flight          = 2;
    auto transport              = std::make_shared<MockTpuWorkerTransport>(caps);
    TpuWorkerBridge bridge(transport);

    // Greedy batch: wire unchanged (no sampling_params key).
    auto greedy = makeSampleBatch(TpuStepMode::NORMAL_DECODE, /*step_id=*/1);
    ASSERT_TRUE(bridge.submitGraph1(greedy).ok());
    EXPECT_FALSE(transport->last_g1_req->has_sampling_params);

    // Stochastic non-spec batch: Graph 1 request carries the per-row sampling params.
    auto stochastic                    = makeSampleBatch(TpuStepMode::NORMAL_DECODE, /*step_id=*/2);
    stochastic.has_stochastic_sampling = true;
    ASSERT_TRUE(bridge.submitGraph1(stochastic).ok());
    ASSERT_TRUE(transport->last_g1_req->has_sampling_params);
    const auto& sp = transport->last_g1_req->sampling_params;
    EXPECT_EQ(sp.do_sample, (std::vector<bool>{false, true}));
    EXPECT_EQ(sp.top_k, (std::vector<int32_t>{0, 20}));
    EXPECT_EQ(sp.prng_seed, (std::vector<uint32_t>{111U, 222U}));
    EXPECT_FALSE(transport->last_g1_req->is_target_verify);
    EXPECT_TRUE(transport->last_g1_req->return_sampled_tokens);

    // Spec Graph 1 never carries them (Graph 2 samples).
    auto spec                    = makeSampleBatch(TpuStepMode::SPEC_2GRAPH, /*step_id=*/3);
    spec.has_stochastic_sampling = true;
    ASSERT_TRUE(bridge.submitGraph1(spec).ok());
    EXPECT_FALSE(transport->last_g1_req->has_sampling_params);
}

TEST(TpuWorkerBridgeTest, NonSpecSyncFallbackCarriesSamplingParamsAndGrammarMasks) {
    auto transport = std::make_shared<MockTpuWorkerTransport>();
    transport->next_sync_response.accepted_tokens = torch::tensor({7, 8}, torch::kInt32).reshape({2, 1});
    TpuWorkerBridge bridge(transport);

    auto batch                    = makeSampleBatch(TpuStepMode::SYNC_FALLBACK, /*step_id=*/21);
    batch.has_stochastic_sampling = true;
    TpuXgrammarMasks masks;
    masks.has_active_processor = true;
    masks.packed_allow_mask    = torch::full({1, 2}, -1, torch::kInt32);
    masks.logits_row_indices   = torch::tensor({1}, torch::kInt32);

    ASSERT_TRUE(bridge.runSyncFallback(batch, masks).ok());
    const auto& req = *transport->last_sync_req;
    EXPECT_FALSE(req.is_spec);
    EXPECT_TRUE(req.has_allow_mask);
    EXPECT_EQ(req.logits_row_indices[0].item<int32_t>(), 1);  // row into the [B, V] logits
    EXPECT_EQ(req.packed_allow_mask.sizes().vec(), (std::vector<int64_t>{1, 2}));
    EXPECT_FALSE(req.spec_cap.defined());
    EXPECT_FALSE(req.draft_tokens.defined());
    EXPECT_TRUE(req.forward.has_sampling_params);
    EXPECT_EQ(req.forward.sampling_params.do_sample, (std::vector<bool>{false, true}));

    // Greedy + no active processor: plain sync request, no extra keys.
    auto plain = makeSampleBatch(TpuStepMode::SYNC_FALLBACK, /*step_id=*/22);
    ASSERT_TRUE(bridge.runSyncFallback(plain, TpuXgrammarMasks{}).ok());
    EXPECT_FALSE(transport->last_sync_req->has_allow_mask);
    EXPECT_FALSE(transport->last_sync_req->forward.has_sampling_params);
}

}  // namespace
}  // namespace tpu
}  // namespace rtp_llm
