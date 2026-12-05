#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "rtp_llm/cpp/cache/CacheCapacityNegotiator.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheFactory.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/AlignedHostMemory.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostStagingBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/DeviceHostCopyGeometry.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/test/PerRankBlockTransferEngineTestUtils.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/utils/DeviceTensorUtils.h"

namespace rtp_llm {
namespace {

CacheConfig makeHybridDiskTestConfig(size_t full_blocks = 8, size_t linear_blocks = 8) {
    CacheConfig config;
    config.dtype                   = DataType::TYPE_FP16;
    config.layer_num               = 2;
    config.seq_size_per_block      = 4;
    config.reuse_cache_tail_blocks = 2;

    // Give FULL a compact stride (32 B/block) and LINEAR a much larger stride (> 4 KiB/block)
    // to match Qwen4Exp's asymmetry (~97% LINEAR bytes).
    auto full_spec = test::makeResolvedMhaSpec(
        DataType::TYPE_FP16, /*local_head_num_kv=*/1, /*size_per_head=*/2, /*seq_size_per_block=*/4);
    auto linear_spec = test::makeResolvedLinearSpec(DataType::TYPE_FP16,
                                                    /*local_num_k_heads=*/4,
                                                    /*local_num_v_heads=*/4,
                                                    /*head_k_dim=*/8,
                                                    /*head_v_dim=*/8,
                                                    /*conv_kernel_dim=*/4,
                                                    /*seq_size_per_block=*/4,
                                                    DataType::TYPE_FP16,
                                                    DataType::TYPE_FP16);

    auto full_policy                  = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto linear_policy                = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
    linear_policy.enable_prefix_reuse = true;
    test::configureIndexedTestGroups(config,
                                     {full_spec, linear_spec},
                                     {{0}, {1}},
                                     {CacheGroupType::FULL, CacheGroupType::LINEAR},
                                     {full_policy, linear_policy});

    config.setGroupBlockLayout({"group0", "group1"},
                               {static_cast<uint32_t>(full_blocks), static_cast<uint32_t>(linear_blocks)},
                               {full_spec->block_size_bytes(), linear_spec->block_size_bytes()},
                               {0, 0});
    return config;
}

std::shared_ptr<CoordinatorCacheManager> initCoordinator(const CacheConfig& config) {
    auto manager = std::make_shared<CoordinatorCacheManager>(config);
    EXPECT_TRUE(manager->init());
    return manager;
}

void writeDeviceBlockPattern(const DeviceBlockPoolPtr& pool, int local_layer, BlockIdxType block, uint8_t seed) {
    const auto buffers = pool->convertIndexToBuffer(local_layer, block);
    for (size_t idx = 0; idx < buffers.size(); ++idx) {
        const auto& buf = buffers[idx];
        if (buf.addr == nullptr || buf.size_bytes == 0) {
            continue;
        }
        auto host = torch::empty({static_cast<int64_t>(buf.size_bytes)}, torch::TensorOptions().dtype(torch::kUInt8));
        uint8_t* ptr = host.data_ptr<uint8_t>();
        for (size_t i = 0; i < buf.size_bytes; ++i) {
            ptr[i] = static_cast<uint8_t>(seed + idx * 17 + (i & 0x3F));
        }
        auto dev = torch::from_blob(buf.addr, {static_cast<int64_t>(buf.size_bytes)}, preferredDeviceOptions(torch::kUInt8));
        dev.copy_(host);
    }
}

void zeroDeviceBlock(const DeviceBlockPoolPtr& pool, int local_layer, BlockIdxType block) {
    const auto buffers = pool->convertIndexToBuffer(local_layer, block);
    for (const auto& buf : buffers) {
        if (buf.addr == nullptr || buf.size_bytes == 0) {
            continue;
        }
        auto dev = torch::from_blob(buf.addr, {static_cast<int64_t>(buf.size_bytes)}, preferredDeviceOptions(torch::kUInt8));
        dev.zero_();
    }
}

void expectDeviceBlockPattern(const DeviceBlockPoolPtr& pool, int local_layer, BlockIdxType block, uint8_t seed) {
    const auto buffers = pool->convertIndexToBuffer(local_layer, block);
    for (size_t idx = 0; idx < buffers.size(); ++idx) {
        const auto& buf = buffers[idx];
        if (buf.addr == nullptr || buf.size_bytes == 0) {
            continue;
        }
        auto dev = torch::from_blob(buf.addr, {static_cast<int64_t>(buf.size_bytes)}, preferredDeviceOptions(torch::kUInt8));
        auto host = dev.cpu().contiguous();
        const uint8_t* ptr = host.data_ptr<uint8_t>();
        for (size_t i = 0; i < buf.size_bytes; ++i) {
            const uint8_t expected = static_cast<uint8_t>(seed + idx * 17 + (i & 0x3F));
            ASSERT_EQ(ptr[i], expected) << "mismatch at idx=" << idx << " byte=" << i;
        }
    }
}

std::vector<GroupSetResource> makeDeviceResources(const std::vector<GroupSetPtr>& group_sets, uint8_t seed_base) {
    std::vector<GroupSetResource> resources(group_sets.size());
    for (size_t gid = 0; gid < group_sets.size(); ++gid) {
        const auto allocated = block_tree_cache_test::allocateDeviceBlocksForTest(*group_sets[gid], 1);
        EXPECT_EQ(allocated.size(), 1u);
        EXPECT_EQ(allocated[0].size(), 1u);
        resources[gid].device_blocks = allocated[0];
        writeDeviceBlockPattern(group_sets[gid]->devicePools()[0], 0, allocated[0][0], static_cast<uint8_t>(seed_base + gid * 31));
    }
    return resources;
}

void releaseDeviceResources(const std::vector<GroupSetPtr>& group_sets, const std::vector<GroupSetResource>& resources) {
    for (size_t gid = 0; gid < group_sets.size(); ++gid) {
        if (!resources[gid].device_blocks.empty()) {
            block_tree_cache_test::unreferenceDeviceBlocksForTest(*group_sets[gid], {resources[gid].device_blocks});
        }
    }
}

TEST(MemoryAndLinearDiskCacheTest, NonCudaAlignedHostMemoryAndHostPoolWork) {
    constexpr size_t kUsableBytes = 8192;
    constexpr size_t kAlignment   = 4096;

    AlignedHostMemory memory(kUsableBytes, kAlignment, "non_cuda_aligned_host_memory");
    ASSERT_NE(memory.data(), nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(memory.data()) % kAlignment, 0u);
    EXPECT_FALSE(memory.isRegistered());
    memory.data()[0]                = 0xA5;
    memory.data()[kUsableBytes - 1] = 0x5A;
    EXPECT_EQ(memory.data()[0], 0xA5);
    EXPECT_EQ(memory.data()[kUsableBytes - 1], 0x5A);

    const auto mem_tensor = torch::from_blob(memory.data(), {kUsableBytes}, torch::TensorOptions().dtype(torch::kUInt8));
#if !USING_CUDA && !USING_ROCM
    EXPECT_FALSE(mem_tensor.is_pinned());
#else
    EXPECT_TRUE(mem_tensor.is_pinned());
#endif

    auto host_cfg                  = std::make_shared<HostBlockPoolConfig>();
    host_cfg->pool_type            = BlockPoolType::HOST;
    host_cfg->pool_name            = "non_cuda_host_pool";
    host_cfg->physical_block_count = 4;
    host_cfg->payload_bytes        = 1024;
    host_cfg->stride_bytes         = 4096;
    host_cfg->alignment            = 4096;
    host_cfg->allocate_storage     = true;
    HostBlockPool host_pool(host_cfg);
    ASSERT_TRUE(host_pool.init());
    auto host_block = host_pool.malloc();
    ASSERT_TRUE(host_block.has_value());
    host_pool.incTreeRef(*host_block, BlockTreeRefType::CACHE);
    auto host_buf = host_pool.blockBuffer(*host_block);
    ASSERT_NE(host_buf.addr, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(host_buf.addr) % 4096, 0u);
    std::memset(host_buf.addr, 0x3C, 1024);
    EXPECT_EQ(static_cast<uint8_t*>(host_buf.addr)[1023], 0x3C);
    host_pool.decTreeRef(*host_block, BlockTreeRefType::CACHE);

    HostStagingBlockPool staging_pool(2, 4096);
    auto                 leases = staging_pool.tryMallocBatch(1);
    ASSERT_TRUE(leases.has_value());
    const auto staging_view = (*leases)[0].blockBuffer(256);
    ASSERT_NE(staging_view.base, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(staging_view.base) % 4096, 0u);
    std::memset(staging_view.base, 0x7E, staging_view.payload_bytes);
}

TEST(MemoryAndLinearDiskCacheTest, MemoryCacheRoundTripWithoutCuda) {
    const auto    config    = makeHybridDiskTestConfig();
    auto          allocator = initCoordinator(config);
    KVCacheConfig kv_cfg;
    kv_cfg.enable_memory_cache  = true;
    kv_cfg.memory_cache_size_mb = 2;
    kv_cfg.enable_disk_cache    = false;
    kv_cfg.enable_crc           = false;

    auto cache = createBlockTreeCache(config, kv_cfg, allocator);
    ASSERT_NE(cache, nullptr);
    EXPECT_TRUE(cache->isHostCacheEnabled());
    EXPECT_FALSE(cache->isDiskCacheEnabled());
    ASSERT_EQ(cache->groupSets().size(), 2u);

    for (const auto& group_set : cache->groupSets()) {
        ASSERT_NE(group_set->hostPool(), nullptr);
        EXPECT_EQ(group_set->diskPool(), nullptr);
        EXPECT_TRUE(isPlainDeviceTransferGroup(*group_set));

        const auto dev_blocks = block_tree_cache_test::allocateDeviceBlocksForTest(*group_set, 1);
        ASSERT_EQ(dev_blocks.size(), 1u);
        const BlockIdxType dev_block  = dev_blocks[0][0];
        const auto         host_block = group_set->hostPool()->malloc();
        ASSERT_TRUE(host_block.has_value());
        group_set->hostPool()->incTreeRef(*host_block, BlockTreeRefType::EVICT);

        const uint8_t seed = static_cast<uint8_t>(0x11 + group_set->groupSetId() * 0x22);
        writeDeviceBlockPattern(group_set->devicePools()[0], 0, dev_block, seed);

        ASSERT_TRUE(
            cache->executeTransfer(block_transfer_engine_test::makeTransferTask(
                                       {TransferDescriptor::deviceToHost(group_set->groupSetId(), {dev_block}, *host_block)}))
                .ok());
        zeroDeviceBlock(group_set->devicePools()[0], 0, dev_block);
        ASSERT_TRUE(
            cache->executeTransfer(block_transfer_engine_test::makeTransferTask(
                                       {TransferDescriptor::hostToDevice(group_set->groupSetId(), *host_block, {dev_block})}))
                .ok());
        expectDeviceBlockPattern(group_set->devicePools()[0], 0, dev_block, seed);

        group_set->hostPool()->decTreeRef(*host_block, BlockTreeRefType::EVICT);
        block_tree_cache_test::unreferenceDeviceBlocksForTest(*group_set, {{dev_block}});
    }

    // Full BlockTreeCache insert -> DEVICE eviction to HOST -> match + load round-trip.
    const CacheKeysType keys{101, 102};
    std::vector<std::vector<GroupSetResource>> path_resources;
    path_resources.push_back(makeDeviceResources(cache->groupSets(), 0x41));
    path_resources.push_back(makeDeviceResources(cache->groupSets(), 0x73));

    cache->insert(keys, path_resources, Tier::DEVICE);
    for (const auto& step : path_resources) {
        releaseDeviceResources(cache->groupSets(), step);
    }

    for (size_t gid = 0; gid < cache->groupSets().size(); ++gid) {
        ASSERT_TRUE(block_tree_cache_test::BlockTreeCacheTestPeer::evictOneForGroupSetForTest(*cache, gid, Tier::DEVICE));
        block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
        ASSERT_TRUE(block_tree_cache_test::BlockTreeCacheTestPeer::evictOneForGroupSetForTest(*cache, gid, Tier::DEVICE));
        block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
    }

    auto match = cache->match(keys, {}, /*enable_storage_backend=*/false);
    EXPECT_EQ(match.matched_device_blocks, 0u);
    EXPECT_EQ(match.matched_device_host_blocks, 2u);
    ASSERT_NE(match.async_context, nullptr);
    auto load_ctx = std::dynamic_pointer_cast<LoadAsyncContext>(match.async_context);
    ASSERT_NE(load_ctx, nullptr);

    std::vector<std::pair<size_t, BlockIndicesType>> loaded_targets;
    const auto&                                      descs = load_ctx->loadDescs();
    ASSERT_FALSE(descs.empty());
    for (size_t i = 0; i < descs.size(); ++i) {
        const auto& gs  = cache->groupSets()[descs[i].group_set_id];
        const auto  dst = block_tree_cache_test::allocateDeviceBlocksForTest(*gs, 1);
        ASSERT_EQ(dst.size(), 1u);
        load_ctx->setTargetBlocks(i, dst[0]);
        loaded_targets.emplace_back(descs[i].group_set_id, dst[0]);
    }
    ASSERT_TRUE(load_ctx->commit());
    load_ctx->waitDone();
    ASSERT_TRUE(load_ctx->success());
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);

    for (size_t i = 0; i < descs.size(); ++i) {
        const auto& desc = descs[i];
        const auto& gs   = cache->groupSets()[desc.group_set_id];
        const uint8_t expected_seed =
            static_cast<uint8_t>((desc.path_index == 0 ? 0x41 : 0x73) + desc.group_set_id * 31);
        expectDeviceBlockPattern(gs->devicePools()[0], 0, loaded_targets[i].second[0], expected_seed);
    }

    for (const auto& [gid, blocks] : loaded_targets) {
        block_tree_cache_test::unreferenceDeviceBlocksForTest(*cache->groupSets()[gid], {blocks});
    }
    block_tree_cache_test::releaseRequestRefsForTest(*cache, match.matched_device_resources);
    load_ctx.reset();
    cache.reset();
}

TEST(MemoryAndLinearDiskCacheTest, ZeroPayloadPPGroupWithoutLayoutBlockNumsSucceeds) {
    for (const bool enable_disk : {false, true}) {
        SCOPED_TRACE(enable_disk);
        auto config      = makeHybridDiskTestConfig(/*full_blocks=*/8, /*linear_blocks=*/8);
        config.layer_num = 1;
        config.setTopology(config.groups(), {{0, {"group1"}}});
        auto allocator = initCoordinator(config);

        KVCacheConfig kv_cfg;
        kv_cfg.enable_memory_cache    = true;
        kv_cfg.memory_cache_size_mb   = 2;
        kv_cfg.enable_disk_cache      = enable_disk;
        kv_cfg.disk_cache_size_mb     = enable_disk ? 1 : 0;
        block_transfer_engine_test::TempDirGuard disk_dir("zero_payload_pp_disk");
        kv_cfg.disk_cache_paths       = enable_disk ? disk_dir.path : "";
        kv_cfg.disk_cache_buffered_io = true;
        kv_cfg.enable_crc             = false;

        auto cache = createBlockTreeCache(config, kv_cfg, allocator);
        ASSERT_NE(cache, nullptr);
        EXPECT_TRUE(cache->isHostCacheEnabled());
        EXPECT_EQ(cache->isDiskCacheEnabled(), enable_disk);
        ASSERT_EQ(cache->groupSets().size(), 2u);

        const auto& full_gs   = cache->groupSets()[0];
        const auto& linear_gs = cache->groupSets()[1];
        EXPECT_EQ(full_gs->groupType(), CacheGroupType::FULL);
        EXPECT_EQ(full_gs->payloadBytes(), 0u);
        ASSERT_NE(full_gs->hostPool(), nullptr);
        EXPECT_FALSE(full_gs->hostPool()->config().allocate_storage);
        EXPECT_EQ(full_gs->hostPool()->strideBytes(), 0u);
        EXPECT_EQ(full_gs->hostPool()->totalBlocksNum(), 7u);
        if (enable_disk) {
            ASSERT_NE(full_gs->diskPool(), nullptr);
            EXPECT_FALSE(full_gs->diskPool()->config().allocate_storage);
            EXPECT_EQ(full_gs->diskPool()->strideBytes(), 0u);
            EXPECT_EQ(full_gs->diskPool()->totalBlocksNum(), 7u);
        } else {
            EXPECT_EQ(full_gs->diskPool(), nullptr);
        }

        EXPECT_EQ(linear_gs->groupType(), CacheGroupType::LINEAR);
        EXPECT_GT(linear_gs->payloadBytes(), 0u);
        ASSERT_NE(linear_gs->hostPool(), nullptr);
        EXPECT_TRUE(linear_gs->hostPool()->config().allocate_storage);
        EXPECT_GT(linear_gs->hostPool()->strideBytes(), 0u);
        if (enable_disk) {
            EXPECT_NE(linear_gs->diskPool(), nullptr);
        } else {
            EXPECT_EQ(linear_gs->diskPool(), nullptr);
        }

        cache->stopBackgroundTasks();
        cache.reset();
        for (const auto& pool : allocator->groupBlockPools()) {
            EXPECT_EQ(pool->freeBlocksNum(), pool->totalBlocksNum());
        }
    }
}

}  // namespace
}  // namespace rtp_llm
