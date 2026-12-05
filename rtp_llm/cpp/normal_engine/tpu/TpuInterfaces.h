#pragma once

#include <cstdint>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerBase.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuStepTypes.h"

namespace rtp_llm {
namespace tpu {

// Builds pure-CPU TpuStepBatch inputs and classifies execution mode (normal vs
// 2-Graph speculative vs SYNC_FALLBACK). Zero CUDA dependencies.
class ITpuBatchBuilder {
public:
    virtual ~ITpuBatchBuilder() = default;

    virtual absl::StatusOr<TpuStepBatch>
    build(const ScheduleOutput& schedule_output, const TpuWorkerCapabilities& caps, uint64_t step_id) = 0;
};

// Asynchronous CPU xgrammar / SpecLogitsVerifyRunner overlap stage.
// Must fast-path in ~0 us when no stream has an active SPEC_VERIFY processor.
class ITpuXgrammarOverlap {
public:
    virtual ~ITpuXgrammarOverlap() = default;

    virtual void                             launchAsync(const TpuStepBatch& batch) = 0;
    virtual absl::StatusOr<TpuXgrammarMasks> awaitResult()                          = 0;
    virtual void                             cancelAndDrain()                       = 0;
};

// Bridge between TpuExecutor and TPU worker runtime (two-phase FIFO Graph 1 /
// Graph 2 RPCs + safe synchronous fallback + FIFO poison recovery).
class ITpuWorkerBridge {
public:
    virtual ~ITpuWorkerBridge() = default;

    virtual TpuWorkerCapabilities          capabilities() const                                          = 0;
    virtual absl::StatusOr<TpuGraph1Handle> submitGraph1(const TpuStepBatch& batch)                     = 0;
    virtual absl::StatusOr<TpuStepResult>  fetchNormal(const TpuGraph1Handle& handle, int64_t timeout_ms) = 0;
    virtual absl::StatusOr<TpuGraph2Handle> submitGraph2(const TpuStepBatch&     batch,
                                                        const TpuGraph1Handle&  g1,
                                                        const TpuXgrammarMasks& masks)                  = 0;
    virtual absl::StatusOr<TpuStepResult>  fetchGraph2(const TpuGraph2Handle& handle, int64_t timeout_ms) = 0;
    virtual absl::StatusOr<TpuStepResult>  runSyncFallback(const TpuStepBatch&     batch,
                                                           const TpuXgrammarMasks& masks)               = 0;
    virtual absl::Status                   reset()                                                       = 0;
};

// Applies finished/aborted filtering (R1), per-stream errors, KV update/specUpdate,
// and async bookkeeping refcounting on GenerateStream instances.
class ITpuStreamCommitter {
public:
    virtual ~ITpuStreamCommitter() = default;

    virtual void         beginAsyncBookkeeping(const TpuStepBatch& batch)                                         = 0;
    virtual void         endAsyncBookkeeping(const TpuStepBatch& batch)                                           = 0;
    virtual absl::Status commit(const TpuStepBatch& batch, const TpuStepResult& result, const TpuXgrammarMasks& masks) = 0;
    virtual void         abortBatch(const TpuStepBatch& batch, const ErrorInfo& error)                            = 0;
};

}  // namespace tpu
}  // namespace rtp_llm
