#pragma once

#include "absl/status/status.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuInterfaces.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuStepTypes.h"

namespace rtp_llm {
namespace tpu {

// Commits TPU step outputs back to GenerateStream instances while enforcing
// Gate R1 terminal-stream filtering, processor/worker error propagation, and
// symmetric async bookkeeping reference counting.
class TpuStreamCommitter final : public ITpuStreamCommitter {
public:
    TpuStreamCommitter()           = default;
    ~TpuStreamCommitter() override = default;

    void         beginAsyncBookkeeping(const TpuStepBatch& batch) override;
    void         endAsyncBookkeeping(const TpuStepBatch& batch) override;
    absl::Status commit(const TpuStepBatch&     batch,
                        const TpuStepResult&    result,
                        const TpuXgrammarMasks& masks) override;
    void         abortBatch(const TpuStepBatch& batch, const ErrorInfo& error) override;
};

}  // namespace tpu
}  // namespace rtp_llm
