#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "absl/status/statusor.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuInterfaces.h"
#include "rtp_llm/cpp/normal_engine/tpu/TpuStepTypes.h"

namespace rtp_llm {
namespace tpu {

struct TpuBatchBuilderConfig {
    std::string primary_kv_tag = "full";
};

// Pure-CPU batch builder and execution-mode classifier for the TPU 2-Graph
// speculative and async normal pipelines. Contains zero CUDA dependencies.
class TpuBatchBuilder final : public ITpuBatchBuilder {
public:
    explicit TpuBatchBuilder(TpuBatchBuilderConfig config = {});
    ~TpuBatchBuilder() override = default;

    absl::StatusOr<TpuStepBatch>
    build(const ScheduleOutput& schedule_output, const TpuWorkerCapabilities& caps, uint64_t step_id) override;

    // Releases a previously assigned FutureMap slot outside ScheduleOutput reclamation.
    void releaseSlot(int64_t stream_id);

    // Clears all persistent FutureMap slot assignments (e.g., on worker FIFO reset).
    void resetSlots();

    // Returns the number of currently tracked stream->slot mappings.
    size_t activeSlotCount() const;

private:
    void    reclaimFinishedSlotsLocked(const ScheduleOutput& schedule_output, int32_t capacity);
    int32_t assignSlotLocked(int64_t                                  stream_id,
                             int32_t                                  capacity,
                             const std::unordered_map<int64_t, bool>& active_ids);
    std::vector<int32_t> extractBlockTable(const GenerateStreamPtr& stream) const;

    TpuBatchBuilderConfig                config_;
    mutable std::mutex                   slot_mutex_;
    std::unordered_map<int64_t, int32_t> stream_slots_;
    std::vector<bool>                    slot_in_use_;
};

}  // namespace tpu
}  // namespace rtp_llm
