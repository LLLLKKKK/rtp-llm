#pragma once

#include <cstdint>

namespace rtp_llm {
namespace tpu {

// NormalEngine routes EVERY TPU model (plain sync, async 1-graph, spec/MTP 2-graph: py_model has
// `tpu_worker_capabilities`) through TpuExecutor. TP/EP/CP/DP live in the JAX mesh and the
// per-host DP coordinator, so the C++ engine itself runs a single pipeline stage.
inline bool tpuPipelineParallelismSupported(int64_t pp_size) {
    return pp_size <= 1;
}

}  // namespace tpu
}  // namespace rtp_llm
