// Device calls are unreachable in metadata-only scheduler tests.
#pragma once
#include "sched_internal.h"
#include <cstdlib>

constexpr int cudaSuccess = 0;
constexpr int cudaEventDisableTiming = 2;
constexpr int cudaMemcpyHostToDevice = 1;
constexpr int cudaMemcpyDeviceToDevice = 3;

inline int cudaMalloc(void**, size_t) { std::abort(); }
inline int cudaFree(void*) { std::abort(); }
inline int cudaMemset(void*, int, size_t) { std::abort(); }
inline int cudaMemcpy(void*, const void*, size_t, int) { std::abort(); }
inline int cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) { std::abort(); }
inline int cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t) { std::abort(); }
inline int cudaStreamSynchronize(cudaStream_t) { std::abort(); }
inline int cudaEventCreateWithFlags(cudaEvent_t*, unsigned) { std::abort(); }
inline int cudaEventDestroy(cudaEvent_t) { std::abort(); }
inline int cudaEventQuery(cudaEvent_t) { std::abort(); }
inline int cudaEventRecord(cudaEvent_t, cudaStream_t) { std::abort(); }
inline int cudaEventSynchronize(cudaEvent_t) { std::abort(); }

inline SchedStatus sched_v7_launch_kda_slot_zero(SchedEngine*, uint32_t, cudaStream_t) { std::abort(); }
inline SchedStatus sched_v7_launch_kda_slot_copy(SchedEngine*, uint32_t, uint32_t, cudaStream_t) { std::abort(); }
inline SchedStatus sched_v7_launch_pointer_swap_commit(SchedEngine*, const uint32_t*, const uint32_t*, uint32_t,
                                                       cudaStream_t) { std::abort(); }
inline SchedStatus sched_v7_launch_batched_kda_commit_log(SchedEngine*, const SchedKdaLogBatch*, uint32_t,
    const float*, const __nv_bfloat16*, uint64_t, cudaStream_t) { std::abort(); }
inline SchedStatus sched_v7_launch_kda_commit_tree_logs_wide(SchedEngine*, const SchedKdaLogBatchWide*, uint32_t,
    const float*, const __nv_bfloat16*, uint64_t, cudaStream_t) { std::abort(); }
namespace kimi::sched {
inline SchedStatus launch_accepted_kv(SchedEngine*, const SchedStagedKv&, const AcceptedKvRows&, uint32_t,
                                      cudaStream_t) { std::abort(); }
}
#if KIMI_REPL_HEAD_DEMOTE
inline bool SchedEngine::copy_head_page(uint32_t, uint32_t) { std::abort(); }
#endif
