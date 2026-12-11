#pragma once

#include "sched_v7.h"
#include "../include/kimi_fast_batch.h"

#if KIMI_PARTIAL_TIP_CACHE
namespace kimi::sched {

// Step status is agreed before a rejected group may fence, retry or yield to another group.
template<class Step, class Vote, class Fence>
int32_t step_with_tip_retry(SchedEngine* sched, Step step, Vote vote, Fence fence) {
    const int32_t rc = step();
    if (rc != KIMI_BATCH_ERR_ADMISSION) return rc;
    // AND the no-fence bit: a pending tip on any rank fences every rank.
    const uint8_t local = sched_v7_has_pending_tip(sched) ? 0u : 1u;
    uint8_t no_fence = local;
    if (!vote(local, no_fence)) return KIMI_BATCH_ERR_RDMA;
    if (no_fence) return rc;
    const int32_t fence_rc = fence();
    return fence_rc == KIMI_BATCH_OK ? step() : fence_rc;
}

}  // namespace kimi::sched
#endif
