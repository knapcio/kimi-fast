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

template<class Build, class Vote, class Fence>
SchedStatus build_with_tip_fence(SchedEngine* sched, BatchedStepDescriptor& batch, Build build, Vote vote, Fence fence) {
    constexpr uint8_t ok = 1, refused = 2, oom = 4, recoverable = 8, no_fence = 16;
    for (unsigned attempt = 0; ; ++attempt) {
        const SchedStatus st = build();
        uint8_t local = 0;
        if (st == SCHED_OK || st == SCHED_ERR_ADMISSION) {
            local = recoverable | (st == SCHED_OK ? ok : refused);
            if (attempt || !sched_v7_plan_needs_tip_fence(sched)) local |= no_fence;
        } else if (st == SCHED_ERR_OOM) local = oom;
        uint8_t agreed = local;
        if (!vote(local, agreed)) return SCHED_ERR_STATE;
        if (!(agreed & recoverable)) return (agreed & oom) ? SCHED_ERR_OOM : SCHED_ERR_STATE;
        if (agreed & no_fence) return (agreed & (ok | refused)) ? st : SCHED_ERR_STATE;
        sched_v7_discard_unlaunched_batch(sched, &batch);
        const SchedStatus ready = fence();
        if (ready != SCHED_OK) return ready;
    }
}

}  // namespace kimi::sched
#endif
