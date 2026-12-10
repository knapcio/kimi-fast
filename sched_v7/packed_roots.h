#pragma once

#include "sched_internal.h"

namespace kimi::sched {

// With the scheduler held by the step, the next slots on the free list can
// stage the forward without changing cache ownership or either sequence.
inline SchedStatus plan_packed_roots(const KdaSlabPool& pool, const uint32_t (&src)[2],
                                     uint32_t (&dst)[2], uint32_t& clones) {
    clones = 0;
    for (unsigned i = 0; i < 2; ++i) {
        uint32_t slot = src[i];
        if (slot >= pool.total_slots || !pool.refcount[slot]) return SCHED_ERR_STATE;
        dst[i] = slot;
        if (pool.in_prefix_cache[slot]) {
            if (pool.refcount[slot] < (src[0] == src[1] ? 3u : 2u)) return SCHED_ERR_STATE;
            if (clones == pool.free_list.size()) return SCHED_ERR_ADMISSION;
            ++clones;
            dst[i] = pool.free_list[pool.free_list.size() - clones];
        } else if (pool.refcount[slot] != 1u) {
            return SCHED_ERR_ADMISSION;
        }
    }
    return dst[0] != dst[1] ? SCHED_OK : SCHED_ERR_STATE;
}
}  // namespace kimi::sched
