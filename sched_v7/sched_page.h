#pragma once

#include <stdint.h>
#include <cuda_runtime.h>

#define SCHED_PAGE_REPL_BIT 0x40000000u

// Tagged pages encode their local physical address. The logical block selects
// the sole contributor when a distributed gather, score or spill reads a replica.
static __host__ __device__ inline uint32_t sched_page_owner(uint32_t gp, uint32_t lp, uint32_t world) {
    return ((gp & SCHED_PAGE_REPL_BIT) ? lp : gp) % world;
}

static __host__ __device__ inline uint32_t sched_page_local_index(uint32_t gp, uint32_t world) {
    return (gp & SCHED_PAGE_REPL_BIT) ? (gp & ~SCHED_PAGE_REPL_BIT) : gp / world;
}

static __host__ __device__ inline bool sched_page_decode_local(
    uint32_t gp, uint32_t lp, uint32_t rank, uint32_t world,
    bool use_all_replicas, uint32_t* local) {
    if (gp >= 0x80000000u || world == 0u) return false;
    if (!(use_all_replicas && (gp & SCHED_PAGE_REPL_BIT)) &&
        sched_page_owner(gp, lp, world) != rank) return false;
    *local = sched_page_local_index(gp, world);
    return true;
}

#if KIMI_PREFILL_DSA_THRESH
// Owner lists are sorted by logical page, and can describe prefix plus append.
static __host__ __device__ inline uint32_t sched_prefix_page_count(
    const uint32_t* logical, uint32_t count, uint32_t prefix_len) {
    const uint32_t end = (prefix_len >> 8u) + ((prefix_len & 255u) != 0u);
    if (!count || logical[count - 1] < end) return count;
    uint32_t lo = 0;
    while (lo < count) {
        const uint32_t mid = lo + (count - lo) / 2;
        if (logical[mid] < end) lo = mid + 1;
        else count = mid;
    }
    return lo;
}
#endif
