#pragma once
#include <stdint.h>

// Merge the sorted DSpark rank shortlists after their allgather (default 1); 0 = the winner search.
#ifndef KIMI_DSPARK_SHORTLIST_MERGE
#define KIMI_DSPARK_SHORTLIST_MERGE 1
#endif
#ifndef KIMI_DSPARK_SHORTLIST_MERGE_CHECK
#define KIMI_DSPARK_SHORTLIST_MERGE_CHECK 0
#endif
#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK && !KIMI_DSPARK_SHORTLIST_MERGE
#error "Shortlist checking requires KIMI_DSPARK_SHORTLIST_MERGE=1"
#endif

namespace kimi::shortlist {
constexpr uint32_t kCount = 256;
constexpr float kSpent = -1e38f;
constexpr uint32_t kIdMask = 0xfffffu;

struct Entry {
    uint32_t id;
    float score;
};

#if KIMI_DSPARK_SHORTLIST_MERGE
#ifdef __CUDACC__
#define SHORTLIST_INLINE __host__ __device__ __forceinline__
#else
#define SHORTLIST_INLINE inline
#endif

SHORTLIST_INLINE bool precedes(Entry a, Entry b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

// Partition the first k winners between two descending lists. With i on the left,
// right[k-1-i] is the last right entry in the prefix. If left[i] precedes it,
// the prefix needs more left entries. Both next entries exist because k < 256.
SHORTLIST_INLINE Entry merge_at(const Entry* left, const Entry* right, uint32_t k) {
    uint32_t lo = 0, hi = k;
    while (lo < hi) {
        uint32_t i = (lo + hi) / 2;
        if (precedes(right[k - 1 - i], left[i])) hi = i;
        else lo = i + 1;
    }
    const Entry a = left[lo], b = right[k - lo];
    return precedes(b, a) ? b : a;
}

// The winner search marks only the score spent. Once all remaining scores
// equal kSpent, the smallest original id wins every remaining slot.
SHORTLIST_INLINE Entry finish(Entry e, uint32_t min_id) {
    return {(e.score == kSpent ? min_id : e.id) & kIdMask, e.score};
}
#undef SHORTLIST_INLINE
#endif

#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
struct CheckCounters {
    unsigned long long rows, mismatches;
};
#endif
}  // namespace kimi::shortlist
