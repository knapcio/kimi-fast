#pragma once
#include <cstdint>

namespace kimi::vision {
// All ranks use the same plan-time snapshot. A failed query contributes zero.
constexpr uint32_t preferred_rank(const uint64_t* available, uint32_t world) {
    uint32_t best = UINT32_MAX;
    for (uint32_t r = 0; r < world; ++r) {
        if (available[r] && (best == UINT32_MAX || available[r] > available[best])) best = r;
    }
    return best;
}

// A fixed pool must fit in full. An automatic pool may shrink to its scheduler
// and mirror floor. An oversized optional pack leaves the text plan available.
constexpr uint64_t fit_reservation(uint64_t bytes, uint64_t ceiling, uint64_t total,
                                   uint64_t fixed, uint64_t kv_floor, bool automatic) {
    const uint64_t floor = automatic && fixed + kv_floor < total ? fixed + kv_floor : total;
    return floor <= ceiling && bytes <= ceiling - floor ? bytes : 0;
}
}  // namespace kimi::vision
