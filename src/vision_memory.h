#pragma once
#include <cstdint>

namespace kimi::vision {
// A fixed pool must fit in full. An automatic pool may shrink to its scheduler
// and mirror floor. An oversized optional pack leaves the text plan available.
constexpr uint64_t fit_reservation(uint64_t bytes, uint64_t ceiling, uint64_t total,
                                   uint64_t fixed, uint64_t kv_floor, bool automatic) {
    const uint64_t floor = automatic && fixed + kv_floor < total ? fixed + kv_floor : total;
    return floor <= ceiling && bytes <= ceiling - floor ? bytes : 0;
}
}  // namespace kimi::vision
