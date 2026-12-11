// Queue a follower while a producer can still complete another shared cache block.
#pragma once

#ifndef KIMI_COALESCE_COLD_PREFIX
#define KIMI_COALESCE_COLD_PREFIX 0  // opt-in (docs/v151-switches.md, bit 28)
#endif

#if KIMI_COALESCE_COLD_PREFIX && defined(__cplusplus)
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace kimi::sched {

// At least the final follower token must execute to produce logits. A producer can
// publish its last page even when its own prompt ends exactly on the boundary.
inline uint32_t shared_boundary(const uint32_t* follower, uint32_t count,
                                const uint32_t* producer, uint32_t producer_count, uint32_t page) {
    if (!count) return 0u;
    const uint32_t end = std::min(count - 1u, producer_count);
    uint32_t pos = 0u;
    while (end - pos >= page &&
           std::memcmp(follower + pos, producer + pos, std::size_t(page) * sizeof(uint32_t)) == 0) {
        pos += page;
    }
    return pos;
}

// A deeper existing checkpoint (including a restored NVMe tip) independently satisfies this
// request. Only the matched producer's outstanding boundary or newly published state needs isolation.
inline bool needs_serial_release(uint32_t shared, uint32_t warm, uint32_t requested,
                                 uint32_t prefill_done, uint32_t initial_hit) {
    return shared && warm <= shared &&
           ((requested && shared >= requested) || (warm == shared && warm <= prefill_done && warm > initial_hit));
}

}  // namespace kimi::sched
#endif
