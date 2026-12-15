#pragma once

#include "../include/kimi_fast.h"
#if KIMI_TURBO_EDV_SPECIAL_GUARD
#include <algorithm>
#include <vector>

namespace kimi {

#if KIMI_TURBO_EDV_SPECIAL_GUARD
// A guarded window pays only for private draft experts. With just the
// implicit root, preserve the original root-inclusive budget and priorities.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t edv_free_rows(uint32_t exact, bool continuation = false) {
    // In a later wide-copy tile, local row zero is itself a draft.
    if (continuation) return exact;
    return (exact & ~1u) ? (exact | 1u) : 0u;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool edv_charge_pin(bool owner, bool pinned, uint32_t rows, uint32_t exact) {
    return owner && pinned && !(rows & edv_free_rows(exact));
}

// The row consuming a marker predicts the first token after it. Its children
// consume that token. Other branches stay eligible for filtering.
inline uint32_t edv_exact_rows(const std::vector<uint32_t>& ids, const uint32_t* tokens,
                               const int32_t* parents, uint32_t rows) {
    static_assert(KIMI_MAX_DECODE_M <= 16, "exact rows occupy the upper half of the device step flags");
    uint32_t markers = 0u, exact = 1u;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t bit = 1u << r;
        if (std::binary_search(ids.begin(), ids.end(), tokens[r])) {
            markers |= bit;
            exact |= bit;
        } else if (uint32_t(parents[r]) < r && (markers & (1u << parents[r]))) {
            exact |= bit;
        }
    }
    return exact;
}

inline uint32_t edv_step_flags(const std::vector<uint32_t>& ids, const KimiStepState& s) {
    const uint32_t rows = std::min<uint32_t>(s.active_rows, KIMI_MAX_DECODE_M);
    return (s.flags & 0xffffu) | (edv_exact_rows(ids, s.tokens, s.tree_parent, rows) << 16);
}

#endif


// FNV-1a on little-endian uint32 IDs, independent of host byte order.
inline uint32_t edv_special_hash(const std::vector<uint32_t>& ids) {
    uint32_t hash = 2166136261u;
    for (uint32_t id : ids) {
        for (unsigned shift = 0; shift < 32; shift += 8)
            hash = (hash ^ ((id >> shift) & 255u)) * 16777619u;
    }
    return hash;
}

}  // namespace kimi
#endif
