#pragma once
#include <cstdint>

// Replicate the committed MLA rows of a single 8K–16K sharded decode sequence.
#ifndef KIMI_MLA_LOCAL_MIRROR
#define KIMI_MLA_LOCAL_MIRROR 0
#endif
// Gather selected rows independently and compare their bytes with the direct attention inputs.
#ifndef KIMI_MLA_LOCAL_MIRROR_CHECK
#define KIMI_MLA_LOCAL_MIRROR_CHECK 0
#endif
static_assert(KIMI_MLA_LOCAL_MIRROR == 0 || KIMI_MLA_LOCAL_MIRROR == 1);
static_assert(KIMI_MLA_LOCAL_MIRROR_CHECK == 0 ||
              (KIMI_MLA_LOCAL_MIRROR_CHECK == 1 && KIMI_MLA_LOCAL_MIRROR == 1));

namespace kimi::mla_mirror {
constexpr uint32_t first_length = 8192u;
constexpr uint32_t capacity = 16384u;
constexpr uint32_t page_size = 256u;
constexpr uint32_t width = 576u;
constexpr uint64_t layer_elems = uint64_t(capacity) * width;

inline bool in_window(uint32_t n) { return n >= first_length && n <= capacity; }

// Only consecutive accepted slices extend a materialized prefix. Crossing the upper
// boundary retires it; the commit kernel clips stores in that last slice at capacity.
inline bool append_slice(uint32_t& valid, uint32_t start, uint32_t count) {
    if (!valid || valid != start) { valid = 0u; return false; }
    valid = count <= capacity - start ? start + count : 0u;
    return true;
}

inline uint64_t bytes(uint32_t layers) {
    return layers ? layers * layer_elems * 2u + (KIMI_MLA_LOCAL_MIRROR_CHECK ? 256u : 0u) : 0u;
}

// Immutable kernel argument for a cold fill. Each logical page has a distinct packed range,
// including aliases of a physical page. A partial last page contributes only committed rows.
struct FillPlan {
    uint32_t offsets[8]{}, counts[8]{};
    uint32_t gp[capacity / page_size]{}, packed[capacity / page_size]{};
    uint32_t peak{}, pages{};

    template<class Owner>
    void build(const uint32_t* table, uint32_t rows, uint32_t world, Owner owner) {
        pages = (rows + page_size - 1u) / page_size;
        for (uint32_t p = 0; p < pages; ++p) {
            gp[p] = table[p];
            const uint32_t rank = owner(gp[p], p, world);
            packed[p] = counts[rank];
            const uint32_t left = rows - p * page_size;
            counts[rank] += left < page_size ? left : page_size;
        }
        for (uint32_t r = 0; r < world; ++r) {
            if (r) offsets[r] = offsets[r - 1] + counts[r - 1];
            if (counts[r] > peak) peak = counts[r];
        }
        for (uint32_t p = 0; p < pages; ++p) packed[p] += offsets[owner(gp[p], p, world)];
    }
};
}
