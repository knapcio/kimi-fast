// Row layout for two independently planned prefill slices.
#pragma once
#include <cstdint>

// Build the paired v7 forward entry point and its routed-expert pass.
#ifndef KIMI_PACKED_PREFILL
#define KIMI_PACKED_PREFILL 0
#endif

#if KIMI_PACKED_PREFILL
namespace kimi_prefill_v7 {

// Keep each member below the 512-row ping-pong threshold. With pre-WHT enabled
// every FC1 uses BM=80, including when the combined row count crosses 512.
inline bool packed_pair_fits(uint32_t first, uint32_t second, uint32_t capacity) {
    return first && second && first < 512u && second < 512u &&
           first <= capacity && second <= capacity - first;
}

inline constexpr uint32_t packed_context_cap = 32768u;

// A fresh partial first page has no shared prefix and no checkpoint to publish.
// Up to eight tokens use a different standalone forward.
inline bool packed_fresh_member(uint32_t pos, uint32_t rows, uint32_t page_rows,
                                uint32_t context_capacity, float temperature, uint32_t logprobs) {
    return pos == 0 && rows > 8u && rows < page_rows && rows <= context_capacity &&
           temperature == 0.0f && logprobs == 0u;
}

// Two-stage MLA with a full-prefix gather and exactly one newly admitted tail
// page. Neither member crosses an interior checkpoint or needs selected-key MLA.
inline bool packed_cached_member(uint32_t pos, uint32_t hit, uint32_t rows, uint32_t page_rows,
                                 uint32_t bulk_capacity, float temperature, uint32_t logprobs) {
    return pos == hit && pos >= 16384u && pos < packed_context_cap && page_rows && pos % page_rows == 0 &&
           rows && rows < page_rows && rows <= packed_context_cap - pos && pos + rows <= bulk_capacity &&
           temperature == 0.0f && logprobs == 0u;
}

// Host storage for one member's two-stage attention. Preserve ascending
// logical positions within each owner's list, as the standalone DSA pass does.
template<uint32_t World, uint32_t PageRows>
struct PackedPageMap {
    static_assert(World && PageRows && packed_context_cap % PageRows == 0u);
    static constexpr uint32_t max_pages = packed_context_cap / PageRows;
    uint32_t pages[max_pages]{};
    uint32_t counts[World]{};
    uint32_t logical[World * max_pages]{};
    uint32_t rows[PageRows]{}, offsets[PageRows]{}, dest[PageRows]{};

    template<class Owner>
    uint32_t partition(uint32_t start, uint32_t n, Owner owner) {
        if (!n || n >= PageRows || start >= packed_context_cap || n > packed_context_cap - start) return 0u;
        uint32_t np = (start + n + PageRows - 1u) / PageRows;
        uint32_t stride = 0u;
        for (auto& count : counts) count = 0;
        for (uint32_t lp = 0; lp < np; ++lp) {
            uint32_t rank = owner(pages[lp], lp);
            if (rank >= World) return 0u;
            if (++counts[rank] > stride) stride = counts[rank];
        }
        uint32_t cursor[World]{};
        for (uint32_t lp = 0; lp < np; ++lp) {
            uint32_t rank = owner(pages[lp], lp);
            logical[rank * stride + cursor[rank]++] = lp;
        }
        for (uint32_t i = 0; i < n; ++i) {
            rows[i] = i;
            offsets[i] = (start + i) % PageRows;
            dest[i] = pages[(start + i) / PageRows];
        }
        return stride;
    }
};

// The device trace is [initial in, initial out, final in, final out].
// A verification failure shared by all rows from the outset is row-independent.
inline bool packed_moe_needs_replay(const uint32_t flags[4]) {
    return (flags[0] && !flags[2]) || (flags[1] && !flags[3]);
}

}  // namespace kimi_prefill_v7
#endif
