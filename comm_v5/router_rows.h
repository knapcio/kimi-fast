// Compact prefill payload: padded BF16 down rows followed by the owner's candidate rows.
#pragma once
#include "kimi_comm_v5.h"

// Discard non-owner candidate rows in the replicated-router bulk gather (default 1 since v1.5.2).
#ifndef KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
#define KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS 1
#endif
// Replay the dense gather and compare its down columns, gates and IDs.
#ifndef KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK
#define KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK 0
#endif
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK && !KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
#error "Router row checking requires the compact gather"
#endif

#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS && defined(__cplusplus)
namespace kimi_comm_v5 {

// Zero selects the default 16 candidates. Both compact kernels use this fixed row width.
inline bool compact_router_width_supported(const CommV5DownRouterDesc& desc) {
    return desc.top_k == 0u || desc.top_k == COMM_V5_ROUTER_TOP_K;
}

struct RouterRowRange {
    uint32_t begin, count;
};

struct RouterRowLayout {
    RouterRowRange region[COMM_V5_MAX_RANKS][2];
    uint64_t tag;
};

// Intersect each region's owner interval with the collective slice. All offsets in the
// resulting ranges are relative to the slice, including when a slice crosses the split.
inline RouterRowLayout router_row_layout(uint32_t ranks, uint32_t total, uint32_t split,
                                         uint32_t first, uint32_t rows) {
    RouterRowLayout layout{};
    for (uint32_t r = 0; r < ranks; ++r) {
        for (uint32_t h = 0; h < 2; ++h) {
            uint32_t n = h ? total - split : split;
            uint32_t start = (h ? split : 0u) + kimi_comm_v5_owner_row_begin(r, n, ranks);
            uint32_t end = start + kimi_comm_v5_owner_row_count(r, n, ranks);
            if (start < first) start = first;
            if (end > first + rows) end = first + rows;
            if (start < end) layout.region[r][h] = {start - first, end - start};
        }
    }
    // Serving chunks contain at most 4096 rows. Encode the full ownership geometry.
    layout.tag = (0x63ull << 56) | (uint64_t(total) << 42) | (uint64_t(split) << 28) |
                 (uint64_t(first) << 14) | rows;
    return layout;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline int router_packed_row(const RouterRowRange (&ranges)[2], uint32_t row) {
    if (row - ranges[0].begin < ranges[0].count) return int(row - ranges[0].begin);
    if (row - ranges[1].begin < ranges[1].count) return int(ranges[0].count + row - ranges[1].begin);
    return -1;
}

void compact_router_send(const CommV5DevMem& mem, const CommV5DownRouterDesc& desc,
                         const __nv_bfloat16* down, const CommV5RouterCand* cands,
                         uint32_t rows, uint32_t slot, RouterRowLayout layout, cudaStream_t stream);
void compact_router_wait(const CommV5DevMem& mem, const CommV5DownRouterDesc& desc,
                         __nv_bfloat16* down, float* gates, uint32_t* ids,
                         uint32_t rows, uint32_t slot, RouterRowLayout layout, cudaStream_t stream);

}  // namespace kimi_comm_v5
#endif
