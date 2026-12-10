// TP6 routed-latent projection and its byte-copy gather row.
#pragma once
#include "../include/kimi_fast.h"

// Keep repacked peer Down shards at boot and project the sequence-parallel owner's rows.
#ifndef KIMI_PREFILL_DOWN_OWNER_ROWS
#define KIMI_PREFILL_DOWN_OWNER_ROWS 0
#endif
// Also run the column-sharded projection and gather, comparing all final outputs.
#ifndef KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
#define KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK 0
#endif
static_assert(KIMI_PREFILL_DOWN_OWNER_ROWS == 0 || KIMI_PREFILL_DOWN_OWNER_ROWS == 1);
static_assert(KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK == 0 || KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK == 1);
static_assert(KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK == 0 || KIMI_PREFILL_DOWN_OWNER_ROWS == 1);

#if KIMI_PREFILL_DOWN_OWNER_ROWS
namespace kimi_prefill_v7::owner_down {
// Separate capability bits let mixed release/check/legacy builds use the common router tier.
constexpr uint8_t tier_bit = KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK ? 4u : 2u;
constexpr uint8_t router_vote(uint8_t router_fits, bool down_fits) {
    return router_fits && down_fits ? uint8_t(router_fits | tier_bit) : router_fits;
}
constexpr uint32_t max_rows(uint32_t first, uint32_t second) {
    return (first + KIMI_TP_RANKS - 1) / KIMI_TP_RANKS + (second + KIMI_TP_RANKS - 1) / KIMI_TP_RANKS;
}
constexpr bool all_have_rows(uint32_t first, uint32_t second) {
    return first >= KIMI_TP_RANKS && (!second || second >= KIMI_TP_RANKS);
}
#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
// Each rank contributes its own slot. All other slots are the identity for bitwise AND.
struct Report {
    unsigned long long counts[KIMI_TP_RANKS][2];
    unsigned long long ok = 1;
    Report() {
        for (auto& pair : counts) pair[0] = pair[1] = ~0ull;
    }
    void totals(unsigned long long& rows, unsigned long long& mismatches) const {
        rows = mismatches = 0;
        for (const auto& pair : counts) {
            rows += pair[0];
            mismatches += pair[1];
        }
    }
};
#endif
#ifdef __CUDACC__
#define DOWN_OWNER_HD __host__ __device__
#else
#define DOWN_OWNER_HD
#endif
DOWN_OWNER_HD constexpr uint32_t cols(uint32_t r) { return r < 4u ? 608u : 576u; }
DOWN_OWNER_HD constexpr uint32_t offset(uint32_t r) { return r <= 4u ? r * 608u : 2432u + (r - 4u) * 576u; }
DOWN_OWNER_HD constexpr size_t segment_index(uint32_t col, uint32_t row, uint32_t rows) {
    const uint32_t rank = col < 2432 ? col / 608 : 4 + (col - 2432) / 576;
    return size_t(offset(rank)) * rows + size_t(row) * cols(rank) + (col - offset(rank));
}
#undef DOWN_OWNER_HD
constexpr size_t weight_bytes(uint32_t r) { return size_t(cols(r)) * KIMI_HIDDEN; }
constexpr size_t padded_bytes = (weight_bytes(0) * 33 / 32 + 8191) / 8192 * 8192;
constexpr uint32_t wire_cols = KIMI_ROUTED_HIDDEN + KIMI_TOP_K * 4;  // BF16 units, ids then gates
static_assert(offset(KIMI_TP_RANKS) == KIMI_ROUTED_HIDDEN);
}  // namespace kimi_prefill_v7::owner_down
#endif
