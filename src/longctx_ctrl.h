#pragma once
#include <cstdint>

// C=1 sharded decode uses score/slot DSA records and a single-CTA loop for late KV rounds.
#ifndef KIMI_LONGCTX_CTRL_SLIM
#define KIMI_LONGCTX_CTRL_SLIM 0
#endif
// Replay the original collectives and compare their outputs in the C=1 pass.
#ifndef KIMI_LONGCTX_CTRL_SLIM_CHECK
#define KIMI_LONGCTX_CTRL_SLIM_CHECK 0
#endif
static_assert(KIMI_LONGCTX_CTRL_SLIM == 0 || KIMI_LONGCTX_CTRL_SLIM == 1, "invalid long-context mode");
static_assert(KIMI_LONGCTX_CTRL_SLIM_CHECK == 0 ||
              (KIMI_LONGCTX_CTRL_SLIM == 1 && KIMI_LONGCTX_CTRL_SLIM_CHECK == 1), "invalid long-context check");

#if KIMI_LONGCTX_CTRL_SLIM
namespace kimi::longctx {
// All ranks AND the existing one-byte arena readiness vote. Older senders contribute 0 or 1.
// A failed reservation must clear every bit, including both optional transport capabilities.
// Bits 1 / 2 of the byte belong to KIMI_DSA_GLOBAL_THRESHOLD (prefill_v7/dsa_threshold.h).
constexpr uint8_t slim_bit = 8u, check_bit = 16u;
constexpr uint8_t ready_vote(bool ready, bool sharded, bool check) {
    return ready ? uint8_t(1u | (sharded ? slim_bit : 0u) | (sharded && check ? check_bit : 0u)) : 0u;
}

struct CheckCounts {
    unsigned long long keys, key_mismatches, rows, row_mismatches;
};
constexpr uint32_t round_rows = 608u;
constexpr uint32_t tail_start = 2u * round_rows;
#ifdef __CUDACC__
__host__ __device__
#endif
inline uint32_t position(uint32_t slot, uint32_t committed, const uint32_t* depths, uint32_t staged_count) {
    constexpr uint32_t staged = 0x80000000u;
    if (slot == 0xffffffffu || !(slot & staged)) return slot;
    const uint32_t node = slot & ~staged;
    if (node >= staged_count) return 0xffffffffu;
    return committed + (depths ? depths[node] : node);
}
}  // namespace kimi::longctx
#endif
