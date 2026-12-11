#pragma once
// kimi_decode_dynk.h — --turbo dynamic expert count in C=1 decode / verify MoE (lossy, opt-in, compile time).
//
// KIMI_TURBO_DECODE_DYNK=1 builds the filter; it acts only with --turbo, on layers 9..84 (prefill_dynk::eligible_layer).
// KIMI_TURBO_DECODE_DYNK_MODE picks the rows (no run-time switch, one kernel instantiation per mode):
//   1 two-tier: row 0 (the root row, whose output verifies the committed token) keeps full top-16; draft rows 1..M-1
//     of a tree verify keep 4 or 8 experts when those carry >= KIMI_TURBO_DECODE_DYNK_PCT % of the top-16 gate mass.
//   2 all rows: every row of a C=1 decode / verify pass, root included, takes the prefill rule (>= 7/8 of the mass).
// Kept gates are renormalized to the row's original sum (the prefill filter's arithmetic); dropped picks become id
// 0xFFFFFFFF / gate 0, so they leave the grouped dispatch's expert union. The decision reads only router outputs that
// every rank holds (topk_ids / topk_gates after the router all-gather), so it is rank-invariant.
#include "kimi_prefill_dynk.h"

#include <cstdint>

#ifndef KIMI_TURBO_DECODE_DYNK
#define KIMI_TURBO_DECODE_DYNK 0
#endif
#ifndef KIMI_TURBO_DECODE_DYNK_MODE
#define KIMI_TURBO_DECODE_DYNK_MODE 1
#endif
#ifndef KIMI_TURBO_DECODE_DYNK_PCT
#define KIMI_TURBO_DECODE_DYNK_PCT 85
#endif
static_assert((KIMI_TURBO_DECODE_DYNK) == 0 || (KIMI_TURBO_DECODE_DYNK) == 1, "KIMI_TURBO_DECODE_DYNK must be 0 or 1");
static_assert((KIMI_TURBO_DECODE_DYNK_MODE) == 1 || (KIMI_TURBO_DECODE_DYNK_MODE) == 2,
              "KIMI_TURBO_DECODE_DYNK_MODE must be 1 (draft rows) or 2 (all rows)");
static_assert((KIMI_TURBO_DECODE_DYNK_PCT) >= 1 && (KIMI_TURBO_DECODE_DYNK_PCT) <= 100,
              "KIMI_TURBO_DECODE_DYNK_PCT must be an integer percent in 1..100");

namespace kimi::decode_dynk {

constexpr bool     kEnabled = (KIMI_TURBO_DECODE_DYNK) != 0;
constexpr uint32_t kMode    = uint32_t(KIMI_TURBO_DECODE_DYNK_MODE);
constexpr uint32_t kPct     = uint32_t(KIMI_TURBO_DECODE_DYNK_PCT);

// Keep 4 (8) experts when mass4 (mass8) >= num / den of the top-16 mass `total`, else 16. The fraction is compared in
// integers scaled by den, mass * den >= total * num (two rounded FP32 products), so a percent needs no inexact
// constant. With 7 / 8 this is prefill_dynk::keep_count bit for bit: mass * 8 is exact and RN(7 * total) / 8 equals
// RN(0.875 * total), so mass * 8 >= RN(7 * total) exactly when mass >= RN(0.875 * total).
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t keep_count_frac(float mass4, float mass8, float total, uint32_t num, uint32_t den) {
    if (total <= 0.0f) return 16u;
    const float threshold = total * float(num);
    if (mass4 * float(den) >= threshold) return 4u;
    if (mass8 * float(den) >= threshold) return 8u;
    return 16u;
}

// The rule of a mode: mode 1 the KIMI_TURBO_DECODE_DYNK_PCT threshold (draft rows), mode 2 the prefill 7/8 rule.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t keep_count(uint32_t mode, float mass4, float mass8, float total) {
    return mode == 2u ? prefill_dynk::keep_count(mass4, mass8, total)
                      : keep_count_frac(mass4, mass8, total, kPct, 100u);
}

// Row r of an M-row C=1 pass takes the rule: mode 1 the draft rows of a tree verify, mode 2 every row.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool row_filtered(uint32_t mode, uint32_t r, uint32_t m, bool tree_verify) {
    return r < m && (mode == 2u || (mode == 1u && tree_verify && m >= 2u && r != 0u));
}

// Dispatch mode of one C=1 MoE layer launch: this build's mode with --turbo on layers 9..84, else 0 (the default
// dispatch kernel, so default mode and the other layers launch exactly what a build without the switch launches).
constexpr uint32_t launch_mode(bool turbo, uint32_t layer) {
    return (kEnabled && turbo && prefill_dynk::eligible_layer(layer)) ? kMode : 0u;
}

// Device counters (unsigned long long), cumulative since boot, rank-invariant (every rank counts the same picks):
// rows that took the rule and kept 4 / 8 / 16 experts, then the summed unique-expert union of the filtered layer
// launches and their count (mean union = kCountUnion / kCountLaunches).
constexpr uint32_t kCountKeep4    = 0u;
constexpr uint32_t kCountKeep8    = 1u;
constexpr uint32_t kCountKeep16   = 2u;
constexpr uint32_t kCountUnion    = 3u;
constexpr uint32_t kCountLaunches = 4u;
constexpr uint32_t kCounters      = 5u;

constexpr uint32_t keep_counter(uint32_t keep) {
    return keep == 4u ? kCountKeep4 : (keep == 8u ? kCountKeep8 : kCountKeep16);
}

}  // namespace kimi::decode_dynk
