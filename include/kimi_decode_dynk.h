#pragma once
#include "kimi_prefill_dynk.h"

#include <cstdint>
#include <type_traits>

// Lossy C=1 tree-verify draft routing on layers 9..84, enabled only under --turbo (default 1 since v1.6.0).
#ifndef KIMI_TURBO_DECODE_DYNK
#define KIMI_TURBO_DECODE_DYNK 1
#endif
// Minimum fraction of each draft row's post-EDV gate mass, before renormalization (75 since v1.6.0: turbo quick
// 46.35 tok/s vs 44.29 with dynamic K off, quality set 30/30).
#ifndef KIMI_TURBO_DECODE_DYNK_PCT
#define KIMI_TURBO_DECODE_DYNK_PCT 75
#endif
// Collect cumulative device counters and synchronize for rank 0 release/shutdown reports.
#ifndef KIMI_TURBO_DECODE_DYNK_STATS
#define KIMI_TURBO_DECODE_DYNK_STATS 0
#endif
#if KIMI_TURBO_DECODE_DYNK && defined(KIMI_TURBO_DECODE_DYNK_MODE) && KIMI_TURBO_DECODE_DYNK_MODE != 1
#error "Decode dynamic K supports draft rows only"
#endif
static_assert(KIMI_TURBO_DECODE_DYNK == 0 || KIMI_TURBO_DECODE_DYNK == 1);
static_assert(KIMI_TURBO_DECODE_DYNK_STATS == 0 || KIMI_TURBO_DECODE_DYNK_STATS == 1);

namespace kimi::decode_dynk {

constexpr bool kEnabled = KIMI_TURBO_DECODE_DYNK != 0;
constexpr auto kConfiguredPct = (KIMI_TURBO_DECODE_DYNK_PCT);
static_assert(std::is_integral_v<decltype(kConfiguredPct)>, "dynamic K threshold must be an integer");
static_assert(kConfiguredPct >= 1 && kConfiguredPct <= 100, "dynamic K threshold must be in [1, 100]");
constexpr uint32_t kPct = static_cast<uint32_t>(kConfiguredPct);

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool enough(float mass, float total, uint32_t pct) {
    return mass > 0.0f && mass * 100.0f >= total * float(pct);
}

// These picks bound the union available for redistribution among the rows.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t keep_count(float mass4, float mass8, float total, uint32_t pct) {
    return enough(mass4, total, pct) ? 4u : (enough(mass8, total, pct) ? 8u : 16u);
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t priority(uint32_t rows, uint32_t count) {
    return ((rows & 1u) << 5u) + count;  // any root expert outranks up to 15 draft votes
}

// IDs and slots break ties identically on every rank.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool precedes(uint32_t p, float gate, uint32_t id, uint32_t slot,
                        uint32_t other_p, float other_gate, uint32_t other_id, uint32_t other_slot) {
    if (p != other_p) return p > other_p;
    if (gate != other_gate) return gate > other_gate;
    return id == other_id ? slot < other_slot : id < other_id;
}

constexpr bool launch_enabled(bool turbo, uint32_t layer) {
    return kEnabled && turbo && prefill_dynk::eligible_layer(layer);
}

#if KIMI_TURBO_DECODE_DYNK && KIMI_TURBO_DECODE_DYNK_STATS
enum : uint32_t { kCountRows, kCountPicks, kCountUnion, kCountLaunches, kCounters };
#endif

}  // namespace kimi::decode_dynk
