#pragma once
#include "kimi_prefill_dynk.h"

#include <cstdint>
#include <cmath>
#include <type_traits>

// Lossy tree-verify draft routing on layers 9..84, enabled only under --turbo (default 1 since v1.6.0).
#ifndef KIMI_TURBO_DECODE_DYNK
#define KIMI_TURBO_DECODE_DYNK 1
#endif
// Draft rows keep a per-sequence adaptive share of their post-EDV gate mass (levels 85..60 %, start 75 %; default
// since v1.6.0: turbo RealMark 993.5 points / 460.2 s against 978.7 / 468.8 s for fixed 75 %, quality set 30/30 both).
// -DKIMI_TURBO_DECODE_DYNK_FIXED_LEVEL=0..5 (or a legacy -DKIMI_TURBO_DECODE_DYNK_PCT on the level grid, e.g. 75)
// selects one fixed level for A/B builds.
#ifndef KIMI_TURBO_DECODE_DYNK_FIXED_LEVEL
#ifdef KIMI_TURBO_DECODE_DYNK_PCT
#define KIMI_TURBO_DECODE_DYNK_FIXED_LEVEL ((85 - KIMI_TURBO_DECODE_DYNK_PCT) / 5)
#else
#define KIMI_TURBO_DECODE_DYNK_FIXED_LEVEL (-1)
#endif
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
constexpr auto kConfiguredLevel = KIMI_TURBO_DECODE_DYNK_FIXED_LEVEL;
constexpr int kFixedLevel = int(kConfiguredLevel);
constexpr uint32_t kLevels = 6, kStart = 2;
static_assert(std::is_integral_v<decltype(kConfiguredLevel)> &&
              (kConfiguredLevel == -1 || uint64_t(kConfiguredLevel) < kLevels));

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t percent(uint32_t level) {
    constexpr uint8_t table[kLevels] = {85, 80, 75, 70, 65, 60};
    return table[level];
}
constexpr uint32_t kInitialLevel = kFixedLevel < 0 ? kStart : uint32_t(kFixedLevel);
#ifdef KIMI_TURBO_DECODE_DYNK_PCT
static_assert(kFixedLevel >= 0 && percent(kInitialLevel) == KIMI_TURBO_DECODE_DYNK_PCT,
              "fixed percent must match a level in the decode dynamic K table");
#endif

// To be swept. Hundredths of accepted draft tokens (bonus excluded): center quick
// at level 2, agentic near level 3, reserve the extremes for sustained changes.
constexpr unsigned kHalfLifeSteps = 8;
constexpr int kBreaks[] = {145, 180, 218, 257, 295};
static_assert(sizeof(kBreaks) / sizeof(kBreaks[0]) + 1 == kLevels);
constexpr int kHysteresis = 8;
constexpr int kScale = 10000;
constexpr int kInitialEma = 2 * kScale;
inline int ema_weight() {
    static const int weight = int(std::lround(kScale * (1.0 - std::exp2(-1.0 / kHalfLifeSteps))));
    return weight;
}

struct Policy {
    int ema = kInitialEma;
    uint8_t level = kInitialLevel;

    void commit(uint32_t accepted_drafts) {
        if constexpr (kFixedLevel < 0) {
            const int w = ema_weight();
            ema = int(((kScale - w) * int64_t(ema) + w * int64_t(accepted_drafts) * kScale + kScale / 2) / kScale);
            while (level + 1u < kLevels && ema >= (kBreaks[level] + kHysteresis) * (kScale / 100)) ++level;
            while (level && ema <= (kBreaks[level - 1] - kHysteresis) * (kScale / 100)) --level;
        }
    }
};

// Three runtime bits in the existing device-resident step argument survive graph replay.
constexpr uint32_t kLevelShift = 3, kLevelMask = 7u << kLevelShift;
constexpr uint32_t step_flags(uint32_t flags, uint32_t level) {
    return (flags & ~kLevelMask) | (level << kLevelShift);
}
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t row_level(uint32_t level, bool deeper) {
    return deeper && kFixedLevel < 0 && level + 1u < kLevels ? level + 1u : level;
}

// One segment fits the union-aware filter's CTA. Wide copy chains span multiple segments.
struct Segment {
    uint8_t start, rows, level;
    uint16_t exact, deeper;
};

// Parents are sequence-relative. Marker bits span tile boundaries on a wide copy chain.
inline unsigned append_segments(Segment* out, unsigned start, unsigned rows, uint8_t level,
                                const int32_t* parents, uint64_t markers) {
    unsigned count = 0;
    for (unsigned off = 0; off < rows; off += 16) {
        const unsigned n = rows - off < 16 ? rows - off : 16;
        Segment seg{uint8_t(start + off), uint8_t(n), level, 0, 0};
        for (unsigned i = 0; i < n; ++i) {
            const unsigned r = off + i;
            const int32_t parent = parents[r];
            if (r == 0 || ((markers >> r) & 1u) ||
                (uint32_t(parent) < r && ((markers >> parent) & 1u))) seg.exact |= uint16_t(1u << i);
            if (parent > 0) seg.deeper |= uint16_t(1u << i);
        }
        out[count++] = seg;
    }
    return count;
}

constexpr uint64_t mix_plan_segment(uint64_t hash, const Segment& seg) {
    const uint32_t slice = seg.start | (uint32_t(seg.rows) << 8) | (uint32_t(seg.level) << 16);
    const uint32_t masks = seg.exact | (uint32_t(seg.deeper) << 16);
    return (((hash ^ slice) * 1099511628211ull) ^ masks) * 1099511628211ull;
}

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
