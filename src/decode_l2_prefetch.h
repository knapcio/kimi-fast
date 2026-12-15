#pragma once
#include <algorithm>
#include <cstdint>

// Use the existing decode collective wait warps to warm consecutive attention weights. Default 1 (v1.5.2); every
// translation unit that tests the switch includes this header first (comm_ptx_v5.cuh, engine_state.h).
#ifndef KIMI_L2_PF_WIDE
#define KIMI_L2_PF_WIDE 1
#endif
#ifndef KIMI_L2_PF_WIDE_CHECK
#define KIMI_L2_PF_WIDE_CHECK 0
#endif

#if KIMI_L2_PF_WIDE
#ifndef KIMI_L2_PF_BYTES
#define KIMI_L2_PF_BYTES (8u << 20)
#endif

namespace kimi::decode_l2 {

static_assert(KIMI_L2_PF_BYTES >= 0 && KIMI_L2_PF_BYTES <= (12u << 20) &&
              (KIMI_L2_PF_BYTES % 128) == 0, "use a cache-line multiple in [0, 12 MiB]");

constexpr uint32_t cold_bytes = 64u << 20;
constexpr uint32_t max_projection_cols = 8192u + 128u + 16u;

struct CheckCounts {
    unsigned long long bytes, mismatches, step_bytes, valid;
};

struct CheckReport {
    CheckCounts total{};
    unsigned compared_ranks = 0;

    CheckReport(const CheckCounts* votes, unsigned ranks) {
        for (unsigned r = 0; r < ranks; ++r) {
            total.bytes += votes[r].bytes;
            total.mismatches += votes[r].mismatches;
            total.step_bytes += votes[r].step_bytes;
            total.valid += votes[r].valid;
            compared_ranks += votes[r].step_bytes != 0;
        }
    }

    bool ok(unsigned ranks) const { return total.valid == ranks && total.mismatches == 0; }
};

struct Range {
    const void* ptr = nullptr;
    uint32_t bytes = 0;

    void assign(const void*& p, uint32_t& n) const { p = ptr; n = bytes; }
};

struct Windows { Range ms, up; };

// Collective launchers carry either a raw range or a device Plan with one of these
// reserved lengths. A raw engine weight hint is bounded by the 12 MiB window.
constexpr uint32_t first_window = UINT32_MAX;
constexpr uint32_t second_window = UINT32_MAX - 1u;
constexpr uint32_t slices = 32u;
#ifdef __CUDACC__
#define DECODE_L2_HD __host__ __device__
#else
#define DECODE_L2_HD
#endif

struct Slice {
    uint32_t begin, count;
};

DECODE_L2_HD inline Slice partition(uint32_t lines, uint32_t slice) {
    const uint32_t base = lines / slices, extra = lines % slices;
    return {slice * base + (slice < extra ? slice : extra), base + (slice < extra)};
}

// Each warp owns one logical slice at a time. First it covers its part of
// the early prefix, then its part of the tail. CTA counts may change between waits.
struct Traversal {
    Slice early, late;
    uint32_t cursor, end;

    DECODE_L2_HD uint32_t line(uint32_t i) const {
        return i < early.count ? early.begin + i : late.begin + (i - early.count);
    }
};

struct Plan {
    Range spans[4]{};
    uint32_t lines = 0, early_lines = 0, budget_lines = 0;
    mutable uint32_t issued[slices]{};

    void append(Range span) {
        if (!span.ptr || !span.bytes) return;
        for (auto& s : spans) {
            if (s.ptr) continue;
            s = span;
            lines += (span.bytes + 127u) / 128u;
            return;
        }
    }

    // At most 16 MiB across both windows leaves 8 MiB of nominal GB10 L2
    // for the active stage, including the TP6 MoE up shard (at most 4.29 MiB).
    void configure(uint32_t budget) {
        budget_lines = budget / 128u;
        early_lines = std::min(lines, std::min(budget, (16u << 20) - budget) / 128u);
    }

    // Separate storage and cursor set for the short, full-precision TP6 verifier.
    // Timing of hints only. Both portions use the stock traversal with 32 slices.
    void configure_short() {
        constexpr uint32_t first = 20u << 19u;
        constexpr uint32_t later = 15u << 19u;
        static_assert(((first|later)%4096u)==0 && first+later<=(18u<<20u));
        early_lines = std::min(lines,first/128u);
        budget_lines = later/128u;
    }
    Windows windows(Plan* device) const {
        if (!lines || !budget_lines) return {};
        return {{device, first_window}, {device, second_window}};
    }

    DECODE_L2_HD Traversal traversal(uint32_t slice, bool resume, uint32_t cursor) const {
        const auto early = partition(early_lines, slice);
        const auto quota = partition(budget_lines, slice);
        const uint32_t available = lines - early_lines;
        const auto tail = partition(available < budget_lines ? available : budget_lines, slice);
        const uint32_t limit = resume ? cursor + quota.count : early.count;
        const uint32_t extent = early.count + tail.count;
        return {early, {early_lines + tail.begin, tail.count}, cursor, limit < extent ? limit : extent};
    }

    DECODE_L2_HD const uint8_t* address(uint32_t line) const {
        for (const auto& span : spans) {
            const uint32_t n = (span.bytes + 127u) / 128u;
            if (line < n) return static_cast<const uint8_t*>(span.ptr) + line * 128u;
            line -= n;
        }
        return nullptr;
    }
};
#undef DECODE_L2_HD

}  // namespace kimi::decode_l2
#endif
