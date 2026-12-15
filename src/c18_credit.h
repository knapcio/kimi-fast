#pragma once
#include <cstdint>

#if KIMI_C18_CREDIT && KIMI_C18_CREDIT != 1
#error "KIMI_C18_CREDIT must be 0 or 1"
#endif

namespace kimi::c18 {

// These are components of the original lazy estimate, never adjustments
// to the node ceiling, pool plan or retained replica allocation.
struct Charges {
    uint64_t legacy = 0;
    uint64_t wide = 0;

    template<class Engine>
    uint64_t outstanding(const Engine& e, bool valid, bool turbo_requested, uint64_t due) const {
        if (!valid || turbo_requested || e.turbo || !e.sharded_kv || !e.use_prefill_v7 ||
            e.pf_ws.initialized || e.pf_ws.dev_ptr || !e.state_dev_ptr ||
            legacy != (210ull << 20) || wide != e.kda_states.size() * e.wide_kda_extra_per_layer ||
            legacy > due || wide > due - legacy) return due;

        // v7 is fixed in read_options. Both chunk dispatchers return through
        // v7 even on error. Both C1 workspace checks follow the same flag, so
        // the legacy 256-row allocation cannot follow this vote. The wide KDA
        // extension lives inside state_dev_ptr before the MemAvailable sample.
        return due - legacy - wide;
    }
};

}  // namespace kimi::c18

#if KIMI_C18_ARENA && (KIMI_C18_ARENA != 1 || !KIMI_C18_CREDIT)
#error "C18 arena measurement requires the C18 replica vote"
#endif

namespace kimi::c18 {

struct ArenaPlan {
    uint64_t credit = 0;
    uint64_t limit = 0;  // max device bytes including the separately budgeted mirror and RKV pool

    // Only the base arena estimate is eligible. Keep the 128 MiB graph
    // supplement, DSA scratch, taps, transport and every other charge.
    static constexpr ArenaPlan make(uint64_t due, uint64_t device, uint64_t host, uint64_t transport,
                                    uint64_t unused_moe) {
        constexpr uint64_t page = 2ull << 20;
        constexpr uint64_t base = 280ull << 20;
        constexpr uint64_t spare = 32ull << 20;
        if (!device || !host || device > base || host > base || transport > due || base > due - transport ||
            !unused_moe || unused_moe > base) return {};
        const auto rounded = [](uint64_t n) { return (n + page - 1) & ~(page - 1); };
        const auto keep = rounded(device) + rounded(host) + spare;
        if (keep >= base) return {};
        const auto cap = unused_moe < base - keep ? unused_moe : base - keep;
        const auto credit = cap & ~(page - 1);
        if (!credit) return {};
        return {credit, base - credit - rounded(host) - spare + transport};
    }
};

}  // namespace kimi::c18
