// Fixed-storage survival estimate for a sequence's speculative copy continuations.
#pragma once
#include "copy_index.hpp"
#include "spec_horizon.hpp"
#include <cstdio>

namespace kimi::spec_boost {

inline constexpr uint32_t wide_levels[] = {24, 32, 40, 48, 64};
inline constexpr uint32_t wide_long_context = 20u * 1024u;
inline constexpr unsigned wide_levels_n = sizeof(wide_levels) / sizeof(*wide_levels);

// Median one-pass candidate time, including readback. The narrow horizon fit already includes it.
inline constexpr double wide_draft_ms = 5.0;

struct WideHistory {
    uint8_t rows[8]{}, kept[8]{}, size{}, next{};
    // Three output tokens for a six-row horizon until the first narrow commit.
    double narrow_rate = 3.0 / kHorizonStepMs;

    void observe(uint32_t launched, uint32_t accepted) {
        rows[next] = uint8_t(launched);
        kept[next] = uint8_t(accepted);
        next = (next + 1u) % 8u;
        if (size < 8u) ++size;
    }

    double horizon_rate(uint32_t logical, uint32_t launched, const DSparkDraftTree* tree,
                        double unknown_rate) const {
        SpecHorizonPolicy p{};
        p.static_buckets = false;  // Caller supplies the physical launch width.
        double tokens = 1;
        for (uint32_t i = 1; i < logical; ++i) {
            if (!tree || i >= tree->num_nodes || !spec_horizon_valid_prob(tree->path_prob[i])) return unknown_rate;
            tokens += tree->path_prob[i];
        }
        return tokens / spec_horizon_step_cost(launched, p);
    }

    void narrow(uint32_t logical, uint32_t launched, const DSparkDraftTree* tree, uint32_t emitted) {
        SpecHorizonPolicy p{};
        p.static_buckets = false;
        narrow_rate = horizon_rate(logical, launched, tree, emitted / spec_horizon_step_cost(launched, p));
    }
};

// Wide-verify fits in microseconds (intercept, per launched row). Refit on current silicon.
inline double wide_ms(uint32_t rows, uint32_t kv) {
    constexpr uint32_t us[][2] = {{26000, 6690}, {120000, 6100}, {110000, 8570}};
    const auto& band = us[kv < 2048 ? 0 : kv < wide_long_context ? 1 : 2];
    return (band[0] + rows * band[1]) * 0.001;
}

struct WideChoice {
    uint32_t rows{};
    double rate{}, narrow{};
    bool lost_to_narrow{};
};

// Kaplan-Meier survival blended with two prior observations from the current context band.
// An uncensored run of d kept drafts fails at k=d+1. A run censored at d
// leaves the risk set before that trial. Beyond the last trial KM stays flat.
inline WideChoice choose_wide(const WideHistory& h, uint32_t kv, uint32_t available, uint32_t fixed_cap,
                              uint32_t match, double narrow_rate, double draft_ms) {
    WideChoice best{0, 0, narrow_rate, false};
    const uint32_t cap = fixed_cap ? std::min(fixed_cap, available) : available;
    if (cap < wide_levels[0] || match < copy_gate_min_match) return best;
    double km = 1, short_prior = 1, expected = 1;
    constexpr double decay = 0.9798900904714711; // 0.85^(1/8)
    unsigned level = 0;
    for (uint32_t k = 1; k < cap && level < wide_levels_n; ++k) {
        unsigned risk = 0, failures = 0;
        for (unsigned i = 0; i < h.size; ++i) {
            if (k >= h.rows[i] || k > h.kept[i] + 1u) continue;
            ++risk;
            failures += k > h.kept[i];
        }
        if (risk) km *= double(risk - failures) / risk;
        short_prior *= decay;
        double prior = short_prior;
        if (kv >= wide_long_context) {
            if (k <= 4) prior = 1.0;
            else if (k <= 24) prior = 0.6;
            else if (k <= 31) prior = 0.05;
            else prior = 0.0;
        }
        expected += (2 * prior + h.size * km) / (2 + h.size);
        if (k + 1 != wide_levels[level]) continue;
        const uint32_t rows = wide_levels[level++];
        const double rate = expected / (wide_ms(rows, kv) + draft_ms);
        if (fixed_cap || rate > best.rate) {
            best.rate = rate;
            best.rows = rows;
        }
    }
    if (!fixed_cap && best.rate <= best.narrow * 1.05) {
        best.lost_to_narrow = true;
        best.rows = 0;
    }
    return best;
}

struct WideCounters {
    uint64_t bets[wide_levels_n]{}, kept[wide_levels_n]{};
    uint64_t proposals{}, refused{}, censored{}, elapsed_us{};

    void commit(uint32_t rows, uint32_t accepted, uint64_t us) {
        for (unsigned i = 0; i < wide_levels_n; ++i) {
            if (wide_levels[i] != rows) continue;
            ++bets[i];
            kept[i] += accepted;
            censored += accepted + 1 == rows;
            elapsed_us += us;
        }
    }

    void report(const char* when, uint32_t sid, int fixed) const {
        std::fprintf(stderr, "[wide-copy] %s sid=%u fixed=%d proposals=%llu refused=%llu censored=%llu ms=%.3f",
                     when, sid, fixed, (unsigned long long)proposals, (unsigned long long)refused,
                     (unsigned long long)censored, double(elapsed_us) / 1000.);
        for (unsigned i = 0; i < wide_levels_n; ++i)
            std::fprintf(stderr, " bets%u=%llu kept%u=%llu", wide_levels[i], (unsigned long long)bets[i],
                         wide_levels[i], (unsigned long long)kept[i]);
        std::fputc('\n', stderr);
    }
};

}  // namespace kimi::spec_boost
