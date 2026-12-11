// Fixed-storage survival estimate for a sequence's speculative copy continuations.
#pragma once
#include "copy_index.hpp"
#include "wide_copy_model.hpp"
#include "spec_horizon.hpp"
#include <cstdio>

namespace kimi::spec_boost {

struct WideHistory {
    uint8_t rows[8]{}, kept[8]{}, size{}, next{};
    // Three output tokens for a six-row horizon until the first narrow commit.
    double narrow_rate = double(wide_model.initial_narrow_tokens) / kHorizonStepMs;
    uint32_t narrow_steps{};  // committed narrow steps since the last wide observation

    // Start at the fixed width and continue at that width while the target copies.
    // After divergence, price against the live horizon until another probe succeeds.
    bool full_width_probe() const {
        const auto last = (next + 7u) % 8u;
        return !size || kept[last] + 1u == rows[last] || narrow_steps >= wide_model.reprobe_after;
    }

    void observe(uint32_t launched, uint32_t accepted) {
        narrow_steps = 0;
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
        if (narrow_steps < wide_model.reprobe_after) ++narrow_steps;
        narrow_rate = horizon_rate(logical, launched, tree, emitted / spec_horizon_step_cost(launched, p));
    }
};

// Wide-verify fits in microseconds (intercept, per launched row). Refit on current silicon.
inline double wide_ms(uint32_t rows, uint32_t kv) {
    const auto& band = wide_model.verify_us[kv < wide_model.bands[0] ? 0 : kv < wide_model.bands[1] ? 1 : 2];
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
    if (cap <= CopyIndex::min_draft || cap > CopyIndex::max_rows || match < copy_gate_min_match) return best;
    if (h.full_width_probe()) {
        best.rows = cap;
        best.rate = cap / (wide_ms(cap, kv) + draft_ms);
        return best;
    }
    double km = 1, short_prior = 1, expected = 1;
    unsigned level = 0;
    for (uint32_t k = 1; k < cap && level < wide_levels_n; ++k) {
        unsigned risk = 0, failures = 0;
        for (unsigned i = 0; i < h.size; ++i) {
            if (k >= h.rows[i] || k > h.kept[i] + 1u) continue;
            ++risk;
            failures += k > h.kept[i];
        }
        if (risk) km *= double(risk - failures) / risk;
        short_prior *= wide_model.short_decay;
        double prior = short_prior;
        if (kv >= wide_model.bands[1]) {
            const auto& ends = wide_model.prior_ends;
            prior = wide_model.long_prior[std::lower_bound(std::begin(ends), std::end(ends), k) - ends];
        }
        expected += (wide_model.prior_weight * prior + h.size * km) / (wide_model.prior_weight + h.size);
        const uint32_t rows = k + 1;
        if (rows == wide_levels[level]) ++level;
        else if (rows != cap) continue;
        const double rate = expected / (wide_ms(rows, kv) + draft_ms);
        if (fixed_cap || rate > best.rate) {
            best.rate = rate;
            best.rows = rows;
        }
    }
    if (!fixed_cap && best.rate <= best.narrow * wide_model.narrow_margin) {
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
            if (rows > wide_levels[i]) continue;
            ++bets[i];
            kept[i] += accepted;
            censored += accepted + 1 == rows;
            elapsed_us += us;
            break;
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
