// spec_horizon.hpp — Confidence-gated adaptive C=1 verify horizon (header-only, host-testable).
//
// Picks how many rows of a best-first DSpark/SAM draft tree the target verifies in one step.
// The choice only changes which draft rows are verified: the target verify itself is unchanged,
// so the emitted token stream stays identical to non-speculative decoding (KL = 0.0). Every
// input is rank-identical, so all ranks pick the same horizon without a collective.
//
// Model: modeled throughput = tokens(m) / T(m), where tokens(m) = 1 + sum_{i=1}^{m-1} path_prob[i]
// (the guaranteed root token plus the expected accepted draft rows) and T(m) is the measured
// linear verify step cost anchored at default_rows.
//   * Low confidence  : step_conf[0] < low_conf verifies low_conf_rows.
//   * Early exit      : trailing rows whose survival prob is below exit_path_p are dropped (down
//                       to min_rows) while dropping them also raises tokens(m) / T(m).
//   * Deep extension  : opened by the confidence head (step_conf[0..2] product >= deep_conf) or by
//                       path evidence (path_prob[default_rows - 1] >= deep_entry_p); adds row
//                       pairs while the pair keeps a row >= deep_floor_p and raises throughput.
// The result never exceeds row_cap (caller's remaining context / max_tokens / tree budget).
//
// --turbo Foveated-EDV (spec_horizon_turbo_edv_policy): the MoE filter caps each layer's unique routed experts for
// the whole verify, so a draft row adds no expert traffic once the cap binds and the marginal row cost drops. That
// profile uses the --turbo step cost and scales the three survival-probability gates by the ratio of the relative
// marginal row costs, so every gate keeps the break-even it had under the default cost model.
#pragma once

#include "../dspark_tree/kimi_dspark_tree.h"

#include <algorithm>
#include <cstdint>

namespace kimi::spec_boost {

struct SpecHorizonPolicy {
    uint32_t default_rows   = 6u;     // Rows without decisive evidence either way.
    uint32_t low_conf_rows  = 4u;     // Rows when the depth-1 confidence head is weak.
    uint32_t min_rows       = 3u;     // Early-exit floor: root + 2 draft rows (dynamic DSA).
    uint32_t max_rows       = 12u;    // Deep-extension ceiling (largest C=1 verify bucket in use).
    float    low_conf       = 0.35f;  // step_conf[0] below this -> low_conf_rows.
    float    deep_conf      = 0.80f;  // step_conf[0] * [1] * [2] at/above this opens extension.
    float    exit_path_p    = 0.12f;  // Only rows with survival prob below this may be dropped.
    float    deep_entry_p   = 0.35f;  // path_prob[default_rows - 1] at/above this opens extension.
    float    deep_floor_p   = 0.22f;  // An extension step needs one row at/above this.
    // Cost model carried over from the v1.2 budget: the prose probe spent 2.5 ms on 0.366
    // additional rows per step (~7 ms per row, i.e. extra rows are not free at C=1).
    float    step_ms        = 94.6f;  // Measured C=1 verify step at default_rows.
    float    row_ms         = 7.0f;   // Measured marginal verify cost per launched row.
    bool     static_buckets = true;   // True on static CUDA graph buckets {1,4,6,8,10,12,16}.
};

// Actual GPU rows launched for `m` active verify rows. Static graphs round up to {1,4,6,8,10,12,16};
// dynamic ctx_v6 DSA launches the exact row count `m`.
inline uint32_t spec_horizon_launch_rows(uint32_t m, bool static_buckets) {
    if (!static_buckets || m <= 1u) return m;
    if (m <= 4u) return 4u;
    if (m <= 12u) return (m + 1u) & ~1u;
    return 16u;
}

inline bool spec_horizon_valid_prob(float p) { return p >= 0.0f && p <= 1.0f; }  // NaN -> false

// --turbo + Foveated-EDV C=1 cost profile (engine: edv_max_u > 0, which implies --turbo). Least-squares fit of
// step_ms on verified rows over the 25 short-context speedbench quick prompts of the v1.3.0 --turbo run (profile 2,
// cap 36, results/kimi_fast_v130_turbo_quick.json, longctx and the 16-step agentic-01 excluded): 4.05 +- 0.51 ms
// per row, 75.3 ms at 6 rows. The same fit gives 6.59 ms/row for the default-mode run, so EDV removes ~2.5 ms of
// MoE traffic per row; the rest (attention, KDA, dense GEMMs, collectives) still scales with the row count.
// Default gates are scaled by (4.05 / 75.3) / (7.0 / 94.6) = 0.727: exit 0.087, entry 0.254, floor 0.160.
inline SpecHorizonPolicy spec_horizon_turbo_edv_policy() {
    SpecHorizonPolicy p{};
    const float base_rel = p.row_ms / p.step_ms;
    p.step_ms = 75.3f;
    p.row_ms  = 4.05f;
    const float scale = (p.row_ms / p.step_ms) / base_rel;
    p.exit_path_p  *= scale;
    p.deep_entry_p *= scale;
    p.deep_floor_p *= scale;
    return p;
}

// Hard C=1 row cap: tree budget, remaining KV positions (pos_cap), the static-graph pre-DSA window
// (kv_len + rows must not straddle pre_dsa_keep) and the caller's remaining max_tokens
// (max_accept_cap, 0 = unlimited). Speculation runs only when the cap is >= 2.
inline uint32_t spec_horizon_row_cap(uint32_t budget_B, uint32_t kv_len, uint32_t pos_cap,
                                     uint32_t pre_dsa_keep, uint32_t max_accept_cap) {
    const uint32_t rem_pos = (kv_len < pos_cap) ? (pos_cap - kv_len) : 0u;
    const uint32_t rem_pre_dsa = (kv_len < pre_dsa_keep) ? (pre_dsa_keep - kv_len) : KIMI_MAX_DECODE_M;
    uint32_t cap = std::min(budget_B, std::min(rem_pos, rem_pre_dsa));
    if (max_accept_cap > 0u) cap = std::min(cap, max_accept_cap);
    return cap;
}

// Number of verify rows (>= 1, <= row_cap) for draft tree t.
inline uint32_t spec_horizon_rows(const DSparkDraftTree& t, bool has_confidence, uint32_t row_cap,
                                  const SpecHorizonPolicy& p = SpecHorizonPolicy{}) {
    const uint32_t cap = std::max(1u, std::min(row_cap, DSPARK_MAX_TREE_NODES));
    const auto clamp = [cap](uint32_t m) { return std::max(1u, std::min(m, cap)); };
    if (!has_confidence || !spec_horizon_valid_prob(t.step_conf[0])) return clamp(p.default_rows);

    // tok[m] = modeled output tokens when verifying rows [0, m); known = rows with valid path_prob.
    const uint32_t nodes = std::min({t.num_nodes, p.max_rows, DSPARK_MAX_TREE_NODES});
    float tok[DSPARK_MAX_TREE_NODES + 1u] = {};
    tok[1] = 1.0f;
    uint32_t known = std::min(nodes, 1u);
    while (known < nodes && spec_horizon_valid_prob(t.path_prob[known])) {
        tok[known + 1u] = tok[known] + t.path_prob[known];
        ++known;
    }
    const auto step_ms = [&p](uint32_t m) {
        const uint32_t lm = spec_horizon_launch_rows(m, p.static_buckets);
        const uint32_t ldef = spec_horizon_launch_rows(p.default_rows, p.static_buckets);
        return p.step_ms + (float(lm) - float(ldef)) * p.row_ms;
    };

    const bool low_conf = t.step_conf[0] < p.low_conf;
    const uint32_t base = low_conf ? p.low_conf_rows : p.default_rows;
    const uint32_t start_m = std::min(base, cap);

    // Early exit: drop a weak suffix (every dropped row < exit_path_p) only when moving to a
    // smaller launch shape improves modeled throughput tok[cand] / T(launch_rows(cand)).
    // On static graph buckets {4,6,8,10,12}, M=5 shares the M=6 graph (0 ms saved) and M=3 shares
    // the M=4 graph, so single-row trims inside a bucket never beat keeping the full bucket.
    uint32_t best_m = start_m;
    if (start_m <= known) {
        float best_tok = tok[start_m];
        float best_cost = step_ms(start_m);
        for (uint32_t cand = start_m; cand > p.min_rows; --cand) {
            if (!(t.path_prob[cand - 1u] < p.exit_path_p)) break;
            const uint32_t next_m = cand - 1u;
            const float next_cost = step_ms(next_m);
            // Strictly require smaller launch cost (no dropping tokens for zero saved ms) and
            // tok[next_m] / next_cost >= best_tok / best_cost.
            if (next_cost < best_cost && tok[next_m] * best_cost >= best_tok * next_cost) {
                best_m = next_m;
                best_tok = tok[next_m];
                best_cost = next_cost;
            }
        }
    }
    if (best_m < start_m || low_conf) return clamp(best_m);

    // Deep extension: priced by actual launch shape within row_cap (graph-bucket pairs on static
    // graphs, exact row count on dynamic DSA where an odd final row pays 1 * row_ms).
    const uint32_t ext_lim = std::min(nodes, cap);
    const float c1 = t.step_conf[1], c2 = t.step_conf[2];
    const bool conf_gate = spec_horizon_valid_prob(c1) && spec_horizon_valid_prob(c2) &&
                           t.step_conf[0] * c1 * c2 >= p.deep_conf;
    const bool path_gate = known >= p.default_rows && p.default_rows >= 2u &&
                           t.path_prob[p.default_rows - 1u] >= p.deep_entry_p;
    if ((!conf_gate && !path_gate) || known < std::min(ext_lim, p.default_rows)) {
        return clamp(p.default_rows);
    }
    uint32_t rows = p.default_rows;
    float tokens = tok[std::min(rows, known)];
    float cost = step_ms(rows);
    while (rows < ext_lim) {
        const uint32_t end = std::min(rows + 2u, ext_lim);
        if (end > known) break;  // An invalid probability inside the step: stop here.
        float gain = 0.0f, best = 0.0f;
        for (uint32_t i = rows; i < end; ++i) {
            gain += t.path_prob[i];
            best = std::max(best, t.path_prob[i]);
        }
        const uint32_t next_rows = p.static_buckets ? std::min(rows + 2u, cap) : end;
        const float next_cost = step_ms(next_rows);
        const float delta_cost = next_cost - cost;
        if (best < p.deep_floor_p || gain * cost <= tokens * delta_cost) break;
        rows = next_rows;
        tokens += gain;
        cost = next_cost;
    }
    return clamp(rows);
}

}  // namespace kimi::spec_boost
