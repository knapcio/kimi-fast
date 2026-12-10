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
//
// Every cost comparison below is homogeneous in (step_ms, row_ms): decisions depend only on row_ms / step_ms, and the
// gates are scaled by that ratio relative to the one they were tuned at (7.0 / 94.6).
#pragma once

#include "../dspark_tree/kimi_dspark_tree.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>

// Compile-time cost model for A/B builds, e.g. make EXTRA_CXXFLAGS="-DKIMI_HORIZON_STEP_MS=84.6
// -DKIMI_HORIZON_ROW_MS=5.39". STEP_MS is the step cost at default_rows (6) launched rows, not the zero-row intercept.
// The TURBO pair is the --turbo Foveated-EDV profile. Builds with different values refuse to boot together
// (StartupDigest horizon_*_bits carry the exact bit patterns of all four, see spec_horizon_cost_bits()).
#ifndef KIMI_HORIZON_STEP_MS
#define KIMI_HORIZON_STEP_MS 94.6f
#endif
#ifndef KIMI_HORIZON_ROW_MS
#define KIMI_HORIZON_ROW_MS 7.0f
#endif
#ifndef KIMI_HORIZON_TURBO_STEP_MS
#define KIMI_HORIZON_TURBO_STEP_MS 75.3f
#endif
#ifndef KIMI_HORIZON_TURBO_ROW_MS
#define KIMI_HORIZON_TURBO_ROW_MS 4.05f
#endif

// Let exact-row DSpark verifies drop below three rows on weak root proposals.
#ifndef KIMI_HORIZON_CONF_FLOOR
#define KIMI_HORIZON_CONF_FLOOR 0
#endif

namespace kimi::spec_boost {

constexpr float kHorizonStepMs      = float(KIMI_HORIZON_STEP_MS);
constexpr float kHorizonRowMs       = float(KIMI_HORIZON_ROW_MS);
constexpr float kHorizonTurboStepMs = float(KIMI_HORIZON_TURBO_STEP_MS);
constexpr float kHorizonTurboRowMs  = float(KIMI_HORIZON_TURBO_ROW_MS);
// Relative row cost the survival-probability gates were tuned at (the v1.2 cost model); 1.0 in the default build.
constexpr float kHorizonGateRefRel  = 7.0f / 94.6f;
constexpr float kHorizonGateScale   = (kHorizonRowMs / kHorizonStepMs) / kHorizonGateRefRel;
constexpr float kHorizonExitRefP    = 0.12f;
constexpr float kHorizonEntryRefP   = 0.35f;
constexpr float kHorizonFloorRefP   = 0.22f;

// The modeled step must stay positive down to one launched row (step - 5 * row > 0) and within a plausible range.
constexpr bool spec_horizon_cost_sane(float step_ms, float row_ms) {
    return step_ms >= 20.0f && step_ms <= 500.0f && row_ms >= 0.5f && row_ms <= 50.0f &&
           step_ms - 5.0f * row_ms > 0.0f;
}
static_assert(spec_horizon_cost_sane(kHorizonStepMs, kHorizonRowMs),
              "KIMI_HORIZON_STEP_MS / KIMI_HORIZON_ROW_MS out of range (20..500 ms, 0.5..50 ms, step > 5 * row)");
static_assert(spec_horizon_cost_sane(kHorizonTurboStepMs, kHorizonTurboRowMs),
              "KIMI_HORIZON_TURBO_STEP_MS / KIMI_HORIZON_TURBO_ROW_MS out of range (20..500 ms, 0.5..50 ms, "
              "step > 5 * row)");

// The four cost constants as compared at startup: exact IEEE-754 bit patterns, so two builds agree only when they
// use the same model (ordinary step, ordinary row, --turbo step, --turbo row).
struct SpecHorizonCostBits {
    uint32_t step_ms, row_ms, turbo_step_ms, turbo_row_ms;
};
inline SpecHorizonCostBits spec_horizon_cost_bits() {
    SpecHorizonCostBits b{};
    std::memcpy(&b.step_ms, &kHorizonStepMs, sizeof(uint32_t));
    std::memcpy(&b.row_ms, &kHorizonRowMs, sizeof(uint32_t));
    std::memcpy(&b.turbo_step_ms, &kHorizonTurboStepMs, sizeof(uint32_t));
    std::memcpy(&b.turbo_row_ms, &kHorizonTurboRowMs, sizeof(uint32_t));
    return b;
}

// True when the build uses the frozen v1.4 default model (94.6 / 7.0, --turbo 75.3 / 4.05).
constexpr bool spec_horizon_cost_is_default() {
    return kHorizonStepMs == 94.6f && kHorizonRowMs == 7.0f && kHorizonTurboStepMs == 75.3f &&
           kHorizonTurboRowMs == 4.05f;
}

struct SpecHorizonPolicy {
    uint32_t default_rows   = 6u;     // Rows without decisive evidence either way.
    uint32_t low_conf_rows  = 4u;     // Rows when the depth-1 confidence head is weak.
    uint32_t min_rows       = 3u;     // Early-exit floor: root + 2 draft rows (dynamic DSA).
    uint32_t max_rows       = 12u;    // Deep-extension ceiling (largest C=1 verify bucket in use).
    float    low_conf       = 0.35f;  // step_conf[0] below this -> low_conf_rows.
    float    deep_conf      = 0.80f;  // step_conf[0] * [1] * [2] at/above this opens extension.
    // Reference gates scaled to the built cost model (exactly 0.12 / 0.35 / 0.22 in the default build).
    float    exit_path_p    = kHorizonExitRefP * kHorizonGateScale;   // Only rows below this survival prob may drop.
    float    deep_entry_p   = kHorizonEntryRefP * kHorizonGateScale;  // path_prob[default_rows - 1] >= opens extension.
    float    deep_floor_p   = kHorizonFloorRefP * kHorizonGateScale;  // An extension step needs one row at/above this.
    // Default cost model carried over from the v1.2 budget: the prose probe spent 2.5 ms on 0.366
    // additional rows per step (~7 ms per row, i.e. extra rows are not free at C=1).
    float    step_ms        = kHorizonStepMs;  // C=1 verify step at default_rows.
    float    row_ms         = kHorizonRowMs;   // Marginal verify cost per launched row.
    bool     static_buckets = true;   // True on static CUDA graph buckets {1,4,6,8,10,12,16}.
};

// Actual GPU rows launched for `m` active verify rows. Static graphs round up to {1,4,6,8,10,12,16};
// dynamic ctx_v6 DSA launches the exact row count `m`.
constexpr uint32_t spec_horizon_launch_rows(uint32_t m, bool static_buckets) {
    if (!static_buckets || m <= 1u) return m;
    if (m <= 4u) return 4u;
    if (m <= 12u) return (m + 1u) & ~1u;
    return 16u;
}

inline float spec_horizon_step_cost(uint32_t rows, const SpecHorizonPolicy& p) {
    const auto launched = spec_horizon_launch_rows(rows, p.static_buckets);
    const auto reference = spec_horizon_launch_rows(p.default_rows, p.static_buckets);
    return p.step_ms + (float(launched) - float(reference)) * p.row_ms;
}

inline bool spec_horizon_valid_prob(float p) { return p >= 0.0f && p <= 1.0f; }  // NaN -> false

// Policy for an arbitrary cost pair: the reference gates scaled by (row_ms / step_ms) / (7.0 / 94.6). With the
// default pair it equals SpecHorizonPolicy{} (scale 1.0).
inline SpecHorizonPolicy spec_horizon_policy_for_cost(float step_ms, float row_ms) {
    SpecHorizonPolicy p{};
    p.step_ms = step_ms;
    p.row_ms  = row_ms;
    const float scale = (row_ms / step_ms) / kHorizonGateRefRel;
    p.exit_path_p  = kHorizonExitRefP * scale;
    p.deep_entry_p = kHorizonEntryRefP * scale;
    p.deep_floor_p = kHorizonFloorRefP * scale;
    return p;
}

// --turbo + Foveated-EDV C=1 cost profile (engine: edv_max_u > 0, which implies --turbo). Least-squares fit of
// step_ms on verified rows over the 25 short-context speedbench quick prompts of the v1.3.0 --turbo run (profile 2,
// cap 36, results/kimi_fast_v130_turbo_quick.json, longctx and the 16-step agentic-01 excluded): 4.05 +- 0.51 ms
// per row, 75.3 ms at 6 rows. The same fit gives 6.59 ms/row for the default-mode run, so EDV removes ~2.5 ms of
// MoE traffic per row; the rest (attention, KDA, dense GEMMs, collectives) still scales with the row count.
// Reference gates are scaled by (4.05 / 75.3) / (7.0 / 94.6) = 0.727: exit 0.087, entry 0.254, floor 0.160.
inline SpecHorizonPolicy spec_horizon_turbo_edv_policy() {
    return spec_horizon_policy_for_cost(kHorizonTurboStepMs, kHorizonTurboRowMs);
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

#if KIMI_HORIZON_CONF_FLOOR
// The pass-1/2 root p1 is the largest direct child's conditional probability before SAM fusion.
// SAM bypass trees use zero passes. A speculative static root uses the four-row tree graph.
inline bool spec_horizon_weak_root(const DSparkDraftTree& t) {
    if (!t.beam_passes_used) return false;
    bool found = false;
    for (uint32_t i = 1u; i < std::min(t.num_nodes, DSPARK_MAX_TREE_NODES); ++i) {
        if (t.parents[i] != 0) continue;
        const float q = t.draft_prob[i];
        if (!(q >= 0.0f && q < 0.30f)) return false;
        found = true;
    }
    return found;
}
#endif

// Number of verify rows (>= 1, <= row_cap) for draft tree t.
#if KIMI_HORIZON_CONF_FLOOR
template<bool use_conf_floor = true>
#endif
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
    const bool low_conf = t.step_conf[0] < p.low_conf;
    const uint32_t base = low_conf ? p.low_conf_rows : p.default_rows;
    const uint32_t start_m = std::min(base, cap);
    uint32_t price_from = start_m;
    uint32_t floor_rows = p.min_rows;
#if KIMI_HORIZON_CONF_FLOOR
    if (use_conf_floor && !p.static_buckets && spec_horizon_weak_root(t)) {
        floor_rows = 1u;
        // Price the entire available tree even when the drafter exhausted a short chain.
        // A missing probability inside the tree still prevents pricing its unknown suffix.
        if (known == t.num_nodes) price_from = std::min(start_m, known);
    }
#endif

    // Early exit: drop a weak suffix (every dropped row < exit_path_p) only when moving to a
    // smaller launch shape improves modeled throughput tok[cand] / T(launch_rows(cand)).
    // On static graph buckets {4,6,8,10,12}, M=5 shares the M=6 graph (0 ms saved) and M=3 shares
    // the M=4 graph, so single-row trims inside a bucket never beat keeping the full bucket.
    uint32_t best_m = start_m;
    if (price_from <= known) {
        float best_tok = tok[price_from];
        float best_cost = spec_horizon_step_cost(price_from, p);
        for (uint32_t cand = price_from; cand > floor_rows; --cand) {
            if (!(t.path_prob[cand - 1u] < p.exit_path_p)) break;
            const uint32_t next_m = cand - 1u;
            const float next_cost = spec_horizon_step_cost(next_m, p);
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
    float cost = spec_horizon_step_cost(rows, p);
    while (rows < ext_lim) {
        const uint32_t next = rows + 2u;
        const uint32_t end = std::min(next, ext_lim);
        if (end > known) break;  // An invalid probability inside the step: stop here.
        float gain = 0.0f, best = 0.0f;
        for (uint32_t i = rows; i < end; ++i) {
            gain += t.path_prob[i];
            best = std::max(best, t.path_prob[i]);
        }
        const uint32_t next_rows = p.static_buckets ? std::min(next, cap) : end;
        const float next_cost = spec_horizon_step_cost(next_rows, p);
        const float delta_cost = next_cost - cost;
        if (best < p.deep_floor_p || gain * cost <= tokens * delta_cost) break;
        rows = next_rows;
        tokens += gain;
        cost = next_cost;
    }
    return clamp(rows);
}

#if KIMI_TREE_DEEP_CHAIN
// Budget 5 ms, the upper ordinary one-pass median (including collectives and readback). The forecast
// uses the geometric mean conditional survival of the observed first block.
constexpr float kContinuationDraftMs = 5.f;
constexpr uint32_t kStaticContinuationRows = KIMI_ROUTED_FUSE_MAX_ROWS;
static_assert(spec_horizon_launch_rows(kStaticContinuationRows, true) <= KIMI_ROUTED_FUSE_MAX_ROWS,
              "last fused static graph bucket");
inline uint32_t spec_horizon_continuation(const DSparkDraftTree& ordinary, const DSparkDraftTree& chain,
                                          uint32_t block, bool static_buckets, float extra_ms = 0.f) {
    SpecHorizonPolicy p{};
    p.static_buckets = static_buckets;
    const auto cap = std::min(chain.num_nodes, static_buckets ? kStaticContinuationRows :
                                                        uint32_t(DSPARK_MAX_TREE_NODES));
    float best_tokens = 1.f, tokens = 1.f;
    float best_cost = spec_horizon_step_cost(ordinary.num_nodes, p);
    for (unsigned i = 1; i < ordinary.num_nodes; ++i) {
        if (!spec_horizon_valid_prob(ordinary.path_prob[i])) return 0u;
        best_tokens += ordinary.path_prob[i];
    }
    unsigned keep = 0;
    for (unsigned i = 1; i < cap;) {
        const auto rows = std::min(cap, spec_horizon_launch_rows(i + 1u, static_buckets));
        float best_edge = 0.f;
        for (; i < rows; ++i) {
            if (!spec_horizon_valid_prob(chain.path_prob[i])) return keep;
            tokens += chain.path_prob[i];
            if (i > block) best_edge = std::max(best_edge, chain.path_prob[i]);
        }
        if (rows <= block + 1u || best_edge < p.deep_floor_p) continue;
        const float cost = spec_horizon_step_cost(rows, p) + extra_ms;
        if (tokens * best_cost <= best_tokens * cost) continue;
        keep = rows;
        best_tokens = tokens;
        best_cost = cost;
    }
    return keep;
}

inline bool continuation_pays(const DSparkDraftTree& ordinary, DSparkDraftTree prefix,
                              uint32_t depth, bool static_buckets) {
    const uint32_t block = prefix.num_nodes - 1u;
    const float q = std::pow(prefix.path_prob[block], 1.f / float(block));
    for (unsigned i = block + 1; i <= depth; ++i) prefix.path_prob[i] = prefix.path_prob[i - 1] * q;
    prefix.num_nodes = depth + 1u;
    return spec_horizon_continuation(ordinary, prefix, block, static_buckets, kContinuationDraftMs) != 0u;
}
#endif

}  // namespace kimi::spec_boost
