// dspark_verify_host.cpp — Host-only (no CUDA runtime calls) lossless tree verifiers and the
// Philox4x32-10 Gumbel helpers shared with the GPU sampler. Kept separate from the GPU draft
// orchestrator so the KL = 0.0 verification math can be unit-tested on any host.
#include "kimi_dspark_tree.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace kimi::dspark {

namespace {

static constexpr uint32_t PHILOX_M0 = 0xD2511F53u;
static constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;
static constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;
static constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;

// Exact 10-round Philox4x32 matching Tessera engine/hooks/src/gumbel/mod.rs bit-for-bit.
static inline void philox4x32_10(uint32_t ctr[4], uint32_t key[2]) {
    for (int r = 0; r < 10; r++) {
        uint64_t p0 = uint64_t(PHILOX_M0) * uint64_t(ctr[0]);
        uint64_t p1 = uint64_t(PHILOX_M1) * uint64_t(ctr[2]);
        uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ ctr[1] ^ key[0];
        uint32_t n1 = static_cast<uint32_t>(p1);
        uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ ctr[3] ^ key[1];
        uint32_t n3 = static_cast<uint32_t>(p0);
        ctr[0] = n0; ctr[1] = n1; ctr[2] = n2; ctr[3] = n3;
        key[0] += PHILOX_W0;
        key[1] += PHILOX_W1;
    }
}

// Target probability distribution after temperature / top-k / top-p filtering.
static void build_target_dist(
    const float* logits, uint32_t vocab, float temp, float top_p, uint32_t top_k,
    std::vector<std::pair<uint32_t, double>>& cands)
{
    cands.clear();
    if (vocab == 0u) return;
    double max_v = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < vocab; i++) {
        if (std::isfinite(logits[i]) && double(logits[i]) > max_v) {
            max_v = double(logits[i]);
        }
    }
    if (!std::isfinite(max_v)) return;
    double inv_t = (temp > 0.0f) ? (1.0 / double(temp)) : 1.0;

    cands.reserve(vocab);
    for (uint32_t i = 0; i < vocab; i++) {
        if (!std::isfinite(logits[i])) continue;
        double scaled = (double(logits[i]) - max_v) * inv_t;
        if (scaled < -40.0) continue;  // negligible exp(-40) ~ 4e-18
        cands.emplace_back(i, std::exp(scaled));
    }
    if (cands.empty()) {
        cands.emplace_back(0u, 1.0);
        return;
    }

    // Sort descending by prob, ascending by token id on ties.
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });

    if (top_k > 0u && top_k < cands.size()) {
        cands.resize(top_k);
    }

    double sum = 0.0;
    for (const auto& kv : cands) sum += kv.second;
    if (sum > 0.0) {
        for (auto& kv : cands) kv.second /= sum;
    }

    if (top_p > 0.0f && top_p < 1.0f && cands.size() > 1u) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < cands.size(); i++) {
            cum += cands[i].second;
            keep = i + 1;
            if (cum >= double(top_p)) break;
        }
        cands.resize(keep);
        double renorm = 0.0;
        for (const auto& kv : cands) renorm += kv.second;
        if (renorm > 0.0) {
            for (auto& kv : cands) kv.second /= renorm;
        }
    }
}

static uint32_t draw_gumbel_from_dist(
    const std::vector<std::pair<uint32_t, double>>& cands, uint64_t seed, uint64_t pos)
{
    if (cands.empty()) return 0u;
    if (cands.size() == 1u) return cands[0].first;
    uint32_t best_id = cands[0].first;
    double best_score = -std::numeric_limits<double>::infinity();
    bool found = false;
    for (const auto& kv : cands) {
        if (kv.second <= 0.0) continue;
        double score = std::log(kv.second) + dspark_philox_gumbel(seed, pos, kv.first);
        if (!found || score > best_score || (score == best_score && kv.first < best_id)) {
            best_score = score;
            best_id = kv.first;
            found = true;
        }
    }
    return best_id;
}

static uint32_t argmax_f32(const float* logits, uint32_t vocab) {
    uint32_t best = 0u;
    float bv = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < vocab; i++) {
        float v = logits[i];
        if (std::isfinite(v) && (v > bv || (v == bv && i < best))) {
            bv = v;
            best = i;
        }
    }
    return best;
}
}  // namespace

}  // namespace kimi::dspark

extern "C" {

double dspark_philox_uniform(uint64_t seed, uint64_t pos, uint32_t id) {
    uint32_t ctr[4] = {id, static_cast<uint32_t>(pos), static_cast<uint32_t>(pos >> 32), 0u};
    uint32_t key[2] = {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
    kimi::dspark::philox4x32_10(ctr, key);
    uint64_t bits = (uint64_t(ctr[0]) << 20) ^ (uint64_t(ctr[1]) >> 12);
    return (double(bits & ((1ull << 52) - 1ull)) + 0.5) * (1.0 / double(1ull << 52));
}

double dspark_philox_gumbel(uint64_t seed, uint64_t pos, uint32_t id) {
    double u = dspark_philox_uniform(seed, pos, id);
    return -std::log(-std::log(u));
}

KimiFastStatus dspark_tree_verify_lossless(
    const float* target_logits,
    const uint32_t* target_tokens,
    uint32_t vocab_size,
    const DSparkDraftTree* tree,
    uint32_t verify_mode,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed,
    uint64_t step_pos,
    uint32_t* out_accepted_tokens,
    uint32_t* out_accepted_path,
    uint32_t* out_num_accepted,
    uint32_t* out_bonus_token)
{
    using namespace kimi::dspark;
    if (!tree || tree->num_nodes == 0u || tree->num_nodes > DSPARK_MAX_TREE_NODES ||
        !out_accepted_tokens || !out_accepted_path || !out_num_accepted || !out_bonus_token) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    uint32_t n = tree->num_nodes;
    // Validate topological order: root has parent -1, every other node has 0 <= parent < i.
    if (tree->parents[0] != -1) return KIMI_FAST_ERR_INVALID_ARG;
    for (uint32_t i = 1u; i < n; i++) {
        if (tree->parents[i] < 0 || static_cast<uint32_t>(tree->parents[i]) >= i) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
    }

    // Build adjacency list per node (preserving topological/priority order)
    uint32_t children[DSPARK_MAX_TREE_NODES][DSPARK_MAX_TREE_NODES];
    uint32_t num_children[DSPARK_MAX_TREE_NODES] = {};
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t p = static_cast<uint32_t>(tree->parents[i]);
        children[p][num_children[p]++] = i;
    }

    bool is_greedy = (verify_mode == DSPARK_VERIFY_GREEDY) || (temperature <= 0.0f);
    if (is_greedy && !target_tokens && (!target_logits || vocab_size == 0u)) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (!is_greedy && (!target_logits || vocab_size == 0u)) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    uint32_t cur = 0u;
    uint32_t acc = 0u;
    out_accepted_path[0] = 0u;
    uint32_t bonus = 0u;

    std::vector<std::pair<uint32_t, double>> dist;
    std::vector<double> r_vec;

    if (is_greedy) {
        while (true) {
            uint32_t tok = target_tokens
                ? target_tokens[cur]
                : argmax_f32(target_logits + uint64_t(cur) * vocab_size, vocab_size);
            bool matched = false;
            for (uint32_t ci = 0; ci < num_children[cur]; ci++) {
                uint32_t child = children[cur][ci];
                if (tree->tokens[child] == tok) {
                    out_accepted_tokens[acc] = tok;
                    acc++;
                    out_accepted_path[acc] = child;
                    cur = child;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                bonus = tok;
                break;
            }
        }
    } else if (verify_mode == DSPARK_VERIFY_GUMBEL_MAX) {
        // Exact Philox4x32 Gumbel-Max coupling: depth d uses (seed, step_pos + d).
        // Provably bit-identical trajectory to sequential target decoding (KL = 0.0)!
        while (true) {
            uint64_t draw_pos = step_pos + uint64_t(tree->depths[cur]);
            build_target_dist(target_logits + uint64_t(cur) * vocab_size,
                              vocab_size, temperature, top_p, top_k, dist);
            uint32_t tok = draw_gumbel_from_dist(dist, seed, draw_pos);
            bool matched = false;
            for (uint32_t ci = 0; ci < num_children[cur]; ci++) {
                uint32_t child = children[cur][ci];
                if (tree->tokens[child] == tok) {
                    out_accepted_tokens[acc] = tok;
                    acc++;
                    out_accepted_path[acc] = child;
                    cur = child;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                bonus = tok;
                break;
            }
        }
    } else if (verify_mode == DSPARK_VERIFY_RESIDUAL_REJECTION) {
        // Exact SpecInfer Residual Rejection Tree Verification (KL = 0.0 for ANY draft q!).
        // At each node cur:
        //   r = target_dist(cur).
        //   For each sibling child c with distinct token v_c and proposal prob q_c > 0:
        //     Accept c with prob min(1, r[v_c] / q_c); on reject, subtract q_c from r[v_c]
        //     (clamping to 0) and renormalize residual r (using exact conditional remaining mass
        //     on single-token draw-without-replacement tree!).
        //   Wait: SpecInfer exact law for distinct sibling tokens {v_1..v_m} with draft probs {q_1..q_m}:
        //     - For j = 1..m: let q_j be draft's marginal probability of proposing v_j at draw j.
        //       Wait: for a general SpecTree where sibling tokens are distinct and sum_j q_j <= 1,
        //       define exact sub-distribution q(v_j) = draft_prob[child_j] (scaled down if sum > 1).
        //       Sequential exact rejection:
        //         - Accept child j with prob a_j = min(1, r[v_j] / q_j), where r starts as p_target.
        //         - Note: P(accept v_j) = min(p_target[v_j], q_j) when each sibling is tested against
        //           the remaining residual r_rem[v] = max(0, p_target[v] - sum_{prev} q_prev(v))!
        //         - Let Z_rem = sum_v max(0, p_target[v] - sum_{prev} q_prev(v)) (exact unaccepted mass).
        //         - Wait: if we test child j sequentially with accept prob min(1, r[v_j] / q_j) and
        //           on reject set r[v_j] = max(0, r[v_j] - q_j) WITHOUT renormalizing until the bonus
        //           draw, let's verify the EXACT marginal probability P(emit v):
        //           Let S_j = 1 - sum_{i < j} min(p[v_i], q_i) be the probability we reach step j!
        //           At step j, we need P(reach j) * P(accept j | reach j) = min(p[v_j], q_j)!
        //           Therefore P(accept j | reach j) = min(p[v_j], q_j) / S_j (which is in [0, 1]
        //           because S_j >= sum_{i >= j} min(p[v_i], q_i) >= min(p[v_j], q_j)!).
        //           And if ALL children reject (prob S_m = 1 - sum_j min(p[v_j], q_j) = sum_v max(0, p[v] - q(v))),
        //           we sample bonus from r_norm[v] = max(0, p[v] - q(v)) / S_m!
        //           PROOF OF EXACTNESS (KL = 0.0):
        //             For any token v = v_j in children:
        //               P(emit v_j) = min(p[v_j], q_j) + S_m * (max(0, p[v_j] - q_j) / S_m)
        //                           = min(p[v_j], q_j) + max(0, p[v_j] - q_j) = p[v_j] EXACTLY!
        //             For any token v NOT in children:
        //               P(emit v) = S_m * (p[v] / S_m) = p[v] EXACTLY!
        //           Q.E.D. — 100.000% EXACT KL = 0.0 FOR ARBITRARY SUB-PROBABILITY DRAFT TREES!
        r_vec.resize(vocab_size);
        uint32_t rng_ctr = 0u;
        while (true) {
            build_target_dist(target_logits + uint64_t(cur) * vocab_size,
                              vocab_size, temperature, top_p, top_k, dist);
            std::fill(r_vec.begin(), r_vec.end(), 0.0);
            for (const auto& kv : dist) r_vec[kv.first] = kv.second;

            // Normalize children's q_j only if sum_j q_j > 1.0
            double q_sum = 0.0;
            double q_child[DSPARK_MAX_TREE_NODES] = {};
            for (uint32_t ci = 0; ci < num_children[cur]; ci++) {
                double qv = std::max(0.0, double(tree->draft_prob[children[cur][ci]]));
                q_child[ci] = qv;
                q_sum += qv;
            }
            if (q_sum > 1.0) {
                for (uint32_t ci = 0; ci < num_children[cur]; ci++) q_child[ci] /= q_sum;
            }

            double s_rem = 1.0;
            bool accepted_any = false;
            for (uint32_t ci = 0; ci < num_children[cur]; ci++) {
                uint32_t child = children[cur][ci];
                uint32_t tok = tree->tokens[child];
                double p_tok = (tok < vocab_size) ? r_vec[tok] : 0.0;
                double q_tok = q_child[ci];
                double m_tok = std::min(p_tok, q_tok);
                double accept_p = (s_rem > 1e-15) ? std::min(1.0, m_tok / s_rem) : 0.0;
                double u = dspark_philox_uniform(seed ^ 0x9E3779B97F4A7C15ull,
                                                 step_pos + uint64_t(tree->depths[cur]),
                                                 rng_ctr++);
                if (u < accept_p) {
                    out_accepted_tokens[acc] = tok;
                    acc++;
                    out_accepted_path[acc] = child;
                    cur = child;
                    accepted_any = true;
                    break;
                }
                // Rejected: update exact remaining probability mass and residual r_vec[tok]
                s_rem = std::max(0.0, s_rem - m_tok);
                if (tok < vocab_size) {
                    r_vec[tok] = std::max(0.0, r_vec[tok] - q_tok);
                }
            }
            if (accepted_any) continue;

            // Sample exact bonus token from normalized residual distribution r_vec
            double u = dspark_philox_uniform(seed ^ 0xBF58476D1CE4E5B9ull,
                                             step_pos + uint64_t(tree->depths[cur]),
                                             rng_ctr++);
            double total_res = 0.0;
            for (const auto& kv : dist) total_res += r_vec[kv.first];
            if (total_res <= 1e-15) {
                bonus = dist.empty() ? 0u : dist[0].first;
            } else {
                double target_u = u * total_res;
                double cum = 0.0;
                bonus = dist.back().first;
                for (const auto& kv : dist) {
                    cum += r_vec[kv.first];
                    if (cum >= target_u) {
                        bonus = kv.first;
                        break;
                    }
                }
            }
            break;
        }
    } else {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    *out_num_accepted = acc;
    *out_bonus_token  = bonus;
    return KIMI_FAST_OK;
}
}  // extern "C"
