// test_wave_l2_host.cpp — Host-only unit tests for the Wave L-2 lossless draft boosters.
//
//   1. Coupled Gumbel-Max (T > 0): Philox parity, tree RNG positions, pathwise output identity of
//      speculative tree decoding vs sequential sampling (temperature / top-k / top-p), the
//      engine's pre-sampled-token verify path, residual-rejection law, and the acceptance gain of
//      coupled drafting.
//   2. Online teacher-label RLS: acceptance / top-1 gain on a shifted target, 6-rank determinism,
//      clean reset, memory and update latency.
//   3. Skeleton SAM: exact continuation hits on identifier-renamed code and JSON records, and
//      injection through sam_grace_fuse_tree.
//
// Build: make -C spec_boost_v7 test_wave_l2_host          (CUDA headers from CUDA_HOME)
//        make -C spec_boost_v7 test_wave_l2_host HOST_STUBS=1   (no CUDA toolkit required)
#include "kimi_spec_boost_v7.h"
#include "skeleton_sam.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  [FAIL] %s:%d: ", __FILE__, __LINE__);           \
            std::printf(__VA_ARGS__);                                      \
            std::printf("\n");                                             \
            g_fail++;                                                      \
        }                                                                  \
    } while (0)

uint64_t mix(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

double unit(uint64_t h) { return double(mix(h) >> 11) * (1.0 / double(1ull << 53)) * 2.0 - 1.0; }

// ---------------------------------------------------------------------------------------------
// Synthetic order-2 language models over a small vocabulary.
// ---------------------------------------------------------------------------------------------
constexpr uint32_t kV = 48u;

void target_logits(uint32_t a, uint32_t b, float* out) {
    for (uint32_t v = 0u; v < kV; v++) {
        out[v] = float(3.0 * unit((uint64_t(a) << 40) ^ (uint64_t(b) << 20) ^ v ^ 0x51ull));
    }
}

void draft_logits(uint32_t a, uint32_t b, double noise, float* out) {
    target_logits(a, b, out);
    for (uint32_t v = 0u; v < kV; v++) {
        out[v] += float(noise * unit((uint64_t(a) << 40) ^ (uint64_t(b) << 20) ^ v ^ 0xD4A7ull));
    }
}

struct SampleCfg {
    float    temp;
    float    top_p;
    uint32_t top_k;
};

// One sequential (non-speculative) sample through the shipped verifier: a root-only tree emits
// exactly the target's Gumbel-Max sample at step_pos.
uint32_t sequential_sample(const float* logits, const SampleCfg& sc, uint64_t seed, uint64_t pos) {
    DSparkDraftTree t{};
    t.num_nodes = 1u;
    t.parents[0] = -1;
    uint32_t acc[8], path[8], n = 0u, bonus = 0u;
    dspark_tree_verify_lossless(logits, nullptr, kV, &t, DSPARK_VERIFY_GUMBEL_MAX, sc.temp,
                                sc.top_p, sc.top_k, seed, pos, acc, path, &n, &bonus);
    return bonus;
}

// Best-first draft tree (W children per node, budget B, depth <= D) whose children are ranked by
// draft_logit (+ T * Gumbel(seed, kv + depth(parent), v) when coupled).
DSparkDraftTree build_draft_tree(const std::vector<uint32_t>& seq, double noise, const SampleCfg& sc,
                                 uint64_t seed, bool coupled, uint32_t B, uint32_t W, uint32_t D) {
    DSparkDraftTree t{};
    const uint64_t kv = seq.size() - 1u;
    t.num_nodes = 1u;
    t.root_kv_len = uint32_t(kv);
    t.tokens[0] = seq.back();
    t.parents[0] = -1;
    t.draft_prob[0] = 1.0f;
    t.path_prob[0] = 1.0f;
    for (uint32_t d = 0u; d < DSPARK_BLOCK_SIZE; d++) t.step_conf[d] = -1.0f;
    struct Cand { int32_t parent; uint32_t tok; uint32_t depth; float q; float path; bool used; };
    std::vector<Cand> fr;
    auto expand = [&](uint32_t node) {
        uint32_t a = (t.depths[node] >= 1u) ? t.tokens[t.parents[node]] : seq[seq.size() - 2u];
        float lg[kV];
        draft_logits(a, t.tokens[node], noise, lg);
        double sc_v[kV], mx = -1e300;
        for (uint32_t v = 0u; v < kV; v++) {
            sc_v[v] = lg[v] + (coupled ? sc.temp * spec_coupled_gumbel(seed, kv + t.depths[node], v) : 0.0);
            mx = std::max(mx, sc_v[v]);
        }
        double z = 0.0;
        for (uint32_t v = 0u; v < kV; v++) z += std::exp(sc_v[v] - mx);
        std::vector<uint32_t> ord(kV);
        for (uint32_t v = 0u; v < kV; v++) ord[v] = v;
        std::sort(ord.begin(), ord.end(), [&](uint32_t x, uint32_t y) {
            return sc_v[x] > sc_v[y] || (sc_v[x] == sc_v[y] && x < y);
        });
        for (uint32_t k = 0u; k < W; k++) {
            const float q = float(std::exp(sc_v[ord[k]] - mx) / z);
            fr.push_back({int32_t(node), ord[k], t.depths[node] + 1u, q, t.path_prob[node] * q, false});
        }
    };
    expand(0u);
    while (t.num_nodes < B) {
        int best = -1;
        for (size_t i = 0; i < fr.size(); i++) {
            if (!fr[i].used && (best < 0 || fr[i].path > fr[best].path)) best = int(i);
        }
        if (best < 0) break;
        fr[best].used = true;
        const uint32_t idx = t.num_nodes++;
        t.tokens[idx] = fr[best].tok;
        t.parents[idx] = fr[best].parent;
        t.depths[idx] = fr[best].depth;
        t.draft_prob[idx] = fr[best].q;
        t.path_prob[idx] = fr[best].path;
        t.ancestor_mask[idx] = t.ancestor_mask[fr[best].parent] | (1u << idx);
        if (fr[best].depth < D) expand(idx);
    }
    t.ancestor_mask[0] = 1u;
    return t;
}

void node_logits(const std::vector<uint32_t>& seq, const DSparkDraftTree& t, uint32_t i, float* out) {
    const uint32_t b = t.tokens[i];
    const uint32_t a = (t.depths[i] >= 1u) ? t.tokens[t.parents[i]] : seq[seq.size() - 2u];
    target_logits(a, b, out);
}

void test_philox_parity_and_positions() {
    std::printf("[TEST] Coupled Philox parity + tree RNG positions\n");
    uint32_t mism = 0u;
    for (uint64_t i = 0u; i < 20000u; i++) {
        const uint64_t seed = mix(i * 7u + 1u), pos = mix(i) >> (i % 40u);
        const uint32_t id = uint32_t(mix(i ^ 0xABCDu) % 163840u);
        const double a = spec_coupled_gumbel(seed, pos, id), b = dspark_philox_gumbel(seed, pos, id);
        if (std::memcmp(&a, &b, sizeof(double)) != 0) mism++;
    }
    CHECK(mism == 0u, "spec_coupled_gumbel differs from dspark_philox_gumbel in %u draws", mism);
    const int32_t par[7] = {-1, 0, 0, 1, 1, 3, 2};
    uint64_t pos[7] = {};
    CHECK(spec_tree_rng_positions(par, 7u, 1000u, pos) == 1u, "valid topology rejected");
    const uint64_t want[7] = {1000u, 1001u, 1001u, 1002u, 1002u, 1003u, 1002u};
    for (uint32_t i = 0u; i < 7u; i++) CHECK(pos[i] == want[i], "pos[%u]=%llu", i, (unsigned long long)pos[i]);
    const int32_t bad[3] = {-1, 2, 0};
    CHECK(spec_tree_rng_positions(bad, 3u, 0u, pos) == 0u, "forward parent accepted");
}

struct SpecRun {
    uint64_t steps = 0, accepted = 0, mismatches = 0;
};

// Speculative tree decoding of n_out tokens; every emitted token must equal sequential sampling.
void run_spec_vs_sequential(const SampleCfg& sc, uint64_t seed, bool coupled, uint32_t n_out, SpecRun& r) {
    std::vector<uint32_t> ref = {3u, 7u};
    while (ref.size() < 2u + n_out) {
        float lg[kV];
        target_logits(ref[ref.size() - 2u], ref.back(), lg);
        ref.push_back(sequential_sample(lg, sc, seed, ref.size() - 1u));
    }
    std::vector<uint32_t> seq = {3u, 7u};
    while (seq.size() < 2u + n_out) {
        DSparkDraftTree t = build_draft_tree(seq, 0.6, sc, seed, coupled, 8u, 2u, 5u);
        std::vector<float> lg(size_t(t.num_nodes) * kV);
        for (uint32_t i = 0u; i < t.num_nodes; i++) node_logits(seq, t, i, lg.data() + size_t(i) * kV);
        uint32_t acc[16], path[17], n = 0u, bonus = 0u;
        dspark_tree_verify_lossless(lg.data(), nullptr, kV, &t, DSPARK_VERIFY_GUMBEL_MAX, sc.temp, sc.top_p,
                                    sc.top_k, seed, seq.size() - 1u, acc, path, &n, &bonus);
        // Engine path: every row sampled independently at kv + depth, then greedy matching.
        uint64_t rng[16];
        spec_tree_rng_positions(t.parents, t.num_nodes, seq.size() - 1u, rng);
        uint32_t row_tok[16];
        for (uint32_t i = 0u; i < t.num_nodes; i++) row_tok[i] = sequential_sample(lg.data() + size_t(i) * kV, sc, seed, rng[i]);
        uint32_t acc2[16], path2[17], n2 = 0u, bonus2 = 0u;
        dspark_tree_verify_lossless(nullptr, row_tok, kV, &t, DSPARK_VERIFY_GREEDY, 0.0f, 1.0f, 0u, 0u,
                                    seq.size() - 1u, acc2, path2, &n2, &bonus2);
        if (n2 != n || bonus2 != bonus || std::memcmp(acc, acc2, n * sizeof(uint32_t)) != 0) r.mismatches++;
        for (uint32_t k = 0u; k < n; k++) seq.push_back(acc[k]);
        seq.push_back(bonus);
        r.steps++;
        r.accepted += n;
    }
    for (uint32_t i = 0u; i < 2u + n_out; i++) {
        if (seq[i] != ref[i]) { r.mismatches++; break; }
    }
}

void test_coupled_gumbel_lossless() {
    std::printf("[TEST] T>0 speculative tree decoding == sequential sampling (pathwise, KL = 0.0)\n");
    const SampleCfg cfgs[] = {{0.7f, 1.0f, 0u}, {1.0f, 1.0f, 0u}, {1.3f, 1.0f, 0u},
                              {1.0f, 0.9f, 0u}, {0.8f, 1.0f, 8u}, {1.0f, 0.85f, 12u}};
    for (const SampleCfg& sc : cfgs) {
        SpecRun cpl, unc;
        for (uint64_t seed = 1u; seed <= 150u; seed++) {
            run_spec_vs_sequential(sc, seed * 0x9E37ull, true, 48u, cpl);
            run_spec_vs_sequential(sc, seed * 0x9E37ull, false, 48u, unc);
        }
        const double a_c = double(cpl.accepted) / double(cpl.steps);
        const double a_u = double(unc.accepted) / double(unc.steps);
        std::printf("  T=%.2f top_p=%.2f top_k=%2u: mismatches coupled=%llu uncoupled=%llu | "
                    "accepted/step coupled=%.3f uncoupled=%.3f (x%.2f)\n",
                    sc.temp, sc.top_p, sc.top_k, (unsigned long long)cpl.mismatches,
                    (unsigned long long)unc.mismatches, a_c, a_u, a_c / std::max(a_u, 1e-9));
        CHECK(cpl.mismatches == 0u && unc.mismatches == 0u, "speculative output diverged from sequential");
        CHECK(a_c > 1.25 * a_u, "coupled drafting did not raise acceptance (%.3f vs %.3f)", a_c, a_u);
    }
}

void test_residual_rejection_law() {
    std::printf("[TEST] Residual rejection verifier reproduces the target law (T/top-k/top-p)\n");
    const SampleCfg sc{0.9f, 0.92f, 10u};
    float lg[kV];
    target_logits(5u, 9u, lg);
    // Two-sample check: the first emitted token of residual-rejection verification (3 sibling
    // drafts) must follow the same law as direct Gumbel-Max sampling of the filtered target.
    DSparkDraftTree t{};
    t.num_nodes = 4u;
    t.parents[0] = -1;
    const uint32_t toks[3] = {11u, 4u, 30u};
    const float qs[3] = {0.55f, 0.25f, 0.15f};
    for (uint32_t i = 1u; i < 4u; i++) {
        t.tokens[i] = toks[i - 1u]; t.parents[i] = 0; t.depths[i] = 1u; t.draft_prob[i] = qs[i - 1u];
    }
    std::vector<float> rows(4u * kV);
    for (uint32_t i = 0u; i < 4u; i++) std::memcpy(rows.data() + i * kV, lg, sizeof(lg));
    const uint32_t N = 300000u;
    std::vector<double> emp_res(kV, 0.0), emp_gum(kV, 0.0);
    for (uint32_t s = 0u; s < N; s++) {
        uint32_t acc[8], path[9], n = 0u, bonus = 0u;
        dspark_tree_verify_lossless(rows.data(), nullptr, kV, &t, DSPARK_VERIFY_RESIDUAL_REJECTION, sc.temp,
                                    sc.top_p, sc.top_k, mix(s + 17u), 77u, acc, path, &n, &bonus);
        emp_res[(n > 0u) ? acc[0] : bonus] += 1.0;
        emp_gum[sequential_sample(lg, sc, mix(s + 17u), 77u)] += 1.0;
    }
    double max_z = 0.0;
    for (uint32_t v = 0u; v < kV; v++) {
        const double pr = emp_res[v] / N, pg = emp_gum[v] / N;
        const double sd = std::sqrt(std::max(pg * (1.0 - pg), 1.0 / N) * 2.0 / N);
        max_z = std::max(max_z, std::fabs(pr - pg) / sd);
    }
    std::printf("  max |z| between residual-rejection and direct target sampling over %u draws: %.2f\n", N, max_z);
    CHECK(max_z < 5.0, "residual rejection law deviates (max z %.2f)", max_z);
}

// ---------------------------------------------------------------------------------------------
// Online RLS on a shifted target: the target prefers a document-specific token set S that the
// draft under-weights, so the draft's own ranking keeps the wrong sibling.
// ---------------------------------------------------------------------------------------------
constexpr uint32_t kRV = 128u;

struct RlsEnv {
    uint64_t doc = 0x5EEDull;
    double   bonus = 1.5;
    bool in_s(uint32_t v) const { return (mix(uint64_t(v) ^ doc) % kRV) < 8u; }
    double draft(uint32_t a, uint32_t b, uint32_t v) const {
        return 6.0 * unit((uint64_t(a) << 42) ^ (uint64_t(b) << 21) ^ v ^ 0x11ull);
    }
    // Shifted target: shares the draft's base logits, adds a document preference for S and a
    // per-position perturbation the draft cannot know (keeps trajectories from cycling).
    double target(uint32_t a, uint32_t b, uint32_t v, uint64_t pos) const {
        return draft(a, b, v) + 0.35 * unit((uint64_t(a) << 42) ^ (uint64_t(b) << 21) ^ v ^ 0x77ull) +
               (in_s(v) ? bonus : 0.0) + 0.1 * unit((pos << 20) ^ v ^ 0x3C3Cull);
    }
    uint32_t target_argmax(uint32_t a, uint32_t b, uint64_t pos) const {
        uint32_t best = 0u;
        for (uint32_t v = 1u; v < kRV; v++) if (target(a, b, v, pos) > target(a, b, best, pos)) best = v;
        return best;
    }
};

DSparkDraftTree rls_candidate_tree(const RlsEnv& env, const std::vector<uint32_t>& hist, uint32_t B) {
    DSparkDraftTree t{};
    t.num_nodes = 1u; t.root_kv_len = uint32_t(hist.size() - 1u); t.tokens[0] = hist.back(); t.parents[0] = -1;
    t.draft_prob[0] = 1.0f; t.path_prob[0] = 1.0f; t.ancestor_mask[0] = 1u;
    for (uint32_t d = 0u; d < DSPARK_BLOCK_SIZE; d++) t.step_conf[d] = -1.0f;
    struct Cand { int32_t parent; uint32_t tok, depth; float q, path; bool used; };
    std::vector<Cand> fr;
    auto expand = [&](uint32_t node) {
        const uint32_t a = (node == 0u) ? hist[hist.size() - 2u] : t.tokens[t.parents[node]];
        double z = 0.0, sc[kRV];
        for (uint32_t v = 0u; v < kRV; v++) { sc[v] = std::exp(env.draft(a, t.tokens[node], v)); z += sc[v]; }
        uint32_t ord[kRV];
        for (uint32_t v = 0u; v < kRV; v++) ord[v] = v;
        std::sort(ord, ord + kRV, [&](uint32_t x, uint32_t y) { return sc[x] > sc[y] || (sc[x] == sc[y] && x < y); });
        for (uint32_t k = 0u; k < 3u; k++) {
            const float q = float(sc[ord[k]] / z);
            fr.push_back({int32_t(node), ord[k], t.depths[node] + 1u, q, t.path_prob[node] * q, false});
        }
    };
    expand(0u);
    while (t.num_nodes < B) {
        int best = -1;
        for (size_t i = 0; i < fr.size(); i++) if (!fr[i].used && (best < 0 || fr[i].path > fr[best].path)) best = int(i);
        if (best < 0) break;
        fr[best].used = true;
        const uint32_t idx = t.num_nodes++;
        t.tokens[idx] = fr[best].tok; t.parents[idx] = fr[best].parent; t.depths[idx] = fr[best].depth;
        t.draft_prob[idx] = fr[best].q; t.path_prob[idx] = fr[best].path;
        t.ancestor_mask[idx] = t.ancestor_mask[fr[best].parent] | (1u << idx);
        if (fr[best].depth < 5u) expand(idx);
    }
    return t;
}

struct RlsRunStats {
    double   acc_late = 0.0;     // Mean accepted draft tokens per step after warm-up
    double   top1_draft = 0.0;   // Late-phase hit rate of the draft-ranked best child
    double   top1_rls = 0.0;     // Late-phase hit rate of the RLS-ranked best child
    uint64_t tree_hash = 0u;     // Hash over every verified tree (determinism)
    double   us_per_step = 0.0;  // spec_rls_select + spec_rls_observe latency only
    SpecRlsState* st = nullptr;
};

void run_rls_env(const RlsEnv& env, bool use_rls, uint32_t steps, RlsRunStats& out, SpecRlsState* st) {
    std::vector<uint32_t> hist = {1u, 2u, 3u};
    uint64_t acc_sum = 0u, late_steps = 0u, top1_n = 0u, top1_d = 0u, top1_r = 0u;
    double us = 0.0;
    uint64_t h = 0x1234ull;
    for (uint32_t step = 0u; step < steps; step++) {
        DSparkDraftTree t = rls_candidate_tree(env, hist, 12u);
        const SpecRlsContext cx{hist.data(), uint32_t(hist.size()), 1u, 0.0f, 0u, 0u};
        auto t0 = std::chrono::steady_clock::now();
        if (use_rls) {
            spec_rls_select(st, &cx, &t, 6u);
        } else if (t.num_nodes > 6u) {
            t.num_nodes = 6u;  // Engine baseline: best-first prefix truncation.
        }
        us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        uint32_t row_tok[16];
        for (uint32_t i = 0u; i < t.num_nodes; i++) {
            const uint32_t a = (i == 0u) ? hist[hist.size() - 2u] : t.tokens[t.parents[i]];
            row_tok[i] = env.target_argmax(a, t.tokens[i], hist.size() - 1u + t.depths[i]);
        }
        uint32_t acc[16], path[17], n = 0u, bonus = 0u;
        dspark_tree_verify_lossless(nullptr, row_tok, kRV, &t, DSPARK_VERIFY_GREEDY, 0.0f, 1.0f, 0u, 0u,
                                    hist.size() - 1u, acc, path, &n, &bonus);
        if (use_rls && step >= steps / 4u) {  // Telemetry only (not timed).
            for (uint32_t p = 0u; p < t.num_nodes; p++) {
                int32_t bd = -1, br = -1;
                double pr = -1.0;
                for (uint32_t c = p + 1u; c < t.num_nodes; c++) {
                    if (t.parents[c] != int32_t(p)) continue;
                    const double rp = spec_rls_predict(st, &cx, &t, c);
                    if (bd < 0 || t.draft_prob[c] > t.draft_prob[bd]) bd = int32_t(c);
                    if (br < 0 || rp > pr) { br = int32_t(c); pr = rp; }
                }
                if (bd < 0) continue;
                top1_n++;
                top1_d += (t.tokens[bd] == row_tok[p]) ? 1u : 0u;
                top1_r += (t.tokens[br] == row_tok[p]) ? 1u : 0u;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        if (use_rls) spec_rls_observe(st, &cx, &t, row_tok, t.num_nodes);
        us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count();
        for (uint32_t i = 0u; i < t.num_nodes; i++) h = mix(h ^ (uint64_t(t.tokens[i]) << 8) ^ uint64_t(t.parents[i] + 1));
        for (uint32_t k = 0u; k < n; k++) hist.push_back(acc[k]);
        hist.push_back(bonus);
        if (step >= steps / 4u) { acc_sum += n; late_steps++; }
    }
    out.acc_late = double(acc_sum) / double(std::max<uint64_t>(late_steps, 1u));
    out.tree_hash = h;
    out.us_per_step = us / steps;
    out.top1_draft = double(top1_d) / double(std::max<uint64_t>(top1_n, 1u));
    out.top1_rls = double(top1_r) / double(std::max<uint64_t>(top1_n, 1u));
}

void test_rls_gain_and_reset() {
    std::printf("[TEST] Online RLS: shifted-target acceptance gain, top-1, clean reset, budget\n");
    std::printf("  sizeof(SpecRlsState) = %zu B (limit 1 MiB)\n", sizeof(SpecRlsState));
    CHECK(sizeof(SpecRlsState) < (1u << 20), "RLS state exceeds 1 MiB");
    double gain_sum = 0.0;
    for (uint64_t doc = 1u; doc <= 4u; doc++) {
        RlsEnv env;
        env.doc = doc * 0xA5A5ull;
        RlsRunStats base, rls;
        SpecRlsState* st = new SpecRlsState{};
        run_rls_env(env, false, 800u, base, nullptr);
        run_rls_env(env, true, 800u, rls, st);
        std::printf("  doc %llu: accepted/step baseline=%.3f rls=%.3f (x%.2f) | top-1 draft=%.3f rls=%.3f | %.1f us/step\n",
                    (unsigned long long)doc, base.acc_late, rls.acc_late, rls.acc_late / std::max(base.acc_late, 1e-9),
                    rls.top1_draft, rls.top1_rls, rls.us_per_step);
        CHECK(rls.acc_late > 1.03 * base.acc_late, "RLS gain too small (%.3f vs %.3f)", rls.acc_late, base.acc_late);
        CHECK(rls.top1_rls > rls.top1_draft, "RLS top-1 (%.3f) not better than draft top-1 (%.3f)",
              rls.top1_rls, rls.top1_draft);
        gain_sum += rls.acc_late / std::max(base.acc_late, 1e-9);
        for (uint32_t i = 0u; i < SPEC_RLS_DIM; i++) {
            for (uint32_t j = 0u; j < i; j++) {
                if (std::memcmp(&st->P[i * SPEC_RLS_DIM + j], &st->P[j * SPEC_RLS_DIM + i], sizeof(double)) != 0) {
                    CHECK(false, "P not bitwise symmetric at (%u,%u)", i, j);
                    i = SPEC_RLS_DIM;
                    break;
                }
            }
        }
        // Clean reset: identical to a fresh reset and to the zero-initialized prior.
        spec_rls_reset(st);
        SpecRlsState fresh{};
        spec_rls_reset(&fresh);
        CHECK(std::memcmp(st, &fresh, sizeof(SpecRlsState)) == 0, "reset state differs from fresh state");
        SpecRlsState zero{};
        RlsRunStats a, b, c;
        run_rls_env(env, true, 1u, a, st);
        run_rls_env(env, true, 1u, b, &zero);
        run_rls_env(env, false, 1u, c, nullptr);
        CHECK(a.tree_hash == b.tree_hash && a.tree_hash == c.tree_hash,
              "reset RLS selection differs from the uncalibrated baseline");
        delete st;
    }
    std::printf("  mean acceptance gain over 4 documents: x%.2f\n", gain_sum / 4.0);
    CHECK(gain_sum / 4.0 > 1.10, "mean RLS acceptance gain below 10%% (x%.2f)", gain_sum / 4.0);
}

void test_rls_tp6_determinism() {
    std::printf("[TEST] Online RLS: 6 concurrent ranks produce bit-identical state and trees\n");
    RlsEnv env;
    std::vector<SpecRlsState> states(6);
    std::vector<RlsRunStats> out(6);
    std::vector<std::thread> th;
    for (uint32_t r = 0u; r < 6u; r++) {
        th.emplace_back([&, r] {
            spec_rls_reset(&states[r]);
            run_rls_env(env, true, 400u, out[r], &states[r]);
        });
    }
    for (auto& t : th) t.join();
    for (uint32_t r = 1u; r < 6u; r++) {
        CHECK(std::memcmp(&states[r], &states[0], sizeof(SpecRlsState)) == 0, "rank %u RLS state diverged", r);
        CHECK(out[r].tree_hash == out[0].tree_hash, "rank %u verified trees diverged", r);
    }
    std::printf("  6/6 ranks identical after %llu RLS updates (tree hash %016llx)\n",
                (unsigned long long)states[0].updates, (unsigned long long)out[0].tree_hash);
}

// ---------------------------------------------------------------------------------------------
// Skeleton SAM on identifier-renamed code and JSON records.
// ---------------------------------------------------------------------------------------------
enum : uint32_t {
    DEF = 10, LP, SELF, COMMA, RP, COLON, NL, IND, RET, DOT, DB, GET, IF, IS, NONE_T, RAISE, ERR,
    LB, RB, Q, KID, KPARENT, KNAME
};

void code_func(std::vector<uint32_t>& out, uint32_t name, uint32_t param) {
    const uint32_t body[] = {DEF, name, LP, SELF, COMMA, param, RP, COLON, NL, IND, IF, param, IS, NONE_T, COLON,
                             NL, IND, IND, RAISE, ERR, LP, name, RP, NL, IND, RET, SELF, DOT, DB, DOT, GET, LP,
                             param, RP, NL};
    out.insert(out.end(), body, body + sizeof(body) / sizeof(body[0]));
}

void json_rec(std::vector<uint32_t>& out, uint32_t id, uint32_t str) {
    const uint32_t rec[] = {LB, Q, KID, Q, COLON, id, COMMA, Q, KPARENT, Q, COLON, id, COMMA, Q, KNAME, Q, COLON,
                            Q, str, Q, RB, COMMA, NL};
    out.insert(out.end(), rec, rec + sizeof(rec) / sizeof(rec[0]));
}

void test_skeleton_code_and_json() {
    std::printf("[TEST] Skeleton SAM: exact continuation under identifier renaming\n");
    using kimi::spec_boost::SkeletonHit;
    using kimi::spec_boost::SkeletonSam;
    std::vector<uint32_t> hist;
    for (uint32_t k = 0u; k < 24u; k++) code_func(hist, 2000u + k, 3000u + k);
    for (uint32_t k = 0u; k < 24u; k++) json_rec(hist, 4000u + k, 5000u + k);
    SkeletonSam sk(8192u, KIMI_VOCAB);
    sk.append_batch(hist.data(), uint32_t(hist.size()));
    SkeletonSam sk2(8192u, KIMI_VOCAB);
    for (uint32_t t : hist) sk2.append(t);
    std::printf("  history=%u tokens, index memory=%.2f MiB\n", sk.size(), double(sk.memory_bytes()) / 1048576.0);

    // New function with fresh identifiers 2999 / 3999, cut after "if p is None:\n  raise ERR(".
    std::vector<uint32_t> full;
    code_func(full, 2999u, 3999u);
    const uint32_t cut = 21u;
    std::vector<uint32_t> tail(hist.end() - 20, hist.end());
    tail.insert(tail.end(), full.begin(), full.begin() + cut);
    SkeletonHit hit{}, hit2{};
    const bool ok = sk.query(tail.data(), uint32_t(tail.size()), hit);
    const bool ok2 = sk2.query(tail.data(), uint32_t(tail.size()), hit2);
    CHECK(ok, "no skeleton hit on renamed code");
    CHECK(ok2 == ok && std::memcmp(&hit, &hit2, sizeof(hit)) == 0, "batch vs incremental ingest differ");
    uint32_t good = 0u;
    while (good < hit.chain_len && cut + good < full.size() && hit.tokens[good] == full[cut + good]) good++;
    std::printf("  code: window=%u renamed=%u chain=%u exact-prefix=%u (expects '%u ) NL IND RET SELF . db . get ( %u ...')\n",
                hit.window, hit.renamed, hit.chain_len, good, 2999u, 3999u);
    CHECK(good >= 12u, "code continuation exact prefix too short (%u)", good);

    // Exact-token SAM on the same tail predicts the previous function's identifier.
    SamGraceCtx* sam = nullptr;
    sam_grace_init(nullptr, &sam);
    sam_grace_ingest_session(sam, hist.data(), uint32_t(hist.size()));
    SamQueryResult qr{};
    sam_grace_query(sam, tail.data(), uint32_t(tail.size()), &qr);
    CHECK(qr.num_branches == 0u || qr.branches[0].tokens[0] != 2999u, "exact SAM unexpectedly predicted renamed id");

    // JSON record with fresh id 4999 cut after '"parent": ' -> id must be copied by renaming.
    std::vector<uint32_t> rec;
    json_rec(rec, 4999u, 5999u);
    const uint32_t jcut = 11u;
    std::vector<uint32_t> jtail(hist.end() - 10, hist.end());
    jtail.insert(jtail.end(), rec.begin(), rec.begin() + jcut);
    SkeletonHit jh{};
    CHECK(sk.query(jtail.data(), uint32_t(jtail.size()), jh), "no skeleton hit on renamed JSON");
    uint32_t jgood = 0u;
    while (jgood < jh.chain_len && jcut + jgood < rec.size() && jh.tokens[jgood] == rec[jcut + jgood]) jgood++;
    std::printf("  json: window=%u renamed=%u chain=%u exact-prefix=%u\n", jh.window, jh.renamed, jh.chain_len, jgood);
    CHECK(jgood >= 7u && jh.tokens[0] == 4999u, "JSON continuation wrong (prefix %u, first %u)", jgood, jh.tokens[0]);

    // Through the engine fusion API: a 2-node DSpark tree gets the skeleton chain injected.
    DSparkDraftTree t{};
    t.num_nodes = 2u; t.parents[0] = -1; t.tokens[0] = tail.back();
    t.tokens[1] = 77u; t.parents[1] = 0; t.depths[1] = 1u; t.draft_prob[1] = 0.3f; t.path_prob[1] = 0.3f;
    t.path_prob[0] = 1.0f; t.draft_prob[0] = 1.0f; t.ancestor_mask[0] = 1u; t.ancestor_mask[1] = 3u;
    SamFuseStats fs{};
    sam_grace_fuse_tree(sam, tail.data(), uint32_t(tail.size() - 1u), 12u, 1u, &t, nullptr, &fs);
    uint32_t chain = 0u, cur = 0u;
    for (uint32_t k = 0u; k < 8u; k++) {
        bool found = false;
        for (uint32_t i = cur + 1u; i < t.num_nodes; i++) {
            if (t.parents[i] == int32_t(cur) && t.tokens[i] == full[cut + k]) { cur = i; found = true; break; }
        }
        if (!found) break;
        chain++;
    }
    std::printf("  fuse: sam_nodes_added=%u, renamed chain depth in fused tree=%u\n", fs.sam_nodes_added, chain);
    CHECK(chain >= 6u, "skeleton chain not fused into the draft tree (%u)", chain);
    sam_grace_reset_session(sam);
    SamQueryResult qr2{};
    sam_grace_query(sam, tail.data(), uint32_t(tail.size()), &qr2);
    CHECK(qr2.num_branches == 0u, "SAM reset left session state");
    sam_grace_free(sam);
}

// Long prefills ingest only the last max_tokens slice: one rebuild, same index as the slice alone.
void test_skeleton_long_prefill_slice() {
    std::printf("[TEST] Skeleton SAM: long prefill ingests only the last max_tokens slice\n");
    using kimi::spec_boost::SkeletonHit;
    using kimi::spec_boost::SkeletonSam;
    std::vector<uint32_t> hist;
    for (uint32_t k = 0u; hist.size() < 200000u; k++) code_func(hist, 2000u + (k % 997u), 3000u + (k % 991u));
    SkeletonSam big(8192u, KIMI_VOCAB);
    big.append_batch(hist.data(), uint32_t(hist.size()));
    SkeletonSam ref(8192u, KIMI_VOCAB);
    ref.append_batch(hist.data() + hist.size() - 8192u, 8192u);
    CHECK(big.size() == 8192u && big.rebuilds() == 1u, "long prefill: size=%u rebuilds=%llu",
          big.size(), (unsigned long long)big.rebuilds());
    std::vector<uint32_t> full;
    code_func(full, 2999u, 3999u);
    std::vector<uint32_t> tail(hist.end() - 20, hist.end());
    tail.insert(tail.end(), full.begin(), full.begin() + 21u);
    SkeletonHit h1{}, h2{};
    const bool ok1 = big.query(tail.data(), uint32_t(tail.size()), h1);
    const bool ok2 = ref.query(tail.data(), uint32_t(tail.size()), h2);
    CHECK(ok1 && ok1 == ok2 && std::memcmp(&h1, &h2, sizeof(h1)) == 0, "long prefill differs from tail-slice ingest");
    std::printf("  history=%zu -> kept=%u, rebuilds=%llu, hit=%d chain=%u\n", hist.size(), big.size(),
                (unsigned long long)big.rebuilds(), int(ok1), h1.chain_len);
}

}  // namespace

int main() {
    test_philox_parity_and_positions();
    test_coupled_gumbel_lossless();
    test_residual_rejection_law();
    test_rls_gain_and_reset();
    test_rls_tp6_determinism();
    test_skeleton_code_and_json();
    test_skeleton_long_prefill_slice();
    if (g_fail == 0) {
        std::printf("\nALL WAVE L-2 HOST TESTS PASSED\n");
        return 0;
    }
    std::printf("\n%d WAVE L-2 HOST CHECK(S) FAILED\n", g_fail);
    return 1;
}
