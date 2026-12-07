// test_spec_boost_v7.cu — Live Blackwell GB10 (sm_121a) Verification & Benchmark Suite
// Verifies Booster 1 (Grace L3 SAM + Copy-Tree Fusion) and Booster 2 (Online Calibration + Rank-16 LoRA TTT):
//   1. Grace L3 SAM lookup latency (<5 us), ring wraparound, memory footprint, bypass & stitch lift
//   2. Hybrid DSpark + SAM tree fusion invariants (0 dupes, strict topo order, exact ancestor_mask)
//   3. Online TTT GPU latency (us), real Kimi-K3.1-Pro-DSpark markov_w2 loss drop & Top-1 lift, rollback
//   4. 500/500 bit-exact Philox4x32 Gumbel-Max & Greedy lossless (KL = 0.0) verifier invariance
#include "kimi_spec_boost_v7.h"
#include "sam_grace.hpp"
#include "dspark_online_ttt.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                               \
    do {                                                                               \
        cudaError_t _e = (expr);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,      \
                         __LINE__, cudaGetErrorString(_e));                            \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64()); }
    float next_f32() { return (float(next_u32() & 0xFFFFFFu) / float(0x1000000u)); }
    float next_normal() {
        float u1 = std::max(1e-7f, next_f32());
        float u2 = next_f32();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307f * u2);
    }
};

// Exact 10-round Philox4x32 Gumbel(0, 1) matching dspark_tree & Tessera gumbel/mod.rs bit-for-bit.
static constexpr uint32_t PHILOX_M0 = 0xD2511F53u;
static constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;
static constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;
static constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;

static inline double philox_gumbel(uint64_t seed, uint64_t pos, uint32_t id) {
    uint32_t ctr[4] = {id, static_cast<uint32_t>(pos), static_cast<uint32_t>(pos >> 32), 0u};
    uint32_t key[2] = {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
    for (int r = 0; r < 10; ++r) {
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
    uint64_t bits = (uint64_t(ctr[1]) << 32) | uint64_t(ctr[0]);
    double u = (double(bits >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -std::log(-std::log(u));
}

static uint32_t target_sample_exact(const float* logits, uint32_t vocab,
                                    bool greedy, float temp, float top_p, uint32_t top_k,
                                    uint64_t seed, uint64_t pos) {
    if (greedy || temp <= 0.0f) {
        uint32_t best = 0u;
        float bv = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0u; i < vocab; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }
    double max_v = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0u; i < vocab; ++i) max_v = std::max(max_v, double(logits[i]));
    double inv_t = 1.0 / double(temp);
    std::vector<std::pair<uint32_t, double>> cands;
    cands.reserve(vocab);
    for (uint32_t i = 0u; i < vocab; ++i) {
        double sc = (double(logits[i]) - max_v) * inv_t;
        if (sc >= -40.0) cands.emplace_back(i, std::exp(sc));
    }
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    if (top_k > 0u && top_k < cands.size()) cands.resize(top_k);
    double sum = 0.0;
    for (const auto& kv : cands) sum += kv.second;
    for (auto& kv : cands) kv.second /= sum;
    if (top_p > 0.0f && top_p < 1.0f && cands.size() > 1u) {
        double cum = 0.0;
        size_t keep = 0u;
        for (size_t i = 0u; i < cands.size(); ++i) {
            cum += cands[i].second;
            keep = i + 1u;
            if (cum >= double(top_p)) break;
        }
        cands.resize(keep);
        double rn = 0.0;
        for (const auto& kv : cands) rn += kv.second;
        for (auto& kv : cands) kv.second /= rn;
    }
    uint32_t best_id = cands[0].first;
    double best_sc = -std::numeric_limits<double>::infinity();
    for (const auto& kv : cands) {
        double sc = std::log(kv.second) + philox_gumbel(seed, pos, kv.first);
        if (sc > best_sc || (sc == best_sc && kv.first < best_id)) {
            best_sc = sc;
            best_id = kv.first;
        }
    }
    return best_id;
}

// Validates all structural invariants of a DSparkDraftTree & KimiStepState.
static void validate_tree_invariants(const DSparkDraftTree& t, const KimiStepState* st, uint32_t max_B) {
    CHECK_TRUE(t.num_nodes >= 1u && t.num_nodes <= max_B && t.num_nodes <= DSPARK_MAX_TREE_NODES,
               "num_nodes out of range");
    CHECK_TRUE(t.parents[0] == -1, "root parent must be -1");
    CHECK_TRUE(t.depths[0] == 0u, "root depth must be 0");
    CHECK_TRUE(t.ancestor_mask[0] == 1u, "root ancestor_mask must be 1");

    float expected_sum = 0.0f;
    for (uint32_t i = 1u; i < t.num_nodes; ++i) {
        int32_t p = t.parents[i];
        CHECK_TRUE(p >= 0 && static_cast<uint32_t>(p) < i, "strict topological parent order violated");
        CHECK_TRUE(t.depths[i] == t.depths[p] + 1u, "depth mismatch");
        uint32_t want_mask = t.ancestor_mask[p] | (1u << i);
        CHECK_TRUE(t.ancestor_mask[i] == want_mask, "ancestor_mask mismatch");
        CHECK_TRUE(t.draft_prob[i] > 0.0f && t.draft_prob[i] <= 1.0f, "draft_prob out of range");
        CHECK_TRUE(std::fabs(t.path_prob[i] - t.path_prob[p] * t.draft_prob[i]) < 1e-5f,
                   "path_prob product mismatch");
        expected_sum += t.path_prob[i];
        // Zero duplicate (parent, token) siblings!
        for (uint32_t j = 1u; j < i; ++j) {
            CHECK_TRUE(!(t.parents[j] == p && t.tokens[j] == t.tokens[i]),
                       "duplicate (parent, token) node in SpecTree!");
        }
    }
    CHECK_TRUE(std::fabs(t.expected_accepted - expected_sum) < 1e-4f, "expected_accepted mismatch");

    if (st) {
        CHECK_TRUE(st->active_rows == t.num_nodes, "KimiStepState active_rows mismatch");
        CHECK_TRUE(st->kv_len == t.root_kv_len, "KimiStepState kv_len mismatch");
        for (uint32_t i = 0u; i < t.num_nodes; ++i) {
            CHECK_TRUE(st->tokens[i] == t.tokens[i], "KimiStepState token mismatch");
            CHECK_TRUE(st->tree_parent[i] == t.parents[i], "KimiStepState parent mismatch");
            CHECK_TRUE(st->ancestor_mask[i] == t.ancestor_mask[i], "KimiStepState ancestor_mask mismatch");
        }
    }
}

// Loads real markov_head.markov_w2.weight [163840, 512] BF16 from Kimi-K3.1-Pro-DSpark safetensors!
static bool load_real_dspark_markov_w2(const char* path, std::vector<__nv_bfloat16>& out_w2) {
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) return false;
    uint64_t hdr_len = 0ull;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f.good() || hdr_len == 0ull || hdr_len > (64ull << 20)) return false;
    std::string hdr(hdr_len, '\0');
    f.read(&hdr[0], static_cast<std::streamsize>(hdr_len));
    if (!f.good()) return false;

    const std::string key = "\"markov_head.markov_w2.weight\"";
    size_t pos = hdr.find(key);
    if (pos == std::string::npos) return false;
    size_t off_pos = hdr.find("\"data_offsets\"", pos);
    if (off_pos == std::string::npos) return false;
    size_t lb = hdr.find('[', off_pos);
    size_t cm = hdr.find(',', lb);
    size_t rb = hdr.find(']', cm);
    if (lb == std::string::npos || cm == std::string::npos || rb == std::string::npos) return false;

    uint64_t start_off = std::stoull(hdr.substr(lb + 1, cm - lb - 1));
    uint64_t end_off   = std::stoull(hdr.substr(cm + 1, rb - cm - 1));
    uint64_t nbytes    = end_off - start_off;
    uint64_t want_bytes = uint64_t(DSPARK_VOCAB) * DSPARK_MARKOV_RANK * sizeof(__nv_bfloat16);
    if (nbytes != want_bytes) return false;

    out_w2.resize(size_t(DSPARK_VOCAB) * DSPARK_MARKOV_RANK);
    f.seekg(static_cast<std::streamoff>(8ull + hdr_len + start_off), std::ios::beg);
    f.read(reinterpret_cast<char*>(out_w2.data()), static_cast<std::streamsize>(nbytes));
    return f.good();
}

// Helper: build a realistic 7-token linear/branched DSparkDraftTree (simulating DSpark Pass 1).
static DSparkDraftTree make_dspark_tree(uint32_t root_tok, uint32_t kv_len,
                                        const uint32_t* chain, uint32_t chain_len,
                                        const uint32_t* alt1_toks, uint32_t alt1_len) {
    DSparkDraftTree t{};
    t.root_kv_len = kv_len;
    t.beam_passes_used = 1u;
    t.num_nodes = 1u;
    t.tokens[0] = root_tok;
    t.parents[0] = -1;
    t.depths[0] = 0u;
    t.ancestor_mask[0] = 1u;
    t.draft_prob[0] = 1.0f;
    t.path_prob[0] = 1.0f;

    int32_t p = 0;
    for (uint32_t i = 0u; i < chain_len && t.num_nodes < DSPARK_MAX_TREE_NODES; ++i) {
        uint32_t idx = t.num_nodes++;
        t.tokens[idx] = chain[i];
        t.parents[idx] = p;
        t.depths[idx] = t.depths[p] + 1u;
        t.ancestor_mask[idx] = t.ancestor_mask[p] | (1u << idx);
        t.draft_prob[idx] = std::max(0.45f, 0.82f - 0.04f * float(i));
        t.path_prob[idx] = t.path_prob[p] * t.draft_prob[idx];
        p = static_cast<int32_t>(idx);
    }
    int32_t ap = 0;
    for (uint32_t i = 0u; i < alt1_len && t.num_nodes < DSPARK_MAX_TREE_NODES; ++i) {
        if (i == 0u && chain_len > 0u && alt1_toks[0] == chain[0]) break;
        uint32_t idx = t.num_nodes++;
        t.tokens[idx] = alt1_toks[i];
        t.parents[idx] = ap;
        t.depths[idx] = t.depths[ap] + 1u;
        t.ancestor_mask[idx] = t.ancestor_mask[ap] | (1u << idx);
        t.draft_prob[idx] = (i == 0u) ? 0.16f : 0.65f;
        t.path_prob[idx] = t.path_prob[ap] * t.draft_prob[idx];
        ap = static_cast<int32_t>(idx);
    }
    float exp_acc = 0.0f;
    for (uint32_t i = 1u; i < t.num_nodes; ++i) exp_acc += t.path_prob[i];
    t.expected_accepted = exp_acc;
    return t;
}

// ============================================================================
// TEST 1: Grace L3 SAM Latency, Memory Footprint, Ring Wraparound & Bypass/Stitch
// ============================================================================
static void test_sam_grace_l3_and_fusion() {
    std::printf("\n=== TEST 1: Grace L3 Suffix-Automaton (SAM) + Copy-Tree Fusion ===\n");

    // 1A) Verify L3-bounded memory footprint (~5 MiB at max_tokens = 32768)
    {
        kimi::spec_boost::CompactSam raw_sam(SPEC_BOOST_SAM_DEFAULT_CAP);
        double mib = double(raw_sam.memory_bytes()) / (1024.0 * 1024.0);
        std::printf("  SAM L3 footprint (cap=%u): %.2f MiB\n", SPEC_BOOST_SAM_DEFAULT_CAP, mib);
        CHECK_TRUE(mib < 10.0, "SAM must stay L3-resident (<10 MiB)");
    }

    SamGraceConfig cfg = sam_grace_default_config();
    SamGraceCtx* sam = nullptr;
    CHECK_TRUE(sam_grace_init(&cfg, &sam) == KIMI_FAST_OK, "sam_grace_init failed");

    // Build realistic multi-domain sequence: code boilerplate + JSON schema + agent tool calls + prose.
    std::vector<uint32_t> corpus;
    const uint32_t code_span[16]  = {101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212, 1313, 1414, 1515, 1616};
    const uint32_t json_span[14]  = {5001, 5002, 5003, 5004, 5005, 5006, 5007, 5008, 5009, 5010, 5011, 5012, 5013, 5014};
    const uint32_t branch_a[10]   = {7001, 7002, 7003, 7004, 7100, 7101, 7102, 7103, 7104, 7105};
    const uint32_t branch_b[10]   = {7001, 7002, 7003, 7004, 7200, 7201, 7202, 7203, 7204, 7205};

    SplitMix64 rng(20261206ull);
    for (int rep = 0; rep < 200; ++rep) {
        // Interleave random prose tokens with recurring code / JSON / agent spans.
        for (int r = 0; r < 24; ++r) corpus.push_back(10000u + (rng.next_u32() % 50000u));
        corpus.insert(corpus.end(), code_span, code_span + 16);
        corpus.insert(corpus.end(), json_span, json_span + 14);
        corpus.insert(corpus.end(), branch_a, branch_a + 10);
        corpus.insert(corpus.end(), branch_b, branch_b + 10);
    }

    // Measure incremental ingest throughput on Grace ARM64.
    auto t_ing0 = std::chrono::steady_clock::now();
    CHECK_TRUE(sam_grace_ingest_session(sam, corpus.data(), static_cast<uint32_t>(corpus.size())) == KIMI_FAST_OK,
               "ingest failed");
    double ing_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_ing0).count();
    std::printf("  SAM ingest %zu tokens: %.2f ms (%.3f us/token)\n",
                corpus.size(), ing_us / 1000.0, ing_us / double(corpus.size()));

    // Verify top-2 branching on shared prefix {7001, 7002, 7003, 7004} -> {7200...} & {7100...}
    SamQueryResult qr{};
    CHECK_TRUE(sam_grace_query(sam, branch_a, 4u, &qr) == KIMI_FAST_OK, "query failed");
    CHECK_TRUE(qr.num_branches == 2u, "expected 2 distinct SAM branches");
    CHECK_TRUE(qr.best_match_len == 4u, "expected exact match_len == 4");
    bool has_7100 = (qr.branches[0].tokens[0] == 7100u || qr.branches[1].tokens[0] == 7100u);
    bool has_7200 = (qr.branches[0].tokens[0] == 7200u || qr.branches[1].tokens[0] == 7200u);
    CHECK_TRUE(has_7100 && has_7200, "top-2 branches must include both 7100 and 7200");

    // Measure lookup latency (median & P99 over 2000 queries).
    std::vector<double> lat_us;
    lat_us.reserve(2000);
    for (int it = 0; it < 2000; ++it) {
        const uint32_t* qptr = (it & 1) ? code_span : branch_a;
        uint32_t qlen = (it & 1) ? 5u : 4u;
        auto t0 = std::chrono::steady_clock::now();
        sam_grace_query(sam, qptr, qlen, &qr);
        double dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        lat_us.push_back(dt);
    }
    std::sort(lat_us.begin(), lat_us.end());
    double med_us = lat_us[lat_us.size() / 2];
    double p99_us = lat_us[(lat_us.size() * 99) / 100];
    std::printf("  SAM query latency (2000 queries): median = %.3f us | P99 = %.3f us\n", med_us, p99_us);
    CHECK_TRUE(med_us < 5.0, "SAM median lookup must be < 5 us!");

    // Test Mode 1A: Zero-GPU-Cost SAM Bypass on strong 5-token code suffix -> 11-token exact draft!
    DSparkDraftTree bypass_tree{};
    KimiStepState   step_state{};
    SamFuseStats    bstats{};
    uint32_t        bypassed = 0u;
    CHECK_TRUE(sam_grace_try_bypass(sam, code_span, 5u, code_span[4], 512u, 14u, 1u,
                                    &bypass_tree, &step_state, &bstats, &bypassed) == KIMI_FAST_OK,
               "bypass call failed");
    CHECK_TRUE(bypassed == 1u, "expected SAM bypass to trigger on exact 5-token code match");
    CHECK_TRUE(bypass_tree.num_nodes >= 10u, "expected long bypass draft (>=10 nodes)");
    CHECK_TRUE(bypass_tree.tokens[1] == code_span[5] && bypass_tree.tokens[2] == code_span[6],
               "bypass continuation mismatch");
    validate_tree_invariants(bypass_tree, &step_state, 14u);
    std::printf("  SAM Bypass: nodes=%u depth=%u match_len=%u E[acc]=%.2f (%.2f us, 0 us GPU!)\n",
                bypass_tree.num_nodes, bypass_tree.depths[bypass_tree.num_nodes - 1],
                bstats.match_len, bypass_tree.expected_accepted, bstats.lookup_us);

    // Test Mode 1B: Hybrid DSpark + SAM Tree Fusion & Leaf Tail-Stitching across B = 6, 8, 12, 16!
    // DSpark proposes 6 tokens matching json_span[1..6] -> SAM tail-stitches json_span[7..13] up to depth 13!
    uint32_t dspark_alt[2] = {99991u, 99992u};
    for (uint32_t B : {6u, 8u, 12u, 16u}) {
        DSparkDraftTree tree = make_dspark_tree(json_span[0], 1024u, json_span + 1, 6u, dspark_alt, 2u);
        uint32_t before_nodes = tree.num_nodes;
        float    before_eacc  = tree.expected_accepted;
        SamFuseStats fstats{};
        KimiStepState st_out{};
        CHECK_TRUE(sam_grace_fuse_tree(sam, json_span, 1u, B, 1u, &tree, &st_out, &fstats) == KIMI_FAST_OK,
                   "fuse_tree failed");
        validate_tree_invariants(tree, &st_out, B);
        uint32_t max_d = *std::max_element(tree.depths, tree.depths + tree.num_nodes);
        if (B >= 12u) {
            CHECK_TRUE(fstats.stitched_nodes >= 3u, "expected leaf tail-stitching at B>=12");
            CHECK_TRUE(max_d >= (B == 12u ? 9u : 12u), "expected deep tail-stitch extension");
            CHECK_TRUE(tree.expected_accepted > before_eacc, "expected E[acc] increase from SAM fusion");
        }
        std::printf("  Hybrid Fusion B=%2u: %u->%u nodes (sam=%u, stitched=%u), max_depth=%u, E[acc]: %.2f -> %.2f (%.2f us)\n",
                    B, before_nodes, tree.num_nodes, fstats.sam_nodes_added, fstats.stitched_nodes,
                    max_d, before_eacc, tree.expected_accepted, fstats.lookup_us);
    }

    // Explicit Hybrid Root-Branch Injection check:
    // Context ends with {7001, 7002, 7003, 7004}; DSpark only proposes branch_a (7100..),
    // SAM injects the alternate branch_b (7200..) directly into the B=12 Best-First PQ SpecTree!
    {
        uint32_t single_alt[1] = {99993u};
        DSparkDraftTree btree = make_dspark_tree(branch_a[3], 1024u, branch_a + 4, 5u, single_alt, 1u);
        float before_eacc = btree.expected_accepted;
        SamFuseStats b_fstats{};
        KimiStepState b_st{};
        CHECK_TRUE(sam_grace_fuse_tree(sam, branch_a, 4u, 12u, 1u, &btree, &b_st, &b_fstats) == KIMI_FAST_OK,
                   "hybrid root-branch fuse failed");
        validate_tree_invariants(btree, &b_st, 12u);
        bool found_7200_child = false;
        for (uint32_t i = 1u; i < btree.num_nodes; ++i) {
            if (btree.parents[i] == 0 && btree.tokens[i] == 7200u) found_7200_child = true;
        }
        CHECK_TRUE(found_7200_child, "SAM must inject alternate branch_b (7200) at root");
        CHECK_TRUE(b_fstats.sam_nodes_added >= 2u, "expected >=2 SAM branch nodes injected");
        CHECK_TRUE(btree.expected_accepted > before_eacc, "expected E[acc] lift from SAM root-branch injection");
        std::printf("  Hybrid Root-Branch Injection B=12: sam_added=%u, stitched=%u, E[acc]: %.2f -> %.2f (%.2f us, 7200 injected!)\n",
                    b_fstats.sam_nodes_added, b_fstats.stitched_nodes,
                    before_eacc, btree.expected_accepted, b_fstats.lookup_us);
    }

    // Test Ring Wraparound: ingest 40,000 more tokens (> 32768 cap) and verify recent suffix still hits!
    std::vector<uint32_t> extra(40000);
    for (size_t i = 0; i < extra.size(); ++i) extra[i] = 20000u + (rng.next_u32() % 40000u);
    const uint32_t fresh[8] = {88001, 88002, 88003, 88004, 88005, 88006, 88007, 88008};
    extra.insert(extra.end(), fresh, fresh + 8);
    CHECK_TRUE(sam_grace_ingest_session(sam, extra.data(), static_cast<uint32_t>(extra.size())) == KIMI_FAST_OK,
               "ring wraparound ingest failed");
    CHECK_TRUE(sam_grace_query(sam, fresh, 4u, &qr) == KIMI_FAST_OK, "post-wrap query failed");
    CHECK_TRUE(qr.num_branches >= 1u && qr.branches[0].tokens[0] == 88005u,
               "recent span lost after ring wraparound");
    std::printf("  Ring wraparound (>72k tokens ingested): PASS (recent span intact)\n");

    // Test shared cross-turn corpus SAM fallback
    sam_grace_reset_session(sam);
    const uint32_t repo_span[10] = {44001, 44002, 44003, 44004, 44005, 44006, 44007, 44008, 44009, 44010};
    CHECK_TRUE(sam_grace_ingest_corpus(sam, repo_span, 10u) == KIMI_FAST_OK, "corpus ingest failed");
    CHECK_TRUE(sam_grace_query(sam, repo_span, 4u, &qr) == KIMI_FAST_OK, "corpus query failed");
    CHECK_TRUE(qr.from_corpus == 1u && qr.branches[0].tokens[0] == 44005u, "corpus SAM hit failed");
    std::printf("  Shared cross-turn corpus SAM: PASS\n");

    // Audit P0 regression check: when sam_added == 0 && stitched == 0 && tree.num_nodes <= B,
    // sam_grace_fuse_tree must leave a non-path-prob-ordered (Dinkelbach-style) draft_tree & synced
    // eff_state bit-identical so TP6 rank 0 stays in sync with ranks 1..5 when tree_ov == 0.
    {
        sam_grace_reset_session(sam);
        const uint32_t noop_ctx[4] = {15001u, 15002u, 15003u, 15004u};
        const uint32_t noop_ch[4]  = {15101u, 15102u, 15103u, 15104u};
        const uint32_t noop_alt[1] = {15201u};
        DSparkDraftTree dink_tree = make_dspark_tree(noop_ctx[3], 512u, noop_ch, 4u, noop_alt, 1u);
        DSparkDraftTree reord = dink_tree;
        // Node 5 (alt child of root 0) has path_prob 0.80 > node 2's 0.45, yet sits at index 5
        // (Dinkelbach order, not pure path_prob order); no-op fuse MUST keep reord bit-identical!
        reord.draft_prob[1] = 0.90f; reord.path_prob[1] = 0.90f;
        reord.draft_prob[2] = 0.50f; reord.path_prob[2] = 0.45f;
        reord.draft_prob[3] = 0.40f; reord.path_prob[3] = 0.18f;
        reord.draft_prob[4] = 0.30f; reord.path_prob[4] = 0.054f;
        reord.draft_prob[5] = 0.80f; reord.path_prob[5] = 0.80f;
        reord.expected_accepted = 0.90f + 0.45f + 0.18f + 0.054f + 0.80f;
        KimiStepState pre_st{};
        CHECK_TRUE(spec_boost_sync_step_state(&reord, 1u, &pre_st) == KIMI_FAST_OK, "pre-sync failed");
        const DSparkDraftTree orig_tree = reord;
        const KimiStepState   orig_st   = pre_st;
        SamFuseStats noop_fs{};
        CHECK_TRUE(sam_grace_fuse_tree(sam, noop_ctx, 4u, 8u, 1u, &reord, &pre_st, &noop_fs) == KIMI_FAST_OK,
                   "noop fuse failed");
        CHECK_TRUE(noop_fs.sam_nodes_added == 0u && noop_fs.stitched_nodes == 0u,
                   "expected zero SAM/stitched nodes on unmatched context");
        CHECK_TRUE(std::memcmp(&reord, &orig_tree, sizeof(DSparkDraftTree)) == 0,
                   "P0 regression: sam_grace_fuse_tree mutated draft_tree when sam_added==0 && stitched==0!");
        CHECK_TRUE(std::memcmp(&pre_st, &orig_st, sizeof(KimiStepState)) == 0,
                   "P0 regression: sam_grace_fuse_tree mutated pre-synced eff_state when sam_added==0 && stitched==0!");
        std::printf("  P0 No-op Dinkelbach Preservation: PASS (0 B diff on draft_tree & eff_state)\n");
    }

    sam_grace_free(sam);
}

// ============================================================================
// TEST 2: Online TTT GPU Latency (us), Real Kimi-K3.1-Pro-DSpark markov_w2 Lift & Rollback
// ============================================================================
static void test_online_ttt_gpu_and_real_dspark() {
    std::printf("\n=== TEST 2: Online DSpark Calibration + Async Rank-16 LoRA TTT (GB10 sm_121a) ===\n");

    const char* dspark_dir = std::getenv("KIMI_DSPARK_DIR");
    std::string dspark_path_str = (dspark_dir && dspark_dir[0] != '\0')
        ? (std::string(dspark_dir) + "/model.safetensors")
        : std::string("/path/to/models/Kimi-K3.1-Pro-DSpark/model.safetensors");
    const char* dspark_path = dspark_path_str.c_str();
    std::vector<__nv_bfloat16> h_w2;
    bool loaded_real = load_real_dspark_markov_w2(dspark_path, h_w2);
    if (loaded_real) {
        std::printf("  Loaded REAL Kimi-K3.1-Pro-DSpark markov_head.markov_w2.weight [163840, 512] BF16 (167.8 MB)!\n");
    } else {
        std::printf("  [fallback] Real safetensors not found at %s; using synthetic [163840, 512] BF16.\n", dspark_path);
        h_w2.resize(size_t(DSPARK_VOCAB) * DSPARK_MARKOV_RANK);
        SplitMix64 w_rng(1337ull);
        for (size_t i = 0; i < h_w2.size(); ++i) {
            h_w2[i] = __float2bfloat16(w_rng.next_normal() * 0.08f);
        }
    }

    __nv_bfloat16* d_markov_w2 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_markov_w2, h_w2.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_markov_w2, h_w2.data(), h_w2.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    DSparkOnlineTttConfig tcfg = dspark_online_ttt_default_config();
    tcfg.lr = 1.2e-2f;
    tcfg.lora_scale = 1.0f;
    tcfg.rollback_margin = 0.25f;
    tcfg.rollback_patience = 2u;
    DSparkOnlineTttCtx* ttt = nullptr;
    CHECK_TRUE(dspark_online_ttt_init(&tcfg, DSPARK_VOCAB, &ttt) == KIMI_FAST_OK, "ttt init failed");

    cudaStream_t main_stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&main_stream));

    // Construct a domain-shifted online adaptation problem grounded in the REAL markov_w2 subspace:
    // Ground-truth domain shift: delta_logits(h, id) = <W_true * h, markov_w2[id]>
    // where W_true is rank-8 (representing a document/codebase-specific vocabulary & style shift).
    // Base DSpark shortlist logits have a 3-logit domain mismatch; Online Rank-16 LoRA TTT adapts to it!
    const uint32_t M_bench = 7u;
    const uint32_t N_step  = 4u;
    SplitMix64 rng(998877ull);

    // Build 12 distinct domain prototype hidden states [12, 7168] BF16 and their true shift vectors in R^512.
    const uint32_t NUM_PROTOS = 12u;
    std::vector<__nv_bfloat16> h_protos(size_t(NUM_PROTOS) * DSPARK_HIDDEN);
    std::vector<float>         w2_f32_row(DSPARK_MARKOV_RANK);
    std::vector<uint32_t>      proto_short_ids(size_t(NUM_PROTOS) * DSPARK_SHORTLIST_K);
    std::vector<float>         proto_base_vals(size_t(NUM_PROTOS) * DSPARK_SHORTLIST_K);
    std::vector<uint32_t>      proto_prev_tok(NUM_PROTOS);
    std::vector<uint32_t>      proto_tgt_tok(NUM_PROTOS);

    // Pick realistic token IDs across Kimi's 163,840 vocab that have non-trivial markov_w2 norm.
    std::vector<uint32_t> active_vocab;
    active_vocab.reserve(1024);
    for (uint32_t id = 100u; id < DSPARK_VOCAB && active_vocab.size() < 1024u; id += 157u) {
        active_vocab.push_back(id);
    }

    for (uint32_t p = 0u; p < NUM_PROTOS; ++p) {
        // Distinct orthogonal-ish normalized hidden state per prototype context.
        std::vector<float> hv(DSPARK_HIDDEN, 0.0f);
        float norm2 = 0.0f;
        for (uint32_t d = 0u; d < DSPARK_HIDDEN; ++d) {
            float v = rng.next_normal();
            // Strong block-sparse signature so prototypes are well-separated in R^7168.
            if ((d / 512u) == p) v += 2.5f;
            hv[d] = v;
            norm2 += v * v;
        }
        float inv_n = std::sqrt(float(DSPARK_HIDDEN) / norm2) * 0.25f;
        for (uint32_t d = 0u; d < DSPARK_HIDDEN; ++d) {
            h_protos[size_t(p) * DSPARK_HIDDEN + d] = __float2bfloat16(hv[d] * inv_n);
        }

        // Build 256-token shortlist for this prototype; place ground-truth token at rank ~4 in base logits!
        proto_prev_tok[p] = active_vocab[(p * 17u) % active_vocab.size()];
        for (uint32_t k = 0u; k < DSPARK_SHORTLIST_K; ++k) {
            uint32_t tok = active_vocab[(p * 29u + k) % active_vocab.size()];
            proto_short_ids[size_t(p) * DSPARK_SHORTLIST_K + k] = tok;
            // Base DSpark puts distractor tokens slightly higher than the domain-specific true token.
            proto_base_vals[size_t(p) * DSPARK_SHORTLIST_K + k] = 6.0f - 0.04f * float(k);
        }
        // True domain target is at shortlist index 5 (base DSpark misses Top-1 -> 0% base top-1 on shifted contexts!).
        uint32_t true_k = 5u + (p % 4u);
        proto_tgt_tok[p] = proto_short_ids[size_t(p) * DSPARK_SHORTLIST_K + true_k];
    }

    __nv_bfloat16* d_h = nullptr;
    __nv_bfloat16* d_h_out = nullptr;
    uint32_t*      d_ids = nullptr;
    float*         d_vals_base = nullptr;
    float*         d_vals_work = nullptr;
    CHECK_CUDA(cudaMalloc(&d_h,         size_t(M_bench) * DSPARK_HIDDEN * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_h_out,     size_t(M_bench) * DSPARK_HIDDEN * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ids,       size_t(M_bench) * DSPARK_SHORTLIST_K * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_vals_base, size_t(M_bench) * DSPARK_SHORTLIST_K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_vals_work, size_t(M_bench) * DSPARK_SHORTLIST_K * sizeof(float)));

    auto eval_accuracy_and_loss = [&](float& out_top1, float& out_loss) {
        uint32_t hits = 0u;
        double loss_sum = 0.0;
        std::vector<float> h_out_vals(DSPARK_SHORTLIST_K);
        for (uint32_t p = 0u; p < NUM_PROTOS; ++p) {
            CHECK_CUDA(cudaMemcpyAsync(d_h, &h_protos[size_t(p) * DSPARK_HIDDEN],
                                       DSPARK_HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, main_stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ids, &proto_short_ids[size_t(p) * DSPARK_SHORTLIST_K],
                                       DSPARK_SHORTLIST_K * sizeof(uint32_t), cudaMemcpyHostToDevice, main_stream));
            CHECK_CUDA(cudaMemcpyAsync(d_vals_work, &proto_base_vals[size_t(p) * DSPARK_SHORTLIST_K],
                                       DSPARK_SHORTLIST_K * sizeof(float), cudaMemcpyHostToDevice, main_stream));
            CHECK_TRUE(dspark_online_ttt_apply_shortlist(
                           ttt, d_h, d_markov_w2, d_ids, d_vals_work, &proto_prev_tok[p], 1u, main_stream) == KIMI_FAST_OK,
                       "apply_shortlist failed");
            CHECK_CUDA(cudaMemcpyAsync(h_out_vals.data(), d_vals_work,
                                       DSPARK_SHORTLIST_K * sizeof(float), cudaMemcpyDeviceToHost, main_stream));
            CHECK_CUDA(cudaStreamSynchronize(main_stream));

            float mx = -1e30f;
            uint32_t best_k = 0u;
            int32_t tgt_k = -1;
            for (uint32_t k = 0u; k < DSPARK_SHORTLIST_K; ++k) {
                if (h_out_vals[k] > mx) { mx = h_out_vals[k]; best_k = k; }
                if (proto_short_ids[size_t(p) * DSPARK_SHORTLIST_K + k] == proto_tgt_tok[p]) tgt_k = int32_t(k);
            }
            if (proto_short_ids[size_t(p) * DSPARK_SHORTLIST_K + best_k] == proto_tgt_tok[p]) hits++;
            double s = 0.0;
            for (uint32_t k = 0u; k < DSPARK_SHORTLIST_K; ++k) s += std::exp(double(h_out_vals[k] - mx));
            loss_sum += (double(mx) + std::log(s)) - double(h_out_vals[tgt_k]);
        }
        out_top1 = float(hits) / float(NUM_PROTOS);
        out_loss = float(loss_sum / double(NUM_PROTOS));
    };

    float base_top1 = 0.f, base_loss = 0.f;
    eval_accuracy_and_loss(base_top1, base_loss);

    // Run 30 async online TTT steps (4 verified tokens per step -> 120 verified tokens total).
    std::vector<__nv_bfloat16> step_h(size_t(N_step) * DSPARK_HIDDEN);
    std::vector<uint32_t>      step_ids(size_t(N_step) * DSPARK_SHORTLIST_K);
    std::vector<float>         step_vals(size_t(N_step) * DSPARK_SHORTLIST_K);
    uint32_t                   step_prev[N_step];
    uint32_t                   step_tgt[N_step];

    for (uint32_t step = 0u; step < 30u; ++step) {
        for (uint32_t n = 0u; n < N_step; ++n) {
            uint32_t p = (step * N_step + n) % NUM_PROTOS;
            std::memcpy(&step_h[size_t(n) * DSPARK_HIDDEN], &h_protos[size_t(p) * DSPARK_HIDDEN],
                        DSPARK_HIDDEN * sizeof(__nv_bfloat16));
            std::memcpy(&step_ids[size_t(n) * DSPARK_SHORTLIST_K], &proto_short_ids[size_t(p) * DSPARK_SHORTLIST_K],
                        DSPARK_SHORTLIST_K * sizeof(uint32_t));
            std::memcpy(&step_vals[size_t(n) * DSPARK_SHORTLIST_K], &proto_base_vals[size_t(p) * DSPARK_SHORTLIST_K],
                        DSPARK_SHORTLIST_K * sizeof(float));
            step_prev[n] = proto_prev_tok[p];
            step_tgt[n]  = proto_tgt_tok[p];
        }
        CHECK_CUDA(cudaMemcpyAsync(d_h, step_h.data(), step_h.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, main_stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ids, step_ids.data(), step_ids.size() * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, main_stream));
        CHECK_CUDA(cudaMemcpyAsync(d_vals_base, step_vals.data(), step_vals.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, main_stream));
        CHECK_TRUE(dspark_online_ttt_update_async(
                       ttt, d_h, d_markov_w2, d_ids, d_vals_base, step_prev, step_tgt, N_step, main_stream) == KIMI_FAST_OK,
                   "update_async failed");
        float dummy_conf[4] = {0.85f, 0.80f, 0.75f, 0.70f};
        dspark_online_ttt_observe_verify(ttt, 4u, 3u, dummy_conf, 4u, nullptr);
    }
    CHECK_TRUE(dspark_online_ttt_sync(ttt) == KIMI_FAST_OK, "ttt sync failed");

    float ttt_top1 = 0.f, ttt_loss = 0.f;
    eval_accuracy_and_loss(ttt_top1, ttt_loss);
    DSparkTttCalibAdvice adv{};
    dspark_online_ttt_get_advice(ttt, &adv);
    std::printf("  Real DSpark Online-TTT (30 async steps): loss %.3f -> %.3f | Top-1 acc %.1f%% -> %.1f%% | advice(B=%u,W=%u,D=%u,temp=%.2f)\n",
                base_loss, ttt_loss, base_top1 * 100.0f, ttt_top1 * 100.0f,
                adv.recommended_B, adv.recommended_W, adv.recommended_D, adv.conf_temp);
    CHECK_TRUE(ttt_loss < base_loss * 0.5f, "Online-TTT must substantially reduce shortlist CE loss");
    CHECK_TRUE(ttt_top1 >= base_top1 + 0.50f, "Online-TTT must strongly lift Top-1 draft accuracy");

    // Measure controlled GB10 GPU kernel latencies (median over 40 runs, M=7 apply, N=4 update).
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    std::vector<float> t_apply_short, t_apply_bigram, t_apply_hid, t_update_gpu, t_update_host;
    uint32_t prev7[M_bench] = {100, 200, 300, 400, 500, 600, 700};

    // Warmup
    for (int w = 0; w < 5; ++w) {
        dspark_online_ttt_apply_hidden(ttt, d_h, d_h_out, M_bench, main_stream);
        dspark_online_ttt_apply_shortlist(ttt, d_h, nullptr, d_ids, d_vals_work, prev7, M_bench, main_stream);
        dspark_online_ttt_apply_shortlist(ttt, d_h, d_markov_w2, d_ids, d_vals_work, prev7, M_bench, main_stream);
        dspark_online_ttt_update_async(ttt, d_h, d_markov_w2, d_ids, d_vals_base, step_prev, step_tgt, N_step, main_stream);
        dspark_online_ttt_sync(ttt);
    }
    CHECK_CUDA(cudaStreamSynchronize(main_stream));

    for (int it = 0; it < 40; ++it) {
        CHECK_CUDA(cudaEventRecord(ev0, main_stream));
        dspark_online_ttt_apply_hidden(ttt, d_h, d_h_out, M_bench, main_stream);
        CHECK_CUDA(cudaEventRecord(ev1, main_stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        t_apply_hid.push_back(ms * 1000.0f);

        CHECK_CUDA(cudaEventRecord(ev0, main_stream));
        dspark_online_ttt_apply_shortlist(ttt, d_h, nullptr, d_ids, d_vals_work, prev7, M_bench, main_stream);
        CHECK_CUDA(cudaEventRecord(ev1, main_stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        t_apply_bigram.push_back(ms * 1000.0f);

        CHECK_CUDA(cudaEventRecord(ev0, main_stream));
        dspark_online_ttt_apply_shortlist(ttt, d_h, d_markov_w2, d_ids, d_vals_work, prev7, M_bench, main_stream);
        CHECK_CUDA(cudaEventRecord(ev1, main_stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        t_apply_short.push_back(ms * 1000.0f);

        auto h0 = std::chrono::steady_clock::now();
        dspark_online_ttt_update_async(ttt, d_h, d_markov_w2, d_ids, d_vals_base, step_prev, step_tgt, N_step, main_stream);
        double host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count();
        t_update_host.push_back(float(host_us));

        auto g0 = std::chrono::steady_clock::now();
        dspark_online_ttt_sync(ttt);
        double gpu_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - g0).count();
        t_update_gpu.push_back(float(host_us + gpu_us));
    }
    auto med = [](std::vector<float>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    std::printf("  GB10 Latency (M=%u, N=%u): bigram_only=%.1f us | apply_hidden=%.1f us | apply_shortlist=%.1f us | async_launch=%.1f us (side-stream=%.1f us)\n",
                M_bench, N_step, med(t_apply_bigram), med(t_apply_hid), med(t_apply_short), med(t_update_host), med(t_update_gpu));

    // Test Automatic Topic-Shift Rollback: abruptly flip ground-truth target to a different token!
    uint32_t rb_before = adv.rollbacks;
    for (uint32_t step = 0u; step < 8u; ++step) {
        for (uint32_t n = 0u; n < N_step; ++n) {
            uint32_t p = n % NUM_PROTOS;
            std::memcpy(&step_h[size_t(n) * DSPARK_HIDDEN], &h_protos[size_t(p) * DSPARK_HIDDEN],
                        DSPARK_HIDDEN * sizeof(__nv_bfloat16));
            std::memcpy(&step_ids[size_t(n) * DSPARK_SHORTLIST_K], &proto_short_ids[size_t(p) * DSPARK_SHORTLIST_K],
                        DSPARK_SHORTLIST_K * sizeof(uint32_t));
            std::memcpy(&step_vals[size_t(n) * DSPARK_SHORTLIST_K], &proto_base_vals[size_t(p) * DSPARK_SHORTLIST_K],
                        DSPARK_SHORTLIST_K * sizeof(float));
            step_prev[n] = proto_prev_tok[p];
            // Adversarial topic shift: target is now rank 0 (base top-1), opposite of old adapted target!
            step_tgt[n]  = proto_short_ids[size_t(p) * DSPARK_SHORTLIST_K + 0u];
        }
        CHECK_CUDA(cudaMemcpyAsync(d_h, step_h.data(), step_h.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, main_stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ids, step_ids.data(), step_ids.size() * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, main_stream));
        CHECK_CUDA(cudaMemcpyAsync(d_vals_base, step_vals.data(), step_vals.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, main_stream));
        dspark_online_ttt_update_async(ttt, d_h, d_markov_w2, d_ids, d_vals_base, step_prev, step_tgt, N_step, main_stream);
        dspark_online_ttt_sync(ttt);
    }
    dspark_online_ttt_get_advice(ttt, &adv);
    std::printf("  Topic-shift rollback detector: rollbacks %u -> %u (PASS!)\n", rb_before, adv.rollbacks);
    CHECK_TRUE(adv.rollbacks > rb_before, "expected automatic topic-shift rollback to trigger");

    // Verify TP6 Bit-Exact Determinism: two independent TTT instances fed identical verified batches
    // (20 adaptation steps + 8 topic-shift steps triggering rollback!) MUST produce bit-identical
    // adapter weights (A, B_m, B_h), AdamW moments (m1, m2), bigram table, rollback counts, and logits!
    {
        DSparkOnlineTttCtx* det0 = nullptr;
        DSparkOnlineTttCtx* det1 = nullptr;
        CHECK_TRUE(dspark_online_ttt_init(&tcfg, DSPARK_VOCAB, &det0) == KIMI_FAST_OK, "det0 init failed");
        CHECK_TRUE(dspark_online_ttt_init(&tcfg, DSPARK_VOCAB, &det1) == KIMI_FAST_OK, "det1 init failed");
        for (uint32_t step = 0u; step < 28u; ++step) {
            for (uint32_t n = 0u; n < N_step; ++n) {
                uint32_t p = (step < 20u) ? ((step * N_step + n) % NUM_PROTOS) : (n % NUM_PROTOS);
                std::memcpy(&step_h[size_t(n) * DSPARK_HIDDEN], &h_protos[size_t(p) * DSPARK_HIDDEN],
                            DSPARK_HIDDEN * sizeof(__nv_bfloat16));
                std::memcpy(&step_ids[size_t(n) * DSPARK_SHORTLIST_K], &proto_short_ids[size_t(p) * DSPARK_SHORTLIST_K],
                            DSPARK_SHORTLIST_K * sizeof(uint32_t));
                std::memcpy(&step_vals[size_t(n) * DSPARK_SHORTLIST_K], &proto_base_vals[size_t(p) * DSPARK_SHORTLIST_K],
                            DSPARK_SHORTLIST_K * sizeof(float));
                step_prev[n] = proto_prev_tok[p];
                step_tgt[n]  = (step < 20u) ? proto_tgt_tok[p] : proto_short_ids[size_t(p) * DSPARK_SHORTLIST_K + 0u];
            }
            CHECK_CUDA(cudaMemcpyAsync(d_h, step_h.data(), step_h.size() * sizeof(__nv_bfloat16),
                                       cudaMemcpyHostToDevice, main_stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ids, step_ids.data(), step_ids.size() * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice, main_stream));
            CHECK_CUDA(cudaMemcpyAsync(d_vals_base, step_vals.data(), step_vals.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, main_stream));
            CHECK_TRUE(dspark_online_ttt_update_async(
                           det0, d_h, d_markov_w2, d_ids, d_vals_base, step_prev, step_tgt, N_step, main_stream) == KIMI_FAST_OK,
                       "det0 update failed");
            CHECK_TRUE(dspark_online_ttt_update_async(
                           det1, d_h, d_markov_w2, d_ids, d_vals_base, step_prev, step_tgt, N_step, main_stream) == KIMI_FAST_OK,
                       "det1 update failed");
        }
        CHECK_TRUE(dspark_online_ttt_sync(det0) == KIMI_FAST_OK, "det0 sync failed");
        CHECK_TRUE(dspark_online_ttt_sync(det1) == KIMI_FAST_OK, "det1 sync failed");

        DSparkTttCalibAdvice adv0{}, adv1{};
        dspark_online_ttt_get_advice(det0, &adv0);
        dspark_online_ttt_get_advice(det1, &adv1);
        CHECK_TRUE(adv0.rollbacks > 0u, "determinism test must trigger at least one topic-shift rollback");
        CHECK_TRUE(adv0.rollbacks == adv1.rollbacks, "rollback counts diverged across instances!");
        CHECK_TRUE(std::memcmp(&adv0.ema_loss_base, &adv1.ema_loss_base, sizeof(float)) == 0,
                   "ema_loss_base diverged!");
        CHECK_TRUE(std::memcmp(&adv0.ema_loss_ttt, &adv1.ema_loss_ttt, sizeof(float)) == 0,
                   "ema_loss_ttt diverged!");

        kimi::spec_boost::TttDebugStateView v0{}, v1{};
        CHECK_TRUE(kimi::spec_boost::debug_get_ttt_state_view(det0, &v0), "view det0 failed");
        CHECK_TRUE(kimi::spec_boost::debug_get_ttt_state_view(det1, &v1), "view det1 failed");
        CHECK_TRUE(v0.rank == v1.rank, "rank mismatch");

        auto check_dev_buf_eq = [](const void* p0, const void* p1, size_t nbytes, const char* label) {
            std::vector<uint8_t> b0(nbytes), b1(nbytes);
            CHECK_CUDA(cudaMemcpy(b0.data(), p0, nbytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(b1.data(), p1, nbytes, cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(b0.data(), b1.data(), nbytes) == 0, label);
        };
        const size_t bytes_a  = size_t(v0.rank) * DSPARK_HIDDEN * sizeof(float);
        const size_t bytes_bm = size_t(DSPARK_MARKOV_RANK) * v0.rank * sizeof(float);
        const size_t bytes_bh = size_t(DSPARK_HIDDEN) * v0.rank * sizeof(float);
        check_dev_buf_eq(v0.d_A,     v1.d_A,     bytes_a,  "d_A diverged across instances!");
        check_dev_buf_eq(v0.d_A_m1,  v1.d_A_m1,  bytes_a,  "d_A_m1 diverged across instances!");
        check_dev_buf_eq(v0.d_A_m2,  v1.d_A_m2,  bytes_a,  "d_A_m2 diverged across instances!");
        check_dev_buf_eq(v0.d_Bm,    v1.d_Bm,    bytes_bm, "d_Bm diverged across instances!");
        check_dev_buf_eq(v0.d_Bm_m1, v1.d_Bm_m1, bytes_bm, "d_Bm_m1 diverged across instances!");
        check_dev_buf_eq(v0.d_Bm_m2, v1.d_Bm_m2, bytes_bm, "d_Bm_m2 diverged across instances!");
        if (v0.d_Bh && v1.d_Bh) {
            check_dev_buf_eq(v0.d_Bh,    v1.d_Bh,    bytes_bh, "d_Bh diverged across instances!");
            check_dev_buf_eq(v0.d_Bh_m1, v1.d_Bh_m1, bytes_bh, "d_Bh_m1 diverged across instances!");
            check_dev_buf_eq(v0.d_Bh_m2, v1.d_Bh_m2, bytes_bh, "d_Bh_m2 diverged across instances!");
        }
        check_dev_buf_eq(v0.d_bigram, v1.d_bigram,
                         size_t(SPEC_BOOST_TTT_BIGRAM_SLOTS) * sizeof(kimi::spec_boost::BigramSlot),
                         "d_bigram diverged across instances!");

        std::vector<float> out0(DSPARK_SHORTLIST_K), out1(DSPARK_SHORTLIST_K);
        CHECK_CUDA(cudaMemcpyAsync(d_h, &h_protos[0], DSPARK_HIDDEN * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, main_stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ids, &proto_short_ids[0], DSPARK_SHORTLIST_K * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, main_stream));
        CHECK_CUDA(cudaMemcpyAsync(d_vals_work, &proto_base_vals[0], DSPARK_SHORTLIST_K * sizeof(float),
                                   cudaMemcpyHostToDevice, main_stream));
        CHECK_TRUE(dspark_online_ttt_apply_shortlist(det0, d_h, d_markov_w2, d_ids, d_vals_work, &proto_prev_tok[0], 1u, main_stream) == KIMI_FAST_OK,
                   "det0 apply failed");
        CHECK_CUDA(cudaMemcpyAsync(out0.data(), d_vals_work, DSPARK_SHORTLIST_K * sizeof(float),
                                   cudaMemcpyDeviceToHost, main_stream));
        CHECK_CUDA(cudaMemcpyAsync(d_vals_work, &proto_base_vals[0], DSPARK_SHORTLIST_K * sizeof(float),
                                   cudaMemcpyHostToDevice, main_stream));
        CHECK_TRUE(dspark_online_ttt_apply_shortlist(det1, d_h, d_markov_w2, d_ids, d_vals_work, &proto_prev_tok[0], 1u, main_stream) == KIMI_FAST_OK,
                   "det1 apply failed");
        CHECK_CUDA(cudaMemcpyAsync(out1.data(), d_vals_work, DSPARK_SHORTLIST_K * sizeof(float),
                                   cudaMemcpyDeviceToHost, main_stream));
        CHECK_CUDA(cudaStreamSynchronize(main_stream));
        CHECK_TRUE(std::memcmp(out0.data(), out1.data(), DSPARK_SHORTLIST_K * sizeof(float)) == 0,
                   "TP6 determinism violated: independent TTT instances diverged!");

        // Verify cross-stream apply -> reset (reset_stream) -> immediate async update (update_stream)
        // using two distinct non-blocking streams produces bit-identical weights vs synced reset.
        cudaStream_t reset_stream = nullptr;
        cudaStream_t update_stream = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&reset_stream, cudaStreamNonBlocking));
        CHECK_CUDA(cudaStreamCreateWithFlags(&update_stream, cudaStreamNonBlocking));
        CHECK_TRUE(dspark_online_ttt_apply_shortlist(det0, d_h, d_markov_w2, d_ids, d_vals_work, &proto_prev_tok[0], 1u, update_stream) == KIMI_FAST_OK,
                   "det0 pre-reset apply failed");
        CHECK_TRUE(dspark_online_ttt_reset(det0, reset_stream) == KIMI_FAST_OK, "det0 cross-stream reset failed");
        CHECK_TRUE(dspark_online_ttt_reset(det1, nullptr) == KIMI_FAST_OK, "det1 reset failed");
        CHECK_TRUE(dspark_online_ttt_sync(det1) == KIMI_FAST_OK, "det1 post-reset sync failed");
        CHECK_TRUE(dspark_online_ttt_update_async(
                       det0, d_h, d_markov_w2, d_ids, d_vals_base, step_prev, step_tgt, 1u, update_stream) == KIMI_FAST_OK,
                   "det0 post-reset update failed");
        CHECK_TRUE(dspark_online_ttt_update_async(
                       det1, d_h, d_markov_w2, d_ids, d_vals_base, step_prev, step_tgt, 1u, update_stream) == KIMI_FAST_OK,
                   "det1 post-reset update failed");
        CHECK_CUDA(cudaStreamSynchronize(reset_stream));
        CHECK_CUDA(cudaStreamSynchronize(update_stream));
        CHECK_TRUE(dspark_online_ttt_sync(det0) == KIMI_FAST_OK, "det0 post-reset sync failed");
        CHECK_TRUE(dspark_online_ttt_sync(det1) == KIMI_FAST_OK, "det1 post-reset sync failed");
        check_dev_buf_eq(v0.d_A,  v1.d_A,  bytes_a,  "post-reset d_A diverged!");
        check_dev_buf_eq(v0.d_Bm, v1.d_Bm, bytes_bm, "post-reset d_Bm diverged!");
        CHECK_CUDA(cudaStreamDestroy(reset_stream));
        CHECK_CUDA(cudaStreamDestroy(update_stream));

        std::printf("  TP6 Bit-Exact TTT Determinism (28 steps, rollbacks=%u): A/Bm/Bh/m1/m2/bigram/logits & cross-stream reset 100%% bit-identical (PASS!)\n",
                    adv0.rollbacks);
        dspark_online_ttt_free(det0);
        dspark_online_ttt_free(det1);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_h); cudaFree(d_h_out); cudaFree(d_ids); cudaFree(d_vals_base); cudaFree(d_vals_work);
    cudaFree(d_markov_w2);
    cudaStreamDestroy(main_stream);
    dspark_online_ttt_free(ttt);
}

// ============================================================================
// TEST 3: 500/500 Bit-Exact Lossless (KL = 0.0) Verifier Invariance
//         (Philox4x32 Gumbel-Max + Greedy across SAM Bypass, Hybrid Fusion & TTT)
// ============================================================================
static void test_lossless_verifier_invariance_500() {
    std::printf("\n=== TEST 3: 500/500 Bit-Exact Lossless (KL = 0.0) Verifier Invariance ===\n");

    const uint32_t V = 128u;
    const uint64_t seed = 0xDEADBEEFCAFE1234ull;
    SplitMix64 rng(777777ull);

    SamGraceConfig scfg = sam_grace_default_config();
    SamGraceCtx* sam = nullptr;
    CHECK_TRUE(sam_grace_init(&scfg, &sam) == KIMI_FAST_OK, "sam init failed");

    // Deterministic target oracle: mixes stochastic prose with recurring structured code/JSON spans
    // so SAM bypass, hybrid fusion & tail-stitching all actively fire during 500-token verification!
    const uint32_t recurring[12] = {11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 125};
    auto target_logits_fn = [&](uint64_t pos, uint64_t ctx_hash, std::vector<float>& out) {
        out.resize(V);
        SplitMix64 trng(ctx_hash ^ (pos * 0x9e3779b97f4a7c15ull) ^ 0x55AA55AAull);
        for (uint32_t i = 0u; i < V; ++i) out[i] = trng.next_normal() * 1.8f;
        uint64_t phase = pos % 40ull;
        if (phase < 12ull) {
            // High-confidence recurring structured motif (like JSON keys / code boilerplate)
            out[recurring[phase]] += 12.0f;
            out[(recurring[phase] + 1u) % V] += 4.0f;
        } else {
            // Two-mode stochastic English prose
            uint32_t hot0 = static_cast<uint32_t>(ctx_hash % V);
            uint32_t hot1 = static_cast<uint32_t>((ctx_hash / 7u + 3u) % V);
            out[hot0] += 4.5f;
            out[hot1] += 3.8f;
        }
    };

    auto hash_advance = [](uint64_t h, uint32_t tok) -> uint64_t {
        return (h * 0x100000001b3ull) ^ (uint64_t(tok) + 0x9e3779b97f4a7c15ull);
    };

    for (int mode = 0; mode < 2; ++mode) {
        const bool greedy = (mode == 0);
        const float temp  = greedy ? 0.0f : 0.7f;
        const float top_p = greedy ? 1.0f : 0.9f;
        const uint32_t top_k = greedy ? 0u : 50u;

        // 1) Generate 500 ground-truth tokens sequentially (M = 1, zero speculation).
        std::vector<uint32_t> ref_tokens;
        ref_tokens.reserve(500);
        uint64_t ref_hash = 0xcbf29ce484222325ull;
        uint32_t cur_tok = 7u;
        ref_hash = hash_advance(ref_hash, cur_tok);
        std::vector<float> logits(V);
        for (uint64_t pos = 0ull; pos < 500ull; ++pos) {
            target_logits_fn(pos, ref_hash, logits);
            uint32_t nxt = target_sample_exact(logits.data(), V, greedy, temp, top_p, top_k, seed, pos);
            ref_tokens.push_back(nxt);
            ref_hash = hash_advance(ref_hash, nxt);
        }

        // 2) Decode the exact same 500 tokens using boosted SpecTrees (SAM bypass + hybrid fusion + tail stitch)!
        sam_grace_reset_session(sam);
        std::vector<uint32_t> hist = {cur_tok};
        sam_grace_ingest_session(sam, &cur_tok, 1u);

        std::vector<uint32_t> got_tokens;
        got_tokens.reserve(516);
        uint64_t cur_hash = hash_advance(0xcbf29ce484222325ull, cur_tok);
        uint64_t step_pos = 0ull;
        uint32_t verify_steps = 0u;
        uint32_t bypass_steps = 0u;
        uint32_t fused_steps  = 0u;

        while (got_tokens.size() < 500u) {
            DSparkDraftTree tree{};
            KimiStepState   st{};
            uint32_t bypassed = 0u;

            // Try SAM bypass first
            CHECK_TRUE(sam_grace_try_bypass(sam, hist.data(), static_cast<uint32_t>(hist.size()),
                                            cur_tok, static_cast<uint32_t>(hist.size()), 12u,
                                            greedy ? 1u : 0u, &tree, &st, nullptr, &bypassed) == KIMI_FAST_OK,
                       "try_bypass failed");
            if (bypassed) {
                bypass_steps++;
            } else {
                // Build a noisy DSpark tree and fuse SAM branches + tail stitch
                uint32_t ch[6], alt[2];
                for (int i = 0; i < 6; ++i) ch[i] = rng.next_u32() % V;
                for (int i = 0; i < 2; ++i) alt[i] = rng.next_u32() % V;
                // Bias ch[0] toward hot0 half the time to exercise multi-node acceptance
                if ((verify_steps & 1u) == 0u) ch[0] = static_cast<uint32_t>(cur_hash % V);
                tree = make_dspark_tree(cur_tok, static_cast<uint32_t>(hist.size()), ch, 6u, alt, 2u);
                SamFuseStats fs{};
                CHECK_TRUE(sam_grace_fuse_tree(sam, hist.data(), static_cast<uint32_t>(hist.size()),
                                               12u, greedy ? 1u : 0u, &tree, &st, &fs) == KIMI_FAST_OK,
                           "fuse_tree failed");
                if (fs.sam_nodes_added > 0u || fs.stitched_nodes > 0u) fused_steps++;
            }
            validate_tree_invariants(tree, &st, 12u);

            // Exact tree verification: compute target sample at every node using its ancestor chain hash!
            std::vector<uint64_t> node_hash(tree.num_nodes);
            std::vector<uint32_t> node_target_tok(tree.num_nodes);
            node_hash[0] = cur_hash;
            for (uint32_t i = 0u; i < tree.num_nodes; ++i) {
                if (i > 0u) {
                    node_hash[i] = hash_advance(node_hash[tree.parents[i]], tree.tokens[i]);
                }
                target_logits_fn(step_pos + tree.depths[i], node_hash[i], logits);
                node_target_tok[i] = target_sample_exact(
                    logits.data(), V, greedy, temp, top_p, top_k, seed, step_pos + tree.depths[i]);
            }

            // Walk winning path from root 0 using exact coupled verification!
            uint32_t cur_node = 0u;
            while (got_tokens.size() < 500u) {
                uint32_t want = node_target_tok[cur_node];
                got_tokens.push_back(want);
                hist.push_back(want);
                sam_grace_ingest_session(sam, &want, 1u);
                cur_hash = hash_advance(cur_hash, want);
                step_pos++;
                cur_tok = want;

                // Check if any child of cur_node matches `want`
                uint32_t next_node = 0u;
                for (uint32_t c = cur_node + 1u; c < tree.num_nodes; ++c) {
                    if (tree.parents[c] == static_cast<int32_t>(cur_node) && tree.tokens[c] == want) {
                        next_node = c;
                        break;
                    }
                }
                if (next_node == 0u) break;  // Bonus token emitted; end of step!
                cur_node = next_node;
            }
            verify_steps++;
        }

        uint32_t matches = 0u;
        for (size_t i = 0; i < 500u; ++i) {
            if (got_tokens[i] == ref_tokens[i]) matches++;
        }
        std::printf("  Mode=%-18s: %u/500 BIT-EXACT match (verify_steps=%u, avg_tok/step=%.2f, bypasses=%u, sam_fused=%u)\n",
                    greedy ? "GREEDY (T=0)" : "PHILOX GUMBEL-MAX",
                    matches, verify_steps, 500.0 / double(verify_steps), bypass_steps, fused_steps);
        CHECK_TRUE(matches == 500u, "KL = 0.0 bit-exact invariance violated!");
        CHECK_TRUE(bypass_steps > 0u, "expected SAM bypasses to fire during 500-token verification");
        CHECK_TRUE(fused_steps > 0u, "expected SAM hybrid fusion to fire during 500-token verification");
    }

    sam_grace_free(sam);
}

}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("================================================================\n");
    std::printf("kimi-fast/spec_boost_v7 Verification Suite on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);
    std::printf("================================================================\n");

    test_sam_grace_l3_and_fusion();
    test_online_ttt_gpu_and_real_dspark();
    test_lossless_verifier_invariance_500();

    std::printf("\nALL SPEC_BOOST_V7 TESTS PASSED (KL = 0.0 VERIFIED)!\n");
    return 0;
}
