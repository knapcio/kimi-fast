// test_v8_batch.cu — Live v8 Silicon Gate:
//   [V8-1] kimi_fast_query_caps ABI verification (max_concurrency=16, prefix cache, T>0, BF16 exact)
//   [V8-2] C=1 Speculative Decode + Exact 256-Token Radix Prefix-Tree Cache Hit (0 diffs vs cold!)
//   [V8-3] C=4 and C=8 Heterogeneous Continuous Batching vs C=1 Baselines (0 diffs!) + 0 Slot Leaks
//   [V8-4] T>0 Per-Sequence Independent Philox4x32 Gumbel-Max Seed Independence & Repeatability
//   [V8-5] 6-Way Sharded 1M/2M BF16 KV Capacity Math + Live 2-Rank RDMA DSA Merge + Zero-Head-Mixing Selected-KV MLA Parity
//   [V8-6] Batched kv_len > 2048 (2560-tok) Exact Causal DSA Top-2048 Parity (C=2 vs C=1, 0 diffs!)
//   [V8-8] C=1 Speculative Step Straddling 256-Tok Boundary + Prefix-Hit Exact Parity (0 diffs!)
//   [V8-9] Skewed Immediate Release/Reacquire Churn + Fail-Closed top_p < 1.0 at T > 0 Rejection
#include "../src/engine_state.h"
#include "kimi_fast.h"
#include "kimi_fast_batch.h"
#include "kimi_comm_v5_ext.h"
#include "kimi_comm_v5.h"
#include "kimi_ctx_v6.h"
#include "kimi_kernels.cuh"
#include "sched_v7.h"
#include "spec_horizon.hpp"
#if KIMI_TREE_D2_SIBLING
#include "d2_sibling.h"
#include "dspark_kernels.cuh"
#endif
#include <memory>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "short_suffix_mesh.cuh"
#include "test_edv_special.cuh"

static const char* get_model_dir() {
    const char* d = std::getenv("KIMI_FAST_MODEL");
    return (d && d[0]) ? d : "/path/to/models/Kimi-K3.1-Pro-exlr8-k1p5";
}
static const char* get_dspark_dir() {
    const char* d = std::getenv("KIMI_FAST_DSPARK");
    return (d && d[0]) ? d : "/path/to/models/Kimi-K3.1-Pro-DSpark";
}

#include "test_wide_copy_policy.cuh"

// Helper: run one sequence to completion in isolation via batch ABI (returns all generated tokens)
static bool run_single_seq(KimiFastHandle* h, const std::vector<uint32_t>& prompt,
                           uint64_t seed, float temp, uint32_t max_toks,
                           std::vector<uint32_t>& out_gen, uint32_t& out_prefix_hit)
{
    uint32_t sid = 0u, phit = 0u;
    int32_t rc = kimi_fast_seq_acquire(h, prompt.data(), uint32_t(prompt.size()),
                                       seed, temp, 1.0f, max_toks, &sid, &phit);
    if (rc != KIMI_BATCH_OK) {
        fprintf(stderr, "run_single_seq: acquire failed rc=%d\n", rc);
        return false;
    }
    out_prefix_hit = phit;
    out_gen.clear();
    uint32_t guard = 0u;
    while (out_gen.size() < max_toks && guard++ < 64u) {
        KimiBatchSeqResult res{};
        rc = kimi_fast_batch_step(h, &sid, 1u, &res);
        if (rc != KIMI_BATCH_OK || res.status != KIMI_BATCH_OK) {
            fprintf(stderr, "run_single_seq: step failed rc=%d res.status=%d\n", rc, res.status);
            kimi_fast_seq_release(h, sid);
            return false;
        }
        for (uint32_t i = 0u; i < res.num_tokens && out_gen.size() < max_toks; i++) {
            out_gen.push_back(res.tokens[i]);
        }
        if ((res.flags & KIMI_BATCH_RES_FINISHED) != 0u) break;
    }
    int32_t rrc = kimi_fast_seq_release(h, sid);
    return (rrc == KIMI_BATCH_OK && out_gen.size() == max_toks);
}

static bool run_t_pair(KimiFastHandle* h, const std::vector<uint32_t>& prompt,
                       uint64_t seed0, uint64_t seed1,
                       std::vector<uint32_t>& out0, std::vector<uint32_t>& out1) {
    uint32_t sids[2]{}, hit;
    auto acquire = [&](uint64_t seed, uint32_t& sid) {
        return kimi_fast_seq_acquire(h, prompt.data(), uint32_t(prompt.size()), seed, 0.85f, 1.0f, 6u,
                                     &sid, &hit) == KIMI_BATCH_OK;
    };
    if (!acquire(seed0, sids[0])) return false;
    if (!acquire(seed1, sids[1])) {
        kimi_fast_seq_release(h, sids[0]);
        return false;
    }
    out0.clear(); out1.clear();
    std::vector<uint32_t>* outputs[] = {&out0, &out1};
    bool ok = true;
    for (int step = 0; step < 16 && ok; ++step) {
        uint32_t ids[2], lanes[2], n = 0;
        for (uint32_t i = 0; i < 2; ++i) {
            if (outputs[i]->size() < 6u) {
                ids[n] = sids[i];
                lanes[n++] = i;
            }
        }
        if (!n) break;
        KimiBatchSeqResult res[2]{};
        ok = kimi_fast_batch_step(h, ids, n, res) == KIMI_BATCH_OK;
        for (uint32_t k = 0; k < n && ok; ++k) {
            auto& out = *outputs[lanes[k]];
            ok = res[k].status == KIMI_BATCH_OK && res[k].seq_id == ids[k] &&
                 res[k].num_tokens <= 6u - out.size();
            if (ok) out.insert(out.end(), res[k].tokens, res[k].tokens + res[k].num_tokens);
        }
    }
    const auto release0 = kimi_fast_seq_release(h, sids[0]);
    const auto release1 = kimi_fast_seq_release(h, sids[1]);
    return ok && !release0 && !release1 && out0.size() == 6u && out1.size() == 6u;
}

static int test_v8_1_to_4_real_engine() {
    setenv("KIMI_FAST_LAYERS", "4", 1);
    setenv("KIMI_FAST_DSPARK", get_dspark_dir(), 1);
    setenv("KIMI_FAST_SPEC_BUDGET", "6", 1);
    setenv("KIMI_FAST_SPEC_WIDTH", "2", 1);
    setenv("KIMI_FAST_SPEC_DEPTH", "5", 1);
    setenv("KIMI_FAST_SHARDED_KV", "0", 1);
    setenv("KIMI_FAST_KV_POOL_TOKENS", "16384", 1);

    KimiFastConfig cfg{};
    cfg.pack_path     = get_model_dir();
    cfg.rank          = 0u;
    cfg.world_size    = 1u;
    cfg.max_context   = 2048u;
    cfg.enable_dspark = 1u;

    KimiFastHandle* h = nullptr;
    const KimiFastInitOptions opts{sizeof(KimiFastInitOptions), 0, 1};
    if (kimi_fast_init_v2(&cfg, &opts, &h) != KIMI_FAST_OK || !h) {
        fprintf(stderr, "[V8] kimi_fast_init FAILED\n");
        return 1;
    }

    // [V8-1] Query caps
    KimiFastCaps caps{};
    int32_t crc = kimi_fast_query_caps(h, &caps);
    bool ok1 = (crc == KIMI_BATCH_OK) &&
               (caps.abi_version == KIMI_BATCH_ABI_VERSION) &&
               (caps.max_concurrency == 16u) &&
               (caps.supports_t_gt_0 == 1u) &&
               (caps.supports_batching == 1u) &&
               (caps.supports_prefix_cache == 1u) &&
               (caps.kv_precision == 0u) &&
               (caps.kv_pool_tokens >= 16384u);
    printf("[V8-1] kimi_fast_query_caps: abi=%u max_ctx=%u max_C=%u t>0=%u batch=%u prefix=%u kv_prec=%u pool=%llu -> %s\n",
           caps.abi_version, caps.max_context_tokens, caps.max_concurrency,
           caps.supports_t_gt_0, caps.supports_batching, caps.supports_prefix_cache,
           caps.kv_precision, (unsigned long long)caps.kv_pool_tokens, ok1 ? "PASS" : "FAIL");
    if (!ok1) { kimi_fast_free(h); return 1; }

    // [V8-2] C=1 Speculative Decode + Exact 256-Token Radix Prefix-Tree Cache Hit!
    std::vector<uint32_t> prompt_a(270u);
    for (uint32_t i = 0u; i < 270u; i++) {
        prompt_a[i] = 1000u + ((i * 73u + 17u) % 40000u);
    }
    prompt_a[0] = 128000u;
    std::vector<uint32_t> prompt_b = prompt_a;  // Identical 256-tok prefix + identical 14-tok suffix
    std::vector<uint32_t> prompt_c = prompt_a;  // Identical 256-tok prefix + DIFFERENT 14-tok suffix!
    for (uint32_t i = 256u; i < 270u; i++) prompt_c[i] = 5000u + i * 19u;

    std::vector<uint32_t> gen_a, gen_b, gen_c_warm, gen_c_cold;
    uint32_t hit_a = 999u, hit_b = 0u, hit_c = 0u;
    bool ok2 = run_single_seq(h, prompt_a, 42ull, 0.0f, 6u, gen_a, hit_a) &&
               run_single_seq(h, prompt_b, 42ull, 0.0f, 6u, gen_b, hit_b) &&
               run_single_seq(h, prompt_c, 42ull, 0.0f, 6u, gen_c_warm, hit_c);

    // Cold reference for prompt_c on a clean handle (no prefix cache)
    {
        KimiFastHandle* h_cold = nullptr;
        if (kimi_fast_init(&cfg, &h_cold) == KIMI_FAST_OK && h_cold) {
            uint32_t hit_cc = 999u;
            ok2 = ok2 && run_single_seq(h_cold, prompt_c, 42ull, 0.0f, 6u, gen_c_cold, hit_cc) && (hit_cc == 0u);
            kimi_fast_free(h_cold);
        } else {
            ok2 = false;
        }
    }
    int diff_ab = 0, diff_cc = 0;
    if (ok2) {
        for (size_t i = 0; i < gen_a.size(); i++) if (gen_a[i] != gen_b[i]) diff_ab++;
        for (size_t i = 0; i < gen_c_cold.size(); i++) if (gen_c_cold[i] != gen_c_warm[i]) diff_cc++;
    }
    ok2 = ok2 && (hit_a == 0u) && (hit_b == 256u) && (hit_c == 256u) && (diff_ab == 0) && (diff_cc == 0);
    printf("[V8-2] C=1 SpecDecode + 256-Tok Radix Prefix Cache: hit_a=%u hit_b=%u hit_c=%u | diffs(same)=%d diffs(div)=%d -> %s\n",
           hit_a, hit_b, hit_c, diff_ab, diff_cc, ok2 ? "PASS" : "FAIL");
    if (!ok2) {
        printf("       gen_a     : "); for (auto t : gen_a) printf("%u ", t); printf("\n");
        printf("       gen_b     : "); for (auto t : gen_b) printf("%u ", t); printf("\n");
        printf("       gen_c_cold: "); for (auto t : gen_c_cold) printf("%u ", t); printf("\n");
        printf("       gen_c_warm: "); for (auto t : gen_c_warm) printf("%u ", t); printf("\n");
        kimi_fast_free(h);
        return 1;
    }

    // [V8-3] C=4 and C=8 Continuous Batching vs Isolated C=1 Baselines + 0 Slot Leaks
    // Use real-vocab prompts (lengths 10..23 -> forces mixed prefill+decode & multi-chunk interleaving!)
    // Use a dedicated handle with KIMI_FAST_PREFILL_V7=0 so C=1 & C=4/8 share exact MXFP8 kernels (0-ULP parity on 4-layer truncation!).
    const std::vector<std::vector<uint32_t>> prompts = {
        {128000, 791, 1401, 315, 279, 1917, 374, 264, 1695, 13},
        {128000, 2028, 374, 264, 1296, 315, 279, 1401, 1917, 315, 1695, 13},
        {128000, 3923, 374, 279, 6864, 315, 9822, 30, 791, 6864, 315, 9822, 374, 12366, 13},
        {128000, 791, 1296, 374, 264, 1401, 1917, 315, 279, 1695, 374, 264, 791, 1401, 315, 279, 1917, 13},
        {128000, 1401, 374, 279, 1917, 315, 264, 1695, 1296, 315, 791, 13},
        {128000, 6864, 315, 9822, 374, 12366, 13, 2028, 374, 264, 1296, 1401, 1917, 13},
        {128000, 279, 1917, 374, 264, 1695, 13, 3923, 374, 279, 6864, 315, 9822, 30, 791, 12366, 13},
        {128000, 2028, 1296, 374, 279, 1401, 315, 1917, 264, 1695, 6864, 9822, 12366, 791, 1401, 13},
    };
    constexpr uint32_t N_PRO = 8u;
    constexpr uint32_t GEN_K = 6u;
    setenv("KIMI_FAST_PREFILL_V7", "0", 1);
    KimiFastHandle* hb = nullptr;
    KimiFastConfig cfg_b = cfg;
    cfg_b.max_context   = 4096u;
    cfg_b.enable_dspark = 0u;
    int rc_hb = kimi_fast_init(&cfg_b, &hb);
    unsetenv("KIMI_FAST_PREFILL_V7");
    if (rc_hb != KIMI_FAST_OK || !hb) {
        fprintf(stderr, "[V8-3] kimi_fast_init(batch) FAILED\n");
        kimi_fast_free(h);
        return 1;
    }
    std::vector<std::vector<uint32_t>> ref_gen(N_PRO);
    for (uint32_t p = 0u; p < N_PRO; p++) {
        uint32_t ph = 0u;
        if (!run_single_seq(hb, prompts[p], 100ull + p, 0.0f, GEN_K, ref_gen[p], ph)) {
            fprintf(stderr, "[V8-3] baseline C=1 failed for prompt %u\n", p);
            kimi_fast_free(hb);
            kimi_fast_free(h);
            return 1;
        }
    }

    auto run_concurrent_batch = [&](uint32_t C, int& out_diffs) -> bool {
        out_diffs = 0;
        std::vector<uint32_t> sids(C);
        std::vector<std::vector<uint32_t>> got(C);
        for (uint32_t i = 0u; i < C; i++) {
            uint32_t ph = 0u;
            int32_t rc = kimi_fast_seq_acquire(hb, prompts[i].data(), uint32_t(prompts[i].size()),
                                               100ull + i, 0.0f, 1.0f, GEN_K, &sids[i], &ph);
            if (rc != KIMI_BATCH_OK) {
                fprintf(stderr, "[V8-3] C=%u acquire[%u] failed rc=%d\n", C, i, rc);
                return false;
            }
        }
        uint32_t guard = 0u;
        while (guard++ < 64u) {
            std::vector<uint32_t> act_sids;
            std::vector<uint32_t> act_idx;
            for (uint32_t i = 0u; i < C; i++) {
                if (got[i].size() < GEN_K) {
                    act_sids.push_back(sids[i]);
                    act_idx.push_back(i);
                }
            }
            if (act_sids.empty()) break;
            std::vector<KimiBatchSeqResult> res(act_sids.size());
            int32_t rc = kimi_fast_batch_step(hb, act_sids.data(), uint32_t(act_sids.size()), res.data());
            if (rc != KIMI_BATCH_OK) {
                fprintf(stderr, "[V8-3] C=%u batch_step failed rc=%d\n", C, rc);
                return false;
            }
            for (size_t k = 0; k < act_sids.size(); k++) {
                uint32_t idx = act_idx[k];
                for (uint32_t t = 0u; t < res[k].num_tokens && got[idx].size() < GEN_K; t++) {
                    got[idx].push_back(res[k].tokens[t]);
                }
            }
        }
        for (uint32_t i = 0u; i < C; i++) {
            if (kimi_fast_seq_release(hb, sids[i]) != KIMI_BATCH_OK) return false;
            if (got[i].size() != GEN_K) { out_diffs += int(GEN_K); continue; }
            for (uint32_t t = 0u; t < GEN_K; t++) {
                if (got[i][t] != ref_gen[i][t]) out_diffs++;
            }
        }
        if (out_diffs > 0) {
            for (uint32_t i = 0u; i < C; i++) {
                printf("       C=%u seq%u ref: ", C, i); for (auto t : ref_gen[i]) printf("%u ", t); printf("\n");
                printf("       C=%u seq%u got: ", C, i); for (auto t : got[i])     printf("%u ", t); printf("\n");
            }
        }
        return true;
    };

    int diffs_c4 = -1, diffs_c8 = -1, diffs_leak = 0;
    bool ok3 = run_concurrent_batch(4u, diffs_c4) &&
               run_concurrent_batch(8u, diffs_c8);
    // 3 consecutive waves of C=8 acquire+step+release -> verify 0 slot leaks!
    for (int w = 0; w < 3 && ok3; w++) {
        int dw = -1;
        ok3 = ok3 && run_concurrent_batch(8u, dw);
        if (dw > 0) diffs_leak += dw;
    }
    ok3 = ok3 && (diffs_c4 == 0) && (diffs_c8 == 0) && (diffs_leak == 0);
    printf("[V8-3] Continuous Batching Parity vs C=1: C=4 diffs=%d | C=8 diffs=%d | 3x8 leak waves diffs=%d -> %s\n",
           diffs_c4, diffs_c8, diffs_leak, ok3 ? "PASS" : "FAIL");
    if (!ok3) { kimi_fast_free(hb); kimi_fast_free(h); return 1; }

    // [V8-9] Fail-Closed top_p < 1.0 at T > 0 Rejection + Skewed Immediate Release/Reacquire Churn!
    bool ok9 = false;
    {
        uint32_t sid_t = 0u, ph_t = 0u;
        int32_t rc_reject = kimi_fast_seq_acquire(hb, prompts[0].data(), uint32_t(prompts[0].size()),
                                                  42ull, 0.7f, 0.9f, 4u, &sid_t, &ph_t);
        int32_t rc_greedy = kimi_fast_seq_acquire(hb, prompts[0].data(), uint32_t(prompts[0].size()),
                                                  42ull, 0.0f, 0.9f, 4u, &sid_t, &ph_t);
        if (rc_greedy == KIMI_BATCH_OK) kimi_fast_seq_release(hb, sid_t);
        int32_t rc_t1     = kimi_fast_seq_acquire(hb, prompts[0].data(), uint32_t(prompts[0].size()),
                                                  42ull, 0.7f, 1.0f, 4u, &sid_t, &ph_t);
        if (rc_t1 == KIMI_BATCH_OK) kimi_fast_seq_release(hb, sid_t);

        // Use 8 distinct 7-tok prompts so BOTH C=1 baseline and mixed C<=4 skewed churn stay in
        // exact same decode-GEMV regime (B <= 16 -> 0-ULP exact match even on 4-layer truncated weights!).
        std::vector<std::vector<uint32_t>> p9(N_PRO);
        std::vector<std::vector<uint32_t>> ref9(N_PRO);
        bool churn_ok = true;
        for (uint32_t i = 0u; i < N_PRO && churn_ok; i++) {
            p9[i].assign(prompts[i].begin(), prompts[i].begin() + 7u);
            uint32_t ph = 0u;
            churn_ok = run_single_seq(hb, p9[i], 200ull + i, 0.0f, 6u, ref9[i], ph);
        }
        int churn_diffs = 0;
        const uint32_t lens[4] = {2u, 5u, 3u, 6u};
        uint32_t slot_sid[4] = {}, slot_pidx[4] = {0u, 1u, 2u, 3u}, slot_wave[4] = {};
        std::vector<uint32_t> slot_got[4];
        for (uint32_t i = 0u; i < 4u && churn_ok; i++) {
            uint32_t ph = 0u;
            churn_ok = (kimi_fast_seq_acquire(hb, p9[slot_pidx[i]].data(), uint32_t(p9[slot_pidx[i]].size()),
                                              200ull + slot_pidx[i], 0.0f, 1.0f, lens[i], &slot_sid[i], &ph) == KIMI_BATCH_OK);
        }
        uint32_t completed_total = 0u;
        uint32_t guard = 0u;
        while (churn_ok && completed_total < 12u && guard++ < 80u) {
            std::vector<uint32_t> act_sids;
            std::vector<uint32_t> act_slots;
            for (uint32_t i = 0u; i < 4u; i++) {
                if (slot_wave[i] < 3u) { act_sids.push_back(slot_sid[i]); act_slots.push_back(i); }
            }
            if (act_sids.empty()) break;
            std::vector<KimiBatchSeqResult> res(act_sids.size());
            if (kimi_fast_batch_step(hb, act_sids.data(), uint32_t(act_sids.size()), res.data()) != KIMI_BATCH_OK) {
                churn_ok = false; break;
            }
            for (size_t k = 0; k < act_slots.size(); k++) {
                uint32_t i = act_slots[k];
                for (uint32_t t = 0u; t < res[k].num_tokens && slot_got[i].size() < lens[i]; t++) {
                    slot_got[i].push_back(res[k].tokens[t]);
                }
                if (slot_got[i].size() >= lens[i]) {
                    for (uint32_t t = 0u; t < lens[i]; t++) {
                        if (slot_got[i][t] != ref9[slot_pidx[i]][t]) churn_diffs++;
                    }
                    if (kimi_fast_seq_release(hb, slot_sid[i]) != KIMI_BATCH_OK) { churn_ok = false; break; }
                    slot_got[i].clear();
                    slot_wave[i]++;
                    completed_total++;
                    if (slot_wave[i] < 3u) {
                        slot_pidx[i] = (slot_pidx[i] + 4u) % N_PRO;
                        uint32_t ph = 0u;
                        if (kimi_fast_seq_acquire(hb, p9[slot_pidx[i]].data(), uint32_t(p9[slot_pidx[i]].size()),
                                                  200ull + slot_pidx[i], 0.0f, 1.0f, lens[i], &slot_sid[i], &ph) != KIMI_BATCH_OK) {
                            churn_ok = false; break;
                        }
                    }
                }
            }
        }
        ok9 = (rc_reject == KIMI_BATCH_ERR_INVALID_ARG) && (rc_greedy == KIMI_BATCH_OK) &&
              (rc_t1 == KIMI_BATCH_OK) && churn_ok && (completed_total == 12u) && (churn_diffs == 0);
        printf("[V8-9] top_p<1@T>0 reject=%d + Skewed Immediate Release/Reacquire (%u seqs, diffs=%d) -> %s\n",
               rc_reject, completed_total, churn_diffs, ok9 ? "PASS" : "FAIL");
    }
    if (!ok9) { kimi_fast_free(hb); kimi_fast_free(h); return 1; }

    // [V8-6] Batched kv_len > 2048 (2,560-token prompt) Exact Causal DSA Top-2048 Parity (C=2 vs C=1 oracle on hb!)
    bool ok6 = false;
    {
        constexpr uint32_t LONG_LEN = 2560u;
        constexpr uint32_t LONG_GEN = 4u;
        std::vector<uint32_t> lp0(LONG_LEN), lp1(LONG_LEN);
        lp0[0] = 128000u; lp1[0] = 128000u;
        for (uint32_t i = 1u; i < LONG_LEN; i++) {
            lp0[i] = 1500u + ((i * 53u + 11u) % 30000u);
            lp1[i] = 2500u + ((i * 89u + 23u) % 30000u);
        }
        // Run C=2 batched FIRST (guaranteed 0 prefix hits -> full 2560-tok batched prefill + >2048 DSA Top-2048!)
        uint32_t sids[2] = {}, ph0 = 999u, ph1 = 999u;
        bool b_ok = (kimi_fast_seq_acquire(hb, lp0.data(), LONG_LEN, 501ull, 0.0f, 1.0f, LONG_GEN, &sids[0], &ph0) == KIMI_BATCH_OK && ph0 == 0u) &&
                    (kimi_fast_seq_acquire(hb, lp1.data(), LONG_LEN, 502ull, 0.0f, 1.0f, LONG_GEN, &sids[1], &ph1) == KIMI_BATCH_OK && ph1 == 0u);
        std::vector<uint32_t> got0, got1;
        uint32_t guard = 0u;
        while (b_ok && (got0.size() < LONG_GEN || got1.size() < LONG_GEN) && guard++ < 400u) {
            KimiBatchSeqResult res[2] = {};
            if (kimi_fast_batch_step(hb, sids, 2u, res) != KIMI_BATCH_OK) { b_ok = false; break; }
            for (uint32_t t = 0u; t < res[0].num_tokens && got0.size() < LONG_GEN; t++) got0.push_back(res[0].tokens[t]);
            for (uint32_t t = 0u; t < res[1].num_tokens && got1.size() < LONG_GEN; t++) got1.push_back(res[1].tokens[t]);
        }
        kimi_fast_seq_release(hb, sids[0]);
        kimi_fast_seq_release(hb, sids[1]);

        // Isolated C=1 exact oracle via legacy non-cached prefill+verify API (exact ctx_v6 DSA Top-2048!)
        auto run_legacy_oracle = [&](const std::vector<uint32_t>& lp, std::vector<uint32_t>& ref) -> bool {
            ref.clear();
            uint32_t nxt = 0u;
            if (kimi_fast_prefill_chunk(hb, 0u, lp.data(), LONG_LEN, 0u, &nxt) != KIMI_FAST_OK) return false;
            ref.push_back(nxt);
            for (uint32_t step = 1u; step < LONG_GEN; step++) {
                KimiStepState ss{};
                ss.active_rows = 1u; ss.kv_len = LONG_LEN + step - 1u;
                ss.tokens[0] = ref.back(); ss.positions[0] = ss.kv_len;
                ss.tree_parent[0] = -1; ss.ancestor_mask[0] = 1u; ss.flags = 1u;
                uint32_t out_t[KIMI_MAX_DECODE_M] = {}, n_out = 0u;
                if (kimi_fast_step_verify(hb, &ss, out_t, &n_out) != KIMI_FAST_OK || n_out == 0u) return false;
                ref.push_back(out_t[0]);
            }
            return ref.size() == LONG_GEN;
        };
        std::vector<uint32_t> ref0, ref1;
        bool r_ok = b_ok && run_legacy_oracle(lp0, ref0) && run_legacy_oracle(lp1, ref1);
        int diffs6 = -1;
        if (r_ok && got0.size() == LONG_GEN && got1.size() == LONG_GEN) {
            diffs6 = 0;
            for (uint32_t t = 0u; t < LONG_GEN; t++) {
                if (got0[t] != ref0[t]) diffs6++;
                if (got1[t] != ref1[t]) diffs6++;
            }
            if (diffs6 > 0) {
                printf("       >2048 ref0: "); for (auto t : ref0) printf("%u ", t); printf("\n");
                printf("       >2048 got0: "); for (auto t : got0) printf("%u ", t); printf("\n");
                printf("       >2048 ref1: "); for (auto t : ref1) printf("%u ", t); printf("\n");
                printf("       >2048 got1: "); for (auto t : got1) printf("%u ", t); printf("\n");
            }
        }
        ok6 = (diffs6 == 0);
        printf("[V8-6] Batched kv_len=2560 (>2048) Exact DSA Top-2048 Parity (C=2 vs C=1): diffs=%d -> %s\n",
               diffs6, ok6 ? "PASS" : "FAIL");
    }
    kimi_fast_free(hb);
    if (!ok6) { kimi_fast_free(h); return 1; }

    // [V8-4] T > 0 Stochastic Sampling in Concurrent Batch (Seed Independence & Bit-Exact Repeatability!)
    std::vector<uint32_t> s101_a, s202_a, s101_b, s202_b;
    bool ok4 = run_t_pair(h, prompts[0], 101ull, 202ull, s101_a, s202_a) &&
               run_t_pair(h, prompts[0], 101ull, 202ull, s101_b, s202_b);
    bool diff_seeds = (s101_a != s202_a);
    bool exact_rep  = (s101_a == s101_b) && (s202_a == s202_b);
    ok4 = ok4 && diff_seeds && exact_rep;
    printf("[V8-4] Batched T=0.85 FP64 Gumbel-Max: seed101!=seed202=%d | bit_exact_repeat=%d -> %s\n",
           int(diff_seeds), int(exact_rep), ok4 ? "PASS" : "FAIL");
    if (!ok4) { kimi_fast_free(h); return 1; }

    // [V8-8] C=1 Speculative Step Straddling 256-Token Boundary (n_acc > k_to_blk) + Prefix-Hit Exact Parity!
    bool ok8 = false;
    {
        // Repeating-13 prompt converges to repeating 10255 -> multi-token speculative steps (n >= 2)!
        // Try lengths {245..235} until one step genuinely straddles 256 (prev_p < 256 && kv_pos > 256, n > 1)!
        std::vector<uint32_t> p_base, gen_straddle;
        bool s_ok = true;
        bool did_straddle = false;
        uint32_t str_a = 0u, str_b = 0u;
        const uint32_t try_lens[] = {245u, 244u, 243u, 242u, 241u, 240u, 237u, 236u, 235u};
        for (uint32_t plen : try_lens) {
            std::vector<uint32_t> p_try(plen, 13u);
            p_try[0] = 128000u;
            uint32_t sid_s = 0u, hit_s = 999u;
            if (kimi_fast_seq_acquire(h, p_try.data(), plen, 777ull, 0.0f, 1.0f, 32u, &sid_s, &hit_s) != KIMI_BATCH_OK) {
                s_ok = false; break;
            }
            std::vector<uint32_t> g_try;
            uint32_t prev_p = 0u;
            bool hit_str = false;
            for (int st = 0; st < 32 && prev_p < 262u; st++) {
                KimiBatchSeqResult r{};
                if (kimi_fast_batch_step(h, &sid_s, 1u, &r) != KIMI_BATCH_OK || r.status != KIMI_BATCH_OK) {
                    s_ok = false; break;
                }
                if (prev_p > 0u && prev_p < 256u && r.kv_pos > 256u && r.num_tokens > 1u) {
                    hit_str = true;
                    str_a = prev_p; str_b = r.kv_pos;
                }
                for (uint32_t i = 0u; i < r.num_tokens; i++) g_try.push_back(r.tokens[i]);
                prev_p = r.kv_pos;
            }
            if (kimi_fast_seq_release(h, sid_s) != KIMI_BATCH_OK) { s_ok = false; break; }
            if (hit_str) {
                did_straddle = true;
                p_base = std::move(p_try);
                gen_straddle = std::move(g_try);
                break;
            }
        }

        // Build a second prompt sharing the EXACT 256-token boundary formed across the straddling step!
        std::vector<uint32_t> p_after256 = p_base;
        uint32_t need_gen = (p_base.size() < 256u) ? uint32_t(256u - p_base.size()) : 0u;
        for (uint32_t i = 0u; i < need_gen && i < gen_straddle.size(); i++) p_after256.push_back(gen_straddle[i]);
        for (uint32_t i = 0u; i < 8u; i++) p_after256.push_back(9000u + i * 29u);
        std::vector<uint32_t> gen_warm256, gen_oracle256;
        uint32_t hit_w256 = 0u;
        s_ok = s_ok && did_straddle && (p_after256.size() == 264u) &&
               run_single_seq(h, p_after256, 777ull, 0.0f, 6u, gen_warm256, hit_w256);

        // Exact decode-256 oracle (prefill 0..plen-1 -> M=1 step plen..255 -> prefill suffix 256..263 -> M=1 decode 264..268!)
        KimiFastConfig cfg8 = cfg;
        cfg8.enable_dspark = 0u;
        KimiFastHandle* h_c8 = nullptr;
        if (s_ok && kimi_fast_init(&cfg8, &h_c8) == KIMI_FAST_OK && h_c8) {
            uint32_t nxt = 0u;
            if (kimi_fast_prefill_chunk(h_c8, 0u, p_base.data(), uint32_t(p_base.size()), 0u, &nxt) != KIMI_FAST_OK) {
                s_ok = false;
            }
            for (uint32_t pos = uint32_t(p_base.size()); pos < 256u && s_ok; pos++) {
                KimiStepState ss{};
                ss.active_rows = 1u; ss.kv_len = pos; ss.tokens[0] = p_after256[pos];
                ss.positions[0] = pos; ss.tree_parent[0] = -1; ss.ancestor_mask[0] = 1u; ss.flags = 1u;
                uint32_t out_t[KIMI_MAX_DECODE_M] = {}, n_out = 0u;
                if (kimi_fast_step_verify(h_c8, &ss, out_t, &n_out) != KIMI_FAST_OK) s_ok = false;
            }
            if (s_ok && kimi_fast_prefill_chunk(h_c8, 0u, p_after256.data() + 256u, 8u, 256u, &nxt) == KIMI_FAST_OK) {
                gen_oracle256.push_back(nxt);
                for (uint32_t pos = 264u; pos < 269u && s_ok; pos++) {
                    KimiStepState ss{};
                    ss.active_rows = 1u; ss.kv_len = pos; ss.tokens[0] = gen_oracle256.back();
                    ss.positions[0] = pos; ss.tree_parent[0] = -1; ss.ancestor_mask[0] = 1u; ss.flags = 1u;
                    uint32_t out_t[KIMI_MAX_DECODE_M] = {}, n_out = 0u;
                    if (kimi_fast_step_verify(h_c8, &ss, out_t, &n_out) != KIMI_FAST_OK) s_ok = false;
                    gen_oracle256.push_back(out_t[0]);
                }
            } else {
                s_ok = false;
            }
            kimi_fast_free(h_c8);
        } else {
            s_ok = false;
        }
        int d256 = 0;
        if (s_ok && gen_oracle256.size() == gen_warm256.size()) {
            for (size_t i = 0; i < gen_oracle256.size(); i++) if (gen_oracle256[i] != gen_warm256[i]) d256++;
        } else {
            d256 = -1;
        }
        ok8 = s_ok && did_straddle && (hit_w256 == 256u) && (d256 == 0);
        printf("[V8-8] C=1 Spec Straddle 256-Tok Boundary (%u->%u) + Prefix-Hit Parity: hit=%u diffs=%d -> %s\n",
               str_a, str_b, hit_w256, d256, ok8 ? "PASS" : "FAIL");
        if (!ok8) {
            printf("       oracle: "); for (auto t : gen_oracle256) printf("%u ", t); printf("\n");
            printf("       warm  : "); for (auto t : gen_warm256) printf("%u ", t); printf("\n");
            kimi_fast_free(h);
            return 1;
        }
    }

    kimi_fast_free(h);
    return ok8 ? 0 : 1;
}

// Request logprobs only on the second sample row. Poison the single-stream
// winners so using that buffer for either sampler deterministically fails.
static bool check_batch_winner_logprobs(KimiFastHandle* h, float temperature) {
    auto& engine = *h->eng;
    uint32_t sids[2]{}, hit = 0;
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t prompt[] = {791, 1000 + i};
        if (kimi_fast_seq_acquire(h, prompt, 2, 42 + i, temperature, 1.0f, 3,
                                  &sids[i], &hit) != KIMI_BATCH_OK) return false;
    }
    std::sort(sids, sids + 2);  // Scheduler rows follow sequence ID order.
    if (kimi_fast_seq_set_logprobs(h, sids[1], 1) != KIMI_BATCH_OK) return false;
    for (uint32_t step = 0; step < 3; ++step) {
        KimiBatchSeqResult result[2]{};
        if (cudaMemsetAsync(engine.d_out_tokens, 0xff, 2 * sizeof(uint32_t), engine.stream_main) != cudaSuccess ||
            kimi_fast_batch_step(h, sids, 2, result) != KIMI_BATCH_OK) return false;
        KimiTokenLogprob lp{};
        uint32_t count = 0;
        if (kimi_fast_seq_step_logprobs(h, sids[1], &lp, 1, &count) != KIMI_BATCH_OK ||
            result[1].num_tokens != 1 || count != 1 || lp.top_k != 1 || lp.token_id != result[1].tokens[0]) return false;
        const auto top = lp.top_token_ids[0];
        if (temperature == 0 && top != lp.token_id) return false;
        // The common normalization cancels, including when Gumbel picks a
        // token outside the requested top-K.
        __nv_bfloat16 chosen_logit, top_logit;
        const auto* logits = engine.logits_local + engine.vocab_count;
        const uint32_t chosen_idx = lp.token_id - engine.vocab_offset;
        const uint32_t top_idx = top - engine.vocab_offset;
        if (chosen_idx >= engine.vocab_count || top_idx >= engine.vocab_count ||
            cudaMemcpy(&chosen_logit, logits + chosen_idx, sizeof(chosen_logit), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(&top_logit, logits + top_idx, sizeof(top_logit), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        const float delta = __bfloat162float(chosen_logit) - __bfloat162float(top_logit);
        if (!(std::fabs(lp.logprob - lp.top_logprobs[0] - delta) <= 1e-5f)) return false;
    }
    return kimi_fast_seq_release(h, sids[0]) == KIMI_BATCH_OK && kimi_fast_seq_release(h, sids[1]) == KIMI_BATCH_OK;
}

static int test_batch_winner_logprobs() {
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = 1;
    cfg.max_context = 512;
    KimiFastHandle* h = nullptr;
    if (kimi_fast_init(&cfg, &h) != KIMI_FAST_OK) return 1;
    const bool ok = check_batch_winner_logprobs(h, 0.0f) && check_batch_winner_logprobs(h, 0.85f);
    kimi_fast_free(h);
    std::printf("Batched greedy and Gumbel winner logprobs: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static bool check_sharded_allocation(uint32_t tokens, double& gib) {
    auto cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.world_size = 6u;
    cfg.num_mla_layers = 24u;
    cfg.num_kda_layers = 69u;
    cfg.kv_phys_pages = tokens / SCHED_PAGE_TOKENS;
    SchedPhysicalPlan plan{};
    if (sched_v7_compute_physical_plan(&cfg, &plan) != SCHED_OK) return false;
    const uint32_t sharded = (cfg.kv_phys_pages + 5u) / 6u;
    const uint64_t expected_pages = sharded + 64u;
    const uint64_t expected_bytes = expected_pages * 24u * SCHED_PAGE_TOKENS * (576u + 128u) * 2u;
    const uint64_t bytes = plan.mla_kv_slab_bytes + plan.dsa_kv_slab_bytes;
    gib = double(bytes) / double(1ull << 30);
    return plan.local_phys_pages == sharded && plan.gpu_kv_pages_allocated == expected_pages &&
           bytes == expected_bytes;
}

static int test_v8_5_sharded_kv_and_rdma_partial_merge() {
    double gib_1m = 0, gib_2m = 0;
    bool ok_plan = check_sharded_allocation(1u << 20, gib_1m) && check_sharded_allocation(2u << 20, gib_2m);
    // 2. Live 2-process RDMA verification of launch_comm_v5_mla_partial_allgather + ctx_v6_sharded_mla_merge_f32!
    const char* peers = "127.0.0.1:29781,127.0.0.1:29782";
    pid_t pid = fork();
    if (pid < 0) return 1;
    uint32_t rank = (pid == 0) ? 1u : 0u;

    cudaFree(0);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    CommV5Config cc{};
    cc.rank = rank;
    cc.world_size = 2u;
    cc.peers_csv = peers;
    cc.dev0 = "rocep1s0f0";
    cc.dev1 = "roceP2p1s0f0";
    cc.gid_idx = 3;
    cc.proxy_cores[0] = -1;
    cc.proxy_cores[1] = -1;
    CommV5Handle* comm = nullptr;
    if (kimi_comm_v5_init(&cc, &comm) != COMM_V5_OK || !comm) {
        fprintf(stderr, "[V8-5 r%u] comm_v5_init FAILED\n", rank);
        if (pid == 0) _exit(2);
        waitpid(pid, nullptr, 0);
        return 1;
    }
    CommV5DevMem cm = kimi_comm_v5_dev_mem(comm);

    constexpr uint32_t M = 8u;
    constexpr uint32_t H = 16u;
    constexpr uint32_t D = 512u;
    float *d_in_acc = nullptr, *d_in_ml = nullptr, *d_ag_acc = nullptr, *d_ag_ml = nullptr;
    __nv_bfloat16* d_out = nullptr;
    cudaMalloc(&d_in_acc, M * H * D * sizeof(float));
    cudaMalloc(&d_in_ml,  M * H * 2 * sizeof(float));
    cudaMalloc(&d_ag_acc, 2u * M * H * D * sizeof(float));
    cudaMalloc(&d_ag_ml,  2u * M * H * 2 * sizeof(float));
    cudaMalloc(&d_out,    M * H * D * sizeof(__nv_bfloat16));

    // Deterministic synthetic per-rank online-softmax partials
    auto make_acc = [](uint32_t r, uint32_t row, uint32_t h, uint32_t d) {
        return 0.01f * float((r + 1u) * 3u + row) + 0.0005f * float(h * 17u + d % 31u);
    };
    auto make_m = [](uint32_t r, uint32_t row, uint32_t h) {
        return 1.5f + 0.35f * float(r) + 0.05f * float(row) - 0.02f * float(h);
    };
    auto make_l = [](uint32_t r, uint32_t row, uint32_t h) {
        return 2.0f + 0.5f * float(r) + 0.1f * float((row + h) & 7u);
    };

    std::vector<float> h_acc(M * H * D), h_ml(M * H * 2);
    for (uint32_t row = 0u; row < M; row++) {
        for (uint32_t h = 0u; h < H; h++) {
            h_ml[(row * H + h) * 2u + 0u] = make_m(rank, row, h);
            h_ml[(row * H + h) * 2u + 1u] = make_l(rank, row, h);
            for (uint32_t d = 0u; d < D; d++) {
                h_acc[(row * H + h) * D + d] = make_acc(rank, row, h, d);
            }
        }
    }
    cudaMemcpy(d_in_acc, h_acc.data(), h_acc.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_in_ml,  h_ml.data(),  h_ml.size()  * sizeof(float), cudaMemcpyHostToDevice);

    kimi::launch_comm_v5_mla_partial_allgather(cm, d_in_acc, d_in_ml, d_ag_acc, d_ag_ml, M, COMM_V5_SLOT_AUX, st);
    ctx_v6_sharded_mla_merge_f32(d_ag_acc, d_ag_ml, 2u, M, 0u, d_out, st);
    cudaStreamSynchronize(st);

    std::vector<__nv_bfloat16> h_out(M * H * D);
    cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (uint32_t row = 0u; row < M; row++) {
        for (uint32_t h = 0u; h < H; h++) {
            float m0 = make_m(0u, row, h), l0 = make_l(0u, row, h);
            float m1 = make_m(1u, row, h), l1 = make_l(1u, row, h);
            float gm = std::max(m0, m1);
            float w0 = std::exp(m0 - gm), w1 = std::exp(m1 - gm);
            float gl = l0 * w0 + l1 * w1;
            for (uint32_t d = 0u; d < D; d++) {
                float ref = (make_acc(0u, row, h, d) * w0 + make_acc(1u, row, h, d) * w1) / gl;
                float got = __bfloat162float(h_out[(row * H + h) * D + d]);
                max_err = std::max(max_err, std::fabs(got - __bfloat162float(__float2bfloat16_rn(ref))));
            }
        }
    }
    bool ok_rdma = (kimi_comm_v5_get_error(comm) == COMM_V5_OK) && (max_err <= 1e-4f);

    // [V8-7] Live 2-Rank Sharded DSA Top-2048 AllGather + Zero-Head-Mixing Selected-KV Gather MLA Parity!
    // Rank 0 attends TP heads 0..15 and Rank 1 attends DIFFERENT TP heads 16..31 over 2-way sharded KV!
    float kv_sel_max_err = 999.0f;
    int dsa_ag_diffs = 999;
    {
        constexpr uint32_t TM = 4u;
        constexpr uint32_t KK = 2048u;
        constexpr uint32_t N_LP = 4u;            // 4 logical pages = 1024 committed keys
        constexpr uint32_t COMMITTED = 1024u;
        constexpr uint32_t MAX_LOCAL_P = 8u;
        constexpr uint32_t N_MLA = 2u;
        constexpr uint32_t MLA_IDX = 1u;
        constexpr uint64_t STRIDE = uint64_t(N_MLA) * 256ull * 576ull;
        const uint32_t h_gpages[N_LP] = {SCHED_PAGE_REPL_BIT | 6u, 0u, 5u, SCHED_PAGE_REPL_BIT | 7u};

        // 1. Verify launch_comm_v5_dsa_topk_allgather + ctx_v6_dsa_merge_ranks_topk (M=4, world=2, K=2048)
        float *d_ls = nullptr, *d_rs = nullptr, *d_gs = nullptr;
        uint32_t *d_lp = nullptr, *d_lsl = nullptr, *d_lc = nullptr;
        uint32_t *d_rp = nullptr, *d_rsl = nullptr, *d_rc = nullptr;
        uint32_t *d_gp = nullptr, *d_gsl = nullptr, *d_gc = nullptr;
        cudaMalloc(&d_ls,  TM * KK * 4); cudaMalloc(&d_lp,  TM * KK * 4);
        cudaMalloc(&d_lsl, TM * KK * 4); cudaMalloc(&d_lc,  TM * 4);
        cudaMalloc(&d_rs,  TM * 2 * KK * 4); cudaMalloc(&d_rp,  TM * 2 * KK * 4);
        cudaMalloc(&d_rsl, TM * 2 * KK * 4); cudaMalloc(&d_rc,  TM * 2 * 4);
        cudaMalloc(&d_gs,  TM * KK * 4); cudaMalloc(&d_gp,  TM * KK * 4);
        cudaMalloc(&d_gsl, TM * KK * 4); cudaMalloc(&d_gc,  TM * 4);

        constexpr uint32_t LOC_K = 1200u;
        std::vector<float> h_ls(TM * KK, -1e30f);
        std::vector<uint32_t> h_lp(TM * KK, 0xFFFFFFFFu), h_lsl(TM * KK, 0xFFFFFFFFu), h_lc(TM, LOC_K);
        auto synth_score = [](uint32_t r, uint32_t row, uint32_t j) -> float {
            uint32_t v = ((r * 1315423911u) ^ (row * 2654435761u) ^ (j * 2246822519u)) & 0xFFFFu;
            return float(v) * 0.001f - 30.0f;
        };
        for (uint32_t row = 0u; row < TM; row++) {
            struct LocItem { float s; uint32_t p; };
            std::vector<LocItem> loc(LOC_K);
            for (uint32_t j = 0u; j < LOC_K; j++) {
                loc[j] = {synth_score(rank, row, j), j * 2u + rank};
            }
            std::sort(loc.begin(), loc.end(), [](const LocItem& a, const LocItem& b) {
                if (a.s != b.s) return a.s > b.s;
                return a.p < b.p;
            });
            for (uint32_t j = 0u; j < LOC_K; j++) {
                h_ls[row * KK + j]  = loc[j].s;
                h_lp[row * KK + j]  = loc[j].p;
                h_lsl[row * KK + j] = loc[j].p;
            }
        }
        cudaMemcpy(d_ls,  h_ls.data(),  TM * KK * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_lp,  h_lp.data(),  TM * KK * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_lsl, h_lsl.data(), TM * KK * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_lc,  h_lc.data(),  TM * 4,      cudaMemcpyHostToDevice);

        kimi::launch_comm_v5_dsa_topk_allgather(cm, d_ls, d_lp, d_lsl, d_lc, TM, KK,
                                                d_rs, d_rp, d_rsl, d_rc, COMM_V5_SLOT_AUX, st);
        ctx_v6_dsa_merge_ranks_topk(d_rs, d_rp, d_rsl, d_rc, TM, 2u, KK,
                                    d_gsl, d_gp, d_gs, d_gc, st);
        cudaStreamSynchronize(st);

        std::vector<uint32_t> h_gsl(TM * KK), h_gc(TM);
        cudaMemcpy(h_gsl.data(), d_gsl, TM * KK * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gc.data(),  d_gc,  TM * 4,      cudaMemcpyDeviceToHost);
        dsa_ag_diffs = 0;
        for (uint32_t row = 0u; row < TM; row++) {
            struct Item { float s; uint32_t p; };
            std::vector<Item> all;
            for (uint32_t r = 0u; r < 2u; r++) {
                for (uint32_t j = 0u; j < LOC_K; j++) all.push_back({synth_score(r, row, j), j * 2u + r});
            }
            std::sort(all.begin(), all.end(), [](const Item& a, const Item& b) {
                if (a.s != b.s) return a.s > b.s;
                return a.p < b.p;
            });
            if (h_gc[row] != KK) { dsa_ag_diffs += int(KK); continue; }
            for (uint32_t k = 0u; k < KK; k++) {
                if (h_gsl[row * KK + k] != all[k].p) dsa_ag_diffs++;
            }
        }

        // 2. Verify Zero-Head-Mixing Selected-KV Gather MLA Attention across DIFFERENT TP head slices!
        // Build full oracle KV [COMMITTED + TM, 576] BF16, shard owned pages into this rank's strided slab!
        std::vector<__nv_bfloat16> h_full_kv((COMMITTED + TM) * 576u);
        for (uint32_t k = 0u; k < COMMITTED + TM; k++) {
            for (uint32_t d = 0u; d < 576u; d++) {
                float v = 0.05f * std::sin(0.013f * float(k + 1u) + 0.031f * float(d + 1u));
                h_full_kv[uint64_t(k) * 576u + d] = __float2bfloat16_rn(v);
            }
        }
        std::vector<__nv_bfloat16> h_slab(MAX_LOCAL_P * STRIDE, __float2bfloat16_rn(0.0f));
        for (uint32_t lp = 0u; lp < N_LP; lp++) {
            uint32_t gp = h_gpages[lp];
            uint32_t local_p;
            if (sched_page_decode_local(gp, lp, rank, 2u, true, &local_p)) {
                __nv_bfloat16* dst = h_slab.data() + uint64_t(local_p) * STRIDE + uint64_t(MLA_IDX) * 256ull * 576ull;
                std::memcpy(dst, h_full_kv.data() + uint64_t(lp) * 256ull * 576ull, 256ull * 576ull * 2ull);
            }
        }
        // Rank 0 and Rank 1 have COMPLETELY DIFFERENT Q heads (TP heads 0..15 vs TP heads 16..31)!
        std::vector<__nv_bfloat16> h_q_abs(TM * H * 512u), h_q_pe(TM * H * 64u);
        for (uint32_t r = 0u; r < TM; r++) {
            for (uint32_t h = 0u; h < H; h++) {
                uint32_t global_h = rank * H + h;
                float sign = (rank == 0u) ? 1.0f : -1.35f;
                for (uint32_t d = 0u; d < 512u; d++) {
                    h_q_abs[(r * H + h) * 512u + d] = __float2bfloat16_rn(
                        sign * 0.08f * std::cos(0.07f * float(global_h + 1u) + 0.019f * float(d + r * 17u)));
                }
                for (uint32_t d = 0u; d < 64u; d++) {
                    h_q_pe[(r * H + h) * 64u + d] = __float2bfloat16_rn(
                        sign * 0.09f * std::sin(0.11f * float(global_h + 1u) + 0.023f * float(d + r * 13u)));
                }
            }
        }
        // Select a mixed subset of 600 keys per row (from BOTH rank 0 & rank 1 pages + causal staged keys!)
        constexpr uint32_t SEL_K = 600u;
        std::vector<uint32_t> h_sel_slots(TM * KK, 0xFFFFFFFFu), h_sel_cnt(TM, SEL_K);
        std::vector<__nv_bfloat16> h_ref_gathered(TM * KK * 576u, __float2bfloat16_rn(0.0f));
        for (uint32_t r = 0u; r < TM; r++) {
            uint32_t n_st = r + 1u;
            uint32_t n_cm = SEL_K - n_st;
            for (uint32_t k = 0u; k < n_cm; k++) {
                uint32_t slot = (k * 17u + r * 31u) % COMMITTED;
                h_sel_slots[r * KK + k] = slot;
                std::memcpy(h_ref_gathered.data() + (uint64_t(r) * KK + k) * 576u,
                            h_full_kv.data() + uint64_t(slot) * 576u, 576u * 2u);
            }
            for (uint32_t j = 0u; j < n_st; j++) {
                h_sel_slots[r * KK + n_cm + j] = CTX_V6_STAGED_BIT | j;
                std::memcpy(h_ref_gathered.data() + (uint64_t(r) * KK + n_cm + j) * 576u,
                            h_full_kv.data() + uint64_t(COMMITTED + j) * 576u, 576u * 2u);
            }
        }

        __nv_bfloat16 *d_slab = nullptr, *d_stage = nullptr, *d_qabs = nullptr, *d_qpe = nullptr;
        __nv_bfloat16 *d_gkv = nullptr, *d_ref_gkv = nullptr, *d_mla_got = nullptr, *d_mla_ref = nullptr;
        uint32_t *d_gp_tbl = nullptr, *d_sslots = nullptr, *d_scnt = nullptr;
        cudaMalloc(&d_slab,    h_slab.size() * 2ull);
        cudaMalloc(&d_stage,   TM * 576ull * 2ull);
        cudaMalloc(&d_qabs,    h_q_abs.size() * 2ull);
        cudaMalloc(&d_qpe,     h_q_pe.size() * 2ull);
        cudaMalloc(&d_gkv,     TM * KK * 576ull * 2ull);
        cudaMalloc(&d_ref_gkv, TM * KK * 576ull * 2ull);
        cudaMalloc(&d_mla_got, TM * H * 512ull * 2ull);
        cudaMalloc(&d_mla_ref, TM * H * 512ull * 2ull);
        cudaMalloc(&d_gp_tbl,  N_LP * 4ull);
        cudaMalloc(&d_sslots,  TM * KK * 4ull);
        cudaMalloc(&d_scnt,    TM * 4ull);

        cudaMemcpy(d_slab,    h_slab.data(),                         h_slab.size() * 2ull, cudaMemcpyHostToDevice);
        cudaMemcpy(d_stage,   h_full_kv.data() + COMMITTED * 576ull, TM * 576ull * 2ull,   cudaMemcpyHostToDevice);
        cudaMemcpy(d_qabs,    h_q_abs.data(),                        h_q_abs.size() * 2ull, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qpe,     h_q_pe.data(),                         h_q_pe.size() * 2ull,  cudaMemcpyHostToDevice);
        cudaMemcpy(d_ref_gkv, h_ref_gathered.data(),                 h_ref_gathered.size() * 2ull, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gp_tbl,  h_gpages,                              N_LP * 4ull,          cudaMemcpyHostToDevice);
        cudaMemcpy(d_sslots,  h_sel_slots.data(),                    TM * KK * 4ull,       cudaMemcpyHostToDevice);
        cudaMemcpy(d_scnt,    h_sel_cnt.data(),                      TM * 4ull,            cudaMemcpyHostToDevice);

        CtxV6MlaScratch msc{};
        ctx_v6_mla_scratch_init(TM, &msc);
        const __nv_bfloat16* layer_base = d_slab + uint64_t(MLA_IDX) * 256ull * 576ull;
        for (uint32_t r = 0u; r < TM; r++) {
            kimi::launch_comm_v5_kv_select_allgather_row(
                cm, layer_base, STRIDE, MAX_LOCAL_P, d_gp_tbl, N_LP,
                d_stage, TM, d_sslots + uint64_t(r) * KK, d_scnt + r, SEL_K,
                d_gkv + uint64_t(r) * KK * 576ull, COMM_V5_SLOT_AUX, st);
        }
        ctx_v6_mla_attend_gathered(&msc, d_qabs, d_qpe, d_gkv,     d_scnt, KK, TM, d_mla_got, st);
        ctx_v6_mla_attend_gathered(&msc, d_qabs, d_qpe, d_ref_gkv, d_scnt, KK, TM, d_mla_ref, st);
        cudaStreamSynchronize(st);

        std::vector<__nv_bfloat16> h_got(TM * H * 512u), h_ref(TM * H * 512u);
        cudaMemcpy(h_got.data(), d_mla_got, h_got.size() * 2ull, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ref.data(), d_mla_ref, h_ref.size() * 2ull, cudaMemcpyDeviceToHost);
        kv_sel_max_err = 0.0f;
        for (size_t i = 0; i < h_got.size(); i++) {
            kv_sel_max_err = std::max(kv_sel_max_err,
                                      std::fabs(__bfloat162float(h_got[i]) - __bfloat162float(h_ref[i])));
        }

        ctx_v6_mla_scratch_free(&msc);
        cudaFree(d_slab); cudaFree(d_stage); cudaFree(d_qabs); cudaFree(d_qpe);
        cudaFree(d_gkv); cudaFree(d_ref_gkv); cudaFree(d_mla_got); cudaFree(d_mla_ref);
        cudaFree(d_gp_tbl); cudaFree(d_sslots); cudaFree(d_scnt);
        cudaFree(d_ls); cudaFree(d_lp); cudaFree(d_lsl); cudaFree(d_lc);
        cudaFree(d_rs); cudaFree(d_rp); cudaFree(d_rsl); cudaFree(d_rc);
        cudaFree(d_gs); cudaFree(d_gp); cudaFree(d_gsl); cudaFree(d_gc);
    }
    ok_rdma = ok_rdma && (kimi_comm_v5_get_error(comm) == COMM_V5_OK) &&
              (dsa_ag_diffs == 0) && (kv_sel_max_err == 0.0f);

    cudaFree(d_in_acc); cudaFree(d_in_ml); cudaFree(d_ag_acc); cudaFree(d_ag_ml); cudaFree(d_out);
    kimi_comm_v5_shutdown(comm);
    cudaStreamDestroy(st);

    if (pid == 0) _exit(ok_rdma ? 0 : 1);
    int status = 0;
    waitpid(pid, &status, 0);
    bool child_ok = (WIFEXITED(status) && WEXITSTATUS(status) == 0);
    bool ok5 = ok_plan && ok_rdma && child_ok;
    printf("[V8-5] 6-Way Sharded BF16 KV Plan (1M=%.2f GiB/r, 2M=%.2f GiB/r) + 2-Rank RDMA MLA Merge max_err=%.6f -> %s\n",
           gib_1m, gib_2m, max_err, ok5 ? "PASS" : "FAIL");
    printf("[V8-7] 2-Rank Sharded DSA Top-2048 AG diffs=%d + Zero-Head-Mixing Selected-KV MLA (r0 H0..15 vs r1 H16..31) max_err=%.6f -> %s\n",
           dsa_ag_diffs, kv_sel_max_err, ok5 ? "PASS" : "FAIL");
    return ok5 ? 0 : 1;
}

// Engine wrapper of the C=1 adaptive horizon (spec_boost_v7/spec_horizon.hpp) on the static graph buckets with the
// default cost model. `kNoCap` is the largest tree the engine verifies, so only the policy limits the rows;
// the row_cap cases check that the caller's cap (tree budget, remaining context, max_tokens) always wins.
static bool test_c1_verify_budget() {
    constexpr uint32_t kNoCap = DSPARK_MAX_TREE_NODES;
    const auto budget = [](const DSparkDraftTree& t, bool conf, uint32_t row_cap) {
        return kimi::KimiEngine::choose_verify_budget(t, conf, row_cap);
    };
    DSparkDraftTree tree{};
    tree.num_nodes = 12;
    std::fill_n(tree.step_conf, 3, 0.97f);
    for (uint32_t i = 1; i < 6; ++i) tree.path_prob[i] = 1.0f - 0.02f * i;
    // At 2.4 ms per extra row this tail increased the predicted rate.
    // Charge for both rows of each wider verify bucket.
    std::fill_n(tree.path_prob + 6, 6, 0.18f);
    for (uint32_t cap : {6u, 8u, 10u, 12u}) {
        std::fill(tree.path_prob + 6, tree.path_prob + cap, 0.60f);
        if (budget(tree, true, kNoCap) != cap) return false;
        if (budget(tree, true, 8u) != std::min(cap, 8u)) return false;
    }
    if (budget(tree, true, 1u) != 1u) return false;
    tree.num_nodes = 7;
    if (budget(tree, true, kNoCap) != 6) return false;
    tree.num_nodes = 12;
    if (budget(tree, false, kNoCap) != 6) return false;
    // Without a confidence head the default row count still respects a smaller cap.
    if (budget(tree, false, 4u) != 4) return false;
    std::fill_n(tree.step_conf, 3, 0.90f);
    // Confidence product 0.729 is below deep_conf, but path_prob[5] = 0.90 >= deep_entry_p opens the extension.
    if (budget(tree, true, kNoCap) != 12) return false;
    // Both gates closed (path_prob[5] below deep_entry_p and above exit_path_p): the default 6 rows.
    const float keep = tree.path_prob[5];
    tree.path_prob[5] = 0.30f;
    if (budget(tree, true, kNoCap) != 6) return false;
    tree.path_prob[5] = keep;
    tree.step_conf[0] = 0.30f;
    return budget(tree, true, kNoCap) == 4;
}

// Replay the production head on the retained target banks and compare every
// BF16 vocabulary logit against the corresponding scalar decode distribution.
static bool check_wide_logits(kimi::KimiEngine& e, const std::vector<uint16_t>& reference, uint32_t rows) {
    for (uint32_t off = 0; off < rows; off += KIMI_MAX_DECODE_M) {
        const uint32_t n = std::min(rows - off, KIMI_MAX_DECODE_M);
        kimi::AttnResPtrs ptrs{};
        ptrs.num_cands = 1u + std::min(KIMI_MAX_BANK, (e.num_layers + KIMI_ATTN_RES_BLOCK - 1) / KIMI_ATTN_RES_BLOCK);
        for (uint32_t b = 0; b < ptrs.num_cands; ++b) ptrs.cands[b] = e.batch_arena.bank[b] + off * KIMI_HIDDEN;
        kimi::launch_attn_res_norm(ptrs, e.out_res_norm, e.out_res_proj, e.final_norm,
                                  e.norm_bf16, e.norm_fp8, e.norm_sc, nullptr, n, e.stream_main);
        kimi::Fp8Seg seg{e.w_lm_head, e.s_lm_head, e.logits_local, e.vocab_count};
        kimi::launch_mxfp8_gemv_multi(e.norm_fp8, e.norm_sc, &seg, 1, KIMI_HIDDEN, nullptr, n,
                                     nullptr, e.stream_main);
        std::vector<uint16_t> logits(size_t(n) * e.vocab_count);
        if (cudaMemcpyAsync(logits.data(), e.logits_local, logits.size() * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, e.stream_main) != cudaSuccess ||
            cudaStreamSynchronize(e.stream_main) != cudaSuccess ||
            !std::equal(logits.begin(), logits.end(), reference.begin() + size_t(off) * e.vocab_count)) {
            std::fprintf(stderr, "Target logits differ in rows %u..%u\n", off, off + n - 1);
            return false;
        }
    }
    return true;
}

// Seed the copy corpus with real one-row target predictions. Acceptance of
// the entire chain checks every row, including the bonus beyond the last draft.
// The oracle runs past the wide step, so scalar decode then reads the committed
// KDA and KV state after full acceptance as well as after a rejection.
static bool check_wide_copy(KimiFastHandle* h, uint32_t rows, uint32_t mismatch) {
    constexpr uint32_t after = 4;
    const uint32_t want = rows + 1 + after;
    const bool compare_logits = mismatch == 0;
    if (compare_logits && !h->eng->ensure_batch_arena_ready()) return false;
    std::vector<uint32_t> prompt(rows == 64 && mismatch == 1 ? 2561 : 513);
    std::vector<uint16_t> reference(compare_logits ? size_t(rows) * h->eng->vocab_count : 0);
    for (uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = 1000 + i + rows * 513 + mismatch;
    std::vector<uint32_t> oracle;
    uint32_t sid, hit;
    auto acquire = [&]() {
        return kimi_fast_seq_acquire(h, prompt.data(), prompt.size(), 42, 0, 1, want,
                                     &sid, &hit) == KIMI_BATCH_OK;
    };
    if (!acquire()) return false;
    KimiBatchSeqResult r{};
    for (uint32_t step = 0; oracle.size() < want && step < want + 10; ++step) {
        h->eng->invalidate_dspark_prime();
        if (kimi_fast_batch_step(h, &sid, 1, &r) || r.status || r.num_tokens > 1) return false;
        if (r.num_tokens) {
            if (compare_logits && !oracle.empty() && oracle.size() <= rows &&
                cudaMemcpy(reference.data() + (oracle.size() - 1) * h->eng->vocab_count, h->eng->logits_local,
                           h->eng->vocab_count * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            oracle.push_back(r.tokens[0]);
        }
    }
    if (oracle.size() != want || kimi_fast_seq_release(h, sid) || !acquire()) return false;
    do {
        if (kimi_fast_batch_step(h, &sid, 1, &r) || r.status) return false;
    } while (r.flags & KIMI_BATCH_RES_PREFILLING);
    if (r.num_tokens != 1 || r.tokens[0] != oracle[0]) return false;
    // The corpus ends at the last draft, so the copy proposes exactly `rows` rows.
    std::vector<uint32_t> corpus(prompt.end() - 8, prompt.end());
    corpus.insert(corpus.end(), oracle.begin(), oracle.begin() + rows);
    if (mismatch) corpus[8 + mismatch] = (oracle[mismatch] + 1) % KIMI_VOCAB;
    if (sam_grace_ingest_corpus(h->eng->sam_ctx, corpus.data(), corpus.size()) != KIMI_FAST_OK)
        return false;
    uint32_t tail[1][KIMI_BATCH_TAIL_TOKENS]{};
    if (kimi_fast_batch_step_wide(h, &sid, 1, &r, tail) || r.status ||
        r.drafted_tokens != rows - 1 || r.num_tokens != (mismatch ? mismatch : rows)) return false;
    if (compare_logits && !check_wide_logits(*h->eng, reference, rows)) return false;
    uint32_t pos = 1;
    for (uint32_t i = 0; i < r.num_tokens; ++i, ++pos) {
        uint32_t token = i < KIMI_BATCH_MAX_STEP_TOKENS ? r.tokens[i] : tail[0][i - KIMI_BATCH_MAX_STEP_TOKENS];
        if (token != oracle[pos]) return false;
    }
    // Later scalar steps read only accepted KDA and KV state, after any rejection or full acceptance.
    while (pos < oracle.size()) {
        if (kimi_fast_batch_step(h, &sid, 1, &r) || r.status || !r.num_tokens) return false;
        for (uint32_t i = 0; i < r.num_tokens; ++i)
            if (pos >= oracle.size() || r.tokens[i] != oracle[pos++]) return false;
    }
    return kimi_fast_seq_release(h, sid) == KIMI_BATCH_OK;
}

static bool check_wide_concurrency(KimiFastHandle* h, uint32_t concurrency) {
    constexpr uint32_t length = 12;
    std::vector<uint32_t> ids(concurrency), positions(concurrency, 0);
    uint32_t oracle[KIMI_BATCH_MAX_CONCURRENCY][length]{};
    auto acquire = [&](uint32_t index, uint32_t& sid) {
        const uint32_t prompt[] = {101, 202 + index, 303, 404 + 3u * index};
        uint32_t hit;
        return !kimi_fast_seq_acquire(h, prompt, 4, 42, 0, 1, length, &sid, &hit);
    };
    for (uint32_t i = 0; i < concurrency; ++i) {
        uint32_t sid;
        if (!acquire(i, sid)) return false;
        for (auto& expected : oracle[i]) {
            h->eng->invalidate_dspark_prime();
            KimiBatchSeqResult one{};
            if (kimi_fast_batch_step(h, &sid, 1, &one) || one.status || one.num_tokens != 1) return false;
            expected = one.tokens[0];
        }
        if (kimi_fast_seq_release(h, sid)) return false;
    }
    for (uint32_t i = 0; i < concurrency; ++i) if (!acquire(i, ids[i])) return false;
    uint32_t peak_rows = 0, completed = 0;
    for (uint32_t step = 0; step < 32 && !completed; ++step) {
        std::vector<uint32_t> active, indices;
        for (uint32_t i = 0; i < concurrency; ++i)
            if (positions[i] < length) { active.push_back(ids[i]); indices.push_back(i); }
        if (active.empty()) { completed = 1; break; }
        KimiBatchSeqResult results[KIMI_BATCH_MAX_CONCURRENCY]{};
        if (kimi_fast_batch_step(h, active.data(), active.size(), results)) return false;
        uint32_t rows = 0;
        for (uint32_t i = 0; i < active.size(); ++i) {
            const auto& r = results[i];
            if (r.status) return false;
            if (r.num_tokens) rows += 1 + r.drafted_tokens;
            auto& at = positions[indices[i]];
            for (uint32_t j = 0; j < r.num_tokens; ++j)
                if (at >= length || r.tokens[j] != oracle[indices[i]][at++]) return false;
        }
        peak_rows = std::max(rows, peak_rows);
    }
    for (auto id : ids) if (kimi_fast_seq_release(h, id)) return false;
    std::printf("C=%u peak verify rows=%u\n", concurrency, peak_rows);
    // C<=8 stays on the graphed B<=16 path; C=9..16 verify three rows per stream.
#if KIMI_BATCH_DRAFT_TRIM
    if (concurrency > 8) return completed && peak_rows >= 2u * concurrency && peak_rows <= 3u * concurrency;
#endif
    return completed && (concurrency <= 8 ? peak_rows <= KIMI_MAX_DECODE_M : peak_rows == concurrency * 3u);
}

#if KIMI_BATCH_DRAFT_TRIM
// Link-time substitutes at the SAM fusion and observation boundaries of a single real engine step.
struct TrimProbe {
    uint32_t sid, root, observed_nodes = 0, observed_mask = 0;
    SamGraceCtx* sam;
};
static constexpr uint32_t trim_streams = 9;
static TrimProbe* trim_probes;

static TrimProbe* find_trim_probe(const SamGraceCtx* ctx) {
    if (trim_probes)
        for (uint32_t i = 0; i < trim_streams; ++i)
            if (trim_probes[i].sam == ctx) return trim_probes + i;
    return nullptr;
}

extern "C" decltype(sam_grace_fuse_tree_skeleton_floor) __real_sam_grace_fuse_tree_skeleton_floor;
extern "C" decltype(sam_grace_observe_path) __real_sam_grace_observe_path;

// Batched fusion calls sam_grace_fuse_tree_skeleton_floor (spec_boost_v7/seq_sam.hpp), the C=1 path
// sam_grace_fuse_tree: both are substituted for the probed contexts.
static KimiFastStatus fake_trim_fusion(TrimProbe* p, DSparkDraftTree* tree, SamFuseStats* stats);
#endif

#if KIMI_BATCH_DRAFT_TRIM || (KIMI_TURBO_EDV_SPECIAL_GUARD && KIMI_TURBO_CONTROL_VETO)
extern "C" decltype(sam_grace_fuse_tree) __real_sam_grace_fuse_tree;
extern "C" KimiFastStatus __wrap_sam_grace_fuse_tree(const SamGraceCtx* ctx, const uint32_t* history,
        uint32_t len, uint32_t budget, uint32_t greedy, DSparkDraftTree* tree, KimiStepState* state,
        SamFuseStats* stats) {
#if KIMI_TURBO_EDV_SPECIAL_GUARD && KIMI_TURBO_CONTROL_VETO
    if (edv_special_test::probe_child != UINT32_MAX && budget >= 3 && tree && stats && !state)
        return edv_special_test::propose(*tree, *stats);
#endif
#if KIMI_BATCH_DRAFT_TRIM
    if (auto* p = find_trim_probe(ctx); p && budget == 3 && stats) return fake_trim_fusion(p, tree, stats);
#endif
    return __real_sam_grace_fuse_tree(ctx, history, len, budget, greedy, tree, state, stats);
}
#endif

#if KIMI_BATCH_DRAFT_TRIM
extern "C" KimiFastStatus __wrap_sam_grace_fuse_tree_skeleton_floor(const SamGraceCtx* ctx,
        const uint32_t* history, uint32_t len, uint32_t budget, uint32_t greedy, DSparkDraftTree* tree,
        KimiStepState* state, SamFuseStats* stats, uint32_t skeleton_min_window) {
    auto* p = find_trim_probe(ctx);
    if (!p || budget != 3 || !stats)
        return __real_sam_grace_fuse_tree_skeleton_floor(ctx, history, len, budget, greedy, tree, state, stats,
                                                         skeleton_min_window);
    return fake_trim_fusion(p, tree, stats);
}

static KimiFastStatus fake_trim_fusion(TrimProbe* p, DSparkDraftTree* tree, SamFuseStats* stats) {
    tree->num_nodes = 3;
    for (uint32_t j = 1; j <= 2; ++j) {
        tree->tokens[j] = 1000 + 3 * p->sid + j;
        tree->parents[j] = int32_t(j - 1);
        tree->depths[j] = j;
        tree->ancestor_mask[j] = (2u << j) - 1u;
        tree->draft_prob[j] = j == 2 && p == trim_probes + 1 ? 0.05f : 0.9f;
        tree->path_prob[j] = tree->draft_prob[j] * (j == 1 ? 1.f : tree->path_prob[1]);
    }
    tree->expected_accepted = tree->path_prob[1] + tree->path_prob[2];
    *stats = {};
    stats->sam_nodes_added = 2;
    stats->sam_node_mask = 6;
    return KIMI_FAST_OK;
}

extern "C" void __wrap_sam_grace_observe_path(SamGraceCtx* ctx, uint32_t mask, uint32_t nodes,
                                              const uint32_t* path, uint32_t accepted) {
    if (auto* p = find_trim_probe(ctx)) {
        p->observed_nodes = nodes;
        p->observed_mask = mask;
    }
    __real_sam_grace_observe_path(ctx, mask, nodes, path, accepted);
}

static bool check_engine_trim(KimiFastHandle* h) {
    // Capture all five draft inputs from the five-layer single-device target.
    for (uint32_t i = 0; i < DSPARK_NUM_TAPS; ++i) h->eng->dspark.tap_layers[i] = i + 1;
    uint32_t ids[trim_streams];
    TrimProbe probes[trim_streams]{};
    KimiBatchSeqResult results[trim_streams]{};
    for (uint32_t i = 0; i < trim_streams; ++i) {
        const uint32_t prompt[] = {101, 200 + i, 303, 400 + i};
        uint32_t hit;
        if (kimi_fast_seq_acquire(h, prompt, 4, 42, 0, 1, 64, &ids[i], &hit)) return false;
    }
    for (uint32_t step = 0; step < 16; ++step) {
        bool ready = true;
        for (uint32_t i = 0; i < trim_streams; ++i) {
            const auto& m = h->eng->batch_seqs[ids[i]];
            const auto* sam = h->eng->seq_sams.get(ids[i]);
            probes[i].sid = ids[i];
            probes[i].root = m.next_input_token;
            probes[i].sam = sam ? sam->sam : nullptr;
            ready &= m.in_decode && m.dspark_slot >= 0 && m.dspark_pending_n && probes[i].sam;
        }
        trim_probes = ready ? probes : nullptr;
        const int rc = kimi_fast_batch_step(h, ids, trim_streams, results);
        trim_probes = nullptr;
        if (rc) return false;
        for (const auto& result : results) if (result.status) return false;
        if (!ready) continue;
        const auto& hs = *h->eng->batch_arena.h_staging;
        if (hs.meta.total_rows != 26 || hs.meta.num_seqs != trim_streams) {
            std::fprintf(stderr, "expected 26 rows across 9 streams, got %u across %u\n",
                         hs.meta.total_rows, hs.meta.num_seqs);
            return false;
        }
        uint32_t start = 0;
        for (uint32_t i = 0; i < trim_streams; ++i) {
            const uint32_t n = i == 1 ? 2 : 3;
            const auto& p = probes[i];
            if (hs.meta.seq_id[i] != p.sid || hs.meta.row_start[i] != start || hs.meta.row_count[i] != n ||
                results[i].drafted_tokens != n - 1 || p.observed_nodes != n || p.observed_mask != (1u << n) - 2) {
                std::fprintf(stderr, "seq %u expected %u rows and SAM mask %#x, staged %u, observed %u/%#x\n",
                             p.sid, n, (1u << n) - 2, hs.meta.row_count[i], p.observed_nodes, p.observed_mask);
                return false;
            }
            for (uint32_t j = 0; j < n; ++j)
                if (hs.toks[start + j] != (j == 0 ? p.root : 1000 + 3 * p.sid + j)) return false;
            start += n;
        }
        for (uint32_t sid : ids) if (kimi_fast_seq_release(h, sid)) return false;
        std::puts("batch-trim engine passed: 27 -> 26 rows, retained tokens and SAM masks matched");
        return true;
    }
    return false;
}
#endif

static int test_wide_verify(bool trim_only = false) {
#if KIMI_BATCH_DRAFT_TRIM
    if (trim_only && setenv("KIMI_FAST_LAYERS", "5", 1) != 0) return 1;
#endif
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = 1;
    cfg.max_context = 4096;
    cfg.enable_dspark = 1;
    KimiFastHandle* raw = nullptr;
    if (kimi_fast_init(&cfg, &raw) != KIMI_FAST_OK) return 1;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> h(raw, kimi_fast_free);
#if KIMI_BATCH_DRAFT_TRIM
    if (trim_only) {
        if (check_engine_trim(raw)) return 0;
        std::fprintf(stderr, "batch-trim engine fixture failed\n");
        return 1;
    }
#else
    (void)trim_only;
#endif
    for (uint32_t rows : {24u, 32u, 48u, 64u}) {
        for (uint32_t mismatch : {1u, 0u, rows / 2u}) {
            if (!check_wide_copy(raw, rows, mismatch)) {
                std::fprintf(stderr, "Wide copy parity failed at B=%u mismatch=%u\n", rows, mismatch);
                return 1;
            }
        }
    }
    for (uint32_t c : {4u, 6u, 8u, 16u}) if (!check_wide_concurrency(raw, c)) return 1;
    std::puts("Wide greedy verification passed");
    return 0;
}

#if KIMI_TREE_D2_SIBLING
// Supply the production tree kernel with a deterministic depth-2 rejection. The
// runner-up is the real target's second greedy token at this committed prefix.
struct D2Fixture {
    __nv_bfloat16 markov[DSPARK_VOCAB * DSPARK_MARKOV_RANK];
    __nv_bfloat16 conf_w[DSPARK_CONF_IN_DIM];
    uint32_t ids[DSPARK_BLOCK_SIZE * DSPARK_SHORTLIST_K];
    float logits[DSPARK_BLOCK_SIZE * DSPARK_SHORTLIST_K];
    float base_conf[DSPARK_BLOCK_SIZE];
    DSparkDraftTree tree;
    uint32_t sibling_plus_one;
    uint32_t inject;
};

static KimiStepState d2_root_step(uint32_t kv, uint32_t root) {
    KimiStepState step{};
    step.active_rows = 1u;
    step.flags = 1u;
    step.kv_len = step.positions[0] = kv;
    step.tree_parent[0] = -1;
    step.ancestor_mask[0] = 1u;
    step.tokens[0] = root;
    return step;
}

static bool d2_greedy_step(KimiFastHandle* h, uint32_t kv, uint32_t root, uint32_t& next) {
    const auto step = d2_root_step(kv, root);
    uint32_t count = 0u;
    return kimi_fast_step_verify(h, &step, &next, &count) == KIMI_FAST_OK && count == 1u && next < KIMI_VOCAB;
}

// A high-window build also exercises a confidence above the .9999 proposal-weight ceiling.
static float fixture_root_logit() {
    return kimi::dspark::kD2MinP1 > .9f ? std::log(.99998f / .00002f) : std::log(9.f);
}

static void set_d2_shortlist(D2Fixture& f, const uint32_t* ref) {
    std::fill_n(f.ids, DSPARK_BLOCK_SIZE * DSPARK_SHORTLIST_K, 0xFFFFFFFFu);
    std::fill_n(f.logits, DSPARK_BLOCK_SIZE * DSPARK_SHORTLIST_K, -1e38f);
    for (uint32_t d = 0; d < DSPARK_BLOCK_SIZE; ++d) {
        const uint32_t off = d * DSPARK_SHORTLIST_K;
        f.ids[off] = d == 0 ? ref[1] : (ref[2] + 1u) % DSPARK_VOCAB;
        f.logits[off] = 0.f;
        f.base_conf[d] = d ? std::log(9.f) : fixture_root_logit();
    }
    f.ids[DSPARK_SHORTLIST_K + 1u] = ref[2];
    f.logits[DSPARK_SHORTLIST_K + 1u] = -1.f;
    f.base_conf[1] = 0.f;  // p2 = 0.50
}

static bool build_d2_fixture(D2Fixture& f, uint32_t kv, uint32_t cap, const uint32_t* ref,
                             bool enabled, DSparkDraftTree& tree, double& median_us, cudaStream_t stream) {
    using namespace kimi::dspark;
    set_d2_shortlist(f, ref);
    GpuTreeBuildParams p{};
    p.root_token = ref[0];
    p.root_kv_len = kv;
    p.budget_B = cap;
    p.width_W = 2u;
    p.block_size = p.depth_D = DSPARK_BLOCK_SIZE;
    p.full_vocab = DSPARK_VOCAB;
    p.use_conf = p.adaptive = 1u;
    f.sibling_plus_one = 0u;
    p.reserve_d2_sibling = enabled ? &f.sibling_plus_one : nullptr;
    double samples[15]{};
    for (unsigned it = 0; it < 18; ++it) {
        const auto start = std::chrono::steady_clock::now();
        launch_dspark_build_spectree_gpu(p, f.ids, f.logits, f.markov, f.markov, f.conf_w, f.base_conf, &f.tree, stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        if (it >= 3) samples[it - 3] = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - start).count();
    }
    std::sort(samples, samples + 15);
    median_us = samples[7];
    tree = f.tree;
    const bool reserve = enabled && d2_in_window(tree.step_conf[0], tree.step_conf[1]);
    return tree.beam_passes_used == 1u && tree.num_nodes == cap &&
           tree.parent_top1_tok[0] == ref[1] && tree.parent_top1_tok[1] != ref[2] &&
           (d2_verified_row(tree, f.sibling_plus_one) != 0u) == reserve;
}

// With four rows the root alternative outranks either depth-2 child. With six
// rows and one root child, both depth-2 children should have a depth-3 child.
static bool check_d2_frontier(D2Fixture& f, cudaStream_t stream) {
    using namespace kimi::dspark;
    const uint32_t ref[] = {7, 11, 13};
    for (uint32_t cap : {4u, 6u}) {
        set_d2_shortlist(f, ref);
        GpuTreeBuildParams p{};
        p.root_token = ref[0];
        p.budget_B = cap;
        p.width_W = 2;
        p.depth_D = p.block_size = 3;
        p.full_vocab = DSPARK_VOCAB;
        p.use_conf = p.use_margin_irls = 1;
        p.adaptive = cap == 4;
        p.reserve_d2_sibling = &f.sibling_plus_one;
        // IRLS slope zero makes each intercept the effective parent log-odds.
        p.irls_intercepts[0] = cap == 4 ? std::log(.701f / .299f) : std::log(.99998f / .00002f);
        p.irls_intercepts[1] = cap == 4 ? std::log(.251f / .749f) : 0.f;
        if (cap == 4) {
            f.ids[1] = 15;
            f.logits[1] = -1.f;
        }
        launch_dspark_build_spectree_gpu(p, f.ids, f.logits, f.markov, f.markov, f.conf_w, f.base_conf, &f.tree, stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        const auto& t = f.tree;
        const bool eligible = d2_in_window(t.parent_cal_prob[0], t.parent_cal_prob[1]);
        if (eligible != bool(f.sibling_plus_one) || t.num_nodes != cap) return false;
        if (eligible && (t.parents[2] != 1 || t.parents[3] != 1 || t.tokens[3] != ref[2])) return false;
        if (cap == 6 && (t.draft_prob[1] != .9999f || t.parent_cal_prob[0] <= .99995f ||
            std::count(t.parents + 1, t.parents + cap, 2) != 1 ||
            std::count(t.parents + 1, t.parents + cap, 3) != 1)) return false;
    }
    return true;
}

// Check the same lossless child walk used by C=1, commit exactly those KV/KDA
// rows and compare the following greedy predictions with the single-row oracle.
static bool commit_d2_fixture(KimiFastHandle* h, const DSparkDraftTree& t, const uint32_t* ref, uint32_t sibling_row) {
    const bool enabled = sibling_row != 0u;
    uint32_t draft[KIMI_MAX_DECODE_M], path[KIMI_MAX_DECODE_M], accepted, bonus;
    if (dspark_tree_verify_lossless(nullptr, h->eng->h_pinned_tokens, KIMI_VOCAB, &t, DSPARK_VERIFY_GREEDY,
            0.f, 1.f, 0u, 0u, t.root_kv_len, draft, path, &accepted, &bonus) != KIMI_FAST_OK ||
        accepted != 1u + enabled || !std::equal(draft, draft + accepted, ref + 1) ||
        bonus != ref[accepted + 1u] || (enabled && path[2] != sibling_row) ||
        kimi_fast_commit(h, 0u, path, accepted + 1u) != KIMI_FAST_OK) return false;
    for (uint32_t pos = accepted + 1u; pos < 4u; ++pos) {
        uint32_t next;
        if (!d2_greedy_step(h, t.root_kv_len + pos, ref[pos], next) || next != ref[pos + 1u]) return false;
    }
    return true;
}

static bool time_d2_shape(KimiFastHandle* h, D2Fixture& f, uint32_t kv, uint32_t cap) {
    auto& e = *h->eng;
    std::vector<uint32_t> prompt(kv);
    for (uint32_t i = 0; i < kv; ++i) prompt[i] = 1000u + (i * 257u) % 25000u;
    uint32_t ref[5]{};
    if (kimi_fast_prefill_chunk(h, 0u, prompt.data(), kv, 0u, ref) != KIMI_FAST_OK || ref[0] >= KIMI_VOCAB) return false;
    for (uint32_t i = 1; i < 5; ++i) {
        if (!d2_greedy_step(h, kv + i - 1u, ref[i - 1u], ref[i])) return false;
    }
    double us[2][15]{}, tree_us[2]{};
    uint32_t rows[2]{}, rescues[2]{};
    for (unsigned v = 0; v < 2; ++v) {
        uint32_t root;
        if (kimi_fast_prefill_chunk(h, 0u, prompt.data(), kv, 0u, &root) != KIMI_FAST_OK || root != ref[0]) return false;
        DSparkDraftTree t{};
        if (!build_d2_fixture(f, kv, cap, ref, v != 0, t, tree_us[v], e.stream_main)) return false;
        t.num_nodes = std::min(t.num_nodes, e.choose_verify_budget(t, true, cap, kv < KIMI_IDX_KEEP, false));
        rows[v] = t.num_nodes;
        const uint32_t alt = kimi::dspark::d2_verified_row(t, f.sibling_plus_one);
        const uint32_t expected_count = alt ? 3u : 2u;
        if (v && kimi::spec_boost::spec_horizon_cost_is_default() &&
            kimi::dspark::d2_in_window(t.step_conf[0], t.step_conf[1]) && !alt) return false;
        KimiStepState step{};
        if (spec_boost_sync_step_state(&t, 1u, &step) != KIMI_FAST_OK) return false;
        // A multi-row external tree stages state until explicit commit, so every replay sees the same prefix.
        for (unsigned it = 0; it < 18; ++it) {
            uint32_t tokens[KIMI_MAX_DECODE_M], count = 0;
            if (cudaMemsetAsync(e.d_out_tokens, 0xff, rows[v] * sizeof(uint32_t), e.stream_main) != cudaSuccess ||
                cudaStreamSynchronize(e.stream_main) != cudaSuccess) return false;
            const auto start = std::chrono::steady_clock::now();
            if (kimi_fast_step_verify(h, &step, tokens, &count) != KIMI_FAST_OK) return false;
            const auto elapsed = std::chrono::steady_clock::now() - start;
            if (count != expected_count || !std::equal(tokens, tokens + count, ref + 1)) return false;
            if (it >= 3) {
                us[v][it - 3] = std::chrono::duration<double, std::micro>(elapsed).count();
                if (alt && count >= 3 && tokens[1] == t.tokens[alt]) ++rescues[v];
            }
        }
        if (rescues[v] != (alt ? 15u : 0u) || !commit_d2_fixture(h, t, ref, alt)) return false;
        std::sort(us[v], us[v] + 15);
    }
    std::printf("C=1 kv=%u cap=%u rows=%u/%u tree_us=%.1f/%.1f verify_us=%.1f/%.1f d2_rescues=%u/%u token_diffs=0\n",
                kv, cap, rows[0], rows[1], tree_us[0], tree_us[1], us[0][7], us[1][7], rescues[0], rescues[1]);
    return true;
}

// The deterministic shortlist enters at the drafter's normal graph-safe merge callback.
// Graph parameters (including reservation), selection, verification and commit come from the engine.
static D2Fixture* d2_probe = nullptr;
static bool d2_captured = false;

__global__ void replace_d2_shortlist(const D2Fixture* f, uint32_t* ids, float* scores) {
    const unsigned i = blockIdx.x * DSPARK_SHORTLIST_K + threadIdx.x;
    if (f->inject) {
        ids[i] = f->ids[i];
        scores[i] = f->logits[i];
    }
}

extern "C" decltype(dspark_tree_init) __real_dspark_tree_init;
extern "C" KimiFastStatus __wrap_dspark_tree_init(const DSparkWeightsRef* weights, uint32_t rows, DSparkTreeCtx** ctx) {
    if (!d2_probe) return __real_dspark_tree_init(weights, rows, ctx);
    DSparkWeightsRef w = *weights;
    w.markov_w2 = d2_probe->markov;
    w.shortlist_merge_user = d2_probe;
    w.shortlist_merge_fn = [](void* data, uint32_t* ids, float* scores, float*, uint32_t n, cudaStream_t stream) {
        cudaStreamCaptureStatus capture{};
        if (n > DSPARK_BLOCK_SIZE || cudaStreamIsCapturing(stream, &capture) != cudaSuccess) return -1;
        d2_captured = capture == cudaStreamCaptureStatusActive;
        replace_d2_shortlist<<<n, DSPARK_SHORTLIST_K, 0, stream>>>(static_cast<D2Fixture*>(data), ids, scores);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    };
    w.callbacks_graph_safe = 1u;
    w.agree_batch_launch = [](void*, KimiFastStatus rc, uint8_t*) { return rc; };
    w.check_draft_status = [](void*, KimiFastStatus rc) { return rc; };
    return __real_dspark_tree_init(&w, rows, ctx);
}

static bool capture_d2_taps(kimi::KimiEngine& e) {
    if (!e.has_dspark_ctx() || !e.graphs_captured || e.num_layers != DSPARK_NUM_TAPS) return false;
    for (uint32_t i = 0; i < DSPARK_NUM_TAPS; ++i) e.dspark.tap_layers[i] = i + 1;
    // Init records only the scalar graph. Re-record it before the first prefill or decode.
    auto& scalar = e.verify_graphs[0][0];
    if (cudaGraphExecDestroy(scalar.exec) != cudaSuccess) return false;
    scalar.exec = nullptr;
    e.graphs_captured = false;
    return e.capture_graphs();
}

// Compare the five inputs passed to the next draft with the target's rescued row.
struct D2TapCheck {
    uint16_t expected[DSPARK_NUM_TAPS][KIMI_HIDDEN];
    uint32_t pos;
    bool consumed;
};
static D2TapCheck* d2_tap_check = nullptr;

extern "C" decltype(dspark_tree_draft_step_5ptrs) __real_dspark_tree_draft_step_5ptrs;
extern "C" KimiFastStatus __wrap_dspark_tree_draft_step_5ptrs(DSparkTreeCtx* ctx, const __nv_bfloat16* const taps[],
        uint32_t n, uint32_t pos, uint32_t root, const DSparkDraftConfig* cfg, KimiStepState* state,
        DSparkDraftTree* tree, DSparkStepTiming* timing, cudaStream_t stream) {
#if KIMI_SHORT_SUFFIX_DECODE_PASS
    suffix_probe_check(taps, n, pos, root, stream);
#endif
    if (auto* check = d2_tap_check) {
        if (n != 3 || pos != check->pos) return KIMI_FAST_ERR_INVALID_ARG;
        uint16_t actual[KIMI_HIDDEN];
        for (unsigned i = 0; i < DSPARK_NUM_TAPS; ++i) {
            if (cudaMemcpy(actual, taps[i] + 2 * KIMI_HIDDEN, sizeof(actual), cudaMemcpyDeviceToHost) != cudaSuccess ||
                std::memcmp(actual, check->expected[i], sizeof(actual))) return KIMI_FAST_ERR_CUDA;
        }
        check->consumed = true;
        d2_tap_check = nullptr;
    }
    return __real_dspark_tree_draft_step_5ptrs(ctx, taps, n, pos, root, cfg, state, tree, timing, stream);
}

static bool snapshot_d2_taps(kimi::KimiEngine& e, unsigned row, D2TapCheck& check) {
    if (e.pending_dspark_ctx_preproj || e.pending_dspark_taps != 3) return false;
    for (unsigned i = 0; i < DSPARK_NUM_TAPS; ++i) {
        const auto* src = e.dspark_taps + (16 * i + row) * KIMI_HIDDEN;
        auto& tap = check.expected[i];
        if (cudaMemcpy(tap, src, sizeof(tap), cudaMemcpyDeviceToHost) != cudaSuccess ||
            std::none_of(std::begin(tap), std::end(tap), [](uint16_t v) { return v && v != 0xffffu; })) return false;
    }
    return true;
}

static void set_d2_estimator(kimi::KimiEngine& e, uint32_t sid) {
    auto est = kimi::spec_boost::margin_irls_prior();
    est.slope = 0.f;
    est.intercepts[0] = fixture_root_logit();
    est.intercepts[1] = 0.f;
    dspark_tree_set_acceptance_estimator(e.dspark_ctx, &est, 1u);
    if (auto* seq = e.seq_irls(sid)) *seq = est;
}

// Give the copy index a prior occurrence of the last 15 tokens and of the next greedy token.
// The target, scheduler positions and DSpark/SAM history keep their real prefilled state.
static void seed_d2_wide_transition(std::vector<uint32_t>& history, uint32_t next) {
    std::copy(history.end() - 15, history.end(), history.begin() + 4);
    history[19] = next;
}

static bool replay_d2_scheduler(KimiFastConfig cfg, D2Fixture& f, const std::vector<uint32_t>& prompt,
                                const std::vector<uint32_t>& ref, bool wide) {
    cfg.enable_dspark = 1u;
    d2_probe = &f;
    KimiFastHandle* raw = nullptr;
    if (kimi_fast_init(&cfg, &raw) != KIMI_FAST_OK || !raw) return false;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> h(raw, kimi_fast_free);
    auto& e = *raw->eng;
    if (!capture_d2_taps(e) || e.sampling_temp != 0.f || !e.sam_enabled || !e.sam_bypass_enabled) return false;
    e.sam_bypass_enabled = wide;
    e.dspark_cfg.budget_B = 4;
    uint32_t sid, hit;
    if (kimi_fast_seq_acquire(raw, prompt.data(), prompt.size(), 42, 0, 1, ref.size(), &sid, &hit)) return false;
    KimiBatchSeqResult r{};
    do {
        if (kimi_fast_batch_step(raw, &sid, 1, &r) || r.status) return false;
    } while (r.flags & KIMI_BATCH_RES_PREFILLING);
    if (r.num_tokens != 1 || r.tokens[0] != ref[0]) return false;
    set_d2_estimator(e, sid);
    set_d2_shortlist(f, ref.data());
    if (wide) {
        f.ids[0] = (ref[1] + 1) % DSPARK_VOCAB;
        seed_d2_wide_transition(e.batch_seqs[sid].all_tokens, ref[1]);
    }
    f.inject = 1;
    d2_captured = false;
    uint32_t tail[1][KIMI_BATCH_TAIL_TOKENS]{};
    if (cudaMemsetAsync(e.dspark_taps, 0xff, DSPARK_NUM_TAPS * 16 * KIMI_HIDDEN * 2, e.stream_main) != cudaSuccess ||
        kimi_fast_batch_step_wide(raw, &sid, 1, &r, tail) || r.status || !d2_captured ||
        cudaDeviceSynchronize() != cudaSuccess) return false;
    f.inject = 0;
    const auto& t = e.prev_draft_tree;
    const uint32_t reserved = dspark_tree_reserved_d2_token(e.dspark_ctx);
    const uint32_t row = kimi::dspark::d2_verified_row(t, reserved);
    if (!e.has_prev_draft_tree || t.root_kv_len != prompt.size() || t.beam_passes_used != 1 ||
        r.num_tokens != (wide ? 1u : 3u) || !std::equal(r.tokens, r.tokens + r.num_tokens, ref.begin() + 1)) return false;
    if (wide) {
        auto& bet = e.batch_seqs[sid].copy_bet;
        if (reserved || bet.match != 15 || !bet.held ||
            kimi_fast_batch_step_wide(raw, &sid, 1, &r, tail) || r.status || bet.held || bet.match != 16 ||
            r.drafted_tokens < 16 || !r.num_tokens) return false;
        std::puts("scheduler wide match=15/16 d2_reserved=0");
    } else {
        D2TapCheck check{};
        check.pos = prompt.size() + 3;
        SchedSeqInfo info{};
        if (!row || t.tokens[row] != ref[2] || sched_v7_seq_info(e.sched, sid, &info) ||
            info.committed_pos != check.pos || !snapshot_d2_taps(e, row, check)) return false;
        // Continue with the model's real Markov head and the ordinary acceptance prior.
        if (cudaMemcpy(f.markov, e.dspark.markov_w2, sizeof(f.markov), cudaMemcpyDefault) != cudaSuccess) return false;
        const auto prior = kimi::spec_boost::margin_irls_prior_for_prompt(prompt.size());
        dspark_tree_set_acceptance_estimator(e.dspark_ctx, &prior, 1u);
        if (auto* seq = e.seq_irls(sid)) *seq = prior;
        d2_tap_check = &check;
        for (size_t seen = 4; seen < ref.size(); seen += r.num_tokens) {
            if (kimi_fast_batch_step(raw, &sid, 1, &r) || r.status || !r.num_tokens || r.num_tokens > ref.size() - seen ||
                !std::equal(r.tokens, r.tokens + r.num_tokens, ref.begin() + seen)) return false;
        }
        if (!check.consumed) return false;
        std::printf("scheduler greedy tokens=%zu token_diffs=0 d2_rescues=1 committed_row=%u taps=5\n", ref.size(), row);
    }
    return kimi_fast_seq_release(raw, sid) == KIMI_BATCH_OK;
}

static int test_d2_sibling() {
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = 1;
    cfg.max_context = 4096;
    KimiFastHandle* raw = nullptr;
    if (kimi_fast_init(&cfg, &raw) != KIMI_FAST_OK || !raw) return 1;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> h(raw, kimi_fast_free);
    if (!raw->eng->graphs_captured || raw->eng->ctx_pools.empty() || raw->eng->kda_states.empty() ||
        !raw->eng->w_lm_head || !raw->eng->final_norm || raw->eng->sampling_temp != 0.f) return 1;
    D2Fixture* f = nullptr;
    if (cudaMallocManaged(&f, sizeof(*f)) != cudaSuccess) return 1;
    const auto release = [](D2Fixture* ptr) { cudaFree(ptr); };
    std::unique_ptr<D2Fixture, decltype(release)> storage(f, release);
    if (cudaMemset(f, 0, sizeof(*f)) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 1;
    if (!check_d2_frontier(*f, raw->eng->stream_main)) return 1;
    for (const uint32_t kv : {64u, 2560u}) {
        for (const uint32_t cap : {4u, 6u}) {
            if (!time_d2_shape(raw, *f, kv, cap)) {
                std::fprintf(stderr, "depth-2 sibling parity failed at kv=%u cap=%u\n", kv, cap);
                return 1;
            }
        }
    }
    std::vector<uint32_t> prompt(96), reference;
    for (uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = 1000u + i * 7u;
    uint32_t hit;
    if (!run_single_seq(raw, prompt, 42, 0, 64, reference, hit)) return 1;
    h.reset();
    return replay_d2_scheduler(cfg, *f, prompt, reference, true) &&
           replay_d2_scheduler(cfg, *f, prompt, reference, false) ? 0 : 1;
}
#endif

#if KIMI_HORIZON_CONF_FLOOR
// Replay a target tree pass against the same committed prefix each time. The dynamic pass
// overwrites staged KV and KDA tree logs, so neither variant advances the starting state.
static bool time_floor_shape(kimi::KimiEngine& e, uint32_t kv, uint32_t root, float p1,
                             uint32_t cap, uint32_t expected_rows) {
    using namespace kimi::spec_boost;
    DSparkDraftTree tree{};
    tree.num_nodes = 4;
    tree.root_kv_len = kv;
    tree.beam_passes_used = 1;
    tree.step_conf[0] = .2f;
    for (uint32_t i = 0; i < tree.num_nodes; ++i) {
        tree.tokens[i] = i ? 100u + i : root;
        tree.parents[i] = int32_t(i) - 1;
        tree.depths[i] = i;
        tree.ancestor_mask[i] = (2u << i) - 1u;
        tree.draft_prob[i] = i == 0 ? 1.f : (i == 1 ? p1 : .05f);
        tree.path_prob[i] = i ? tree.path_prob[i - 1] * tree.draft_prob[i] : 1.f;
    }
    SpecHorizonPolicy policy{};
    policy.static_buckets = false;
    const uint32_t widths[] = {spec_horizon_rows<false>(tree, true, cap, policy),
                               e.choose_verify_budget(tree, true, cap, false, false)};
    if (widths[1] < 1u || widths[1] > widths[0] || widths[0] > std::min(cap, tree.num_nodes) ||
        (spec_horizon_cost_is_default() && (widths[0] != std::min(cap, 3u) || widths[1] != expected_rows))) {
        std::fprintf(stderr, "Unexpected widths for p1=%.2f cap=%u: %u -> %u\n", p1, cap, widths[0], widths[1]);
        return false;
    }
    double us[2][15]{};
    for (unsigned it = 0; it < 18; ++it) {
        uint32_t tokens[2][4]{};
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned v = (it + j) % 2;
            tree.num_nodes = widths[v];
            KimiStepState step{};
            if (spec_boost_sync_step_state(&tree, 1u, &step) != KIMI_FAST_OK ||
                !e.upload_step_state(step) ||
                cudaMemsetAsync(e.d_out_tokens, 0xff, widths[v] * sizeof(uint32_t), e.stream_main) != cudaSuccess ||
                cudaStreamSynchronize(e.stream_main) != cudaSuccess) return false;
            const auto start = std::chrono::steady_clock::now();
            if (e.run_dynamic_ctx_v6_pass(step, true) != KIMI_FAST_OK ||
                cudaStreamSynchronize(e.stream_main) != cudaSuccess) return false;
            if (it >= 3) us[v][it - 3] = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start).count();
            if (cudaMemcpy(tokens[v], e.d_out_tokens, widths[v] * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            for (uint32_t row = 0; row < widths[v]; ++row) {
                if (tokens[v][row] >= KIMI_VOCAB) {
                    std::fprintf(stderr, "Invalid prediction %u at M=%u row=%u iteration=%u\n",
                                 tokens[v][row], widths[v], row, it);
                    return false;
                }
            }
        }
        if (!std::equal(tokens[1], tokens[1] + widths[1], tokens[0])) {
            std::fprintf(stderr, "Shared predictions differ for M=%u -> %u on iteration %u\n", widths[0], widths[1], it);
            return false;
        }
    }
    for (auto& samples : us) std::sort(samples, samples + 15);
    std::printf("dynamic kv=%u p1=%.2f old_M=%u new_M=%u old_us=%.1f new_us=%.1f\n",
                kv, p1, widths[0], widths[1], us[0][7], us[1][7]);
    return true;
}

static std::vector<uint32_t> floor_prompt() {
    std::vector<uint32_t> prompt(2560);
    for (uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = 1000u + (i * 257u) % 25000u;
    return prompt;
}

static int test_conf_floor() {
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = 1;
    cfg.max_context = 4096;
    KimiFastHandle* raw = nullptr;
    if (kimi_fast_init(&cfg, &raw) != KIMI_FAST_OK || !raw) return 1;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> h(raw, kimi_fast_free);
    if (!raw->eng->graphs_captured || raw->eng->ctx_pools.empty() ||
        !raw->eng->w_lm_head || !raw->eng->final_norm || raw->eng->sampling_temp != 0.f) {
        std::fprintf(stderr, "The confidence-floor test requires a loaded target head, dynamic DSA and greedy sampling\n");
        return 1;
    }
    const auto prompt = floor_prompt();
    const uint32_t kv = uint32_t(prompt.size());
    uint32_t root;
    if (kimi_fast_prefill_chunk(raw, 0u, prompt.data(), kv, 0u, &root) != KIMI_FAST_OK) return 1;
    return time_floor_shape(*raw->eng, kv, root, .04f, 4u, 1u) &&
           time_floor_shape(*raw->eng, kv, root, .04f, 2u, 1u) &&
           time_floor_shape(*raw->eng, kv, root, .29f, 4u, 2u) &&
           time_floor_shape(*raw->eng, kv, root, .30f, 4u, 3u) ? 0 : 1;
}

// Pin the draft confidence to sigmoid(-12) on every rank. Even the cheapest supported
// row costs more than the expected gain of these children. These two tensors belong
// to the process-local drafter.
static bool fix_draft_confidence(kimi::KimiEngine& e) {
    if (!e.dspark_ctx || !e.dspark.conf_w || !e.dspark.conf_b) return false;
    dspark_tree_enable_margin_irls(e.dspark_ctx, 0u, 0u);
    const __nv_bfloat16 bias = __float2bfloat16(-12.f);
    return cudaMemsetAsync(e.dspark.conf_w, 0, (DSPARK_HIDDEN + DSPARK_MARKOV_RANK) * sizeof(bias),
                           e.stream_main) == cudaSuccess &&
           cudaMemcpyAsync(e.dspark.conf_b, &bias, sizeof(bias), cudaMemcpyHostToDevice, e.stream_main) == cudaSuccess &&
           cudaStreamSynchronize(e.stream_main) == cudaSuccess;
}

static bool check_floor_commits(KimiFastHandle* h, const std::vector<uint32_t>& prompt,
                                const std::vector<uint32_t>& greedy) {
    uint32_t sid, hit;
    const uint32_t kv = uint32_t(prompt.size());
    // Four tokens leave a three-row budget after prefill. Stop after reading the token
    // predicted from the newly committed root and its successor.
    if (kimi_fast_seq_acquire(h, prompt.data(), kv, 0, 0.f, 1.f, 4u, &sid, &hit) != KIMI_BATCH_OK) return false;
    bool ok = greedy.size() == 3u && hit == 0u;
    uint32_t seen = 0;
    for (uint32_t step = 0; ok && seen < 3u && step < kv + 3u; ++step) {
        KimiBatchSeqResult r{};
        if (kimi_fast_batch_step(h, &sid, 1u, &r) != KIMI_BATCH_OK || r.status != KIMI_BATCH_OK) {
            ok = false;
            break;
        }
        if (!r.num_tokens) continue;  // intermediate prefill chunk
        SchedSeqInfo info{};
        ok = r.num_tokens == 1u && r.tokens[0] < KIMI_VOCAB && r.tokens[0] == greedy[seen] &&
             r.kv_pos == kv + seen && sched_v7_seq_info(h->eng->sched, sid, &info) == SCHED_OK &&
             info.committed_pos == r.kv_pos;
        if (seen == 1u) {
            const auto& tree = h->eng->prev_draft_tree;
            const auto& state = h->eng->last_host_state;
            // Trimming shortens num_nodes in place. The two populated suffix slots prove
            // DSpark actually proposed a three-row chain before it was shortened.
            const bool had_chain = tree.depths[1] == 1u && tree.parents[1] == 0 &&
                                   tree.depths[2] == 2u && tree.parents[2] == 1 && tree.path_prob[2] > 0.f;
            ok = ok && had_chain && h->eng->has_prev_draft_tree && tree.beam_passes_used && tree.root_kv_len == kv &&
                 tree.num_nodes == 1u && state.kv_len == kv && state.active_rows == 1u &&
                 state.accepted_count == 1u && state.accepted_path[0] == 0u && r.drafted_tokens == 0u;
        }
        if (!ok) std::fprintf(stderr, "TP6 token %u: greedy=%u actual=%u count=%u kv=%u active=%u\n",
                              seen, greedy[seen], r.tokens[0], r.num_tokens, r.kv_pos, h->eng->last_host_state.active_rows);
        ++seen;
    }
    return kimi_fast_seq_release(h, sid) == KIMI_BATCH_OK && ok && seen == 3u;
}

static bool run_floor_tp6_phase(KimiFastConfig cfg, std::vector<uint32_t>& greedy) {
    KimiFastHandle* raw = nullptr;
    if (kimi_fast_init(&cfg, &raw) != KIMI_FAST_OK || !raw) return false;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> h(raw, kimi_fast_free);
    auto& e = *raw->eng;
    if (!e.has_ctrl || !e.comm) return false;
    uint8_t ready = e.sharded_kv && e.rdma_enabled && !e.comm_mem.loopback_mode && e.sched &&
                    e.graphs_captured && !e.ctx_pools.empty() && !e.kda_states.empty() && e.w_lm_head && e.final_norm &&
                    (!cfg.enable_dspark || fix_draft_confidence(e));
    uint8_t all_ready = 0;
    if (!kimi_comm_v5_ctrl_allreduce_and_bytes(e.comm, &ready, &all_ready, 1u) || !all_ready) {
        std::fprintf(stderr, "TP6 test requires sharded RDMA, target weights and a writable draft confidence head\n");
        return false;
    }
    if (cfg.rank) return kimi_fast_run_follower(raw) == KIMI_FAST_OK;
    const auto prompt = floor_prompt();
    if (cfg.enable_dspark) return check_floor_commits(raw, prompt, greedy);
    uint32_t hit = 0;
    return run_single_seq(raw, prompt, 0u, 0.f, 3u, greedy, hit) && hit == 0u;
}

static int test_conf_floor_tp6(const char* rank, const char* peers, const char* verbs) {
    if (std::strlen(rank) != 1 || rank[0] < '0' || rank[0] > '5' || !*peers || !*verbs) return 1;
    setenv("KIMI_FAST_SHARDED_KV", "1", 1);
    setenv("KIMI_FAST_KV_POOL_TOKENS", "8192", 1);
    setenv("KIMI_FAST_SAM", "0", 1);
    setenv("KIMI_FAST_SPEC_BUDGET", "3", 1);
    setenv("KIMI_FAST_SPEC_WIDTH", "1", 1);
    setenv("KIMI_FAST_SPEC_DEPTH", "2", 1);
    KimiFastConfig cfg{};
    cfg.rank = uint32_t(rank[0] - '0');
    cfg.world_size = 6;
    cfg.peers = peers;
    cfg.rdma_devs = verbs;
    cfg.pack_path = get_model_dir();
    cfg.max_context = 4096;
    std::vector<uint32_t> greedy;
    const bool reference_ok = run_floor_tp6_phase(cfg, greedy);
    // All ranks boot a fresh scheduler and prefix cache for the speculative run.
    cfg.enable_dspark = 1u;
    const bool floor_ok = run_floor_tp6_phase(cfg, greedy);
    if (!reference_ok || !floor_ok) return 1;
    if (!cfg.rank) std::printf("TP6 M=3 -> 1 root committed; following greedy token=%u\n", greedy[2]);
    return 0;
}
#endif

#if KIMI_DSPARK_CTX_WITH_TIP
// Run through the batch ABI so the pending boundary row, release hook, radix
// match and first draft exercise the same state transitions as serving.
static bool tip_prefill(KimiFastHandle* h, const std::vector<uint32_t>& tokens,
                        uint32_t expected_hit, uint32_t& sid) {
    uint32_t hit = 0;
    if (kimi_fast_seq_acquire(h, tokens.data(), uint32_t(tokens.size()), 42, 0.f, 1.f, 16, &sid, &hit) ||
        hit != expected_hit) return false;
    KimiBatchSeqResult res{};
    for (size_t step = 0; step <= tokens.size() / SCHED_PAGE_TOKENS + 1; ++step) {
        if (kimi_fast_batch_step(h, &sid, 1, &res) || res.status) return false;
        if (res.num_tokens) return res.num_tokens == 1 && res.kv_pos == tokens.size();
    }
    return false;
}

static bool tip_first_tree(const KimiFastConfig& cfg, bool warm, DSparkDraftTree& tree) {
    KimiFastHandle* raw = nullptr;
    if (kimi_fast_init(&cfg, &raw) != KIMI_FAST_OK || !raw) return false;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> handle(raw, kimi_fast_free);
    auto& eng = *raw->eng;
    if (!eng.dspark_ctx || !eng.use_prefill_v7) return false;
    constexpr uint32_t tip = SCHED_PAGE_TOKENS;
    std::vector<uint32_t> prompt(tip + 300);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1000 + i;
    uint32_t sid;
    if (warm) {
        std::vector<uint32_t> prefix(prompt.begin(), prompt.begin() + tip);
        if (!tip_prefill(raw, prefix, 0, sid) || eng.pending_dspark_taps != 1 ||
            kimi_fast_seq_release(raw, sid)) return false;
        const uint64_t node = eng.batch_seqs[sid].previous_draft_tip;
        if (!dspark_tree_has_tip(eng.dspark_ctx, node, tip)) return false;
        std::vector<uint32_t> other(DSPARK_SLIDING_WINDOW + SCHED_PAGE_TOKENS);
        for (size_t i = 0; i < other.size(); ++i) other[i] = 12000 + i;
        if (!tip_prefill(raw, other, 0, sid) || kimi_fast_seq_release(raw, sid)) return false;
    }
    if (!tip_prefill(raw, prompt, warm ? tip : 0, sid) || eng.pending_dspark_taps != 1) return false;
    KimiBatchSeqResult res{};
    if (kimi_fast_batch_step(raw, &sid, 1, &res) || res.status || !res.drafted_tokens ||
        !eng.has_prev_draft_tree || eng.prev_draft_tree.root_kv_len != prompt.size()) return false;
    tree = eng.prev_draft_tree;
    return kimi_fast_seq_release(raw, sid) == KIMI_BATCH_OK;
}

static int test_tip_release_reacquire() {
    static_assert(kimi::KIMI_DSPARK_DRAFT_W6A8);
    setenv("KIMI_FAST_LAYERS", "4", 1);
    setenv("KIMI_FAST_PREFILL_V7", "1", 1);
    setenv("KIMI_FAST_PF_V7_CHUNK_M", "256", 1);
    setenv("KIMI_FAST_SAM", "0", 1);
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = 1;
    cfg.max_context = 2560;
    cfg.enable_dspark = 1;
    DSparkDraftTree cold{}, warm{};
    const bool ok = tip_first_tree(cfg, false, cold) && tip_first_tree(cfg, true, warm) &&
                    !std::memcmp(&cold, &warm, sizeof(cold));
    std::printf("[tip-serving] W6A8 release, ring overwrite, radix hit, first draft %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
#endif

#if KIMI_LONE_DECODER_FAST_PATH
// One staged key in an eight-way split leaves seven empty partials. Each head sees
// the same finite score (about -2e30) and must reproduce the key's unit latent value.
static bool lone_mla_extreme(kimi::KimiEngine& e) {
    constexpr uint32_t width = KIMI_HEADS_TP6 * KIMI_KV_LATENT;
    const auto one = __float2bfloat16_rn(1.0f);
    std::vector<__nv_bfloat16> q(width, __float2bfloat16_rn(-2e30f / (512.0f * 0.07216878365f)));
    std::vector<__nv_bfloat16> kv(CTX_V6_MLA_DIM, one);
    auto& ba = e.batch_arena;
    auto* key = ba.stage_mla;
    KimiStepState step{};
    step.active_rows = step.ancestor_mask[0] = 1u;
    CtxV6BatchSeqMlaDesc desc{};
    desc.d_stage_mla = key;
    desc.row_count = desc.staged_mla_count = desc.include_staged = 1u;
    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(e.mla_q_nope, q.data(), width * sizeof(one), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(e.mla_q_rope, 0, KIMI_HEADS_TP6 * KIMI_ROPE_DIM * sizeof(one)) != cudaSuccess ||
        cudaMemcpy(key, kv.data(), kv.size() * sizeof(one), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(e.d_state, &step, sizeof(step), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ba.d_batch_mla_descs, &desc, sizeof(desc), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(ba.d_row_seq_map, 0, sizeof(uint32_t)) != cudaSuccess) return false;

    std::vector<__nv_bfloat16> baseline(width), actual(width), expected(width, one);
    if (ctx_v6_tree_mla_attend_partial_batched(nullptr, 0, ba.d_batch_mla_descs, ba.d_row_seq_map, 1, 1,
            1, &e.mla_scratch, e.mla_q_nope, e.mla_q_rope, e.mla_out_lat, nullptr, nullptr, 0) != KIMI_FAST_OK ||
        cudaMemcpy(baseline.data(), e.mla_out_lat, width * sizeof(one), cudaMemcpyDeviceToHost) != cudaSuccess ||
        std::memcmp(baseline.data(), expected.data(), width * sizeof(one))) return false;
    for (uint32_t cap : {1u, 2048u}) {
        if (cudaMemset(e.mla_out_lat, 0, width * sizeof(one)) != cudaSuccess) return false;
        kimi::launch_mla_dsa_decode(e.mla_q_nope, e.mla_q_rope, nullptr, nullptr, nullptr, cap, 0,
            e.mla_out_lat, e.d_state, 1, 0, e.mla_part_acc, e.mla_part_ml, key);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpy(actual.data(), e.mla_out_lat, width * sizeof(one), cudaMemcpyDeviceToHost) != cudaSuccess ||
            std::memcmp(actual.data(), baseline.data(), width * sizeof(one))) return false;
    }
    return true;
}

// Both lanes start from the same batched prefill. Keep both resident while one runs
// to its token limit. Include the mirror flush a subsequent prefill slice would need.
struct LoneDecodeSample {
    uint32_t tokens[KIMI_MAX_DECODE_M]{};
    KimiTokenLogprob logprobs[KIMI_MAX_DECODE_M]{};
    std::vector<uint16_t> logits;
    uint32_t drafted = 0, accepted = 0;
    uint32_t steps = 0;
    double us = 0;
};

static bool time_lone_decode(KimiFastHandle* h, uint32_t sid, uint32_t peer, bool fast,
                             uint32_t pos, uint32_t count, LoneDecodeSample& sample) {
    auto& e = *h->eng;
    SchedSeqInfo before{}, after{};
    if (!count || count > KIMI_MAX_DECODE_M || sched_v7_seq_info(e.sched, peer, &before) != SCHED_OK ||
        cudaDeviceSynchronize() != cudaSuccess)
        return false;
    const auto start = std::chrono::steady_clock::now();
    uint32_t emitted = 0;
    bool saw_c1 = false;
    while (emitted < count) {
        KimiBatchSeqResult r{};
        const uint32_t to_page = SCHED_PAGE_TOKENS - (pos + emitted) % SCHED_PAGE_TOKENS;
        const bool expect_c1 = fast && count - emitted < to_page;
        const auto* seq_storage = e.batch_seqs[sid].last_logprobs.data();
        const auto* engine_storage = e.last_step_logprobs.data();
        int rc = fast ? kimi_fast_batch_step(h, &sid, 1, &r) : e.exec_batched_forward_v8(&sid, 1, &r);
        if (rc || r.status || r.seq_id != sid || !r.num_tokens || r.num_tokens > count - emitted ||
            r.kv_pos != pos + emitted + r.num_tokens || (e.c1_mirror_seq_id == sid) != expect_c1)
            return false;
        saw_c1 |= e.c1_mirror_seq_id == sid;
        std::copy_n(r.tokens, r.num_tokens, sample.tokens + emitted);
        if (e.batch_seqs[sid].top_logprobs) {
            if (expect_c1 && (e.last_step_logprobs.data() != seq_storage ||
                              e.batch_seqs[sid].last_logprobs.data() != engine_storage)) return false;
            uint32_t n = 0;
            if (kimi_fast_seq_step_logprobs(h, sid, sample.logprobs + emitted, r.num_tokens, &n) ||
                n != r.num_tokens) return false;
        }
        emitted += r.num_tokens;
        if (bool(r.flags & KIMI_BATCH_RES_FINISHED) != (emitted == count)) return false;
        sample.drafted += r.drafted_tokens;
        sample.accepted += r.accepted_draft_tokens;
        ++sample.steps;
    }
    if (fast && (!saw_c1 || e.flush_c1_mirror_to_sched(e.stream_main) != KIMI_BATCH_OK)) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    sample.us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    if (count == 1) {
        sample.logits.resize(e.vocab_count);
        if (cudaMemcpy(sample.logits.data(), e.logits_local, e.vocab_count * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    }
    return sched_v7_seq_info(e.sched, peer, &after) == SCHED_OK && before.committed_pos == after.committed_pos &&
           before.kda_root_slot == after.kda_root_slot && before.kda_root_gen == after.kda_root_gen;
}

static bool same_device_bytes(const void* a, const void* b, size_t bytes) {
    std::vector<uint8_t> left(bytes), right(bytes);
    return cudaMemcpy(left.data(), a, bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(right.data(), b, bytes, cudaMemcpyDeviceToHost) == cudaSuccess && left == right;
}

// Compare the entire committed KDA / convolution roots and every newly committed MLA / DSA row.
static bool lone_decode_state_equal(kimi::KimiEngine& e, const uint32_t (&ids)[2], uint32_t pos, uint32_t end) {
    SchedSeqInfo info[2]{};
    std::vector<uint32_t> pages[2];
    for (unsigned i = 0; i < 2; ++i) {
        uint32_t n = 0;
        if (sched_v7_seq_info(e.sched, ids[i], &info[i]) != SCHED_OK || info[i].committed_pos != end ||
            info[i].kda_root_slot == SCHED_INVALID_SLOT) return false;
        pages[i].resize(info[i].num_kv_pages);
        if (sched_v7_get_seq_pages_host(e.sched, ids[i], pages[i].data(), info[i].num_kv_pages, &n) != SCHED_OK ||
            n < (end + SCHED_PAGE_TOKENS - 1) / SCHED_PAGE_TOKENS) return false;
    }
    auto same_root = [&](auto* slab, size_t stride) {
        return slab && same_device_bytes(slab + info[0].kda_root_slot * stride, slab + info[1].kda_root_slot * stride,
                                         stride * sizeof(*slab));
    };
    if (!same_root(sched_v7_get_kda_state_slab(e.sched), e.kda_states.size() * SCHED_KDA_STATE_FLOATS) ||
        !same_root(sched_v7_get_kda_conv_slab(e.sched), e.kda_states.size() * SCHED_KDA_CONV_ELEMS)) return false;
    while (pos < end) {
        const uint32_t lp = pos / SCHED_PAGE_TOKENS, off = pos % SCHED_PAGE_TOKENS;
        const uint32_t rows = std::min(end - pos, SCHED_PAGE_TOKENS - off);
        const uint32_t world = e.sharded_kv ? e.cfg.world_size : 1u;
        if (world > 1u && (!(pages[0][lp] & SCHED_PAGE_REPL_BIT) || !(pages[1][lp] & SCHED_PAGE_REPL_BIT)))
            return false;
        for (size_t layer = 0; layer < e.ctx_pools.size(); ++layer) {
            auto row = [&](unsigned i) {
                return (sched_page_local_index(pages[i][lp], world) * e.ctx_pools.size() + layer) * SCHED_PAGE_TOKENS + off;
            };
            auto same_kv = [&](const __nv_bfloat16* slab, size_t width) {
                return slab && same_device_bytes(slab + row(0) * width, slab + row(1) * width,
                                                 rows * width * sizeof(*slab));
            };
            if (!same_kv(sched_v7_get_mla_kv_slab(e.sched), 576u) ||
                !same_kv(sched_v7_get_dsa_kv_slab(e.sched), KIMI_IDX_DIM)) return false;
        }
        pos += rows;
    }
    return true;
}

static bool lone_decode_shape(KimiFastHandle* h, uint32_t length, float temp, uint32_t count, bool& all_match) {
    std::vector<uint32_t> prompt(length);
    for (uint32_t i = 0; i < length; ++i) prompt[i] = 1000u + (23u * i + length) % 40000u;
    double times[2][15]{};
    uint32_t steps[2]{};
    uint32_t drafted[2]{}, accepted[2]{};
    bool parity = true;
    for (unsigned trial = 0; trial < 18; ++trial) {
        uint32_t ids[2]{}, hit = 0;
        for (auto& sid : ids)
            if (kimi_fast_seq_acquire(h, prompt.data(), length, 42, temp, 1, count + 1, &sid, &hit)) return false;
        for (uint32_t i = 0; ; ++i) {
            KimiBatchSeqResult r[2]{};
            if (i >= length || kimi_fast_batch_step(h, ids, 2, r) || r[0].status || r[1].status ||
                r[0].kv_pos != r[1].kv_pos || r[0].num_tokens != r[1].num_tokens) return false;
            if (r[0].num_tokens) {
                if (r[0].kv_pos != length || r[0].num_tokens != 1 || r[0].tokens[0] != r[1].tokens[0]) return false;
                break;
            }
        }
        if (temp > 0) {
            for (auto sid : ids) if (kimi_fast_seq_set_logprobs(h, sid, 3u)) return false;
        }
        LoneDecodeSample samples[2]{};
        for (unsigned k = 0; k < 2; ++k) {
            const unsigned lane = (trial + k) % 2;
            if (!time_lone_decode(h, ids[lane], ids[1 - lane], lane == 1, length, count, samples[lane])) return false;
            if (trial >= 3) {
                times[lane][trial - 3] = samples[lane].us;
                steps[lane] += samples[lane].steps;
                drafted[lane] += samples[lane].drafted;
                accepted[lane] += samples[lane].accepted;
            }
        }
        const bool tokens = std::equal(samples[0].tokens, samples[0].tokens + count, samples[1].tokens);
        const bool logits = samples[0].logits == samples[1].logits;
        const bool lp = !temp || std::memcmp(samples[0].logprobs, samples[1].logprobs,
                                             count * sizeof(KimiTokenLogprob)) == 0;
        const bool state = lone_decode_state_equal(*h->eng, ids, length, length + count);
        if (parity && !(tokens && logits && lp && state)) {
            std::fprintf(stderr, "ctx=%u trial=%u parity tokens=%d logits=%d logprobs=%d state=%d\n",
                         length, trial, int(tokens), int(logits), int(lp), int(state));
            parity = false;
        }
        for (auto sid : ids) if (kimi_fast_seq_release(h, sid)) return false;
    }
    if (length == 32 && (!drafted[0] || !accepted[0] || !drafted[1] || !accepted[1])) {
        std::fprintf(stderr, "Missing speculative coverage: drafted=%u/%u accepted=%u/%u\n",
                     drafted[0], drafted[1], accepted[0], accepted[1]);
        parity = false;
    }
    for (auto& t : times) std::sort(t, t + 15);
    std::printf("%s ctx=%u T=%.2f tokens=%u batch_us=%.1f c1_us=%.1f steps_per_run=%.2f/%.2f\n",
                parity ? "PASS" : "FAIL", length, temp, count, times[0][7], times[1][7],
                steps[0] / 15., steps[1] / 15.);
    all_match &= parity;
    return true;
}

// Pin the decoder's page checkpoint in a second request. Its first C=1 commit
// must already own a different writeback slot while the mirror is still live.
static bool lone_shared_root(KimiFastHandle* h) {
    auto& e = *h->eng;
    std::vector<uint32_t> prompt(SCHED_PAGE_TOKENS + 1u);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 33000u + i;
    uint32_t sid, peer, hit;
    if (kimi_fast_seq_acquire(h, prompt.data(), SCHED_PAGE_TOKENS, 42, 0, 1, 2, &sid, &hit) || hit) return false;
    KimiBatchSeqResult r{};
    if (kimi_fast_batch_step(h, &sid, 1, &r) || r.status || r.num_tokens != 1 ||
        kimi_fast_seq_acquire(h, prompt.data(), prompt.size(), 42, 0, 1, 2, &peer, &hit) ||
        hit != SCHED_PAGE_TOKENS) return false;
    SchedSeqInfo old{}, pinned{}, live{};
    if (sched_v7_seq_info(e.sched, sid, &old) || sched_v7_seq_info(e.sched, peer, &pinned) ||
        old.kda_root_slot != pinned.kda_root_slot ||
        kimi_fast_batch_step(h, &sid, 1, &r) || r.status || r.num_tokens != 1 ||
        e.c1_mirror_seq_id != sid || sched_v7_seq_info(e.sched, sid, &live) ||
        sched_v7_seq_info(e.sched, peer, &pinned) || live.kda_root_slot == old.kda_root_slot ||
        pinned.kda_root_slot != old.kda_root_slot || pinned.kda_root_gen != old.kda_root_gen) return false;
    if (kimi_fast_batch_step(h, &peer, 1, &r) || r.status || r.num_tokens != 1) return false;
    return !kimi_fast_seq_release(h, sid) && !kimi_fast_seq_release(h, peer);
}

static bool lone_wide_transition(KimiFastHandle* h) {
    auto& e = *h->eng;
    uint32_t sid, peer, hit;
    std::vector<uint32_t> prompt(160);
    for (uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = 2000u + i;
    if (kimi_fast_seq_acquire(h, prompt.data(), prompt.size(), 42, 0, 1, 128, &sid, &hit) ||
        kimi_fast_seq_acquire(h, prompt.data(), 3, 42, 0, 1, 8, &peer, &hit)) return false;
    KimiBatchSeqResult r{};
    do {
        if (kimi_fast_batch_step(h, &sid, 1, &r) || r.status) return false;
    } while (r.flags & KIMI_BATCH_RES_PREFILLING);
    if (kimi_fast_batch_step(h, &sid, 1, &r) || r.status || !r.num_tokens || e.c1_mirror_seq_id != sid) return false;

    // Seed only proposal history. Keep the live suffix, root and target state from the real narrow step.
    auto& history = e.batch_seqs[sid].all_tokens;
    const std::vector<uint32_t> suffix(history.end() - 24, history.end());
    for (uint32_t start : {0u, 40u, 80u}) {
        for (size_t j = 0; j < suffix.size(); ++j)
            history[start + j] = start == 40u ? suffix[j] : (suffix[j] ^ 2048u);
    }
    auto* sam = e.c1_sam();
    if (!sam) return false;
    sam_grace_reset_session(sam);
    if (sam_grace_ingest_session(sam, history.data(), history.size() - 1) != KIMI_FAST_OK) return false;
    kimi::spec_boost::CopyIndex index;
    uint32_t copy[63], match = 0, src = 0;
    if (index.propose(history, 64, src) ||
        sam_grace_wide_copy(sam, history.data(), history.size(), copy, 63, 1, &match) < 16 || match < 16)
        return false;
    uint32_t tail[1][KIMI_BATCH_TAIL_TOKENS]{};
    if (kimi_fast_batch_step_wide(h, &sid, 1, &r, tail) || r.status || !r.num_tokens ||
        e.batch_seqs[sid].copy_count || e.c1_mirror_seq_id != sid) return false;
    return !kimi_fast_seq_release(h, sid) && !kimi_fast_seq_release(h, peer);
}

// Two decoder peers force the reference burst through batched verification. Dropping the
// extra peer from the request selects the C=1 burst while the same long prompt is sliced.
struct MeshHandoff {
    std::vector<uint32_t> decoder, prefill;
    uint32_t decoder_pos = 0, prefill_pos = 0;
};

static bool run_mesh_handoff(KimiFastHandle* h, uint32_t decoder, uint32_t prefill, uint32_t extra,
                             bool lone, MeshHandoff& output) {
    auto& e = *h->eng;
    uint32_t ids[] = {decoder, prefill, extra};
    const uint32_t burst = e.conc_pf_dec_burst;
    // Two 256-token prefill slices with one full burst between them, then one joint decode.
    for (uint32_t i = 0; i < burst + 3u; ++i) {
        KimiBatchSeqResult r[3]{};
        if (kimi_fast_batch_step(h, ids, lone ? 2 : 3, r)) return false;
        const bool decoding = i > 0 && i <= burst;
        const bool final_slice = i == burst + 1u;
        const bool joint = i == burst + 2u;
        if (r[0].status || r[1].status || (!lone && r[2].status) ||
            r[0].seq_id != decoder || r[1].seq_id != prefill ||
            r[0].num_tokens != uint32_t(decoding || joint) || r[1].num_tokens != uint32_t(final_slice || joint) ||
            (e.c1_mirror_seq_id == decoder) != (lone && decoding)) return false;
        if (!joint && r[1].kv_pos != (final_slice ? 512u : 256u)) return false;
        if (r[0].num_tokens) output.decoder.push_back(r[0].tokens[0]);
        if (r[1].num_tokens) output.prefill.push_back(r[1].tokens[0]);
        output.decoder_pos = r[0].kv_pos;
        output.prefill_pos = r[1].kv_pos;
    }
    return true;
}

static bool check_mesh_handoff(KimiFastHandle* h) {
    uint32_t dec[3], pf[2], hit;
    const uint32_t micro[] = {1000, 1001, 1002, 1003};
    std::vector<uint32_t> prompt(512);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 8192u + i;
    for (auto& id : dec)
        if (kimi_fast_seq_acquire(h, micro, 4, 42, 0, 1, 32, &id, &hit) || hit) return false;
    for (auto& id : pf)
        if (kimi_fast_seq_acquire(h, prompt.data(), prompt.size(), 42, 0, 1, 32, &id, &hit) || hit) return false;
    KimiBatchSeqResult first[3]{};
    if (kimi_fast_batch_step(h, dec, 3, first)) return false;
    for (auto& r : first)
        if (r.status || r.kv_pos != 4 || r.num_tokens != 1 || r.tokens[0] != first[0].tokens[0]) return false;
    MeshHandoff reference, actual;
    if (!run_mesh_handoff(h, dec[0], pf[0], dec[2], false, reference) ||
        !run_mesh_handoff(h, dec[1], pf[1], dec[2], true, actual)) return false;
    return reference.decoder == actual.decoder && reference.prefill == actual.prefill &&
           reference.decoder_pos == actual.decoder_pos && reference.prefill_pos == actual.prefill_pos &&
           !kimi_fast_seq_release(h, dec[2]);
}

// Each follower retains its scheduler state after the public command loop drains at shutdown.
static bool mesh_state_equal(kimi::KimiEngine& e) {
    if (e.active_seq_count() != 4u || cudaDeviceSynchronize() != cudaSuccess) return false;
    for (uint32_t length : {4u, 512u}) {
        uint32_t ids[2], n = 0;
        for (const auto& m : e.batch_seqs) {
            if (m.active && m.prompt_tokens.size() == length) {
                if (n == 2) return false;
                ids[n++] = m.seq_id;
            }
        }
        const uint32_t end = length + (length == 4u ? e.conc_pf_dec_burst + 1u : 1u);
        if (n != 2 || e.batch_seqs[ids[0]].all_tokens != e.batch_seqs[ids[1]].all_tokens ||
            !lone_decode_state_equal(e, ids, 0, end)) return false;
    }
    return true;
}

static int test_lone_mesh(const char* rank_arg, const char* peers, const char* devices) {
    if (std::strlen(rank_arg) != 1 || rank_arg[0] < '0' || rank_arg[0] > '5') return 2;
    setenv("KIMI_FAST_SHARDED_KV", "1", 1);
    setenv("KIMI_FAST_KV_POOL_TOKENS", "8192", 1);
    setenv("KIMI_FAST_PF_V7_CHUNK_M", "256", 1);
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = 6;
    cfg.rank = uint32_t(rank_arg[0] - '0');
    cfg.peers = peers;
    cfg.rdma_devs = devices;
    cfg.max_context = 8192;
    KimiFastHandle* raw = nullptr;
    if (kimi_fast_init(&cfg, &raw) != KIMI_FAST_OK) return 1;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> h(raw, kimi_fast_free);
    if (!raw->eng->has_ctrl || !raw->eng->sharded_kv || !raw->eng->use_prefill_v7) return 1;
    const bool ran = cfg.rank ? kimi_fast_run_follower(raw) == KIMI_FAST_OK : check_mesh_handoff(raw);
    const bool ok = ran && mesh_state_equal(*raw->eng);
    std::printf("%s six-rank decoder/prefill handoff rank=%u\n", ok ? "PASS" : "FAIL", cfg.rank);
    return ok ? 0 : 1;
}

static int test_lone_decoder() {
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = 1;
    cfg.max_context = 8192;
    cfg.enable_dspark = 1;
    KimiFastHandle* raw = nullptr;
    if (kimi_fast_init(&cfg, &raw) != KIMI_FAST_OK) return 1;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> h(raw, kimi_fast_free);
    if (!raw->eng->has_dspark_ctx() || raw->eng->kda_states.empty() || raw->eng->ctx_pools.empty()) return 1;
    for (auto layer : raw->eng->dspark.tap_layers) {
        if (layer > raw->eng->num_layers) {
            std::fprintf(stderr, "Missing DSpark tap layer %u. Run with KIMI_FAST_LAYERS=93.\n", layer);
            return 1;
        }
    }
    if (!lone_mla_extreme(*raw->eng)) { std::fputs("FAIL extreme MLA\n", stderr); return 1; }
    if (!lone_shared_root(raw)) { std::fputs("FAIL shared checkpoint writeback\n", stderr); return 1; }
    if (!lone_wide_transition(raw)) { std::fputs("FAIL narrow-to-wide transition\n", stderr); return 1; }
    bool all_match = true;
    for (uint32_t length : {8u, 32u, 254u, 2046u, 2305u}) {
        uint32_t count = length == 8u ? 1u : (length == 32u ? 16u : 4u);
        if (!lone_decode_shape(raw, length, length == 254u ? 0.8f : 0.0f, count, all_match)) {
            std::fprintf(stderr, "FAIL lone decode ctx=%u\n", length);
            return 1;
        }
    }
    return all_match ? 0 : 1;
}
#endif

#if KIMI_LONGCTX_CTRL_SLIM
#include "longctx_collectives_test.cuh"
#endif
#if KIMI_MLA_LOCAL_MIRROR
#include "test_mla_local_mirror.cuh"
#endif
#if KIMI_MLA_RANK_PARTIAL_LSE
#include "test_rank_partial_lse.cuh"
#endif

// Run the normal batch ABI against the same page-aligned prefix repeatedly. Acquisition, release,
// prefix seeding and the continuation token are outside the timed interval.
static bool suffix_mesh_trial(KimiFastHandle* h, const std::vector<uint32_t>& prompt, uint32_t prefix,
                              float temp, bool check_logprobs, double& us, uint32_t (&tokens)[2]) {
    uint32_t sid, hit;
    if (kimi_fast_seq_acquire(h, prompt.data(), uint32_t(prompt.size()), 42, temp, 1.0f, 8, &sid, &hit) != 0)
        return false;
    bool ok = hit == prefix;
    if (!ok) std::fprintf(stderr, "expected prefix %u, matched %u\n", prefix, hit);
    if (ok && check_logprobs) ok = kimi_fast_seq_set_logprobs(h, sid, 3u) == 0;
    for (unsigned i = 0; ok && i < 2; ++i) {
        KimiBatchSeqResult r{};
        const auto start = std::chrono::steady_clock::now();
        ok = kimi_fast_batch_step(h, &sid, 1u, &r) == 0 && r.status == 0 && r.num_tokens >= 1u;
        if (i == 0u) us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        ok = ok && (i ? r.drafted_tokens > 0u : r.num_tokens == 1u) &&
             r.kv_pos == prompt.size() + (i ? r.num_tokens : 0u) && r.tokens[0] < KIMI_VOCAB;
#if KIMI_SHORT_SUFFIX_DECODE_PASS
        if (ok && i == 0u && prompt.size() - prefix <= KIMI_MAX_DECODE_M) {
            const auto& s = h->eng->last_host_state;
            ok = s.kv_len == prefix && s.active_rows == prompt.size() - prefix && s.accepted_count == s.active_rows;
            for (uint32_t j = 0u; ok && j < s.active_rows; ++j) {
                ok = s.tokens[j] == prompt[prefix + j] && s.positions[j] == prefix + j && s.accepted_path[j] == j;
            }
        }
#endif
        tokens[i] = r.tokens[0];
        if (ok && check_logprobs) {
            KimiTokenLogprob lp[KIMI_MAX_DECODE_M]{};
            uint32_t count = 0u;
            ok = kimi_fast_seq_step_logprobs(h, sid, lp, KIMI_MAX_DECODE_M, &count) == 0 && count == r.num_tokens &&
                 lp[0].token_id == tokens[i] && lp[0].top_k == 3u && std::isfinite(lp[0].logprob);
        }
    }
    return kimi_fast_seq_release(h, sid) == 0 && ok;
}

static bool suffix_mesh_shapes(KimiFastHandle* h, uint32_t prefix) {
    std::vector<uint32_t> prompt(prefix + 1u);
    for (uint32_t i = 0; i < prefix; ++i) prompt[i] = 1000u + ((i * 73u + 17u) % 40000u);
    uint32_t sid, hit;
    if (kimi_fast_seq_acquire(h, prompt.data(), uint32_t(prompt.size()), 42, 0, 1, 1, &sid, &hit) != 0) return false;
    KimiBatchSeqResult seed{};
    do {
        if (kimi_fast_batch_step(h, &sid, 1u, &seed) != 0 || seed.status != 0) return false;
    } while (seed.num_tokens == 0u);
    if (kimi_fast_seq_release(h, sid) != 0) return false;
    for (uint32_t m : {1u, 4u, 8u, 16u, 17u}) {
        prompt.resize(prefix);
        for (uint32_t i = 0; i < m; ++i) prompt.push_back(900u + 13u * i);
        double samples[15], us;
        uint32_t expected[2]{}, got[2]{};
        // Check the final logit row for coupled sampling as well as greedy emission.
        if (!suffix_mesh_trial(h, prompt, prefix, 0.8f, true, us, expected) ||
            !suffix_mesh_trial(h, prompt, prefix, 0.8f, true, us, got) ||
            std::memcmp(expected, got, sizeof(got)) != 0) return false;
        for (int i = -3; i < 15; ++i) {
            if (!suffix_mesh_trial(h, prompt, prefix, 0.0f, false, us, got)) return false;
            if (i == -3) std::copy_n(got, 2, expected);
            if (std::memcmp(expected, got, sizeof(got)) != 0) return false;
            if (i >= 0) samples[i] = us;
        }
        std::sort(samples, samples + 15);
        std::printf("[suffix-mesh] switch=%d prefix=%u M=%u median_us=%.1f first=%u next=%u PASS\n",
                    KIMI_SHORT_SUFFIX_DECODE_PASS, prefix, m, samples[7], got[0], got[1]);
    }
    return true;
}

static int test_short_suffix_mesh(uint32_t rank, const char* peers, const char* verbs) {
    setenv("KIMI_FAST_SAM_BYPASS", "0", 1);
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = 6u;
    cfg.rank = rank;
    cfg.peers = peers;
    cfg.rdma_devs = verbs;
    cfg.max_context = 131072u + 512u;
    cfg.enable_dspark = 1u;
    KimiFastHandle* h = nullptr;
    if (kimi_fast_init(&cfg, &h) != KIMI_FAST_OK) return 1;
    bool ok = h->eng->sharded_kv && h->eng->use_prefill_v7 && h->eng->graphs_captured &&
              h->eng->has_dspark_loaded() && h->eng->has_dspark_ctx();
#if KIMI_SHORT_SUFFIX_DECODE_PASS
    ok = mesh_agree(*h->eng, ok, "loaded drafter and sharded target") &&
         check_suffix_mesh(*h->eng, 32768u) && check_suffix_mesh(*h->eng, 131072u);
#endif
    if (rank) {
        ok = (kimi_fast_run_follower(h) == KIMI_FAST_OK) && ok;
    } else if (ok) {
        ok = suffix_mesh_shapes(h, 32768u) && suffix_mesh_shapes(h, 131072u);
    }
    kimi_fast_free(h);
    return ok ? 0 : 1;
}

#if KIMI_PARTIAL_TIP_CACHE
namespace {
bool tip_read_bytes(std::vector<uint8_t>& dst, const void* src, size_t count) {
    const size_t off = dst.size();
    dst.resize(off + count);
    return cudaMemcpy(dst.data() + off, src, count, cudaMemcpyDeviceToHost) == cudaSuccess;
}

// Use the engine mirror as the oracle. Read a restored scheduler slot before its first writable prepare.
bool tip_state(kimi::KimiEngine& e, uint32_t slot, std::vector<uint8_t>& out) {
    if (cudaDeviceSynchronize() != cudaSuccess || e.kda_states.empty()) return false;
    out.clear();
    for (size_t i = 0; i < e.kda_states.size(); ++i) {
        const float* state = e.kda_states[i];
        const __nv_bfloat16* conv = e.conv_hist[i];
        if (slot != SCHED_INVALID_SLOT) {
            const size_t layer = size_t(slot) * e.kda_states.size() + i;
            state = sched_v7_get_kda_state_slab(e.sched) + layer * SCHED_KDA_STATE_FLOATS;
            conv = sched_v7_get_kda_conv_slab(e.sched) + layer * SCHED_KDA_CONV_ELEMS;
        }
        if (!tip_read_bytes(out, state, SCHED_KDA_STATE_FLOATS * sizeof(*state)) ||
            !tip_read_bytes(out, conv, SCHED_KDA_CONV_ELEMS * sizeof(*conv))) return false;
    }
    return true;
}

bool tip_first_token(KimiFastHandle* h, uint32_t sid, KimiBatchSeqResult& r) {
    do {
        if (kimi_fast_batch_step(h, &sid, 1, &r) || r.status) return false;
    } while (r.flags & KIMI_BATCH_RES_PREFILLING);
    return r.num_tokens == 1;
}

// Produce one scalar decode commit beyond the prompt. all_tokens includes its still-uncommitted prediction.
bool tip_seed_turn(KimiFastHandle* h, const std::vector<uint32_t>& prompt, uint32_t& sid,
                   std::vector<uint32_t>& extension) {
    auto& e = *h->eng;
    sched_v7_prefix_cache_evict_lru(e.sched, UINT64_MAX);
    uint32_t hit;
    KimiBatchSeqResult r{};
    if (kimi_fast_seq_acquire(h, prompt.data(), prompt.size(), 42, 0, 1, 8, &sid, &hit) || hit ||
        !tip_first_token(h, sid, r) || !tip_first_token(h, sid, r) ||
        e.c1_mirror_seq_id != sid || r.kv_pos != prompt.size() + 1u) return false;
    extension = e.batch_seqs[sid].all_tokens;
    return extension.size() == r.kv_pos + 1u;
}

bool tip_continuation(kimi::KimiEngine& e, std::vector<uint8_t>& out) {
    return tip_state(e, SCHED_INVALID_SLOT, out) &&
           tip_read_bytes(out, e.logits_local, e.vocab_count * sizeof(*e.logits_local));
}

bool tip_check_mirror(KimiFastHandle* h, const std::vector<uint32_t>& prompt) {
    auto& e = *h->eng;
    std::vector<uint32_t> extension;
    std::vector<uint8_t> committed, reference, got;
    uint32_t next = 0;
    for (bool interleaved : {true, false}) {
        uint32_t sid, hit;
        SchedSeqInfo info{};
        if (!tip_seed_turn(h, prompt, sid, extension) || !tip_state(e, SCHED_INVALID_SLOT, committed) ||
            sched_v7_seq_info(e.sched, sid, &info) != SCHED_OK || !tip_state(e, info.kda_root_slot, got) ||
            got == committed) return false;
        const uint32_t prior = info.committed_pos;
        if (interleaved) {
            // Continue directly on the committed mirror. This independent single-session writer must first
            // save the batch sequence, so releasing it later also exercises the non-mirrored path.
            if (kimi_fast_prefill_chunk(h, sid + 1u, &extension.back(), 1, prior, &next) ||
                !tip_continuation(e, reference)) return false;
        }
        if (kimi_fast_seq_release(h, sid) ||
            kimi_fast_seq_acquire(h, extension.data(), extension.size(), 42, 0, 1, 8, &sid, &hit) || hit != prior ||
            sched_v7_seq_info(e.sched, sid, &info) != SCHED_OK ||
            !tip_state(e, info.kda_root_slot, got) || got != committed) return false;
        KimiBatchSeqResult r{};
        if (!tip_first_token(h, sid, r) || r.tokens[0] != next ||
            !tip_continuation(e, got) || got != reference || kimi_fast_seq_release(h, sid)) return false;
    }
    return true;
}

bool tip_measure(KimiFastHandle* h, const std::vector<uint32_t>& prompt, bool tips, double& median) {
    std::array<double, 15> samples{};
    for (int rep = -3; rep < int(samples.size()); ++rep) {
        uint32_t sid, hit;
        std::vector<uint32_t> extension;
        if (!tip_seed_turn(h, prompt, sid, extension)) return false;
        // Leave the source's full checkpoints in place in both cases.
        if (!tips && sched_v7_seq_disable_prefix_publish(h->eng->sched, sid) != SCHED_OK) return false;
        const uint32_t prior = uint32_t(extension.size() - 1);
        const uint32_t expected = tips ? prior : prior - prior % SCHED_PAGE_TOKENS;
        KimiBatchSeqResult r{};
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        if (kimi_fast_seq_release(h, sid) ||
            kimi_fast_seq_acquire(h, extension.data(), extension.size(), 42, 0, 1, 8, &sid, &hit) ||
            hit != expected || !tip_first_token(h, sid, r)) return false;
        const auto end = Clock::now();
        if (rep >= 0) samples[rep] = std::chrono::duration<double, std::micro>(end - start).count();
        if (kimi_fast_seq_release(h, sid)) return false;
    }
    std::sort(samples.begin(), samples.end());
    median = samples[samples.size() / 2];
    return true;
}

int test_partial_tip_engine() {
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = 1;
    cfg.max_context = 2048;
    KimiFastHandle* raw = nullptr;
    if (kimi_fast_init(&cfg, &raw) != KIMI_FAST_OK) return 1;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> h(raw, kimi_fast_free);
    for (uint32_t tail : {1u, 127u, 255u}) {
        std::vector<uint32_t> prompt(SCHED_PAGE_TOKENS + tail - 1u);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1000 + (i * 73 + 17) % 40000;
        double block_us = 0, tip_us = 0;
        if (!tip_check_mirror(raw, prompt) || !tip_measure(raw, prompt, false, block_us) ||
            !tip_measure(raw, prompt, true, tip_us)) {
            std::fprintf(stderr, "[partial-tip-engine] failed at tail=%u\n", tail);
            return 1;
        }
        std::printf("[partial-tip-engine] base=256 tail=%u layers=%u block_us=%.1f tip_us=%.1f byte_diff=0\n",
                    tail, raw->eng->num_layers, block_us, tip_us);
    }
    return 0;
}
}  // namespace
#endif

#if KIMI_COALESCE_COLD_PREFIX
struct PrefixRun {
    std::vector<KimiTokenLogprob> tokens[2];
    uint64_t rows[2]{};
};

static bool read_prefix_result(KimiFastHandle* h, uint32_t sid, const KimiBatchSeqResult& r,
                               std::vector<KimiTokenLogprob>& tokens) {
    if (r.status || r.seq_id != sid || r.num_tokens > KIMI_BATCH_MAX_STEP_TOKENS) return false;
    KimiTokenLogprob lp[KIMI_BATCH_MAX_STEP_TOKENS]{};
    uint32_t n = 0;
    if (kimi_fast_seq_step_logprobs(h, sid, lp, KIMI_BATCH_MAX_STEP_TOKENS, &n) || n != r.num_tokens) return false;
    for (uint32_t j = 0; j < n; ++j) {
        if (lp[j].token_id != r.tokens[j] || lp[j].top_k != 4u || !std::isfinite(lp[j].logprob)) return false;
        tokens.push_back(lp[j]);
    }
    return true;
}

static bool run_cold_prefix_engine(uint32_t leader_len, bool overlap, PrefixRun& run) {
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = 1u;
    cfg.max_context = 1024u;
    KimiFastHandle* h = nullptr;
    if (kimi_fast_init(&cfg, &h) != KIMI_FAST_OK || !h) return false;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> owner(h, kimi_fast_free);
    if (!h->eng->graphs_captured || !h->eng->use_prefill_v7) return false;
    std::vector<uint32_t> leader(leader_len);
    for (uint32_t i = 0; i < leader_len; ++i) leader[i] = 1000u + (i * 73u + 17u) % 40000u;
    auto follower = leader;
    if (leader_len == 256u) follower.resize(265u, 42u);
    constexpr uint32_t samples = 3u;
    auto acquire = [&](const std::vector<uint32_t>& prompt, uint32_t& sid, uint32_t& hit) {
        return kimi_fast_seq_acquire(h, prompt.data(), uint32_t(prompt.size()), 42u, 0.0f, 1.0f, samples, &sid, &hit);
    };

    uint32_t sid[2] = {SCHED_INVALID_SEQ, SCHED_INVALID_SEQ};
    uint32_t hit[2]{};
    auto start = [&](unsigned i) {
        const auto& prompt = i ? follower : leader;
        return !acquire(prompt, sid[i], hit[i]) && hit[i] == (i && (overlap || leader_len == 256u) ? 256u : 0u) &&
               !kimi_fast_seq_set_logprobs(h, sid[i], 4u);
    };
    if (!start(0)) return false;
    if (overlap) {
        uint32_t producer, unused_hit;
        if (acquire(follower, producer, unused_hit) != KIMI_BATCH_ERR_PREFIX_WAIT || producer != sid[0]) return false;
    }
    bool saw_overlap = false;
    for (unsigned step = 0; step < 4 * samples + 8; ++step) {
        uint32_t ids[2], index[2], count = 0;
        for (unsigned i = 0; i < 2; ++i) {
            if (sid[i] == SCHED_INVALID_SEQ) continue;
            index[count] = i;
            ids[count++] = sid[i];
        }
        KimiBatchSeqResult results[2]{};
        if (!count || kimi_fast_batch_step(h, ids, count, results)) return false;
        for (unsigned j = 0; j < count; ++j) {
            const unsigned i = index[j];
            if (!read_prefix_result(h, ids[j], results[j], run.tokens[i]) || run.tokens[i].size() > samples)
                return false;
            if (count == 2 && i == 1 && results[j].num_tokens) saw_overlap = true;
            if (run.tokens[i].size() == samples) {
                run.rows[i] = h->eng->batch_seqs[ids[j]].c1_prefill_rows;
                if (run.rows[i] != (i ? follower : leader).size() - hit[i] ||
                    !(results[j].flags & KIMI_BATCH_RES_FINISHED) || kimi_fast_seq_release(h, ids[j])) return false;
                sid[i] = SCHED_INVALID_SEQ;
            }
        }
        if (step == 0 && run.tokens[0].size() != 1) return false;
        if (run.tokens[0].size() == samples && run.tokens[1].size() == samples) return !overlap || saw_overlap;
        if (sid[1] == SCHED_INVALID_SEQ && run.tokens[1].empty() &&
            (overlap || sid[0] == SCHED_INVALID_SEQ) && !start(1)) return false;
    }
    return false;
}

static bool test_cold_prefix_engine() {
    unsetenv("KIMI_FAST_NVME_CACHE_DIR");
    setenv("KIMI_FAST_LAYERS", "4", 1);
    setenv("KIMI_FAST_PF_V7_CHUNK_M", "512", 1);
    setenv("KIMI_FAST_PREFILL_V7", "1", 1);
    for (uint32_t len : {512u, 256u}) {
        PrefixRun serial, coalesced;
        if (!run_cold_prefix_engine(len, false, serial) || !run_cold_prefix_engine(len, true, coalesced)) {
            std::fprintf(stderr, "[cold-prefix] admission, forward row count or sampling failed for leader=%u\n", len);
            return false;
        }
        for (unsigned seq = 0; seq < 2; ++seq) {
            for (size_t j = 0; j < serial.tokens[seq].size(); ++j) {
                const auto& a = serial.tokens[seq][j];
                const auto& b = coalesced.tokens[seq][j];
                if (a.token_id != b.token_id || std::memcmp(&a.logprob, &b.logprob, sizeof(float)) ||
                    std::memcmp(a.top_token_ids, b.top_token_ids, a.top_k * sizeof(uint32_t)) ||
                    std::memcmp(a.top_logprobs, b.top_logprobs, a.top_k * sizeof(float))) {
                    std::fprintf(stderr, "[cold-prefix] output mismatch leader=%u seq=%u sample=%zu\n", len, seq, j);
                    return false;
                }
            }
        }
        std::printf("[cold-prefix] leader=%u follower_rows=%llu serial_rows=%llu token_logprob_diffs=0\n", len,
                    (unsigned long long)coalesced.rows[1], (unsigned long long)serial.rows[1]);
    }
    return true;
}
#endif

// Two live handles each reserve half of the 16-page pool. Their initial pages alone leave ample room.
static bool test_native_kv_admission() {
    setenv("KIMI_FAST_LAYERS", "4", 1);
    setenv("KIMI_FAST_KV_POOL_TOKENS", "4096", 1);
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = 1;
    cfg.max_context = 2048;
    KimiFastInitOptions opts{sizeof(KimiFastInitOptions), 0, 1};
    KimiFastHandle* raw = nullptr;
    if (kimi_fast_init_v2(&cfg, &opts, &raw) != KIMI_FAST_OK) return false;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> h(raw, kimi_fast_free);
    std::vector<uint32_t> prompt(cfg.max_context, 13);
    auto acquire = [&](uint32_t len, uint32_t outputs, uint32_t& sid) {
        uint32_t hit;
        return kimi_fast_seq_acquire(raw, prompt.data(), len, 0, 0.0f, 1.0f, outputs, &sid, &hit);
    };
    uint32_t a, b, peer;
    if (acquire(cfg.max_context, 2, peer) != KIMI_BATCH_ERR_KV_CAP ||
        acquire(1, cfg.max_context, a) || acquire(1, 0, b) ||
        acquire(1, 1, peer) != KIMI_BATCH_ERR_KV_CAP ||
        kimi_fast_seq_release(raw, a) || acquire(1, 1, peer)) return false;
    KimiBatchSeqResult result{};
    return kimi_fast_batch_step(raw, &peer, 1, &result) == KIMI_BATCH_OK &&
           result.status == KIMI_BATCH_OK && result.num_tokens == 1 && (result.flags & KIMI_BATCH_RES_FINISHED) &&
           kimi_fast_batch_step(raw, &peer, 1, &result) == KIMI_BATCH_ERR_STATE &&
           !kimi_fast_seq_release(raw, peer) && !kimi_fast_seq_release(raw, b);
}

// Save the ordinary scheduler trace in a switch-off build and compare it in the enabled build.
// Each request uses the wide-result ABI. Seed a corpus continuation after three decode steps
// to force a real narrow -> wide -> narrow transition with the same target state in both runs.
static bool serving_chain_trace(KimiFastHandle* h, FILE* trace, unsigned limit, unsigned prompt_size) {
    auto& e = *h->eng;
    std::vector<uint32_t> prompt(prompt_size);
    for (unsigned i = 0; i < prompt_size; ++i) prompt[i] = 1000u + i + limit;
    uint32_t sid, hit;
    if (kimi_fast_seq_acquire(h, prompt.data(), prompt.size(), 42, 0, 1, limit, &sid, &hit)) return false;
    bool saw_wide = false;
    unsigned generated = 0, steps = 0;
#if KIMI_TREE_DEEP_CHAIN
    bool boundaries_aligned = true;
#endif
    while (generated < limit && steps < limit + 8) {
        const auto& seq = e.batch_seqs[sid];
        if (steps == 4 && limit > KIMI_MAX_DECODE_M) {
            const auto& hist = seq.all_tokens;
            std::vector<uint32_t> corpus(hist.end() - 64, hist.end());
            for (unsigned i = 0; i < 24; ++i) corpus.push_back(9000u + i);
            auto* source = e.c1_sam();
            if (!source || sam_grace_ingest_corpus(source, corpus.data(), corpus.size()) != KIMI_FAST_OK)
                return false;
        }
        // Pin both fits in the high-survival regime, including the last 16 output positions.
        DSparkAcceptanceEstimator est{};
        dspark_acceptance_estimator_init(&est, 1, 1);
        est.slope = .01f;
        for (unsigned d = 0; d < DSPARK_IRLS_NUM_BINS; ++d) est.intercepts[d] = 5.f + .35f * d;
        if (auto* per_seq = e.seq_irls(sid)) *per_seq = est;
        else dspark_tree_set_acceptance_estimator(e.dspark_ctx, &est, 1);
#if KIMI_TREE_DEEP_CHAIN
        auto& fit = e.deep_fits[kimi::kIrlsPerSeq ? sid : SCHED_MAX_SEQS];
        fit.slope = est.slope;
        for (unsigned d = 0; d < 7; ++d) fit.intercepts[d] = 5.f + .35f * d;
#endif
        KimiBatchSeqResult r{};
        uint32_t tail[1][KIMI_BATCH_TAIL_TOKENS]{};
        if (kimi_fast_batch_step_wide(h, &sid, 1, &r, tail) || r.status) return false;
        ++steps;
        if (!r.num_tokens) continue;
        const unsigned rows = r.drafted_tokens + 1u;
        saw_wide |= rows > KIMI_MAX_DECODE_M;
        if (r.num_tokens > limit - generated) return false;
        std::printf("scheduler limit=%u offset=%u rows=%u accepted=%u\n", limit, generated, rows, r.num_tokens);
        for (unsigned i = 0; i < r.num_tokens; ++i) {
            const auto token = i < KIMI_BATCH_MAX_STEP_TOKENS ? r.tokens[i] : tail[0][i - KIMI_BATCH_MAX_STEP_TOKENS];
            const unsigned boundary_rows = i ? 0u : rows;
#if KIMI_TREE_DEEP_CHAIN
            unsigned old_token, old_rows;
            if (std::fscanf(trace, "%u%u", &old_token, &old_rows) != 2 || old_token != token) return false;
            if (!i) std::printf("reference offset=%u old_rows=%u new_rows=%u\n", generated, old_rows, rows);
            if (old_rows != boundary_rows) {
                if (limit - generated > KIMI_MAX_DECODE_M || (boundaries_aligned && !e.deep_verify)) return false;
                boundaries_aligned = false;
            }
#else
            if (std::fprintf(trace, "%u %u\n", token, boundary_rows) < 0) return false;
#endif
        }
        generated += r.num_tokens;
    }
    return generated == limit && (limit <= KIMI_MAX_DECODE_M || saw_wide) && !kimi_fast_seq_release(h, sid);
}

static int test_chain_serving(const char* trace_path) {
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = cfg.enable_dspark = 1u;
    cfg.max_context = 4096u;
    KimiFastHandle* raw = nullptr;
    if (kimi_fast_init(&cfg, &raw) != KIMI_FAST_OK || !raw) return 1;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> h(raw, kimi_fast_free);
    auto& e = *raw->eng;
    if (!e.sam_ctx || !e.dspark_ctx || !e.dspark.conf_b || !e.dspark.conf_w || !e.w_lm_head ||
        !e.final_norm || !e.graphs_captured || e.dspark_cfg.width_W != 4u || !e.dspark_taps ||
        cudaMemsetAsync(e.dspark_taps, 0, 5ull * KIMI_MAX_DECODE_M * KIMI_HIDDEN * sizeof(__nv_bfloat16),
                        e.stream_main) != cudaSuccess) return 1;
    std::unique_ptr<FILE, decltype(&std::fclose)> trace(std::fopen(trace_path, KIMI_TREE_DEEP_CHAIN ? "r" : "w"),
                                                         std::fclose);
    if (!trace || !serving_chain_trace(raw, trace.get(), 64, 128) ||
        !serving_chain_trace(raw, trace.get(), 16, 2560)) return 1;
    if (KIMI_TREE_DEEP_CHAIN) {
        unsigned extra;
        return std::fscanf(trace.get(), "%u", &extra) == EOF && !std::ferror(trace.get()) ? 0 : 1;
    }
    return std::fflush(trace.get()) == 0 ? 0 : 1;
}

#if KIMI_TREE_DEEP_CHAIN
struct ChainRun {
    std::vector<uint32_t> tokens;
    std::vector<uint32_t> rows;
    uint32_t expected_first_rows{}, first_depth{};
    double us[15]{};
    uint32_t rows_min = KIMI_MAX_DECODE_M, rows_max = 0, depth_max = 0;
};

// One handle and a fresh prefill for each arm. The single-stream verify API commits its exact accepted path.
static bool run_chain_steps(KimiFastHandle* h, const std::vector<uint32_t>& prompt, bool deep, bool high,
                            size_t compare_tokens, ChainRun& run) {
    auto& e = *h->eng;
    e.deep_rows = deep ? KIMI_TREE_DEEP_CHAIN_MAX_ROWS : 0u;
    uint32_t kv = uint32_t(prompt.size()), root = 0;
    if (kimi_fast_prefill_chunk(h, 0u, prompt.data(), kv, 0u, &root) != KIMI_FAST_OK || root >= KIMI_VOCAB)
        return false;
    DSparkAcceptanceEstimator est{};
    dspark_acceptance_estimator_init(&est, 1u, 1u);
    auto& fit = e.deep_fits[SCHED_MAX_SEQS];
    kimi::dspark::init_deep_fit(fit, UINT32_MAX);
    fit.first_refit = 0;
    fit.refit_interval = 10000;
    fit.slope = est.slope = .01f;
    for (unsigned d = 0; d < 7; ++d) {
        fit.intercepts[d] = (high ? 5.f : -5.f) + .35f * d;
        if (d < DSPARK_IRLS_NUM_BINS) est.intercepts[d] = fit.intercepts[d];
    }
    est.first_refit = 0;
    est.refit_interval = 10000u;
    dspark_tree_set_acceptance_estimator(e.dspark_ctx, &est, 1u);
    run.tokens.reserve(20 * KIMI_MAX_DECODE_M);
    run.tokens.push_back(root);
    uint32_t checked_depths = 0u;
    for (unsigned it = 0; it < 18 || run.tokens.size() < compare_tokens; ++it) {
        KimiStepState step{};
        step.active_rows = step.ancestor_mask[0] = step.flags = 1u;
        step.kv_len = step.positions[0] = kv;
        step.tree_parent[0] = -1;
        step.tokens[0] = root;
        uint32_t emitted[KIMI_MAX_DECODE_M], count = 0;
        const auto start = std::chrono::steady_clock::now();
        if (kimi_fast_step_verify(h, &step, emitted, &count) != KIMI_FAST_OK ||
            cudaStreamSynchronize(e.stream_main) != cudaSuccess || !count || count > KIMI_MAX_DECODE_M) return false;
        if (it >= 3 && it < 18) run.us[it - 3] = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - start).count();
        const auto& tree = e.prev_draft_tree;
        if (!e.has_prev_draft_tree || !tree.beam_passes_used || tree.root_kv_len != kv ||
            tree.num_nodes < count || tree.num_nodes > KIMI_MAX_DECODE_M) return false;
        run.rows.push_back(tree.num_nodes);
        if (!it) run.first_depth = *std::max_element(tree.depths, tree.depths + tree.num_nodes);
        if (deep && e.deep_verify && !(checked_depths & (1u << tree.num_nodes))) {
            if (!kimi::dspark::check_suffix(e.dspark_ctx, fit, tree, e.stream_main)) {
                std::fprintf(stderr, "Suffix prediction mismatch at kv=%u rows=%u\n", kv, tree.num_nodes);
                return false;
            }
            checked_depths |= 1u << tree.num_nodes;
        }
        if (!deep && !it) {
            // Price a reference suffix at this anchor with the configured caps. The ordinary high-
            // confidence fixture retains all seven top-1 edges at serving width.
            using namespace kimi::spec_boost;
            const unsigned block = e.dspark.block_size ? e.dspark.block_size : DSPARK_BLOCK_SIZE;
            const bool buckets = kv < KIMI_IDX_KEEP;
            const unsigned cap = std::min(uint32_t(KIMI_TREE_DEEP_CHAIN_MAX_ROWS),
                                          buckets ? uint32_t(KIMI_ROUTED_FUSE_MAX_ROWS) : KIMI_MAX_DECODE_M);
            const unsigned depth = std::min({cap - 1u, e.deep_depth, 2u * block});
            DSparkDraftTree reference{};
            run.expected_first_rows = tree.num_nodes;
            const bool qualifies = kimi::dspark::deep_chain_prefix(tree, block, fit, e.deep_survival, reference);
            float min_survival = 1.f;
            for (unsigned d = 0; d < block; ++d)
                min_survival *= dspark_irls_predict_raw(-DSPARK_MAX_LOG_ODDS, 0, fit.slope,
                                                        &fit.intercepts[std::min(d, 6u)]);
            if (high && spec_horizon_cost_is_default() && depth > block && e.deep_survival <= min_survival &&
                !qualifies) return false;
            if (depth > block && qualifies && continuation_pays(tree, reference, depth, buckets)) {
                if (kimi::dspark::continue_chain(e.dspark_ctx, fit, depth, reference, e.stream_main) != KIMI_FAST_OK ||
                    reference.num_nodes != depth + 1u ||
                    !kimi::dspark::check_suffix(e.dspark_ctx, fit, reference, e.stream_main)) return false;
                const auto keep = spec_horizon_continuation(tree, reference, block, buckets);
                if (keep) run.expected_first_rows = keep;
            }
        }
        run.rows_min = std::min(run.rows_min, tree.num_nodes);
        run.rows_max = std::max(run.rows_max, tree.num_nodes);
        run.depth_max = std::max(run.depth_max, *std::max_element(tree.depths, tree.depths + tree.num_nodes));
        for (unsigned i = 0; i < count; ++i) if (emitted[i] >= KIMI_VOCAB) return false;
        run.tokens.insert(run.tokens.end(), emitted, emitted + count);
        root = emitted[count - 1];
        kv += count;
    }
    std::sort(run.us, run.us + 15);
    return true;
}

// Replay known greedy tokens as a proposal to exercise a full deep commit even if the learned draft misses at root.
static bool check_full_chain_commit(KimiFastHandle* h, const std::vector<uint32_t>& prompt,
                                    const std::vector<uint32_t>& greedy, uint32_t rows) {
    uint32_t root = 0, pos = uint32_t(prompt.size());
    if (greedy.size() < rows + 3u || kimi_fast_prefill_chunk(h, 0u, prompt.data(), pos, 0u, &root) != KIMI_FAST_OK ||
        root != greedy[0]) return false;
    uint32_t offset = 0;
    for (uint32_t count : {rows, 2u}) {
        KimiStepState step{};
        step.active_rows = count;
        step.kv_len = pos + offset;
        step.flags = 3u;
        uint32_t path[KIMI_MAX_DECODE_M], out[KIMI_MAX_DECODE_M], n = 0;
        for (unsigned i = 0; i < count; ++i) {
            path[i] = i;
            step.tree_parent[i] = int32_t(i) - 1;
            step.ancestor_mask[i] = (2u << i) - 1u;
            step.tokens[i] = greedy[offset + i];
            step.positions[i] = step.kv_len + i;
        }
        if (kimi_fast_step_verify(h, &step, out, &n) != KIMI_FAST_OK || n != count ||
            !std::equal(out, out + n, greedy.begin() + offset + 1u) ||
            kimi_fast_commit(h, 0u, path, count) != KIMI_FAST_OK) return false;
        offset += count;
    }
    return true;
}

static int test_deep_chain() {
    if (setenv("KIMI_FAST_SAM", "0", 1) != 0) return 1;
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = cfg.enable_dspark = 1u;
    cfg.max_context = 4096u;
    KimiFastHandle* raw = nullptr;
    if (kimi_fast_init(&cfg, &raw) != KIMI_FAST_OK || !raw) return 1;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> h(raw, kimi_fast_free);
    auto& e = *raw->eng;
    if (!e.graphs_captured || !e.dspark_ctx || !e.dspark.conf_b || !e.dspark.conf_w || !e.w_lm_head ||
        !e.final_norm || e.ctx_pools.empty() || e.sampling_temp != 0.f) return 1;
    if (e.dspark_cfg.width_W != 4u) return 1;
    e.dspark_cfg.depth_D = DSPARK_BLOCK_SIZE;
    e.dspark_cfg.budget_B = 12u;
    // A reduced-layer test target has no decode outputs for taps above its last layer.
    if (cudaMemsetAsync(e.dspark_taps, 0, 5ull * KIMI_MAX_DECODE_M * KIMI_HIDDEN * sizeof(__nv_bfloat16),
                        e.stream_main) != cudaSuccess) return 1;
    for (unsigned kv : {64u, 2560u}) {
        std::vector<uint32_t> prompt(kv);
        for (unsigned i = 0; i < kv; ++i) prompt[i] = 1000u + (257u * i) % 25000u;
        for (bool high : {false, true}) {
            ChainRun old, extended;
            if (!run_chain_steps(raw, prompt, true, high, 0, extended) ||
                !run_chain_steps(raw, prompt, false, high, extended.tokens.size(), old)) return 1;
            const bool equal = std::equal(extended.tokens.begin(), extended.tokens.end(), old.tokens.begin());
            const bool extended_first = old.expected_first_rows > DSPARK_BLOCK_SIZE + 1 && high &&
                                        old.expected_first_rows != old.rows.front();
            if (extended.rows.front() != old.expected_first_rows ||
                (extended_first && extended.first_depth + 1 != old.expected_first_rows)) {
                std::fprintf(stderr, "kv=%u first verify has %u rows at depth %u, expected %u rows\n",
                             kv, extended.rows.front(), extended.first_depth, old.expected_first_rows);
                return 1;
            }
            std::printf("kv=%u confidence=%s old_rows=%u..%u new_rows=%u..%u depth=%u old_us=%.1f new_us=%.1f "
                        "tokens=%zu equal=%u\n", kv, high ? "high" : "low", old.rows_min, old.rows_max,
                        extended.rows_min, extended.rows_max, extended.depth_max, old.us[7], extended.us[7],
                        extended.tokens.size(), unsigned(equal));
            if (high && !check_full_chain_commit(raw, prompt, old.tokens, extended.rows_max)) {
                std::fprintf(stderr, "Full chain commit or successor mismatch at kv=%u rows=%u\n", kv, extended.rows_max);
                return 1;
            }
            const bool disabled = e.deep_depth <= DSPARK_BLOCK_SIZE ||
                                  KIMI_TREE_DEEP_CHAIN_MAX_ROWS <= DSPARK_BLOCK_SIZE + 1u;
            if (!equal || ((!high || disabled) &&
                (extended.rows.size() > old.rows.size() ||
                 !std::equal(extended.rows.begin(), extended.rows.end(), old.rows.begin())))) return 1;
        }
    }
    return 0;
}
#endif

// A decode shape is known independently of the profile line. A zero row count denotes prompt processing.
struct ProfileTestShape {
    uint32_t rows, cap, context;
    const char* path;
    bool stochastic = false;
};

static bool profile_line_matches(const char* line, ProfileTestShape shape, uint32_t streams) {
    uint32_t rows = 0, cap = 0, n = 0, ctx = 0;
    double sum = 0, wall = 0;
    char path[16]{};
    const char* group = std::strstr(line, " | path=");
    return std::sscanf(line, "[kimi_fast r0 v7 profile M=%u(cap=%u)] sum=%lf ms", &rows, &cap, &sum) == 3 &&
           group && std::sscanf(group, " | path=%15s streams=%u ctx=%u wall_ms=%lf", path, &n, &ctx, &wall) == 4 &&
           rows == shape.rows && cap == shape.cap && ctx == shape.context && n == streams &&
           std::strcmp(path, shape.path) == 0 && sum > 0 && wall > 0 && std::strstr(group, " sample=");
}

using ProfileTokens = std::vector<std::vector<uint32_t>>;

struct ProfileTestRun {
    KimiFastHandle* h;
    bool enabled;
    uint32_t every;
    ProfileTokens& emitted;
    uint32_t step = 0;

    // Replay captured stderr even on failure. Keep the sequence and step boundaries in the token oracle.
    bool run_step(uint32_t* ids, uint32_t streams, ProfileTestShape shape) {
        const bool decode = shape.rows != 0;
        if (decode) ++step;
        const bool expect = enabled && decode && (every ? step % every == 0 : step == 4);
        std::unique_ptr<FILE, decltype(&std::fclose)> log(std::tmpfile(), &std::fclose);
        if (!log) return false;
        std::fflush(stderr);
        const int saved = dup(STDERR_FILENO);
        if (saved < 0) return false;
        if (dup2(fileno(log.get()), STDERR_FILENO) < 0) { close(saved); return false; }
        KimiBatchSeqResult results[2]{};
        uint32_t tail[2][KIMI_BATCH_TAIL_TOKENS]{};
        const int32_t rc = kimi_fast_batch_step_wide(h, ids, streams, results, shape.rows > 16 ? tail : nullptr);
        std::fflush(stderr);
        const bool restored = dup2(saved, STDERR_FILENO) >= 0;
        close(saved);
        if (!restored) return false;
        std::rewind(log.get());
        uint32_t lines = 0;
        bool ok = rc == KIMI_BATCH_OK;
        char line[2048];
        while (std::fgets(line, sizeof(line), log.get())) {
            std::fputs(line, stderr);
            if (!std::strstr(line, "v7 profile")) continue;
            ++lines;
            ok &= expect && profile_line_matches(line, shape, streams);
        }
        for (uint32_t i = 0; i < streams; ++i) {
            const auto& r = results[i];
            if (r.status || r.num_tokens > KIMI_MAX_VERIFY_ROWS) return false;
            if (decode) {
                const uint32_t drafts = streams == 1 ? shape.rows - 1u : 0u;
                if (r.drafted_tokens != drafts || r.accepted_draft_tokens > drafts ||
                    r.num_tokens != r.accepted_draft_tokens + 1u ||
                    (streams == 1 && r.kv_pos != shape.context + r.num_tokens)) {
                    std::fprintf(stderr, "profile step %u seq %u: ctx=%u drafted=%u expected=%u accepted=%u emitted=%u kv_pos=%u\n",
                                 step, ids[i], shape.context, r.drafted_tokens, drafts,
                                 r.accepted_draft_tokens, r.num_tokens, r.kv_pos);
                    return false;
                }
            }
            auto& out = emitted.emplace_back();
            for (uint32_t k = 0; k < r.num_tokens; ++k)
                out.push_back(k < KIMI_BATCH_MAX_STEP_TOKENS ? r.tokens[k] : tail[i][k - KIMI_BATCH_MAX_STEP_TOKENS]);
        }
        if (expect && h->eng->profile) {
            const auto& spans = h->eng->profile->spans;
            auto recorded = [&](kimi::ProfileAcc::Bucket bucket) {
                return std::any_of(spans.begin(), spans.end(), [&](const auto& span) { return span.bucket == bucket; });
            };
            ok &= recorded(kimi::ProfileAcc::B_SAMPLE) == shape.stochastic;
            if (shape.context >= KIMI_IDX_KEEP) ok &= recorded(kimi::ProfileAcc::B_MLA_ATTN);
            if (shape.rows > 16 && h->eng->layers[1].moe_tp6_buf.ptr) ok &= recorded(kimi::ProfileAcc::B_DISPATCH);
        }
        if (!ok || lines != uint32_t(expect)) {
            std::fprintf(stderr, "profile step %u failed: streams=%u rows=%u ctx=%u rc=%d lines=%u expected=%u\n",
                         step, streams, shape.rows, shape.context, rc, lines, uint32_t(expect));
            return false;
        }
        return true;
    }

    bool prefill(uint32_t* ids, uint32_t streams) {
        for (uint32_t i = 0; i < 128; ++i) {
            if (!run_step(ids, streams, {})) return false;
            if (std::all_of(ids, ids + streams, [&](uint32_t id) { return h->eng->batch_seqs[id].in_decode; }))
                return true;
        }
        return false;
    }

    bool acquire(const std::vector<uint32_t>& prompt, uint32_t& id, float temp = 0) {
        uint32_t hit = 0;
        return !kimi_fast_seq_acquire(h, prompt.data(), uint32_t(prompt.size()), 42, temp, 1, 64, &id, &hit);
    }

    bool exercise() {
        const std::vector<uint32_t> short_prompt{791, 1001, 123};
        uint32_t ids[2]{};
        if (!acquire(short_prompt, ids[0], 0.7f) || !prefill(ids, 1)) return false;
        std::vector<uint32_t> scalar;
        for (uint32_t i = 0; i < 25; ++i) {
            if (!run_step(ids, 1, {1, 1, 3 + i, "c1", true})) return false;
            scalar.push_back(emitted.back()[0]);
        }
        if (kimi_fast_seq_release(h, ids[0])) return false;
        if (!acquire({791, 121}, ids[0]) || !acquire({791, 122}, ids[1]) || !prefill(ids, 2)) return false;
        const uint64_t captures = h->eng->batch_graph_stats.captures;
        for (uint32_t i = 0; i < 4; ++i) {
            if (!run_step(ids, 2, {2, 4, 2 + i, "batch"})) return false;
            if (h->eng->batch_graph_stats.captures != captures + 1) {
                std::fprintf(stderr, "Expected cold capture on first two-stream decode, step %u\n", i + 1);
                return false;
            }
        }
        for (auto id : ids) if (kimi_fast_seq_release(h, id)) return false;

        std::vector<uint32_t> long_prompt(2047);
        for (uint32_t i = 0; i < long_prompt.size(); ++i) long_prompt[i] = 1000 + i;
        if (!acquire(long_prompt, ids[0], 0.7f) || !prefill(ids, 1)) return false;
        for (uint32_t i = 0; i < 4; ++i)
            if (!run_step(ids, 1, {1, 1, 2047 + i, "c1", true})) return false;
        if (kimi_fast_seq_release(h, ids[0])) return false;

        if (!acquire(short_prompt, ids[0], 0.7f) || !prefill(ids, 1)) return false;
        // Supply a 24-row proposal as in CTRL_BATCH_STEP. Verification can reject a scalar
        // prediction. Only the matching children and one target token advance the context.
        auto& m = h->eng->batch_seqs[ids[0]];
        m.copy_history_len = uint32_t(m.all_tokens.size());
        m.copy_count = 24;
        std::copy_n(scalar.data(), 23, m.copy_tokens);
        if (!run_step(ids, 1, {24, 24, 3, "wide", true})) return false;
        const auto& wide = emitted.back();
        const uint32_t accepted = uint32_t(wide.size()) - 1u;
        if (!std::equal(wide.begin(), wide.end() - 1, scalar.begin()) ||
            (accepted < 23u && wide.back() == scalar[accepted])) return false;
        const uint32_t next_context = uint32_t(short_prompt.size() + wide.size());
        if (!run_step(ids, 1, {1, 1, next_context, "c1", true}) ||
            kimi_fast_seq_release(h, ids[0])) return false;

        // A 16-token prefill alongside one decoder uses tiled MoE and the narrow Gumbel readback.
        if (!acquire({91, 92, 93}, ids[0], 0.7f) || !prefill(ids, 1) ||
            !acquire(std::vector<uint32_t>(16, 94), ids[1], 0.7f)) return false;
        if (!run_step(ids, 2, {17, 17, 3, "wide", true}) ||
            !run_step(ids, 2, {2, 2, 16, "batch", true})) return false;
        for (auto id : ids) if (kimi_fast_seq_release(h, id)) return false;
        return true;
    }
};

static bool run_profile_cases(bool enabled, uint32_t every, ProfileTokens& tokens) {
    KimiFastConfig cfg{};
    cfg.pack_path = get_model_dir();
    cfg.world_size = 1;
    cfg.max_context = 4096;
    cfg.enable_dspark = 1;  // enables wide copy verification, including received proposals
    KimiFastHandle* raw = nullptr;
    if (kimi_fast_init(&cfg, &raw) != KIMI_FAST_OK) return false;
    std::unique_ptr<KimiFastHandle, decltype(&kimi_fast_free)> h(raw, kimi_fast_free);
    return bool(h->eng->profile) == enabled && ProfileTestRun{raw, enabled, every, tokens}.exercise();
}

static int test_profile_steps() {
    setenv("KIMI_FAST_LAYERS", "4", 1);
    setenv("KIMI_FAST_BATCH_SPEC", "0", 1);
    setenv("KIMI_FAST_SAM", "1", 1);
    setenv("KIMI_FAST_SAM_BYPASS", "1", 1);  // copy_rows must admit the injected proposal
    setenv("KIMI_FAST_SPEC_BUDGET", "1", 1);  // scalar reference for the wide proposal
    const char* flag = std::getenv("KIMI_FAST_PROFILE");
    const bool enabled = flag && flag[0] == '1';
    const char* interval = std::getenv("KIMI_FAST_PROFILE_EVERY");
    uint32_t every = 0;
    if (!kimi::parse_profile_every(interval, every)) return 1;
    ProfileTokens reference, sampled;
    if (!enabled) return run_profile_cases(false, every, reference) ? 0 : 1;
    // A fresh engine for each configuration keeps the graph and scheduler caches independent.
    unsetenv("KIMI_FAST_PROFILE");
    if (!run_profile_cases(false, every, reference)) return 1;
    setenv("KIMI_FAST_PROFILE", "1", 1);
    if (!run_profile_cases(true, every, sampled) || sampled != reference) {
        std::fputs("Profiled decode differs from the profiling-off run\n", stderr);
        return 1;
    }
    std::puts("Decode profile cadence, shapes and token IDs passed");
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--control-veto") == 0) {
#if KIMI_TURBO_EDV_SPECIAL_GUARD && KIMI_TURBO_CONTROL_VETO
        return edv_special_test::serving(get_model_dir());
#else
        std::fputs("Rebuild with the special guard and control veto enabled\n", stderr);
        return 77;
#endif
    }
    if (argc == 2 && std::strcmp(argv[1], "--dynk-special-guard") == 0) {
#if KIMI_TURBO_EDV_SPECIAL_GUARD && KIMI_TURBO_DECODE_DYNK
        return edv_special_test::run(get_model_dir(), true);
#else
        std::fputs("Rebuild with the special guard and decode dynamic K enabled\n", stderr);
        return 77;
#endif
    }
    if (argc == 2 && std::strcmp(argv[1], "--edv-special-guard") == 0) {
#if KIMI_TURBO_EDV_SPECIAL_GUARD
        return edv_special_test::run(get_model_dir());
#else
        std::fputs("Rebuild with -DKIMI_TURBO_EDV_SPECIAL_GUARD=1\n", stderr);
        return 1;
#endif
    }
    if (argc == 2 && std::strcmp(argv[1], "--d2-sibling") == 0) {
#if KIMI_TREE_D2_SIBLING
        return test_d2_sibling();
#else
        std::fputs("Rebuild with EXTRA_CXXFLAGS=-DKIMI_TREE_D2_SIBLING=1\n", stderr);
        return 1;
#endif
    }
    if (argc == 3 && std::strcmp(argv[1], "--deep-chain-serving") == 0) return test_chain_serving(argv[2]);
#if KIMI_TREE_DEEP_CHAIN
    if (argc == 2 && std::strcmp(argv[1], "--deep-chain") == 0) return test_deep_chain();
#endif
#if KIMI_BATCH_DRAFT_TRIM
    if (argc == 2 && std::strcmp(argv[1], "--batch-trim") == 0) return test_wide_verify(true);
#endif
    if (argc >= 2 && (std::strcmp(argv[1], "--conf-floor") == 0 || std::strcmp(argv[1], "--conf-floor-tp6") == 0)) {
#if KIMI_HORIZON_CONF_FLOOR
        if (std::strcmp(argv[1], "--conf-floor") == 0 && argc == 2) return test_conf_floor();
        if (std::strcmp(argv[1], "--conf-floor-tp6") == 0 && argc == 5)
            return test_conf_floor_tp6(argv[2], argv[3], argv[4]);
        std::fprintf(stderr, "Usage: %s --conf-floor | --conf-floor-tp6 RANK PEERS VERBS\n", argv[0]);
#else
        std::fprintf(stderr, "Rebuild with EXTRA_CXXFLAGS=-DKIMI_HORIZON_CONF_FLOOR=1\n");
#endif
        return 1;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--lone-decoder") == 0) {
#if KIMI_LONE_DECODER_FAST_PATH
        if (argc == 2) return test_lone_decoder();
        if (argc == 5) return test_lone_mesh(argv[2], argv[3], argv[4]);
        std::fputs("Usage: --lone-decoder [rank peers rdma-devices]\n", stderr);
#else
        std::fputs("--lone-decoder requires KIMI_LONE_DECODER_FAST_PATH=1\n", stderr);
#endif
        return 2;
    }
#if KIMI_COALESCE_COLD_PREFIX
    if (argc == 2 && std::strcmp(argv[1], "--cold-prefix") == 0) return test_cold_prefix_engine() ? 0 : 1;
#endif
#if KIMI_PARTIAL_TIP_CACHE
    if (argc == 2 && std::strcmp(argv[1], "--partial-tip") == 0) return test_partial_tip_engine();
#endif
    if (argc == 2 && std::strcmp(argv[1], "--kv-admission") == 0) {
        const bool ok = test_native_kv_admission();
        std::printf("Native KV admission: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (argc == 5 && std::strcmp(argv[1], "--short-suffix-mesh") == 0)
        return test_short_suffix_mesh(uint32_t(std::strtoul(argv[2], nullptr, 10)), argv[3], argv[4]);
    if (argc == 2 && std::strcmp(argv[1], "--longctx-ctrl") == 0) {
#if KIMI_LONGCTX_CTRL_SLIM
        return ctrl_test::run();
#else
        std::fprintf(stderr, "--longctx-ctrl requires a build with -DKIMI_LONGCTX_CTRL_SLIM=1\n");
        return 2;
#endif
    }
    if (argc == 2 && std::strcmp(argv[1], "--mla-mirror") == 0) {
#if KIMI_MLA_LOCAL_MIRROR && KIMI_MLA_RANK_PARTIAL_LSE
        // KIMI_MLA_RANK_PARTIAL_LSE takes precedence on the six-rank mesh: the mirror is not reserved there.
        std::fprintf(stderr, "--mla-mirror requires a build without -DKIMI_MLA_RANK_PARTIAL_LSE=1\n");
        return 2;
#elif KIMI_MLA_LOCAL_MIRROR
        return mirror_test::test();
#else
        std::fprintf(stderr, "--mla-mirror requires -DKIMI_MLA_LOCAL_MIRROR=1\n");
        return 1;
#endif
    }
    if (argc == 2 && std::strcmp(argv[1], "--rank-partial-lse") == 0) {
#if KIMI_MLA_RANK_PARTIAL_LSE
        return lse_test::run();
#else
        std::fputs("--rank-partial-lse requires -DKIMI_MLA_RANK_PARTIAL_LSE=1\n", stderr);
        return 2;
#endif
    }
    if (argc == 2 && std::strcmp(argv[1], "--profile") == 0) return test_profile_steps();
    if (argc == 3 && std::strcmp(argv[1], "--wide-policy") == 0) return wide_policy_test::run(argv[2]);
    if (argc == 2 && std::strcmp(argv[1], "--wide") == 0) return test_wide_verify();
#if KIMI_DSPARK_CTX_WITH_TIP
    if (argc == 2 && !std::strcmp(argv[1], "--tip-window")) return test_tip_release_reacquire();
#endif
    if (argc != 1) { std::fprintf(stderr, "Unsupported test argument\n"); return 2; }
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("=== libkimi_fast.so v8 Continuous Batching + Prefix Cache + 1M-3M Sharded KV Gate ===\n");
    if (!test_c1_verify_budget()) { std::fprintf(stderr, "Single-stream verify budget failed\n"); return 1; }
    int rc = 0;
    // Run fork()-based live 2-process RDMA test BEFORE parent initializes CUDA!
    rc |= test_v8_5_sharded_kv_and_rdma_partial_merge();
    rc |= test_v8_1_to_4_real_engine();
    rc |= test_batch_winner_logprobs();
    printf("=== v8 Silicon Gate Summary: %s ===\n", rc == 0 ? "ALL PASS" : "FAIL");
    return rc;
}
