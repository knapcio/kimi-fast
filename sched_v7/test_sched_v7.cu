// test_sched_v7.cu — Live GB10 Hardware Verification Suite for sched_v7
//
// Tests:
//   1. 8-Session Interleaved Heterogeneous Batch Equivalence (prefill + branching SpecTree +
//      rejections + cancellations) vs 8 Isolated Single-Session Runs -> 0 BIT DIFFS!
//   2. Exact Prefix-Tree Cache Hit (4 concurrent agents sharing 4K prefix + diverging suffixes)
//      vs Cold Full Prefill -> 0 BIT DIFFS + zero-copy refcount sharing + LRU leaf eviction!
//   3. Adaptive SpecTree(C) + 4M BF16 / 7M FP8 Admission Guard + 100-Cycle Stress Soak -> 0 LEAKS!
//   6. 64-bit KV tail pages: last rank-local MLA + DSA page of the 2M / 2.5M six-rank pools,
//      written by the real sched_v7 writers and read back through the ctx_v6 strided readers.
#include "sched_v7.h"
#include "prefill_plan.h"
#include "../prefill_v7/kda_wy_v7.cuh"
#include "kimi_kernels.cuh"
#include "sched_internal.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <tuple>
#include <vector>

namespace {

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static inline float det_val(uint64_t a, uint64_t b, float scale = 0.25f) {
    uint64_t h = splitmix64(a * 0x9E3779B97F4A7C15ull ^ b);
    return (float(int32_t(h >> 40) - (1 << 23)) / float(1 << 23)) * scale;
}

// Deterministic short GPU delay kernel (~20-50 ms on GB10) for P0 #13 live-stream test
__global__ void busy_delay_cycles_kernel(unsigned long long cycles, unsigned long long* out_sink) {
    unsigned long long t0 = clock64();
    unsigned long long cur = t0;
    while (cur - t0 < cycles) {
        cur = clock64();
    }
    if (out_sink) *out_sink = cur - t0;
}

// Deterministic synthetic layer weights & per-(token, pos) activations so batched vs isolated
// runs receive 100% identical token inputs regardless of batch row index!
struct SyntheticKdaLayerWeights {
    __nv_bfloat16 *d_conv_q = nullptr, *d_conv_k = nullptr, *d_conv_v = nullptr, *d_o_norm = nullptr;
    float *d_dt_bias = nullptr, *d_a_log = nullptr;

    void init(uint64_t seed) {
        std::vector<uint16_t> cq(2048 * 4), ck(2048 * 4), cv(2048 * 4), on(128);
        std::vector<float> dtb(2048), alog(16);
        for (size_t i = 0; i < cq.size(); i++) {
            cq[i] = f32_to_bf16(det_val(seed + 1, i, 0.35f));
            ck[i] = f32_to_bf16(det_val(seed + 2, i, 0.35f));
            cv[i] = f32_to_bf16(det_val(seed + 3, i, 0.35f));
        }
        for (size_t i = 0; i < 128; i++)  on[i]   = f32_to_bf16(0.9f + det_val(seed + 4, i, 0.15f));
        for (size_t i = 0; i < 2048; i++) dtb[i]  = det_val(seed + 5, i, 0.2f);
        for (size_t i = 0; i < 16; i++)   alog[i] = det_val(seed + 6, i, 0.3f);

        cudaMalloc(&d_conv_q, cq.size() * 2); cudaMemcpy(d_conv_q, cq.data(), cq.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_conv_k, ck.size() * 2); cudaMemcpy(d_conv_k, ck.data(), ck.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_conv_v, cv.size() * 2); cudaMemcpy(d_conv_v, cv.data(), cv.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_o_norm, on.size() * 2); cudaMemcpy(d_o_norm, on.data(), on.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_dt_bias, dtb.size() * 4); cudaMemcpy(d_dt_bias, dtb.data(), dtb.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_a_log, alog.size() * 4);  cudaMemcpy(d_a_log, alog.data(), alog.size() * 4, cudaMemcpyHostToDevice);
    }

    void free() {
        cudaFree(d_conv_q); cudaFree(d_conv_k); cudaFree(d_conv_v);
        cudaFree(d_o_norm); cudaFree(d_dt_bias); cudaFree(d_a_log);
    }
};

// Reusable GPU activation staging for a batch of <= 64 rows
struct BatchActs {
    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr;
    __nv_bfloat16 *d_fb = nullptr, *d_b = nullptr, *d_out = nullptr, *d_mla_kv = nullptr;

    void init() {
        cudaMalloc(&d_q,      SCHED_MAX_BATCH_ROWS * 2048 * 2);
        cudaMalloc(&d_k,      SCHED_MAX_BATCH_ROWS * 2048 * 2);
        cudaMalloc(&d_v,      SCHED_MAX_BATCH_ROWS * 2048 * 2);
        cudaMalloc(&d_g,      SCHED_MAX_BATCH_ROWS * 2048 * 2);
        cudaMalloc(&d_fb,     SCHED_MAX_BATCH_ROWS * 2048 * 2);
        cudaMalloc(&d_b,      SCHED_MAX_BATCH_ROWS * 16   * 2);
        cudaMalloc(&d_out,    SCHED_MAX_BATCH_ROWS * 2048 * 2);
        cudaMalloc(&d_mla_kv, SCHED_MAX_BATCH_ROWS * 576  * 2);
    }

    void fill_for_batch(const BatchedStepDescriptor& batch) {
        uint32_t B = batch.num_rows;
        if (B == 0u) return;
        std::vector<uint16_t> hq(B * 2048), hk(B * 2048), hv(B * 2048), hg(B * 2048), hfb(B * 2048);
        std::vector<uint16_t> hb(B * 16), hmla(B * 576);
        for (uint32_t r = 0u; r < B; r++) {
            uint64_t key = (uint64_t(batch.rows[r].token_id) << 24) ^ uint64_t(batch.rows[r].abs_pos);
            for (uint32_t c = 0u; c < 2048u; c++) {
                hq[r * 2048u + c]  = f32_to_bf16(det_val(key + 11, c, 0.3f));
                hk[r * 2048u + c]  = f32_to_bf16(det_val(key + 17, c, 0.3f));
                hv[r * 2048u + c]  = f32_to_bf16(det_val(key + 23, c, 0.3f));
                hg[r * 2048u + c]  = f32_to_bf16(det_val(key + 29, c, 0.5f));
                hfb[r * 2048u + c] = f32_to_bf16(det_val(key + 31, c, 0.4f));
            }
            for (uint32_t h = 0u; h < 16u; h++) {
                hb[r * 16u + h] = f32_to_bf16(det_val(key + 37, h, 0.5f));
            }
            for (uint32_t c = 0u; c < 576u; c++) {
                hmla[r * 576u + c] = f32_to_bf16(det_val(key + 41, c, 0.3f));
            }
        }
        cudaMemcpy(d_q,      hq.data(),   hq.size() * 2,   cudaMemcpyHostToDevice);
        cudaMemcpy(d_k,      hk.data(),   hk.size() * 2,   cudaMemcpyHostToDevice);
        cudaMemcpy(d_v,      hv.data(),   hv.size() * 2,   cudaMemcpyHostToDevice);
        cudaMemcpy(d_g,      hg.data(),   hg.size() * 2,   cudaMemcpyHostToDevice);
        cudaMemcpy(d_fb,     hfb.data(),  hfb.size() * 2,  cudaMemcpyHostToDevice);
        cudaMemcpy(d_b,      hb.data(),   hb.size() * 2,   cudaMemcpyHostToDevice);
        cudaMemcpy(d_mla_kv, hmla.data(), hmla.size() * 2, cudaMemcpyHostToDevice);
    }

    void free() {
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g);
        cudaFree(d_fb); cudaFree(d_b); cudaFree(d_out); cudaFree(d_mla_kv);
    }
};

// Snapshot a sequence's full GPU KDA state, conv history, and committed MLA KV pages to CPU
struct SeqGpuSnapshot {
    std::vector<uint32_t> kda_state_bits;
    std::vector<uint16_t> kda_conv_bits;
    std::vector<uint16_t> mla_kv_bits;  // [committed_pos, num_mla_layers, 576]
};

static SeqGpuSnapshot capture_seq_snapshot(SchedEngine* eng, uint32_t seq_id,
                                           uint32_t num_kda_layers, uint32_t num_mla_layers) {
    SeqGpuSnapshot snap{};
    SchedSeqInfo info{};
    sched_v7_seq_info(eng, seq_id, &info);
    cudaDeviceSynchronize();

    // 1) KDA state + conv_hist at info.kda_root_slot
    size_t st_elems = size_t(num_kda_layers) * SCHED_KDA_STATE_FLOATS;
    size_t cv_elems = size_t(num_kda_layers) * SCHED_KDA_CONV_ELEMS;
    snap.kda_state_bits.resize(st_elems);
    snap.kda_conv_bits.resize(cv_elems);
    cudaMemcpy(snap.kda_state_bits.data(),
               sched_v7_get_kda_state_slab(eng) + size_t(info.kda_root_slot) * st_elems,
               st_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(snap.kda_conv_bits.data(),
               sched_v7_get_kda_conv_slab(eng) + size_t(info.kda_root_slot) * cv_elems,
               cv_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);

    // 2) Committed MLA KV across all logical positions [0..committed_pos-1]
    std::vector<uint32_t> pages(info.num_kv_pages);
    uint32_t np = 0u;
    sched_v7_get_seq_pages_host(eng, seq_id, pages.data(), info.num_kv_pages, &np);

    snap.mla_kv_bits.resize(size_t(info.committed_pos) * num_mla_layers * CTX_V6_MLA_DIM);
    const __nv_bfloat16* slab = sched_v7_get_mla_kv_slab(eng);
    for (uint32_t pos = 0u; pos < info.committed_pos; pos++) {
        uint32_t lp = pos >> SCHED_PAGE_SHIFT;
        uint32_t off = pos & (SCHED_PAGE_TOKENS - 1u);
        uint32_t phys = pages[lp];
        for (uint32_t ml = 0u; ml < num_mla_layers; ml++) {
            uint64_t src_tok = (uint64_t(phys) * num_mla_layers + ml) * SCHED_PAGE_TOKENS + off;
            cudaMemcpy(&snap.mla_kv_bits[(size_t(pos) * num_mla_layers + ml) * CTX_V6_MLA_DIM],
                       slab + src_tok * CTX_V6_MLA_DIM,
                       CTX_V6_MLA_DIM * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        }
    }
    return snap;
}

// ============================================================================
// TEST 1: 8-Session Interleaved Heterogeneous Batch vs 8 Isolated Runs (0 Diffs!)
// ============================================================================
static bool test_8_session_interleaved_equivalence() {
    std::printf("\n=== [TEST 1] 8-Session Interleaved Heterogeneous Batch vs Isolated Runs ===\n");
    const uint32_t NUM_SEQS = 8u;
    const uint32_t KDA_L = 2u;
    const uint32_t MLA_L = 2u;

    SyntheticKdaLayerWeights lw[KDA_L];
    for (uint32_t l = 0; l < KDA_L; l++) lw[l].init(1000ull + l * 97ull);
    BatchActs acts{};
    acts.init();

    // 8 sessions with varying prompt lengths, unique RNG seeds, branching trees, rejections, & cancellations!
    const uint32_t prompt_lens[NUM_SEQS] = {17u, 45u, 130u, 260u, 300u, 12u, 88u, 256u};
    const uint64_t seeds[NUM_SEQS]       = {101, 202, 303, 404, 505, 606, 707, 808};
    const bool     cancelled[NUM_SEQS]   = {false, false, true, false, false, true, false, false};

    std::vector<std::vector<uint32_t>> prompts(NUM_SEQS);
    for (uint32_t s = 0; s < NUM_SEQS; s++) {
        prompts[s].resize(prompt_lens[s]);
        for (uint32_t t = 0; t < prompt_lens[s]; t++) {
            prompts[s][t] = uint32_t((splitmix64(s * 99991ull + t) % 50000ull) + 10ull);
        }
    }

    // 6-node branching SpecTree used for decode steps:
    //   0 -> {1, 2}; 1 -> {3}; 2 -> {4, 5}
    // Step 0 accepts off-backbone [0, 2, 4] (3 tokens); Step 1 rejects to root-only [0] (1 token);
    // Step 2 accepts [0, 1, 3] (3 tokens)!
    const int32_t  tree_par[6] = {-1, 0, 0, 1, 2, 2};
    const uint32_t dec_steps   = 3u;

    auto run_scenario = [&](bool isolated_mode,
                            std::vector<SeqGpuSnapshot>& out_snaps,
                            std::vector<std::vector<uint32_t>>& out_rng_draws,
                            float* out_swap_us) -> bool {
        out_snaps.resize(NUM_SEQS);
        out_rng_draws.assign(NUM_SEQS, {});

        auto run_subset = [&](const std::vector<uint32_t>& subset) -> bool {
            SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
            cfg.max_seqs = 16u;
            cfg.world_size = 1u;  // Replicated single-GPU full-page verification
            cfg.num_kda_layers = KDA_L;
            cfg.num_mla_layers = MLA_L;
            cfg.kv_phys_pages  = 128u;
            cfg.kda_slab_slots = 96u;
            cfg.max_seq_pages  = 16u;
            cfg.usable_mem_bytes = 120ull << 30;
            cfg.resident_weights_bytes = 0ull;
            cfg.arena_bytes = 0ull;
            cfg.reserve_bytes = 0ull;

            SchedEngine* eng = nullptr;
            if (sched_v7_init(&cfg, &eng) != SCHED_OK) return false;

            std::vector<uint32_t> sids(NUM_SEQS, SCHED_INVALID_SEQ);
            std::vector<uint32_t> dec_done(NUM_SEQS, 0u);
            for (uint32_t orig : subset) {
                SchedPrefixMatch pm{};
                if (sched_v7_seq_create(eng, prompts[orig].data(), prompt_lens[orig],
                                        20u, seeds[orig], 0u, &sids[orig], &pm) != SCHED_OK) {
                    sched_v7_free(eng);
                    return false;
                }
            }

            uint32_t iter = 0u;
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            double swap_us_sum = 0.0;
            int swap_cnt = 0;

            while (true) {
                // Mid-flight cancel seq 2 & 5 after iteration 4 in batched mode!
                if (!isolated_mode && iter == 4u) {
                    for (uint32_t orig : subset) {
                        if (cancelled[orig] && sids[orig] != SCHED_INVALID_SEQ) {
                            sched_v7_seq_release(eng, sids[orig], 0);
                            sids[orig] = SCHED_INVALID_SEQ;
                        }
                    }
                }

                // Check if all surviving sequences finished all decode steps
                bool any_left = false;
                for (uint32_t orig : subset) {
                    if (sids[orig] != SCHED_INVALID_SEQ && dec_done[orig] < dec_steps) {
                        any_left = true; break;
                    }
                }
                if (!any_left) break;

                // Prepare explicit 6-node branching SpecTree for decode sequences
                uint32_t tree_nodes[16] = {};
                const int32_t* par_ptrs[16] = {};
                const uint32_t* tok_ptrs[16] = {};
                uint32_t cand_toks[16][6] = {};
                for (uint32_t orig : subset) {
                    uint32_t sid = sids[orig];
                    if (sid == SCHED_INVALID_SEQ) continue;
                    SchedSeqInfo inf{};
                    sched_v7_seq_info(eng, sid, &inf);
                    if (inf.state == SCHED_SEQ_DECODE && dec_done[orig] < dec_steps) {
                        tree_nodes[sid] = 6u;
                        par_ptrs[sid] = tree_par;
                        for (uint32_t j = 0; j < 6u; j++) {
                            cand_toks[sid][j] = 1000u + orig * 100u + dec_done[orig] * 10u + j;
                        }
                        tok_ptrs[sid] = cand_toks[sid];
                    }
                }

                BatchedStepDescriptor batch{};
                if (sched_v7_build_batch(eng, tree_nodes, par_ptrs, tok_ptrs,
                                         16u, 0.75f, &batch, 0) != SCHED_OK) {
                    sched_v7_free(eng);
                    return false;
                }
                if (batch.num_rows == 0u) break;

                acts.fill_for_batch(batch);
                for (uint32_t l = 0; l < KDA_L; l++) {
                    if (sched_v7_launch_batched_kda_layer(
                            eng, &batch, l, acts.d_q, acts.d_k, acts.d_v, acts.d_g,
                            acts.d_fb, acts.d_b, lw[l].d_conv_q, lw[l].d_conv_k, lw[l].d_conv_v,
                            lw[l].d_dt_bias, lw[l].d_a_log, lw[l].d_o_norm, acts.d_out, 0) != SCHED_OK) {
                        sched_v7_free(eng);
                        return false;
                    }
                }

                // Build per-sequence commits + MLA KV writes!
                std::vector<SchedSeqCommitReq> commits;
                std::vector<uint32_t> kv_src_rows, kv_dst_pages, kv_dst_offs;

                for (uint32_t si = 0; si < batch.num_seqs; si++) {
                    const auto& slc = batch.seqs[si];
                    uint32_t sid = slc.seq_id;
                    uint32_t orig = 0u;
                    for (uint32_t o : subset) if (sids[o] == sid) { orig = o; break; }

                    SchedSeqInfo inf{};
                    sched_v7_seq_info(eng, sid, &inf);

                    SchedSeqCommitReq cm{};
                    cm.seq_id = sid;
                    if (slc.is_prefill) {
                        cm.accepted_count   = slc.row_count;
                        cm.winning_kda_slot = batch.rows[slc.row_start + slc.row_count - 1u].kda_out_slot;
                        for (uint32_t k = 0; k < slc.row_count; k++) {
                            uint32_t br = slc.row_start + k;
                            cm.accepted_rows[k]   = br;
                            cm.accepted_tokens[k] = batch.rows[br].token_id;
                            kv_src_rows.push_back(br);
                            kv_dst_pages.push_back(batch.rows[br].kv_phys_page);
                            kv_dst_offs.push_back(batch.rows[br].kv_page_off);
                        }
                    } else {
                        // Decode SpecTree: alternating off-backbone [0,2,4], root-only [0], and [0,1,3]!
                        uint32_t dstep = dec_done[orig];
                        if (dstep == 0u) {
                            cm.accepted_count = 3u;
                            cm.accepted_rows[0] = slc.row_start + 0u;
                            cm.accepted_rows[1] = slc.row_start + 2u;
                            cm.accepted_rows[2] = slc.row_start + 4u;
                        } else if (dstep == 1u) {
                            cm.accepted_count = 1u;
                            cm.accepted_rows[0] = slc.row_start + 0u;
                        } else {
                            cm.accepted_count = 3u;
                            cm.accepted_rows[0] = slc.row_start + 0u;
                            cm.accepted_rows[1] = slc.row_start + 1u;
                            cm.accepted_rows[2] = slc.row_start + 3u;
                        }
                        for (uint32_t k = 0; k < cm.accepted_count; k++) {
                            cm.accepted_tokens[k] = batch.rows[cm.accepted_rows[k]].token_id;
                        }
                        cm.winning_kda_slot = batch.rows[cm.accepted_rows[cm.accepted_count - 1u]].kda_out_slot;

                        // Independent Philox4x32 Gumbel draw per sequence!
                        float fake_logits[32];
                        for (uint32_t v = 0; v < 32u; v++) {
                            fake_logits[v] = det_val(orig * 777ull + dstep, v, 2.0f);
                        }
                        uint32_t sampled = sched_v7_seq_sample_gumbel(eng, sid, fake_logits, 32u, 0.8f);
                        out_rng_draws[orig].push_back(sampled);
                        dec_done[orig]++;
                        if (dec_done[orig] >= dec_steps) cm.finish_seq = 1u;
                    }
                    commits.push_back(cm);
                }

                // Commit metadata & 0-byte pointer-swap KDA roots first (so decode pages are allocated!)
                if (out_swap_us) cudaEventRecord(ev0, 0);
                if (sched_v7_commit_batch(eng, &batch, commits.data(),
                                          uint32_t(commits.size()), 0u, 0) != SCHED_OK) {
                    sched_v7_free(eng);
                    return false;
                }
                if (out_swap_us) {
                    cudaEventRecord(ev1, 0);
                    cudaEventSynchronize(ev1);
                    float ms = 0.f; cudaEventElapsedTime(&ms, ev0, ev1);
                    swap_us_sum += ms * 1000.0;
                    swap_cnt++;
                }

                // Now write accepted decode rows into their committed physical KV pages!
                for (uint32_t ci = 0; ci < commits.size(); ci++) {
                    if (batch.seqs[ci].is_prefill) continue;
                    const auto& cm = commits[ci];
                    SchedSeqInfo inf{};
                    sched_v7_seq_info(eng, cm.seq_id, &inf);
                    std::vector<uint32_t> pages(inf.num_kv_pages);
                    uint32_t np = 0u;
                    sched_v7_get_seq_pages_host(eng, cm.seq_id, pages.data(), inf.num_kv_pages, &np);
                    uint32_t base_pos = inf.committed_pos - cm.accepted_count;
                    for (uint32_t k = 0; k < cm.accepted_count; k++) {
                        uint32_t pos = base_pos + k;
                        kv_src_rows.push_back(cm.accepted_rows[k]);
                        kv_dst_pages.push_back(pages[pos >> SCHED_PAGE_SHIFT]);
                        kv_dst_offs.push_back(pos & (SCHED_PAGE_TOKENS - 1u));
                    }
                }
                if (!kv_src_rows.empty()) {
                    for (uint32_t ml = 0; ml < MLA_L; ml++) {
                        sched_v7_launch_batched_mla_kv_write(
                            eng, ml, acts.d_mla_kv, kv_src_rows.data(),
                            kv_dst_pages.data(), kv_dst_offs.data(), uint32_t(kv_src_rows.size()), 0);
                    }
                }

                cudaDeviceSynchronize();
                sched_v7_reclaim_retired_slots(eng, batch.step_epoch);
                iter++;
            }

            if (out_swap_us && swap_cnt > 0) *out_swap_us = float(swap_us_sum / swap_cnt);

            for (uint32_t orig : subset) {
                if (sids[orig] != SCHED_INVALID_SEQ) {
                    out_snaps[orig] = capture_seq_snapshot(eng, sids[orig], KDA_L, MLA_L);
                    sched_v7_seq_release(eng, sids[orig], 0);
                }
            }
            cudaDeviceSynchronize();
            sched_v7_reclaim_retired_slots(eng, sched_v7_current_epoch(eng) + 100ull);
            SchedMemUsage u{};
            sched_v7_get_mem_usage(eng, &u);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            sched_v7_free(eng);
            return (u.kv_pages_used == 0u && u.kda_slots_used == 0u && u.seqs_retired_pending == 0u);
        };

        if (!isolated_mode) {
            std::vector<uint32_t> all = {0, 1, 2, 3, 4, 5, 6, 7};
            return run_subset(all);
        } else {
            for (uint32_t s = 0; s < NUM_SEQS; s++) {
                if (cancelled[s]) continue;
                if (!run_subset({s})) return false;
            }
            return true;
        }
    };

    std::vector<SeqGpuSnapshot> batched_snaps, iso_snaps;
    std::vector<std::vector<uint32_t>> batched_rng, iso_rng;
    float swap_us = 0.0f;
    if (!run_scenario(false, batched_snaps, batched_rng, &swap_us) ||
        !run_scenario(true,  iso_snaps,     iso_rng,     nullptr)) {
        std::fprintf(stderr, "FAIL: Test 1 execution error!\n");
        return false;
    }

    uint32_t total_kda_diffs = 0, total_conv_diffs = 0, total_mla_diffs = 0, total_rng_diffs = 0;
    for (uint32_t s = 0; s < NUM_SEQS; s++) {
        if (cancelled[s]) continue;
        bool dk = (batched_snaps[s].kda_state_bits != iso_snaps[s].kda_state_bits);
        bool dc = (batched_snaps[s].kda_conv_bits  != iso_snaps[s].kda_conv_bits);
        bool dm = (batched_snaps[s].mla_kv_bits    != iso_snaps[s].mla_kv_bits);
        bool dr = (batched_rng[s]                  != iso_rng[s]);
        if (dk || dc || dm || dr) {
            std::printf("    [DIAG] seq %u: dk=%d dc=%d dm=%d dr=%d (mla sizes %zu vs %zu)\n",
                        s, dk, dc, dm, dr,
                        batched_snaps[s].mla_kv_bits.size(), iso_snaps[s].mla_kv_bits.size());
        }
        if (dk) total_kda_diffs++;
        if (dc) total_conv_diffs++;
        if (dm) total_mla_diffs++;
        if (dr) total_rng_diffs++;
    }

    for (uint32_t l = 0; l < KDA_L; l++) lw[l].free();
    acts.free();

    std::printf("  [PARITY] 8-Session Interleaved vs Isolated (6 survivors, 2 cancelled mid-flight):\n");
    std::printf("           KDA state bit-diffs=%u | conv bit-diffs=%u | MLA KV bit-diffs=%u | Philox RNG diffs=%u\n",
                total_kda_diffs, total_conv_diffs, total_mla_diffs, total_rng_diffs);
    std::printf("  [PERF]   0-Byte Pointer-Swap KDA Commit mean latency: %.1f us (0 bytes KDA state copied!)\n",
                swap_us);
    if (total_kda_diffs || total_conv_diffs || total_mla_diffs || total_rng_diffs) {
        std::fprintf(stderr, "FAIL: Test 1 equivalence mismatch!\n");
        return false;
    }
    std::printf("  [PASS] Test 1: 100%% BIT-EXACT across all 6 surviving sessions + 0 leaked slots/pages!\n");
    return true;
}

// ============================================================================
// TEST 1b: Atomic & Fully-Validated Batch Commit (P0 #14 & P1 #9)
// ============================================================================
static bool test_atomic_batch_commit_validation() {
    std::printf("\n=== [TEST 1b] Atomic Batch Commit Validation (P0 #14 & P1 #9) ===\n");
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.max_seqs = 4u;
    cfg.world_size = 1u;
    cfg.num_kda_layers = 1u;
    cfg.num_mla_layers = 1u;
    cfg.kv_phys_pages  = 2u;   // Exactly 2 pages: 1 for s0 (pos 250) + 1 for s1 (pos 255) -> 0 free!
    cfg.kda_slab_slots = 32u;
    cfg.max_seq_pages  = 8u;
    cfg.usable_mem_bytes = 120ull << 30;
    cfg.resident_weights_bytes = 0ull;
    cfg.arena_bytes = 0ull;
    cfg.reserve_bytes = 0ull;

    SchedEngine* eng = nullptr;
    if (sched_v7_init(&cfg, &eng) != SCHED_OK) {
        std::fprintf(stderr, "FAIL: Test 1b init failed!\n");
        return false;
    }

    // Create s0 (250 tokens -> plenty of room in page 0) and s1 (255 tokens -> 1 token from page 1!)
    std::vector<uint32_t> p0(250u, 11u), p1(255u, 22u);
    uint32_t s0 = 0, s1 = 0;
    if (sched_v7_seq_create(eng, p0.data(), 250u, 16u, 1, 0u, &s0, nullptr) != SCHED_OK ||
        sched_v7_seq_create(eng, p1.data(), 255u, 16u, 2, 0u, &s1, nullptr) != SCHED_OK) {
        std::fprintf(stderr, "FAIL: Test 1b seq_create failed!\n");
        sched_v7_free(eng);
        return false;
    }

    // Complete prefill for both s0 and s1 so both enter DECODE (holding all 2/2 KV pages!)
    bool tested_partial_prefill = false;
    while (true) {
        SchedSeqInfo i0{}, i1{};
        sched_v7_seq_info(eng, s0, &i0);
        sched_v7_seq_info(eng, s1, &i1);
        if (i0.state == SCHED_SEQ_DECODE && i1.state == SCHED_SEQ_DECODE) break;
        BatchedStepDescriptor b{};
        if (sched_v7_build_batch(eng, nullptr, nullptr, nullptr, 64u, 0.7f, &b, 0) != SCHED_OK) {
            sched_v7_free(eng);
            return false;
        }
        // P0 #3: Verify partial prefill commit (0 < accepted_count < row_count) is rejected atomically!
        if (!tested_partial_prefill && b.num_seqs > 0u && b.seqs[0].is_prefill && b.seqs[0].row_count > 1u) {
            const auto& slc = b.seqs[0];
            SchedSeqCommitReq partial{};
            partial.seq_id = slc.seq_id;
            partial.accepted_count = slc.row_count / 2u;
            for (uint32_t k = 0; k < partial.accepted_count; k++) {
                partial.accepted_rows[k]   = slc.row_start + k;
                partial.accepted_tokens[k] = b.rows[slc.row_start + k].token_id;
            }
            partial.winning_kda_slot = b.rows[slc.row_start + partial.accepted_count - 1u].kda_out_slot;
            SchedSeqInfo pre_info{};
            sched_v7_seq_info(eng, slc.seq_id, &pre_info);
            SchedStatus pst = sched_v7_commit_batch(eng, &b, &partial, 1u, 0u, 0);
            SchedSeqInfo post_info{};
            sched_v7_seq_info(eng, slc.seq_id, &post_info);
            if (pst != SCHED_ERR_INVALID_ARG ||
                post_info.committed_pos != pre_info.committed_pos ||
                post_info.kda_root_slot != pre_info.kda_root_slot) {
                std::fprintf(stderr, "FAIL: P0 #3 partial prefill commit was not rejected (st=%d)!\n", int(pst));
                sched_v7_free(eng);
                return false;
            }
            tested_partial_prefill = true;
        }
        std::vector<SchedSeqCommitReq> cms;
        for (uint32_t si = 0; si < b.num_seqs; si++) {
            const auto& slc = b.seqs[si];
            SchedSeqCommitReq cm{};
            cm.seq_id = slc.seq_id;
            if (slc.is_prefill) {
                cm.accepted_count = slc.row_count;
                for (uint32_t k = 0; k < slc.row_count; k++) {
                    cm.accepted_rows[k] = slc.row_start + k;
                    cm.accepted_tokens[k] = b.rows[slc.row_start + k].token_id;
                }
                cm.winning_kda_slot = b.rows[slc.row_start + slc.row_count - 1u].kda_out_slot;
            } else {
                cm.accepted_count = 0u;
                cm.winning_kda_slot = SCHED_INVALID_SLOT;
            }
            cms.push_back(cm);
        }
        if (sched_v7_commit_batch(eng, &b, cms.data(), uint32_t(cms.size()), 0u, 0) != SCHED_OK) {
            sched_v7_free(eng);
            return false;
        }
        cudaDeviceSynchronize();
        sched_v7_reclaim_retired_slots(eng, b.step_epoch);
    }

    // Build one decode SpecTree batch for BOTH s0 and s1: 6-node branching tree {-1, 0, 0, 1, 2, 2}
    const int32_t tpar[6] = {-1, 0, 0, 1, 2, 2};
    uint32_t tnodes[4] = {}; tnodes[s0] = 6u; tnodes[s1] = 6u;
    const int32_t* pps[4] = {}; pps[s0] = tpar; pps[s1] = tpar;
    uint32_t toks0[6] = {101, 102, 103, 104, 105, 106};
    uint32_t toks1[6] = {201, 202, 203, 204, 205, 206};
    const uint32_t* tps[4] = {}; tps[s0] = toks0; tps[s1] = toks1;

    BatchedStepDescriptor db{};
    if (sched_v7_build_batch(eng, tnodes, pps, tps, 16u, 0.75f, &db, 0) != SCHED_OK || db.num_seqs != 2u) {
        std::fprintf(stderr, "FAIL: Test 1b decode build_batch failed!\n");
        sched_v7_free(eng);
        return false;
    }
    const auto& slc0 = db.seqs[0];
    const auto& slc1 = db.seqs[1];
    SchedSeqInfo before0{}, before1{};
    sched_v7_seq_info(eng, s0, &before0);
    sched_v7_seq_info(eng, s1, &before1);

    auto make_valid_s0 = [&]() {
        SchedSeqCommitReq cm{};
        cm.seq_id = s0;
        cm.accepted_count = 3u;
        cm.accepted_rows[0] = slc0.row_start + 0u;
        cm.accepted_rows[1] = slc0.row_start + 2u;
        cm.accepted_rows[2] = slc0.row_start + 4u;
        cm.accepted_tokens[0] = 101; cm.accepted_tokens[1] = 103; cm.accepted_tokens[2] = 105;
        cm.winning_kda_slot = db.rows[slc0.row_start + 4u].kda_out_slot;
        return cm;
    };

    auto verify_unchanged = [&](const char* label) -> bool {
        SchedSeqInfo a0{}, a1{};
        sched_v7_seq_info(eng, s0, &a0);
        sched_v7_seq_info(eng, s1, &a1);
        uint32_t dev_roots[4] = {};
        cudaDeviceSynchronize();
        cudaMemcpy(dev_roots, sched_v7_get_seq_kda_roots_dev(eng), 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (a0.committed_pos != before0.committed_pos || a0.kda_root_slot != before0.kda_root_slot ||
            a1.committed_pos != before1.committed_pos || a1.kda_root_slot != before1.kda_root_slot ||
            dev_roots[s0] != before0.kda_root_slot || dev_roots[s1] != before1.kda_root_slot) {
            std::fprintf(stderr, "FAIL: Test 1b (%s) partially mutated host or device state!\n", label);
            return false;
        }
        return true;
    };

    // (a) Broken parent chain on s1: [0, 3] skips parent 1!
    {
        SchedSeqCommitReq bad[2] = {make_valid_s0(), {}};
        bad[1].seq_id = s1;
        bad[1].accepted_count = 2u;
        bad[1].accepted_rows[0] = slc1.row_start + 0u;
        bad[1].accepted_rows[1] = slc1.row_start + 3u;  // parent is row 1, NOT row 0!
        bad[1].winning_kda_slot = db.rows[slc1.row_start + 3u].kda_out_slot;
        if (sched_v7_commit_batch(eng, &db, bad, 2u, 0u, 0) != SCHED_ERR_INVALID_ARG ||
            !verify_unchanged("broken parent chain")) {
            sched_v7_free(eng);
            return false;
        }
    }
    // (b) Wrong winning_kda_slot on s1 (mismatches last accepted row's kda_out_slot!)
    {
        SchedSeqCommitReq bad[2] = {make_valid_s0(), {}};
        bad[1].seq_id = s1;
        bad[1].accepted_count = 1u;
        bad[1].accepted_rows[0] = slc1.row_start + 0u;
        bad[1].winning_kda_slot = db.rows[slc1.row_start + 1u].kda_out_slot;  // wrong slot!
        if (sched_v7_commit_batch(eng, &db, bad, 2u, 0u, 0) != SCHED_ERR_INVALID_ARG ||
            !verify_unchanged("wrong winning_kda_slot")) {
            sched_v7_free(eng);
            return false;
        }
    }
    // (c) Duplicate seq_id across commits!
    {
        SchedSeqCommitReq bad[2] = {make_valid_s0(), make_valid_s0()};
        if (sched_v7_commit_batch(eng, &db, bad, 2u, 0u, 0) != SCHED_ERR_INVALID_ARG ||
            !verify_unchanged("duplicate seq_id")) {
            sched_v7_free(eng);
            return false;
        }
    }
    // (d) Out-of-slice row index (using s0's row inside s1's commit)!
    {
        SchedSeqCommitReq bad[2] = {make_valid_s0(), {}};
        bad[1].seq_id = s1;
        bad[1].accepted_count = 1u;
        bad[1].accepted_rows[0] = slc0.row_start + 0u;
        bad[1].winning_kda_slot = db.rows[slc0.row_start + 0u].kda_out_slot;
        if (sched_v7_commit_batch(eng, &db, bad, 2u, 0u, 0) != SCHED_ERR_INVALID_ARG ||
            !verify_unchanged("out-of-slice row")) {
            sched_v7_free(eng);
            return false;
        }
    }
    // (e) Upfront KV page exhaustion on s1 (pos 255 -> 257 needs page 1, but kv_phys_pages == 2 is FULL!):
    //     MUST return SCHED_ERR_ADMISSION and leave s0 100% UNMUTATED!
    {
        SchedSeqCommitReq oom[2] = {make_valid_s0(), {}};
        oom[1].seq_id = s1;
        oom[1].accepted_count = 2u;  // 255 + 2 = 257 -> needs new page 1!
        oom[1].accepted_rows[0] = slc1.row_start + 0u;
        oom[1].accepted_rows[1] = slc1.row_start + 1u;
        oom[1].accepted_tokens[0] = 201; oom[1].accepted_tokens[1] = 202;
        oom[1].winning_kda_slot = db.rows[slc1.row_start + 1u].kda_out_slot;
        if (sched_v7_commit_batch(eng, &db, oom, 2u, 0u, 0) != SCHED_ERR_ADMISSION ||
            !verify_unchanged("atomic KV admission rollback")) {
            sched_v7_free(eng);
            return false;
        }
    }
    // (f) Now commit valid s0 (3 tokens -> pos 253, fits page 0) + valid s1 (1 token -> pos 256, fits page 0)!
    {
        SchedSeqCommitReq ok[2] = {make_valid_s0(), {}};
        ok[1].seq_id = s1;
        ok[1].accepted_count = 1u;
        ok[1].accepted_rows[0] = slc1.row_start + 0u;
        ok[1].accepted_tokens[0] = 201;
        ok[1].winning_kda_slot = db.rows[slc1.row_start + 0u].kda_out_slot;
        if (sched_v7_commit_batch(eng, &db, ok, 2u, 0u, 0) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 1b valid commit after rejected attempts failed!\n");
            sched_v7_free(eng);
            return false;
        }
    }

    sched_v7_seq_release(eng, s0, 0);
    sched_v7_seq_release(eng, s1, 0);
    cudaDeviceSynchronize();
    sched_v7_reclaim_retired_slots(eng, sched_v7_current_epoch(eng) + 10ull);
    SchedMemUsage u{};
    sched_v7_get_mem_usage(eng, &u);
    sched_v7_free(eng);
    if (u.kv_pages_used != 0u || u.kda_slots_used != 0u || u.seqs_retired_pending != 0u) {
        std::fprintf(stderr, "FAIL: Test 1b leaked resources (kv=%u kda=%u seq=%u)!\n",
                     u.kv_pages_used, u.kda_slots_used, u.seqs_retired_pending);
        return false;
    }
    std::printf("  [PASS] Test 1b: Atomic batch commit rejected all 5 invalid/OOM cases with 0 partial mutations!\n");
    return true;
}

// ============================================================================
// TEST 2: Exact Prefix-Tree Cache Hit (4K Shared Prefix, 4 Agents) vs Cold Prefill
// ============================================================================
#if KIMI_COALESCE_COLD_PREFIX
static bool run_prefix_batch(SchedEngine* eng, BatchActs& acts, SyntheticKdaLayerWeights* lw,
                             uint32_t kda_layers, uint32_t mla_layers, uint32_t insert_cache) {
    BatchedStepDescriptor batch{};
    if (sched_v7_build_batch(eng, nullptr, nullptr, nullptr, 64u, 0.7f, &batch, 0) != SCHED_OK) {
        return false;
    }
    if (batch.num_rows == 0u) return false;
    acts.fill_for_batch(batch);
    for (uint32_t l = 0; l < kda_layers; l++) {
        if (sched_v7_launch_batched_kda_layer(
            eng, &batch, l, acts.d_q, acts.d_k, acts.d_v, acts.d_g,
            acts.d_fb, acts.d_b, lw[l].d_conv_q, lw[l].d_conv_k, lw[l].d_conv_v,
            lw[l].d_dt_bias, lw[l].d_a_log, lw[l].d_o_norm, acts.d_out, 0) != SCHED_OK) return false;
    }
    std::vector<uint32_t> kv_r, kv_p, kv_o;
    std::vector<SchedSeqCommitReq> cms;
    for (uint32_t si = 0; si < batch.num_seqs; si++) {
        const auto& slc = batch.seqs[si];
        SchedSeqCommitReq cm{};
        cm.seq_id = slc.seq_id;
        if (slc.is_prefill) {
            cm.accepted_count = slc.row_count;
            cm.winning_kda_slot = batch.rows[slc.row_start + slc.row_count - 1u].kda_out_slot;
            for (uint32_t k = 0; k < slc.row_count; k++) {
                uint32_t br = slc.row_start + k;
                cm.accepted_rows[k]   = br;
                cm.accepted_tokens[k] = batch.rows[br].token_id;
                kv_r.push_back(br);
                kv_p.push_back(batch.rows[br].kv_phys_page);
                kv_o.push_back(batch.rows[br].kv_page_off);
            }
        } else {
            // Already finished prefill: no-op commit so decode state stays at exact end of prompt!
            cm.accepted_count = 0u;
            cm.winning_kda_slot = SCHED_INVALID_SLOT;
        }
        cms.push_back(cm);
    }
    if (!kv_r.empty()) {
        for (uint32_t ml = 0; ml < mla_layers; ml++) {
            if (sched_v7_launch_batched_mla_kv_write(
                    eng, ml, acts.d_mla_kv, kv_r.data(), kv_p.data(), kv_o.data(), uint32_t(kv_r.size()), 0)
                != SCHED_OK) return false;
        }
    }
    if (sched_v7_commit_batch(eng, &batch, cms.data(), uint32_t(cms.size()), insert_cache, 0) != SCHED_OK) {
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    sched_v7_reclaim_retired_slots(eng, batch.step_epoch);
    return true;
}

#endif

static bool test_prefix_tree_cache_exactness() {
    std::printf("\n=== [TEST 2] Exact Prefix-Tree Cache (4 Agents x 4K Shared Prefix) vs Cold Prefill ===\n");
    const uint32_t KDA_L = 2u;
    const uint32_t MLA_L = 2u;
    const uint32_t SHARED_LEN = 4096u;  // 16 exact 256-token blocks!
    const uint32_t SUFFIX_LENS[4] = {37u, 89u, 150u, 270u};

    SyntheticKdaLayerWeights lw[KDA_L];
    for (uint32_t l = 0; l < KDA_L; l++) lw[l].init(2000ull + l * 131ull);
    BatchActs acts{};
    acts.init();

    // Shared 4096-token prefix + 4 diverging agent suffixes
    std::vector<uint32_t> shared_prefix(SHARED_LEN);
    for (uint32_t t = 0; t < SHARED_LEN; t++) {
        shared_prefix[t] = uint32_t((splitmix64(0x55550000ull + t) % 40000ull) + 100u);
    }
    std::vector<std::vector<uint32_t>> agent_prompts(4);
    for (uint32_t a = 0; a < 4u; a++) {
        agent_prompts[a] = shared_prefix;
        for (uint32_t t = 0; t < SUFFIX_LENS[a]; t++) {
            agent_prompts[a].push_back(uint32_t(60000u + a * 1000u + t));
        }
    }

    auto prefill_and_decode_one = [&](SchedEngine* eng, uint32_t sid, uint32_t insert_cache) -> bool {
        while (true) {
            SchedSeqInfo inf{};
            sched_v7_seq_info(eng, sid, &inf);
            if (inf.state != SCHED_SEQ_PREFILL) break;

            BatchedStepDescriptor batch{};
            if (sched_v7_build_batch(eng, nullptr, nullptr, nullptr, 64u, 0.7f, &batch, 0) != SCHED_OK) {
                return false;
            }
            if (batch.num_rows == 0u) break;
            acts.fill_for_batch(batch);
            for (uint32_t l = 0; l < KDA_L; l++) {
                sched_v7_launch_batched_kda_layer(
                    eng, &batch, l, acts.d_q, acts.d_k, acts.d_v, acts.d_g,
                    acts.d_fb, acts.d_b, lw[l].d_conv_q, lw[l].d_conv_k, lw[l].d_conv_v,
                    lw[l].d_dt_bias, lw[l].d_a_log, lw[l].d_o_norm, acts.d_out, 0);
            }
            std::vector<uint32_t> kv_r, kv_p, kv_o;
            std::vector<SchedSeqCommitReq> cms;
            for (uint32_t si = 0; si < batch.num_seqs; si++) {
                const auto& slc = batch.seqs[si];
                SchedSeqCommitReq cm{};
                cm.seq_id = slc.seq_id;
                if (slc.is_prefill) {
                    cm.accepted_count = slc.row_count;
                    cm.winning_kda_slot = batch.rows[slc.row_start + slc.row_count - 1u].kda_out_slot;
                    for (uint32_t k = 0; k < slc.row_count; k++) {
                        uint32_t br = slc.row_start + k;
                        cm.accepted_rows[k]   = br;
                        cm.accepted_tokens[k] = batch.rows[br].token_id;
                        kv_r.push_back(br);
                        kv_p.push_back(batch.rows[br].kv_phys_page);
                        kv_o.push_back(batch.rows[br].kv_page_off);
                    }
                } else {
                    // Already finished prefill: no-op commit so decode state stays at exact end of prompt!
                    cm.accepted_count = 0u;
                    cm.winning_kda_slot = SCHED_INVALID_SLOT;
                }
                cms.push_back(cm);
            }
            if (!kv_r.empty()) {
                for (uint32_t ml = 0; ml < MLA_L; ml++) {
                    sched_v7_launch_batched_mla_kv_write(
                        eng, ml, acts.d_mla_kv, kv_r.data(), kv_p.data(), kv_o.data(), uint32_t(kv_r.size()), 0);
                }
            }
            if (sched_v7_commit_batch(eng, &batch, cms.data(), uint32_t(cms.size()), insert_cache, 0) != SCHED_OK) {
                return false;
            }
            cudaDeviceSynchronize();
            sched_v7_reclaim_retired_slots(eng, batch.step_epoch);
        }
        return true;
    };

    // 1) Run Cached Engine: Agent 0 populates 16 prefix blocks, then Agents 1, 2, 3 hit ALL 16 blocks!
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.max_seqs = 8u;
    cfg.world_size = 1u;  // Replicated single-GPU full-page verification
    cfg.num_kda_layers = KDA_L;
    cfg.num_mla_layers = MLA_L;
    cfg.kv_phys_pages  = 128u;
    cfg.kda_slab_slots = 64u;
    cfg.max_seq_pages  = 32u;
    cfg.usable_mem_bytes = 120ull << 30;
    cfg.resident_weights_bytes = 0ull;
    cfg.arena_bytes = 0ull;
    cfg.reserve_bytes = 0ull;

    SchedEngine* eng_cached = nullptr;
    sched_v7_init(&cfg, &eng_cached);

    uint32_t sids[4] = {};
    SchedPrefixMatch pms[4]{};
    // Agent 0 cold-prefills and populates prefix cache
    sched_v7_seq_create(eng_cached, agent_prompts[0].data(), uint32_t(agent_prompts[0].size()),
                        8u, 111, 1u, &sids[0], &pms[0]);
    if (!prefill_and_decode_one(eng_cached, sids[0], 1u)) return false;

    uint32_t cached_blocks_after_a0 = sched_v7_prefix_cache_num_blocks(eng_cached);
    // Now admit Agents 1, 2, 3 concurrently — ALL 3 MUST hit all 16 blocks (4096 tokens)!
    for (uint32_t a = 1; a < 4u; a++) {
        if (sched_v7_seq_create(eng_cached, agent_prompts[a].data(), uint32_t(agent_prompts[a].size()),
                                8u, 111 + a, 1u, &sids[a], &pms[a]) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Agent %u admission failed\n", a);
            return false;
        }
        if (pms[a].matched_blocks != 16u || pms[a].matched_tokens != SHARED_LEN) {
            std::fprintf(stderr, "FAIL: Agent %u expected 16 matched blocks, got %u\n", a, pms[a].matched_blocks);
            return false;
        }
    }
    // Prefill ONLY the diverging suffixes of Agents 1, 2, 3!
    for (uint32_t a = 1; a < 4u; a++) {
        if (!prefill_and_decode_one(eng_cached, sids[a], 1u)) return false;
    }

    // Check zero-copy KV page sharing: 4 agents x 4K+suffix would need >= 69 pages uncached,
    // but with prefix cache sharing all 16 blocks, total used pages MUST be ONLY 16 + 1+1+1+2 = 21 pages!
    SchedMemUsage u_shared{};
    sched_v7_get_mem_usage(eng_cached, &u_shared);

    SeqGpuSnapshot cached_snaps[4];
    for (uint32_t a = 0; a < 4u; a++) {
        cached_snaps[a] = capture_seq_snapshot(eng_cached, sids[a], KDA_L, MLA_L);
    }

    // 2) Run Cold Full Prefill Reference for Agents 1, 2, 3 (prefix cache disabled!)
    uint32_t kda_diffs = 0, conv_diffs = 0, mla_diffs = 0;
    for (uint32_t a = 1; a < 4u; a++) {
        SchedEngine* eng_cold = nullptr;
        sched_v7_init(&cfg, &eng_cold);
        uint32_t csid = 0;
        sched_v7_seq_create(eng_cold, agent_prompts[a].data(), uint32_t(agent_prompts[a].size()),
                            8u, 111 + a, 0u, &csid, nullptr);
        if (!prefill_and_decode_one(eng_cold, csid, 0u)) return false;
        SeqGpuSnapshot cold_snap = capture_seq_snapshot(eng_cold, csid, KDA_L, MLA_L);
        if (cached_snaps[a].kda_state_bits != cold_snap.kda_state_bits) kda_diffs++;
        if (cached_snaps[a].kda_conv_bits  != cold_snap.kda_conv_bits)  conv_diffs++;
        if (cached_snaps[a].mla_kv_bits    != cold_snap.mla_kv_bits)    mla_diffs++;
        sched_v7_free(eng_cold);
    }

    // 3) Verify clean LRU leaf eviction & 0 leaked resources after releasing all 4 agents!
    for (uint32_t a = 0; a < 4u; a++) sched_v7_seq_release(eng_cached, sids[a], 0);
    cudaDeviceSynchronize();
    sched_v7_reclaim_retired_slots(eng_cached, 100000ull);
    uint32_t blocks_before_evict = sched_v7_prefix_cache_num_blocks(eng_cached);
    sched_v7_prefix_cache_evict_lru(eng_cached, ~0ull);
    sched_v7_reclaim_retired_slots(eng_cached, 100000ull);
    SchedMemUsage u_after{};
    sched_v7_get_mem_usage(eng_cached, &u_after);
    sched_v7_free(eng_cached);

    for (uint32_t l = 0; l < KDA_L; l++) lw[l].free();
    acts.free();

    std::printf("  [CACHE]  Agent 0 cached %u blocks -> Agents 1..3 hit 16/16 blocks (4096 tok skipped!)\n",
                cached_blocks_after_a0);
    std::printf("  [SHARE]  4 concurrent agents used ONLY %u KV pages total (vs 69 uncached = 3.29x page reduction!)\n",
                u_shared.kv_pages_used);
    std::printf("  [PARITY] Cache-Hit vs Cold Full Prefill (Agents 1..3): KDA diffs=%u | conv diffs=%u | MLA KV diffs=%u\n",
                kda_diffs, conv_diffs, mla_diffs);
    std::printf("  [EVICT]  LRU leaf eviction reclaimed %u cached blocks -> used_kv=%u, used_kda=%u (0 leaks!)\n",
                blocks_before_evict, u_after.kv_pages_used, u_after.kda_slots_used);

    if (kda_diffs || conv_diffs || mla_diffs || u_shared.kv_pages_used != 21u ||
        u_after.kv_pages_used != 0u || u_after.kda_slots_used != 0u) {
        std::fprintf(stderr, "FAIL: Test 2 prefix cache parity or eviction check failed!\n");
        return false;
    }

    // 2b. Verify Multi-Token SpecTree Commit Crossing pos 254 -> 258 Captures Exact Token-256 Block!
    {
        SyntheticKdaLayerWeights lw2[KDA_L];
        for (uint32_t l = 0; l < KDA_L; l++) lw2[l].init(3000ull + l * 71ull);
        BatchActs acts2{};
        acts2.init();

        SchedEngine* eng_x = nullptr;
        sched_v7_init(&cfg, &eng_x);

        // Prompt of 254 tokens (just 2 tokens shy of the 256-token boundary!)
        std::vector<uint32_t> p254(254u);
        for (uint32_t t = 0; t < 254u; t++) p254[t] = 7000u + t;
        uint32_t sid_a = 0;
        sched_v7_seq_create(eng_x, p254.data(), 254u, 16u, 901, 1u, &sid_a, nullptr);

        // Prefill all 254 tokens -> enters DECODE at committed_pos = 254 (0 blocks cached yet)
        while (true) {
            SchedSeqInfo inf{};
            sched_v7_seq_info(eng_x, sid_a, &inf);
            if (inf.state != SCHED_SEQ_PREFILL) break;
            BatchedStepDescriptor b{};
            sched_v7_build_batch(eng_x, nullptr, nullptr, nullptr, 64u, 0.7f, &b, 0);
            acts2.fill_for_batch(b);
            for (uint32_t l = 0; l < KDA_L; l++) {
                sched_v7_launch_batched_kda_layer(
                    eng_x, &b, l, acts2.d_q, acts2.d_k, acts2.d_v, acts2.d_g,
                    acts2.d_fb, acts2.d_b, lw2[l].d_conv_q, lw2[l].d_conv_k, lw2[l].d_conv_v,
                    lw2[l].d_dt_bias, lw2[l].d_a_log, lw2[l].d_o_norm, acts2.d_out, 0);
            }
            SchedSeqCommitReq cm{};
            cm.seq_id = sid_a;
            cm.accepted_count = b.seqs[0].row_count;
            cm.winning_kda_slot = b.rows[b.seqs[0].row_count - 1u].kda_out_slot;
            std::vector<uint32_t> kr, kp, ko;
            for (uint32_t k = 0; k < cm.accepted_count; k++) {
                cm.accepted_rows[k] = k; cm.accepted_tokens[k] = b.rows[k].token_id;
                kr.push_back(k); kp.push_back(b.rows[k].kv_phys_page); ko.push_back(b.rows[k].kv_page_off);
            }
            for (uint32_t ml = 0; ml < MLA_L; ml++) {
                sched_v7_launch_batched_mla_kv_write(eng_x, ml, acts2.d_mla_kv, kr.data(), kp.data(), ko.data(), uint32_t(kr.size()), 0);
            }
            sched_v7_commit_batch(eng_x, &b, &cm, 1u, 1u, 0);
            cudaDeviceSynchronize();
            sched_v7_reclaim_retired_slots(eng_x, b.step_epoch);
        }

        // Now run a 4-token SpecTree decode commit crossing 254 -> 258 (tokens at pos 254, 255, 256, 257)!
        uint32_t tnodes[8] = {}; tnodes[sid_a] = 4u;
        const int32_t lin_p[4] = {-1, 0, 1, 2};
        const uint32_t cross_toks[4] = {9254u, 9255u, 9256u, 9257u};
        const int32_t* pp[8] = {}; pp[sid_a] = lin_p;
        const uint32_t* tp[8] = {}; tp[sid_a] = cross_toks;

        BatchedStepDescriptor db{};
        sched_v7_build_batch(eng_x, tnodes, pp, tp, 16u, 0.8f, &db, 0);
        acts2.fill_for_batch(db);
        for (uint32_t l = 0; l < KDA_L; l++) {
            sched_v7_launch_batched_kda_layer(
                eng_x, &db, l, acts2.d_q, acts2.d_k, acts2.d_v, acts2.d_g,
                acts2.d_fb, acts2.d_b, lw2[l].d_conv_q, lw2[l].d_conv_k, lw2[l].d_conv_v,
                lw2[l].d_dt_bias, lw2[l].d_a_log, lw2[l].d_o_norm, acts2.d_out, 0);
        }
        SchedSeqCommitReq dcm{};
        dcm.seq_id = sid_a;
        dcm.accepted_count = 4u;
        for (uint32_t k = 0; k < 4u; k++) { dcm.accepted_rows[k] = k; dcm.accepted_tokens[k] = cross_toks[k]; }
        dcm.winning_kda_slot = db.rows[3].kda_out_slot;
        sched_v7_commit_batch(eng_x, &db, &dcm, 1u, 1u, 0);
        // Write the 4 accepted decode KV rows into their committed pages
        {
            SchedSeqInfo inf{}; sched_v7_seq_info(eng_x, sid_a, &inf);
            std::vector<uint32_t> pages(inf.num_kv_pages); uint32_t np = 0;
            sched_v7_get_seq_pages_host(eng_x, sid_a, pages.data(), inf.num_kv_pages, &np);
            uint32_t kr[4], kp[4], ko[4];
            for (uint32_t k = 0; k < 4u; k++) {
                uint32_t pos = 254u + k;
                kr[k] = k; kp[k] = pages[pos >> 8]; ko[k] = pos & 255u;
            }
            for (uint32_t ml = 0; ml < MLA_L; ml++) {
                sched_v7_launch_batched_mla_kv_write(eng_x, ml, acts2.d_mla_kv, kr, kp, ko, 4u, 0);
            }
        }
        cudaDeviceSynchronize();
        sched_v7_reclaim_retired_slots(eng_x, db.step_epoch);

        uint32_t blks_after_cross = sched_v7_prefix_cache_num_blocks(eng_x);
        // Now launch Session B with [p254, 9254, 9255, 9999, 9998] -> MUST HIT 1 block (256 tokens)!
        std::vector<uint32_t> pb = p254;
        pb.push_back(9254u); pb.push_back(9255u); pb.push_back(9999u); pb.push_back(9998u);
        uint32_t sid_b = 0; SchedPrefixMatch pmb{};
        sched_v7_seq_create(eng_x, pb.data(), uint32_t(pb.size()), 4u, 902, 1u, &sid_b, &pmb);

        // Prefill ONLY the 2 uncached suffix tokens of Session B, then compare vs Cold 258-token prefill!
        while (true) {
            SchedSeqInfo inf{}; sched_v7_seq_info(eng_x, sid_b, &inf);
            if (inf.state != SCHED_SEQ_PREFILL) break;
            BatchedStepDescriptor b{};
            sched_v7_build_batch(eng_x, nullptr, nullptr, nullptr, 64u, 0.7f, &b, 0);
            acts2.fill_for_batch(b);
            for (uint32_t l = 0; l < KDA_L; l++) {
                sched_v7_launch_batched_kda_layer(
                    eng_x, &b, l, acts2.d_q, acts2.d_k, acts2.d_v, acts2.d_g,
                    acts2.d_fb, acts2.d_b, lw2[l].d_conv_q, lw2[l].d_conv_k, lw2[l].d_conv_v,
                    lw2[l].d_dt_bias, lw2[l].d_a_log, lw2[l].d_o_norm, acts2.d_out, 0);
            }
            std::vector<SchedSeqCommitReq> cms; std::vector<uint32_t> kr, kp, ko;
            for (uint32_t si = 0; si < b.num_seqs; si++) {
                const auto& slc = b.seqs[si];
                SchedSeqCommitReq cm{}; cm.seq_id = slc.seq_id;
                if (slc.is_prefill) {
                    cm.accepted_count = slc.row_count;
                    cm.winning_kda_slot = b.rows[slc.row_start + slc.row_count - 1u].kda_out_slot;
                    for (uint32_t k = 0; k < slc.row_count; k++) {
                        uint32_t br = slc.row_start + k;
                        cm.accepted_rows[k] = br; cm.accepted_tokens[k] = b.rows[br].token_id;
                        kr.push_back(br); kp.push_back(b.rows[br].kv_phys_page); ko.push_back(b.rows[br].kv_page_off);
                    }
                } else {
                    cm.accepted_count = 0u; cm.winning_kda_slot = SCHED_INVALID_SLOT;
                }
                cms.push_back(cm);
            }
            if (!kr.empty()) {
                for (uint32_t ml = 0; ml < MLA_L; ml++) {
                    sched_v7_launch_batched_mla_kv_write(eng_x, ml, acts2.d_mla_kv, kr.data(), kp.data(), ko.data(), uint32_t(kr.size()), 0);
                }
            }
            sched_v7_commit_batch(eng_x, &b, cms.data(), uint32_t(cms.size()), 1u, 0);
            cudaDeviceSynchronize();
            sched_v7_reclaim_retired_slots(eng_x, b.step_epoch);
        }
        SeqGpuSnapshot snap_hit = capture_seq_snapshot(eng_x, sid_b, KDA_L, MLA_L);

        // Cold reference for Session B
        SchedEngine* eng_c = nullptr;
        sched_v7_init(&cfg, &eng_c);
        uint32_t sid_c = 0;
        sched_v7_seq_create(eng_c, pb.data(), uint32_t(pb.size()), 4u, 902, 0u, &sid_c, nullptr);
        while (true) {
            SchedSeqInfo inf{}; sched_v7_seq_info(eng_c, sid_c, &inf);
            if (inf.state != SCHED_SEQ_PREFILL) break;
            BatchedStepDescriptor b{};
            sched_v7_build_batch(eng_c, nullptr, nullptr, nullptr, 64u, 0.7f, &b, 0);
            acts2.fill_for_batch(b);
            for (uint32_t l = 0; l < KDA_L; l++) {
                sched_v7_launch_batched_kda_layer(
                    eng_c, &b, l, acts2.d_q, acts2.d_k, acts2.d_v, acts2.d_g,
                    acts2.d_fb, acts2.d_b, lw2[l].d_conv_q, lw2[l].d_conv_k, lw2[l].d_conv_v,
                    lw2[l].d_dt_bias, lw2[l].d_a_log, lw2[l].d_o_norm, acts2.d_out, 0);
            }
            SchedSeqCommitReq cm{}; cm.seq_id = sid_c; cm.accepted_count = b.seqs[0].row_count;
            cm.winning_kda_slot = b.rows[cm.accepted_count - 1u].kda_out_slot;
            std::vector<uint32_t> kr, kp, ko;
            for (uint32_t k = 0; k < cm.accepted_count; k++) {
                cm.accepted_rows[k] = k; cm.accepted_tokens[k] = b.rows[k].token_id;
                kr.push_back(k); kp.push_back(b.rows[k].kv_phys_page); ko.push_back(b.rows[k].kv_page_off);
            }
            for (uint32_t ml = 0; ml < MLA_L; ml++) {
                sched_v7_launch_batched_mla_kv_write(eng_c, ml, acts2.d_mla_kv, kr.data(), kp.data(), ko.data(), uint32_t(kr.size()), 0);
            }
            sched_v7_commit_batch(eng_c, &b, &cm, 1u, 0u, 0);
            cudaDeviceSynchronize();
            sched_v7_reclaim_retired_slots(eng_c, b.step_epoch);
        }
        SeqGpuSnapshot snap_cold = capture_seq_snapshot(eng_c, sid_c, KDA_L, MLA_L);

        bool exact_cross = (blks_after_cross == 1u && pmb.matched_blocks == 1u &&
                            snap_hit.kda_state_bits == snap_cold.kda_state_bits &&
                            snap_hit.kda_conv_bits  == snap_cold.kda_conv_bits &&
                            snap_hit.mla_kv_bits    == snap_cold.mla_kv_bits);
        sched_v7_free(eng_c);
        sched_v7_free(eng_x);
        for (uint32_t l = 0; l < KDA_L; l++) lw2[l].free();
        acts2.free();
        if (!exact_cross) {
            std::fprintf(stderr, "FAIL: 2b multi-token boundary crossing (254->258) prefix cache failed! blks=%u hit=%u\n",
                         blks_after_cross, pmb.matched_blocks);
            return false;
        }
        std::printf("  [PASS] 2b. Multi-token SpecTree crossing (pos 254->258) cached exact pos-256 KDA+KV (0 bit-diffs!)\n");
    }

    // 2c. P0 #1: Single Long 32,768-Token (128-Block!) Request with Prefix Cache ON & Only 16 KDA Slots!
    //     Must NEVER exhaust working KDA slots or stall at 16,384 tokens!
    {
        SchedConfig lcfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
        lcfg.max_seqs = 4u;
        lcfg.world_size = 6u;
        lcfg.allocate_gpu_slabs = 0u;  // Fast metadata+accounting verification across 32,768 tokens
        lcfg.kv_phys_pages  = 256u;
        lcfg.kda_slab_slots = 16u;     // Intentionally << 128 blocks to stress KDA cap!
        lcfg.max_seq_pages  = 256u;

        SchedEngine* eng_long = nullptr;
        if (sched_v7_init(&lcfg, &eng_long) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: 2c long-context init failed!\n");
            return false;
        }
        const uint32_t LONG_LEN = 32768u;
        std::vector<uint32_t> long_prompt(LONG_LEN);
        for (uint32_t t = 0; t < LONG_LEN; t++) long_prompt[t] = 10000u + (t % 30000u);
        uint32_t lsid = 0;
        if (sched_v7_seq_create(eng_long, long_prompt.data(), LONG_LEN, 8u, 777, 1u, &lsid, nullptr) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: 2c seq_create failed!\n");
            sched_v7_free(eng_long);
            return false;
        }
        uint32_t steps = 0;
        while (true) {
            SchedSeqInfo inf{};
            sched_v7_seq_info(eng_long, lsid, &inf);
            if (inf.state == SCHED_SEQ_DECODE) break;
            BatchedStepDescriptor b{};
            SchedStatus bst = sched_v7_build_batch(eng_long, nullptr, nullptr, nullptr, 64u, 0.7f, &b, 0);
            if (bst != SCHED_OK || b.num_rows == 0u) {
                std::fprintf(stderr, "FAIL: 2c P0 #1 stalled at pos %u (st=%d rows=%u)!\n",
                             inf.committed_pos, int(bst), b.num_rows);
                sched_v7_free(eng_long);
                return false;
            }
            SchedSeqCommitReq cm{};
            cm.seq_id = lsid;
            cm.accepted_count = b.seqs[0].row_count;
            for (uint32_t k = 0; k < cm.accepted_count; k++) {
                cm.accepted_rows[k]   = b.seqs[0].row_start + k;
                cm.accepted_tokens[k] = b.rows[b.seqs[0].row_start + k].token_id;
            }
            cm.winning_kda_slot = b.rows[b.seqs[0].row_start + cm.accepted_count - 1u].kda_out_slot;
            if (sched_v7_commit_batch(eng_long, &b, &cm, 1u, 1u, 0) != SCHED_OK) {
                std::fprintf(stderr, "FAIL: 2c commit failed at step %u!\n", steps);
                sched_v7_free(eng_long);
                return false;
            }
            sched_v7_reclaim_retired_slots(eng_long, b.step_epoch);
            steps++;
        }
        // Also run 4 decode steps after 32,768-token prefill
        for (uint32_t d = 0; d < 4u; d++) {
            BatchedStepDescriptor b{};
            if (sched_v7_build_batch(eng_long, nullptr, nullptr, nullptr, 16u, 0.5f, &b, 0) != SCHED_OK ||
                b.num_rows == 0u) {
                std::fprintf(stderr, "FAIL: 2c post-32K decode stalled at step %u!\n", d);
                sched_v7_free(eng_long);
                return false;
            }
            SchedSeqCommitReq cm{};
            cm.seq_id = lsid;
            cm.accepted_count = 1u;
            cm.accepted_rows[0] = b.seqs[0].row_start;
            cm.accepted_tokens[0] = 555u + d;
            cm.winning_kda_slot = b.rows[b.seqs[0].row_start].kda_out_slot;
            if (sched_v7_commit_batch(eng_long, &b, &cm, 1u, 1u, 0) != SCHED_OK) {
                sched_v7_free(eng_long);
                return false;
            }
            sched_v7_reclaim_retired_slots(eng_long, b.step_epoch);
        }
        uint32_t cached_long = sched_v7_prefix_cache_num_blocks(eng_long);
        SchedMemUsage ul_active{};
        sched_v7_get_mem_usage(eng_long, &ul_active);
        sched_v7_seq_release(eng_long, lsid, 0);
        sched_v7_reclaim_retired_slots(eng_long, sched_v7_current_epoch(eng_long) + 100ull);
        sched_v7_prefix_cache_evict_lru(eng_long, ~0ull);
        sched_v7_reclaim_retired_slots(eng_long, sched_v7_current_epoch(eng_long) + 100ull);
        SchedMemUsage ul{};
        sched_v7_get_mem_usage(eng_long, &ul);
        sched_v7_free(eng_long);
        if (cached_long != 128u || ul_active.kda_slots_used >= 16u ||
            ul.kv_pages_used != 0u || ul.kda_slots_used != 0u) {
            std::fprintf(stderr, "FAIL: 2c P0 #1 cap/leak check failed! cached=%u active_kda=%u kv=%u kda=%u\n",
                         cached_long, ul_active.kda_slots_used, ul.kv_pages_used, ul.kda_slots_used);
            return false;
        }
        std::printf("  [PASS] 2c. P0 #1 32,768-Token (128-Block) Single Request w/ 16 KDA Slots: %u chunks + 4 decode, all %u prefix blocks registered (kda_used=%u/16), 0 stalls & 0 leaks!\n",
                    steps, cached_long, ul_active.kda_slots_used);
    }

    std::printf("  [PASS] Test 2: Exact Prefix-Tree Cache 100%% BIT-EXACT (KL = 0.0) + 0 leaks!\n");
    return true;
}

// ============================================================================
// TEST 3: Adaptive SpecTree(C) + 4M BF16 / 7M FP8 Admission + 100-Cycle Soak
// ============================================================================
static bool test_physical_slabs_and_retirement() {
    // 3d. Verify 6-way sharded physical GPU slab divides by world_size (matches accounting ledger!)
    {
        SchedConfig sc6 = sched_v7_default_config(SCHED_KV_BF16_EXACT);
        sc6.num_kda_layers = 1u;
        sc6.num_mla_layers = 2u;
        sc6.kv_phys_pages  = 600u;  // 600 logical pages / 6 ranks = EXACTLY 100 local physical GPU pages!
        sc6.kda_slab_slots = 4u;
        sc6.allocate_gpu_slabs = 1u;
        SchedEngine* eng6 = nullptr;
        if (sched_v7_init(&sc6, &eng6) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: 3d 6-way sharded GPU slab init failed!\n");
            return false;
        }
        uint32_t alloc_p = sched_v7_get_gpu_kv_pages_allocated(eng6);
        sched_v7_free(eng6);
        if (alloc_p != 164u) {
            std::fprintf(stderr, "FAIL: 3d expected 100 sharded and 64 replicated local GPU pages, got %u!\n", alloc_p);
            return false;
        }
        std::printf("  [PASS] 3d. 6-Way Sharded GPU Slab Allocation: 600 logical pages / 6 + 64 replicas = %u local pages/rank (exact match!)\n",
                    alloc_p);
    }

    // 3e. P0 #13 Live-Stream Deferred KV Page, KDA Slot & Sequence Slot Retirement (incl. prefix eviction!)
    {
        SchedConfig sc_live = sched_v7_default_config(SCHED_KV_BF16_EXACT);
        sc_live.max_seqs = 1u;  // Single sequence slot so premature reuse is immediately detectable!
        sc_live.world_size = 1u;
        sc_live.num_kda_layers = 1u;
        sc_live.num_mla_layers = 1u;
        sc_live.kv_phys_pages  = 8u;
        sc_live.kda_slab_slots = 8u;
        sc_live.max_seq_pages  = 8u;
        sc_live.usable_mem_bytes = 120ull << 30;
        sc_live.resident_weights_bytes = 0ull;
        sc_live.arena_bytes = 0ull;
        sc_live.reserve_bytes = 0ull;

        SchedEngine* eng_live = nullptr;
        if (sched_v7_init(&sc_live, &eng_live) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: 3e init failed!\n");
            return false;
        }
        // Prefill 260 tokens (caches 1 prefix block at pos 256 + 1 active page for pos 256..259)
        std::vector<uint32_t> pr260(260u, 77u);
        uint32_t sid0 = 0;
        if (sched_v7_seq_create(eng_live, pr260.data(), 260u, 8u, 55, 1u, &sid0, nullptr) != SCHED_OK) {
            sched_v7_free(eng_live);
            return false;
        }
        while (true) {
            SchedSeqInfo inf{};
            sched_v7_seq_info(eng_live, sid0, &inf);
            if (inf.state != SCHED_SEQ_PREFILL) break;
            BatchedStepDescriptor b{};
            sched_v7_build_batch(eng_live, nullptr, nullptr, nullptr, 64u, 0.7f, &b, 0);
            SchedSeqCommitReq cm{};
            cm.seq_id = sid0;
            cm.accepted_count = b.seqs[0].row_count;
            for (uint32_t k = 0; k < cm.accepted_count; k++) {
                cm.accepted_rows[k] = k;
                cm.accepted_tokens[k] = b.rows[k].token_id;
            }
            cm.winning_kda_slot = b.rows[cm.accepted_count - 1u].kda_out_slot;
            sched_v7_commit_batch(eng_live, &b, &cm, 1u, 1u, 0);
            cudaDeviceSynchronize();
            sched_v7_reclaim_retired_slots(eng_live, b.step_epoch);
        }

        // Launch a ~25-40ms busy GPU kernel on a dedicated non-blocking stream!
        cudaStream_t busy_stream = nullptr;
        cudaStreamCreateWithFlags(&busy_stream, cudaStreamNonBlocking);
        unsigned long long* d_sink = nullptr;
        cudaMalloc(&d_sink, sizeof(unsigned long long));
        busy_delay_cycles_kernel<<<1, 1, 0, busy_stream>>>(120000000ull, d_sink);

        // Release seq0 on busy_stream + attempt eager prefix eviction & reclaim WHILE GPU IS BUSY!
        if (sched_v7_seq_release(eng_live, sid0, busy_stream) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: 3e seq_release failed!\n");
            return false;
        }
        sched_v7_prefix_cache_evict_lru(eng_live, ~0ull);
        sched_v7_reclaim_retired_slots(eng_live, sched_v7_current_epoch(eng_live) + 100ull);

        SchedSeqInfo info_busy{};
        sched_v7_seq_info(eng_live, sid0, &info_busy);
        SchedMemUsage u_busy{};
        sched_v7_get_mem_usage(eng_live, &u_busy);
        uint32_t reuse_sid = 0;
        SchedStatus reuse_busy_st = sched_v7_seq_create(eng_live, pr260.data(), 16u, 4u, 56, 0u, &reuse_sid, nullptr);

        // Now wait for busy_stream to finish and reclaim!
        cudaStreamSynchronize(busy_stream);
        sched_v7_reclaim_retired_slots(eng_live, sched_v7_current_epoch(eng_live) + 100ull);
        SchedSeqInfo info_done{};
        sched_v7_seq_info(eng_live, sid0, &info_done);
        SchedMemUsage u_done{};
        sched_v7_get_mem_usage(eng_live, &u_done);
        SchedStatus reuse_done_st = sched_v7_seq_create(eng_live, pr260.data(), 16u, 4u, 57, 0u, &reuse_sid, nullptr);
        if (reuse_done_st == SCHED_OK) {
            sched_v7_seq_release(eng_live, reuse_sid, 0);
            cudaDeviceSynchronize();
            sched_v7_reclaim_retired_slots(eng_live, sched_v7_current_epoch(eng_live) + 100ull);
        }
        cudaFree(d_sink);
        cudaStreamDestroy(busy_stream);
        sched_v7_free(eng_live);

        if (info_busy.state != SCHED_SEQ_RETIRED ||
            u_busy.kv_pages_retired_pending == 0u ||
            u_busy.kda_slots_retired_pending == 0u ||
            u_busy.seqs_retired_pending != 1u ||
            reuse_busy_st != SCHED_ERR_ADMISSION ||
            info_done.state != SCHED_SEQ_FREE ||
            u_done.kv_pages_used != 0u ||
            u_done.kda_slots_used != 0u ||
            u_done.seqs_retired_pending != 0u ||
            reuse_done_st != SCHED_OK) {
            std::fprintf(stderr,
                         "FAIL: 3e P0 #13 stream-deferred retirement failed! "
                         "busy(state=%d kv_pend=%u kda_pend=%u seq_pend=%u reuse=%d) "
                         "done(state=%d kv_used=%u kda_used=%u seq_pend=%u reuse=%d)\n",
                         int(info_busy.state), u_busy.kv_pages_retired_pending,
                         u_busy.kda_slots_retired_pending, u_busy.seqs_retired_pending, int(reuse_busy_st),
                         int(info_done.state), u_done.kv_pages_used, u_done.kda_slots_used,
                         u_done.seqs_retired_pending, int(reuse_done_st));
            return false;
        }
        std::printf("  [PASS] 3e. P0 #13 Stream-Deferred Retirement: held KV/KDA/seq+prefix until CUDA event completed, then reclaimed 100%%!\n");
    }

    // 3f. Unified Physical Allocation Plan (BF16 vs FP8+UE8M0+DSA+Bounds) & Ceiling Enforcement!
    {
        SchedConfig def_bf16 = sched_v7_default_config(SCHED_KV_BF16_EXACT);
        SchedConfig def_fp8  = sched_v7_default_config(SCHED_KV_FP8_MLA_BF16_DSA);
        SchedPhysicalPlan p_bf16{}, p_fp8{};
        if (sched_v7_compute_physical_plan(&def_bf16, &p_bf16) != SCHED_OK ||
            sched_v7_compute_physical_plan(&def_fp8, &p_fp8) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: 3f compute_physical_plan failed!\n");
            return false;
        }
        if (p_bf16.total_budget_committed_bytes > def_bf16.usable_mem_bytes ||
            p_fp8.total_budget_committed_bytes  > def_fp8.usable_mem_bytes) {
            std::fprintf(stderr, "FAIL: 3f default config exceeds 120 GiB ceiling! bf16=%.2f fp8=%.2f\n",
                         double(p_bf16.total_budget_committed_bytes) / double(1ull << 30),
                         double(p_fp8.total_budget_committed_bytes) / double(1ull << 30));
            return false;
        }

        // Test actual FP8 physical GPU slab allocation + exact FP8 byte count + FP8 KV write kernel!
        SchedConfig fp8_gpu = def_fp8;
        fp8_gpu.num_kda_layers = 1u;
        fp8_gpu.num_mla_layers = 2u;
        fp8_gpu.kv_phys_pages  = 60u;  // 60 / 6 = 10 local pages
        fp8_gpu.kda_slab_slots = 4u;
        fp8_gpu.allocate_gpu_slabs = 1u;
        SchedPhysicalPlan p_fp8_gpu{};
        sched_v7_compute_physical_plan(&fp8_gpu, &p_fp8_gpu);

        // Ceiling enforcement: 1 byte short of total_budget_committed_bytes MUST reject cleanly!
        SchedConfig over_cfg = fp8_gpu;
        over_cfg.usable_mem_bytes = p_fp8_gpu.total_budget_committed_bytes - 1ull;
        SchedEngine* over_eng = nullptr;
        if (sched_v7_init(&over_cfg, &over_eng) != SCHED_ERR_ADMISSION || over_eng != nullptr) {
            std::fprintf(stderr, "FAIL: 3f init did not reject GPU slab plan exceeding usable_mem_bytes!\n");
            if (over_eng) sched_v7_free(over_eng);
            return false;
        }

        // Exact fit succeeds and allocates FP8 MLA (594 B/tok) + BF16 DSA + CtxV6PageBounds!
        fp8_gpu.usable_mem_bytes = p_fp8_gpu.total_budget_committed_bytes;
        SchedEngine* fp8_eng = nullptr;
        if (sched_v7_init(&fp8_gpu, &fp8_eng) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: 3f exact-fit FP8 GPU init failed!\n");
            return false;
        }
        bool fp8_ok = (sched_v7_get_mla_kv_slab(fp8_eng) == nullptr &&
                       sched_v7_get_mla_kv_slab_fp8(fp8_eng) != nullptr &&
                       sched_v7_get_dsa_kv_slab(fp8_eng) != nullptr &&
                       sched_v7_get_kv_page_bounds_slab(fp8_eng) != nullptr &&
                       p_fp8_gpu.mla_kv_slab_bytes == 74ull * 2ull * 256ull * SCHED_KV_FP8_MLA_BYTES);

        // Exercise the zero-spill FP8+UE8M0 KV write kernel on page 0 (owned by rank 0)!
        std::vector<uint16_t> h_row(CTX_V6_MLA_DIM, f32_to_bf16(0.75f));
        __nv_bfloat16* d_row = nullptr;
        cudaMalloc(&d_row, CTX_V6_MLA_DIM * sizeof(uint16_t));
        cudaMemcpy(d_row, h_row.data(), CTX_V6_MLA_DIM * sizeof(uint16_t), cudaMemcpyHostToDevice);
        uint32_t r0 = 0u, pg0 = 0u, off0 = 3u;
        SchedStatus wst = sched_v7_launch_batched_mla_kv_write(fp8_eng, 0u, d_row, &r0, &pg0, &off0, 1u, 0);
        cudaDeviceSynchronize();
        uint8_t h_fp8_tok[SCHED_KV_FP8_MLA_BYTES] = {};
        cudaMemcpy(h_fp8_tok,
                   sched_v7_get_mla_kv_slab_fp8(fp8_eng) + size_t(off0) * SCHED_KV_FP8_MLA_BYTES,
                   SCHED_KV_FP8_MLA_BYTES, cudaMemcpyDeviceToHost);
        cudaFree(d_row);
        sched_v7_free(fp8_eng);
        if (!fp8_ok || wst != SCHED_OK || h_fp8_tok[0] == 0u || h_fp8_tok[CTX_V6_MLA_DIM] == 0u) {
            std::fprintf(stderr, "FAIL: 3f FP8 physical slab or FP8+UE8M0 write kernel failed!\n");
            return false;
        }
        std::printf("  [PASS] 3f. Unified Physical Plan: BF16=%.2f GiB / FP8=%.2f GiB (<=120 GiB) + exact FP8+DSA+bounds + ceiling guard!\n",
                    double(p_bf16.total_budget_committed_bytes) / double(1ull << 30),
                    double(p_fp8.total_budget_committed_bytes) / double(1ull << 30));
    }

    return true;
}

static bool test_admission_and_stress_soak() {
    std::printf("\n=== [TEST 3] Adaptive SpecTree(C) + 4M BF16 / 7M FP8 Admission + 100-Cycle Soak ===\n");

    // 3a. Adaptive SpecTree(C) Budget Curve
    const uint32_t cs[7] = {1, 2, 4, 6, 8, 12, 16};
    std::printf("  [ADAPT]  GB10 Adaptive SpecTree(C) (alpha=0.75, B_MAX=64):\n");
    for (uint32_t c : cs) {
        SchedAdaptivePlan p = sched_v7_adaptive_tree_budget(c, 0.75f, 64u);
        std::printf("           C=%2u -> B_seq=%2u | total_rows=%2u | E[unique experts]=%.0f/896\n",
                    p.concurrency_C, p.budget_per_seq, p.total_batch_rows, p.est_expert_union);
        if (c == 1u && (p.budget_per_seq < 6u || p.budget_per_seq > 12u)) return false;
        if (c >= 2u && c <= 4u && (p.budget_per_seq < 2u || p.budget_per_seq > 4u)) return false;
        if (c >= 5u && c <= 8u && p.total_batch_rows != 4u * c) return false;
        if (c > 8u && p.total_batch_rows != 3u * c) return false;
    }

    for (uint32_t c : {6u, 8u, 16u}) {
        auto narrow = sched_v7_adaptive_tree_budget(c, 0.75f, 16);
        auto cold = sched_v7_adaptive_tree_budget(c, 0.2f, 64);
        if (narrow.total_batch_rows > 16 || cold.total_batch_rows != c) return false;
    }

    // 3b. Verify 4.0M Exact BF16 & 7.0M FP8-MLA+BF16-DSA 6-Way Sharded Accounting + Admission Guard!
    {
        uint64_t bf16_4m_bytes = 16384ull * sched_v7_kv_page_bytes(24u, 6u, SCHED_KV_BF16_EXACT);
        uint64_t fp8_7m_bytes  = 27344ull * sched_v7_kv_page_bytes(24u, 6u, SCHED_KV_FP8_MLA_BF16_DSA);
        uint64_t kda_slot_mb   = sched_v7_kda_slot_bytes(69u) >> 20;
        std::printf("  [POOL]   4.0M Exact BF16 (16,384 pages, 6-way sharded): %.2f GiB/rank\n",
                    double(bf16_4m_bytes) / double(1ull << 30));
        std::printf("  [POOL]   7.0M FP8-MLA+BF16-DSA (27,344 pages, 6-way):   %.2f GiB/rank | KDA slot: %llu MiB/seq\n",
                    double(fp8_7m_bytes) / double(1ull << 30), (unsigned long long)kda_slot_mb);

        // Create a strict-budget metadata-mode engine (120 GiB usable, 93 GiB weights, 1 GiB arena, 2 GiB reserve = 24 GiB left!)
        SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
        cfg.max_seqs = 32u;
        cfg.allocate_gpu_slabs = 0u;  // Virtual accounting mode for full 4M-7M stress soak!
        cfg.kda_slab_slots = 48u;
        SchedEngine* eng = nullptr;
        if (sched_v7_init(&cfg, &eng) != SCHED_OK) return false;

        // Try to admit sequences exceeding 24 GiB headroom -> MUST cleanly return SCHED_ERR_ADMISSION!
        // With tiny 2-slot KDA budget test:
        SchedConfig tight = cfg;
        tight.repl_kv_pages = 0u;
        tight.usable_mem_bytes = tight.resident_weights_bytes + tight.arena_bytes +
                                 tight.reserve_bytes +
                                 3ull * (sched_v7_kda_slot_bytes(69u) +
                                         sched_v7_kv_page_bytes(24u, 6u, SCHED_KV_BF16_EXACT));
        SchedEngine* tight_eng = nullptr;
        sched_v7_init(&tight, &tight_eng);
        std::vector<uint32_t> p(256u, 42u);
        uint32_t s0, s1, s2, s3;
        SchedStatus r0 = sched_v7_seq_create(tight_eng, p.data(), 256u, 10u, 1, 0u, &s0, nullptr);
        SchedStatus r1 = sched_v7_seq_create(tight_eng, p.data(), 256u, 10u, 2, 0u, &s1, nullptr);
        SchedStatus r2 = sched_v7_seq_create(tight_eng, p.data(), 256u, 10u, 3, 0u, &s2, nullptr);
        SchedStatus r3 = sched_v7_seq_create(tight_eng, p.data(), 256u, 10u, 4, 0u, &s3, nullptr);
        if (r0 != SCHED_OK || r1 != SCHED_OK || r2 != SCHED_OK || r3 != SCHED_ERR_ADMISSION) {
            std::fprintf(stderr, "FAIL: Admission guard failed! r0=%d r1=%d r2=%d r3=%d\n", r0, r1, r2, r3);
            return false;
        }
        std::printf("  [PASS] 3b. Explicit Admission Guard: cleanly returned SCHED_ERR_ADMISSION (no OOM!)\n");
        sched_v7_free(tight_eng);

        // 3c. 100-Cycle Rapid Create / Prefill / Branch-Verify / Reject / Cancel / Prefix-Evict Stress Soak!
        std::vector<uint32_t> live_seqs;
        uint32_t admissions_ok = 0, admissions_rejected = 0, commits_ok = 0;
        for (uint32_t cyc = 0u; cyc < 100u; cyc++) {
            // Spawn 1..2 sequences with shared or unique prompts
            for (uint32_t k = 0; k < 2u; k++) {
                uint32_t plen = 260u + uint32_t((splitmix64(cyc * 13 + k) % 300u));
                std::vector<uint32_t> pr(plen);
                uint32_t shared_group = uint32_t((cyc + k) % 4u);
                for (uint32_t t = 0; t < plen; t++) {
                    pr[t] = (t < 256u) ? (1000u * shared_group + t) : uint32_t(90000u + cyc * 500u + t);
                }
                uint32_t sid = 0;
                SchedStatus st = sched_v7_seq_create(eng, pr.data(), plen, 8u, cyc * 10 + k, 1u, &sid, nullptr);
                if (st == SCHED_OK) { live_seqs.push_back(sid); admissions_ok++; }
                else if (st == SCHED_ERR_ADMISSION) { admissions_rejected++; }
                else { std::fprintf(stderr, "FAIL: unexpected status %d\n", st); return false; }
            }

            // Build and commit one heterogeneous batch
            BatchedStepDescriptor batch{};
            if (sched_v7_build_batch(eng, nullptr, nullptr, nullptr, 32u, 0.65f, &batch, 0) != SCHED_OK) {
                std::fprintf(stderr, "FAIL: build_batch failed at cyc %u\n", cyc);
                return false;
            }
            if (batch.num_seqs > 0u) {
                std::vector<SchedSeqCommitReq> cms;
                for (uint32_t si = 0; si < batch.num_seqs; si++) {
                    const auto& slc = batch.seqs[si];
                    SchedSeqCommitReq cm{};
                    cm.seq_id = slc.seq_id;
                    // Randomly accept full chunk or 1..row_count (testing partial rejects!)
                    uint32_t acc = slc.is_prefill
                        ? slc.row_count
                        : uint32_t(1u + (splitmix64(cyc * 31 + si) % slc.row_count));
                    cm.accepted_count = acc;
                    for (uint32_t j = 0; j < acc; j++) {
                        cm.accepted_rows[j]   = slc.row_start + j;
                        cm.accepted_tokens[j] = batch.rows[slc.row_start + j].token_id;
                    }
                    cm.winning_kda_slot = batch.rows[slc.row_start + acc - 1u].kda_out_slot;
                    cms.push_back(cm);
                }
                if (sched_v7_commit_batch(eng, &batch, cms.data(), uint32_t(cms.size()), 1u, 0) != SCHED_OK) {
                    std::fprintf(stderr, "FAIL: commit_batch failed at cyc %u\n", cyc);
                    return false;
                }
                commits_ok++;
                sched_v7_reclaim_retired_slots(eng, batch.step_epoch);
            }

            // Cancel oldest sequence periodically + check finished sequences
            if (!live_seqs.empty() && (cyc % 2u == 1u)) {
                uint32_t victim = live_seqs.front();
                live_seqs.erase(live_seqs.begin());
                sched_v7_seq_release(eng, victim, 0);
            }
            for (auto it = live_seqs.begin(); it != live_seqs.end();) {
                SchedSeqInfo inf{};
                sched_v7_seq_info(eng, *it, &inf);
                if (inf.state == SCHED_SEQ_FINISHED) {
                    sched_v7_seq_release(eng, *it, 0);
                    it = live_seqs.erase(it);
                } else {
                    ++it;
                }
            }
            sched_v7_reclaim_retired_slots(eng, sched_v7_current_epoch(eng));
        }

        // Release all remaining live sequences + evict prefix cache + reclaim -> MUST BE 0 LEAKS!
        for (uint32_t sid : live_seqs) sched_v7_seq_release(eng, sid, 0);
        sched_v7_reclaim_retired_slots(eng, sched_v7_current_epoch(eng) + 100ull);
        sched_v7_prefix_cache_evict_lru(eng, ~0ull);
        sched_v7_reclaim_retired_slots(eng, sched_v7_current_epoch(eng) + 100ull);

        SchedMemUsage final_u{};
        sched_v7_get_mem_usage(eng, &final_u);
        uint32_t rem_blocks = sched_v7_prefix_cache_num_blocks(eng);
        sched_v7_free(eng);

        std::printf("  [PASS] 3c. 100-Cycle Stress Soak (admitted=%u, rejected=%u, commits=%u):\n",
                    admissions_ok, admissions_rejected, commits_ok);
        std::printf("             Final leaks: kv_pages=%u | kda_slots=%u | retired_pending=%u | prefix_blocks=%u\n",
                    final_u.kv_pages_used, final_u.kda_slots_used,
                    final_u.kda_slots_retired_pending, rem_blocks);
        if (final_u.kv_pages_used != 0u || final_u.kda_slots_used != 0u ||
            final_u.kda_slots_retired_pending != 0u || rem_blocks != 0u) {
            std::fprintf(stderr, "FAIL: Resource leak detected after 100-cycle soak!\n");
            return false;
        }
    }
    return true;
}

static bool test_inplace_kda_splitv_and_fast_c1_commit() {
    std::printf("\n=== [TEST 4] In-Place KDA (22 Slots @ C=16), Split-V=4 KDA Parity & Fast C=1 Commit ===\n");
    // 1) Test C=16 with ONLY 22 KDA slots (including shared prefix hit + boundary divergence!)
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.num_kda_layers     = 2u;
    cfg.num_mla_layers     = 2u;
    cfg.max_seqs           = 20u;
    cfg.kv_phys_pages      = 128u;
    cfg.kda_slab_slots     = 22u;
    cfg.max_seq_pages      = 16u;
    cfg.world_size         = 1u;
    cfg.allocate_gpu_slabs = 1u;
    cfg.usable_mem_bytes   = 16ull << 30;
    cfg.resident_weights_bytes = 0ull;
    cfg.arena_bytes        = 1ull << 20;
    cfg.reserve_bytes      = 1ull << 20;

    SchedEngine* eng_in = nullptr;
    SchedEngine* eng_ref = nullptr;
    SchedConfig cfg_ref = cfg;
    cfg_ref.kda_slab_slots = 48u;
    if (sched_v7_init(&cfg, &eng_in) != SCHED_OK || sched_v7_init(&cfg_ref, &eng_ref) != SCHED_OK) {
        std::fprintf(stderr, "FAIL: Test 4 init failed!\n");
        return false;
    }
    sched_v7_set_inplace_non_speculative(eng_in, 1u);

    const uint32_t C = 16u;
    const uint32_t PLEN = 260u;
    std::vector<std::vector<uint32_t>> prompts(C, std::vector<uint32_t>(PLEN));
    for (uint32_t s = 0u; s < C; s++) {
        for (uint32_t t = 0u; t < PLEN; t++) {
            // Seqs 0..3 share identical 256-tok prefix; others distinct
            uint32_t seed_s = (s < 4u && t < 256u) ? 0u : (s + 1u);
            prompts[s][t] = 100u + seed_s * 1000u + t;
        }
    }

    // Drive GPU data synchronously through BOTH Split-V=4 (eng_in) and reference (eng_ref)
    constexpr uint32_t BMAX = SCHED_MAX_BATCH_ROWS;
    auto alloc_io = [&](size_t n) {
        __nv_bfloat16* p = nullptr;
        cudaMalloc(&p, n * sizeof(__nv_bfloat16));
        return p;
    };
    __nv_bfloat16 *d_q = alloc_io(BMAX * 2048), *d_k = alloc_io(BMAX * 2048),
                  *d_v = alloc_io(BMAX * 2048), *d_g = alloc_io(BMAX * 2048),
                  *d_fb = alloc_io(BMAX * 2048), *d_b = alloc_io(BMAX * 16),
                  *d_cq = alloc_io(2048 * 4), *d_ck = alloc_io(2048 * 4), *d_cv = alloc_io(2048 * 4),
                  *d_on = alloc_io(128), *d_o_in = alloc_io(BMAX * 2048), *d_o_ref = alloc_io(BMAX * 2048);
    float *d_dtb = nullptr, *d_alog = nullptr, *d_ky = nullptr;
    uint32_t *d_rin = nullptr, *d_rout = nullptr, *d_ss = nullptr, *d_sc = nullptr;
    cudaMalloc(&d_dtb, 2048 * 4); cudaMalloc(&d_alog, 16 * 4); cudaMalloc(&d_ky, BMAX * 2048 * 4);
    cudaMalloc(&d_rin, BMAX * 4); cudaMalloc(&d_rout, BMAX * 4); cudaMalloc(&d_ss, 64 * 4); cudaMalloc(&d_sc, 64 * 4);
    uint8_t *d_fp8 = nullptr, *d_fpsc = nullptr;
    cudaMalloc(&d_fp8, BMAX * 2048); cudaMalloc(&d_fpsc, BMAX * 64);

    auto init_bf16 = [](__nv_bfloat16* p, size_t n, float sc, float ph) {
        std::vector<uint16_t> h(n);
        for (size_t i = 0; i < n; i++) h[i] = f32_to_bf16(sc * std::sin(0.013f * float(i) + ph));
        cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice);
    };
    init_bf16(d_q, BMAX * 2048, 0.25f, 0.1f);
    init_bf16(d_k, BMAX * 2048, 0.25f, 0.4f);
    init_bf16(d_v, BMAX * 2048, 0.25f, 0.7f);
    init_bf16(d_g, BMAX * 2048, 0.40f, 1.0f);
    init_bf16(d_fb, BMAX * 2048, 0.20f, 1.3f);
    init_bf16(d_b, BMAX * 16, 0.30f, 1.6f);
    init_bf16(d_cq, 2048 * 4, 0.30f, 0.2f);
    init_bf16(d_ck, 2048 * 4, 0.30f, 0.5f);
    init_bf16(d_cv, 2048 * 4, 0.30f, 0.8f);
    init_bf16(d_on, 128, 1.0f, 0.3f);
    std::vector<float> h_dtb(2048, 0.05f), h_al(16, -0.5f);
    cudaMemcpy(d_dtb, h_dtb.data(), 2048 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_alog, h_al.data(), 16 * 4, cudaMemcpyHostToDevice);

    std::vector<uint32_t> sids_in(C), sids_ref(C);
    for (uint32_t s = 0u; s < C; s++) {
        SchedPrefixMatch pm1{}, pm2{};
        if (sched_v7_seq_create(eng_in, prompts[s].data(), PLEN, 8u, 100u + s, 1u, &sids_in[s], &pm1) != SCHED_OK ||
            sched_v7_seq_create(eng_ref, prompts[s].data(), PLEN, 8u, 100u + s, 1u, &sids_ref[s], &pm2) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 4 seq_create[%u] failed!\n", s);
            return false;
        }
    }

    float worst_out_err = 0.0f;
    for (int step = 0; step < 30; step++) {
        BatchedStepDescriptor b_in{}, b_ref{};
        SchedStatus st1 = sched_v7_build_batch(eng_in, nullptr, nullptr, nullptr, 16u, 0.1f, &b_in, 0);
        SchedStatus st2 = sched_v7_build_batch(eng_ref, nullptr, nullptr, nullptr, 16u, 0.1f, &b_ref, 0);
        if (st1 != SCHED_OK || st2 != SCHED_OK || b_in.num_rows != b_ref.num_rows) {
            std::fprintf(stderr, "FAIL: Test 4 step=%d build_batch failed (st1=%d st2=%d rows=%u/%u)\n",
                         step, st1, st2, b_in.num_rows, b_ref.num_rows);
            return false;
        }
        if (b_in.num_rows == 0u) break;

        uint32_t h_in[BMAX], h_out[BMAX], h_st[64], h_cnt[64];
        for (uint32_t r = 0u; r < b_in.num_rows; r++) {
            h_in[r]  = b_in.rows[r].kda_in_slot;
            h_out[r] = b_in.rows[r].kda_out_slot;
        }
        for (uint32_t si = 0u; si < b_in.num_seqs; si++) {
            h_st[si]  = b_in.seqs[si].row_start;
            h_cnt[si] = b_in.seqs[si].row_count;
        }
        cudaMemcpy(d_rin,  h_in,  b_in.num_rows * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rout, h_out, b_in.num_rows * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ss,   h_st,  b_in.num_seqs * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sc,   h_cnt, b_in.num_seqs * 4, cudaMemcpyHostToDevice);

        SchedStatus kst1 = sched_v7_launch_batched_kda_step_quant_splitv(
            eng_in, d_rin, d_rout, d_ss, d_sc, b_in.num_seqs, b_in.num_rows, 0u,
            d_q, d_k, d_v, d_g, d_fb, d_b, d_cq, d_ck, d_cv, d_dtb, d_alog, d_on,
            d_ky, d_o_in, d_fp8, d_fpsc, 0);
        SchedStatus kst2 = sched_v7_launch_batched_kda_layer(
            eng_ref, &b_ref, 0u,
            d_q, d_k, d_v, d_g, d_fb, d_b, d_cq, d_ck, d_cv, d_dtb, d_alog, d_on,
            d_o_ref, 0);
        cudaDeviceSynchronize();
        if (kst1 != SCHED_OK || kst2 != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 4 KDA kernel launch failed (%d/%d)\n", kst1, kst2);
            return false;
        }
        std::vector<uint16_t> ho_in(b_in.num_rows * 2048), ho_ref(b_ref.num_rows * 2048);
        cudaMemcpy(ho_in.data(),  d_o_in,  ho_in.size() * 2,  cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_ref.data(), d_o_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        auto b2f = [](uint16_t h) {
            uint32_t u = uint32_t(h) << 16u;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        for (size_t i = 0; i < ho_in.size(); i++) {
            float d = std::fabs(b2f(ho_in[i]) - b2f(ho_ref[i]));
            if (d > worst_out_err) worst_out_err = d;
        }

        std::vector<SchedSeqCommitReq> c_in(b_in.num_seqs), c_ref(b_ref.num_seqs);
        for (uint32_t si = 0u; si < b_in.num_seqs; si++) {
            c_in[si] = {}; c_ref[si] = {};
            c_in[si].seq_id = b_in.seqs[si].seq_id;
            c_ref[si].seq_id = b_ref.seqs[si].seq_id;
            c_in[si].accepted_count = b_in.seqs[si].row_count;
            c_ref[si].accepted_count = b_ref.seqs[si].row_count;
            for (uint32_t k = 0u; k < b_in.seqs[si].row_count; k++) {
                uint32_t r = b_in.seqs[si].row_start + k;
                c_in[si].accepted_rows[k]   = r; c_in[si].accepted_tokens[k]  = b_in.rows[r].token_id;
                c_ref[si].accepted_rows[k]  = r; c_ref[si].accepted_tokens[k] = b_ref.rows[r].token_id;
            }
            c_in[si].winning_kda_slot  = b_in.rows[b_in.seqs[si].row_start + b_in.seqs[si].row_count - 1u].kda_out_slot;
            c_ref[si].winning_kda_slot = b_ref.rows[b_ref.seqs[si].row_start + b_ref.seqs[si].row_count - 1u].kda_out_slot;
        }
        if (sched_v7_commit_batch(eng_in, &b_in, c_in.data(), b_in.num_seqs, 1u, 0) != SCHED_OK ||
            sched_v7_commit_batch(eng_ref, &b_ref, c_ref.data(), b_ref.num_seqs, 1u, 0) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 4 step=%d commit failed!\n", step);
            return false;
        }
        cudaDeviceSynchronize();
        sched_v7_reclaim_retired_slots(eng_in,  sched_v7_current_epoch(eng_in));
        sched_v7_reclaim_retired_slots(eng_ref, sched_v7_current_epoch(eng_ref));
    }

    for (uint32_t s = 0u; s < C; s++) {
        sched_v7_seq_release(eng_in,  sids_in[s], 0);
        sched_v7_seq_release(eng_ref, sids_ref[s], 0);
    }
    cudaDeviceSynchronize();
    sched_v7_reclaim_retired_slots(eng_in,  sched_v7_current_epoch(eng_in));
    sched_v7_reclaim_retired_slots(eng_ref, sched_v7_current_epoch(eng_ref));

    // 2) Test sched_v7_fast_c1_commit + sched_v7_launch_batched_all_mla_dsa_kv_write!
    uint32_t c1_sid = SCHED_INVALID_SEQ;
    std::vector<uint32_t> c1_p(300u, 77u);
    if (sched_v7_seq_create(eng_in, c1_p.data(), 250u, 32u, 42ull, 1u, &c1_sid, nullptr) != SCHED_OK) {
        std::fprintf(stderr, "FAIL: fast_c1 seq_create failed!\n");
        return false;
    }
    uint32_t ksync = 0u, need_sync = 0u;
    if (sched_v7_fast_c1_commit(eng_in, c1_sid, nullptr, 250u, 1u, 0u, &ksync, &need_sync, 0) != SCHED_OK ||
        need_sync != 0u) {
        std::fprintf(stderr, "FAIL: fast_c1_commit prefill failed!\n");
        return false;
    }
    uint32_t dec6[6] = {10, 11, 12, 13, 14, 15};
    if (sched_v7_fast_c1_commit(eng_in, c1_sid, dec6, 6u, 0u, 1u, &ksync, &need_sync, 0) != SCHED_OK ||
        need_sync != 1u) {
        std::fprintf(stderr, "FAIL: fast_c1_commit 256-boundary decode failed!\n");
        return false;
    }
    SchedSeqInfo c1_inf{};
    sched_v7_seq_info(eng_in, c1_sid, &c1_inf);
    __nv_bfloat16 *d_st_m = nullptr, *d_st_d = nullptr;
    cudaMalloc(&d_st_m, 2u * 4u * 576u * 2u);
    cudaMalloc(&d_st_d, 2u * 4u * 128u * 2u);
    init_bf16(d_st_m, 2u * 4u * 576u, 0.5f, 0.2f);
    init_bf16(d_st_d, 2u * 4u * 128u, 0.3f, 0.9f);
    uint32_t h_pgs[8] = {};
    uint32_t npgs = 0u;
    sched_v7_get_seq_pages_host(eng_in, c1_sid, h_pgs, 8u, &npgs);
    uint32_t wr_sr = 1u, wr_pg = h_pgs[0], wr_off = 5u;
    SchedStatus fwr = sched_v7_launch_batched_all_mla_dsa_kv_write(
        eng_in, d_st_m, d_st_d, 4u, &wr_sr, &wr_pg, &wr_off, 1u, 0u, 0);
    cudaDeviceSynchronize();
    cudaFree(d_st_m); cudaFree(d_st_d);
    sched_v7_seq_release(eng_in, c1_sid, 0);
    cudaDeviceSynchronize();
    sched_v7_reclaim_retired_slots(eng_in, sched_v7_current_epoch(eng_in));

    // 3) Test sched_v7_launch_batched_kda_step_quant_exact parity vs Split-V=4 +
    //    sched_v7_build_batch_active subsetting!
    uint32_t s_a_in = SCHED_INVALID_SEQ, s_b_in = SCHED_INVALID_SEQ;
    uint32_t s_a_rf = SCHED_INVALID_SEQ, s_b_rf = SCHED_INVALID_SEQ;
    std::vector<uint32_t> pa(64u, 301u), pb(64u, 402u);
    if (sched_v7_seq_create(eng_in,  pa.data(), 16u, 8u, 11ull, 0u, &s_a_in, nullptr) != SCHED_OK ||
        sched_v7_seq_create(eng_in,  pb.data(), 16u, 8u, 22ull, 0u, &s_b_in, nullptr) != SCHED_OK ||
        sched_v7_seq_create(eng_ref, pa.data(), 16u, 8u, 11ull, 0u, &s_a_rf, nullptr) != SCHED_OK ||
        sched_v7_seq_create(eng_ref, pb.data(), 16u, 8u, 22ull, 0u, &s_b_rf, nullptr) != SCHED_OK) {
        std::fprintf(stderr, "FAIL: Test 4 subset seq_create failed!\n");
        return false;
    }
    uint32_t dup_ids[2] = {s_a_in, s_a_in};
    BatchedStepDescriptor b_sub{};
    if (sched_v7_build_batch_active(eng_in, dup_ids, 2u, nullptr, nullptr, nullptr, 8u, 0.5f, &b_sub, 0) != SCHED_ERR_INVALID_ARG) {
        std::fprintf(stderr, "FAIL: build_batch_active did not reject duplicate seq ID!\n");
        return false;
    }
    if (sched_v7_build_batch_active(eng_in,  &s_a_in, 1u, nullptr, nullptr, nullptr, 8u, 0.5f, &b_sub, 0) != SCHED_OK ||
        sched_v7_build_batch_active(eng_ref, &s_a_rf, 1u, nullptr, nullptr, nullptr, 8u, 0.5f, &b_sub, 0) != SCHED_OK ||
        b_sub.num_seqs != 1u || b_sub.seqs[0].seq_id != s_a_rf || b_sub.num_rows != 8u) {
        std::fprintf(stderr, "FAIL: build_batch_active subset mismatch (seqs=%u sid=%u rows=%u)\n",
                     b_sub.num_seqs, b_sub.seqs[0].seq_id, b_sub.num_rows);
        return false;
    }
    // Release s_a_in/s_a_rf so fresh zeroed root slots test exact vs Split-V=4 (leaving s_b_in untouched!)
    sched_v7_seq_release(eng_in, s_a_in, 0);
    sched_v7_seq_release(eng_ref, s_a_rf, 0);
    cudaDeviceSynchronize();
    sched_v7_reclaim_retired_slots(eng_in, sched_v7_current_epoch(eng_in));
    sched_v7_reclaim_retired_slots(eng_ref, sched_v7_current_epoch(eng_ref));

    if (sched_v7_seq_create(eng_in,  pa.data(), 16u, 8u, 11ull, 0u, &s_a_in, nullptr) != SCHED_OK ||
        sched_v7_seq_create(eng_ref, pa.data(), 16u, 8u, 11ull, 0u, &s_a_rf, nullptr) != SCHED_OK) {
        std::fprintf(stderr, "FAIL: Test 4 exact recreate failed!\n");
        return false;
    }
    BatchedStepDescriptor b_ex{}, b_sp{};
    if (sched_v7_build_batch_active(eng_in,  &s_a_in, 1u, nullptr, nullptr, nullptr, 8u, 0.5f, &b_ex, 0) != SCHED_OK ||
        sched_v7_build_batch_active(eng_ref, &s_a_rf, 1u, nullptr, nullptr, nullptr, 8u, 0.5f, &b_sp, 0) != SCHED_OK ||
        b_ex.num_seqs != 1u || b_ex.num_rows != 8u || b_sp.num_rows != 8u) {
        std::fprintf(stderr, "FAIL: Test 4 build_batch_active for exact parity failed!\n");
        return false;
    }
    {
        uint32_t hin[BMAX], hout[BMAX], hst[4], hcnt[4];
        for (uint32_t r = 0u; r < b_ex.num_rows; r++) {
            hin[r]  = b_ex.rows[r].kda_in_slot;
            hout[r] = b_ex.rows[r].kda_out_slot;
        }
        hst[0] = b_ex.seqs[0].row_start; hcnt[0] = b_ex.seqs[0].row_count;
        cudaMemcpy(d_rin, hin, b_ex.num_rows * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rout, hout, b_ex.num_rows * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ss, hst, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sc, hcnt, 4, cudaMemcpyHostToDevice);
        SchedStatus kex = sched_v7_launch_batched_kda_step_quant_exact(
            eng_in, d_rin, d_rout, d_ss, d_sc, 1u, b_ex.num_rows, 0u,
            d_q, d_k, d_v, d_g, d_fb, d_b, d_cq, d_ck, d_cv, d_dtb, d_alog, d_on,
            d_o_in, d_fp8, d_fpsc, 0);

        for (uint32_t r = 0u; r < b_sp.num_rows; r++) {
            hin[r]  = b_sp.rows[r].kda_in_slot;
            hout[r] = b_sp.rows[r].kda_out_slot;
        }
        hst[0] = b_sp.seqs[0].row_start; hcnt[0] = b_sp.seqs[0].row_count;
        cudaMemcpy(d_rin, hin, b_sp.num_rows * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rout, hout, b_sp.num_rows * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ss, hst, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sc, hcnt, 4, cudaMemcpyHostToDevice);
        SchedStatus ksp = sched_v7_launch_batched_kda_step_quant_splitv(
            eng_ref, d_rin, d_rout, d_ss, d_sc, 1u, b_sp.num_rows, 0u,
            d_q, d_k, d_v, d_g, d_fb, d_b, d_cq, d_ck, d_cv, d_dtb, d_alog, d_on,
            d_ky, d_o_ref, d_fp8, d_fpsc, 0);
        cudaDeviceSynchronize();
        if (kex != SCHED_OK || ksp != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 4 exact/splitv KDA launch failed (%d/%d)\n", kex, ksp);
            return false;
        }
        std::vector<uint16_t> ho_ex(b_ex.num_rows * 2048), ho_sp(b_sp.num_rows * 2048);
        cudaMemcpy(ho_ex.data(), d_o_in,  ho_ex.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_sp.data(), d_o_ref, ho_sp.size() * 2, cudaMemcpyDeviceToHost);
        auto b2f_ex = [](uint16_t h) {
            uint32_t u = uint32_t(h) << 16u;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        for (size_t i = 0; i < ho_ex.size(); i++) {
            float d = std::fabs(b2f_ex(ho_ex[i]) - b2f_ex(ho_sp[i]));
            if (d > worst_out_err) worst_out_err = d;
        }
    }
    // Verify s_b_in omitted by build_batch_active still schedules cleanly on its own
    BatchedStepDescriptor b_only_b{};
    if (sched_v7_build_batch_active(eng_in, &s_b_in, 1u, nullptr, nullptr, nullptr, 8u, 0.5f, &b_only_b, 0) != SCHED_OK ||
        b_only_b.num_seqs != 1u || b_only_b.seqs[0].seq_id != s_b_in || b_only_b.num_rows != 8u) {
        std::fprintf(stderr, "FAIL: Test 4 omitted seq s_b_in corrupted!\n");
        return false;
    }
    sched_v7_seq_release(eng_in, s_a_in, 0);
    sched_v7_seq_release(eng_in, s_b_in, 0);
    sched_v7_seq_release(eng_ref, s_a_rf, 0);
    sched_v7_seq_release(eng_ref, s_b_rf, 0);
    cudaDeviceSynchronize();
    sched_v7_reclaim_retired_slots(eng_in, sched_v7_current_epoch(eng_in));
    sched_v7_reclaim_retired_slots(eng_ref, sched_v7_current_epoch(eng_ref));

    // 4) Test 2-phase sched_v7_c1_prepare_step + sched_v7_c1_finalize_step CoW fail-closed check!
    {
        SchedConfig cfg_cow = cfg;
        cfg_cow.kda_slab_slots = 5u;  // working_reserve >= 4 -> max_prefix_kda = 1 when 1 live seq registers!
        cfg_cow.kv_phys_pages  = 16u;
        SchedEngine* eng_cow = nullptr;
        if (sched_v7_init(&cfg_cow, &eng_cow) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: eng_cow init failed!\n");
            return false;
        }
        sched_v7_set_inplace_non_speculative(eng_cow, 1u);
        std::vector<uint32_t> p_shared(260u);
        for (uint32_t i = 0u; i < 260u; i++) p_shared[i] = 5000u + i;

        uint32_t s0 = SCHED_INVALID_SEQ, s1 = SCHED_INVALID_SEQ;
        if (sched_v7_seq_create(eng_cow, p_shared.data(), 260u, 8u, 1ull, 1u, &s0, nullptr) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: eng_cow s0 create failed!\n");
            return false;
        }
        uint32_t ks0 = SCHED_INVALID_SLOT, nks0 = 0u;
        if (sched_v7_c1_prepare_step(eng_cow, s0, 256u, 1u, 1u, &ks0, &nks0, 0) != SCHED_OK ||
            sched_v7_c1_finalize_step(eng_cow, s0, nullptr, 256u, 1u, 1u, ks0, 0) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: eng_cow s0 256-blk two-phase commit failed!\n");
            return false;
        }
        SchedPrefixMatch pm1{};
        if (sched_v7_seq_create(eng_cow, p_shared.data(), 260u, 8u, 2ull, 1u, &s1, &pm1) != SCHED_OK ||
            pm1.matched_tokens != 256u || pm1.kda_ckpt_slot != ks0) {
            std::fprintf(stderr, "FAIL: eng_cow s1 prefix pin check failed (matched=%u)!\n", pm1.matched_tokens);
            return false;
        }
        uint32_t fill_s[4] = {SCHED_INVALID_SEQ, SCHED_INVALID_SEQ, SCHED_INVALID_SEQ, SCHED_INVALID_SEQ};
        for (uint32_t fi = 0u; fi < 4u; fi++) {
            std::vector<uint32_t> p_other(64u, 9001u + fi);
            if (sched_v7_seq_create(eng_cow, p_other.data(), 64u, 8u, 3ull + fi, 1u, &fill_s[fi], nullptr) != SCHED_OK) {
                std::fprintf(stderr, "FAIL: eng_cow fill_s[%u] create failed!\n", fi);
                return false;
            }
        }
        // Now all 5 KDA slots are held (ks0 pinned by s0+s1, 4 slots held by fill_s[0..3]).
        // CoW prepare_writable_kda on s1 MUST fail SCHED_ERR_ADMISSION WITHOUT corrupting s1!
        uint32_t ks_fail = SCHED_INVALID_SLOT, nks_fail = 0u;
        SchedStatus cow_st = sched_v7_c1_prepare_step(eng_cow, s1, 257u, 1u, 1u, &ks_fail, &nks_fail, 0);
        SchedSeqInfo s1_chk{};
        sched_v7_seq_info(eng_cow, s1, &s1_chk);
        if (cow_st != SCHED_ERR_ADMISSION || s1_chk.committed_pos != 256u || s1_chk.kda_root_slot != ks0) {
            std::fprintf(stderr, "FAIL: CoW fail-closed check failed (st=%d pos=%u root=%u/%u)\n",
                         cow_st, s1_chk.committed_pos, s1_chk.kda_root_slot, ks0);
            return false;
        }
        sched_v7_seq_release(eng_cow, fill_s[0], 0);
        cudaDeviceSynchronize();
        sched_v7_reclaim_retired_slots(eng_cow, sched_v7_current_epoch(eng_cow));

        uint32_t ks_ok = SCHED_INVALID_SLOT, nks_ok = 0u;
        if (sched_v7_c1_prepare_step(eng_cow, s1, 257u, 1u, 1u, &ks_ok, &nks_ok, 0) != SCHED_OK ||
            ks_ok == ks0) {
            std::fprintf(stderr, "FAIL: CoW clone after free slot failed (ks_ok=%u ks0=%u)\n", ks_ok, ks0);
            return false;
        }
        // Wrong kda_sync_slot must be rejected cleanly by finalize_step when register_prefix_block!=0
        // (and test valid finalize on ks_ok):
        if (sched_v7_c1_finalize_step(eng_cow, s1, nullptr, 1u, 1u, 0u, ks_ok, 0) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: s1 finalize after CoW failed!\n");
            return false;
        }
        sched_v7_seq_info(eng_cow, s1, &s1_chk);
        if (s1_chk.committed_pos != 257u || s1_chk.kda_root_slot != ks_ok) {
            std::fprintf(stderr, "FAIL: s1 post-finalize mismatch (pos=%u root=%u)\n",
                         s1_chk.committed_pos, s1_chk.kda_root_slot);
            return false;
        }
        sched_v7_seq_release(eng_cow, s0, 0);
        sched_v7_seq_release(eng_cow, s1, 0);
        for (uint32_t fi = 1u; fi < 4u; fi++) sched_v7_seq_release(eng_cow, fill_s[fi], 0);
        cudaDeviceSynchronize();
        sched_v7_free(eng_cow);
    }

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_fb); cudaFree(d_b);
    cudaFree(d_cq); cudaFree(d_ck); cudaFree(d_cv); cudaFree(d_on); cudaFree(d_o_in); cudaFree(d_o_ref);
    cudaFree(d_dtb); cudaFree(d_alog); cudaFree(d_ky);
    cudaFree(d_rin); cudaFree(d_rout); cudaFree(d_ss); cudaFree(d_sc);
    cudaFree(d_fp8); cudaFree(d_fpsc);
    sched_v7_free(eng_in);
    sched_v7_free(eng_ref);

    if (worst_out_err > 1e-3f || fwr != SCHED_OK || c1_inf.committed_pos != 256u || npgs != 1u) {
        std::fprintf(stderr, "FAIL: Test 4 parity/write err=%.6f fwr=%d pos=%u np=%u\n",
                     worst_out_err, fwr, c1_inf.committed_pos, npgs);
        return false;
    }
    std::printf("  [PASS] Test 4: C=16 w/ 22 KDA slots + Split-V=4 KDA parity max_err=%.6f + fast_c1_commit + fused KV write PASS!\n",
                worst_out_err);
    return true;
}

// ============================================================================
// TEST 5: Interior KDA Checkpoint Thinning + Near-Tail Split + 6-Rank Lockstep
//         (36-Chunk 147,456-Tok / 576-Block Prompt w/ kda_slab_slots = 22!)
// ============================================================================
bool test_interior_kda_thinning_lockstep_128k() {
    std::printf("[Test 5] Interior KDA Checkpoint Thinning (576 blocks, 22 KDA slots, 6 ranks, lockstep_reclaim=1)...\n");

    constexpr uint32_t NRANKS = 6u;
    SchedEngine* engs[NRANKS] = {};
    auto cleanup = [&]() {
        for (uint32_t r = 0u; r < NRANKS; r++) {
            if (engs[r]) { sched_v7_free(engs[r]); engs[r] = nullptr; }
        }
    };

    for (uint32_t r = 0u; r < NRANKS; r++) {
        SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
        cfg.max_seqs           = 16u;
        cfg.world_size         = NRANKS;
        cfg.rank               = r;    // Distinct TP6 rank config 0..5!
        cfg.allocate_gpu_slabs = 0u;   // Metadata + deterministic lockstep verification (0 GPU slab alloc)
        cfg.kv_phys_pages      = 2048u;
        cfg.kda_slab_slots     = 22u;  // working_reserve=4 -> max_prefix_kda = 18!
        cfg.max_seq_pages      = 1024u;
        if (sched_v7_init(&cfg, &engs[r]) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 5 init failed for rank %u!\n", r);
            cleanup();
            return false;
        }
        sched_v7_set_inplace_non_speculative(engs[r], 1u);
        sched_v7_set_lockstep_reclaim(engs[r], 1u);
    }

    constexpr uint32_t TOTAL_BLOCKS = 576u;                              // 36 * 16 blocks
    constexpr uint32_t PROMPT_LEN   = TOTAL_BLOCKS * SCHED_PAGE_TOKENS;  // 147,456 tokens
    std::vector<uint32_t> prompt(PROMPT_LEN);
    for (uint32_t t = 0u; t < PROMPT_LEN; t++) {
        prompt[t] = 1000u + static_cast<uint32_t>(splitmix64(t + 17ull) % 150000ull);
    }

    uint32_t sids[NRANKS];
    for (uint32_t r = 0u; r < NRANKS; r++) {
        sids[r] = SCHED_INVALID_SEQ;
        if (sched_v7_seq_create(engs[r], prompt.data(), PROMPT_LEN, 16u, 1234ull, 1u, &sids[r], nullptr) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 5 seq_create failed on rank %u!\n", r);
            cleanup();
            return false;
        }
    }

    // Simulate 36 chunks of 4,096 tokens with Fix 2.2 near-tail 256-token split on final chunk
    // ([0..143360) in 35 x 4096 chunks, then [143360..147200) = 3840 tok -> blk 575,
    //  then [147200..147456) = 256 tok -> blk 576).
    std::vector<uint32_t> chunk_sizes(35u, 4096u);
    chunk_sizes.push_back(3840u);  // ends at block 575
    chunk_sizes.push_back(256u);   // ends at block 576

    std::vector<uint64_t> victims[NRANKS];
    uint32_t cur_pos = 0u;
    for (size_t ci = 0u; ci < chunk_sizes.size(); ci++) {
        const uint32_t ch = chunk_sizes[ci];
        const uint32_t end_pos = cur_pos + ch;

        for (uint32_t r = 0u; r < NRANKS; r++) {
            uint32_t ks = SCHED_INVALID_SLOT, ns = 0u;
            if (sched_v7_c1_prepare_step(engs[r], sids[r], end_pos, 1u, 1u, &ks, &ns, 0) != SCHED_OK) {
                std::fprintf(stderr, "FAIL: Test 5 prepare_step failed rank=%u chunk=%zu (end_pos=%u)!\n", r, ci, end_pos);
                cleanup();
                return false;
            }
            // Mirror exec_batch_c1_fast_prefill lockstep epoch advance after cudaStreamSynchronize
            sched_v7_reclaim_retired_slots(engs[r], sched_v7_current_epoch(engs[r]));

            const uint64_t prev_thin = engs[r]->prefix_cache.total_thinned_kda_ckpts;
            if (sched_v7_c1_finalize_step(engs[r], sids[r], nullptr, ch, 1u, 1u, ks, 0) != SCHED_OK) {
                std::fprintf(stderr, "FAIL: Test 5 finalize_step failed rank=%u chunk=%zu!\n", r, ci);
                cleanup();
                return false;
            }
            if (engs[r]->prefix_cache.total_thinned_kda_ckpts > prev_thin) {
                victims[r].push_back(engs[r]->prefix_cache.last_thinned_node_id);
            }
        }
        // Verify all 6 ranks stay 100% lockstep identical after every chunk!
        for (uint32_t r = 1u; r < NRANKS; r++) {
            if (engs[r]->prefix_cache.total_thinned_kda_ckpts != engs[0]->prefix_cache.total_thinned_kda_ckpts ||
                engs[r]->prefix_cache.last_thinned_node_id != engs[0]->prefix_cache.last_thinned_node_id ||
                engs[r]->kda_pool.free_list != engs[0]->kda_pool.free_list) {
                std::fprintf(stderr, "FAIL: Test 5 TP6 lockstep divergence rank=%u vs r0 at chunk %zu!\n", r, ci);
                cleanup();
                return false;
            }
        }
        cur_pos = end_pos;
    }

    // Verify all 576 blocks are registered on all 6 ranks (ZERO silent drops past 73,728!)
    for (uint32_t r = 0u; r < NRANKS; r++) {
        const uint32_t reg_blks = sched_v7_prefix_cache_num_blocks(engs[r]);
        if (reg_blks != TOTAL_BLOCKS || victims[r] != victims[0] || victims[0].empty()) {
            std::fprintf(stderr, "FAIL: Test 5 block registration/victim check failed rank=%u (blks=%u victims=%zu)!\n",
                         r, reg_blks, victims[r].size());
            cleanup();
            return false;
        }
    }

    // Collect surviving KDA checkpoint block depths (1-based) along rank 0's chain
    std::vector<uint32_t> ckpt_depths;
    const auto& pinned0 = engs[0]->seqs[sids[0]].pinned_prefix_nodes;
    for (uint32_t b = 0u; b < pinned0.size(); b++) {
        auto it = engs[0]->prefix_cache.nodes.find(pinned0[b]);
        if (it != engs[0]->prefix_cache.nodes.end() && it->second->kda_ckpt_slot != SCHED_INVALID_SLOT) {
            ckpt_depths.push_back(b + 1u);
        }
    }
    const bool has_575 = std::find(ckpt_depths.begin(), ckpt_depths.end(), 575u) != ckpt_depths.end();
    const bool has_576 = std::find(ckpt_depths.begin(), ckpt_depths.end(), 576u) != ckpt_depths.end();
    uint32_t count_8k_stride = 0u;
    for (size_t i = 1u; i < ckpt_depths.size(); i++) {
        if (ckpt_depths[i] - ckpt_depths[i - 1u] == 32u) count_8k_stride++;
    }
    if (ckpt_depths.size() > 18u || !has_575 || !has_576 || count_8k_stride < 12u) {
        std::fprintf(stderr, "FAIL: Test 5 checkpoint layout invalid (n=%zu has_575=%d has_576=%d stride8k=%u)!\n",
                     ckpt_depths.size(), int(has_575), int(has_576), count_8k_stride);
        cleanup();
        return false;
    }

    // Release Turn-1 sequence and verify Turn-2 diverging in last 100 tokens hits >= 574 blocks (>= 99.6%!)
    std::vector<uint32_t> turn2 = prompt;
    for (uint32_t t = PROMPT_LEN - 100u; t < PROMPT_LEN; t++) {
        turn2[t] ^= 0x55AAu;
    }
    SchedPrefixMatch pms[NRANKS] = {};
    uint32_t t2_sids[NRANKS];
    for (uint32_t r = 0u; r < NRANKS; r++) {
        sched_v7_seq_release(engs[r], sids[r], 0);
        sched_v7_reclaim_retired_slots(engs[r], sched_v7_current_epoch(engs[r]));
        t2_sids[r] = SCHED_INVALID_SEQ;
        if (sched_v7_seq_create(engs[r], turn2.data(), PROMPT_LEN, 16u, 5678ull, 1u, &t2_sids[r], &pms[r]) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 5 Turn-2 seq_create failed on rank %u!\n", r);
            cleanup();
            return false;
        }
    }
    for (uint32_t r = 0u; r < NRANKS; r++) {
        if (pms[r].matched_blocks < 574u || pms[r].matched_blocks != pms[0].matched_blocks ||
            pms[r].kda_ckpt_slot != pms[0].kda_ckpt_slot ||
            engs[r]->kda_pool.free_list != engs[0]->kda_pool.free_list) {
            std::fprintf(stderr, "FAIL: Test 5 Turn-2 prefix hit mismatch rank=%u (blks=%u/%u slot=%u/%u)!\n",
                         r, pms[r].matched_blocks, pms[0].matched_blocks,
                         pms[r].kda_ckpt_slot, pms[0].kda_ckpt_slot);
            cleanup();
            return false;
        }
    }

    for (uint32_t r = 0u; r < NRANKS; r++) {
        sched_v7_seq_release(engs[r], t2_sids[r], 0);
        sched_v7_reclaim_retired_slots(engs[r], sched_v7_current_epoch(engs[r]));
        sched_v7_prefix_cache_evict_lru(engs[r], ~0ull);
        sched_v7_reclaim_retired_slots(engs[r], sched_v7_current_epoch(engs[r]));
        SchedMemUsage u{};
        sched_v7_get_mem_usage(engs[r], &u);
        if (u.kv_pages_used != 0u || u.kda_slots_used != 0u) {
            std::fprintf(stderr, "FAIL: Test 5 leak check failed rank=%u (kv=%u kda=%u)!\n",
                         r, u.kv_pages_used, u.kda_slots_used);
            cleanup();
            return false;
        }
    }

    // Sub-test 5b: Verify C=16 KV-only fallback actually registers nodes with kda_ckpt_slot == SCHED_INVALID_SLOT!
    {
        SchedEngine* e0 = engs[0];
        std::vector<uint32_t> csids(16u, SCHED_INVALID_SEQ);
        for (uint32_t s = 0u; s < 16u; s++) {
            std::vector<uint32_t> cp(512u);
            for (uint32_t t = 0u; t < 512u; t++) cp[t] = 500000u + s * 1000u + t;
            if (sched_v7_seq_create(e0, cp.data(), 512u, 4u, 9000ull + s, 1u, &csids[s], nullptr) != SCHED_OK) {
                std::fprintf(stderr, "FAIL: Test 5b C=16 seq_create[%u] failed!\n", s);
                cleanup();
                return false;
            }
            uint32_t ks = SCHED_INVALID_SLOT, ns = 0u;
            if (sched_v7_c1_prepare_step(e0, csids[s], 256u, 1u, 1u, &ks, &ns, 0) != SCHED_OK) {
                std::fprintf(stderr, "FAIL: Test 5b C=16 prepare[%u] failed!\n", s);
                cleanup();
                return false;
            }
            sched_v7_reclaim_retired_slots(e0, sched_v7_current_epoch(e0));
            if (sched_v7_c1_finalize_step(e0, csids[s], nullptr, 256u, 1u, 1u, ks, 0) != SCHED_OK) {
                std::fprintf(stderr, "FAIL: Test 5b C=16 finalize[%u] failed!\n", s);
                cleanup();
                return false;
            }
        }
        uint32_t kv_only_cnt = 0u, valid_kv_cnt = 0u;
        for (const auto& kv : e0->prefix_cache.nodes) {
            if (kv.second->kv_phys_page != SCHED_INVALID_SLOT) valid_kv_cnt++;
            if (kv.second->kda_ckpt_slot == SCHED_INVALID_SLOT) kv_only_cnt++;
        }
        // With kda_slab_slots=22 and up to 16 live seqs, later registrations exceed max_prefix_kda
        // and MUST register KV-only nodes (kda_ckpt_slot == SCHED_INVALID_SLOT) without dropping blocks!
        if (sched_v7_prefix_cache_num_blocks(e0) != 16u || valid_kv_cnt != 16u || kv_only_cnt == 0u) {
            std::fprintf(stderr, "FAIL: Test 5b C=16 KV-only fallback check failed (blks=%u valid_kv=%u kv_only=%u)!\n",
                         sched_v7_prefix_cache_num_blocks(e0), valid_kv_cnt, kv_only_cnt);
            cleanup();
            return false;
        }
        for (uint32_t s = 0u; s < 16u; s++) sched_v7_seq_release(e0, csids[s], 0);
        sched_v7_reclaim_retired_slots(e0, sched_v7_current_epoch(e0));
        sched_v7_prefix_cache_evict_lru(e0, ~0ull);
        sched_v7_reclaim_retired_slots(e0, sched_v7_current_epoch(e0));
        SchedMemUsage u0{};
        sched_v7_get_mem_usage(e0, &u0);
        if (u0.kv_pages_used != 0u || u0.kda_slots_used != 0u) {
            std::fprintf(stderr, "FAIL: Test 5b C=16 leak check failed (kv=%u kda=%u)!\n",
                         u0.kv_pages_used, u0.kda_slots_used);
            cleanup();
            return false;
        }
    }

    // Sub-test 5c: COW in-flight GPU-use epoch guard — release_safe records retire_epoch = completed_epoch + 5
    // on a cache-owned KDA slot (refcount stays 1); prefix_cache_reclaim_interior_kda MUST refuse to thin it
    // until completed_epoch advances past retire_epoch!
    {
        SchedEngine* e0 = engs[0];
        std::vector<uint32_t> cp(1024u);
        for (uint32_t t = 0u; t < 1024u; t++) cp[t] = 800000u + t;
        uint32_t csid = SCHED_INVALID_SEQ;
        if (sched_v7_seq_create(e0, cp.data(), 1024u, 4u, 4321ull, 1u, &csid, nullptr) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 5c COW seq_create failed!\n");
            cleanup();
            return false;
        }
        // Register 3 consecutive 256-token checkpoints: block 1 (sole interior candidate), blocks 2 & 3 (tail-protected)
        for (uint32_t blk = 1u; blk <= 3u; blk++) {
            uint32_t ks = SCHED_INVALID_SLOT, ns = 0u;
            if (sched_v7_c1_prepare_step(e0, csid, blk * 256u, 1u, 1u, &ks, &ns, 0) != SCHED_OK) {
                std::fprintf(stderr, "FAIL: Test 5c prepare blk=%u failed!\n", blk);
                cleanup();
                return false;
            }
            sched_v7_reclaim_retired_slots(e0, sched_v7_current_epoch(e0));
            if (sched_v7_c1_finalize_step(e0, csid, nullptr, 256u, 1u, 1u, ks, 0) != SCHED_OK) {
                std::fprintf(stderr, "FAIL: Test 5c finalize blk=%u failed!\n", blk);
                cleanup();
                return false;
            }
        }
        // Block 1 (pinned_prefix_nodes[0]) is the ONLY eligible interior checkpoint (blocks 2 & 3 are tail-protected).
        const uint64_t nid1 = e0->seqs[csid].pinned_prefix_nodes[0];
        auto it1 = e0->prefix_cache.nodes.find(nid1);
        if (it1 == e0->prefix_cache.nodes.end() || it1->second->kda_ckpt_slot == SCHED_INVALID_SLOT ||
            e0->kda_pool.refcount[it1->second->kda_ckpt_slot] != 1u) {
            std::fprintf(stderr, "FAIL: Test 5c expected block 1 cache-owned KDA slot!\n");
            cleanup();
            return false;
        }
        const uint32_t slot1 = it1->second->kda_ckpt_slot;
        // Simulate an in-flight COW copy reading `slot1` at future epoch `cow_retire_ep = completed_epoch + 5`
        e0->current_epoch = e0->completed_epoch + 5ull;
        const uint64_t cow_retire_ep = e0->current_epoch;
        e0->kda_pool.retain(slot1, false);                           // refcount 1 -> 2
        e0->kda_pool.release_safe(slot1, cow_retire_ep, false);      // refcount 2 -> 1, records last_gpu_use_epoch!

        uint64_t vic_early = 0ull;
        if (kimi::sched::prefix_cache_reclaim_interior_kda(e0, &e0->seqs[csid], SCHED_INVALID_SLOT, &vic_early) ||
            it1->second->kda_ckpt_slot != slot1) {
            std::fprintf(stderr, "FAIL: Test 5c thinned in-flight COW KDA slot before retire_epoch (vic=%llu)!\n",
                         (unsigned long long)vic_early);
            cleanup();
            return false;
        }
        // Still blocked at cow_retire_ep - 1
        sched_v7_reclaim_retired_slots(e0, cow_retire_ep - 1ull);
        if (kimi::sched::prefix_cache_reclaim_interior_kda(e0, &e0->seqs[csid], SCHED_INVALID_SLOT, &vic_early) ||
            it1->second->kda_ckpt_slot != slot1) {
            std::fprintf(stderr, "FAIL: Test 5c thinned COW KDA slot at retire_epoch-1!\n");
            cleanup();
            return false;
        }
        // Now advance completed_epoch to cow_retire_ep -> MUST succeed and reclaim slot1 immediately!
        sched_v7_reclaim_retired_slots(e0, cow_retire_ep);
        uint64_t vic_ok = 0ull;
        const size_t free_before = e0->kda_pool.free_list.size();
        if (!kimi::sched::prefix_cache_reclaim_interior_kda(e0, &e0->seqs[csid], SCHED_INVALID_SLOT, &vic_ok) ||
            vic_ok != nid1 || it1->second->kda_ckpt_slot != SCHED_INVALID_SLOT ||
            e0->kda_pool.free_list.size() != free_before + 1u) {
            std::fprintf(stderr, "FAIL: Test 5c failed to thin block 1 once completed_epoch >= cow_retire_ep (vic=%llu/%llu)!\n",
                         (unsigned long long)vic_ok, (unsigned long long)nid1);
            cleanup();
            return false;
        }
        sched_v7_seq_release(e0, csid, 0);
        sched_v7_reclaim_retired_slots(e0, sched_v7_current_epoch(e0));
        sched_v7_prefix_cache_evict_lru(e0, ~0ull);
        sched_v7_reclaim_retired_slots(e0, sched_v7_current_epoch(e0));
        SchedMemUsage u0{};
        sched_v7_get_mem_usage(e0, &u0);
        if (u0.kv_pages_used != 0u || u0.kda_slots_used != 0u) {
            std::fprintf(stderr, "FAIL: Test 5c leak check failed (kv=%u kda=%u)!\n",
                         u0.kv_pages_used, u0.kda_slots_used);
            cleanup();
            return false;
        }
    }

    const uint32_t t2_hit = pms[0].matched_blocks;
    const size_t n_victims = victims[0].size();
    cleanup();
    std::printf("  [PASS] Test 5: 576/576 blocks registered across 6 ranks, %zu thinnings (100%% lockstep), tail ckpts {575,576} retained, Turn-2 hit=%u/576 (%.2f%%), KV-only fallback + COW epoch guard PASS, 0 leaks!\n",
                n_victims, t2_hit, 100.0 * double(t2_hit) / double(TOTAL_BLOCKS));
    return true;
}

static bool test_replicated_pages() {
    // Ten local sharded pages take priority. Only the remaining cap can back replica IDs; a cap below the sharded
    // pages would leave pages the pool hands out without a slab, so it is rejected.
    SchedConfig capped = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    capped.world_size = 6;
    capped.kv_phys_pages = 60;
    capped.repl_kv_pages = 64;
    capped.allocate_gpu_slabs = 0;
    for (uint32_t cap : {1u, 5u, 9u}) {
        capped.gpu_kv_pages_cap = cap;
        SchedEngine* raw = nullptr;
        SchedPhysicalPlan plan{};
        if (sched_v7_compute_physical_plan(&capped, &plan) != SCHED_ERR_INVALID_ARG ||
            sched_v7_init(&capped, &raw) != SCHED_ERR_INVALID_ARG || raw != nullptr) {
            std::fprintf(stderr, "FAIL: gpu_kv_pages_cap=%u below 10 sharded pages was accepted\n", cap);
            if (raw) sched_v7_free(raw);
            return false;
        }
    }
    for (uint32_t cap : {0u, 10u, 13u, 74u, 80u}) {
        capped.gpu_kv_pages_cap = cap;
        const uint32_t total = cap ? std::min(cap, 74u) : 74u;
        const uint32_t replicas = total > 10u ? total - 10u : 0u;
        SchedEngine* raw = nullptr;
        if (sched_v7_init(&capped, &raw) != SCHED_OK) return false;
        std::unique_ptr<SchedEngine, decltype(&sched_v7_free)> engine(raw, sched_v7_free);
        if (raw->physical_plan.gpu_kv_pages_allocated != total ||
            raw->cfg.repl_kv_pages != replicas || raw->kv_pool.repl_free.size() != replicas)
            return false;
    }
    constexpr uint32_t ranks = 6, blocks = 9;
    uint32_t contributors[blocks] = {};
    std::vector<uint32_t> expected_pages;
    std::vector<uint32_t> expected_free;
    std::vector<uint32_t> prompt(blocks * SCHED_PAGE_TOKENS);
    for (uint32_t t = 0; t < prompt.size(); ++t) prompt[t] = t;
    for (uint32_t rank = 0; rank < ranks; ++rank) {
        SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
        cfg.rank = rank;
        cfg.world_size = ranks;
        cfg.kv_phys_pages = 61;
        cfg.repl_kv_pages = 8;
        cfg.allocate_gpu_slabs = 0;
        SchedEngine* raw = nullptr;
        if (sched_v7_init(&cfg, &raw) != SCHED_OK) return false;
        std::unique_ptr<SchedEngine, decltype(&sched_v7_free)> engine(raw, sched_v7_free);
        sched_v7_set_lockstep_reclaim(raw, 1);
        // A prompt longer than 8 pages would take sharded head pages: prefill the 8 head pages, then generate the
        // ninth, so the sequence holds 8 replicated pages and one sharded page.
        constexpr uint32_t head = 8 * SCHED_PAGE_TOKENS;
        uint32_t sid, slot, needed;
        if (sched_v7_seq_create(raw, prompt.data(), head, SCHED_PAGE_TOKENS, 0, 1, &sid, nullptr) != SCHED_OK ||
            sched_v7_c1_prepare_step(raw, sid, head, 1, 1, &slot, &needed, 0) != SCHED_OK ||
            sched_v7_c1_finalize_step(raw, sid, nullptr, head, 1, 1, slot, 0) != SCHED_OK ||
            sched_v7_c1_prepare_step(raw, sid, prompt.size(), 0, 1, &slot, &needed, 0) != SCHED_OK ||
            sched_v7_c1_finalize_step(raw, sid, prompt.data() + head, prompt.size() - head, 0, 1, slot, 0) != SCHED_OK)
            return false;
        const auto pages = raw->seqs[sid].kv_pages;
        auto& pool = raw->kv_pool;
        if (pages.size() != blocks || raw->seqs[sid].all_pages_replicated) return false;
        if (rank == 0) expected_pages = pages;
        if (pages != expected_pages || !pool.repl_free.empty()) return false;
        uint32_t other;
        auto extended = prompt;
        extended.push_back(123);
        if (sched_v7_seq_create(raw, extended.data(), extended.size(), 1, 7, 1, &other, nullptr) != SCHED_OK ||
            raw->seqs[other].kv_pages.size() != blocks + 1 ||
            !std::equal(pages.begin(), pages.end(), raw->seqs[other].kv_pages.begin())) return false;
        for (uint32_t lp = 0; lp < blocks; ++lp) {
            uint32_t gp = pages[lp], local = 0;
            bool replica = lp < 8;
            if (((gp & SCHED_PAGE_REPL_BIT) != 0) != replica || pool.refcount[pool.index(gp)] != 3)
                return false;
            bool canonical = sched_page_decode_local(gp, lp, rank, ranks, false, &local);
            if (canonical != (lp % ranks == rank)) return false;
            contributors[lp] += canonical;
            bool writable = sched_page_decode_local(gp, lp, rank, ranks, true, &local);
            if (writable != (replica || canonical) ||
                (writable && local != (replica ? pool.repl_base + lp : gp / ranks))) return false;
        }
        if (sched_v7_seq_release(raw, other, 0) != SCHED_OK ||
            sched_v7_seq_release(raw, sid, 0) != SCHED_OK) return false;
        for (auto gp : pages) if (pool.refcount[pool.index(gp)] != 1) return false;
        if (!sched_v7_prefix_cache_evict_lru(raw, ~0ull) || !pool.repl_free.empty() ||
            pool.retired.size() != blocks + 1) return false;
        sched_v7_reclaim_retired_slots(raw, sched_v7_current_epoch(raw));
        if (pool.used_pages || pool.repl_free.size() != 8 || sched_v7_prefix_cache_num_blocks(raw)) return false;
        if (!rank) expected_free = pool.repl_free;
        if (pool.repl_free != expected_free) return false;
        uint32_t restore[blocks], ckpt;
        if (sched_v7_prefix_cache_prepare_restore(raw, 0, blocks, restore, &ckpt) != SCHED_OK) return false;
        for (uint32_t lp = 0; lp < blocks; ++lp) {
            if ((restore[lp] & SCHED_PAGE_REPL_BIT) || restore[lp] % ranks != lp % ranks) return false;
        }
        sched_v7_prefix_cache_abort_restore(raw, blocks, restore, ckpt);
        if (pool.repl_free != expected_free || pool.alloc_page_for_logical(0) != expected_free.back()) return false;
    }
    for (uint32_t n : contributors) if (n != 1) return false;
    return true;
}

// A wide logged step plans its pending KDA slot before the commit reserves the
// next KV page. A transient admission failure must release that slot so the
// same sequence can be planned and committed once a page is free again.
static bool test_wide_admission_rollback() {
    constexpr uint32_t rows = 24;
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.world_size = 1;
    cfg.allocate_gpu_slabs = 0;
    cfg.tree_log_decode = 1;
    cfg.kv_phys_pages = 4;
    cfg.repl_kv_pages = 0;
    cfg.max_seq_pages = 4;
    cfg.num_kda_layers = 1;
    cfg.num_mla_layers = 1;
    cfg.kda_slab_slots = 16;
    SchedEngine* raw = nullptr;
    if (sched_v7_init(&cfg, &raw) != SCHED_OK) return false;
    std::unique_ptr<SchedEngine, decltype(&sched_v7_free)> engine(raw, sched_v7_free);
    auto prefill = [&](uint32_t length, uint32_t* sid) {
        std::vector<uint32_t> prompt(length, 40u + length / SCHED_PAGE_TOKENS);
        uint32_t slot, needed;
        return sched_v7_seq_create(raw, prompt.data(), length, 32u, 0, 0, sid, nullptr) == SCHED_OK &&
               sched_v7_c1_prepare_step(raw, *sid, length, 1, 0, &slot, &needed, 0) == SCHED_OK &&
               sched_v7_c1_finalize_step(raw, *sid, nullptr, length, 1, 0, slot, 0) == SCHED_OK;
    };
    // The page-aligned sequence opens its second page at commit; the other holds the rest.
    uint32_t sid, hog;
    if (!prefill(SCHED_PAGE_TOKENS, &sid) || !prefill(3u * SCHED_PAGE_TOKENS, &hog) ||
        raw->kv_pool.used_pages != cfg.kv_phys_pages) return false;
    const uint32_t slots_before = raw->kda_pool.used_slots;
    uint32_t tokens[rows], counts[SCHED_MAX_SEQS] = {};
    for (uint32_t r = 0; r < rows; ++r) tokens[r] = 900u + r;
    counts[sid] = rows;
    const int32_t* trees[SCHED_MAX_SEQS] = {};
    const uint32_t* candidates[SCHED_MAX_SEQS] = {};
    candidates[sid] = tokens;
    const float log_stub = 0.0f;
    const __nv_bfloat16 history_stub{};
    auto step = [&](SchedStatus expected) {
        BatchedStepDescriptor batch{};
        if (sched_v7_build_batch_active(raw, &sid, 1, counts, trees, candidates, 1, 0.7f, &batch, 0) != SCHED_OK ||
            !batch.tree_log_decode || batch.num_rows != rows) return false;
        SchedSeqCommitReq commit{};
        commit.seq_id = sid;
        commit.accepted_count = rows;
        for (uint32_t r = 0; r < rows; ++r) {
            commit.accepted_rows[r] = r;
            commit.accepted_tokens[r] = batch.rows[r].token_id;
        }
        commit.winning_kda_slot = batch.rows[rows - 1].kda_out_slot;
        const SchedStatus status = sched_v7_commit_staged_batch(raw, &batch, &commit, 1, 0, nullptr, &log_stub,
                                                                &history_stub, 0, 0);
        // A rejected commit keeps its pending slot until the caller drops the step.
        if (status == SCHED_ERR_ADMISSION && (raw->seqs[sid].pending_spec_kda_slots.empty() ||
                                              sched_v7_abandon_batch(raw, &batch, 0) != SCHED_OK)) return false;
        return status == expected;
    };
    if (!step(SCHED_ERR_ADMISSION) || !raw->seqs[sid].pending_spec_kda_slots.empty() ||
        raw->seqs[sid].committed_pos != SCHED_PAGE_TOKENS) return false;
    sched_v7_reclaim_retired_slots(raw, sched_v7_current_epoch(raw));
    if (raw->kda_pool.used_slots != slots_before) return false;
    if (sched_v7_seq_release(raw, hog, 0) != SCHED_OK) return false;
    sched_v7_reclaim_retired_slots(raw, sched_v7_current_epoch(raw));
    if (!step(SCHED_OK)) return false;
    const auto& seq = raw->seqs[sid];
    return seq.committed_pos == SCHED_PAGE_TOKENS + rows && seq.kv_pages.size() == 2 &&
           seq.tokens.size() == SCHED_PAGE_TOKENS + rows &&
           std::equal(tokens, tokens + rows, seq.tokens.begin() + SCHED_PAGE_TOKENS);
}

template <class T>
struct TestDeviceBuffer {
    T* data = nullptr;
    explicit TestDeviceBuffer(size_t n) {
        if (cudaMalloc(&data, n * sizeof(T)) != cudaSuccess) std::abort();
    }
    ~TestDeviceBuffer() { cudaFree(data); }
    void upload(const T* src, size_t n) {
        if (cudaMemcpy(data, src, n * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) std::abort();
    }
};

static std::vector<uint8_t> read_device_bytes(const void* ptr, size_t bytes) {
    std::vector<uint8_t> result(bytes);
    if (cudaMemcpy(result.data(), ptr, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) std::abort();
    return result;
}

#if KIMI_REPL_HEAD_DEMOTE
// Each simulated rank owns one or two of the eight head pages. Fill the three slabs with
// independent address-dependent bytes, including poison in every sharded slot. Check the
// complete local slabs after reclaim to catch writes by nonowners and page-stride errors.
struct DemotionSlab {
    uint8_t* device;
    size_t stride;
    std::vector<uint8_t> expected;

    bool seed(uint32_t pages, uint32_t salt) {
        expected.resize(pages * stride);
        for (size_t i = 0; i < expected.size(); ++i)
            expected[i] = uint8_t((i * 13 + (i >> 7) + (i >> 19) + (i / stride) * 17 + salt) & 255);
        return cudaMemcpy(device, expected.data(), expected.size(), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    void copy(uint32_t to, uint32_t from) {
        std::memcpy(expected.data() + to * stride, expected.data() + from * stride, stride);
    }
    bool matches() const { return read_device_bytes(device, expected.size()) == expected; }
};

static bool create_demotion_sequence(SchedEngine* e, uint32_t* sid) {
    constexpr uint32_t prompt_len = 7u * SCHED_PAGE_TOKENS, end = 9u * SCHED_PAGE_TOKENS;
    uint32_t tokens[end] = {}, slot, need;
    return sched_v7_seq_create(e, tokens, prompt_len, end - prompt_len, 0, 1, sid, nullptr) == SCHED_OK &&
        sched_v7_c1_prepare_step(e, *sid, prompt_len, 1, 1, &slot, &need, 0) == SCHED_OK &&
        sched_v7_c1_finalize_step(e, *sid, nullptr, prompt_len, 1, 1, slot, 0) == SCHED_OK &&
        sched_v7_c1_prepare_step(e, *sid, end, 0, 1, &slot, &need, 0) == SCHED_OK &&
        sched_v7_c1_finalize_step(e, *sid, tokens + prompt_len, end - prompt_len, 0, 1, slot, 0) == SCHED_OK;
}

// Reuse the returned IDs on a stream independent of the copy stream. Only the source
// sentinels may change; the owner must already have captured their original bytes.
static bool overwrite_recycled_heads(SchedEngine* e, DemotionSlab (&slabs)[3], cudaStream_t serving) {
    uint32_t ids[8];
    for (uint32_t& id : ids) {
        id = e->kv_pool.alloc_page_for_logical(0);
        if (id == SCHED_INVALID_SLOT || !(id & SCHED_PAGE_REPL_BIT)) return false;
        for (auto& slab : slabs) {
            const size_t offset = (id & ~SCHED_PAGE_REPL_BIT) * slab.stride;
            slab.expected[offset] ^= 0xff;
            if (cudaMemsetAsync(slab.device + offset, slab.expected[offset], 1, serving) != cudaSuccess) return false;
        }
    }
    if (cudaStreamSynchronize(serving) != cudaSuccess) return false;
    for (auto id : ids) e->kv_pool.release_immediate(id);
    return true;
}

static bool bench_head_demotion(uint32_t precision, uint32_t rank) {
    SchedConfig cfg = sched_v7_default_config(precision);
    cfg.rank = rank;
    cfg.world_size = 6;
    cfg.kv_phys_pages = 24;
    cfg.repl_kv_pages = 8;
    cfg.kda_slab_slots = 12;
    cfg.num_kda_layers = 1;
    SchedEngine* raw = nullptr;
    if (sched_v7_init(&cfg, &raw) != SCHED_OK) return false;
    std::unique_ptr<SchedEngine, decltype(&sched_v7_free)> engine(raw, sched_v7_free);
    sched_v7_set_lockstep_reclaim(raw, 1);
    auto& plan = raw->physical_plan;
    uint8_t* mla = raw->d_mla_kv_slab_fp8 ? raw->d_mla_kv_slab_fp8 : reinterpret_cast<uint8_t*>(raw->d_mla_kv_slab);
    DemotionSlab slabs[] = {{mla, plan.local_mla_page_bytes, {}},
        {reinterpret_cast<uint8_t*>(raw->d_dsa_kv_slab), plan.local_dsa_page_bytes, {}},
        {reinterpret_cast<uint8_t*>(raw->d_kv_page_bounds), plan.local_bounds_page_bytes, {}}};
    cudaStream_t serving;
    if (cudaStreamCreateWithFlags(&serving, cudaStreamNonBlocking) != cudaSuccess) return false;
    double us[2][15]{};
    for (int trial = -3; trial < 15; ++trial) {
        for (int demote : {0, 1}) {
            uint32_t sid;
            if (!create_demotion_sequence(raw, &sid)) return false;
            const auto nodes = raw->seqs[sid].pinned_prefix_nodes;
            const auto pages = raw->seqs[sid].kv_pages;
            if (nodes.size() != 9 || pages.size() != 9) return false;
            if (trial == -3)
                for (uint32_t j = 0; j < 3; ++j) if (!slabs[j].seed(raw->gpu_kv_pages_allocated, 41 * j)) return false;
            if (sched_v7_seq_release(raw, sid, nullptr) != SCHED_OK) return false;
            const bool test_reuse = demote && trial == -3;
            if (test_reuse) {
                // Enqueue after the release event, so waiting for the retired readers does not drain this delay.
                busy_delay_cycles_kernel<<<1, 1>>>(200000000ull, nullptr);
                if (cudaGetLastError() != cudaSuccess) return false;
            } else if (cudaStreamSynchronize(nullptr) != cudaSuccess) return false;
            auto start = std::chrono::steady_clock::now();
            if (demote) sched_v7_reclaim_retired_slots(raw, raw->current_epoch);
            else raw->reclaim_explicit(raw->current_epoch);  // original reclaim, retains cached replicas
            double elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            if (trial >= 0) us[demote][trial] = elapsed;
            if (raw->fault != SCHED_OK || raw->kv_pool.repl_free.size() != (demote ? 8u : 0u)) return false;
            const bool copy_finished = !test_reuse || cudaStreamQuery(nullptr) == cudaSuccess;
            // Snapshot the expected destination bytes before overwriting the replica sentinels.
            for (uint32_t lp = 0; lp < 9; ++lp) {
                uint32_t gp = raw->prefix_cache.nodes.at(nodes[lp])->kv_phys_page;
                if (lp == 8 || !demote) {
                    if (gp != pages[lp]) return false;
                    continue;
                }
                if ((gp & SCHED_PAGE_REPL_BIT) || gp % 6 != lp % 6) return false;
                if (trial == -3 && gp % 6 == rank)
                    for (auto& slab : slabs) slab.copy(gp / 6, pages[lp] & ~SCHED_PAGE_REPL_BIT);
            }
            if (test_reuse && !overwrite_recycled_heads(raw, slabs, serving)) return false;
            if (trial == -3) for (auto& slab : slabs) if (!slab.matches()) return false;
            if (!copy_finished) return false;
            sched_v7_prefix_cache_evict_lru(raw, ~0ull);
            if (raw->kv_pool.used_pages) return false;
        }
    }
    if (cudaStreamDestroy(serving) != cudaSuccess) return false;
    for (auto& samples : us) std::sort(samples, samples + 15);
    std::printf("[head-demote] %s layers=%u rank=%u local_pages=%u keep_us=%.2f demote_us=%.2f bytes=PASS\n",
        precision == SCHED_KV_BF16_EXACT ? "bf16" : "fp8", cfg.num_mla_layers, rank, rank < 2 ? 2 : 1,
        us[0][7], us[1][7]);
    return true;
}

// Two page-aligned prefix hits followed by 16 causal prefill rows each. Each gathered
// descriptor indexes its wave locally; the paged descriptors index the full batch.
static bool test_demotion_attention() {
    constexpr uint32_t wave = 16, rows = 2 * wave, keys = SCHED_PAGE_TOKENS, keep = keys + wave;
    constexpr uint32_t dim = CTX_V6_MLA_DIM, latent = KIMI_HEADS_TP6 * KIMI_KV_LATENT;
    constexpr uint32_t rope = KIMI_HEADS_TP6 * KIMI_ROPE_DIM;
    TestDeviceBuffer<__nv_bfloat16> kv(2 * keys * dim), staged(rows * dim), q(rows * latent), pe(rows * rope);
    TestDeviceBuffer<__nv_bfloat16> paged(rows * latent), gathered(rows * latent);
    auto seed = [](TestDeviceBuffer<__nv_bfloat16>& buf, size_t count, uint32_t salt) {
        std::vector<uint16_t> h(count);
        for (size_t i = 0; i < count; ++i) h[i] = f32_to_bf16(det_val(i, salt));
        if (cudaMemcpy(buf.data, h.data(), count * 2, cudaMemcpyHostToDevice) != cudaSuccess) std::abort();
    };
    seed(staged, rows * dim, 2);
    seed(q, rows * latent, 3);
    seed(pe, rows * rope, 4);
    // Head zero has uniform weights. Its first component loses each intervening one
    // in the unsplit sum and retains many of them in an eight-way reduction.
    for (uint32_t r = 0; r < rows; ++r) {
        if (cudaMemset(q.data + r * latent, 0, KIMI_KV_LATENT * 2) != cudaSuccess ||
            cudaMemset(pe.data + r * rope, 0, KIMI_ROPE_DIM * 2) != cudaSuccess) return false;
    }
    std::vector<uint16_t> hkv(2 * keys * dim);
    for (uint32_t k = 0; k < 2 * keys; ++k) {
        for (uint32_t d = 1; d < dim; ++d) hkv[k * dim + d] = f32_to_bf16(det_val(k, d));
        hkv[k * dim] = f32_to_bf16(k % keys == 0 ? 67108864.f : (k % keys == keys - 1 ? -67108864.f : 1.f));
    }
    if (cudaMemcpy(kv.data, hkv.data(), hkv.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    TestDeviceBuffer<uint32_t> pt(2), row_map(rows), slots(rows * keep), counts(rows);
    uint32_t table[] = {1, 0}, map[rows], count[rows];
    std::vector<uint32_t> indices(rows * keep);
    for (uint32_t r = 0; r < rows; ++r) {
        map[r] = r / wave;
        count[r] = keys + r % wave + 1;
        for (uint32_t k = 0; k < count[r]; ++k)
            indices[r * keep + k] = k < keys ? k : (CTX_V6_STAGED_BIT | (k - keys));
    }
    pt.upload(table, 2);
    row_map.upload(map, rows);
    slots.upload(indices.data(), indices.size());
    counts.upload(count, rows);
    CtxV6BatchSeqMlaDesc md[2]{};
    CtxV6BatchGatheredSeqDesc gd[2]{};
    for (uint32_t s = 0; s < 2; ++s) {
        md[s].d_local_page_table = pt.data + s;
        md[s].max_logical_pages = 1;
        md[s].committed_kv_len = gd[s].committed_kv_len = keys;
        md[s].row_start = s * wave;
        md[s].row_count = gd[s].row_count = wave;
        md[s].staged_mla_count = gd[s].staged_mla_count = wave;
        md[s].include_staged = 1;
        md[s].d_stage_mla = gd[s].d_stage_mla = staged.data + s * wave * dim;
        gd[s].mode = CTX_V6_GATH_UNIQUE_INDEXED;
        gd[s].d_kv_base = kv.data + table[s] * keys * dim;
        gd[s].keep_k = keep;
        gd[s].d_topk_slots = slots.data + s * wave * keep;
        gd[s].d_topk_counts = counts.data + s * wave;
    }
    TestDeviceBuffer<CtxV6BatchSeqMlaDesc> d_md(2);
    TestDeviceBuffer<CtxV6BatchGatheredSeqDesc> d_gd(2);
    d_md.upload(md, 2);
    d_gd.upload(gd, 2);
    CtxV6MlaScratch scratch{};
    if (ctx_v6_mla_scratch_init(wave, &scratch) != KIMI_FAST_OK) return false;
    double us[2][15]{};
    for (int trial = -3; trial < 15; ++trial) {
        for (int path : {0, 1}) {
            auto start = std::chrono::steady_clock::now();
            if (path == 0) {
                if (ctx_v6_tree_mla_attend_partial_batched(kv.data, 0, d_md.data, row_map.data, 2, rows, keep,
                    &scratch, q.data, pe.data, paged.data, nullptr, nullptr, nullptr) != KIMI_FAST_OK) return false;
            } else {
                for (uint32_t r : {0u, wave}) {
                    if (ctx_v6_mla_attend_gathered_batched(d_gd.data, row_map.data + r, 2, wave, keep,
                        ctx_v6_batched_latent_scratch(&scratch, rows, keep), q.data + r * latent, pe.data + r * rope,
                        gathered.data + r * latent, nullptr) != KIMI_FAST_OK) return false;
                }
            }
            if (cudaStreamSynchronize(nullptr) != cudaSuccess) return false;
            if (trial >= 0) us[path][trial] =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        }
    }
    const auto reference = read_device_bytes(paged.data, rows * latent * 2);
    if (reference != read_device_bytes(gathered.data, rows * latent * 2)) {
        std::fprintf(stderr, "FAIL: demoted prefix changed 32-row attention output\n");
        return false;
    }
    // Verify that this input distinguishes the wave-local eight-way reduction.
    if (ctx_v6_mla_attend_gathered_batched(d_gd.data, row_map.data, 2, wave, keep, &scratch,
            q.data, pe.data, gathered.data, nullptr) != KIMI_FAST_OK) return false;
    const auto split_wave = read_device_bytes(gathered.data, wave * latent * 2);
    ctx_v6_mla_scratch_free(&scratch);
    if (std::equal(split_wave.begin(), split_wave.end(), reference.begin())) return false;
    for (auto& samples : us) std::sort(samples, samples + 15);
    std::printf("[head-demote] attention rows=16+16 committed=256 paged_us=%.2f gathered_us=%.2f bytes=PASS\n",
                us[0][7], us[1][7]);
    return true;
}

static bool test_head_demotion() {
    if (!test_demotion_attention()) return false;
    for (auto precision : {SCHED_KV_BF16_EXACT, SCHED_KV_FP8_MLA_BF16_DSA})
        for (uint32_t rank = 0; rank < 6; ++rank)
            if (!bench_head_demotion(precision, rank)) return false;
    return true;
}
#endif

// Run one full-width KDA layer into the slots reserved by the scheduler.
namespace near_tail {
constexpr uint32_t max_length = 32768u;
constexpr uint32_t width = KIMI_KDA_OUT_TP6;
constexpr size_t state_bytes = SCHED_KDA_STATE_FLOATS * sizeof(float);
constexpr size_t conv_bytes = SCHED_KDA_CONV_ELEMS * sizeof(__nv_bfloat16);

struct KdaReplay {
    SyntheticKdaLayerWeights weights;
    kimi_v7::KdaWyScratch scratch;
    TestDeviceBuffer<__nv_bfloat16> raw{size_t(max_length + 2u) * width};
    TestDeviceBuffer<__nv_bfloat16> out{4096u * width};
    TestDeviceBuffer<float> state{SCHED_KDA_STATE_FLOATS};
    TestDeviceBuffer<__nv_bfloat16> hist{SCHED_KDA_CONV_ELEMS};

    bool init() {
        weights.init(1907u);
        std::vector<uint16_t> inputs(size_t(max_length + 2u) * width);
        for (size_t i = 0; i < inputs.size(); ++i) inputs[i] = f32_to_bf16(det_val(47u, i));
        return cudaMemcpy(raw.data, inputs.data(), inputs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice)
                   == cudaSuccess && scratch.alloc();
    }
    ~KdaReplay() { scratch.free(); weights.free(); }

    bool reset() {
        return cudaMemsetAsync(state.data, 0, state_bytes, 0) == cudaSuccess &&
               cudaMemsetAsync(hist.data, 0, conv_bytes, 0) == cudaSuccess;
    }
    bool forward(uint32_t pos, uint32_t rows, const kimi_v7::KdaWyCheckpoints* ck) {
        const auto* q = raw.data + size_t(pos) * width;
        return kimi_v7::launch_kda_wy_prefill_v7(q, q + width, q + 2u * width, q, q + width,
            raw.data + size_t(pos) * KIMI_HEADS_TP6, weights.d_conv_q, weights.d_conv_k, weights.d_conv_v,
            weights.d_dt_bias, weights.d_a_log, weights.d_o_norm, hist.data, hist.data + 3u * width,
            hist.data + 6u * width, state.data, out.data, nullptr, nullptr, rows, scratch, 0, -1, ck);
    }
    bool save_root(SchedEngine* e, uint32_t slot) {
        return cudaMemcpyAsync(sched_v7_get_kda_state_slab(e) + size_t(slot) * SCHED_KDA_STATE_FLOATS,
                               state.data, state_bytes, cudaMemcpyDeviceToDevice, 0) == cudaSuccess &&
               cudaMemcpyAsync(sched_v7_get_kda_conv_slab(e) + size_t(slot) * SCHED_KDA_CONV_ELEMS,
                               hist.data, conv_bytes, cudaMemcpyDeviceToDevice, 0) == cudaSuccess;
    }
};

template<bool extended>
bool check_root(SchedEngine* e, uint32_t sid, KdaReplay& kda, uint32_t n, uint32_t max_chunk, uint32_t hit) {
    SchedSeqInfo info{};
    if (sched_v7_seq_info(e, sid, &info) != SCHED_OK || info.committed_pos != hit || !kda.reset()) return false;
    // Independent split forwards stop at every unmerged chunk boundary and carry state and history.
    for (uint32_t pos = 0; pos < hit;) {
        const bool replicated = pos < 4096u;
        const auto len = sched_v7_c1_prefill_chunk<extended>(pos, n, replicated ? std::min(n, 4096u) : n,
                                                            max_chunk, replicated);
        if (!len || len > hit - pos || !kda.forward(pos, len, nullptr)) return false;
        pos += len;
    }
    const size_t slot = info.kda_root_slot;
    const auto state = read_device_bytes(sched_v7_get_kda_state_slab(e) + slot * SCHED_KDA_STATE_FLOATS, state_bytes);
    const auto hist = read_device_bytes(sched_v7_get_kda_conv_slab(e) + slot * SCHED_KDA_CONV_ELEMS, conv_bytes);
    return state == read_device_bytes(kda.state.data, state_bytes) && hist == read_device_bytes(kda.hist.data, conv_bytes);
}

bool publish(SchedEngine* e, uint32_t sid, uint32_t pos, const SchedV7C1PrefillPass& pass, KdaReplay& kda,
             bool poison_slots) {
    uint32_t root = 0, need = 0;
    uint32_t slots[SCHED_V7_C1_MAX_KDA_CKPTS]{};
    const uint32_t end = pos + pass.len;
    if (pass.n_ckpt) {
        uint32_t merged = 0, before = 0;
        if (sched_v7_c1_prepare_prefill_pass(e, sid, pos + pass.chunk, end, pass.n_ckpt, &root, &need,
                                            slots, &merged, &before, 0) != SCHED_OK || !merged) return false;
    } else if (sched_v7_c1_prepare_step(e, sid, end, 1u, 1u, &root, &need, 0) != SCHED_OK) {
        return false;
    }
    kimi_v7::KdaWyCheckpoints ck{};
    ck.n = pass.n_ckpt;
    for (uint32_t i = 0; i < ck.n; ++i) {
        ck.rows[i] = pass.ckpt[i] - pos;
        ck.state[i] = sched_v7_get_kda_state_slab(e) + size_t(slots[i]) * SCHED_KDA_STATE_FLOATS;
        ck.conv[i] = sched_v7_get_kda_conv_slab(e) + size_t(slots[i]) * SCHED_KDA_CONV_ELEMS;
        if (poison_slots && (cudaMemsetAsync(ck.state[i], 0xff, state_bytes, 0) != cudaSuccess ||
                             cudaMemsetAsync(ck.conv[i], 0xff, conv_bytes, 0) != cudaSuccess)) return false;
    }
    if (ck.n && !kda.save_root(e, root)) return false;  // redo snapshot before merged forward
    if (!kda.forward(pos, pass.len, ck.n ? &ck : nullptr) ||
        (end % SCHED_PAGE_TOKENS == 0 && !kda.save_root(e, root)) || cudaStreamSynchronize(0) != cudaSuccess) return false;
    for (uint32_t i = 0; i < pass.n_ckpt; ++i) {
        if (sched_v7_c1_finalize_prefill_ckpt(e, sid, pass.ckpt[i] - pos, slots[i]) != SCHED_OK) return false;
        sched_v7_c1_release_kda_ckpts(e, &slots[i], 1u);
        pos = pass.ckpt[i];
    }
    return sched_v7_c1_finalize_step(e, sid, nullptr, end - pos, 1u, end % SCHED_PAGE_TOKENS == 0, root, 0) == SCHED_OK;
}

struct Result { uint32_t passes = 0, hit = 0; double median_us = 0; };

template<bool extended>
bool replay(SchedEngine* e, KdaReplay& kda, uint32_t n,
            uint32_t max_chunk, uint32_t expected_hit, uint32_t expected_passes, Result& r) {
    constexpr SchedV7C1MergeLimits limits{2048u, 16384u, 262144u};
    std::vector<uint32_t> cold(n);
    for (uint32_t i = 0; i < n; ++i) cold[i] = i;
    auto follow_up = cold;
    for (uint32_t i = n - 40u; i < n; ++i) follow_up[i] += n;
    std::array<double, 15> samples{};
    for (int run = -3; run < int(samples.size()); ++run) {
        uint32_t sid = 0;
        SchedPrefixMatch pm{};
        if (sched_v7_seq_create(e, cold.data(), n, 1u, 0, 1u, &sid, &pm) != SCHED_OK || pm.matched_tokens ||
            !kda.reset() || cudaStreamSynchronize(0) != cudaSuccess) return false;
        const auto start = std::chrono::steady_clock::now();
        r.passes = 0;
        for (uint32_t pos = 0; pos < n;) {
            const bool replicated = pos < 4096u;
            const auto pass = sched_v7_c1_prefill_pass<extended>(pos, n, replicated ? std::min(n, 4096u) : n,
                                                                 max_chunk, replicated, &limits);
            if (!pass.len || !publish(e, sid, pos, pass, kda, run == -3)) return false;
            pos += pass.len;
            ++r.passes;
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (run >= 0) samples[run] = std::chrono::duration<double, std::micro>(elapsed).count();
        if (sched_v7_seq_release(e, sid, 0) != SCHED_OK ||
            sched_v7_seq_create(e, follow_up.data(), n, 1u, 0, 1u, &sid, &pm) != SCHED_OK) return false;
        r.hit = pm.matched_tokens;
        if (r.passes != expected_passes || r.hit != expected_hit ||
            (run == -3 && !check_root<extended>(e, sid, kda, n, max_chunk, r.hit))) {
            std::fprintf(stderr, "near-tail n=%u extended=%d passes=%u expected=%u hit=%u expected=%u\n",
                         n, int(extended), r.passes, expected_passes, r.hit, expected_hit);
            return false;
        }
        if (sched_v7_seq_release(e, sid, 0) != SCHED_OK || cudaStreamSynchronize(0) != cudaSuccess) return false;
        sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
        sched_v7_prefix_cache_evict_lru(e, UINT64_MAX);
    }
    std::sort(samples.begin(), samples.end());
    r.median_us = samples[samples.size() / 2];
    return true;
}

bool test() {
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.world_size = 1u;
    cfg.max_seqs = 2u;
    cfg.num_kda_layers = 1u;
    cfg.num_mla_layers = 1u;
    cfg.max_seq_pages = cfg.kv_phys_pages = max_length / SCHED_PAGE_TOKENS + 1u;
    cfg.kda_slab_slots = 22u;
    SchedEngine* raw = nullptr;
    if (sched_v7_init(&cfg, &raw) != SCHED_OK) return false;
    std::unique_ptr<SchedEngine, decltype(&sched_v7_free)> engine(raw, sched_v7_free);
    KdaReplay kda;
    if (!kda.init()) return false;
    struct Shape { uint32_t n, max_chunk, off_hit, on_hit, off_passes, on_passes; };
    const Shape shapes[] = {
        {2048, 4096, 0, 1792, 1, 2}, {3872, 4096, 0, 3584, 2, 3}, {3872, 1536, 3072, 3584, 4, 5},
        {7968, 4096, 4096, 7680, 2, 2}, {16416, 4096, 12288, 16128, 5, 5}, {32768, 4096, 32512, 32512, 8, 8}
    };
    for (const auto& s : shapes) {
        Result off{}, on{};
        if (!replay<false>(raw, kda, s.n, s.max_chunk, s.off_hit, s.off_passes, off) ||
            !replay<true>(raw, kda, s.n, s.max_chunk, s.on_hit, s.on_passes, on)) return false;
        std::printf("[near-tail] n=%u max_chunk=%u hits(off/on)=%u/%u passes=%u/%u cold_sched_one_kda_layer_us=%.1f/%.1f\n",
                    s.n, s.max_chunk, off.hit, on.hit, off.passes, on.passes, off.median_us, on.median_us);
    }
    return true;
}
}  // namespace near_tail

template<uint32_t rows, bool last_shard = false>
static bool test_logged_branching_commit() {
    constexpr uint32_t lanes = last_shard ? 1 : 2;
    constexpr uint32_t first = last_shard ? rows : rows - 3, layers = 2, width = SCHED_KDA_HEADS_TP6 * 128;
    auto accepted = [](uint32_t seq, uint32_t k) {
        if (seq) return k ? first + 2u : first;
        return rows == 7u && k == 2u ? 3u : k;
    };
    constexpr size_t state_elems = layers * SCHED_KDA_STATE_FLOATS;
    constexpr size_t conv_elems = layers * SCHED_KDA_CONV_ELEMS;
    constexpr size_t stride = rows > KIMI_MAX_DECODE_M ?
        SCHED_MAX_BATCH_ROWS * (width * 3 * sizeof(__nv_bfloat16) +
            SCHED_KDA_HEADS_TP6 * kimi::KIMI_KDA_LOG_STRIDE * sizeof(float)) : rows * SCHED_KDA_CONV_ELEMS * sizeof(__nv_bfloat16);
    static_assert(stride >= rows * SCHED_KDA_HEADS_TP6 * kimi::KIMI_KDA_LOG_STRIDE * sizeof(float));
    int32_t parents[rows];
    uint32_t tokens[rows];
    for (uint32_t r = 0; r < rows; ++r) {
        parents[r] = r < first ? int32_t(r) - 1 : r == first ? -1 : 0;
        tokens[r] = 23 + r * 7;
    }
    if constexpr (rows == 7) { parents[2] = 0; parents[3] = 1; }
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.tree_log_decode = 1;
    cfg.world_size = 1;
    cfg.kv_phys_pages = last_shard ? 3 : 8;
    cfg.repl_kv_pages = 0;
    cfg.admission_context = last_shard ? 2 * SCHED_PAGE_TOKENS : 0;
    cfg.max_seq_pages = 8;
    cfg.num_kda_layers = layers;
    cfg.num_mla_layers = 1;
    cfg.kda_slab_slots = rows + 8;
    SchedEngine* raw = nullptr;
    if (sched_v7_init(&cfg, &raw) != SCHED_OK) return false;
    std::unique_ptr<SchedEngine, decltype(&sched_v7_free)> engine(raw, sched_v7_free);
    uint32_t ids[2], roots[2];
    auto state = [&](uint32_t slot) { return raw->d_kda_state_slab + slot * state_elems; };
    auto conv = [&](uint32_t slot) { return raw->d_kda_conv_slab + slot * conv_elems; };
    std::vector<float> initial_s(state_elems);
    std::vector<uint16_t> initial_c(conv_elems);
    for (uint32_t i = 0; i < 2; ++i) {
        std::vector<uint32_t> prompt(i ? 1 : SCHED_PAGE_TOKENS, i + 41);
        uint32_t slot, needed;
        const uint32_t outputs = last_shard ? (i ? 1 : rows + 1) : 128;
        if (sched_v7_seq_create(raw, prompt.data(), prompt.size(), outputs, i, 1, &ids[i], nullptr) != SCHED_OK ||
            sched_v7_c1_prepare_step(raw, ids[i], prompt.size(), 1, 1, &slot, &needed, 0) != SCHED_OK ||
            sched_v7_c1_finalize_step(raw, ids[i], nullptr, prompt.size(), 1, 1, slot, 0) != SCHED_OK) return false;
        roots[i] = slot;
        for (size_t j = 0; j < state_elems; ++j) initial_s[j] = det_val(i + 73, j);
        for (size_t j = 0; j < conv_elems; ++j) initial_c[j] = f32_to_bf16(det_val(i + 131, j));
        if (cudaMemcpy(state(slot), initial_s.data(), state_elems * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(conv(slot), initial_c.data(), conv_elems * 2, cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
    }
    const auto pinned_state = read_device_bytes(state(roots[0]), state_elems * 4);
    const auto pinned_conv = read_device_bytes(conv(roots[0]), conv_elems * 2);
    const auto private_state = read_device_bytes(state(roots[1]), state_elems * 4);
    const auto private_conv = read_device_bytes(conv(roots[1]), conv_elems * 2);
    const uint32_t slots_before = raw->kda_pool.used_slots;
    BatchedStepDescriptor batch{};
    uint32_t counts[SCHED_MAX_SEQS] = {};
    counts[ids[0]] = first;
    counts[ids[1]] = rows - first;
    const int32_t* trees[SCHED_MAX_SEQS] = {};
    trees[ids[0]] = rows == 7 ? parents : nullptr;
    trees[ids[1]] = parents + first;
    const uint32_t* candidates[SCHED_MAX_SEQS] = {};
    candidates[ids[0]] = tokens;
    candidates[ids[1]] = tokens + first;
    if (sched_v7_build_batch_active(raw, ids, lanes, counts, trees, candidates, 1, 0.7f, &batch, 0) != SCHED_OK ||
        !batch.tree_log_decode || batch.num_rows != rows || raw->kda_pool.used_slots != slots_before + 1)
        return false;
    uint32_t reference[rows];
    for (auto& slot : reference) slot = raw->kda_pool.alloc_slot();
    BatchActs acts;
    acts.init();
    acts.fill_for_batch(batch);
    TestDeviceBuffer<uint32_t> meta(12);
    TestDeviceBuffer<int32_t> d_parents(rows);
    d_parents.upload(parents, rows);
    uint32_t params[12] = {ids[0], ids[1], 0, first, first, rows - first, 0, 1};
    meta.upload(params, 12);
    TestDeviceBuffer<float> logs(layers * stride / 4), y(rows * width), ref_y(rows * width);
    TestDeviceBuffer<__nv_bfloat16> history(layers * stride / 2), ref_out(rows * width);
    TestDeviceBuffer<uint8_t> fp8(rows * width), ref_fp8(rows * width);
    TestDeviceBuffer<uint8_t> scales(rows * width / 32), ref_scales(rows * width / 32);
    for (uint32_t l = 0; l < layers; ++l) {
        SyntheticKdaLayerWeights w;
        w.init(2811 + l);
        if (sched_v7_launch_batched_kda_tree_log(raw, meta.data, d_parents.data, meta.data + 2, meta.data + 4,
                lanes, rows, l, acts.d_q, acts.d_k, acts.d_v, acts.d_g, acts.d_fb, acts.d_b,
                w.d_conv_q, w.d_conv_k, w.d_conv_v, w.d_dt_bias, w.d_a_log, w.d_o_norm,
                y.data, acts.d_out, fp8.data, scales.data, logs.data + l * stride / 4,
                history.data + l * stride / 2, 0) != SCHED_OK) return false;
        // Walk each branch one token at a time with the scalar split-V recurrence.
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t seq = r >= first, base = seq ? first : 0;
            uint32_t slots[] = {parents[r] < 0 ? roots[seq] : reference[base + parents[r]], reference[r]};
            if (cudaMemcpy(meta.data + 8, slots, sizeof(slots), cudaMemcpyHostToDevice) != cudaSuccess) return false;
            uint32_t off = r * width;
            if (sched_v7_launch_batched_kda_step_quant_splitv(raw, meta.data + 8, meta.data + 9,
                    meta.data + 6, meta.data + 7, 1, 1, l, acts.d_q + off, acts.d_k + off,
                    acts.d_v + off, acts.d_g + off, acts.d_fb + off, acts.d_b + r * SCHED_KDA_HEADS_TP6,
                    w.d_conv_q, w.d_conv_k, w.d_conv_v, w.d_dt_bias, w.d_a_log, w.d_o_norm,
                    ref_y.data + off, ref_out.data + off, ref_fp8.data + off, ref_scales.data + off / 32, 0) != SCHED_OK) return false;
        }
        w.free();
        if (read_device_bytes(fp8.data, rows * width) != read_device_bytes(ref_fp8.data, rows * width) ||
            read_device_bytes(scales.data, rows * width / 32) != read_device_bytes(ref_scales.data, rows * width / 32) ||
            read_device_bytes(y.data, rows * width * 4) != read_device_bytes(ref_y.data, rows * width * 4) ||
            read_device_bytes(acts.d_out, rows * width * 2) != read_device_bytes(ref_out.data, rows * width * 2))
            return false;
    }
    acts.free();
    if (read_device_bytes(state(roots[1]), state_elems * 4) != private_state ||
        read_device_bytes(conv(roots[1]), conv_elems * 2) != private_conv ||
        read_device_bytes(state(roots[0]), state_elems * 4) != pinned_state ||
        read_device_bytes(conv(roots[0]), conv_elems * 2) != pinned_conv) return false;
    SchedSeqCommitReq commits[2]{};
    for (uint32_t i = 0; i < lanes; ++i) {
        auto& c = commits[i];
        c.seq_id = ids[i];
        c.accepted_count = last_shard ? rows : (i ? 2u : first - 1u);
        for (uint32_t k = 0; k < c.accepted_count; ++k) {
            uint32_t r = accepted(i, k);
            c.accepted_rows[k] = r;
            c.accepted_tokens[k] = batch.rows[r].token_id;
            c.winning_kda_slot = batch.rows[r].kda_out_slot;
        }
        if ((c.winning_kda_slot == roots[i]) != (i == 1)) return false;
    }
    TestDeviceBuffer<__nv_bfloat16> mla(rows * CTX_V6_MLA_DIM), dsa(rows * CTX_V6_DSA_DIM);
    for (uint32_t r = 0; r < rows; ++r) {
        if (cudaMemset(mla.data + r * CTX_V6_MLA_DIM, r + 1, CTX_V6_MLA_DIM * sizeof(*mla.data)) != cudaSuccess ||
            cudaMemset(dsa.data + r * CTX_V6_DSA_DIM, r + 21, CTX_V6_DSA_DIM * sizeof(*dsa.data)) != cudaSuccess)
            return false;
    }
    const SchedStagedKv kv{mla.data, dsa.data, rows};
    if (last_shard && raw->kv_pool.free_count() != 1) return false;
    if (sched_v7_commit_staged_batch(raw, &batch, commits, lanes, 1, &kv, logs.data, history.data, stride, 0) != SCHED_OK)
        return false;
    if (last_shard && (raw->kv_pool.free_count() || raw->seqs[ids[0]].committed_pos != SCHED_PAGE_TOKENS + rows))
        return false;
    for (uint32_t i = 0; i < lanes; ++i) {
        // The first sequence opens a page at commit. The second appends to its existing page.
        const auto& seq = raw->seqs[ids[i]];
        for (uint32_t k = 0; k < commits[i].accepted_count; ++k) {
            uint32_t r = accepted(i, k), pos = batch.rows[r].abs_pos;
            auto pg = sched_page_local_index(seq.kv_pages[pos / SCHED_PAGE_TOKENS], cfg.world_size);
            size_t dst = size_t(pg) * SCHED_PAGE_TOKENS + pos % SCHED_PAGE_TOKENS;
            if (read_device_bytes(raw->d_mla_kv_slab + dst * CTX_V6_MLA_DIM, CTX_V6_MLA_DIM * 2) !=
                    read_device_bytes(mla.data + r * CTX_V6_MLA_DIM, CTX_V6_MLA_DIM * 2) ||
                read_device_bytes(raw->d_dsa_kv_slab + dst * CTX_V6_DSA_DIM, CTX_V6_DSA_DIM * 2) !=
                    read_device_bytes(dsa.data + r * CTX_V6_DSA_DIM, CTX_V6_DSA_DIM * 2)) return false;
        }
        uint32_t slot = commits[i].winning_kda_slot;
        uint32_t ref = reference[accepted(i, commits[i].accepted_count - 1)];
        uint32_t device_slot;
        if (cudaMemcpy(&device_slot, raw->arena.d_seq_kda_roots + ids[i], sizeof(slot), cudaMemcpyDeviceToHost) != cudaSuccess ||
            device_slot != slot || raw->seqs[ids[i]].kda_root_slot != slot ||
            read_device_bytes(state(slot), state_elems * 4) != read_device_bytes(state(ref), state_elems * 4) ||
            read_device_bytes(conv(slot), conv_elems * 2) != read_device_bytes(conv(ref), conv_elems * 2)) return false;
    }
    return read_device_bytes(state(roots[0]), state_elems * 4) == pinned_state &&
           read_device_bytes(conv(roots[0]), conv_elems * 2) == pinned_conv;
}

// ============================================================================
// TEST 6: 64-bit KV tail pages for the 2M / 2.5M six-rank pools.
//
// Fills a real 24-layer BF16 KV pool with 1M-token sequences so the scheduler
// itself hands out the LAST rank-local page, writes distinct MLA + DSA sentinels
// into that page through both production KV writers, and reads them back through
// (a) a host oracle at host-computed 64-bit offsets, (b) the ctx_v6 strided MLA
// attention reader, and (c) the ctx_v6 strided DSA top-k reader. A full-slab
// nonzero count proves that no write wrapped into a lower page.
// ============================================================================
static constexpr uint32_t KV64_WORLD          = 6u;
static constexpr uint32_t KV64_RANK           = 0u;  // Rank 0 owns the largest local page index in both pools
static constexpr uint32_t KV64_MLA_LAYERS     = 24u;
static constexpr uint32_t KV64_SEQ_PAGES      = 4096u;  // 1M tokens per sequence
static constexpr uint32_t KV64_NUM_FUSED      = 4u;
static constexpr uint32_t KV64_FUSED_OFFS[KV64_NUM_FUSED] = {0u, 1u, 254u, 255u};  // MLA + DSA (fused writer)
static constexpr uint32_t KV64_LAYER_OFF      = 128u;  // MLA only (per-layer writer)
static constexpr uint32_t KV64_NUM_MLA_OFFS   = 5u;
static constexpr uint32_t KV64_MLA_OFFS[KV64_NUM_MLA_OFFS] = {0u, 1u, 128u, 254u, 255u};
static constexpr uint64_t KV64_MIN_FREE_BYTES = 20ull << 30;
static constexpr float    KV64_MLA_SCALE      = 0.07216878364870323f;  // Matches ctx_v6 MLA kernel
static constexpr uint32_t KV64_NUM_CASES      = 2u;

struct Kv64Case {
    const char* name;
    uint32_t    pool_pages;          // Global 256-token pages across all ranks
    uint32_t    expect_local_pages;  // ceil(pool_pages / 6)
};

struct Kv64DevBuf {
    void* p = nullptr;
    Kv64DevBuf() = default;
    Kv64DevBuf(const Kv64DevBuf&) = delete;
    Kv64DevBuf& operator=(const Kv64DevBuf&) = delete;
    ~Kv64DevBuf() { if (p) cudaFree(p); }
    bool alloc(size_t bytes) { return cudaMalloc(&p, bytes) == cudaSuccess; }
    template <typename T> T* as() const { return static_cast<T*>(p); }
};

struct Kv64Ctx {
    SchedEngine* eng = nullptr;
    uint32_t local_pages = 0u;  // gpu_kv_pages_allocated on this rank
    uint32_t tail_gpage  = 0u;  // Global page id that maps to the last local page
    uint32_t tail_local  = 0u;  // Last sharded local page, before any replicas
    uint32_t seq_id      = SCHED_INVALID_SEQ;  // Sequence owning tail_gpage
    uint32_t tail_lp     = 0u;  // Logical page index of tail_gpage inside seq_id
    std::vector<uint32_t> local_pt;  // Rank-local page table for seq_id [KV64_SEQ_PAGES]
    Kv64Ctx() = default;
    Kv64Ctx(const Kv64Ctx&) = delete;
    Kv64Ctx& operator=(const Kv64Ctx&) = delete;
    ~Kv64Ctx() { if (eng) sched_v7_free(eng); }
};

static inline float kv64_bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// All sentinel / query values are k/64 or k/32 with |k| < 128, so they are exact in BF16 and every
// dot product below is exact in FP32 (no rounding ambiguity between host and device).
static inline uint16_t kv64_mla_val(uint32_t layer, uint32_t off, uint32_t d) {
    float mag = float(1u + (layer * 131u + off * 17u + d * 7u) % 97u) / 64.0f;
    return f32_to_bf16((d & 1u) ? -mag : mag);
}

static inline uint16_t kv64_dsa_val(uint32_t layer, uint32_t off, uint32_t d) {
    return f32_to_bf16(float(1u + (layer * 29u + off * 11u + d * 5u) % 31u) / 32.0f);
}

static inline uint16_t kv64_q_lat(uint32_t h, uint32_t d) { return f32_to_bf16(float(int((h * 3u + d) % 7u) - 3) / 64.0f); }
static inline uint16_t kv64_q_pe(uint32_t h, uint32_t d)  { return f32_to_bf16(float(int((h + d) % 5u) - 2) / 64.0f); }
static inline uint16_t kv64_q_idx(uint32_t h, uint32_t d) { return f32_to_bf16(float((h + d) % 5u + 1u) / 64.0f); }

static inline uint64_t kv64_mla_elem_off(uint32_t local_page, uint32_t layer, uint32_t off) {
    return ((uint64_t(local_page) * KV64_MLA_LAYERS + layer) * SCHED_PAGE_TOKENS + off) * CTX_V6_MLA_DIM;
}

static inline uint64_t kv64_dsa_elem_off(uint32_t local_page, uint32_t layer, uint32_t off) {
    return ((uint64_t(local_page) * KV64_MLA_LAYERS + layer) * SCHED_PAGE_TOKENS + off) * CTX_V6_DSA_DIM;
}

__global__ void kv64_count_nonzero_bf16_kernel(const uint16_t* __restrict__ p, uint64_t n,
                                               unsigned long long* __restrict__ out) {
    const uint64_t idx    = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    unsigned long long cnt = 0ull;
    for (uint64_t i = idx; i < n; i += stride) {
        if ((p[i] & 0x7FFFu) != 0u) cnt++;
    }
    if (cnt) atomicAdd(out, cnt);
}

static bool kv64_count_nonzero(const __nv_bfloat16* base, uint64_t n, uint64_t* out_count) {
    Kv64DevBuf d_cnt;
    if (!d_cnt.alloc(sizeof(unsigned long long)) ||
        cudaMemset(d_cnt.p, 0, sizeof(unsigned long long)) != cudaSuccess) {
        return false;
    }
    kv64_count_nonzero_bf16_kernel<<<1024, 256>>>(reinterpret_cast<const uint16_t*>(base), n,
                                                  d_cnt.as<unsigned long long>());
    unsigned long long h = 0ull;
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpy(&h, d_cnt.p, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    *out_count = h;
    return true;
}

// Fills the whole pool with 1M-token prefill sequences (last one shorter) through the real
// seq_create + c1_prepare_step allocation path, then locates the sequence owning the tail page.
static bool kv64_fill_pool_and_locate_tail(const Kv64Case& tc, Kv64Ctx* ctx) {
    std::vector<uint32_t> seq_ids;
    uint32_t remaining = tc.pool_pages;
    while (remaining > 0u) {
        uint32_t pages = std::min(remaining, KV64_SEQ_PAGES);
        uint32_t toks  = pages * SCHED_PAGE_TOKENS;
        std::vector<uint32_t> prompt(toks);
        for (uint32_t i = 0u; i < toks; i++) prompt[i] = (i * 2654435761u + uint32_t(seq_ids.size())) % 160000u;
        uint32_t sid = SCHED_INVALID_SEQ;
        if (sched_v7_seq_create(ctx->eng, prompt.data(), toks, 0u, 700u + seq_ids.size(), 0u, &sid, nullptr) != SCHED_OK ||
            sched_v7_c1_prepare_step(ctx->eng, sid, toks, 1u, 0u, nullptr, nullptr, 0) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: 6 [%s] could not reserve %u pages for sequence %zu\n",
                         tc.name, pages, seq_ids.size());
            return false;
        }
        seq_ids.push_back(sid);
        remaining -= pages;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return false;

    SchedMemUsage u{};
    sched_v7_get_mem_usage(ctx->eng, &u);
    if (u.kv_pages_used != tc.pool_pages) {
        std::fprintf(stderr, "FAIL: 6 [%s] pool not full: used=%u expected=%u\n",
                     tc.name, u.kv_pages_used, tc.pool_pages);
        return false;
    }

    std::vector<uint32_t> pages(KV64_SEQ_PAGES);
    for (uint32_t sid : seq_ids) {
        uint32_t n = 0u;
        if (sched_v7_get_seq_pages_host(ctx->eng, sid, pages.data(), KV64_SEQ_PAGES, &n) != SCHED_OK) return false;
        for (uint32_t lp = 0u; lp < n; lp++) {
            if (pages[lp] == ctx->tail_gpage) { ctx->seq_id = sid; ctx->tail_lp = lp; }
        }
    }
    if (ctx->seq_id == SCHED_INVALID_SEQ) {
        std::fprintf(stderr, "FAIL: 6 [%s] tail page %u not owned by any sequence\n", tc.name, ctx->tail_gpage);
        return false;
    }

    ctx->local_pt.assign(KV64_SEQ_PAGES, CTX_V6_INVALID_SLOT);
    uint32_t n_logical = 0u, n_owned = 0u;
    if (sched_v7_build_rank_local_page_table(ctx->eng, ctx->seq_id, ctx->local_pt.data(), KV64_SEQ_PAGES,
                                             &n_logical, nullptr, &n_owned) != SCHED_OK ||
        ctx->local_pt[ctx->tail_lp] != ctx->tail_local) {
        std::fprintf(stderr, "FAIL: 6 [%s] rank-local page table maps lp=%u to %u (expected %u)\n",
                     tc.name, ctx->tail_lp, ctx->local_pt[ctx->tail_lp], ctx->tail_local);
        return false;
    }
    return true;
}

#if KIMI_REPL_HEAD_DEMOTE
static bool kv64_demote_head(Kv64Ctx& ctx) {
    auto* e = ctx.eng;
    sched_v7_set_lockstep_reclaim(e, 1);
    uint32_t sid;
    if (!create_demotion_sequence(e, &sid)) return false;
    const auto& seq = e->seqs[sid];
    if (seq.kv_pages.size() != 9 || seq.pinned_prefix_nodes.size() != 9) return false;
    const uint32_t src = sched_page_local_index(seq.kv_pages[0], KV64_WORLD);
    const uint64_t node = seq.pinned_prefix_nodes[0];
    const uint64_t stride = e->physical_plan.local_mla_page_bytes;
    const uint64_t from = uint64_t(src) * stride, to = uint64_t(ctx.tail_local) * stride;
    if (!(seq.kv_pages[0] & SCHED_PAGE_REPL_BIT) || src <= ctx.tail_local || to <= UINT32_MAX) return false;

    // Give logical page zero the last sharded page of rank zero. Distinguish the first and last
    // bytes of both true pages from the addresses a 32-bit byte offset would alias.
    auto& owner = e->kv_pool.owner_free[0];
    if (owner.front() != ctx.tail_gpage) return false;
    std::swap(owner.front(), owner.back());
    auto* mla = reinterpret_cast<uint8_t*>(e->d_mla_kv_slab);
    for (uint64_t off : {uint64_t(0), stride - 1}) {
        const int seed = off ? 0x79 : 0x37;
        if (cudaMemset(mla + from + off, seed, 1) != cudaSuccess ||
            cudaMemset(mla + to + off, 0x12, 1) != cudaSuccess ||
            cudaMemset(mla + uint32_t(from + off), 0x45, 1) != cudaSuccess ||
            cudaMemset(mla + uint32_t(to + off), 0x56, 1) != cudaSuccess) return false;
    }
    if (sched_v7_seq_release(e, sid, nullptr) != SCHED_OK) return false;
    sched_v7_reclaim_retired_slots(e, e->current_epoch);
    if (e->fault != SCHED_OK || e->prefix_cache.nodes.at(node)->kv_phys_page != ctx.tail_gpage) return false;
    auto byte_at = [&](uint64_t address) { return read_device_bytes(mla + address, 1)[0]; };
    for (uint64_t off : {uint64_t(0), stride - 1}) {
        const int expected = off ? 0x79 : 0x37;
        if (byte_at(from + off) != expected || byte_at(to + off) != expected ||
            byte_at(uint32_t(from + off)) != 0x45 || byte_at(uint32_t(to + off)) != 0x56) return false;
    }
    sched_v7_prefix_cache_evict_lru(e, ~0ull);
    sched_v7_set_lockstep_reclaim(e, 0);
    if (e->kv_pool.used_pages || e->kv_pool.repl_free.size() != 8) return false;
    std::printf("[head-demote] large pool src_byte=%llu dst_byte=%llu sentinels=PASS\n",
                (unsigned long long)from, (unsigned long long)to);
    return true;
}
#endif

// Builds the engine for one pool size. Sets *skipped when the GPU lacks free memory.
static bool kv64_setup(const Kv64Case& tc, Kv64Ctx* ctx, bool* skipped) {
    *skipped = false;
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.max_seqs               = 4u;
    cfg.world_size             = KV64_WORLD;
    cfg.rank                   = KV64_RANK;
    cfg.num_kda_layers         = 1u;  // KDA is not under test; keep its slab tiny
    cfg.num_mla_layers         = KV64_MLA_LAYERS;
    cfg.kv_phys_pages          = tc.pool_pages;
    cfg.repl_kv_pages          = KIMI_REPL_HEAD_DEMOTE ? 8u : 0u;
    cfg.kda_slab_slots         = 8u;
    cfg.max_seq_pages          = KV64_SEQ_PAGES;
    cfg.allocate_gpu_slabs     = 1u;
    cfg.gpu_kv_pages_cap       = 0u;
    cfg.usable_mem_bytes       = 120ull << 30;
    cfg.resident_weights_bytes = 0ull;
    cfg.arena_bytes            = 0ull;
    cfg.reserve_bytes          = 0ull;

    SchedPhysicalPlan plan{};
    if (sched_v7_compute_physical_plan(&cfg, &plan) != SCHED_OK) return false;
    if (plan.gpu_kv_pages_allocated != tc.expect_local_pages + cfg.repl_kv_pages) {
        std::fprintf(stderr, "FAIL: 6 [%s] local pages %u != expected %u\n",
                     tc.name, plan.gpu_kv_pages_allocated, tc.expect_local_pages + cfg.repl_kv_pages);
        return false;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
    const uint64_t need = std::max<uint64_t>(KV64_MIN_FREE_BYTES, plan.total_allocated_gpu_bytes + (2ull << 30));
    if (uint64_t(free_b) < need) {
        std::printf("  [SKIP] 6 [%s] needs %.2f GiB free GPU memory (slabs %.2f GiB), only %.2f GiB free\n",
                    tc.name, double(need) / double(1ull << 30),
                    double(plan.total_allocated_gpu_bytes) / double(1ull << 30),
                    double(free_b) / double(1ull << 30));
        *skipped = true;
        return true;
    }
    if (sched_v7_init(&cfg, &ctx->eng) != SCHED_OK) {
        std::fprintf(stderr, "FAIL: 6 [%s] sched_v7_init failed\n", tc.name);
        return false;
    }
    ctx->local_pages = sched_v7_get_gpu_kv_pages_allocated(ctx->eng);
    ctx->tail_local  = tc.expect_local_pages - 1u;
    ctx->tail_gpage  = ((tc.pool_pages - 1u - KV64_RANK) / KV64_WORLD) * KV64_WORLD + KV64_RANK;
    if (ctx->tail_gpage / KV64_WORLD != ctx->tail_local) {
        std::fprintf(stderr, "FAIL: 6 [%s] tail gpage %u maps to local %u, expected %u\n",
                     tc.name, ctx->tail_gpage, ctx->tail_gpage / KV64_WORLD, ctx->tail_local);
        return false;
    }

#if KIMI_REPL_HEAD_DEMOTE
    if (!kv64_demote_head(*ctx)) return false;
#endif
    // Zero both slabs so any stray (wrapped) write shows up in the nonzero count.
    const uint64_t mla_elems = uint64_t(ctx->local_pages) * KV64_MLA_LAYERS * SCHED_PAGE_TOKENS * CTX_V6_MLA_DIM;
    const uint64_t dsa_elems = uint64_t(ctx->local_pages) * KV64_MLA_LAYERS * SCHED_PAGE_TOKENS * CTX_V6_DSA_DIM;
    if (cudaMemset(sched_v7_get_mla_kv_slab(ctx->eng), 0, mla_elems * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMemset(sched_v7_get_dsa_kv_slab(ctx->eng), 0, dsa_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
        return false;
    }
    return kv64_fill_pool_and_locate_tail(tc, ctx);
}

// Writes sentinels through the fused all-layer MLA+DSA writer (offsets 0,1,254,255) and the
// per-layer MLA writer (offset 128), all targeting the tail global page.
static bool kv64_write_sentinels(const Kv64Ctx& ctx) {
    const uint32_t S = KV64_NUM_FUSED;
    std::vector<uint16_t> h_mla(size_t(KV64_MLA_LAYERS) * S * CTX_V6_MLA_DIM);
    std::vector<uint16_t> h_dsa(size_t(KV64_MLA_LAYERS) * S * CTX_V6_DSA_DIM);
    for (uint32_t l = 0u; l < KV64_MLA_LAYERS; l++) {
        for (uint32_t s = 0u; s < S; s++) {
            for (uint32_t d = 0u; d < CTX_V6_MLA_DIM; d++)
                h_mla[(size_t(l) * S + s) * CTX_V6_MLA_DIM + d] = kv64_mla_val(l, KV64_FUSED_OFFS[s], d);
            for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++)
                h_dsa[(size_t(l) * S + s) * CTX_V6_DSA_DIM + d] = kv64_dsa_val(l, KV64_FUSED_OFFS[s], d);
        }
    }
    Kv64DevBuf d_mla, d_dsa;
    if (!d_mla.alloc(h_mla.size() * 2u) || !d_dsa.alloc(h_dsa.size() * 2u) ||
        cudaMemcpy(d_mla.p, h_mla.data(), h_mla.size() * 2u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_dsa.p, h_dsa.data(), h_dsa.size() * 2u, cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    uint32_t rows[KV64_NUM_FUSED], gpages[KV64_NUM_FUSED], offs[KV64_NUM_FUSED];
    for (uint32_t s = 0u; s < S; s++) { rows[s] = s; gpages[s] = ctx.tail_gpage; offs[s] = KV64_FUSED_OFFS[s]; }
    if (sched_v7_launch_batched_all_mla_dsa_kv_write(ctx.eng, d_mla.as<__nv_bfloat16>(), d_dsa.as<__nv_bfloat16>(),
                                                     S, rows, gpages, offs, S, 0u, 0) != SCHED_OK) {
        std::fprintf(stderr, "FAIL: 6 fused MLA+DSA KV write launch failed\n");
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return false;

    std::vector<uint16_t> h_row(size_t(KV64_MLA_LAYERS) * CTX_V6_MLA_DIM);
    for (uint32_t l = 0u; l < KV64_MLA_LAYERS; l++)
        for (uint32_t d = 0u; d < CTX_V6_MLA_DIM; d++)
            h_row[size_t(l) * CTX_V6_MLA_DIM + d] = kv64_mla_val(l, KV64_LAYER_OFF, d);
    Kv64DevBuf d_row;
    if (!d_row.alloc(h_row.size() * 2u) ||
        cudaMemcpy(d_row.p, h_row.data(), h_row.size() * 2u, cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    const uint32_t row0 = 0u, gp = ctx.tail_gpage, off = KV64_LAYER_OFF;
    for (uint32_t l = 0u; l < KV64_MLA_LAYERS; l++) {
        if (sched_v7_launch_batched_mla_kv_write(ctx.eng, l, d_row.as<__nv_bfloat16>() + size_t(l) * CTX_V6_MLA_DIM,
                                                 &row0, &gp, &off, 1u, 0) != SCHED_OK ||
            cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "FAIL: 6 per-layer MLA KV write failed at layer %u\n", l);
            return false;
        }
    }
    return true;
}

// Host oracle: read back every sentinel at its host-computed 64-bit offset, then prove the
// slabs contain no other nonzero element anywhere (no wrapped / aliased writes).
static bool kv64_verify_host_oracle(const Kv64Case& tc, const Kv64Ctx& ctx) {
    const __nv_bfloat16* mla = sched_v7_get_mla_kv_slab(ctx.eng);
    const __nv_bfloat16* dsa = sched_v7_get_dsa_kv_slab(ctx.eng);
    std::vector<uint16_t> got(CTX_V6_MLA_DIM);
    for (uint32_t l = 0u; l < KV64_MLA_LAYERS; l++) {
        for (uint32_t s = 0u; s < KV64_NUM_MLA_OFFS; s++) {
            const uint32_t off = KV64_MLA_OFFS[s];
            if (cudaMemcpy(got.data(), mla + kv64_mla_elem_off(ctx.tail_local, l, off),
                           CTX_V6_MLA_DIM * 2u, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            for (uint32_t d = 0u; d < CTX_V6_MLA_DIM; d++) {
                if (got[d] != kv64_mla_val(l, off, d)) {
                    std::fprintf(stderr, "FAIL: 6 [%s] MLA oracle mismatch L=%u off=%u d=%u got=0x%04x\n",
                                 tc.name, l, off, d, got[d]);
                    return false;
                }
            }
        }
        for (uint32_t s = 0u; s < KV64_NUM_FUSED; s++) {
            const uint32_t off = KV64_FUSED_OFFS[s];
            if (cudaMemcpy(got.data(), dsa + kv64_dsa_elem_off(ctx.tail_local, l, off),
                           CTX_V6_DSA_DIM * 2u, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++) {
                if (got[d] != kv64_dsa_val(l, off, d)) {
                    std::fprintf(stderr, "FAIL: 6 [%s] DSA oracle mismatch L=%u off=%u d=%u got=0x%04x\n",
                                 tc.name, l, off, d, got[d]);
                    return false;
                }
            }
        }
    }
    const uint64_t mla_elems = uint64_t(ctx.local_pages) * KV64_MLA_LAYERS * SCHED_PAGE_TOKENS * CTX_V6_MLA_DIM;
    const uint64_t dsa_elems = uint64_t(ctx.local_pages) * KV64_MLA_LAYERS * SCHED_PAGE_TOKENS * CTX_V6_DSA_DIM;
    uint64_t nz_mla = 0ull, nz_dsa = 0ull;
    if (!kv64_count_nonzero(mla, mla_elems, &nz_mla) || !kv64_count_nonzero(dsa, dsa_elems, &nz_dsa)) return false;
    const uint64_t want_mla = uint64_t(KV64_MLA_LAYERS) * KV64_NUM_MLA_OFFS * CTX_V6_MLA_DIM;
    const uint64_t want_dsa = uint64_t(KV64_MLA_LAYERS) * KV64_NUM_FUSED * CTX_V6_DSA_DIM;
    if (nz_mla != want_mla || nz_dsa != want_dsa) {
        std::fprintf(stderr, "FAIL: 6 [%s] stray writes: MLA nonzero=%llu (want %llu), DSA nonzero=%llu (want %llu)\n",
                     tc.name, (unsigned long long)nz_mla, (unsigned long long)want_mla,
                     (unsigned long long)nz_dsa, (unsigned long long)want_dsa);
        return false;
    }
    return true;
}

// ctx_v6 strided MLA reader: one row per sentinel, keep_k = 1 sparse slot at the tail token.
// With a single key the softmax weight is exactly 1, so acc must equal the stored latent bit-exactly.
static bool kv64_verify_mla_reader(const Kv64Case& tc, const Kv64Ctx& ctx, uint32_t layer) {
    const uint32_t M = KV64_NUM_MLA_OFFS, H = KIMI_HEADS_TP6, LAT = KIMI_KV_LATENT, PE = KIMI_ROPE_DIM;
    const __nv_bfloat16* base = nullptr;
    uint64_t stride = 0ull;
    if (sched_v7_get_mla_layer_view(ctx.eng, layer, &base, &stride) != SCHED_OK) return false;

    std::vector<uint16_t> h_qa(size_t(M) * H * LAT), h_qp(size_t(M) * H * PE);
    std::vector<uint32_t> h_slots(M);
    for (uint32_t r = 0u; r < M; r++) {
        h_slots[r] = (ctx.tail_lp << SCHED_PAGE_SHIFT) | KV64_MLA_OFFS[r];
        for (uint32_t h = 0u; h < H; h++) {
            for (uint32_t d = 0u; d < LAT; d++) h_qa[(size_t(r) * H + h) * LAT + d] = kv64_q_lat(h, d);
            for (uint32_t d = 0u; d < PE; d++)  h_qp[(size_t(r) * H + h) * PE + d]  = kv64_q_pe(h, d);
        }
    }
    Kv64DevBuf d_pt, d_qa, d_qp, d_slots, d_acc, d_ml;
    if (!d_pt.alloc(KV64_SEQ_PAGES * 4u) || !d_qa.alloc(h_qa.size() * 2u) || !d_qp.alloc(h_qp.size() * 2u) ||
        !d_slots.alloc(M * 4u) || !d_acc.alloc(size_t(M) * H * LAT * 4u) || !d_ml.alloc(size_t(M) * H * 2u * 4u) ||
        cudaMemcpy(d_pt.p, ctx.local_pt.data(), KV64_SEQ_PAGES * 4u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_qa.p, h_qa.data(), h_qa.size() * 2u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_qp.p, h_qp.data(), h_qp.size() * 2u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_slots.p, h_slots.data(), M * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    const uint32_t committed = (ctx.tail_lp + 1u) << SCHED_PAGE_SHIFT;
    if (ctx_v6_tree_mla_attend_partial_strided(
            base, stride, d_pt.as<uint32_t>(), KV64_SEQ_PAGES, nullptr, 0u, committed,
            nullptr, 0u, nullptr, d_qa.as<__nv_bfloat16>(), d_qp.as<__nv_bfloat16>(), nullptr,
            d_slots.as<uint32_t>(), nullptr, 1u, M, 0u, d_acc.as<float>(), d_ml.as<float>(), 0) != KIMI_FAST_OK ||
        cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "FAIL: 6 [%s] ctx_v6 strided MLA reader failed (layer %u)\n", tc.name, layer);
        return false;
    }
    std::vector<float> acc(size_t(M) * H * LAT), ml(size_t(M) * H * 2u);
    if (cudaMemcpy(acc.data(), d_acc.p, acc.size() * 4u, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(ml.data(), d_ml.p, ml.size() * 4u, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    for (uint32_t r = 0u; r < M; r++) {
        const uint32_t off = KV64_MLA_OFFS[r];
        for (uint32_t h = 0u; h < H; h++) {
            double dot = 0.0;
            for (uint32_t d = 0u; d < LAT; d++)
                dot += double(kv64_bf16_to_f32(kv64_q_lat(h, d))) * kv64_bf16_to_f32(kv64_mla_val(layer, off, d));
            for (uint32_t d = 0u; d < PE; d++)
                dot += double(kv64_bf16_to_f32(kv64_q_pe(h, d))) * kv64_bf16_to_f32(kv64_mla_val(layer, off, LAT + d));
            const float want_m = float(dot) * KV64_MLA_SCALE;
            const float m = ml[(size_t(r) * H + h) * 2u], l = ml[(size_t(r) * H + h) * 2u + 1u];
            // NaN compares false against any tolerance, so finiteness is checked explicitly first.
            if (!std::isfinite(m) || !std::isfinite(l) || l != 1.0f ||
                std::fabs(m - want_m) > 1e-4f * std::max(1.0f, std::fabs(want_m))) {
                std::fprintf(stderr, "FAIL: 6 [%s] MLA reader L=%u off=%u h=%u m=%.6f (want %.6f) l=%.6f\n",
                             tc.name, layer, off, h, m, want_m, l);
                return false;
            }
            for (uint32_t d = 0u; d < LAT; d++) {
                const float want = kv64_bf16_to_f32(kv64_mla_val(layer, off, d));
                const float got = acc[(size_t(r) * H + h) * LAT + d];
                if (!std::isfinite(got) || got != want) {
                    std::fprintf(stderr, "FAIL: 6 [%s] MLA reader L=%u off=%u h=%u d=%u acc=%.6f (want %.6f)\n",
                                 tc.name, layer, off, h, d, got, want);
                    return false;
                }
            }
        }
    }
    return true;
}

// ctx_v6 strided DSA reader over the tail page only (all-fit path, keep_k = 256): exactly the
// sentinel offsets must score > 0 with the host-computed score; every other token scores 0.
// Every returned slot must be the committed logical slot (tail_lp << 8 | off), which the
// rank-local page table resolves to the tail local page.
static bool kv64_verify_dsa_reader(const Kv64Case& tc, const Kv64Ctx& ctx, uint32_t layer) {
    const uint32_t HEADS = CTX_V6_DSA_HEADS, DIM = CTX_V6_DSA_DIM, KEEP = SCHED_PAGE_TOKENS, CAP = SCHED_PAGE_TOKENS;
    const __nv_bfloat16* base = sched_v7_get_dsa_kv_slab(ctx.eng) + uint64_t(layer) * SCHED_PAGE_TOKENS * DIM;
    const uint64_t stride = uint64_t(KV64_MLA_LAYERS) * SCHED_PAGE_TOKENS * DIM;

    std::vector<uint16_t> h_q(size_t(HEADS) * DIM);
    for (uint32_t h = 0u; h < HEADS; h++)
        for (uint32_t d = 0u; d < DIM; d++) h_q[size_t(h) * DIM + d] = kv64_q_idx(h, d);
    std::vector<float> h_w(HEADS, 1.0f);
    const uint32_t owned = ctx.tail_lp;
    Kv64DevBuf d_pt, d_owned, d_q, d_w, s_sc, s_pos, s_sl, s_hist, s_meta, o_sl, o_pos, o_sc, o_cnt;
    if (!d_pt.alloc(KV64_SEQ_PAGES * 4u) || !d_owned.alloc(4u) || !d_q.alloc(h_q.size() * 2u) ||
        !d_w.alloc(HEADS * 4u) || !s_sc.alloc(CAP * 4u) || !s_pos.alloc(CAP * 4u) || !s_sl.alloc(CAP * 4u) ||
        !s_hist.alloc(2048u * 4u) || !s_meta.alloc(4u * 4u) || !o_sl.alloc(KEEP * 4u) ||
        !o_pos.alloc(KEEP * 4u) || !o_sc.alloc(KEEP * 4u) || !o_cnt.alloc(4u) ||
        cudaMemcpy(d_pt.p, ctx.local_pt.data(), KV64_SEQ_PAGES * 4u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_owned.p, &owned, 4u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_q.p, h_q.data(), h_q.size() * 2u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_w.p, h_w.data(), HEADS * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    const uint32_t page_start = ctx.tail_lp << SCHED_PAGE_SHIFT;
    if (ctx_v6_dsa_select_topk_strided(
            base, stride, ctx.local_pages, d_pt.as<uint32_t>(), KV64_SEQ_PAGES, d_owned.as<uint32_t>(), 1u,
            page_start + SCHED_PAGE_TOKENS, nullptr, 0u, 0u, d_q.as<__nv_bfloat16>(), nullptr, d_w.as<float>(),
            nullptr, nullptr, 1u, KEEP, s_sc.as<float>(), s_pos.as<uint32_t>(), s_sl.as<uint32_t>(), CAP,
            s_hist.as<uint32_t>(), s_meta.as<uint32_t>(), o_sl.as<uint32_t>(), o_pos.as<uint32_t>(),
            o_sc.as<float>(), o_cnt.as<uint32_t>(), 0) != KIMI_FAST_OK ||
        cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "FAIL: 6 [%s] ctx_v6 strided DSA reader failed (layer %u)\n", tc.name, layer);
        return false;
    }
    uint32_t count = 0u;
    std::vector<uint32_t> pos(KEEP), slots(KEEP);
    std::vector<float> sc(KEEP);
    if (cudaMemcpy(&count, o_cnt.p, 4u, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(pos.data(), o_pos.p, KEEP * 4u, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(slots.data(), o_sl.p, KEEP * 4u, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(sc.data(), o_sc.p, KEEP * 4u, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    if (count != KEEP) {
        std::fprintf(stderr, "FAIL: 6 [%s] DSA reader count=%u (want %u)\n", tc.name, count, KEEP);
        return false;
    }
    std::vector<uint8_t> seen(SCHED_PAGE_TOKENS, 0u);
    for (uint32_t i = 0u; i < KEEP; i++) {
        if (pos[i] < page_start || pos[i] >= page_start + SCHED_PAGE_TOKENS || seen[pos[i] - page_start]) {
            std::fprintf(stderr, "FAIL: 6 [%s] DSA reader bad/duplicate pos %u at %u\n", tc.name, pos[i], i);
            return false;
        }
        const uint32_t off = pos[i] - page_start;
        seen[off] = 1u;
        const uint32_t slot = slots[i];
        const uint32_t slot_lp = slot >> SCHED_PAGE_SHIFT;
        if ((slot & CTX_V6_STAGED_BIT) != 0u || slot != (page_start | off) || slot_lp != ctx.tail_lp ||
            ctx.local_pt[slot_lp] != ctx.tail_local || (slot & (SCHED_PAGE_TOKENS - 1u)) != off) {
            std::fprintf(stderr, "FAIL: 6 [%s] DSA reader L=%u off=%u slot=0x%08x (want 0x%08x -> local page %u)\n",
                         tc.name, layer, off, slot, page_start | off, ctx.tail_local);
            return false;
        }
        double want = 0.0;
        for (uint32_t s = 0u; s < KV64_NUM_FUSED; s++) {
            if (KV64_FUSED_OFFS[s] != off) continue;
            for (uint32_t h = 0u; h < HEADS; h++) {
                double dot = 0.0;
                for (uint32_t d = 0u; d < DIM; d++)
                    dot += double(kv64_bf16_to_f32(kv64_q_idx(h, d))) * kv64_bf16_to_f32(kv64_dsa_val(layer, off, d));
                want += std::max(dot, 0.0);
            }
        }
        if (!std::isfinite(sc[i]) || std::fabs(double(sc[i]) - want) > 1e-4 * std::max(1.0, want)) {
            std::fprintf(stderr, "FAIL: 6 [%s] DSA reader L=%u off=%u score=%.6f (want %.6f)\n",
                         tc.name, layer, off, sc[i], want);
            return false;
        }
    }
    return true;
}

static bool kv64_run_case(const Kv64Case& tc, bool* skipped) {
    Kv64Ctx ctx;
    if (!kv64_setup(tc, &ctx, skipped)) return false;
    if (*skipped) return true;
    if (!kv64_write_sentinels(ctx) || !kv64_verify_host_oracle(tc, ctx)) return false;
    const uint32_t layers[2] = {0u, KV64_MLA_LAYERS - 1u};
    for (uint32_t layer : layers) {
        if (!kv64_verify_mla_reader(tc, ctx, layer) || !kv64_verify_dsa_reader(tc, ctx, layer)) return false;
    }
    const uint64_t mla_max_elem = kv64_mla_elem_off(ctx.tail_local, KV64_MLA_LAYERS - 1u, 255u) + CTX_V6_MLA_DIM - 1u;
    const uint64_t dsa_max_byte = (kv64_dsa_elem_off(ctx.tail_local, KV64_MLA_LAYERS - 1u, 255u) + CTX_V6_DSA_DIM - 1u) * 2u;
    if (mla_max_elem < (1ull << 32) || mla_max_elem * 2u < (1ull << 32) || dsa_max_byte < (1ull << 31)) {
        std::fprintf(stderr, "FAIL: 6 [%s] tail offsets do not cross the intended 32-bit limits\n", tc.name);
        return false;
    }
    std::printf("  [PASS] 6 [%s] %u global pages, rank %u tail gpage %u -> local %u/%u (seq %u, lp %u): "
                "MLA max elem off %llu (>= 2^32), DSA max byte off %llu (>= 2^31); host oracle, fused + per-layer "
                "writers, ctx_v6 MLA/DSA readers (L0, L23) exact; 0 stray writes\n",
                tc.name, tc.pool_pages, KV64_RANK, ctx.tail_gpage, ctx.tail_local, ctx.local_pages,
                ctx.seq_id, ctx.tail_lp, (unsigned long long)mla_max_elem, (unsigned long long)dsa_max_byte);
    return true;
}

// Returns false on failure. *skipped_cases counts cases skipped for lack of free GPU memory;
// the caller must not report a skipped case as passed.
static bool test_kv64_tail_pages(uint32_t* skipped_cases) {
    std::printf("\n=== [TEST 6] 64-bit KV Tail Pages: 2M / 2.5M Six-Rank Pools (MLA + DSA, 24 layers) ===\n");
    const Kv64Case cases[KV64_NUM_CASES] = {
        {"2M",   8192u,  1366u},
        {"2.5M", 10240u, 1707u},
    };
    *skipped_cases = 0u;
    for (const Kv64Case& tc : cases) {
        bool skipped = false;
        if (!kv64_run_case(tc, &skipped)) return false;
        if (skipped) (*skipped_cases)++;
    }
    return true;
}

}  // namespace

// Two prior batches of four. Swap the two root-only peers in each batch, then
// compare with histories observed directly in the new grouping at every budget.
static bool test_waterfill_regrouping() {
    using Group = std::array<uint32_t, 4>;
    const Group old_groups[] = {{0, 1, 2, 3}, {4, 5, 6, 7}};
    const Group current_groups[] = {{7, 0, 6, 1}, {3, 4, 2, 5}};
    auto observe = [](const Group& group, SchedDraftHistory* by_sid) {
        const uint32_t third_row_root[] = {2, 6, 0, 0, 6, 2, 0, 0};
        BatchedStepDescriptor batch{};
        batch.num_seqs = 4;
        SchedSeqCommitReq commits[4]{};
        SchedDraftHistory histories[4]{};
        uint32_t ids[12 * KIMI_TOP_K]{};
        for (uint32_t i = 0; i < 4; ++i) {
            uint32_t sid = group[i];
            auto& slice = batch.seqs[i];
            slice.seq_id = commits[i].seq_id = sid;
            slice.row_start = batch.num_rows;
            slice.row_count = commits[i].accepted_count = sid % 4 < 2 ? 3 : 1;
            batch.num_rows += slice.row_count;
            histories[i] = by_sid[sid];
            for (uint32_t r = 0; r < slice.row_count; ++r) {
                // Both bidders reuse their own roots on row two. On row three
                // the even bidder shares a departing root, the odd an arriving root.
                const uint32_t expert_group = r < 2 ? sid : third_row_root[sid];
                for (uint32_t k = 0; k < KIMI_TOP_K; ++k)
                    ids[(slice.row_start + r) * KIMI_TOP_K + k] = expert_group * KIMI_TOP_K + k;
            }
        }
        sched_v7_update_draft_history(&batch, commits, ids, histories, 4);
        for (uint32_t i = 0; i < 4; ++i) by_sid[group[i]] = histories[i];
    };
    SchedDraftHistory previous[8]{}, direct[8]{};
    for (uint32_t sid = 0; sid < 8; ++sid) {
        // Root-only observations replace stale extensions without an acceptance sample.
        previous[sid] = direct[sid] = {220, 192, 1};
    }
    for (const auto& group : old_groups) observe(group, previous);
    for (const auto& group : current_groups) observe(group, direct);
    for (const auto& group : current_groups) {
        for (uint32_t extra = 0; extra <= 5; ++extra) {
            // Order is root-only, even bidder, root-only, odd bidder.
            const uint32_t expected[] = {1, 1u + (extra >= 1) + (extra >= 4),
                                         1, 1u + (extra >= 2) + (extra >= 3)};
            for (const auto* history : {previous, direct}) {
                SchedDraftCandidate c[4];
                for (uint32_t i = 0; i < 4; ++i) {
                    const auto sid = group[i];
                    c[i] = {sid, sid % 4 < 2 ? 3u : 1u, history[sid]};
                    if (c[i].max_rows == 1 &&
                        (history[sid].extension_rows || history[sid].acceptance_q8 != 220)) return false;
                }
                uint32_t rows[4];
                sched_v7_waterfill(c, 4, 4, extra, rows);
                if (!std::equal(rows, rows + 4, expected)) return false;
            }
        }
    }
    // Merge both groups at C=8. All four bidders now share their third row
    // with an active root. Check every award through the sixteen-row limit.
    const uint32_t bidders[] = {0, 1, 4, 5};
    for (uint32_t extra = 0; extra <= 8; ++extra) {
        for (const auto* history : {previous, direct}) {
            SchedDraftCandidate c[8];
            uint32_t rows[8], expected[8];
            std::fill_n(expected, 8, 1u);
            for (uint32_t k = 0; k < extra; ++k) ++expected[bidders[k % 4]];
            for (uint32_t i = 0; i < 8; ++i) {
                uint32_t sid = 7 - i;
                c[i] = {sid, sid % 4 < 2 ? 3u : 1u, history[sid]};
            }
            sched_v7_waterfill(c, 8, 8, extra, rows);
            for (uint32_t i = 0; i < 8; ++i)
                if (rows[i] != expected[c[i].seq_id]) return false;
        }
    }
    return true;
}

static bool test_waterfill() {
    // All six ranks observe the same global IDs and accepted path lengths.
    // The warm stream reuses the other stream's root experts even on rejected rows.
    BatchedStepDescriptor batch{};
    batch.num_rows = 6;
    batch.num_seqs = 2;
    SchedSeqCommitReq commits[2]{};
    uint32_t ids[SCHED_MAX_BATCH_ROWS * KIMI_TOP_K]{};
    for (uint32_t i = 0; i < 2; ++i) {
        batch.seqs[i].seq_id = i;
        batch.seqs[i].row_start = 3 * i;
        batch.seqs[i].row_count = 3;
        commits[i].accepted_count = i ? 1 : 3;
    }
    const uint32_t bases[] = {0, 16, 0, 16, 32, KIMI_EXPERTS - KIMI_TOP_K};
    for (uint32_t r = 0; r < 6; ++r)
        for (uint32_t k = 0; k < KIMI_TOP_K; ++k) ids[r * KIMI_TOP_K + k] = bases[r] + k;

    // A bad final slice or count must leave even the first history untouched.
    auto rejects = [&](const BatchedStepDescriptor& bad, uint32_t capacity) {
        SchedDraftHistory h[2]{};
        sched_v7_update_draft_history(&bad, commits, ids, h, capacity);
        return !h[0].acceptance_q8 && !h[1].acceptance_q8;
    };
    if (!rejects(batch, 1)) return false;
    auto bad = batch;
    bad.num_seqs = SCHED_MAX_SEQS + 1;
    if (!rejects(bad, bad.num_seqs)) return false;
    bad = batch;
    bad.num_rows = SCHED_MAX_BATCH_ROWS + 1;
    if (!rejects(bad, 2)) return false;
    bad = batch;
    for (uint32_t start : {batch.num_rows, batch.num_rows - 1, UINT32_MAX}) {
        bad.seqs[1].row_start = start;
        if (!rejects(bad, 2)) return false;
    }
    bad = batch;
    bad.seqs[1].row_count = 0;
    if (!rejects(bad, 2)) return false;
    bad.seqs[1].row_count = UINT32_MAX;
    if (!rejects(bad, 2)) return false;
    bad.seqs[1].row_count = SCHED_MAX_TREE_PER_SEQ + 1;
    bad.num_rows = bad.seqs[1].row_start + bad.seqs[1].row_count;
    if (!rejects(bad, 2)) return false;

    uint32_t reference[17][2]{};
    for (uint32_t rank = 0; rank < 6; ++rank) {
        SchedDraftHistory history[] = {{128, 128}, {128, 128}};
        for (int step = 0; step < 6; ++step) {
            sched_v7_update_draft_history(&batch, commits, ids, history, 2);
            if (!step && (history[0].acceptance_q8 != 158 || history[1].acceptance_q8 != 100 ||
                          history[0].experts_q4 != 128 || history[1].experts_q4 != 160 ||
                          history[0].root_mask[0] != 0xffffu || history[1].root_mask[0] != 0xffff0000u ||
                          history[0].extension_masks[0][0] != 0xffff0000u || history[1].extension_masks[0][1] != 0xffffu ||
                          history[1].extension_masks[1][27] != 0xffff0000u)) return false;
        }
        // Reverse enumeration on alternate ranks. Capacities include all page/end clamps.
        SchedDraftCandidate c[] = {{0, 8, history[0]}, {1, 5, history[1]}};
        if (rank % 2) std::swap(c[0], c[1]);
        for (uint32_t budget = 2; budget <= 16; ++budget) {
            uint32_t alloc[2];
            sched_v7_waterfill(c, 2, 2, budget - 2, alloc);
            uint32_t a = alloc[rank % 2], b = alloc[1 - rank % 2];
            if (a + b != std::min(budget, 10u) || a > 8 || b > 2 || !a || !b) return false;
            if (rank && (a != reference[budget][0] || b != reference[budget][1])) return false;
            reference[budget][0] = a;
            reference[budget][1] = b;
            if (budget >= 4 && (a < 2 || b < 2)) return false;
        }
    }
    for (uint32_t concurrency : {4u, 8u}) {
        uint32_t canonical[8]{};
        for (uint32_t rank = 0; rank < 6; ++rank) {
            SchedDraftCandidate c[8]{};
            for (uint32_t i = 0; i < concurrency; ++i) {
                const auto sid = (i + rank) % concurrency;
                c[i] = {sid, sid == 1 ? 1u : 8u, sid ? SchedDraftHistory{40, 256}
                                                        : SchedDraftHistory{248, 0}};
            }
            uint32_t alloc[8], total = 0;
            sched_v7_waterfill(c, concurrency, concurrency, 16 - concurrency, alloc);
            for (uint32_t i = 0; i < concurrency; ++i) {
                const auto sid = c[i].seq_id;
                if (!rank) canonical[sid] = alloc[i];
                if (alloc[i] != canonical[sid] || !alloc[i] || alloc[i] > c[i].max_rows) return false;
                total += alloc[i];
            }
            if (total > 16 || canonical[0] != (concurrency == 8 ? 3u : 8u) || canonical[1] != 1) return false;
            for (uint32_t sid = 2; sid < concurrency; ++sid)
                if (canonical[sid] != 2) return false;
            // All eight eligible, eight spare rows: even the hottest stream gets exactly K=1.
            for (uint32_t i = 0; i < concurrency; ++i) c[i].max_rows = 8;
            sched_v7_waterfill(c, concurrency, concurrency, concurrency, alloc);
            for (uint32_t i = 0; i < concurrency; ++i)
                if (alloc[i] != 2) return false;
        }
    }
    // A routes to 16..31, then 0..15. After A wins the first bid,
    // B beats disjoint C only when B shares A's first extension.
    static_assert(sizeof(SchedDraftHistory::extension_masks[0]) == 112);
    for (bool overlap : {false, true}) {
        BatchedStepDescriptor observed{};
        observed.num_seqs = 3;
        observed.num_rows = 7;
        SchedSeqCommitReq cm[3]{};
        uint32_t router_ids[7 * KIMI_TOP_K];
        const uint32_t first_ids[] = {64, 16, 0, 64, overlap ? 16u : 48u, 64, 32};
        for (uint32_t r = 0; r < observed.num_rows; ++r)
            for (uint32_t k = 0; k < KIMI_TOP_K; ++k)
                router_ids[r * KIMI_TOP_K + k] = first_ids[r] + k;
        SchedDraftHistory histories[] = {{192, 256}, {96, 256}, {160, 256}};
        for (uint32_t i = 0; i < 3; ++i) {
            observed.seqs[i].seq_id = i;
            cm[i].seq_id = i;
            observed.seqs[i].row_start = i == 0 ? 0 : 2 * i + 1;
            observed.seqs[i].row_count = i == 0 ? 3 : 2;
            cm[i].accepted_count = observed.seqs[i].row_count;
        }
        sched_v7_update_draft_history(&observed, cm, router_ids, histories, 3);
        for (uint32_t perm = 0; perm < 3; ++perm) {
            SchedDraftCandidate c[3];
            for (uint32_t i = 0; i < 3; ++i) {
                const uint32_t sid = (i + perm) % 3;
                c[i] = {sid, observed.seqs[sid].row_count, histories[sid]};
            }
            uint32_t alloc[3];
            for (uint32_t budget : {1u, 2u}) {
                sched_v7_waterfill(c, 3, 3, budget, alloc);
                for (uint32_t i = 0; i < 3; ++i) {
                    const bool awarded = c[i].seq_id == 0 || (budget == 2 && c[i].seq_id == (overlap ? 1u : 2u));
                    if (alloc[i] != 1u + awarded) return false;
                }
            }
        }
    }
    // Cold streams get their first proposal but no unprofitable surplus at C>=4.
    // C=2 fills the measured ten-row budget, capped per stream, and stops there.
    for (uint32_t concurrency : {2u, 4u, 8u}) {
        SchedDraftCandidate c[] = {{0, 7, {64, 256}}, {1, 7, {64, 256}}};
        uint32_t alloc[2];
        const uint32_t rows = concurrency == 2 ? 5u : 2u;
        sched_v7_waterfill(c, 2, concurrency, 14, alloc);
        if (alloc[0] != rows || alloc[1] != rows) return false;
        c[0].max_rows = 2;
        c[1].max_rows = 4;
        sched_v7_waterfill(c, 2, 2, 14, alloc);
        if (alloc[0] != 2 || alloc[1] != 4) return false;
    }
    // Probe-like C=2 acceptance (~0.4 per row) previously stopped at 2+2.
    // C=2 now restores 5+5, while C=4 still prunes the same streams to 2+2.
    for (uint32_t concurrency : {2u, 4u}) {
        SchedDraftCandidate c[] = {{0, 8, {101, 256}}, {1, 8, {101, 256}}};
        uint32_t alloc[2];
        const uint32_t rows = concurrency == 2 ? 5u : 2u;
        sched_v7_waterfill(c, 2, concurrency, 14, alloc);
        if (alloc[0] != rows || alloc[1] != rows) return false;
    }
    // A deep bid can initially fail the C=4 stop threshold and then qualify
    // when a peer brings its remaining 16 experts into the batch.
    for (bool overlap : {false, true}) {
        SchedDraftCandidate c[] = {{0, 3, {150, 256, 2}}, {1, 2, {60, 256, 1}}};
        c[0].history.extension_masks[0][0] = 0xffffu;
        c[0].history.extension_masks[1][0] = 0xffff0000u;
        c[1].history.extension_masks[0][overlap ? 0 : 1] = 0xffff0000u;
        uint32_t alloc[2];
        sched_v7_waterfill(c, 2, 4, 3, alloc);
        if (alloc[0] != (overlap ? 3u : 2u) || alloc[1] != 2u) return false;
    }
    // At 196/256 acceptance the fifth extension clears the 4.8 ms C=2
    // threshold. The sixth falls short, so both streams receive six rows.
    {
        SchedDraftCandidate c[] = {{0, 8, {196, 256}}, {1, 8, {196, 256}}};
        uint32_t alloc[2];
        sched_v7_waterfill(c, 2, 2, 14, alloc);
        if (alloc[0] != 6 || alloc[1] != 6) return false;
    }
    // Similar C=2 acceptance (180 vs 150, under 1.5x) with a cheaper first stream used to
    // split 6+4 or 7+3. The ten-row fill is now round-robin on every enumeration order:
    // sid 0 leads by at most one row and both reach 5+5. C=4 keeps its 3+2 and 4+2 awards.
    for (uint32_t experts : {256u, 128u}) {
        for (uint32_t order = 0; order < 2; ++order) {
            SchedDraftCandidate c[] = {{0, 8, {180, experts}}, {1, 8, {150, 256}}};
            if (order) std::swap(c[0], c[1]);
            uint32_t alloc[2];
            for (uint32_t extra = 0; extra <= 14; ++extra) {
                sched_v7_waterfill(c, 2, 2, extra, alloc);
                const uint32_t a = alloc[order], b = alloc[1 - order];
                if (a + b != std::min(extra, 8u) + 2 || a < b || a > b + 1) return false;
            }
            sched_v7_waterfill(c, 2, 4, 14, alloc);
            if (alloc[order] != (experts == 256 ? 3u : 4u) || alloc[1 - order] != 2) return false;
            // A lead above 1.5x (240 vs 150) still earns the deep asymmetric split.
            c[order].history.acceptance_q8 = 240;
            sched_v7_waterfill(c, 2, 2, 14, alloc);
            if (alloc[order] != 8 || alloc[1 - order] != 4) return false;
        }
    }
    // Equal acceptance isolates the affinity term. With equal costs the lowest SID wins.
    SchedDraftCandidate c[] = {{7, 8, {192, 16}}, {2, 8, {192, 32}}};
    uint32_t alloc[2];
    sched_v7_waterfill(c, 2, 2, 1, alloc);
    if (alloc[0] != 2 || alloc[1] != 1) return false;
    c[1].history = c[0].history;
    sched_v7_waterfill(c, 2, 2, 1, alloc);
    return alloc[0] == 1 && alloc[1] == 2;
}

// ============================================================================
// Test 7: --turbo Foveated-EDV provenance isolation. A sequence marked with sched_v7_seq_disable_prefix_publish
// (the engine does this once a C=1 verify commits an EDV-filtered draft row) must not register any further KV page
// or KDA checkpoint in the RAM prefix cache (decode or prefill commits), and sched_v7_seq_prefix_publish_allowed
// (which gates the engine's NVMe spill) must report 0. An untouched control sequence and a fresh sequence reusing
// the released slot publish normally; blocks registered before the mark stay usable.
// It then covers the block-boundary cases explicitly, every commit asking for publication:
//   (a) a sequence marked before its first block crosses the 256-token prefill and 512-token decode boundaries
//       and registers nothing;
//   (b) a root-only commit landing on a block boundary registers that block, the mark is set before the next
//       draft-row commit, and the earlier block stays matchable while no later block publishes;
//   (c) the mark survives a C=1 -> C>1 batched -> C=1 transition (a clean control registers in every phase) and is
//       cleared only when the slot is released and re-allocated.
// ============================================================================
static bool test_edv_taint_no_prefix_publish() {
    std::printf("\n=== [TEST 7] EDV-tainted sequences never publish to the prefix caches ===\n");
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.num_kda_layers     = 2u;
    cfg.num_mla_layers     = 2u;
    cfg.max_seqs           = 8u;
    cfg.kv_phys_pages      = 64u;
    cfg.kda_slab_slots     = 32u;
    cfg.max_seq_pages      = 8u;
    cfg.world_size         = 1u;
    cfg.allocate_gpu_slabs = 1u;
    cfg.usable_mem_bytes   = 16ull << 30;
    cfg.resident_weights_bytes = 0ull;
    cfg.arena_bytes        = 1ull << 20;
    cfg.reserve_bytes      = 1ull << 20;
    SchedEngine* eng = nullptr;
    if (sched_v7_init(&cfg, &eng) != SCHED_OK) {
        std::fprintf(stderr, "FAIL: Test 7 init failed!\n");
        return false;
    }
    sched_v7_set_inplace_non_speculative(eng, 1u);
    bool ok = true;
    auto expect = [&](bool c, const char* what) {
        if (!c) { std::fprintf(stderr, "FAIL: Test 7 %s\n", what); ok = false; }
        return c;
    };

    constexpr uint32_t PROMPT = 300u, DEC = 212u, TOTAL = PROMPT + DEC;  // decode reaches the 512-token boundary
    // Runs one sequence: prefill 256 (registers block 0) + 44, optional taint after `taint_at` ("pf256": after the
    // first block, "dec": after prefill), decode to 512 registering block 1, prefill-style checks.
    auto run_seq = [&](uint32_t base, const char* taint_at, uint32_t* out_sid, std::vector<uint32_t>& toks) -> bool {
        toks.resize(TOTAL + 1u);  // + 1: a follow-up prompt must leave its last token to run
        for (uint32_t t = 0u; t <= TOTAL; t++) toks[t] = base + t;
        uint32_t sid = SCHED_INVALID_SEQ;
        if (!expect(sched_v7_seq_create(eng, toks.data(), PROMPT, 1024u, base, 1u, &sid, nullptr) == SCHED_OK,
                    "seq_create")) return false;
        *out_sid = sid;
        if (!expect(sched_v7_seq_prefix_publish_allowed(eng, sid) == 1u, "fresh sequence not publishable")) return false;
        uint32_t ks = SCHED_INVALID_SLOT, nks = 0u;
        if (!expect(sched_v7_c1_prepare_step(eng, sid, 256u, 1u, 1u, &ks, &nks, 0) == SCHED_OK &&
                    sched_v7_c1_finalize_step(eng, sid, nullptr, 256u, 1u, 1u, ks, 0) == SCHED_OK,
                    "prefill block 0")) return false;
        if (std::strcmp(taint_at, "pf256") == 0) {
            if (!expect(sched_v7_seq_disable_prefix_publish(eng, sid) == SCHED_OK, "disable after block 0")) return false;
        }
        if (!expect(sched_v7_c1_prepare_step(eng, sid, PROMPT, 1u, 1u, &ks, &nks, 0) == SCHED_OK &&
                    sched_v7_c1_finalize_step(eng, sid, nullptr, PROMPT - 256u, 1u, 0u, ks, 0) == SCHED_OK,
                    "prefill tail")) return false;
        if (std::strcmp(taint_at, "dec") == 0) {
            if (!expect(sched_v7_seq_disable_prefix_publish(eng, sid) == SCHED_OK, "disable after prefill")) return false;
        }
        if (!expect(sched_v7_c1_prepare_step(eng, sid, TOTAL, 0u, 1u, &ks, &nks, 0) == SCHED_OK &&
                    sched_v7_c1_finalize_step(eng, sid, toks.data() + PROMPT, DEC, 0u, 1u, ks, 0) == SCHED_OK,
                    "decode to the 512-token boundary")) return false;
        cudaDeviceSynchronize();
        return true;
    };

    std::vector<uint32_t> ta, tb, tc;
    uint32_t sa = SCHED_INVALID_SEQ, sb = SCHED_INVALID_SEQ, sc = SCHED_INVALID_SEQ;
    // A: tainted after prefill (as after a C=1 EDV verify commit); B: control; C: tainted before its prompt tail.
    if (!run_seq(100000u, "dec", &sa, ta) || !run_seq(200000u, "none", &sb, tb) || !run_seq(300000u, "pf256", &sc, tc)) {
        sched_v7_free(eng);
        return false;
    }
    expect(sched_v7_seq_prefix_publish_allowed(eng, sa) == 0u, "tainted A still reports publishable (NVMe spill gate)");
    expect(sched_v7_seq_prefix_publish_allowed(eng, sc) == 0u, "tainted C still reports publishable (NVMe spill gate)");
    expect(sched_v7_seq_prefix_publish_allowed(eng, sb) == 1u, "control B lost publishability");
    const uint32_t ba = sched_v7_prefix_cache_probe_blocks(eng, ta.data(), TOTAL + 1u);
    const uint32_t bb = sched_v7_prefix_cache_probe_blocks(eng, tb.data(), TOTAL + 1u);
    const uint32_t bc = sched_v7_prefix_cache_probe_blocks(eng, tc.data(), TOTAL + 1u);
    expect(ba == 1u, "tainted A published its decoded block (RAM radix)");
    expect(bc == 1u, "tainted C published a block after the mark");
    expect(bb == 2u, "control B did not publish its decoded block");
    // No KV-only node either: exactly 1 (A) + 2 (B) + 1 (C) KV pages and KDA checkpoints are in the prefix cache.
    SchedMemUsage mu{};
    sched_v7_get_mem_usage(eng, &mu);
    uint32_t kda_cached = 0u;
    for (uint32_t s = 0u; s < eng->kda_pool.total_slots; s++) kda_cached += eng->kda_pool.in_prefix_cache[s] ? 1u : 0u;
    expect(mu.kv_pages_prefix_cached == 4u, "tainted sequences registered KV pages");
    expect(kda_cached == 4u, "tainted sequences registered KDA checkpoints");

    // A follow-up request over A's full history gets only the clean block 0 (with its KDA checkpoint).
    uint32_t sd = SCHED_INVALID_SEQ;
    SchedPrefixMatch pm{};
    expect(sched_v7_seq_create(eng, ta.data(), TOTAL + 1u, 8u, 7ull, 1u, &sd, &pm) == SCHED_OK && pm.matched_tokens == 256u &&
               pm.kda_ckpt_slot != SCHED_INVALID_SLOT,
           "follow-up over tainted history must match exactly the pre-taint block");
    SchedPrefixMatch pmb{};
    uint32_t se = SCHED_INVALID_SEQ;
    expect(sched_v7_seq_create(eng, tb.data(), TOTAL + 1u, 8u, 8ull, 1u, &se, &pmb) == SCHED_OK && pmb.matched_tokens == 512u,
           "follow-up over control history must match both blocks");

    // Release resets the flag; invalid / released sequences are rejected.
    sched_v7_seq_release(eng, sa, 0);
    expect(sched_v7_seq_disable_prefix_publish(eng, sa) != SCHED_OK, "disable on a released sequence accepted");
    expect(sched_v7_seq_prefix_publish_allowed(eng, sa) == 0u, "released sequence reports publishable");
    expect(sched_v7_seq_disable_prefix_publish(eng, cfg.max_seqs) == SCHED_ERR_INVALID_ARG, "out-of-range seq accepted");
    cudaDeviceSynchronize();
    sched_v7_reclaim_retired_slots(eng, sched_v7_current_epoch(eng));
    std::vector<uint32_t> tf(PROMPT, 400000u);
    uint32_t sf = SCHED_INVALID_SEQ;
    expect(sched_v7_seq_create(eng, tf.data(), PROMPT, 8u, 9ull, 1u, &sf, nullptr) == SCHED_OK &&
               sched_v7_seq_prefix_publish_allowed(eng, sf) == 1u,
           "fresh sequence after release inherited the taint");

    for (uint32_t s : {sb, sc, sd, se, sf}) {
        if (s != SCHED_INVALID_SEQ) sched_v7_seq_release(eng, s, 0);
    }
    cudaDeviceSynchronize();
    sched_v7_reclaim_retired_slots(eng, sched_v7_current_epoch(eng));

    // Shared helpers for (a)-(c). Every C=1 commit and every batched commit below asks for prefix publication.
    auto c1_commit = [&](uint32_t sid, uint32_t end_pos, uint32_t is_prefill, const uint32_t* toks, uint32_t count,
                         const char* what) -> bool {
        uint32_t ks = SCHED_INVALID_SLOT, nks = 0u;
        return expect(sched_v7_c1_prepare_step(eng, sid, end_pos, is_prefill, 1u, &ks, &nks, 0) == SCHED_OK &&
                          sched_v7_c1_finalize_step(eng, sid, toks, count, is_prefill, 1u, ks, 0) == SCHED_OK,
                      what);
    };
    auto make_tokens = [](uint32_t base, uint32_t n) {
        std::vector<uint32_t> v(n);
        for (uint32_t t = 0u; t < n; t++) v[t] = base + t;
        return v;
    };
    auto cached_counts = [&](uint32_t* kv, uint32_t* kda) {
        SchedMemUsage u{};
        sched_v7_get_mem_usage(eng, &u);
        *kv = u.kv_pages_prefix_cached;
        *kda = 0u;
        for (uint32_t s = 0u; s < eng->kda_pool.total_slots; s++) *kda += eng->kda_pool.in_prefix_cache[s] ? 1u : 0u;
    };
    auto probe = [&](const std::vector<uint32_t>& t) {
        return sched_v7_prefix_cache_probe_blocks(eng, t.data(), uint32_t(t.size()));
    };
    uint32_t kv0 = 0u, kda0 = 0u, kv1 = 0u, kda1 = 0u;

    // (a) Marked before its first block: the 256-token prefill boundary and the 512-token decode boundary both
    // register nothing (no KV-only node, no KDA checkpoint), and the NVMe gate stays closed.
    {
        const std::vector<uint32_t> tg = make_tokens(500000u, TOTAL + 1u);
        cached_counts(&kv0, &kda0);
        uint32_t sg = SCHED_INVALID_SEQ;
        if (expect(sched_v7_seq_create(eng, tg.data(), PROMPT, 1024u, 11ull, 1u, &sg, nullptr) == SCHED_OK,
                   "(a) seq_create") &&
            expect(sched_v7_seq_disable_prefix_publish(eng, sg) == SCHED_OK, "(a) disable before block 0") &&
            c1_commit(sg, 256u, 1u, nullptr, 256u, "(a) prefill across the 256-token boundary") &&
            c1_commit(sg, PROMPT, 1u, nullptr, PROMPT - 256u, "(a) prefill tail") &&
            c1_commit(sg, TOTAL, 0u, tg.data() + PROMPT, DEC, "(a) decode across the 512-token boundary")) {
            cudaDeviceSynchronize();
            cached_counts(&kv1, &kda1);
            expect(probe(tg) == 0u, "(a) tainted sequence published a block at a 256-token boundary");
            expect(kv1 == kv0 && kda1 == kda0, "(a) tainted sequence registered a KV page or KDA checkpoint");
            expect(sched_v7_seq_prefix_publish_allowed(eng, sg) == 0u, "(a) NVMe spill gate open");
        }
        if (sg != SCHED_INVALID_SEQ) sched_v7_seq_release(eng, sg, 0);
    }

    // (b) Engine straddle order: a root-only commit (row 0 alone) lands on the 512-token boundary and registers
    // block 1; the mark is set before the draft rows of the same verify commit; the next boundary (768) publishes
    // nothing while blocks 0 and 1 stay matchable with their exact KDA checkpoint.
    {
        constexpr uint32_t END = 768u;
        const std::vector<uint32_t> th = make_tokens(600000u, END + 1u);
        uint32_t sh = SCHED_INVALID_SEQ;
        cached_counts(&kv0, &kda0);
        if (expect(sched_v7_seq_create(eng, th.data(), PROMPT, 1024u, 12ull, 1u, &sh, nullptr) == SCHED_OK,
                   "(b) seq_create") &&
            c1_commit(sh, 256u, 1u, nullptr, 256u, "(b) prefill block 0") &&
            c1_commit(sh, PROMPT, 1u, nullptr, PROMPT - 256u, "(b) prefill tail") &&
            c1_commit(sh, 511u, 0u, th.data() + PROMPT, 511u - PROMPT, "(b) decode to 511") &&
            c1_commit(sh, 512u, 0u, th.data() + 511u, 1u, "(b) root-only commit onto the 512-token boundary")) {
            cudaDeviceSynchronize();
            expect(probe(th) == 2u, "(b) clean root-only boundary commit did not register its block");
            if (expect(sched_v7_seq_disable_prefix_publish(eng, sh) == SCHED_OK, "(b) disable before draft rows") &&
                c1_commit(sh, 516u, 0u, th.data() + 512u, 4u, "(b) draft-row commit after the mark") &&
                c1_commit(sh, END, 0u, th.data() + 516u, END - 516u, "(b) decode across the 768-token boundary")) {
                cudaDeviceSynchronize();
                cached_counts(&kv1, &kda1);
                expect(probe(th) == 2u, "(b) block after the mark was published");
                expect(kv1 == kv0 + 2u && kda1 == kda0 + 2u, "(b) expected exactly the 2 pre-mark blocks cached");
                SchedPrefixMatch pmh{};
                uint32_t sh2 = SCHED_INVALID_SEQ;
                expect(sched_v7_seq_create(eng, th.data(), END + 1u, 8u, 13ull, 1u, &sh2, &pmh) == SCHED_OK &&
                           pmh.matched_tokens == 512u && pmh.kda_ckpt_slot != SCHED_INVALID_SLOT,
                       "(b) follow-up must match exactly the 2 pre-mark blocks with a KDA checkpoint");
                if (sh2 != SCHED_INVALID_SEQ) sched_v7_seq_release(eng, sh2, 0);
            }
        }
        if (sh != SCHED_INVALID_SEQ) sched_v7_seq_release(eng, sh, 0);
    }
    cudaDeviceSynchronize();
    sched_v7_reclaim_retired_slots(eng, sched_v7_current_epoch(eng));

    // (c) C=1 -> C>1 batched -> C=1. X is marked at a C=1 draft-row commit; Y is the clean control. Each phase
    // crosses one block boundary: 512 (C=1, before the mark), 768 (C=2 single-row batched steps), 1024 (C=1).
    {
        constexpr uint32_t END = 1024u;
        const std::vector<uint32_t> tx = make_tokens(700000u, END + 1u);
        const std::vector<uint32_t> ty = make_tokens(800000u, END + 1u);
        uint32_t sx = SCHED_INVALID_SEQ, sy = SCHED_INVALID_SEQ;
        bool phase_ok =
            expect(sched_v7_seq_create(eng, tx.data(), PROMPT, 1024u, 14ull, 1u, &sx, nullptr) == SCHED_OK &&
                       sched_v7_seq_create(eng, ty.data(), PROMPT, 1024u, 15ull, 1u, &sy, nullptr) == SCHED_OK,
                   "(c) seq_create");
        for (uint32_t i = 0u; phase_ok && i < 2u; i++) {
            const uint32_t sid = i == 0u ? sx : sy;
            const std::vector<uint32_t>& t = i == 0u ? tx : ty;
            phase_ok = c1_commit(sid, 256u, 1u, nullptr, 256u, "(c) prefill block 0") &&
                       c1_commit(sid, PROMPT, 1u, nullptr, PROMPT - 256u, "(c) prefill tail") &&
                       c1_commit(sid, 512u, 0u, t.data() + PROMPT, 512u - PROMPT, "(c) C=1 decode to 512");
        }
        // C=1: X's EDV-armed verify commits draft rows (mark first, as the engine does); Y commits the same shape.
        phase_ok = phase_ok &&
                   expect(sched_v7_seq_disable_prefix_publish(eng, sx) == SCHED_OK, "(c) disable X") &&
                   c1_commit(sx, 516u, 0u, tx.data() + 512u, 4u, "(c) X draft-row commit") &&
                   c1_commit(sy, 516u, 0u, ty.data() + 512u, 4u, "(c) Y commit") &&
                   c1_commit(sx, 764u, 0u, tx.data() + 516u, 248u, "(c) X C=1 decode to 764") &&
                   c1_commit(sy, 764u, 0u, ty.data() + 516u, 248u, "(c) Y C=1 decode to 764");
        if (phase_ok) {
            cudaDeviceSynchronize();
            expect(probe(tx) == 2u && probe(ty) == 2u, "(c) C=1 phase: expected 2 blocks each");
            expect(sched_v7_seq_prefix_publish_allowed(eng, sx) == 0u, "(c) X not marked after C=1 draft rows");
        }
        // C>1: 8 single-row batched steps (764 -> 772) across the 768-token boundary.
        const uint32_t pair[2] = {sx, sy};
        for (uint32_t step = 0u; phase_ok && step < 8u; step++) {
            uint32_t nodes[SCHED_MAX_SEQS] = {};
            nodes[sx] = 1u;
            nodes[sy] = 1u;
            BatchedStepDescriptor bd{};
            phase_ok = expect(sched_v7_build_batch_active(eng, pair, 2u, nodes, nullptr, nullptr, 16u, 0.1f, &bd, 0) ==
                                      SCHED_OK && bd.concurrency_C == 2u && bd.num_seqs == 2u && bd.num_rows == 2u,
                              "(c) C=2 build_batch_active");
            if (!phase_ok) break;
            SchedSeqCommitReq cm[2] = {};
            for (uint32_t si = 0u; si < 2u; si++) {
                const SchedSeqBatchSlice& slc = bd.seqs[si];
                const SchedRowDesc& row = bd.rows[slc.row_start];
                const std::vector<uint32_t>& t = slc.seq_id == sx ? tx : ty;
                cm[si].seq_id             = slc.seq_id;
                cm[si].accepted_count     = 1u;
                cm[si].accepted_rows[0]   = slc.row_start;
                cm[si].accepted_tokens[0] = t[row.abs_pos];
                cm[si].winning_kda_slot   = row.kda_out_slot;
            }
            phase_ok = expect(sched_v7_commit_batch(eng, &bd, cm, 2u, 1u, 0) == SCHED_OK, "(c) C=2 commit");
            cudaDeviceSynchronize();
            sched_v7_reclaim_retired_slots(eng, sched_v7_current_epoch(eng));
            if (phase_ok) {
                expect(sched_v7_seq_prefix_publish_allowed(eng, sx) == 0u, "(c) X lost its mark in a C=2 step");
                expect(sched_v7_seq_prefix_publish_allowed(eng, sy) == 1u, "(c) Y marked by a C=2 step");
            }
        }
        if (phase_ok) {
            expect(probe(tx) == 2u, "(c) X published its 768 block in a C=2 batched step");
            expect(probe(ty) == 3u, "(c) control Y did not publish its 768 block in a C=2 batched step");
        }
        // Back to C=1 across the 1024-token boundary; a repeated mark is idempotent.
        phase_ok = phase_ok &&
                   expect(sched_v7_seq_disable_prefix_publish(eng, sx) == SCHED_OK, "(c) repeated disable") &&
                   c1_commit(sx, END, 0u, tx.data() + 772u, END - 772u, "(c) X C=1 decode to 1024") &&
                   c1_commit(sy, END, 0u, ty.data() + 772u, END - 772u, "(c) Y C=1 decode to 1024");
        if (phase_ok) {
            cudaDeviceSynchronize();
            expect(probe(tx) == 2u, "(c) X published its 1024 block after returning to C=1");
            expect(probe(ty) == 4u, "(c) control Y did not publish its 1024 block");
            expect(sched_v7_seq_prefix_publish_allowed(eng, sx) == 0u, "(c) X lost its mark after C=2 -> C=1");
            expect(sched_v7_seq_prefix_publish_allowed(eng, sy) == 1u, "(c) control Y lost publishability");
        }
        // Only release + re-allocation of the slot clears the mark.
        if (sx != SCHED_INVALID_SEQ) {
            sched_v7_seq_release(eng, sx, 0);
            cudaDeviceSynchronize();
            sched_v7_reclaim_retired_slots(eng, sched_v7_current_epoch(eng));
            const std::vector<uint32_t> tz = make_tokens(900000u, PROMPT);
            uint32_t sz = SCHED_INVALID_SEQ;
            expect(sched_v7_seq_create(eng, tz.data(), PROMPT, 8u, 16ull, 1u, &sz, nullptr) == SCHED_OK && sz == sx &&
                       sched_v7_seq_prefix_publish_allowed(eng, sz) == 1u,
                   "(c) re-allocated slot must start publishable");
            if (sz != SCHED_INVALID_SEQ) sched_v7_seq_release(eng, sz, 0);
        }
        if (sy != SCHED_INVALID_SEQ) sched_v7_seq_release(eng, sy, 0);
    }

    cudaDeviceSynchronize();
    sched_v7_free(eng);
    if (ok) {
        std::printf("  [PASS] Test 7: tainted sequences publish 0 blocks after the mark (RAM radix + NVMe gate), "
                    "control publishes 2/2, flag resets on release; (a) pre-block mark publishes 0 at 256/512, "
                    "(b) root-only 512 commit registers, post-mark 768 does not, (c) mark held across "
                    "C=1 -> C=2 -> C=1 (control 4/4, marked 2/4), cleared only by re-allocation\n");
    }
    return ok;
}

static bool test_multi_lane_kda_tip_retention() {
    std::printf("[Test 8] Multi-lane KDA tip retention under 4x73K pressure (22 KDA slots, 6 ranks, lockstep)...\n");
    constexpr uint32_t NRANKS = 6u;
    constexpr uint32_t NLANES = 4u;
    constexpr uint32_t CHUNK_TOKS = 2048u;
    constexpr uint32_t NCHUNKS = 36u;
    constexpr uint32_t LANE_TOKS = CHUNK_TOKS * NCHUNKS;              // 73,728 tokens
    constexpr uint32_t LANE_BLKS = LANE_TOKS / SCHED_PAGE_TOKENS;   // 288 blocks

    SchedEngine* engs[NRANKS] = {};
    auto cleanup = [&]() {
        for (uint32_t r = 0u; r < NRANKS; r++) {
            if (engs[r]) { sched_v7_free(engs[r]); engs[r] = nullptr; }
        }
    };

    for (uint32_t r = 0u; r < NRANKS; r++) {
        SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
        cfg.max_seqs           = 16u;
        cfg.world_size         = NRANKS;
        cfg.rank               = r;
        cfg.allocate_gpu_slabs = 0u;
        cfg.kv_phys_pages      = 2048u;  // Plenty of KV pages (4 * 288 = 1152 < 2048)
        cfg.kda_slab_slots     = 22u;    // Tight KDA pool (matches production C=16 default)
        cfg.max_seq_pages      = 1024u;
        if (sched_v7_init(&cfg, &engs[r]) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 8 init failed rank=%u!\n", r);
            cleanup();
            return false;
        }
        sched_v7_set_inplace_non_speculative(engs[r], 0u);
        sched_v7_set_lockstep_reclaim(engs[r], 1u);
    }

    std::vector<std::vector<uint32_t>> lane_prompts(NLANES, std::vector<uint32_t>(LANE_TOKS));
    for (uint32_t l = 0u; l < NLANES; l++) {
        for (uint32_t t = 0u; t < LANE_TOKS; t++) {
            lane_prompts[l][t] = 1000u + static_cast<uint32_t>(splitmix64((uint64_t(l) << 32) + t + 77ull) % 150000ull);
        }
    }

    // Lane 0 finishes 73K and releases (its tip becomes an unpinned leaf).
    // Lanes 1..3 then prefill 73K concurrently in interleaved 2048-token chunks.
    uint32_t sids[NLANES][NRANKS];
    for (uint32_t l = 0u; l < NLANES; l++)
        for (uint32_t r = 0u; r < NRANKS; r++) sids[l][r] = SCHED_INVALID_SEQ;

    auto create_lane = [&](uint32_t l, const std::vector<uint32_t>& toks, SchedPrefixMatch* out_pm) -> bool {
        for (uint32_t r = 0u; r < NRANKS; r++) {
            SchedPrefixMatch pm{};
            if (sched_v7_seq_create(engs[r], toks.data(), uint32_t(toks.size()), 16u,
                                    10000ull + l * 100ull, 1u, &sids[l][r], &pm) != SCHED_OK) {
                return false;
            }
            if (out_pm && r == 0u) *out_pm = pm;
            if (r > 0u && out_pm &&
                (pm.matched_blocks != out_pm->matched_blocks || pm.kda_ckpt_slot != out_pm->kda_ckpt_slot)) {
                return false;
            }
        }
        return true;
    };
    auto step_chunk = [&](uint32_t l, uint32_t end_pos) -> bool {
        for (uint32_t r = 0u; r < NRANKS; r++) {
            uint32_t ks = SCHED_INVALID_SLOT, ns = 0u;
            if (sched_v7_c1_prepare_step(engs[r], sids[l][r], end_pos, 1u, 1u, &ks, &ns, 0) != SCHED_OK) return false;
            sched_v7_reclaim_retired_slots(engs[r], sched_v7_current_epoch(engs[r]));
            if (sched_v7_c1_finalize_step(engs[r], sids[l][r], nullptr, CHUNK_TOKS, 1u, 1u, ks, 0) != SCHED_OK) return false;
        }
        for (uint32_t r = 1u; r < NRANKS; r++) {
            if (engs[r]->prefix_cache.total_thinned_kda_ckpts != engs[0]->prefix_cache.total_thinned_kda_ckpts ||
                engs[r]->kda_pool.free_list != engs[0]->kda_pool.free_list) return false;
        }
        return true;
    };
    auto release_lane = [&](uint32_t l) {
        for (uint32_t r = 0u; r < NRANKS; r++) {
            if (sids[l][r] != SCHED_INVALID_SEQ) {
                sched_v7_seq_release(engs[r], sids[l][r], 0);
                sched_v7_reclaim_retired_slots(engs[r], sched_v7_current_epoch(engs[r]));
                sids[l][r] = SCHED_INVALID_SEQ;
            }
        }
    };

    if (!create_lane(0u, lane_prompts[0], nullptr)) { cleanup(); return false; }
    for (uint32_t c = 1u; c <= NCHUNKS; c++) {
        if (!step_chunk(0u, c * CHUNK_TOKS)) { std::fprintf(stderr, "FAIL: Test 8 lane 0 chunk %u\n", c); cleanup(); return false; }
    }
    release_lane(0u);  // Lane 0 tip (block 288) is now unpinned!

    for (uint32_t l = 1u; l < NLANES; l++) {
        if (!create_lane(l, lane_prompts[l], nullptr)) { cleanup(); return false; }
    }
    for (uint32_t c = 1u; c <= NCHUNKS; c++) {
        for (uint32_t l = 1u; l < NLANES; l++) {
            if (!step_chunk(l, c * CHUNK_TOKS)) {
                std::fprintf(stderr, "FAIL: Test 8 lane %u chunk %u\n", l, c);
                cleanup();
                return false;
            }
        }
    }
    for (uint32_t l = 1u; l < NLANES; l++) release_lane(l);

    // Direct reclaim check: thinning must prefer remaining interior checkpoints over unpinned tips,
    // keep KV blocks intact, and stay lockstep identical across all 6 ranks.
    const uint32_t blks_before_reclaim = sched_v7_prefix_cache_num_blocks(engs[0]);
    const uint64_t thin_before_reclaim = engs[0]->prefix_cache.total_thinned_kda_ckpts;
    for (uint32_t r = 0u; r < NRANKS; r++) {
        const uint32_t got = sched_v7_prefix_cache_reclaim_kda_slots(engs[r], 1u);
        if (got != 1u || sched_v7_prefix_cache_num_blocks(engs[r]) != blks_before_reclaim ||
            engs[r]->prefix_cache.total_thinned_kda_ckpts != thin_before_reclaim + 1ull ||
            engs[r]->prefix_cache.last_thinned_node_id != engs[0]->prefix_cache.last_thinned_node_id ||
            engs[r]->kda_pool.free_list != engs[0]->kda_pool.free_list) {
            std::fprintf(stderr, "FAIL: Test 8 direct reclaim rank=%u got=%u thin=%llu/%llu blks=%u/%u!\n",
                         r, got, (unsigned long long)engs[r]->prefix_cache.total_thinned_kda_ckpts,
                         (unsigned long long)(thin_before_reclaim + 1ull),
                         sched_v7_prefix_cache_num_blocks(engs[r]), blks_before_reclaim);
            cleanup();
            return false;
        }
    }

    // Turn 2 on ALL 4 lanes (+128 new tokens each): EVERY lane MUST hit 288/288 blocks with exact KDA ckpt!
    for (uint32_t l = 0u; l < NLANES; l++) {
        std::vector<uint32_t> t2 = lane_prompts[l];
        for (uint32_t k = 0u; k < 128u; k++) t2.push_back(900000u + l * 1000u + k);
        SchedPrefixMatch pm{};
        if (!create_lane(l, t2, &pm)) {
            std::fprintf(stderr, "FAIL: Test 8 Turn-2 seq_create/lockstep failed lane=%u!\n", l);
            cleanup();
            return false;
        }
        if (pm.matched_blocks != LANE_BLKS || pm.kda_ckpt_slot == SCHED_INVALID_SLOT) {
            std::fprintf(stderr, "FAIL: Test 8 lane %u lost prefix tip! matched=%u/%u kda_slot=%u\n",
                         l, pm.matched_blocks, LANE_BLKS, pm.kda_ckpt_slot);
            cleanup();
            return false;
        }
        release_lane(l);
    }

    // Sub-case 8b: When zero interior checkpoints exist (each conversation is a single 1-block tip),
    // registration under KDA pressure must detach the oldest unpinned tip KDA slot while preserving all KV blocks!
    {
        SchedConfig sc = sched_v7_default_config(SCHED_KV_BF16_EXACT);
        sc.max_seqs = 8u;
        sc.world_size = NRANKS;
        sc.rank = 0u;
        sc.allocate_gpu_slabs = 0u;
        sc.kv_phys_pages = 128u;
        sc.kda_slab_slots = 6u;  // half_pool=3 -> working_reserve=3 -> max_prefix_kda = 3 tips!
        sc.max_seq_pages = 32u;
        SchedEngine* e = nullptr;
        if (sched_v7_init(&sc, &e) != SCHED_OK) { cleanup(); return false; }
        sched_v7_set_inplace_non_speculative(e, 0u);
        sched_v7_set_lockstep_reclaim(e, 1u);
        std::vector<std::vector<uint32_t>> tips(4u, std::vector<uint32_t>(256u));
        for (uint32_t s = 0u; s < 4u; s++) {
            for (uint32_t t = 0u; t < 256u; t++) tips[s][t] = 700000u + s * 512u + t;
            uint32_t sid = SCHED_INVALID_SEQ, ks = SCHED_INVALID_SLOT, ns = 0u;
            if (sched_v7_seq_create(e, tips[s].data(), 256u, 4u, 3000ull + s, 1u, &sid, nullptr) != SCHED_OK ||
                sched_v7_c1_prepare_step(e, sid, 256u, 1u, 1u, &ks, &ns, 0) != SCHED_OK) {
                sched_v7_free(e); cleanup(); return false;
            }
            sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
            if (sched_v7_c1_finalize_step(e, sid, nullptr, 256u, 1u, 1u, ks, 0) != SCHED_OK) {
                sched_v7_free(e); cleanup(); return false;
            }
            sched_v7_seq_release(e, sid, 0);
            sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
        }
        uint32_t kda_cnt = 0u;
        for (const auto& kv : e->prefix_cache.nodes) {
            if (kv.second->kda_ckpt_slot != SCHED_INVALID_SLOT) kda_cnt++;
        }
        // Verify oldest tip (s=0) lost its KDA checkpoint while newer tips (s=1..3) kept theirs,
        // and all 4 KV blocks remain resident in the radix tree.
        auto probe_hit = [&](uint32_t s) -> uint32_t {
            std::vector<uint32_t> q = tips[s];
            q.push_back(999999u);
            return sched_v7_prefix_cache_probe_blocks(e, q.data(), uint32_t(q.size()));
        };
        const uint32_t blks = sched_v7_prefix_cache_num_blocks(e);
        const bool ok8b = (blks == 4u && kda_cnt == 3u && e->prefix_cache.total_thinned_kda_ckpts == 0ull &&
                           probe_hit(0u) == 0u && probe_hit(1u) == 1u && probe_hit(2u) == 1u && probe_hit(3u) == 1u);
        sched_v7_prefix_cache_evict_lru(e, ~0ull);
        sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
        SchedMemUsage u{};
        sched_v7_get_mem_usage(e, &u);
        sched_v7_free(e);
        if (!ok8b || u.kv_pages_used != 0u || u.kda_slots_used != 0u) {
            std::fprintf(stderr, "FAIL: Test 8b unpinned detach fallback blks=%u kda=%u kv_leak=%u kda_leak=%u!\n",
                         blks, kda_cnt, u.kv_pages_used, u.kda_slots_used);
            cleanup();
            return false;
        }
    }

    for (uint32_t r = 0u; r < NRANKS; r++) {
        sched_v7_prefix_cache_evict_lru(engs[r], ~0ull);
        sched_v7_reclaim_retired_slots(engs[r], sched_v7_current_epoch(engs[r]));
        SchedMemUsage u{};
        sched_v7_get_mem_usage(engs[r], &u);
        if (u.kv_pages_used != 0u || u.kda_slots_used != 0u) {
            std::fprintf(stderr, "FAIL: Test 8 leak rank=%u (kv=%u kda=%u)!\n", r, u.kv_pages_used, u.kda_slots_used);
            cleanup();
            return false;
        }
    }
    const uint64_t thinned = engs[0]->prefix_cache.total_thinned_kda_ckpts;
    cleanup();
    std::printf("  [PASS] Test 8: 4x73K multi-lane tip retention 288/288 blocks on all 4 lanes across 6 ranks (%llu interior thinnings, 0 tip evictions, 0 leaks)!\n",
                (unsigned long long)thinned);
    return true;
}

// Two lanes share a 16-block trunk and diverge after it, so trunk block 16 has two children. Lane checkpoints sit
// where the chunks below end; the trunk carries the near-tail pair 15/16 a prompt ending in block 17 leaves.
namespace branch_kda {

constexpr uint32_t kNRanks      = 6u;
constexpr uint32_t kTrunkBlocks = 16u;
constexpr uint32_t kLaneBlocks  = 32u;

static std::vector<uint32_t> lane_tokens(uint32_t lane) {
    std::vector<uint32_t> t(kLaneBlocks * SCHED_PAGE_TOKENS + 1u);
    for (uint32_t i = 0u; i < t.size(); i++) {
        t[i] = (i < kTrunkBlocks * SCHED_PAGE_TOKENS)
                   ? 1000u + static_cast<uint32_t>(splitmix64(i + 911ull) % 150000ull)
                   : 200000u + lane * 50000u + i;
    }
    return t;
}

static SchedEngine* make_engine(uint32_t rank, uint32_t kda_slots) {
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.max_seqs           = 8u;
    cfg.world_size         = kNRanks;
    cfg.rank               = rank;
    cfg.allocate_gpu_slabs = 0u;
    cfg.kv_phys_pages      = 256u;
    cfg.kda_slab_slots     = kda_slots;
    cfg.max_seq_pages      = 64u;
    SchedEngine* e = nullptr;
    if (sched_v7_init(&cfg, &e) != SCHED_OK) return nullptr;
    sched_v7_set_inplace_non_speculative(e, 1u);
    sched_v7_set_lockstep_reclaim(e, 1u);
    return e;
}

// Prefills live sequence `sid` (prompt `n` tokens, prefilled up to `pos`) with chunks ending at the given blocks
// (each registers a checkpoint), then the one-token tail. False on any scheduler error.
static bool prefill_rest(SchedEngine* e, uint32_t sid, uint32_t n, uint32_t pos,
                         std::initializer_list<uint32_t> end_blocks) {
    std::vector<uint32_t> ends;
    for (uint32_t b : end_blocks) {
        if (b * SCHED_PAGE_TOKENS > pos) ends.push_back(b * SCHED_PAGE_TOKENS);
    }
    ends.push_back(n);
    for (uint32_t end : ends) {
        uint32_t ks = SCHED_INVALID_SLOT, need = 0u;
        const uint32_t reg = ((end & (SCHED_PAGE_TOKENS - 1u)) == 0u) ? 1u : 0u;
        if (sched_v7_c1_prepare_step(e, sid, end, 1u, 1u, &ks, &need, 0) != SCHED_OK) return false;
        sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
        if (sched_v7_c1_finalize_step(e, sid, nullptr, end - pos, 1u, reg, ks, 0) != SCHED_OK) return false;
        pos = end;
    }
    return true;
}

// Creates a sequence for `toks` and prefills it from its cache hit (see prefill_rest). The sequence stays live;
// returns its id, or SCHED_INVALID_SEQ on any scheduler error.
static uint32_t prefill(SchedEngine* e, const std::vector<uint32_t>& toks, std::initializer_list<uint32_t> end_blocks,
                        SchedPrefixMatch* out_pm = nullptr) {
    uint32_t sid = SCHED_INVALID_SEQ;
    SchedPrefixMatch pm{};
    const uint32_t n = static_cast<uint32_t>(toks.size());
    if (sched_v7_seq_create(e, toks.data(), n, 4u, 1ull, 1u, &sid, &pm) != SCHED_OK) return SCHED_INVALID_SEQ;
    if (out_pm) *out_pm = pm;
    return prefill_rest(e, sid, n, pm.matched_tokens, end_blocks) ? sid : SCHED_INVALID_SEQ;
}

static void release(SchedEngine* e, uint32_t sid) {
    sched_v7_seq_release(e, sid, 0);
    sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
}

static uint32_t node_depth(const SchedEngine* e, uint64_t nid) {
    uint32_t d = 0u;
    for (auto it = e->prefix_cache.nodes.find(nid); it != e->prefix_cache.nodes.end();
         it = e->prefix_cache.nodes.find(it->second->parent_id)) {
        d++;
    }
    return d;
}

// Depths (in blocks) of the checkpoints on the cached path of `toks`.
static std::vector<uint32_t> ckpt_depths(const SchedEngine* e, const std::vector<uint32_t>& toks) {
    std::vector<uint32_t> out;
    uint64_t parent = 0ull;
    for (uint32_t b = 0u; b < kLaneBlocks; b++) {
        const kimi::sched::PrefixNode* next = nullptr;
        for (const auto& kv : e->prefix_cache.nodes) {
            const kimi::sched::PrefixNode* nd = kv.second.get();
            if (nd->parent_id == parent && std::memcmp(nd->tokens, toks.data() + size_t(b) * SCHED_PAGE_TOKENS,
                                                       SCHED_PAGE_TOKENS * sizeof(uint32_t)) == 0) {
                next = nd;
                break;
            }
        }
        if (!next) break;
        if (next->kda_ckpt_slot != SCHED_INVALID_SLOT) out.push_back(b + 1u);
        parent = next->node_id;
    }
    return out;
}

static bool same_state(SchedEngine* const* engs) {
    for (uint32_t r = 1u; r < kNRanks; r++) {
        if (engs[r]->prefix_cache.last_thinned_node_id != engs[0]->prefix_cache.last_thinned_node_id ||
            engs[r]->prefix_cache.total_thinned_kda_ckpts != engs[0]->prefix_cache.total_thinned_kda_ckpts ||
            engs[r]->kda_pool.free_list != engs[0]->kda_pool.free_list) {
            return false;
        }
    }
    return true;
}


// Builds cache states directly. A checkpoint gets a cache-owned slot; `ready == false` stamps a use epoch past
// completed_epoch, so detaching it frees the slot only once that GPU work is done.
static kimi::sched::PrefixNode* add_node(SchedEngine* e, uint64_t parent, bool ckpt, bool ready = true,
                                         uint64_t tick = 0ull) {
    auto node = std::make_unique<kimi::sched::PrefixNode>();
    node->node_id        = e->prefix_cache.next_node_id++;
    node->parent_id      = parent;
    node->lru_tick       = tick ? tick : node->node_id;
    node->last_use_epoch = ready ? e->completed_epoch : e->completed_epoch + 1ull;
    if (ckpt) {
        node->kda_ckpt_slot = e->kda_pool.alloc_slot();
        if (node->kda_ckpt_slot == SCHED_INVALID_SLOT) return nullptr;
        e->kda_pool.in_prefix_cache[node->kda_ckpt_slot] = 1u;
    }
    if (parent != 0ull) e->prefix_cache.nodes.at(parent)->children.push_back(node->node_id);
    kimi::sched::PrefixNode* raw = node.get();
    e->prefix_cache.nodes.emplace(raw->node_id, std::move(node));
    return raw;
}

// Pins the path from the root to `nid` the way a live sequence does; returns it root first.
static std::vector<uint64_t> pin_path(SchedEngine* e, uint64_t nid) {
    std::vector<uint64_t> path;
    for (; nid != 0ull; nid = e->prefix_cache.nodes.at(nid)->parent_id) {
        e->prefix_cache.nodes.at(nid)->pin_count++;
        path.insert(path.begin(), nid);
    }
    return path;
}

static void fill_kda_pool(SchedEngine* e) {
    while (e->kda_pool.alloc_slot() != SCHED_INVALID_SLOT) {}
}

static bool has_ckpt(const kimi::sched::PrefixNode* n) { return n->kda_ckpt_slot != SCHED_INVALID_SLOT; }

}  // namespace branch_kda

// The reclaim policy of e751a15 (before branch checkpoints), kept as the reference for the randomized comparison.
namespace kda_ref {

using kimi::sched::PrefixNode;

static void detach(SchedEngine* e, PrefixNode* u, uint64_t reclaim_ep) {
    const uint32_t slot = u->kda_ckpt_slot;
    const uint64_t ep = std::max(u->last_use_epoch, e->kda_pool.last_gpu_use_epoch[slot]);
    u->kda_ckpt_slot = SCHED_INVALID_SLOT;
    e->kda_pool.release_safe(slot, ep, true);
    e->reclaim_all(reclaim_ep);
}

static bool owned(const SchedEngine* e, const PrefixNode* u) {
    const uint32_t slot = u->kda_ckpt_slot;
    return slot != SCHED_INVALID_SLOT && slot < e->kda_pool.total_slots && e->kda_pool.in_prefix_cache[slot] != 0u &&
           e->kda_pool.refcount[slot] == 1u;
}

static bool interior(SchedEngine* e, const kimi::sched::SequenceState* cur, uint32_t exclude_slot) {
    if (e->prefix_cache.nodes.empty()) return false;
    e->reclaim_all(e->completed_epoch);
    const uint64_t safe_ep = e->safe_reclaim_epoch(e->completed_epoch);
    std::vector<uint64_t> prot;
    if (cur) {
        prot.push_back(cur->prefix_tip_node);
        for (auto it = cur->pinned_prefix_nodes.rbegin(); it != cur->pinned_prefix_nodes.rend() && prot.size() < 3u;
             ++it) {
            auto n = e->prefix_cache.nodes.find(*it);
            if (n != e->prefix_cache.nodes.end() && n->second->kda_ckpt_slot != SCHED_INVALID_SLOT) prot.push_back(*it);
        }
    }
    std::vector<uint64_t> roots;
    for (const auto& kv : e->prefix_cache.nodes) {
        if (kv.second->parent_id == 0ull) roots.push_back(kv.first);
    }
    std::sort(roots.begin(), roots.end());
    std::vector<PrefixNode*> order;
    std::vector<uint32_t> depth, prev, parent;
    for (uint64_t r : roots) {
        order.push_back(e->prefix_cache.nodes.at(r).get());
        depth.push_back(1u);
        prev.push_back(0u);
        parent.push_back(SCHED_INVALID_SLOT);
    }
    for (size_t i = 0u; i < order.size(); i++) {
        const uint32_t pass = (order[i]->kda_ckpt_slot != SCHED_INVALID_SLOT) ? depth[i] : prev[i];
        for (uint64_t c : order[i]->children) {
            order.push_back(e->prefix_cache.nodes.at(c).get());
            depth.push_back(depth[i] + 1u);
            prev.push_back(pass);
            parent.push_back(uint32_t(i));
        }
    }
    std::vector<uint32_t> next(order.size(), 0u);
    for (size_t r = order.size(); r > 0u; r--) {
        const size_t i = r - 1u;
        const uint32_t f = (order[i]->kda_ckpt_slot != SCHED_INVALID_SLOT) ? depth[i] : next[i];
        if (parent[i] != SCHED_INVALID_SLOT && f > next[parent[i]]) next[parent[i]] = f;
    }
    PrefixNode* victim = nullptr;
    uint32_t best_gap = std::numeric_limits<uint32_t>::max();
    for (size_t i = 0u; i < order.size(); i++) {
        PrefixNode* u = order[i];
        if (!owned(e, u) || u->kda_ckpt_slot == exclude_slot) continue;
        if (std::max(u->last_use_epoch, e->kda_pool.last_gpu_use_epoch[u->kda_ckpt_slot]) > safe_ep) continue;
        if (std::find(prot.begin(), prot.end(), u->node_id) != prot.end() || next[i] <= depth[i]) continue;
        const uint32_t gap = next[i] - prev[i];
        if (!victim || gap < best_gap || (gap == best_gap && u->node_id < victim->node_id)) {
            best_gap = gap;
            victim = u;
        }
    }
    if (!victim) return false;
    detach(e, victim, safe_ep);
    return true;
}

static bool oldest_unpinned(SchedEngine* e) {
    e->reclaim_all(e->completed_epoch);
    const uint64_t safe_ep = e->safe_reclaim_epoch(e->completed_epoch);
    PrefixNode* best = nullptr;
    bool best_ready = false;
    for (const auto& kv : e->prefix_cache.nodes) {
        PrefixNode* u = kv.second.get();
        if (u->pin_count != 0u || !owned(e, u)) continue;
        const bool ready = std::max(u->last_use_epoch, e->kda_pool.last_gpu_use_epoch[u->kda_ckpt_slot]) <= safe_ep;
        if (!best || std::make_tuple(!ready, u->lru_tick, u->node_id) <
                         std::make_tuple(!best_ready, best->lru_tick, best->node_id)) {
            best = u;
            best_ready = ready;
        }
    }
    if (!best) return false;
    detach(e, best, e->completed_epoch);
    return true;
}

// One reclaim as the registration loop (cur_seq given) or sched_v7_prefix_cache_reclaim_kda_slots did it.
static bool reclaim_one(SchedEngine* e, const kimi::sched::SequenceState* cur, bool registration) {
    if (!registration) return interior(e, nullptr, SCHED_INVALID_SLOT) || oldest_unpinned(e);
    return interior(e, cur, SCHED_INVALID_SLOT) || oldest_unpinned(e) || interior(e, nullptr, SCHED_INVALID_SLOT);
}

}  // namespace kda_ref

// Test 9: registration under KDA pressure keeps the branch checkpoint. 12 slots leave room for 8 prefix checkpoints;
// lane A leaves {8, 15, 16, 17, 24, 32}, and lane B's block 32 needs a slot. Block 16 has the smallest gap (2), so
// gap order alone thins it and the next lane resumes at 15; it must thin 15 instead and lane C must resume at 16.
static bool test_branch_kda_ckpt_under_pressure() {
    using namespace branch_kda;
    std::printf("[Test 9] Branch KDA checkpoint kept under registration pressure (12 KDA slots, 6 ranks)...\n");
    SchedEngine* engs[kNRanks] = {};
    bool ok = true;
    auto fail = [&](const char* what, uint32_t r) {
        std::fprintf(stderr, "FAIL: Test 9 %s (rank %u)\n", what, r);
        ok = false;
    };
    const std::vector<uint32_t> la = lane_tokens(0u), lb = lane_tokens(1u), lc = lane_tokens(2u);
    for (uint32_t r = 0u; r < kNRanks && ok; r++) {
        engs[r] = make_engine(r, 12u);
        if (!engs[r]) { fail("init", r); break; }
        SchedEngine* e = engs[r];
        const uint32_t sa = prefill(e, la, {8u, 15u, 16u, 17u, 24u, 32u});
        if (sa == SCHED_INVALID_SEQ) { fail("lane A prefill", r); break; }
        release(e, sa);
        if (e->prefix_cache.total_thinned_kda_ckpts != 0ull) fail("lane A thinned without pressure", r);
        SchedPrefixMatch pmb{};
        const uint32_t sb = prefill(e, lb, {17u, 24u, 32u}, &pmb);
        if (sb == SCHED_INVALID_SEQ || pmb.matched_blocks != kTrunkBlocks) { fail("lane B prefill", r); break; }
        release(e, sb);
        if (e->prefix_cache.total_thinned_kda_ckpts != 1ull ||
            node_depth(e, e->prefix_cache.last_thinned_node_id) != 15u) {
            fail("lane B registration did not thin trunk block 15", r);
        }
        if (ckpt_depths(e, lb) != std::vector<uint32_t>{8u, 16u, 17u, 24u, 32u}) fail("lane B checkpoints", r);
        uint32_t sc = SCHED_INVALID_SEQ;
        SchedPrefixMatch pmc{};
        if (sched_v7_seq_create(e, lc.data(), uint32_t(lc.size()), 4u, 3ull, 1u, &sc, &pmc) != SCHED_OK) {
            fail("lane C create", r);
            break;
        }
        if (pmc.matched_blocks != kTrunkBlocks || pmc.kda_ckpt_slot == SCHED_INVALID_SLOT) {
            std::fprintf(stderr, "FAIL: Test 9 lane C resumed at block %u, expected %u (rank %u)\n",
                         pmc.matched_blocks, kTrunkBlocks, r);
            ok = false;
        }
        release(e, sc);
    }
    if (ok && !same_state(engs)) fail("ranks diverged", 0u);
    for (uint32_t r = 0u; r < kNRanks; r++) {
        if (!engs[r]) continue;
        sched_v7_prefix_cache_evict_lru(engs[r], ~0ull);
        sched_v7_reclaim_retired_slots(engs[r], sched_v7_current_epoch(engs[r]));
        SchedMemUsage u{};
        sched_v7_get_mem_usage(engs[r], &u);
        if (ok && (u.kv_pages_used != 0u || u.kda_slots_used != 0u)) fail("leak", r);
        sched_v7_free(engs[r]);
    }
    if (ok) std::printf("  [PASS] Test 9: trunk 15 thinned instead of branch 16; lane C resumed at 16 on 6 ranks\n");
    return ok;
}

// Test 9b: order of direct reclaims (sched_v7_prefix_cache_reclaim_kda_slots, 1 slot at a time) on the same tree
// built with ample slots (nothing thinned while building). Branch checkpoints go after every other interior
// checkpoint and after unpinned tips, stay reclaimable when only they are left, and the order of depths does not
// depend on which lane was inserted first. With a KV-only branch node (no checkpoint at block 16) its nearest
// checkpointed ancestor (15) is the branch checkpoint.
static bool test_branch_kda_ckpt_reclaim_order() {
    using namespace branch_kda;
    std::printf("[Test 9b] Branch KDA checkpoint reclaim order (both insertion orders, KV-only branch, 6 ranks)...\n");
    struct Case {
        bool b_first, kv_only_branch, keep_live;
        std::vector<uint32_t> want;
    };
    const Case cases[] = {
        {false, false, true, {15u, 17u, 17u, 8u, 24u, 24u, 16u}},
        {true, false, true, {15u, 17u, 17u, 8u, 24u, 24u, 16u}},
        {false, true, true, {17u, 17u, 8u, 24u, 24u, 15u}},
        {true, true, true, {17u, 17u, 8u, 24u, 24u, 15u}},
        // Released lanes: the unpinned tips go first (oldest first), then the no longer interior branch.
        {false, false, false, {15u, 17u, 17u, 8u, 24u, 24u, 32u, 32u, 16u}},
    };
    bool ok = true;
    for (const Case& c : cases) {
        const std::vector<uint32_t> first = lane_tokens(c.b_first ? 1u : 0u), second = lane_tokens(c.b_first ? 0u : 1u);
        const std::vector<uint32_t> probe = lane_tokens(2u);
        SchedEngine* engs[kNRanks] = {};
        std::vector<uint32_t> got[kNRanks];
        bool case_ok = true;
        for (uint32_t r = 0u; r < kNRanks && case_ok; r++) {
            engs[r] = make_engine(r, 32u);
            SchedEngine* e = engs[r];
            if (!e) { case_ok = false; break; }
            const uint32_t s1 = c.kv_only_branch ? prefill(e, first, {8u, 15u, 17u, 24u, 32u})
                                                 : prefill(e, first, {8u, 15u, 16u, 17u, 24u, 32u});
            SchedPrefixMatch pm2{};
            const uint32_t s2 = prefill(e, second, {17u, 24u, 32u}, &pm2);
            if (s1 == SCHED_INVALID_SEQ || s2 == SCHED_INVALID_SEQ ||
                pm2.matched_blocks != (c.kv_only_branch ? kTrunkBlocks - 1u : kTrunkBlocks) ||
                e->prefix_cache.total_thinned_kda_ckpts != 0ull) {
                case_ok = false;
                break;
            }
            if (!c.keep_live) {
                release(e, s1);
                release(e, s2);
                // A request that stops at the branch makes it more recently used than both tips.
                uint32_t sp = SCHED_INVALID_SEQ;
                const uint32_t np = static_cast<uint32_t>(probe.size());
                if (sched_v7_seq_create(e, probe.data(), np, 4u, 5ull, 1u, &sp, nullptr) != SCHED_OK) {
                    case_ok = false;
                    break;
                }
                release(e, sp);
            }
        }
        for (uint32_t step = 0u; case_ok && step <= c.want.size(); step++) {
            for (uint32_t r = 0u; r < kNRanks; r++) {
                // The depth that left either lane's path (an unpinned detach does not set last_thinned_node_id).
                const std::vector<uint32_t> before[2] = {ckpt_depths(engs[r], first), ckpt_depths(engs[r], second)};
                const uint32_t n = sched_v7_prefix_cache_reclaim_kda_slots(engs[r], 1u);
                const std::vector<uint32_t> after[2] = {ckpt_depths(engs[r], first), ckpt_depths(engs[r], second)};
                uint32_t removed = 0u;
                for (uint32_t l = 0u; l < 2u; l++) {
                    for (uint32_t d : before[l]) {
                        if (std::find(after[l].begin(), after[l].end(), d) == after[l].end()) removed = d;
                    }
                }
                if (n == 1u) got[r].push_back(removed);
                if (step == c.want.size() && n != 0u) case_ok = false;
            }
            if (!same_state(engs)) case_ok = false;
        }
        for (uint32_t r = 1u; r < kNRanks && case_ok; r++) case_ok = (got[r] == got[0]);
        if (!case_ok || got[0] != c.want) {
            std::fprintf(stderr, "FAIL: Test 9b case b_first=%d kv_only=%d live=%d: reclaimed depths",
                         int(c.b_first), int(c.kv_only_branch), int(c.keep_live));
            for (uint32_t d : got[0]) std::fprintf(stderr, " %u", d);
            std::fprintf(stderr, " (want");
            for (uint32_t d : c.want) std::fprintf(stderr, " %u", d);
            std::fprintf(stderr, ")%s\n", case_ok ? "" : ", or a build / lockstep / final-reclaim check failed");
            ok = false;
        }
        for (uint32_t r = 0u; r < kNRanks; r++) {
            if (engs[r]) sched_v7_free(engs[r]);
        }
    }
    if (ok) {
        std::printf("  [PASS] Test 9b: branch checkpoints reclaimed last (after unpinned tips), same order for both "
                    "insertion orders, KV-only branch protects its ancestor, 6 ranks identical\n");
    }
    return ok;
}

// Test 9c: (a) a pinned branch checkpoint whose idle descendants go first stays reclaimable. B is pinned by a live
// sequence that resumed at it and moved to a private root; its children T1 and T2 are idle tips; the pool is full
// and three logged decode lanes each need a slot. The tips go first, then B must still be thinned (gap order alone
// thinned B first; a branch kept only by interior thinning was left with its descendants gone and its pin
// keeping it from the unpinned tier: the third lane got nothing). (b) A caller that needs a slot now gets a ready
// one: with an empty free list, a ready pinned branch B (pinned children) and an unpinned checkpoint T whose slot
// GPU work still reads, B is thinned and the slot is free at once; T is left.
static bool test_branch_kda_ckpt_free_slot_paths() {
    using namespace branch_kda;
    std::printf("[Test 9c] Branch KDA checkpoint stays reclaimable; reclaim for a free slot takes a ready one...\n");
    bool ok = true;
    for (uint32_t one_call = 0u; one_call < 2u; one_call++) {
        SchedEngine* e = make_engine(0u, 8u);
        if (!e) return false;
        auto* root = add_node(e, 0ull, false);
        auto* b    = add_node(e, root->node_id, true);
        auto* t1   = add_node(e, b->node_id, true);
        auto* t2   = add_node(e, b->node_id, true);
        pin_path(e, b->node_id);
        fill_kda_pool(e);
        uint32_t got = 0u;
        if (one_call) {
            got = sched_v7_prefix_cache_reclaim_kda_slots(e, 3u);
        } else {
            for (uint32_t lane = 0u; lane < 3u; lane++) {
                got += sched_v7_prefix_cache_reclaim_kda_slots(e, 1u);
                if (e->kda_pool.alloc_slot() == SCHED_INVALID_SLOT) {
                    std::fprintf(stderr, "FAIL: Test 9c (a) lane %u got no KDA slot\n", lane);
                    ok = false;
                }
            }
        }
        if (got != 3u || has_ckpt(b) || has_ckpt(t1) || has_ckpt(t2)) {
            std::fprintf(stderr, "FAIL: Test 9c (a) %s freed %u of 3 (B %d T1 %d T2 %d still held)\n",
                         one_call ? "one call" : "three calls", got, int(has_ckpt(b)), int(has_ckpt(t1)),
                         int(has_ckpt(t2)));
            ok = false;
        }
        sched_v7_free(e);
    }
    {
        SchedEngine* e = make_engine(0u, 8u);
        if (!e) return false;
        auto* root = add_node(e, 0ull, false);
        auto* b    = add_node(e, root->node_id, true);
        auto* c1   = add_node(e, b->node_id, true);
        auto* c2   = add_node(e, b->node_id, true);
        pin_path(e, c1->node_id);
        pin_path(e, c2->node_id);
        auto* t = add_node(e, 0ull, true, false);
        fill_kda_pool(e);
        const uint32_t got = sched_v7_prefix_cache_reclaim_kda_slots(e, 1u);
        if (got != 1u || e->kda_pool.free_list.size() != 1u || has_ckpt(b) || !has_ckpt(t)) {
            std::fprintf(stderr, "FAIL: Test 9c (b) got=%u free=%zu (B %d T %d still held)\n", got,
                         e->kda_pool.free_list.size(), int(has_ckpt(b)), int(has_ckpt(t)));
            ok = false;
        }
        sched_v7_free(e);
    }
    if (ok) std::printf("  [PASS] Test 9c: 3/3 slots for three lanes and in one call; a ready slot comes first\n");
    return ok;
}

// Test 9d: the registration that creates a fork must not thin the fork's checkpoint. The trunk is cached through
// block 15 when lane B looks up; lane A then publishes 16, 17, 20, 24, 28 and 32 and fills the 8 checkpoints that
// 12 slots allow. B's block 17 hangs under 16, which so far has one child; 16 has the smallest gap (2), so before
// B's child exists it looks like an ordinary interior checkpoint. Lane C must still resume at 16.
static bool test_branch_kda_ckpt_fork_on_publish() {
    using namespace branch_kda;
    std::printf("[Test 9d] Branch KDA checkpoint kept by the registration that creates the fork (6 ranks)...\n");
    SchedEngine* engs[kNRanks] = {};
    bool ok = true;
    const std::vector<uint32_t> la = lane_tokens(0u), lb = lane_tokens(1u), lc = lane_tokens(2u);
    std::vector<uint32_t> trunk(la.begin(), la.begin() + 15u * SCHED_PAGE_TOKENS + 1u);
    for (uint32_t r = 0u; r < kNRanks && ok; r++) {
        engs[r] = make_engine(r, 12u);
        SchedEngine* e = engs[r];
        if (!e) { ok = false; break; }
        const uint32_t st = prefill(e, trunk, {8u, 15u});
        if (st == SCHED_INVALID_SEQ) { ok = false; break; }
        release(e, st);
        uint32_t sb = SCHED_INVALID_SEQ;
        SchedPrefixMatch pmb{};
        if (sched_v7_seq_create(e, lb.data(), uint32_t(lb.size()), 4u, 2ull, 1u, &sb, &pmb) != SCHED_OK ||
            pmb.matched_blocks != 15u) {
            ok = false;
            break;
        }
        const uint32_t sa = prefill(e, la, {16u, 17u, 20u, 24u, 28u, 32u});
        if (sa == SCHED_INVALID_SEQ || e->prefix_cache.total_thinned_kda_ckpts != 0ull) { ok = false; break; }
        release(e, sa);
        if (!prefill_rest(e, sb, uint32_t(lb.size()), pmb.matched_tokens, {17u, 24u, 32u})) { ok = false; break; }
        release(e, sb);
        uint32_t sc = SCHED_INVALID_SEQ;
        SchedPrefixMatch pmc{};
        if (sched_v7_seq_create(e, lc.data(), uint32_t(lc.size()), 4u, 3ull, 1u, &sc, &pmc) != SCHED_OK) {
            ok = false;
            break;
        }
        if (pmc.matched_blocks != kTrunkBlocks) {
            std::fprintf(stderr, "FAIL: Test 9d lane C resumed at block %u, expected %u (rank %u)\n",
                         pmc.matched_blocks, kTrunkBlocks, r);
            ok = false;
        }
        release(e, sc);
    }
    if (ok && !same_state(engs)) ok = false;
    for (uint32_t r = 0u; r < kNRanks; r++) {
        if (engs[r]) sched_v7_free(engs[r]);
    }
    if (ok) std::printf("  [PASS] Test 9d: block 16 kept while B created the fork; lane C resumed at 16 on 6 ranks\n");
    else std::fprintf(stderr, "FAIL: Test 9d\n");
    return ok;
}

// Test 9f: the unpinned tier must not take the checkpoint at the fork being registered. 7 slots allow 3
// checkpoints: the trunk's 15, and 16 and 17 of lane A (released). Lane B looked up at 15 and now registers its
// divergent block 17 under 16. Interior thinning finds nothing (16 is the coming fork, 15 is B's tail), and 16 is
// the oldest unpinned checkpoint; A's 17 must go instead, and lane C must resume at 16.
static bool test_branch_kda_ckpt_fork_unpinned_tier() {
    using namespace branch_kda;
    std::printf("[Test 9f] Checkpoint at the fork being registered kept by the unpinned tier (7 slots, 6 ranks)...\n");
    SchedEngine* engs[kNRanks] = {};
    bool ok = true;
    const std::vector<uint32_t> la = lane_tokens(0u), lb = lane_tokens(1u), lc = lane_tokens(2u);
    const std::vector<uint32_t> trunk(la.begin(), la.begin() + 15u * SCHED_PAGE_TOKENS + 1u);
    for (uint32_t r = 0u; r < kNRanks && ok; r++) {
        engs[r] = make_engine(r, 7u);
        SchedEngine* e = engs[r];
        if (!e) { ok = false; break; }
        const uint32_t st = prefill(e, trunk, {15u});
        if (st == SCHED_INVALID_SEQ) { ok = false; break; }
        release(e, st);
        uint32_t sb = SCHED_INVALID_SEQ;
        SchedPrefixMatch pmb{};
        if (sched_v7_seq_create(e, lb.data(), uint32_t(lb.size()), 4u, 2ull, 1u, &sb, &pmb) != SCHED_OK ||
            pmb.matched_blocks != 15u) {
            ok = false;
            break;
        }
        std::vector<uint32_t> a17(la.begin(), la.begin() + 17u * SCHED_PAGE_TOKENS + 1u);
        const uint32_t sa = prefill(e, a17, {16u, 17u});
        if (sa == SCHED_INVALID_SEQ || ckpt_depths(e, a17) != std::vector<uint32_t>{15u, 16u, 17u}) {
            ok = false;
            break;
        }
        release(e, sa);
        std::vector<uint32_t> b17(lb.begin(), lb.begin() + 17u * SCHED_PAGE_TOKENS + 1u);
        if (!prefill_rest(e, sb, uint32_t(b17.size()), pmb.matched_tokens, {17u}) ||
            ckpt_depths(e, a17) != std::vector<uint32_t>{15u, 16u}) {
            std::fprintf(stderr, "FAIL: Test 9f lane A's 17 was not the checkpoint detached (rank %u)\n", r);
            ok = false;
            break;
        }
        release(e, sb);
        uint32_t sc = SCHED_INVALID_SEQ;
        SchedPrefixMatch pmc{};
        if (sched_v7_seq_create(e, lc.data(), uint32_t(lc.size()), 4u, 3ull, 1u, &sc, &pmc) != SCHED_OK) {
            ok = false;
            break;
        }
        if (pmc.matched_blocks != kTrunkBlocks) {
            std::fprintf(stderr, "FAIL: Test 9f lane C resumed at block %u, expected %u (rank %u)\n",
                         pmc.matched_blocks, kTrunkBlocks, r);
            ok = false;
        }
        release(e, sc);
    }
    if (ok && !same_state(engs)) ok = false;
    for (uint32_t r = 0u; r < kNRanks; r++) {
        if (engs[r]) sched_v7_free(engs[r]);
    }
    if (ok) std::printf("  [PASS] Test 9f: A's 17 detached, fork checkpoint 16 kept; lane C at 16 on 6 ranks\n");
    else std::fprintf(stderr, "FAIL: Test 9f\n");
    return ok;
}

// Test 9g injects host allocation failures: the n-th operator new from now throws (0 = off). Host pass only: the
// device pass must keep the device-side allocation functions.
static unsigned g_fail_alloc_in = 0u;

#if !defined(__CUDA_ARCH__)
void* operator new(std::size_t n) {
    if (g_fail_alloc_in != 0u && --g_fail_alloc_in == 0u) throw std::bad_alloc();
    if (void* p = std::malloc(n != 0u ? n : 1u)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

// Test 9g: a host allocation failure while the cached reclaim scan is extended must leave the scan invalid (the next
// reclaim rebuilds it), never valid with short arrays, and must not fail the publication. Lane B publishes block 17
// with the k-th allocation failing, for every k until one passes; the scan arrays have no spare capacity, so
// extending them allocates.
static bool test_kda_scan_alloc_failure() {
    using namespace branch_kda;
    std::printf("[Test 9g] Cached reclaim scan survives allocation failures during publication...\n");
    const std::vector<uint32_t> la = lane_tokens(0u), lb = lane_tokens(1u);
    bool ok = true, absorbed = false, finished = false;
    for (unsigned k = 1u; k < 64u && ok && !finished; k++) {
        SchedEngine* e = make_engine(0u, 32u);
        if (!e) return false;
        auto& sc = e->prefix_cache.reclaim_scan;
        auto consistent = [&]() {
            return !sc.valid || (sc.depth.size() == sc.order.size() && sc.parent_idx.size() == sc.order.size() &&
                                 sc.order.size() == e->prefix_cache.nodes.size());
        };
        uint32_t sb = SCHED_INVALID_SEQ, ks = SCHED_INVALID_SLOT, need = 0u;
        SchedPrefixMatch pmb{};
        const uint32_t end = 17u * SCHED_PAGE_TOKENS;
        if (prefill(e, la, {8u, 16u}) == SCHED_INVALID_SEQ || sched_v7_prefix_cache_reclaim_kda_slots(e, 1u) != 1u ||
            !sc.valid || sched_v7_seq_create(e, lb.data(), uint32_t(lb.size()), 4u, 2ull, 1u, &sb, &pmb) != SCHED_OK ||
            sched_v7_c1_prepare_step(e, sb, end, 1u, 1u, &ks, &need, 0) != SCHED_OK) {
            sched_v7_free(e);
            return false;
        }
        sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
        std::vector<kimi::sched::PrefixNode*>(sc.order).swap(sc.order);
        std::vector<uint32_t>(sc.depth).swap(sc.depth);
        std::vector<uint32_t>(sc.parent_idx).swap(sc.parent_idx);
        bool threw = false;
        g_fail_alloc_in = k;
        try {
            if (sched_v7_c1_finalize_step(e, sb, nullptr, end - pmb.matched_tokens, 1u, 1u, ks, 0) != SCHED_OK) {
                ok = false;
            }
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        const bool fired = (g_fail_alloc_in == 0u);
        g_fail_alloc_in = 0u;
        if (!consistent()) {
            std::fprintf(stderr, "FAIL: Test 9g allocation %u left a valid scan with %zu/%zu/%zu entries, %zu nodes\n",
                         k, sc.order.size(), sc.depth.size(), sc.parent_idx.size(),
                         e->prefix_cache.nodes.size());
            ok = false;
        }
        if (fired && !threw && !sc.valid) absorbed = true;
        // A failed scan extension only defers the scan to the next reclaim: no rank-visible difference, no fault.
        if (sched_v7_fault_status(e) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 9g allocation %u set the scheduler fault\n", k);
            ok = false;
        }
        finished = !fired;
        // The next reclaim must work from a rebuilt or intact scan.
        sched_v7_prefix_cache_reclaim_kda_slots(e, 1u);
        if (!sc.valid || !consistent()) {
            std::fprintf(stderr, "FAIL: Test 9g allocation %u: the scan was not rebuilt by the next reclaim\n", k);
            ok = false;
        }
        sched_v7_free(e);
    }
    if (ok && !absorbed) std::fprintf(stderr, "FAIL: Test 9g no failure hit the scan extension\n");
    ok = ok && absorbed && finished;
    if (ok) std::printf("  [PASS] Test 9g: every failing allocation left the scan consistent; failures in the scan "
                        "extension did not fail the publication\n");
    return ok;
}

// A random cache state for Test 9e: up to 40 nodes in chains and forks, about half with checkpoints, some slots
// shared with a live root (refcount 2), some still read by GPU work for 1-3 more epochs, LRU ticks with ties, and
// up to three live sequences pinning their paths; the first one is `cur` (pinned path and tip). `fork_parent` is a
// random node (or 0) for a registration about to fork there. The same seed builds the same state.
static void build_random_cache(SchedEngine* e, uint64_t seed, kimi::sched::SequenceState& cur,
                               uint64_t& fork_parent) {
    uint64_t x = seed;
    auto rnd = [&x](uint32_t n) { x = splitmix64(x); return static_cast<uint32_t>(x % n); };
    std::vector<uint64_t> ids;
    const uint32_t n_nodes = 4u + rnd(37u);
    for (uint32_t i = 0u; i < n_nodes; i++) {
        uint64_t parent = 0ull;
        if (!ids.empty() && rnd(8u) != 0u) {
            parent = ids[ids.size() - 1u - rnd(std::min<uint32_t>(static_cast<uint32_t>(ids.size()), 4u))];
        }
        const bool ckpt = rnd(2u) == 0u;
        const bool ready = rnd(8u) != 0u;
        kimi::sched::PrefixNode* n = branch_kda::add_node(e, parent, ckpt, ready, 1u + rnd(48u));
        if (!ready) n->last_use_epoch += rnd(3u);
        if (ckpt && rnd(8u) == 0u) e->kda_pool.retain(n->kda_ckpt_slot, false);
        ids.push_back(n->node_id);
    }
    const uint32_t n_live = rnd(4u);
    for (uint32_t l = 0u; l < n_live; l++) {
        const uint64_t tip = ids[rnd(static_cast<uint32_t>(ids.size()))];
        std::vector<uint64_t> path = branch_kda::pin_path(e, tip);
        if (l == 0u) {
            cur.pinned_prefix_nodes = path;
            cur.prefix_tip_node = tip;
        }
    }
    fork_parent = rnd(2u) ? ids[rnd(static_cast<uint32_t>(ids.size()))] : 0ull;
}

// Test 9e: for random cache states and any number of requests, the policy never frees fewer checkpoints than the
// e751a15 policy (kda_ref) frees from the same state, both as the registration loop (cur_seq's tail protected
// first, with a random fork being registered) and as sched_v7_prefix_cache_reclaim_kda_slots; for the latter also
// never fewer free slots. Between requests the completion fence advances at random (in-flight slots become ready).
static bool test_kda_reclaim_never_frees_fewer() {
    std::printf("[Test 9e] KDA reclaim frees at least as much as the reference policy (random cache states)...\n");
    constexpr uint32_t kStates = 4000u;
    uint64_t checked = 0ull, fences = 0ull;
    for (uint32_t st = 0u; st < kStates; st++) {
        for (uint32_t registration = 0u; registration < 2u; registration++) {
            SchedEngine* ref = branch_kda::make_engine(0u, 64u);
            SchedEngine* eng = branch_kda::make_engine(0u, 64u);
            if (!ref || !eng) return false;
            uint64_t fork_parent = 0ull;
            build_random_cache(ref, 1000003ull * st + 17ull, ref->seqs[0], fork_parent);
            build_random_cache(eng, 1000003ull * st + 17ull, eng->seqs[0], fork_parent);
            uint32_t freed_ref = 0u, freed_new = 0u;
            bool ok = true;
            for (uint32_t req = 1u; req <= 41u && ok; req++) {
                if (splitmix64(uint64_t(st) * 131ull + req) % 4u == 0u) {
                    for (SchedEngine* e : {ref, eng}) {
                        e->completed_epoch++;
                        e->current_epoch = std::max(e->current_epoch, e->completed_epoch);
                    }
                    fences++;
                }
                freed_ref += kda_ref::reclaim_one(ref, &ref->seqs[0], registration != 0u) ? 1u : 0u;
                freed_new += kimi::sched::prefix_cache_reclaim_one_kda(
                                 eng, registration ? &eng->seqs[0] : nullptr, SCHED_INVALID_SLOT,
                                 registration ? fork_parent : 0ull, registration == 0u) ? 1u : 0u;
                const bool fewer_free = !registration &&
                                        eng->kda_pool.free_list.size() < ref->kda_pool.free_list.size();
                if (freed_new < freed_ref || fewer_free) {
                    std::fprintf(stderr, "FAIL: Test 9e state %u %s after %u requests: freed %u vs reference %u, "
                                 "free slots %zu vs %zu\n", st, registration ? "registration" : "reclaim API", req,
                                 freed_new, freed_ref, eng->kda_pool.free_list.size(),
                                 ref->kda_pool.free_list.size());
                    ok = false;
                }
                checked++;
            }
            sched_v7_free(ref);
            sched_v7_free(eng);
            if (!ok) return false;
        }
    }
    std::printf("  [PASS] Test 9e: %u states x 2 callers, %llu request counts, %llu fence advances, never fewer "
                "freed\n", kStates, (unsigned long long)checked, (unsigned long long)fences);
    return true;
}

// Test 10a: in lockstep reclaim a failed wait on an epoch event is a scheduler fault, not unfinished work. A retired
// sequence and its pages stay retired on the failing rank (as before), the sticky fault is set, and every entry
// point that starts a step or a sequence returns SCHED_ERR_CUDA so the engine's vote turns it into a fatal outcome.
static bool test_reclaim_event_error_is_fault() {
    using namespace branch_kda;
    std::printf("[Test 10a] Failed epoch-event wait sets the sticky scheduler fault...\n");
    SchedEngine* e = make_engine(0u, 8u);
    if (!e) return false;
    bool ok = true;
    auto fail = [&](const char* what) { std::fprintf(stderr, "FAIL: Test 10a %s\n", what); ok = false; };
    const std::vector<uint32_t> la = lane_tokens(0u);
    std::vector<uint32_t> p300(300u);
    for (uint32_t i = 0u; i < p300.size(); i++) p300[i] = 400000u + i;
    uint32_t sa = SCHED_INVALID_SEQ, sb = SCHED_INVALID_SEQ;
    if (sched_v7_seq_create(e, la.data(), uint32_t(la.size()), 4u, 1ull, 0u, &sa, nullptr) != SCHED_OK ||
        sched_v7_seq_create(e, p300.data(), uint32_t(p300.size()), 4u, 2ull, 0u, &sb, nullptr) != SCHED_OK) {
        fail("create");
    }
    // A clean reclaim leaves no fault.
    sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
    if (ok && sched_v7_fault_status(e) != SCHED_OK) fail("fault set without an error");
    // Release sa; its retirement epoch gets an event whose wait fails (an invalid handle).
    if (ok && sched_v7_seq_release(e, sa, 0) != SCHED_OK) fail("release");
    const uint64_t retire_ep = sched_v7_current_epoch(e);
    e->pending_events.push_back(kimi::sched::PendingEpochEvent{retire_ep, nullptr});
    const uint32_t got = sched_v7_reclaim_retired_slots(e, retire_ep);
    if (ok && got != 0u) fail("reclaimed past a failed event");
    if (ok && e->seqs[sa].state != SCHED_SEQ_RETIRED) fail("sequence slot left retirement");
    if (ok && sched_v7_fault_status(e) != SCHED_ERR_CUDA) fail("fault not set");
    uint32_t sc = SCHED_INVALID_SEQ, ks = SCHED_INVALID_SLOT, need = 0u;
    if (ok && sched_v7_seq_create(e, p300.data(), uint32_t(p300.size()), 4u, 3ull, 0u, &sc, nullptr) != SCHED_ERR_CUDA) {
        fail("seq_create not gated");
    }
    if (ok && sched_v7_c1_prepare_step(e, sb, 300u, 1u, 1u, &ks, &need, 0) != SCHED_ERR_CUDA) fail("prepare not gated");
    if (ok && sched_v7_prepare_writable_kda_root(e, sb, &ks, 0) != SCHED_ERR_CUDA) fail("writable root not gated");
    BatchedStepDescriptor bd{};
    if (ok && sched_v7_build_batch_active(e, &sb, 1u, nullptr, nullptr, nullptr, 16u, 0.7f, &bd, 0) != SCHED_ERR_CUDA) {
        fail("build_batch not gated");
    }
    // The failing event stays queued; drop it so sched_v7_free does not wait on it.
    e->pending_events.clear();
    // The injected wait on a null event leaves the CUDA runtime's sticky error set on a real GPU; clear it so the
    // tests that run later start from a clean error state.
    (void)cudaGetLastError();
    sched_v7_free(e);
    if (ok) std::printf("  [PASS] Test 10a: retirement kept, fault sticky, create / prepare / build refused\n");
    return ok;
}

// Test 10b: a reclaim scan that cannot allocate is not "no victim". (1) The reclaim API detaches nothing and sets
// the fault. (2) Lane B registers under KDA pressure (Test 9) with the scan arrays emptied and the k-th host
// allocation failing, for every k until one passes: each run either throws, or sets the fault, or ends with
// exactly the reference cache (no silent KV-only publication that another rank would not make).
static bool test_kda_scan_failure_is_fault() {
    using namespace branch_kda;
    std::printf("[Test 10b] KDA reclaim scan allocation failure sets the sticky scheduler fault...\n");
    const std::vector<uint32_t> la = lane_tokens(0u), lb = lane_tokens(1u);
    auto empty_scan = [](SchedEngine* e) {
        auto& sc = e->prefix_cache.reclaim_scan;
        sc.valid = false;
        std::vector<uint64_t>().swap(sc.roots);
        std::vector<kimi::sched::PrefixNode*>().swap(sc.order);
        std::vector<uint32_t>().swap(sc.depth);
        std::vector<uint32_t>().swap(sc.parent_idx);
        std::vector<uint32_t>().swap(sc.prev_ckpt_depth);
        std::vector<uint32_t>().swap(sc.ckpt_anc);
        std::vector<uint32_t>().swap(sc.next_ckpt);
        std::vector<uint32_t>().swap(sc.below);
        std::vector<uint8_t>().swap(sc.branch);
    };
    bool ok = true;
    {
        SchedEngine* e = make_engine(0u, 32u);
        if (!e) return false;
        const uint32_t sa = prefill(e, la, {8u, 16u, 24u});
        if (sa == SCHED_INVALID_SEQ) { sched_v7_free(e); return false; }
        release(e, sa);
        empty_scan(e);
        bool threw = false;
        uint32_t got = 0u;
        g_fail_alloc_in = 1u;
        try {
            got = sched_v7_prefix_cache_reclaim_kda_slots(e, 1u);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        const bool fired = (g_fail_alloc_in == 0u);
        g_fail_alloc_in = 0u;
        if (!fired || threw || got != 0u || sched_v7_fault_status(e) != SCHED_ERR_OOM) {
            std::fprintf(stderr, "FAIL: Test 10b (1) fired=%d threw=%d got=%u fault=%d\n", int(fired), int(threw), got,
                         int(sched_v7_fault_status(e)));
            ok = false;
        }
        sched_v7_free(e);
    }
    // Reference: lane B's registration under pressure without failures.
    std::vector<uint32_t> ref_depths;
    size_t ref_nodes = 0u;
    uint64_t ref_thinned = 0ull;
    {
        SchedEngine* e = make_engine(0u, 12u);
        if (!e) return false;
        const uint32_t sa = prefill(e, la, {8u, 15u, 16u, 17u, 24u, 32u});
        if (sa != SCHED_INVALID_SEQ) release(e, sa);
        empty_scan(e);
        const uint32_t sb = prefill(e, lb, {17u, 24u, 32u});
        if (sa == SCHED_INVALID_SEQ || sb == SCHED_INVALID_SEQ || sched_v7_fault_status(e) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 10b reference run\n");
            sched_v7_free(e);
            return false;
        }
        ref_depths = ckpt_depths(e, lb);
        ref_nodes = e->prefix_cache.nodes.size();
        ref_thinned = e->prefix_cache.total_thinned_kda_ckpts;
        sched_v7_free(e);
    }
    bool faulted = false, finished = false;
    for (unsigned k = 1u; k < 2000u && ok && !finished; k++) {
        SchedEngine* e = make_engine(0u, 12u);
        if (!e) return false;
        const uint32_t sa = prefill(e, la, {8u, 15u, 16u, 17u, 24u, 32u});
        if (sa == SCHED_INVALID_SEQ) { sched_v7_free(e); return false; }
        release(e, sa);
        empty_scan(e);
        bool threw = false;
        uint32_t sb = SCHED_INVALID_SEQ;
        g_fail_alloc_in = k;
        try {
            sb = prefill(e, lb, {17u, 24u, 32u});
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        const bool fired = (g_fail_alloc_in == 0u);
        g_fail_alloc_in = 0u;
        finished = !fired;
        const bool fault = sched_v7_fault_status(e) != SCHED_OK;
        faulted |= fault && !threw;
        const bool same = sb != SCHED_INVALID_SEQ && ckpt_depths(e, lb) == ref_depths &&
                          e->prefix_cache.nodes.size() == ref_nodes &&
                          e->prefix_cache.total_thinned_kda_ckpts == ref_thinned;
        if (!threw && !fault && !same) {
            std::fprintf(stderr, "FAIL: Test 10b allocation %u changed the publication without a fault "
                         "(nodes %zu vs %zu, thinned %llu vs %llu)\n", k, e->prefix_cache.nodes.size(), ref_nodes,
                         (unsigned long long)e->prefix_cache.total_thinned_kda_ckpts,
                         (unsigned long long)ref_thinned);
            ok = false;
        }
        sched_v7_free(e);
    }
    if (ok && (!faulted || !finished)) {
        std::fprintf(stderr, "FAIL: Test 10b faulted=%d finished=%d\n", int(faulted), int(finished));
        ok = false;
    }
    if (ok) std::printf("  [PASS] Test 10b: a failed scan detaches nothing and faults; every injected failure in a "
                        "pressured registration threw, faulted or left the reference cache\n");
    return ok;
}

// Test 10c: fresh admission short of a KDA slot only (free list empty, KV pages ample) detaches a cache-owned
// checkpoint instead of evicting LRU leaves: lane A's 32 cached blocks all stay, its first interior checkpoint
// (block 8; gaps tie at 16, lowest node id) is thinned, and the 6 ranks end identical.
static bool test_fresh_admission_kda_only_reclaim() {
    using namespace branch_kda;
    std::printf("[Test 10c] Fresh admission short of KDA slots thins a checkpoint, keeps KV leaves (6 ranks)...\n");
    SchedEngine* engs[kNRanks] = {};
    bool ok = true;
    const std::vector<uint32_t> la = lane_tokens(0u);
    std::vector<uint32_t> fresh(300u);
    for (uint32_t i = 0u; i < fresh.size(); i++) fresh[i] = 500000u + i;
    for (uint32_t r = 0u; r < kNRanks && ok; r++) {
        engs[r] = make_engine(r, 12u);
        SchedEngine* e = engs[r];
        if (!e) { ok = false; break; }
        const uint32_t sa = prefill(e, la, {8u, 16u, 24u, 32u});
        if (sa == SCHED_INVALID_SEQ) { ok = false; break; }
        release(e, sa);
        const size_t nodes = e->prefix_cache.nodes.size();
        fill_kda_pool(e);
        uint32_t sf = SCHED_INVALID_SEQ;
        SchedPrefixMatch pm{};
        if (sched_v7_seq_create(e, fresh.data(), uint32_t(fresh.size()), 4u, 9ull, 1u, &sf, &pm) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 10c fresh create rejected (rank %u)\n", r);
            ok = false;
            break;
        }
        if (e->prefix_cache.nodes.size() != nodes || ckpt_depths(e, la) != std::vector<uint32_t>{16u, 24u, 32u} ||
            e->prefix_cache.total_thinned_kda_ckpts != 1ull) {
            std::fprintf(stderr, "FAIL: Test 10c rank %u: %zu of %zu cached blocks left, %llu thinned\n", r,
                         e->prefix_cache.nodes.size(), nodes,
                         (unsigned long long)e->prefix_cache.total_thinned_kda_ckpts);
            ok = false;
        }
    }
    if (ok && !same_state(engs)) {
        std::fprintf(stderr, "FAIL: Test 10c ranks diverged\n");
        ok = false;
    }
    for (uint32_t r = 0u; r < kNRanks; r++) {
        if (engs[r]) sched_v7_free(engs[r]);
    }
    if (ok) std::printf("  [PASS] Test 10c: 32/32 blocks kept, checkpoint 8 thinned, 6 ranks identical\n");
    return ok;
}

// Test 10d: release is atomic per rank. With the k-th host allocation failing, for every k until one passes:
// SCHED_OK means fully released; any other result changed nothing (the sequence, its pages, root and pins and the
// pool counts are as before, no fault is set) and a retry then releases it.
static bool test_release_atomic() {
    using namespace branch_kda;
    std::printf("[Test 10d] Release is atomic or faults, under host allocation failures...\n");
    const std::vector<uint32_t> la = lane_tokens(0u);
    bool ok = true, finished = false, failed_once = false;
    for (unsigned k = 1u; k < 256u && ok && !finished; k++) {
        SchedEngine* e = make_engine(0u, 16u);
        if (!e) return false;
        // Unpublished, so every one of its 33 pages is retired (not kept by the cache) on release.
        uint32_t sa = SCHED_INVALID_SEQ;
        if (sched_v7_seq_create(e, la.data(), uint32_t(la.size()), 4u, 1ull, 0u, &sa, nullptr) != SCHED_OK ||
            sched_v7_seq_disable_prefix_publish(e, sa) != SCHED_OK ||
            !prefill_rest(e, sa, uint32_t(la.size()), 0u, {})) {
            sched_v7_free(e);
            return false;
        }
        // Leave the retirement queues without spare room so retiring allocates.
        std::deque<kimi::sched::RetiredKvPage>().swap(e->kv_pool.retired);
        std::deque<kimi::sched::RetiredKdaSlot>().swap(e->kda_pool.retired);
        const auto before = e->seqs[sa];
        const uint32_t kv_used = e->kv_pool.used_pages, kda_used = e->kda_pool.used_slots;
        g_fail_alloc_in = k;
        SchedStatus st = SCHED_OK;
        bool threw = false;
        try {
            st = sched_v7_seq_release(e, sa, 0);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        const bool fired = (g_fail_alloc_in == 0u);
        g_fail_alloc_in = 0u;
        finished = !fired;
        const auto& after = e->seqs[sa];
        if (threw) {
            std::fprintf(stderr, "FAIL: Test 10d allocation %u escaped sched_v7_seq_release\n", k);
            ok = false;
        } else if (st == SCHED_OK) {
            if (after.state != SCHED_SEQ_RETIRED || sched_v7_fault_status(e) != SCHED_OK) {
                std::fprintf(stderr, "FAIL: Test 10d allocation %u: OK but not retired / faulted\n", k);
                ok = false;
            }
        } else {
            failed_once = true;
            const bool unchanged = after.state == before.state && after.kv_pages == before.kv_pages &&
                                   after.kda_root_slot == before.kda_root_slot &&
                                   after.pinned_prefix_nodes == before.pinned_prefix_nodes &&
                                   e->kv_pool.used_pages == kv_used && e->kda_pool.used_slots == kda_used;
            if (!unchanged || sched_v7_fault_status(e) != SCHED_OK ||
                e->kv_pool.retired.size() != 0u || e->kda_pool.retired.size() != 0u) {
                std::fprintf(stderr, "FAIL: Test 10d allocation %u: release failed (st=%d) but changed state\n", k,
                             int(st));
                ok = false;
            } else if (sched_v7_seq_release(e, sa, 0) != SCHED_OK || e->seqs[sa].state != SCHED_SEQ_RETIRED) {
                std::fprintf(stderr, "FAIL: Test 10d allocation %u: the retry did not release\n", k);
                ok = false;
            }
        }
        sched_v7_free(e);
    }
    if (ok && (!finished || !failed_once)) {
        std::fprintf(stderr, "FAIL: Test 10d finished=%d failed_once=%d\n", int(finished), int(failed_once));
        ok = false;
    }
    if (ok) std::printf("  [PASS] Test 10d: every failure left the sequence and pools intact; the retry released\n");
    return ok;
}

// Test 10e: after sched_v7_reserve_prompt_tokens, creating a sequence for that prompt allocates nothing (the engine
// reserves before its acquire vote and creates after it). Without the reservation the same creation allocates.
static bool test_prompt_reservation_create_allocates_nothing() {
    using namespace branch_kda;
    std::printf("[Test 10e] Reserved prompt storage: sequence creation allocates nothing...\n");
    bool ok = true;
    std::vector<uint32_t> prompt(5000u);
    for (uint32_t i = 0u; i < prompt.size(); i++) prompt[i] = 600000u + i;
    for (uint32_t reserved = 0u; reserved < 2u; reserved++) {
        SchedEngine* e = make_engine(0u, 8u);
        if (!e) return false;
        if (reserved && sched_v7_reserve_prompt_tokens(e, uint32_t(prompt.size())) != SCHED_OK) ok = false;
        uint32_t sid = SCHED_INVALID_SEQ;
        SchedStatus st = SCHED_OK;
        bool threw = false;
        g_fail_alloc_in = 1u;
        try {
            st = sched_v7_seq_create(e, prompt.data(), uint32_t(prompt.size()), 4u, 1ull, 1u, &sid, nullptr);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        const bool fired = (g_fail_alloc_in == 0u);
        g_fail_alloc_in = 0u;
        if (reserved ? (fired || threw || st != SCHED_OK || e->seqs[sid].tokens.size() != prompt.size() ||
                        !std::equal(prompt.begin(), prompt.end(), e->seqs[sid].tokens.begin()))
                     : !fired) {
            std::fprintf(stderr, "FAIL: Test 10e reserved=%u fired=%d threw=%d st=%d\n", reserved, int(fired),
                         int(threw), int(st));
            ok = false;
        }
        sched_v7_free(e);
    }
    // A slot that already has room (a released 5000-token sequence) needs no staging: reserving allocates nothing.
    {
        SchedEngine* e = make_engine(0u, 8u);
        if (!e) return false;
        uint32_t sid = SCHED_INVALID_SEQ;
        if (sched_v7_seq_create(e, prompt.data(), uint32_t(prompt.size()), 4u, 1ull, 0u, &sid, nullptr) != SCHED_OK) {
            ok = false;
        } else {
            release(e, sid);
            g_fail_alloc_in = 1u;
            const SchedStatus rs = sched_v7_reserve_prompt_tokens(e, uint32_t(prompt.size()));
            const bool fired = (g_fail_alloc_in == 0u);
            g_fail_alloc_in = 0u;
            if (rs != SCHED_OK || fired || e->prompt_stage.capacity() != 0u) {
                std::fprintf(stderr, "FAIL: Test 10e staged although the slot had room (st=%d fired=%d)\n", int(rs),
                             int(fired));
                ok = false;
            }
        }
        sched_v7_free(e);
    }
    if (ok) std::printf("  [PASS] Test 10e: 0 allocations with the reservation, >= 1 without, no staging when the "
                        "slot has room\n");
    return ok;
}

// Test 10f: a reservation rejected for want of a KDA slot after admission evicted cache leaves leaves the six ranks
// identical. A live sequence whose root is also its cached block-16 checkpoint needs a copy-on-write slot for its
// next decode row; the KDA pool is full and the only unpinned leaves are KV-only, so admission evicts them all and
// still fails. The evictions persist (the engine accepts that because they are the same on every rank); the
// sequence itself is unchanged.
static bool test_rejected_reservation_lockstep() {
    using namespace branch_kda;
    std::printf("[Test 10f] Rejected reservation after evictions leaves 6 ranks identical...\n");
    SchedEngine* engs[kNRanks] = {};
    bool ok = true;
    const std::vector<uint32_t> la = lane_tokens(0u);
    const std::vector<uint32_t> a16(la.begin(), la.begin() + 16u * SCHED_PAGE_TOKENS);
    uint32_t sid[kNRanks] = {};
    for (uint32_t r = 0u; r < kNRanks && ok; r++) {
        engs[r] = make_engine(r, 12u);
        SchedEngine* e = engs[r];
        if (!e) { ok = false; break; }
        sid[r] = prefill(e, a16, {8u});
        if (sid[r] == SCHED_INVALID_SEQ) { ok = false; break; }
        const uint32_t root = e->seqs[sid[r]].kda_root_slot;
        if (root == SCHED_INVALID_SLOT || !e->kda_pool.in_prefix_cache[root]) {
            std::fprintf(stderr, "FAIL: Test 10f root is not shared with the cache (rank %u)\n", r);
            ok = false;
            break;
        }
        for (uint32_t i = 0u; i < 3u; i++) add_node(e, 0ull, false);  // unpinned KV-only leaves
        fill_kda_pool(e);
        const auto before = e->seqs[sid[r]];
        const size_t nodes = e->prefix_cache.nodes.size();
        const uint32_t kv_used = e->kv_pool.used_pages;
        uint32_t ks = SCHED_INVALID_SLOT, need = 0u;
        const SchedStatus st = sched_v7_c1_prepare_step(e, sid[r], before.committed_pos + 1u, 0u, 1u, &ks, &need, 0);
        const auto& after = e->seqs[sid[r]];
        if (st != SCHED_ERR_ADMISSION || e->prefix_cache.nodes.size() != nodes - 3u ||
            after.committed_pos != before.committed_pos || after.kv_pages != before.kv_pages ||
            after.kda_root_slot != root || e->kv_pool.used_pages != kv_used ||
            sched_v7_fault_status(e) != SCHED_OK) {
            std::fprintf(stderr, "FAIL: Test 10f rank %u: st=%d nodes %zu (was %zu) kv %u (was %u)\n", r, int(st),
                         e->prefix_cache.nodes.size(), nodes, e->kv_pool.used_pages, kv_used);
            ok = false;
        }
    }
    for (uint32_t r = 1u; r < kNRanks && ok; r++) {
        std::vector<uint64_t> n0, nr;
        for (const auto& kv : engs[0]->prefix_cache.nodes) n0.push_back(kv.first);
        for (const auto& kv : engs[r]->prefix_cache.nodes) nr.push_back(kv.first);
        std::sort(n0.begin(), n0.end());
        std::sort(nr.begin(), nr.end());
        if (n0 != nr || engs[r]->kv_pool.owner_free != engs[0]->kv_pool.owner_free ||
            engs[r]->kv_pool.repl_free != engs[0]->kv_pool.repl_free) {
            std::fprintf(stderr, "FAIL: Test 10f rank %u differs from rank 0\n", r);
            ok = false;
        }
    }
    if (ok && !same_state(engs)) {
        std::fprintf(stderr, "FAIL: Test 10f ranks diverged\n");
        ok = false;
    }
    for (uint32_t r = 0u; r < kNRanks; r++) {
        if (engs[r]) sched_v7_free(engs[r]);
    }
    if (ok) std::printf("  [PASS] Test 10f: ADMISSION on 6 ranks, 3 leaves evicted on each, pools and cache identical, "
                        "sequence unchanged\n");
    return ok;
}

// Test 10g: republishing a tip that already has a checkpoint detaches nothing. 7 KDA slots allow 3 prefix
// checkpoints; three 256-token prompts Q, P, R (in that order) fill them. P sent again matches nothing (a
// page-aligned prompt leaves its last block to execute), recomputes block 0 and registers it onto P's checkpointed
// node: the cache must still hold all three checkpoints (the oldest one, Q's, used to be detached for a checkpoint
// that was then not stored), and the 6 ranks end identical.
static bool test_republish_checkpointed_tip() {
    using namespace branch_kda;
    std::printf("[Test 10g] Republishing a checkpointed 256-token prompt in a full cache detaches nothing...\n");
    auto prompt = [](uint32_t which) {
        std::vector<uint32_t> t(SCHED_PAGE_TOKENS);
        for (uint32_t i = 0u; i < t.size(); i++) t[i] = 700000u + which * 1000u + i;
        return t;
    };
    const std::vector<uint32_t> q = prompt(0u), p = prompt(1u), rr = prompt(2u);
    auto root_ckpt = [](const SchedEngine* e, const std::vector<uint32_t>& toks) {
        for (const auto& kv : e->prefix_cache.nodes) {
            const kimi::sched::PrefixNode* nd = kv.second.get();
            if (nd->parent_id == 0ull &&
                std::memcmp(nd->tokens, toks.data(), SCHED_PAGE_TOKENS * sizeof(uint32_t)) == 0) {
                return has_ckpt(nd);
            }
        }
        return false;
    };
    SchedEngine* engs[kNRanks] = {};
    bool ok = true;
    for (uint32_t r = 0u; r < kNRanks && ok; r++) {
        engs[r] = make_engine(r, 7u);
        SchedEngine* e = engs[r];
        if (!e) { ok = false; break; }
        for (const auto* toks : {&q, &p, &rr}) {
            const uint32_t sid = prefill(e, *toks, {});
            if (sid == SCHED_INVALID_SEQ) { ok = false; break; }
            release(e, sid);
        }
        if (!ok || !root_ckpt(e, q) || !root_ckpt(e, p) || !root_ckpt(e, rr)) {
            std::fprintf(stderr, "FAIL: Test 10g setup did not leave three checkpoints (rank %u)\n", r);
            ok = false;
            break;
        }
        SchedPrefixMatch pm{};
        const uint32_t sid = prefill(e, p, {}, &pm);
        if (sid == SCHED_INVALID_SEQ || pm.matched_blocks != 0u || e->seqs[sid].prefix_cached_blocks != 1u) {
            std::fprintf(stderr, "FAIL: Test 10g replay of P (rank %u)\n", r);
            ok = false;
            break;
        }
        release(e, sid);
        SchedMemUsage u{};
        sched_v7_get_mem_usage(e, &u);
        if (!root_ckpt(e, q) || !root_ckpt(e, p) || !root_ckpt(e, rr) || u.kda_slots_used != 3u ||
            e->prefix_cache.total_thinned_kda_ckpts != 0ull) {
            std::fprintf(stderr, "FAIL: Test 10g rank %u: Q %d P %d R %d, %u KDA slots used\n", r,
                         int(root_ckpt(e, q)), int(root_ckpt(e, p)), int(root_ckpt(e, rr)), u.kda_slots_used);
            ok = false;
        }
    }
    if (ok && !same_state(engs)) {
        std::fprintf(stderr, "FAIL: Test 10g ranks diverged\n");
        ok = false;
    }
    for (uint32_t r = 0u; r < kNRanks; r++) {
        if (engs[r]) sched_v7_free(engs[r]);
    }
    if (ok) std::printf("  [PASS] Test 10g: Q, P and R keep their checkpoints after P is sent again, 6 ranks equal\n");
    return ok;
}

#if KIMI_PARTIAL_TIP_CACHE
namespace {
bool tip_kv_rows(SchedEngine* e, const BatchedStepDescriptor& batch, const BatchActs& acts) {
    const auto& first = batch.rows[0];
    const uint32_t n = batch.num_rows;
    uint32_t local = 0;
    if (!sched_page_decode_local(first.kv_phys_page, first.abs_pos / SCHED_PAGE_TOKENS, e->cfg.rank,
                                 e->cfg.world_size, true, &local)) return true;
    uint32_t rows[SCHED_MAX_BATCH_ROWS], pages[SCHED_MAX_BATCH_ROWS], offs[SCHED_MAX_BATCH_ROWS];
    for (uint32_t r = 0; r < n; ++r) {
        rows[r] = r;
        pages[r] = batch.rows[r].kv_phys_page;
        offs[r] = batch.rows[r].kv_page_off;
        if (pages[r] != first.kv_phys_page || offs[r] != first.kv_page_off + r) return false;
    }
    for (uint32_t l = 0; l < e->cfg.num_mla_layers; ++l) {
        if (sched_v7_launch_batched_mla_kv_write(e, l, acts.d_mla_kv, rows, pages, offs, n, nullptr) != SCHED_OK)
            return false;
        const size_t page_layer = size_t(local) * e->cfg.num_mla_layers + l;
        const size_t row = page_layer * SCHED_PAGE_TOKENS + first.kv_page_off;
        const size_t width = CTX_V6_DSA_DIM * sizeof(__nv_bfloat16);
        if (cudaMemcpy2DAsync(e->d_dsa_kv_slab + row * CTX_V6_DSA_DIM, width, acts.d_q + l,
                              KIMI_KDA_OUT_TP6 * sizeof(__nv_bfloat16), width, n,
                              cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess) return false;
        // A nonzero sentinel per layer travels with the page even when a follow-up only appends.
        if (first.kv_page_off == 0 &&
            cudaMemsetAsync(e->d_kv_page_bounds + page_layer, l + 1u, sizeof(CtxV6PageBounds), nullptr) != cudaSuccess)
            return false;
    }
    return true;
}

bool tip_prefill(SchedEngine* e, uint32_t sid, BatchActs& acts, const SyntheticKdaLayerWeights& w, bool publish,
                 const __nv_bfloat16** last_output = nullptr) {
    while (e->seqs[sid].state == SCHED_SEQ_PREFILL) {
        BatchedStepDescriptor b{};
        if (sched_v7_build_batch(e, nullptr, nullptr, nullptr, 64, 0.7f, &b, nullptr) != SCHED_OK ||
            b.num_seqs != 1 || !b.num_rows) return false;
        acts.fill_for_batch(b);
        if (sched_v7_launch_batched_kda_layer(e, &b, 0, acts.d_q, acts.d_k, acts.d_v, acts.d_g, acts.d_fb,
                acts.d_b, w.d_conv_q, w.d_conv_k, w.d_conv_v, w.d_dt_bias, w.d_a_log, w.d_o_norm,
                acts.d_out, nullptr) != SCHED_OK || !tip_kv_rows(e, b, acts)) return false;
        SchedSeqCommitReq cm{};
        cm.seq_id = sid;
        cm.accepted_count = b.num_rows;
        cm.winning_kda_slot = b.rows[b.num_rows - 1u].kda_out_slot;
        for (uint32_t r = 0; r < b.num_rows; ++r) {
            cm.accepted_rows[r] = r;
            cm.accepted_tokens[r] = b.rows[r].token_id;
        }
        if (sched_v7_commit_batch(e, &b, &cm, 1, publish, nullptr) != SCHED_OK ||
            cudaDeviceSynchronize() != cudaSuccess) return false;
        sched_v7_reclaim_retired_slots(e, b.step_epoch);
        if (last_output) *last_output = acts.d_out + size_t(b.num_rows - 1u) * KIMI_KDA_OUT_TP6;
    }
    return true;
}

std::vector<uint8_t> tip_snapshot(SchedEngine* e, uint32_t sid) {
    const auto& s = e->seqs[sid];
    std::vector<uint8_t> bytes;
    auto append = [&](const void* src, size_t n) {
        auto part = read_device_bytes(src, n);
        bytes.insert(bytes.end(), part.begin(), part.end());
    };
    append(e->d_kda_state_slab + size_t(s.kda_root_slot) * SCHED_KDA_STATE_FLOATS, SCHED_KDA_STATE_FLOATS * 4u);
    append(e->d_kda_conv_slab + size_t(s.kda_root_slot) * SCHED_KDA_CONV_ELEMS, SCHED_KDA_CONV_ELEMS * 2u);
    const auto* mla = e->d_mla_kv_slab_fp8 ? e->d_mla_kv_slab_fp8 : reinterpret_cast<uint8_t*>(e->d_mla_kv_slab);
    const size_t mla_width = e->d_mla_kv_slab_fp8 ? SCHED_KV_FP8_MLA_BYTES : CTX_V6_MLA_DIM * 2u;
    for (uint32_t lp = 0; lp * SCHED_PAGE_TOKENS < s.committed_pos; ++lp) {
        uint32_t local = 0;
        if (!sched_page_decode_local(s.kv_pages[lp], lp, e->cfg.rank, e->cfg.world_size, true, &local)) continue;
        const size_t n = std::min<uint32_t>(SCHED_PAGE_TOKENS, s.committed_pos - lp * SCHED_PAGE_TOKENS);
        for (uint32_t l = 0; l < e->cfg.num_mla_layers; ++l) {
            const size_t idx = size_t(local) * e->cfg.num_mla_layers + l;
            append(mla + idx * SCHED_PAGE_TOKENS * mla_width, n * mla_width);
            append(e->d_dsa_kv_slab + idx * SCHED_PAGE_TOKENS * CTX_V6_DSA_DIM, n * CTX_V6_DSA_DIM * 2u);
            append(e->d_kv_page_bounds + idx, sizeof(CtxV6PageBounds));
        }
    }
    return bytes;
}

bool tip_shape(uint32_t base, uint32_t tail, uint32_t len, uint32_t mode, BatchActs& acts,
               const SyntheticKdaLayerWeights& w, bool timing) {
    const uint32_t prior = base + tail;
    // A long acquire at logical page zero must transfer the replica when its shard owner is full.
    const bool transfer = base == 0 && len > 8u * SCHED_PAGE_TOKENS;
    std::vector<uint32_t> tokens(len);
    for (uint32_t i = 0; i < len; ++i) tokens[i] = splitmix64(i) % 50000u;
    std::vector<uint8_t> reference;
    std::array<double, 15> samples[2]{};
    for (int tips = 0; tips <= 1; ++tips) {
        auto cfg = sched_v7_default_config(mode);
        cfg.rank = (base / SCHED_PAGE_TOKENS) % cfg.world_size;
        cfg.kv_phys_pages = 96;
        cfg.repl_kv_pages = 8;
        cfg.kda_slab_slots = 24;
        cfg.max_seq_pages = 16;
        cfg.num_kda_layers = 1;
        cfg.resident_weights_bytes = 0;
        SchedEngine* e = nullptr;
        if (sched_v7_init(&cfg, &e) != SCHED_OK) return false;
        std::unique_ptr<SchedEngine, decltype(&sched_v7_free)> owner(e, sched_v7_free);
        if (sched_v7_set_lockstep_reclaim(e, 1u) != SCHED_OK) return false;
        uint32_t sid = SCHED_INVALID_SEQ;
        SchedPrefixMatch pm{};
        uint32_t source = SCHED_INVALID_SLOT;
        for (int run = -3; run < (timing ? 15 : -2); ++run) {
            if (run == -3 || (tips && transfer)) {
                if (sched_v7_seq_create(e, tokens.data(), prior, 8, 1, 1, &sid, &pm) != SCHED_OK ||
                    !tip_prefill(e, sid, acts, w, true)) return false;
                source = e->seqs[sid].kv_pages.back();
                if ((tips ? sched_v7_seq_release_with_tip(e, sid, nullptr) : sched_v7_seq_release(e, sid, nullptr))
                    != SCHED_OK) return false;
                sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
            }
            std::vector<uint32_t> held;
            if (transfer && tips) {
                while (e->kv_pool.free_count_for_owner(0)) held.push_back(e->kv_pool.alloc_page_for_owner(0, true));
            }
            const auto start = std::chrono::steady_clock::now();
            if (sched_v7_seq_create(e, tokens.data(), len, 8, 1, 1, &sid, &pm) != SCHED_OK ||
                pm.matched_tokens != (tips ? prior : base) ||
                (tips && (e->seqs[sid].kv_pages.back() == source) != transfer)) return false;
            for (auto page : held) e->kv_pool.release_immediate(page);
            const __nv_bfloat16* last_output = nullptr;
            if (!tip_prefill(e, sid, acts, w, false, &last_output)) return false;
            if (run >= 0) samples[tips][run] =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            if (run == -3) {
                auto state = tip_snapshot(e, sid);
                auto output = read_device_bytes(last_output, KIMI_KDA_OUT_TP6 * sizeof(*last_output));
                state.insert(state.end(), output.begin(), output.end());
                if (!tips) reference = std::move(state);
                else if (state != reference) return false;
            }
            if (sched_v7_seq_release(e, sid, nullptr) != SCHED_OK) return false;
            sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
        }
    }
    if (timing) {
        for (auto& arm : samples) std::sort(arm.begin(), arm.end());
        std::printf("[partial-tip] base=%u tail=%u prompt=%u transfer=%u kv=%s replay_us=%.1f tip_us=%.1f byte_diff=0\n",
                    base, tail, len, unsigned(transfer), mode == SCHED_KV_BF16_EXACT ? "bf16" : "fp8",
                    samples[0][7], samples[1][7]);
    }
    return true;
}

bool test_partial_tip_gpu(bool timing) {
    BatchActs acts;
    SyntheticKdaLayerWeights w;
    acts.init();
    w.init(731);
    bool ok = true;
    struct Shape { uint32_t base, tail, len; };
    const Shape shapes[] = {
        {0, 1, 4}, {256, 127, 386}, {2048, 255, 2306},
#if KIMI_REPL_HEAD_DEMOTE
        {0, 255, 2050},
#endif
    };
    for (auto mode : {SCHED_KV_BF16_EXACT, SCHED_KV_FP8_MLA_BF16_DSA}) {
        for (auto shape : shapes) {
            if (!tip_shape(shape.base, shape.tail, shape.len, mode, acts, w, timing)) {
                std::fprintf(stderr, "[partial-tip] FAILED base=%u tail=%u kv=%u\n", shape.base, shape.tail,
                             unsigned(mode));
                ok = false;
                break;
            }
        }
    }
    w.free();
    acts.free();
    return ok;
}
}  // namespace
#endif

#if KIMI_COALESCE_COLD_PREFIX
struct PrefixPairShape {
    uint32_t reusable, leader_tail, follower_tail;
    bool identical;
};

enum class PrefixPairMode { eager, coalesced, serial };

// In the first two modes both requests arrive before the first scheduler step. The eager run creates both
// sequences immediately. The coalesced run retries admission at chunk boundaries.
static bool run_prefix_pair(PrefixPairShape shape, PrefixPairMode mode, BatchActs& acts,
                            SyntheticKdaLayerWeights& weights, double& elapsed,
                            std::array<SeqGpuSnapshot, 2>* snapshots) {
    const uint32_t shared = shape.reusable;
    auto cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.world_size = cfg.num_mla_layers = cfg.num_kda_layers = 1u;
    cfg.max_seqs = 2u;
    cfg.max_seq_pages = (shared + std::max(shape.leader_tail, shape.follower_tail)) / SCHED_PAGE_TOKENS + 2u;
    cfg.kv_phys_pages = 2u * cfg.max_seq_pages;
    cfg.kda_slab_slots = 64u;
    SchedEngine* eng = nullptr;
    if (sched_v7_init(&cfg, &eng) != SCHED_OK) return false;
    std::unique_ptr<SchedEngine, decltype(&sched_v7_free)> owner(eng, sched_v7_free);
    std::vector<uint32_t> leader(shared + shape.leader_tail), follower;
    for (uint32_t i = 0; i < leader.size(); ++i) leader[i] = uint32_t(splitmix64(i) % 40000u);
    follower = leader;
    follower.resize(shared + shape.follower_tail, 42u);
    if (!shape.identical) follower[shared] = 40001u;
    uint32_t ids[2] = {SCHED_INVALID_SEQ, SCHED_INVALID_SEQ};
    auto start = std::chrono::steady_clock::now();
    if (sched_v7_seq_create(eng, leader.data(), leader.size(), 1u, 1u, 1u, &ids[0], nullptr) != SCHED_OK)
        return false;
    bool waited = false;
    bool leader_released = false;
    uint32_t steps = 0u;
    for (; steps <= leader.size() + follower.size(); ++steps) {
        if (mode == PrefixPairMode::serial && !leader_released && eng->seqs[ids[0]].state == SCHED_SEQ_DECODE) {
            if (snapshots) (*snapshots)[0] = capture_seq_snapshot(eng, ids[0], 1u, 1u);
            if (sched_v7_seq_release(eng, ids[0], 0) != SCHED_OK || cudaDeviceSynchronize() != cudaSuccess)
                return false;
            sched_v7_reclaim_retired_slots(eng, sched_v7_current_epoch(eng));
            leader_released = true;
        }
        if (ids[1] == SCHED_INVALID_SEQ && (mode != PrefixPairMode::serial || leader_released)) {
            if (mode == PrefixPairMode::coalesced &&
                sched_v7_cold_prefix_producer(eng, follower.data(), follower.size()) != SCHED_INVALID_SEQ) {
                if (eng->seqs[ids[0]].state == SCHED_SEQ_DECODE) return false;
                waited = true;
            } else {
                SchedPrefixMatch pm{};
                if (sched_v7_seq_create(eng, follower.data(), follower.size(), 1u, 2u, 1u, &ids[1], &pm)
                    != SCHED_OK || pm.matched_tokens != (mode == PrefixPairMode::eager ? 0u : shared)) return false;
            }
        }
        if (ids[1] != SCHED_INVALID_SEQ && (leader_released || eng->seqs[ids[0]].state == SCHED_SEQ_DECODE) &&
            eng->seqs[ids[1]].state == SCHED_SEQ_DECODE) break;
        if (!run_prefix_batch(eng, acts, &weights, 1u, 1u, 1u)) return false;
    }
    elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    if (steps > leader.size() + follower.size() || waited != (mode == PrefixPairMode::coalesced && shared != 0u)) return false;
    if (snapshots) {
        for (unsigned i = leader_released ? 1u : 0u; i < 2; ++i) {
            (*snapshots)[i] = capture_seq_snapshot(eng, ids[i], 1u, 1u);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool test_cold_prefix_pairs(bool timing) {
    SyntheticKdaLayerWeights weights{};
    BatchActs acts{};
    weights.init(173u);
    acts.init();
    const PrefixPairShape shapes[] = {
        {0u, 257u, 257u, false}, {256u, 17u, 33u, false}, {256u, 256u, 256u, true},
        {1536u, 17u, 33u, false}, {4096u, 17u, 33u, false},
    };
    for (auto shape : shapes) {
        std::array<double, 15> eager{}, coalesced{}, serial_time{};
        for (int run = -3; run < (timing ? 15 : -2); ++run) {
            std::array<SeqGpuSnapshot, 2> old_state{}, new_state{}, serial{};
            double t0, t1, ts;
            if (!run_prefix_pair(shape, PrefixPairMode::serial, acts, weights, ts, run == -3 ? &serial : nullptr) ||
                !run_prefix_pair(shape, PrefixPairMode::eager, acts, weights, t0, run == -3 ? &old_state : nullptr) ||
                !run_prefix_pair(shape, PrefixPairMode::coalesced, acts, weights, t1, run == -3 ? &new_state : nullptr)) return false;
            if (run == -3) {
                for (const auto* pair : {&old_state, &new_state}) {
                    for (unsigned i = 0; i < 2; ++i) {
                        if ((*pair)[i].kda_state_bits != serial[i].kda_state_bits ||
                            (*pair)[i].kda_conv_bits != serial[i].kda_conv_bits ||
                            (*pair)[i].mla_kv_bits != serial[i].mla_kv_bits) return false;
                    }
                }
            }
            if (run >= 0) {
                eager[run] = t0;
                coalesced[run] = t1;
                serial_time[run] = ts;
            }
        }
        if (!timing) continue;
        std::sort(eager.begin(), eager.end());
        std::sort(coalesced.begin(), coalesced.end());
        std::sort(serial_time.begin(), serial_time.end());
        std::printf("[cold-prefix] prompts=%u,%u identical=%u skipped=%u eager_us=%.1f coalesced_us=%.1f "
                    "serial_us=%.1f state_diffs=0\n",
                    shape.reusable + shape.leader_tail, shape.reusable + shape.follower_tail,
                    unsigned(shape.identical), shape.reusable, eager[7], coalesced[7], serial_time[7]);
    }
    acts.free();
    weights.free();
    return true;
}
#endif

int main(int argc, char** argv) {
    // Focused runs of one switch's GPU test; without an option every built test runs below.
#if KIMI_REPL_HEAD_DEMOTE
    if (argc == 2 && std::strcmp(argv[1], "--head-demote") == 0) {
        bool skipped = false;
        return test_head_demotion() && kv64_run_case({"2M", 8192u, 1366u}, &skipped) && !skipped ? 0 : 1;
    }
#endif
#if KIMI_PARTIAL_TIP_CACHE
    if (argc == 2 && std::strcmp(argv[1], "--partial-tip") == 0) return test_partial_tip_gpu(true) ? 0 : 1;
#endif
#if KIMI_COALESCE_COLD_PREFIX
    if (argc == 2 && std::strcmp(argv[1], "--cold-prefix") == 0) return test_cold_prefix_pairs(true) ? 0 : 1;
#endif
    if (argc == 2 && std::strcmp(argv[1], "--kv-admission") == 0) {
        const bool ok = test_logged_branching_commit<64, true>();
        std::printf("64-row last-shard logged commit: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
#if KIMI_REPL_HEAD_DEMOTE
    if (!test_head_demotion()) return 1;
#endif
#if KIMI_PARTIAL_TIP_CACHE
    if (!test_partial_tip_gpu(false)) return 1;
#endif
    if (argc == 2 && std::strcmp(argv[1], "--near-tail-ckpt") == 0) return near_tail::test() ? 0 : 1;
    // --require-tail-pages: Test 6 must execute both pool sizes; a skip for lack of GPU memory fails.
    bool require_tail_pages = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--require-tail-pages") == 0) {
            require_tail_pages = true;
        } else {
            std::fprintf(stderr, "usage: %s [--require-tail-pages | --near-tail-ckpt]\n", argv[0]);
            return 2;
        }
    }

    if (!test_waterfill_regrouping()) { std::fprintf(stderr, "Waterfill regrouping failed\n"); return 1; }
    if (!test_waterfill()) { std::fprintf(stderr, "Waterfill allocation failed\n"); return 1; }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("Device 0: %s (sm_%d%d, %d SMs, %.1f GB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                double(prop.totalGlobalMem) / double(1ull << 30));

    if (!test_replicated_pages()) { std::fprintf(stderr, "Replicated page lifecycle failed\n"); return 1; }
    if (!test_wide_admission_rollback()) { std::fprintf(stderr, "Wide admission rollback failed\n"); return 1; }
    if (!test_logged_branching_commit<7>() || !test_logged_branching_commit<24>() ||
        !test_logged_branching_commit<32>() || !test_logged_branching_commit<48>() ||
        !test_logged_branching_commit<64>() || !test_logged_branching_commit<64, true>()) { std::fprintf(stderr, "Batched KDA log parity failed\n"); return 1; }
    if (!test_8_session_interleaved_equivalence()) return 1;
    if (!test_atomic_batch_commit_validation()) return 1;
    if (!test_prefix_tree_cache_exactness()) return 1;
#if KIMI_COALESCE_COLD_PREFIX
    if (!test_cold_prefix_pairs(false)) return 1;
#endif
    if (!near_tail::test()) return 1;
    if (!test_physical_slabs_and_retirement()) return 1;
    if (!test_admission_and_stress_soak()) return 1;
    if (!test_inplace_kda_splitv_and_fast_c1_commit()) return 1;
    if (!test_interior_kda_thinning_lockstep_128k()) return 1;
    if (!test_edv_taint_no_prefix_publish()) return 1;
    if (!test_multi_lane_kda_tip_retention()) return 1;
    if (!test_branch_kda_ckpt_under_pressure()) return 1;
    if (!test_branch_kda_ckpt_reclaim_order()) return 1;
    if (!test_branch_kda_ckpt_free_slot_paths()) return 1;
    if (!test_branch_kda_ckpt_fork_on_publish()) return 1;
    if (!test_branch_kda_ckpt_fork_unpinned_tier()) return 1;
    if (!test_kda_scan_alloc_failure()) return 1;
    if (!test_kda_reclaim_never_frees_fewer()) return 1;
    if (!test_reclaim_event_error_is_fault()) return 1;
    if (!test_kda_scan_failure_is_fault()) return 1;
    if (!test_fresh_admission_kda_only_reclaim()) return 1;
    if (!test_release_atomic()) return 1;
    if (!test_prompt_reservation_create_allocates_nothing()) return 1;
    if (!test_rejected_reservation_lockstep()) return 1;
    if (!test_republish_checkpointed_tip()) return 1;
    uint32_t kv64_skipped = 0u;
    if (!test_kv64_tail_pages(&kv64_skipped)) return 1;

    if (kv64_skipped != 0u) {
        if (require_tail_pages) {
            std::fprintf(stderr, "\nFAIL: 6 skipped %u of %u cases, but --require-tail-pages was given\n",
                         kv64_skipped, KV64_NUM_CASES);
            return 1;
        }
        std::printf("\n  [SKIP] 6: %u of %u cases skipped (insufficient free GPU memory)\n",
                    kv64_skipped, KV64_NUM_CASES);
        std::printf("ALL EXECUTED SCHED_V7 TESTS PASSED (Test 6 SKIPPED)\n");
        return 0;
    }
    std::printf("\nALL SCHED_V7 TESTS PASSED!\n");
    return 0;
}
