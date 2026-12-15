// test_prefill_v7.cu — Live GB10 (sm_121a) Parity + Performance Benchmark Suite for prefill_v7
// Tests all 6 Wave v7+ prefill kernels against real Kimi-K3.1-Pro-exlr8-k1p5 Layer 1 & Layer 3 weights:
//   1. dense_mxfp8_v7:  Swizzled 128x256, 128x128 & L1-Direct MXFP8 Dense Prefill GEMM
//   2. kda_wy_v7:       Sub-Block Shifted-Exponent WY Tensor-Core KDA Prefill (incl. g in [-5, 0]!)
//   3. dsa_tc_prefill_v7: 64x64 BF16 TC Causal DSA + Certified Lossless B_q=64 Page Pruning (0/2048 diff!)
//   4. flash_mla_unabsorbed_v7: 256-Key L2-Tiled Unabsorbed FlashMLA vs Layer 3 CPU FP32 & Absorbed MLA
//   5. shared_k2_prefill_v7: DEV-staged 2-CTA/SM bm=64 Shared MLP + Fused 64x160 BF16 TC Router
//   6. moe_prefill_v7: Zero-Host-Sync 4xC BM=32 Fused FC1 + L2 7x5k BM=128 Down & 1-Warp Scatter
//   7. DSA query-owner merge: per-owner rank-major Top-K merge == full all-gather merge (0-byte diff)
//   8. Replicated shared K2 + router: row-owner fold of all six TP shards == TP6 partials folded in rank order
//   9. Fused MoE Down finalize + ReduceScatter staging: 6-rank fold parity
//  10. One prefill pass with interior KDA checkpoints == consecutive passes (KDA, routed MoE, dense MXFP8);
//      not in the default set: `test_prefill_v7 <model_dir> 10` runs it alone
//  15. --turbo FP8 routed-MoE FC1 (KIMI_TURBO_PREFILL_FP8): error and timing on real layers, all six TP shards
//      (information only), plus reproducibility, row-locality and the exact fallback; not in the default set:
//      `test_prefill_v7 <model_dir> 15 [layer ...]` runs it alone (default layers 1 46 92)
//  16. --turbo dynamic experts per token in prefill (KIMI_TURBO_PREFILL_DYNK=1 builds only): filtered routes equal an
//      independent host filter through the v5 and v7 MoE dispatches, whole and split prompts; not in the default
//      set: `test_prefill_v7 <model_dir> 16` runs it alone
//  21. 192-row KDA WY slabs vs the 384-row schedule, and a whole 4096-row layer through the production bridge on a
//      six-rank single-GPU mesh with the KDA half overlap (KIMI_PREFILL_KDA_L2=1 builds only): `test_prefill_v7 <model_dir> 21`
//  24. DSA global threshold replay of the serving bridge's stage one over six simulated ranks, weight-free
//      (KIMI_DSA_GLOBAL_THRESHOLD=1 builds only): `test_prefill_v7 24`
//  26. Exact prefill DSA dispatch, six-rank attention replay without model files: test_prefill_v7 26
#include "dense_mxfp8_v7.cuh"
#include "kda_wy_v7.cuh"
#include "dsa_tc_prefill_v7.cuh"
#include "flash_mla_unabsorbed_v7.cuh"
#include "shared_k2_prefill_v7.cuh"
#include "moe_prefill_v7.cuh"
#include "test_moe_ab.cuh"
#include "../src/prefill_moe_dispatch.cuh"
#include "../include/kimi_postwht_pack.cuh"
#if KIMI_PREFILL_KDA_L2 || KIMI_DSA_GLOBAL_THRESHOLD || KIMI_PREFILL_DSA_THRESH
#include "../src/kimi_prefill_v7_bridge.h"
#endif

#include "../include/kimi_kernels.cuh"
#include "../include/kimi_loader.h"
#include "../comm/kimi_comm_v5.h"
#include "../kernels/kda_mla_v5.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#define CHECK_CUDA(expr) do {                                                                 \
    cudaError_t _err = (expr);                                                                \
    if (_err != cudaSuccess) {                                                                \
        fprintf(stderr, "CUDA ERROR %s:%d: %s (%s)\n", __FILE__, __LINE__,                    \
                #expr, cudaGetErrorString(_err));                                             \
        std::exit(1);                                                                         \
    }                                                                                         \
} while (0)


namespace {

template <typename Fn>
static float bench_ms(cudaStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; i++) fn();
    CHECK_CUDA(cudaStreamSynchronize(stream));
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    CHECK_CUDA(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; i++) fn();
    CHECK_CUDA(cudaEventRecord(e1, stream));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    return ms / float(iters);
}

struct ErrStats {
    double max_abs  = 0.0;
    double rel_l2   = 0.0;
    uint64_t nonfin = 0ull;
};

static ErrStats compare_bf16(const __nv_bfloat16* ref, const __nv_bfloat16* got, size_t n) {
    ErrStats st;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        float a = __bfloat162float(ref[i]);
        float b = __bfloat162float(got[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) { st.nonfin++; continue; }
        double d = double(b) - double(a);
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        num += d * d;
        den += double(a) * double(a);
    }
    st.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return st;
}

static ErrStats compare_f32(const float* ref, const float* got, size_t n) {
    ErrStats st;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        float a = ref[i], b = got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) { st.nonfin++; continue; }
        double d = double(b) - double(a);
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        num += d * d;
        den += double(a) * double(a);
    }
    st.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return st;
}

static void fill_rand_bf16(std::vector<__nv_bfloat16>& v, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
}

struct DenseMxfp8TestShape {
    const char* name;
    const uint8_t* w_l1;
    const uint8_t* ws_rm;
    uint32_t N;
    uint32_t K;
};

// 1b. Zero-Repack L1-Direct Bit-Exact (bitdiff == 0) Parity:
//     Fused QKV-G (M=128 & M=320) + Non-128-Aligned / Small-K Edge Shapes!
static bool test_dense_mxfp8_l1_direct_edges_v7(const kimi::LoadedLayer& l1, const kimi::LoadedLayer& l3, cudaStream_t stream) {
    bool ok = true;
    // Fused QKV-G [8192x7168]: l1_direct_qkvg vs repacked 128x256_qkvg
    kimi_v7::Mxfp8WeightV7 wv7_qkvg{};
    CHECK_CUDA(wv7_qkvg.alloc(8192u, 7168u) ? cudaSuccess : cudaErrorUnknown);
    CHECK_CUDA(kimi_v7::launch_repack_mxfp8_v7(l1.w_qkvg, l1.s_qkvg, wv7_qkvg, stream) ? cudaSuccess : cudaErrorUnknown);
    uint8_t *d_wq = nullptr, *d_sq = nullptr;
    CHECK_CUDA(cudaMalloc(&d_wq, 8192ull * 7168ull));
    CHECK_CUDA(cudaMalloc(&d_sq, 8192ull * (7168ull / 32ull)));
    CHECK_CUDA(cudaMemcpy(d_wq, l1.w_qkvg, 8192ull * 7168ull, cudaMemcpyDefault));
    CHECK_CUDA(cudaMemcpy(d_sq, l1.s_qkvg, 8192ull * (7168ull / 32ull), cudaMemcpyDefault));

    const uint32_t qkvg_ms[2] = {128u, 320u};
    for (uint32_t M : qkvg_ms) {
        std::vector<__nv_bfloat16> h_x(size_t(M) * 7168u);
        fill_rand_bf16(h_x, 1201u + M, 0.5f);
        __nv_bfloat16 *d_x = nullptr, *d_ref4[4] = {}, *d_dir4[4] = {};
        uint8_t *d_xq = nullptr, *d_xs = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, size_t(M) * 7168u * 2u));
        CHECK_CUDA(cudaMalloc(&d_xq, size_t(M) * 7168u));
        CHECK_CUDA(cudaMalloc(&d_xs, size_t(M) * 224u));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), size_t(M) * 7168u * 2u, cudaMemcpyHostToDevice));
        for (int k = 0; k < 4; k++) {
            CHECK_CUDA(cudaMalloc(&d_ref4[k], size_t(M) * 2048u * 2u));
            CHECK_CUDA(cudaMalloc(&d_dir4[k], size_t(M) * 2048u * 2u));
        }
        kimi::launch_act_quant_bf16_to_mxfp8(d_x, d_xq, d_xs, M, 7168u, nullptr, stream);
        bool ok_r = kimi_v7::launch_dense_mxfp8_prefill_128x256_qkvg(
            d_xq, d_xs, wv7_qkvg, d_ref4[0], d_ref4[1], d_ref4[2], d_ref4[3], M, stream);
        bool ok_d = kimi_v7::launch_dense_mxfp8_l1_direct_qkvg_v7(
            d_xq, d_xs, d_wq, d_sq, d_dir4[0], d_dir4[1], d_dir4[2], d_dir4[3], M, 7168u, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        uint64_t bd_qkvg = 0ull;
        std::vector<__nv_bfloat16> hr(size_t(M) * 2048u), hd(size_t(M) * 2048u);
        for (int k = 0; k < 4; k++) {
            CHECK_CUDA(cudaMemcpy(hr.data(), d_ref4[k], hr.size() * 2u, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hd.data(), d_dir4[k], hd.size() * 2u, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < hr.size(); i++) {
                if (memcmp(&hr[i], &hd[i], 2) != 0) bd_qkvg++;
            }
            cudaFree(d_ref4[k]); cudaFree(d_dir4[k]);
        }
        printf("  [L1-Direct QKV-G M=%3u] ok=(%d,%d) bitdiff=%llu (EXACT 0!)\n",
               M, ok_r ? 1 : 0, ok_d ? 1 : 0, (unsigned long long)bd_qkvg);
        if (!ok_r || !ok_d || bd_qkvg != 0ull) {
            fprintf(stderr, "  [FAIL] L1-Direct QKV-G bit-exact parity failed!\n");
            ok = false;
        }
        cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xs);
    }
    cudaFree(d_wq); cudaFree(d_sq);
    wv7_qkvg.free();

    // Edge shapes: non-128-aligned N & non-16-P / small-K matrices
    DenseMxfp8TestShape edge_shapes[7] = {
        {"L1 w_b       [  16x7168]", l1.w_b,         l1.s_b,         16u,           7168u},
        {"L3 w_idx_w   [  32x7168]", l3.w_idx_w,     l3.s_idx_w,     32u,           7168u},
        {"L3 w_kva     [ 576x7168]", l3.w_kva,       l3.s_kva,       576u,          7168u},
        {"L1 w_down    [ 608x7168]", l1.w_down_proj, l1.s_down_proj, l1.down_count, 7168u},
        {"L1 w_up      [1216x3584]", l1.w_up_proj,   l1.s_up_proj,   l1.up_count,   3584u},
        {"L1 w_fb      [2048x 128]", l1.w_fb,        l1.s_fb,        2048u,         128u},
        {"L3 w_qb      [3072x1536]", l3.w_qb,        l3.s_qb,        3072u,         1536u},
    };
    const uint32_t edge_ms[2] = {131u, 323u};
    for (const auto& esh : edge_shapes) {
        if (!esh.w_l1 || !esh.ws_rm) continue;
        kimi_v7::Mxfp8WeightV7 wv7_e{};
        CHECK_CUDA(wv7_e.alloc(esh.N, esh.K) ? cudaSuccess : cudaErrorUnknown);
        CHECK_CUDA(kimi_v7::launch_repack_mxfp8_v7(esh.w_l1, esh.ws_rm, wv7_e, stream) ? cudaSuccess : cudaErrorUnknown);
        uint8_t *d_we = nullptr, *d_se = nullptr;
        size_t sz_w = size_t(esh.N) * esh.K;
        size_t sz_s = size_t(esh.N) * (esh.K / 32u);
        CHECK_CUDA(cudaMalloc(&d_we, sz_w));
        CHECK_CUDA(cudaMalloc(&d_se, sz_s));
        CHECK_CUDA(cudaMemcpy(d_we, esh.w_l1, sz_w, cudaMemcpyDefault));
        CHECK_CUDA(cudaMemcpy(d_se, esh.ws_rm, sz_s, cudaMemcpyDefault));

        for (uint32_t M : edge_ms) {
            std::vector<__nv_bfloat16> h_x(size_t(M) * esh.K);
            fill_rand_bf16(h_x, 1401u + M + esh.N + esh.K, 0.5f);
            __nv_bfloat16 *d_x = nullptr, *d_ref = nullptr, *d_rep = nullptr, *d_dir = nullptr;
            uint8_t *d_xq = nullptr, *d_xs = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x,   size_t(M) * esh.K * 2u));
            CHECK_CUDA(cudaMalloc(&d_xq,  size_t(M) * esh.K));
            CHECK_CUDA(cudaMalloc(&d_xs,  size_t(M) * (esh.K / 32u)));
            CHECK_CUDA(cudaMalloc(&d_ref, size_t(M) * esh.N * 2u));
            CHECK_CUDA(cudaMalloc(&d_rep, size_t(M) * esh.N * 2u));
            CHECK_CUDA(cudaMalloc(&d_dir, size_t(M) * esh.N * 2u));
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), size_t(M) * esh.K * 2u, cudaMemcpyHostToDevice));

            kimi::launch_act_quant_bf16_to_mxfp8(d_x, d_xq, d_xs, M, esh.K, nullptr, stream);
            kimi::launch_mxfp8_prefill_gemm(d_xq, d_xs, d_we, d_se, d_ref, M, esh.N, esh.K, stream);
            bool ok_rep = kimi_v7::launch_dense_mxfp8_prefill_v7(d_xq, d_xs, wv7_e, d_rep, M, stream);
            bool ok_dir = kimi_v7::launch_dense_mxfp8_l1_direct_v7(d_xq, d_xs, d_we, d_se, d_dir, M, esh.N, esh.K, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> h_ref(size_t(M) * esh.N), h_rep(size_t(M) * esh.N), h_dir(size_t(M) * esh.N);
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 2u, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_rep.data(), d_rep, h_rep.size() * 2u, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_dir.data(), d_dir, h_dir.size() * 2u, cudaMemcpyDeviceToHost));

            uint64_t bd_base = 0ull, bd_rep = 0ull;
            for (size_t i = 0; i < h_ref.size(); i++) {
                if (memcmp(&h_ref[i], &h_dir[i], 2) != 0) bd_base++;
                if (memcmp(&h_rep[i], &h_dir[i], 2) != 0) bd_rep++;
            }
            printf("  [L1-Direct Edge %s M=%3u] ok=(%d,%d) bitdiff_vs_base=%llu bitdiff_vs_repack=%llu\n",
                   esh.name, M, ok_rep ? 1 : 0, ok_dir ? 1 : 0,
                   (unsigned long long)bd_base, (unsigned long long)bd_rep);
            if (!ok_rep || !ok_dir || bd_base != 0ull || bd_rep != 0ull) {
                fprintf(stderr, "  [FAIL] L1-Direct edge shape %s M=%u bitdiff failed!\n", esh.name, M);
                ok = false;
            }
            cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xs);
            cudaFree(d_ref); cudaFree(d_rep); cudaFree(d_dir);
        }
        cudaFree(d_we); cudaFree(d_se);
        wv7_e.free();
    }
    return ok;
}

// 1c. Multi-Segment Swizzled Repacked MXFP8 GEMM (0-ULP Bit-Exact vs Standalone + Timing!)
static bool test_dense_mxfp8_multi_seg_v7(const kimi::LoadedLayer& l1, const kimi::LoadedLayer& l3, cudaStream_t stream) {
    bool ok = true;
    struct MultiGroupDesc {
        const char* name;
        uint32_t K;
        uint32_t num_segs;
        const uint8_t* w[kimi_v7::MXFP8_MULTI_MAX_SEGS];
        const uint8_t* s[kimi_v7::MXFP8_MULTI_MAX_SEGS];
        uint32_t N[kimi_v7::MXFP8_MULTI_MAX_SEGS];
    };
    const size_t qkv_ws = 2048ull * 7168ull;
    const size_t qkv_ss = (2048ull * 7168ull) >> 5u;
    MultiGroupDesc groups[3] = {
        {"MLA-Grp1 (5 segs: 1536+576+2048+128+32)", 7168u, 5u,
         {l3.w_qa, l3.w_kva, l3.w_g, l3.w_idx_wk, l3.w_idx_w, nullptr},
         {l3.s_qa, l3.s_kva, l3.s_g, l3.s_idx_wk, l3.s_idx_w, nullptr},
         {1536u, 576u, 2048u, 128u, 32u, 0u}},
        {"MLA-Grp2 (2 segs: 3072+4096)", 1536u, 2u,
         {l3.w_qb, l3.w_idx_wq, nullptr, nullptr, nullptr, nullptr},
         {l3.s_qb, l3.s_idx_wq, nullptr, nullptr, nullptr, nullptr},
         {3072u, 4096u, 0u, 0u, 0u, 0u}},
        {"KDA-Grp  (6 segs: 4x2048+128+16)", 7168u, 6u,
         {l1.w_qkvg + 0ull * qkv_ws, l1.w_qkvg + 1ull * qkv_ws, l1.w_qkvg + 2ull * qkv_ws,
          l1.w_qkvg + 3ull * qkv_ws, l1.w_fa, l1.w_b},
         {l1.s_qkvg + 0ull * qkv_ss, l1.s_qkvg + 1ull * qkv_ss, l1.s_qkvg + 2ull * qkv_ss,
          l1.s_qkvg + 3ull * qkv_ss, l1.s_fa, l1.s_b},
         {2048u, 2048u, 2048u, 2048u, 128u, 16u}},
    };

    const uint32_t multi_ms[4] = {131u, 513u, 2048u, 4096u};
    for (const auto& g : groups) {
        bool all_present = true;
        for (uint32_t si = 0u; si < g.num_segs; si++) {
            if (!g.w[si] || !g.s[si]) { all_present = false; break; }
        }
        if (!all_present) continue;

        // Allocate standalone repacked weights & batched multi-repacked weights (verify both!)
        kimi_v7::Mxfp8WeightV7 w_ref[kimi_v7::MXFP8_MULTI_MAX_SEGS];
        kimi_v7::Mxfp8WeightV7 w_mul[kimi_v7::MXFP8_MULTI_MAX_SEGS];
        kimi_v7::Mxfp8RepackSeg rep_segs[kimi_v7::MXFP8_MULTI_MAX_SEGS];
        for (uint32_t si = 0u; si < g.num_segs; si++) {
            CHECK_CUDA(w_ref[si].alloc(g.N[si], g.K) ? cudaSuccess : cudaErrorUnknown);
            CHECK_CUDA(w_mul[si].alloc(g.N[si], g.K) ? cudaSuccess : cudaErrorUnknown);
            CHECK_CUDA(kimi_v7::launch_repack_mxfp8_v7(g.w[si], g.s[si], w_ref[si], stream) ? cudaSuccess : cudaErrorUnknown);
            rep_segs[si] = {g.w[si], g.s[si], w_mul[si].d_w, w_mul[si].d_s, g.N[si]};
        }
        bool ok_rep_m = kimi_v7::launch_repack_mxfp8_multi_v7(rep_segs, g.num_segs, g.K, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (!ok_rep_m) {
            fprintf(stderr, "  [FAIL] launch_repack_mxfp8_multi_v7 failed for %s!\n", g.name);
            ok = false;
        }

        for (uint32_t M : multi_ms) {
            std::vector<__nv_bfloat16> h_x(size_t(M) * g.K);
            fill_rand_bf16(h_x, 1601u + M + g.K + g.num_segs, 0.5f);
            __nv_bfloat16* d_x = nullptr;
            uint8_t *d_xq = nullptr, *d_xs = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x,  size_t(M) * g.K * 2u));
            CHECK_CUDA(cudaMalloc(&d_xq, size_t(M) * g.K));
            CHECK_CUDA(cudaMalloc(&d_xs, size_t(M) * (g.K / 32u)));
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), size_t(M) * g.K * 2u, cudaMemcpyHostToDevice));
            kimi::launch_act_quant_bf16_to_mxfp8(d_x, d_xq, d_xs, M, g.K, nullptr, stream);

            __nv_bfloat16* d_ref[kimi_v7::MXFP8_MULTI_MAX_SEGS] = {};
            __nv_bfloat16* d_got[kimi_v7::MXFP8_MULTI_MAX_SEGS] = {};
            kimi_v7::Mxfp8MultiSeg msegs[kimi_v7::MXFP8_MULTI_MAX_SEGS];
            for (uint32_t si = 0u; si < g.num_segs; si++) {
                CHECK_CUDA(cudaMalloc(&d_ref[si], size_t(M) * g.N[si] * 2u));
                CHECK_CUDA(cudaMalloc(&d_got[si], size_t(M) * g.N[si] * 2u));
                CHECK_CUDA(cudaMemsetAsync(d_got[si], 0xA5, size_t(M) * g.N[si] * 2u, stream));
                msegs[si] = {w_mul[si].d_w, w_mul[si].d_s, d_got[si], g.N[si]};
            }

            bool ok_std = true;
            for (uint32_t si = 0u; si < g.num_segs; si++) {
                ok_std = ok_std && kimi_v7::launch_dense_mxfp8_prefill_v7(d_xq, d_xs, w_ref[si], d_ref[si], M, stream);
            }
            bool ok_mul = kimi_v7::launch_dense_mxfp8_multi_v7(d_xq, d_xs, msegs, g.num_segs, M, g.K, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            uint64_t total_bd = 0ull;
            for (uint32_t si = 0u; si < g.num_segs; si++) {
                std::vector<__nv_bfloat16> hr(size_t(M) * g.N[si]), hg(size_t(M) * g.N[si]);
                CHECK_CUDA(cudaMemcpy(hr.data(), d_ref[si], hr.size() * 2u, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hg.data(), d_got[si], hg.size() * 2u, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < hr.size(); i++) {
                    if (memcmp(&hr[i], &hg[i], 2) != 0) total_bd++;
                }
            }

            if (M >= 2048u) {
                float ms_std = bench_ms(stream, 3, 10, [&]() {
                    for (uint32_t si = 0u; si < g.num_segs; si++) {
                        kimi_v7::launch_dense_mxfp8_prefill_v7(d_xq, d_xs, w_ref[si], d_ref[si], M, stream);
                    }
                });
                float ms_mul = bench_ms(stream, 3, 10, [&]() {
                    kimi_v7::launch_dense_mxfp8_multi_v7(d_xq, d_xs, msegs, g.num_segs, M, g.K, stream);
                });
                printf("  [Multi-GEMM %-38s M=%4u] ok=(%d,%d) bitdiff=%llu | std=%.3f ms vs multi=%.3f ms (%.2fx)\n",
                       g.name, M, ok_std ? 1 : 0, ok_mul ? 1 : 0, (unsigned long long)total_bd,
                       ms_std, ms_mul, ms_std / ms_mul);
            } else {
                printf("  [Multi-GEMM %-38s M=%4u] ok=(%d,%d) bitdiff=%llu (EXACT 0!)\n",
                       g.name, M, ok_std ? 1 : 0, ok_mul ? 1 : 0, (unsigned long long)total_bd);
            }

            if (!ok_std || !ok_mul || total_bd != 0ull) {
                fprintf(stderr, "  [FAIL] Multi-GEMM %s M=%u bitdiff=%llu!\n",
                        g.name, M, (unsigned long long)total_bd);
                ok = false;
            }
            for (uint32_t si = 0u; si < g.num_segs; si++) { cudaFree(d_ref[si]); cudaFree(d_got[si]); }
            cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xs);
        }

        for (uint32_t si = 0u; si < g.num_segs; si++) { w_ref[si].free(); w_mul[si].free(); }
    }
    return ok;
}

// 1d. Decode GEMV V7_LAYOUT=true 0-ULP Bit-Exact Parity + Latency (includes N%128!=0 tails, full QKV-G slice & direct_stage)
static bool test_dense_mxfp8_decode_v7_layout(const kimi::LoadedLayer& l1, const kimi::LoadedLayer& l3, cudaStream_t stream) {
    bool ok = true;
    struct DecShape {
        const char* name;
        const uint8_t* w_l1;
        const uint8_t* ws_rm;
        uint32_t N;
        uint32_t K;
        bool test_bf16_k128;
        bool test_direct_stage;
        bool slice_from_qkvg;
    };
    const size_t qkv_ws = 2048ull * 7168ull;
    const size_t qkv_ss = (2048ull * 7168ull) >> 5u;
    DecShape dshapes[7] = {
        {"L1 QKV-G  [8192x7168]", l1.w_qkvg,              l1.s_qkvg,              8192u, 7168u, false, false, false},
        {"L1 QKV-G2 [2048x7168]", l1.w_qkvg + 2u*qkv_ws,  l1.s_qkvg + 2u*qkv_ss,  2048u, 7168u, false, false, true},
        {"L1 o_proj [7168x2048]", l1.w_o,                 l1.s_o,                 7168u, 2048u, false, true,  false},
        {"L3 kva    [ 576x7168]", l3.w_kva,               l3.s_kva,                576u, 7168u, false, true,  false},
        {"L1 w_b    [  16x7168]", l1.w_b,                 l1.s_b,                   16u, 7168u, false, false, false},
        {"L1 w_fb   [2048x 128]", l1.w_fb,                l1.s_fb,                2048u,  128u, true,  false, false},
        {"L1 w_fb_t [ 200x 128]", l1.w_fb,                l1.s_fb,                 200u,  128u, true,  false, false},
    };
    const uint32_t dec_ms[7] = {1u, 2u, 4u, 6u, 8u, 12u, 16u};

    // Repack full [8192, 7168] QKV-G once so L1 QKV-G2 truly tests slicing the fully repacked matrix!
    kimi_v7::Mxfp8WeightV7 wv7_qkvg_full{};
    CHECK_CUDA(wv7_qkvg_full.alloc(8192u, 7168u) ? cudaSuccess : cudaErrorUnknown);
    CHECK_CUDA(kimi_v7::launch_repack_mxfp8_v7(l1.w_qkvg, l1.s_qkvg, wv7_qkvg_full, stream) ? cudaSuccess : cudaErrorUnknown);

    // Lightweight device staging descriptor for launch_mxfp8_gemv_direct_stage parity verification
    CommV5CtlBlock* d_ds_ctl = nullptr;
    uint8_t*        d_ds_send = nullptr;
    const size_t    ds_send_bytes = size_t(COMM_V5_DECODE_SLOTS + 2u) * size_t(COMM_V5_DECODE_SLOT_BYTES);
    CHECK_CUDA(cudaMallocManaged(&d_ds_ctl, sizeof(CommV5CtlBlock)));
    CHECK_CUDA(cudaMemset(d_ds_ctl, 0, sizeof(CommV5CtlBlock)));
    CHECK_CUDA(cudaMalloc(&d_ds_send, ds_send_bytes));
    CommV5DevMem comm_mem{};
    comm_mem.decode_send  = d_ds_send;
    comm_mem.ctl          = d_ds_ctl;
    comm_mem.gpu_ctl      = nullptr;
    comm_mem.active_rails = 1u;
    comm_mem.timeout_ns   = 0ull;
    const size_t ds_slot_off = size_t(COMM_V5_DECODE_SLOTS + 1u) * size_t(COMM_V5_DECODE_SLOT_BYTES);

    for (const auto& ds : dshapes) {
        kimi_v7::Mxfp8WeightV7 wv7{};
        const uint8_t* w_v7_bytes = nullptr;
        const uint8_t* s_v7_bytes = nullptr;
        if (ds.slice_from_qkvg) {
            w_v7_bytes = reinterpret_cast<const uint8_t*>(wv7_qkvg_full.d_w) + 2u * qkv_ws;
            s_v7_bytes = reinterpret_cast<const uint8_t*>(wv7_qkvg_full.d_s) + 2u * qkv_ss;
        } else {
            CHECK_CUDA(wv7.alloc(ds.N, ds.K) ? cudaSuccess : cudaErrorUnknown);
            CHECK_CUDA(kimi_v7::launch_repack_mxfp8_v7(ds.w_l1, ds.ws_rm, wv7, stream) ? cudaSuccess : cudaErrorUnknown);
            w_v7_bytes = reinterpret_cast<const uint8_t*>(wv7.d_w);
            s_v7_bytes = reinterpret_cast<const uint8_t*>(wv7.d_s);
        }
        uint8_t *d_w_base = nullptr, *d_s_base = nullptr;
        const size_t sz_w = size_t(ds.N) * ds.K;
        const size_t sz_s = size_t(ds.N) * (ds.K / 32u);
        CHECK_CUDA(cudaMalloc(&d_w_base, sz_w));
        CHECK_CUDA(cudaMalloc(&d_s_base, sz_s));
        CHECK_CUDA(cudaMemcpy(d_w_base, ds.w_l1, sz_w, cudaMemcpyDefault));
        CHECK_CUDA(cudaMemcpy(d_s_base, ds.ws_rm, sz_s, cudaMemcpyDefault));

        uint64_t total_bd = 0ull, total_bd_bf16 = 0ull, total_bd_ds = 0ull;
        float us_base_m1 = 0.0f, us_v7_m1 = 0.0f, us_base_m6 = 0.0f, us_v7_m6 = 0.0f;
        for (uint32_t M : dec_ms) {
            std::vector<__nv_bfloat16> h_x(size_t(M) * ds.K);
            fill_rand_bf16(h_x, 1401u + M * 17u + ds.N, 0.5f);
            __nv_bfloat16 *d_x = nullptr, *d_out_ref = nullptr, *d_out_v7 = nullptr;
            uint8_t *d_xq = nullptr, *d_xs = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, size_t(M) * ds.K * 2u));
            CHECK_CUDA(cudaMalloc(&d_xq, size_t(M) * ds.K));
            CHECK_CUDA(cudaMalloc(&d_xs, size_t(M) * (ds.K / 32u)));
            CHECK_CUDA(cudaMalloc(&d_out_ref, size_t(M) * ds.N * 2u));
            CHECK_CUDA(cudaMalloc(&d_out_v7,  size_t(M) * ds.N * 2u));
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), size_t(M) * ds.K * 2u, cudaMemcpyHostToDevice));

            kimi::Fp8Seg seg_ref{d_w_base,   d_s_base,   d_out_ref, ds.N};
            kimi::Fp8Seg seg_v7 {w_v7_bytes, s_v7_bytes, d_out_v7,  ds.N};
            kimi::launch_act_quant_bf16_to_mxfp8(d_x, d_xq, d_xs, M, ds.K, nullptr, stream);
            kimi::launch_mxfp8_gemv_multi(d_xq, d_xs, &seg_ref, 1u, ds.K, nullptr, M, nullptr, stream, false);
            kimi::launch_mxfp8_gemv_multi(d_xq, d_xs, &seg_v7,  1u, ds.K, nullptr, M, nullptr, stream, true);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> h_ref(size_t(M) * ds.N), h_v7(size_t(M) * ds.N);
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2u, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_v7.data(),  d_out_v7,  h_v7.size()  * 2u, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_ref.size(); i++) {
                if (memcmp(&h_ref[i], &h_v7[i], 2) != 0) total_bd++;
            }

            if (ds.test_bf16_k128 && ds.K == 128u && (M == 1u || M == 6u || M == 16u)) {
                kimi::launch_mxfp8_gemv_bf16_in_k128(d_x, d_w_base,   d_s_base,   d_out_ref, ds.N, nullptr, M, stream, false);
                kimi::launch_mxfp8_gemv_bf16_in_k128(d_x, w_v7_bytes, s_v7_bytes, d_out_v7,  ds.N, nullptr, M, stream, true);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2u, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_v7.data(),  d_out_v7,  h_v7.size()  * 2u, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < h_ref.size(); i++) {
                    if (memcmp(&h_ref[i], &h_v7[i], 2) != 0) total_bd_bf16++;
                }
            }

            if (ds.test_direct_stage && (M == 1u || M == 4u || M == 6u)) {
                const uint32_t row_stride = ds.N + 16u;
                const size_t stage_elems  = size_t(M) * size_t(row_stride);
                const size_t stage_bytes  = stage_elems * sizeof(__nv_bfloat16);
                std::vector<__nv_bfloat16> h_ds_ref(stage_elems), h_ds_v7(stage_elems);
                CHECK_CUDA(cudaMemsetAsync(d_ds_send + ds_slot_off, 0x5A, stage_bytes, stream));
                kimi::launch_mxfp8_gemv_direct_stage(
                    d_xq, d_xs, d_w_base, d_s_base, ds.N, ds.K, row_stride,
                    &comm_mem, COMM_V5_SLOT_ATTN_AR, nullptr, M, stream, false);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                CHECK_CUDA(cudaMemcpy(h_ds_ref.data(), d_ds_send + ds_slot_off, stage_bytes, cudaMemcpyDeviceToHost));

                CHECK_CUDA(cudaMemsetAsync(d_ds_send + ds_slot_off, 0x5A, stage_bytes, stream));
                kimi::launch_mxfp8_gemv_direct_stage(
                    d_xq, d_xs, w_v7_bytes, s_v7_bytes, ds.N, ds.K, row_stride,
                    &comm_mem, COMM_V5_SLOT_ATTN_AR, nullptr, M, stream, true);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                CHECK_CUDA(cudaMemcpy(h_ds_v7.data(), d_ds_send + ds_slot_off, stage_bytes, cudaMemcpyDeviceToHost));

                if (d_ds_ctl->fault_flag != 0ull) total_bd_ds++;
                for (size_t i = 0; i < stage_elems; i++) {
                    if (memcmp(&h_ds_ref[i], &h_ds_v7[i], 2) != 0) total_bd_ds++;
                }
                for (uint32_t r = 0; r < M; r++) {
                    for (uint32_t c = 0; c < ds.N; c++) {
                        if (memcmp(&h_ds_v7[size_t(r) * row_stride + c], &h_ref[size_t(r) * ds.N + c], 2) != 0) {
                            total_bd_ds++;
                        }
                    }
                }
            }

            if (M == 1u) {
                us_base_m1 = bench_ms(stream, 5, 30, [&]() {
                    kimi::launch_mxfp8_gemv_multi(d_xq, d_xs, &seg_ref, 1u, ds.K, nullptr, M, nullptr, stream, false);
                }) * 1000.0f;
                us_v7_m1 = bench_ms(stream, 5, 30, [&]() {
                    kimi::launch_mxfp8_gemv_multi(d_xq, d_xs, &seg_v7,  1u, ds.K, nullptr, M, nullptr, stream, true);
                }) * 1000.0f;
            } else if (M == 6u) {
                us_base_m6 = bench_ms(stream, 5, 30, [&]() {
                    kimi::launch_mxfp8_gemv_multi(d_xq, d_xs, &seg_ref, 1u, ds.K, nullptr, M, nullptr, stream, false);
                }) * 1000.0f;
                us_v7_m6 = bench_ms(stream, 5, 30, [&]() {
                    kimi::launch_mxfp8_gemv_multi(d_xq, d_xs, &seg_v7,  1u, ds.K, nullptr, M, nullptr, stream, true);
                }) * 1000.0f;
            }
            cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_out_ref); cudaFree(d_out_v7);
        }
        printf("  [Decode V7_LAYOUT %s] bitdiff(multi=%llu, bf16_k128=%llu, direct_stage=%llu) | M=1: %.1f vs %.1f us | M=6: %.1f vs %.1f us\n",
               ds.name, (unsigned long long)total_bd, (unsigned long long)total_bd_bf16,
               (unsigned long long)total_bd_ds,
               us_base_m1, us_v7_m1, us_base_m6, us_v7_m6);
        if (total_bd != 0ull || total_bd_bf16 != 0ull || total_bd_ds != 0ull) {
            fprintf(stderr, "  [FAIL] Decode V7_LAYOUT 0-ULP parity failed on %s!\n", ds.name);
            ok = false;
        }
        cudaFree(d_w_base); cudaFree(d_s_base);
        wv7.free();
    }
    cudaFree(d_ds_send);
    cudaFree(d_ds_ctl);
    wv7_qkvg_full.free();
    return ok;
}

// ============================================================================
// TEST 1: dense_mxfp8_v7 (Swizzled 128x256 & 128x128 3-Stage cp.async MXFP8)
// ============================================================================
static bool test_dense_mxfp8_v7(const kimi::LoadedLayer& l1, const kimi::LoadedLayer& l3, cudaStream_t stream) {
    printf("\n===========================================================================\n");
    printf("[1/4] dense_mxfp8_v7 — Swizzled 128x256 & 128x128 3-Stage cp.async MXFP8\n");
    printf("===========================================================================\n");

    DenseMxfp8TestShape shapes[2] = {
        {"L1 QKV-G  [8192x7168]", l1.w_qkvg, l1.s_qkvg, 8192u, 7168u},
        {"L1 o_proj [7168x2048]", l1.w_o,    l1.s_o,    7168u, 2048u},
    };
    const uint32_t Ms[3] = {1024u, 3072u, 4224u};
    bool ok = true;

    for (const auto& sh : shapes) {
        // Repack real Layer 1 weights into cudaMalloc v7 layout (pre-permuted uint4 + coalesced scales)
        kimi_v7::Mxfp8WeightV7 wv7{};
        CHECK_CUDA(wv7.alloc(sh.N, sh.K) ? cudaSuccess : cudaErrorUnknown);
        CHECK_CUDA(kimi_v7::launch_repack_mxfp8_v7(sh.w_l1, sh.ws_rm, wv7, stream) ? cudaSuccess : cudaErrorUnknown);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Copy baseline L1 weights to cudaMalloc too so comparison is 100% apples-to-apples GPU HBM!
        uint8_t *d_w_base = nullptr, *d_s_base = nullptr;
        size_t sz_w = size_t(sh.N) * sh.K;
        size_t sz_s = size_t(sh.N) * (sh.K / 32u);
        CHECK_CUDA(cudaMalloc(&d_w_base, sz_w));
        CHECK_CUDA(cudaMalloc(&d_s_base, sz_s));
        CHECK_CUDA(cudaMemcpy(d_w_base, sh.w_l1, sz_w, cudaMemcpyDefault));
        CHECK_CUDA(cudaMemcpy(d_s_base, sh.ws_rm, sz_s, cudaMemcpyDefault));

        for (uint32_t M : Ms) {
            std::vector<__nv_bfloat16> h_x(size_t(M) * sh.K);
            fill_rand_bf16(h_x, 1001u + M + sh.N, 0.5f);

            __nv_bfloat16 *d_x = nullptr, *d_out_ref = nullptr, *d_out_256 = nullptr, *d_out_128 = nullptr;
            uint8_t *d_xq = nullptr, *d_xs = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, size_t(M) * sh.K * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_xq, size_t(M) * sh.K));
            CHECK_CUDA(cudaMalloc(&d_xs, size_t(M) * (sh.K / 32u)));
            CHECK_CUDA(cudaMalloc(&d_out_ref, size_t(M) * sh.N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_out_256, size_t(M) * sh.N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_out_128, size_t(M) * sh.N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), size_t(M) * sh.K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            kimi::launch_act_quant_bf16_to_mxfp8(d_x, d_xq, d_xs, M, sh.K, nullptr, stream);
            kimi::launch_mxfp8_prefill_gemm(d_xq, d_xs, d_w_base, d_s_base, d_out_ref, M, sh.N, sh.K, stream);
            bool ok256 = kimi_v7::launch_dense_mxfp8_prefill_128x256(d_xq, d_xs, wv7, d_out_256, M, stream);
            bool ok128 = kimi_v7::launch_dense_mxfp8_prefill_128x128(d_xq, d_xs, wv7, d_out_128, M, stream);
            __nv_bfloat16* d_out_dir = nullptr;
            CHECK_CUDA(cudaMalloc(&d_out_dir, size_t(M) * sh.N * sizeof(__nv_bfloat16)));
            bool okdir = kimi_v7::launch_dense_mxfp8_l1_direct_v7(d_xq, d_xs, d_w_base, d_s_base, d_out_dir, M, sh.N, sh.K, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> h_ref(size_t(M) * sh.N), h_256(size_t(M) * sh.N), h_128(size_t(M) * sh.N), h_dir(size_t(M) * sh.N);
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_256.data(), d_out_256, h_256.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_128.data(), d_out_128, h_128.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_dir.data(), d_out_dir, h_dir.size() * 2, cudaMemcpyDeviceToHost));

            ErrStats e256 = compare_bf16(h_ref.data(), h_256.data(), h_ref.size());
            ErrStats e128 = compare_bf16(h_ref.data(), h_128.data(), h_ref.size());
            ErrStats edir = compare_bf16(h_ref.data(), h_dir.data(), h_ref.size());

            // Check bitwise exactness too (MMA FP32 accumulation order is identical -> should be ~0!)
            uint64_t bit_diff_256 = 0ull, bit_diff_128 = 0ull, bit_diff_dir = 0ull;
            for (size_t i = 0; i < h_ref.size(); i++) {
                uint16_t a, b, c, d;
                memcpy(&a, &h_ref[i], 2); memcpy(&b, &h_256[i], 2); memcpy(&c, &h_128[i], 2); memcpy(&d, &h_dir[i], 2);
                if (a != b) bit_diff_256++;
                if (a != c) bit_diff_128++;
                if (a != d) bit_diff_dir++;
            }

            float ms_base = bench_ms(stream, 3, 10, [&]() {
                kimi::launch_mxfp8_prefill_gemm(d_xq, d_xs, d_w_base, d_s_base, d_out_ref, M, sh.N, sh.K, stream);
            });
            float ms_256 = bench_ms(stream, 3, 10, [&]() {
                kimi_v7::launch_dense_mxfp8_prefill_128x256(d_xq, d_xs, wv7, d_out_256, M, stream);
            });
            float ms_128 = bench_ms(stream, 3, 10, [&]() {
                kimi_v7::launch_dense_mxfp8_prefill_128x128(d_xq, d_xs, wv7, d_out_128, M, stream);
            });
            float ms_dir = bench_ms(stream, 3, 10, [&]() {
                kimi_v7::launch_dense_mxfp8_l1_direct_v7(d_xq, d_xs, d_w_base, d_s_base, d_out_dir, M, sh.N, sh.K, stream);
            });

            double flops = 2.0 * double(M) * double(sh.N) * double(sh.K);
            double tf_base = flops / (double(ms_base) * 1e9);
            double tf_256  = flops / (double(ms_256)  * 1e9);
            double tf_128  = flops / (double(ms_128)  * 1e9);
            double tf_dir  = flops / (double(ms_dir)  * 1e9);

            printf("  %s M=%4u | base: %6.3f ms (%6.1f TF/s) | v7_128x256: %6.3f ms (%6.1f TF/s, %.2fx) "
                   "| v7_128x128: %6.3f ms (%6.1f TF/s) | l1_dir: %6.3f ms (%6.1f TF/s) | bitdiff=(%llu,%llu,%llu)\n",
                   sh.name, M, ms_base, tf_base, ms_256, tf_256, ms_base / ms_256,
                   ms_128, tf_128, ms_dir, tf_dir,
                   (unsigned long long)bit_diff_256, (unsigned long long)bit_diff_128, (unsigned long long)bit_diff_dir);

            if (!ok256 || !ok128 || !okdir || e256.nonfin || e128.nonfin || edir.nonfin ||
                e256.rel_l2 > 1e-5 || e128.rel_l2 > 1e-5 || edir.rel_l2 > 1e-5 ||
                bit_diff_256 != 0ull || bit_diff_128 != 0ull || bit_diff_dir != 0ull) {
                fprintf(stderr, "  [FAIL] dense_mxfp8_v7 parity failed!\n");
                ok = false;
            }

            cudaFree(d_out_dir); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xs);
            cudaFree(d_out_ref); cudaFree(d_out_256); cudaFree(d_out_128);
        }
        cudaFree(d_w_base); cudaFree(d_s_base);
        wv7.free();
    }

    // 1b-1d. Bit-exact edge, multi-segment and decode V7_LAYOUT parity sub-tests
    if (!test_dense_mxfp8_l1_direct_edges_v7(l1, l3, stream)) ok = false;
    if (!test_dense_mxfp8_multi_seg_v7(l1, l3, stream)) ok = false;
    if (!test_dense_mxfp8_decode_v7_layout(l1, l3, stream)) ok = false;
    return ok;
}

// ============================================================================
// TEST 2: kda_wy_v7 (Sub-Block Shifted-Exponent WY Tensor-Core KDA Prefill)
// ============================================================================
static void cpu_kda_recurrence_ref(
    const float* q, const float* k, const float* v, const float* g, const float* beta,
    float* state, float* y_out, uint32_t M, uint32_t H)
{
    constexpr uint32_t D = 128u;
    for (uint32_t h = 0; h < H; h++) {
        float* S = state + size_t(h) * D * D;
        for (uint32_t t = 0; t < M; t++) {
            const float* qt = q + (size_t(t) * H + h) * D;
            const float* kt = k + (size_t(t) * H + h) * D;
            const float* vt = v + (size_t(t) * H + h) * D;
            const float* gt = g + (size_t(t) * H + h) * D;
            float b = beta[size_t(t) * H + h];
            float* yt = y_out + (size_t(t) * H + h) * D;

            float dec[D];
            for (uint32_t kk = 0; kk < D; kk++) dec[kk] = expf(gt[kk]);

            for (uint32_t vi = 0; vi < D; vi++) {
                float pred = 0.0f;
                for (uint32_t kk = 0; kk < D; kk++) {
                    float s_dec = S[size_t(kk) * D + vi] * dec[kk];
                    S[size_t(kk) * D + vi] = s_dec;
                    pred = fmaf(s_dec, kt[kk], pred);
                }
                float delta = b * (vt[vi] - pred);
                float out = 0.0f;
                for (uint32_t kk = 0; kk < D; kk++) {
                    float s_new = fmaf(kt[kk], delta, S[size_t(kk) * D + vi]);
                    S[size_t(kk) * D + vi] = s_new;
                    out = fmaf(s_new, qt[kk], out);
                }
                yt[vi] = out;
            }
        }
    }
}

// 2c. Lever F-1 (48-CTA KDA): 48-CTA 1-Wave Pure-FP32-State Parity & GB10 Speedup
static bool test_kda_wy_inter48_v7(const kimi::LoadedLayer& l1, kimi_v7::KdaWyScratch& wy_sc, cudaStream_t stream) {
    bool ok = true;
    const uint32_t H = 16u, D = 128u;
    const uint32_t inter48_ms[6] = {64u, 192u, 195u, 384u, 1024u, 4096u};
    for (uint32_t M : inter48_ms) {
        std::mt19937 rng(4800u + M);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        std::uniform_real_distribution<float> gd(-5.0f, 0.0f);
        std::uniform_real_distribution<float> bd(0.05f, 0.95f);

        std::vector<float> h_q(size_t(M) * H * D), h_k(size_t(M) * H * D), h_v(size_t(M) * H * D), h_g(size_t(M) * H * D);
        std::vector<float> h_b(size_t(M) * H), h_s0(size_t(H) * D * D);
        for (size_t i = 0; i < h_q.size(); i++) {
            h_q[i] = nd(rng); h_k[i] = nd(rng); h_v[i] = nd(rng); h_g[i] = gd(rng);
        }
        for (uint32_t t = 0; t < M; t++) {
            for (uint32_t h = 0; h < H; h++) {
                float sq = 0.0f;
                for (uint32_t d = 0; d < D; d++) { float x = h_k[(size_t(t) * H + h) * D + d]; sq += x * x; }
                float inv = 1.0f / std::sqrt(sq + 1e-6f);
                for (uint32_t d = 0; d < D; d++) h_k[(size_t(t) * H + h) * D + d] *= inv;
                h_b[size_t(t) * H + h] = bd(rng);
            }
        }
        for (auto& x : h_s0) x = nd(rng);

        std::vector<float> h_s_cpu = h_s0, h_y_cpu(size_t(M) * H * D, 0.0f);
        cpu_kda_recurrence_ref(h_q.data(), h_k.data(), h_v.data(), h_g.data(), h_b.data(),
                               h_s_cpu.data(), h_y_cpu.data(), M, H);

        float *dq, *dk, *dv, *dg, *db, *ds0, *ds1, *dy0, *dy1;
        CHECK_CUDA(cudaMalloc(&dq,  h_q.size() * 4));
        CHECK_CUDA(cudaMalloc(&dk,  h_k.size() * 4));
        CHECK_CUDA(cudaMalloc(&dv,  h_v.size() * 4));
        CHECK_CUDA(cudaMalloc(&dg,  h_g.size() * 4));
        CHECK_CUDA(cudaMalloc(&db,  h_b.size() * 4));
        CHECK_CUDA(cudaMalloc(&ds0, h_s0.size() * 4));
        CHECK_CUDA(cudaMalloc(&ds1, h_s0.size() * 4));
        CHECK_CUDA(cudaMalloc(&dy0, h_y_cpu.size() * 4));
        CHECK_CUDA(cudaMalloc(&dy1, h_y_cpu.size() * 4));
        CHECK_CUDA(cudaMemcpy(dq,  h_q.data(),  h_q.size() * 4,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dk,  h_k.data(),  h_k.size() * 4,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dv,  h_v.data(),  h_v.size() * 4,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dg,  h_g.data(),  h_g.size() * 4,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db,  h_b.data(),  h_b.size() * 4,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds0, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds1, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));

        bool ok0 = kimi_v7::launch_kda_wy_recurrence_only_v7(dq, dk, dv, dg, db, ds0, dy0, M, wy_sc, stream, 0);
        bool ok1 = kimi_v7::launch_kda_wy_recurrence_only_v7(dq, dk, dv, dg, db, ds1, dy1, M, wy_sc, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> h_y0(h_y_cpu.size()), h_y1(h_y_cpu.size()), h_s_64(h_s0.size()), h_s_48(h_s0.size());
        CHECK_CUDA(cudaMemcpy(h_y0.data(),   dy0, h_y0.size() * 4,   cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_y1.data(),   dy1, h_y1.size() * 4,   cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_s_64.data(), ds0, h_s_64.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_s_48.data(), ds1, h_s_48.size() * 4, cudaMemcpyDeviceToHost));

        ErrStats ey_cpu  = compare_f32(h_y_cpu.data(), h_y1.data(),   h_y_cpu.size());
        ErrStats es_cpu  = compare_f32(h_s_cpu.data(), h_s_48.data(), h_s_cpu.size());
        ErrStats es0_cpu = compare_f32(h_s_cpu.data(), h_s_64.data(), h_s_cpu.size());
        ErrStats ey_64   = compare_f32(h_y0.data(),    h_y1.data(),   h_y0.size());
        ErrStats es_64   = compare_f32(h_s_64.data(),  h_s_48.data(), h_s_64.size());

        bool bench_ok0 = true, bench_ok1 = true;

        float ms_64 = bench_ms(stream, 2, 10, [&]() {
            bench_ok0 = bench_ok0 && kimi_v7::launch_kda_wy_recurrence_only_v7(dq, dk, dv, dg, db, ds0, dy0, M, wy_sc, stream, 0);
        });

        float ms_48 = bench_ms(stream, 2, 10, [&]() {
            bench_ok1 = bench_ok1 && kimi_v7::launch_kda_wy_recurrence_only_v7(dq, dk, dv, dg, db, ds1, dy1, M, wy_sc, stream);
        });

        printf("  [INTER48 g in [-5,0], M=%4u] 64cta=%6.3f ms vs 48cta=%6.3f ms (%.2fx, 69L save=%+.1f ms) "
               "| vs_CPU(Y=%.2e, S48=%.2e vs S64=%.2e) | vs_64cta(Y=%.2e, S=%.2e)\n",
               M, ms_64, ms_48, ms_64 / ms_48, (ms_64 - ms_48) * 69.0f,
               ey_cpu.rel_l2, es_cpu.rel_l2, es0_cpu.rel_l2, ey_64.rel_l2, es_64.rel_l2);

        if (!ok0 || !ok1 || !bench_ok0 || !bench_ok1 ||
            ey_cpu.nonfin || es_cpu.nonfin || ey_64.nonfin || es_64.nonfin ||
            ey_cpu.rel_l2 > 1e-5 || es_cpu.rel_l2 > 1e-5 ||
            ey_64.rel_l2  > 1e-5 || es_64.rel_l2  > 1e-5) {
            fprintf(stderr, "  [FAIL] 48-CTA KDA parity failed at M=%u!\n", M);
            ok = false;
        }

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(db);
        cudaFree(ds0); cudaFree(ds1); cudaFree(dy0); cudaFree(dy1);
    }

    // End-to-end Real Layer 1 KDA A/B timing & parity (INTER48=0 vs 1) at M=1024, 4096
    const uint32_t e2e_ms[2] = {1024u, 4096u};
    for (uint32_t M : e2e_ms) {
        std::vector<__nv_bfloat16> h_q(size_t(M) * 2048u), h_k(size_t(M) * 2048u), h_v(size_t(M) * 2048u);
        std::vector<__nv_bfloat16> h_g(size_t(M) * 2048u), h_fb(size_t(M) * 2048u), h_b(size_t(M) * 16u);
        std::vector<__nv_bfloat16> h_chq(3 * 2048u), h_chk(3 * 2048u), h_chv(3 * 2048u);
        std::vector<float> h_s0(16u * 128u * 128u);
        fill_rand_bf16(h_q,  4901u + M, 0.3f);
        fill_rand_bf16(h_k,  4902u + M, 0.3f);
        fill_rand_bf16(h_v,  4903u + M, 0.3f);
        fill_rand_bf16(h_g,  4904u + M, 0.5f);
        fill_rand_bf16(h_fb, 4905u + M, 1.0f);
        fill_rand_bf16(h_b,  4906u + M, 0.5f);
        fill_rand_bf16(h_chq, 4907u, 0.2f);
        fill_rand_bf16(h_chk, 4908u, 0.2f);
        fill_rand_bf16(h_chv, 4909u, 0.2f);
        {
            std::mt19937 rng(4910u + M);
            std::normal_distribution<float> nd(0.0f, 0.05f);
            for (auto& x : h_s0) x = nd(rng);
        }

        __nv_bfloat16 *dq, *dk, *dv, *dg, *dfb, *db;
        __nv_bfloat16 *d_chq0, *d_chk0, *d_chv0, *d_chq1, *d_chk1, *d_chv1;
        __nv_bfloat16 *d_out0, *d_out1;
        uint8_t *d_fq0, *d_fs0, *d_fq1, *d_fs1;
        float *d_s0, *d_s1;
        CHECK_CUDA(cudaMalloc(&dq,  h_q.size() * 2));
        CHECK_CUDA(cudaMalloc(&dk,  h_k.size() * 2));
        CHECK_CUDA(cudaMalloc(&dv,  h_v.size() * 2));
        CHECK_CUDA(cudaMalloc(&dg,  h_g.size() * 2));
        CHECK_CUDA(cudaMalloc(&dfb, h_fb.size() * 2));
        CHECK_CUDA(cudaMalloc(&db,  h_b.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_chq0, h_chq.size() * 2)); CHECK_CUDA(cudaMalloc(&d_chk0, h_chk.size() * 2)); CHECK_CUDA(cudaMalloc(&d_chv0, h_chv.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_chq1, h_chq.size() * 2)); CHECK_CUDA(cudaMalloc(&d_chk1, h_chk.size() * 2)); CHECK_CUDA(cudaMalloc(&d_chv1, h_chv.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_out0, size_t(M) * 2048u * 2)); CHECK_CUDA(cudaMalloc(&d_out1, size_t(M) * 2048u * 2));
        CHECK_CUDA(cudaMalloc(&d_fq0,  size_t(M) * 2048u));     CHECK_CUDA(cudaMalloc(&d_fs0,  size_t(M) * 64u));
        CHECK_CUDA(cudaMalloc(&d_fq1,  size_t(M) * 2048u));     CHECK_CUDA(cudaMalloc(&d_fs1,  size_t(M) * 64u));
        CHECK_CUDA(cudaMalloc(&d_s0,   h_s0.size() * 4));       CHECK_CUDA(cudaMalloc(&d_s1,   h_s0.size() * 4));

        CHECK_CUDA(cudaMemcpy(dq, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dk, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dv, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dg, h_g.data(), h_g.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dfb, h_fb.data(), h_fb.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_chq0, h_chq.data(), h_chq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_chk0, h_chk.data(), h_chk.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_chv0, h_chv.data(), h_chv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_chq1, h_chq.data(), h_chq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_chk1, h_chk.data(), h_chk.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_chv1, h_chv.data(), h_chv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s0, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s1, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));

        bool ok0 = kimi_v7::launch_kda_wy_prefill_v7(
            dq, dk, dv, dg, dfb, db, l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
            d_chq0, d_chk0, d_chv0, d_s0, d_out0, d_fq0, d_fs0, M, wy_sc, stream, 0);

        bool ok1 = kimi_v7::launch_kda_wy_prefill_v7(
            dq, dk, dv, dg, dfb, db, l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
            d_chq1, d_chk1, d_chv1, d_s1, d_out1, d_fq1, d_fs1, M, wy_sc, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_o0(size_t(M) * 2048u), h_o1(size_t(M) * 2048u);
        std::vector<float> h_sf0(h_s0.size()), h_sf1(h_s0.size());
        CHECK_CUDA(cudaMemcpy(h_o0.data(), d_out0, h_o0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_o1.data(), d_out1, h_o1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sf0.data(), d_s0, h_sf0.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sf1.data(), d_s1, h_sf1.size() * 4, cudaMemcpyDeviceToHost));

        ErrStats eo = compare_bf16(h_o0.data(), h_o1.data(), h_o0.size());
        ErrStats es = compare_f32(h_sf0.data(), h_sf1.data(), h_sf0.size());

        bool bench_e2e0 = true, bench_e2e1 = true;

        float ms_0 = bench_ms(stream, 2, 10, [&]() {
            bench_e2e0 = bench_e2e0 && kimi_v7::launch_kda_wy_prefill_v7(
                dq, dk, dv, dg, dfb, db, l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
                d_chq0, d_chk0, d_chv0, d_s0, d_out0, d_fq0, d_fs0, M, wy_sc, stream, 0);
        });

        float ms_1 = bench_ms(stream, 2, 10, [&]() {
            bench_e2e1 = bench_e2e1 && kimi_v7::launch_kda_wy_prefill_v7(
                dq, dk, dv, dg, dfb, db, l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
                d_chq1, d_chk1, d_chv1, d_s1, d_out1, d_fq1, d_fs1, M, wy_sc, stream);
        });

        printf("  [L1 Real KDA E2E INTER48 M=%4u] INTER48=0: %6.3f ms/L (69L=%5.1f ms) | INTER48=1: %6.3f ms/L (69L=%5.1f ms, %.2fx, save=%+.1f ms) "
               "| out_relL2=%.2e | state_relL2=%.2e\n",
               M, ms_0, ms_0 * 69.0f, ms_1, ms_1 * 69.0f, ms_0 / ms_1, (ms_0 - ms_1) * 69.0f,
               eo.rel_l2, es.rel_l2);

        if (!ok0 || !ok1 || !bench_e2e0 || !bench_e2e1 || eo.nonfin || es.nonfin || es.rel_l2 > 1e-5 || eo.rel_l2 > 1e-3) {
            fprintf(stderr, "  [FAIL] L1 Real KDA E2E INTER48=1 parity failed at M=%u!\n", M);
            ok = false;
        }

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(dfb); cudaFree(db);
        cudaFree(d_chq0); cudaFree(d_chk0); cudaFree(d_chv0);
        cudaFree(d_chq1); cudaFree(d_chk1); cudaFree(d_chv1);
        cudaFree(d_out0); cudaFree(d_out1);
        cudaFree(d_fq0); cudaFree(d_fs0); cudaFree(d_fq1); cudaFree(d_fs1);
        cudaFree(d_s0); cudaFree(d_s1);
    }
    return ok;
}

static bool test_kda_wy_v7(const kimi::LoadedLayer& l1, cudaStream_t stream) {
    printf("\n===========================================================================\n");
    printf("[2/4] kda_wy_v7 — Sub-Block Shifted-Exponent WY Tensor-Core KDA Prefill\n");
    printf("===========================================================================\n");

    bool ok = true;
    kimi_v7::KdaWyScratch wy_sc{};
    CHECK_CUDA(wy_sc.alloc() ? cudaSuccess : cudaErrorUnknown);
    printf("  Scratch footprint: %.2f MiB (C=64, B_sub=16, max_sub=%u — 100%% L2-resident!)\n",
           double(kimi_v7::KdaWyScratch::total_bytes()) / (1024.0 * 1024.0),
           kimi_v7::KDA_WY_MAX_SUB);

    // 2a. Adversarial steep-decay stress test: g in [-5.0, 0.0], M = 195 (non-multiple of 64!)
    {
        const uint32_t M_adv = 195u;
        const uint32_t H = 16u, D = 128u;
        std::mt19937 rng(4242u);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        std::uniform_real_distribution<float> gd(-5.0f, 0.0f);
        std::uniform_real_distribution<float> bd(0.05f, 0.95f);

        std::vector<float> h_q(M_adv * H * D), h_k(M_adv * H * D), h_v(M_adv * H * D), h_g(M_adv * H * D);
        std::vector<float> h_b(M_adv * H), h_s0(H * D * D);
        for (size_t i = 0; i < h_q.size(); i++) {
            h_q[i] = nd(rng); h_k[i] = nd(rng); h_v[i] = nd(rng); h_g[i] = gd(rng);
        }
        // Normalize k per (t, h) to match real KDA L2-normalized k
        for (uint32_t t = 0; t < M_adv; t++) {
            for (uint32_t h = 0; h < H; h++) {
                float sq = 0.0f;
                for (uint32_t d = 0; d < D; d++) { float x = h_k[(t * H + h) * D + d]; sq += x * x; }
                float inv = 1.0f / std::sqrt(sq + 1e-6f);
                for (uint32_t d = 0; d < D; d++) h_k[(t * H + h) * D + d] *= inv;
                h_b[t * H + h] = bd(rng);
            }
        }
        for (auto& x : h_s0) x = nd(rng);

        std::vector<float> h_s_ref = h_s0, h_y_ref(M_adv * H * D, 0.0f);
        cpu_kda_recurrence_ref(h_q.data(), h_k.data(), h_v.data(), h_g.data(), h_b.data(),
                               h_s_ref.data(), h_y_ref.data(), M_adv, H);

        float *dq, *dk, *dv, *dg, *db, *ds, *dy;
        CHECK_CUDA(cudaMalloc(&dq, h_q.size() * 4));
        CHECK_CUDA(cudaMalloc(&dk, h_k.size() * 4));
        CHECK_CUDA(cudaMalloc(&dv, h_v.size() * 4));
        CHECK_CUDA(cudaMalloc(&dg, h_g.size() * 4));
        CHECK_CUDA(cudaMalloc(&db, h_b.size() * 4));
        CHECK_CUDA(cudaMalloc(&ds, h_s0.size() * 4));
        CHECK_CUDA(cudaMalloc(&dy, h_y_ref.size() * 4));
        CHECK_CUDA(cudaMemcpy(dq, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dk, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dv, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dg, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));

        bool launched = kimi_v7::launch_kda_wy_recurrence_only_v7(
            dq, dk, dv, dg, db, ds, dy, M_adv, wy_sc, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> h_y_got(h_y_ref.size()), h_s_got(h_s0.size());
        CHECK_CUDA(cudaMemcpy(h_y_got.data(), dy, h_y_got.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_s_got.data(), ds, h_s_got.size() * 4, cudaMemcpyDeviceToHost));

        ErrStats ey = compare_f32(h_y_ref.data(), h_y_got.data(), h_y_ref.size());
        ErrStats es = compare_f32(h_s_ref.data(), h_s_got.data(), h_s_ref.size());
        printf("  [Adversarial g in [-5,0], M=%u] Y: max_diff=%.3e rel_L2=%.3e nonfin=%llu | "
               "State: max_diff=%.3e rel_L2=%.3e nonfin=%llu\n",
               M_adv, ey.max_abs, ey.rel_l2, (unsigned long long)ey.nonfin,
               es.max_abs, es.rel_l2, (unsigned long long)es.nonfin);
        if (!launched || ey.nonfin || es.nonfin || ey.rel_l2 > 1e-5 || es.rel_l2 > 1e-5) {
            fprintf(stderr, "  [FAIL] Adversarial steep-decay WY parity failed!\n");
            ok = false;
        }
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(db); cudaFree(ds); cudaFree(dy);
    }

    // 2b. Full End-to-End Real Layer 1 KDA Parity & Timing vs kernels/kda_mla_v5.cu at M=1024, 3072, 4224
    kimi_v5::KdaPrefillScratch v5_sc{};
    CHECK_CUDA(v5_sc.alloc() ? cudaSuccess : cudaErrorUnknown);

    const uint32_t Ms[3] = {1024u, 3072u, 4224u};
    for (uint32_t M : Ms) {
        std::vector<__nv_bfloat16> h_q(M * 2048u), h_k(M * 2048u), h_v(M * 2048u), h_g(M * 2048u), h_fb(M * 2048u), h_b(M * 16u);
        std::vector<__nv_bfloat16> h_chq(3 * 2048u), h_chk(3 * 2048u), h_chv(3 * 2048u);
        std::vector<float> h_s0(16u * 128u * 128u);
        fill_rand_bf16(h_q,  2001u + M, 0.3f);
        fill_rand_bf16(h_k,  2002u + M, 0.3f);
        fill_rand_bf16(h_v,  2003u + M, 0.3f);
        fill_rand_bf16(h_g,  2004u + M, 0.5f);
        fill_rand_bf16(h_fb, 2005u + M, 1.0f);
        fill_rand_bf16(h_b,  2006u + M, 0.5f);
        fill_rand_bf16(h_chq, 2007u, 0.2f);
        fill_rand_bf16(h_chk, 2008u, 0.2f);
        fill_rand_bf16(h_chv, 2009u, 0.2f);
        {
            std::mt19937 rng(2010u + M);
            std::normal_distribution<float> nd(0.0f, 0.05f);
            for (auto& x : h_s0) x = nd(rng);
        }

        __nv_bfloat16 *dq, *dk, *dv, *dg, *dfb, *db;
        __nv_bfloat16 *d_chq1, *d_chk1, *d_chv1, *d_chq2, *d_chk2, *d_chv2;
        __nv_bfloat16 *d_out1, *d_out2;
        uint8_t *d_fq1, *d_fs1, *d_fq2, *d_fs2;
        float *d_s1, *d_s2;

        CHECK_CUDA(cudaMalloc(&dq,  h_q.size() * 2));
        CHECK_CUDA(cudaMalloc(&dk,  h_k.size() * 2));
        CHECK_CUDA(cudaMalloc(&dv,  h_v.size() * 2));
        CHECK_CUDA(cudaMalloc(&dg,  h_g.size() * 2));
        CHECK_CUDA(cudaMalloc(&dfb, h_fb.size() * 2));
        CHECK_CUDA(cudaMalloc(&db,  h_b.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_chq1, h_chq.size() * 2)); CHECK_CUDA(cudaMalloc(&d_chk1, h_chk.size() * 2)); CHECK_CUDA(cudaMalloc(&d_chv1, h_chv.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_chq2, h_chq.size() * 2)); CHECK_CUDA(cudaMalloc(&d_chk2, h_chk.size() * 2)); CHECK_CUDA(cudaMalloc(&d_chv2, h_chv.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_out1, M * 2048u * 2));    CHECK_CUDA(cudaMalloc(&d_out2, M * 2048u * 2));
        CHECK_CUDA(cudaMalloc(&d_fq1, M * 2048u));         CHECK_CUDA(cudaMalloc(&d_fs1, M * 64u));
        CHECK_CUDA(cudaMalloc(&d_fq2, M * 2048u));         CHECK_CUDA(cudaMalloc(&d_fs2, M * 64u));
        CHECK_CUDA(cudaMalloc(&d_s1, h_s0.size() * 4));    CHECK_CUDA(cudaMalloc(&d_s2, h_s0.size() * 4));

        CHECK_CUDA(cudaMemcpy(dq, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dk, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dv, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dg, h_g.data(), h_g.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dfb, h_fb.data(), h_fb.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_chq1, h_chq.data(), h_chq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_chk1, h_chk.data(), h_chk.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_chv1, h_chv.data(), h_chv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_chq2, h_chq.data(), h_chq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_chk2, h_chk.data(), h_chk.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_chv2, h_chv.data(), h_chv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s1, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice));

        kimi_v5::launch_kda_prefill_chronological(
            dq, dk, dv, dg, dfb, db, l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
            d_chq1, d_chk1, d_chv1, d_s1, d_out1, d_fq1, d_fs1, M, v5_sc, stream);

        bool launched = kimi_v7::launch_kda_wy_prefill_v7(
            dq, dk, dv, dg, dfb, db, l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
            d_chq2, d_chk2, d_chv2, d_s2, d_out2, d_fq2, d_fs2, M, wy_sc, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_o1(M * 2048u), h_o2(M * 2048u);
        std::vector<float> h_sf1(h_s0.size()), h_sf2(h_s0.size());
        CHECK_CUDA(cudaMemcpy(h_o1.data(), d_out1, h_o1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_o2.data(), d_out2, h_o2.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sf1.data(), d_s1, h_sf1.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sf2.data(), d_s2, h_sf2.size() * 4, cudaMemcpyDeviceToHost));

        ErrStats eo = compare_bf16(h_o1.data(), h_o2.data(), h_o1.size());
        ErrStats es = compare_f32(h_sf1.data(), h_sf2.data(), h_sf1.size());

        float ms_v5 = bench_ms(stream, 2, 6, [&]() {
            kimi_v5::launch_kda_prefill_chronological(
                dq, dk, dv, dg, dfb, db, l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
                d_chq1, d_chk1, d_chv1, d_s1, d_out1, d_fq1, d_fs1, M, v5_sc, stream);
        });
        float ms_v7 = bench_ms(stream, 2, 10, [&]() {
            kimi_v7::launch_kda_wy_prefill_v7(
                dq, dk, dv, dg, dfb, db, l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
                d_chq2, d_chk2, d_chv2, d_s2, d_out2, d_fq2, d_fs2, M, wy_sc, stream);
        });

        printf("  [L1 Real KDA M=%4u] v5_chron: %6.3f ms/L | v7_WY: %6.3f ms/L (%.2fx, 69L=%.1f ms) "
               "| out_relL2=%.2e (max=%.2e) | state_relL2=%.2e (max=%.2e)\n",
               M, ms_v5, ms_v7, ms_v5 / ms_v7, ms_v7 * 69.0f,
               eo.rel_l2, eo.max_abs, es.rel_l2, es.max_abs);

        if (!launched || eo.nonfin || es.nonfin || es.rel_l2 > 1e-5 || eo.rel_l2 > 1e-3) {
            // Note: BF16 output rounding floor is ~4e-3 max_abs, ~1e-3 rel_L2 when 1 ULP flips;
            // FP32 state_relL2 directly measures recurrence precision <= 1e-5!
            fprintf(stderr, "  [FAIL] L1 Real KDA WY parity failed!\n");
            ok = false;
        }

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(dfb); cudaFree(db);
        cudaFree(d_chq1); cudaFree(d_chk1); cudaFree(d_chv1);
        cudaFree(d_chq2); cudaFree(d_chk2); cudaFree(d_chv2);
        cudaFree(d_out1); cudaFree(d_out2);
        cudaFree(d_fq1); cudaFree(d_fs1); cudaFree(d_fq2); cudaFree(d_fs2);
        cudaFree(d_s1); cudaFree(d_s2);
    }

    // 2c. Lever F-1 (48-CTA KDA): 48-CTA 1-Wave Pure-FP32-State Parity & GB10 Speedup
    if (!test_kda_wy_inter48_v7(l1, wy_sc, stream)) ok = false;

    v5_sc.free();
    wy_sc.free();
    return ok;
}

// ============================================================================
// TEST 3: dsa_tc_prefill_v7 (64x64 BF16 TC DSA + Certified B_q=64 Page Pruning)
// ============================================================================
static bool test_dsa_tc_prefill_v7(cudaStream_t stream) {
    printf("\n===========================================================================\n");
    printf("[3/4] dsa_tc_prefill_v7 — 64x64 BF16 TC DSA + Certified B_q=64 Page Pruning\n");
    printf("===========================================================================\n");

    bool ok = true;
    constexpr uint32_t H = 32u, D = 128u, KEEP = 2048u;

    // Helper: generate realistic clustered-topic pages (keys within a 256-token page share a
    // topic centroid + local variation, queries attend strongly to recent + a few relevant pages!)
    auto make_clustered_qk = [&](uint32_t M, uint32_t L, uint32_t seed,
                                 std::vector<__nv_bfloat16>& h_q,
                                 std::vector<float>& h_w,
                                 std::vector<__nv_bfloat16>& h_k) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        uint32_t num_pages = (L + 255u) / 256u;

        // Realistic long-context semantic structure: 16 hot anchor pages (>= 4096 relevant keys > 2048!)
        // share coherent topic structure per query block while remaining 85-95% of pages are distinct topics
        // (matching Kimi-K3.1-Pro real long-context DSA where Top-2048 attends to ~8-16 relevant pages!).
        constexpr uint32_t TOPICS = 64u;
        std::vector<float> topic(TOPICS * D);
        for (uint32_t tp = 0; tp < TOPICS; tp++) {
            float sq = 0.0f;
            for (uint32_t d = 0; d < D; d++) { float v = nd(rng); topic[tp * D + d] = v; sq += v * v; }
            float inv = 1.0f / std::sqrt(sq);
            for (uint32_t d = 0; d < D; d++) topic[tp * D + d] *= inv;
        }

        // Assign 12 hot pages (32K) or 16 hot pages (64K/256K) to topic 0, rest to distinct topics 1..63
        // Intra-page per-dim std 0.012 => ||noise|| / ||topic|| = 0.012 * sqrt(128) = 13.6% (realistic coherent page)
        uint32_t hot_pages = (num_pages <= 128u) ? 12u : 16u;
        h_k.resize(size_t(L) * D);
        for (uint32_t p = 0; p < num_pages; p++) {
            uint32_t tp = (p < hot_pages) ? 0u : (1u + (p % (TOPICS - 1u)));
            uint32_t t0 = p * 256u;
            uint32_t t1 = std::min(L, t0 + 256u);
            for (uint32_t t = t0; t < t1; t++) {
                float sq = 0.0f;
                float tmp[D];
                for (uint32_t d = 0; d < D; d++) {
                    tmp[d] = topic[tp * D + d] + 0.012f * nd(rng);
                    sq += tmp[d] * tmp[d];
                }
                float inv = std::sqrt(float(D)) / std::sqrt(sq + 1e-6f);
                for (uint32_t d = 0; d < D; d++) h_k[size_t(t) * D + d] = __float2bfloat16_rn(tmp[d] * inv);
            }
        }

        h_q.resize(size_t(M) * H * D);
        h_w.resize(size_t(M) * H);
        for (uint32_t q = 0; q < M; q++) {
            for (uint32_t h = 0; h < H; h++) {
                // Include negative head weight on head 31 to test signed-weight certification!
                h_w[size_t(q) * H + h] = (h == 31u) ? -0.05f : (0.15f + 0.01f * float(h & 7u));
                for (uint32_t d = 0; d < D; d++) {
                    float v = topic[0u * D + d] + 0.008f * nd(rng);
                    h_q[(size_t(q) * H + h) * D + d] = __float2bfloat16_rn(v);
                }
            }
        }
    };

    // 3a. Raw 64x64 BF16 TC Scoring TFLOP/s Benchmark (M=1024, L=32768)
    {
        uint32_t M = 1024u, L = 32768u;
        std::vector<__nv_bfloat16> h_q, h_k; std::vector<float> h_w;
        make_clustered_qk(M, L, 3001u, h_q, h_w, h_k);

        __nv_bfloat16 *dq, *dk; float *dw, *dsc;
        CHECK_CUDA(cudaMalloc(&dq, h_q.size() * 2));
        CHECK_CUDA(cudaMalloc(&dk, h_k.size() * 2));
        CHECK_CUDA(cudaMalloc(&dw, h_w.size() * 4));
        CHECK_CUDA(cudaMalloc(&dsc, size_t(M) * L * 4));
        CHECK_CUDA(cudaMemcpy(dq, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dk, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));

        float ms = bench_ms(stream, 2, 6, [&]() {
            kimi_v7::launch_dsa_tc_score_exhaustive_v7(dq, dw, dk, L - M, M, L, dsc, stream);
        });
        double flops = 2.0 * double(M) * double(L) * double(H) * double(D);
        double tflops = flops / (double(ms) * 1e9);
        printf("  [Raw 64x64 BF16 TC Score M=%u, L=%u] %.3f ms -> %.1f TFLOP/s!\n", M, L, ms, tflops);

        cudaFree(dq); cudaFree(dk); cudaFree(dw); cudaFree(dsc);
    }

    // 3b. Certified Lossless Parity (0/2048 diff vs exhaustive!) + Speedup at L=32K, 64K, 256K!
    struct Case { uint32_t M; uint32_t L; bool check_exact_oracle; bool bench_scalar; };
    Case cases[3] = {
        {256u,  32768u,  true,  true},
        {256u,  65536u,  true,  true},
        {512u,  262144u, false, false},  // 256K full-context timing + scale projection!
    };

    for (const auto& c : cases) {
        std::vector<__nv_bfloat16> h_q, h_k; std::vector<float> h_w;
        make_clustered_qk(c.M, c.L, 3100u + c.L, h_q, h_w, h_k);

        uint32_t num_pages = (c.L + 255u) / 256u;
        __nv_bfloat16 *dq, *dk; float *dw;
        kimi_v7::DsaPageBoundsV7* d_bounds = nullptr;
        uint32_t *d_pos_ex = nullptr, *d_pos_pr = nullptr, *d_pos_sc = nullptr;
        float    *d_sc_ex  = nullptr, *d_sc_pr  = nullptr;

        CHECK_CUDA(cudaMalloc(&dq, h_q.size() * 2));
        CHECK_CUDA(cudaMalloc(&dk, h_k.size() * 2));
        CHECK_CUDA(cudaMalloc(&dw, h_w.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_bounds, num_pages * sizeof(kimi_v7::DsaPageBoundsV7)));
        CHECK_CUDA(cudaMalloc(&d_pos_ex, size_t(c.M) * KEEP * 4));
        CHECK_CUDA(cudaMalloc(&d_sc_ex,  size_t(c.M) * KEEP * 4));
        CHECK_CUDA(cudaMalloc(&d_pos_pr, size_t(c.M) * KEEP * 4));
        CHECK_CUDA(cudaMalloc(&d_sc_pr,  size_t(c.M) * KEEP * 4));
        CHECK_CUDA(cudaMalloc(&d_pos_sc, size_t(c.M) * KEEP * 4));

        CHECK_CUDA(cudaMemcpy(dq, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dk, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));

        CHECK_CUDA(kimi_v7::launch_dsa_build_page_bounds_v7(dk, c.L, d_bounds, stream) ? cudaSuccess : cudaErrorUnknown);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        uint32_t wave_pages = (c.check_exact_oracle ? num_pages : 256u);
        kimi_v7::DsaTcScratch sc{};
        CHECK_CUDA(sc.alloc(c.M, c.L, wave_pages) ? cudaSuccess : cudaErrorUnknown);

        uint32_t q_start = c.L - c.M;
        kimi_v7::DsaPruneStats stats{};
        bool ok_pr = kimi_v7::launch_dsa_tc_pruned_topk_v7(
            dq, dw, dk, d_bounds, q_start, c.M, c.L, KEEP, 1u,
            d_pos_pr, d_sc_pr, sc, &stats, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        uint64_t diff_cnt = 0ull;
        float ms_ex = 0.0f, ms_sc = 0.0f;
        if (c.check_exact_oracle) {
            bool ok_ex = kimi_v7::launch_dsa_tc_pruned_topk_v7(
                dq, dw, dk, d_bounds, q_start, c.M, c.L, KEEP, 0u,
                d_pos_ex, d_sc_ex, sc, nullptr, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<uint32_t> h_pe(size_t(c.M) * KEEP), h_pp(size_t(c.M) * KEEP);
            CHECK_CUDA(cudaMemcpy(h_pe.data(), d_pos_ex, h_pe.size() * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_pp.data(), d_pos_pr, h_pp.size() * 4, cudaMemcpyDeviceToHost));

            // Verify BOTH complete (score DESC, pos ASC) sorted order AND 0/2048 element-for-element diff!
            std::vector<float> h_se(size_t(c.M) * KEEP), h_sp(size_t(c.M) * KEEP);
            CHECK_CUDA(cudaMemcpy(h_se.data(), d_sc_ex, h_se.size() * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_sp.data(), d_sc_pr, h_sp.size() * 4, cudaMemcpyDeviceToHost));
            uint64_t order_err = 0ull;
            for (uint32_t r = 0; r < c.M; r++) {
                for (uint32_t k = 0; k < KEEP; k++) {
                    if (h_pe[r * KEEP + k] != h_pp[r * KEEP + k]) diff_cnt++;
                    if (k + 1u < KEEP) {
                        float sa = h_sp[r * KEEP + k], sb = h_sp[r * KEEP + k + 1u];
                        uint32_t pa = h_pp[r * KEEP + k], pb = h_pp[r * KEEP + k + 1u];
                        if (sa < sb || (sa == sb && pa >= pb)) order_err++;
                    }
                }
            }
            if (!ok_ex || !ok_pr || diff_cnt != 0ull || order_err != 0ull) {
                fprintf(stderr, "  [FAIL] DSA pruned Top-2048 diff=%llu order_err=%llu!\n",
                        (unsigned long long)diff_cnt, (unsigned long long)order_err);
                ok = false;
            }
            ms_ex = bench_ms(stream, 1, 5, [&]() {
                kimi_v7::launch_dsa_tc_pruned_topk_v7(
                    dq, dw, dk, d_bounds, q_start, c.M, c.L, KEEP, 0u,
                    d_pos_ex, d_sc_ex, sc, nullptr, stream);
            });
        }
        if (c.bench_scalar) {
            ms_sc = bench_ms(stream, 1, 3, [&]() {
                kimi::launch_dsa_indexer_score_topk(dq, dk, dw, c.L, KEEP, d_pos_sc, nullptr, c.M, stream);
            });
        }
        float ms_pr = bench_ms(stream, 2, 6, [&]() {
            kimi_v7::launch_dsa_tc_pruned_topk_v7(
                dq, dw, dk, d_bounds, q_start, c.M, c.L, KEEP, 1u,
                d_pos_pr, d_sc_pr, sc, nullptr, stream);
        });

        if (c.check_exact_oracle) {
            printf("  [DSA M=%3u, L=%6u] scalar: %7.2f ms | exh_TC: %6.2f ms (%.1fx) | pruned_TC: %6.2f ms "
                   "(%.1fx vs scalar, %.2fx vs exh_TC) | prune=%.1f%% | diff=%llu/%llu (EXACT!)\n",
                   c.M, c.L, ms_sc, ms_ex, ms_sc / ms_ex, ms_pr, ms_sc / ms_pr, ms_ex / ms_pr,
                   stats.prune_ratio * 100.0, (unsigned long long)diff_cnt, (unsigned long long)(uint64_t(c.M) * KEEP));
        } else {
            // Project full 256K causal prefill across 24 MLA layers (avg context L/2 = 128K -> 0.5x cost per token)
            double per_tok_ms = double(ms_pr) / double(c.M);
            double full_256k_24L_sec = per_tok_ms * 262144.0 * 0.5 * 24.0 / 1000.0;
            printf("  [DSA M=%3u, L=%6u] pruned_TC: %6.2f ms (%.3f ms/tok) | prune=%.1f%% "
                   "| projected 256K prefill (24 MLA layers): %.2f s!\n",
                   c.M, c.L, ms_pr, per_tok_ms, stats.prune_ratio * 100.0, full_256k_24L_sec);
        }

        sc.free();
        cudaFree(dq); cudaFree(dk); cudaFree(dw); cudaFree(d_bounds);
        cudaFree(d_pos_ex); cudaFree(d_sc_ex); cudaFree(d_pos_pr); cudaFree(d_sc_pr); cudaFree(d_pos_sc);
    }

    // 3c. Regression test: >2048 identical-score ties + multi-wave wave_cap_keys fallback + keep_k>2048 rejection!
    {
        uint32_t M_tie = 64u, L_tie = 10240u;  // 40 pages; force wave_pages=20 (5120 keys) -> 2-3 waves!
        uint32_t num_pages = L_tie / 256u;
        std::vector<__nv_bfloat16> h_q(M_tie * H * D, __float2bfloat16_rn(0.5f));
        std::vector<__nv_bfloat16> h_k(L_tie * D,     __float2bfloat16_rn(0.25f));
        std::vector<float>         h_w(M_tie * H,     0.1f);

        __nv_bfloat16 *dq, *dk; float *dw, *dsc; uint32_t *dpos;
        kimi_v7::DsaPageBoundsV7* d_bounds = nullptr;
        CHECK_CUDA(cudaMalloc(&dq, h_q.size() * 2));
        CHECK_CUDA(cudaMalloc(&dk, h_k.size() * 2));
        CHECK_CUDA(cudaMalloc(&dw, h_w.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_bounds, num_pages * sizeof(kimi_v7::DsaPageBoundsV7)));
        CHECK_CUDA(cudaMalloc(&dpos, M_tie * KEEP * 4));
        CHECK_CUDA(cudaMalloc(&dsc,  M_tie * KEEP * 4));
        CHECK_CUDA(cudaMemcpy(dq, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dk, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(kimi_v7::launch_dsa_build_page_bounds_v7(dk, L_tie, d_bounds, stream) ? cudaSuccess : cudaErrorUnknown);

        kimi_v7::DsaTcScratch sc_small{};
        CHECK_CUDA(sc_small.alloc(M_tie, L_tie, /*wave_pages=*/20u) ? cudaSuccess : cudaErrorUnknown);

        // Must reject keep_k > 2048!
        bool rej_ok = !kimi_v7::launch_dsa_tc_pruned_topk_v7(
            dq, dw, dk, d_bounds, L_tie - M_tie, M_tie, L_tie, 2049u, 1u, dpos, dsc, sc_small, nullptr, stream);

        // All 10,240 keys tie identically -> every page survives (>20 wave_pages -> multi-wave fallback!),
        // and deterministic lowest-pos tie-break MUST return exact [0, 1, 2, ..., 2047] for every query!
        bool tie_ok = kimi_v7::launch_dsa_tc_pruned_topk_v7(
            dq, dw, dk, d_bounds, L_tie - M_tie, M_tie, L_tie, KEEP, 1u, dpos, dsc, sc_small, nullptr, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<uint32_t> h_p(M_tie * KEEP);
        CHECK_CUDA(cudaMemcpy(h_p.data(), dpos, h_p.size() * 4, cudaMemcpyDeviceToHost));
        uint64_t bad = 0ull;
        for (uint32_t r = 0; r < M_tie; r++) {
            for (uint32_t k = 0; k < KEEP; k++) {
                if (h_p[r * KEEP + k] != k) bad++;
            }
        }
        printf("  [DSA Tie+MultiWave Regression L=%u, wave=20pg] keep_k>2048 rejected=%s | 10240-tie exact [0..2047] bad=%llu\n",
               L_tie, rej_ok ? "YES" : "NO", (unsigned long long)bad);
        if (!rej_ok || !tie_ok || bad != 0ull) {
            fprintf(stderr, "  [FAIL] DSA tie/multi-wave/keep_k>2048 regression failed!\n");
            ok = false;
        }
        sc_small.free();
        cudaFree(dq); cudaFree(dk); cudaFree(dw); cudaFree(d_bounds); cudaFree(dpos); cudaFree(dsc);
    }
    return ok;
}

// ============================================================================
// TEST 4: flash_mla_unabsorbed_v7 (256-Key L2-Tiled FlashMLA vs L3 CPU FP32 & Absorbed MLA)
// ============================================================================
static void cpu_mla_l3_ref(
    const __nv_bfloat16* q_b_out,    // [M, 16, 192]
    const __nv_bfloat16* kv_cache,   // [L, 576]
    const __nv_bfloat16* kv_b_bf16,  // [16, 256, 512]
    const __nv_bfloat16* g_raw,      // [M, 2048]
    uint32_t q_start_pos, uint32_t M, uint32_t L,
    std::vector<float>& out_f32)
{
    out_f32.assign(size_t(M) * 2048u, 0.0f);
    for (uint32_t h = 0; h < 16u; h++) {
        // Expand K_nope[L, 128] and V[L, 128] in FP32
        std::vector<float> kn(size_t(L) * 128u), vv(size_t(L) * 128u);
        for (uint32_t t = 0; t < L; t++) {
            const __nv_bfloat16* c = kv_cache + size_t(t) * 576u;
            for (uint32_t d = 0; d < 128u; d++) {
                const __nv_bfloat16* wk = kv_b_bf16 + (size_t(h) * 256u + d) * 512u;
                const __nv_bfloat16* wv = kv_b_bf16 + (size_t(h) * 256u + 128u + d) * 512u;
                float sk = 0.0f, sv = 0.0f;
                for (uint32_t l = 0; l < 512u; l++) {
                    float cv = __bfloat162float(c[l]);
                    sk = fmaf(cv, __bfloat162float(wk[l]), sk);
                    sv = fmaf(cv, __bfloat162float(wv[l]), sv);
                }
                kn[size_t(t) * 128u + d] = sk;
                vv[size_t(t) * 128u + d] = sv;
            }
        }
        // Causal softmax attention per query
        for (uint32_t q = 0; q < M; q++) {
            uint32_t qpos = q_start_pos + q;
            uint32_t nkeys = std::min(L, qpos + 1u);
            const __nv_bfloat16* qb = q_b_out + (size_t(q) * 16u + h) * 192u;
            std::vector<float> sc(nkeys);
            float mmax = -1e30f;
            for (uint32_t t = 0; t < nkeys; t++) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < 128u; d++)
                    dot = fmaf(__bfloat162float(qb[d]), kn[size_t(t) * 128u + d], dot);
                const __nv_bfloat16* kr = kv_cache + size_t(t) * 576u + 512u;
                for (uint32_t d = 0; d < 64u; d++)
                    dot = fmaf(__bfloat162float(qb[128u + d]), __bfloat162float(kr[d]), dot);
                sc[t] = dot * kimi_v7::MLA_V7_SCALE;
                if (sc[t] > mmax) mmax = sc[t];
            }
            float lsum = 0.0f;
            for (uint32_t t = 0; t < nkeys; t++) { sc[t] = expf(sc[t] - mmax); lsum += sc[t]; }
            float inv = 1.0f / lsum;
            for (uint32_t d = 0; d < 128u; d++) {
                float acc = 0.0f;
                for (uint32_t t = 0; t < nkeys; t++) acc = fmaf(sc[t], vv[size_t(t) * 128u + d], acc);
                uint32_t ch = h * 128u + d;
                float g = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[size_t(q) * 2048u + ch])));
                out_f32[size_t(q) * 2048u + ch] = (acc * inv) * g;
            }
        }
    }
}

static bool test_flash_mla_unabsorbed_v7(const kimi::LoadedLayer& l3, cudaStream_t stream) {
    printf("\n===========================================================================\n");
    printf("[4/4] flash_mla_unabsorbed_v7 — 256-Key L2-Tiled FlashMLA vs L3 CPU & Absorbed\n");
    printf("===========================================================================\n");

    bool ok = true;
    // Copy real Layer 3 kv_b_bf16 [16, 256, 512] to cudaMalloc HBM
    __nv_bfloat16* d_kvb = nullptr;
    __nv_bfloat162* d_wuv = nullptr;
    size_t sz_kvb = size_t(16u) * 256u * 512u * sizeof(__nv_bfloat16);
    CHECK_CUDA(cudaMalloc(&d_kvb, sz_kvb));
    CHECK_CUDA(cudaMalloc(&d_wuv, size_t(16u) * 256u * 128u * sizeof(__nv_bfloat162)));
    CHECK_CUDA(cudaMemcpy(d_kvb, l3.kv_b_bf16, sz_kvb, cudaMemcpyDefault));
    kimi_v5::launch_pack_wuv_coalesced(d_kvb, d_wuv, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // 4a. Exact CPU FP32 Parity on Real Layer 3 Weights (M=131, L=515, q_start=384 — tests multi-tile & non-multiple-of-64!)
    {
        uint32_t M = 131u, L = 515u, q_start = L - M;
        std::vector<__nv_bfloat16> h_qb(size_t(M) * 16u * 192u), h_kv(size_t(L) * 576u), h_g(size_t(M) * 2048u);
        fill_rand_bf16(h_qb, 4001u, 0.35f);
        fill_rand_bf16(h_kv, 4002u, 0.35f);
        fill_rand_bf16(h_g,  4003u, 0.8f);

        std::vector<__nv_bfloat16> h_kvb(16u * 256u * 512u);
        CHECK_CUDA(cudaMemcpy(h_kvb.data(), d_kvb, sz_kvb, cudaMemcpyDeviceToHost));

        std::vector<float> h_ref_f32;
        cpu_mla_l3_ref(h_qb.data(), h_kv.data(), h_kvb.data(), h_g.data(), q_start, M, L, h_ref_f32);

        __nv_bfloat16 *dqb, *dkv, *dg, *dout;
        uint8_t *dq8, *ds8;
        CHECK_CUDA(cudaMalloc(&dqb, h_qb.size() * 2));
        CHECK_CUDA(cudaMalloc(&dkv, h_kv.size() * 2));
        CHECK_CUDA(cudaMalloc(&dg,  h_g.size() * 2));
        CHECK_CUDA(cudaMalloc(&dout, M * 2048u * 2));
        CHECK_CUDA(cudaMalloc(&dq8, M * 2048u));
        CHECK_CUDA(cudaMalloc(&ds8, M * 64u));
        CHECK_CUDA(cudaMemcpy(dqb, h_qb.data(), h_qb.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dkv, h_kv.data(), h_kv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dg,  h_g.data(),  h_g.size() * 2,  cudaMemcpyHostToDevice));

        kimi_v7::FlashMlaV7Scratch sc{};
        CHECK_CUDA(kimi_v7::alloc_flash_mla_v7_scratch(sc, M, 16u) ? cudaSuccess : cudaErrorUnknown);
        bool launched = kimi_v7::launch_flash_mla_unabsorbed_v7(
            dqb, dkv, d_kvb, dg, nullptr, 0u, q_start, M, L, dout, dq8, ds8, sc, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_got_bf16(M * 2048u);
        CHECK_CUDA(cudaMemcpy(h_got_bf16.data(), dout, h_got_bf16.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> h_got_f32(h_got_bf16.size());
        for (size_t i = 0; i < h_got_bf16.size(); i++) h_got_f32[i] = __bfloat162float(h_got_bf16[i]);

        ErrStats st = compare_f32(h_ref_f32.data(), h_got_f32.data(), h_ref_f32.size());
        printf("  [L3 CPU FP32 Parity M=%u, L=%u] max_abs=%.3e rel_L2=%.3e nonfin=%llu (BF16 floor ~4e-3)\n",
               M, L, st.max_abs, st.rel_l2, (unsigned long long)st.nonfin);
        if (!launched || st.nonfin || st.rel_l2 > 1e-2) {
            fprintf(stderr, "  [FAIL] FlashMLA L3 CPU parity failed!\n");
            ok = false;
        }
        kimi_v7::free_flash_mla_v7_scratch(sc);
        cudaFree(dqb); cudaFree(dkv); cudaFree(dg); cudaFree(dout); cudaFree(dq8); cudaFree(ds8);
    }

    // 4a-bis. Sparse Union Per-Query Membership Bitmap (Disjoint + Overlapping + Zero-Eligible Canonical Zero!)
    {
        uint32_t M = 131u, L = 600u, q_start = 400u;
        // 384 sorted sparse union keys spanning 2 x 256-key tiles: positions 10..393
        uint32_t U = 384u;
        uint32_t mask_words = (U + 63u) / 64u;  // 6 uint64_t words per query
        std::vector<uint32_t> h_ak(U);
        for (uint32_t i = 0; i < U; i++) h_ak[i] = 10u + i;
        std::vector<uint64_t> h_mask(size_t(M) * mask_words, 0ull);
        for (uint32_t q = 0; q < M; q++) {
            for (uint32_t i = 0; i < U; i++) {
                bool keep = false;
                if (q < 32u)       keep = ((i & 1u) == 0u);                  // Disjoint set A (evens)
                else if (q < 64u)  keep = ((i & 1u) == 1u);                  // Disjoint set B (odds)
                else if (q < 96u)  keep = ((i % 3u == 0u) || (i % 5u == 0u));// Overlapping set C
                else               keep = false;                             // Zero eligible keys -> canonical zero!
                if (keep) h_mask[size_t(q) * mask_words + (i >> 6u)] |= (1ull << (i & 63u));
            }
        }

        std::vector<__nv_bfloat16> h_qb(size_t(M) * 16u * 192u), h_kv(size_t(L) * 576u), h_g(size_t(M) * 2048u);
        fill_rand_bf16(h_qb, 4101u, 0.35f);
        fill_rand_bf16(h_kv, 4102u, 0.35f);
        fill_rand_bf16(h_g,  4103u, 0.8f);
        std::vector<__nv_bfloat16> h_kvb(16u * 256u * 512u);
        CHECK_CUDA(cudaMemcpy(h_kvb.data(), d_kvb, sz_kvb, cudaMemcpyDeviceToHost));

        // Independent CPU FP32 reference for masked sparse union
        std::vector<float> h_ref(size_t(M) * 2048u, 0.0f);
        for (uint32_t h = 0; h < 16u; h++) {
            std::vector<float> kn(size_t(U) * 128u), vv(size_t(U) * 128u);
            for (uint32_t i = 0; i < U; i++) {
                const __nv_bfloat16* c = h_kv.data() + size_t(h_ak[i]) * 576u;
                for (uint32_t d = 0; d < 128u; d++) {
                    const __nv_bfloat16* wk = h_kvb.data() + (size_t(h) * 256u + d) * 512u;
                    const __nv_bfloat16* wv = h_kvb.data() + (size_t(h) * 256u + 128u + d) * 512u;
                    float sk = 0.0f, sv = 0.0f;
                    for (uint32_t l = 0; l < 512u; l++) {
                        float cv = __bfloat162float(c[l]);
                        sk = fmaf(cv, __bfloat162float(wk[l]), sk);
                        sv = fmaf(cv, __bfloat162float(wv[l]), sv);
                    }
                    kn[size_t(i) * 128u + d] = sk;
                    vv[size_t(i) * 128u + d] = sv;
                }
            }
            for (uint32_t q = 0; q < M; q++) {
                uint32_t qpos = q_start + q;
                const __nv_bfloat16* qb = h_qb.data() + (size_t(q) * 16u + h) * 192u;
                std::vector<float> sc(U, -1e30f);
                float mmax = -1e30f;
                for (uint32_t i = 0; i < U; i++) {
                    bool mem = ((h_mask[size_t(q) * mask_words + (i >> 6u)] >> (i & 63u)) & 1ull) != 0ull;
                    if (!mem || h_ak[i] > qpos) continue;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < 128u; d++) dot = fmaf(__bfloat162float(qb[d]), kn[size_t(i) * 128u + d], dot);
                    const __nv_bfloat16* kr = h_kv.data() + size_t(h_ak[i]) * 576u + 512u;
                    for (uint32_t d = 0; d < 64u; d++) dot = fmaf(__bfloat162float(qb[128u + d]), __bfloat162float(kr[d]), dot);
                    sc[i] = dot * kimi_v7::MLA_V7_SCALE;
                    if (sc[i] > mmax) mmax = sc[i];
                }
                if (mmax <= -1e29f) continue;  // canonical zero!
                float lsum = 0.0f;
                for (uint32_t i = 0; i < U; i++) {
                    if (sc[i] > -1e29f) { sc[i] = expf(sc[i] - mmax); lsum += sc[i]; }
                    else sc[i] = 0.0f;
                }
                float inv = 1.0f / lsum;
                for (uint32_t d = 0; d < 128u; d++) {
                    float acc = 0.0f;
                    for (uint32_t i = 0; i < U; i++) if (sc[i] > 0.0f) acc = fmaf(sc[i], vv[size_t(i) * 128u + d], acc);
                    uint32_t ch = h * 128u + d;
                    float g = 1.0f / (1.0f + expf(-__bfloat162float(h_g[size_t(q) * 2048u + ch])));
                    h_ref[size_t(q) * 2048u + ch] = (acc * inv) * g;
                }
            }
        }

        __nv_bfloat16 *dqb, *dkv, *dg, *dout;
        uint32_t *dak; uint64_t *dmask; uint8_t *dq8, *ds8;
        CHECK_CUDA(cudaMalloc(&dqb,  h_qb.size() * 2));
        CHECK_CUDA(cudaMalloc(&dkv,  h_kv.size() * 2));
        CHECK_CUDA(cudaMalloc(&dg,   h_g.size() * 2));
        CHECK_CUDA(cudaMalloc(&dak,  U * 4));
        CHECK_CUDA(cudaMalloc(&dmask, h_mask.size() * 8));
        CHECK_CUDA(cudaMalloc(&dout, M * 2048u * 2));
        CHECK_CUDA(cudaMalloc(&dq8,  M * 2048u));
        CHECK_CUDA(cudaMalloc(&ds8,  M * 64u));
        // Poison outputs with 0x7F before launch to prove 0-eligible queries overwrite with canonical zeros!
        CHECK_CUDA(cudaMemset(dout, 0x7F, M * 2048u * 2));
        CHECK_CUDA(cudaMemset(dq8,  0x7F, M * 2048u));
        CHECK_CUDA(cudaMemset(ds8,  0x7F, M * 64u));
        CHECK_CUDA(cudaMemcpy(dqb,  h_qb.data(),   h_qb.size() * 2,   cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dkv,  h_kv.data(),   h_kv.size() * 2,   cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dg,   h_g.data(),    h_g.size() * 2,    cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dak,  h_ak.data(),   U * 4,             cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dmask, h_mask.data(), h_mask.size() * 8, cudaMemcpyHostToDevice));

        kimi_v7::FlashMlaV7Scratch sc{};
        CHECK_CUDA(kimi_v7::alloc_flash_mla_v7_scratch(sc, M, 16u) ? cudaSuccess : cudaErrorUnknown);
        bool launched = kimi_v7::launch_flash_mla_unabsorbed_v7(
            dqb, dkv, d_kvb, dg, dak, U, q_start, M, L, dout, dq8, ds8, sc, stream, dmask);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_got(M * 2048u);
        std::vector<uint8_t> h_q8(M * 2048u);
        CHECK_CUDA(cudaMemcpy(h_got.data(), dout, h_got.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_q8.data(),  dq8,  h_q8.size(),      cudaMemcpyDeviceToHost));

        std::vector<float> h_got_f32(M * 2048u);
        for (size_t i = 0; i < h_got.size(); i++) h_got_f32[i] = __bfloat162float(h_got[i]);

        ErrStats st_mem = compare_f32(h_ref.data(), h_got_f32.data(), size_t(96u) * 2048u);
        uint64_t nonzero_empty = 0ull;
        for (uint32_t q = 96u; q < M; q++) {
            for (uint32_t c = 0; c < 2048u; c++) {
                uint16_t bits = 0u;
                memcpy(&bits, &h_got[size_t(q) * 2048u + c], 2);
                if (bits != 0u || h_q8[size_t(q) * 2048u + c] != 0u) nonzero_empty++;
            }
        }
        printf("  [L3 Sparse Union Mask Parity (disjoint+overlap+empty)] rel_L2=%.3e nonfin=%llu | empty_nonzero=%llu (EXACT 0!)\n",
               st_mem.rel_l2, (unsigned long long)st_mem.nonfin, (unsigned long long)nonzero_empty);
        if (!launched || st_mem.nonfin || st_mem.rel_l2 > 1e-2 || nonzero_empty != 0ull) {
            fprintf(stderr, "  [FAIL] FlashMLA sparse union membership mask / canonical zero test failed!\n");
            ok = false;
        }

        // Also test whole-block zero-eligible causal (active_keys[0] > q_last_pos) -> canonical zeros!
        CHECK_CUDA(cudaMemset(dout, 0x7F, M * 2048u * 2));
        CHECK_CUDA(cudaMemset(dq8,  0x7F, M * 2048u));
        bool launched_empty = kimi_v7::launch_flash_mla_unabsorbed_v7(
            dqb, dkv, d_kvb, dg, dak, U, /*q_start_pos=*/0u, /*M=*/8u, L, dout, dq8, ds8, sc, stream, nullptr);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(h_got.data(), dout, 8u * 2048u * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_q8.data(),  dq8,  8u * 2048u,     cudaMemcpyDeviceToHost));
        uint64_t blk_nz = 0ull;
        for (uint32_t i = 0; i < 8u * 2048u; i++) {
            uint16_t bits = 0u; memcpy(&bits, &h_got[i], 2);
            if (bits != 0u || h_q8[i] != 0u) blk_nz++;
        }
        printf("  [L3 Zero-Eligible Causal Block] launched=%s | nonzero=%llu (EXACT 0!)\n",
               launched_empty ? "YES" : "NO", (unsigned long long)blk_nz);
        if (!launched_empty || blk_nz != 0ull) {
            fprintf(stderr, "  [FAIL] FlashMLA zero-eligible block canonical zero test failed!\n");
            ok = false;
        }

        kimi_v7::free_flash_mla_v7_scratch(sc);
        cudaFree(dqb); cudaFree(dkv); cudaFree(dg); cudaFree(dak); cudaFree(dmask);
        cudaFree(dout); cudaFree(dq8); cudaFree(ds8);
    }

    // Masked sparse MLA must overwrite differently poisoned scratch and zero empty rows.
    {
        const uint32_t M = 211u;      // 3 full 64-query blocks + 19-query tail block
        const uint32_t U = 1091u;     // 4 full 256-key tiles + 67-key partial tile (18 steps, last nk=3)
        const uint32_t L = 4096u;
        const uint32_t q_start = 3500u;
        const uint32_t mask_words = (U + 63u) >> 6u;  // 18 words

        std::vector<uint32_t> h_ak(U);
        // Strictly ascending active keys exercising exact causal equality (== q_last_pos) & > q_last_pos boundaries:
        //   qb=0 q_last_pos=3563, qb=1 q_last_pos=3627, qb=2 q_last_pos=3691, qb=3 q_last_pos=3710
        for (uint32_t i = 0u; i < 960u; i++) h_ak[i] = 100u + i * 3u;          // 100..2977 (< q_start=3500)
        for (uint32_t i = 0u; i < 64u;  i++) h_ak[960u + i]  = 3563u + i;      // h_ak[960]==qb0.q_last_pos, 961..1023 > qb0
        for (uint32_t i = 0u; i < 64u;  i++) h_ak[1024u + i] = 3627u + i;      // h_ak[1024]==qb1.q_last_pos, <= 3690
        h_ak[1088u] = 3710u;                                                    // == qb3.q_last_pos (> qb2.q_last_pos)
        h_ak[1089u] = 3711u;                                                    // > qb3.q_last_pos
        h_ak[1090u] = 3712u;                                                    // > qb3.q_last_pos

        std::vector<uint64_t> h_mask(size_t(M) * mask_words, 0ull);
        auto set_bit = [&](uint32_t q, uint32_t k) {
            h_mask[size_t(q) * mask_words + (k >> 6u)] |= (1ull << (k & 63u));
        };
        // qb=0 (q=0..63, q_last_pos=3563): Tile 0 ALL ZERO, Tile 1 steps 0 & 2 active (steps 1 & 3 empty),
        //                 Tile 2 ALL ZERO (middle CTA-skip), Tile 3 step 3 hits h_ak[960]==q_last_pos + >q_last_pos!
        for (uint32_t q = 0u; q < 64u; q++) {
            for (uint32_t k = 256u; k < 320u; k += 5u) if ((k + q) % 3u == 0u) set_bit(q, k);
            for (uint32_t k = 384u; k < 448u; k += 7u) if ((k + q) % 2u == 0u) set_bit(q, k);
            for (uint32_t k = 960u; k < 1024u; k += 9u) set_bit(q, k);  // k=960 == q_last_pos, k>=969 > q_last_pos
        }
        // qb=1 (q=64..127, q_last_pos=3627): ONLY Tile 0 step 1 active; Tiles 1..4 ALL ZERO (Tile 4 first_kpos==q_last_pos!)
        for (uint32_t q = 64u; q < 128u; q++) {
            for (uint32_t k = 64u; k < 128u; k += 4u) if ((k + q) % 5u != 0u) set_bit(q, k);
        }
        // qb=2 (q=128..191, q_last_pos=3691): 0 causal keys; set non-causal bit k=1088 (3710 > 3691) to test step_first_kpos > q_last_pos skip!
        for (uint32_t q = 128u; q < 192u; q++) {
            set_bit(q, 1088u);
        }
        // qb=3 (q=192..210, q_last_pos=3710, partial tail nq=19): Tile 0 step 3, Tile 2 step 0,
        //                 Tile 4 step 0 & partial tail step 1 (h_ak[1088]==q_last_pos, h_ak[1089..1090] > q_last_pos)!
        for (uint32_t q = 192u; q < M; q++) {
            for (uint32_t k = 192u; k < 256u; k += 6u) set_bit(q, k);
            for (uint32_t k = 512u; k < 576u; k += 8u) set_bit(q, k);
            set_bit(q, 1024u + (q & 15u));
            set_bit(q, 1088u);
            set_bit(q, 1089u);
            set_bit(q, 1090u);
        }

        std::vector<__nv_bfloat16> h_qb(size_t(M) * 16u * 192u), h_kv(size_t(L) * 576u), h_g(size_t(M) * 2048u);
        fill_rand_bf16(h_qb, 4201u, 0.35f);
        fill_rand_bf16(h_kv, 4202u, 0.35f);
        fill_rand_bf16(h_g,  4203u, 0.8f);

        __nv_bfloat16 *dqb, *dkv, *dg, *dout0, *dout1;
        uint32_t *dak; uint64_t *dmask; uint8_t *dq0, *ds0, *dq1, *ds1;
        CHECK_CUDA(cudaMalloc(&dqb,   h_qb.size() * 2u));
        CHECK_CUDA(cudaMalloc(&dkv,   h_kv.size() * 2u));
        CHECK_CUDA(cudaMalloc(&dg,    h_g.size() * 2u));
        CHECK_CUDA(cudaMalloc(&dak,   U * 4u));
        CHECK_CUDA(cudaMalloc(&dmask, h_mask.size() * 8u));
        CHECK_CUDA(cudaMalloc(&dout0, size_t(M) * 2048u * 2u));
        CHECK_CUDA(cudaMalloc(&dout1, size_t(M) * 2048u * 2u));
        CHECK_CUDA(cudaMalloc(&dq0,   size_t(M) * 2048u));
        CHECK_CUDA(cudaMalloc(&ds0,   size_t(M) * 64u));
        CHECK_CUDA(cudaMalloc(&dq1,   size_t(M) * 2048u));
        CHECK_CUDA(cudaMalloc(&ds1,   size_t(M) * 64u));
        CHECK_CUDA(cudaMemcpy(dqb,   h_qb.data(),   h_qb.size() * 2u,   cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dkv,   h_kv.data(),   h_kv.size() * 2u,   cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dg,    h_g.data(),    h_g.size() * 2u,    cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dak,   h_ak.data(),   U * 4u,             cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dmask, h_mask.data(), h_mask.size() * 8u, cudaMemcpyHostToDevice));

        kimi_v7::FlashMlaV7Scratch sc{};
        CHECK_CUDA(kimi_v7::alloc_flash_mla_v7_scratch(sc, M, 8u) ? cudaSuccess : cudaErrorUnknown);

        // Run with poisoned scratch & outputs

        CHECK_CUDA(cudaMemset(sc.d_o_acc, 0x7F, size_t(sc.max_hgrp) * M * 128u * 4u));
        CHECK_CUDA(cudaMemset(sc.d_m_row, 0x7F, size_t(sc.max_hgrp) * M * 4u));
        CHECK_CUDA(cudaMemset(sc.d_l_row, 0x7F, size_t(sc.max_hgrp) * M * 4u));
        CHECK_CUDA(cudaMemset(dout0, 0x7F, size_t(M) * 2048u * 2u));
        CHECK_CUDA(cudaMemset(dq0,   0x7F, size_t(M) * 2048u));
        CHECK_CUDA(cudaMemset(ds0,   0x7F, size_t(M) * 64u));
        bool ok_s0 = kimi_v7::launch_flash_mla_unabsorbed_v7(
            dqb, dkv, d_kvb, dg, dak, U, q_start, M, L, dout0, dq0, ds0, sc, stream, dmask);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Repeat with differently poisoned scratch & outputs

        CHECK_CUDA(cudaMemset(sc.d_o_acc, 0xA5, size_t(sc.max_hgrp) * M * 128u * 4u));
        CHECK_CUDA(cudaMemset(sc.d_m_row, 0xA5, size_t(sc.max_hgrp) * M * 4u));
        CHECK_CUDA(cudaMemset(sc.d_l_row, 0xA5, size_t(sc.max_hgrp) * M * 4u));
        CHECK_CUDA(cudaMemset(dout1, 0xA5, size_t(M) * 2048u * 2u));
        CHECK_CUDA(cudaMemset(dq1,   0xA5, size_t(M) * 2048u));
        CHECK_CUDA(cudaMemset(ds1,   0xA5, size_t(M) * 64u));
        bool ok_s1 = kimi_v7::launch_flash_mla_unabsorbed_v7(
            dqb, dkv, d_kvb, dg, dak, U, q_start, M, L, dout1, dq1, ds1, sc, stream, dmask);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_o0(size_t(M) * 2048u), h_o1(size_t(M) * 2048u);
        std::vector<uint8_t> h_q0(size_t(M) * 2048u), h_q1(size_t(M) * 2048u);
        std::vector<uint8_t> h_s0(size_t(M) * 64u),   h_s1(size_t(M) * 64u);
        CHECK_CUDA(cudaMemcpy(h_o0.data(), dout0, h_o0.size() * 2u, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_o1.data(), dout1, h_o1.size() * 2u, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_q0.data(), dq0,   h_q0.size(),      cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_q1.data(), dq1,   h_q1.size(),      cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_s0.data(), ds0,   h_s0.size(),      cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_s1.data(), ds1,   h_s1.size(),      cudaMemcpyDeviceToHost));

        ErrStats es_skip = compare_bf16(h_o0.data(), h_o1.data(), h_o0.size());
        uint64_t bd_bf16 = 0ull, bd_q8 = 0ull, bd_s8 = 0ull, empty_nz = 0ull;
        for (size_t i = 0; i < h_o0.size(); i++) {
            if (memcmp(&h_o0[i], &h_o1[i], 2) != 0) bd_bf16++;
            if (h_q0[i] != h_q1[i]) bd_q8++;
        }
        for (size_t i = 0; i < h_s0.size(); i++) {
            if (h_s0[i] != h_s1[i]) bd_s8++;
        }
        for (uint32_t q = 128u; q < 192u; q++) {
            for (uint32_t c = 0u; c < 2048u; c++) {
                uint16_t bits = 0u;
                memcpy(&bits, &h_o1[size_t(q) * 2048u + c], 2);
                if (bits != 0u || h_q1[size_t(q) * 2048u + c] != 0u) empty_nz++;
            }
        }
        printf("  [L3 MLA scratch initialization (M=%u, U=%u)] ok=(%d,%d) max_abs=%.1e bitdiff(bf16=%llu, q8=%llu, s8=%llu) empty_nz=%llu (EXACT 0!)\n",
               M, U, ok_s0 ? 1 : 0, ok_s1 ? 1 : 0, es_skip.max_abs,
               (unsigned long long)bd_bf16, (unsigned long long)bd_q8, (unsigned long long)bd_s8,
               (unsigned long long)empty_nz);
        if (!ok_s0 || !ok_s1 || es_skip.nonfin != 0ull || es_skip.max_abs != 0.0 ||
            bd_bf16 != 0ull || bd_q8 != 0ull || bd_s8 != 0ull || empty_nz != 0ull) {
            fprintf(stderr, "  [FAIL] FlashMLA masked output bit-exact parity failed!\n");
            ok = false;
        }

        kimi_v7::free_flash_mla_v7_scratch(sc);
        cudaFree(dqb); cudaFree(dkv); cudaFree(dg); cudaFree(dak); cudaFree(dmask);
        cudaFree(dout0); cudaFree(dout1); cudaFree(dq0); cudaFree(ds0); cudaFree(dq1); cudaFree(ds1);
    }

    // 4b. Live GB10 Benchmark: Unabsorbed 256-Key L2-Tiled FlashMLA vs Absorbed MLA at L=8K, 32K, 64K!
    struct BenchCfg { uint32_t M; uint32_t L; };
    BenchCfg cfgs[5] = {
        {1024u, 8192u},
        {3072u, 8192u},
        {4224u, 8192u},
        {3072u, 32768u},
        {3072u, 65536u},
    };

    for (const auto& cfg : cfgs) {
        uint32_t M = cfg.M, L = cfg.L, q_start = L - M;
        __nv_bfloat16 *dqb, *dkv, *dg, *dout_u, *dout_a, *dq_abs, *dq_pe, *d_lat;
        CHECK_CUDA(cudaMalloc(&dqb,    size_t(M) * 16u * 192u * 2));
        CHECK_CUDA(cudaMalloc(&dkv,    size_t(L) * 576u * 2));
        CHECK_CUDA(cudaMalloc(&dg,     size_t(M) * 2048u * 2));
        CHECK_CUDA(cudaMalloc(&dout_u, size_t(M) * 2048u * 2));
        CHECK_CUDA(cudaMalloc(&dout_a, size_t(M) * 2048u * 2));
        CHECK_CUDA(cudaMalloc(&dq_abs, size_t(M) * 16u * 512u * 2));
        CHECK_CUDA(cudaMalloc(&dq_pe,  size_t(M) * 16u * 64u * 2));
        CHECK_CUDA(cudaMalloc(&d_lat,  size_t(M) * 16u * 512u * 2));
        CHECK_CUDA(cudaMemset(dqb, 0x3c, size_t(M) * 16u * 192u * 2));
        CHECK_CUDA(cudaMemset(dkv, 0x3c, size_t(L) * 576u * 2));
        CHECK_CUDA(cudaMemset(dg,  0x3c, size_t(M) * 2048u * 2));

        kimi_v7::FlashMlaV7Scratch sc{};
        uint32_t hgrp = (M <= 1536u) ? 16u : 4u;
        CHECK_CUDA(kimi_v7::alloc_flash_mla_v7_scratch(sc, M, hgrp) ? cudaSuccess : cudaErrorUnknown);

        // Benchmark Unabsorbed 256-Key L2-Tiled FlashMLA
        float ms_unab = bench_ms(stream, 1, 4, [&]() {
            kimi_v7::launch_flash_mla_unabsorbed_v7(
                dqb, dkv, d_kvb, dg, nullptr, 0u, q_start, M, L, dout_u, nullptr, nullptr, sc, stream);
        });

        // Benchmark Absorbed MLA Prefill (q_absorb + mla_prefill_causal + coalesced v_unabsorb)
        float ms_abs = bench_ms(stream, 1, (L >= 32768u ? 1 : 2), [&]() {
            kimi::launch_mla_absorb_q(dqb, d_kvb, dq_abs, dq_pe, nullptr, M, stream, 256u);
            kimi::launch_mla_prefill_causal(dq_abs, dq_pe, dkv, q_start, M, d_lat, stream);
            kimi_v5::launch_mla_unabsorb_v_coalesced(d_lat, d_wuv, dg, dout_a, nullptr, nullptr, M, stream);
        });

        double avg_keys = double(q_start) + 0.5 * double(M);
        double attn_flops = 16.0 * double(M) * avg_keys * 2.0 * (192.0 + 128.0);
        double exp_flops  = 2.0 * double(L) * 4096.0 * 512.0;
        double eff_tflops = (attn_flops + exp_flops) / (double(ms_unab) * 1e9);

        printf("  [L3 MLA M=%4u, L=%5u] absorbed: %8.2f ms | unabsorbed_v7: %6.2f ms (%.1fx faster!, %.1f eff TF/s, scratch=%.1f MiB)\n",
               M, L, ms_abs, ms_unab, ms_abs / ms_unab, eff_tflops, double(sc.total_bytes) / (1024.0 * 1024.0));

        kimi_v7::free_flash_mla_v7_scratch(sc);
        cudaFree(dqb); cudaFree(dkv); cudaFree(dg); cudaFree(dout_u); cudaFree(dout_a);
        cudaFree(dq_abs); cudaFree(dq_pe); cudaFree(d_lat);
    }

    // 4c. Wave D Track D-1 Verification:
    //     (1) D1-A: 4 vs 16 heads 0-ULP bit-exact parity at M=512, 1024, kv=4096
    //     (2) D1-B: Absorbed Direct Top-2048 TC Sparse MLA (launch_mla_absorbed_topk_tc_v7)
    //               1-stage & 2-stage compact CPU FP32 parity + causal boundary + 0-eligible + wuv_packed/fallback
    //     (3) Benchmark: M=1024, kv=65536, U=55000, keep_k=2048 (unabsorbed h_grp=4 vs 16 vs absorbed TC Top-2048)
    {
        // Compare groups of four heads against the full scratch capacity.
        {
            const uint32_t kv_len = 4096u;
            const uint32_t ms_hg[2] = {512u, 1024u};

            // Allocate scratch sized like production bridge (max_m=4096, max_hgrp=4 -> acc_cap fits h_grp=16 for M<=1024!)
            kimi_v7::FlashMlaV7Scratch sc_hg{};
            CHECK_CUDA(kimi_v7::alloc_flash_mla_v7_scratch(sc_hg, 4096u, 4u) ? cudaSuccess : cudaErrorUnknown);

            std::vector<__nv_bfloat16> h_kv(size_t(kv_len) * 576u);
            fill_rand_bf16(h_kv, 4301u, 0.35f);
            __nv_bfloat16* dkv = nullptr;
            CHECK_CUDA(cudaMalloc(&dkv, h_kv.size() * 2u));
            CHECK_CUDA(cudaMemcpy(dkv, h_kv.data(), h_kv.size() * 2u, cudaMemcpyHostToDevice));

            for (uint32_t M : ms_hg) {
                const uint32_t q_start = kv_len - M;
                std::vector<__nv_bfloat16> h_qb(size_t(M) * 16u * 192u), h_g(size_t(M) * 2048u);
                fill_rand_bf16(h_qb, 4310u + M, 0.35f);
                fill_rand_bf16(h_g,  4320u + M, 0.8f);

                __nv_bfloat16 *dqb, *dg, *dout0, *dout1;
                uint8_t *dq0, *ds0, *dq1, *ds1;
                CHECK_CUDA(cudaMalloc(&dqb,   h_qb.size() * 2u));
                CHECK_CUDA(cudaMalloc(&dg,    h_g.size() * 2u));
                CHECK_CUDA(cudaMalloc(&dout0, size_t(M) * 2048u * 2u));
                CHECK_CUDA(cudaMalloc(&dout1, size_t(M) * 2048u * 2u));
                CHECK_CUDA(cudaMalloc(&dq0,   size_t(M) * 2048u));
                CHECK_CUDA(cudaMalloc(&ds0,   size_t(M) * 64u));
                CHECK_CUDA(cudaMalloc(&dq1,   size_t(M) * 2048u));
                CHECK_CUDA(cudaMalloc(&ds1,   size_t(M) * 64u));
                CHECK_CUDA(cudaMemcpy(dqb, h_qb.data(), h_qb.size() * 2u, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dg,  h_g.data(),  h_g.size() * 2u,  cudaMemcpyHostToDevice));

                auto sc_ref = sc_hg;
                sc_ref.exp_hgrp_cap = 4u;
                CHECK_CUDA(cudaMemset(sc_hg.d_o_acc, 0x7F, size_t(sc_hg.acc_cap_elems) * 4u));
                CHECK_CUDA(cudaMemset(sc_hg.d_m_row, 0x7F, size_t(sc_hg.ml_cap_elems) * 4u));
                CHECK_CUDA(cudaMemset(sc_hg.d_l_row, 0x7F, size_t(sc_hg.ml_cap_elems) * 4u));
                CHECK_CUDA(cudaMemset(dout0, 0x7F, size_t(M) * 2048u * 2u));
                CHECK_CUDA(cudaMemset(dq0,   0x7F, size_t(M) * 2048u));
                CHECK_CUDA(cudaMemset(ds0,   0x7F, size_t(M) * 64u));
                bool ok0 = kimi_v7::launch_flash_mla_unabsorbed_v7(
                    dqb, dkv, d_kvb, dg, nullptr, 0u, q_start, M, kv_len, dout0, dq0, ds0, sc_ref, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream));

                CHECK_CUDA(cudaMemset(sc_hg.d_o_acc, 0xA5, size_t(sc_hg.acc_cap_elems) * 4u));
                CHECK_CUDA(cudaMemset(sc_hg.d_m_row, 0xA5, size_t(sc_hg.ml_cap_elems) * 4u));
                CHECK_CUDA(cudaMemset(sc_hg.d_l_row, 0xA5, size_t(sc_hg.ml_cap_elems) * 4u));
                CHECK_CUDA(cudaMemset(dout1, 0xA5, size_t(M) * 2048u * 2u));
                CHECK_CUDA(cudaMemset(dq1,   0xA5, size_t(M) * 2048u));
                CHECK_CUDA(cudaMemset(ds1,   0xA5, size_t(M) * 64u));
                bool ok1 = kimi_v7::launch_flash_mla_unabsorbed_v7(
                    dqb, dkv, d_kvb, dg, nullptr, 0u, q_start, M, kv_len, dout1, dq1, ds1, sc_hg, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream));

                std::vector<__nv_bfloat16> ho0(size_t(M) * 2048u), ho1(size_t(M) * 2048u);
                std::vector<uint8_t> hq0(size_t(M) * 2048u), hq1(size_t(M) * 2048u);
                std::vector<uint8_t> hs0(size_t(M) * 64u),   hs1(size_t(M) * 64u);
                CHECK_CUDA(cudaMemcpy(ho0.data(), dout0, ho0.size() * 2u, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ho1.data(), dout1, ho1.size() * 2u, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hq0.data(), dq0,   hq0.size(),      cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hq1.data(), dq1,   hq1.size(),      cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hs0.data(), ds0,   hs0.size(),      cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hs1.data(), ds1,   hs1.size(),      cudaMemcpyDeviceToHost));

                uint64_t bd_bf = 0ull, bd_q8 = 0ull, bd_s8 = 0ull;
                for (size_t i = 0; i < ho0.size(); i++) {
                    if (memcmp(&ho0[i], &ho1[i], 2) != 0) bd_bf++;
                    if (hq0[i] != hq1[i]) bd_q8++;
                }
                for (size_t i = 0; i < hs0.size(); i++) {
                    if (hs0[i] != hs1[i]) bd_s8++;
                }
                printf("  [4c-1 D1-A 4 vs 16 heads (M=%4u, kv=%u)] ok=(%d,%d) bitdiff(bf16=%llu, q8=%llu, s8=%llu) (EXACT 0!)\n",
                       M, kv_len, ok0 ? 1 : 0, ok1 ? 1 : 0,
                       (unsigned long long)bd_bf, (unsigned long long)bd_q8, (unsigned long long)bd_s8);
                if (!ok0 || !ok1 || bd_bf != 0ull || bd_q8 != 0ull || bd_s8 != 0ull) {
                    fprintf(stderr, "  [FAIL] D1-A head grouping bit-exact parity failed at M=%u!\n", M);
                    ok = false;
                }

                cudaFree(dqb); cudaFree(dg); cudaFree(dout0); cudaFree(dout1);
                cudaFree(dq0); cudaFree(ds0); cudaFree(dq1); cudaFree(ds1);
            }
            cudaFree(dkv);
            kimi_v7::free_flash_mla_v7_scratch(sc_hg);
        }

        // 4c-2. D1-B: Absorbed Direct Top-2048 TC Sparse MLA (1-stage & 2-stage compact CPU FP32 parity)
        {
            std::vector<__nv_bfloat16> h_kvb(16u * 256u * 512u);
            CHECK_CUDA(cudaMemcpy(h_kvb.data(), d_kvb, sz_kvb, cudaMemcpyDeviceToHost));

            // Pack stride-128 W_uk buffer to verify wuk_stride_rows == 128 with wuv_packed != nullptr
            std::vector<__nv_bfloat16> h_wuk128(16u * 128u * 512u);
            for (uint32_t h = 0u; h < 16u; h++) {
                memcpy(h_wuk128.data() + size_t(h) * 128u * 512u,
                       h_kvb.data()    + size_t(h) * 256u * 512u,
                       size_t(128u) * 512u * sizeof(__nv_bfloat16));
            }
            __nv_bfloat16* d_wuk128 = nullptr;
            CHECK_CUDA(cudaMalloc(&d_wuk128, h_wuk128.size() * 2u));
            CHECK_CUDA(cudaMemcpy(d_wuk128, h_wuk128.data(), h_wuk128.size() * 2u, cudaMemcpyHostToDevice));

            // Independent unabsorbed CPU FP32 reference for sparse Top-K attention
            auto run_cpu_sparse_ref = [&](
                const std::vector<__nv_bfloat16>& h_qb,
                const std::vector<__nv_bfloat16>& h_kv,
                const std::vector<__nv_bfloat16>& h_g,
                const std::vector<uint32_t>&      h_topk,
                const uint32_t*                   h_p2u,
                uint32_t M, uint32_t kv_len, uint32_t kv_rows, uint32_t keep_k, uint32_t q_start,
                std::vector<float>& out_f32)
            {
                out_f32.assign(size_t(M) * 2048u, 0.0f);
                std::vector<float> kn(size_t(kv_rows) * 128u), vv(size_t(kv_rows) * 128u);
                std::vector<float> sc(keep_k);
                std::vector<uint32_t> uidx_buf(keep_k);
                for (uint32_t h = 0u; h < 16u; h++) {
                    for (uint32_t u = 0u; u < kv_rows; u++) {
                        const __nv_bfloat16* c = h_kv.data() + size_t(u) * 576u;
                        for (uint32_t d = 0u; d < 128u; d++) {
                            const __nv_bfloat16* wk = h_kvb.data() + (size_t(h) * 256u + d) * 512u;
                            const __nv_bfloat16* wv = h_kvb.data() + (size_t(h) * 256u + 128u + d) * 512u;
                            float sk = 0.0f, sv = 0.0f;
                            for (uint32_t l = 0u; l < 512u; l++) {
                                float cv = __bfloat162float(c[l]);
                                sk = fmaf(cv, __bfloat162float(wk[l]), sk);
                                sv = fmaf(cv, __bfloat162float(wv[l]), sv);
                            }
                            kn[size_t(u) * 128u + d] = sk;
                            vv[size_t(u) * 128u + d] = sv;
                        }
                    }
                    for (uint32_t q = 0u; q < M; q++) {
                        const uint32_t q_pos = q_start + q;
                        const __nv_bfloat16* qb = h_qb.data() + (size_t(q) * 16u + h) * 192u;
                        float mmax = -INFINITY;
                        uint32_t nvalid = 0u;
                        for (uint32_t k = 0u; k < keep_k; k++) {
                            uint32_t kp = h_topk[size_t(q) * keep_k + k];
                            if (kp == 0xFFFFFFFFu || kp >= kv_len || kp > q_pos) {
                                sc[k] = -INFINITY;
                                uidx_buf[k] = 0xFFFFFFFFu;
                                continue;
                            }
                            uint32_t u = h_p2u ? h_p2u[kp] : kp;
                            if (u == 0xFFFFFFFFu || u >= kv_rows) {
                                sc[k] = -INFINITY;
                                uidx_buf[k] = 0xFFFFFFFFu;
                                continue;
                            }
                            uidx_buf[k] = u;
                            float dot = 0.0f;
                            const float* kn_u = kn.data() + size_t(u) * 128u;
                            for (uint32_t d = 0u; d < 128u; d++) {
                                dot = fmaf(__bfloat162float(qb[d]), kn_u[d], dot);
                            }
                            const __nv_bfloat16* kr = h_kv.data() + size_t(u) * 576u + 512u;
                            for (uint32_t d = 0u; d < 64u; d++) {
                                dot = fmaf(__bfloat162float(qb[128u + d]), __bfloat162float(kr[d]), dot);
                            }
                            float s = dot * kimi_v7::MLA_V7_SCALE;
                            sc[k] = s;
                            if (nvalid == 0u || s > mmax) mmax = s;
                            nvalid++;
                        }
                        if (nvalid == 0u) continue;
                        float lsum = 0.0f;
                        for (uint32_t k = 0u; k < keep_k; k++) {
                            if (uidx_buf[k] != 0xFFFFFFFFu) {
                                sc[k] = (sc[k] == mmax) ? 1.0f : expf(sc[k] - mmax);
                                lsum += sc[k];
                            } else {
                                sc[k] = 0.0f;
                            }
                        }
                        float inv = 1.0f / lsum;
                        for (uint32_t d = 0u; d < 128u; d++) {
                            float acc = 0.0f;
                            for (uint32_t k = 0u; k < keep_k; k++) {
                                if (uidx_buf[k] != 0xFFFFFFFFu) {
                                    acc = fmaf(sc[k], vv[size_t(uidx_buf[k]) * 128u + d], acc);
                                }
                            }
                            uint32_t ch = h * 128u + d;
                            float gv = 1.0f / (1.0f + expf(-__bfloat162float(h_g[size_t(q) * 2048u + ch])));
                            out_f32[size_t(q) * 2048u + ch] = (acc * inv) * gv;
                        }
                    }
                }
            };

            struct StageCfg {
                const char* name;
                bool     two_stage;
                uint32_t M;
                uint32_t kv_len;
                uint32_t kv_rows;
                uint32_t keep_k;
                uint32_t seed;
            };
            StageCfg scfgs[2] = {
                {"1-stage direct",  false, 131u,  4096u, 4096u, 2048u, 4401u},
                {"2-stage compact", true,  131u, 16384u, 3000u, 2048u, 4501u},
            };

            for (const auto& scfg : scfgs) {
                const uint32_t M       = scfg.M;
                const uint32_t kv_len  = scfg.kv_len;
                const uint32_t kv_rows = scfg.kv_rows;
                const uint32_t keep_k  = scfg.keep_k;
                const uint32_t q_start = kv_len - M - 4u;  // leaves kv_len - 4..kv_len - 1 strictly > all q_pos!
                const uint32_t n_valid_q = 120u;           // rows 120..130 are 0-eligible (canonical zero)!

                std::vector<__nv_bfloat16> h_qb(size_t(M) * 16u * 192u);
                std::vector<__nv_bfloat16> h_kv(size_t(kv_rows) * 576u);
                std::vector<__nv_bfloat16> h_g(size_t(M) * 2048u);
                fill_rand_bf16(h_qb, scfg.seed,      0.35f);
                fill_rand_bf16(h_kv, scfg.seed + 1u, 0.35f);
                fill_rand_bf16(h_g,  scfg.seed + 2u, 0.8f);

                std::vector<uint32_t> h_p2u;
                std::vector<uint32_t> h_pool;
                if (scfg.two_stage) {
                    h_p2u.assign(kv_len, 0xFFFFFFFFu);
                    // Put all causal boundary positions [q_start .. q_start + M] + non-causal sentinel (kv_len - 1)
                    // plus evenly spaced historical positions into compact kv_rows = 3000!
                    std::vector<uint32_t> active;
                    active.reserve(kv_rows);
                    for (uint32_t p = q_start; p <= q_start + M; p++) active.push_back(p);
                    active.push_back(kv_len - 1u);
                    uint32_t rem = kv_rows - uint32_t(active.size());
                    for (uint32_t i = 0u; i < rem; i++) {
                        uint32_t p = (i * (q_start - 1u)) / rem;
                        active.push_back(p);
                    }
                    std::sort(active.begin(), active.end());
                    active.erase(std::unique(active.begin(), active.end()), active.end());
                    for (uint32_t p = 0u; active.size() < kv_rows && p < q_start; p++) {
                        if (!std::binary_search(active.begin(), active.end(), p)) active.push_back(p);
                    }
                    std::sort(active.begin(), active.end());
                    for (uint32_t u = 0u; u < uint32_t(active.size()); u++) {
                        h_p2u[active[u]] = u;
                        if (active[u] < q_start) h_pool.push_back(active[u]);
                    }
                } else {
                    h_pool.reserve(q_start);
                    for (uint32_t p = 0u; p < q_start; p++) h_pool.push_back(p);
                }

                // Place a large sentinel on non-causal key (kv_len - 1) so any causal masking leak immediately fails!
                const uint32_t noncausal_pos  = kv_len - 1u;
                const uint32_t noncausal_uidx = scfg.two_stage ? h_p2u[noncausal_pos] : noncausal_pos;
                for (uint32_t d = 0u; d < 576u; d++) {
                    h_kv[size_t(noncausal_uidx) * 576u + d] = __float2bfloat16_rn(3.5f);
                }

                std::vector<uint32_t> h_topk(size_t(M) * keep_k, 0xFFFFFFFFu);
                std::mt19937 rng(scfg.seed + 10u);
                for (uint32_t q = 0u; q < M; q++) {
                    const uint32_t q_pos = q_start + q;
                    if (q >= n_valid_q) {
                        // 0-eligible query rows: half all-0xFFFFFFFFu, half strictly non-causal (> q_pos)!
                        if ((q & 1u) != 0u) {
                            for (uint32_t k = 0u; k < keep_k; k++) {
                                h_topk[size_t(q) * keep_k + k] = (k & 1u) ? (q_pos + 1u) : noncausal_pos;
                            }
                        }
                        continue;
                    }
                    // Slot 0: exact causal boundary key_pos == q_pos (MUST be included!)
                    h_topk[size_t(q) * keep_k + 0u] = q_pos;
                    // Slot 1: exact non-causal boundary key_pos == q_pos + 1 (MUST be excluded!)
                    h_topk[size_t(q) * keep_k + 1u] = q_pos + 1u;
                    // Slot 2: large-sentinel non-causal key (MUST be excluded!)
                    h_topk[size_t(q) * keep_k + 2u] = noncausal_pos;
                    // Slot 3: invalid sentinel 0xFFFFFFFFu
                    h_topk[size_t(q) * keep_k + 3u] = 0xFFFFFFFFu;
                    // Slots 32..47: entire 16-key tile of 0xFFFFFFFFu (exercises fast-skip!)
                    // Remaining slots: deterministic historical positions + scattered 0xFFFFFFFFu
                    const uint32_t pool_sz = uint32_t(h_pool.size());
                    for (uint32_t k = 4u; k < keep_k; k++) {
                        if (k >= 32u && k < 48u) {
                            h_topk[size_t(q) * keep_k + k] = 0xFFFFFFFFu;
                        } else if ((k % 37u) == 0u) {
                            h_topk[size_t(q) * keep_k + k] = 0xFFFFFFFFu;
                        } else {
                            h_topk[size_t(q) * keep_k + k] = h_pool[(q * 97u + k * 13u + (rng() & 7u)) % pool_sz];
                        }
                    }
                }

                std::vector<float> h_ref_f32;
                run_cpu_sparse_ref(h_qb, h_kv, h_g, h_topk,
                                   scfg.two_stage ? h_p2u.data() : nullptr,
                                   M, kv_len, kv_rows, keep_k, q_start, h_ref_f32);

                __nv_bfloat16 *dqb, *dkv, *dg, *dq_abs, *do_abs, *dout_p, *dout_fb, *dout_s128;
                uint32_t *dtopk, *dp2u = nullptr;
                uint8_t *dq8_p, *ds8_p, *dq8_fb, *ds8_fb;
                CHECK_CUDA(cudaMalloc(&dqb,       h_qb.size() * 2u));
                CHECK_CUDA(cudaMalloc(&dkv,       h_kv.size() * 2u));
                CHECK_CUDA(cudaMalloc(&dg,        h_g.size() * 2u));
                CHECK_CUDA(cudaMalloc(&dtopk,     h_topk.size() * 4u));
                CHECK_CUDA(cudaMalloc(&dq_abs,    size_t(M) * 16u * 512u * 2u));
                CHECK_CUDA(cudaMalloc(&do_abs,    size_t(M) * 16u * 512u * 2u));
                CHECK_CUDA(cudaMalloc(&dout_p,    size_t(M) * 2048u * 2u));
                CHECK_CUDA(cudaMalloc(&dout_fb,   size_t(M) * 2048u * 2u));
                CHECK_CUDA(cudaMalloc(&dout_s128, size_t(M) * 2048u * 2u));
                CHECK_CUDA(cudaMalloc(&dq8_p,     size_t(M) * 2048u));
                CHECK_CUDA(cudaMalloc(&ds8_p,     size_t(M) * 64u));
                CHECK_CUDA(cudaMalloc(&dq8_fb,    size_t(M) * 2048u));
                CHECK_CUDA(cudaMalloc(&ds8_fb,    size_t(M) * 64u));
                if (scfg.two_stage) {
                    CHECK_CUDA(cudaMalloc(&dp2u, h_p2u.size() * 4u));
                    CHECK_CUDA(cudaMemcpy(dp2u, h_p2u.data(), h_p2u.size() * 4u, cudaMemcpyHostToDevice));
                }
                CHECK_CUDA(cudaMemcpy(dqb,   h_qb.data(),   h_qb.size() * 2u,   cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dkv,   h_kv.data(),   h_kv.size() * 2u,   cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dg,    h_g.data(),    h_g.size() * 2u,    cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dtopk, h_topk.data(), h_topk.size() * 4u, cudaMemcpyHostToDevice));

                // Poison outputs before launch to prove 0-eligible rows overwrite with canonical zeros!
                CHECK_CUDA(cudaMemset(dout_p,    0x7F, size_t(M) * 2048u * 2u));
                CHECK_CUDA(cudaMemset(dq8_p,     0x7F, size_t(M) * 2048u));
                CHECK_CUDA(cudaMemset(ds8_p,     0x7F, size_t(M) * 64u));
                CHECK_CUDA(cudaMemset(dout_fb,   0xA5, size_t(M) * 2048u * 2u));
                CHECK_CUDA(cudaMemset(dq8_fb,    0xA5, size_t(M) * 2048u));
                CHECK_CUDA(cudaMemset(ds8_fb,    0xA5, size_t(M) * 64u));
                CHECK_CUDA(cudaMemset(dout_s128, 0x5A, size_t(M) * 2048u * 2u));

                // Path A: wuv_packed != nullptr (wuk_stride_rows = 256)
                bool ok_p = kimi_v7::launch_mla_absorbed_topk_tc_v7(
                    dqb, dkv, d_kvb, d_wuv, dg, dtopk, dp2u,
                    M, kv_len, kv_rows, keep_k, q_start,
                    dq_abs, do_abs, dout_p, dq8_p, ds8_p, 256u, stream);
                // Path B: wuv_packed == nullptr fallback (wuk_stride_rows = 256)
                bool ok_fb = kimi_v7::launch_mla_absorbed_topk_tc_v7(
                    dqb, dkv, d_kvb, nullptr, dg, dtopk, dp2u,
                    M, kv_len, kv_rows, keep_k, q_start,
                    dq_abs, do_abs, dout_fb, dq8_fb, ds8_fb, 256u, stream);
                // Path C: wuv_packed != nullptr with wuk_stride_rows = 128
                bool ok_s128 = kimi_v7::launch_mla_absorbed_topk_tc_v7(
                    dqb, dkv, d_wuk128, d_wuv, dg, dtopk, dp2u,
                    M, kv_len, kv_rows, keep_k, q_start,
                    dq_abs, do_abs, dout_s128, nullptr, nullptr, 128u, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream));

                std::vector<__nv_bfloat16> h_out_p(size_t(M) * 2048u), h_out_fb(size_t(M) * 2048u), h_out_s128(size_t(M) * 2048u);
                std::vector<uint8_t> h_q8_p(size_t(M) * 2048u), h_q8_fb(size_t(M) * 2048u);
                std::vector<uint8_t> h_s8_p(size_t(M) * 64u),   h_s8_fb(size_t(M) * 64u);
                CHECK_CUDA(cudaMemcpy(h_out_p.data(),    dout_p,    h_out_p.size() * 2u,    cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_out_fb.data(),   dout_fb,   h_out_fb.size() * 2u,   cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_out_s128.data(), dout_s128, h_out_s128.size() * 2u, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_q8_p.data(),     dq8_p,     h_q8_p.size(),          cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_q8_fb.data(),    dq8_fb,    h_q8_fb.size(),         cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_s8_p.data(),     ds8_p,     h_s8_p.size(),          cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_s8_fb.data(),    ds8_fb,    h_s8_fb.size(),         cudaMemcpyDeviceToHost));

                std::vector<float> h_got_f32(size_t(M) * 2048u);
                for (size_t i = 0; i < h_out_p.size(); i++) h_got_f32[i] = __bfloat162float(h_out_p[i]);

                // Independent per-32 MXFP8 quantization oracle (UE8M0 scale + OCP E4M3FN dequant)
                auto host_act_scale_ue8m0 = [](float amax) -> uint8_t {
                    float v = std::fmax(amax, 1e-4f) * (1.0f / 448.0f);
                    uint32_t b = 0u;
                    memcpy(&b, &v, 4);
                    uint32_t sb = ((b >> 23u) & 0xFFu) + (((b & 0x7FFFFFu) != 0u) ? 1u : 0u);
                    return static_cast<uint8_t>(sb);
                };
                auto host_dequant_e4m3_ue8m0 = [](uint8_t q_byte, uint8_t s_byte) -> float {
                    const uint32_t exp  = (q_byte >> 3u) & 0xFu;
                    const uint32_t mant = q_byte & 0x7u;
                    if (exp == 15u && mant == 7u) return NAN;
                    const float sign = (q_byte & 0x80u) ? -1.0f : 1.0f;
                    const float val  = (exp == 0u)
                        ? (sign * std::ldexp(float(mant), -9))
                        : (sign * std::ldexp(1.0f + float(mant) * 0.125f, int(exp) - 7));
                    return val * std::ldexp(1.0f, int(s_byte) - 127);
                };

                const uint8_t zero_sb = host_act_scale_ue8m0(0.0f);
                std::vector<float> h_deq_f32(size_t(n_valid_q) * 2048u);
                uint64_t mxfp8_scale_bad = 0ull, empty_scale_bad = 0ull;
                for (uint32_t q = 0u; q < n_valid_q; q++) {
                    for (uint32_t blk = 0u; blk < 64u; blk++) {
                        float amax_ref = 0.0f;
                        const uint8_t sb_got = h_s8_p[size_t(q) * 64u + blk];
                        if (sb_got > 254u) mxfp8_scale_bad++;
                        for (uint32_t j = 0u; j < 32u; j++) {
                            size_t idx = size_t(q) * 2048u + blk * 32u + j;
                            amax_ref = std::fmax(amax_ref, std::fabs(h_got_f32[idx]));
                            h_deq_f32[idx] = host_dequant_e4m3_ue8m0(h_q8_p[idx], sb_got);
                        }
                        const uint8_t sb_exp = host_act_scale_ue8m0(amax_ref);
                        int diff_sb = int(sb_got) - int(sb_exp);
                        if (diff_sb < -1 || diff_sb > 1) mxfp8_scale_bad++;
                    }
                }
                ErrStats st_mxfp8 = compare_f32(h_ref_f32.data(), h_deq_f32.data(), size_t(n_valid_q) * 2048u);

                ErrStats st_abs = compare_f32(h_ref_f32.data(), h_got_f32.data(), size_t(n_valid_q) * 2048u);
                uint64_t empty_nz = 0ull, bd_fb = 0ull, bd_s128 = 0ull;
                for (uint32_t q = n_valid_q; q < M; q++) {
                    for (uint32_t blk = 0u; blk < 64u; blk++) {
                        if (h_s8_p[size_t(q) * 64u + blk] != zero_sb ||
                            h_s8_fb[size_t(q) * 64u + blk] != zero_sb) {
                            empty_scale_bad++;
                        }
                    }
                    for (uint32_t c = 0u; c < 2048u; c++) {
                        uint16_t b0 = 0u, b1 = 0u;
                        memcpy(&b0, &h_out_p[size_t(q) * 2048u + c], 2);
                        memcpy(&b1, &h_out_fb[size_t(q) * 2048u + c], 2);
                        if (b0 != 0u || b1 != 0u ||
                            h_q8_p[size_t(q) * 2048u + c] != 0u ||
                            h_q8_fb[size_t(q) * 2048u + c] != 0u) {
                            empty_nz++;
                        }
                    }
                }
                for (size_t i = 0; i < h_out_p.size(); i++) {
                    if (memcmp(&h_out_p[i], &h_out_fb[i], 2) != 0 || h_q8_p[i] != h_q8_fb[i]) bd_fb++;
                    if (memcmp(&h_out_p[i], &h_out_s128[i], 2) != 0) bd_s128++;
                }
                for (size_t i = 0; i < h_s8_p.size(); i++) {
                    if (h_s8_p[i] != h_s8_fb[i]) bd_fb++;
                }

                printf("  [4c-2 D1-B Absorbed TC Top-2048 (%-15s) M=%u, kv=%5u, rows=%4u] ok=(%d,%d,%d) "
                       "rel_L2=%.3e max_abs=%.3e nonfin=%llu | mxfp8(rel_L2=%.3e, nf=%llu, sbad=%llu, esbad=%llu) "
                       "| empty_nz=%llu | wuv_fb_bd=%llu s128_bd=%llu\n",
                       scfg.name, M, kv_len, kv_rows,
                       ok_p ? 1 : 0, ok_fb ? 1 : 0, ok_s128 ? 1 : 0,
                       st_abs.rel_l2, st_abs.max_abs, (unsigned long long)st_abs.nonfin,
                       st_mxfp8.rel_l2, (unsigned long long)st_mxfp8.nonfin,
                       (unsigned long long)mxfp8_scale_bad, (unsigned long long)empty_scale_bad,
                       (unsigned long long)empty_nz, (unsigned long long)bd_fb, (unsigned long long)bd_s128);
                if (!ok_p || !ok_fb || !ok_s128 || st_abs.nonfin != 0ull ||
                    st_abs.rel_l2 > 4e-3 || st_mxfp8.nonfin != 0ull || st_mxfp8.rel_l2 > 4e-2 ||
                    mxfp8_scale_bad != 0ull || empty_scale_bad != 0ull ||
                    empty_nz != 0ull || bd_fb != 0ull || bd_s128 != 0ull) {
                    fprintf(stderr, "  [FAIL] D1-B Absorbed TC Top-2048 parity failed for %s!\n", scfg.name);
                    ok = false;
                }

                if (dp2u) cudaFree(dp2u);
                cudaFree(dqb); cudaFree(dkv); cudaFree(dg); cudaFree(dtopk);
                cudaFree(dq_abs); cudaFree(do_abs); cudaFree(dout_p); cudaFree(dout_fb); cudaFree(dout_s128);
                cudaFree(dq8_p); cudaFree(ds8_p); cudaFree(dq8_fb); cudaFree(ds8_fb);
            }

            // 4c-2b. Compact tail & OOB/validation edge test:
            //        keep_k = 17 (partial BN=16 tail), unmapped key (0xFFFFFFFFu), OOB uidx == kv_rows,
            //        tail-only single valid key, 0-eligible row, + launch guard rejections!
            {
                const uint32_t M       = 19u;
                const uint32_t kv_len  = 256u;
                const uint32_t kv_rows = 32u;
                const uint32_t keep_k  = 17u;
                const uint32_t q_start = 200u;

                std::vector<__nv_bfloat16> h_qb(size_t(M) * 16u * 192u);
                std::vector<__nv_bfloat16> h_kv(size_t(kv_rows) * 576u);
                std::vector<__nv_bfloat16> h_g(size_t(M) * 2048u);
                fill_rand_bf16(h_qb, 4601u, 0.35f);
                fill_rand_bf16(h_kv, 4602u, 0.35f);
                fill_rand_bf16(h_g,  4603u, 0.8f);

                std::vector<uint32_t> h_p2u(kv_len, 0xFFFFFFFFu);
                for (uint32_t u = 0u; u < kv_rows; u++) {
                    h_p2u[u * 4u] = u;  // 0, 4, 8, ..., 124 -> valid compact rows 0..31
                }
                const uint32_t unmapped_pos = 1u;     // h_p2u[1] == 0xFFFFFFFFu
                const uint32_t oob_uidx_pos = 2u;     // h_p2u[2] == kv_rows (OOB compact uidx guard!)
                h_p2u[oob_uidx_pos] = kv_rows;

                std::vector<uint32_t> h_topk(size_t(M) * keep_k, 0xFFFFFFFFu);
                for (uint32_t q = 0u; q < M; q++) {
                    if (q == M - 1u) {
                        // Row 18: 0-eligible via unmapped + OOB uidx + non-causal!
                        h_topk[size_t(q) * keep_k + 0u]  = unmapped_pos;
                        h_topk[size_t(q) * keep_k + 1u]  = oob_uidx_pos;
                        h_topk[size_t(q) * keep_k + 16u] = q_start + q + 1u;
                    } else if (q == M - 2u) {
                        // Row 17: ONLY slot 16 (the partial BN=16 tail slot!) is valid!
                        h_topk[size_t(q) * keep_k + 0u]  = unmapped_pos;
                        h_topk[size_t(q) * keep_k + 1u]  = oob_uidx_pos;
                        h_topk[size_t(q) * keep_k + 16u] = 12u;  // mapped to uidx=3
                    } else {
                        h_topk[size_t(q) * keep_k + 0u]  = unmapped_pos;
                        h_topk[size_t(q) * keep_k + 1u]  = oob_uidx_pos;
                        h_topk[size_t(q) * keep_k + 2u]  = q_start + q + 1u;  // non-causal
                        for (uint32_t k = 3u; k < keep_k; k++) {
                            h_topk[size_t(q) * keep_k + k] = ((q + k) % kv_rows) * 4u;
                        }
                    }
                }

                std::vector<float> h_ref_edge;
                run_cpu_sparse_ref(h_qb, h_kv, h_g, h_topk, h_p2u.data(),
                                   M, kv_len, kv_rows, keep_k, q_start, h_ref_edge);

                __nv_bfloat16 *dqb, *dkv, *dg, *dq_abs, *do_abs, *dout;
                uint32_t *dtopk, *dp2u;
                uint8_t *dq8, *ds8;
                CHECK_CUDA(cudaMalloc(&dqb,    h_qb.size() * 2u));
                CHECK_CUDA(cudaMalloc(&dkv,    h_kv.size() * 2u));
                CHECK_CUDA(cudaMalloc(&dg,     h_g.size() * 2u));
                CHECK_CUDA(cudaMalloc(&dtopk,  h_topk.size() * 4u));
                CHECK_CUDA(cudaMalloc(&dp2u,   h_p2u.size() * 4u));
                CHECK_CUDA(cudaMalloc(&dq_abs, size_t(M) * 16u * 512u * 2u));
                CHECK_CUDA(cudaMalloc(&do_abs, size_t(M) * 16u * 512u * 2u));
                CHECK_CUDA(cudaMalloc(&dout,   size_t(M) * 2048u * 2u));
                CHECK_CUDA(cudaMalloc(&dq8,    size_t(M) * 2048u));
                CHECK_CUDA(cudaMalloc(&ds8,    size_t(M) * 64u));
                CHECK_CUDA(cudaMemcpy(dqb,   h_qb.data(),   h_qb.size() * 2u,   cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dkv,   h_kv.data(),   h_kv.size() * 2u,   cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dg,    h_g.data(),    h_g.size() * 2u,    cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dtopk, h_topk.data(), h_topk.size() * 4u, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dp2u,  h_p2u.data(),  h_p2u.size() * 4u,  cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(dout, 0x7F, size_t(M) * 2048u * 2u));
                CHECK_CUDA(cudaMemset(dq8,  0x7F, size_t(M) * 2048u));
                CHECK_CUDA(cudaMemset(ds8,  0x7F, size_t(M) * 64u));

                // Parameter & alignment rejection checks
                bool rej_keepk = !kimi_v7::launch_mla_absorbed_topk_tc_v7(
                    dqb, dkv, d_kvb, d_wuv, dg, dtopk, dp2u, M, kv_len, kv_rows, 2049u, q_start,
                    dq_abs, do_abs, dout, dq8, ds8, 256u, stream);
                bool rej_halfq = !kimi_v7::launch_mla_absorbed_topk_tc_v7(
                    dqb, dkv, d_kvb, d_wuv, dg, dtopk, dp2u, M, kv_len, kv_rows, keep_k, q_start,
                    dq_abs, do_abs, dout, dq8, nullptr, 256u, stream);
                bool rej_align = !kimi_v7::launch_mla_absorbed_topk_tc_v7(
                    dqb + 1, dkv, d_kvb, d_wuv, dg, dtopk, dp2u, M, kv_len, kv_rows, keep_k, q_start,
                    dq_abs, do_abs, dout, dq8, ds8, 256u, stream);

                bool ok_edge = kimi_v7::launch_mla_absorbed_topk_tc_v7(
                    dqb, dkv, d_wuk128, d_wuv, dg, dtopk, dp2u,
                    M, kv_len, kv_rows, keep_k, q_start,
                    dq_abs, do_abs, dout, dq8, ds8, 128u, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream));

                std::vector<__nv_bfloat16> h_out_e(size_t(M) * 2048u);
                std::vector<uint8_t> h_q8_e(size_t(M) * 2048u);
                CHECK_CUDA(cudaMemcpy(h_out_e.data(), dout, h_out_e.size() * 2u, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_q8_e.data(),  dq8,  h_q8_e.size(),       cudaMemcpyDeviceToHost));
                std::vector<float> h_got_e(h_out_e.size());
                for (size_t i = 0; i < h_out_e.size(); i++) h_got_e[i] = __bfloat162float(h_out_e[i]);

                ErrStats st_e = compare_f32(h_ref_edge.data(), h_got_e.data(), size_t(M - 1u) * 2048u);
                uint64_t emp_e = 0ull;
                for (uint32_t c = 0u; c < 2048u; c++) {
                    uint16_t bits = 0u;
                    memcpy(&bits, &h_out_e[size_t(M - 1u) * 2048u + c], 2);
                    if (bits != 0u || h_q8_e[size_t(M - 1u) * 2048u + c] != 0u) emp_e++;
                }
                printf("  [4c-2b D1-B Edge keep_k=17 + unmapped + uidx==kv_rows + guards] ok=%d rej=(%d,%d,%d) "
                       "rel_L2=%.3e nonfin=%llu empty_nz=%llu\n",
                       ok_edge ? 1 : 0, rej_keepk ? 1 : 0, rej_halfq ? 1 : 0, rej_align ? 1 : 0,
                       st_e.rel_l2, (unsigned long long)st_e.nonfin, (unsigned long long)emp_e);
                if (!ok_edge || !rej_keepk || !rej_halfq || !rej_align ||
                    st_e.nonfin != 0ull || st_e.rel_l2 > 4e-3 || emp_e != 0ull) {
                    fprintf(stderr, "  [FAIL] D1-B compact tail/OOB/guard edge test failed!\n");
                    ok = false;
                }

                cudaFree(dqb); cudaFree(dkv); cudaFree(dg); cudaFree(dtopk); cudaFree(dp2u);
                cudaFree(dq_abs); cudaFree(do_abs); cudaFree(dout); cudaFree(dq8); cudaFree(ds8);
            }
            cudaFree(d_wuk128);
        }

        // 4c-3. Benchmark: M=1024, kv=65536, U=55000, keep_k=2048
        //       Unabsorbed sparse-union (h_grp=4 vs h_grp=16) vs Absorbed TC Direct Top-2048 (1-stage & 2-stage)
        {
            const uint32_t M      = 1024u;
            const uint32_t kv_len = 65536u;
            const uint32_t U      = 55000u;
            const uint32_t keep_k = 2048u;
            const uint32_t q_start = kv_len - M;
            const uint32_t mask_words = (U + 63u) >> 6u;

            std::vector<uint32_t> h_ak(U);
            std::vector<uint32_t> h_p2u(kv_len, 0xFFFFFFFFu);
            for (uint32_t i = 0u; i < U; i++) {
                uint32_t pos = uint32_t((uint64_t(i) * uint64_t(kv_len - 1u)) / uint64_t(U - 1u));
                h_ak[i] = pos;
                h_p2u[pos] = i;
            }
            std::vector<uint32_t> h_topk(size_t(M) * keep_k);
            std::vector<uint64_t> h_mask(size_t(M) * mask_words, 0ull);
            for (uint32_t q = 0u; q < M; q++) {
                const uint32_t base_u = (q * 53u) % (U - keep_k);
                for (uint32_t k = 0u; k < keep_k; k++) {
                    uint32_t u = (base_u + k * 19u) % U;
                    h_topk[size_t(q) * keep_k + k] = h_ak[u];
                    h_mask[size_t(q) * mask_words + (u >> 6u)] |= (1ull << (u & 63u));
                }
            }

            __nv_bfloat16 *dqb, *dkv, *dg, *dout, *dq_abs, *do_abs;
            uint32_t *dak, *dtopk, *dp2u;
            uint64_t *dmask;
            CHECK_CUDA(cudaMalloc(&dqb,    size_t(M) * 16u * 192u * 2u));
            CHECK_CUDA(cudaMalloc(&dkv,    size_t(kv_len) * 576u * 2u));
            CHECK_CUDA(cudaMalloc(&dg,     size_t(M) * 2048u * 2u));
            CHECK_CUDA(cudaMalloc(&dout,   size_t(M) * 2048u * 2u));
            CHECK_CUDA(cudaMalloc(&dq_abs, size_t(M) * 16u * 512u * 2u));
            CHECK_CUDA(cudaMalloc(&do_abs, size_t(M) * 16u * 512u * 2u));
            CHECK_CUDA(cudaMalloc(&dak,    size_t(U) * 4u));
            CHECK_CUDA(cudaMalloc(&dtopk,  h_topk.size() * 4u));
            CHECK_CUDA(cudaMalloc(&dp2u,   h_p2u.size() * 4u));
            CHECK_CUDA(cudaMalloc(&dmask,  h_mask.size() * 8u));

            CHECK_CUDA(cudaMemset(dqb, 0x3c, size_t(M) * 16u * 192u * 2u));
            CHECK_CUDA(cudaMemset(dkv, 0x3c, size_t(kv_len) * 576u * 2u));
            CHECK_CUDA(cudaMemset(dg,  0x3c, size_t(M) * 2048u * 2u));
            CHECK_CUDA(cudaMemcpy(dak,   h_ak.data(),   size_t(U) * 4u,     cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dtopk, h_topk.data(), h_topk.size() * 4u, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dp2u,  h_p2u.data(),  h_p2u.size() * 4u,  cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dmask, h_mask.data(), h_mask.size() * 8u, cudaMemcpyHostToDevice));

            kimi_v7::FlashMlaV7Scratch sc_b{};
            CHECK_CUDA(kimi_v7::alloc_flash_mla_v7_scratch(sc_b, 4096u, 4u) ? cudaSuccess : cudaErrorUnknown);

            auto sc_ref = sc_b;
            sc_ref.exp_hgrp_cap = 4u;
            float ms_unab_h4 = bench_ms(stream, 1, 3, [&]() {
                kimi_v7::launch_flash_mla_unabsorbed_v7(
                    dqb, dkv, d_kvb, dg, dak, U, q_start, M, kv_len, dout, nullptr, nullptr, sc_ref, stream, dmask);
            });

            float ms_unab_h16 = bench_ms(stream, 1, 3, [&]() {
                kimi_v7::launch_flash_mla_unabsorbed_v7(
                    dqb, dkv, d_kvb, dg, dak, U, q_start, M, kv_len, dout, nullptr, nullptr, sc_b, stream, dmask);
            });
            float ms_abs_1s = bench_ms(stream, 2, 6, [&]() {
                kimi_v7::launch_mla_absorbed_topk_tc_v7(
                    dqb, dkv, d_kvb, d_wuv, dg, dtopk, nullptr,
                    M, kv_len, kv_len, keep_k, q_start,
                    dq_abs, do_abs, dout, nullptr, nullptr, 256u, stream);
            });
            float ms_abs_2s = bench_ms(stream, 2, 6, [&]() {
                kimi_v7::launch_mla_absorbed_topk_tc_v7(
                    dqb, dkv, d_kvb, d_wuv, dg, dtopk, dp2u,
                    M, kv_len, U, keep_k, q_start,
                    dq_abs, do_abs, dout, nullptr, nullptr, 256u, stream);
            });

            printf("  [4c-3 Bench M=%u, kv=%u, U=%u, K=%u] unabsorbed(h4): %6.2f ms | unabsorbed(h16): %6.2f ms (%.2fx) "
                   "| absorbed_tc(1-stage): %6.2f ms (%.2fx vs h4) | absorbed_tc(2-stage): %6.2f ms (%.2fx vs h4)\n",
                   M, kv_len, U, keep_k, ms_unab_h4, ms_unab_h16, ms_unab_h4 / ms_unab_h16,
                   ms_abs_1s, ms_unab_h4 / ms_abs_1s, ms_abs_2s, ms_unab_h4 / ms_abs_2s);

            kimi_v7::free_flash_mla_v7_scratch(sc_b);
            cudaFree(dqb); cudaFree(dkv); cudaFree(dg); cudaFree(dout);
            cudaFree(dq_abs); cudaFree(do_abs); cudaFree(dak); cudaFree(dtopk); cudaFree(dp2u); cudaFree(dmask);
        }
    }

    cudaFree(d_kvb);
    cudaFree(d_wuv);
    return ok;
}

// ============================================================================
// TEST 5: shared_k2_prefill_v7 (Shared K2 MLP + Fused BF16 TC Local Router)
// ============================================================================
static bool test_shared_k2_router_v7(const kimi::LoadedLayer& l1, cudaStream_t stream) {
    printf("\n===========================================================================\n");
    printf("[5/6] shared_k2_prefill_v7 — DEV-Staged 2-CTA Shared K2 + Fused BF16 TC Router\n");
    printf("===========================================================================\n");

    bool ok = true;
    const uint32_t MAX_M = 4096u;
    std::vector<__nv_bfloat16> h_x(size_t(MAX_M) * KIMI_HIDDEN);
    fill_rand_bf16(h_x, 5001u, 0.25f);

    __nv_bfloat16* d_x = nullptr;
    float *d_out1 = nullptr, *d_out2 = nullptr, *d_rscr = nullptr;
    kimi::RouterCand *d_rc1 = nullptr, *d_rc2 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, size_t(MAX_M) * KIMI_HIDDEN * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out1, size_t(MAX_M) * KIMI_HIDDEN * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out2, size_t(MAX_M) * KIMI_HIDDEN * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rscr, size_t(MAX_M) * KIMI_EXPERTS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rc1, size_t(MAX_M) * KIMI_TOP_K * sizeof(kimi::RouterCand)));
    CHECK_CUDA(cudaMalloc(&d_rc2, size_t(MAX_M) * KIMI_TOP_K * sizeof(kimi::RouterCand)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

    kimi_v7::SharedK2PrefillScratch sc{};
    CHECK_CUDA(sc.alloc() ? cudaSuccess : cudaErrorUnknown);

    // 5a. CPU FP32 reference parity for TP6-local Router at M=64
    {
        uint32_t M_cpu = 64u;
        std::vector<__nv_bfloat16> h_wr(size_t(l1.router_count) * KIMI_HIDDEN);
        std::vector<float> h_bias(l1.router_count);
        CHECK_CUDA(cudaMemcpy(h_wr.data(), l1.w_router, h_wr.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_bias.data(), l1.router_bias, h_bias.size() * 4, cudaMemcpyDeviceToHost));

        CHECK_CUDA(kimi_v7::launch_router_bf16_tc_local_prefill_v7(
            d_x, l1.w_router, l1.router_bias, l1.router_offset, l1.router_count,
            d_rc1, d_rscr, M_cpu, stream) ? cudaSuccess : cudaErrorUnknown);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<kimi::RouterCand> h_rc(M_cpu * KIMI_TOP_K);
        CHECK_CUDA(cudaMemcpy(h_rc.data(), d_rc1, h_rc.size() * sizeof(kimi::RouterCand), cudaMemcpyDeviceToHost));

        size_t set_diff = 0u;
        double max_bd = 0.0;
        for (uint32_t m = 0; m < M_cpu; m++) {
            std::vector<std::pair<float, uint32_t>> cands(l1.router_count);
            for (uint32_t e = 0; e < l1.router_count; e++) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < KIMI_HIDDEN; k++) {
                    acc = fmaf(__bfloat162float(h_x[size_t(m) * KIMI_HIDDEN + k]),
                               __bfloat162float(h_wr[size_t(e) * KIMI_HIDDEN + k]), acc);
                }
                float sig = 1.0f / (1.0f + expf(-acc));
                cands[e] = {sig + h_bias[e], l1.router_offset + e};
            }
            std::partial_sort(cands.begin(), cands.begin() + KIMI_TOP_K, cands.end(),
                              [](const auto& a, const auto& b) {
                                  return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                              });
            for (uint32_t k = 0; k < KIMI_TOP_K; k++) {
                uint32_t want = cands[k].second;
                bool found = false;
                for (uint32_t q = 0; q < KIMI_TOP_K; q++) {
                    if (h_rc[m * KIMI_TOP_K + q].id == want) { found = true; break; }
                }
                if (!found) set_diff++;
                max_bd = std::max(max_bd, std::fabs(double(h_rc[m * KIMI_TOP_K + k].biased) - double(cands[k].first)));
            }
        }
        printf("  [Router CPU FP32 Parity M=%u] top16_set_diff=%zu | max_biased_diff=%.3e\n",
               M_cpu, set_diff, max_bd);
        if (set_diff != 0u || max_bd > 1e-4) ok = false;
    }

    // 5b. Determinism + fallback across M=19, 1024, 4096
    const uint32_t ms_list[3] = {19u, 1024u, 4096u};
    for (uint32_t M : ms_list) {
        CHECK_CUDA(cudaMemsetAsync(d_out1, 0x7F, size_t(M) * KIMI_HIDDEN * 4, stream));
        CHECK_CUDA(cudaMemsetAsync(d_out2, 0xA5, size_t(M) * KIMI_HIDDEN * 4, stream));
        CHECK_CUDA(cudaMemsetAsync(d_rc1,  0x7F, size_t(M) * KIMI_TOP_K * sizeof(kimi::RouterCand), stream));
        CHECK_CUDA(cudaMemsetAsync(d_rc2,  0xA5, size_t(M) * KIMI_TOP_K * sizeof(kimi::RouterCand), stream));

        bool s1 = kimi_v7::launch_shared_k2_prefill_v7(d_x, l1.shared_gate_k2, l1.shared_up_k2, l1.shared_down_k2, l1.shared_scales, d_out1, M, sc, stream);
        bool s2 = kimi_v7::launch_shared_k2_prefill_v7(d_x, l1.shared_gate_k2, l1.shared_up_k2, l1.shared_down_k2, l1.shared_scales, d_out2, M, sc, stream);
        bool r1 = kimi_v7::launch_router_bf16_tc_local_prefill_v7(d_x, l1.w_router, l1.router_bias, l1.router_offset, l1.router_count, d_rc1, d_rscr, M, stream);
        bool r2 = kimi_v7::launch_router_bf16_tc_local_prefill_v7(d_x, l1.w_router, l1.router_bias, l1.router_offset, l1.router_count, d_rc2, d_rscr, M, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> h1(size_t(M) * KIMI_HIDDEN), h2(size_t(M) * KIMI_HIDDEN);
        std::vector<kimi::RouterCand> rc1(size_t(M) * KIMI_TOP_K), rc2(size_t(M) * KIMI_TOP_K);
        CHECK_CUDA(cudaMemcpy(h1.data(), d_out1, h1.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h2.data(), d_out2, h2.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(rc1.data(), d_rc1, rc1.size() * sizeof(kimi::RouterCand), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(rc2.data(), d_rc2, rc2.size() * sizeof(kimi::RouterCand), cudaMemcpyDeviceToHost));

        uint64_t sh_det = 0ull, sh_nf = 0ull, r_det = 0ull;
        for (size_t i = 0; i < h1.size(); i++) {
            if (!std::isfinite(h1[i])) sh_nf++;
            if (memcmp(&h1[i], &h2[i], 4) != 0) sh_det++;
        }
        for (size_t i = 0; i < rc1.size(); i++) {
            if (memcmp(&rc1[i], &rc2[i], sizeof(kimi::RouterCand)) != 0) r_det++;
        }
        printf("  [Det M=%4u] ShK2 nonfin=%llu det=%llu | Router det=%llu\n",
               M, (unsigned long long)sh_nf, (unsigned long long)sh_det, (unsigned long long)r_det);
        if (!s1 || !s2 || !r1 || !r2 || sh_nf != 0 || sh_det != 0 || r_det != 0) ok = false;
    }

    // 5c. Router E < 16 candidate padding check
    {
        const uint32_t M_pad = 4u, E_pad = 6u;
        CHECK_CUDA(cudaMemsetAsync(d_rc1, 0xA5, M_pad * KIMI_TOP_K * sizeof(kimi::RouterCand), stream));
        bool rp = kimi_v7::launch_router_bf16_tc_local_prefill_v7(
            d_x, l1.w_router, l1.router_bias, l1.router_offset, E_pad, d_rc1, d_rscr, M_pad, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<kimi::RouterCand> rc_pad(M_pad * KIMI_TOP_K);
        CHECK_CUDA(cudaMemcpy(rc_pad.data(), d_rc1, rc_pad.size() * sizeof(kimi::RouterCand), cudaMemcpyDeviceToHost));
        size_t bad_pad = 0u;
        for (uint32_t m = 0; m < M_pad; m++) {
            for (uint32_t k = E_pad; k < KIMI_TOP_K; k++) {
                const auto& c = rc_pad[m * KIMI_TOP_K + k];
                if (c.id != 0xFFFFFFFFu || c.biased != -1e38f || c.sig != 0.0f) bad_pad++;
            }
        }
        printf("  [Router Pad E=%u] bad_slots=%zu\n", E_pad, bad_pad);
        if (!rp || bad_pad != 0u) ok = false;
    }

    float ms_shk2 = bench_ms(stream, 2, 8, [&]() {
        kimi_v7::launch_shared_k2_prefill_v7(d_x, l1.shared_gate_k2, l1.shared_up_k2, l1.shared_down_k2, l1.shared_scales, d_out1, MAX_M, sc, stream);
    });
    float ms_rtr = bench_ms(stream, 2, 8, [&]() {
        kimi_v7::launch_router_bf16_tc_local_prefill_v7(d_x, l1.w_router, l1.router_bias, l1.router_offset, l1.router_count, d_rc1, d_rscr, MAX_M, stream);
    });
    printf("  [M=4096 Timing] ShK2_v7=%.3f ms/L (92L=%.1f ms) | Router_v7=%.3f ms/L (92L=%.1f ms)\n",
           ms_shk2, ms_shk2 * 92.0, ms_rtr, ms_rtr * 92.0);

    sc.free();
    cudaFree(d_x); cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_rscr); cudaFree(d_rc1); cudaFree(d_rc2);
    return ok;
}

// ============================================================================
// TEST 6: moe_prefill_v7 (Zero-Host-Sync 4xC BM=32 + L2 7x5k Down & Scatter)
// ============================================================================
// Shared device buffers of the MoE prefill tests (real Layer 1 expert blobs).
struct MoeTestBufs {
    const uint8_t* blobs = nullptr;
    __nv_bfloat16* d_lat = nullptr;
    uint32_t* d_tids = nullptr;
    float* d_tg = nullptr;
    float* d_out1 = nullptr;
    float* d_out2 = nullptr;
    float* d_ext = nullptr;
    kimi_v7::MoeV7Scratch* sc_ext = nullptr;
    cudaStream_t stream = nullptr;
};

// Wave F2: pre-/post-WHT parity arms vs the baseline Down, and the post-WHT pass callbacks (default plan).
static bool moe_f2_parity_arms(const MoeTestBufs& b, const kimi_v7::MoeV7SignMeta* d_sign_meta) {
    const uint8_t* blobs = b.blobs;
    __nv_bfloat16* d_lat = b.d_lat;
    uint32_t* d_tids = b.d_tids;
    float* d_tg = b.d_tg;
    float* d_out1 = b.d_out1;
    float* d_out2 = b.d_out2;
    float* d_ext = b.d_ext;
    kimi_v7::MoeV7Scratch& sc_ext = *b.sc_ext;
    cudaStream_t stream = b.stream;
    bool ok = true;

    const uint32_t f2_ms[4] = {1u, 64u, 2048u, 4096u};
    for (uint32_t M_f2 : f2_ms) {
        std::vector<uint32_t> ht(size_t(M_f2) * KIMI_TOP_K);
        std::vector<float> hg(size_t(M_f2) * KIMI_TOP_K);
        for (uint32_t r = 0; r < M_f2; r++) {
            for (uint32_t k = 0; k < KIMI_TOP_K; k++) {
                ht[r * 16 + k] = (k < 11u) ? ((r * 13u + k * 17u) % 200u) : ((r * 37u + k * 53u) % 896u);
                hg[r * 16 + k] = 0.03f + 0.005f * float(k);
            }
        }
        CHECK_CUDA(cudaMemcpy(d_tids, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tg,   hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));

        const size_t n = size_t(M_f2) * KIMI_ROUTED_HIDDEN;
        std::vector<float> h_base(n), h_arm(n);


        CHECK_CUDA(cudaMemsetAsync(d_out1, 0x7F, n * 4, stream));
        bool ok_b = kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out1, M_f2, sc_ext, stream, d_ext, 6500u, nullptr, 0, 0);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(h_base.data(), d_out1, n * 4, cudaMemcpyDeviceToHost));

        const struct { const char* tag; int pre; int post; const kimi_v7::MoeV7SignMeta* meta; } arms[4] = {
            {"PREWHT_FC1=1",           1, 0, nullptr},
            {"POSTWHT_4PASS=1",        0, 1, nullptr},
            {"PRE+POST_4PASS=1",       1, 1, nullptr},
            {"PRE+POST_CACHED_META=1", 1, 1, d_sign_meta},
        };
        for (const auto& a : arms) {


            CHECK_CUDA(cudaMemsetAsync(d_out2, 0xA5, n * 4, stream));
            bool ok_a = kimi_v7::launch_moe_prefill_v7(
                d_lat, d_tids, d_tg, blobs, d_out2, M_f2, sc_ext, stream, d_ext, 6500u,
                nullptr, a.pre, a.post, a.meta);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaMemcpy(h_arm.data(), d_out2, n * 4, cudaMemcpyDeviceToHost));
            ErrStats es = compare_f32(h_base.data(), h_arm.data(), n);
            printf("  [WaveF2 M=%4u %-22s] ok=(%d,%d) rel_L2=%.3e max_abs=%.3e nonfin=%llu\n",
                   M_f2, a.tag, ok_b ? 1 : 0, ok_a ? 1 : 0,
                   es.rel_l2, es.max_abs, (unsigned long long)es.nonfin);
            // Note: On synthetic h_lat (sigma=0.25) + hg~0.06, output RMS is ~1.13e-2, so Q14.17 (LSB=7.63e-6)
            // alone has 7.78e-4 rel_L2 vs FP32 (matching the 2e-3 Q14.17 gate above) and sqrt(2)*7.78e-4=1.10e-3
            // between independent Q14.17 quantizations (POSTWHT vs base), plus ~5.0e-4 (0.5 FP16 ULP) from
            // PREWHT x_wht_f16 + mul_f16x2 -> ~1.21e-3 combined, max_abs < 8e-5.
            if (!ok_b || !ok_a || es.nonfin != 0ull || es.rel_l2 > 2e-3 || es.max_abs > 2e-4) {
                fprintf(stderr, "  [FAIL] WaveF2 %s parity failed at M=%u!\n", a.tag, M_f2);
                ok = false;
            }
        }
    }

    // POSTWHT_4PASS=1 + MoeDownPassCallbacks (ob_step=8 -> default plan {(0,8),(8,8),(16,8),(24,4)}) bit-exact parity!
    {


        int q_mode = -1;
        uint32_t q_step = kimi_v7::moe_prefill_v7_query_down_ob_step(4096u, &q_mode);
        struct F2CbState {
            uint32_t pass_calls = 0u, ob_mask = 0u;
            bool ok = true;
            static void on_pass(void* u, uint32_t pass, uint32_t n_passes, uint32_t ob0, uint32_t ob_cnt, cudaStream_t) {
                static constexpr uint32_t kExpOb0[4] = {0u, 8u, 16u, 24u};
                static constexpr uint32_t kExpCnt[4] = {8u, 8u,  8u,  4u};
                auto* s = static_cast<F2CbState*>(u);
                if (pass != s->pass_calls || n_passes != 4u || pass >= 4u ||
                    ob0 != kExpOb0[pass] || ob_cnt != kExpCnt[pass] || ob0 + ob_cnt > 28u) {
                    s->ok = false;
                } else {
                    for (uint32_t b = ob0; b < ob0 + ob_cnt; b++) {
                        if (b < 32u) {
                            if (s->ob_mask & (1u << b)) s->ok = false;
                            s->ob_mask |= (1u << b);
                        }
                    }
                }
                s->pass_calls++;
            }
        } st{};
        kimi_v7::MoeDownPassCallbacks cb{};
        cb.on_pass_done     = &F2CbState::on_pass;
        cb.user             = &st;
        cb.ob_step_override = q_step;
        const size_t n = size_t(4096u) * KIMI_ROUTED_HIDDEN;
        CHECK_CUDA(cudaMemsetAsync(d_out1, 0x7F, n * 4, stream));
        CHECK_CUDA(cudaMemsetAsync(d_out2, 0xA5, n * 4, stream));
        bool ok_nc = kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out1, 4096u, sc_ext, stream, d_ext, 6500u, nullptr);
        bool ok_cb = kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out2, 4096u, sc_ext, stream, d_ext, 6500u, &cb);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> h1(n), h2(n);
        CHECK_CUDA(cudaMemcpy(h1.data(), d_out1, n * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h2.data(), d_out2, n * 4, cudaMemcpyDeviceToHost));
        const int cmp = std::memcmp(h1.data(), h2.data(), n * 4);
        const bool full_cov = (st.ob_mask == ((1u << 28u) - 1u));
        printf("  [WaveF2 4PassCallbacks M=4096] mode=%d ob_step=%u passes=%u full_cov=%d bitdiff=%s\n",
               q_mode, q_step, st.pass_calls, full_cov ? 1 : 0, cmp == 0 ? "0" : "NONZERO");
        if (q_mode != 3 || q_step != 8u || !ok_nc || !ok_cb || !st.ok ||
            st.pass_calls != 4u || !full_cov || cmp != 0) {
            fprintf(stderr, "  [FAIL] WaveF2 4-pass callback parity failed!\n");
            ok = false;
        }
    }
    return ok;
}

// Wave F2: fail-closed sign mismatch, pre-WHT FP16 overflow and post-WHT impulse > 1023 fallbacks.
static bool moe_f2_fail_closed(const MoeTestBufs& b, kimi_v7::MoeV7SignMeta* d_sign_meta,
                               const kimi_v7::MoeV7SignMeta& h_sign_meta) {
    const uint8_t* blobs = b.blobs;
    __nv_bfloat16* d_lat = b.d_lat;
    uint32_t* d_tids = b.d_tids;
    float* d_tg = b.d_tg;
    float* d_out1 = b.d_out1;
    float* d_out2 = b.d_out2;
    float* d_ext = b.d_ext;
    kimi_v7::MoeV7Scratch& sc_ext = *b.sc_ext;
    cudaStream_t stream = b.stream;
    bool ok = true;

    // Fail-closed sign-mismatch tests: 3 independent perturbations on finite nonzero scale halfwords
    // (gate_su, up_su, down_sv) — each must reject ONLY its corresponding arm and fall back bit-identically!
    {
        const uint32_t M_fc = 256u;
        const size_t total_blob_bytes = size_t(KIMI_EXPERTS) * size_t(KIMI_EXPERT_STRIDE_BYTES);
        uint8_t* d_bad_blobs = nullptr;
        kimi_v7::MoeV7SignMeta* d_bad_meta = nullptr;
        CHECK_CUDA(cudaMalloc(&d_bad_blobs, total_blob_bytes));
        CHECK_CUDA(cudaMalloc(&d_bad_meta, sizeof(kimi_v7::MoeV7SignMeta)));

        const size_t sc_off_tbl[3] = {
            0u,                                                    // SC_GATE_SU
            3584u + 512u,                                          // SC_UP_SU
            3584u + 512u + 3584u + 512u + 512u                     // SC_DOWN_SV
        };
        const char* sc_names[3]    = {"gate_su", "up_su", "down_sv"};
        const bool  is_out_tbl[3]  = {false, false, true};

        const size_t n = size_t(M_fc) * KIMI_ROUTED_HIDDEN;
        std::vector<float> h1(n), h2(n);
        std::vector<uint16_t> h_sc_row(3584u);

        for (int ti = 0; ti < 3; ti++) {
            CHECK_CUDA(cudaMemcpy(d_bad_blobs, blobs, total_blob_bytes, cudaMemcpyDefault));
            // Locate first finite non-zero halfword at channel c in [1..127] (block 0) of expert 7 (or any expert)
            size_t flip_byte_off = 0u;
            uint16_t orig_val = 0u;
            bool found_nz = false;
            for (uint32_t e = 7u; e < KIMI_EXPERTS && !found_nz; e++) {
                const size_t sc_base = size_t(e) * size_t(KIMI_EXPERT_STRIDE_BYTES)
                                     + size_t(3u * KIMI_EXPERT_CODES_BYTES)
                                     + sc_off_tbl[ti] * sizeof(uint16_t);
                CHECK_CUDA(cudaMemcpy(h_sc_row.data(), d_bad_blobs + sc_base, 3584u * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                for (uint32_t c = 1u; c < 3584u; c++) {
                    if ((c & 127u) == 0u) continue;
                    const uint16_t mag = h_sc_row[c] & 0x7FFFu;
                    if (mag > 0u && mag < 0x7C00u) {
                        flip_byte_off = sc_base + size_t(c) * sizeof(uint16_t);
                        orig_val      = h_sc_row[c];
                        found_nz      = true;
                        break;
                    }
                }
            }
            const uint16_t flipped = static_cast<uint16_t>(orig_val ^ 0x8000u);
            if (found_nz) {
                CHECK_CUDA(cudaMemcpy(d_bad_blobs + flip_byte_off, &flipped, 2, cudaMemcpyHostToDevice));
            }

            bool ok_vbad = kimi_v7::launch_moe_v7_verify_signs(d_bad_blobs, d_bad_meta, true, true, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            kimi_v7::MoeV7SignMeta h_bad{};
            CHECK_CUDA(cudaMemcpy(&h_bad, d_bad_meta, sizeof(kimi_v7::MoeV7SignMeta), cudaMemcpyDeviceToHost));

            const uint32_t exp_in  = is_out_tbl[ti] ? 1u : 0u;
            const uint32_t exp_out = is_out_tbl[ti] ? 0u : 1u;

            CHECK_CUDA(cudaMemsetAsync(d_out1, 0x7F, n * 4, stream));
            bool ok_fb0 = kimi_v7::launch_moe_prefill_v7(
                d_lat, d_tids, d_tg, d_bad_blobs, d_out1, M_fc, sc_ext, stream, d_ext, 6500u, nullptr, 0, 0);
            CHECK_CUDA(cudaMemsetAsync(d_out2, 0xA5, n * 4, stream));
            bool ok_fb1 = kimi_v7::launch_moe_prefill_v7(
                d_lat, d_tids, d_tg, d_bad_blobs, d_out2, M_fc, sc_ext, stream, d_ext, 6500u, nullptr,
                is_out_tbl[ti] ? 0 : 1, is_out_tbl[ti] ? 1 : 0);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaMemcpy(h1.data(), d_out1, n * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h2.data(), d_out2, n * 4, cudaMemcpyDeviceToHost));
            const int cmp = std::memcmp(h1.data(), h2.data(), n * 4);
            printf("  [WaveF2 Fail-Closed %-7s M=%u] found_nz=%d ok=(%d,%d,%d) sign=(%u,%u) bitdiff=%s\n",
                   sc_names[ti], M_fc, found_nz ? 1 : 0, ok_vbad ? 1 : 0, ok_fb0 ? 1 : 0, ok_fb1 ? 1 : 0,
                   h_bad.sign_in_ok, h_bad.sign_out_ok, cmp == 0 ? "0" : "NONZERO");
            if (!found_nz || !ok_vbad || !ok_fb0 || !ok_fb1 ||
                h_bad.sign_in_ok != exp_in || h_bad.sign_out_ok != exp_out || cmp != 0) {
                fprintf(stderr, "  [FAIL] WaveF2 independent %s fail-closed fallback mismatch!\n", sc_names[ti]);
                ok = false;
            }
        }
        cudaFree(d_bad_meta);
        cudaFree(d_bad_blobs);
    }

    // P0-1 Runtime Overflow Fail-Closed Test: feed h_lat with 8192.0f BF16 aligned to sign_in_mask
    // (WHT128 DC = 8192*sqrt(128) = 92,681.9 > 65504 FP16 max) -> PREWHT_FC1=1 must fall back bit-identically with 0 nonfin!
    {
        const uint32_t M_ovf = 16u;
        const size_t n_ovf = size_t(M_ovf) * KIMI_ROUTED_HIDDEN;
        std::vector<__nv_bfloat16> h_lat_ovf(n_ovf, __float2bfloat16_rn(0.0f));
        for (uint32_t r = 0; r < M_ovf; r++) {
            for (uint32_t c = 0; c < 128u; c++) {
                const bool neg = ((h_sign_meta.sign_in_mask[c >> 5u] >> (c & 31u)) & 1u) != 0u;
                h_lat_ovf[size_t(r) * KIMI_ROUTED_HIDDEN + c] = __float2bfloat16_rn(neg ? -8192.0f : 8192.0f);
            }
        }
        __nv_bfloat16* d_lat_ovf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_lat_ovf, n_ovf * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_lat_ovf, h_lat_ovf.data(), n_ovf * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        CHECK_CUDA(cudaMemsetAsync(d_out1, 0x7F, n_ovf * sizeof(float), stream));
        bool ok_o0 = kimi_v7::launch_moe_prefill_v7(
            d_lat_ovf, d_tids, d_tg, blobs, d_out1, M_ovf, sc_ext, stream, d_ext, 6500u, nullptr, 0, 0, nullptr);
        CHECK_CUDA(cudaMemsetAsync(d_out2, 0xA5, n_ovf * sizeof(float), stream));
        bool ok_o1 = kimi_v7::launch_moe_prefill_v7(
            d_lat_ovf, d_tids, d_tg, blobs, d_out2, M_ovf, sc_ext, stream, d_ext, 6500u, nullptr, 1, 0, d_sign_meta);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> h1(n_ovf), h2(n_ovf);
        CHECK_CUDA(cudaMemcpy(h1.data(), d_out1, n_ovf * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h2.data(), d_out2, n_ovf * sizeof(float), cudaMemcpyDeviceToHost));
        kimi_v7::MoeV7SignMeta h_meta_after{};
        CHECK_CUDA(cudaMemcpy(&h_meta_after, d_sign_meta, sizeof(kimi_v7::MoeV7SignMeta), cudaMemcpyDeviceToHost));

        ErrStats es = compare_f32(h1.data(), h2.data(), n_ovf);
        const int cmp = std::memcmp(h1.data(), h2.data(), n_ovf * sizeof(float));
        printf("  [WaveF2 P0-1 PreWHT Overflow M=%u] ok=(%d,%d) nonfin=%llu bitdiff=%s cached_ok=%u\n",
               M_ovf, ok_o0 ? 1 : 0, ok_o1 ? 1 : 0, (unsigned long long)es.nonfin,
               cmp == 0 ? "0" : "NONZERO", h_meta_after.sign_in_ok);
        if (!ok_o0 || !ok_o1 || es.nonfin != 0ull || cmp != 0 || h_meta_after.sign_in_ok != 1u) {
            fprintf(stderr, "  [FAIL] WaveF2 P0-1 PreWHT overflow fail-closed test failed!\n");
            ok = false;
        }
        cudaFree(d_lat_ovf);
    }

    // P0-2 Pre-WHT Impulse > 1023 Fail-Closed Test: feed large tg = 5000.0f across 4 passes ->
    // POSTWHT_4PASS=1 must detect pre-WHT > Q14_17_MAX_PER_EXPERT, wipe & fall back cleanly (NOT clip by ~50%)!
    {
        const uint32_t M_imp = 64u;
        const size_t n_imp = size_t(M_imp) * KIMI_ROUTED_HIDDEN;
        std::vector<float> h_tg_imp(size_t(M_imp) * KIMI_TOP_K, 5000.0f);
        float* d_tg_imp = nullptr;
        CHECK_CUDA(cudaMalloc(&d_tg_imp, h_tg_imp.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_tg_imp, h_tg_imp.data(), h_tg_imp.size() * sizeof(float), cudaMemcpyHostToDevice));

        kimi_v7::MoeDownPassCallbacks cb_imp{};
        cb_imp.ob_step_override = 8u;  // force the 4-pass {8,8,8,4} plan to exercise the multi-pass fail-closed wipe

        CHECK_CUDA(cudaMemsetAsync(d_out1, 0x7F, n_imp * sizeof(float), stream));
        bool ok_p0 = kimi_v7::launch_moe_prefill_v7(
            d_lat, d_tids, d_tg_imp, blobs, d_out1, M_imp, sc_ext, stream, d_ext, 6500u, nullptr, 0, 0, nullptr);
        CHECK_CUDA(cudaMemsetAsync(d_out2, 0xA5, n_imp * sizeof(float), stream));
        bool ok_p1 = kimi_v7::launch_moe_prefill_v7(
            d_lat, d_tids, d_tg_imp, blobs, d_out2, M_imp, sc_ext, stream, d_ext, 6500u, &cb_imp, 0, 1, d_sign_meta);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> h1(n_imp), h2(n_imp);
        CHECK_CUDA(cudaMemcpy(h1.data(), d_out1, n_imp * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h2.data(), d_out2, n_imp * sizeof(float), cudaMemcpyDeviceToHost));
        kimi_v7::MoeV7SignMeta h_meta_after{};
        CHECK_CUDA(cudaMemcpy(&h_meta_after, d_sign_meta, sizeof(kimi_v7::MoeV7SignMeta), cudaMemcpyDeviceToHost));

        ErrStats es = compare_f32(h1.data(), h2.data(), n_imp);
        printf("  [WaveF2 P0-2 PostWHT Impulse>1023 M=%u] ok=(%d,%d) rel_L2=%.3e max_abs=%.3e nonfin=%llu cached_ok=%u\n",
               M_imp, ok_p0 ? 1 : 0, ok_p1 ? 1 : 0, es.rel_l2, es.max_abs,
               (unsigned long long)es.nonfin, h_meta_after.sign_out_ok);
        if (!ok_p0 || !ok_p1 || es.nonfin != 0ull || es.rel_l2 > 1e-4 || h_meta_after.sign_out_ok != 1u) {
            fprintf(stderr, "  [FAIL] WaveF2 P0-2 PostWHT pre-WHT impulse fail-closed test failed!\n");
            ok = false;
        }
        cudaFree(d_tg_imp);
    }
    return ok;
}

// Post-WHT clip forced ONLY in output blocks 22..23 (last two blocks of the third pass of the {8,8,8,4} plan):
// down_sv magnitudes of blocks 22..23 are raised to FP16 max in every expert (signs kept, so verify_signs still
// certifies sign_out_ok = 1). Pass 2's BM=80 Down must clip and clear sign_out_ok mid-run; pass 3's Down must
// exit CTA-uniformly (no barrier deadlock). Blocks 0..15 keep the post-WHT result bit-for-bit; blocks 16..27
// must equal the baseline Down bit-for-bit.
static bool moe_f2_clip_blocks_22_23(const MoeTestBufs& b) {
    constexpr uint32_t M        = 512u;
    constexpr uint32_t W        = KIMI_ROUTED_HIDDEN;
    constexpr uint32_t COL_FB   = 16u * 128u;                        // first block of the third pass
    constexpr size_t   SC_DN_SV = 3584u + 512u + 3584u + 512u + 512u;  // SC_DOWN_SV (halfwords)
    constexpr size_t   CLIP_B0  = 22u, CLIP_NB = 2u;
    constexpr uint64_t META_SUB = 9215u;                             // MOE_V7_SIGN_META_SUB in moe_prefill_v7.cu
    const size_t n = size_t(M) * W;
    const size_t total_blob_bytes = size_t(KIMI_EXPERTS) * size_t(KIMI_EXPERT_STRIDE_BYTES);
    bool ok = true;

    uint8_t* d_clip_blobs = nullptr;
    float* d_out3 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_clip_blobs, total_blob_bytes));
    CHECK_CUDA(cudaMalloc(&d_out3, n * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_clip_blobs, b.blobs, total_blob_bytes, cudaMemcpyDefault));
    {
        const size_t off   = size_t(3u * KIMI_EXPERT_CODES_BYTES) + (SC_DN_SV + CLIP_B0 * 128u) * sizeof(uint16_t);
        const size_t width = CLIP_NB * 128u * sizeof(uint16_t);
        std::vector<uint16_t> h_sv(size_t(KIMI_EXPERTS) * CLIP_NB * 128u);
        CHECK_CUDA(cudaMemcpy2D(h_sv.data(), width, d_clip_blobs + off, KIMI_EXPERT_STRIDE_BYTES,
                                width, KIMI_EXPERTS, cudaMemcpyDeviceToHost));
        for (uint16_t& h : h_sv) h = static_cast<uint16_t>((h & 0x8000u) | 0x7BFFu);  // +/-65504, sign kept
        CHECK_CUDA(cudaMemcpy2D(d_clip_blobs + off, KIMI_EXPERT_STRIDE_BYTES, h_sv.data(), width,
                                width, KIMI_EXPERTS, cudaMemcpyHostToDevice));
    }

    struct PassLog {
        uint32_t calls = 0u;
        bool ok = true;
        static void on_pass(void* u, uint32_t pass, uint32_t n_passes, uint32_t ob0, uint32_t ob_cnt, cudaStream_t) {
            static constexpr uint32_t kOb0[4] = {0u, 8u, 16u, 24u};
            static constexpr uint32_t kCnt[4] = {8u, 8u, 8u, 4u};
            auto* s = static_cast<PassLog*>(u);
            if (pass != s->calls || n_passes != 4u || pass >= 4u || ob0 != kOb0[pass] || ob_cnt != kCnt[pass]) s->ok = false;
            s->calls++;
        }
    } log_clip{}, log_ref{};
    kimi_v7::MoeDownPassCallbacks cb_clip{}, cb_ref{};
    cb_clip.on_pass_done = cb_ref.on_pass_done = &PassLog::on_pass;
    cb_clip.ob_step_override = cb_ref.ob_step_override = 8u;
    cb_clip.user = &log_clip;
    cb_ref.user  = &log_ref;

    const auto* d_scr_meta = reinterpret_cast<const kimi_v7::MoeV7SignMeta*>(b.sc_ext->down_pre_btab + META_SUB * 512u);
    auto sync_or_die = [&](const char* what) {
        cudaEvent_t ev;
        CHECK_CUDA(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        CHECK_CUDA(cudaEventRecord(ev, b.stream));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        cudaError_t q;
        while ((q = cudaEventQuery(ev)) == cudaErrorNotReady) {
            if (std::chrono::steady_clock::now() > deadline) {
                fprintf(stderr, "  [FAIL] WaveF2 clip blocks 22-23: %s did not finish in 30 s (deadlock)!\n", what);
                std::_Exit(3);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK_CUDA(q);
        CHECK_CUDA(cudaEventDestroy(ev));
    };

    // 1) Clip run: post-WHT {8,8,8,4} on the clip-forcing blobs (fresh verify_signs, no cached meta).
    CHECK_CUDA(cudaMemsetAsync(d_out3, 0x5A, n * sizeof(float), b.stream));
    const bool ok_clip = kimi_v7::launch_moe_prefill_v7(
        b.d_lat, b.d_tids, b.d_tg, d_clip_blobs, d_out3, M, *b.sc_ext, b.stream, b.d_ext, 6500u, &cb_clip, 0, 1, nullptr);
    sync_or_die("post-WHT clip run");
    kimi_v7::MoeV7SignMeta h_clip_meta{};
    CHECK_CUDA(cudaMemcpy(&h_clip_meta, d_scr_meta, sizeof(h_clip_meta), cudaMemcpyDeviceToHost));

    // 2) Post-WHT reference on the untouched blobs (blocks 0..15 must match bit-for-bit).
    CHECK_CUDA(cudaMemsetAsync(b.d_out1, 0x7F, n * sizeof(float), b.stream));
    const bool ok_ref = kimi_v7::launch_moe_prefill_v7(
        b.d_lat, b.d_tids, b.d_tg, b.blobs, b.d_out1, M, *b.sc_ext, b.stream, b.d_ext, 6500u, &cb_ref, 0, 1, nullptr);
    sync_or_die("post-WHT reference run");
    kimi_v7::MoeV7SignMeta h_ref_meta{};
    CHECK_CUDA(cudaMemcpy(&h_ref_meta, d_scr_meta, sizeof(h_ref_meta), cudaMemcpyDeviceToHost));

    // 3) Baseline Down on the clip-forcing blobs (blocks 16..27 must match bit-for-bit).
    CHECK_CUDA(cudaMemsetAsync(b.d_out2, 0xA5, n * sizeof(float), b.stream));
    const bool ok_base = kimi_v7::launch_moe_prefill_v7(
        b.d_lat, b.d_tids, b.d_tg, d_clip_blobs, b.d_out2, M, *b.sc_ext, b.stream, b.d_ext, 6500u, nullptr, 0, 0, nullptr);
    sync_or_die("baseline run");

    std::vector<float> h_clip(n), h_ref(n), h_base(n);
    CHECK_CUDA(cudaMemcpy(h_clip.data(), d_out3, n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ref.data(), b.d_out1, n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_base.data(), b.d_out2, n * sizeof(float), cudaMemcpyDeviceToHost));
    uint64_t diff_pw = 0ull, diff_fb = 0ull, nonfin = 0ull;
    for (size_t r = 0; r < M; r++) {
        for (uint32_t c = 0; c < W; c++) {
            const size_t i = r * W + c;
            if (!std::isfinite(h_clip[i])) nonfin++;
            const float want = (c < COL_FB) ? h_ref[i] : h_base[i];
            if (std::memcmp(&h_clip[i], &want, sizeof(float)) != 0) (c < COL_FB ? diff_pw : diff_fb)++;
        }
    }
    printf("  [WaveF2 Clip blocks 22-23 M=%u] ok=(%d,%d,%d) passes=(%u,%u) sign_out_ok clip/ref=%u/%u "
           "bitdiff pw[0..15]=%llu fb[16..27]=%llu nonfin=%llu\n",
           M, ok_clip ? 1 : 0, ok_ref ? 1 : 0, ok_base ? 1 : 0, log_clip.calls, log_ref.calls,
           h_clip_meta.sign_out_ok, h_ref_meta.sign_out_ok,
           (unsigned long long)diff_pw, (unsigned long long)diff_fb, (unsigned long long)nonfin);
    if (!ok_clip || !ok_ref || !ok_base || !log_clip.ok || !log_ref.ok || log_clip.calls != 4u || log_ref.calls != 4u ||
        h_clip_meta.sign_out_ok != 0u || h_ref_meta.sign_out_ok != 1u || diff_pw != 0ull || diff_fb != 0ull || nonfin != 0ull) {
        fprintf(stderr, "  [FAIL] WaveF2 clip in blocks 22-23 did not fall back bit-exactly!\n");
        ok = false;
    }
    cudaFree(d_out3);
    cudaFree(d_clip_blobs);
    return ok;
}

static bool test_moe_prefill_v7(const kimi::LoadedLayer& l1, cudaStream_t stream) {
    printf("\n===========================================================================\n");
    printf("[6/6] moe_prefill_v7 — Zero-Host-Sync 4xC BM=32 + L2 7x5k Down & Scatter\n");
    printf("===========================================================================\n");

    bool ok = true;
    const uint32_t MAX_M = 4096u;
    const uint8_t* blobs = static_cast<const uint8_t*>(l1.moe_tp6_buf.ptr);
    std::vector<__nv_bfloat16> h_lat(size_t(MAX_M) * KIMI_ROUTED_HIDDEN);
    fill_rand_bf16(h_lat, 6001u, 0.25f);

    __nv_bfloat16* d_lat = nullptr; uint32_t* d_tids = nullptr; float* d_tg = nullptr;
    float *d_out1 = nullptr, *d_out2 = nullptr, *d_ext = nullptr;
    CHECK_CUDA(cudaMalloc(&d_lat, size_t(MAX_M) * KIMI_ROUTED_HIDDEN * 2));
    CHECK_CUDA(cudaMalloc(&d_tids, size_t(MAX_M) * KIMI_TOP_K * 4));
    CHECK_CUDA(cudaMalloc(&d_tg, size_t(MAX_M) * KIMI_TOP_K * 4));
    CHECK_CUDA(cudaMalloc(&d_out1, size_t(MAX_M) * KIMI_ROUTED_HIDDEN * 4));
    CHECK_CUDA(cudaMalloc(&d_out2, size_t(MAX_M) * KIMI_ROUTED_HIDDEN * 4));
    CHECK_CUDA(cudaMalloc(&d_ext, 6500ull * KIMI_ROUTED_HIDDEN * 4));
    CHECK_CUDA(cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice));

    kimi_v7::MoeV7Scratch sc_ext{}, sc_std{};
    CHECK_CUDA((sc_ext.alloc(false) && sc_std.alloc(true)) ? cudaSuccess : cudaErrorUnknown);

    const uint32_t ms_list[4] = {1u, 19u, 1024u, 4096u};
    for (uint32_t M : ms_list) {
        std::vector<uint32_t> ht(size_t(M) * KIMI_TOP_K);
        std::vector<float> hg(size_t(M) * KIMI_TOP_K);
        for (uint32_t r = 0; r < M; r++)
            for (uint32_t k = 0; k < KIMI_TOP_K; k++) {
                ht[r * 16 + k] = (k < 11u) ? ((r * 13u + k * 17u) % 200u) : ((r * 37u + k * 53u) % 896u);
                hg[r * 16 + k] = 0.03f + 0.005f * float(k);
            }
        CHECK_CUDA(cudaMemcpy(d_tids, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tg,   hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));

        CHECK_CUDA(cudaMemsetAsync(d_out1, 0x7F, size_t(M) * KIMI_ROUTED_HIDDEN * 4, stream));
        CHECK_CUDA(cudaMemsetAsync(d_out2, 0xA5, size_t(M) * KIMI_ROUTED_HIDDEN * 4, stream));
        bool m1 = kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out1, M, sc_ext, stream, d_ext, 6500u);
        bool m2 = kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out2, M, sc_std, stream, nullptr, 0u);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        size_t n = size_t(M) * KIMI_ROUTED_HIDDEN;
        std::vector<float> h1(n), h2(n);
        CHECK_CUDA(cudaMemcpy(h1.data(), d_out1, n * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h2.data(), d_out2, n * 4, cudaMemcpyDeviceToHost));
        uint64_t nf = 0ull, det = 0ull;
        for (size_t i = 0; i < n; i++) {
            if (!std::isfinite(h1[i])) nf++;
            if (memcmp(&h1[i], &h2[i], 4) != 0) det++;
        }
        printf("  [Det M=%4u] nonfin=%llu | ext vs standalone det=%llu\n",
               M, (unsigned long long)nf, (unsigned long long)det);
        if (!m1 || !m2 || nf != 0 || det != 0) ok = false;
    }

    // Empty expert zero-check
    {
        uint32_t M_emp = 64u;
        std::vector<uint32_t> bad(M_emp * KIMI_TOP_K, 999u);
        CHECK_CUDA(cudaMemcpy(d_tids, bad.data(), bad.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemsetAsync(d_out1, 0x7F, size_t(M_emp) * KIMI_ROUTED_HIDDEN * 4, stream));
        bool eok = kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out1, M_emp, sc_ext, stream, d_ext, 128u);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> h(M_emp * KIMI_ROUTED_HIDDEN);
        CHECK_CUDA(cudaMemcpy(h.data(), d_out1, h.size() * 4, cudaMemcpyDeviceToHost));
        uint64_t nz = 0ull; for (float v : h) if (v != 0.0f) nz++;
        printf("  [Empty Experts M=%u] nonzero=%llu\n", M_emp, (unsigned long long)nz);
        if (!eok || nz != 0) ok = false;
    }

    // Tiny external buffer capacity guard at M=1 (16-row first tile must reject when tile_out=null and fallback safely when allocated)
    {
        const uint32_t M_one = 1u;
        std::vector<uint32_t> ht1(KIMI_TOP_K, 0u);
        std::vector<float> hg1(KIMI_TOP_K, 0.05f);
        CHECK_CUDA(cudaMemcpy(d_tids, ht1.data(), KIMI_TOP_K * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tg,   hg1.data(), KIMI_TOP_K * 4u, cudaMemcpyHostToDevice));

        bool rej_tiny = !kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out1, M_one, sc_ext, stream, d_ext, 2u);
        CHECK_CUDA(cudaMemsetAsync(d_out1, 0x7F, KIMI_ROUTED_HIDDEN * 4u, stream));
        CHECK_CUDA(cudaMemsetAsync(d_out2, 0xA5, KIMI_ROUTED_HIDDEN * 4u, stream));
        bool fb_ok  = kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out1, M_one, sc_std, stream, d_ext, 2u);
        bool ref_ok = kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out2, M_one, sc_std, stream, nullptr, 0u);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> h1(KIMI_ROUTED_HIDDEN), h2(KIMI_ROUTED_HIDDEN);
        CHECK_CUDA(cudaMemcpy(h1.data(), d_out1, KIMI_ROUTED_HIDDEN * 4u, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h2.data(), d_out2, KIMI_ROUTED_HIDDEN * 4u, cudaMemcpyDeviceToHost));
        uint64_t det1 = 0ull;
        for (size_t i = 0; i < KIMI_ROUTED_HIDDEN; i++) if (memcmp(&h1[i], &h2[i], 4) != 0) det1++;
        printf("  [Tiny ExtCap Guard M=1] rej_tiny=%d fb_ok=%d det=%llu\n", rej_tiny ? 1 : 0, fb_ok ? 1 : 0, (unsigned long long)det1);
        if (!rej_tiny || !fb_ok || !ref_ok || det1 != 0) ok = false;
    }

    // MoeDownPassCallbacks & moe_prefill_v7_query_down_ob_step verification (0-ULP vs pass_cb == nullptr)
    {
        struct CbState {
            cudaStream_t expected_stream = nullptr;
            uint32_t expected_ob_step    = 0u;
            uint32_t expected_n_passes   = 0u;
            uint32_t fc1_calls           = 0u;
            uint32_t pass_calls          = 0u;
            uint32_t ob_mask             = 0u;
            bool     contract_ok         = true;

            static void on_fc1(void* user, cudaStream_t st) {
                auto* s = static_cast<CbState*>(user);
                if (st != s->expected_stream || s->pass_calls != 0u) s->contract_ok = false;
                s->fc1_calls++;
            }
            static void on_pass(void* user, uint32_t pass, uint32_t n_passes,
                                uint32_t ob0, uint32_t ob_cnt, cudaStream_t st) {
                auto* s = static_cast<CbState*>(user);
                if (st != s->expected_stream || s->fc1_calls != 1u ||
                    pass != s->pass_calls || n_passes != s->expected_n_passes ||
                    ob_cnt != s->expected_ob_step || ob0 + ob_cnt > 28u) {
                    s->contract_ok = false;
                } else {
                    uint32_t slice_mask = ((1u << ob_cnt) - 1u) << ob0;
                    if ((s->ob_mask & slice_mask) != 0u) s->contract_ok = false;
                    s->ob_mask |= slice_mask;
                }
                s->pass_calls++;
            }
        };





        const uint32_t cb_ms[2] = {2048u, 4096u};
        for (uint32_t M_cb : cb_ms) {
            std::vector<uint32_t> ht(size_t(M_cb) * KIMI_TOP_K);
            std::vector<float> hg(size_t(M_cb) * KIMI_TOP_K);
            for (uint32_t r = 0; r < M_cb; r++) {
                for (uint32_t k = 0; k < KIMI_TOP_K; k++) {
                    ht[r * 16 + k] = (k < 11u) ? ((r * 13u + k * 17u) % 200u) : ((r * 37u + k * 53u) % 896u);
                    hg[r * 16 + k] = 0.03f + 0.005f * float(k);
                }
            }
            CHECK_CUDA(cudaMemcpy(d_tids, ht.data(), ht.size() * 4u, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_tg,   hg.data(), hg.size() * 4u, cudaMemcpyHostToDevice));

            int q_mode = -1;
            const uint32_t q_step = kimi_v7::moe_prefill_v7_query_down_ob_step(M_cb, &q_mode, 0);
            const uint32_t exp_passes = (q_step > 0u) ? (28u / q_step) : 0u;

            CbState st{};
            st.expected_stream   = stream;
            st.expected_ob_step  = q_step;
            st.expected_n_passes = exp_passes;
            kimi_v7::MoeDownPassCallbacks cb{};
            cb.on_fc1_done  = &CbState::on_fc1;
            cb.on_pass_done = &CbState::on_pass;
            cb.user         = &st;

            const size_t n = size_t(M_cb) * KIMI_ROUTED_HIDDEN;
            CHECK_CUDA(cudaMemsetAsync(d_out1, 0x7F, n * sizeof(float), stream));
            CHECK_CUDA(cudaMemsetAsync(d_out2, 0xA5, n * sizeof(float), stream));
            bool ok_base = kimi_v7::launch_moe_prefill_v7(
                d_lat, d_tids, d_tg, blobs, d_out1, M_cb, sc_ext, stream, d_ext, 6500u, nullptr, 0, 0);
            bool ok_cb = kimi_v7::launch_moe_prefill_v7(
                d_lat, d_tids, d_tg, blobs, d_out2, M_cb, sc_ext, stream, d_ext, 6500u, &cb, 0, 0);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> h1(n), h2(n);
            CHECK_CUDA(cudaMemcpy(h1.data(), d_out1, n * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h2.data(), d_out2, n * sizeof(float), cudaMemcpyDeviceToHost));
            const int cmp = std::memcmp(h1.data(), h2.data(), n * sizeof(float));
            const bool full_cov = (st.ob_mask == ((1u << 28u) - 1u));
            printf("  [DownPassCallbacks M=%4u] mode=%d ob_step=%u n_passes=%u fc1=%u pass=%u full_cov=%d bitdiff=%s\n",
                   M_cb, q_mode, q_step, exp_passes, st.fc1_calls, st.pass_calls, full_cov ? 1 : 0,
                   cmp == 0 ? "0" : "NONZERO");
            if (q_mode != 3 || q_step == 0u || (28u % q_step) != 0u ||
                !ok_base || !ok_cb || !st.contract_ok ||
                st.fc1_calls != 1u || st.pass_calls != exp_passes || !full_cov || cmp != 0) {
                fprintf(stderr, "  [FAIL] moe_prefill_v7 MoeDownPassCallbacks parity/coverage failed at M=%u!\n", M_cb);
                ok = false;
            }
        }

    }

    // Bench M=4096 Uniform & Skewed
    for (int mode = 0; mode < 2; mode++) {
        std::vector<uint32_t> ht(size_t(MAX_M) * KIMI_TOP_K);
        std::vector<float> hg(size_t(MAX_M) * KIMI_TOP_K);
        for (uint32_t r = 0; r < MAX_M; r++)
            for (uint32_t k = 0; k < KIMI_TOP_K; k++) {
                ht[r * 16 + k] = (mode == 0) ? ((r * 37u + k * 53u) % 896u)
                                             : ((k < 11u) ? ((r * 13u + k * 17u) % 200u) : ((r * 37u + k * 53u) % 896u));
                hg[r * 16 + k] = 0.03f + 0.005f * float(k);
            }
        CHECK_CUDA(cudaMemcpy(d_tids, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tg,   hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
        float ms = bench_ms(stream, 2, 6, [&]() {
            kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out1, MAX_M, sc_ext, stream, d_ext, 6500u);
        });
        printf("  [M=4096 Mode=%-7s] moe_v7=%.3f ms/L (92L=%.1f ms)\n",
               mode == 0 ? "Uniform" : "Skewed", ms, ms * 92.0);
    }

    // 6b. Wave F2: MoE pre- and post-WHT Parity, Fail-Closed & GB10 A/B
    {
        // Direct sign-verifier eligibility assertion on real Layer 1 blobs (proves zero false-green fallback!)
        kimi_v7::MoeV7SignMeta* d_sign_meta = nullptr;
        CHECK_CUDA(cudaMalloc(&d_sign_meta, sizeof(kimi_v7::MoeV7SignMeta)));
        kimi_v7::MoeV7SignMeta h_sign_meta{};
        bool ok_vs = kimi_v7::launch_moe_v7_verify_signs(blobs, d_sign_meta, true, true, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(&h_sign_meta, d_sign_meta, sizeof(kimi_v7::MoeV7SignMeta), cudaMemcpyDeviceToHost));
        printf("  [WaveF2 VerifySigns L1] ok=%d sign_in_ok=%u sign_out_ok=%u max_abs_in_scale=%.4e\n",
               ok_vs ? 1 : 0, h_sign_meta.sign_in_ok, h_sign_meta.sign_out_ok, h_sign_meta.max_abs_in_scale);
        if (!ok_vs || h_sign_meta.sign_in_ok != 1u || h_sign_meta.sign_out_ok != 1u ||
            !(h_sign_meta.max_abs_in_scale > 0.0f) || !std::isfinite(h_sign_meta.max_abs_in_scale)) {
            fprintf(stderr, "  [FAIL] WaveF2 verify_signs did not certify real Layer 1 blobs!\n");
            ok = false;
        }

        MoeTestBufs bufs{blobs, d_lat, d_tids, d_tg, d_out1, d_out2, d_ext, &sc_ext, stream};
        if (!moe_f2_parity_arms(bufs, d_sign_meta)) ok = false;
        if (!moe_f2_fail_closed(bufs, d_sign_meta, h_sign_meta)) ok = false;
        if (!moe_f2_clip_blocks_22_23(bufs)) ok = false;
        cudaFree(d_sign_meta);
    }

    sc_ext.free(); sc_std.free();
    cudaFree(d_lat); cudaFree(d_tids); cudaFree(d_tg); cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_ext);
    return ok;
}

// ============================================================================
// TEST 7: DSA query-owner merge (phase B of the lossless DSA owner-merge wire cut)
//   Each SP row owner merges only its own query rows from rank-major [ranks, my_rows, K] pairs.
//   The result must be byte-identical to merging all M rows at once (the all-gather path) and to a
//   CPU (score DESC, pos ASC) reference, including cross-rank ties, sentinel tails, uneven owners
//   and zero-row owners.
// ============================================================================
static bool host_dsa_pair_better(const kimi_v7::DsaScorePosV7& a, const kimi_v7::DsaScorePosV7& b) {
    const bool va = (a.pos != 0xFFFFFFFFu) && (a.score > -1e37f);
    const bool vb = (b.pos != 0xFFFFFFFFu) && (b.score > -1e37f);
    if (va != vb) return va;
    if (!va) return false;
    return (a.score > b.score) || (a.score == b.score && a.pos < b.pos);
}

static bool dsa_owner_merge_case(uint32_t ranks, uint32_t M, uint32_t K, cudaStream_t stream) {
    using kimi_v7::DsaScorePosV7;
    // Rank-major [ranks, M, K]: each rank's row is sorted (score DESC, pos ASC) with sentinel tails;
    // positions are disjoint across ranks (pos % ranks == rank) and scores tie heavily across ranks.
    std::vector<DsaScorePosV7> pairs(size_t(ranks) * M * K, DsaScorePosV7{-FLT_MAX, 0xFFFFFFFFu});
    for (uint32_t r = 0; r < ranks; r++) {
        for (uint32_t i = 0; i < M; i++) {
            const uint32_t valid = K - ((i * 11u + r * 29u) % (K / 2u + 1u));
            std::vector<DsaScorePosV7> lst(valid);
            for (uint32_t k = 0; k < valid; k++) {
                lst[k].score = float((i * 37u + k * 13u + r * 3u) % 89u) * 0.5f - 7.0f;
                lst[k].pos   = (k * ranks + r) * 5u + (i % 5u);
            }
            std::stable_sort(lst.begin(), lst.end(), host_dsa_pair_better);
            std::copy(lst.begin(), lst.end(), pairs.begin() + (size_t(r) * M + i) * K);
        }
    }
    std::vector<uint32_t> cpu(size_t(M) * K);
    for (uint32_t i = 0; i < M; i++) {
        std::vector<DsaScorePosV7> all;
        for (uint32_t r = 0; r < ranks; r++) {
            all.insert(all.end(), pairs.begin() + (size_t(r) * M + i) * K, pairs.begin() + (size_t(r) * M + i + 1u) * K);
        }
        std::stable_sort(all.begin(), all.end(), host_dsa_pair_better);
        for (uint32_t k = 0; k < K; k++) cpu[size_t(i) * K + k] = all[k].pos;
    }

    DsaScorePosV7* d_pairs = nullptr;
    uint32_t* d_full = nullptr;
    uint32_t* d_own  = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pairs, pairs.size() * sizeof(DsaScorePosV7)));
    CHECK_CUDA(cudaMalloc(&d_full,  size_t(M) * K * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_own,   size_t(M) * K * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(d_pairs, pairs.data(), pairs.size() * sizeof(DsaScorePosV7), cudaMemcpyHostToDevice));
    bool ok = kimi_v7::launch_dsa_merge_ranks_topk_v7(d_pairs, ranks, M, K, d_full, nullptr, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<uint32_t> full(size_t(M) * K);
    CHECK_CUDA(cudaMemcpy(full.data(), d_full, full.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    ok = ok && std::memcmp(full.data(), cpu.data(), full.size() * sizeof(uint32_t)) == 0;

    uint32_t owners_with_rows = 0u;
    for (uint32_t o = 0; o < ranks && ok; o++) {
        const uint32_t r0 = kimi_comm_v5_owner_row_begin(o, M, ranks);
        const uint32_t rc = kimi_comm_v5_owner_row_count(o, M, ranks);
        if (rc == 0u) continue;  // zero-row owners skip phase B entirely
        owners_with_rows++;
        // What the owner-scatter wait delivers: rank-major [ranks, rc, K] for rows [r0, r0 + rc).
        std::vector<DsaScorePosV7> sub(size_t(ranks) * rc * K);
        for (uint32_t r = 0; r < ranks; r++) {
            std::copy(pairs.begin() + (size_t(r) * M + r0) * K, pairs.begin() + (size_t(r) * M + r0 + rc) * K,
                      sub.begin() + size_t(r) * rc * K);
        }
        CHECK_CUDA(cudaMemcpy(d_pairs, sub.data(), sub.size() * sizeof(DsaScorePosV7), cudaMemcpyHostToDevice));
        ok = kimi_v7::launch_dsa_merge_ranks_topk_v7(d_pairs, ranks, rc, K, d_own, nullptr, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<uint32_t> own(size_t(rc) * K);
        CHECK_CUDA(cudaMemcpy(own.data(), d_own, own.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        ok = ok && std::memcmp(own.data(), full.data() + size_t(r0) * K, own.size() * sizeof(uint32_t)) == 0;
    }
    CHECK_CUDA(cudaFree(d_pairs));
    CHECK_CUDA(cudaFree(d_full));
    CHECK_CUDA(cudaFree(d_own));
    printf("  ranks=%u M=%4u K=%4u owners_with_rows=%u : owner merge vs full merge vs CPU -> %s\n",
           ranks, M, K, owners_with_rows, ok ? "0-byte diff (PASS)" : "MISMATCH (FAIL)");
    return ok;
}

static bool test_dsa_owner_merge_v7(cudaStream_t stream) {
    printf("\n===========================================================================\n");
    printf("[7] DSA query-owner merge — per-owner rank-major merge == full all-gather merge\n");
    printf("===========================================================================\n");
    bool ok = true;
    ok = dsa_owner_merge_case(6u, 37u, 2048u, stream) && ok;   // uneven owners (7,6,6,6,6,6)
    ok = dsa_owner_merge_case(6u, 683u, 2048u, stream) && ok;  // full-chunk owner geometry
    ok = dsa_owner_merge_case(6u, 5u, 1000u, stream) && ok;    // zero-row owner, non-power-of-2 K
    ok = dsa_owner_merge_case(2u, 9u, 96u, stream) && ok;      // minimum multi-rank world
    return ok;
}


// ============================================================================
// TEST 8: Prefill-only replicated shared K2 + router (the row owner holds all six TP shards)
//   Shared: the owner folds the six shard partials in rank order on its own rows only
//   (launch_shared_k2_prefill_v7_fold). The result must be byte-identical to running every TP shard on all
//   rows (launch_shared_k2_prefill_v7, the sharded path) and folding (((((0 + p0) + p1) + p2) + p3) + p4) + p5,
//   the comm_v5 owner-reduce order, on those rows.
//   Router: the multi-shard router on the owner rows must equal each shard's router on all rows, row for row.
//   Layouts: full-M owners, ping-pong halves packed [H0 owner rows | H1 owner rows], uneven and zero-row owners.
// ============================================================================
struct RepSeg {
    uint32_t row0;  // first global row
    uint32_t rows;
};

struct RepCtx {
    const std::vector<kimi::LoadedLayer>* shards = nullptr;  // TP ranks 0..5 of layer 1
    __nv_bfloat16*    d_x     = nullptr;  // [M_max, 7168]
    __nv_bfloat16*    d_xpack = nullptr;  // [M_max, 7168] packed owner rows
    float*            d_ref   = nullptr;  // [M_max, 7168] one shard partial
    float*            d_own   = nullptr;  // [M_max, 7168] owner fold
    float*            d_rscr  = nullptr;  // [M_max, 896]
    kimi::RouterCand* d_rc    = nullptr;  // [M_max, 16] single-shard reference
    kimi::RouterCand* d_rcm   = nullptr;  // [6, M_max, 16] multi-shard owner candidates
    kimi_v7::SharedK2PrefillScratch* sc = nullptr;
    cudaStream_t      stream  = nullptr;
};

static void rep_shard_ptrs(const kimi::LoadedLayer& L, const uint8_t*& g, const uint8_t*& u, const uint8_t*& d,
                           const __half*& sc) {
    g = L.shared_gate_k2; u = L.shared_up_k2; d = L.shared_down_k2; sc = L.shared_scales;
}

// Reference: TP6 shared partials on all M rows folded on the host in rank order, plus per-shard router lists.
static bool rep_reference(RepCtx& c, uint32_t M, std::vector<float>& acc,
                          std::vector<std::vector<kimi::RouterCand>>& rc) {
    const size_t n = size_t(M) * KIMI_HIDDEN;
    std::vector<float> part(n);
    acc.assign(n, 0.0f);
    rc.assign(6, std::vector<kimi::RouterCand>(size_t(M) * KIMI_TOP_K));
    bool ok = true;
    for (uint32_t s = 0u; s < 6u; s++) {
        const kimi::LoadedLayer& L = (*c.shards)[s];
        const uint8_t *g, *u, *d; const __half* sc;
        rep_shard_ptrs(L, g, u, d, sc);
        ok = kimi_v7::launch_shared_k2_prefill_v7(c.d_x, g, u, d, sc, c.d_ref, M, *c.sc, c.stream) && ok;
        ok = kimi_v7::launch_router_bf16_tc_local_prefill_v7(c.d_x, L.w_router, L.router_bias, L.router_offset,
                                                             L.router_count, c.d_rc, c.d_rscr, M, c.stream) && ok;
        CHECK_CUDA(cudaStreamSynchronize(c.stream));
        CHECK_CUDA(cudaMemcpy(part.data(), c.d_ref, n * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(rc[s].data(), c.d_rc, rc[s].size() * sizeof(kimi::RouterCand), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; i++) acc[i] = ((s == 0u) ? 0.0f : acc[i]) + part[i];
    }
    return ok;
}

// One owner: pack its segments, fold the six shards, run the multi-shard router per segment, compare bitwise.
static bool rep_owner(RepCtx& c, const std::vector<RepSeg>& segs, const std::vector<float>& acc,
                      const std::vector<std::vector<kimi::RouterCand>>& rc, uint64_t& sh_diff, uint64_t& rt_diff) {
    uint32_t rows = 0u;
    for (const RepSeg& sg : segs) {
        CHECK_CUDA(cudaMemcpyAsync(c.d_xpack + uint64_t(rows) * KIMI_HIDDEN, c.d_x + uint64_t(sg.row0) * KIMI_HIDDEN,
                                   size_t(sg.rows) * KIMI_HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                   c.stream));
        rows += sg.rows;
    }
    if (rows == 0u) return true;
    CHECK_CUDA(cudaMemsetAsync(c.d_own, 0xA5, size_t(rows) * KIMI_HIDDEN * sizeof(float), c.stream));
    bool ok = true;
    kimi_v7::RouterShardsV7 tab{};
    for (uint32_t s = 0u; s < 6u; s++) {
        const kimi::LoadedLayer& L = (*c.shards)[s];
        const uint8_t *g, *u, *d; const __half* sc;
        rep_shard_ptrs(L, g, u, d, sc);
        ok = kimi_v7::launch_shared_k2_prefill_v7_fold(c.d_xpack, g, u, d, sc, c.d_own, rows, s == 0u,
                                                       *c.sc, c.stream) && ok;
        tab.w[s] = L.w_router; tab.bias[s] = L.router_bias;
        tab.offset[s] = L.router_offset; tab.count[s] = L.router_count;
    }
    std::vector<float> own(size_t(rows) * KIMI_HIDDEN);
    CHECK_CUDA(cudaStreamSynchronize(c.stream));
    CHECK_CUDA(cudaMemcpy(own.data(), c.d_own, own.size() * sizeof(float), cudaMemcpyDeviceToHost));
    uint32_t r_off = 0u;
    for (const RepSeg& sg : segs) {
        for (size_t i = 0; i < size_t(sg.rows) * KIMI_HIDDEN; i++) {
            const float ref = acc[size_t(sg.row0) * KIMI_HIDDEN + i];
            const float got = own[size_t(r_off) * KIMI_HIDDEN + i];
            if (std::memcmp(&ref, &got, sizeof(float)) != 0 || !std::isfinite(got)) sh_diff++;
        }
        // The bridge runs the router per SP partition straight from the owner rows of that partition.
        if (sg.rows > 0u) {
            ok = kimi_v7::launch_router_bf16_tc_local_multi_prefill_v7(
                     c.d_xpack + uint64_t(r_off) * KIMI_HIDDEN, tab, 6u, c.d_rcm, c.d_rscr, sg.rows, c.stream) && ok;
            CHECK_CUDA(cudaStreamSynchronize(c.stream));
            std::vector<kimi::RouterCand> got(size_t(6) * sg.rows * KIMI_TOP_K);
            CHECK_CUDA(cudaMemcpy(got.data(), c.d_rcm, got.size() * sizeof(kimi::RouterCand), cudaMemcpyDeviceToHost));
            for (uint32_t s = 0u; s < 6u; s++) {
                const kimi::RouterCand* ref = rc[s].data() + size_t(sg.row0) * KIMI_TOP_K;
                const kimi::RouterCand* gr  = got.data() + size_t(s) * sg.rows * KIMI_TOP_K;
                for (size_t k = 0; k < size_t(sg.rows) * KIMI_TOP_K; k++) {
                    if (std::memcmp(&ref[k], &gr[k], sizeof(kimi::RouterCand)) != 0) rt_diff++;
                }
            }
        }
        r_off += sg.rows;
    }
    return ok;
}

// pp_M0 == 0: full-M owners; otherwise ping-pong halves packed [H0 owner rows | H1 owner rows].
static bool rep_case(RepCtx& c, uint32_t M, uint32_t pp_M0, const std::vector<float>& acc,
                     const std::vector<std::vector<kimi::RouterCand>>& rc) {
    uint64_t sh_diff = 0ull, rt_diff = 0ull;
    uint32_t zero_owners = 0u;
    bool ok = true;
    for (uint32_t o = 0u; o < 6u; o++) {
        std::vector<RepSeg> segs;
        if (pp_M0 == 0u) {
            segs.push_back({kimi_comm_v5_owner_row_begin(o, M, 6u), kimi_comm_v5_owner_row_count(o, M, 6u)});
        } else {
            const uint32_t pp_M1 = M - pp_M0;
            segs.push_back({kimi_comm_v5_owner_row_begin(o, pp_M0, 6u), kimi_comm_v5_owner_row_count(o, pp_M0, 6u)});
            segs.push_back({pp_M0 + kimi_comm_v5_owner_row_begin(o, pp_M1, 6u),
                            kimi_comm_v5_owner_row_count(o, pp_M1, 6u)});
        }
        uint32_t rows = 0u;
        for (const RepSeg& sg : segs) rows += sg.rows;
        if (rows == 0u) zero_owners++;
        ok = rep_owner(c, segs, acc, rc, sh_diff, rt_diff) && ok;
    }
    printf("  M=%4u %-9s zero_row_owners=%u : shared fold bit_diff=%llu | router cand bit_diff=%llu -> %s\n",
           M, pp_M0 ? "ping-pong" : "full-M", zero_owners, (unsigned long long)sh_diff,
           (unsigned long long)rt_diff, (ok && sh_diff == 0ull && rt_diff == 0ull) ? "PASS" : "FAIL");
    return ok && sh_diff == 0ull && rt_diff == 0ull;
}

static bool test_replicated_shared_router_v7(const std::string& model_dir, const kimi::LoadedLayer& l1,
                                             cudaStream_t stream) {
    printf("\n===========================================================================\n");
    printf("[8] Replicated shared K2 + router — row-owner fold of 6 TP shards == TP6 partials folded 0..5\n");
    printf("===========================================================================\n");
    std::vector<kimi::LoadedLayer> shards(6);
    shards[0] = l1;  // shallow view of the caller's rank-0 layer (never freed here)
    bool ok = true;
    for (uint32_t r = 1u; r < 6u && ok; r++) {
        kimi::Exlr8Loader ld(model_dir, r, 6u);
        ok = ld.load_layer(1u, shards[r], /*load_moe=*/true) && shards[r].shared_gate_k2 != nullptr;
    }
    if (!ok) {
        fprintf(stderr, "  ERROR: failed to load the TP6 shards of layer 1\n");
    }
    const uint32_t MAX_M = 4096u;
    RepCtx c{};
    c.shards = &shards;
    c.stream = stream;
    kimi_v7::SharedK2PrefillScratch sc{};
    c.sc = &sc;
    if (ok) {
        std::vector<__nv_bfloat16> h_x(size_t(MAX_M) * KIMI_HIDDEN);
        fill_rand_bf16(h_x, 8008u, 0.25f);
        CHECK_CUDA(sc.alloc() ? cudaSuccess : cudaErrorUnknown);
        CHECK_CUDA(cudaMalloc(&c.d_x,     h_x.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&c.d_xpack, h_x.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&c.d_ref,   size_t(MAX_M) * KIMI_HIDDEN * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&c.d_own,   size_t(MAX_M) * KIMI_HIDDEN * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&c.d_rscr,  size_t(MAX_M) * KIMI_EXPERTS * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&c.d_rc,    size_t(MAX_M) * KIMI_TOP_K * sizeof(kimi::RouterCand)));
        CHECK_CUDA(cudaMalloc(&c.d_rcm,   size_t(6) * MAX_M * KIMI_TOP_K * sizeof(kimi::RouterCand)));
        CHECK_CUDA(cudaMemcpy(c.d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        std::vector<float> acc;
        std::vector<std::vector<kimi::RouterCand>> rc;
        const uint32_t ms[3] = {4096u, 1000u, 5u};  // full chunk, uneven owners, zero-row owner
        for (uint32_t M : ms) {
            ok = rep_reference(c, M, acc, rc) && ok;
            ok = rep_case(c, M, 0u, acc, rc) && ok;
            if (M == 4096u) ok = rep_case(c, M, 2048u, acc, rc) && ok;  // bridge ping-pong split
        }

        // Timing: one TP6 shard on all M rows vs the owner's six shards on its packed 683 rows.
        const uint32_t own = kimi_comm_v5_owner_row_count(0u, MAX_M, 6u);
        const uint8_t *g, *u, *d; const __half* scl;
        rep_shard_ptrs(l1, g, u, d, scl);
        float ms_tp6 = bench_ms(stream, 2, 6, [&]() {
            kimi_v7::launch_shared_k2_prefill_v7(c.d_x, g, u, d, scl, c.d_ref, MAX_M, sc, stream);
        });
        float ms_rep = bench_ms(stream, 2, 6, [&]() {
            for (uint32_t s = 0u; s < 6u; s++) {
                const uint8_t *g2, *u2, *d2; const __half* s2;
                rep_shard_ptrs(shards[s], g2, u2, d2, s2);
                kimi_v7::launch_shared_k2_prefill_v7_fold(c.d_x, g2, u2, d2, s2, c.d_own, own, s == 0u, sc, stream);
            }
        });
        printf("  [Timing] shared TP6 shard M=%u: %.3f ms/L | replicated 6 shards x %u owner rows: %.3f ms/L\n",
               MAX_M, ms_tp6, own, ms_rep);
    }
    sc.free();
    cudaFree(c.d_x); cudaFree(c.d_xpack); cudaFree(c.d_ref); cudaFree(c.d_own);
    cudaFree(c.d_rscr); cudaFree(c.d_rc); cudaFree(c.d_rcm);
    for (uint32_t r = 1u; r < 6u; r++) {
        shards[r].dense_buf.free();
        shards[r].moe_tp6_buf.free();
        shards[r].shared_k2_buf.free();
    }
    return ok;
}


// ============================================================================
// TEST 9: Fused MoE Down finalize + ReduceScatter staging (no FP32 round trip)
//   Six simulated TP ranks (distinct routing and gates) each run the post-WHT MoE. Every pass is packed into a
//   ping-pong staging slot (pass % 2) in the comm_v5 row-owner layout and folded into the owner rows in rank
//   order 0..5 on the same stream, exactly like owner_reduce_f32, before the slot is reused. The fused path
//   (Q14.17 -> staging, L2 discard) must match the previous path (in-place FP32 finalize + FP32 row/column copy,
//   {8,8,6,6}, one memset) and a CPU rank-ordered fold of the standalone FP32 outputs bit for bit.
//   Then times the previous vs new MoE Down + RS staging at M=4096 on this GPU.
// ============================================================================
constexpr uint32_t T9_RANKS = 6u;
constexpr uint64_t T9_PEER  = 4ull << 20;  // comm_v5 prefill_peer_bytes
constexpr uint32_t T9_GRID  = 16u;         // comm_v5 prefill_grid cap

__host__ __device__ inline void t9_owner_span(uint32_t owner, uint32_t rows, uint32_t& r0, uint32_t& rc) {
    const uint32_t base = rows / T9_RANKS, rem = rows % T9_RANKS;
    r0 = owner * base + (owner < rem ? owner : rem);
    rc = base + (owner < rem ? 1u : 0u);
}

__global__ __launch_bounds__(256)
void t9_pack_kernel(kimi::PostWhtPackArgs a, const uint32_t* sign_ok, const uint32_t* sign_mask) {
    a.sign_mask = (*sign_ok != 0u) ? sign_mask : nullptr;
    kimi::postwht_pack_rows<4u>(a, blockIdx.x * 8u + (threadIdx.x >> 5u), gridDim.x * 8u);
}

// Previous staging: the float4 loop of comm_v5 prefill_row_col_scatter_send_f32_kernel.
__global__ __launch_bounds__(256)
void t9_copy_kernel(const float* __restrict__ in, uint8_t* dst, uint32_t rows, uint32_t col_off, uint32_t slice_cols) {
    const uint32_t gid = blockIdx.x * 256u + threadIdx.x, stride = gridDim.x * 256u;
    const uint32_t slice_v4 = slice_cols >> 2u, total_v4 = KIMI_ROUTED_HIDDEN >> 2u, off_v4 = col_off >> 2u;
    for (uint32_t owner = 0u; owner < T9_RANKS; owner++) {
        uint32_t r0 = 0u, rc = 0u;
        t9_owner_span(owner, rows, r0, rc);
        float4* dst4 = reinterpret_cast<float4*>(dst + owner * T9_PEER);
        for (uint32_t i4 = gid; i4 < rc * slice_v4; i4 += stride) {
            const uint32_t lr = i4 / slice_v4, c4 = i4 - lr * slice_v4;
            dst4[i4] = reinterpret_cast<const float4*>(in)[uint64_t(r0 + lr) * total_v4 + off_v4 + c4];
        }
    }
}

// owner_reduce_f32 order: fold = fold + rank contribution, starting from +0.0f, ranks in order 0..5.
__global__ __launch_bounds__(256)
void t9_fold_kernel(const uint8_t* slot, float* fold, uint32_t rows, uint32_t col_off, uint32_t slice_cols) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= rows * slice_cols) return;
    const uint32_t row = i / slice_cols, c = i - row * slice_cols;
    uint32_t owner = 0u, r0 = 0u, rc = 0u;
    for (; owner < T9_RANKS; owner++) {
        t9_owner_span(owner, rows, r0, rc);
        if (row < r0 + rc) break;
    }
    const float v = reinterpret_cast<const float*>(slot + owner * T9_PEER)[uint64_t(row - r0) * slice_cols + c];
    float* f = fold + uint64_t(row) * KIMI_ROUTED_HIDDEN + col_off + c;
    *f = *f + v;
}

struct T9Ctx {
    uint8_t* stage   = nullptr;  // 2 ping-pong slots x 6 owners x T9_PEER
    float*   fold    = nullptr;  // nullptr: timing only
    float*   accum   = nullptr;
    uint32_t M       = 0u;
    uint32_t discard = 1u;

    uint8_t* slot(uint32_t pass) const { return stage + uint64_t(pass & 1u) * T9_RANKS * T9_PEER; }
    void fold_slot(const uint8_t* sl, uint32_t ob0, uint32_t ob_cnt, cudaStream_t st) const {
        if (!fold) return;
        const uint32_t n = M * ob_cnt * 128u;
        t9_fold_kernel<<<(n + 255u) / 256u, 256, 0, st>>>(sl, fold, M, ob0 * 128u, ob_cnt * 128u);
    }
    static void on_pass(void* u, uint32_t pass, uint32_t, uint32_t ob0, uint32_t ob_cnt, cudaStream_t st) {
        auto* c = static_cast<T9Ctx*>(u);
        t9_copy_kernel<<<T9_GRID, 256, 0, st>>>(c->accum, c->slot(pass), c->M, ob0 * 128u, ob_cnt * 128u);
        c->fold_slot(c->slot(pass), ob0, ob_cnt, st);
    }
    static void on_pack(void* u, uint32_t pass, uint32_t, uint32_t ob0, uint32_t ob_cnt,
                        const kimi_v7::MoeV7SignMeta* meta, cudaStream_t st) {
        auto* c = static_cast<T9Ctx*>(u);
        kimi::PostWhtPackArgs a{};
        a.accum = reinterpret_cast<const int32_t*>(c->accum);
        a.dst = c->slot(pass);
        a.peer_stride = T9_PEER;
        a.rows = c->M;
        a.total_cols = KIMI_ROUTED_HIDDEN;
        a.col_off = ob0 * 128u;
        a.slice_cols = ob_cnt * 128u;
        a.ranks = T9_RANKS;
        a.discard = c->discard;
        t9_pack_kernel<<<T9_GRID, 256, 0, st>>>(a, &meta->sign_out_ok, meta->sign_out_mask);
        c->fold_slot(c->slot(pass), ob0, ob_cnt, st);
    }
};

static void t9_set_routing(const MoeTestBufs& b, uint32_t M, uint32_t r, bool impulse) {
    std::vector<uint32_t> ht(size_t(M) * KIMI_TOP_K);
    std::vector<float> hg(size_t(M) * KIMI_TOP_K);
    for (uint32_t row = 0; row < M; row++) {
        for (uint32_t k = 0; k < KIMI_TOP_K; k++) {
            ht[row * 16 + k] = (k < 11u) ? ((row * 13u + k * 17u + r * 29u) % 200u)
                                         : ((row * 37u + k * 53u + r * 101u) % 896u);
            hg[row * 16 + k] = impulse ? 5000.0f : (0.03f + 0.005f * float(k)) * (1.0f + 0.25f * float(r));
        }
    }
    CHECK_CUDA(cudaMemcpy(b.d_tids, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b.d_tg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
}

// One case: fused (plan, L2 discard) vs previous ({8,8,6,6}, one memset, FP32 copy) vs CPU fold, all bitwise.
static bool t9_case(const MoeTestBufs& b, uint8_t* d_stage, float* d_fold_new, float* d_fold_old,
                    uint32_t M, uint32_t ob_override, uint32_t plan, bool impulse) {
    const size_t n = size_t(M) * KIMI_ROUTED_HIDDEN;
    CHECK_CUDA(cudaMemset(d_fold_new, 0, n * 4));
    CHECK_CUDA(cudaMemset(d_fold_old, 0, n * 4));
    std::vector<float> h_ref(n, 0.0f), h_out(n);
    bool launch_ok = true;
    for (uint32_t r = 0; r < T9_RANKS; r++) {
        t9_set_routing(b, M, r, impulse);
        kimi_v7::MoeDownPassCallbacks cb_ref{};
        cb_ref.ob_step_override = ob_override;
        cb_ref.down_plan = plan;
        launch_ok &= kimi_v7::launch_moe_prefill_v7(b.d_lat, b.d_tids, b.d_tg, b.blobs, b.d_out1, M, *b.sc_ext,
                                                    b.stream, b.d_ext, 6500u, &cb_ref, 1, 1, nullptr);
        CHECK_CUDA(cudaStreamSynchronize(b.stream));
        CHECK_CUDA(cudaMemcpy(h_out.data(), b.d_out1, n * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; i++) h_ref[i] = h_ref[i] + h_out[i];

        T9Ctx old_ctx{d_stage, d_fold_old, b.d_out2, M, 0u};
        kimi_v7::MoeDownPassCallbacks cb_old{};
        cb_old.on_pass_done = &T9Ctx::on_pass;
        cb_old.user = &old_ctx;
        cb_old.ob_step_override = ob_override;
        // Previous schedule; the sign-fallback case keeps the case plan so both paths flip to the fallback
        // in the same pass (blocks finalized before the flip keep the WHT result by design).
        cb_old.down_plan = impulse ? plan : uint32_t(kimi_v7::MOE_DOWN_PLAN_8866);
        cb_old.zero_whole_accum = true;
        launch_ok &= kimi_v7::launch_moe_prefill_v7(b.d_lat, b.d_tids, b.d_tg, b.blobs, b.d_out2, M, *b.sc_ext,
                                                    b.stream, b.d_ext, 6500u, &cb_old, 1, 1, nullptr);
        T9Ctx new_ctx{d_stage, d_fold_new, b.d_out2, M, 1u};
        kimi_v7::MoeDownPassCallbacks cb_new{};
        cb_new.pack_postwht = &T9Ctx::on_pack;
        cb_new.user = &new_ctx;
        cb_new.ob_step_override = ob_override;
        cb_new.down_plan = plan;
        launch_ok &= kimi_v7::launch_moe_prefill_v7(b.d_lat, b.d_tids, b.d_tg, b.blobs, b.d_out2, M, *b.sc_ext,
                                                    b.stream, b.d_ext, 6500u, &cb_new, 1, 1, nullptr);
        CHECK_CUDA(cudaStreamSynchronize(b.stream));
    }
    std::vector<float> h_new(n), h_old(n);
    CHECK_CUDA(cudaMemcpy(h_new.data(), d_fold_new, n * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_old.data(), d_fold_old, n * 4, cudaMemcpyDeviceToHost));
    uint64_t d_new_old = 0ull, d_new_ref = 0ull, nonfin = 0ull;
    for (size_t i = 0; i < n; i++) {
        d_new_old += (std::memcmp(&h_new[i], &h_old[i], 4) != 0) ? 1u : 0u;
        d_new_ref += (std::memcmp(&h_new[i], &h_ref[i], 4) != 0) ? 1u : 0u;
        nonfin += std::isfinite(h_new[i]) ? 0u : 1u;
    }
    static const char* kPlan[3] = {"8,8,8,4", "8,8,6,6", "10,10,8"};
    printf("  [J3 Fused RS M=%4u ob_step=%2u plan={%s}%s] 6-rank ping-pong fold bit_diff new-vs-prev=%llu "
           "new-vs-CPU=%llu nonfin=%llu\n", M, ob_override, kPlan[plan], impulse ? " sign-fallback" : "",
           (unsigned long long)d_new_old, (unsigned long long)d_new_ref, (unsigned long long)nonfin);
    return launch_ok && d_new_old == 0ull && d_new_ref == 0ull && nonfin == 0ull;
}

// GB10 timing at M=4096: previous MoE Down + RS staging vs the new path, one lever at a time.
static void t9_bench(const MoeTestBufs& b, uint8_t* d_stage) {
    const uint32_t M = 4096u;
    std::vector<uint32_t> ht(size_t(M) * KIMI_TOP_K);
    std::vector<float> hg(size_t(M) * KIMI_TOP_K);
    for (uint32_t r = 0; r < M; r++) {
        for (uint32_t k = 0; k < KIMI_TOP_K; k++) {
            ht[r * 16 + k] = (r * 37u + k * 53u) % 896u;
            hg[r * 16 + k] = 0.03f + 0.005f * float(k);
        }
    }
    CHECK_CUDA(cudaMemcpy(b.d_tids, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b.d_tg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
    struct Arm { const char* tag; bool fused; uint32_t plan; uint32_t discard; bool whole; };
    const Arm arms[6] = {
        {"prev: {8,8,6,6} memset+WHT+FP32 copy", false, kimi_v7::MOE_DOWN_PLAN_8866,   0u, true},
        {"new:  {8,8,8,4} slice0+fused+discard", true,  kimi_v7::MOE_DOWN_PLAN_AUTO,   1u, false},
        {"      fused only (8866, memset, keep)", true,  kimi_v7::MOE_DOWN_PLAN_8866,   0u, true},
        {"      + per-pass L2 slice zeroing   ", true,  kimi_v7::MOE_DOWN_PLAN_8866,   0u, false},
        {"      + discard.global.L2           ", true,  kimi_v7::MOE_DOWN_PLAN_8866,   1u, false},
        {"      3-pass {10,10,8} (probe)      ", true,  kimi_v7::MOE_DOWN_PLAN_10_10_8, 1u, false},
    };
    float prev_ms = 0.0f;
    for (const Arm& a : arms) {
        T9Ctx ctx{d_stage, nullptr, b.d_out2, M, a.discard};
        kimi_v7::MoeDownPassCallbacks cb{};
        cb.user = &ctx;
        cb.ob_step_override = 8u;
        cb.down_plan = a.plan;
        cb.zero_whole_accum = a.whole;
        if (a.fused) cb.pack_postwht = &T9Ctx::on_pack; else cb.on_pass_done = &T9Ctx::on_pass;
        const float ms = bench_ms(b.stream, 2, 8, [&]() {
            kimi_v7::launch_moe_prefill_v7(b.d_lat, b.d_tids, b.d_tg, b.blobs, b.d_out2, M, *b.sc_ext,
                                           b.stream, b.d_ext, 6500u, &cb, 1, 1, nullptr);
        });
        if (!a.fused) prev_ms = ms;
        printf("  [J3 Bench M=4096 %s] MoE+RS staging=%.3f ms/L  delta=%+.3f ms/L  (92L: %+.1f ms/chunk)\n",
               a.tag, ms, ms - prev_ms, (ms - prev_ms) * 92.0f);
    }
}

static bool test_moe_rs_fused_v7(const kimi::LoadedLayer& l1, cudaStream_t stream) {
    printf("\n===========================================================================\n");
    printf("[9] Fused MoE Down finalize + ReduceScatter staging — 6-rank fold parity & GB10 A/B\n");
    printf("===========================================================================\n");
    const uint32_t MAX_M = 4096u;
    std::vector<__nv_bfloat16> h_lat(size_t(MAX_M) * KIMI_ROUTED_HIDDEN);
    fill_rand_bf16(h_lat, 6001u, 0.25f);
    MoeTestBufs b{};
    kimi_v7::MoeV7Scratch sc{};
    b.blobs = static_cast<const uint8_t*>(l1.moe_tp6_buf.ptr);
    b.sc_ext = &sc;
    b.stream = stream;
    uint8_t* d_stage = nullptr;
    float *d_fold_new = nullptr, *d_fold_old = nullptr;
    const size_t n_max = size_t(MAX_M) * KIMI_ROUTED_HIDDEN;
    CHECK_CUDA(cudaMalloc(&b.d_lat, n_max * 2));
    CHECK_CUDA(cudaMalloc(&b.d_tids, size_t(MAX_M) * KIMI_TOP_K * 4));
    CHECK_CUDA(cudaMalloc(&b.d_tg, size_t(MAX_M) * KIMI_TOP_K * 4));
    CHECK_CUDA(cudaMalloc(&b.d_out1, n_max * 4));
    CHECK_CUDA(cudaMalloc(&b.d_out2, n_max * 4));
    CHECK_CUDA(cudaMalloc(&b.d_ext, 6500ull * KIMI_ROUTED_HIDDEN * 4));
    CHECK_CUDA(cudaMalloc(&d_stage, 2ull * T9_RANKS * T9_PEER));
    CHECK_CUDA(cudaMalloc(&d_fold_new, n_max * 4));
    CHECK_CUDA(cudaMalloc(&d_fold_old, n_max * 4));
    CHECK_CUDA(cudaMemcpy(b.d_lat, h_lat.data(), n_max * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(sc.alloc(false) ? cudaSuccess : cudaErrorUnknown);

    bool ok = true;
    ok &= t9_case(b, d_stage, d_fold_new, d_fold_old, 1u,    0u, kimi_v7::MOE_DOWN_PLAN_AUTO, false);
    ok &= t9_case(b, d_stage, d_fold_new, d_fold_old, 64u,   8u, kimi_v7::MOE_DOWN_PLAN_AUTO, false);
    ok &= t9_case(b, d_stage, d_fold_new, d_fold_old, 1000u, 0u, kimi_v7::MOE_DOWN_PLAN_AUTO, false);
    ok &= t9_case(b, d_stage, d_fold_new, d_fold_old, 1000u, 8u, kimi_v7::MOE_DOWN_PLAN_AUTO, false);
    ok &= t9_case(b, d_stage, d_fold_new, d_fold_old, 4096u, 8u, kimi_v7::MOE_DOWN_PLAN_AUTO, false);
    ok &= t9_case(b, d_stage, d_fold_new, d_fold_old, 4096u, 8u, kimi_v7::MOE_DOWN_PLAN_8866, false);
    ok &= t9_case(b, d_stage, d_fold_new, d_fold_old, 4096u, 8u, kimi_v7::MOE_DOWN_PLAN_10_10_8, false);
    ok &= t9_case(b, d_stage, d_fold_new, d_fold_old, 64u,   8u, kimi_v7::MOE_DOWN_PLAN_AUTO, true);
    int q_mode = -1;
    const uint32_t q_step = kimi_v7::moe_prefill_v7_query_down_ob_step(4096u, &q_mode, 1);
    printf("  [J3 RS overlap eligibility M=4096] mode=%d ob_step=%u (expects 3 / 8 -> 4 passes {8,8,8,4})\n",
           q_mode, q_step);
    ok &= (q_mode == 3 && q_step == 8u);
    if (ok) t9_bench(b, d_stage);

    sc.free();
    cudaFree(b.d_lat); cudaFree(b.d_tids); cudaFree(b.d_tg); cudaFree(b.d_out1); cudaFree(b.d_out2);
    cudaFree(b.d_ext); cudaFree(d_stage); cudaFree(d_fold_new); cudaFree(d_fold_old);
    return ok;
}

// ============================================================================
// TEST 10: One prefill pass with interior KDA checkpoints vs consecutive passes (one-pass C=1 prefill plan)
//   A follow-up turn's chunks [a,b) [b,c) ... run today as separate passes; with KIMI_PREFILL_ONE_PASS=1 they run as
//   one pass over [a,c) whose KDA kernel ends a slab at every b and copies the state there into a checkpoint slot.
//   On real Layer 1 weights, for row splits taken from the chunk plan:
//   - KDA: consecutive calls (state and conv history carried) vs one call with interior checkpoints. Checkpoint
//     state and conv history at every b, final state and history, BF16 / MXFP8 outputs: all bytes must be equal.
//     Also counts the differences of one call WITHOUT forced slab ends (information only).
//   - Routed MoE (production pre-/post-WHT options): one launch over all rows vs one launch per part. Rows must be
//     bit-identical. A last case puts a sign-fallback row (gate 5000) into the last part: the fallback is chunk-wide,
//     so the differing rows are counted and reported (expected non-zero, not a failure).
//   - Dense MXFP8 projections: each part on the kernel its size selects (repacked v7 at >= 256 rows, the older kernel
//     below) vs the whole pass on the v7 kernel. Must be bit-identical.
// ============================================================================
struct T10Split {
    const char* name;
    std::vector<uint32_t> parts;  // rows per pass of today's plan; their sum is the one pass
};

static const T10Split kT10Splits[] = {
    {"[256,30]",          {256u, 30u}},
    {"[512,256,135]",     {512u, 256u, 135u}},
    {"[768,256,253]",     {768u, 256u, 253u}},
    {"[1024,256,220]",    {1024u, 256u, 220u}},
    {"[2,254,256,100]",   {2u, 254u, 256u, 100u}},
    {"[3840,256]",        {3840u, 256u}},
};

static uint64_t t10_bytes_diff(const void* a, const void* b, size_t n) {
    const uint8_t* x = static_cast<const uint8_t*>(a);
    const uint8_t* y = static_cast<const uint8_t*>(b);
    uint64_t d = 0ull;
    for (size_t i = 0; i < n; i++) d += (x[i] != y[i]) ? 1u : 0u;
    return d;
}

template <class T>
static std::vector<T> t10_d2h(const T* d, size_t n) {
    std::vector<T> h(n);
    CHECK_CUDA(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// Device buffers of one KDA run: state, conv history (engine layout q|k|v), outputs.
struct T10KdaRun {
    float* state = nullptr;
    __nv_bfloat16* hist = nullptr;
    __nv_bfloat16* out = nullptr;
    uint8_t* fq = nullptr;
    uint8_t* fs = nullptr;
    void alloc(uint32_t M, const std::vector<float>& s0, const std::vector<__nv_bfloat16>& h0) {
        CHECK_CUDA(cudaMalloc(&state, s0.size() * 4));
        CHECK_CUDA(cudaMalloc(&hist, h0.size() * 2));
        CHECK_CUDA(cudaMalloc(&out, size_t(M) * 2048u * 2));
        CHECK_CUDA(cudaMalloc(&fq, size_t(M) * 2048u));
        CHECK_CUDA(cudaMalloc(&fs, size_t(M) * 64u));
        CHECK_CUDA(cudaMemcpy(state, s0.data(), s0.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(hist, h0.data(), h0.size() * 2, cudaMemcpyHostToDevice));
    }
    void free() { cudaFree(state); cudaFree(hist); cudaFree(out); cudaFree(fq); cudaFree(fs); }
};

struct T10KdaInputs {
    __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr, *g = nullptr, *fb = nullptr, *b = nullptr;
    void free() { cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(g); cudaFree(fb); cudaFree(b); }
};

static bool t10_kda_call(const kimi::LoadedLayer& l1, const T10KdaInputs& in, T10KdaRun& run, uint32_t r0,
                         uint32_t rows, kimi_v7::KdaWyScratch& sc, cudaStream_t stream, int inter48,
                         const kimi_v7::KdaWyCheckpoints* ck
#if KIMI_PREFILL_KDA_L2
                         , kimi_v7::KdaWyRange range = {}
#endif
                         ) {
    const size_t o = size_t(r0) * 2048u;
    return kimi_v7::launch_kda_wy_prefill_v7(
        in.q + o, in.k + o, in.v + o, in.g + o, in.fb + o, in.b + size_t(r0) * 16u,
        l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
        run.hist, run.hist + 3u * 2048u, run.hist + 6u * 2048u, run.state,
        run.out + o, run.fq + o, run.fs + size_t(r0) * 64u, rows, sc, stream, inter48, ck, 0u
#if KIMI_PREFILL_KDA_L2
        , range
#endif
        );
}

static void t10_kda_inputs(uint32_t M, T10KdaInputs& in, std::vector<float>& h_s0,
                           std::vector<__nv_bfloat16>& h_h0) {
    std::vector<__nv_bfloat16> h_q(size_t(M) * 2048u), h_k(h_q.size()), h_v(h_q.size()), h_g(h_q.size()),
        h_fb(h_q.size()), h_b(size_t(M) * 16u);
    fill_rand_bf16(h_q, 10001u + M, 0.3f);  fill_rand_bf16(h_k, 10002u + M, 0.3f);
    fill_rand_bf16(h_v, 10003u + M, 0.3f);  fill_rand_bf16(h_g, 10004u + M, 0.5f);
    fill_rand_bf16(h_fb, 10005u + M, 1.0f); fill_rand_bf16(h_b, 10006u + M, 0.5f);
    fill_rand_bf16(h_h0, 10007u, 0.2f);
    {
        std::mt19937 rng(10008u + M);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        for (auto& x : h_s0) x = nd(rng);
    }
    __nv_bfloat16** bufs[5] = {&in.q, &in.k, &in.v, &in.g, &in.fb};
    const std::vector<__nv_bfloat16>* srcs[5] = {&h_q, &h_k, &h_v, &h_g, &h_fb};
    for (int i = 0; i < 5; i++) {
        CHECK_CUDA(cudaMalloc(bufs[i], srcs[i]->size() * 2));
        CHECK_CUDA(cudaMemcpy(*bufs[i], srcs[i]->data(), srcs[i]->size() * 2, cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaMalloc(&in.b, h_b.size() * 2));
    CHECK_CUDA(cudaMemcpy(in.b, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
}

static uint64_t t10_output_diff(const T10KdaRun& ref, const T10KdaRun& x, uint32_t rows) {
    const size_t n = size_t(rows) * KIMI_KDA_OUT_TP6;
    return t10_bytes_diff(t10_d2h(ref.out, n).data(), t10_d2h(x.out, n).data(), n * 2) +
           t10_bytes_diff(t10_d2h(ref.fq, n).data(), t10_d2h(x.fq, n).data(), n) +
           t10_bytes_diff(t10_d2h(ref.fs, n / 32).data(), t10_d2h(x.fs, n / 32).data(), n / 32);
}

static uint64_t t10_run_diff(const T10KdaRun& ref, const T10KdaRun& x, uint32_t M) {
    constexpr size_t n_st = 16u * 128u * 128u, n_h = 9u * 2048u;
    return t10_bytes_diff(t10_d2h(ref.state, n_st).data(), t10_d2h(x.state, n_st).data(), n_st * 4) +
           t10_bytes_diff(t10_d2h(ref.hist, n_h).data(), t10_d2h(x.hist, n_h).data(), n_h * 2) +
           t10_output_diff(ref, x, M);
}

// One split on real Layer 1 KDA weights; returns true when every compared byte is equal.
static bool t10_kda_case(const kimi::LoadedLayer& l1, const T10Split& sp, int inter48, kimi_v7::KdaWyScratch& sc,
                         cudaStream_t stream) {
    uint32_t M = 0u;
    for (uint32_t p : sp.parts) M += p;
    const size_t n_st = 16u * 128u * 128u, n_h = 9u * 2048u;
    std::vector<__nv_bfloat16> h_h0(n_h);
    std::vector<float> h_s0(n_st);
    T10KdaInputs in{};
    t10_kda_inputs(M, in, h_s0, h_h0);

    T10KdaRun two{}, one{}, plain{};
    two.alloc(M, h_s0, h_h0); one.alloc(M, h_s0, h_h0); plain.alloc(M, h_s0, h_h0);
    kimi_v7::KdaWyCheckpoints ck{};
    std::vector<std::vector<float>> snap_s;
    std::vector<std::vector<__nv_bfloat16>> snap_h;
    bool ok = true;
    uint32_t r0 = 0u;
    for (size_t i = 0; i < sp.parts.size(); i++) {
        ok &= t10_kda_call(l1, in, two, r0, sp.parts[i], sc, stream, inter48, nullptr);
        r0 += sp.parts[i];
        if (i + 1u < sp.parts.size()) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            snap_s.push_back(t10_d2h(two.state, n_st));
            snap_h.push_back(t10_d2h(two.hist, n_h));
            ck.rows[ck.n] = r0;
            CHECK_CUDA(cudaMalloc(&ck.state[ck.n], n_st * 4));
            CHECK_CUDA(cudaMalloc(&ck.conv[ck.n], n_h * 2));
            ck.n++;
        }
    }
    ok &= t10_kda_call(l1, in, one, 0u, M, sc, stream, inter48, &ck);
    ok &= t10_kda_call(l1, in, plain, 0u, M, sc, stream, inter48, nullptr);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    uint64_t d_ck = 0ull;
    for (uint32_t i = 0; i < ck.n; i++) {
        d_ck += t10_bytes_diff(snap_s[i].data(), t10_d2h(ck.state[i], n_st).data(), n_st * 4);
        d_ck += t10_bytes_diff(snap_h[i].data(), t10_d2h(ck.conv[i], n_h).data(), n_h * 2);
    }
    const uint64_t d_one = t10_run_diff(two, one, M), d_plain = t10_run_diff(two, plain, M);
    printf("  [KDA %-16s M=%4u inter48=%d] checkpoint bytes diff=%llu | final state+conv+outputs diff=%llu "
           "| info: one call without forced slab ends diff=%llu\n", sp.name, M, inter48,
           (unsigned long long)d_ck, (unsigned long long)d_one, (unsigned long long)d_plain);
    ok &= (d_ck == 0ull && d_one == 0ull);
    for (uint32_t i = 0; i < ck.n; i++) { cudaFree(ck.state[i]); cudaFree(ck.conv[i]); }
    two.free(); one.free(); plain.free();
    in.free();
    return ok;
}

// Routed MoE rows of one split: one launch over all rows vs one launch per part (same rows, same routing).
// `fallback_row` < M gets gate 5000 on every slot (a post-WHT sign-fallback row); returns the differing rows.
static uint64_t t10_moe_case(const MoeTestBufs& b, const T10Split& sp, uint32_t fallback_row, bool& launch_ok,
                             uint32_t* d_trace, bool& fallback_traced) {
    uint32_t M = 0u;
    for (uint32_t p : sp.parts) M += p;
    std::vector<uint32_t> ht(size_t(M) * KIMI_TOP_K);
    std::vector<float> hg(size_t(M) * KIMI_TOP_K);
    for (uint32_t r = 0; r < M; r++) {
        for (uint32_t k = 0; k < KIMI_TOP_K; k++) {
            ht[r * 16 + k] = (k < 11u) ? ((r * 13u + k * 17u) % 200u) : ((r * 37u + k * 53u) % 896u);
            hg[r * 16 + k] = (r == fallback_row) ? 5000.0f : 0.03f + 0.005f * float(k);
        }
    }
    CHECK_CUDA(cudaMemcpy(b.d_tids, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b.d_tg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
    const size_t row_f = KIMI_ROUTED_HIDDEN;
    CHECK_CUDA(cudaMemsetAsync(b.d_out1, 0x7F, size_t(M) * row_f * 4, b.stream));
    CHECK_CUDA(cudaMemsetAsync(b.d_out2, 0xA5, size_t(M) * row_f * 4, b.stream));
    launch_ok &= kimi_v7::launch_moe_prefill_v7(b.d_lat, b.d_tids, b.d_tg, b.blobs, b.d_out1, M, *b.sc_ext,
                                                b.stream, b.d_ext, 6500u, nullptr, -1, -1, nullptr,
                                                kimi::MoeLayout::Full, d_trace);
    uint32_t r0 = 0u;
    for (uint32_t p : sp.parts) {
        launch_ok &= kimi_v7::launch_moe_prefill_v7(b.d_lat + size_t(r0) * row_f, b.d_tids + size_t(r0) * 16u,
                                                    b.d_tg + size_t(r0) * 16u, b.blobs, b.d_out2 + size_t(r0) * row_f,
                                                    p, *b.sc_ext, b.stream, b.d_ext, 6500u);
        r0 += p;
    }
    CHECK_CUDA(cudaStreamSynchronize(b.stream));
    const std::vector<float> h1 = t10_d2h(b.d_out1, size_t(M) * row_f), h2 = t10_d2h(b.d_out2, size_t(M) * row_f);
    uint64_t rows_diff = 0ull;
    for (uint32_t r = 0; r < M; r++) {
        rows_diff += (std::memcmp(&h1[size_t(r) * row_f], &h2[size_t(r) * row_f], row_f * 4) != 0) ? 1u : 0u;
    }
    const std::vector<uint32_t> tr = t10_d2h(d_trace, 4u);
    fallback_traced = (tr[0] != 0u && tr[2] == 0u) || (tr[1] != 0u && tr[3] == 0u);
    return rows_diff;
}

// Dense MXFP8 rows of one split: parts on the kernel their size selects in run_mxfp8_gemm (repacked v7 kernel at
// >= 256 rows, the older kernel below) vs the whole pass on the kernel its size selects. Returns differing bytes.
static uint64_t t10_dense_case(const uint8_t* d_w, const uint8_t* d_s, const kimi_v7::Mxfp8WeightV7& wv7,
                               uint32_t N, uint32_t K, const T10Split& sp, cudaStream_t stream, bool& launch_ok) {
    uint32_t M = 0u;
    for (uint32_t p : sp.parts) M += p;
    std::vector<__nv_bfloat16> h_x(size_t(M) * K);
    fill_rand_bf16(h_x, 10101u + M + N, 0.5f);
    __nv_bfloat16 *d_x = nullptr, *d_one = nullptr, *d_two = nullptr;
    uint8_t *d_xq = nullptr, *d_xs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_xq, size_t(M) * K));
    CHECK_CUDA(cudaMalloc(&d_xs, size_t(M) * (K / 32u)));
    CHECK_CUDA(cudaMalloc(&d_one, size_t(M) * N * 2));
    CHECK_CUDA(cudaMalloc(&d_two, size_t(M) * N * 2));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    kimi::launch_act_quant_bf16_to_mxfp8(d_x, d_xq, d_xs, M, K, nullptr, stream);
    auto gemm = [&](uint32_t r0, uint32_t rows, __nv_bfloat16* out) {
        const uint8_t* xq = d_xq + size_t(r0) * K;
        const uint8_t* xs = d_xs + size_t(r0) * (K / 32u);
        if (rows >= 256u) {
            launch_ok &= kimi_v7::launch_dense_mxfp8_prefill_v7(xq, xs, wv7, out + size_t(r0) * N, rows, stream);
        } else {
            launch_ok &= kimi::launch_mxfp8_prefill_gemm(xq, xs, d_w, d_s, out + size_t(r0) * N, rows, N, K, stream);
        }
    };
    gemm(0u, M, d_one);
    uint32_t r0 = 0u;
    for (uint32_t p : sp.parts) { gemm(r0, p, d_two); r0 += p; }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    const uint64_t d = t10_bytes_diff(t10_d2h(d_one, size_t(M) * N).data(), t10_d2h(d_two, size_t(M) * N).data(),
                                      size_t(M) * N * 2);
    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_one); cudaFree(d_two);
    return d;
}

static bool t10_dense_all(const kimi::LoadedLayer& l1, cudaStream_t stream) {
    struct Shape { const char* name; const uint8_t* w; const uint8_t* s; uint32_t N, K; };
    const Shape shapes[2] = {{"qkvg [8192x7168]", l1.w_qkvg, l1.s_qkvg, 8192u, 7168u},
                             {"o    [7168x2048]", l1.w_o, l1.s_o, 7168u, 2048u}};
    bool ok = true;
    for (const Shape& sh : shapes) {
        if (!sh.w || !sh.s) continue;
        kimi_v7::Mxfp8WeightV7 wv7{};
        CHECK_CUDA(wv7.alloc(sh.N, sh.K) ? cudaSuccess : cudaErrorUnknown);
        CHECK_CUDA(kimi_v7::launch_repack_mxfp8_v7(sh.w, sh.s, wv7, stream) ? cudaSuccess : cudaErrorUnknown);
        uint8_t *d_w = nullptr, *d_s = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, size_t(sh.N) * sh.K));
        CHECK_CUDA(cudaMalloc(&d_s, size_t(sh.N) * (sh.K / 32u)));
        CHECK_CUDA(cudaMemcpy(d_w, sh.w, size_t(sh.N) * sh.K, cudaMemcpyDefault));
        CHECK_CUDA(cudaMemcpy(d_s, sh.s, size_t(sh.N) * (sh.K / 32u), cudaMemcpyDefault));
        for (const T10Split& sp : kT10Splits) {
            bool launch_ok = true;
            const uint64_t d = t10_dense_case(d_w, d_s, wv7, sh.N, sh.K, sp, stream, launch_ok);
            printf("  [Dense %s %-16s] one pass vs parts bytes diff=%llu\n", sh.name, sp.name,
                   (unsigned long long)d);
            ok &= launch_ok && d == 0ull;
        }
        cudaFree(d_w); cudaFree(d_s);
        wv7.free();
    }
    return ok;
}

template <typename Run>
static bool with_moe_test_buffers(const kimi::LoadedLayer& l1, cudaStream_t stream, Run run) {
    const uint32_t MAX_M = 4096u;
    std::vector<__nv_bfloat16> h_lat(size_t(MAX_M) * KIMI_ROUTED_HIDDEN);
    fill_rand_bf16(h_lat, 10201u, 0.25f);
    MoeTestBufs b{};
    kimi_v7::MoeV7Scratch sc{};
    b.blobs = static_cast<const uint8_t*>(l1.moe_tp6_buf.ptr);
    b.sc_ext = &sc;
    b.stream = stream;
    const size_t n_max = size_t(MAX_M) * KIMI_ROUTED_HIDDEN;
    CHECK_CUDA(cudaMalloc(&b.d_lat, n_max * 2));
    CHECK_CUDA(cudaMalloc(&b.d_tids, size_t(MAX_M) * KIMI_TOP_K * 4));
    CHECK_CUDA(cudaMalloc(&b.d_tg, size_t(MAX_M) * KIMI_TOP_K * 4));
    CHECK_CUDA(cudaMalloc(&b.d_out1, n_max * 4));
    CHECK_CUDA(cudaMalloc(&b.d_out2, n_max * 4));
    CHECK_CUDA(cudaMalloc(&b.d_ext, 6500ull * KIMI_ROUTED_HIDDEN * 4));
    CHECK_CUDA(cudaMemcpy(b.d_lat, h_lat.data(), n_max * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(sc.alloc(false) ? cudaSuccess : cudaErrorUnknown);
    const bool ok = run(b);
    sc.free();
    cudaFree(b.d_lat); cudaFree(b.d_tids); cudaFree(b.d_tg); cudaFree(b.d_out1); cudaFree(b.d_out2);
    cudaFree(b.d_ext);
    return ok;
}

static bool t10_moe_all(const MoeTestBufs& b) {
    uint32_t* d_trace = nullptr;
    CHECK_CUDA(cudaMalloc(&d_trace, 4u * sizeof(uint32_t)));
    bool ok = true;
    for (const T10Split& sp : kT10Splits) {
        bool launch_ok = true, traced = true;
        const uint64_t rows = t10_moe_case(b, sp, UINT32_MAX, launch_ok, d_trace, traced);
        printf("  [MoE %-16s] one pass vs parts differing rows=%llu, fallback traced=%d (expected 0)\n", sp.name,
               (unsigned long long)rows, traced ? 1 : 0);
        ok &= launch_ok && rows == 0ull && !traced;
    }
    {
        // Fallback event: a gate-5000 row in the last part trips the chunk-wide post-WHT fallback. The engine sees it
        // in the trace and redoes such a pass with the chunk plan, so the differing rows are information only.
        const T10Split& sp = kT10Splits[1];
        bool launch_ok = true, traced = false;
        const uint64_t rows = t10_moe_case(b, sp, 512u + 256u + 7u, launch_ok, d_trace, traced);
        printf("  [MoE %-16s fallback row in last part] differing rows=%llu (information), fallback traced=%d "
               "(expected 1)\n", sp.name, (unsigned long long)rows, traced ? 1 : 0);
        ok &= launch_ok && traced;
    }
    cudaFree(d_trace);
    return ok;
}

static bool test_one_pass_ckpt_v7(const kimi::LoadedLayer& l1, cudaStream_t stream) {
    printf("\n===========================================================================\n");
    printf("[10] One prefill pass with interior KDA checkpoints vs consecutive passes (real Layer 1)\n");
    printf("===========================================================================\n");
    bool ok = true;
    kimi_v7::KdaWyScratch sc{};
    CHECK_CUDA(sc.alloc() ? cudaSuccess : cudaErrorUnknown);
    for (int inter48 : {1, 0}) {
        for (const T10Split& sp : kT10Splits) ok &= t10_kda_case(l1, sp, inter48, sc, stream);
    }
    sc.free();
    ok &= with_moe_test_buffers(l1, stream, t10_moe_all);
    ok &= t10_dense_all(l1, stream);
    printf("  [10] verdict: %s\n", ok ? "PASS (bit-identical without fallback events; fallback traced)" : "FAIL");
    return ok;
}






#if KIMI_PREFILL_KDA_L2
static float t21_median(const kimi::LoadedLayer& l, const T10KdaInputs& in, T10KdaRun& run,
                        const std::vector<float>& state, const std::vector<__nv_bfloat16>& hist,
                        uint32_t rows, uint32_t cut, uint32_t slab, int inter48,
                        kimi_v7::KdaWyCheckpoints& ck, kimi_v7::KdaWyScratch& sc, cudaStream_t stream,
                        const T10KdaRun* reference, uint64_t& diff) {
    cudaEvent_t begin, end;
    CHECK_CUDA(cudaEventCreate(&begin));
    CHECK_CUDA(cudaEventCreate(&end));
    const int fill = reference ? 0x5a : 0xa5;
    const size_t n = size_t(rows) * KIMI_KDA_OUT_TP6;
    CHECK_CUDA(cudaMemsetAsync(run.out, fill, n * 2, stream));
    CHECK_CUDA(cudaMemsetAsync(run.fq, fill, n, stream));
    CHECK_CUDA(cudaMemsetAsync(run.fs, fill, n / 32, stream));
    for (uint32_t j = 0; j < ck.n; ++j) {
        CHECK_CUDA(cudaMemsetAsync(ck.state[j], fill, state.size() * 4, stream));
        CHECK_CUDA(cudaMemsetAsync(ck.conv[j], fill, hist.size() * 2, stream));
    }
    float samples[15];
    for (int i = -3; i < 15; ++i) {
        CHECK_CUDA(cudaMemcpyAsync(run.state, state.data(), state.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(run.hist, hist.data(), hist.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaEventRecord(begin, stream));
        auto call = [&](uint32_t lo, uint32_t hi) {
            CHECK_CUDA(t10_kda_call(l, in, run, 0, rows, sc, stream, inter48, &ck, {lo, hi, slab})
                       ? cudaSuccess : cudaErrorUnknown);
        };
        call(0, cut ? cut : rows);
        if (cut) {
            if (i == -3 && reference) {
                CHECK_CUDA(cudaStreamSynchronize(stream));
                diff += t10_output_diff(*reference, run, cut);
                diff += t10_bytes_diff(hist.data(), t10_d2h(run.hist, hist.size()).data(), hist.size() * 2);
            }
            call(cut, rows);
        }
        CHECK_CUDA(cudaEventRecord(end, stream));
        CHECK_CUDA(cudaEventSynchronize(end));
        if (i >= 0) CHECK_CUDA(cudaEventElapsedTime(samples + i, begin, end));
    }
    CHECK_CUDA(cudaEventDestroy(begin));
    CHECK_CUDA(cudaEventDestroy(end));
    std::sort(samples, samples + 15);
    return samples[7] * 1000;
}

static bool t21_case(const kimi::LoadedLayer& l, uint32_t rows, int inter48,
                     const std::vector<uint32_t>& checkpoints, kimi_v7::KdaWyScratch& sc, cudaStream_t stream) {
    std::vector<float> state(16u * 128u * 128u);
    std::vector<__nv_bfloat16> hist(9u * 2048u);
    T10KdaInputs in{};
    t10_kda_inputs(rows, in, state, hist);
    T10KdaRun ref{}, got{};
#if KIMI_PREFILL_KDA_L2_CHECK
    kimi_v7::KdaWyCheck replay{};
    CHECK_CUDA(replay.alloc(rows, 0) ? cudaSuccess : cudaErrorUnknown);
    ref = {replay.state, replay.hist, replay.out, replay.fp8, replay.scales};
#else
    ref.alloc(rows, state, hist);
#endif
    got.alloc(rows, state, hist);
    kimi_v7::KdaWyCheckpoints ck[2]{};
    for (auto& table : ck) {
        for (auto row : checkpoints) {
            table.rows[table.n] = row;
            CHECK_CUDA(cudaMalloc(&table.state[table.n], state.size() * 4));
            CHECK_CUDA(cudaMalloc(&table.conv[table.n], hist.size() * 2));
            ++table.n;
        }
    }

    uint32_t half = rows >= 512 ? (rows / 2) & ~255u : 0;
    if (!inter48 || !kimi_v7::kda_wy_cut_valid(half, ck[1].rows, ck[1].n)) half = 0;
    uint64_t diff = 0;
    const float ref_us = t21_median(l, in, ref, state, hist, rows, 0, 384, inter48, ck[0], sc, stream,
                                    nullptr, diff);
    float us[3];
    uint32_t i = 0;
    for (uint32_t slab : {128u, 192u, 256u}) {
        us[i++] = t21_median(l, in, got, state, hist, rows, half, slab, inter48, ck[1], sc, stream, &ref, diff);
        diff += t10_run_diff(ref, got, rows);
        for (uint32_t j = 0; j < ck[0].n; ++j) {
            diff += t10_bytes_diff(t10_d2h(ck[0].state[j], state.size()).data(),
                                   t10_d2h(ck[1].state[j], state.size()).data(), state.size() * 4);
            diff += t10_bytes_diff(t10_d2h(ck[0].conv[j], hist.size()).data(),
                                   t10_d2h(ck[1].conv[j], hist.size()).data(), hist.size() * 2);
        }
    }
    printf("[21] M=%u inter48=%d half=%u checkpoints=%u diff_bytes=%llu us384=%.2f us128=%.2f "
           "us192=%.2f us256=%.2f\n", rows, inter48, half, ck[0].n, (unsigned long long)diff,
           ref_us, us[0], us[1], us[2]);
    for (auto& table : ck)
        for (uint32_t j = 0; j < table.n; ++j) { cudaFree(table.state[j]); cudaFree(table.conv[j]); }
#if KIMI_PREFILL_KDA_L2_CHECK
    replay.free();
#else
    ref.free();
#endif
    got.free(); in.free();
    return diff == 0;
}

// A full layer consumes both normalized halves in the dense FFN after the side-stream join.
constexpr uint32_t t21_bridge_rows = 4096;
using kimi_prefill_v7::PrefillV7RunArgs;

struct T21BridgeRank {
    kimi::LoadedLayer layer{};
    kimi_prefill_v7::PrefillV7Workspace ws{};
    kimi_prefill_v7::PrefillV7Profile profile{};
    PrefillV7RunArgs args{};
    CommV5DevMem mem{};
    float* state = nullptr;
    __nv_bfloat16* hist = nullptr;

    bool init(const std::string& dir, CommV5SimMesh* mesh, uint32_t rank, const __nv_bfloat16* embed) {
        mem = kimi_comm_v5_sim_dev_mem(mesh, rank);
        kimi::Exlr8Loader loader(dir, rank, mem.ranks);
        kimi_prefill_v7::PrefillV7Config cfg{};
        cfg.max_chunk_m = cfg.max_kv_len = t21_bridge_rows;
        cfg.rdma_enabled = true;
        cfg.world_size = mem.ranks;
#if KIMI_PREFILL_KDA_L2_CHECK
        cfg.check_rank = rank;
#endif
        if (!loader.load_layer(0, layer, false) || !ws.alloc(cfg)) return false;
        CHECK_CUDA(cudaMalloc(&state, PrefillV7RunArgs::kKdaCkptStateFloats * sizeof(*state)));
        CHECK_CUDA(cudaMalloc(&hist, PrefillV7RunArgs::kKdaCkptConvElems * sizeof(*hist)));
        CHECK_CUDA(cudaStreamCreateWithFlags(&args.stream_main, cudaStreamNonBlocking));
        CHECK_CUDA(cudaStreamCreateWithFlags(&args.stream_side, cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreateWithFlags(&args.ev_split, cudaEventDisableTiming));
        CHECK_CUDA(cudaEventCreateWithFlags(&args.ev_join, cudaEventDisableTiming));
        args.layers = &layer;
        args.num_layers = 1;
        args.kda_states = &state;
        args.conv_hist = &hist;
        args.embed_table = embed;
        args.comm_mem = &mem;
        args.prof = &profile;
        return true;
    }

    void reset(bool reference, int iteration) {
        profile = {};
        profile.enabled = (iteration == -3);
        args.kda_wy_reference = reference;
        if (iteration == -3 || iteration == 14)
            CHECK_CUDA(cudaMemsetAsync(ws.dev_arena, reference ? 0x5a : 0xa5, ws.arena_bytes, args.stream_main));
        CHECK_CUDA(cudaMemsetAsync(state, 0, PrefillV7RunArgs::kKdaCkptStateFloats * sizeof(*state), args.stream_main));
        CHECK_CUDA(cudaMemsetAsync(hist, 0, PrefillV7RunArgs::kKdaCkptConvElems * sizeof(*hist), args.stream_main));
    }

    std::vector<uint8_t> snapshot() const {
        constexpr size_t n = size_t(t21_bridge_rows) * KIMI_HIDDEN;
        const size_t owned = 2 * kimi_comm_v5_owner_row_count(mem.rank, t21_bridge_rows / 2, mem.ranks);
        std::vector<uint8_t> data;
        auto append = [&](const void* src, size_t bytes) {
            const size_t off = data.size();
            data.resize(off + bytes);
            CHECK_CUDA(cudaMemcpy(data.data() + off, src, bytes, cudaMemcpyDeviceToHost));
        };
        append(ws.norm_fp8, n);
        append(ws.norm_sc, n / 32);
        append(ws.bank[1], owned * KIMI_HIDDEN * sizeof(*hist));
        append(state, PrefillV7RunArgs::kKdaCkptStateFloats * sizeof(*state));
        append(hist, PrefillV7RunArgs::kKdaCkptConvElems * sizeof(*hist));
        return data;
    }

    ~T21BridgeRank() {
        ws.free();
        cudaFree(state);
        cudaFree(hist);
        if (args.ev_split) cudaEventDestroy(args.ev_split);
        if (args.ev_join) cudaEventDestroy(args.ev_join);
        if (args.stream_side) cudaStreamDestroy(args.stream_side);
        if (args.stream_main) cudaStreamDestroy(args.stream_main);
        layer.dense_buf.free();
    }
};

// Wall time covers all six concurrent layer calls, including the final stream joins.
static bool t21_bridge_iteration(T21BridgeRank (&rank)[KIMI_TP_RANKS], const std::vector<uint32_t>& tokens,
                                 bool reference, int iteration, double& us, uint32_t& split_layers) {
    std::thread workers[KIMI_TP_RANKS];
    KimiFastStatus status[KIMI_TP_RANKS]{};
    for (auto& local : rank) local.reset(reference, iteration);
    CHECK_CUDA(cudaDeviceSynchronize());
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t r = 0; r < KIMI_TP_RANKS; ++r) {
        workers[r] = std::thread([&, r]() {
            CHECK_CUDA(cudaSetDevice(0));
            status[r] = kimi_prefill_v7::exec_prefill_chunk_v7(rank[r].ws, rank[r].args,
                tokens.data(), t21_bridge_rows, 0, true, false, nullptr);
        });
    }
    for (auto& worker : workers) worker.join();
    us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    for (uint32_t r = 0; r < KIMI_TP_RANKS; ++r) {
        const auto splits = rank[r].profile.kda_split_layers;
        if (status[r] != KIMI_FAST_OK || (iteration == -3 && splits != uint32_t(!reference))) {
            // Comm fault words are negated CommV5Status values (8 = GPU poll timeout, 1 = invalid argument).
            const CommV5CtlBlock* ctl = rank[r].mem.ctl;
            std::fprintf(stderr, "[21] bridge rank=%u reference=%d iteration=%d status=%d split_layers=%u "
                         "comm first_err=%llu err=%llu gpu_err=%llu\n",
                         r, int(reference), iteration, int(status[r]), splits,
                         ctl ? (unsigned long long)__atomic_load_n(&ctl->first_err, __ATOMIC_ACQUIRE) : 0ull,
                         ctl ? (unsigned long long)__atomic_load_n(&ctl->err, __ATOMIC_ACQUIRE) : 0ull,
                         ctl ? (unsigned long long)__atomic_load_n(&ctl->gpu_err, __ATOMIC_ACQUIRE) : 0ull);
            return false;
        }
        if (iteration == -3) split_layers += splits;
    }
    return true;
}

static bool t21_bridge(const std::string& dir) {
    constexpr uint32_t ranks = KIMI_TP_RANKS;
    CommV5SimMesh* mesh = nullptr;
    if (kimi_comm_v5_sim_create(ranks, COMM_V5_DEFAULT_PREFILL_PEER, 0, COMM_V5_DEFAULT_SINGLE_RAIL,
                                &mesh) != COMM_V5_OK) {
        std::fprintf(stderr, "[21] SimMesh allocation failed\n");
        return false;
    }
    std::vector<__nv_bfloat16> embeddings(257u * KIMI_HIDDEN);
    fill_rand_bf16(embeddings, 11011);
    __nv_bfloat16* embed = nullptr;
    CHECK_CUDA(cudaMalloc(&embed, embeddings.size() * sizeof(*embed)));
    CHECK_CUDA(cudaMemcpy(embed, embeddings.data(), embeddings.size() * sizeof(*embed), cudaMemcpyHostToDevice));
    std::vector<uint32_t> tokens(t21_bridge_rows);
    for (uint32_t i = 0; i < t21_bridge_rows; ++i) tokens[i] = i % 257;

    T21BridgeRank rank[ranks];
    std::vector<uint8_t> reference[ranks];
    bool ok = true;
    for (uint32_t r = 0; r < ranks && ok; ++r) ok = rank[r].init(dir, mesh, r, embed);
    uint64_t diff = 0;
    uint32_t split_layers = 0;
    double median_us[2]{};
    for (int pass = 0; pass < 2 && ok; ++pass) {
        double samples[15]{};
        for (int i = -3; i < 15 && ok; ++i) {
            double us = 0;
            ok = t21_bridge_iteration(rank, tokens, pass == 0, i, us, split_layers);
            if (i >= 0) samples[i] = us;
            if (!ok || (i != -3 && i != 14)) continue;
            for (uint32_t r = 0; r < ranks; ++r) {
                auto data = rank[r].snapshot();
                if (reference[r].empty()) reference[r].swap(data);
                else diff += t10_bytes_diff(reference[r].data(), data.data(), data.size());
#if KIMI_PREFILL_KDA_L2_CHECK
                const auto& check = rank[r].ws.kda_check;
                if (t10_d2h(check.diff, 1)[0] != 0) {
                    check.report("bridge");
                    ok = false;
                }
#endif
            }
        }
        std::sort(samples, samples + 15);
        median_us[pass] = samples[7];
    }
    cudaFree(embed);
    kimi_comm_v5_sim_destroy(mesh);
    std::printf("[21] bridge M=%u ranks=%u split_layers=%u diff_bytes=%llu sim_us384=%.2f sim_us192=%.2f %s\n",
                t21_bridge_rows, ranks, split_layers, (unsigned long long)diff, median_us[0], median_us[1],
                ok && diff == 0 ? "PASS" : "FAIL");
    return ok && diff == 0;
}

static bool test_kda_l2(const kimi::LoadedLayer& l, cudaStream_t stream) {
    kimi_v7::KdaWyScratch sc{};
    CHECK_CUDA(sc.alloc() ? cudaSuccess : cudaErrorUnknown);
    bool ok = true;
    for (uint32_t m : {1u, 2u, 63u, 64u, 65u, 128u, 191u, 192u, 193u, 256u, 257u, 383u,
                       384u, 385u, 512u, 1024u, 2048u, 2117u, 4096u})
        ok &= t21_case(l, m, 1, {}, sc, stream);
    ok &= t21_case(l, 903, 1, {2, 256, 512}, sc, stream);
    ok &= t21_case(l, 1025, 1, {257, 800}, sc, stream);
    ok &= t21_case(l, 903, 0, {256}, sc, stream);
    sc.free();
    return ok;
}
#endif


// Selectors this build can run; any other selector exits with status 2 before CUDA starts.
static bool prefill_selector_known(int argc, char** argv) {
    if (argc <= 2) return true;
    const std::string s = argv[2];
    if (s == "11") return argc <= 4;  // 11 [routes.u32]
#if KIMI_P18_FP8
    if (s == "15ab") return true;
#endif
    if (s == "15") return true;       // 15 [layer ...]
    if (argc > 3) return false;
    if (s == "10") return true;
    if (s == "16") return true;  // KIMI_TURBO_PREFILL_DYNK (reports "not built" without it)
#if KIMI_PREFILL_KDA_L2
    if (s == "21") return true;
#endif
    return false;
}

// ============================================================================
// TEST 15: --turbo FP8 routed-MoE FC1 (KIMI_TURBO_PREFILL_FP8) on real layers, all six TP shards
//   Upstream on real weights: hidden rows = embedding rows of Zipf(1) token ids over ids [0, 100000), RMSNorm *
//   post_attn_ln, then each shard's MXFP8 down_proj (together the full 3584-column latent) and the full 896-expert
//   router assembled from the six router shards (top-16). Every shard runs the exact and the FP8 launch at
//   M = 512 / 2048 / 4096 with the production options (pre-/post-WHT, cached sign meta).
//   Reported, not judged: rel L2 of each shard's partial and of the rank-ordered six-shard fold (the MoE output every
//   rank receives after the reduce) against the exact form; on rank 0, median of 9 timed launches after 3 warm-ups of
//   the FC1 stage (grouping, pre-WHT, activation quantisation, FC1), the Down stage and the whole call; the exact
//   output hash (equal for builds with and without the switch).
//   Checked: every launch succeeds; each shard's FP8 output is bitwise reproducible; one FP8 launch over the rows of
//   [512,256,135] equals one launch per part (row-local, as merged passes need); an input outlier makes the FP8
//   launch take the exact FC1 for the whole chunk (bit-identical to the exact launch) and the trace shows it. A build
//   without the switch must reject an FP8 launch.
// ============================================================================
constexpr uint32_t T15_MAX_M = 4096u;
constexpr uint32_t T15_RANKS = 6u;
constexpr uint32_t T15_NM    = 3u;
constexpr uint32_t T15_MS[T15_NM] = {512u, 2048u, 4096u};
constexpr uint32_t T15_EXT_ROWS = 6500u;

static uint64_t t15_fnv(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

// Zipf(1) ids over [0, 100000): a natural-text-like id skew without a tokenizer (BPE ids roughly follow frequency).
static std::vector<uint32_t> t15_token_ids(uint32_t n, uint32_t seed) {
    constexpr uint32_t V = 100000u;
    std::vector<double> cdf(V);
    double s = 0.0;
    for (uint32_t i = 0; i < V; i++) { s += 1.0 / double(i + 1u); cdf[i] = s; }
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0.0, s);
    std::vector<uint32_t> ids(n);
    for (auto& id : ids) id = uint32_t(std::lower_bound(cdf.begin(), cdf.end(), u(rng)) - cdf.begin());
    return ids;
}

struct T15Ctx {
    cudaStream_t stream = nullptr;
    uint32_t variant = 0u;
    __nv_bfloat16* d_xn = nullptr;   // [4096, 7168] normed hidden rows (later scratch latents)
    uint8_t* d_xq = nullptr;         // [4096, 7168] MXFP8
    uint8_t* d_xs = nullptr;         // [4096, 224]
    __nv_bfloat16* d_tmp = nullptr;  // [4096, 608] one down_proj shard
    __nv_bfloat16* d_lat = nullptr;  // [4096, 3584] latent
    __nv_bfloat16* d_wr = nullptr;   // [896, 7168] full router
    float* d_bias = nullptr;         // [896]
    float* d_logits = nullptr;       // [4096, 896]
    uint32_t* d_tids = nullptr;      // [4096, 16]
    float* d_tg = nullptr;           // [4096, 16]
    float* d_oe = nullptr;           // [4096, 3584] exact
    float* d_of = nullptr;           // [4096, 3584] FP8
    float* d_of2 = nullptr;          // [4096, 3584] FP8 repeat / per-part
    float* d_ext = nullptr;          // [6500, 3584]
    uint32_t* d_trace = nullptr;     // [4]
    kimi_v7::MoeV7SignMeta* d_meta = nullptr;
    kimi_v7::MoeV7Scratch sc{};

    void alloc() {
        const size_t big = size_t(T15_MAX_M) * KIMI_ROUTED_HIDDEN;
        CHECK_CUDA(cudaMalloc(&d_xn, size_t(T15_MAX_M) * KIMI_HIDDEN * 2));
        CHECK_CUDA(cudaMalloc(&d_xq, size_t(T15_MAX_M) * KIMI_HIDDEN));
        CHECK_CUDA(cudaMalloc(&d_xs, size_t(T15_MAX_M) * (KIMI_HIDDEN / 32u)));
        CHECK_CUDA(cudaMalloc(&d_tmp, size_t(T15_MAX_M) * 608u * 2));
        CHECK_CUDA(cudaMalloc(&d_lat, big * 2));
        CHECK_CUDA(cudaMalloc(&d_wr, size_t(KIMI_EXPERTS) * KIMI_HIDDEN * 2));
        CHECK_CUDA(cudaMalloc(&d_bias, size_t(KIMI_EXPERTS) * 4));
        CHECK_CUDA(cudaMalloc(&d_logits, size_t(T15_MAX_M) * KIMI_EXPERTS * 4));
        CHECK_CUDA(cudaMalloc(&d_tids, size_t(T15_MAX_M) * KIMI_TOP_K * 4));
        CHECK_CUDA(cudaMalloc(&d_tg, size_t(T15_MAX_M) * KIMI_TOP_K * 4));
        CHECK_CUDA(cudaMalloc(&d_oe, big * 4));
        CHECK_CUDA(cudaMalloc(&d_of, big * 4));
        CHECK_CUDA(cudaMalloc(&d_of2, big * 4));
        CHECK_CUDA(cudaMalloc(&d_ext, size_t(T15_EXT_ROWS) * KIMI_ROUTED_HIDDEN * 4));
        CHECK_CUDA(cudaMalloc(&d_trace, 4u * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_meta, sizeof(kimi_v7::MoeV7SignMeta)));
        CHECK_CUDA(sc.alloc(false) ? cudaSuccess : cudaErrorUnknown);
    }
    void free() {
        cudaFree(d_xn); cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_tmp); cudaFree(d_lat); cudaFree(d_wr);
        cudaFree(d_bias); cudaFree(d_logits); cudaFree(d_tids); cudaFree(d_tg); cudaFree(d_oe); cudaFree(d_of);
        cudaFree(d_of2); cudaFree(d_ext); cudaFree(d_trace); cudaFree(d_meta);
        sc.free();
    }
};

// Hidden rows of the test: embedding rows of Zipf token ids (rank 0's vocab load; the embedding is not sharded).
static bool t15_hidden_rows(const std::string& model_dir, std::vector<float>& h) {
    kimi::Exlr8Loader ld(model_dir, 0u, T15_RANKS);
    kimi::HostNumaBuf eb{}, lb{};
    uint8_t *lw = nullptr, *ls = nullptr;
    __nv_bfloat16* fn = nullptr;
    if (!ld.load_vocab(eb, lb, &lw, &ls, &fn) || eb.ptr == nullptr) return false;
    const std::vector<uint32_t> ids = t15_token_ids(T15_MAX_M, 11011u);
    std::vector<__nv_bfloat16> row(KIMI_HIDDEN);
    h.assign(size_t(T15_MAX_M) * KIMI_HIDDEN, 0.0f);
    const __nv_bfloat16* emb = static_cast<const __nv_bfloat16*>(eb.ptr);
    for (uint32_t r = 0; r < T15_MAX_M; r++) {
        CHECK_CUDA(cudaMemcpy(row.data(), emb + size_t(ids[r]) * KIMI_HIDDEN, KIMI_HIDDEN * 2, cudaMemcpyDefault));
        for (uint32_t c = 0; c < KIMI_HIDDEN; c++) h[size_t(r) * KIMI_HIDDEN + c] = __bfloat162float(row[c]);
    }
    eb.free();
    lb.free();
    return true;
}

// Latent [4096, 3584] and routes of one layer from its six shards (see the test comment).
static bool t15_upstream(T15Ctx& c, const std::vector<kimi::LoadedLayer>& sh, const std::vector<float>& h) {
    if (!sh[0].post_attn_ln) return false;
    std::vector<__nv_bfloat16> w(KIMI_HIDDEN), xn(size_t(T15_MAX_M) * KIMI_HIDDEN);
    CHECK_CUDA(cudaMemcpy(w.data(), sh[0].post_attn_ln, KIMI_HIDDEN * 2, cudaMemcpyDefault));
    for (uint32_t r = 0; r < T15_MAX_M; r++) {
        const float* x = &h[size_t(r) * KIMI_HIDDEN];
        double ss = 0.0;
        for (uint32_t k = 0; k < KIMI_HIDDEN; k++) ss += double(x[k]) * double(x[k]);
        const float inv = float(1.0 / std::sqrt(ss / double(KIMI_HIDDEN) + double(KIMI_RMS_EPS)));
        for (uint32_t k = 0; k < KIMI_HIDDEN; k++) {
            xn[size_t(r) * KIMI_HIDDEN + k] = __float2bfloat16_rn(x[k] * inv * __bfloat162float(w[k]));
        }
    }
    CHECK_CUDA(cudaMemcpy(c.d_xn, xn.data(), xn.size() * 2, cudaMemcpyHostToDevice));
    kimi::launch_act_quant_bf16_to_mxfp8(c.d_xn, c.d_xq, c.d_xs, T15_MAX_M, KIMI_HIDDEN, nullptr, c.stream);
    bool ok = true;
    for (uint32_t r = 0; r < T15_RANKS; r++) {
        const kimi::LoadedLayer& L = sh[r];
        if (!L.w_down_proj || !L.w_router || !L.router_bias || L.down_count > 608u ||
            L.down_offset + L.down_count > KIMI_ROUTED_HIDDEN || L.router_offset + L.router_count > KIMI_EXPERTS) {
            return false;
        }
        ok &= kimi::launch_mxfp8_prefill_gemm(c.d_xq, c.d_xs, L.w_down_proj, L.s_down_proj, c.d_tmp, T15_MAX_M,
                                              L.down_count, KIMI_HIDDEN, c.stream);
        CHECK_CUDA(cudaMemcpy2DAsync(c.d_lat + L.down_offset, KIMI_ROUTED_HIDDEN * 2, c.d_tmp, size_t(L.down_count) * 2,
                                     size_t(L.down_count) * 2, T15_MAX_M, cudaMemcpyDeviceToDevice, c.stream));
        CHECK_CUDA(cudaMemcpyAsync(c.d_wr + size_t(L.router_offset) * KIMI_HIDDEN, L.w_router,
                                   size_t(L.router_count) * KIMI_HIDDEN * 2, cudaMemcpyDefault, c.stream));
        CHECK_CUDA(cudaMemcpyAsync(c.d_bias + L.router_offset, L.router_bias, size_t(L.router_count) * 4,
                                   cudaMemcpyDefault, c.stream));
    }
    ok &= kimi_v7::launch_router_bf16_tc_prefill_v7(c.d_xn, c.d_wr, c.d_bias, c.d_tids, c.d_tg, c.d_logits,
                                                    T15_MAX_M, KIMI_EXPERTS, c.stream);
    CHECK_CUDA(cudaStreamSynchronize(c.stream));
    return ok;
}

static bool t15_launch(T15Ctx& c, const kimi::LoadedLayer& L, uint32_t M, float* out, uint32_t fp8,
                       const kimi_v7::MoeDownPassCallbacks* cb = nullptr, const __nv_bfloat16* lat = nullptr,
                       uint32_t row0 = 0u) {
    return kimi_v7::launch_moe_prefill_v7(
        (lat ? lat : c.d_lat) + size_t(row0) * KIMI_ROUTED_HIDDEN, c.d_tids + size_t(row0) * KIMI_TOP_K,
        c.d_tg + size_t(row0) * KIMI_TOP_K, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
        out + size_t(row0) * KIMI_ROUTED_HIDDEN, M, c.sc, c.stream, c.d_ext,
        T15_EXT_ROWS, cb, 1, 1, c.d_meta, L.moe_layout, c.d_trace, fp8);
}

// True when the last launch's trace shows a chunk-wide fallback (flag set after setup, clear at the end).
static bool t15_fallback_fired(const T15Ctx& c) {
    const std::vector<uint32_t> t = t10_d2h(c.d_trace, 4u);
    return (t[0] != 0u && t[2] == 0u) || (t[1] != 0u && t[3] == 0u);
}

struct T15Times { float fc1 = 0.0f, down = 0.0f, whole = 0.0f; };

static void t15_record_mid(void* user, cudaStream_t s) {
    CHECK_CUDA(cudaEventRecord(*static_cast<cudaEvent_t*>(user), s));
}

// Medians of 9 launches after 3 warm-ups; the FC1 stage ends where the launch hands over to the Down passes.
static T15Times t15_time(T15Ctx& c, const kimi::LoadedLayer& L, uint32_t M, uint32_t fp8, bool& ok) {
    constexpr int kWarm = 3, kReps = 9;
    std::vector<cudaEvent_t> ev(3u * (kWarm + kReps));
    for (auto& e : ev) CHECK_CUDA(cudaEventCreate(&e));
    kimi_v7::MoeDownPassCallbacks cb{};
    cb.on_fc1_done = t15_record_mid;
    bool launched = true;
    for (int i = 0; i < kWarm + kReps; i++) {
        cudaEvent_t* e = &ev[3u * i];
        cb.user = &e[1];
        CHECK_CUDA(cudaEventRecord(e[0], c.stream));
        launched &= t15_launch(c, L, M, c.d_of2, fp8, &cb);
        CHECK_CUDA(cudaEventRecord(e[2], c.stream));
        if (!launched) break;
    }
    CHECK_CUDA(cudaStreamSynchronize(c.stream));
    T15Times t{};
    if (launched) {
        std::vector<float> a, b, w;
        for (int i = kWarm; i < kWarm + kReps; i++) {
            float x = 0.0f, y = 0.0f, z = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&x, ev[3u * i], ev[3u * i + 1u]));
            CHECK_CUDA(cudaEventElapsedTime(&y, ev[3u * i + 1u], ev[3u * i + 2u]));
            CHECK_CUDA(cudaEventElapsedTime(&z, ev[3u * i], ev[3u * i + 2u]));
            a.push_back(x); b.push_back(y); w.push_back(z);
        }
        for (auto* v : {&a, &b, &w}) std::sort(v->begin(), v->end());
        t = {a[kReps / 2], b[kReps / 2], w[kReps / 2]};
    }
    for (auto& e : ev) cudaEventDestroy(e);
    ok &= launched;
    return t;
}

// One FP8 launch over the rows of [512,256,135] vs one launch per part (rank 0 shard). Returns differing rows.
static uint64_t t15_row_local(T15Ctx& c, const kimi::LoadedLayer& L, bool& ok, bool& traced) {
    const uint32_t parts[3] = {512u, 256u, 135u};
    const uint32_t M = parts[0] + parts[1] + parts[2];
    ok &= t15_launch(c, L, M, c.d_of, c.variant);
    CHECK_CUDA(cudaStreamSynchronize(c.stream));
    traced = t15_fallback_fired(c);
    uint32_t r0 = 0u;
    for (uint32_t p : parts) {
        ok &= t15_launch(c, L, p, c.d_of2, c.variant, nullptr, nullptr, r0);
        r0 += p;
    }
    CHECK_CUDA(cudaStreamSynchronize(c.stream));
    const size_t n = size_t(M) * KIMI_ROUTED_HIDDEN;
    const std::vector<float> a = t10_d2h(c.d_of, n), b = t10_d2h(c.d_of2, n);
    uint64_t rows = 0ull;
    for (uint32_t r = 0; r < M; r++) {
        rows += (std::memcmp(&a[size_t(r) * KIMI_ROUTED_HIDDEN], &b[size_t(r) * KIMI_ROUTED_HIDDEN],
                             KIMI_ROUTED_HIDDEN * 4) != 0) ? 1u : 0u;
    }
    return rows;
}

// Row 100 of a 512-row chunk gets a 128-column block of 60000: the pre-WHT range check fails, so the FP8 launch must
// run the exact FC1 for the whole chunk. Returns true when both outputs are bit-identical and the trace shows it.
static bool t15_outlier_fallback(T15Ctx& c, const kimi::LoadedLayer& L, bool& ok) {
    constexpr uint32_t M = 512u;
    __nv_bfloat16* lat = c.d_xn;  // free after the upstream
    CHECK_CUDA(cudaMemcpy(lat, c.d_lat, size_t(M) * KIMI_ROUTED_HIDDEN * 2, cudaMemcpyDeviceToDevice));
    std::vector<__nv_bfloat16> blk(128u, __float2bfloat16_rn(60000.0f));
    CHECK_CUDA(cudaMemcpy(lat + size_t(100u) * KIMI_ROUTED_HIDDEN, blk.data(), 256u, cudaMemcpyHostToDevice));
    ok &= t15_launch(c, L, M, c.d_oe, 0u, nullptr, lat);
    ok &= t15_launch(c, L, M, c.d_of, c.variant, nullptr, lat);
    CHECK_CUDA(cudaStreamSynchronize(c.stream));
    const bool fired = t15_fallback_fired(c);
    const size_t n = size_t(M) * KIMI_ROUTED_HIDDEN;
    const bool same = std::memcmp(t10_d2h(c.d_oe, n).data(), t10_d2h(c.d_of, n).data(), n * 4) == 0;
    printf("  [outlier row, M=%u] FP8 launch == exact launch: %s, fallback traced: %d\n", M, same ? "yes" : "NO",
           fired ? 1 : 0);
    return same && fired;
}

// Exact and FP8 partials of one shard at every M, folded into the running rank-ordered sums.
struct T15Fold {
    std::vector<float> e[T15_NM], f[T15_NM];
    double rel_partial[T15_NM][T15_RANKS] = {};
    uint32_t fallbacks_e[T15_NM] = {}, fallbacks_f[T15_NM] = {};
    uint64_t hash_r0[T15_NM] = {};
};

#if KIMI_P18_FP8
// Compare all FP32 output words and both pairs of fallback flags. The two
// schedules run with separate scratch on the same input and use the same Down.
static bool t15_p18(T15Ctx& c, const kimi::LoadedLayer& L, uint32_t M, const std::vector<float>& pf, uint32_t offset=0) {
    const auto flags = t10_d2h(c.d_trace, 4u);
    MoeAbCall ref{};
    ref.x = c.d_lat + size_t(offset)*KIMI_ROUTED_HIDDEN;
    ref.ids = c.d_tids + size_t(offset)*KIMI_TOP_K;
    ref.gates = c.d_tg + size_t(offset)*KIMI_TOP_K;
    ref.blobs = static_cast<const uint8_t*>(L.moe_tp6_buf.ptr);
    ref.compact = L.moe_layout == kimi::MoeLayout::Compact;
    ref.out = c.d_of2;
    ref.M = M;
    ref.ext = c.d_ext;
    ref.ext_rows = T15_EXT_ROWS;
    ref.prewht = ref.postwht = 1;
    ref.sign_trace = c.d_trace;
    ref.turbo_fp8 = c.variant;
    CHECK_CUDA(cudaMemsetAsync(ref.out, 0xa5, pf.size()*sizeof(float), c.stream));
    CHECK_CUDA(cudaMemsetAsync(c.d_trace, 0xa5, 4u*sizeof(uint32_t), c.stream));
    if (!p18_reference::moe_ab_api().run(ref, c.stream)) return false;
    CHECK_CUDA(cudaStreamSynchronize(c.stream));
    return flags == t10_d2h(c.d_trace, 4u) &&
           std::memcmp(pf.data(), t10_d2h(ref.out, pf.size()).data(), pf.size()*sizeof(float)) == 0;
}
#endif

static bool t15_ab = false;
static bool t15_shard(T15Ctx& c, const kimi::LoadedLayer& L, uint32_t r, T15Fold& fold, bool& repro_ok) {
    bool ok = kimi_v7::launch_moe_v7_verify_signs(static_cast<const uint8_t*>(L.moe_tp6_buf.ptr), c.d_meta, true, true,
                                                  c.stream, L.moe_layout);
    for (uint32_t mi = 0; mi < T15_NM; mi++) {
        const uint32_t M = T15_MS[mi];
        const size_t n = size_t(M) * KIMI_ROUTED_HIDDEN;
        ok &= t15_launch(c, L, M, c.d_oe, 0u);
        CHECK_CUDA(cudaStreamSynchronize(c.stream));
        fold.fallbacks_e[mi] += t15_fallback_fired(c) ? 1u : 0u;
        const std::vector<float> pe = t10_d2h(c.d_oe, n);
        if (r == 0u) fold.hash_r0[mi] = t15_fnv(pe.data(), n * 4);
        std::vector<float>& fe = fold.e[mi];
        if (r == 0u) fe.assign(n, 0.0f);
        for (size_t i = 0; i < n; i++) fe[i] = fe[i] + pe[i];
        if (c.variant == 0u) continue;
        ok &= t15_launch(c, L, M, c.d_of, c.variant);
        CHECK_CUDA(cudaStreamSynchronize(c.stream));
        fold.fallbacks_f[mi] += t15_fallback_fired(c) ? 1u : 0u;
        ok &= t15_launch(c, L, M, c.d_of2, c.variant);
        CHECK_CUDA(cudaStreamSynchronize(c.stream));
        const std::vector<float> pf = t10_d2h(c.d_of, n), pf2 = t10_d2h(c.d_of2, n);
        repro_ok &= std::memcmp(pf.data(), pf2.data(), n * 4) == 0;
#if KIMI_P18_FP8
        const auto trace = t10_d2h(c.d_trace, 4u);
        if (!t15_p18(c, L, M, pf)) {
            fprintf(stderr, "  FP8 stock comparison failed on shard %u M=%u\n", r, M);
            return false;
        }
#endif
#if KIMI_P18_FP8
        if (t15_ab) {
            printf("[15ab] shard=%u rows=%u flags=%u,%u,%u,%u stock_equal_bytes=%zu\n",
                   r,M,trace[0],trace[1],trace[2],trace[3],n*4);
        }
#endif
        fold.rel_partial[mi][r] = compare_f32(pe.data(), pf.data(), n).rel_l2;
        std::vector<float>& ff = fold.f[mi];
        if (r == 0u) ff.assign(n, 0.0f);
        for (size_t i = 0; i < n; i++) ff[i] = ff[i] + pf[i];
    }
    return ok;
}

// 15ab keeps the unmodified test 15 available. Compare the raw fixture to stock
// with identical chunk boundaries, then independently force positive FP8
// coverage using bounded test activations with the real routes and weights.
static bool t15_layer(T15Ctx& c, const std::string& model_dir, uint32_t l, const std::vector<float>& h,
                      bool first_layer) {
    std::vector<kimi::LoadedLayer> sh(T15_RANKS);
    bool ok = true;
    for (uint32_t r = 0; r < T15_RANKS && ok; r++) {
        kimi::Exlr8Loader ld(model_dir, r, T15_RANKS);
        ok = ld.load_layer(l, sh[r], /*load_moe=*/true) && sh[r].moe_tp6_buf.ptr != nullptr;
    }
    if (!ok) fprintf(stderr, "  ERROR: failed to load the TP6 shards of layer %u\n", l);
    if (ok && !t15_upstream(c, sh, h)) {
        fprintf(stderr, "  ERROR: upstream (down_proj / router) of layer %u failed\n", l);
        ok = false;
    }
    for (unsigned pass=0; ok && pass<(t15_ab ? 2u : 1u); ++pass) {
        if (pass) {
            std::vector<__nv_bfloat16> bounded(size_t(T15_MAX_M)*KIMI_ROUTED_HIDDEN);
            std::mt19937 rng(180u+l);
            for (auto& x : bounded) x = __float2bfloat16_rn((int(rng() & 65535u)-32768) / 65536.f);
            CHECK_CUDA(cudaMemcpy(c.d_lat, bounded.data(), bounded.size()*2, cudaMemcpyHostToDevice));
        }
        if (t15_ab) printf("[15ab] layer=%u fixture=%s\n", l, pass ? "bounded" : "raw");
        T15Fold fold{};
        bool repro_ok = true;
        std::vector<kimi_v7::MoeV7SignMeta> metas(T15_RANKS);
        for (uint32_t r = 0; r < T15_RANKS; r++) {
            ok &= t15_shard(c, sh[r], r, fold, repro_ok);
            CHECK_CUDA(cudaMemcpy(&metas[r], c.d_meta, sizeof(kimi_v7::MoeV7SignMeta), cudaMemcpyDeviceToHost));
        }
        bool masks_equal = true;
        for (uint32_t r = 1; r < T15_RANKS; r++) {
            masks_equal &= std::memcmp(metas[r].sign_in_mask, metas[0].sign_in_mask,
                                       sizeof(metas[0].sign_in_mask)) == 0;
        }
        printf("  [L%u] input sign masks equal on all shards (identical E4M3 activations on every rank): %s\n", l,
               masks_equal ? "yes" : "no");
        for (uint32_t mi = 0; mi < T15_NM; mi++) {
            const uint32_t M = T15_MS[mi];
            printf("  [L%u M=%4u] exact hash r0=%016llx fold=%016llx | fallbacks (shards) exact=%u", l, M,
                   (unsigned long long)fold.hash_r0[mi],
                   (unsigned long long)t15_fnv(fold.e[mi].data(), fold.e[mi].size() * 4), fold.fallbacks_e[mi]);
            if (c.variant != 0u) {
                const ErrStats fs = compare_f32(fold.e[mi].data(), fold.f[mi].data(), fold.e[mi].size());
                printf(" fp8=%u\n  [L%u M=%4u] FP8 rel_l2: six-shard fold %.3e (max_abs %.3e) | partials",
                       fold.fallbacks_f[mi], l, M, fs.rel_l2, fs.max_abs);
                for (uint32_t r = 0; r < T15_RANKS; r++) printf(" %.3e", fold.rel_partial[mi][r]);
            }
            printf("\n");
        }
        // Timing and the checks below run on rank 0's shard with its own cached sign meta.
        ok &= kimi_v7::launch_moe_v7_verify_signs(static_cast<const uint8_t*>(sh[0].moe_tp6_buf.ptr), c.d_meta, true,
                                                  true, c.stream, sh[0].moe_layout);
        for (uint32_t mi = 0; mi < T15_NM; mi++) {
            const uint32_t M = T15_MS[mi];
            if (t15_ab && !pass) continue;
            const T15Times te = t15_time(c, sh[0], M, 0u, ok);
            printf("  [L%u M=%4u r0 time ms] exact fc1 %.3f down %.3f moe %.3f", l, M, te.fc1, te.down, te.whole);
            if (c.variant != 0u) {
                const T15Times tf = t15_time(c, sh[0], M, c.variant, ok);
                const double per4k = double(tf.whole - te.whole) * 92.0 * (4096.0 / double(M));
                printf(" | fp8 fc1 %.3f down %.3f moe %.3f | moe delta %+.3f ms = %+.1f ms per 4K tokens x 92 layers",
                       tf.fc1, tf.down, tf.whole, tf.whole - te.whole, per4k);
            }
            printf("\n");
        }
        if (c.variant != 0u) {
            printf("  [L%u] FP8 outputs bitwise reproducible on every shard: %s\n", l, repro_ok ? "yes" : "NO");
            ok &= repro_ok;
#if KIMI_P18_FP8
            if (t15_ab && first_layer) {
                uint32_t offset=0;
                for(uint32_t n : {903u,512u,256u,135u}) {
                    ok &= t15_launch(c,sh[0],n,c.d_of,c.variant,nullptr,nullptr,offset);
                    CHECK_CUDA(cudaStreamSynchronize(c.stream));
                    const bool fallback=t15_fallback_fired(c);
                    ok &= t15_p18(c, sh[0], n, t10_d2h(c.d_of+size_t(offset)*KIMI_ROUTED_HIDDEN,
                                                        size_t(n)*KIMI_ROUTED_HIDDEN), offset);
                    printf("[15ab] segment=%u+%u fallback=%u stock_ok=%u\n",offset,n,unsigned(fallback),unsigned(ok));
                    if(pass) ok &= !fallback;
                    if(n!=903u) offset+=n;
                }
            }
#endif
            if (pass) {
                ok &= masks_equal;
                for (uint32_t mi=0;mi<T15_NM;mi++) {
                    ok &= fold.fallbacks_f[mi]==0 && fold.fallbacks_e[mi]==0;
                    for (uint32_t r=0;r<T15_RANKS;r++)
                        ok &= std::isfinite(fold.rel_partial[mi][r]) && fold.rel_partial[mi][r]>0;
                }
            }
            if (first_layer && (!t15_ab || pass)) {
                bool traced = true;
                const uint64_t rows = t15_row_local(c, sh[0], ok, traced);
                printf("  [L%u FP8 [512,256,135]] one launch vs per part differing rows=%llu, fallback traced=%d "
                       "(expected 0, 0)\n", l, (unsigned long long)rows, traced ? 1 : 0);
                ok &= rows == 0ull && !traced;
                const bool fb_ok = t15_outlier_fallback(c, sh[0], ok);
                ok &= fb_ok;
            }
        }
    }
    for (auto& L : sh) {
        L.dense_buf.free();
        L.moe_tp6_buf.free();
        L.shared_k2_buf.free();
    }
    return ok;
}

static bool test_turbo_fp8_moe_v7(const std::string& model_dir, const std::vector<uint32_t>& layers,
                                  cudaStream_t stream) {
    printf("\n===========================================================================\n");
    printf("[15] --turbo FP8 routed-MoE FC1 (KIMI_TURBO_PREFILL_FP8) on real layers, six TP shards\n");
    printf("===========================================================================\n");
    T15Ctx c{};
    c.stream = stream;
    c.variant = kimi_v7::moe_prefill_v7_turbo_fp8_variant();
    printf("  library variant: KIMI_TURBO_PREFILL_FP8=%u%s\n", c.variant,
           c.variant == 0u ? " (FP8 arms skipped; exact hashes and timing only)" : "");
    std::vector<float> h;
    if (!t15_hidden_rows(model_dir, h)) {
        fprintf(stderr, "  ERROR: failed to load the embedding from %s\n", model_dir.c_str());
        return false;
    }
    c.alloc();
    bool ok = true;
    if (c.variant == 0u) {
        // The launch must refuse a variant the library was not built with (before it touches any buffer).
        const uint8_t dummy_blob = 0u;
        const bool rejected = !kimi_v7::launch_moe_prefill_v7(c.d_lat, c.d_tids, c.d_tg, &dummy_blob, c.d_oe, 1u,
                                                              c.sc, stream, c.d_ext, T15_EXT_ROWS, nullptr, 1, 1,
                                                              nullptr, kimi::MoeLayout::Full, nullptr, 1u);
        printf("  FP8 launch on a library without it rejected: %s\n", rejected ? "yes" : "NO");
        ok &= rejected;
    }
#if KIMI_P18_FP8
    if (!c.variant || layers.empty() || kimi_v7::moe_prefill_v7_fp8_schedule() != KIMI_P18_FP8 ||
        !p18_reference::moe_ab_api().alloc()) {
        c.free();
        return false;
    }
    printf("  P18 schedule %u vs stock FP8, all six shards and all sizes\n", unsigned(KIMI_P18_FP8));
#endif
    for (size_t i = 0; i < layers.size(); i++) ok &= t15_layer(c, model_dir, layers[i], h, i == 0u);
#if KIMI_P18_FP8
    p18_reference::moe_ab_api().free();
#endif
    c.free();
    printf("  [15] verdict: %s (errors and timings are information only)\n", ok ? "PASS" : "FAIL");
    return ok;
}

#if KIMI_TURBO_PREFILL_DYNK
// Test 16: synthetic merged routes with real TP expert weights. Rotate the slot order so
// the biased router's early slots need not be the experts carrying the most gate mass.
static float dynk_test_gate(uint32_t row, uint32_t slot) {
    const uint32_t i = (slot + row * 7u) & 15u;
    switch (row % 4u) {
    case 0: return i < 4u ? 7.0f / 32.0f : i < 12u ? 1.0f / 64.0f : 0x1p-30f;
    case 1: return (i < 8u ? 7.0f : 1.0f) / 64.0f;
    case 2: return 1.0f / 16.0f;
    default: return i < 3u ? 0.25f : i < 5u ? 0.125f : 0.0f;
    }
}

static uint32_t dynk_reference(uint32_t* ids, float* gates) {
    uint32_t order[16];
    for (uint32_t k = 0; k < 16; ++k) order[k] = k;
    std::stable_sort(order, order + 16, [&](uint32_t a, uint32_t b) {
        return gates[a] == gates[b] ? ids[a] < ids[b] : gates[a] > gates[b];
    });
    auto sum = [&](uint32_t n) {
        float values[16]{};
        for (uint32_t i = 0; i < n; ++i) values[order[i]] = gates[order[i]];
        for (uint32_t d = 8; d; d /= 2)
            for (uint32_t i = 0; i < d; ++i) values[i] += values[i + d];
        return values[0];
    };
    const float total = sum(16);
    if (!std::isfinite(total) || total == 0.0f) return 16u;
    for (uint32_t k : {4u, 8u}) {
        const float kept = sum(k);
        if (kept < 0.875f * total) continue;
        for (uint32_t j = 0; j < k; ++j) {
            float& g = gates[order[j]];
            if (kept != total) g = (g / kept) * total;
        }
        for (uint32_t j = k; j < 16; ++j) {
            ids[order[j]] = UINT32_MAX;
            gates[order[j]] = 0.0f;
        }
        return k;
    }
    return 16u;
}

static bool dynk_invalid_rows(const MoeTestBufs& b) {
    constexpr uint32_t rows = 5u;
    std::vector<uint32_t> ids(rows * 16);
    std::vector<float> gates(rows * 16);
    for (uint32_t p = 0u; p < ids.size(); ++p) {
        ids[p] = p;
        gates[p] = p % 16u ? 0.0f : 1.0f;
    }
    gates[1] = NAN;
    gates[17] = INFINITY;
    gates[33] = -1.0f;
    ids[49] = UINT32_MAX;
    gates[64] = 0.0f;
    CHECK_CUDA(cudaMemcpy(b.d_tids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b.d_tg, gates.data(), gates.size() * 4, cudaMemcpyHostToDevice));
    if (!kimi::prefill_dynk::filter(b.d_tids, b.d_tg, rows, 9u, b.stream)) return false;
    CHECK_CUDA(cudaStreamSynchronize(b.stream));
    return ids == t10_d2h(b.d_tids, ids.size()) &&
           !memcmp(gates.data(), t10_d2h(b.d_tg, gates.size()).data(), gates.size() * 4);
}

static bool dynk_shape(const MoeTestBufs& b, kimi::MoeLayout layout, const kimi_v7::MoeV7SignMeta* meta,
                       kimi_v5::MoePrefillScratch* v5, uint32_t M, uint32_t start_pos, uint32_t prompt_len,
                       uint32_t layer, uint32_t& retained) {
    const uint32_t remaining = prompt_len - start_pos;
    const uint32_t eligible = std::min(M, remaining > 256u ? remaining - 256u : 0u);
    const size_t pairs = size_t(M) * 16, nout = size_t(M) * KIMI_ROUTED_HIDDEN;
    std::vector<uint32_t> ids(pairs);
    std::vector<float> gates(pairs);
    for (uint32_t p = 0u; p < pairs; ++p) {
        const uint32_t row = start_pos + p / 16u;
        ids[p] = (row * 37u + (p % 16u) * 53u) % KIMI_EXPERTS;
        gates[p] = dynk_test_gate(row, p % 16u);
    }
    auto ref_ids = ids;
    auto ref_gates = gates;
    uint32_t kept = uint32_t(pairs);
    if (layer >= 9u && layer <= 84u) {
        for (uint32_t r = 0u; r < eligible; ++r)
            kept -= 16u - dynk_reference(&ref_ids[16u * r], &ref_gates[16u * r]);
    }
    auto upload = [&](const std::vector<uint32_t>& ii, const std::vector<float>& gg) {
        CHECK_CUDA(cudaMemcpyAsync(b.d_tids, ii.data(), pairs * 4, cudaMemcpyHostToDevice, b.stream));
        CHECK_CUDA(cudaMemcpyAsync(b.d_tg, gg.data(), pairs * 4, cudaMemcpyHostToDevice, b.stream));
    };
    auto moe = [&](float* out, bool turbo) {
        const uint32_t rows = kimi::prefill_dynk::eligible_rows(turbo, M, remaining);
        if (v5) return kimi_v5::launch_moe_prefill_full(layer, rows, b.d_lat, b.d_tids, b.d_tg, b.blobs,
                                                        out, M, *v5, b.stream, nullptr, layout);
        return kimi_v7::launch_moe_prefill_v7(layer, rows, b.d_lat, b.d_tids, b.d_tg, b.blobs, out, M, *b.sc_ext,
            b.stream, b.d_ext, 6500u, nullptr, 1, 1, meta, layout);
    };
    cudaEvent_t start, end;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&end));
    bool ok = true;
    float times[2][15]{};
    uint32_t tiles[2]{};
    for (int rep = -3; rep < 15; ++rep) {
        for (uint32_t arm = 0; arm < 2; ++arm) {
            upload(ids, gates);
            CHECK_CUDA(cudaEventRecord(start, b.stream));
            ok &= moe(arm ? b.d_out2 : b.d_out1, arm != 0u);
            CHECK_CUDA(cudaEventRecord(end, b.stream));
            CHECK_CUDA(cudaEventSynchronize(end));
            if (rep >= 0) CHECK_CUDA(cudaEventElapsedTime(&times[arm][rep], start, end));
            if (rep == 14) {
                tiles[arm] = t10_d2h(v5 ? v5->d_num_tiles : b.sc_ext->d_num_tiles, 1u)[0];
                uint32_t grouped = 0u;
                if (v5 && tiles[arm] <= kimi_v5::MOE_PF_MAX_TILES) {
                    for (const auto& tile : t10_d2h(v5->tiles, tiles[arm])) grouped += tile.nr;
                } else if (!v5 && tiles[arm] <= kimi_v7::MOE_V7_MAX_TILES_32) {
                    for (const auto& tile : t10_d2h(b.sc_ext->tiles_fc1, tiles[arm])) grouped += tile.nr;
                }
                if (arm) retained = grouped;
                ok &= grouped == (arm ? kept : pairs);
            }
        }
    }
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(end));
    for (auto& arm : times) std::sort(arm, arm + 15);
    const auto dyn_out = t10_d2h(b.d_out2, nout);
    const auto old_out = t10_d2h(b.d_out1, nout);
    const ErrStats err = compare_f32(old_out.data(), dyn_out.data(), nout);
    const bool routes_ok = t10_d2h(b.d_tids, pairs) == ref_ids &&
        !memcmp(t10_d2h(b.d_tg, pairs).data(), ref_gates.data(), pairs * 4);
    upload(ref_ids, ref_gates);
    ok &= moe(b.d_out1, false);
    CHECK_CUDA(cudaStreamSynchronize(b.stream));
    const auto ref_out = t10_d2h(b.d_out1, nout);
    const uint64_t diff = t10_bytes_diff(ref_out.data(), dyn_out.data(), nout * sizeof(float));
    ok &= routes_ok && !diff && !err.nonfin;
    if (kept == pairs) ok &= !memcmp(old_out.data(), dyn_out.data(), nout * sizeof(float));
    else ok &= err.max_abs > 0.0;
    printf("[dynk v%u] pos=%u M=%u L=%u eligible=%u pairs=%u/%zu FC1_tiles=%u/%u full_us=%.1f dynk_us=%.1f "
           "rel_L2=%.5g ref_diff_bytes=%llu %s\n", v5 ? 5u : 7u, start_pos, M, layer, eligible, retained, pairs, tiles[1], tiles[0],
           1000.0f * times[0][7], 1000.0f * times[1][7], err.rel_l2, (unsigned long long)diff, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_dynk(const kimi::LoadedLayer& l1, cudaStream_t stream) {
    return with_moe_test_buffers(l1, stream, [&](const MoeTestBufs& b) {
        kimi_v7::MoeV7SignMeta* meta = nullptr;
        CHECK_CUDA(cudaMalloc(&meta, sizeof(*meta)));
        bool ok = kimi_v7::launch_moe_v7_verify_signs(b.blobs, meta, true, true, stream, l1.moe_layout);
        ok &= dynk_invalid_rows(b);
        kimi_v5::MoePrefillScratch scratch{};
        CHECK_CUDA(scratch.alloc() ? cudaSuccess : cudaErrorMemoryAllocation);
        for (unsigned version : {5u, 7u}) {
            auto* v5 = version == 5u ? &scratch : nullptr;
            uint32_t retained = 0;
            for (uint32_t M : {1u, 19u, 256u, 257u, 1024u, 2048u, 4096u}) {
                ok &= dynk_shape(b, l1.moe_layout, meta, v5, M, 0u, M, 9u, retained);
                if (M == 4096u) ok &= retained == 34816u;
            }
            ok &= dynk_shape(b, l1.moe_layout, meta, v5, 513u, 0u, 4096u, 85u, retained);
            // The protected tail starts inside a chunk, and continues into the final chunk.
            uint32_t pos = 0u, split_pairs = 0u;
            for (uint32_t M : {1024u, 1024u, 1024u, 896u, 128u}) {
                ok &= dynk_shape(b, l1.moe_layout, meta, v5, M, pos, 4096u, 84u, retained);
                split_pairs += retained;
                pos += M;
            }
            printf("[dynk v%u] split pairs=%u/65536 %s\n", version, split_pairs,
                   split_pairs == 34816u ? "PASS" : "FAIL");
            ok &= split_pairs == 34816u;
        }
        scratch.free();
        cudaFree(meta);
        return ok;
    });
}
#endif

#if KIMI_DSA_GLOBAL_THRESHOLD
// Test 24 compares independent rank-major merges and both serving wire protocols.
struct ThresholdShape {
    unsigned rows, length, start;
    enum Pattern { clustered, loose, tied } pattern;
};

template<class T>
struct ThresholdBuffer {
    T* ptr = nullptr;
    void alloc(size_t n) { CHECK_CUDA(cudaMalloc(&ptr, n * sizeof(T))); }
    ~ThresholdBuffer() { if (ptr) cudaFree(ptr); }
};

#define THRESHOLD_REQUIRE(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "[24] %s:%d failed: %s\n", __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

struct ThresholdShard {
    kimi_v7::DsaTcScratch sc{};
    kimi_prefill_v7::PrefillV7Workspace ws{};
    ThresholdBuffer<__nv_bfloat16> tmp;
    ThresholdBuffer<float> barrier, slab_scores;
    ThresholdBuffer<unsigned> reference;
    cudaStream_t stream = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;
    ThresholdBuffer<__nv_bfloat16> keys;
    ThresholdBuffer<unsigned> pages, pos;
    ThresholdBuffer<float> scores;
    ThresholdBuffer<kimi_v7::DsaPageBoundsV7> bounds;
    unsigned n = 0;

    void init(const ThresholdShape& c, unsigned rank) {
        std::vector<unsigned> lp;
        for (unsigned p = rank; p * 256 < c.length; p += 6) lp.push_back(p);
        n = unsigned(lp.size() - 1) * 256 + std::min(256u, c.length - lp.back() * 256);
        std::vector<__nv_bfloat16> k(size_t(n) * 128, __float2bfloat16(0));
        for (unsigned i = 0; i < n; ++i) {
            unsigned pg = i >> 8;
            bool hot = (pg == 0 || pg == 3 || (pg == 7 && rank >= 2) || (pg == 10 && rank == 5)) && (i & 255) != 0;
            if (c.pattern == ThresholdShape::loose) hot = pg < 2 * rank + 1;
            float x = hot ? 4.0f : 0.25f, y = 0;
            if (c.pattern == ThresholdShape::clustered && hot && (i & 1)) y = 0.5f;
            if (c.pattern == ThresholdShape::loose && pg % 3 == 2) {
                x = (i & 1) ? 3.0f : 0.0f;
                y = 3.0f - x;
            }
            if (c.pattern == ThresholdShape::tied) x = 1.0f;
            k[size_t(i) * 128] = __float2bfloat16(x);
            k[size_t(i) * 128 + 1] = __float2bfloat16(y);
        }
        keys.alloc(k.size());
        pages.alloc(lp.size());
        bounds.alloc(lp.size());
        pos.alloc(size_t(c.rows) * KIMI_IDX_KEEP);
        scores.alloc(size_t(c.rows) * KIMI_IDX_KEEP);
        CHECK_CUDA(cudaMemcpy(keys.ptr, k.data(), k.size() * sizeof(k[0]), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(pages.ptr, lp.data(), lp.size() * sizeof(unsigned), cudaMemcpyHostToDevice));
        THRESHOLD_REQUIRE(sc.alloc(c.rows, n, 20));
        THRESHOLD_REQUIRE(kimi_v7::launch_dsa_build_page_bounds_v7(keys.ptr, n, bounds.ptr, nullptr));
    }

    void prepare_bridge(const ThresholdShape& c, __nv_bfloat16* q, float* w) {
        ws.cfg.dsa_slab_m = std::min(c.rows, 256u);
        THRESHOLD_REQUIRE(ws.dsa_sc.alloc(ws.cfg.dsa_slab_m, n, 20));
        slab_scores.alloc(size_t(ws.cfg.dsa_slab_m) * KIMI_IDX_KEEP);
        ws.sh_tmp_dsa_cap = 4096;  // 1 MiB forces several collective chunks in a 256-row slab.
        tmp.alloc(size_t(ws.sh_tmp_dsa_cap) * KIMI_IDX_DIM);
        barrier.alloc(1);
        CHECK_CUDA(cudaMemset(barrier.ptr, 0, sizeof(float)));
        CHECK_CUDA(cudaMallocHost(&ws.h_act_cnts_pinned, 6 * sizeof(unsigned)));
        CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreate(&begin));
        CHECK_CUDA(cudaEventCreate(&end));
        ws.idx_q = q;
        ws.idx_w_f32 = w;
        ws.d_dsa_bounds = bounds.ptr;
        ws.sh_tmp_dsa = tmp.ptr;
        ws.d_fb_amax_val = barrier.ptr;
        ws.dsa_topk_pos = pos.ptr;
        ws.dsa_topk_scores = slab_scores.ptr;
#if KIMI_DSA_GLOBAL_THRESHOLD_CHECK
        reference.alloc(size_t(ws.cfg.dsa_slab_m) * KIMI_IDX_KEEP);
        ws.proj_out = reinterpret_cast<__nv_bfloat16*>(reference.ptr);
#endif
    }

    ~ThresholdShard() {
        ws.dsa_sc.free();
        sc.free();
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
        if (ws.h_act_cnts_pinned) cudaFreeHost(ws.h_act_cnts_pinned);
        if (stream) cudaStreamDestroy(stream);
    }
};

__global__ void threshold_test_pack(const unsigned* pos, const float* scores, unsigned width,
                                    kimi_v7::DsaScorePosV7* dst) {
    unsigned row = blockIdx.x;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        size_t src = size_t(row) * KIMI_IDX_KEEP + i;
        dst[size_t(row) * width + i] = {scores[src], pos[src]};
    }
}

struct ThresholdReplay {
    ThresholdShape c;
    ThresholdShard shard[6];
    ThresholdBuffer<__nv_bfloat16> q;
    ThresholdBuffer<float> w, samples, out_scores;
    ThresholdBuffer<unsigned> widths, out_pos;
    ThresholdBuffer<kimi_v7::DsaScorePosV7> pairs;
    unsigned width = 0;

    explicit ThresholdReplay(ThresholdShape shape) : c(shape) {
        std::vector<__nv_bfloat16> hq(size_t(c.rows) * 4096, __float2bfloat16(0));
        std::vector<float> hw(size_t(c.rows) * 32);
        for (unsigned r = 0; r < c.rows; ++r) {
            for (unsigned h = 0; h < 32; ++h) {
                size_t head = size_t(r) * 32 + h;
                hq[head * 128] = __float2bfloat16(1.0f + float(r % 3) * 0.25f);
                hq[head * 128 + 1] = __float2bfloat16(c.pattern == ThresholdShape::clustered && r % 5 == 1 ? -1.0f : 1.0f);
                hw[head] = h % 4 == 3 ? -0.5f : 1.0f;
                if (c.pattern == ThresholdShape::loose && r % 7 == 0) hw[head] = -hw[head];
            }
        }
        q.alloc(hq.size());
        w.alloc(hw.size());
        CHECK_CUDA(cudaMemcpy(q.ptr, hq.data(), hq.size() * sizeof(hq[0]), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(w.ptr, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
        samples.alloc(6 * c.rows * kimi_v7::dsa_sample_count);
        widths.alloc(6);
        out_pos.alloc(size_t(c.rows) * KIMI_IDX_KEEP);
        out_scores.alloc(size_t(c.rows) * KIMI_IDX_KEEP);
        pairs.alloc(6 * size_t(c.rows) * KIMI_IDX_KEEP);
        for (unsigned r = 0; r < 6; ++r) {
            shard[r].init(c, r);
            shard[r].prepare_bridge(c, q.ptr, w.ptr);
        }
    }

    void select(unsigned rank, kimi_v7::DsaSeedPhase phase, kimi_v7::DsaPruneStats* stats) {
        auto& s = shard[rank];
        THRESHOLD_REQUIRE(kimi_v7::launch_dsa_tc_pruned_topk_v7(
            q.ptr, w.ptr, s.keys.ptr, s.bounds.ptr, c.start, c.rows, s.n, KIMI_IDX_KEEP, 1, s.pos.ptr,
            s.scores.ptr, s.sc, stats, nullptr, s.pages.ptr, phase, (c.length + 1535) / 1536));
    }

    uint64_t run_oracle(bool global) {
        using namespace kimi_v7;
        uint64_t scored = 0;
        if (global) {
            for (unsigned r = 0; r < 6; ++r) {
                select(r, DsaSeedPhase::seed, nullptr);
                THRESHOLD_REQUIRE(launch_dsa_seed_samples(shard[r].scores.ptr, c.rows,
                    samples.ptr + size_t(r) * c.rows * dsa_sample_count, nullptr));
            }
        }
        for (unsigned r = 0; r < 6; ++r) {
            DsaPruneStats stats{};
            if (global) THRESHOLD_REQUIRE(launch_dsa_seed_floor(samples.ptr, c.rows, shard[r].sc.d_tau_q, nullptr));
            select(r, global ? DsaSeedPhase::finish : DsaSeedPhase::local, &stats);
            scored += stats.scored_block_pages;
            if (global) THRESHOLD_REQUIRE(launch_dsa_wire_width(shard[r].scores.ptr, shard[r].sc.d_tau_q,
                                                              c.rows, widths.ptr + r, nullptr));
        }
        width = KIMI_IDX_KEEP;
        if (global) {
            unsigned h[6];
            CHECK_CUDA(cudaMemcpy(h, widths.ptr, sizeof(h), cudaMemcpyDeviceToHost));
            width = *std::max_element(h, h + 6);
            THRESHOLD_REQUIRE(width && width <= KIMI_IDX_KEEP);
        }
        for (unsigned r = 0; r < 6; ++r) {
            threshold_test_pack<<<c.rows, 256>>>(shard[r].pos.ptr, shard[r].scores.ptr, width,
                                                pairs.ptr + size_t(r) * c.rows * width);
            CHECK_CUDA(cudaGetLastError());
        }
        THRESHOLD_REQUIRE(launch_dsa_merge_ranks_topk_v7(pairs.ptr, 6, c.rows, width,
                                                        out_pos.ptr, out_scores.ptr, nullptr, KIMI_IDX_KEEP));
        return scored;
    }

    KimiFastStatus run_bridge_rank(CommV5SimMesh* mesh, unsigned r, bool owner, bool global_floor, bool check) {
        using namespace kimi_prefill_v7;
        auto& rank = shard[r];
        auto mem = kimi_comm_v5_sim_dev_mem(mesh, r);
        ShardedBulkKvArgs bulk{};
        bulk.max_own_pages = (c.length + 1535) / 1536;
        PrefillV7RunArgs args{};
        args.comm_mem = &mem;
        args.sharded_bulk_kv = &bulk;
        args.stream_main = rank.stream;
        args.opt_dsa_owner_merge = owner;
        rank.ws.dsa_threshold_vote = check ? kimi_v7::dsa_threshold_vote : kimi_v7::dsa_threshold_bit;
        return replay_dsa_stage(rank.ws, args, c.rows, c.start, rank.keys.ptr, rank.n, rank.pages.ptr, global_floor);
    }

    float run_mesh(CommV5SimMesh* mesh, bool owner, bool global_floor, bool check) {
        std::thread workers[6];
        float times[6]{};
        int device;
        CHECK_CUDA(cudaGetDevice(&device));
        for (unsigned r = 0; r < 6; ++r) {
            workers[r] = std::thread([&, r] {
                CHECK_CUDA(cudaSetDevice(device));
                auto& s = shard[r];
                CHECK_CUDA(cudaEventRecord(s.begin, s.stream));
                auto rc = run_bridge_rank(mesh, r, owner, global_floor, check);
                CHECK_CUDA(cudaEventRecord(s.end, s.stream));
                CHECK_CUDA(cudaEventSynchronize(s.end));
                auto comm_rc = kimi_comm_v5_sim_get_error(mesh, r);
                if (rc != KIMI_FAST_OK || comm_rc != COMM_V5_OK) {
                    std::fprintf(stderr, "[24] M=%u L=%u rank=%u owner=%d global=%d stage=%d comm=%d\n",
                                 c.rows, c.length, r, int(owner), int(global_floor), int(rc), int(comm_rc));
                    std::exit(1);
                }
                CHECK_CUDA(cudaEventElapsedTime(&times[r], s.begin, s.end));
            });
        }
        for (auto& worker : workers) worker.join();
        return *std::max_element(times, times + 6);
    }

    float median_mesh_ms(CommV5SimMesh* mesh, bool global_floor) {
        for (unsigned i = 0; i < 3; ++i) run_mesh(mesh, true, global_floor, false);
        float times[15];
        for (auto& ms : times) ms = run_mesh(mesh, true, global_floor, false);
        std::sort(times, times + 15);
        return times[7];
    }

    uint64_t bridge_diff(CommV5SimMesh* mesh, bool owner, const std::vector<unsigned>& expected,
                         const std::vector<float>& floors, const std::vector<unsigned>& wire_widths) {
        for (auto& s : shard)
            CHECK_CUDA(cudaMemsetAsync(s.pos.ptr, 0xa5, expected.size() * sizeof(unsigned), s.stream));
        run_mesh(mesh, owner, true, owner);
        uint64_t diff = 0;
        for (unsigned r = 0; r < 6; ++r) {
            auto& s = shard[r];
            diff += t10_bytes_diff(expected.data(), t10_d2h(s.pos.ptr, expected.size()).data(), expected.size() * sizeof(unsigned));
            diff += t10_bytes_diff(floors.data(), t10_d2h(s.ws.dsa_sc.d_tau_q, floors.size()).data(), floors.size() * sizeof(float));
            if (!(s.ws.dsa_threshold_vote & kimi_v7::dsa_check_bit))
                diff += t10_bytes_diff(wire_widths.data(), s.ws.h_act_cnts_pinned, 6 * sizeof(unsigned));
        }
#if KIMI_DSA_GLOBAL_THRESHOLD_CHECK
        if (owner) THRESHOLD_REQUIRE(shard[0].ws.dsa_check_entries == 6ull * expected.size() && !shard[0].ws.dsa_check_bad);
#endif
        return diff;
    }

    uint64_t verify_bridge(const std::vector<unsigned>& expected, float& local_ms, float& global_ms) {
        const unsigned slab = shard[0].ws.cfg.dsa_slab_m;
        const unsigned last = (c.rows - 1) / slab * slab;
        const unsigned rows = c.rows - last;
        auto floors = t10_d2h(shard[0].sc.d_tau_q + last, rows);
        for (unsigned r = 0; r < 6; ++r) {
            auto& s = shard[r];
            THRESHOLD_REQUIRE(kimi_v7::launch_dsa_wire_width(s.scores.ptr + size_t(last) * KIMI_IDX_KEEP,
                s.sc.d_tau_q + last, rows, widths.ptr + r, nullptr));
        }
        auto expected_widths = t10_d2h(widths.ptr, 6);
        if (c.pattern == ThresholdShape::clustered) {
            auto range = std::minmax_element(expected_widths.begin(), expected_widths.end());
            THRESHOLD_REQUIRE(*range.first < *range.second && *range.second < KIMI_IDX_KEEP);
        }
        CommV5SimMesh* mesh = nullptr;
        THRESHOLD_REQUIRE(kimi_comm_v5_sim_create(6, 256u << 10, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) == COMM_V5_OK);
        uint64_t diff = bridge_diff(mesh, false, expected, floors, expected_widths);
        diff += bridge_diff(mesh, true, expected, floors, expected_widths);
        local_ms = median_mesh_ms(mesh, false);
        for (auto& s : shard) {
            auto local = t10_d2h(s.pos.ptr, expected.size());
            diff += t10_bytes_diff(expected.data(), local.data(), expected.size() * sizeof(unsigned));
        }
        global_ms = median_mesh_ms(mesh, true);
        if (c.rows == 1) {
            // The sticky fault prevents unpacking. Even plausible stale widths must fail the step.
            const unsigned stale[6] = {512, 512, 512, 512, 512, 512};
            CHECK_CUDA(cudaMemcpy(shard[5].ws.sh_tmp_dsa, stale, sizeof(stale), cudaMemcpyHostToDevice));
            kimi_comm_v5_sim_inject_error(mesh, 5, COMM_V5_ERR_IBV_WC);
            THRESHOLD_REQUIRE(run_bridge_rank(mesh, 5, false, true, false) == KIMI_FAST_ERR_RDMA);
        }
        kimi_comm_v5_sim_destroy(mesh);
        return diff;
    }

    bool verify() {
        size_t n = size_t(c.rows) * KIMI_IDX_KEEP;
        uint64_t old_pages = run_oracle(false);
        auto pos = t10_d2h(out_pos.ptr, n);
        auto scores = t10_d2h(out_scores.ptr, n);
        CHECK_CUDA(cudaMemset(out_pos.ptr, 0xa5, n * sizeof(unsigned)));
        CHECK_CUDA(cudaMemset(out_scores.ptr, 0xa5, n * sizeof(float)));
        uint64_t new_pages = run_oracle(true);
        auto actual_pos = t10_d2h(out_pos.ptr, n);
        auto actual_scores = t10_d2h(out_scores.ptr, n);
        auto diff = t10_bytes_diff(pos.data(), actual_pos.data(), n * sizeof(unsigned)) +
                    t10_bytes_diff(scores.data(), actual_scores.data(), n * sizeof(float));
        float old_ms, new_ms;
        diff += verify_bridge(pos, old_ms, new_ms);
        bool ok = !diff && new_pages <= old_pages;
        if (c.pattern == ThresholdShape::clustered && c.start > KIMI_IDX_KEEP)
            ok = ok && new_pages < old_pages && width < KIMI_IDX_KEEP;
        if (c.pattern == ThresholdShape::tied) {
            ok = ok && width == KIMI_IDX_KEEP;
            for (unsigned r = 0; r < c.rows; ++r) {
                for (unsigned k = 0; k < KIMI_IDX_KEEP; ++k) {
                    unsigned expected = k <= c.start + r ? k : 0xffffffffu;
                    ok = ok && actual_pos[size_t(r) * KIMI_IDX_KEEP + k] == expected;
                }
            }
        }
        printf("[24] M=%u L=%u start=%u local_ms=%.3f global_ms=%.3f scored_pages=%llu/%llu "
               "wire_k=%u diff_bytes=%llu %s\n", c.rows, c.length, c.start, old_ms, new_ms,
               (unsigned long long)old_pages, (unsigned long long)new_pages, width,
               (unsigned long long)diff, ok ? "PASS" : "FAIL");
        return ok;
    }
};

static bool test_global_threshold() {
    // Includes an underfilled causal prefix, partial final pages and query blocks,
    // a threshold tie across shards, loose upper bounds and multiple score waves.
    const ThresholdShape cases[] = {
        {1, 65537, 127, ThresholdShape::tied},
        {65, 65537, 65472, ThresholdShape::tied},
        {64, 1048576, 1048512, ThresholdShape::clustered},
        {257, 131099, 130842, ThresholdShape::loose},
        {512, 65543, 65031, ThresholdShape::clustered},
        {1024, 131073, 130049, ThresholdShape::clustered},
    };
    bool ok = true;
    for (auto c : cases) ok = ThresholdReplay(c).verify() && ok;
    return ok;
}
#endif

#if KIMI_PREFILL_DSA_THRESH
#include "test_dsa_dispatch.cuh"
#endif

}  // namespace


int main(int argc, char** argv) {
#if KIMI_PREFILL_DSA_THRESH
    if (argc == 2 && std::string(argv[1]) == "26") {
        if (setenv("CUDA_MODULE_LOADING", "EAGER", 1) || setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 1)) return 1;
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        return test_dsa_dispatch() ? 0 : 1;
    }
#endif
    // `test_prefill_v7 24` runs the weight-free DSA global threshold replay (KIMI_DSA_GLOBAL_THRESHOLD=1 builds).
    if (argc == 2 && std::string(argv[1]) == "--has-test-24") {
        std::puts(KIMI_DSA_GLOBAL_THRESHOLD ? "1" : "0");
        return 0;
    }
#if KIMI_DSA_GLOBAL_THRESHOLD
    if (argc == 2 && std::string(argv[1]) == "24") return test_global_threshold() ? 0 : 1;
#endif
    std::string model_dir = "/path/to/models/Kimi-K3.1-Pro-exlr8-k1p5";
    if (argc > 1) model_dir = argv[1];
    if (!prefill_selector_known(argc, argv)) {
        std::fprintf(stderr, "Unavailable prefill test selector: %s\n", argv[2]);
        return 2;
    }
#if KIMI_PREFILL_KDA_L2
    // Test 21's bridge part runs six spinning ranks on one GPU: it needs every kernel loaded before the first
    // collective (lazy loading may wait for the device while a peer spins) and a hardware queue per stream (six ranks
    // x main/side streams > the default 8 connections). Without both the first collective times out after 15 s
    // and every rank returns KIMI_FAST_ERR_RDMA (-4). Set before the first CUDA call; values given by the caller win.
    if (argc > 2 && std::strcmp(argv[2], "21") == 0) {
        setenv("CUDA_MODULE_LOADING", "EAGER", 0);
        setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0);
        std::fprintf(stderr, "[21] CUDA_MODULE_LOADING=%s CUDA_DEVICE_MAX_CONNECTIONS=%s\n",
                     std::getenv("CUDA_MODULE_LOADING"), std::getenv("CUDA_DEVICE_MAX_CONNECTIONS"));
    }
#endif

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    int max_smem = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    printf("===========================================================================\n");
    printf("prefill_v7 Live GB10 Verification Suite\n");
    printf("GPU: %s (SM %d.%d, %d SMs, max opt-in SMEM=%d B)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, max_smem);
    printf("Model: %s\n", model_dir.c_str());
    printf("===========================================================================\n");

    // `test_prefill_v7 <model_dir> 15 [layer ...]` runs only test 15; it loads its own layers (all six shards).
#if KIMI_P18_FP8
    t15_ab = argc > 2 && std::string(argv[2]) == "15ab";
#endif
    if (argc > 2 && (std::string(argv[2]) == "15" || t15_ab)) {
        std::vector<uint32_t> layers;
        for (int i = 3; i < argc; i++) {
            const unsigned long v = std::strtoul(argv[i], nullptr, 10);
            if (v < 1ul || v >= KIMI_NUM_LAYERS) {
                fprintf(stderr, "ERROR: layer %s is not a routed-MoE layer (1..%u)\n", argv[i], KIMI_NUM_LAYERS - 1u);
                return 1;
            }
            layers.push_back(uint32_t(v));
        }
        if (layers.empty()) layers = {1u, 46u, 92u};
        cudaStream_t st15 = nullptr;
        CHECK_CUDA(cudaStreamCreate(&st15));
        const bool ok15 = test_turbo_fp8_moe_v7(model_dir, layers, st15);
        CHECK_CUDA(cudaStreamDestroy(st15));
        printf("\nSUMMARY: [%s] turbo_fp8_moe=%s\n", t15_ab ? "15ab" : "15", ok15 ? "PASS" : "FAIL");
        return ok15 ? 0 : 1;
    }

    kimi::Exlr8Loader loader(model_dir, /*rank=*/0u, /*world_size=*/6u);
#if KIMI_PREFILL_KDA_L2
    if (argc > 2 && std::string(argv[2]) == "21") {
        kimi::LoadedLayer l1{};
        if (!loader.load_layer(1u, l1, false)) return 1;
        cudaStream_t stream{};
        CHECK_CUDA(cudaStreamCreate(&stream));
        const bool slabs_ok = test_kda_l2(l1, stream);
        CHECK_CUDA(cudaStreamDestroy(stream));
        l1.dense_buf.free();
        const bool ok = t21_bridge(model_dir) && slabs_ok;
        return ok ? 0 : 1;
    }
#endif
    kimi::LoadedLayer l1{}, l3{};
    printf("Loading real Layer 1 (KDA + QKV-G + o_proj + SharedK2 + MoE) & Layer 3 (MLA kv_b_bf16)...\n");
    if (!loader.load_layer(1u, l1, /*load_moe=*/true) ||
        !loader.load_layer(3u, l3, /*load_moe=*/false)) {
        fprintf(stderr, "ERROR: Failed to load real Layer 1 / Layer 3 weights from %s\n", model_dir.c_str());
        return 1;
    }

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

#if KIMI_TURBO_PREFILL_DYNK
    if (argc > 2 && std::string(argv[2]) == "16") {
        const bool ok = test_dynk(l1, stream);
        CHECK_CUDA(cudaStreamDestroy(stream));
        printf("\nSUMMARY: [16] turbo_prefill_dynk=%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
#else
    if (argc > 2 && std::string(argv[2]) == "16") {
        printf("\n[16] not built: rebuild with EXTRA_CXXFLAGS=-DKIMI_TURBO_PREFILL_DYNK=1\n");
        CHECK_CUDA(cudaStreamDestroy(stream));
        return 1;
    }
#endif
    // `test_prefill_v7 <model_dir> 10` runs only test 10.
    if (argc > 2 && std::string(argv[2]) == "10") {
        const bool ok10 = test_one_pass_ckpt_v7(l1, stream);
        CHECK_CUDA(cudaStreamDestroy(stream));
        printf("\nSUMMARY: [10] one_pass_ckpt=%s\n", ok10 ? "PASS" : "FAIL");
        return ok10 ? 0 : 1;
    }

    bool ok1 = test_dense_mxfp8_v7(l1, l3, stream);
    bool ok2 = test_kda_wy_v7(l1, stream);
    bool ok3 = test_dsa_tc_prefill_v7(stream);
    bool ok4 = test_flash_mla_unabsorbed_v7(l3, stream);
    bool ok5 = test_shared_k2_router_v7(l1, stream);
    bool ok6 = test_moe_prefill_v7(l1, stream);
    bool ok7 = test_dsa_owner_merge_v7(stream);
    bool ok8 = test_replicated_shared_router_v7(model_dir, l1, stream);
    bool ok9 = test_moe_rs_fused_v7(l1, stream);
    bool ok = ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && ok7 && ok8 && ok9;

    CHECK_CUDA(cudaStreamDestroy(stream));

    printf("\n===========================================================================\n");
    printf("SUMMARY: [1] dense_mxfp8=%s  [2] kda_wy=%s  [3] dsa_tc=%s  [4] flash_mla=%s  [5] shared_k2=%s  [6] moe=%s"
           "  [7] dsa_owner_merge=%s  [8] replicated_shared_router=%s  [9] moe_rs_fused=%s\n",
           ok1 ? "PASS" : "FAIL", ok2 ? "PASS" : "FAIL", ok3 ? "PASS" : "FAIL",
           ok4 ? "PASS" : "FAIL", ok5 ? "PASS" : "FAIL", ok6 ? "PASS" : "FAIL", ok7 ? "PASS" : "FAIL",
           ok8 ? "PASS" : "FAIL", ok9 ? "PASS" : "FAIL");
    printf("===========================================================================\n");
    return ok ? 0 : 1;
}
