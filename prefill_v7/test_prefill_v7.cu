// test_prefill_v7.cu — Live GB10 (sm_121a) Parity + Performance Benchmark Suite for prefill_v7
// Tests all 6 Wave v7+ prefill kernels against real Kimi-K3.1-Pro-exlr8-k1p5 Layer 1 & Layer 3 weights:
//   1. dense_mxfp8_v7:  Swizzled 128x256, 128x128 & L1-Direct MXFP8 Dense Prefill GEMM
//   2. kda_wy_v7:       Sub-Block Shifted-Exponent WY Tensor-Core KDA Prefill (incl. g in [-5, 0]!)
//   3. dsa_tc_prefill_v7: 64x64 BF16 TC Causal DSA + Certified Lossless B_q=64 Page Pruning (0/2048 diff!)
//   4. flash_mla_unabsorbed_v7: 256-Key L2-Tiled Unabsorbed FlashMLA vs Layer 3 CPU FP32 & Absorbed MLA
//   5. shared_k2_prefill_v7: DEV-staged 2-CTA/SM bm=64 Shared MLP + Fused 64x160 BF16 TC Router
//   6. moe_prefill_v7: Zero-Host-Sync 4xC BM=32 Fused FC1 + L2 7x5k BM=128 Down & 1-Warp Scatter
#include "dense_mxfp8_v7.cuh"
#include "kda_wy_v7.cuh"
#include "dsa_tc_prefill_v7.cuh"
#include "flash_mla_unabsorbed_v7.cuh"
#include "shared_k2_prefill_v7.cuh"
#include "moe_prefill_v7.cuh"

#include "../include/kimi_kernels.cuh"
#include "../include/kimi_loader.h"
#include "../kernels_v5/kda_mla_v5.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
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

// ============================================================================
// TEST 1: dense_mxfp8_v7 (Swizzled 128x256 & 128x128 3-Stage cp.async MXFP8)
// ============================================================================
static bool test_dense_mxfp8_v7(const kimi::LoadedLayer& l1, const kimi::LoadedLayer& l3, cudaStream_t stream) {
    printf("\n===========================================================================\n");
    printf("[1/4] dense_mxfp8_v7 — Swizzled 128x256 & 128x128 3-Stage cp.async MXFP8\n");
    printf("===========================================================================\n");

    struct Shape {
        const char* name;
        const uint8_t* w_l1;
        const uint8_t* ws_rm;
        uint32_t N;
        uint32_t K;
    };
    Shape shapes[2] = {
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

    // 1b. Zero-Repack L1-Direct Bit-Exact (bitdiff == 0) Parity:
    //     Fused QKV-G (M=128 & M=320) + Non-128-Aligned / Small-K Edge Shapes!
    {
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
        Shape edge_shapes[7] = {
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
    }

    // 1c. Multi-Segment Swizzled Repacked MXFP8 GEMM (0-ULP Bit-Exact vs Standalone + Timing!)
    {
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
    }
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

    // 2b. Full End-to-End Real Layer 1 KDA Parity & Timing vs kernels_v5/kda_mla_v5.cu at M=1024, 3072, 4224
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

    // 4a-ter. Lossless active_key_mask 256-Key CTA-Skip & 64-Key Sub-Step Skip (KIMI_PF_MLA_MASK_SKIP 0 vs 1):
    //         Verifies EXACT max_abs == 0.0f & bitdiff == 0 across out_bf16, out_q, out_s on:
    //         - all-zero first tile (is_first && !is_last scratch zero-init)
    //         - all-zero middle tile (!is_first && !is_last CTA early-exit)
    //         - all-zero last tile (!is_first && is_last finalization)
    //         - all-zero entire query block (canonical zero)
    //         - partial 64-key steps, partial tail tile (nk=3), and partial tail query block (nq=19)!
    {
        struct EnvGuardMla {
            const char* name;
            bool had;
            std::string val;
            EnvGuardMla(const char* n) : name(n), had(false) {
                const char* p = std::getenv(n);
                if (p) { had = true; val = p; }
            }
            ~EnvGuardMla() {
                if (had) setenv(name, val.c_str(), 1);
                else     unsetenv(name);
            }
        };
        EnvGuardMla g_ms("KIMI_PF_MLA_MASK_SKIP");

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

        // Run mask_skip=0 with poisoned scratch & outputs
        setenv("KIMI_PF_MLA_MASK_SKIP", "0", 1);
        CHECK_CUDA(cudaMemset(sc.d_o_acc, 0x7F, size_t(sc.max_hgrp) * M * 128u * 4u));
        CHECK_CUDA(cudaMemset(sc.d_m_row, 0x7F, size_t(sc.max_hgrp) * M * 4u));
        CHECK_CUDA(cudaMemset(sc.d_l_row, 0x7F, size_t(sc.max_hgrp) * M * 4u));
        CHECK_CUDA(cudaMemset(dout0, 0x7F, size_t(M) * 2048u * 2u));
        CHECK_CUDA(cudaMemset(dq0,   0x7F, size_t(M) * 2048u));
        CHECK_CUDA(cudaMemset(ds0,   0x7F, size_t(M) * 64u));
        bool ok_s0 = kimi_v7::launch_flash_mla_unabsorbed_v7(
            dqb, dkv, d_kvb, dg, dak, U, q_start, M, L, dout0, dq0, ds0, sc, stream, dmask);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Run mask_skip=1 with differently poisoned scratch & outputs
        setenv("KIMI_PF_MLA_MASK_SKIP", "1", 1);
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
        printf("  [L3 MLA MASK_SKIP 0 vs 1 (M=%u, U=%u)] ok=(%d,%d) max_abs=%.1e bitdiff(bf16=%llu, q8=%llu, s8=%llu) empty_nz=%llu (EXACT 0!)\n",
               M, U, ok_s0 ? 1 : 0, ok_s1 ? 1 : 0, es_skip.max_abs,
               (unsigned long long)bd_bf16, (unsigned long long)bd_q8, (unsigned long long)bd_s8,
               (unsigned long long)empty_nz);
        if (!ok_s0 || !ok_s1 || es_skip.nonfin != 0ull || es_skip.max_abs != 0.0 ||
            bd_bf16 != 0ull || bd_q8 != 0ull || bd_s8 != 0ull || empty_nz != 0ull) {
            fprintf(stderr, "  [FAIL] FlashMLA KIMI_PF_MLA_MASK_SKIP bit-exact parity failed!\n");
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

    // Cross-Variant Parity & Bit-Exact Determinism Verification (FC1_L2_SHARE + Opt-in MODE=3 Q14.17 vs Default MODE=0)
    {
        struct EnvGuard {
            const char* name;
            bool had;
            std::string val;
            EnvGuard(const char* n) : name(n), had(false) {
                const char* p = std::getenv(n);
                if (p) { had = true; val = p; }
            }
            ~EnvGuard() {
                if (had) setenv(name, val.c_str(), 1);
                else     unsetenv(name);
            }
        };
        EnvGuard g_sm("KIMI_PF_MOE_SCATTER_MODE");
        EnvGuard g_l2("KIMI_PF_MOE_FC1_L2_SHARE");
        EnvGuard g_bm("KIMI_PF_MOE_FC1_BM");
        EnvGuard g_80("KIMI_PF_MOE_FC1_BM80");
        EnvGuard g_2x("KIMI_PF_MOE_DOWN_2XOB");
        EnvGuard g_sb("KIMI_PF_MOE_DOWN_SMEM_BTAB");
        EnvGuard g_os("KIMI_PF_MOE_DOWN_OB_STEP");

        const uint32_t M_chk = 2048u;
        std::vector<uint32_t> ht(size_t(M_chk) * KIMI_TOP_K);
        std::vector<float> hg(size_t(M_chk) * KIMI_TOP_K);
        for (uint32_t r = 0; r < M_chk; r++) {
            for (uint32_t k = 0; k < KIMI_TOP_K; k++) {
                ht[r * 16 + k] = (k < 11u) ? ((r * 13u + k * 17u) % 200u) : ((r * 37u + k * 53u) % 896u);
                hg[r * 16 + k] = 0.03f + 0.005f * float(k);
            }
        }
        CHECK_CUDA(cudaMemcpy(d_tids, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tg,   hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));

        const size_t n = size_t(M_chk) * KIMI_ROUTED_HIDDEN;
        std::vector<float> h_ref0(n), h_m0_l2(n), h_m3(n), h_alt(n);

        // Reference: MODE=0, FC1_L2_SHARE=0
        setenv("KIMI_PF_MOE_SCATTER_MODE", "0", 1);
        setenv("KIMI_PF_MOE_FC1_L2_SHARE", "0", 1);
        unsetenv("KIMI_PF_MOE_DOWN_OB_STEP");
        CHECK_CUDA(cudaMemsetAsync(d_out1, 0x7F, n * 4, stream));
        bool ok_m0 = kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out1, M_chk, sc_ext, stream, d_ext, 6500u);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(h_ref0.data(), d_out1, n * 4, cudaMemcpyDeviceToHost));

        // Default: MODE=0, FC1_L2_SHARE=1 (must be bit-exact identical to FC1_L2_SHARE=0!)
        setenv("KIMI_PF_MOE_FC1_L2_SHARE", "1", 1);
        CHECK_CUDA(cudaMemsetAsync(d_out2, 0xA5, n * 4, stream));
        bool ok_l2 = kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out2, M_chk, sc_ext, stream, d_ext, 6500u);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(h_m0_l2.data(), d_out2, n * 4, cudaMemcpyDeviceToHost));
        uint64_t d_l2 = 0ull;
        for (size_t i = 0; i < n; i++) if (memcmp(&h_ref0[i], &h_m0_l2[i], 4) != 0) d_l2++;

        // Opt-in MODE=3 (Q14.17 in-place red.global.add.s32) parity & cross-variant bitdiff
        setenv("KIMI_PF_MOE_SCATTER_MODE", "3", 1);
        setenv("KIMI_PF_MOE_FC1_L2_SHARE", "1", 1);
        unsetenv("KIMI_PF_MOE_FC1_BM");
        setenv("KIMI_PF_MOE_FC1_BM80", "1", 1);
        setenv("KIMI_PF_MOE_DOWN_2XOB", "1", 1);
        setenv("KIMI_PF_MOE_DOWN_SMEM_BTAB", "1", 1);
        CHECK_CUDA(cudaMemsetAsync(d_out1, 0xA5, n * 4, stream));
        bool ok_m3 = kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out1, M_chk, sc_ext, stream, d_ext, 6500u);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(h_m3.data(), d_out1, n * 4, cudaMemcpyDeviceToHost));
        ErrStats st_q14 = compare_f32(h_ref0.data(), h_m3.data(), n);

        auto diff_vs_m3 = [&](const char* env_k, const char* env_v) -> uint64_t {
            setenv("KIMI_PF_MOE_SCATTER_MODE", "3", 1);
            setenv("KIMI_PF_MOE_FC1_L2_SHARE", "1", 1);
            unsetenv("KIMI_PF_MOE_FC1_BM");
            setenv("KIMI_PF_MOE_FC1_BM80", "1", 1);
            setenv("KIMI_PF_MOE_DOWN_2XOB", "1", 1);
            setenv("KIMI_PF_MOE_DOWN_SMEM_BTAB", "1", 1);
            unsetenv("KIMI_PF_MOE_DOWN_OB_STEP");
            setenv(env_k, env_v, 1);
            CHECK_CUDA(cudaMemsetAsync(d_out2, 0x5A, n * 4, stream));
            bool ok_run = kimi_v7::launch_moe_prefill_v7(d_lat, d_tids, d_tg, blobs, d_out2, M_chk, sc_ext, stream, d_ext, 6500u);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            if (!ok_run) return uint64_t(-1);
            CHECK_CUDA(cudaMemcpy(h_alt.data(), d_out2, n * 4, cudaMemcpyDeviceToHost));
            uint64_t d = 0ull;
            for (size_t i = 0; i < n; i++) if (memcmp(&h_m3[i], &h_alt[i], 4) != 0) d++;
            return d;
        };
        uint64_t d3_2cta = diff_vs_m3("KIMI_PF_MOE_DOWN_SMEM_BTAB", "0");
        uint64_t d3_ob28 = diff_vs_m3("KIMI_PF_MOE_DOWN_OB_STEP", "28");
        uint64_t d3_nol2 = diff_vs_m3("KIMI_PF_MOE_FC1_L2_SHARE", "0");
        uint64_t d3_bm40 = diff_vs_m3("KIMI_PF_MOE_FC1_BM80", "0");
        uint64_t d3_1xob = diff_vs_m3("KIMI_PF_MOE_DOWN_2XOB", "0");
        printf("  [FC1_L2_SHARE M=%u] ok=%d bitdiff=%llu | [Q14.17 opt-in] ok=%d rel_L2=%.3e max_abs=%.3e nonfin=%llu "
               "bitdiff(2cta=%llu, ob28=%llu, no_fc1_l2=%llu, bm40_vs_bm80=%llu, 1xob_vs_2xob=%llu)\n",
               M_chk, (ok_m0 && ok_l2) ? 1 : 0, (unsigned long long)d_l2,
               ok_m3 ? 1 : 0, st_q14.rel_l2, st_q14.max_abs, (unsigned long long)st_q14.nonfin,
               (unsigned long long)d3_2cta, (unsigned long long)d3_ob28, (unsigned long long)d3_nol2,
               (unsigned long long)d3_bm40, (unsigned long long)d3_1xob);
        if (!ok_m0 || !ok_l2 || d_l2 != 0ull || !ok_m3 || st_q14.nonfin != 0ull || st_q14.rel_l2 > 2e-3 ||
            d3_2cta != 0ull || d3_ob28 != 0ull || d3_nol2 != 0ull || d3_bm40 != 0ull || d3_1xob != 0ull) {
            fprintf(stderr, "  [FAIL] moe_prefill_v7 cross-variant parity / bit-exact check failed!\n");
            ok = false;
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

    sc_ext.free(); sc_std.free();
    cudaFree(d_lat); cudaFree(d_tids); cudaFree(d_tg); cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_ext);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir = "/path/to/models/Kimi-K3.1-Pro-exlr8-k1p5";
    if (argc > 1) model_dir = argv[1];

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

    kimi::Exlr8Loader loader(model_dir, /*rank=*/0u, /*world_size=*/6u);
    kimi::LoadedLayer l1{}, l3{};
    printf("Loading real Layer 1 (KDA + QKV-G + o_proj + SharedK2 + MoE) & Layer 3 (MLA kv_b_bf16)...\n");
    if (!loader.load_layer(1u, l1, /*load_moe=*/true) ||
        !loader.load_layer(3u, l3, /*load_moe=*/false)) {
        fprintf(stderr, "ERROR: Failed to load real Layer 1 / Layer 3 weights from %s\n", model_dir.c_str());
        return 1;
    }

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    bool ok1 = test_dense_mxfp8_v7(l1, l3, stream);
    bool ok2 = test_kda_wy_v7(l1, stream);
    bool ok3 = test_dsa_tc_prefill_v7(stream);
    bool ok4 = test_flash_mla_unabsorbed_v7(l3, stream);
    bool ok5 = test_shared_k2_router_v7(l1, stream);
    bool ok6 = test_moe_prefill_v7(l1, stream);

    CHECK_CUDA(cudaStreamDestroy(stream));

    printf("\n===========================================================================\n");
    printf("SUMMARY: [1] dense_mxfp8=%s  [2] kda_wy=%s  [3] dsa_tc=%s  [4] flash_mla=%s  [5] shared_k2=%s  [6] moe=%s\n",
           ok1 ? "PASS" : "FAIL", ok2 ? "PASS" : "FAIL", ok3 ? "PASS" : "FAIL",
           ok4 ? "PASS" : "FAIL", ok5 ? "PASS" : "FAIL", ok6 ? "PASS" : "FAIL");
    printf("===========================================================================\n");
    return (ok1 && ok2 && ok3 && ok4 && ok5 && ok6) ? 0 : 1;
}
