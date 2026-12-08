// test_kernels_v5.cu — Full Live GB10 Parity & Benchmark Suite for kernels_v5
// Tests active sm_121a kernels on REAL Kimi-K3.1-Pro-exlr8-k1p5 weights:
//   [1] kda_mla_v5:   Register-resident chronological KDA prefill (0 ULP) + Coalesced W_uv MLA (0 ULP)
//   [2] moe_prefill_full: Complete bm=64 k1p5 MoE prefill (hot-expert >64 overflow, CPU/decode parity, M=1024/3072)
#include "kda_mla_v5.cuh"
#include "moe_prefill_full.cuh"

#include "../include/kimi_fast.h"
#include "../include/kimi_kernels.cuh"
#include "../include/kimi_loader.h"
#include "../include/kimi_ptx.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace kimi;
using namespace kimi_v5;

#define CK(call) do {                                                                 \
    cudaError_t _e = (call);                                                          \
    if (_e != cudaSuccess) {                                                          \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1);                                                                 \
    }                                                                                 \
} while (0)

struct GpuTimer {
    cudaEvent_t a, b;
    GpuTimer() { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    ~GpuTimer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    void start(cudaStream_t s = 0) { CK(cudaEventRecord(a, s)); }
    float stop_ms(cudaStream_t s = 0) {
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
};

static double rel_l2(const float* a, const float* b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * double(b[i]);
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

// ============================================================================
// Independent CPU Reference for BOOK_PMUL1X_F16 Trellis k1p5 Expert
// ============================================================================
static void cpu_wht128(float* v) {
    for (int step = 1; step < 128; step <<= 1) {
        for (int i = 0; i < 128; i += 2 * step) {
            for (int j = 0; j < step; j++) {
                float a = v[i + j], b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; i++) v[i] *= INV_SQRT128;
}

static void cpu_decode_pmul1x_f16_pair(uint32_t w, float& out0, float& out1) {
    uint32_t x1 = (w * PMUL1X_1) & 0xFFFFFFFFu;
    uint32_t x2 = (w * PMUL1X_2) & 0xFFFFFFFFu;
    uint32_t s0 = ((x1 >> 0) & 0xFFu) + ((x1 >> 8) & 0xFFu) + ((x2 >> 16) & 0xFFu) + ((x2 >> 24) & 0xFFu);
    uint32_t s1 = ((x1 >> 16) & 0xFFu) + ((x1 >> 24) & 0xFFu) + ((x2 >> 0) & 0xFFu) + ((x2 >> 8) & 0xFFu);
    out0 = float(int(s0) - 510) * MUL1_SCALE;
    out1 = float(int(s1) - 510) * MUL1_SCALE;
}

static void cpu_trellis_k1p5_block(const uint8_t* blk, const float x128[128], float y128[128]) {
    constexpr uint32_t K2 = 3u, TW = 12u, ring = 384u, words = 12u;
    for (uint32_t u = 0; u < 8; u++) {
        for (uint32_t j = 0; j < 8; j++) {
            const uint32_t* tw = reinterpret_cast<const uint32_t*>(blk + (u * 8u + j) * TW * 4u);
            for (uint32_t lane = 0; lane < 32; lane++) {
                uint32_t b0 = (K2 * (4u * lane + 1u) + ring - 20u) % ring;
                uint32_t i0 = b0 >> 5u;
                uint32_t i1 = (i0 + 1u) % words;
                uint32_t sh = b0 & 31u;
                uint64_t comb = (uint64_t(tw[i0]) << 32u) | uint64_t(tw[i1]);
                uint64_t shf = comb << sh;
                uint32_t hi = uint32_t(shf >> 32u);
                uint32_t lo = uint32_t(shf & 0xFFFFFFFFu);
                auto get20 = [&](uint32_t n) -> uint32_t {
                    if (n <= 12u) return (hi >> (12u - n)) & 0xFFFFFu;
                    return uint32_t((((uint64_t(hi) << 32u) | lo) << n) >> 44u) & 0xFFFFFu;
                };
                float p[4][2];
                cpu_decode_pmul1x_f16_pair(get20(0u), p[0][0], p[0][1]);
                cpu_decode_pmul1x_f16_pair(get20(3u), p[2][0], p[2][1]);
                cpu_decode_pmul1x_f16_pair(get20(6u), p[1][0], p[1][1]);
                cpu_decode_pmul1x_f16_pair(get20(9u), p[3][0], p[3][1]);
                uint32_t row0 = j * 16u + (lane >> 2u);
                uint32_t row1 = row0 + 8u;
                uint32_t col0 = u * 16u + (lane & 3u) * 2u;
                uint32_t col1 = col0 + 8u;
                y128[row0] += p[0][0] * x128[col0] + p[0][1] * x128[col0 + 1u]
                            + p[2][0] * x128[col1] + p[2][1] * x128[col1 + 1u];
                y128[row1] += p[1][0] * x128[col0] + p[1][1] * x128[col0 + 1u]
                            + p[3][0] * x128[col1] + p[3][1] * x128[col1 + 1u];
            }
        }
    }
}

static void cpu_trellis_k1p5_matvec(const uint8_t* codes, const __half* su, const __half* sv,
                                    uint32_t N, uint32_t K, const float* x, float* y) {
    uint32_t nblk = N / 128u, kblk = K / 128u;
    std::vector<float> xr(K);
    for (uint32_t kb = 0; kb < kblk; kb++) {
        for (uint32_t i = 0; i < 128; i++) xr[kb * 128 + i] = x[kb * 128 + i] * __half2float(su[kb * 128 + i]);
        cpu_wht128(&xr[kb * 128]);
    }
    for (uint32_t ob = 0; ob < nblk; ob++) {
        float acc[128] = {};
        for (uint32_t kb = 0; kb < kblk; kb++) {
            cpu_trellis_k1p5_block(codes + (uint64_t(ob) * kblk + kb) * 3072u, &xr[kb * 128], acc);
        }
        cpu_wht128(acc);
        for (uint32_t i = 0; i < 128; i++) y[ob * 128 + i] = acc[i] * __half2float(sv[ob * 128 + i]);
    }
}

static float cpu_situ(float gate, float up) {
    float half = (KIMI_SITU_BETA * std::tanh(gate * (1.0f / KIMI_SITU_BETA))) * 0.5f;
    float g = half + half * std::tanh(0.5f * gate);
    float u = KIMI_SITU_LIN_BETA * std::tanh(up * (1.0f / KIMI_SITU_LIN_BETA));
    return g * u;
}

// ============================================================================
// TEST 2: kda_mla_v5 (Chronological KDA Prefill + Coalesced W_uv MLA — 0 ULP!)
// ============================================================================
static void test_kda_mla_v5(const LoadedLayer& l1, const LoadedLayer& l3) {
    printf("\n==================== [2] KDA_MLA_V5 (Chronological KDA + Coalesced W_uv) ====================\n");
    std::mt19937 rng(0xCAFEBABEu);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // --- Part A: Chronological KDA Prefill vs Sequential Token-by-Token Decode ---
    constexpr uint32_t M_PAR = 515u;  // Crosses BOTH KDA_T_BLK=4 AND KDA_PF_MAX_SUB=512 rollover!
    constexpr uint32_t M_MAX = 3072u;
    std::vector<__nv_bfloat16> h_q(M_MAX * KIMI_KDA_OUT_TP6), h_k(M_MAX * KIMI_KDA_OUT_TP6),
                               h_v(M_MAX * KIMI_KDA_OUT_TP6), h_g(M_MAX * KIMI_KDA_OUT_TP6),
                               h_fb(M_MAX * KIMI_KDA_OUT_TP6), h_b(M_MAX * KIMI_HEADS_TP6);
    std::vector<__nv_bfloat16> h_chq(3 * KIMI_KDA_OUT_TP6), h_chk(3 * KIMI_KDA_OUT_TP6), h_chv(3 * KIMI_KDA_OUT_TP6);
    std::vector<float> h_st0(KIMI_HEADS_TP6 * 16384u);
    for (auto& v : h_q)   v = __float2bfloat16_rn(nd(rng));
    for (auto& v : h_k)   v = __float2bfloat16_rn(nd(rng));
    for (auto& v : h_v)   v = __float2bfloat16_rn(nd(rng));
    for (auto& v : h_g)   v = __float2bfloat16_rn(nd(rng));
    for (auto& v : h_fb)  v = __float2bfloat16_rn(nd(rng));
    for (auto& v : h_b)   v = __float2bfloat16_rn(nd(rng));
    for (auto& v : h_chq) v = __float2bfloat16_rn(nd(rng));
    for (auto& v : h_chk) v = __float2bfloat16_rn(nd(rng));
    for (auto& v : h_chv) v = __float2bfloat16_rn(nd(rng));
    for (auto& v : h_st0) v = nd(rng) * 0.2f;

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_g, *d_fb, *d_b;
    __nv_bfloat16 *d_chq_ref, *d_chk_ref, *d_chv_ref, *d_chq_v5, *d_chk_v5, *d_chv_v5;
    __nv_bfloat16 *d_ob_ref, *d_ob_v5;
    uint8_t *d_oq_ref, *d_os_ref, *d_oq_v5, *d_os_v5;
    float *d_st_ref, *d_st_v5;

    auto alloc_up = [](auto** p, const auto& vec) {
        size_t bytes = vec.size() * sizeof(vec[0]);
        CK(cudaMalloc(p, bytes));
        CK(cudaMemcpy(*p, vec.data(), bytes, cudaMemcpyHostToDevice));
    };
    alloc_up(&d_q, h_q); alloc_up(&d_k, h_k); alloc_up(&d_v, h_v);
    alloc_up(&d_g, h_g); alloc_up(&d_fb, h_fb); alloc_up(&d_b, h_b);
    alloc_up(&d_chq_ref, h_chq); alloc_up(&d_chk_ref, h_chk); alloc_up(&d_chv_ref, h_chv);
    alloc_up(&d_chq_v5,  h_chq); alloc_up(&d_chk_v5,  h_chk); alloc_up(&d_chv_v5,  h_chv);
    alloc_up(&d_st_ref, h_st0); alloc_up(&d_st_v5, h_st0);

    CK(cudaMalloc(&d_ob_ref, M_MAX * KIMI_KDA_OUT_TP6 * 2));
    CK(cudaMalloc(&d_ob_v5,  M_MAX * KIMI_KDA_OUT_TP6 * 2));
    CK(cudaMalloc(&d_oq_ref, M_MAX * KIMI_KDA_OUT_TP6));
    CK(cudaMalloc(&d_os_ref, M_MAX * 64));
    CK(cudaMalloc(&d_oq_v5,  M_MAX * KIMI_KDA_OUT_TP6));
    CK(cudaMalloc(&d_os_v5,  M_MAX * 64));

    KdaPrefillScratch kda_sc;
    if (!kda_sc.alloc()) { fprintf(stderr, "KdaPrefillScratch alloc failed\n"); std::exit(1); }

    // Reference: sequential token-by-token kimi_kda_fused_decode_kernel (M=1 in-place)
    for (uint32_t r = 0; r < M_PAR; r++) {
        uint64_t off = uint64_t(r) * KIMI_KDA_OUT_TP6;
        launch_kda_fused_decode(
            d_q + off, d_k + off, d_v + off, d_g + off, d_fb + off, d_b + r * KIMI_HEADS_TP6,
            l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
            d_chq_ref, d_chk_ref, d_chv_ref, d_st_ref, nullptr,
            d_ob_ref + off, d_oq_ref + off, d_os_ref + r * 64u,
            nullptr, 1u, 0, nullptr);
    }
    // V5 Chronological KDA Prefill
    launch_kda_prefill_chronological(
        d_q, d_k, d_v, d_g, d_fb, d_b,
        l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
        d_chq_v5, d_chk_v5, d_chv_v5, d_st_v5,
        d_ob_v5, d_oq_v5, d_os_v5, M_PAR, kda_sc, 0);
    CK(cudaDeviceSynchronize());

    auto count_byte_diff = [](const void* d_a, const void* d_b, size_t bytes) -> size_t {
        std::vector<uint8_t> a(bytes), b(bytes);
        CK(cudaMemcpy(a.data(), d_a, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), d_b, bytes, cudaMemcpyDeviceToHost));
        size_t diff = 0;
        for (size_t i = 0; i < bytes; i++) if (a[i] != b[i]) diff++;
        return diff;
    };
    size_t st_diff  = count_byte_diff(d_st_ref, d_st_v5, h_st0.size() * 4);
    size_t ob_diff  = count_byte_diff(d_ob_ref, d_ob_v5, M_PAR * KIMI_KDA_OUT_TP6 * 2);
    size_t oq_diff  = count_byte_diff(d_oq_ref, d_oq_v5, M_PAR * KIMI_KDA_OUT_TP6);
    size_t os_diff  = count_byte_diff(d_os_ref, d_os_v5, M_PAR * 64);
    size_t chq_diff = count_byte_diff(d_chq_ref, d_chq_v5, 3 * KIMI_KDA_OUT_TP6 * 2);
    size_t chk_diff = count_byte_diff(d_chk_ref, d_chk_v5, 3 * KIMI_KDA_OUT_TP6 * 2);
    size_t chv_diff = count_byte_diff(d_chv_ref, d_chv_v5, 3 * KIMI_KDA_OUT_TP6 * 2);
    size_t ch_diff  = chq_diff + chk_diff + chv_diff;
    printf("  KDA Prefill PARITY (M=%u crossing 512 rollover on REAL Layer 1 KDA weights) vs sequential decode:\n", M_PAR);
    printf("    state_byte_diffs=%zu | out_bf16_diffs=%zu | out_fp8_diffs=%zu | scales_diffs=%zu | conv_hist_qkv_diffs=%zu\n",
           st_diff, ob_diff, oq_diff, os_diff, ch_diff);
    if (st_diff || ob_diff || oq_diff || os_diff || ch_diff) {
        fprintf(stderr, "FAIL: KDA chronological prefill is not bitwise identical!\n");
        std::exit(1);
    }

    // Benchmark KDA Prefill vs sequential decode at M = 128, 1024, 3072
    GpuTimer tm;
    for (uint32_t M : { 128u, 1024u, 3072u }) {
        int iters = (M <= 128u) ? 20 : 5;
        // Baseline: sequential decode loop (M=1 in-place, same as kimi_engine.cu prefill)
        launch_kda_fused_decode(d_q, d_k, d_v, d_g, d_fb, d_b,
            l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
            d_chq_ref, d_chk_ref, d_chv_ref, d_st_ref, nullptr,
            d_ob_ref, d_oq_ref, d_os_ref, nullptr, 1u, 0, nullptr);
        CK(cudaDeviceSynchronize());
        tm.start();
        for (uint32_t r = 0; r < M; r++) {
            uint64_t off = uint64_t(r) * KIMI_KDA_OUT_TP6;
            launch_kda_fused_decode(
                d_q + off, d_k + off, d_v + off, d_g + off, d_fb + off, d_b + r * KIMI_HEADS_TP6,
                l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
                d_chq_ref, d_chk_ref, d_chv_ref, d_st_ref, nullptr,
                d_ob_ref + off, d_oq_ref + off, d_os_ref + r * 64u, nullptr, 1u, 0, nullptr);
        }
        float seq_ms = tm.stop_ms();

        launch_kda_prefill_chronological(
            d_q, d_k, d_v, d_g, d_fb, d_b,
            l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
            d_chq_v5, d_chk_v5, d_chv_v5, d_st_v5,
            d_ob_v5, d_oq_v5, d_os_v5, M, kda_sc, 0);
        CK(cudaDeviceSynchronize());
        tm.start();
        for (int it = 0; it < iters; it++) {
            launch_kda_prefill_chronological(
                d_q, d_k, d_v, d_g, d_fb, d_b,
                l1.conv_q, l1.conv_k, l1.conv_v, l1.dt_bias, l1.a_log, l1.o_norm,
                d_chq_v5, d_chk_v5, d_chv_v5, d_st_v5,
                d_ob_v5, d_oq_v5, d_os_v5, M, kda_sc, 0);
        }
        float v5_ms = tm.stop_ms() / iters;
        printf("  KDA BENCH M=%4u: seq_decode=%7.3f ms | v5_reg_chronological=%6.3f ms (%.2fx speedup, scratch=%.1f MiB)\n",
               M, seq_ms, v5_ms, seq_ms / v5_ms, double(KdaPrefillScratch::total_bytes()) / (1024.0 * 1024.0));
    }

    // --- Part B: Coalesced W_uv MLA (Decode M=1..16 + Prefill M=1024, 3072) ---
    __nv_bfloat162* d_wuv_packed = nullptr;
    CK(cudaMalloc(&d_wuv_packed, KIMI_HEADS_TP6 * 256u * KIMI_HEAD_DIM * sizeof(__nv_bfloat162)));
    launch_pack_wuv_coalesced(l3.kv_b_bf16, d_wuv_packed, 0);

    std::vector<__nv_bfloat16> h_lat(M_MAX * KIMI_HEADS_TP6 * KIMI_KV_LATENT);
    for (auto& v : h_lat) v = __float2bfloat16_rn(nd(rng));
    __nv_bfloat16* d_lat = nullptr;
    alloc_up(&d_lat, h_lat);

    for (uint32_t M : { 1u, 4u, 16u, 131u, 1024u, 3072u }) {
        launch_mla_unabsorb_v_gate_quant(d_lat, l3.kv_b_bf16, d_g, d_ob_ref, d_oq_ref, d_os_ref, nullptr, M, 0);
        launch_mla_unabsorb_v_coalesced(d_lat, d_wuv_packed, d_g, d_ob_v5, d_oq_v5, d_os_v5, M, 0);
        CK(cudaDeviceSynchronize());
        size_t db = count_byte_diff(d_ob_ref, d_ob_v5, M * KIMI_KDA_OUT_TP6 * 2);
        size_t dq = count_byte_diff(d_oq_ref, d_oq_v5, M * KIMI_KDA_OUT_TP6);
        size_t ds = count_byte_diff(d_os_ref, d_os_v5, M * 64);
        if (db || dq || ds) {
            fprintf(stderr, "FAIL: Coalesced W_uv MLA parity M=%u: bf16=%zu fp8=%zu s=%zu\n", M, db, dq, ds);
            std::exit(1);
        }
        int iters = (M <= 16u) ? 200 : 30;
        tm.start();
        for (int i = 0; i < iters; i++)
            launch_mla_unabsorb_v_gate_quant(d_lat, l3.kv_b_bf16, d_g, d_ob_ref, d_oq_ref, d_os_ref, nullptr, M, 0);
        float base_us = tm.stop_ms() * 1e3f / iters;

        tm.start();
        for (int i = 0; i < iters; i++)
            launch_mla_unabsorb_v_coalesced(d_lat, d_wuv_packed, d_g, d_ob_v5, d_oq_v5, d_os_v5, M, 0);
        float v5_us = tm.stop_ms() * 1e3f / iters;
        printf("  MLA W_uv M=%4u (0-ULP bit-exact): strided=%8.2f us | v5_coalesced=%7.2f us (%.2fx speedup)\n",
               M, base_us, v5_us, base_us / v5_us);
    }

    kda_sc.free();
    CK(cudaFree(d_q)); CK(cudaFree(d_k)); CK(cudaFree(d_v)); CK(cudaFree(d_g)); CK(cudaFree(d_fb)); CK(cudaFree(d_b));
    CK(cudaFree(d_chq_ref)); CK(cudaFree(d_chk_ref)); CK(cudaFree(d_chv_ref));
    CK(cudaFree(d_chq_v5));  CK(cudaFree(d_chk_v5));  CK(cudaFree(d_chv_v5));
    CK(cudaFree(d_st_ref));  CK(cudaFree(d_st_v5));
    CK(cudaFree(d_ob_ref));  CK(cudaFree(d_ob_v5));
    CK(cudaFree(d_oq_ref));  CK(cudaFree(d_os_ref));  CK(cudaFree(d_oq_v5)); CK(cudaFree(d_os_v5));
    CK(cudaFree(d_wuv_packed)); CK(cudaFree(d_lat));
}

// ============================================================================
// TEST 3: moe_prefill_full (Complete bm=64 k1p5 Pipeline on REAL Layer 1 Experts!)
// ============================================================================
static void test_moe_prefill_full(const LoadedLayer& l1) {
    printf("\n==================== [3] MOE_PREFILL_FULL (Complete bm=64 k1p5) ====================\n");
    printf("  Bounded scratch footprint: %.2f MiB (MOE_PF_BATCH_TILES=%u, max M=%u)\n",
           double(MoePrefillScratch::total_bytes()) / (1024.0 * 1024.0), MOE_PF_BATCH_TILES, MOE_PF_MAX_M);

    MoePrefillScratch sc;
    if (!sc.alloc()) { fprintf(stderr, "MoePrefillScratch alloc failed\n"); std::exit(1); }

    std::mt19937 rng(0x55AA1234u);
    std::normal_distribution<float> nd(0.0f, 0.3f);

    // --- Test 3A: Exact Parity vs Independent CPU Reference on REAL Layer 1 Experts! ---
    // Includes HOT-EXPERT OVERFLOW: M=135 where Expert #7 is hit by ALL 135 tokens (tiles: 64+64+7!)
    // plus varied experts across slots 0..15!
    constexpr uint32_t M_PAR = 135u;
    std::vector<__nv_bfloat16> h_x(M_PAR * KIMI_ROUTED_HIDDEN);
    for (auto& v : h_x) v = __float2bfloat16_rn(nd(rng));

    std::vector<uint32_t> h_ids(M_PAR * KIMI_TOP_K);
    std::vector<float>    h_gates(M_PAR * KIMI_TOP_K);
    for (uint32_t r = 0; r < M_PAR; r++) {
        // Slot 0 ALWAYS hits Expert #7 (135 rows -> 3 tiles: 64, 64, 7 -> stresses hot-expert overflow!)
        h_ids[r * 16 + 0] = 7u;
        h_gates[r * 16 + 0] = 0.25f;
        for (uint32_t k = 1; k < KIMI_TOP_K; k++) {
            h_ids[r * 16 + k] = (r * 37u + k * 53u + 11u) % KIMI_EXPERTS;
            if (h_ids[r * 16 + k] == 7u) h_ids[r * 16 + k] = 8u;
            h_gates[r * 16 + k] = 0.05f;
        }
    }

    __nv_bfloat16* d_x = nullptr;
    uint32_t* d_ids = nullptr;
    float *d_gates = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
    CK(cudaMalloc(&d_x, M_PAR * KIMI_ROUTED_HIDDEN * 2));
    CK(cudaMalloc(&d_ids, M_PAR * KIMI_TOP_K * 4));
    CK(cudaMalloc(&d_gates, M_PAR * KIMI_TOP_K * 4));
    CK(cudaMalloc(&d_out1, M_PAR * KIMI_ROUTED_HIDDEN * 4));
    CK(cudaMalloc(&d_out2, M_PAR * KIMI_ROUTED_HIDDEN * 4));
    CK(cudaMemcpy(d_x, h_x.data(), M_PAR * KIMI_ROUTED_HIDDEN * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, h_ids.data(), M_PAR * KIMI_TOP_K * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gates, h_gates.data(), M_PAR * KIMI_TOP_K * 4, cudaMemcpyHostToDevice));

    uint32_t nt1 = 0, nt2 = 0;
    const uint8_t* moe_blobs = reinterpret_cast<const uint8_t*>(l1.moe_tp6_buf.ptr);
    if (!launch_moe_prefill_full(d_x, d_ids, d_gates, moe_blobs, d_out1, M_PAR, sc, 0, &nt1) ||
        !launch_moe_prefill_full(d_x, d_ids, d_gates, moe_blobs, d_out2, M_PAR, sc, 0, &nt2)) {
        fprintf(stderr, "launch_moe_prefill_full failed!\n");
        std::exit(1);
    }
    CK(cudaDeviceSynchronize());

    std::vector<float> g_out1(M_PAR * KIMI_ROUTED_HIDDEN), g_out2(M_PAR * KIMI_ROUTED_HIDDEN);
    CK(cudaMemcpy(g_out1.data(), d_out1, g_out1.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_out2.data(), d_out2, g_out2.size() * 4, cudaMemcpyDeviceToHost));

    // Check 100% bit-reproducibility AND finiteness across repeated runs!
    size_t det_diff = 0, nonfinite_moe = 0;
    for (size_t i = 0; i < g_out1.size(); i++) {
        if (!std::isfinite(g_out1[i]) || !std::isfinite(g_out2[i])) nonfinite_moe++;
        uint32_t a, b; std::memcpy(&a, &g_out1[i], 4); std::memcpy(&b, &g_out2[i], 4);
        if (a != b) det_diff++;
    }

    // Check independent CPU reference on 4 tokens spanning ALL 3 overflow tiles of Expert #7:
    //   tok 0 (tile 0), tok 63 (end of tile 0), tok 64 (tile 1), tok 134 (tile 2 partial tail!)
    double max_rel = 0.0;
    for (uint32_t tok : { 0u, 63u, 64u, 134u }) {
        std::vector<float> xf(KIMI_ROUTED_HIDDEN);
        for (uint32_t i = 0; i < KIMI_ROUTED_HIDDEN; i++) xf[i] = __bfloat162float(h_x[tok * KIMI_ROUTED_HIDDEN + i]);
        std::vector<float> ref_y(KIMI_ROUTED_HIDDEN, 0.0f);
        std::vector<float> g_tmp(KIMI_FFN_TP6), u_tmp(KIMI_FFN_TP6), mid(KIMI_FFN_TP6), dn(KIMI_ROUTED_HIDDEN);
        for (uint32_t k = 0; k < KIMI_TOP_K; k++) {
            uint32_t eid = h_ids[tok * 16 + k];
            float gw = h_gates[tok * 16 + k];
            const uint8_t* blob = moe_blobs + uint64_t(eid) * KIMI_EXPERT_STRIDE_BYTES;
            const __half* sc_f16 = reinterpret_cast<const __half*>(blob + 3u * KIMI_EXPERT_CODES_BYTES);
            cpu_trellis_k1p5_matvec(blob + 0u, sc_f16 + 0u, sc_f16 + 3584u, KIMI_FFN_TP6, KIMI_ROUTED_HIDDEN, xf.data(), g_tmp.data());
            cpu_trellis_k1p5_matvec(blob + KIMI_EXPERT_CODES_BYTES, sc_f16 + 4096u, sc_f16 + 7680u, KIMI_FFN_TP6, KIMI_ROUTED_HIDDEN, xf.data(), u_tmp.data());
            for (uint32_t i = 0; i < KIMI_FFN_TP6; i++) mid[i] = cpu_situ(g_tmp[i], u_tmp[i]);
            cpu_trellis_k1p5_matvec(blob + 2u * KIMI_EXPERT_CODES_BYTES, sc_f16 + 8192u, sc_f16 + 8704u, KIMI_ROUTED_HIDDEN, KIMI_FFN_TP6, mid.data(), dn.data());
            for (uint32_t i = 0; i < KIMI_ROUTED_HIDDEN; i++) ref_y[i] += dn[i] * gw;
        }
        double rl2 = rel_l2(&g_out1[tok * KIMI_ROUTED_HIDDEN], ref_y.data(), KIMI_ROUTED_HIDDEN);
        max_rel = std::max(max_rel, rl2);
        printf("  PARITY tok=%3u (tiles=%u, hot-expert #7 overflow): rel_l2=%.2e\n", tok, nt1, rl2);
    }
    printf("  DETERMINISM (run1 vs run2 bit diffs across %zu floats): %zu (nonfinite=%zu)\n",
           g_out1.size(), det_diff, nonfinite_moe);
    if (det_diff != 0 || nonfinite_moe != 0 || !std::isfinite(max_rel) || max_rel > 2e-3) {
        fprintf(stderr, "FAIL: moe_prefill_full parity/determinism failed! max_rel=%.2e det=%zu nonfin=%zu\n",
                max_rel, det_diff, nonfinite_moe);
        std::exit(1);
    }

    // Also compare vs existing decode MoE kernels at M = 16!
    {
        constexpr uint32_t M_DEC = 16u;
        ActiveExpertGroup* d_grps = nullptr;
        uint32_t* d_ng = nullptr;
        uint32_t* d_down_btab = nullptr;
        float* d_dec_out = nullptr;
        CK(cudaMalloc(&d_grps, 256u * sizeof(ActiveExpertGroup)));
        CK(cudaMalloc(&d_ng, sizeof(uint32_t)));
        CK(cudaMalloc(&d_down_btab, 256u * 4u * 512u * sizeof(uint32_t)));
        CK(cudaMalloc(&d_dec_out, M_DEC * KIMI_ROUTED_HIDDEN * sizeof(float)));
        CK(cudaMemset(d_dec_out, 0, M_DEC * KIMI_ROUTED_HIDDEN * sizeof(float)));

        launch_moe_group_dispatch(d_ids, d_gates, d_grps, d_ng, nullptr, M_DEC, 0);
        launch_moe_tp6_k1p5_fc1_fused(d_x, moe_blobs, d_grps, d_ng, 256u, d_down_btab, 0);
        launch_moe_tp6_k1p5_down_quadob(d_down_btab, moe_blobs, d_grps, d_ng, 256u, d_dec_out, 0);
        launch_moe_prefill_full(d_x, d_ids, d_gates, moe_blobs, d_out1, M_DEC, sc, 0, nullptr);
        CK(cudaDeviceSynchronize());

        std::vector<float> dec_v(M_DEC * KIMI_ROUTED_HIDDEN), pf_v(M_DEC * KIMI_ROUTED_HIDDEN);
        CK(cudaMemcpy(dec_v.data(), d_dec_out, dec_v.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pf_v.data(),  d_out1,    pf_v.size() * 4, cudaMemcpyDeviceToHost));
        double rl2 = rel_l2(pf_v.data(), dec_v.data(), pf_v.size());
        printf("  PARITY vs fused decode MoE (M=16, 16x3584): rel_l2=%.2e\n", rl2);
        if (rl2 > 1e-5) {
            fprintf(stderr, "FAIL: moe_prefill_full vs fused decode mismatch rel_l2=%.2e\n", rl2);
            std::exit(1);
        }
        CK(cudaFree(d_grps)); CK(cudaFree(d_ng)); CK(cudaFree(d_down_btab)); CK(cudaFree(d_dec_out));
    }

    CK(cudaFree(d_x)); CK(cudaFree(d_ids)); CK(cudaFree(d_gates)); CK(cudaFree(d_out1)); CK(cudaFree(d_out2));

    // --- Test 3B: Live GB10 CUDA-Event Benchmark at M = 1024 and M = 3072 ---
    constexpr uint32_t M_BENCH = 3072u;
    CK(cudaMalloc(&d_x, M_BENCH * KIMI_ROUTED_HIDDEN * 2));
    CK(cudaMalloc(&d_ids, M_BENCH * KIMI_TOP_K * 4));
    CK(cudaMalloc(&d_gates, M_BENCH * KIMI_TOP_K * 4));
    CK(cudaMalloc(&d_out1, M_BENCH * KIMI_ROUTED_HIDDEN * 4));
    CK(cudaMemset(d_x, 0, M_BENCH * KIMI_ROUTED_HIDDEN * 2));

    // Realistic slightly skewed routing (hot experts exceed 64 rows at M=3072!)
    std::vector<uint32_t> b_ids(M_BENCH * KIMI_TOP_K);
    std::vector<float>    b_gates(M_BENCH * KIMI_TOP_K, 1.0f / 16.0f);
    for (uint32_t r = 0; r < M_BENCH; r++) {
        for (uint32_t k = 0; k < KIMI_TOP_K; k++) {
            // Mix of 20% hot experts (0..63) + 80% uniform across all 896 experts
            uint32_t e = (k < 3u) ? ((r * 7u + k * 13u) % 64u) : ((r * 29u + k * 71u) % KIMI_EXPERTS);
            b_ids[r * 16 + k] = e;
        }
    }
    CK(cudaMemcpy(d_ids, b_ids.data(), b_ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gates, b_gates.data(), b_gates.size() * 4, cudaMemcpyHostToDevice));

    GpuTimer tm;
    for (uint32_t M : { 1024u, 3072u }) {
        uint32_t ntiles = 0;
        launch_moe_prefill_full(d_x, d_ids, d_gates, moe_blobs, d_out1, M, sc, 0, &ntiles);
        CK(cudaDeviceSynchronize());
        int iters = 3;
        tm.start();
        for (int it = 0; it < iters; it++) {
            launch_moe_prefill_full(d_x, d_ids, d_gates, moe_blobs, d_out1, M, sc, 0, &ntiles);
        }
        float ms = tm.stop_ms() / iters;
        double expert_gb = double(ntiles) * double(KIMI_EXPERT_STRIDE_BYTES) / 1e9;
        printf("  BENCH M=%4u (COMPLETE pipeline, %4u tiles, 1 layer): %7.3f ms (eff %.1f GB/s, 92L=%.3f s)\n",
               M, ntiles, ms, expert_gb / (ms * 1e-3), ms * 92.0 * 1e-3);
    }

    sc.free();
    CK(cudaFree(d_x)); CK(cudaFree(d_ids)); CK(cudaFree(d_gates)); CK(cudaFree(d_out1));
}

// ============================================================================
// Every padded slot contains a distinct *valid* expert. A missing active-row
// guard therefore creates an observable dispatch group even with stale router data.
static bool test_graph_moe_padding() {
    constexpr uint32_t picks = KIMI_MAX_DECODE_M * KIMI_TOP_K;
    std::vector<uint32_t> ids(picks);
    std::iota(ids.begin(), ids.end(), 0u);
    std::vector<float> gates(picks, 1.0f);
    uint32_t *device_ids, *count;
    float* device_gates;
    ActiveExpertGroup* groups;
    KimiStepState *device_state, state{};
    cudaStream_t stream;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CK(cudaMalloc(&device_ids, picks * sizeof(uint32_t)));
    CK(cudaMalloc(&device_gates, picks * sizeof(float)));
    CK(cudaMalloc(&count, sizeof(uint32_t)));
    CK(cudaMalloc(&groups, picks * sizeof(ActiveExpertGroup)));
    CK(cudaMalloc(&device_state, sizeof(state)));
    CK(cudaMemcpyAsync(device_ids, ids.data(), picks * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(device_gates, gates.data(), picks * sizeof(float), cudaMemcpyHostToDevice, stream));
    std::vector<ActiveExpertGroup> observed(picks);
    bool ok = true;
    for (uint32_t cap : {6u, 8u, 10u, 12u, 16u}) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        launch_moe_group_dispatch(device_ids, device_gates, groups, count, device_state, cap, stream);
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&exec, graph, 0));
        for (auto rows : {cap, cap - 1, 1u, 0u}) {
            state.active_rows = rows;
            uint32_t n = 0;
            CK(cudaMemcpyAsync(device_state, &state, sizeof(state), cudaMemcpyHostToDevice, stream));
            CK(cudaGraphLaunch(exec, stream));
            CK(cudaMemcpyAsync(&n, count, sizeof(n), cudaMemcpyDeviceToHost, stream));
            CK(cudaMemcpyAsync(observed.data(), groups, picks * sizeof(*groups), cudaMemcpyDeviceToHost, stream));
            CK(cudaStreamSynchronize(stream));
            ok &= n == rows * KIMI_TOP_K;
            for (uint32_t g = 0; g < std::min(n, picks); ++g) {
                const auto& group = observed[g];
                ok &= group.nr == 1 && group.row_ids[0] < rows &&
                      group.expert_id == group.row_ids[0] * KIMI_TOP_K + group.k_slots[0];
            }
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
    }
    CK(cudaFree(device_ids)); CK(cudaFree(device_gates)); CK(cudaFree(count));
    CK(cudaFree(groups)); CK(cudaFree(device_state)); CK(cudaStreamDestroy(stream));
    return ok;
}

int main() {
    if (!test_graph_moe_padding()) { std::fprintf(stderr, "Padded MoE dispatch failed\n"); return 1; }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("===================================================================================\n");
    printf("kernels_v5 LIVE SILICON VERIFICATION on %s (sm_%d%d, %d SMs)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("===================================================================================\n");

    const char* model_dir = std::getenv("KIMI_MODEL_DIR");
    if (!model_dir) model_dir = "/path/to/models/Kimi-K3.1-Pro-exlr8-k1p5";

    printf("Loading REAL Layer 1 (KDA + MoE k1p5) and Layer 3 (MLA) from %s ...\n", model_dir);
    Exlr8Loader loader(model_dir, 0u, 6u);
    LoadedLayer l1, l3;
    if (!loader.load_layer(1u, l1, true)) {
        fprintf(stderr, "Failed to load Layer 1 from %s\n", model_dir);
        return 1;
    }
    if (!loader.load_layer(3u, l3, false)) {
        fprintf(stderr, "Failed to load Layer 3 from %s\n", model_dir);
        return 1;
    }
    printf("Loaded real weights OK!\n");

    test_kda_mla_v5(l1, l3);
    test_moe_prefill_full(l1);

    printf("\n==================== ALL 4 KERNELS_V5 HARD GATES PASSED! ====================\n");
    l1.dense_buf.free(); l1.moe_tp6_buf.free(); l1.shared_k2_buf.free();
    l3.dense_buf.free(); l3.moe_tp6_buf.free(); l3.shared_k2_buf.free();
    return 0;
}
