// bench/test_wide_decode_ab.cu — Single-binary 1-GPU A/B test for KIMI_WIDE_DECODE_FAST (17..64 rows).
//
// Measures and verifies:
//   1. Wide Routed MoE (M = 16, 24, 32, 48, 64; Full & Compact layouts):
//        Arm 0: base_unfactored  (stack/s151-turbo wide path, moe_wht = nullptr)
//        Arm 1: row_inv_sep_wht  (separate Pre-WHT launch + factored wide FC1/Down)
//        Arm 2: wide_fused_wht   (fused single-launch Dispatch+Pre-WHT + factored wide FC1/Down)
//      Checks 0-ULP byte equality between Arm 1 and Arm 2 AND row-0..15 equality against narrow M=16.
//   2. Wide Z2B Dense Projections (w_kva 576x7168, M = 16, 32, 48, 64):
//        Arm 0: base_ks8_serial  (forced ks=8, 2-4x serial 16-row launches)
//        Arm 1: opt_ks4_single   (default KIMI_WIDE_DECODE_FAST single-pass multi-tile ks=4)
//      Checks 0-ULP byte equality and reports warm/cold speedup.
//   3. Wide MXFP8 Dense Crossover (w_kva 576x7168, w_down 3584x7168, w_o 7168x2048, w_qkvg 8192x7168):
//        Arm 0: launch_mxfp8_gemv_multi (multi-tile decode GEMV)
//        Arm 1: launch_mxfp8_prefill_gemm (prefill GEMM)
//      Checks 0-ULP byte equality and reports warm/cold delta across M = 16, 32, 48, 64.
//
// Build & run:
//   make EXTRA_CXXFLAGS=-DKIMI_WIDE_DECODE_FAST=1 build/test_wide_decode_ab && ./build/test_wide_decode_ab [runs=15]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "kimi_fast.h"
#include "kimi_kernels.cuh"
#include "kimi_moe_compact_scales.h"
#include "kimi_moe_decode_wht.h"
#include "kimi_z2b_mxfp8.h"
#include "kimi_z2b_mxfp8_cuda.h"

#if !KIMI_WIDE_DECODE_FAST
#error "bench/test_wide_decode_ab.cu requires -DKIMI_WIDE_DECODE_FAST=1"
#endif

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));      \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

using namespace kimi;

__global__ void l2_flush_readonly_kernel(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
    uint32_t acc = 0u;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) *sink = acc;
}

struct L2Flusher {
    uint4* buf = nullptr;
    uint32_t* sink = nullptr;
    size_t n_u4 = (96ull * 1024ull * 1024ull) / sizeof(uint4);
    void init() {
        CK(cudaMalloc(&buf, n_u4 * sizeof(uint4)));
        CK(cudaMalloc(&sink, sizeof(uint32_t)));
        CK(cudaMemset(buf, 0x5A, n_u4 * sizeof(uint4)));
        CK(cudaMemset(sink, 0, sizeof(uint32_t)));
    }
    void flush(cudaStream_t st) { l2_flush_readonly_kernel<<<256, 256, 0, st>>>(buf, n_u4, sink); }
    ~L2Flusher() { if (buf) cudaFree(buf); if (sink) cudaFree(sink); }
};

struct Stats { float med, p25, p75; };
Stats summarize(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return {v[n / 2], v[n / 4], v[(3 * n) / 4]};
}

template <int ARMS, typename Fn>
void time_arms(Fn fn, int runs, bool cold, L2Flusher& fl, cudaStream_t st, Stats out[ARMS]) {
    for (int w = 0; w < 3; w++) {
        for (int a = 0; a < ARMS; a++) fn(a);
    }
    CK(cudaStreamSynchronize(st));
    std::vector<float> t[ARMS];
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int i = 0; i < runs; i++) {
        for (int k = 0; k < ARMS; k++) {
            int a = (i + k) % ARMS;
            if (cold) fl.flush(st);
            CK(cudaEventRecord(e0, st));
            fn(a);
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t[a].push_back(ms * 1000.0f);
        }
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    for (int a = 0; a < ARMS; a++) out[a] = summarize(t[a]);
}

struct Err { double rel_l2, max_abs; uint64_t nonfin; };
Err compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0, mx = 0.0;
    uint64_t nf = 0u;
    for (size_t i = 0; i < a.size(); i++) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { nf++; continue; }
        double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(a[i]) * double(a[i]);
        mx = std::max(mx, std::abs(d));
    }
    return {std::sqrt(num / std::max(den, 1e-30)), mx, nf};
}

template <typename T>
bool bytes_equal(const char* name, const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "  [FAIL] %s size mismatch (%zu vs %zu)\n", name, a.size(), b.size());
        return false;
    }
    const auto* pa = reinterpret_cast<const unsigned char*>(a.data());
    const auto* pb = reinterpret_cast<const unsigned char*>(b.data());
    const size_t n = a.size() * sizeof(T);
    if (std::memcmp(pa, pb, n) == 0) return true;
    size_t i = 0;
    while (pa[i] == pb[i]) ++i;
    std::fprintf(stderr, "  [FAIL] %s byte %zu: expected 0x%02x, got 0x%02x\n",
                 name, i, unsigned(pa[i]), unsigned(pb[i]));
    return false;
}

void make_synth_blobs(std::vector<uint8_t>& h_blobs) {
    h_blobs.assign(size_t(KIMI_EXPERTS) * KIMI_EXPERT_STRIDE_BYTES, 0u);
    std::mt19937 rng(707u);
    std::vector<uint16_t> in_sign(KIMI_ROUTED_HIDDEN), out_sign(KIMI_ROUTED_HIDDEN);
    for (uint32_t c = 0u; c < KIMI_ROUTED_HIDDEN; c++) {
        in_sign[c]  = (rng() & 1u) ? 0x8000u : 0u;
        out_sign[c] = (rng() & 1u) ? 0x8000u : 0u;
    }
    auto f16_mag = [](float f) -> uint16_t {
        __half h = __float2half_rn(f);
        uint16_t u = 0u;
        std::memcpy(&u, &h, 2u);
        return u & 0x7FFFu;
    };
    for (uint32_t e = 0u; e < KIMI_EXPERTS; e++) {
        uint8_t* blob = h_blobs.data() + size_t(e) * KIMI_EXPERT_STRIDE_BYTES;
        uint32_t* codes = reinterpret_cast<uint32_t*>(blob);
        const size_t n_u32 = (3ull * KIMI_EXPERT_CODES_BYTES) / 4ull;
        uint32_t x = 0x9E3779B9u ^ (e * 0x85EBCA6Bu + 19u);
        for (size_t i = 0; i < n_u32; i++) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            codes[i] = x;
        }
        uint16_t* sc = reinterpret_cast<uint16_t*>(blob + 3ull * KIMI_EXPERT_CODES_BYTES);
        const uint16_t mag_g = f16_mag(0.06f + 0.0001f * float(e % 128u));
        const uint16_t mag_u = f16_mag(0.05f + 0.0001f * float((e + 37u) % 128u));
        const uint16_t mag_v = f16_mag(0.04f);
        const uint16_t mag_d = f16_mag(0.03f);
        const uint16_t ef_in  = (e & 1u) ? 0x8000u : 0u;
        const uint16_t ef_out = ((e >> 1u) & 1u) ? 0x8000u : 0u;
        for (uint32_t c = 0u; c < KIMI_ROUTED_HIDDEN; c++) {
            sc[moe_cs::kFullGateSu + c] = mag_g | (in_sign[c] ^ ef_in);
            sc[moe_cs::kFullUpSu   + c] = mag_u | (in_sign[c] ^ ef_in);
            sc[moe_cs::kFullDownSv + c] = mag_d | (out_sign[c] ^ ef_out);
        }
        for (uint32_t c = 0u; c < 512u; c++) {
            sc[moe_cs::kFullGateSv + c] = mag_v;
            sc[moe_cs::kFullUpSv   + c] = mag_v;
            sc[moe_cs::kFullDownSu + c] = mag_v;
        }
    }
}

bool run_moe_section(int runs, L2Flusher& fl, cudaStream_t st) {
    std::printf("\n=== Part 1: Wide Routed MoE (17..64 rows, Full & Compact) ===\n");
    std::vector<uint8_t> h_full, h_comp(moe_cs::kCompactLayerBytes);
    make_synth_blobs(h_full);
    std::string cerr;
    if (!moe_cs::compact_layer(h_full.data(), h_comp.data(), &cerr, nullptr, 4u)) {
        std::fprintf(stderr, "compact_layer failed: %s\n", cerr.c_str());
        return false;
    }

    uint8_t *d_full = nullptr, *d_comp = nullptr;
    CK(cudaMalloc(&d_full, h_full.size()));
    CK(cudaMalloc(&d_comp, h_comp.size()));
    CK(cudaMemcpy(d_full, h_full.data(), h_full.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_comp, h_comp.data(), h_comp.size(), cudaMemcpyHostToDevice));

    const uint8_t* blobs[2] = {d_full, d_comp};
    const MoeLayout layouts[2] = {MoeLayout::Full, MoeLayout::Compact};
    const char* lnames[2] = {"Full", "Compact"};
    MoeDecodeWhtTable wht_tbl;
    if (!wht_tbl.build(blobs, 2u, true, true, st, layouts)) {
        std::fprintf(stderr, "MoeDecodeWhtTable::build failed\n");
        return false;
    }
    for (uint32_t li = 0u; li < 2u; li++) {
        if (!moe_dec_prewht_on(wht_tbl.get(li)) || (moe_dec_postwht_mask(wht_tbl.get(li)) == nullptr)) {
            std::fprintf(stderr, "FAIL: layer %u did not certify Pre+Post-WHT\n", li);
            return false;
        }
    }

    constexpr uint32_t MAX_M = KIMI_MOE_WIDE_ROWS;
    constexpr uint32_t MAX_G = KIMI_MOE_WIDE_MAX_GROUPS;
    std::mt19937 rng(808u);
    std::vector<uint16_t> h_x(size_t(MAX_M) * KIMI_ROUTED_HIDDEN);
    for (auto& v : h_x) {
        float f = (float(rng() & 0xFFFFu) / 32767.5f - 1.0f) * 0.4f;
        __nv_bfloat16 b = __float2bfloat16_rn(f);
        std::memcpy(&v, &b, 2u);
    }
    // Realistic C=16 multi-stream routing: mix of shared hot experts + per-stream experts.
    std::vector<uint32_t> h_ids(size_t(MAX_M) * KIMI_TOP_K);
    std::vector<float> h_gates(size_t(MAX_M) * KIMI_TOP_K);
    for (uint32_t r = 0u; r < MAX_M; r++) {
        uint32_t stream_id = r / 3u;
        for (uint32_t k = 0u; k < KIMI_TOP_K; k++) {
            h_ids[size_t(r) * KIMI_TOP_K + k] = (k < 6u) ? ((k * 13u + (stream_id % 4u) * 5u) % 64u)
                                                          : ((stream_id * 41u + k * 53u + (r % 3u) * 7u) % KIMI_EXPERTS);
            h_gates[size_t(r) * KIMI_TOP_K + k] = 0.05f + 0.002f * float(k);
        }
    }

    __nv_bfloat16* d_x = nullptr;
    uint32_t *d_ids = nullptr, *d_ng = nullptr, *d_btab = nullptr;
    float *d_gates = nullptr, *d_part = nullptr, *d_o0 = nullptr, *d_o1 = nullptr, *d_o2 = nullptr, *d_on = nullptr;
    ActiveExpertGroup* d_grp = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * 2u));
    CK(cudaMalloc(&d_ids, h_ids.size() * 4u));
    CK(cudaMalloc(&d_gates, h_gates.size() * 4u));
    CK(cudaMalloc(&d_grp, size_t(MAX_G) * sizeof(ActiveExpertGroup)));
    CK(cudaMalloc(&d_ng, sizeof(uint32_t)));
    CK(cudaMalloc(&d_btab, size_t(MAX_G) * 4u * 512u * sizeof(uint32_t)));
    CK(cudaMalloc(&d_part, size_t(MAX_M) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK(cudaMalloc(&d_o0, size_t(MAX_M) * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK(cudaMalloc(&d_o1, size_t(MAX_M) * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK(cudaMalloc(&d_o2, size_t(MAX_M) * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK(cudaMalloc(&d_on, size_t(KIMI_MAX_DECODE_M) * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gates, h_gates.data(), h_gates.size() * 4u, cudaMemcpyHostToDevice));

    bool all_ok = true;
    for (uint32_t li = 0u; li < 2u; li++) {
        const MoeDecodeWht* wht = wht_tbl.get(li);
        // Narrow M=16 factored reference for rows 0..15 (row-invariance check)
        CK(cudaMemsetAsync(d_on, 0xFF, size_t(KIMI_MAX_DECODE_M) * KIMI_ROUTED_HIDDEN * 4u, st));
        launch_moe_group_dispatch(d_ids, d_gates, d_grp, d_ng, nullptr, KIMI_MAX_DECODE_M, st, wht, d_x);
        launch_moe_tp6_k1p5_fc1_fused(d_x, blobs[li], d_grp, d_ng, KIMI_MAX_DECODE_M * KIMI_TOP_K, d_btab, st,
                                      wht, layouts[li], d_part, KIMI_MAX_DECODE_M);
        launch_moe_tp6_k1p5_down_quadob(d_btab, blobs[li], d_grp, d_ng, KIMI_MAX_DECODE_M * KIMI_TOP_K, d_on, st,
                                        d_part, nullptr, KIMI_MAX_DECODE_M, d_ids, false, wht, layouts[li]);
        CK(cudaStreamSynchronize(st));
        std::vector<float> h_narrow16(size_t(KIMI_MAX_DECODE_M) * KIMI_ROUTED_HIDDEN);
        CK(cudaMemcpy(h_narrow16.data(), d_on, h_narrow16.size() * 4u, cudaMemcpyDeviceToHost));

        for (uint32_t M : {16u, 24u, 32u, 48u, 64u}) {
            const uint32_t max_g = M * KIMI_TOP_K;
            auto run_arm = [&](int arm, float* out) {
                if (arm == 0) {
                    launch_moe_group_dispatch_wide(d_ids, d_gates, d_grp, d_ng, M, st, nullptr, nullptr);
                    launch_moe_tp6_k1p5_fc1_fused(d_x, blobs[li], d_grp, d_ng, max_g, d_btab, st,
                                                  nullptr, layouts[li], d_part, M);
                    launch_moe_tp6_k1p5_down_quadob(d_btab, blobs[li], d_grp, d_ng, max_g, out, st,
                                                    d_part, nullptr, M, d_ids, false, nullptr, layouts[li]);
                } else if (arm == 1) {
                    launch_moe_dec_prewht_rows(d_x, wht, M, st);
                    launch_moe_group_dispatch_wide(d_ids, d_gates, d_grp, d_ng, M, st, nullptr, nullptr);
                    launch_moe_tp6_k1p5_fc1_fused(d_x, blobs[li], d_grp, d_ng, max_g, d_btab, st,
                                                  wht, layouts[li], d_part, M);
                    launch_moe_tp6_k1p5_down_quadob(d_btab, blobs[li], d_grp, d_ng, max_g, out, st,
                                                    d_part, nullptr, M, d_ids, false, wht, layouts[li]);
                } else {
                    launch_moe_group_dispatch_wide(d_ids, d_gates, d_grp, d_ng, M, st, wht, d_x);
                    launch_moe_tp6_k1p5_fc1_fused(d_x, blobs[li], d_grp, d_ng, max_g, d_btab, st,
                                                  wht, layouts[li], d_part, M);
                    launch_moe_tp6_k1p5_down_quadob(d_btab, blobs[li], d_grp, d_ng, max_g, out, st,
                                                    d_part, nullptr, M, d_ids, false, wht, layouts[li]);
                }
            };

            CK(cudaMemsetAsync(d_o0, 0x7F, size_t(M) * KIMI_ROUTED_HIDDEN * 4u, st));
            CK(cudaMemsetAsync(d_o1, 0xAA, size_t(M) * KIMI_ROUTED_HIDDEN * 4u, st));
            CK(cudaMemsetAsync(d_o2, 0xFF, size_t(M) * KIMI_ROUTED_HIDDEN * 4u, st));
            run_arm(0, d_o0);
            CK(cudaMemsetAsync(wht->x_wht, 0xFF, size_t(M) * KIMI_ROUTED_HIDDEN * sizeof(float), st));
            run_arm(1, d_o1);
            CK(cudaMemsetAsync(wht->x_wht, 0x7F, size_t(M) * KIMI_ROUTED_HIDDEN * sizeof(float), st));
            run_arm(2, d_o2);
            CK(cudaStreamSynchronize(st));

            std::vector<float> o0(size_t(M) * KIMI_ROUTED_HIDDEN), o1(o0.size()), o2(o0.size());
            CK(cudaMemcpy(o0.data(), d_o0, o0.size() * 4u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(o1.data(), d_o1, o1.size() * 4u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(o2.data(), d_o2, o2.size() * 4u, cudaMemcpyDeviceToHost));

            bool ok = bytes_equal("sep_wht vs fused_wht", o1, o2);
            std::vector<float> o2_first16(o2.begin(), o2.begin() + h_narrow16.size());
            ok &= bytes_equal("narrow16 vs wide[0..15]", h_narrow16, o2_first16);
            Err e_unfac = compare_f32(o0, o2);
            ok &= (e_unfac.nonfin == 0u && e_unfac.rel_l2 < 1e-3);
            all_ok &= ok;

            Stats warm[3], cold[3];
            auto timed = [&](int a) { run_arm(a, a == 0 ? d_o0 : (a == 1 ? d_o1 : d_o2)); };
            time_arms<3>(timed, runs, false, fl, st, warm);
            time_arms<3>(timed, runs, true, fl, st, cold);
            std::printf("  %-7s M=%2u | vs_unfac rel=%.2e | warm base %6.1f  sep %6.1f (%+5.1f%%)  fused %6.1f (%+5.1f%%) | cold base %6.1f  sep %6.1f (%+5.1f%%)  fused %6.1f (%+5.1f%%) %s\n",
                        lnames[li], M, e_unfac.rel_l2,
                        warm[0].med, warm[1].med, 100.0 * (warm[1].med - warm[0].med) / std::max(warm[0].med, 1e-3f),
                        warm[2].med, 100.0 * (warm[2].med - warm[0].med) / std::max(warm[0].med, 1e-3f),
                        cold[0].med, cold[1].med, 100.0 * (cold[1].med - cold[0].med) / std::max(cold[0].med, 1e-3f),
                        cold[2].med, 100.0 * (cold[2].med - cold[0].med) / std::max(cold[0].med, 1e-3f),
                        ok ? "OK" : "FAIL");
        }
    }

    wht_tbl.release();
    cudaFree(d_full); cudaFree(d_comp); cudaFree(d_x); cudaFree(d_ids); cudaFree(d_gates);
    cudaFree(d_grp); cudaFree(d_ng); cudaFree(d_btab); cudaFree(d_part);
    cudaFree(d_o0); cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_on);
    return all_ok;
}

bool run_dense_section(int runs, L2Flusher& fl, cudaStream_t st) {
    std::printf("\n=== Part 2: Wide Dense Projections (Z2B ks=8 serial vs ks=4 single-pass + MXFP8 GEMV vs Prefill GEMM) ===\n");
    constexpr uint32_t MAX_M = KIMI_MOE_WIDE_ROWS;
    struct Shape { const char* name; uint32_t N; uint32_t K; bool test_z2b_ks; };
    const Shape shapes[] = {
        {"w_kva (small-N)", 576u,  7168u, true},
        {"w_down_proj",     3584u, 7168u, false},
        {"w_o",             7168u, 2048u, false},
        {"w_qkvg",          8192u, 7168u, false},
    };
    std::mt19937 rng(909u);
    bool all_ok = true;

    for (const auto& sh : shapes) {
        const size_t w_bytes = size_t(sh.N) * sh.K;
        const size_t s_bytes = size_t(sh.N) * (sh.K >> 5u);
        std::vector<uint8_t> h_xq(size_t(MAX_M) * sh.K), h_xs(size_t(MAX_M) * (sh.K >> 5u));
        std::vector<uint8_t> h_w(w_bytes), h_ws(s_bytes);
        // Valid non-NaN E4M3 codes (0x00..0x7E / 0x80..0xFE) and normal UE8M0 scales (120..132).
        auto rand_e4m3 = [&]() -> uint8_t {
            uint8_t b = uint8_t(rng() & 0xFFu);
            if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;
            return b;
        };
        for (auto& v : h_xq) v = rand_e4m3();
        for (auto& v : h_xs) v = uint8_t(124u + (rng() % 7u));
        for (auto& v : h_w)  v = rand_e4m3();
        for (auto& v : h_ws) v = uint8_t(124u + (rng() % 7u));

        uint8_t *d_xq = nullptr, *d_xs = nullptr, *d_w = nullptr, *d_ws = nullptr;
        uint16_t *d_o0 = nullptr, *d_o1 = nullptr;
        CK(cudaMalloc(&d_xq, h_xq.size()));
        CK(cudaMalloc(&d_xs, h_xs.size()));
        CK(cudaMalloc(&d_w, w_bytes));
        CK(cudaMalloc(&d_ws, s_bytes));
        CK(cudaMalloc(&d_o0, size_t(MAX_M) * sh.N * 2u));
        CK(cudaMalloc(&d_o1, size_t(MAX_M) * sh.N * 2u));
        CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ws, h_ws.data(), s_bytes, cudaMemcpyHostToDevice));

        if (sh.test_z2b_ks) {
            std::vector<uint8_t> blob;
            kimi_z2b::Z2bStats zst{};
            Z2bDeviceTensor zdev{};
            if (!kimi_z2b::z2b_encode(h_w.data(), h_ws.data(), sh.N, sh.K, 4u, blob, &zst) ||
                !z2b_upload(blob, zdev)) {
                std::fprintf(stderr, "FAIL: z2b_encode/upload for %s\n", sh.name);
                return false;
            }
            for (uint32_t M : {16u, 32u, 48u, 64u}) {
                Z2bSeg s0{zdev.view, reinterpret_cast<__nv_bfloat16*>(d_o0)};
                Z2bSeg s1{zdev.view, reinterpret_cast<__nv_bfloat16*>(d_o1)};
                Z2bGemvPlan pl_base = z2b_gemv_plan(&s0, 1u, sh.K);  // ks=8 on N=576, K=7168
                CK(cudaMemsetAsync(d_o0, 0x7F, size_t(M) * sh.N * 2u, st));
                CK(cudaMemsetAsync(d_o1, 0xFF, size_t(M) * sh.N * 2u, st));
                bool ok = launch_z2b_mxfp8_gemv_multi(d_xq, d_xs, &s0, 1u, sh.K, nullptr, M, st, &pl_base) &&
                          launch_z2b_mxfp8_gemv_multi(d_xq, d_xs, &s1, 1u, sh.K, nullptr, M, st, nullptr);
                CK(cudaStreamSynchronize(st));
                std::vector<uint16_t> ho0(size_t(M) * sh.N), ho1(size_t(M) * sh.N);
                CK(cudaMemcpy(ho0.data(), d_o0, ho0.size() * 2u, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(ho1.data(), d_o1, ho1.size() * 2u, cudaMemcpyDeviceToHost));
                ok &= bytes_equal("Z2B ks=8 serial vs ks=4 single-pass", ho0, ho1);
                all_ok &= ok;

                Stats warm[2], cold[2];
                auto fn = [&](int a) {
                    if (a == 0) (void)launch_z2b_mxfp8_gemv_multi(d_xq, d_xs, &s0, 1u, sh.K, nullptr, M, st, &pl_base);
                    else        (void)launch_z2b_mxfp8_gemv_multi(d_xq, d_xs, &s1, 1u, sh.K, nullptr, M, st, nullptr);
                };
                time_arms<2>(fn, runs, false, fl, st, warm);
                time_arms<2>(fn, runs, true, fl, st, cold);
                const char* tag = (M <= KIMI_MAX_DECODE_M) ? "ks8_ctrl" : "ks4_1p";
                std::printf("  Z2B %-15s M=%2u | warm ks8_ser %6.1f  %-8s %6.1f (%+5.1f%%) | cold ks8_ser %6.1f  %-8s %6.1f (%+5.1f%%) %s\n",
                            sh.name, M,
                            warm[0].med, tag, warm[1].med, 100.0 * (warm[1].med - warm[0].med) / std::max(warm[0].med, 1e-3f),
                            cold[0].med, tag, cold[1].med, 100.0 * (cold[1].med - cold[0].med) / std::max(cold[0].med, 1e-3f),
                            ok ? "OK" : "FAIL");
            }
            z2b_free_device_tensor(zdev);
        }

        // MXFP8 wide GEMV (0-ULP vs consecutive <=16-row narrow GEMVs) vs Prefill GEMM timing & numerical check
        uint16_t* d_ref_narrow = nullptr;
        CK(cudaMalloc(&d_ref_narrow, size_t(MAX_M) * sh.N * 2u));
        for (uint32_t M : {16u, 32u, 48u, 64u}) {
            Fp8Seg seg{d_w, d_ws, reinterpret_cast<__nv_bfloat16*>(d_o0), sh.N};
            CK(cudaMemsetAsync(d_o0, 0x7F, size_t(M) * sh.N * 2u, st));
            CK(cudaMemsetAsync(d_o1, 0xFF, size_t(M) * sh.N * 2u, st));
            CK(cudaMemsetAsync(d_ref_narrow, 0xAA, size_t(M) * sh.N * 2u, st));
            bool ok = launch_mxfp8_gemv_multi(d_xq, d_xs, &seg, 1u, sh.K, nullptr, M, nullptr, st, false) &&
                      launch_mxfp8_prefill_gemm(d_xq, d_xs, d_w, d_ws, reinterpret_cast<__nv_bfloat16*>(d_o1),
                                                M, sh.N, sh.K, st, false);
            for (uint32_t r0 = 0u; r0 < M; r0 += KIMI_MAX_DECODE_M) {
                uint32_t rm = std::min(KIMI_MAX_DECODE_M, M - r0);
                Fp8Seg nseg{d_w, d_ws, reinterpret_cast<__nv_bfloat16*>(d_ref_narrow + size_t(r0) * sh.N), sh.N};
                ok &= launch_mxfp8_gemv_multi(d_xq + size_t(r0) * sh.K, d_xs + size_t(r0) * (sh.K >> 5u),
                                              &nseg, 1u, sh.K, nullptr, rm, nullptr, st, false);
            }
            CK(cudaStreamSynchronize(st));
            std::vector<uint16_t> ho0(size_t(M) * sh.N), ho1(size_t(M) * sh.N), href(size_t(M) * sh.N);
            CK(cudaMemcpy(ho0.data(), d_o0, ho0.size() * 2u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ho1.data(), d_o1, ho1.size() * 2u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(href.data(), d_ref_narrow, href.size() * 2u, cudaMemcpyDeviceToHost));
            ok &= bytes_equal("wide MXFP8 GEMV vs narrow <=16 GEMV", href, ho0);
            std::vector<float> f0(ho0.size()), f1(ho1.size());
            for (size_t i = 0; i < ho0.size(); i++) {
                __nv_bfloat16 b0, b1;
                std::memcpy(&b0, &ho0[i], 2u);
                std::memcpy(&b1, &ho1[i], 2u);
                f0[i] = __bfloat162float(b0);
                f1[i] = __bfloat162float(b1);
            }
            Err epf = compare_f32(f0, f1);
            ok &= (epf.nonfin == 0u && epf.rel_l2 < 1e-2);
            all_ok &= ok;

            Stats warm[2], cold[2];
            auto fn = [&](int a) {
                if (a == 0) (void)launch_mxfp8_gemv_multi(d_xq, d_xs, &seg, 1u, sh.K, nullptr, M, nullptr, st, false);
                else        (void)launch_mxfp8_prefill_gemm(d_xq, d_xs, d_w, d_ws, reinterpret_cast<__nv_bfloat16*>(d_o1),
                                                            M, sh.N, sh.K, st, false);
            };
            time_arms<2>(fn, runs, false, fl, st, warm);
            time_arms<2>(fn, runs, true, fl, st, cold);
            std::printf("  FP8 %-15s M=%2u | pf_rel=%.2e | warm gemv %6.1f  pf_gemm %6.1f (%+5.1f%%) | cold gemv %6.1f  pf_gemm %6.1f (%+5.1f%%) %s\n",
                        sh.name, M, epf.rel_l2,
                        warm[0].med, warm[1].med, 100.0 * (warm[1].med - warm[0].med) / std::max(warm[0].med, 1e-3f),
                        cold[0].med, cold[1].med, 100.0 * (cold[1].med - cold[0].med) / std::max(cold[0].med, 1e-3f),
                        ok ? "OK" : "FAIL");
        }
        cudaFree(d_ref_narrow);

        cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_w); cudaFree(d_ws);
        cudaFree(d_o0); cudaFree(d_o1);
    }
    return all_ok;
}

}  // namespace

int main(int argc, char** argv) {
    const int runs = (argc > 1) ? std::max(5, std::atoi(argv[1])) : 15;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)  runs=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, runs);

    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    L2Flusher fl;
    fl.init();

    bool ok = run_moe_section(runs, fl, st);
    ok &= run_dense_section(runs, fl, st);
    CK(cudaStreamDestroy(st));
    if (!ok) {
        std::fprintf(stderr, "FAIL: wide decode A/B check failed\n");
        return 1;
    }
    std::printf("\n[PASS] All wide-decode parity & A/B checks passed.\n");
    return 0;
}
