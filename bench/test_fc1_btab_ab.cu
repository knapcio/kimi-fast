// test_fc1_btab_ab.cu — one-GPU single-binary A/B of KIMI_TURBO_FC1_BTAB (algebraic pre-packed FP16 B-table
// + per-kb accumulator scaling) against exact Pre-WHT decode FC1 (kimi_moe_tp6_k1p5_fc1_2c_kernel<true,...>).
// Uses synthetic sign-certified 896-expert blobs (no model files needed).
//
// Tests M = {4, 6, 8, 12, 16} plus an explicit FP16 overflow / subnormal mixed-fallback row on both Full and
// Compact layouts. Reports relative L2 error, max abs error and cosine similarity on both down_btab FP16 values
// and full MoE (FC1 + Down) FP32 output (informational for --turbo; fails on NaN/Inf or excessive drift),
// kernel attributes (regs/SMEM/blocks/SM), and ABBA-interleaved Dispatch+FC1 latency (median of 15 after 3 warm-ups,
// warm and cold L2).
//
// Build & run:
//   make build/test_fc1_btab_ab && ./build/test_fc1_btab_ab [runs (default 15)]
#define KIMI_TURBO_FC1_BTAB 1
#define KIMI_FC1_BTAB_AB_TEST 1

#include "../src/kernels_moe_trellis.cu"
#include "kimi_moe_decode_wht.h"
#include "kimi_moe_compact_scales.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

constexpr uint32_t WARMUPS = 3u;

struct L2Flusher {
    void* buf = nullptr;
    size_t bytes = 0;
    void init() {
        int l2 = 0;
        CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
        bytes = std::max<size_t>(size_t(l2) * 4u, size_t(64) << 20);
        CK(cudaMalloc(&buf, bytes));
    }
    void flush(int v) { CK(cudaMemsetAsync(buf, v & 0xFF, bytes, 0)); }
    ~L2Flusher() { if (buf) cudaFree(buf); }
};

struct Stats { float med, p25, p75; };

Stats stats_of(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return v[size_t(q * double(v.size() - 1u) + 0.5)]; };
    return {at(0.5), at(0.25), at(0.75)};
}

template <typename Launch>
void time_ab(Launch&& launch, uint32_t runs, bool cold, L2Flusher& fl, Stats out[2]) {
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (uint32_t w = 0u; w < WARMUPS; w++) { launch(0); launch(1); }
    CK(cudaDeviceSynchronize());
    std::vector<float> t[2];
    for (uint32_t r = 0u; r < runs; r++) {
        for (uint32_t k = 0u; k < 2u; k++) {
            const int v = int((r & 1u) ? (1u - k) : k);
            if (cold) fl.flush(int(r * 2u + k));
            CK(cudaEventRecord(e0, 0));
            launch(v);
            CK(cudaEventRecord(e1, 0));
            CK(cudaEventSynchronize(e1));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t[v].push_back(ms * 1000.f);
        }
    }
    CK(cudaGetLastError());
    out[0] = stats_of(t[0]);
    out[1] = stats_of(t[1]);
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
}

struct Err { double rel_l2 = 0.0, max_abs = 0.0, cos_sim = 1.0; uint64_t nonfin = 0u; };

Err compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    Err e{};
    double num = 0.0, dr = 0.0, dg = 0.0, dot = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) { e.nonfin++; continue; }
        const double d = double(got[i]) - double(ref[i]);
        num += d * d;
        dr  += double(ref[i]) * double(ref[i]);
        dg  += double(got[i]) * double(got[i]);
        dot += double(ref[i]) * double(got[i]);
        e.max_abs = std::max(e.max_abs, std::fabs(d));
    }
    e.rel_l2  = (dr > 0.0) ? std::sqrt(num / dr) : std::sqrt(num);
    e.cos_sim = (dr > 0.0 && dg > 0.0) ? (dot / std::sqrt(dr * dg)) : 1.0;
    return e;
}

void make_synth_blobs(std::vector<uint8_t>& h_blobs) {
    h_blobs.assign(size_t(KIMI_EXPERTS) * KIMI_EXPERT_STRIDE_BYTES, 0u);
    std::mt19937 rng(505u);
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
        uint32_t x = 0x9E3779B9u ^ (e * 0x85EBCA6Bu + 7u);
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
            sc[0u * KIMI_ROUTED_HIDDEN + c] = mag_g | (in_sign[c] ^ ef_in);
            sc[1u * KIMI_ROUTED_HIDDEN + c] = mag_u | (in_sign[c] ^ ef_in);
        }
        const size_t off_gsv = 2ull * KIMI_ROUTED_HIDDEN;
        for (uint32_t c = 0u; c < 512u; c++) {
            sc[off_gsv + c]         = mag_v;
            sc[off_gsv + 512u + c]  = mag_v;
            sc[off_gsv + 1024u + c] = mag_v;
        }
        const size_t off_dsv = off_gsv + 1536ull;
        for (uint32_t c = 0u; c < KIMI_ROUTED_HIDDEN; c++) {
            sc[off_dsv + c] = mag_d | (out_sign[c] ^ ef_out);
        }
    }
}

template <typename Kernel>
void occ_line(const char* name, Kernel kernel) {
    cudaFuncAttributes fa{};
    int blocks = 0;
    CK(cudaFuncGetAttributes(&fa, kernel));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 256, 0));
    std::printf("  %-52s %3d regs %6zu B smem %d blocks/SM\n", name, fa.numRegs, fa.sharedSizeBytes, blocks);
}

}  // namespace

int main(int argc, char** argv) {
    const uint32_t runs = (argc > 1) ? uint32_t(std::max(9, std::atoi(argv[1]))) : 15u;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (sm_%d%d, %d SMs, L2 %d KiB), %u timed runs after %u warm-ups, ABBA\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize >> 10, runs, WARMUPS);

    std::printf("Kernel attributes (256 threads/block):\n");
    occ_line("fc1_2c<PREWHT, Full, PDL>",    kimi::kimi_moe_tp6_k1p5_fc1_2c_kernel<true, false, true>);
    occ_line("fc1_btab<Full, PDL>",          kimi::kimi_moe_fc1_btab_kernel<false, true>);
    occ_line("fc1_2c<PREWHT, Compact, PDL>", kimi::kimi_moe_tp6_k1p5_fc1_2c_kernel<true, true, true>);
    occ_line("fc1_btab<Compact, PDL>",       kimi::kimi_moe_fc1_btab_kernel<true, true>);

    std::vector<uint8_t> h_full, h_comp(kimi::moe_cs::kCompactLayerBytes);
    make_synth_blobs(h_full);
    std::string cerr;
    if (!kimi::moe_cs::compact_layer(h_full.data(), h_comp.data(), &cerr, nullptr, 4u)) {
        std::fprintf(stderr, "compact_layer failed: %s\n", cerr.c_str());
        return 2;
    }

    uint8_t *d_full = nullptr, *d_comp = nullptr;
    CK(cudaMalloc(&d_full, h_full.size()));
    CK(cudaMalloc(&d_comp, h_comp.size()));
    CK(cudaMemcpy(d_full, h_full.data(), h_full.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_comp, h_comp.data(), h_comp.size(), cudaMemcpyHostToDevice));

    const uint8_t* blobs[2] = {d_full, d_comp};
    const kimi::MoeLayout layouts[2] = {kimi::MoeLayout::Full, kimi::MoeLayout::Compact};
    kimi::MoeDecodeWhtTable wht_tbl;
    if (!wht_tbl.build(blobs, 2u, true, true, 0, layouts)) {
        std::fprintf(stderr, "MoeDecodeWhtTable::build failed\n");
        return 2;
    }

    constexpr uint32_t MAX_M = KIMI_MAX_DECODE_M;
    constexpr uint32_t MAX_G = MAX_M * KIMI_TOP_K;
    std::mt19937 rng(606u);
    std::vector<uint16_t> h_x(size_t(MAX_M) * KIMI_ROUTED_HIDDEN);
    for (auto& v : h_x) {
        float f = (float(rng() & 0xFFFFu) / 32767.5f - 1.0f) * 0.4f;
        __nv_bfloat16 b = __float2bfloat16_rn(f);
        std::memcpy(&v, &b, 2u);
    }
    std::vector<uint16_t> h_x_mixed = h_x;
    // Inject FP16 overflow (>65504 after WHT) on row 1, kb=0 and FP16 subnormal (2^-16) on row 2, kb=3.
    for (uint32_t c = 0u; c < 128u; c++) {
        __nv_bfloat16 hi = __float2bfloat16_rn(12000.0f);
        __nv_bfloat16 lo = __float2bfloat16_rn(0x1p-16f);
        std::memcpy(&h_x_mixed[size_t(1u) * KIMI_ROUTED_HIDDEN + c], &hi, 2u);
        std::memcpy(&h_x_mixed[size_t(2u) * KIMI_ROUTED_HIDDEN + 3u * 128u + c], &lo, 2u);
    }

    std::vector<uint32_t> h_ids(size_t(MAX_M) * KIMI_TOP_K);
    std::vector<float> h_gates(size_t(MAX_M) * KIMI_TOP_K);
    for (uint32_t r = 0u; r < MAX_M; r++) {
        for (uint32_t k = 0u; k < KIMI_TOP_K; k++) {
            // Mix shared experts across rows (speculative decode overlap) and unique experts.
            h_ids[size_t(r) * KIMI_TOP_K + k] = (k < 8u) ? ((k * 17u + (r / 2u) * 3u) % 64u)
                                                          : ((r * 37u + k * 53u) % KIMI_EXPERTS);
            h_gates[size_t(r) * KIMI_TOP_K + k] = 0.05f + 0.003f * float(k);
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_x_mixed = nullptr;
    uint32_t *d_ids = nullptr, *d_ng = nullptr, *d_btab = nullptr;
    float *d_gates = nullptr, *d_part = nullptr, *d_out0 = nullptr, *d_out1 = nullptr;
    kimi::ActiveExpertGroup* d_grp = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * 2u));
    CK(cudaMalloc(&d_x_mixed, h_x_mixed.size() * 2u));
    CK(cudaMalloc(&d_ids, h_ids.size() * 4u));
    CK(cudaMalloc(&d_gates, h_gates.size() * 4u));
    CK(cudaMalloc(&d_grp, size_t(MAX_G) * sizeof(kimi::ActiveExpertGroup)));
    CK(cudaMalloc(&d_ng, sizeof(uint32_t)));
    CK(cudaMalloc(&d_btab, size_t(MAX_G) * 4u * 512u * sizeof(uint32_t)));
    CK(cudaMalloc(&d_part, size_t(MAX_M) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK(cudaMalloc(&d_out0, size_t(MAX_M) * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK(cudaMalloc(&d_out1, size_t(MAX_M) * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x_mixed, h_x_mixed.data(), h_x_mixed.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gates, h_gates.data(), h_gates.size() * 4u, cudaMemcpyHostToDevice));

    L2Flusher fl;
    fl.init();

    struct Case { const char* name; uint32_t M; uint32_t li; bool mixed; };
    const Case cases[] = {
        {"Full    M=4  normal",        4u, 0u, false},
        {"Full    M=6  normal",        6u, 0u, false},
        {"Full    M=8  normal",        8u, 0u, false},
        {"Full    M=12 normal",       12u, 0u, false},
        {"Full    M=16 normal",       16u, 0u, false},
        {"Full    M=6  mixed-ovf/sub", 6u, 0u, true},
        {"Compact M=6  normal",        6u, 1u, false},
        {"Compact M=16 normal",       16u, 1u, false},
    };

    uint32_t fails = 0u;
    for (const auto& c : cases) {
        const kimi::MoeDecodeWht* wht = wht_tbl.get(c.li);
        const uint8_t* blob = blobs[c.li];
        const kimi::MoeLayout layout = layouts[c.li];
        const __nv_bfloat16* xptr = c.mixed ? d_x_mixed : d_x;
        const uint32_t max_g = c.M * KIMI_TOP_K;

        auto run_full = [&](int v, float* out) {
            const kimi::MoeFc1Mode mode = kimi::moe_dec_fc1_mode(wht, v != 0, max_g);
            kimi::launch_moe_group_dispatch(d_ids, d_gates, d_grp, d_ng, nullptr, c.M, 0, mode, xptr);
            kimi::launch_moe_tp6_k1p5_fc1_fused(xptr, blob, d_grp, d_ng, max_g, d_btab, 0, mode, layout, d_part, c.M);
            kimi::launch_moe_tp6_k1p5_down_quadob(d_btab, blob, d_grp, d_ng, max_g, out, 0, d_part, nullptr, c.M,
                                                  d_ids, false, wht, layout);
        };
        CK(cudaMemset(d_out0, 0, size_t(c.M) * KIMI_ROUTED_HIDDEN * 4u));
        CK(cudaMemset(d_out1, 0, size_t(c.M) * KIMI_ROUTED_HIDDEN * 4u));
        run_full(0, d_out0);
        run_full(1, d_out1);
        CK(cudaDeviceSynchronize());

        std::vector<float> o0(size_t(c.M) * KIMI_ROUTED_HIDDEN), o1(o0.size());
        CK(cudaMemcpy(o0.data(), d_out0, o0.size() * 4u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o1.data(), d_out1, o1.size() * 4u, cudaMemcpyDeviceToHost));
        Err err = compare_f32(o0, o1);
        const bool ok = (err.nonfin == 0u && err.rel_l2 <= 0.02);
        if (!ok) fails++;
        std::printf("  %-26s rel_l2=%.5f max_abs=%.5f cos=%.6f nonfin=%llu %s\n",
                    c.name, err.rel_l2, err.max_abs, err.cos_sim, (unsigned long long)err.nonfin, ok ? "OK" : "FAIL");

        auto launch_fc1 = [&](int v) {
            const kimi::MoeFc1Mode mode = kimi::moe_dec_fc1_mode(wht, v != 0, max_g);
            kimi::launch_moe_group_dispatch(d_ids, d_gates, d_grp, d_ng, nullptr, c.M, 0, mode, xptr);
            kimi::launch_moe_tp6_k1p5_fc1_fused(xptr, blob, d_grp, d_ng, max_g, d_btab, 0, mode, layout, d_part, c.M);
        };
        Stats warm[2], cold[2];
        time_ab(launch_fc1, runs, false, fl, warm);
        time_ab(launch_fc1, runs, true, fl, cold);
        std::printf("  %-26s warm exact %7.2f us [%6.2f..%6.2f]  btab %7.2f us [%6.2f..%6.2f]  delta %+6.2f%%\n",
                    c.name, warm[0].med, warm[0].p25, warm[0].p75, warm[1].med, warm[1].p25, warm[1].p75,
                    100.0 * (warm[1].med - warm[0].med) / std::max(warm[0].med, 1e-3f));
        std::printf("  %-26s cold exact %7.2f us [%6.2f..%6.2f]  btab %7.2f us [%6.2f..%6.2f]  delta %+6.2f%%\n",
                    c.name, cold[0].med, cold[0].p25, cold[0].p75, cold[1].med, cold[1].p25, cold[1].p75,
                    100.0 * (cold[1].med - cold[0].med) / std::max(cold[0].med, 1e-3f));
    }

    wht_tbl.release();
    cudaFree(d_full); cudaFree(d_comp); cudaFree(d_x); cudaFree(d_x_mixed);
    cudaFree(d_ids); cudaFree(d_gates); cudaFree(d_grp); cudaFree(d_ng);
    cudaFree(d_btab); cudaFree(d_part); cudaFree(d_out0); cudaFree(d_out1);
    std::printf("\nSUMMARY KIMI_TURBO_FC1_BTAB: %s (%u failed)\n", fails == 0u ? "PASS" : "FAIL", fails);
    return (fails == 0u) ? 0 : 1;
}
