// test_kda_fp16_ab.cu — one-GPU single-binary A/B of KIMI_TURBO_KDA_FP16 (single-pass FP16 MMA across
// intra-chunk, 48-CTA inter-chunk with FP32 state, and final Y) against exact 3-pass split-FP16 in
// prefill_v7/kda_wy_v7.cu. Synthetic inputs (no model files needed).
//
// Reports relative L2 error, max abs error and cosine similarity for both Y output and final kda_state
// (informational for --turbo; fails on NaN/Inf or excessive drift), kernel attributes (regs/SMEM/blocks/SM),
// and ABBA-interleaved timing (median of 15 after 3 warm-ups, warm and cold L2) for both intra-only and full
// 3-stage WY prefill across M = {64, 137, 384, 1024, 4096}.
//
// Build & run:
//   make -C prefill_v7 build/test_kda_fp16_ab && ./prefill_v7/build/test_kda_fp16_ab [runs (default 15)]
#undef KIMI_TURBO_KDA_FP16  // the A/B always compiles the FP16 arm, whatever EXTRA_CXXFLAGS says
#define KIMI_TURBO_KDA_FP16 1
#define KIMI_KDA_FP16_AB_TEST 1

#include "kda_wy_v7.cu"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

constexpr uint32_t WARMUPS = 3u;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1ull) {}
    uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return uint32_t(s >> 11); }
    float uniform_signed(float a) { return (float(next() & 0xFFFFFFu) / 8388607.5f - 1.0f) * a; }
    float uniform_pos(float lo, float hi) { return lo + (float(next() & 0xFFFFFFu) / 16777215.0f) * (hi - lo); }
};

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

template <typename Kernel>
void occ_line(const char* name, Kernel kernel, size_t dyn_smem) {
    if (dyn_smem > 0u) {
        CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(dyn_smem)));
    }
    cudaFuncAttributes fa{};
    int blocks = 0;
    CK(cudaFuncGetAttributes(&fa, kernel));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 256, dyn_smem));
    std::printf("  %-46s %3d regs %6zu B smem %d blocks/SM\n",
                name, fa.numRegs, fa.sharedSizeBytes + dyn_smem, blocks);
}

}  // namespace

int main(int argc, char** argv) {
    const uint32_t runs = (argc > 1) ? uint32_t(std::max(9, std::atoi(argv[1]))) : 15u;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (sm_%d%d, %d SMs, L2 %d KiB), %u timed runs after %u warm-ups, ABBA\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize >> 10, runs, WARMUPS);

    std::printf("Kernel attributes (256 threads/block):\n");
    occ_line("kda_wy_intra_chunk (split-FP16)",       kimi_v7::kda_wy_intra_chunk_kernel, sizeof(kimi_v7::WyIntraSmem));
    occ_line("kda_wy_intra_fp16 (1-pass FP16)",       kimi_v7::kda_wy_intra_fp16_kernel, 0u);
    occ_line("kda_wy_inter48 (split-FP16)",           kimi_v7::kda_wy_inter_chunk_state_48cta_kernel, sizeof(kimi_v7::WyInterSmem48));
    occ_line("kda_wy_inter48_fp16 (1-pass FP16)",     kimi_v7::kda_wy_inter_chunk_state_48cta_fp16_kernel, 0u);
    occ_line("kda_wy_final_y<true> (split-FP16)",     kimi_v7::kda_wy_final_y_kernel<true>, 0u);
    occ_line("kda_wy_final_y_fp16<true> (1-pass)",    kimi_v7::kda_wy_final_y_fp16_kernel<true>, 0u);

    constexpr uint32_t MAX_M = 4096u;
    constexpr size_t kTokN   = size_t(MAX_M) * KIMI_KDA_OUT_TP6;
    constexpr size_t kRateN  = size_t(MAX_M) * KIMI_HEADS_TP6;
    constexpr size_t kStateN = size_t(KIMI_HEADS_TP6) * KIMI_HEAD_DIM * KIMI_HEAD_DIM;

    Rng rng(404);
    std::vector<float> h_q(kTokN), h_k(kTokN), h_v(kTokN), h_g(kTokN), h_rate(kRateN), h_s0(kStateN);
    for (uint32_t r = 0u; r < MAX_M; r++) {
        for (uint32_t h = 0u; h < KIMI_HEADS_TP6; h++) {
            double nq = 0.0, nk = 0.0;
            for (uint32_t d = 0u; d < KIMI_HEAD_DIM; d++) {
                const size_t i = size_t(r) * KIMI_KDA_OUT_TP6 + h * KIMI_HEAD_DIM + d;
                h_q[i] = rng.uniform_signed(1.0f);
                h_k[i] = rng.uniform_signed(1.0f);
                h_v[i] = rng.uniform_signed(0.5f);
                h_g[i] = rng.uniform_pos(-1.5f, -0.02f);
                nq += double(h_q[i]) * h_q[i];
                nk += double(h_k[i]) * h_k[i];
            }
            const float iq = 1.0f / (std::sqrt(float(nq)) * 8.0f + 1e-6f);
            const float ik = 1.0f / (std::sqrt(float(nk)) + 1e-6f);
            for (uint32_t d = 0u; d < KIMI_HEAD_DIM; d++) {
                const size_t i = size_t(r) * KIMI_KDA_OUT_TP6 + h * KIMI_HEAD_DIM + d;
                h_q[i] *= iq;
                h_k[i] *= ik;
            }
            h_rate[size_t(r) * KIMI_HEADS_TP6 + h] = rng.uniform_pos(0.05f, 0.85f);
        }
    }
    for (auto& x : h_s0) x = rng.uniform_signed(0.2f);

    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr, *d_rate = nullptr;
    float *d_s0 = nullptr, *d_s1 = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
    CK(cudaMalloc(&d_q, kTokN * 4u));
    CK(cudaMalloc(&d_k, kTokN * 4u));
    CK(cudaMalloc(&d_v, kTokN * 4u));
    CK(cudaMalloc(&d_g, kTokN * 4u));
    CK(cudaMalloc(&d_rate, kRateN * 4u));
    CK(cudaMalloc(&d_s0, kStateN * 4u));
    CK(cudaMalloc(&d_s1, kStateN * 4u));
    CK(cudaMalloc(&d_y0, kTokN * 4u));
    CK(cudaMalloc(&d_y1, kTokN * 4u));
    CK(cudaMemcpy(d_q, h_q.data(), kTokN * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_k, h_k.data(), kTokN * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_v, h_v.data(), kTokN * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_g, h_g.data(), kTokN * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rate, h_rate.data(), kRateN * 4u, cudaMemcpyHostToDevice));

    kimi_v7::KdaWyScratch sc{};
    if (!sc.alloc()) { std::fprintf(stderr, "KdaWyScratch alloc failed\n"); return 2; }

    L2Flusher fl;
    fl.init();

    const uint32_t ms[] = {64u, 137u, 384u, 1024u, 4096u};
    uint32_t fails = 0u;
    for (uint32_t M : ms) {
        CK(cudaMemcpy(d_s0, h_s0.data(), kStateN * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_s1, h_s0.data(), kStateN * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_y0, 0, size_t(M) * KIMI_KDA_OUT_TP6 * 4u));
        CK(cudaMemset(d_y1, 0, size_t(M) * KIMI_KDA_OUT_TP6 * 4u));

        if (!kimi_v7::launch_kda_wy_recurrence_only_v7(d_q, d_k, d_v, d_g, d_rate, d_s0, d_y0, M, sc, 0, 1, 0u) ||
            !kimi_v7::launch_kda_wy_recurrence_only_v7(d_q, d_k, d_v, d_g, d_rate, d_s1, d_y1, M, sc, 0, 1, 1u)) {
            std::fprintf(stderr, "FAIL: launch failed at M=%u\n", M);
            return 1;
        }
        CK(cudaDeviceSynchronize());

        std::vector<float> y0(size_t(M) * KIMI_KDA_OUT_TP6), y1(y0.size());
        std::vector<float> s0(kStateN), s1(kStateN);
        CK(cudaMemcpy(y0.data(), d_y0, y0.size() * 4u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y1.data(), d_y1, y1.size() * 4u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s0.data(), d_s0, s0.size() * 4u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s1.data(), d_s1, s1.size() * 4u, cudaMemcpyDeviceToHost));

        Err ey = compare_f32(y0, y1);
        Err es = compare_f32(s0, s1);
        const bool ok = (ey.nonfin == 0u && es.nonfin == 0u && ey.rel_l2 <= 0.02 && es.rel_l2 <= 0.02);
        if (!ok) fails++;
        std::printf("  M=%-4u Y: rel_l2=%.5f max_abs=%.5f cos=%.6f | S: rel_l2=%.5f max_abs=%.5f cos=%.6f %s\n",
                    M, ey.rel_l2, ey.max_abs, ey.cos_sim, es.rel_l2, es.max_abs, es.cos_sim, ok ? "OK" : "FAIL");

        auto launch_full = [&](int v) {
            if (!kimi_v7::launch_kda_wy_recurrence_only_v7(
                    d_q, d_k, d_v, d_g, d_rate, v ? d_s1 : d_s0, v ? d_y1 : d_y0, M, sc, 0, 1, uint32_t(v))) {
                std::fprintf(stderr, "FAIL: timed launch failed (v=%d, M=%u)\n", v, M);
                std::exit(2);
            }
        };
        Stats w_full[2], c_full[2];
        time_ab(launch_full, runs, false, fl, w_full);
        time_ab(launch_full, runs, true, fl, c_full);
        std::printf("  M=%-4u full  warm split %8.1f us [%7.1f..%7.1f]  fp16 %8.1f us [%7.1f..%7.1f]  delta %+6.2f%%\n",
                    M, w_full[0].med, w_full[0].p25, w_full[0].p75, w_full[1].med, w_full[1].p25, w_full[1].p75,
                    100.0 * (w_full[1].med - w_full[0].med) / std::max(w_full[0].med, 1e-3f));
        std::printf("  M=%-4u full  cold split %8.1f us [%7.1f..%7.1f]  fp16 %8.1f us [%7.1f..%7.1f]  delta %+6.2f%%\n",
                    M, c_full[0].med, c_full[0].p25, c_full[0].p75, c_full[1].med, c_full[1].p25, c_full[1].p75,
                    100.0 * (c_full[1].med - c_full[0].med) / std::max(c_full[0].med, 1e-3f));
    }

    // Also test the production fused <true> output path (launch_kda_wy_prefill_v7: BF16 + MXFP8 + state).
    {
        auto to_bf16 = [](float f) -> __nv_bfloat16 { return __float2bfloat16_rn(f); };
        auto from_bf16 = [](uint16_t b) -> float {
            uint32_t u = uint32_t(b) << 16u;
            float f = 0.0f;
            std::memcpy(&f, &u, 4u);
            return f;
        };
        auto decode_e4m3_ue8m0 = [](uint8_t q, uint8_t sc_byte) -> float {
            const float sign = (q & 0x80u) ? -1.0f : 1.0f;
            const int exp = int((q >> 3u) & 0xFu);
            const int man = int(q & 0x7u);
            float val = (exp == 0) ? (std::ldexp(float(man), -9)) : std::ldexp(1.0f + float(man) * 0.125f, exp - 7);
            const float scale = (sc_byte == 0u) ? 0.0f : std::ldexp(1.0f, int(sc_byte) - 127);
            return sign * val * scale;
        };

        constexpr uint32_t FM_MAX = 1024u;
        std::vector<__nv_bfloat16> h_qr(size_t(FM_MAX) * KIMI_KDA_OUT_TP6), h_kr(h_qr.size()),
            h_vr(h_qr.size()), h_gr(h_qr.size()), h_fb(h_qr.size());
        std::vector<__nv_bfloat16> h_br(size_t(FM_MAX) * KIMI_HEADS_TP6);
        std::vector<__nv_bfloat16> h_cq(KIMI_KDA_OUT_TP6 * 4u), h_ck(h_cq.size()), h_cv(h_cq.size());
        std::vector<__nv_bfloat16> h_on(KIMI_HEAD_DIM);
        std::vector<__nv_bfloat16> h_hist(3u * KIMI_KDA_OUT_TP6);
        std::vector<float> h_dtb(KIMI_KDA_OUT_TP6), h_alog(KIMI_HEADS_TP6);
        for (auto& x : h_qr) x = to_bf16(rng.uniform_signed(0.5f));
        for (auto& x : h_kr) x = to_bf16(rng.uniform_signed(0.5f));
        for (auto& x : h_vr) x = to_bf16(rng.uniform_signed(0.5f));
        for (auto& x : h_gr) x = to_bf16(rng.uniform_signed(1.0f));
        for (auto& x : h_fb) x = to_bf16(rng.uniform_signed(1.0f));
        for (auto& x : h_br) x = to_bf16(rng.uniform_signed(1.0f));
        for (auto& x : h_cq) x = to_bf16(rng.uniform_signed(0.3f));
        for (auto& x : h_ck) x = to_bf16(rng.uniform_signed(0.3f));
        for (auto& x : h_cv) x = to_bf16(rng.uniform_signed(0.3f));
        for (auto& x : h_on) x = to_bf16(rng.uniform_pos(0.5f, 1.5f));
        for (auto& x : h_hist) x = to_bf16(rng.uniform_signed(0.2f));
        for (auto& x : h_dtb) x = rng.uniform_signed(0.5f);
        for (auto& x : h_alog) x = rng.uniform_pos(-1.0f, 0.5f);

        __nv_bfloat16 *d_qr, *d_kr, *d_vr, *d_gr, *d_fb, *d_br, *d_cq, *d_ck, *d_cv, *d_on;
        __nv_bfloat16 *d_hq0, *d_hk0, *d_hv0, *d_hq1, *d_hk1, *d_hv1, *d_ob0, *d_ob1;
        float *d_dtb, *d_alog;
        uint8_t *d_fq0, *d_fs0, *d_fq1, *d_fs1;
        auto up = [](const auto& v, auto*& p) {
            CK(cudaMalloc(&p, v.size() * sizeof(v[0])));
            CK(cudaMemcpy(p, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice));
        };
        up(h_qr, d_qr); up(h_kr, d_kr); up(h_vr, d_vr); up(h_gr, d_gr); up(h_fb, d_fb); up(h_br, d_br);
        up(h_cq, d_cq); up(h_ck, d_ck); up(h_cv, d_cv); up(h_on, d_on);
        up(h_dtb, d_dtb); up(h_alog, d_alog);
        CK(cudaMalloc(&d_hq0, h_hist.size() * 2u)); CK(cudaMalloc(&d_hk0, h_hist.size() * 2u)); CK(cudaMalloc(&d_hv0, h_hist.size() * 2u));
        CK(cudaMalloc(&d_hq1, h_hist.size() * 2u)); CK(cudaMalloc(&d_hk1, h_hist.size() * 2u)); CK(cudaMalloc(&d_hv1, h_hist.size() * 2u));
        CK(cudaMalloc(&d_ob0, h_qr.size() * 2u));   CK(cudaMalloc(&d_ob1, h_qr.size() * 2u));
        CK(cudaMalloc(&d_fq0, h_qr.size()));        CK(cudaMalloc(&d_fq1, h_qr.size()));
        CK(cudaMalloc(&d_fs0, size_t(FM_MAX) * 64u)); CK(cudaMalloc(&d_fs1, size_t(FM_MAX) * 64u));

        for (uint32_t M : {137u, 1024u}) {
            CK(cudaMemcpy(d_s0, h_s0.data(), kStateN * 4u, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_s1, h_s0.data(), kStateN * 4u, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_hq0, h_hist.data(), h_hist.size() * 2u, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_hk0, h_hist.data(), h_hist.size() * 2u, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_hv0, h_hist.data(), h_hist.size() * 2u, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_hq1, h_hist.data(), h_hist.size() * 2u, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_hk1, h_hist.data(), h_hist.size() * 2u, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_hv1, h_hist.data(), h_hist.size() * 2u, cudaMemcpyHostToDevice));
            CK(cudaMemset(d_ob0, 0x7F, size_t(M) * KIMI_KDA_OUT_TP6 * 2u));
            CK(cudaMemset(d_ob1, 0xFF, size_t(M) * KIMI_KDA_OUT_TP6 * 2u));
            CK(cudaMemset(d_fq0, 0x7F, size_t(M) * KIMI_KDA_OUT_TP6));
            CK(cudaMemset(d_fq1, 0xFF, size_t(M) * KIMI_KDA_OUT_TP6));
            CK(cudaMemset(d_fs0, 0x7F, size_t(M) * 64u));
            CK(cudaMemset(d_fs1, 0xFF, size_t(M) * 64u));

            if (!kimi_v7::launch_kda_wy_prefill_v7(d_qr, d_kr, d_vr, d_gr, d_fb, d_br, d_cq, d_ck, d_cv,
                    d_dtb, d_alog, d_on, d_hq0, d_hk0, d_hv0, d_s0, d_ob0, d_fq0, d_fs0, M, sc, 0, 1, nullptr, 0u) ||
                !kimi_v7::launch_kda_wy_prefill_v7(d_qr, d_kr, d_vr, d_gr, d_fb, d_br, d_cq, d_ck, d_cv,
                    d_dtb, d_alog, d_on, d_hq1, d_hk1, d_hv1, d_s1, d_ob1, d_fq1, d_fs1, M, sc, 0, 1, nullptr, 1u)) {
                std::fprintf(stderr, "FAIL: fused launch_kda_wy_prefill_v7 failed at M=%u\n", M);
                return 1;
            }
            CK(cudaDeviceSynchronize());
            const size_t n = size_t(M) * KIMI_KDA_OUT_TP6;
            std::vector<uint16_t> hb0(n), hb1(n);
            std::vector<uint8_t> hq0(n), hq1(n), hs0(size_t(M) * 64u), hs1(size_t(M) * 64u);
            std::vector<float> fb0(n), fb1(n), ff0(n), ff1(n), s0(kStateN), s1(kStateN);
            CK(cudaMemcpy(hb0.data(), d_ob0, n * 2u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hb1.data(), d_ob1, n * 2u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hq0.data(), d_fq0, n, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hq1.data(), d_fq1, n, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hs0.data(), d_fs0, size_t(M) * 64u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hs1.data(), d_fs1, size_t(M) * 64u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(s0.data(), d_s0, kStateN * 4u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(s1.data(), d_s1, kStateN * 4u, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; i++) {
                fb0[i] = from_bf16(hb0[i]);
                fb1[i] = from_bf16(hb1[i]);
                ff0[i] = decode_e4m3_ue8m0(hq0[i], hs0[i >> 5u]);
                ff1[i] = decode_e4m3_ue8m0(hq1[i], hs1[i >> 5u]);
            }
            Err eb = compare_f32(fb0, fb1), ef = compare_f32(ff0, ff1), es = compare_f32(s0, s1);
            const bool ok = (eb.nonfin == 0u && ef.nonfin == 0u && es.nonfin == 0u &&
                             eb.rel_l2 <= 0.02 && ef.rel_l2 <= 0.03 && es.rel_l2 <= 0.02);
            if (!ok) fails++;
            std::printf("  M=%-4u fused<true> BF16 rel_l2=%.5f | FP8 rel_l2=%.5f | S rel_l2=%.5f %s\n",
                        M, eb.rel_l2, ef.rel_l2, es.rel_l2, ok ? "OK" : "FAIL");
        }
        cudaFree(d_qr); cudaFree(d_kr); cudaFree(d_vr); cudaFree(d_gr); cudaFree(d_fb); cudaFree(d_br);
        cudaFree(d_cq); cudaFree(d_ck); cudaFree(d_cv); cudaFree(d_on); cudaFree(d_dtb); cudaFree(d_alog);
        cudaFree(d_hq0); cudaFree(d_hk0); cudaFree(d_hv0); cudaFree(d_hq1); cudaFree(d_hk1); cudaFree(d_hv1);
        cudaFree(d_ob0); cudaFree(d_ob1); cudaFree(d_fq0); cudaFree(d_fq1); cudaFree(d_fs0); cudaFree(d_fs1);
    }

    sc.free();
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_rate);
    cudaFree(d_s0); cudaFree(d_s1); cudaFree(d_y0); cudaFree(d_y1);
    std::printf("\nSUMMARY KIMI_TURBO_KDA_FP16: %s (%u failed)\n", fails == 0u ? "PASS" : "FAIL", fails);
    return (fails == 0u) ? 0 : 1;
}
