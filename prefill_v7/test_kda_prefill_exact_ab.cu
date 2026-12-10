// prefill_v7/test_kda_prefill_exact_ab.cu — Single-binary 1-GPU A/B test for KIMI_PREFILL_KDA_SMEM_OPT.
// Links both compiled production builds of kda_wy_v7.cu (KIMI_PREFILL_KDA_SMEM_OPT=0 at 93,440 B / 1 CTA/SM
// vs KIMI_PREFILL_KDA_SMEM_OPT=1 at 49,152 B / 2 CTAs/SM) side by side in one binary.
//
// Byte-for-byte (0 ULP) equality on isolated intra-chunk outputs (M_sub <= KDA_WY_MAX_SUB = 384)
// AND full slabbed E2E launch_kda_wy_prefill_v7 (M = 193, 384, 1024, 2048), plus occupancy report
// and interleaved warm/cold timing (3 warmups, median of N runs). Needs 1 GPU; no model files.
//
// Usage:
//   make -C prefill_v7 build/test_kda_prefill_exact_ab && ./prefill_v7/build/test_kda_prefill_exact_ab [runs=15]
#include "test_kda_ab_inst.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));      \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

using namespace kimi_v7;

constexpr uint32_t W = KIMI_KDA_OUT_TP6;

struct Rng {
    uint64_t s;
    uint32_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return uint32_t((z ^ (z >> 31)) >> 32);
    }
    float uni(float lo, float hi) { return lo + (hi - lo) * float(next() >> 8) * (1.0f / 16777216.0f); }
};

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

template <typename T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    void alloc(size_t count) { n = count; CK(cudaMalloc(&p, n * sizeof(T))); }
    void up(const std::vector<T>& h, cudaStream_t st) {
        CK(cudaMemcpyAsync(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
    }
    void poison(uint8_t byte, cudaStream_t st) { CK(cudaMemsetAsync(p, int(byte), n * sizeof(T), st)); }
    ~Dev() { if (p) cudaFree(p); }
};

void fill_bf16(Dev<uint16_t>& d, size_t n, Rng& rng, float lo, float hi, cudaStream_t st) {
    std::vector<uint16_t> h(n);
    for (auto& x : h) x = f2bf(rng.uni(lo, hi));
    d.alloc(n); d.up(h, st);
}

void fill_f32(Dev<float>& d, size_t n, Rng& rng, float lo, float hi, cudaStream_t st) {
    std::vector<float> h(n);
    for (auto& x : h) x = rng.uni(lo, hi);
    d.alloc(n); d.up(h, st);
}

template <typename T>
bool same_buf(const char* name, const T* d_ref, const T* d_got, size_t count) {
    std::vector<T> a(count), b(count);
    CK(cudaMemcpy(a.data(), d_ref, count * sizeof(T), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), d_got, count * sizeof(T), cudaMemcpyDeviceToHost));
    const auto* ea = reinterpret_cast<const unsigned char*>(a.data());
    const auto* eb = reinterpret_cast<const unsigned char*>(b.data());
    const size_t bytes = count * sizeof(T);
    if (std::memcmp(ea, eb, bytes) == 0) return true;
    size_t i = 0;
    while (ea[i] == eb[i]) ++i;
    std::fprintf(stderr, "  [FAIL] %s byte %zu: expected 0x%02x, got 0x%02x\n",
                 name, i, unsigned(ea[i]), unsigned(eb[i]));
    return false;
}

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

template <typename Fn>
void time_ab(Fn fn, int runs, bool cold, L2Flusher& fl, cudaStream_t st, Stats out[2]) {
    for (int w = 0; w < 3; w++) { fn(0); fn(1); }
    CK(cudaStreamSynchronize(st));
    std::vector<float> t[2];
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int i = 0; i < runs; i++) {
        int order[2] = {i & 1, (i & 1) ^ 1};
        for (int k = 0; k < 2; k++) {
            int v = order[k];
            if (cold) fl.flush(st);
            CK(cudaEventRecord(e0, st));
            fn(v);
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t[v].push_back(ms * 1000.0f);
        }
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    out[0] = summarize(t[0]);
    out[1] = summarize(t[1]);
}

}  // namespace

int main(int argc, char** argv) {
    const int runs = (argc > 1) ? std::max(5, std::atoi(argv[1])) : 15;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)  runs=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, runs);

    const KdaPrefillAbOps& off_ops = kda_prefill_ab_off();
    const KdaPrefillAbOps& opt_ops = kda_prefill_ab_opt();
    std::printf("Kernel occupancy & attributes:\n");
    if (!off_ops.report_and_init() || !opt_ops.report_and_init()) {
        std::fprintf(stderr, "FAIL: report_and_init failed\n");
        return 2;
    }

    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    Rng rng{0xBEEF2026ull};

    constexpr uint32_t MAX_M = 2048u;
    Dev<uint16_t> q_raw, k_raw, v_raw, g_raw, fb_raw, b_raw, cq, ck, cv, onorm, hist_init;
    Dev<float> dt_bias, a_log, state_init;
    fill_bf16(q_raw, size_t(MAX_M) * W, rng, -2.0f, 2.0f, st);
    fill_bf16(k_raw, size_t(MAX_M) * W, rng, -2.0f, 2.0f, st);
    fill_bf16(v_raw, size_t(MAX_M) * W, rng, -2.0f, 2.0f, st);
    fill_bf16(g_raw, size_t(MAX_M) * W, rng, -2.0f, 2.0f, st);
    fill_bf16(fb_raw, size_t(MAX_M) * W, rng, -3.0f, 3.0f, st);
    fill_bf16(b_raw, size_t(MAX_M) * KIMI_HEADS_TP6, rng, -3.0f, 3.0f, st);
    fill_bf16(cq, size_t(W) * 4u, rng, -0.5f, 0.5f, st);
    fill_bf16(ck, size_t(W) * 4u, rng, -0.5f, 0.5f, st);
    fill_bf16(cv, size_t(W) * 4u, rng, -0.5f, 0.5f, st);
    fill_bf16(onorm, KIMI_HEAD_DIM, rng, 0.5f, 1.5f, st);
    fill_bf16(hist_init, 9ull * W, rng, -2.0f, 2.0f, st);
    fill_f32(dt_bias, W, rng, -0.5f, 0.5f, st);
    fill_f32(a_log, KIMI_HEADS_TP6, rng, -1.0f, 1.0f, st);
    fill_f32(state_init, size_t(KIMI_HEADS_TP6) * 16384u, rng, -0.2f, 0.2f, st);

    KdaWyScratch sc0{}, sc1{};
    if (!off_ops.alloc_sc(sc0) || !opt_ops.alloc_sc(sc1)) {
        std::fprintf(stderr, "FAIL: KdaWyScratch::alloc failed\n");
        return 2;
    }

    auto bf  = [](const uint16_t* p) { return reinterpret_cast<const __nv_bfloat16*>(p); };
    auto bfm = [](uint16_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); };

    // 1. Isolated intra-chunk 0-ULP parity (strictly within KDA_WY_MAX_SUB = 384)
    for (uint32_t M_sub : {17u, 64u, 193u, 256u, KDA_WY_MAX_SUB}) {
        const uint32_t n_chk = (M_sub + KDA_WY_CHUNK - 1u) / KDA_WY_CHUNK;
        const size_t n_tok = size_t(n_chk) * KIMI_HEADS_TP6 * 64u * 128u;
        const size_t n_p   = size_t(n_chk) * KIMI_HEADS_TP6 * 64u * 64u;
        const size_t n_eg  = size_t(n_chk) * KIMI_HEADS_TP6 * 128u;
        CK(cudaMemsetAsync(sc0.w_buf, 0x7F, n_tok * 4u, st));
        CK(cudaMemsetAsync(sc1.w_buf, 0xFF, n_tok * 4u, st));
        CK(cudaMemsetAsync(sc0.u_buf, 0x7F, n_tok * 4u, st));
        CK(cudaMemsetAsync(sc1.u_buf, 0xFF, n_tok * 4u, st));
        CK(cudaMemsetAsync(sc0.p_buf, 0x7F, n_p * 4u, st));
        CK(cudaMemsetAsync(sc1.p_buf, 0xFF, n_p * 4u, st));
        CK(cudaMemsetAsync(sc0.k_dec, 0x7F, n_tok * 4u, st));
        CK(cudaMemsetAsync(sc1.k_dec, 0xFF, n_tok * 4u, st));
        CK(cudaMemsetAsync(sc0.q_dec, 0x7F, n_tok * 4u, st));
        CK(cudaMemsetAsync(sc1.q_dec, 0xFF, n_tok * 4u, st));
        CK(cudaMemsetAsync(sc0.exp_g63, 0x7F, n_eg * 4u, st));
        CK(cudaMemsetAsync(sc1.exp_g63, 0xFF, n_eg * 4u, st));

        if (!off_ops.run_prep_and_intra(bf(q_raw.p), bf(k_raw.p), bf(v_raw.p), bf(fb_raw.p), bf(b_raw.p),
                                        bf(cq.p), bf(ck.p), bf(cv.p), dt_bias.p, a_log.p,
                                        bf(hist_init.p), bf(hist_init.p + 3u * W), bf(hist_init.p + 6u * W),
                                        sc0, M_sub, true, st) ||
            !opt_ops.run_prep_and_intra(bf(q_raw.p), bf(k_raw.p), bf(v_raw.p), bf(fb_raw.p), bf(b_raw.p),
                                        bf(cq.p), bf(ck.p), bf(cv.p), dt_bias.p, a_log.p,
                                        bf(hist_init.p), bf(hist_init.p + 3u * W), bf(hist_init.p + 6u * W),
                                        sc1, M_sub, true, st)) {
            std::fprintf(stderr, "FAIL intra launch at M_sub=%u\n", M_sub);
            return 2;
        }
        CK(cudaStreamSynchronize(st));

        bool ok = same_buf("w_buf", sc0.w_buf, sc1.w_buf, n_tok) &&
                  same_buf("u_buf", sc0.u_buf, sc1.u_buf, n_tok) &&
                  same_buf("p_buf", sc0.p_buf, sc1.p_buf, n_p) &&
                  same_buf("k_dec", sc0.k_dec, sc1.k_dec, n_tok) &&
                  same_buf("q_dec", sc0.q_dec, sc1.q_dec, n_tok) &&
                  same_buf("exp_g63", sc0.exp_g63, sc1.exp_g63, n_eg);
        if (!ok) {
            std::fprintf(stderr, "FAIL intra-chunk parity at M_sub=%u\n", M_sub);
            return 1;
        }
    }
    std::printf("[PASS] Intra-chunk exact 0-ULP parity (M_sub=17, 64, 193, 256, 384; all 6 outputs)\n");

    // 2. Full production E2E launch_kda_wy_prefill_v7 0-ULP parity (multi-slab up to M=2048)
    Dev<uint16_t> out0, out1, hist0, hist1;
    Dev<uint8_t> fp8_0, fp8_1, sc_0, sc_1;
    Dev<float> st0, st1;
    out0.alloc(size_t(MAX_M) * W); out1.alloc(size_t(MAX_M) * W);
    fp8_0.alloc(size_t(MAX_M) * W); fp8_1.alloc(size_t(MAX_M) * W);
    sc_0.alloc(size_t(MAX_M) * (W / 32u)); sc_1.alloc(size_t(MAX_M) * (W / 32u));
    hist0.alloc(9ull * W); hist1.alloc(9ull * W);
    st0.alloc(state_init.n); st1.alloc(state_init.n);

    for (uint32_t M : {193u, KDA_WY_MAX_SUB, 1024u, 2048u}) {
        CK(cudaMemcpyAsync(st0.p, state_init.p, state_init.n * 4u, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(st1.p, state_init.p, state_init.n * 4u, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(hist0.p, hist_init.p, hist_init.n * 2u, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(hist1.p, hist_init.p, hist_init.n * 2u, cudaMemcpyDeviceToDevice, st));
        out0.poison(0x7F, st); out1.poison(0xFF, st);
        fp8_0.poison(0x7F, st); fp8_1.poison(0xFF, st);
        sc_0.poison(0x7F, st); sc_1.poison(0xFF, st);

        if (!off_ops.run_prefill_e2e(bf(q_raw.p), bf(k_raw.p), bf(v_raw.p), bf(g_raw.p),
                                     bf(fb_raw.p), bf(b_raw.p), bf(cq.p), bf(ck.p), bf(cv.p),
                                     dt_bias.p, a_log.p, bf(onorm.p),
                                     bfm(hist0.p), bfm(hist0.p + 3u * W), bfm(hist0.p + 6u * W),
                                     st0.p, bfm(out0.p), fp8_0.p, sc_0.p, M, sc0, st) ||
            !opt_ops.run_prefill_e2e(bf(q_raw.p), bf(k_raw.p), bf(v_raw.p), bf(g_raw.p),
                                     bf(fb_raw.p), bf(b_raw.p), bf(cq.p), bf(ck.p), bf(cv.p),
                                     dt_bias.p, a_log.p, bf(onorm.p),
                                     bfm(hist1.p), bfm(hist1.p + 3u * W), bfm(hist1.p + 6u * W),
                                     st1.p, bfm(out1.p), fp8_1.p, sc_1.p, M, sc1, st)) {
            std::fprintf(stderr, "FAIL E2E production launch at M=%u\n", M);
            return 2;
        }
        CK(cudaStreamSynchronize(st));
        bool ok = same_buf("out_bf16", out0.p, out1.p, size_t(M) * W) &&
                  same_buf("out_fp8", fp8_0.p, fp8_1.p, size_t(M) * W) &&
                  same_buf("out_scales", sc_0.p, sc_1.p, size_t(M) * (W / 32u)) &&
                  same_buf("kda_state", st0.p, st1.p, st0.n) &&
                  same_buf("conv_hist", hist0.p, hist1.p, hist0.n);
        if (!ok) {
            std::fprintf(stderr, "FAIL E2E parity at M=%u\n", M);
            return 1;
        }
    }
    std::printf("[PASS] Production launch_kda_wy_prefill_v7 exact 0-ULP parity (M=193, 384, 1024, 2048)\n");

    // 3. Interleaved A/B timing (isolated intra-chunk <= KDA_WY_MAX_SUB & full production E2E)
    L2Flusher fl;
    fl.init();

    std::printf("\nIsolated intra-chunk A/B (base 93 KB 1-CTA/SM vs opt 48 KB 2-CTA/SM):\n");
    for (uint32_t M_sub : {128u, 256u, KDA_WY_MAX_SUB}) {
        if (!off_ops.run_prep_and_intra(bf(q_raw.p), bf(k_raw.p), bf(v_raw.p), bf(fb_raw.p), bf(b_raw.p),
                                        bf(cq.p), bf(ck.p), bf(cv.p), dt_bias.p, a_log.p,
                                        bf(hist_init.p), bf(hist_init.p + 3u * W), bf(hist_init.p + 6u * W),
                                        sc0, M_sub, true, st) ||
            !opt_ops.run_prep_and_intra(bf(q_raw.p), bf(k_raw.p), bf(v_raw.p), bf(fb_raw.p), bf(b_raw.p),
                                        bf(cq.p), bf(ck.p), bf(cv.p), dt_bias.p, a_log.p,
                                        bf(hist_init.p), bf(hist_init.p + 3u * W), bf(hist_init.p + 6u * W),
                                        sc1, M_sub, true, st)) {
            std::fprintf(stderr, "FAIL prep before intra bench\n");
            return 2;
        }
        CK(cudaStreamSynchronize(st));

        auto launch_intra = [&](int v) {
            bool ok = (v == 0)
                ? off_ops.run_prep_and_intra(nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, sc0, M_sub, false, st)
                : opt_ops.run_prep_and_intra(nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, sc1, M_sub, false, st);
            if (!ok) { std::fprintf(stderr, "FAIL timed intra launch\n"); std::exit(2); }
        };
        Stats warm[2], cold[2];
        time_ab(launch_intra, runs, false, fl, st, warm);
        time_ab(launch_intra, runs, true, fl, st, cold);
        std::printf("  intra M=%-4u warm  base %7.1f us [%6.1f..%6.1f]  opt %7.1f us [%6.1f..%6.1f]  delta %+6.2f%%\n",
                    M_sub, warm[0].med, warm[0].p25, warm[0].p75, warm[1].med, warm[1].p25, warm[1].p75,
                    100.0 * (warm[1].med - warm[0].med) / std::max(warm[0].med, 1e-3f));
        std::printf("  intra M=%-4u cold  base %7.1f us [%6.1f..%6.1f]  opt %7.1f us [%6.1f..%6.1f]  delta %+6.2f%%\n",
                    M_sub, cold[0].med, cold[0].p25, cold[0].p75, cold[1].med, cold[1].p25, cold[1].p75,
                    100.0 * (cold[1].med - cold[0].med) / std::max(cold[0].med, 1e-3f));
    }

    std::printf("\nProduction launch_kda_wy_prefill_v7 E2E A/B (multi-slab):\n");
    for (uint32_t M : {KDA_WY_MAX_SUB, 1024u, 2048u}) {
        auto launch_e2e = [&](int v) {
            const KdaPrefillAbOps& ops = v ? opt_ops : off_ops;
            bool ok = ops.run_prefill_e2e(
                bf(q_raw.p), bf(k_raw.p), bf(v_raw.p), bf(g_raw.p),
                bf(fb_raw.p), bf(b_raw.p), bf(cq.p), bf(ck.p), bf(cv.p),
                dt_bias.p, a_log.p, bf(onorm.p),
                v ? bfm(hist1.p) : bfm(hist0.p),
                v ? bfm(hist1.p + 3u * W) : bfm(hist0.p + 3u * W),
                v ? bfm(hist1.p + 6u * W) : bfm(hist0.p + 6u * W),
                v ? st1.p : st0.p,
                v ? bfm(out1.p) : bfm(out0.p),
                v ? fp8_1.p : fp8_0.p,
                v ? sc_1.p : sc_0.p,
                M, v ? sc1 : sc0, st);
            if (!ok) { std::fprintf(stderr, "FAIL timed E2E launch\n"); std::exit(2); }
        };
        Stats warm[2], cold[2];
        time_ab(launch_e2e, runs, false, fl, st, warm);
        time_ab(launch_e2e, runs, true, fl, st, cold);
        std::printf("  e2e   M=%-4u warm  base %7.1f us [%6.1f..%6.1f]  opt %7.1f us [%6.1f..%6.1f]  delta %+6.2f%%\n",
                    M, warm[0].med, warm[0].p25, warm[0].p75, warm[1].med, warm[1].p25, warm[1].p75,
                    100.0 * (warm[1].med - warm[0].med) / std::max(warm[0].med, 1e-3f));
        std::printf("  e2e   M=%-4u cold  base %7.1f us [%6.1f..%6.1f]  opt %7.1f us [%6.1f..%6.1f]  delta %+6.2f%%\n",
                    M, cold[0].med, cold[0].p25, cold[0].p75, cold[1].med, cold[1].p25, cold[1].p75,
                    100.0 * (cold[1].med - cold[0].med) / std::max(cold[0].med, 1e-3f));
    }

    off_ops.free_sc(sc0);
    opt_ops.free_sc(sc1);
    CK(cudaStreamDestroy(st));
    return 0;
}
