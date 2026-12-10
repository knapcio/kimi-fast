// prefill_v7/test_kda_prefill_exact_ab.cu — Single-binary 1-GPU A/B test for KIMI_PREFILL_KDA_SMEM_OPT.
// Compares exact 93,440 B (1 CTA/SM) kda_wy_intra_chunk_kernel against exact 49,152 B (2 CTAs/SM)
// kda_wy_intra_chunk_opt_kernel on isolated intra-chunk outputs AND full E2E prefill KDA.
//
// Byte-for-byte (0 ULP) equality + occupancy report + interleaved warm/cold timing (3 warmups,
// median of N runs). Needs 1 GPU; no model files.
//
// Usage:
//   make -C prefill_v7 build/test_kda_prefill_exact_ab && ./prefill_v7/build/test_kda_prefill_exact_ab [runs=15]
#define KIMI_PREFILL_KDA_SMEM_OPT 0
#define KIMI_PREFILL_KDA_SMEM_OPT_AB 1
#include "kda_wy_v7.cu"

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
    std::vector<T> down(size_t count) const {
        std::vector<T> h(count);
        CK(cudaMemcpy(h.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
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

bool launch_prefill_e2e_variant(
    bool opt_intra,
    const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw, const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
    const float* dt_bias, const float* a_log, const __nv_bfloat16* o_norm,
    __nv_bfloat16* hist_q, __nv_bfloat16* hist_k, __nv_bfloat16* hist_v,
    float* kda_state, __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_sc,
    uint32_t M, KdaWyScratch& sc, cudaStream_t st)
{
    for (uint32_t off = 0u, M_sub = 0u; off < M; off += M_sub) {
        M_sub = (off + KDA_WY_MAX_SUB <= M) ? KDA_WY_MAX_SUB : (M - off);
        uint32_t n_chk = (M_sub + KDA_WY_CHUNK - 1u) / KDA_WY_CHUNK;
        uint64_t row_off = uint64_t(off) * W;
        uint32_t prep_y = (M_sub + 7u) / 8u;
        kda_wy_prep_kernel<<<dim3(KIMI_HEADS_TP6, prep_y), 128, 0, st>>>(
            q_raw, k_raw, v_raw, fb_raw + row_off, b_raw + uint64_t(off) * KIMI_HEADS_TP6,
            conv_q, conv_k, conv_v, dt_bias, a_log, hist_q, hist_k, hist_v,
            sc.q_prep, sc.k_prep, sc.v_prep, sc.g_log, sc.rate_prep, off, M_sub);
        if (opt_intra) {
            kda_wy_intra_chunk_opt_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, sizeof(WyIntraSmemOpt), st>>>(
                sc.q_prep, sc.k_prep, sc.v_prep, sc.g_log, sc.rate_prep,
                sc.w_buf, sc.u_buf, sc.p_buf, sc.k_dec, sc.q_dec, sc.exp_g63, M_sub, n_chk);
        } else {
            kda_wy_intra_chunk_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, sizeof(WyIntraSmem), st>>>(
                sc.q_prep, sc.k_prep, sc.v_prep, sc.g_log, sc.rate_prep,
                sc.w_buf, sc.u_buf, sc.p_buf, sc.k_dec, sc.q_dec, sc.exp_g63, M_sub, n_chk);
        }
        kda_wy_inter_chunk_state_48cta_kernel<<<dim3(3u, KIMI_HEADS_TP6), 256, sizeof(WyInterSmem48), st>>>(
            sc.w_buf, sc.u_buf, sc.k_dec, sc.q_dec, sc.exp_g63,
            kda_state, sc.y_tmp, M_sub, n_chk);
        kda_wy_final_y_kernel<true><<<dim3(n_chk, KIMI_HEADS_TP6), 256, 0, st>>>(
            sc.p_buf, sc.u_buf, sc.y_tmp, g_raw + row_off, o_norm,
            out_bf16 + row_off, out_fp8 + row_off, out_sc + uint64_t(off) * (W / 32u), M_sub, n_chk);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    kda_wy_update_conv_hist_kernel<<<W / 256u, 256, 0, st>>>(q_raw, k_raw, v_raw, hist_q, hist_k, hist_v, M);
    return cudaGetLastError() == cudaSuccess;
}

void report_kernel(const char* name, const void* fn, size_t dyn_smem) {
    cudaFuncAttributes attr{};
    CK(cudaFuncGetAttributes(&attr, fn));
    int active_blocks = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, fn, 256, dyn_smem));
    std::printf("  %-32s dyn_smem=%5zu B  regs=%3d  local=%4zu B  active_ctas/SM=%d\n",
                name, dyn_smem, attr.numRegs, attr.localSizeBytes, active_blocks);
}

}  // namespace

int main(int argc, char** argv) {
    const int runs = (argc > 1) ? std::max(5, std::atoi(argv[1])) : 15;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)  runs=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, runs);

    if (!ensure_smem_optin(reinterpret_cast<const void*>(kda_wy_intra_chunk_kernel), sizeof(WyIntraSmem)) ||
        !ensure_smem_optin(reinterpret_cast<const void*>(kda_wy_intra_chunk_opt_kernel), sizeof(WyIntraSmemOpt)) ||
        !ensure_smem_optin(reinterpret_cast<const void*>(kda_wy_inter_chunk_state_48cta_kernel), sizeof(WyInterSmem48))) {
        std::fprintf(stderr, "FAIL: ensure_smem_optin failed\n");
        return 2;
    }
    std::printf("Kernel occupancy & attributes:\n");
    report_kernel("kda_wy_intra_chunk_kernel",     reinterpret_cast<const void*>(kda_wy_intra_chunk_kernel),     sizeof(WyIntraSmem));
    report_kernel("kda_wy_intra_chunk_opt_kernel", reinterpret_cast<const void*>(kda_wy_intra_chunk_opt_kernel), sizeof(WyIntraSmemOpt));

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

    KdaWyScratch sc0, sc1;
    if (!sc0.alloc() || !sc1.alloc()) {
        std::fprintf(stderr, "FAIL: KdaWyScratch::alloc failed\n");
        return 2;
    }

    auto bf = [](const uint16_t* p) { return reinterpret_cast<const __nv_bfloat16*>(p); };
    auto bfm = [](uint16_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); };

    // 1. Isolated intra-chunk 0-ULP parity across partial and full chunk sizes
    for (uint32_t M_sub : {17u, 64u, 193u, 512u, 1024u}) {
        const uint32_t n_chk = (M_sub + KDA_WY_CHUNK - 1u) / KDA_WY_CHUNK;
        const uint32_t prep_y = (M_sub + 7u) / 8u;
        kda_wy_prep_kernel<<<dim3(KIMI_HEADS_TP6, prep_y), 128, 0, st>>>(
            bf(q_raw.p), bf(k_raw.p), bf(v_raw.p), bf(fb_raw.p), bf(b_raw.p),
            bf(cq.p), bf(ck.p), bf(cv.p), dt_bias.p, a_log.p,
            bf(hist_init.p), bf(hist_init.p + 3u * W), bf(hist_init.p + 6u * W),
            sc0.q_prep, sc0.k_prep, sc0.v_prep, sc0.g_log, sc0.rate_prep, 0u, M_sub);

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

        kda_wy_intra_chunk_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, sizeof(WyIntraSmem), st>>>(
            sc0.q_prep, sc0.k_prep, sc0.v_prep, sc0.g_log, sc0.rate_prep,
            sc0.w_buf, sc0.u_buf, sc0.p_buf, sc0.k_dec, sc0.q_dec, sc0.exp_g63, M_sub, n_chk);
        kda_wy_intra_chunk_opt_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, sizeof(WyIntraSmemOpt), st>>>(
            sc0.q_prep, sc0.k_prep, sc0.v_prep, sc0.g_log, sc0.rate_prep,
            sc1.w_buf, sc1.u_buf, sc1.p_buf, sc1.k_dec, sc1.q_dec, sc1.exp_g63, M_sub, n_chk);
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
    std::printf("[PASS] Intra-chunk exact 0-ULP parity (M=17, 64, 193, 512, 1024; all 6 outputs)\n");

    // 2. Full E2E 0-ULP parity (out_bf16, out_fp8, out_fp8_scales, kda_state, conv_hist)
    Dev<uint16_t> out0, out1, hist0, hist1;
    Dev<uint8_t> fp8_0, fp8_1, sc_0, sc_1;
    Dev<float> st0, st1;
    out0.alloc(size_t(MAX_M) * W); out1.alloc(size_t(MAX_M) * W);
    fp8_0.alloc(size_t(MAX_M) * W); fp8_1.alloc(size_t(MAX_M) * W);
    sc_0.alloc(size_t(MAX_M) * (W / 32u)); sc_1.alloc(size_t(MAX_M) * (W / 32u));
    hist0.alloc(9ull * W); hist1.alloc(9ull * W);
    st0.alloc(state_init.n); st1.alloc(state_init.n);

    for (uint32_t M : {193u, 1024u, 2048u}) {
        CK(cudaMemcpyAsync(st0.p, state_init.p, state_init.n * 4u, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(st1.p, state_init.p, state_init.n * 4u, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(hist0.p, hist_init.p, hist_init.n * 2u, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(hist1.p, hist_init.p, hist_init.n * 2u, cudaMemcpyDeviceToDevice, st));
        out0.poison(0x7F, st); out1.poison(0xFF, st);
        fp8_0.poison(0x7F, st); fp8_1.poison(0xFF, st);
        sc_0.poison(0x7F, st); sc_1.poison(0xFF, st);

        if (!launch_prefill_e2e_variant(false, bf(q_raw.p), bf(k_raw.p), bf(v_raw.p), bf(g_raw.p),
                                        bf(fb_raw.p), bf(b_raw.p), bf(cq.p), bf(ck.p), bf(cv.p),
                                        dt_bias.p, a_log.p, bf(onorm.p),
                                        bfm(hist0.p), bfm(hist0.p + 3u * W), bfm(hist0.p + 6u * W),
                                        st0.p, bfm(out0.p), fp8_0.p, sc_0.p, M, sc0, st) ||
            !launch_prefill_e2e_variant(true, bf(q_raw.p), bf(k_raw.p), bf(v_raw.p), bf(g_raw.p),
                                        bf(fb_raw.p), bf(b_raw.p), bf(cq.p), bf(ck.p), bf(cv.p),
                                        dt_bias.p, a_log.p, bf(onorm.p),
                                        bfm(hist1.p), bfm(hist1.p + 3u * W), bfm(hist1.p + 6u * W),
                                        st1.p, bfm(out1.p), fp8_1.p, sc_1.p, M, sc1, st)) {
            std::fprintf(stderr, "FAIL E2E launch at M=%u\n", M);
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
    std::printf("[PASS] End-to-end prefill KDA exact 0-ULP parity (M=193, 1024, 2048)\n");

    // 3. Interleaved A/B timing (isolated intra-chunk & full E2E)
    L2Flusher fl;
    fl.init();

    std::printf("\nIsolated intra-chunk A/B (base 93 KB 1-CTA/SM vs opt 48 KB 2-CTA/SM):\n");
    for (uint32_t M_sub : {256u, 512u, 1024u}) {
        const uint32_t n_chk = M_sub / KDA_WY_CHUNK;
        kda_wy_prep_kernel<<<dim3(KIMI_HEADS_TP6, (M_sub + 7u) / 8u), 128, 0, st>>>(
            bf(q_raw.p), bf(k_raw.p), bf(v_raw.p), bf(fb_raw.p), bf(b_raw.p),
            bf(cq.p), bf(ck.p), bf(cv.p), dt_bias.p, a_log.p,
            bf(hist_init.p), bf(hist_init.p + 3u * W), bf(hist_init.p + 6u * W),
            sc0.q_prep, sc0.k_prep, sc0.v_prep, sc0.g_log, sc0.rate_prep, 0u, M_sub);
        CK(cudaStreamSynchronize(st));

        auto launch_intra = [&](int v) {
            if (v == 0) {
                kda_wy_intra_chunk_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, sizeof(WyIntraSmem), st>>>(
                    sc0.q_prep, sc0.k_prep, sc0.v_prep, sc0.g_log, sc0.rate_prep,
                    sc0.w_buf, sc0.u_buf, sc0.p_buf, sc0.k_dec, sc0.q_dec, sc0.exp_g63, M_sub, n_chk);
            } else {
                kda_wy_intra_chunk_opt_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, sizeof(WyIntraSmemOpt), st>>>(
                    sc0.q_prep, sc0.k_prep, sc0.v_prep, sc0.g_log, sc0.rate_prep,
                    sc1.w_buf, sc1.u_buf, sc1.p_buf, sc1.k_dec, sc1.q_dec, sc1.exp_g63, M_sub, n_chk);
            }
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

    std::printf("\nEnd-to-end prefill KDA A/B (prep + intra + inter48 + final_y + conv_hist):\n");
    for (uint32_t M : {512u, 1024u, 2048u}) {
        auto launch_e2e = [&](int v) {
            bool ok = launch_prefill_e2e_variant(
                v != 0, bf(q_raw.p), bf(k_raw.p), bf(v_raw.p), bf(g_raw.p),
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
            if (!ok) { std::fprintf(stderr, "FAIL timed launch\n"); std::exit(2); }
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

    sc0.free(); sc1.free();
    CK(cudaStreamDestroy(st));
    return 0;
}
