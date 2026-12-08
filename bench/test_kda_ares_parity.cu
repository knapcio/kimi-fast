// bench/test_kda_ares_parity.cu — Wave K-2a bit-exact parity + graph timing.
//   1. 48-CTA Tree-DFS KDA with fused o_norm (KdaTreeImpl::Dfs48 / Dfs48Replay) against the
//      pre-K-2a 64-CTA per-path kernel + separate o_norm launch (KdaTreeImpl::Paths64).
//   2. 7-CTA cluster AttnRes (AttnResImpl::Auto) against the 448-thread kernel (Legacy).
// Every comparison is byte-for-byte (0 ULP). Needs one GPU; no model weights.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "kimi_kernels.cuh"

using namespace kimi;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));      \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

constexpr uint32_t W = KIMI_KDA_OUT_TP6;   // 2048
constexpr uint32_t R = KIMI_MAX_DECODE_M;  // 16
constexpr uint32_t LOG_CMP = 385u;         // k, v, dec, rate (pad words are never written)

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
    void up(const std::vector<T>& h) { CK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    void poison() { CK(cudaMemset(p, 0xFF, n * sizeof(T))); }
    std::vector<T> down(size_t count) const {
        std::vector<T> h(count);
        CK(cudaMemcpy(h.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
    ~Dev() { if (p) cudaFree(p); }
};

template <typename T>
void fill_bf16(Dev<T>& d, size_t n, Rng& rng, float lo, float hi) {
    std::vector<uint16_t> h(n);
    for (auto& x : h) x = f2bf(rng.uni(lo, hi));
    d.alloc(n);
    d.up(h);
}

void fill_f32(Dev<float>& d, size_t n, Rng& rng, float lo, float hi) {
    std::vector<float> h(n);
    for (auto& x : h) x = rng.uni(lo, hi);
    d.alloc(n);
    d.up(h);
}

const __nv_bfloat16* bf(const uint16_t* p) { return reinterpret_cast<const __nv_bfloat16*>(p); }
__nv_bfloat16* bf(uint16_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); }

// ------------------------------------------------------------------------------------------
// KDA
// ------------------------------------------------------------------------------------------
struct KdaInputs {
    Dev<uint16_t> qkvg, fb, b, conv_q, conv_k, conv_v, o_norm, hist;
    Dev<float> dt_bias, a_log, state;
    void init(uint64_t seed) {
        Rng rng{seed};
        fill_bf16(qkvg, 4ull * R * W, rng, -2.0f, 2.0f);
        fill_bf16(fb, size_t(R) * W, rng, -3.0f, 3.0f);
        fill_bf16(b, size_t(R) * KIMI_HEADS_TP6, rng, -3.0f, 3.0f);
        fill_bf16(conv_q, size_t(W) * 4u, rng, -0.6f, 0.6f);
        fill_bf16(conv_k, size_t(W) * 4u, rng, -0.6f, 0.6f);
        fill_bf16(conv_v, size_t(W) * 4u, rng, -0.6f, 0.6f);
        fill_bf16(o_norm, KIMI_HEAD_DIM, rng, 0.5f, 1.5f);
        fill_bf16(hist, 9ull * W, rng, -2.0f, 2.0f);
        fill_f32(dt_bias, W, rng, -0.5f, 0.5f);
        fill_f32(a_log, KIMI_HEADS_TP6, rng, -1.0f, 1.0f);
        fill_f32(state, size_t(KIMI_HEADS_TP6) * 16384u, rng, -0.2f, 0.2f);
    }
};

struct KdaOutputs {
    Dev<float> y, log;
    Dev<uint16_t> out, conv_tree;
    Dev<uint8_t> fp8, sc;
    void alloc() {
        y.alloc(size_t(R) * W);
        log.alloc(size_t(R) * KIMI_HEADS_TP6 * KIMI_KDA_LOG_STRIDE);
        out.alloc(size_t(R) * W);
        conv_tree.alloc(size_t(R) * 9u * W);
        fp8.alloc(size_t(R) * W);
        sc.alloc(size_t(R) * (W / 32u));
    }
    void poison() { y.poison(); log.poison(); out.poison(); conv_tree.poison(); fp8.poison(); sc.poison(); }
};

void launch_kda(const KdaInputs& in, KdaOutputs& o, const KimiStepState* d_state, uint32_t explicit_m,
                KdaTreeImpl impl, cudaStream_t st) {
    const uint16_t* q = in.qkvg.p;
    __nv_bfloat16* h = const_cast<__nv_bfloat16*>(bf(in.hist.p));
    launch_kda_tree_log_decode(bf(q), bf(q + R * W), bf(q + 2u * R * W), bf(q + 3u * R * W),
                               bf(in.fb.p), bf(in.b.p), bf(in.conv_q.p), bf(in.conv_k.p), bf(in.conv_v.p),
                               in.dt_bias.p, in.a_log.p, bf(in.o_norm.p), h, h + 3u * W, h + 6u * W,
                               in.state.p, o.log.p, bf(o.conv_tree.p), o.y.p, bf(o.out.p), o.fp8.p, o.sc.p,
                               d_state, explicit_m, st, impl);
}

template <typename T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

bool same_kda(const KdaOutputs& a, const KdaOutputs& b, uint32_t M, const char* what) {
    bool ok = same_bytes(a.y.down(size_t(M) * W), b.y.down(size_t(M) * W)) &&
              same_bytes(a.out.down(size_t(M) * W), b.out.down(size_t(M) * W)) &&
              same_bytes(a.fp8.down(size_t(M) * W), b.fp8.down(size_t(M) * W)) &&
              same_bytes(a.sc.down(size_t(M) * W / 32u), b.sc.down(size_t(M) * W / 32u)) &&
              same_bytes(a.conv_tree.down(size_t(M) * 9u * W), b.conv_tree.down(size_t(M) * 9u * W));
    const auto la = a.log.down(size_t(M) * KIMI_HEADS_TP6 * KIMI_KDA_LOG_STRIDE);
    const auto lb = b.log.down(size_t(M) * KIMI_HEADS_TP6 * KIMI_KDA_LOG_STRIDE);
    for (size_t e = 0; ok && e < size_t(M) * KIMI_HEADS_TP6; e++) {
        ok = std::memcmp(&la[e * KIMI_KDA_LOG_STRIDE], &lb[e * KIMI_KDA_LOG_STRIDE], LOG_CMP * sizeof(float)) == 0;
    }
    if (!ok) std::fprintf(stderr, "  [FAIL] KDA mismatch: %s (M=%u)\n", what, M);
    return ok;
}

std::vector<std::vector<int32_t>> kda_topologies() {
    std::vector<std::vector<int32_t>> t;
    for (int32_t m = 1; m <= int32_t(R); m++) {
        std::vector<int32_t> chain(m), star(m);
        for (int32_t r = 0; r < m; r++) { chain[r] = r - 1; star[r] = r ? 0 : -1; }
        t.push_back(chain);
        t.push_back(star);
    }
    t.push_back({-1, 0, 1, 2, 3, 0});                 // DSpark main chain + root sibling
    t.push_back({-1, 0, 0, 1, 2, 3});                 // two chains under the anchor
    t.push_back({-1, -1, 0, 1, -1, 4});               // several committed-root children
    std::vector<int32_t> bin(15);
    for (int32_t r = 0; r < 15; r++) bin[r] = r ? (r - 1) / 2 : -1;
    t.push_back(bin);                                  // complete binary tree
    t.push_back({-1, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 6, 6, 8, 8});   // three internal kids per level
    t.push_back({-1, 0, 1, 1, 3, 3, 2, 2, 0, 8, 8, 9, 9, 10, 10, 0}); // two live checkpoints
    Rng rng{0x5EEDull};
    for (int i = 0; i < 240; i++) {
        const int32_t m = 2 + int32_t(rng.next() % (R - 1u));
        std::vector<int32_t> p(m);
        p[0] = -1;
        for (int32_t r = 1; r < m; r++) {
            const uint32_t pick = rng.next() % 8u;
            p[r] = (pick < 5u) ? r - 1 - int32_t(rng.next() % uint32_t(r < 3 ? r : 3))
                               : int32_t(rng.next() % uint32_t(r + 1)) - 1;
        }
        t.push_back(p);
    }
    return t;
}

bool test_kda_parity(cudaStream_t st) {
    KdaInputs in;
    in.init(0xC0FFEEull);
    KdaOutputs ref, got;
    ref.alloc();
    got.alloc();
    KimiStepState* d_state = nullptr;
    CK(cudaMalloc(&d_state, sizeof(KimiStepState)));
    const KdaTreeImpl impls[2] = {KdaTreeImpl::Dfs48, KdaTreeImpl::Dfs48Replay};
    const char* names[2] = {"Dfs48", "Dfs48Replay"};
    uint32_t cases = 0;
    for (const auto& par : kda_topologies()) {
        KimiStepState hs{};
        hs.active_rows = uint32_t(par.size());
        for (size_t r = 0; r < par.size(); r++) hs.tree_parent[r] = par[r];
        CK(cudaMemcpy(d_state, &hs, sizeof(hs), cudaMemcpyHostToDevice));
        ref.poison();
        launch_kda(in, ref, d_state, R, KdaTreeImpl::Paths64, st);
        CK(cudaStreamSynchronize(st));
        for (int v = 0; v < 2; v++) {
            for (int rep = 0; rep < 2; rep++) {  // second run proves the arrival counters reset
                got.poison();
                launch_kda(in, got, d_state, R, impls[v], st);
                CK(cudaStreamSynchronize(st));
                if (!same_kda(ref, got, hs.active_rows, names[v])) { cudaFree(d_state); return false; }
                cases++;
            }
        }
    }
    for (uint32_t m = 1; m <= R; m++) {  // explicit-M chain mode (d_state == nullptr)
        ref.poison();
        launch_kda(in, ref, nullptr, m, KdaTreeImpl::Paths64, st);
        got.poison();
        launch_kda(in, got, nullptr, m, KdaTreeImpl::Dfs48, st);
        CK(cudaStreamSynchronize(st));
        if (!same_kda(ref, got, m, "explicit-M chain")) { cudaFree(d_state); return false; }
        cases++;
    }
    cudaFree(d_state);
    std::printf("  [PASS] Tree-DFS KDA 0-ULP vs Paths64: %u launches (y, BF16, MXFP8, scales, log, conv)\n", cases);
    return true;
}

// ------------------------------------------------------------------------------------------
// AttnRes
// ------------------------------------------------------------------------------------------
constexpr uint32_t AR_ROWS = 64u;

struct AresInputs {
    Dev<uint16_t> bank, res_norm, res_proj, out_norm;
    void init(uint64_t seed) {
        Rng rng{seed};
        std::vector<uint16_t> h(size_t(KIMI_MAX_BANK + 1u) * AR_ROWS * KIMI_HIDDEN);
        for (size_t i = 0; i < h.size(); i++) {
            const float scale = 0.25f + float((i / (size_t(AR_ROWS) * KIMI_HIDDEN)) % 5u);
            h[i] = f2bf(rng.uni(-scale, scale));
        }
        bank.alloc(h.size());
        bank.up(h);
        fill_bf16(res_norm, KIMI_HIDDEN, rng, 0.2f, 1.8f);
        fill_bf16(res_proj, KIMI_HIDDEN, rng, -0.05f, 0.05f);
        fill_bf16(out_norm, KIMI_HIDDEN, rng, 0.5f, 1.5f);
    }
    AttnResPtrs ptrs(uint32_t n) const {
        AttnResPtrs p{};
        p.num_cands = n;
        for (uint32_t d = 0; d < n; d++) p.cands[d] = bf(bank.p + size_t(d) * AR_ROWS * KIMI_HIDDEN);
        return p;
    }
};

struct AresOutputs {
    Dev<uint16_t> out;
    Dev<uint8_t> fp8, sc;
    void alloc() { out.alloc(size_t(AR_ROWS) * KIMI_HIDDEN); fp8.alloc(size_t(AR_ROWS) * KIMI_HIDDEN); sc.alloc(size_t(AR_ROWS) * 224u); }
    void poison() { out.poison(); fp8.poison(); sc.poison(); }
};

void launch_ares(const AresInputs& in, AresOutputs& o, uint32_t n, bool fp8, const KimiStepState* d_state,
                 uint32_t explicit_m, AttnResImpl impl, cudaStream_t st) {
    launch_attn_res_norm(in.ptrs(n), bf(in.res_norm.p), bf(in.res_proj.p), bf(in.out_norm.p), bf(o.out.p),
                         fp8 ? o.fp8.p : nullptr, fp8 ? o.sc.p : nullptr, d_state, explicit_m, st, impl);
}

bool test_ares_parity(cudaStream_t st) {
    AresInputs in;
    in.init(0xA77E5ull);
    AresOutputs ref, got;
    ref.alloc();
    got.alloc();
    KimiStepState* d_state = nullptr;
    CK(cudaMalloc(&d_state, sizeof(KimiStepState)));
    const uint32_t rows[] = {1u, 2u, 6u, 16u, 33u, 64u};
    uint32_t cases = 0;
    for (uint32_t n = 1; n <= KIMI_MAX_BANK + 1u; n++) {
        for (uint32_t m : rows) {
            for (int mode = 0; mode < 4; mode++) {
                const bool use_state = (mode & 1) != 0, fp8 = (mode & 2) != 0;
                if (use_state && m > R) continue;
                if (use_state) {
                    KimiStepState hs{};
                    hs.active_rows = m;
                    CK(cudaMemcpy(d_state, &hs, sizeof(hs), cudaMemcpyHostToDevice));
                }
                const KimiStepState* ds = use_state ? d_state : nullptr;
                const uint32_t em = use_state ? R : m;
                ref.poison();
                got.poison();
                launch_ares(in, ref, n, fp8, ds, em, AttnResImpl::Legacy, st);
                launch_ares(in, got, n, fp8, ds, em, AttnResImpl::Auto, st);
                CK(cudaGetLastError());
                CK(cudaStreamSynchronize(st));
                const size_t e = size_t(m) * KIMI_HIDDEN;
                if (!same_bytes(ref.out.down(e), got.out.down(e)) || !same_bytes(ref.fp8.down(e), got.fp8.down(e)) ||
                    !same_bytes(ref.sc.down(size_t(m) * 224u), got.sc.down(size_t(m) * 224u))) {
                    std::fprintf(stderr, "  [FAIL] AttnRes mismatch n=%u M=%u state=%d fp8=%d\n", n, m, int(use_state), int(fp8));
                    cudaFree(d_state);
                    return false;
                }
                cases++;
            }
        }
    }
    cudaFree(d_state);
    std::printf("  [PASS] Cluster AttnRes 0-ULP vs 448-thread kernel: %u cases (n=1..9, M=1..64)\n", cases);
    return true;
}

// ------------------------------------------------------------------------------------------
// Graph timing (100 back-to-back launches per graph, 20 replays)
// ------------------------------------------------------------------------------------------
template <typename F>
float graph_us(cudaStream_t st, F&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 100; i++) body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, st));
    for (int i = 0; i < 20; i++) CK(cudaGraphLaunch(ge, st));
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1000.0f / 2000.0f;
}

void time_kernels(cudaStream_t st) {
    KdaInputs in;
    in.init(0xBEEFull);
    KdaOutputs o;
    o.alloc();
    KimiStepState* d_state = nullptr;
    CK(cudaMalloc(&d_state, sizeof(KimiStepState)));
    const std::vector<int32_t> trees[3] = {{-1, 0, 1, 2, 3, 0}, {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14},
                                           {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7}};
    for (const auto& par : trees) {
        KimiStepState hs{};
        hs.active_rows = uint32_t(par.size());
        for (size_t r = 0; r < par.size(); r++) hs.tree_parent[r] = par[r];
        CK(cudaMemcpy(d_state, &hs, sizeof(hs), cudaMemcpyHostToDevice));
        const float old_us = graph_us(st, [&] { launch_kda(in, o, d_state, R, KdaTreeImpl::Paths64, st); });
        const float new_us = graph_us(st, [&] { launch_kda(in, o, d_state, R, KdaTreeImpl::Dfs48, st); });
        std::printf("  [TIME] KDA tree M=%2u: Paths64+onorm %7.2f us | Dfs48 fused %7.2f us | x%u KDA layers = %+.3f ms/step\n",
                    hs.active_rows, old_us, new_us, KIMI_NUM_KDA_LAYERS, (new_us - old_us) * KIMI_NUM_KDA_LAYERS / 1000.0f);
    }
    AresInputs ain;
    ain.init(0x1234ull);
    AresOutputs ao;
    ao.alloc();
    for (uint32_t m : {6u, 16u}) {
        KimiStepState hs{};
        hs.active_rows = m;
        CK(cudaMemcpy(d_state, &hs, sizeof(hs), cudaMemcpyHostToDevice));
        float old_sum = 0.0f, new_sum = 0.0f;
        for (uint32_t n = 1; n <= KIMI_MAX_BANK + 1u; n++) {
            old_sum += graph_us(st, [&] { launch_ares(ain, ao, n, true, d_state, R, AttnResImpl::Legacy, st); });
            new_sum += graph_us(st, [&] { launch_ares(ain, ao, n, true, d_state, R, AttnResImpl::Auto, st); });
        }
        const float per_old = old_sum / 9.0f, per_new = new_sum / 9.0f;
        std::printf("  [TIME] AttnRes M=%2u (mean n=1..9): legacy %6.2f us | cluster %6.2f us | x186 launches = %+.3f ms/step\n",
                    m, per_old, per_new, (per_new - per_old) * 186.0f / 1000.0f);
    }
    cudaFree(d_state);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    const bool cluster = attn_res_cluster_active();
    std::printf("  AttnRes cluster path: %s\n", cluster ? "active" : "UNAVAILABLE (legacy fallback)");
    if (!cluster && prop.major >= 9) {
        std::fprintf(stderr, "  [FAIL] cluster launch rejected on sm_%d%d\n", prop.major, prop.minor);
        return 1;
    }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    if (!test_kda_parity(st) || !test_ares_parity(st)) return 1;
    time_kernels(st);
    CK(cudaStreamDestroy(st));
    std::printf("\nALL WAVE K-2a PARITY TESTS PASSED!\n");
    return 0;
}
