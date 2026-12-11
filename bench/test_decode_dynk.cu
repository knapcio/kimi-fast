// test_decode_dynk.cu — --turbo decode dynamic K in the C=1 MoE dispatch (KIMI_TURBO_DECODE_DYNK=1 builds).
//
// One GPU, one synthetic MoE layer (exact rank*.kimi expert blob layout, random trellis codes, sign-invariant scales,
// Pre/Post-WHT factored as live), launch_moe_group_dispatch + FC1 + Down as record_moe_ffn_tail runs them. Both modes
// are exercised (the build compiles one kernel instantiation per mode; the engine launches KIMI_TURBO_DECODE_DYNK_MODE):
//   1. Exactness: the rewritten topk_ids / topk_gates equal a host reference of the filter (rank, fixed butterfly
//      sums, keep rule, renormalization) bit for bit, with and without Foveated-EDV (cap 36; dynamic K then runs on
//      the picks EDV kept, so the reference is applied to the EDV-only launch's picks); the device counters equal the
//      reference's kept-count histogram and union; mode 1 leaves row 0 bit-identical (picks and MoE output) and does
//      nothing without the tree flag or at M = 1; dynk_mode 0 is bit-identical to the launch without the switch's
//      arguments; repeated launches are bit-identical.
//   2. Report per mode, per routing sharpness (synthetic sigmoid top-16, 3 contexts each) and M = 4 / 8 / 16 rows,
//      without and with EDV: row 0 identical to full top-16 (mode 1), draft-row relative L2 vs full top-16 (mean /
//      max), mean experts kept per filtered row, and the unique-expert union read by the grouped dispatch.
// The outputs are this rank's TP6 slice of the routed MoE sum. Sets CUDA_MODULE_LOADING=EAGER and
// CUDA_DEVICE_MAX_CONNECTIONS=32 itself (the one-GPU harness settings).
#include "kimi_kernels.cuh"
#include "kimi_moe_decode_wht.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if !KIMI_TURBO_DECODE_DYNK
int main() {
    std::printf("test_decode_dynk: not built (needs KIMI_TURBO_DECODE_DYNK=1)\n");
    return 77;
}
#else

using namespace kimi;

#define CK(expr)                                                                              \
    do {                                                                                      \
        cudaError_t e_ = (expr);                                                              \
        if (e_ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                     \
        }                                                                                     \
    } while (0)

static int g_fail = 0;
#define EXPECT(cond, ...)                                                                     \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "  FAIL (%s:%d): ", __FILE__, __LINE__);                     \
            std::fprintf(stderr, __VA_ARGS__);                                                \
            std::fputc('\n', stderr);                                                         \
            g_fail++;                                                                         \
        }                                                                                     \
    } while (0)

namespace {

constexpr uint32_t W    = KIMI_ROUTED_HIDDEN;
constexpr uint32_t K    = KIMI_TOP_K;
constexpr uint32_t E    = KIMI_EXPERTS;
constexpr uint32_t MAXM = KIMI_MAX_DECODE_M;
constexpr uint32_t NP   = MAXM * K;
constexpr uint32_t NSC  = KIMI_EXPERT_SCALES_BYTES / 2u;
constexpr uint64_t OFF_SC = 3ull * KIMI_EXPERT_CODES_BYTES;
constexpr uint32_t SC_GSU = 0u, SC_GSV = 3584u, SC_USU = 4096u, SC_USV = 7680u, SC_DSU = 8192u, SC_DSV = 8704u;
constexpr uint32_t DROP = 0xFFFFFFFFu;
constexpr uint32_t EDV_CAP = 36u;  // the --turbo default (KIMI_TURBO_EDV_MAX_U)
constexpr uint32_t NC = decode_dynk::kCounters;

uint16_t f2h(float f) { __half h = __float2half_rn(f); uint16_t b; std::memcpy(&b, &h, 2); return b; }
uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

__global__ void fill_codes_kernel(uint8_t* blob) {
    constexpr uint64_t V4_PER_EXPERT = 3ull * KIMI_EXPERT_CODES_BYTES / 16ull;
    const uint64_t n = uint64_t(KIMI_EXPERTS) * V4_PER_EXPERT;
    for (uint64_t i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t e = i / V4_PER_EXPERT, w = i - e * V4_PER_EXPERT;
        uint32_t r[4];
        for (uint32_t j = 0u; j < 4u; j++) {
            uint64_t z = (i * 4u + j) * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            r[j] = uint32_t(z ^ (z >> 31));
        }
        *reinterpret_cast<uint4*>(blob + e * KIMI_EXPERT_STRIDE_BYTES + w * 16ull) = make_uint4(r[0], r[1], r[2], r[3]);
    }
}

// Sign-invariant scales, so the Pre/Post-WHT decode factoring verifies as on the real pack.
std::vector<uint16_t> make_scales(std::mt19937& rng) {
    std::vector<uint16_t> sc(size_t(E) * NSC);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<uint16_t> s_in(W), s_out(W);
    for (uint32_t k = 0; k < W; k++) { s_in[k] = (rng() & 1u) ? 0x8000u : 0u; s_out[k] = (rng() & 1u) ? 0x8000u : 0u; }
    for (uint32_t e = 0; e < E; e++) {
        uint16_t* s = sc.data() + size_t(e) * NSC;
        for (uint32_t b = 0; b < 28u; b++) {
            const uint16_t mg = f2h(0.02f + 0.04f * u01(rng)), mu = f2h(0.02f + 0.04f * u01(rng));
            const uint16_t md = f2h(0.05f + 0.10f * u01(rng));
            for (uint32_t c = 0; c < 128u; c++) {
                const uint32_t k = b * 128u + c;
                s[SC_GSU + k] = mg ^ s_in[k];
                s[SC_USU + k] = mu ^ s_in[k];
                s[SC_DSV + k] = md ^ s_out[k];
            }
        }
        for (uint32_t i = 0; i < 512u; i++) {
            s[SC_GSV + i] = f2h(0.15f + 0.2f * u01(rng));
            s[SC_USV + i] = f2h(0.15f + 0.2f * u01(rng));
            s[SC_DSU + i] = f2h((u01(rng) < 0.5f ? -1.0f : 1.0f) * (0.15f + 0.2f * u01(rng)));
        }
    }
    return sc;
}

struct Bufs {
    uint8_t* blob = nullptr;
    __nv_bfloat16* x = nullptr;
    uint32_t* ids = nullptr;
    float* gates = nullptr;
    ActiveExpertGroup* groups = nullptr;
    uint32_t* ng = nullptr;
    uint32_t* btab = nullptr;
    float* partials = nullptr;
    float* out = nullptr;
    KimiStepState* state = nullptr;
    float* pp = nullptr;
    unsigned long long* counts = nullptr;
    cudaStream_t st = nullptr;
};

struct Routing {
    std::vector<uint32_t> ids;  // [16 * 16], rows >= M ignored
    std::vector<float> g;
};

struct Launch {
    uint32_t M = 1u;
    bool tree = true;      // KimiStepState flags bit 1 (tree verify)
    bool edv = false;      // Foveated-EDV armed (cap EDV_CAP, chain path_prob 0.75^r)
    uint32_t dynk = 0u;    // dynk_mode: 0 off, 1, 2
    bool legacy = false;   // launch without the dynk arguments at all
    uint32_t bound = 0u;   // launch bound (0: M)
};

struct Result {
    std::vector<float> out;    // [M, W]
    std::vector<uint32_t> ids; // [256] after dispatch
    std::vector<float> g;
    unsigned long long c[NC] = {};
};

Result run(const Bufs& b, const MoeDecodeWht* w, const Routing& R, const Launch& L) {
    CK(cudaMemcpyAsync(b.ids, R.ids.data(), NP * 4u, cudaMemcpyHostToDevice, b.st));
    CK(cudaMemcpyAsync(b.gates, R.g.data(), NP * 4u, cudaMemcpyHostToDevice, b.st));
    KimiStepState s{};
    s.active_rows = L.M;
    s.flags = L.tree ? 2u : 0u;
    CK(cudaMemcpyAsync(b.state, &s, sizeof(s), cudaMemcpyHostToDevice, b.st));
    float pp[MAXM] = {};
    if (L.edv) {
        pp[0] = 1.0f;
        for (uint32_t i = 1; i < MAXM; i++) pp[i] = pp[i - 1] * 0.75f;
    }
    CK(cudaMemcpyAsync(b.pp, pp, sizeof(pp), cudaMemcpyHostToDevice, b.st));
    CK(cudaMemsetAsync(b.counts, 0, NC * sizeof(unsigned long long), b.st));
    CK(cudaMemsetAsync(b.out, 0xFF, size_t(MAXM) * W * 4u, b.st));  // NaN canary
    const uint32_t em = L.bound ? L.bound : L.M;
    const uint32_t mg = std::min<uint32_t>(256u, em * K);
    const float* epp = L.edv ? b.pp : nullptr;
    const uint32_t cap = L.edv ? EDV_CAP : 0u;
    if (L.legacy) {
        launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, b.state, em, b.st, w, b.x, epp, cap, true);
    } else {
        launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, b.state, em, b.st, w, b.x, epp, cap, true, L.dynk,
                                  b.counts);
    }
    launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, mg, b.btab, b.st, w, MoeLayout::Full, b.partials, em);
    launch_moe_tp6_k1p5_down_quadob(b.btab, b.blob, b.groups, b.ng, mg, b.out, b.st, b.partials, b.state, em, b.ids,
                                    false, w);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(b.st));
    Result r;
    r.out.resize(size_t(L.M) * W);
    r.ids.resize(NP);
    r.g.resize(NP);
    CK(cudaMemcpy(r.out.data(), b.out, r.out.size() * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r.ids.data(), b.ids, NP * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r.g.data(), b.gates, NP * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r.c, b.counts, sizeof(r.c), cudaMemcpyDeviceToHost));
    return r;
}

// ---- Host reference of moe_decode_dynk_filter (same arithmetic order) ----
// __shfl_down_sync(width 16) tree with distances 8, 4, 2, 1: lane 0's value.
float bsum(const float* in) {
    float v[16];
    std::memcpy(v, in, sizeof(v));
    for (uint32_t d = 8u; d > 0u; d >>= 1u) {
        float n[16];
        for (uint32_t k = 0; k < 16u; k++) n[k] = v[k] + (k + d < 16u ? v[k + d] : v[k]);
        std::memcpy(v, n, sizeof(v));
    }
    return v[0];
}

struct HostOut {
    std::vector<uint32_t> ids;
    std::vector<float> g;
    unsigned long long hist[3] = {};
};

HostOut dynk_host(uint32_t mode, uint32_t M, bool tree, const std::vector<uint32_t>& ids_in,
                  const std::vector<float>& g_in) {
    HostOut o;
    o.ids = ids_in;
    o.g = g_in;
    for (uint32_t r = 0; r < M; r++) {
        if (!decode_dynk::row_filtered(mode, r, M, tree)) continue;
        bool live[16], bad = false;
        float gv[16], m4[16], m8[16];
        uint32_t rank[16];
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t t = r * K + k;
            live[k] = o.ids[t] < E;
            bad = bad || (live[k] && !(std::isfinite(o.g[t]) && o.g[t] >= 0.0f));
            gv[k] = live[k] ? o.g[t] : 0.0f;
        }
        for (uint32_t k = 0; k < K; k++) {
            uint32_t n = 0u;
            const uint32_t ek = o.ids[r * K + k];
            for (uint32_t i = 0; i < K; i++) {
                const uint32_t ei = live[i] ? o.ids[r * K + i] : DROP;
                n += (ei < E && (gv[i] > gv[k] || (gv[i] == gv[k] && (ei < ek || (ei == ek && i < k))))) ? 1u : 0u;
            }
            rank[k] = n;
            m4[k] = rank[k] < 4u ? gv[k] : 0.0f;
            m8[k] = rank[k] < 8u ? gv[k] : 0.0f;
        }
        const float total = bsum(gv), mass4 = bsum(m4), mass8 = bsum(m8);
        const uint32_t keep = (!bad && total > 0.0f && std::isfinite(total))
                                  ? decode_dynk::keep_count(mode, mass4, mass8, total) : 16u;
        o.hist[decode_dynk::keep_counter(keep)]++;
        if (keep == 16u) continue;
        const float kept = keep == 4u ? mass4 : mass8;
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t t = r * K + k;
            if (!live[k]) continue;
            if (rank[k] < keep) {
                o.g[t] = (kept == total) ? o.g[t] : (o.g[t] / kept) * total;
            } else {
                o.ids[t] = DROP;
                o.g[t] = 0.0f;
            }
        }
    }
    return o;
}

uint32_t unique_experts(const std::vector<uint32_t>& ids, uint32_t M) {
    std::vector<uint8_t> seen(E, 0);
    uint32_t u = 0;
    for (uint32_t t = 0; t < M * K; t++) if (ids[t] < E && !seen[ids[t]]) { seen[ids[t]] = 1; u++; }
    return u;
}

uint32_t row_live(const std::vector<uint32_t>& ids, uint32_t r) {
    uint32_t n = 0u;
    for (uint32_t k = 0; k < K; k++) n += ids[r * K + k] < E ? 1u : 0u;
    return n;
}

// Sigmoid top-16 routing for M rows of one context: logits = -4 + scale * (rho * base + sqrt(1 - rho^2) * z_r),
// gates = the top-16 sigmoid scores normalized to sum 1, sorted descending. A larger scale concentrates the mass.
Routing make_routing(std::mt19937& rng, uint32_t M, float rho, float scale) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> base(E);
    for (auto& v : base) v = nd(rng);
    Routing R;
    R.ids.assign(NP, DROP);
    R.g.assign(NP, 0.0f);
    const float a = std::sqrt(std::max(0.0f, 1.0f - rho * rho));
    std::vector<std::pair<float, uint32_t>> sc(E);
    for (uint32_t r = 0; r < M; r++) {
        for (uint32_t e = 0; e < E; e++) sc[e] = {1.0f / (1.0f + std::exp(4.0f - scale * (rho * base[e] + a * nd(rng)))), e};
        std::partial_sort(sc.begin(), sc.begin() + K, sc.end(), [](const auto& x, const auto& y) {
            return x.first > y.first || (x.first == y.first && x.second < y.second);
        });
        float sum = 0.0f;
        for (uint32_t k = 0; k < K; k++) sum += sc[k].first;
        for (uint32_t k = 0; k < K; k++) { R.ids[r * K + k] = sc[k].second; R.g[r * K + k] = sc[k].first / sum; }
    }
    return R;
}

bool rows_equal(const std::vector<float>& a, const std::vector<float>& b, uint32_t r) {
    return std::memcmp(a.data() + size_t(r) * W, b.data() + size_t(r) * W, W * 4u) == 0;
}

double rel_l2(const std::vector<float>& ref, const std::vector<float>& got, uint32_t r) {
    double dd = 0.0, rr = 0.0;
    for (uint32_t c = 0; c < W; c++) {
        const double x = ref[size_t(r) * W + c], y = got[size_t(r) * W + c];
        dd += (x - y) * (x - y);
        rr += x * x;
    }
    return rr > 0.0 ? std::sqrt(dd / rr) : 0.0;
}

uint32_t pick_diff(const Result& got, const HostOut& want, uint32_t M) {
    uint32_t bad = 0u;
    for (uint32_t t = 0; t < M * K; t++) bad += (got.ids[t] != want.ids[t] || fbits(got.g[t]) != fbits(want.g[t]));
    return bad;
}

// ---------------------------------------------------------------- 1: exactness
void exactness(const Bufs& b, const MoeDecodeWht* w, std::mt19937& rng) {
    uint32_t cases = 0u, cut = 0u;
    for (uint32_t mode : {1u, 2u}) {
        for (float scale : {1.5f, 3.0f, 6.0f}) {
            for (uint32_t M : {1u, 2u, 5u, 8u, 16u}) {
                const Routing R = make_routing(rng, M, 0.6f, scale);
                for (bool edv : {false, true}) {
                    for (uint32_t bound : {0u, MAXM}) {
                        Launch base{M, true, edv, 0u, false, bound};
                        const Result ref = run(b, w, R, base);  // EDV only (or nothing): the filter's input
                        Launch L = base;
                        L.dynk = mode;
                        const Result got = run(b, w, R, L);
                        const HostOut want = dynk_host(mode, M, true, ref.ids, ref.g);
                        cases++;
                        const uint32_t bad = pick_diff(got, want, M);
                        EXPECT(bad == 0u, "mode %u scale %.1f M=%u edv=%d bound=%u: %u picks differ from the reference",
                               mode, scale, M, int(edv), bound, bad);
                        const bool active = mode == 2u || M >= 2u;
                        const unsigned long long u = unique_experts(want.ids, M);
                        EXPECT(got.c[0] == want.hist[0] && got.c[1] == want.hist[1] && got.c[2] == want.hist[2] &&
                                   got.c[decode_dynk::kCountUnion] == (active ? u : 0ull) &&
                                   got.c[decode_dynk::kCountLaunches] == (active ? 1ull : 0ull),
                               "mode %u M=%u edv=%d: counters %llu/%llu/%llu u=%llu n=%llu, expected %llu/%llu/%llu "
                               "u=%llu", mode, M, int(edv), got.c[0], got.c[1], got.c[2], got.c[3], got.c[4],
                               want.hist[0], want.hist[1], want.hist[2], active ? u : 0ull);
                        if (mode == 1u) {
                            bool row0 = rows_equal(ref.out, got.out, 0u);
                            for (uint32_t k = 0; k < K; k++)
                                row0 = row0 && got.ids[k] == ref.ids[k] && fbits(got.g[k]) == fbits(ref.g[k]);
                            EXPECT(row0, "mode 1 M=%u edv=%d: row 0 not bit-identical", M, int(edv));
                        }
                        if (unique_experts(got.ids, M) < unique_experts(ref.ids, M)) cut++;
                        for (uint32_t r = 0; r < M; r++) {
                            double s0 = 0.0, s1 = 0.0;
                            for (uint32_t k = 0; k < K; k++) { s0 += ref.g[r * K + k]; s1 += got.g[r * K + k]; }
                            EXPECT(std::fabs(s1 - s0) <= 1e-5 * std::max(1.0, s0), "mode %u M=%u row %u: gate sum %.8f "
                                   "vs %.8f", mode, M, r, s1, s0);
                        }
                        bool fin = true;
                        for (float v : got.out) fin = fin && std::isfinite(v);
                        EXPECT(fin, "mode %u M=%u: non-finite output", mode, M);
                        if (scale == 3.0f && M == 8u && bound == 0u) {
                            const Result again = run(b, w, R, L);
                            EXPECT(again.ids == got.ids && std::memcmp(again.out.data(), got.out.data(),
                                                                       got.out.size() * 4u) == 0,
                                   "mode %u edv=%d: not bit-deterministic", mode, int(edv));
                        }
                    }
                }
            }
        }
    }
    std::printf("  host-reference exactness: %u cases (%u with a smaller union), counters, gate sums, mode-1 row 0 "
                "0-ULP\n", cases, cut);

    // No-op cases: bit-identical to the launch without the switch's arguments.
    const Routing R = make_routing(rng, MAXM, 0.6f, 6.0f);
    for (uint32_t M : {1u, 6u, 16u}) {
        for (bool edv : {false, true}) {
            const Result legacy = run(b, w, R, Launch{M, true, edv, 0u, true, 0u});
            const Result off = run(b, w, R, Launch{M, true, edv, 0u, false, 0u});
            EXPECT(legacy.ids == off.ids && std::memcmp(legacy.out.data(), off.out.data(), off.out.size() * 4u) == 0 &&
                       off.c[0] + off.c[1] + off.c[2] + off.c[3] + off.c[4] == 0ull,
                   "M=%u edv=%d: dynk_mode 0 differs from the default launch", M, int(edv));
            const Result flat = run(b, w, R, Launch{M, false, edv, 1u, false, 0u});
            const Result plain = run(b, w, R, Launch{M, false, edv, 0u, false, 0u});
            EXPECT(flat.ids == plain.ids &&
                       std::memcmp(flat.out.data(), plain.out.data(), plain.out.size() * 4u) == 0,
                   "M=%u edv=%d: mode 1 without the tree flag changed the step", M, int(edv));
        }
    }
    const Result m1 = run(b, w, R, Launch{1u, true, false, 1u, false, 0u});
    const Result m0 = run(b, w, R, Launch{1u, true, false, 0u, false, 0u});
    EXPECT(m1.ids == m0.ids && rows_equal(m0.out, m1.out, 0u), "mode 1 at M = 1 changed the step");
    std::printf("  no-op cases (dynk_mode 0, mode 1 without tree flag or at M = 1): bit-identical\n");
}

// ---------------------------------------------------------------- 2: report
struct Acc {
    double rel_sum = 0.0, rel_max = 0.0;
    uint32_t rel_n = 0u, row0_bad = 0u, row0_n = 0u;
    double kept_sum = 0.0, union_full = 0.0, union_got = 0.0;
    uint32_t kept_n = 0u, runs = 0u;
};

void report(const Bufs& b, const MoeDecodeWht* w, std::mt19937& rng) {
    std::printf("  %-4s %-5s %-4s %-3s | %-12s | %-21s | %-9s | %-15s\n", "mode", "scale", "M", "edv", "row 0 0-ULP",
                "draft rel_L2 mean/max", "kept/row", "union full->dyn");
    for (uint32_t mode : {1u, 2u}) {
        for (float scale : {1.5f, 3.0f, 6.0f}) {
            for (uint32_t M : {4u, 8u, 16u}) {
                for (bool edv : {false, true}) {
                    Acc a;
                    for (uint32_t ctx = 0; ctx < 3u; ctx++) {
                        const Routing R = make_routing(rng, M, 0.6f, scale);
                        const Result full = run(b, w, R, Launch{M, true, false, 0u, false, 0u});
                        const Result base = run(b, w, R, Launch{M, true, edv, 0u, false, 0u});
                        const Result got = run(b, w, R, Launch{M, true, edv, mode, false, 0u});
                        a.runs++;
                        a.row0_n++;
                        a.row0_bad += rows_equal(full.out, got.out, 0u) ? 0u : 1u;
                        for (uint32_t r = 1; r < M; r++) {
                            const double x = rel_l2(full.out, got.out, r);
                            a.rel_sum += x;
                            a.rel_max = std::max(a.rel_max, x);
                            a.rel_n++;
                        }
                        for (uint32_t r = 0; r < M; r++) {
                            if (!decode_dynk::row_filtered(mode, r, M, true)) continue;
                            a.kept_sum += row_live(got.ids, r);
                            a.kept_n++;
                        }
                        a.union_full += unique_experts(base.ids, M);
                        a.union_got += unique_experts(got.ids, M);
                    }
                    if (mode == 1u) EXPECT(a.row0_bad == 0u, "mode 1 scale %.1f M=%u edv=%d: row 0 differs", scale, M,
                                           int(edv));
                    char row0[16];
                    std::snprintf(row0, sizeof(row0), "%u/%u", a.row0_n - a.row0_bad, a.row0_n);
                    std::printf("  %-4u %-5.1f %-4u %-3s | %-12s | %9.4f / %9.4f | %9.2f | %6.1f -> %6.1f\n", mode,
                                scale, M, edv ? "on" : "off", row0, a.rel_n ? a.rel_sum / a.rel_n : 0.0, a.rel_max,
                                a.kept_n ? a.kept_sum / a.kept_n : 0.0, a.union_full / a.runs, a.union_got / a.runs);
                }
            }
        }
    }
    std::printf("  (union full: the dispatch without dynamic K, i.e. top-16 or EDV's cap; draft rel_L2 vs full top-16 "
                "without EDV; row 0 of mode 2 is filtered too)\n");
}

}  // namespace

int main() {
    // One-GPU harness settings, before the first CUDA call.
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 1);
    std::printf("=== --turbo decode dynamic K (build mode %u, threshold %u%%; modes 1 and 2 tested) ===\n",
                decode_dynk::kMode, decode_dynk::kPct);
    std::mt19937 rng(20261211u);
    Bufs b;
    CK(cudaStreamCreateWithFlags(&b.st, cudaStreamNonBlocking));
    CK(cudaMalloc(&b.blob, size_t(E) * KIMI_EXPERT_STRIDE_BYTES));
    CK(cudaMalloc(&b.x, size_t(MAXM) * W * 2u));
    CK(cudaMalloc(&b.ids, NP * 4u));
    CK(cudaMalloc(&b.gates, NP * 4u));
    CK(cudaMalloc(&b.groups, 256u * sizeof(ActiveExpertGroup)));
    CK(cudaMalloc(&b.ng, 256u));
    CK(cudaMalloc(&b.btab, 256u * 4u * 512u * 4u));
    CK(cudaMalloc(&b.partials, size_t(MAXM) * K * W * 4u));
    CK(cudaMalloc(&b.out, size_t(MAXM) * W * 4u));
    CK(cudaMalloc(&b.state, sizeof(KimiStepState)));
    CK(cudaMemset(b.state, 0, sizeof(KimiStepState)));
    CK(cudaMalloc(&b.pp, MAXM * 4u));
    CK(cudaMalloc(&b.counts, NC * sizeof(unsigned long long)));

    const std::vector<uint16_t> sc = make_scales(rng);
    fill_codes_kernel<<<1024, 256>>>(b.blob);
    CK(cudaGetLastError());
    CK(cudaMemcpy2D(b.blob + OFF_SC, KIMI_EXPERT_STRIDE_BYTES, sc.data(), KIMI_EXPERT_SCALES_BYTES,
                    KIMI_EXPERT_SCALES_BYTES, E, cudaMemcpyHostToDevice));
    {
        std::vector<uint16_t> hx(size_t(MAXM) * W);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : hx) { const float f = nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }
        CK(cudaMemcpy(b.x, hx.data(), hx.size() * 2u, cudaMemcpyHostToDevice));
    }
    CK(cudaDeviceSynchronize());

    MoeDecodeWhtTable t;
    const uint8_t* blobs[1] = {b.blob};
    EXPECT(t.build(blobs, 1u, true, true, b.st), "synthetic layer: WHT table build failed");
    std::printf("[1] exactness (baseline per-expert WHT and Pre/Post-WHT factored)\n");
    for (const MoeDecodeWht* w : {static_cast<const MoeDecodeWht*>(nullptr), t.get(0u)}) exactness(b, w, rng);
    std::printf("[2] quality / union report (Pre/Post-WHT factored, as live; 3 contexts per cell)\n");
    report(b, t.get(0u), rng);
    t.release();

    cudaFree(b.blob); cudaFree(b.x); cudaFree(b.ids); cudaFree(b.gates); cudaFree(b.groups); cudaFree(b.ng);
    cudaFree(b.btab); cudaFree(b.partials); cudaFree(b.out); cudaFree(b.state); cudaFree(b.pp); cudaFree(b.counts);
    cudaStreamDestroy(b.st);
    std::printf("%s (%d failure(s))\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
    return g_fail ? 1 : 0;
}
#endif
