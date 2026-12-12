// Single-GPU C=1 grouped dispatch, FC1 and Down on synthetic TP6 weights and routing.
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

#include "../src/kernels_moe_trellis.cu"
#include "decode_dynk_reference.h"
#include "../src/edv_special.h"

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

using dynk_test::Routing;
using dynk_test::reference;
using dynk_test::unique_experts;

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
constexpr size_t FLUSH_BYTES = 96ull << 20;
__global__ void flush_l2(const uint4* p, uint32_t* sink) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t sum = 0u;
    for (uint32_t i = tid; i < FLUSH_BYTES / sizeof(uint4); i += blockDim.x * gridDim.x) {
        const uint4 v = __ldcg(p + i);
        sum ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    sink[tid] = sum;
}

uint16_t f2h(float f) { __half h = __float2half_rn(f); uint16_t b; std::memcpy(&b, &h, 2); return b; }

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
    uint4* flush = nullptr;
    uint32_t* sink = nullptr;
    cudaEvent_t start{}, stop{};
#if KIMI_TURBO_DECODE_DYNK_STATS
    unsigned long long* counts = nullptr;
#endif
    cudaStream_t st = nullptr;
};

enum class Rule { Off, Gate, Union };

struct Launch {
    uint32_t M;
    bool tree;
    bool edv;
    Rule rule;
    uint32_t bound;
    uint32_t exact_rows = 0u;
    uint32_t cap = EDV_CAP;
};

struct Result : Routing {
    uint32_t groups = 0u;
    std::vector<float> out;
#if KIMI_TURBO_DECODE_DYNK_STATS
    unsigned long long c[decode_dynk::kCounters]{};
#endif
};

// Gate-only reference launcher. All levels share the same serving kernel.
void dispatch_gate(const Bufs& b, const MoeDecodeWht* w, const Launch& L) {
    const bool edv = L.edv && L.bound >= 2u;
    const bool pre = moe_dec_prewht_on(w);
    const uint32_t grid = pre ? 1u + (L.bound * 28u + 7u) / 8u : 1u;
    auto launch = launch_dispatch_dynk<false, false>;
#if KIMI_TURBO_FC1_BTAB
    if (moe_dec_fc1_mode(w, true, L.bound * K).packed_fc1) launch = launch_dispatch_dynk<true, false>;
#endif
    launch(edv, true, grid, b.st, b.ids, b.gates, b.groups, b.ng, b.state,
        L.bound, pre ? b.x : nullptr, pre ? w->sign_in_mask : nullptr, pre ? w->x_wht : nullptr,
        edv ? b.pp : nullptr, L.cap
#if KIMI_TURBO_DECODE_DYNK_STATS
        , b.counts
#endif
        );
}

template <uint32_t Pct>
Result run(const Bufs& b, const MoeDecodeWht* w, const Routing& R, const Launch& L, float* us = nullptr) {
    CK(cudaMemcpyAsync(b.ids, R.ids.data(), NP * 4u, cudaMemcpyHostToDevice, b.st));
    CK(cudaMemcpyAsync(b.gates, R.g.data(), NP * 4u, cudaMemcpyHostToDevice, b.st));
    KimiStepState s{};
    s.active_rows = L.M;
    constexpr auto level = (85u - Pct) / 5u;
    static_assert(decode_dynk::percent(level) == Pct);
    s.flags = decode_dynk::step_flags((L.tree ? 2u : 0u) | (L.exact_rows << 16), level);
    CK(cudaMemcpyAsync(b.state, &s, sizeof(s), cudaMemcpyHostToDevice, b.st));
    float pp[MAXM] = {};
    if (L.edv) {
        pp[0] = 1.0f;
        for (uint32_t i = 1; i < MAXM; i++) pp[i] = pp[i - 1] * 0.75f;
    }
    CK(cudaMemcpyAsync(b.pp, pp, sizeof(pp), cudaMemcpyHostToDevice, b.st));
#if KIMI_TURBO_DECODE_DYNK_STATS
    CK(cudaMemsetAsync(b.counts, 0, sizeof(Result{}.c), b.st));
#endif
    CK(cudaMemsetAsync(b.out, 0xff, size_t(MAXM) * W * 4u, b.st));
    const uint32_t em = L.bound, mg = em * K;
#if KIMI_TURBO_FC1_BTAB
    const auto fc1_mode = moe_dec_fc1_mode(w, true, mg);
#else
    const auto fc1_mode = w;
#endif
    if (us) {
        flush_l2<<<192, 256, 0, b.st>>>(b.flush, b.sink);
        CK(cudaEventRecord(b.start, b.st));
    }
    if (L.rule != Rule::Gate) {
        launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, b.state, em, b.st, fc1_mode, b.x, L.edv ? b.pp : nullptr,
                                  L.edv ? L.cap : 0u, true, L.rule != Rule::Off
#if KIMI_TURBO_DECODE_DYNK_STATS
                                  , b.counts
#endif
                                  );
    } else {
        dispatch_gate(b, w, L);
    }
    launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, mg, b.btab, b.st, fc1_mode, MoeLayout::Full, b.partials, em);
    launch_moe_tp6_k1p5_down_quadob(b.btab, b.blob, b.groups, b.ng, mg, b.out, b.st, b.partials, b.state, em, b.ids,
                                    false, w);
    CK(cudaGetLastError());
    if (us) {
        CK(cudaEventRecord(b.stop, b.st));
        CK(cudaEventSynchronize(b.stop));
        CK(cudaEventElapsedTime(us, b.start, b.stop));
        *us *= 1000.0f;
        return {};
    }
    CK(cudaStreamSynchronize(b.st));
    Result r;
    CK(cudaMemcpy(&r.groups, b.ng, sizeof(r.groups), cudaMemcpyDeviceToHost));
    r.out.resize(size_t(L.M) * W);
    r.ids.resize(NP);
    r.g.resize(NP);
    CK(cudaMemcpy(r.out.data(), b.out, r.out.size() * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r.ids.data(), b.ids, NP * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r.g.data(), b.gates, NP * 4u, cudaMemcpyDeviceToHost));
#if KIMI_TURBO_DECODE_DYNK_STATS
    CK(cudaMemcpy(r.c, b.counts, sizeof(r.c), cudaMemcpyDeviceToHost));
#endif
    return r;
}

#if KIMI_TURBO_DECODE_DYNK_STATS || KIMI_TURBO_EDV_SPECIAL_GUARD
uint32_t row_live(const std::vector<uint32_t>& ids, uint32_t r) {
    uint32_t n = 0u;
    for (uint32_t k = 0; k < K; k++) n += ids[r * K + k] < E ? 1u : 0u;
    return n;
}

#endif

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

struct Metrics {
    uint32_t experts = 0u, groups = 0u;
    double mean_mass = 1.0, min_mass = 1.0, rel_max = 0.0;
};

template <uint32_t pct>
Metrics check(const Bufs& b, const MoeDecodeWht* w, const Result& base, const Result& got, const Launch& L) {
    const bool active = L.rule != Rule::Off && L.tree && L.M >= 2u;
    const Routing want = active ? reference(base, L.M, pct, L.rule == Rule::Union) : Routing{base.ids, base.g};
    EXPECT(want.ids == got.ids && std::memcmp(want.g.data(), got.g.data(), NP * sizeof(float)) == 0,
           "reference picks M=%u bound=%u pct=%u rule=%d", L.M, L.bound, pct, int(L.rule));
    EXPECT(rows_equal(base.out, got.out, 0u), "root output M=%u pct=%u", L.M, pct);
    Launch replay = L;
    replay.edv = false;
    replay.rule = Rule::Off;
    const auto expected = active ? run<pct>(b, w, want, replay).out : base.out;
    for (uint32_t r = 0u; r < L.M; ++r)
        EXPECT(rows_equal(expected, got.out, r), "MoE output M=%u row=%u pct=%u rule=%d", L.M, r, pct, int(L.rule));
    Metrics m;
    m.experts = unique_experts(got.ids, L.M);
    m.groups = dynk_test::group_count(got.ids, L.M);
    EXPECT(m.groups == got.groups, "dispatch group count M=%u", L.M);
    double sum = 0.0;
    for (uint32_t r = 1; r < L.M; ++r) {
        double kept = 0.0, total = 0.0, renorm = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t i = r * K + k;
            if (base.ids[i] < E) total += base.g[i];
            if (got.ids[i] < E) {
                kept += base.g[i];
                renorm += got.g[i];
            }
        }
        const double frac = total > 0.0 ? kept / total : 1.0;
        EXPECT(frac + 1e-6 >= pct / 100.0 && std::fabs(renorm - total) <= 1e-5, "retained mass M=%u r=%u", L.M, r);
        m.min_mass = std::min(m.min_mass, frac);
        sum += frac;
        m.rel_max = std::max(m.rel_max, rel_l2(base.out, got.out, r));
    }
    if (L.M > 1u) m.mean_mass = sum / (L.M - 1u);
    EXPECT(std::all_of(got.out.begin(), got.out.end(), [](float v){return std::isfinite(v);}), "nonfinite MoE output");
#if KIMI_TURBO_DECODE_DYNK_STATS
    uint32_t picks = 0u;
    for (uint32_t r = 1; r < L.M; ++r) picks += row_live(got.ids, r);
    EXPECT(got.c[decode_dynk::kCountLaunches] == unsigned(active) &&
           got.c[decode_dynk::kCountRows] == (active ? L.M - 1u : 0u) &&
           got.c[decode_dynk::kCountPicks] == (active ? picks : 0u) &&
           got.c[decode_dynk::kCountUnion] == (active ? m.experts : 0u), "device counters");
#endif
    return m;
}

template <uint32_t Pct>
void check_edv_cap(const Bufs& b, const MoeDecodeWht* w) {
    // All 48 experts are distinct. EDV pins the root and slot zero of each draft.
    // Row 1 has the higher path probability. Row 2 wins its remaining places in expert-ID order.
    Routing input{std::vector<uint32_t>(NP, DROP), std::vector<float>(NP)};
    for (uint32_t i = 0; i < 3u * K; ++i) {
        input.ids[i] = i;
        input.g[i] = 1.0f / K;
    }
    Launch L{3u, true, true, Rule::Off, MAXM};
    const Result base = run<Pct>(b, w, input, L);
    for (uint32_t i = 0; i < 3u * K; ++i) {
        const uint32_t expected_id = i < 36u ? i : DROP;
        const float expected_gate = i < 32u ? 1.0f / K : (i < 36u ? 0.25f : 0.0f);
        EXPECT(base.ids[i] == expected_id && base.g[i] == expected_gate, "EDV survivor slot=%u", i);
    }
    for (Rule rule : {Rule::Gate, Rule::Union}) {
        L.rule = rule;
        check<Pct>(b, w, base, run<Pct>(b, w, input, L), L);
    }
}

#if KIMI_TURBO_EDV_SPECIAL_GUARD
// Three marker leaves and a high-probability ordinary branch. Its rows
// share 16 experts, so all fit even in the root-inclusive unguarded run.
void check_guard_budget(const Bufs& b, const MoeDecodeWht* w, uint32_t m, Rule rule) {
    KimiStepState tree{};
    tree.tree_parent[0] = -1;
    tree.tokens[m - 3] = 7;
    tree.tokens[m - 2] = 42;
    tree.tokens[m - 1] = 900;
    const auto mask = edv_exact_rows({7, 42, 900}, tree.tokens, tree.tree_parent, m);
    EXPECT(mask == (1u | (7u << (m - 3))), "marker mask M=%u", m);
    Routing input{std::vector<uint32_t>(NP, DROP), std::vector<float>(NP)};
    for (uint32_t r = 0; r < m; ++r) {
        const auto group = (mask & (1u << r)) ? r : 1u;
        for (uint32_t k = 0; k < K; ++k) {
            input.ids[r * K + k] = group * K + k;
            input.g[r * K + k] = 1.f / K;
        }
    }

    // With four disjoint full rows the former guard left zero optional
    // places. Cap 1 reproduces that selection with the single shared pin.
    Launch arms[] = {{m, true, true, rule, m}, {m, true, true, rule, m, mask, 1},
                     {m, true, true, rule, m, mask}};
    const auto off = run<75>(b, w, input, arms[0]);
    const auto starved = run<75>(b, w, input, arms[1]);
    const auto fixed = run<75>(b, w, input, arms[2]);
    for (uint32_t r = 0; r < m; ++r) {
        const bool full = mask & (1u << r);
        const auto& want = full ? starved : off;
        EXPECT(rows_equal(want.out, fixed.out, r) &&
               !std::memcmp(want.ids.data() + r * K, fixed.ids.data() + r * K, K * sizeof(uint32_t)) &&
               !std::memcmp(want.g.data() + r * K, fixed.g.data() + r * K, K * sizeof(float)),
               "guard budget M=%u r=%u", m, r);
        if (full) {
            EXPECT(row_live(fixed.ids, r) == K, "lost pin r=%u", r);
        } else {
            EXPECT(row_live(starved.ids, r) == 1 && row_live(fixed.ids, r) == (rule == Rule::Off ? K : 12u),
                   "ordinary row M=%u r=%u", m, r);
        }
    }
    float times[3][15];
    for (unsigned it = 0; it < 18; ++it) for (unsigned j = 0; j < 3; ++j) {
        const auto arm = (it + j) % 3;
        float us;
        run<75>(b, w, input, arms[arm], &us);
        if (it >= 3) times[arm][it - 3] = us;
    }
    for (auto& arm : times) std::sort(arm, arm + 15);
    std::printf("guard-budget M=%u markers=3 dynk=%d ordinary(off/starved/fixed)=%u/%u/%u "
                "us(off/starved/fixed)=%.2f/%.2f/%.2f\n", m, int(rule != Rule::Off),
                row_live(off.ids, 1), row_live(starved.ids, 1), row_live(fixed.ids, 1),
                times[0][7], times[1][7], times[2][7]);
}

void check_guard_overlap(const Bufs& b, const MoeDecodeWht* w) {
    Routing input{std::vector<uint32_t>(NP, DROP), std::vector<float>(NP)};
    for (unsigned i = 0; i < 8 * K; ++i) {
        input.ids[i] = i;
        input.g[i] = 1.f / K;
    }
    // A mandatory pin shared with row 0 and a low-score pick from a marker
    // are both free. The four ordinary drafts still get 36 private experts.
    input.ids[4 * K] = 0;
    input.ids[5 * K - 1] = 5 * K;
    Launch L{8, true, true, Rule::Off, 8, 0xe1};
    const auto got = run<75>(b, w, input, L);
    EXPECT(unique_experts(got.ids, 8) == 4 * K + EDV_CAP && got.ids[4 * K] == 0 &&
           got.ids[5 * K - 1] == 5 * K, "root and marker overlap charged against EDV");
    // All full rows vote for the last ordinary slot. Those votes must
    // not displace a higher-ranked pick of the ordinary row.
    for (unsigned r : {0u, 5u, 6u, 7u}) input.ids[r * K + 15] = K + 15;
    L.rule = Rule::Union;
    for (bool edv : {false, true}) {
        L.edv = edv;
        const auto routed = run<75>(b, w, input, L);
        for (unsigned k = 0; k < K; ++k)
            EXPECT(routed.ids[K + k] == (k < 12 ? K + k : DROP), "guard vote displaced slot %u", k);
    }
}

void check_guard_group_cost(const Bufs& b, const MoeDecodeWht* w) {
    Routing input{std::vector<uint32_t>(NP, DROP), std::vector<float>(NP)};
    // Six full rows and two ordinary rows share expert 0. Its two votes
    // put it ahead of row eight's four private picks in the reuse plan.
    for (unsigned r = 0; r < 9; ++r) {
        for (unsigned k = 0; k < K; ++k) {
            const unsigned i = r * K + k;
            input.ids[i] = k == (r == 8 ? 4u : 0u) ? 0u : i;
            input.g[i] = k < 4 ? 0.21875f : 0.125f / 12;
        }
    }
    Launch L{9, true, false, Rule::Gate, 9, 0x3f};
    const auto gate = run<75>(b, w, input, L);
    L.rule = Rule::Union;
    const auto aware = run<75>(b, w, input, L);
    EXPECT(gate.groups == 1 + 6 * 15 + 2 * 3 + 4 && gate.ids[8 * K + 4] == DROP &&
           aware.groups == gate.groups && aware.ids == gate.ids && aware.g == gate.g,
           "guarded reuse added a second group for expert 0");
}

void check_special_rows(const Bufs& b, const MoeDecodeWht* w) {
    // The marker and its child have disjoint expert sets, exceeding the EDV cap
    // together with the root. The sibling's mass is concentrated in four slots.
    constexpr uint32_t rows = 4;
    const uint32_t tokens[rows] = {23, 42, 24, 25};
    const int32_t parents[rows] = {-1, 0, 0, 1};
    const uint32_t mask = edv_exact_rows({42}, tokens, parents, rows);
    Routing input = dynk_test::top_four_routes(rows);
    for (uint32_t i = 0; i < rows * K; ++i) input.ids[i] = i;
    Launch L{rows, true, false, Rule::Off, MAXM};
    const Result full = run<80>(b, w, input, L);
    L.rule = Rule::Union;
    const Result unguarded = run<80>(b, w, input, L);
    EXPECT(row_live(unguarded.ids, 3) < K, "unguarded dyn-K must truncate the child");
    L.exact_rows = mask;
    for (bool edv : {false, true}) {
        L.edv = edv;
        for (unsigned pct : {80u, 70u}) {
            const Result got = pct == 80u ? run<80>(b, w, input, L) : run<70>(b, w, input, L);
            for (uint32_t r : {0u, 1u, 3u}) {
                EXPECT(rows_equal(full.out, got.out, r) &&
                       !std::memcmp(full.ids.data() + r * K, got.ids.data() + r * K, K * sizeof(uint32_t)) &&
                       !std::memcmp(full.g.data() + r * K, got.g.data() + r * K, K * sizeof(float)),
                       "special tree row %u differs from full routing, EDV=%d", r, edv);
            }
            const uint32_t sibling_picks = row_live(got.ids, 2);
            EXPECT(sibling_picks > 0 && sibling_picks < K, "ordinary sibling must still truncate");
#if KIMI_TURBO_DECODE_DYNK_STATS
            EXPECT(got.c[decode_dynk::kCountRows] == 1 && got.c[decode_dynk::kCountPicks] == sibling_picks &&
                   got.c[decode_dynk::kCountUnion] == 3 * K + sibling_picks, "guarded row/union counters");
#endif
        }
    }
}
#endif

// Two disjoint chains in one batch. Uniform gates make the retained prefix length
// ceil(16*pct/100), so a stale level or an off-by-one depth changes a route.
void check_batch_levels(const Bufs& b) {
    constexpr unsigned rows = 8;
    const int32_t parents[4] = {-1, 0, 1, 2};
    decode_dynk::Segment segments[2];
    decode_dynk::append_segments(segments, 0, 4, 0, parents, 1u << 3);
    decode_dynk::append_segments(segments + 1, 4, 4, 4, parents, 1u << 3);
    decode_dynk::Segment* device_segments;
    CK(cudaMalloc(&device_segments, sizeof(segments)));
    CK(cudaMemcpyAsync(device_segments, segments, sizeof(segments), cudaMemcpyHostToDevice, b.st));
    const unsigned count = 2;
    CK(cudaMemcpyAsync(b.ng, &count, sizeof(count), cudaMemcpyHostToDevice, b.st));
    std::vector<uint32_t> ids(rows * K);
    std::vector<float> gates(rows * K, 1.f / K);
    for (unsigned i = 0; i < ids.size(); ++i) ids[i] = i;
    CK(cudaMemcpyAsync(b.ids, ids.data(), ids.size() * sizeof(ids[0]), cudaMemcpyHostToDevice, b.st));
    CK(cudaMemcpyAsync(b.gates, gates.data(), gates.size() * sizeof(float), cudaMemcpyHostToDevice, b.st));
    launch_moe_dynk_segments(b.ids, b.gates, device_segments, b.ng, 4, b.st);
    CK(cudaStreamSynchronize(b.st));
    CK(cudaMemcpy(ids.data(), b.ids, ids.size() * sizeof(ids[0]), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gates.data(), b.gates, gates.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (unsigned r = 0; r < rows; ++r) {
        const unsigned local = r % 4;
        const auto level = decode_dynk::row_level(segments[r / 4].level, local >= 2);
        const bool exact = local == 0 || local == 3;
        const unsigned keep = exact ? K : (K * decode_dynk::percent(level) + 99) / 100;
        for (unsigned k = 0; k < K; ++k) {
            const unsigned i = r * K + k;
            EXPECT(ids[i] == (k < keep ? i : DROP), "batched route row=%u slot=%u", r, k);
            if (exact) EXPECT(gates[i] == 1.f / K, "batched exact gate row=%u slot=%u", r, k);
        }
    }
    CK(cudaFree(device_segments));
}

void check_group_fallback(const Bufs& b, const MoeDecodeWht* w) {
    const Routing input = dynk_test::top_four_routes(9u);
    Launch L{9u, true, true, Rule::Off, 9u};
    const Result base = run<85u>(b, w, input, L);
    L.rule = Rule::Gate;
    const Result gate = run<85u>(b, w, input, L);
    check<85u>(b, w, base, gate, L);
    L.rule = Rule::Union;
    const Result aware = run<85u>(b, w, input, L);
    const Metrics cost = check<85u>(b, w, base, aware, L);
    EXPECT(gate.groups == 20u && cost.groups == 20u && cost.experts == 20u &&
           aware.ids == gate.ids && aware.g == gate.g, "nine-row group fallback at 85%%");
}

template <uint32_t Pct>
void exactness(const Bufs& b, const MoeDecodeWht* w, std::mt19937& rng) {
#if KIMI_TURBO_EDV_SPECIAL_GUARD
    check_special_rows(b, w);
#endif
    check_edv_cap<Pct>(b, w);
    check_group_fallback(b, w);
    if constexpr (Pct != 75u) {
        const Routing input = dynk_test::overlap_routes(3u);
        Launch L{3u, true, true, Rule::Off, 3u};
        const Result base = run<75u>(b, w, input, L);
        L.rule = Rule::Union;
        EXPECT(check<75u>(b, w, base, run<75u>(b, w, input, L), L).experts == 29u,
               "three-row union at 75%%");
    }
    if constexpr (Pct >= 75u && Pct <= 85u) {
        const Routing R = dynk_test::top_four_routes();
        Launch L{2u, true, true, Rule::Off, 2u};
        const Result base = run<Pct>(b, w, R, L);
        L.rule = Rule::Gate;
        EXPECT(check<Pct>(b, w, base, run<Pct>(b, w, R, L), L).experts == 20u, "expected gate-only top four");
        L.rule = Rule::Union;
        EXPECT(check<Pct>(b, w, base, run<Pct>(b, w, R, L), L).experts == 19u, "expected root picks outside the top four");
    }
    for (uint32_t M : {1u, 2u, 3u, 5u, 8u, 15u, 16u}) {
        const Routing R = M == 2u || M == 3u ? dynk_test::overlap_routes(M) : make_routing(rng, M, 0.6f, 3.0f);
        for (bool edv : {false, true}) for (bool tree : {false, true}) {
            Launch L{M, tree, edv, Rule::Off, MAXM};
            const Result base = run<Pct>(b, w, R, L);
            L.rule = Rule::Gate;
            const auto gate = check<Pct>(b, w, base, run<Pct>(b, w, R, L), L);
            L.rule = Rule::Union;
            const Result got = run<Pct>(b, w, R, L);
            const auto aware = check<Pct>(b, w, base, got, L);
            EXPECT(aware.experts <= gate.experts && aware.groups <= gate.groups, "dispatch work increased");
            if (tree && M == 2u && Pct >= 75u && Pct <= 85u)
                EXPECT(gate.experts == 17u && aware.experts == 16u, "expected to eliminate the private expert");
            if (tree && M == 3u && Pct >= 75u && Pct <= 85u) {
                const uint32_t shared_only = (Pct * 15u + 85u) / 86u;
                const uint32_t with_private = 2u + ((Pct - 14u) * 15u + 85u) / 86u;
                EXPECT(gate.experts == 33u && aware.experts == 16u + std::min(shared_only, with_private),
                       "three-row union pct=%u", Pct);
            }
            if (tree && M == 8u) {
                const Result again = run<Pct>(b, w, R, L);
                EXPECT(again.ids == got.ids && !std::memcmp(again.g.data(), got.g.data(), NP * sizeof(float)) &&
                       !std::memcmp(again.out.data(), got.out.data(), got.out.size() * sizeof(float)), "repeatability");
            }
        }
    }
}

template <uint32_t Pct>
void report(const Bufs& b, const MoeDecodeWht* w, const Routing& R, uint32_t M, float scale) {
    Launch L{M, true, true, Rule::Off, M};
    const Result base = run<Pct>(b, w, R, L);
    L.rule = Rule::Gate;
    const Metrics gate = check<Pct>(b, w, base, run<Pct>(b, w, R, L), L);
    L.rule = Rule::Union;
    const Metrics aware = check<Pct>(b, w, base, run<Pct>(b, w, R, L), L);
    EXPECT(aware.experts <= gate.experts && aware.groups <= gate.groups, "dispatch work grew M=%u pct=%u", M, Pct);
    const Rule rules[] = {Rule::Off, Rule::Gate, Rule::Union};
    float times[3][15];
    for (uint32_t it = 0; it < 18u; ++it) for (uint32_t j = 0; j < 3u; ++j) {
        const uint32_t arm = (it + j) % 3u;
        L.rule = rules[arm];
        float us;
        run<Pct>(b, w, R, L, &us);
        if (it >= 3u) times[arm][it - 3u] = us;
    }
    for (auto& arm : times) std::sort(arm, arm + 15);
    std::printf("M=%2u scale=%.1f pct=%u U(off/gate/union)=%u/%u/%u groups=%u/%u/%u mass_mean(gate/union)=%.5f/%.5f "
                "mass_min=%.5f/%.5f rel_L2_max=%.5f/%.5f us(off/gate/union)=%.2f/%.2f/%.2f\n",
                M, scale, Pct, unique_experts(base.ids, M), gate.experts, aware.experts, base.groups, gate.groups, aware.groups,
                gate.mean_mass, aware.mean_mass, gate.min_mass, aware.min_mass, gate.rel_max, aware.rel_max,
                times[0][7], times[1][7], times[2][7]);
}

}  // namespace

int main() {
    // One-GPU harness settings, before the first CUDA call.
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 1);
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
#if KIMI_TURBO_DECODE_DYNK_STATS
    CK(cudaMalloc(&b.counts, sizeof(Result{}.c)));
#endif
    CK(cudaEventCreate(&b.start));
    CK(cudaEventCreate(&b.stop));
    CK(cudaMalloc(&b.flush, FLUSH_BYTES));
    CK(cudaMemset(b.flush, 0x5a, FLUSH_BYTES));
    CK(cudaMalloc(&b.sink, 192u * 256u * sizeof(uint32_t)));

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
    if (g_fail) return 1;
    const MoeDecodeWht* w = t.get(0u);
#ifdef KIMI_HAS_PREFILL_V7
    EXPECT(moe_dec_prewht_on(w) && moe_dec_postwht_mask(w), "synthetic layer must verify both WHT sides");
    if (g_fail) return 1;
#endif
#if KIMI_TURBO_EDV_SPECIAL_GUARD
    check_guard_overlap(b, w);
    check_guard_group_cost(b, w);
    for (unsigned m : {5u, 6u, 8u, 10u, 12u, 16u})
        for (Rule rule : {Rule::Off, Rule::Union}) check_guard_budget(b, w, m, rule);
#endif
    check_batch_levels(b);
    exactness<decode_dynk::percent(decode_dynk::kInitialLevel)>(b, nullptr, rng);
    if (w) exactness<decode_dynk::percent(decode_dynk::kInitialLevel)>(b, w, rng);
    for (uint32_t M = 1u; M <= MAXM; ++M) {
        for (float scale : {1.5f, 3.0f, 6.0f}) {
            const Routing R = make_routing(rng, M, 0.6f, scale);
            report<75u>(b, w, R, M, scale);
            report<80u>(b, w, R, M, scale);
            report<85u>(b, w, R, M, scale);
        }
    }
    t.release();

    cudaFree(b.blob); cudaFree(b.x); cudaFree(b.ids); cudaFree(b.gates); cudaFree(b.groups); cudaFree(b.ng);
    cudaFree(b.btab); cudaFree(b.partials); cudaFree(b.out); cudaFree(b.state); cudaFree(b.pp);
#if KIMI_TURBO_DECODE_DYNK_STATS
    cudaFree(b.counts);
#endif
    cudaFree(b.flush); cudaFree(b.sink);
    cudaEventDestroy(b.start); cudaEventDestroy(b.stop);
    cudaStreamDestroy(b.st);
    std::printf("%s (%d failure(s))\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
    return g_fail ? 1 : 0;
}
#endif
