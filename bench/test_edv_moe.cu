// test_edv_moe.cu — Opt-in --turbo Foveated-EDV MoE filter (launch_moe_group_dispatch with edv_path_prob / edv_max_u).
//
//   1. Synthetic layer (exact rank*.kimi expert blob layout, random trellis codes, sign-invariant scales):
//      a. The rewritten topk_ids / topk_gates match a host reference of the algorithm bit for bit
//         (M = 2..16, caps 1..255, graph-style launch bound 16 and explicit M), including pin / cap invariants
//         (each draft row keeps its largest-gate slot).
//      d. Gate edge cases: the renormalization (kept_sum = 1e-39 with orig_sum ~ 1, zero / NaN / Inf sums) device
//         vs host bit for bit; a denormal or zero gate at the biased slot 0 (the argmax pick is kept); NaN / +-Inf /
//         negative gates are sanitized to 0, outputs stay finite and row 0 stays bit-identical.
//      b. Row 0 of the MoE output is bit-identical to full top-16 (max |diff| == 0); the output is bit-deterministic.
//      c. Disarmed cases are bit-identical to the default dispatch for every row: path_prob[0] != 1, tree flag
//         clear, M = 1, cap >= U. The default launch (no EDV arguments) equals the disarmed EDV launch.
//   2. Optional real pack (argv[1] = rank*.kimi pack_v6 file), M = 6, chain path_prob 0.75^r, synthetic sigmoid
//      top-16 routing correlated across rows so that full top-16 touches U ~ 56 unique experts:
//      a. Row 0 is bit-identical to full top-16 on every sampled real layer (Pre/Post-WHT factored, as live).
//      b. Draft-row rel_L2 and cosine vs full top-16 for U_keep = 24, 28, 32, 36 (and pinned-only).
//      c. Cold-L2 latency of dispatch + FC1 + Down + reduce per layer and projected x92 ms/step.
//   The outputs are this rank's TP6 slice of the routed MoE sum (the other ranks hold the other column slices).
#include "kimi_kernels.cuh"
#include "kimi_moe_decode_wht.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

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
constexpr uint32_t NP   = MAXM * K;  // 256 picks
constexpr uint32_t NSC  = KIMI_EXPERT_SCALES_BYTES / 2u;
constexpr uint64_t OFF_SC = 3ull * KIMI_EXPERT_CODES_BYTES;
constexpr uint32_t SC_GSU = 0u, SC_GSV = 3584u, SC_USU = 4096u, SC_USV = 7680u, SC_DSU = 8192u, SC_DSV = 8704u;
constexpr uint32_t DROP = 0xFFFFFFFFu;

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

// Read-only L2 flush (~96 MiB streamed; a memset flush would leave dirty lines that write back inside the timing).
__global__ void l2_flush_kernel(const uint4* __restrict__ p, uint64_t n, uint32_t* sink) {
    uint32_t acc = 0u;
    for (uint64_t i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint4 v = __ldcg(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9E3779B9u) *sink = acc;
}

// Sign-invariant scales (so the Pre/Post-WHT decode factoring verifies, as on the real pack).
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
    cudaStream_t st = nullptr;
};
constexpr uint64_t FLUSH_BYTES = 96ull << 20;

struct Routing {
    std::vector<uint32_t> ids;  // [16 * 16], rows >= M ignored
    std::vector<float> g;
};

// Uploads routing, active rows, tree flag and path_prob (pp == nullptr: zeros = disarmed).
void upload(const Bufs& b, const Routing& R, uint32_t M, const float* pp, bool tree_flag, cudaStream_t st) {
    CK(cudaMemcpyAsync(b.ids, R.ids.data(), NP * 4u, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(b.gates, R.g.data(), NP * 4u, cudaMemcpyHostToDevice, st));
    KimiStepState s{};
    s.active_rows = M;
    s.flags = tree_flag ? 2u : 0u;
    CK(cudaMemcpyAsync(b.state, &s, sizeof(s), cudaMemcpyHostToDevice, st));
    float h[MAXM] = {};
    if (pp) std::memcpy(h, pp, sizeof(h));
    CK(cudaMemcpyAsync(b.pp, h, sizeof(h), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
}

enum class Mode { Default, Edv };

void run_moe(const Bufs& b, const MoeDecodeWht* w, uint32_t M, bool graph_style, Mode mode, uint32_t cap) {
    const uint32_t em = graph_style ? MAXM : M;
    const uint32_t mg = std::min<uint32_t>(256u, em * K);
    if (mode == Mode::Edv) {
        launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, b.state, em, b.st, w, b.x, b.pp, cap);
    } else {
        launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, b.state, em, b.st, w, b.x);
    }
    launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, mg, b.btab, b.st, w);
    launch_moe_tp6_k1p5_down_quadob(b.btab, b.blob, b.groups, b.ng, mg, b.out, b.st, b.partials, b.state, em, b.ids,
                                    false, w);
    CK(cudaGetLastError());
}

struct Result {
    std::vector<float> out;      // [M, W]
    std::vector<uint32_t> ids;   // [256] after dispatch
    std::vector<float> g;        // [256] after dispatch
};

Result run_get(const Bufs& b, const MoeDecodeWht* w, const Routing& R, uint32_t M, const float* pp, bool tree_flag,
               bool graph_style, Mode mode, uint32_t cap) {
    upload(b, R, M, pp, tree_flag, b.st);
    CK(cudaMemsetAsync(b.out, 0xFF, size_t(MAXM) * W * 4u, b.st));  // NaN canary
    run_moe(b, w, M, graph_style, mode, cap);
    CK(cudaStreamSynchronize(b.st));
    Result r;
    r.out.resize(size_t(M) * W);
    r.ids.resize(NP);
    r.g.resize(NP);
    CK(cudaMemcpy(r.out.data(), b.out, r.out.size() * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r.ids.data(), b.ids, NP * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r.g.data(), b.gates, NP * 4u, cudaMemcpyDeviceToHost));
    return r;
}

// ---- Host reference of moe_edv_filter (same arithmetic order) ----
// Pinned slot of row r: the valid slot with the largest positive sanitized gate, smallest slot on ties; 0 if none.
uint32_t pin_slot_host(const Routing& R, uint32_t r) {
    uint32_t best = 0u;
    float bg = 0.0f;
    for (uint32_t k = 0; k < K; k++) {
        const uint32_t t = r * K + k;
        const float gs = (R.ids[t] < E) ? moe_edv_sanitize_gate(R.g[t]) : 0.0f;
        if (gs > bg) { bg = gs; best = k; }
    }
    return best;
}

void edv_host(const Routing& R, uint32_t M, const float* pp_in, uint32_t cap, std::vector<uint32_t>& ids,
              std::vector<float>& g, uint32_t* n_pinned_out = nullptr) {
    ids = R.ids;
    g = R.g;
    const uint32_t n = M * K;
    float pp[MAXM];
    for (uint32_t i = 0; i < MAXM; i++) pp[i] = (pp_in[i] >= 0.01f) ? std::fmin(pp_in[i], 1.0f) : 0.01f;
    std::vector<uint32_t> sid(NP, DROP), owner(NP), pslot(MAXM, 0u);
    std::vector<float> sg(NP, 0.0f), score(NP, 0.0f);
    std::vector<uint8_t> valid(NP, 0), is_owner(NP, 0), pinned(NP, 0), keep_owner(NP, 0);
    for (uint32_t t = 0; t < NP; t++) {
        valid[t] = (t < n && R.ids[t] < E);
        if (valid[t]) { sid[t] = R.ids[t]; sg[t] = moe_edv_sanitize_gate(R.g[t]); }
    }
    for (uint32_t r = 0; r < M; r++) pslot[r] = pin_slot_host(R, r);
    for (uint32_t t = 0; t < n; t++) {
        owner[t] = t;
        if (!valid[t]) continue;
        const uint32_t r = t >> 4u;
        for (uint32_t j = 0; j < (r << 4u); j++) if (sid[j] == sid[t]) { owner[t] = j; break; }
        is_owner[t] = (owner[t] == t);
        if (!is_owner[t]) continue;
        pinned[t] = (r == 0u);
        if (pinned[t]) continue;
        float s = 0.0f;
        for (uint32_t rr = r; rr < M; rr++) {
            const uint32_t tp = rr * K + pslot[rr];
            if (valid[tp] && sid[tp] == sid[t]) pinned[t] = 1u;
            bool in_row = false;
            float ge = 0.0f;
            for (uint32_t j = 0; j < K; j++) {
                if (sid[rr * K + j] == sid[t]) { in_row = true; ge = sg[rr * K + j]; }  // last match, as the kernel
            }
            if (in_row) s = std::fmaf(pp[rr], ge, s);
        }
        if (!(s >= 0.0f)) s = 0.0f;
        score[t] = s;
    }
    uint32_t npin = 0u;
    for (uint32_t t = 0; t < n; t++) npin += (is_owner[t] && pinned[t]) ? 1u : 0u;
    if (n_pinned_out) *n_pinned_out = npin;
    const uint32_t budget = cap > npin ? cap - npin : 0u;
    for (uint32_t t = 0; t < n; t++) {
        if (!is_owner[t]) continue;
        if (pinned[t]) { keep_owner[t] = 1u; continue; }
        uint32_t rank = 0u;
        for (uint32_t j = 0; j < n; j++) {
            if (!is_owner[j] || pinned[j]) continue;
            rank += (score[j] > score[t] || (score[j] == score[t] && sid[j] < sid[t])) ? 1u : 0u;
        }
        keep_owner[t] = rank < budget;
    }
    for (uint32_t r = 1u; r < M; r++) {
        float a[16], c[16];
        bool keep[16];
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t t = r * K + k;
            keep[k] = valid[t] && keep_owner[owner[t]];
            a[k] = valid[t] ? sg[t] : 0.0f;
            c[k] = keep[k] ? sg[t] : 0.0f;
        }
        for (uint32_t off = 8u; off > 0u; off >>= 1u) {
            float a2[16], c2[16];
            for (uint32_t k = 0; k < K; k++) { a2[k] = a[k] + a[k ^ off]; c2[k] = c[k] + c[k ^ off]; }
            std::memcpy(a, a2, sizeof(a)); std::memcpy(c, c2, sizeof(c));
        }
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t t = r * K + k;
            if (!valid[t]) continue;
            if (!keep[k]) { ids[t] = DROP; g[t] = 0.0f; }
            else g[t] = moe_edv_renorm_gate(sg[t], c[k], a[k]);
        }
    }
}

uint32_t unique_experts(const std::vector<uint32_t>& ids, uint32_t M) {
    std::vector<uint8_t> seen(E, 0);
    uint32_t u = 0;
    for (uint32_t t = 0; t < M * K; t++) if (ids[t] < E && !seen[ids[t]]) { seen[ids[t]] = 1; u++; }
    return u;
}

// Sigmoid top-16 routing for M rows of one "context": logits = mu + sigma * (rho * base + sqrt(1 - rho^2) * z_r),
// gates = sigmoid scores of the top-16 normalized to sum 1 (Kimi norm_topk_prob), sorted descending (k = 0 is top-1).
Routing make_ctx_routing(std::mt19937& rng, uint32_t M, float rho) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> base(E);
    for (auto& v : base) v = nd(rng);
    Routing R;
    R.ids.assign(NP, DROP);
    R.g.assign(NP, 0.0f);
    const float a = std::sqrt(std::max(0.0f, 1.0f - rho * rho));
    std::vector<std::pair<float, uint32_t>> sc(E);
    for (uint32_t r = 0; r < M; r++) {
        for (uint32_t e = 0; e < E; e++) {
            const float logit = -4.0f + 1.5f * (rho * base[e] + a * nd(rng));
            sc[e] = {1.0f / (1.0f + std::exp(-logit)), e};
        }
        std::partial_sort(sc.begin(), sc.begin() + K, sc.end(), [](const auto& x, const auto& y) {
            return x.first > y.first || (x.first == y.first && x.second < y.second);
        });
        float sum = 0.0f;
        for (uint32_t k = 0; k < K; k++) sum += sc[k].first;
        for (uint32_t k = 0; k < K; k++) { R.ids[r * K + k] = sc[k].second; R.g[r * K + k] = sc[k].first / sum; }
    }
    return R;
}

// Uniform random routing (distinct experts per row) from a small pool, for the exactness suite.
Routing make_pool_routing(std::mt19937& rng, uint32_t pool_n) {
    std::vector<uint32_t> pool(E);
    for (uint32_t e = 0; e < E; e++) pool[e] = e;
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize(pool_n);
    std::uniform_real_distribution<float> ug(0.02f, 0.2f);
    Routing R;
    R.ids.assign(NP, DROP);
    R.g.assign(NP, 0.0f);
    for (uint32_t m = 0; m < MAXM; m++) {
        std::vector<uint32_t> p = pool;
        std::shuffle(p.begin(), p.end(), rng);
        std::vector<float> gg(K);
        for (auto& v : gg) v = ug(rng);
        std::sort(gg.begin(), gg.end(), std::greater<float>());
        float s = 0.0f;
        for (float v : gg) s += v;
        for (uint32_t k = 0; k < K; k++) { R.ids[m * K + k] = p[k]; R.g[m * K + k] = gg[k] / s; }
    }
    return R;
}

void chain_pp(float* pp, float alpha) {
    pp[0] = 1.0f;
    for (uint32_t i = 1; i < MAXM; i++) pp[i] = pp[i - 1] * alpha;
}

bool row_bits_equal(const std::vector<float>& a, const std::vector<float>& b, uint32_t r) {
    return std::memcmp(a.data() + size_t(r) * W, b.data() + size_t(r) * W, W * 4u) == 0;
}

float row_max_abs_diff(const std::vector<float>& a, const std::vector<float>& b, uint32_t r) {
    float m = 0.0f;
    for (uint32_t c = 0; c < W; c++) {
        const float d = std::fabs(a[size_t(r) * W + c] - b[size_t(r) * W + c]);
        m = (d > m || d != d) ? d : m;
    }
    return m;
}

void row_metrics(const std::vector<float>& ref, const std::vector<float>& got, uint32_t r, double& rel_l2, double& cosv,
                 bool& finite) {
    double dd = 0.0, rr = 0.0, gg = 0.0, rg = 0.0;
    finite = true;
    for (uint32_t c = 0; c < W; c++) {
        const double x = ref[size_t(r) * W + c], y = got[size_t(r) * W + c];
        if (!std::isfinite(x) || !std::isfinite(y)) { finite = false; continue; }
        dd += (x - y) * (x - y); rr += x * x; gg += y * y; rg += x * y;
    }
    rel_l2 = rr > 0.0 ? std::sqrt(dd / rr) : 0.0;
    cosv = (rr > 0.0 && gg > 0.0) ? rg / std::sqrt(rr * gg) : 1.0;
}

// ---------------------------------------------------------------- Section 1: synthetic exactness
void exactness_suite(const Bufs& b, const MoeDecodeWht* w, std::mt19937& rng) {
    uint32_t n_cases = 0u, n_pruned = 0u;
    const uint32_t caps[] = {1u, 8u, 24u, 32u, 36u, 255u};
    const uint32_t Ms[] = {2u, 3u, 6u, 8u, 16u};
    for (uint32_t M : Ms) {
        for (uint32_t pool_n : {40u, 120u, 896u}) {
            const Routing R = make_pool_routing(rng, pool_n);
            float pp[MAXM];
            chain_pp(pp, 0.7f);
            pp[2] = std::nanf("");  // NaN / tiny / > 1 path_prob are clamped to [0.01, 1]
            pp[3] = 1e-6f;
            pp[4] = 3.0f;
            const Result full = run_get(b, w, R, M, nullptr, true, true, Mode::Default, 0u);
            for (uint32_t cap : caps) {
                for (bool graph_style : {true, false}) {
                    const Result got = run_get(b, w, R, M, pp, true, graph_style, Mode::Edv, cap);
                    std::vector<uint32_t> hid; std::vector<float> hg;
                    uint32_t npin = 0u;
                    edv_host(R, M, pp, cap, hid, hg, &npin);
                    n_cases++;
                    uint32_t bad = 0u;
                    for (uint32_t t = 0; t < M * K; t++) bad += (got.ids[t] != hid[t] || fbits(got.g[t]) != fbits(hg[t]));
                    EXPECT(bad == 0u, "M=%u pool=%u cap=%u %s: %u picks differ from host reference", M, pool_n, cap,
                           graph_style ? "graph" : "explicit", bad);
                    const uint32_t u0 = unique_experts(R.ids, M), u1 = unique_experts(got.ids, M);
                    EXPECT(u1 <= std::max(cap, npin), "M=%u cap=%u: U %u > max(cap, pinned %u)", M, cap, u1, npin);
                    EXPECT(u1 == std::min(u0, std::max(cap, npin)), "M=%u cap=%u: U %u, expected %u", M, cap, u1,
                           std::min(u0, std::max(cap, npin)));
                    for (uint32_t k = 0; k < K; k++) EXPECT(got.ids[k] == R.ids[k] && fbits(got.g[k]) == fbits(R.g[k]),
                                                            "row 0 pick %u rewritten", k);
                    for (uint32_t r = 1; r < M; r++) {
                        const uint32_t ps = pin_slot_host(R, r);
                        EXPECT(got.ids[r * K + ps] == R.ids[r * K + ps], "M=%u cap=%u row %u pinned slot %u dropped", M,
                               cap, r, ps);
                        double s = 0.0, s0 = 0.0;
                        for (uint32_t k = 0; k < K; k++) { s += got.g[r * K + k]; s0 += R.g[r * K + k]; }
                        EXPECT(std::fabs(s - s0) <= 1e-5 * s0, "M=%u cap=%u row %u gate sum %.7f vs %.7f", M, cap, r, s, s0);
                    }
                    EXPECT(row_bits_equal(full.out, got.out, 0u), "M=%u cap=%u: row 0 not bit-identical (max %.3e)", M,
                           cap, row_max_abs_diff(full.out, got.out, 0u));
                    if (u1 == u0) {
                        bool same = true;
                        for (uint32_t r = 0; r < M; r++) same = same && row_bits_equal(full.out, got.out, r);
                        EXPECT(same, "M=%u cap=%u >= U=%u: output not bit-identical to full top-16", M, cap, u0);
                    } else {
                        n_pruned++;
                    }
                    bool fin = true;
                    for (float v : got.out) fin = fin && std::isfinite(v);
                    EXPECT(fin, "M=%u cap=%u: non-finite output", M, cap);
                    if (cap == 24u && graph_style) {
                        const Result again = run_get(b, w, R, M, pp, true, true, Mode::Edv, cap);
                        EXPECT(std::memcmp(again.out.data(), got.out.data(), got.out.size() * 4u) == 0 &&
                               again.ids == got.ids, "M=%u: EDV not bit-deterministic", M);
                    }
                }
            }
        }
    }
    std::printf("  host-reference exactness: %u cases (%u pruned), row 0 0-ULP, caps/pins/gate sums OK\n", n_cases,
                n_pruned);

    // Disarmed / no-op cases: every row bit-identical to the default dispatch.
    const Routing R = make_pool_routing(rng, 896u);
    float pp[MAXM];
    chain_pp(pp, 0.7f);
    for (uint32_t M : {1u, 6u, 16u}) {
        const Result full = run_get(b, w, R, M, nullptr, true, true, Mode::Default, 0u);
        float off[MAXM];
        std::memcpy(off, pp, sizeof(off));
        off[0] = 0.0f;
        struct Case { const char* what; const float* p; bool tree; } cs[] = {
            {"path_prob[0] = 0 (disarmed)", off, true},
            {"tree flag clear (micro-prefill)", pp, false},
            {"zero path_prob (never armed)", nullptr, true},
        };
        for (const auto& c : cs) {
            const Result got = run_get(b, w, R, M, c.p, c.tree, true, Mode::Edv, 24u);
            EXPECT(std::memcmp(full.out.data(), got.out.data(), full.out.size() * 4u) == 0 && got.ids == R.ids,
                   "M=%u %s: not bit-identical to default", M, c.what);
        }
        if (M == 1u) {
            const Result got = run_get(b, w, R, 1u, pp, true, true, Mode::Edv, 1u);
            EXPECT(std::memcmp(full.out.data(), got.out.data(), full.out.size() * 4u) == 0 && got.ids == R.ids,
                   "M=1 armed: not bit-identical to default");
        }
        const Result again = run_get(b, w, R, M, nullptr, true, false, Mode::Default, 0u);
        EXPECT(std::memcmp(full.out.data(), again.out.data(), full.out.size() * 4u) == 0,
               "M=%u default: graph-style vs explicit launch differ", M);
    }
    std::printf("  disarmed (path_prob[0] != 1, tree flag clear, M = 1) and cap >= U: bit-identical to default\n");
}

// ---------------------------------------------------------------- Section 1b: gate edge cases
__global__ void renorm_probe_kernel(const float* in, float* out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[2u * i]      = moe_edv_renorm_gate(moe_edv_sanitize_gate(in[3u * i]), in[3u * i + 1u], in[3u * i + 2u]);
        out[2u * i + 1u] = moe_edv_sanitize_gate(in[3u * i]);
    }
}

// Every rewritten id / gate equals the host reference; returns the number of differing picks.
uint32_t host_diff(const Result& got, const Routing& R, uint32_t M, const float* pp, uint32_t cap) {
    std::vector<uint32_t> hid; std::vector<float> hg;
    edv_host(R, M, pp, cap, hid, hg);
    uint32_t bad = 0u;
    for (uint32_t t = 0; t < M * K; t++) bad += (got.ids[t] != hid[t] || fbits(got.g[t]) != fbits(hg[t]));
    return bad;
}

void edge_suite(const Bufs& b, const MoeDecodeWht* w, std::mt19937& rng) {
    // (i-a) The renormalization itself, device vs host, bit for bit: kept_sum = 1e-39 with orig_sum ~ 1 must not
    //       overflow (the old g * (orig_sum / kept_sum) gives Inf), and bad sums leave the sanitized gate unscaled.
    {
        const float inf = INFINITY, nan = std::nanf("");
        const float cases[][3] = {  // g, kept_sum, orig_sum
            {1e-39f, 1e-39f, 1.0f}, {5e-40f, 1e-39f, 0.99999994f}, {1e-39f, 1e-39f, 1e-39f}, {0.25f, 0.5f, 1.0f},
            {0.3f, 0.0f, 1.0f}, {0.3f, -0.0f, 1.0f}, {0.3f, nan, 1.0f}, {0.3f, inf, 1.0f}, {0.3f, 0.5f, inf},
            {0.3f, 0.5f, nan}, {nan, 0.5f, 1.0f}, {inf, 0.5f, 1.0f}, {-inf, 0.5f, 1.0f}, {-0.2f, 0.5f, 1.0f},
            {3.0e38f, 3.2e38f, 3.4e38f}, {1.4e-45f, 1.4e-45f, 1.0f},
        };
        const uint32_t n = sizeof(cases) / sizeof(cases[0]);
        float* d_in = nullptr;
        float* d_out = nullptr;
        CK(cudaMalloc(&d_in, sizeof(cases)));
        CK(cudaMalloc(&d_out, n * 2u * sizeof(float)));
        CK(cudaMemcpy(d_in, cases, sizeof(cases), cudaMemcpyHostToDevice));
        renorm_probe_kernel<<<1, 32>>>(d_in, d_out, n);
        CK(cudaGetLastError());
        std::vector<float> dev(n * 2u);
        CK(cudaMemcpy(dev.data(), d_out, dev.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(d_in);
        cudaFree(d_out);
        for (uint32_t i = 0; i < n; i++) {
            const float gs = moe_edv_sanitize_gate(cases[i][0]);
            const float h = moe_edv_renorm_gate(gs, cases[i][1], cases[i][2]);
            EXPECT(fbits(dev[2u * i]) == fbits(h) && fbits(dev[2u * i + 1u]) == fbits(gs),
                   "renorm case %u: device %a / %a vs host %a / %a", i, dev[2u * i], dev[2u * i + 1u], h, gs);
            EXPECT(std::isfinite(h) && h >= 0.0f, "renorm case %u: %a not a finite non-negative gate", i, h);
        }
        EXPECT(fbits(moe_edv_renorm_gate(1e-39f, 1e-39f, 1.0f)) == fbits(1.0f), "1e-39 / 1e-39 * 1 != 1");
        const volatile float old_ratio = 1.0f / 1e-39f;  // the pre-fix order overflowed here
        EXPECT(std::isinf(1e-39f * old_ratio), "old formula unexpectedly finite (test premise)");
        EXPECT(fbits(moe_edv_renorm_gate(0.3f, 0.0f, 1.0f)) == fbits(0.3f) &&
               fbits(moe_edv_renorm_gate(0.3f, nan, 1.0f)) == fbits(0.3f) &&
               fbits(moe_edv_renorm_gate(0.3f, 0.5f, inf)) == fbits(0.3f), "bad sums must leave the gate unscaled");
    }

    float pp[MAXM];
    chain_pp(pp, 0.7f);
    constexpr uint32_t M = 6u;
    auto row_finite = [](const Result& r, uint32_t row) {
        for (uint32_t c = 0; c < W; c++) if (!std::isfinite(r.out[size_t(row) * W + c])) return false;
        return true;
    };
    auto row_nonzero = [](const Result& r, uint32_t row) {
        for (uint32_t c = 0; c < W; c++) if (r.out[size_t(row) * W + c] != 0.0f) return true;
        return false;
    };
    for (uint32_t cap : {1u, 31u, 36u}) {
        // (i-b) Kernel: row 1's biased slot 0 carries a denormal gate (1e-39) while its mass (~1) sits in the other
        //       slots. The argmax pin keeps a large gate, so kept_sum is never tiny and the row stays finite.
        {
            Routing R = make_pool_routing(rng, 896u);
            R.g[1u * K + 0u] = 1e-39f;
            const Result full = run_get(b, w, R, M, nullptr, true, true, Mode::Default, 0u);
            const Result got = run_get(b, w, R, M, pp, true, true, Mode::Edv, cap);
            const uint32_t ps = pin_slot_host(R, 1u);
            double s = 0.0, s0 = 0.0;
            for (uint32_t k = 0; k < K; k++) { s += got.g[K + k]; s0 += R.g[K + k]; }
            EXPECT(host_diff(got, R, M, pp, cap) == 0u, "tiny slot-0 gate cap=%u: differs from host reference", cap);
            EXPECT(ps != 0u && got.ids[K + ps] == R.ids[K + ps], "tiny slot-0 gate cap=%u: argmax slot %u not kept", cap, ps);
            EXPECT(std::fabs(s - s0) <= 1e-5 * s0, "tiny slot-0 gate cap=%u: row 1 sum %.7f vs %.7f", cap, s, s0);
            EXPECT(row_finite(got, 1u) && row_nonzero(got, 1u), "tiny slot-0 gate cap=%u: row 1 not finite / zero", cap);
            EXPECT(row_bits_equal(full.out, got.out, 0u), "tiny slot-0 gate cap=%u: row 0 changed", cap);
        }
        // (ii) Kernel: row 2 has a zero gate at the biased slot 0 and its only positive gate at slot 5. The pin
        //      must be slot 5 so the row keeps its full routed mass (it was 0 with a slot-0 pin).
        {
            Routing R = make_pool_routing(rng, 896u);
            for (uint32_t k = 0; k < K; k++) R.g[2u * K + k] = 0.0f;
            R.g[2u * K + 5u] = 0.75f;
            const Result full = run_get(b, w, R, M, nullptr, true, true, Mode::Default, 0u);
            const Result got = run_get(b, w, R, M, pp, true, true, Mode::Edv, cap);
            EXPECT(pin_slot_host(R, 2u) == 5u, "zero slot-0 gate: host pin is not slot 5");
            EXPECT(host_diff(got, R, M, pp, cap) == 0u, "zero slot-0 gate cap=%u: differs from host reference", cap);
            EXPECT(got.ids[2u * K + 5u] == R.ids[2u * K + 5u] && fbits(got.g[2u * K + 5u]) == fbits(0.75f),
                   "zero slot-0 gate cap=%u: slot 5 not kept at gate 0.75 (id %u gate %a)", cap, got.ids[2u * K + 5u],
                   got.g[2u * K + 5u]);
            EXPECT(row_finite(got, 2u) && row_nonzero(got, 2u), "zero slot-0 gate cap=%u: row 2 lost its routed mass",
                   cap);
            EXPECT(row_bits_equal(full.out, got.out, 0u), "zero slot-0 gate cap=%u: row 0 changed", cap);
        }
        // (iii) Kernel: NaN / +-Inf / negative gates in draft rows, and a row of NaN only. They count as 0, are
        //       written back as 0, every draft-row gate stays finite and >= 0, outputs stay finite, row 0 exact.
        {
            Routing R = make_pool_routing(rng, 896u);
            const float nan = std::nanf(""), inf = INFINITY;
            R.g[1u * K + 0u] = nan;   R.g[1u * K + 3u] = inf;
            R.g[2u * K + 1u] = -inf;  R.g[2u * K + 7u] = -0.25f;
            R.g[3u * K + 0u] = inf;
            for (uint32_t k = 0; k < K; k++) R.g[4u * K + k] = nan;  // no usable gate at all
            const Result full = run_get(b, w, R, M, nullptr, true, true, Mode::Default, 0u);
            const Result got = run_get(b, w, R, M, pp, true, true, Mode::Edv, cap);
            EXPECT(host_diff(got, R, M, pp, cap) == 0u, "NaN/Inf gates cap=%u: differs from host reference", cap);
            bool gates_ok = true, ids_ok = true;
            for (uint32_t t = K; t < M * K; t++) {
                gates_ok = gates_ok && std::isfinite(got.g[t]) && got.g[t] >= 0.0f;
                ids_ok = ids_ok && (got.ids[t] == DROP || got.ids[t] == R.ids[t]);
            }
            EXPECT(gates_ok && ids_ok, "NaN/Inf gates cap=%u: a draft-row gate is not finite / >= 0 or an id changed",
                   cap);
            EXPECT(fbits(got.g[1u * K + 0u]) == 0u || got.ids[1u * K + 0u] == DROP, "NaN gate not zeroed (cap=%u)", cap);
            EXPECT(got.ids[4u * K + 0u] == R.ids[4u * K + 0u], "all-NaN row: slot-0 fallback pin dropped (cap=%u)", cap);
            bool fin = true;
            for (uint32_t r = 0; r < M; r++) fin = fin && row_finite(got, r);
            EXPECT(fin, "NaN/Inf gates cap=%u: non-finite MoE output", cap);
            EXPECT(row_bits_equal(full.out, got.out, 0u), "NaN/Inf gates cap=%u: row 0 changed", cap);
        }
    }
    std::printf("  gate edge cases: renorm (kept_sum 1e-39, bad sums) device == host, tiny / zero slot-0 gate keeps "
                "the argmax pick, NaN / Inf / negative gates sanitized; row 0 0-ULP\n");
}

// ---------------------------------------------------------------- Section 2: real pack
struct PkHeader {
    uint64_t magic; uint32_t version, precision_contract, rank, world_size, start_layer, num_layers, total_model_layers,
             flags, num_sections, num_tensors;
    uint64_t manifest_off, manifest_bytes, manifest_xxh64, total_file_bytes;
    uint32_t expert_stride_bytes, expert_scales_bytes;
    uint64_t reserved[8]; uint64_t header_xxh64;
};
struct PkSection { uint32_t kind, flags; uint64_t file_off, file_bytes, logical_bytes, xxh64; };
struct PkLayer { uint32_t u[14]; uint64_t o[6]; };
struct PkTensor {
    char name[64]; uint32_t section_idx, dtype, layout, layer_idx;
    uint64_t offset_in_section, byte_len; uint32_t rank_row0, rank_rows, dims[4]; uint64_t xxh64;
};

bool pread_full(int fd, void* dst, size_t len, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (len > 0u) {
        const ssize_t r = ::pread(fd, p, len, off_t(off));
        if (r <= 0) return false;
        p += r; off += uint64_t(r); len -= size_t(r);
    }
    return true;
}

// rho such that full top-16 over M = 6 rows touches ~56 unique experts (host-only search).
float tune_rho(uint32_t target_u) {
    float best_rho = 0.9f, best_d = 1e9f;
    for (float rho = 0.50f; rho < 0.995f; rho += 0.01f) {
        std::mt19937 rng(7u);
        double su = 0.0;
        for (uint32_t i = 0; i < 24u; i++) su += unique_experts(make_ctx_routing(rng, 6u, rho).ids, 6u);
        const float d = std::fabs(float(su / 24.0) - float(target_u));
        if (d < best_d) { best_d = d; best_rho = rho; }
    }
    return best_rho;
}

struct Acc {
    double rel[MAXM] = {}, cosv[MAXM] = {}, worst_rel = 0.0, u = 0.0;
    uint32_t n = 0u;
};

void real_pack_suite(const char* path, const Bufs& b) {
    const int fd = ::open(path, O_RDONLY);
    EXPECT(fd >= 0, "cannot open %s", path);
    if (fd < 0) return;
    PkHeader h{};
    EXPECT(pread_full(fd, &h, sizeof(h), 0u) && h.magic == 0x36564B50494D494Bull, "bad pack_v6 header");
    const uint64_t want = uint64_t(h.num_sections) * sizeof(PkSection) + uint64_t(h.num_layers) * sizeof(PkLayer) +
                          uint64_t(h.num_tensors) * sizeof(PkTensor);
    EXPECT(h.manifest_bytes == want && h.expert_stride_bytes == KIMI_EXPERT_STRIDE_BYTES, "unexpected manifest");
    if (h.manifest_bytes != want) { ::close(fd); return; }
    std::vector<uint8_t> man(h.manifest_bytes);
    EXPECT(pread_full(fd, man.data(), man.size(), h.manifest_off), "manifest read");
    std::vector<PkSection> sec(h.num_sections);
    std::vector<PkTensor> ten(h.num_tensors);
    std::memcpy(sec.data(), man.data(), sec.size() * sizeof(PkSection));
    std::memcpy(ten.data(), man.data() + sec.size() * sizeof(PkSection) + uint64_t(h.num_layers) * sizeof(PkLayer),
                ten.size() * sizeof(PkTensor));
    const size_t blob_b = size_t(E) * KIMI_EXPERT_STRIDE_BYTES;
    uint8_t* stage = nullptr;
    CK(cudaMallocHost(&stage, blob_b));

    constexpr uint32_t M = 6u, NCTX = 16u, ITERS = 48u;
    const float rho = tune_rho(56u);
    float pp[MAXM];
    chain_pp(pp, 0.75f);
    std::mt19937 rng(20261209u);
    std::vector<Routing> ctx;
    double u_full = 0.0;
    for (uint32_t i = 0; i < NCTX; i++) {
        ctx.push_back(make_ctx_routing(rng, M, rho));
        u_full += unique_experts(ctx.back().ids, M);
    }
    u_full /= NCTX;
    std::printf("  routing: M=%u, sigmoid top-16, row correlation rho=%.2f -> full top-16 U = %.1f unique experts; "
                "path_prob = 0.75^r\n", M, rho, u_full);

    const uint32_t caps[] = {24u, 28u, 32u, 36u, 1u};  // 1 = pinned only (row 0 + draft top-1s)
    constexpr uint32_t NCAP = sizeof(caps) / sizeof(caps[0]);
    Acc acc[NCAP], acc_nr[NCAP];  // acc_nr: same kept experts, original (not renormalized) gates
    std::vector<float> t_full, t_cap[NCAP], t_disp_def, t_disp_edv;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const uint64_t flush_n = FLUSH_BYTES / 16u;

    const uint32_t layers[] = {1u, 12u, 23u, 46u, 69u, 92u};
    uint32_t n_layers = 0u, n_row0 = 0u;
    for (uint32_t l : layers) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "L%02u.moe_k1p5", l);
        const PkTensor* t = nullptr;
        for (const auto& x : ten) if (std::strncmp(x.name, nm, sizeof(nm)) == 0) t = &x;
        if (t == nullptr || t->byte_len != blob_b) continue;
        const uint64_t off = sec[t->section_idx].file_off + t->offset_in_section;
        EXPECT(pread_full(fd, stage, blob_b, off), "layer %u read", l);
        ::posix_fadvise(fd, off_t(off), off_t(blob_b), POSIX_FADV_DONTNEED);
        CK(cudaMemcpy(b.blob, stage, blob_b, cudaMemcpyHostToDevice));
        MoeDecodeWhtTable tab;
        const uint8_t* blobs[1] = {b.blob};
        EXPECT(tab.build(blobs, 1u, true, true, b.st), "layer %u build", l);
        const MoeDecodeWht* w = tab.get(0u);
        n_layers++;
        uint32_t l_row0_bad = 0u;
        for (uint32_t i = 0; i < NCTX; i++) {
            const Result full = run_get(b, w, ctx[i], M, pp, true, true, Mode::Default, 0u);
            for (uint32_t c = 0; c < NCAP; c++) {
                const Result got = run_get(b, w, ctx[i], M, pp, true, true, Mode::Edv, caps[c]);
                n_row0++;
                if (!row_bits_equal(full.out, got.out, 0u)) l_row0_bad++;
                acc[c].u += unique_experts(got.ids, M);
                for (uint32_t r = 1; r < M; r++) {
                    double rel = 0.0, cv = 0.0;
                    bool fin = false;
                    row_metrics(full.out, got.out, r, rel, cv, fin);
                    EXPECT(fin, "layer %u cap %u row %u non-finite", l, caps[c], r);
                    acc[c].rel[r] += rel;
                    acc[c].cosv[r] += cv;
                    acc[c].worst_rel = std::max(acc[c].worst_rel, rel);
                }
                acc[c].n++;
                // Reference variant: identical kept set without renormalization (dropped picks only).
                std::vector<uint32_t> hid; std::vector<float> hg;
                edv_host(ctx[i], M, pp, caps[c], hid, hg);
                Routing nr = ctx[i];
                for (uint32_t t2 = 0; t2 < NP; t2++) if (hid[t2] == DROP) { nr.ids[t2] = DROP; nr.g[t2] = 0.0f; }
                const Result gnr = run_get(b, w, nr, M, nullptr, true, true, Mode::Default, 0u);
                acc_nr[c].u += unique_experts(gnr.ids, M);
                for (uint32_t r = 1; r < M; r++) {
                    double rel = 0.0, cv = 0.0;
                    bool fin = false;
                    row_metrics(full.out, gnr.out, r, rel, cv, fin);
                    acc_nr[c].rel[r] += rel;
                    acc_nr[c].cosv[r] += cv;
                    acc_nr[c].worst_rel = std::max(acc_nr[c].worst_rel, rel);
                }
                acc_nr[c].n++;
            }
        }
        EXPECT(l_row0_bad == 0u, "layer %u: row 0 differs from full top-16 in %u runs", l, l_row0_bad);
        // Cold-L2 timing on this layer: interleaved, path order rotated every iteration.
        for (uint32_t it = 0; it < ITERS; it++) {
            const Routing& R = ctx[it % NCTX];
            for (uint32_t q = 0; q <= NCAP; q++) {
                const uint32_t p = (q + it) % (NCAP + 1u);  // p == NCAP: full top-16
                upload(b, R, M, pp, true, b.st);
                l2_flush_kernel<<<192, 256, 0, b.st>>>(b.flush, flush_n, b.sink);
                CK(cudaEventRecord(e0, b.st));
                run_moe(b, w, M, true, p == NCAP ? Mode::Default : Mode::Edv, p == NCAP ? 0u : caps[p]);
                CK(cudaEventRecord(e1, b.st));
                CK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                (p == NCAP ? t_full : t_cap[p]).push_back(1000.0f * ms);
            }
            // Dispatch kernel alone (hot), default vs armed EDV (cap 32): the filter's own cost.
            for (uint32_t q = 0; q < 2u; q++) {
                upload(b, R, M, pp, true, b.st);
                CK(cudaEventRecord(e0, b.st));
                if (q == 0u) launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, b.state, MAXM, b.st, w, b.x);
                else launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, b.state, MAXM, b.st, w, b.x, b.pp, 36u);
                CK(cudaEventRecord(e1, b.st));
                CK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                (q == 0u ? t_disp_def : t_disp_edv).push_back(1000.0f * ms);
            }
        }
        std::printf("  layer %2u: WHT factoring %s, row 0 bit-identical in %u/%u runs\n", l,
                    w ? "on" : "off", NCTX * NCAP - l_row0_bad, NCTX * NCAP);
    }
    EXPECT(n_layers > 0u, "no MoE layers found");
    if (n_layers == 0u) { CK(cudaFreeHost(stage)); ::close(fd); return; }

    auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0f : v[v.size() / 2]; };
    std::printf("\n  [quality] draft rows vs full top-16 (mean over %u layers x %u contexts; rank-slice outputs)\n",
                n_layers, NCTX);
    std::printf("  %-10s %7s", "U_keep", "U");
    for (uint32_t r = 1; r < M; r++) std::printf("   relL2 r%u", r);
    std::printf("   worst relL2   min cos\n");
    for (int variant = 0; variant < 2; variant++) {
        const Acc* av = variant ? acc_nr : acc;
        if (variant) std::printf("  reference: same kept experts, gates NOT renormalized (not what the kernel does)\n");
        for (uint32_t c = 0; c < NCAP; c++) {
            const double n = av[c].n;
            double min_cos = 1.0;
            for (uint32_t r = 1; r < M; r++) min_cos = std::min(min_cos, av[c].cosv[r] / n);
            char lab[16];
            if (caps[c] == 1u) std::snprintf(lab, sizeof(lab), "pinned"); else std::snprintf(lab, sizeof(lab), "%u", caps[c]);
            std::printf("  %-10s %7.1f", lab, av[c].u / n);
            for (uint32_t r = 1; r < M; r++) std::printf("   %9.4f", av[c].rel[r] / n);
            std::printf("   %11.4f   %7.5f\n", av[c].worst_rel, min_cos);
        }
    }
    std::printf("  mean cosine per draft row:\n");
    for (uint32_t c = 0; c < NCAP; c++) {
        const double n = acc[c].n;
        std::printf("  %-10s", caps[c] == 1u ? "pinned" : std::to_string(caps[c]).c_str());
        for (uint32_t r = 1; r < M; r++) std::printf("  r%u %.5f", r, acc[c].cosv[r] / n);
        std::printf("\n");
    }
    const float uf = med(t_full);
    std::printf("\n  [cold-L2 latency] dispatch + FC1 + Down + reduce, M=%u, median of %u x %u layers\n", M, ITERS,
                n_layers);
    std::printf("  %-14s %10s %14s %12s\n", "config", "us/layer", "ms/step (x92)", "vs full");
    std::printf("  %-14s %10.1f %14.2f %12s\n", "full top-16", uf, uf * 92.0f / 1000.0f, "-");
    for (uint32_t c = 0; c < NCAP; c++) {
        const float u = med(t_cap[c]);
        char lab[24];
        if (caps[c] == 1u) std::snprintf(lab, sizeof(lab), "pinned only"); else std::snprintf(lab, sizeof(lab), "U_keep %u", caps[c]);
        std::printf("  %-14s %10.1f %14.2f %+11.2f%%\n", lab, u, u * 92.0f / 1000.0f, 100.0f * (u - uf) / uf);
    }
    std::printf("  dispatch kernel alone (hot): default %.2f us, EDV armed (cap 36) %.2f us\n", med(t_disp_def),
                med(t_disp_edv));
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    CK(cudaFreeHost(stage));
    ::close(fd);
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("=== --turbo Foveated-EDV MoE filter ===\n");
    std::mt19937 rng(20261209u);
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
    CK(cudaMalloc(&b.flush, FLUSH_BYTES));
    CK(cudaMemset(b.flush, 0x5A, FLUSH_BYTES));
    CK(cudaMalloc(&b.sink, 4u));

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
    std::printf("[1] synthetic layer: host-reference exactness, row 0 0-ULP, disarm / no-op parity\n");
    for (const MoeDecodeWht* w : {static_cast<const MoeDecodeWht*>(nullptr), t.get(0u)}) {
        std::printf(" %s\n", w ? "Pre/Post-WHT factored (live config):" : "baseline per-expert WHT:");
        exactness_suite(b, w, rng);
        edge_suite(b, w, rng);
    }
    t.release();
    if (argc > 1) {
        std::printf("[2] real pack_v6 layers: %s\n", argv[1]);
        real_pack_suite(argv[1], b);
    }

    cudaFree(b.blob); cudaFree(b.x); cudaFree(b.ids); cudaFree(b.gates); cudaFree(b.groups); cudaFree(b.ng);
    cudaFree(b.btab); cudaFree(b.partials); cudaFree(b.out); cudaFree(b.state); cudaFree(b.pp); cudaFree(b.flush);
    cudaFree(b.sink);
    cudaStreamDestroy(b.st);
    std::printf("%s (%d failure(s))\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
    return g_fail ? 1 : 0;
}
