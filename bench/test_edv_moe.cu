// test_edv_moe.cu — Opt-in --turbo Foveated-EDV MoE filter (launch_moe_group_dispatch with edv_path_prob / edv_max_u).
//
//   1. Synthetic layer (exact rank*.kimi expert blob layout, random trellis codes, sign-invariant scales):
//      a. The rewritten topk_ids / topk_gates match a host reference of the algorithm bit for bit
//         (M = 2..16, caps 1..255, graph-style launch bound 16 and explicit M, draft-row gate renormalization on and
//         off), including pin / cap invariants (each draft row keeps its largest-gate slot; renormalized rows keep
//         their gate sum, un-renormalized rows keep every surviving gate bit for bit).
//      d. Gate edge cases: the renormalization (kept_sum = 1e-39 with orig_sum ~ 1, zero / NaN / Inf sums) device
//         vs host bit for bit; a denormal or zero gate at the biased slot 0 (the argmax pick is kept); NaN / +-Inf /
//         negative gates are sanitized to 0 (with and without renormalization), outputs stay finite and row 0
//         stays bit-identical.
//      b. Row 0 of the MoE output is bit-identical to full top-16 (max |diff| == 0); the output is bit-deterministic.
//      c. Disarmed cases are bit-identical to the default dispatch for every row: path_prob[0] != 1, tree flag
//         clear, M = 1, cap >= U. The default launch (no EDV arguments) equals the disarmed EDV launch.
//   2. Optional real pack (argv[1] = rank*.kimi pack_v6 file), verify widths M = 6, 8, 10, 12 (row prefixes of the
//      same contexts), chain path_prob 0.75^r, synthetic sigmoid top-16 routing correlated across rows so that full
//      top-16 touches U ~ 56 unique experts at M = 6:
//      a. Row 0 is bit-identical to full top-16 on every sampled real layer (Pre/Post-WHT factored, as live).
//      b. Draft-row rel_L2 and cosine vs full top-16 for U_keep = 24, 28, 32, 36 (and pinned-only), with U_keep 32
//         and 36 also without renormalization (KIMI_TURBO_EDV_RENORM=0).
//      c. Cold-L2 latency of dispatch + FC1 + Down + reduce per layer and projected x92 ms/step, and its growth
//         per extra verified row from M = 6 to 12 (full top-16 vs capped). 2a-2c launch each M with its production
//         static C=1 bucket bound (max_m = M); part 1 keeps the generic 16-row graph bound and explicit M.
//   3. KIMI_TURBO_BATCH_EDV builds: batched steps of S = 2, 4, 8 streams x 2, 4, 8 rows (launch_moe_edv_filter_segments,
//      then the 16-row dispatch for B <= 16 or the wide dispatch for B = 17..64): every armed stream's root row is
//      bit-identical to the unfiltered step, its draft rows (picks and MoE output) equal a C=1 EDV verify of that
//      stream alone, unarmed streams are untouched. With a pack: the same checks on real layers at cap 36, draft-row
//      rel_L2 vs the unfiltered step (information only), and cold-L2 latency of the batched MoE layer call (filter +
//      dispatch + FC1 + Down + fold, median of 9 after 3 warm-ups) unfiltered vs filtered, and of the filter alone.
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

// Launch bound: `bound` when nonzero (the engine's static C=1 bucket graphs record max_m = the bucket width, 6 / 8 /
// 10 / 12), else MAXM (graph_style: the 16-row bound of the generic graphs) or M (explicit launch).
void run_moe(const Bufs& b, const MoeDecodeWht* w, uint32_t M, bool graph_style, Mode mode, uint32_t cap,
             bool renorm = true, uint32_t bound = 0u) {
    const uint32_t em = bound ? bound : graph_style ? MAXM : M;
    const uint32_t mg = std::min<uint32_t>(256u, em * K);
    if (mode == Mode::Edv) {
        launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, b.state, em, b.st, w, b.x, b.pp, cap, renorm);
    } else {
        launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, b.state, em, b.st, w, b.x);
    }
    launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, mg, b.btab, b.st, w, MoeLayout::Full, b.partials, em);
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
               bool graph_style, Mode mode, uint32_t cap, bool renorm = true, uint32_t bound = 0u) {
    upload(b, R, M, pp, tree_flag, b.st);
    CK(cudaMemsetAsync(b.out, 0xFF, size_t(MAXM) * W * 4u, b.st));  // NaN canary
    run_moe(b, w, M, graph_style, mode, cap, renorm, bound);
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
              std::vector<float>& g, uint32_t* n_pinned_out = nullptr, bool renorm = true) {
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
            else g[t] = renorm ? moe_edv_renorm_gate(sg[t], c[k], a[k]) : sg[t];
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
                for (uint32_t variant = 0u; variant < 4u; variant++) {
                    const bool graph_style = (variant & 1u) == 0u, renorm = variant < 2u;
                    const Result got = run_get(b, w, R, M, pp, true, graph_style, Mode::Edv, cap, renorm);
                    std::vector<uint32_t> hid; std::vector<float> hg;
                    uint32_t npin = 0u;
                    edv_host(R, M, pp, cap, hid, hg, &npin, renorm);
                    n_cases++;
                    uint32_t bad = 0u;
                    for (uint32_t t = 0; t < M * K; t++) bad += (got.ids[t] != hid[t] || fbits(got.g[t]) != fbits(hg[t]));
                    EXPECT(bad == 0u, "M=%u pool=%u cap=%u %s renorm=%d: %u picks differ from host reference", M,
                           pool_n, cap, graph_style ? "graph" : "explicit", int(renorm), bad);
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
                        bool raw_kept = true;
                        for (uint32_t k = 0; k < K; k++) {
                            const uint32_t t = r * K + k;
                            s += got.g[t];
                            s0 += R.g[t];
                            raw_kept = raw_kept && (got.ids[t] == DROP || fbits(got.g[t]) == fbits(R.g[t]));
                        }
                        if (renorm) {
                            EXPECT(std::fabs(s - s0) <= 1e-5 * s0, "M=%u cap=%u row %u gate sum %.7f vs %.7f", M, cap, r,
                                   s, s0);
                        } else {
                            EXPECT(raw_kept && s <= s0 * (1.0 + 1e-6), "M=%u cap=%u row %u: no-renorm gates rescaled", M,
                                   cap, r);
                        }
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
                        const Result again = run_get(b, w, R, M, pp, true, true, Mode::Edv, cap, renorm);
                        EXPECT(std::memcmp(again.out.data(), got.out.data(), got.out.size() * 4u) == 0 &&
                               again.ids == got.ids, "M=%u: EDV not bit-deterministic", M);
                    }
                }
            }
        }
    }
    std::printf("  host-reference exactness: %u cases (%u pruned; renorm on / off), row 0 0-ULP, caps/pins/gate sums "
                "OK\n", n_cases, n_pruned);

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
uint32_t host_diff(const Result& got, const Routing& R, uint32_t M, const float* pp, uint32_t cap,
                   bool renorm = true) {
    std::vector<uint32_t> hid; std::vector<float> hg;
    edv_host(R, M, pp, cap, hid, hg, nullptr, renorm);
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
            // Same routing without renormalization (KIMI_TURBO_EDV_RENORM=0): still sanitized, finite, row 0 exact.
            const Result nr = run_get(b, w, R, M, pp, true, true, Mode::Edv, cap, false);
            bool nr_gates_ok = true, nr_fin = true;
            for (uint32_t t = K; t < M * K; t++) nr_gates_ok = nr_gates_ok && std::isfinite(nr.g[t]) && nr.g[t] >= 0.0f;
            for (uint32_t r = 0; r < M; r++) nr_fin = nr_fin && row_finite(nr, r);
            EXPECT(host_diff(nr, R, M, pp, cap, false) == 0u && nr_gates_ok && nr_fin &&
                   row_bits_equal(full.out, nr.out, 0u), "NaN/Inf gates cap=%u renorm off: host / finite / row 0", cap);
        }
    }
    std::printf("  gate edge cases: renorm (kept_sum 1e-39, bad sums) device == host, tiny / zero slot-0 gate keeps "
                "the argmax pick, NaN / Inf / negative gates sanitized with and without renorm; row 0 0-ULP\n");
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

// Real-pack sweep: unique-expert cap (1 = pinned only: row 0 + one pick per draft row) x draft-row gate
// renormalization (KIMI_TURBO_EDV_RENORM), at verify widths M = 6..12, each launched with its production static C=1
// bucket bound (verify_caps: max_m = M = 6 / 8 / 10 / 12), so dispatch grids and group bounds match the live graphs.
struct EdvCfg { uint32_t cap; bool renorm; };
constexpr EdvCfg kCfgs[] = {{24u, true}, {28u, true}, {32u, true}, {32u, false},
                            {36u, true}, {36u, false}, {1u, true}};
constexpr uint32_t NCFG = sizeof(kCfgs) / sizeof(kCfgs[0]);
constexpr uint32_t kSweepM[] = {6u, 8u, 10u, 12u};
constexpr uint32_t NSWEEP = sizeof(kSweepM) / sizeof(kSweepM[0]);
constexpr uint32_t NCTX = 16u, ITERS = 48u;

std::string cfg_label(const EdvCfg& c) {
    char lab[32];
    if (c.cap == 1u) std::snprintf(lab, sizeof(lab), "pinned only");
    else std::snprintf(lab, sizeof(lab), "U<=%u %s", c.cap, c.renorm ? "renorm" : "no-renorm");
    return lab;
}

struct SweepM {
    uint32_t M = 0u;
    std::vector<Routing> ctx;  // row prefixes of the shared M=12 contexts (paired across M)
    double u_full = 0.0;
    Acc acc[NCFG];
    std::vector<float> t_full, t_cfg[NCFG];
    uint32_t row0_runs = 0u, row0_bad = 0u;
};

// Rows [0, M) of R; later rows dropped.
Routing routing_prefix(const Routing& R, uint32_t M) {
    Routing p = R;
    for (uint32_t t = M * K; t < NP; t++) { p.ids[t] = DROP; p.g[t] = 0.0f; }
    return p;
}

// Draft-row quality of every config vs full top-16 on one layer; row 0 must stay bit-identical.
void sweep_quality(const Bufs& b, const MoeDecodeWht* w, const float* pp, SweepM& s, uint32_t layer) {
    for (const Routing& R : s.ctx) {
        const Result full = run_get(b, w, R, s.M, pp, true, true, Mode::Default, 0u, true, s.M);
        for (uint32_t c = 0; c < NCFG; c++) {
            const Result got = run_get(b, w, R, s.M, pp, true, true, Mode::Edv, kCfgs[c].cap, kCfgs[c].renorm, s.M);
            s.row0_runs++;
            if (!row_bits_equal(full.out, got.out, 0u)) s.row0_bad++;
            Acc& a = s.acc[c];
            a.u += unique_experts(got.ids, s.M);
            for (uint32_t r = 1; r < s.M; r++) {
                double rel = 0.0, cv = 0.0;
                bool fin = false;
                row_metrics(full.out, got.out, r, rel, cv, fin);
                EXPECT(fin, "layer %u M=%u %s row %u non-finite", layer, s.M, cfg_label(kCfgs[c]).c_str(), r);
                a.rel[r] += rel;
                a.cosv[r] += cv;
                a.worst_rel = std::max(a.worst_rel, rel);
            }
            a.n++;
        }
    }
}

// Cold-L2 latency (dispatch + FC1 + Down + reduce) of full top-16 and every config on one layer: interleaved,
// order rotated every iteration, launch bound = the production bucket width (M = 6 -> 6, ..., 12 -> 12).
void sweep_timing(const Bufs& b, const MoeDecodeWht* w, const float* pp, SweepM& s, cudaEvent_t e0, cudaEvent_t e1) {
    const uint64_t flush_n = FLUSH_BYTES / 16u;
    for (uint32_t it = 0; it < ITERS; it++) {
        const Routing& R = s.ctx[it % NCTX];
        for (uint32_t q = 0; q <= NCFG; q++) {
            const uint32_t p = (q + it) % (NCFG + 1u);  // p == NCFG: full top-16
            upload(b, R, s.M, pp, true, b.st);
            l2_flush_kernel<<<192, 256, 0, b.st>>>(b.flush, flush_n, b.sink);
            CK(cudaEventRecord(e0, b.st));
            if (p == NCFG) run_moe(b, w, s.M, true, Mode::Default, 0u, true, s.M);
            else run_moe(b, w, s.M, true, Mode::Edv, kCfgs[p].cap, kCfgs[p].renorm, s.M);
            CK(cudaEventRecord(e1, b.st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            (p == NCFG ? s.t_full : s.t_cfg[p]).push_back(1000.0f * ms);
        }
    }
}

// Dispatch kernel alone (hot, M = 6, production bucket bound 6): default vs armed EDV cap 36 with and without
// renormalization.
void dispatch_timing(const Bufs& b, const MoeDecodeWht* w, const Routing& R, const float* pp, cudaEvent_t e0,
                     cudaEvent_t e1, std::vector<float>* t) {
    constexpr uint32_t kM = 6u;
    for (uint32_t it = 0; it < ITERS; it++) {
        for (uint32_t q = 0; q < 3u; q++) {
            upload(b, R, kM, pp, true, b.st);
            CK(cudaEventRecord(e0, b.st));
            if (q == 0u) launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, b.state, kM, b.st, w, b.x);
            else launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, b.state, kM, b.st, w, b.x, b.pp, 36u,
                                           q == 1u);
            CK(cudaEventRecord(e1, b.st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t[q].push_back(1000.0f * ms);
        }
    }
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0f : v[v.size() / 2];
}

// Mean draft-row rel_L2 over rows 1..M-1, unweighted and weighted by path_prob (expected-acceptance weight).
void rel_means(const Acc& a, uint32_t M, const float* pp, double& mean, double& pp_mean, double& min_cos) {
    double s = 0.0, sw = 0.0, w = 0.0;
    min_cos = 1.0;
    for (uint32_t r = 1; r < M; r++) {
        const double rel = a.rel[r] / a.n;
        s += rel;
        sw += pp[r] * rel;
        w += pp[r];
        min_cos = std::min(min_cos, a.cosv[r] / a.n);
    }
    mean = s / double(M - 1u);
    pp_mean = sw / w;
}

void report_sweep(const std::vector<SweepM>& sw, const float* pp, uint32_t n_layers) {
    for (const SweepM& s : sw) {
        const float uf = median(s.t_full);
        std::printf("\n  [M=%u, launch bound %u] full top-16: U = %.1f unique experts, cold-L2 %.1f us/layer "
                    "(%.2f ms/step x92); row 0 bit-identical in %u/%u runs\n", s.M, s.M, s.u_full, uf, uf * 92.0f / 1000.0f,
                    s.row0_runs - s.row0_bad, s.row0_runs);
        std::printf("  %-17s %6s %9s %8s %8s %8s %8s %8s %8s   relL2 per draft row r1..r%u\n", "config", "U", "us/layer",
                    "ms x92", "vs full", "relL2", "pp-wtd", "worst", "min cos", s.M - 1u);
        for (uint32_t c = 0; c < NCFG; c++) {
            const Acc& a = s.acc[c];
            const float u = median(s.t_cfg[c]);
            double mean = 0.0, pw = 0.0, mc = 0.0;
            rel_means(a, s.M, pp, mean, pw, mc);
            std::printf("  %-17s %6.1f %9.1f %8.2f %+7.1f%% %8.4f %8.4f %8.4f %8.5f  ", cfg_label(kCfgs[c]).c_str(),
                        a.u / a.n, u, u * 92.0f / 1000.0f, 100.0f * (u - uf) / uf, mean, pw, a.worst_rel, mc);
            for (uint32_t r = 1; r < s.M; r++) std::printf(" %.3f", a.rel[r] / a.n);
            std::printf("\n");
        }
    }
    std::printf("\n  [flatness] median cold-L2 us/layer by verify width (%u layers x %u iters); slope = MoE cost per extra "
                "verified row, ms/step over 92 layers (M=6 -> M=%u)\n", n_layers, ITERS, kSweepM[NSWEEP - 1u]);
    std::printf("  %-17s", "config");
    for (const SweepM& s : sw) std::printf("   M=%-5u", s.M);
    std::printf("   slope ms/row\n");
    const auto row = [&](const char* lab, auto get) {
        std::printf("  %-17s", lab);
        for (const SweepM& s : sw) std::printf(" %9.1f", get(s));
        const float d = get(sw.back()) - get(sw.front());
        std::printf("   %+11.3f\n", d / float(sw.back().M - sw.front().M) * 92.0f / 1000.0f);
    };
    row("full top-16", [](const SweepM& s) { return median(s.t_full); });
    for (uint32_t c = 0; c < NCFG; c++) {
        row(cfg_label(kCfgs[c]).c_str(), [c](const SweepM& s) { return median(s.t_cfg[c]); });
    }
    std::printf("\n  [renorm] path_prob-weighted draft-row relL2 (renorm -> no-renorm), mean cosine unchanged check\n");
    for (uint32_t cap : {32u, 36u}) {
        for (const SweepM& s : sw) {
            uint32_t ci_r = 0u, ci_n = 0u;
            for (uint32_t c = 0; c < NCFG; c++) {
                if (kCfgs[c].cap == cap) (kCfgs[c].renorm ? ci_r : ci_n) = c;
            }
            double m_r = 0.0, p_r = 0.0, c_r = 0.0, m_n = 0.0, p_n = 0.0, c_n = 0.0;
            rel_means(s.acc[ci_r], s.M, pp, m_r, p_r, c_r);
            rel_means(s.acc[ci_n], s.M, pp, m_n, p_n, c_n);
            std::printf("  U<=%u M=%2u: relL2 mean %.4f -> %.4f, pp-weighted %.4f -> %.4f, min cos %.5f -> %.5f\n", cap,
                        s.M, m_r, m_n, p_r, p_n, c_r, c_n);
        }
    }
}

#if KIMI_TURBO_BATCH_EDV
// ---------------------------------------------------------------- Section 3: batched steps (KIMI_TURBO_BATCH_EDV)
// A batched step of S streams x rc rows (stream s = rows [s * rc, (s + 1) * rc), its root first), launched as the engine
// does: launch_moe_edv_filter_segments, then the default dispatch of every row: the 16-row dispatch with the tree-step
// graph bound (8 / 10 / 12 / 16) and Pre/Post-WHT when B <= 16, the wide 17..64-row dispatch (no WHT) above.
constexpr uint32_t BMAX = KIMI_MOE_WIDE_ROWS;

struct BBufs {
    __nv_bfloat16* x = nullptr;   // [64, W]
    __nv_bfloat16* xs = nullptr;  // [16, W]: one stream's rows for its C=1 reference
    uint32_t* ids = nullptr;
    float* gates = nullptr;
    ActiveExpertGroup* groups = nullptr;
    uint32_t* ng = nullptr;
    uint32_t* btab = nullptr;
    float* partials = nullptr;
    float* out = nullptr;
    KimiStepState* state = nullptr;
    MoeEdvSegments* segs = nullptr;
};
BBufs g_bb;

struct BatchCase {
    uint32_t S = 0u, rc = 0u, B = 0u;
    uint32_t bound = 0u;  // 16-row dispatch launch bound (the engine's tree-step b_cap), 0 = wide dispatch
    std::vector<uint32_t> ids;
    std::vector<float> g;
    MoeEdvSegments segs{};
    std::vector<uint8_t> armed;
};

struct BatchOut {
    std::vector<float> out;
    std::vector<uint32_t> ids;
    std::vector<float> g;
};

// Streams with a bit set in disarm_mask stay out of the table (copy drafts / prefill in the engine).
BatchCase make_batch_case(std::mt19937& rng, uint32_t S, uint32_t rc, bool pool, float rho, uint32_t disarm_mask) {
    BatchCase c;
    c.S = S;
    c.rc = rc;
    c.B = S * rc;
    c.bound = (c.B <= MAXM) ? (c.B <= 8u ? 8u : c.B <= 10u ? 10u : c.B <= 12u ? 12u : 16u) : 0u;
    c.ids.assign(size_t(BMAX) * K, DROP);
    c.g.assign(size_t(BMAX) * K, 0.0f);
    c.armed.assign(S, 0u);
    for (uint32_t s = 0; s < S; s++) {
        const Routing R = pool ? make_pool_routing(rng, 120u) : make_ctx_routing(rng, rc, rho);
        const uint32_t r0 = s * rc;
        std::copy(R.ids.begin(), R.ids.begin() + rc * K, c.ids.begin() + r0 * K);
        std::copy(R.g.begin(), R.g.begin() + rc * K, c.g.begin() + r0 * K);
        if (((disarm_mask >> s) & 1u) != 0u || rc < 2u) continue;
        c.segs.row_start[c.segs.n_seg] = r0;
        c.segs.row_count[c.segs.n_seg] = rc;
        c.segs.n_seg++;
        c.segs.path_prob[r0] = 1.0f;
        for (uint32_t k = 1; k < rc; k++) c.segs.path_prob[r0 + k] = c.segs.path_prob[r0 + k - 1u] * 0.75f;
        c.armed[s] = 1u;
    }
    return c;
}

void upload_batch(const BatchCase& c, cudaStream_t st) {
    CK(cudaMemcpyAsync(g_bb.ids, c.ids.data(), size_t(BMAX) * K * 4u, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(g_bb.gates, c.g.data(), size_t(BMAX) * K * 4u, cudaMemcpyHostToDevice, st));
    KimiStepState s{};
    s.active_rows = c.B;
    s.flags = 2u;
    CK(cudaMemcpyAsync(g_bb.state, &s, sizeof(s), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(g_bb.segs, &c.segs, sizeof(MoeEdvSegments), cudaMemcpyHostToDevice, st));
}

// Filter (edv) + dispatch + FC1 + Down + top-16 fold of the whole step, as record_moe_experts / record_routed_wide.
void launch_batch(const uint8_t* blob, const MoeDecodeWht* w, const BatchCase& c, bool edv, uint32_t cap, bool renorm,
                  cudaStream_t st) {
    const uint32_t b_grid = c.bound ? c.bound : c.B;
    if (edv) launch_moe_edv_filter_segments(g_bb.ids, g_bb.gates, g_bb.segs, b_grid / 2u, cap, renorm, c.bound != 0u, st);
    if (c.bound) {
        const uint32_t mg = std::min<uint32_t>(256u, c.bound * K);
        launch_moe_group_dispatch(g_bb.ids, g_bb.gates, g_bb.groups, g_bb.ng, g_bb.state, c.bound, st, w, g_bb.x);
        launch_moe_tp6_k1p5_fc1_fused(g_bb.x, blob, g_bb.groups, g_bb.ng, mg, g_bb.btab, st, w);
        launch_moe_tp6_k1p5_down_quadob(g_bb.btab, blob, g_bb.groups, g_bb.ng, mg, g_bb.out, st, g_bb.partials,
                                        g_bb.state, c.bound, g_bb.ids, false, w);
    } else {
        const uint32_t mg = c.B * K;
        launch_moe_group_dispatch_wide(g_bb.ids, g_bb.gates, g_bb.groups, g_bb.ng, c.B, st);
        launch_moe_tp6_k1p5_fc1_fused(g_bb.x, blob, g_bb.groups, g_bb.ng, mg, g_bb.btab, st, nullptr);
        launch_moe_tp6_k1p5_down_quadob(g_bb.btab, blob, g_bb.groups, g_bb.ng, mg, g_bb.out, st, g_bb.partials,
                                        nullptr, c.B, g_bb.ids, false, nullptr);
    }
    CK(cudaGetLastError());
}

BatchOut run_batch(const Bufs& b, const MoeDecodeWht* w, const BatchCase& c, bool edv, uint32_t cap, bool renorm) {
    upload_batch(c, b.st);
    CK(cudaMemsetAsync(g_bb.out, 0xFF, size_t(BMAX) * W * 4u, b.st));  // NaN canary
    launch_batch(b.blob, w, c, edv, cap, renorm, b.st);
    CK(cudaStreamSynchronize(b.st));
    BatchOut o;
    o.out.resize(size_t(c.B) * W);
    o.ids.resize(size_t(c.B) * K);
    o.g.resize(size_t(c.B) * K);
    CK(cudaMemcpy(o.out.data(), g_bb.out, o.out.size() * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.ids.data(), g_bb.ids, o.ids.size() * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.g.data(), g_bb.gates, o.g.size() * 4u, cudaMemcpyDeviceToHost));
    return o;
}

// Stream s alone as a C=1 tree verify (launch_moe_group_dispatch with the EDV filter, M = rc, root = row 0), with the
// batched step's MoE kernel configuration (Pre/Post-WHT only on the 16-row path).
Result run_stream_c1(const Bufs& b, const MoeDecodeWht* w, const BatchCase& c, uint32_t s, uint32_t cap, bool renorm) {
    const uint32_t r0 = s * c.rc;
    Routing R;
    R.ids.assign(NP, DROP);
    R.g.assign(NP, 0.0f);
    std::copy(c.ids.begin() + r0 * K, c.ids.begin() + (r0 + c.rc) * K, R.ids.begin());
    std::copy(c.g.begin() + r0 * K, c.g.begin() + (r0 + c.rc) * K, R.g.begin());
    float pp[MAXM] = {};
    for (uint32_t k = 0; k < c.rc; k++) pp[k] = c.segs.path_prob[r0 + k];
    pp[0] = 1.0f;
    CK(cudaMemcpy(g_bb.xs, g_bb.x + size_t(r0) * W, size_t(c.rc) * W * 2u, cudaMemcpyDeviceToDevice));
    Bufs bs = b;
    bs.x = g_bb.xs;
    return run_get(bs, c.bound ? w : nullptr, R, c.rc, pp, true, false, Mode::Edv, cap, renorm, c.rc);
}

uint32_t unique_rows(const std::vector<uint32_t>& ids, uint32_t rows) {
    std::vector<uint8_t> seen(E, 0);
    uint32_t u = 0;
    for (uint32_t t = 0; t < rows * K; t++) if (ids[t] < E && !seen[ids[t]]) { seen[ids[t]] = 1; u++; }
    return u;
}

struct BatchCheck {
    uint32_t root_bad = 0u, draft_pick_bad = 0u, draft_out_bad = 0u, unarmed_bad = 0u, nonfinite = 0u;
    uint32_t u_exact = 0u, u_edv = 0u;
    double rel_sum = 0.0, rel_max = 0.0;
    uint32_t rel_n = 0u;
};

// Root rows 0-ULP vs the exact step, armed draft rows (picks and MoE output) 0-ULP vs each stream's C=1 EDV
// reference, unarmed streams 0-ULP vs exact; draft-row rel_L2 vs exact for information.
BatchCheck check_batch(const Bufs& b, const MoeDecodeWht* w, const BatchCase& c, uint32_t cap, bool renorm) {
    BatchCheck k;
    const BatchOut ex = run_batch(b, w, c, false, cap, renorm);
    const BatchOut ed = run_batch(b, w, c, true, cap, renorm);
    k.u_exact = unique_rows(ex.ids, c.B);
    k.u_edv = unique_rows(ed.ids, c.B);
    for (float v : ed.out) k.nonfinite += std::isfinite(v) ? 0u : 1u;
    for (uint32_t s = 0; s < c.S; s++) {
        const uint32_t r0 = s * c.rc;
        if (!c.armed[s]) {
            for (uint32_t r = r0; r < r0 + c.rc; r++) {
                bool same = row_bits_equal(ex.out, ed.out, r);
                for (uint32_t j = 0; j < K; j++) {
                    same = same && ed.ids[r * K + j] == c.ids[r * K + j] && fbits(ed.g[r * K + j]) == fbits(c.g[r * K + j]);
                }
                k.unarmed_bad += same ? 0u : 1u;
            }
            continue;
        }
        bool root_same = row_bits_equal(ex.out, ed.out, r0);
        for (uint32_t j = 0; j < K; j++) {
            root_same = root_same && ed.ids[r0 * K + j] == c.ids[r0 * K + j] &&
                        fbits(ed.g[r0 * K + j]) == fbits(c.g[r0 * K + j]);
        }
        k.root_bad += root_same ? 0u : 1u;
        const Result ref = run_stream_c1(b, w, c, s, cap, renorm);
        for (uint32_t q = 1; q < c.rc; q++) {
            const uint32_t r = r0 + q;
            bool picks = true;
            for (uint32_t j = 0; j < K; j++) {
                picks = picks && ed.ids[r * K + j] == ref.ids[q * K + j] && fbits(ed.g[r * K + j]) == fbits(ref.g[q * K + j]);
            }
            k.draft_pick_bad += picks ? 0u : 1u;
            k.draft_out_bad += (std::memcmp(ed.out.data() + size_t(r) * W, ref.out.data() + size_t(q) * W, W * 4u) == 0)
                                   ? 0u : 1u;
            double rel = 0.0, cv = 0.0;
            bool fin = false;
            row_metrics(ex.out, ed.out, r, rel, cv, fin);
            k.rel_sum += rel;
            k.rel_max = std::max(k.rel_max, rel);
            k.rel_n++;
        }
    }
    return k;
}

constexpr uint32_t kBatchS[] = {2u, 4u, 8u};
constexpr uint32_t kBatchRc[] = {2u, 4u, 8u};

void batch_suite(const Bufs& b, const MoeDecodeWht* w, std::mt19937& rng) {
    uint32_t n_cases = 0u, n_pruned = 0u;
    for (uint32_t S : kBatchS) {
        for (uint32_t rc : kBatchRc) {
            for (uint32_t variant = 0u; variant < 6u; variant++) {
                const uint32_t cap = (variant % 3u == 0u) ? 1u : (variant % 3u == 1u) ? 24u : 36u;
                const bool renorm = variant < 3u;
                const uint32_t disarm = (variant == 2u) ? 2u : 0u;  // stream 1 unarmed (a copy / prefill slice)
                const BatchCase c = make_batch_case(rng, S, rc, (variant & 1u) != 0u, 0.85f, disarm);
                const BatchCheck k = check_batch(b, w, c, cap, renorm);
                n_cases++;
                n_pruned += (k.u_edv < k.u_exact) ? 1u : 0u;
                EXPECT(k.root_bad == 0u && k.draft_pick_bad == 0u && k.draft_out_bad == 0u && k.unarmed_bad == 0u &&
                       k.nonfinite == 0u,
                       "S=%u rc=%u cap=%u renorm=%d: roots %u, draft picks %u, draft outputs %u, unarmed rows %u differ; "
                       "%u non-finite", S, rc, cap, int(renorm), k.root_bad, k.draft_pick_bad, k.draft_out_bad,
                       k.unarmed_bad, k.nonfinite);
            }
        }
    }
    std::printf("  batched steps (S = 2, 4, 8 x 2, 4, 8 rows; %u cases, %u pruned): root rows 0-ULP vs exact, draft "
                "rows == C=1 EDV of each stream (picks and output), unarmed streams 0-ULP\n", n_cases, n_pruned);
}

// Real-pack batched sweep: S x rc at the default cap 36 (renormalized), cold-L2 median of 9 after 3 warm-ups.
struct BatchAcc {
    uint32_t S = 0u, rc = 0u, n = 0u, bad = 0u;
    double u_exact = 0.0, u_edv = 0.0, rel_sum = 0.0, rel_max = 0.0;
    uint32_t rel_n = 0u;
    std::vector<float> t_exact, t_edv, t_filter;
};
std::vector<BatchAcc> g_batch_acc;

float time_batch(const Bufs& b, const MoeDecodeWht* w, const BatchCase& c, bool edv, bool filter_only, cudaEvent_t e0,
                 cudaEvent_t e1) {
    const uint64_t flush_n = FLUSH_BYTES / 16u;
    std::vector<float> t;
    for (uint32_t it = 0; it < 12u; it++) {
        upload_batch(c, b.st);
        if (!filter_only) l2_flush_kernel<<<192, 256, 0, b.st>>>(b.flush, flush_n, b.sink);
        CK(cudaEventRecord(e0, b.st));
        if (filter_only) {
            launch_moe_edv_filter_segments(g_bb.ids, g_bb.gates, g_bb.segs, (c.bound ? c.bound : c.B) / 2u, 36u, true,
                                           c.bound != 0u, b.st);
        } else {
            launch_batch(b.blob, w, c, edv, 36u, true, b.st);
        }
        CK(cudaEventRecord(e1, b.st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        if (it >= 3u) t.push_back(1000.0f * ms);
    }
    return median(t);
}

void batch_real_layer(const Bufs& b, const MoeDecodeWht* w, float rho, std::mt19937& rng, cudaEvent_t e0,
                      cudaEvent_t e1) {
    if (g_batch_acc.empty()) {
        for (uint32_t S : kBatchS) {
            for (uint32_t rc : kBatchRc) {
                BatchAcc a;
                a.S = S;
                a.rc = rc;
                g_batch_acc.push_back(a);
            }
        }
    }
    for (BatchAcc& a : g_batch_acc) {
        for (uint32_t i = 0; i < 4u; i++) {
            const BatchCase c = make_batch_case(rng, a.S, a.rc, false, rho, 0u);
            const BatchCheck k = check_batch(b, w, c, 36u, true);
            a.bad += k.root_bad + k.draft_pick_bad + k.draft_out_bad + k.unarmed_bad + k.nonfinite;
            a.u_exact += k.u_exact;
            a.u_edv += k.u_edv;
            a.rel_sum += k.rel_sum;
            a.rel_n += k.rel_n;
            a.rel_max = std::max(a.rel_max, k.rel_max);
            a.n++;
            if (i == 0u) {
                a.t_exact.push_back(time_batch(b, w, c, false, false, e0, e1));
                a.t_edv.push_back(time_batch(b, w, c, true, false, e0, e1));
                a.t_filter.push_back(time_batch(b, w, c, true, true, e0, e1));
            }
        }
    }
}

void report_batch_real(uint32_t n_layers) {
    std::printf("\n  [batched --turbo EDV, cap 36 per stream, renormalized] %u layers x 4 contexts; per layer: cold-L2 "
                "filter + dispatch + FC1 + Down + fold, median of 9 after 3 warm-ups (median over layers)\n", n_layers);
    std::printf("  %-9s %4s %7s %7s %10s %10s %9s %9s %10s %9s %9s %6s\n", "S x rows", "B", "U full", "U edv",
                "full us", "edv us", "delta us", "ms x92", "filter us", "relL2", "worst", "0-ULP");
    for (const BatchAcc& a : g_batch_acc) {
        const float tf = median(a.t_exact), te = median(a.t_edv), tk = median(a.t_filter);
        std::printf("  %2u x %-4u %4u %7.1f %7.1f %10.1f %10.1f %+9.1f %+9.2f %10.2f %9.4f %9.4f %6s\n", a.S, a.rc,
                    a.S * a.rc, a.u_exact / a.n, a.u_edv / a.n, tf, te, te - tf, (te - tf) * 92.0f / 1000.0f, tk,
                    a.rel_n ? a.rel_sum / a.rel_n : 0.0, a.rel_max, a.bad ? "FAIL" : "ok");
        EXPECT(a.bad == 0u, "real batched S=%u rc=%u: %u rows differ from the exact / C=1 EDV references", a.S, a.rc, a.bad);
    }
}
#endif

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

    // Contexts are drawn once at the widest M; narrower verifies use their row prefixes (paired comparison).
    const float rho = tune_rho(56u);
    float pp[MAXM];
    chain_pp(pp, 0.75f);
    std::mt19937 rng(20261209u);
    std::vector<Routing> wide;
    for (uint32_t i = 0; i < NCTX; i++) wide.push_back(make_ctx_routing(rng, kSweepM[NSWEEP - 1u], rho));
    std::vector<SweepM> sw(NSWEEP);
    for (uint32_t m = 0; m < NSWEEP; m++) {
        sw[m].M = kSweepM[m];
        for (const Routing& R : wide) {
            sw[m].ctx.push_back(routing_prefix(R, sw[m].M));
            sw[m].u_full += unique_experts(sw[m].ctx.back().ids, sw[m].M);
        }
        sw[m].u_full /= NCTX;
    }
    std::printf("  routing: sigmoid top-16, row correlation rho=%.2f (full top-16 U = %.1f at M=6), path_prob = "
                "0.75^r; M = 6, 8, 10, 12 share the same contexts\n", rho, sw[0].u_full);

    std::vector<float> t_disp[3];
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const uint32_t layers[] = {1u, 12u, 23u, 46u, 69u, 92u};
    uint32_t n_layers = 0u;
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
        uint32_t bad_before = 0u, runs_before = 0u;
        for (const SweepM& s : sw) { bad_before += s.row0_bad; runs_before += s.row0_runs; }
        for (SweepM& s : sw) {
            sweep_quality(b, w, pp, s, l);
            sweep_timing(b, w, pp, s, e0, e1);
        }
        dispatch_timing(b, w, sw[0].ctx[0], pp, e0, e1, t_disp);
#if KIMI_TURBO_BATCH_EDV
        batch_real_layer(b, w, rho, rng, e0, e1);
#endif
        uint32_t bad = 0u, runs = 0u;
        for (const SweepM& s : sw) { bad += s.row0_bad; runs += s.row0_runs; }
        bad -= bad_before;
        runs -= runs_before;
        EXPECT(bad == 0u, "layer %u: row 0 differs from full top-16 in %u runs", l, bad);
        std::printf("  layer %2u: WHT factoring %s, row 0 bit-identical in %u/%u runs\n", l, w ? "on" : "off",
                    runs - bad, runs);
    }
    EXPECT(n_layers > 0u, "no MoE layers found");
    if (n_layers > 0u) {
        report_sweep(sw, pp, n_layers);
        std::printf("\n  dispatch kernel alone (hot, M=6): default %.2f us, EDV cap 36 renorm %.2f us, no-renorm %.2f us\n",
                    median(t_disp[0]), median(t_disp[1]), median(t_disp[2]));
#if KIMI_TURBO_BATCH_EDV
        report_batch_real(n_layers);
#endif
    }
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
#if KIMI_TURBO_BATCH_EDV
    CK(cudaMalloc(&g_bb.x, size_t(BMAX) * W * 2u));
    CK(cudaMalloc(&g_bb.xs, size_t(MAXM) * W * 2u));
    CK(cudaMalloc(&g_bb.ids, size_t(BMAX) * K * 4u));
    CK(cudaMalloc(&g_bb.gates, size_t(BMAX) * K * 4u));
    CK(cudaMalloc(&g_bb.groups, size_t(KIMI_MOE_WIDE_MAX_GROUPS) * sizeof(ActiveExpertGroup)));
    CK(cudaMalloc(&g_bb.ng, 4u));
    CK(cudaMalloc(&g_bb.btab, size_t(KIMI_MOE_WIDE_MAX_GROUPS) * 4u * 512u * 4u));
    CK(cudaMalloc(&g_bb.partials, size_t(BMAX) * K * W * 4u));
    CK(cudaMalloc(&g_bb.out, size_t(BMAX) * W * 4u));
    CK(cudaMalloc(&g_bb.state, sizeof(KimiStepState)));
    CK(cudaMalloc(&g_bb.segs, sizeof(MoeEdvSegments)));
#endif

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
#if KIMI_TURBO_BATCH_EDV
        std::vector<uint16_t> hb(size_t(BMAX) * W);
        for (auto& v : hb) { const float f = nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }
        CK(cudaMemcpy(g_bb.x, hb.data(), hb.size() * 2u, cudaMemcpyHostToDevice));
#endif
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
#if KIMI_TURBO_BATCH_EDV
        batch_suite(b, w, rng);
#endif
    }
    t.release();
    if (argc > 1) {
        std::printf("[2] real pack_v6 layers: %s\n", argv[1]);
        real_pack_suite(argv[1], b);
    }

    cudaFree(b.blob); cudaFree(b.x); cudaFree(b.ids); cudaFree(b.gates); cudaFree(b.groups); cudaFree(b.ng);
    cudaFree(b.btab); cudaFree(b.partials); cudaFree(b.out); cudaFree(b.state); cudaFree(b.pp); cudaFree(b.flush);
    cudaFree(b.sink);
#if KIMI_TURBO_BATCH_EDV
    cudaFree(g_bb.x); cudaFree(g_bb.xs); cudaFree(g_bb.ids); cudaFree(g_bb.gates); cudaFree(g_bb.groups);
    cudaFree(g_bb.ng); cudaFree(g_bb.btab); cudaFree(g_bb.partials); cudaFree(g_bb.out); cudaFree(g_bb.state);
    cudaFree(g_bb.segs);
#endif
    cudaStreamDestroy(b.st);
    std::printf("%s (%d failure(s))\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
    return g_fail ? 1 : 0;
}
