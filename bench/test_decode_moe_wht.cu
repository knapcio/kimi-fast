// test_decode_moe_wht.cu — Decode MoE sign factoring (Pre-WHT FC1 + Post-WHT Down + compact magnitude table)
// against the baseline per-expert WHT kernels on one synthetic sign-invariant layer with the exact
// rank*.kimi expert blob layout (896 x 1,056,768 B, random trellis codes).
//
//   1. MoeDecodeWhtTable::build verifies both sides and extracts the magnitude records (checked vs host).
//   2. M = 1, 6, 16 x {fused FC1 (max_groups 32), 2-chunk FC1 (max_groups 256)} x {explicit M, graph-style
//      d_state}: factored output within 1e-3 of baseline (max |diff| / max |ref|), bit-deterministic.
//   3. Pre-only and Post-only factoring are each within tolerance.
//   4. Fail-closed: a single flipped sign in gate_su / down_sv, Inf in up_su, NaN in down_sv each disable
//      exactly the affected side; with both sides broken get() is nullptr and the output equals the baseline
//      bit for bit. Forcing the stale masks onto a half-block sign change gives a large error (negative control).
//   5. Timing of dispatch + FC1 + Down + reduce, baseline vs factored, with routing rotated over all experts.
//   6. Optional (argv[1] = rank*.kimi pack_v6 file): every real MoE layer is streamed through the same build()
//      (counts verified sides) and sampled layers are checked for parity with real weights; every layer's static
//      bound on one Down addend is computed from its scales; sampled layers add their FC1 digests (7) and, in a
//      KIMI_MOE_DOWN_Q1417 build, the Q14.17 vs FP32 comparison (8d). Runs last.
//   7. FC1 B-table digests for M = 1..16 (fused and 2-chunk FC1, factored and baseline): --fc1-dump FILE writes
//      them, --fc1-check FILE requires byte-identical FC1 outputs (e.g. KIMI_MOE_FC1_DBUF=1 against a default
//      build). Each digest covers every row's FC1 output per expert in row order, not the raw buffer: the dispatch
//      ranks one expert's picks with a shared-memory atomic, so a row's slot inside its group can change from run to
//      run. FC1 timing per M.
//   8. KIMI_MOE_DOWN_Q1417 builds: accumulator semantics against a host model (both lanes, the clamp, non-finite
//      addends, two schedules); identical accumulator words under other Down grids, a permuted group table and a
//      split launch; error against the FP32 form; Down and Down + reduce timing at M = 1, 6, 12, 16, 48, 64.
//      Every build (8c): a probe row's output byte-identical at every position and step width (1..16 narrow,
//      1..64 wide).
//   9. The fused routed c_ms on an in-process six-rank mesh: stage time per M (compare two builds), rank agreement,
//      and the --turbo BF16-wire c_ms sum against the BF16 rank-order sum of the local fold.
#include "kimi_kernels.cuh"
#include "kimi_moe_decode_wht.h"
#include "kimi_ptx.cuh"
#include "kimi_comm_v5.h"
#include "comm_decode_v5.cuh"

#if KIMI_C1_SHORT_UNFUSED
#include "../src/short_routed.cuh"
#include <chrono>
#include <limits>
#endif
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
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace kimi;

// The FC1 switch lives in kernels_moe_trellis.cu; the test only reports the setting it was built with.
#ifdef KIMI_MOE_FC1_DBUF
#define KIMI_MOE_FC1_DBUF_BUILD KIMI_MOE_FC1_DBUF
#else
#define KIMI_MOE_FC1_DBUF_BUILD 0
#endif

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

constexpr uint32_t W        = KIMI_ROUTED_HIDDEN;
constexpr uint32_t K        = KIMI_TOP_K;
constexpr uint32_t E        = KIMI_EXPERTS;
constexpr uint32_t NSC      = KIMI_EXPERT_SCALES_BYTES / 2u;  // 12,288 halves
constexpr uint64_t OFF_SC   = 3ull * KIMI_EXPERT_CODES_BYTES;
constexpr uint32_t SC_GSU = 0u, SC_GSV = 3584u, SC_USU = 4096u, SC_USV = 7680u, SC_DSU = 8192u, SC_DSV = 8704u;
constexpr double   TOL      = 1e-3;

uint16_t f2h(float f) { __half h = __float2half_rn(f); uint16_t b; std::memcpy(&b, &h, 2); return b; }

__global__ void fill_codes_kernel(uint8_t* blob) {
    constexpr uint64_t V4_PER_EXPERT = 3ull * KIMI_EXPERT_CODES_BYTES / 16ull;  // 64,512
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

struct Layer {
    std::vector<uint16_t> sc;            // [896, 12288] FP16 bits
    std::vector<uint32_t> pool;          // experts used by the parity routing
};

// Sign-invariant scales: su/sv blocks = magnitude XOR a layer-wide sign vector (plus zero/subnormal edge blocks).
Layer make_layer(std::mt19937& rng) {
    Layer L;
    L.sc.resize(size_t(E) * NSC);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<uint16_t> s_in(W), s_out(W);
    for (uint32_t k = 0; k < W; k++) { s_in[k] = (rng() & 1u) ? 0x8000u : 0u; s_out[k] = (rng() & 1u) ? 0x8000u : 0u; }
    for (uint32_t i = 0; i < 40u; i++) L.pool.push_back((i * 23u + 100u) % E);
    for (uint32_t e = 0; e < E; e++) {
        uint16_t* s = L.sc.data() + size_t(e) * NSC;
        for (uint32_t b = 0; b < 28u; b++) {
            uint16_t mg = f2h(0.02f + 0.04f * u01(rng)), mu = f2h(0.02f + 0.04f * u01(rng));
            uint16_t md = f2h(0.05f + 0.10f * u01(rng));
            if (e == L.pool[1] && b == 4u) mg = 0u;        // zero block (all +/-0)
            if (e == L.pool[2] && b == 9u) mu = 0x0005u;   // subnormal magnitude
            if (e == L.pool[3] && b == 11u) md = 0u;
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
    return L;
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
    cudaStream_t st = nullptr;
};

void set_half(const Bufs& b, uint32_t e, uint32_t idx, uint16_t v) {
    CK(cudaMemcpy(b.blob + uint64_t(e) * KIMI_EXPERT_STRIDE_BYTES + OFF_SC + uint64_t(idx) * 2u, &v, 2, cudaMemcpyHostToDevice));
}

void upload_expert_scales(const Bufs& b, uint32_t e, const uint16_t* sc) {
    CK(cudaMemcpy(b.blob + uint64_t(e) * KIMI_EXPERT_STRIDE_BYTES + OFF_SC, sc, KIMI_EXPERT_SCALES_BYTES, cudaMemcpyHostToDevice));
}

void upload_routing(const Bufs& b, const std::vector<uint32_t>& ids, const std::vector<float>& gates, uint32_t M) {
    CK(cudaMemcpy(b.ids, ids.data(), ids.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.gates, gates.data(), gates.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(&b.state->active_rows, &M, 4u, cudaMemcpyHostToDevice));
}

// Routing: per row 16 distinct experts drawn from `pool` (shared experts -> groups with nr up to 8, split groups).
void make_routing(std::mt19937& rng, const std::vector<uint32_t>& pool, std::vector<uint32_t>& ids, std::vector<float>& g) {
    ids.assign(size_t(KIMI_MAX_DECODE_M) * K, 0xFFFFFFFFu);
    g.assign(size_t(KIMI_MAX_DECODE_M) * K, 0.0f);
    std::uniform_real_distribution<float> ug(0.02f, 0.2f);
    for (uint32_t m = 0; m < KIMI_MAX_DECODE_M; m++) {
        std::vector<uint32_t> p = pool;
        std::shuffle(p.begin(), p.end(), rng);
        for (uint32_t k = 0; k < K; k++) { ids[m * K + k] = p[k]; g[m * K + k] = ug(rng); }
    }
}

void run_moe(const Bufs& b, const MoeDecodeWht* w, uint32_t M, uint32_t max_groups, bool use_state) {
    const KimiStepState* ds = use_state ? b.state : nullptr;
    const uint32_t em = use_state ? KIMI_MAX_DECODE_M : M;  // graph style: launch bound 16, active rows on device
    launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, ds, em, b.st, w, b.x);
    launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, max_groups, b.btab, b.st, w, MoeLayout::Full,
                                  b.partials, em);
    launch_moe_tp6_k1p5_down_quadob(b.btab, b.blob, b.groups, b.ng, max_groups, b.out, b.st,
                                    b.partials, ds, em, b.ids, false, w);
    CK(cudaGetLastError());
}

std::vector<float> run_get(const Bufs& b, const MoeDecodeWht* w, uint32_t M, uint32_t max_groups, bool use_state) {
    CK(cudaMemsetAsync(b.out, 0xFF, size_t(KIMI_MAX_DECODE_M) * W * 4u, b.st));  // NaN canary
    run_moe(b, w, M, max_groups, use_state);
    CK(cudaStreamSynchronize(b.st));
    std::vector<float> h(size_t(M) * W);
    CK(cudaMemcpy(h.data(), b.out, h.size() * 4u, cudaMemcpyDeviceToHost));
    return h;
}

double rel_err(const std::vector<float>& ref, const std::vector<float>& got, bool* finite) {
    double md = 0.0, mr = 0.0;
    bool ok = true;
    for (size_t i = 0; i < ref.size(); i++) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) { ok = false; continue; }
        md = std::max(md, std::fabs(double(ref[i]) - double(got[i])));
        mr = std::max(mr, std::fabs(double(ref[i])));
    }
    if (finite) *finite = ok;
    return mr > 0.0 ? md / mr : (md > 0.0 ? 1.0 : 0.0);
}

void check_close(const char* tag, const std::vector<float>& ref, const std::vector<float>& got) {
    bool finite = false;
    const double r = rel_err(ref, got, &finite);
    std::printf("  %-44s max|diff|/max|ref| = %.3e%s\n", tag, r, finite ? "" : "  (NON-FINITE)");
    EXPECT(finite && r <= TOL, "%s: rel %.3e > %.1e or non-finite", tag, r, TOL);
}

void check_mags(const Layer& L, const MoeDecodeWht* w) {
    std::vector<uint16_t> m(size_t(E) * MOE_DEC_MAG_STRIDE);
    CK(cudaMemcpy(m.data(), w->mags, m.size() * 2u, cudaMemcpyDeviceToHost));
    uint32_t bad = 0u;
    for (uint32_t e = 0; e < E; e++) {
        const uint16_t* s = L.sc.data() + size_t(e) * NSC;
        const uint16_t* r = m.data() + size_t(e) * MOE_DEC_MAG_STRIDE;
        for (uint32_t b = 0; b < 28u; b++) {
            bad += (r[2u * b] != s[SC_GSU + b * 128u]) + (r[2u * b + 1u] != s[SC_USU + b * 128u]) +
                   (r[MOE_DEC_MAG_DOWN + b] != s[SC_DSV + b * 128u]);
        }
    }
    EXPECT(bad == 0u, "magnitude table mismatches: %u", bad);
}

// Section 2 + 3: factored vs baseline on the intact layer.
void parity_suite(const Bufs& b, const Layer& L, const MoeDecodeWht* w, std::mt19937& rng) {
    std::vector<uint32_t> ids; std::vector<float> g;
    make_routing(rng, L.pool, ids, g);
    const uint32_t Ms[3] = {1u, 6u, 16u};
    for (uint32_t M : Ms) {
        upload_routing(b, ids, g, M);
        for (uint32_t mg : {32u, 256u}) {
            for (bool use_state : {false, true}) {
                const std::vector<float> ref = run_get(b, nullptr, M, mg, use_state);
                const std::vector<float> got = run_get(b, w, M, mg, use_state);
                const std::vector<float> again = run_get(b, w, M, mg, use_state);
                char tag[96];
                std::snprintf(tag, sizeof(tag), "M=%u %s %s pre+post", M, mg > 32u ? "fc1_2c" : "fc1_fused",
                              use_state ? "d_state" : "explicit");
                check_close(tag, ref, got);
                EXPECT(std::memcmp(got.data(), again.data(), got.size() * 4u) == 0, "%s not bit-deterministic", tag);
            }
        }
        MoeDecodeWht pre_only = *w, post_only = *w;
        pre_only.sign_out_mask = nullptr;
        post_only.sign_in_mask = nullptr;
        const std::vector<float> ref = run_get(b, nullptr, M, 256u, false);
        char tag[96];
        std::snprintf(tag, sizeof(tag), "M=%u pre-only (FC1)", M);
        check_close(tag, ref, run_get(b, &pre_only, M, 256u, false));
        std::snprintf(tag, sizeof(tag), "M=%u post-only (Down)", M);
        check_close(tag, ref, run_get(b, &post_only, M, 256u, false));
    }
}

// Rebuild the table after a mutation and check which sides survive and that the result matches the baseline.
void expect_sides(const Bufs& b, const char* what, bool in_ok, bool out_ok, const std::vector<uint32_t>& ids,
                  const std::vector<float>& g, bool check_parity) {
    MoeDecodeWhtTable t;
    const uint8_t* blobs[1] = {b.blob};
    EXPECT(t.build(blobs, 1u, true, true, b.st), "%s: build failed", what);
    std::printf("  %-44s in_ok=%u out_ok=%u\n", what, t.n_in_ok, t.n_out_ok);
    EXPECT(t.n_in_ok == (in_ok ? 1u : 0u) && t.n_out_ok == (out_ok ? 1u : 0u),
           "%s: expected in_ok=%d out_ok=%d", what, int(in_ok), int(out_ok));
    const MoeDecodeWht* w = t.get(0u);
    EXPECT((w == nullptr) == (!in_ok && !out_ok), "%s: get() nullness", what);
    if (w) EXPECT((w->sign_in_mask != nullptr) == in_ok && (w->sign_out_mask != nullptr) == out_ok, "%s: masks", what);
    if (!check_parity) return;
    for (uint32_t M : {1u, 6u, 16u}) {
        upload_routing(b, ids, g, M);
        const std::vector<float> ref = run_get(b, nullptr, M, 256u, false);
        const std::vector<float> got = run_get(b, w, M, 256u, false);
        char tag[96];
        std::snprintf(tag, sizeof(tag), "%s M=%u", what, M);
        if (w == nullptr) {
            EXPECT(std::memcmp(ref.data(), got.data(), ref.size() * 4u) == 0, "%s: not bit-identical to baseline", tag);
        } else {
            check_close(tag, ref, got);
        }
    }
}

// Section 4: fail-closed sign verification.
void fail_closed_suite(const Bufs& b, const Layer& L, const MoeDecodeWht& stale, std::mt19937& rng) {
    std::vector<uint32_t> ids; std::vector<float> g;
    make_routing(rng, L.pool, ids, g);
    const uint32_t e_in = L.pool[0], e_out = L.pool[5], e_far = 5u;
    const uint16_t* s_in  = L.sc.data() + size_t(e_in) * NSC;
    const uint16_t* s_out = L.sc.data() + size_t(e_out) * NSC;
    const uint16_t* s_far = L.sc.data() + size_t(e_far) * NSC;
    const uint32_t k_in = 3u * 128u + 17u, k_out = 20u * 128u + 77u;

    set_half(b, e_in, SC_GSU + k_in, s_in[SC_GSU + k_in] ^ 0x8000u);
    expect_sides(b, "gate_su single sign flip", false, true, ids, g, true);
    set_half(b, e_out, SC_DSV + k_out, s_out[SC_DSV + k_out] ^ 0x8000u);
    expect_sides(b, "gate_su + down_sv sign flips", false, false, ids, g, true);
    set_half(b, e_in, SC_GSU + k_in, s_in[SC_GSU + k_in]);
    expect_sides(b, "down_sv single sign flip", true, false, ids, g, true);
    set_half(b, e_out, SC_DSV + k_out, s_out[SC_DSV + k_out]);

    set_half(b, e_far, SC_USU + 200u, 0x7C00u);  // +Inf
    expect_sides(b, "up_su Inf", false, true, ids, g, false);
    set_half(b, e_far, SC_USU + 200u, s_far[SC_USU + 200u]);
    set_half(b, e_far, SC_DSV + 1000u, 0x7E00u);  // NaN
    expect_sides(b, "down_sv NaN", true, false, ids, g, false);
    set_half(b, e_far, SC_DSV + 1000u, s_far[SC_DSV + 1000u]);
    expect_sides(b, "restored layer", true, true, ids, g, false);

    // Negative control: give one routed expert its own gate/up sign pattern (magnitudes unchanged), confirm the
    // verifier rejects it, then force the stale (layer) masks: the factored result must be clearly wrong.
    std::vector<uint16_t> alt(s_in, s_in + NSC);
    for (uint32_t k = 0; k < W; k++) {
        if ((k & 127u) != 0u && ((k * 2654435761u) >> 31) != 0u) { alt[SC_GSU + k] ^= 0x8000u; alt[SC_USU + k] ^= 0x8000u; }
    }
    upload_expert_scales(b, e_in, alt.data());
    expect_sides(b, "own sign pattern on one expert", false, true, ids, g, true);
    upload_routing(b, ids, g, 16u);
    const double r = rel_err(run_get(b, nullptr, 16u, 256u, false), run_get(b, &stale, 16u, 256u, false), nullptr);
    std::printf("  %-44s max|diff|/max|ref| = %.3e (must be >> tol)\n", "negative control: stale masks forced", r);
    EXPECT(r > 10.0 * TOL, "negative control error %.3e not detected as wrong", r);
    upload_expert_scales(b, e_in, s_in);
}

// Section 5: timing with routing rotated over all 896 experts (weights mostly L2-cold). Median of ITERS
// interleaved samples per path, path order alternating every iteration.
void timing_suite(const Bufs& b, const MoeDecodeWht* w, std::mt19937& rng) {
    constexpr uint32_t ROT = 16u, ITERS = 200u, WARM = 8u;
    std::vector<uint32_t> all(E);
    for (uint32_t e = 0; e < E; e++) all[e] = e;
    std::vector<std::vector<uint32_t>> ids(ROT);
    std::vector<float> g;
    for (uint32_t r = 0; r < ROT; r++) make_routing(rng, all, ids[r], g);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::printf("  %-6s %-8s %14s %14s %12s %10s\n", "M", "groups", "baseline us", "factored us", "delta us", "delta %");
    for (uint32_t M : {1u, 2u, 4u, 6u, 8u, 16u}) {
        const uint32_t mg = std::min<uint32_t>(256u, M * K);
        std::vector<float> t[2];
        for (uint32_t it = 0; it < ITERS + WARM; it++) {
            upload_routing(b, ids[it % ROT], g, M);
            for (int q = 0; q < 2; q++) {
                const int p = (it & 1u) ? 1 - q : q;
                CK(cudaEventRecord(e0, b.st));
                run_moe(b, p ? w : nullptr, M, mg, false);
                CK(cudaEventRecord(e1, b.st));
                CK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (it >= WARM) t[p].push_back(1000.0f * ms);
            }
        }
        for (auto& v : t) std::sort(v.begin(), v.end());
        const float ub = t[0][ITERS / 2u], uf = t[1][ITERS / 2u];
        std::printf("  %-6u %-8u %14.1f %14.1f %12.1f %9.2f%%\n", M, mg, ub, uf, uf - ub, 100.0f * (uf - ub) / ub);
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
}


// ---- Section 7: FC1 B tables across builds (KIMI_MOE_FC1_DBUF) and FC1 timing ----
// The digest of one FC1 launch must not depend on where the dispatch put each row. The dispatch ranks the picks of
// one expert with a shared-memory atomic (kimi_moe_group_dispatch_kernel: pos = atomicAdd(&sm_cnt[e], 1)), so for
// M >= 3 (picks from several warps) which group of an expert a row lands in and its slot inside the group can
// differ between two runs of the same binary; FC1 computes each row's output from that row alone and every
// consumer finds it again through row_ids, so the order never changes a result, but it moves the row's words in
// the buffer. The digest therefore hashes, per expert in ascending id, the expert's rows in ascending row order with
// each row's 4 x 64 output words (its B fragments in the four 128-column blocks), together with ng and the group
// count per expert. It reads only the B tables (not the partials slab that a KIMI_MOE_DOWN_Q1417 FC1 also clears),
// so builds with and without that switch give the same lines. Every word outside the live rows of the first ng
// slots must keep the canary (FC1 writes nothing else); a stray word fails the test and enters the digest.
uint64_t fnv64(const void* p, size_t n, uint64_t h = 0xCBF29CE484222325ull) {
    const uint8_t* c = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 0x100000001B3ull; }
    return h;
}

constexpr size_t   BTAB_BYTES  = 256u * 4u * 512u * 4u;
constexpr uint32_t BTAB_CANARY = 0xA5A5A5A5u;

struct Fc1RowOut {
    uint32_t expert, row;
    uint32_t w[4][64];  // [128-column block c][B-fragment word: ks * 8 + i]
};

uint64_t fc1_digest(const Bufs& b, const MoeDecodeWht* w, uint32_t M, uint32_t mg) {
    CK(cudaMemsetAsync(b.btab, 0xA5, BTAB_BYTES, b.st));
    launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, nullptr, M, b.st, w, b.x);
    launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, mg, b.btab, b.st, w, MoeLayout::Full, b.partials, M);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(b.st));
    std::vector<uint32_t> h(BTAB_BYTES / 4u);
    CK(cudaMemcpy(h.data(), b.btab, BTAB_BYTES, cudaMemcpyDeviceToHost));
    uint32_t ng = 0u;
    CK(cudaMemcpy(&ng, b.ng, 4u, cudaMemcpyDeviceToHost));
    EXPECT(ng <= mg, "M=%u mg=%u: %u groups", M, mg, ng);
    ng = std::min(ng, 256u);
    std::vector<ActiveExpertGroup> grp(ng);
    if (ng > 0u) CK(cudaMemcpy(grp.data(), b.groups, ng * sizeof(ActiveExpertGroup), cudaMemcpyDeviceToHost));
    std::vector<uint8_t> live(h.size(), 0u);
    std::vector<Fc1RowOut> rows;
    std::vector<uint32_t> groups_of(E, 0u);
    bool bad_group = false;
    for (uint32_t s = 0; s < ng; s++) {
        const ActiveExpertGroup& g = grp[s];
        if (g.expert_id >= E || g.nr == 0u || g.nr > 8u) { bad_group = true; continue; }
        groups_of[g.expert_id]++;
        for (uint32_t t = 0; t < g.nr; t++) {
            Fc1RowOut o{};
            o.expert = g.expert_id;
            o.row    = g.row_ids[t];
            for (uint32_t c = 0; c < 4u; c++) {
                for (uint32_t ks = 0; ks < 8u; ks++) {
                    for (uint32_t i = 0; i < 8u; i++) {
                        const size_t idx = (size_t(s) * 4u + c) * 512u + ks * 64u + t * 8u + i;
                        o.w[c][ks * 8u + i] = h[idx];
                        live[idx] = 1u;
                    }
                }
            }
            rows.push_back(o);
        }
    }
    std::sort(rows.begin(), rows.end(), [](const Fc1RowOut& a, const Fc1RowOut& c) {
        return a.expert != c.expert ? a.expert < c.expert : a.row < c.row;
    });
    uint64_t stray = 0u;
    for (size_t i = 0; i < h.size(); i++) stray += (!live[i] && h[i] != BTAB_CANARY) ? 1u : 0u;
    EXPECT(!bad_group, "M=%u mg=%u: a group with an invalid expert or row count", M, mg);
    EXPECT(stray == 0u, "M=%u mg=%u: FC1 wrote %llu words outside the live rows", M, mg, (unsigned long long)stray);
    uint64_t d = fnv64(&ng, sizeof(ng));
    d = fnv64(&stray, sizeof(stray), d);
    for (uint32_t e = 0; e < E; e++) {
        if (groups_of[e] == 0u) continue;
        const uint32_t eg[2] = {e, groups_of[e]};
        d = fnv64(eg, sizeof(eg), d);
    }
    for (const Fc1RowOut& o : rows) d = fnv64(&o, sizeof(o), d);
    return d;
}

// M = 1..16, natural group bound (M * 16: fused FC1 for M <= 2) and 256 (2-chunk FC1 at every M), factored and
// baseline FC1. Routing comes from its own fixed seed, so every build produces the same lines.
void fc1_digest_suite(const Bufs& b, const MoeDecodeWht* w, const char* layer_tag, std::vector<std::string>& out) {
    std::mt19937 rng(20261210u);
    std::vector<uint32_t> all(E);
    for (uint32_t e = 0; e < E; e++) all[e] = e;
    std::vector<uint32_t> ids; std::vector<float> g;
    make_routing(rng, all, ids, g);
    upload_routing(b, ids, g, KIMI_MAX_DECODE_M);
    for (uint32_t M = 1u; M <= KIMI_MAX_DECODE_M; M++) {
        for (uint32_t mg : {M * K, 256u}) {
            if (mg == 256u && M * K == 256u) continue;
            for (int f = 0; f < 2; f++) {
                char line[160];
                std::snprintf(line, sizeof(line), "fc1 %s M=%u mg=%u %s %016llx", layer_tag, M, mg,
                              f ? "baseline" : "factored",
                              (unsigned long long)fc1_digest(b, f ? nullptr : w, M, mg));
                out.push_back(line);
            }
        }
    }
}

void fc1_digest_io(const std::vector<std::string>& lines, const char* dump_path, const char* check_path) {
    if (dump_path) {
        FILE* f = std::fopen(dump_path, "w");
        EXPECT(f != nullptr, "cannot write %s", dump_path);
        if (f) {
            for (const auto& l : lines) std::fprintf(f, "%s\n", l.c_str());
            std::fclose(f);
        }
        std::printf("  wrote %zu FC1 digests to %s\n", lines.size(), dump_path);
    }
    if (check_path) {
        FILE* f = std::fopen(check_path, "r");
        EXPECT(f != nullptr, "cannot read %s", check_path);
        if (!f) return;
        std::vector<std::string> ref;
        char buf[256];
        while (std::fgets(buf, sizeof(buf), f)) {
            std::string s(buf);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
            if (!s.empty()) ref.push_back(s);
        }
        std::fclose(f);
        uint32_t same = 0u;
        for (size_t i = 0; i < lines.size() && i < ref.size(); i++) {
            if (lines[i] == ref[i]) { same++; continue; }
            std::fprintf(stderr, "  differs: here \"%s\" vs \"%s\"\n", lines[i].c_str(), ref[i].c_str());
        }
        std::printf("  FC1 B tables byte-identical to %s: %u / %zu (reference has %zu)\n", check_path, same,
                    lines.size(), ref.size());
        EXPECT(same == lines.size() && ref.size() == lines.size(), "FC1 digests differ from %s", check_path);
    }
}

// FC1 alone (dispatch outside the timed window), routing rotated over all experts so the weights are mostly
// L2-cold. Median of ITERS samples.
void fc1_timing_suite(const Bufs& b, const MoeDecodeWht* w) {
    constexpr uint32_t ROT = 16u, ITERS = 200u, WARM = 8u;
    std::mt19937 rng(4242u);
    std::vector<uint32_t> all(E);
    for (uint32_t e = 0; e < E; e++) all[e] = e;
    std::vector<std::vector<uint32_t>> ids(ROT);
    std::vector<float> g;
    for (uint32_t r = 0; r < ROT; r++) make_routing(rng, all, ids[r], g);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::printf("  %-4s %-6s %-10s %12s   (2-chunk FC1 barriers per task: %s)\n", "M", "groups", "kernel",
                "FC1 us", KIMI_MOE_FC1_DBUF_BUILD ? "57, double-buffered" : "84");
    for (uint32_t M : {1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u}) {
        const uint32_t mg = M * K;
        std::vector<float> t;
        for (uint32_t it = 0; it < ITERS + WARM; it++) {
            upload_routing(b, ids[it % ROT], g, M);
            launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, nullptr, M, b.st, w, b.x);
            CK(cudaEventRecord(e0, b.st));
            launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, mg, b.btab, b.st, w, MoeLayout::Full,
                                          b.partials, M);
            CK(cudaEventRecord(e1, b.st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (it >= WARM) t.push_back(1000.0f * ms);
        }
        std::sort(t.begin(), t.end());
        std::printf("  %-4u %-6u %-10s %12.1f\n", M, mg, mg > 32u ? "fc1_2c" : "fc1_fused", t[ITERS / 2u]);
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
}

// Static bound on one Down addend |g * m_e[ob] * MUL1 * acc| (Post-WHT form) of a layer, from its scales only:
// |situ_join| < 100 (tanh saturation: 4 * 25), |decoded weight| <= 510, WHT orthonormal, so per input block
// ||B_kb||_1 <= sqrt(128) * ||a_kb||_2 <= sqrt(128) * 100 * ||down_su_kb||_2 and |acc| <= 510 * sum_kb ||B_kb||_1;
// gate <= 1 (normalized top-16). 1 % margin for FP16 / FP32 rounding. The baseline form adds WHT128 after the
// matmul: another factor sqrt(128).
double down_addend_bound(const uint8_t* sc0, size_t stride) {
    double worst = 0.0;
    for (uint32_t e = 0; e < E; e++) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(sc0 + size_t(e) * stride);
        double su = 0.0, mmax = 0.0;
        for (uint32_t kb = 0; kb < 4u; kb++) {
            double q = 0.0;
            for (uint32_t c = 0; c < 128u; c++) {
                __half_raw hr; hr.x = s[SC_DSU + kb * 128u + c];
                const double v = double(__half2float(__half(hr)));
                q += v * v;
            }
            su += std::sqrt(q);
        }
        for (uint32_t ob = 0; ob < 28u; ob++) {
            for (uint32_t c = 0; c < 128u; c++) {
                __half_raw hr; hr.x = s[SC_DSV + ob * 128u + c];
                mmax = std::max(mmax, std::fabs(double(__half2float(__half(hr)))));
            }
        }
        const double acc = 510.0 * std::sqrt(128.0) * 100.0 * su;
        worst = std::max(worst, 1.01 * acc * double(MUL1_SCALE) * mmax);
    }
    return worst;
}

uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }

// Wide-step buffers (up to 64 rows).
struct WideBufs {
    __nv_bfloat16* x = nullptr;
    uint32_t* ids = nullptr;
    float* gates = nullptr;
    ActiveExpertGroup* groups = nullptr;
    uint32_t* ng = nullptr;
    uint32_t* btab = nullptr;
    float* partials = nullptr;
    float* out = nullptr;
};
constexpr uint32_t WR = KIMI_MOE_WIDE_ROWS;

void wide_alloc(WideBufs& wb) {
    CK(cudaMalloc(&wb.x, size_t(WR) * W * 2u));
    CK(cudaMalloc(&wb.ids, size_t(WR) * K * 4u));
    CK(cudaMalloc(&wb.gates, size_t(WR) * K * 4u));
    CK(cudaMalloc(&wb.groups, size_t(KIMI_MOE_WIDE_MAX_GROUPS) * sizeof(ActiveExpertGroup)));
    CK(cudaMalloc(&wb.ng, 4u));
    CK(cudaMalloc(&wb.btab, size_t(KIMI_MOE_WIDE_MAX_GROUPS) * 2048u * 4u));
    CK(cudaMalloc(&wb.partials, size_t(WR) * K * W * 4u));
    CK(cudaMalloc(&wb.out, size_t(WR) * W * 4u));
    std::mt19937 rng(64u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hx(size_t(WR) * W);
    for (auto& v : hx) v = f2bf(nd(rng));
    CK(cudaMemcpy(wb.x, hx.data(), hx.size() * 2u, cudaMemcpyHostToDevice));
}
void wide_free(WideBufs& wb) {
    for (void* p : {static_cast<void*>(wb.x), static_cast<void*>(wb.ids), static_cast<void*>(wb.gates),
                    static_cast<void*>(wb.groups), static_cast<void*>(wb.ng), static_cast<void*>(wb.btab),
                    static_cast<void*>(wb.partials), static_cast<void*>(wb.out)}) cudaFree(p);
}

// A decode row: its input and its top-16 picks (distinct experts, gates normalized to sum 1).
struct ProbeRow { std::vector<uint16_t> x; std::vector<uint32_t> ids; std::vector<float> g; };
ProbeRow make_probe_row(std::mt19937& rng) {
    ProbeRow r; r.x.resize(W); r.ids.resize(K); r.g.resize(K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : r.x) v = f2bf(nd(rng));
    std::vector<uint32_t> p(E);
    for (uint32_t e = 0; e < E; e++) p[e] = e;
    std::shuffle(p.begin(), p.end(), rng);
    std::uniform_real_distribution<float> ug(0.1f, 1.0f);
    float s = 0.0f;
    for (uint32_t k = 0; k < K; k++) { r.ids[k] = p[k]; r.g[k] = ug(rng); s += r.g[k]; }
    for (auto& v : r.g) v /= s;
    return r;
}
void upload_rows(__nv_bfloat16* x, uint32_t* ids, float* gates, const std::vector<const ProbeRow*>& rows) {
    for (size_t i = 0; i < rows.size(); i++) {
        CK(cudaMemcpy(x + i * W, rows[i]->x.data(), W * 2u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ids + i * K, rows[i]->ids.data(), K * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(gates + i * K, rows[i]->g.data(), K * 4u, cudaMemcpyHostToDevice));
    }
}

// ---- Section 8c (every build): row position and step width ----
// The probe row's folded output bytes at position p of a step of `width` rows (fillers elsewhere).
// Narrow (width <= 16): factored dispatch + FC1 + Down + top-16 reduce, explicit launch or graph-style d_state.
// Wide: the engine's 17..64-row path (wide dispatch, baseline FC1) with the Down form of `w` (nullptr: baseline).
std::vector<uint8_t> probe_out(const Bufs& b, const WideBufs& wb, const MoeDecodeWht* w, const ProbeRow& probe,
                               const std::vector<ProbeRow>& fill, uint32_t width, uint32_t p, bool wide, bool graph) {
    std::vector<const ProbeRow*> rows(width);
    for (uint32_t i = 0, f = 0; i < width; i++) rows[i] = (i == p) ? &probe : &fill[f++];
    if (!wide) {
        upload_rows(b.x, b.ids, b.gates, rows);
        CK(cudaMemcpy(&b.state->active_rows, &width, 4u, cudaMemcpyHostToDevice));
        const uint32_t em = graph ? KIMI_MAX_DECODE_M : width;
        const uint32_t mg = graph ? 256u : width * K;
        const KimiStepState* ds = graph ? b.state : nullptr;
        launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, ds, em, b.st, w, b.x);
        launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, mg, b.btab, b.st, w, MoeLayout::Full, b.partials, em);
        launch_moe_tp6_k1p5_down_quadob(b.btab, b.blob, b.groups, b.ng, mg, b.out, b.st, b.partials, ds, em, b.ids,
                                        false, w);
    } else {
        upload_rows(wb.x, wb.ids, wb.gates, rows);
        launch_moe_group_dispatch_wide(wb.ids, wb.gates, wb.groups, wb.ng, width, b.st);
        launch_moe_tp6_k1p5_fc1_fused(wb.x, b.blob, wb.groups, wb.ng, width * K, wb.btab, b.st, nullptr,
                                      MoeLayout::Full, wb.partials, width);
        launch_moe_tp6_k1p5_down_quadob(wb.btab, b.blob, wb.groups, wb.ng, width * K, wb.out, b.st, wb.partials,
                                        nullptr, width, wb.ids, false, w);
    }
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(b.st));
    std::vector<uint8_t> o(W * 4u);
    CK(cudaMemcpy(o.data(), (wide ? wb.out : b.out) + size_t(p) * W, o.size(), cudaMemcpyDeviceToHost));
    return o;
}

void q_width_suite(const Bufs& b, const WideBufs& wb, const MoeDecodeWht* w, std::mt19937& rng) {
    const ProbeRow probe = make_probe_row(rng);
    std::vector<ProbeRow> fill;
    for (uint32_t i = 0; i < WR; i++) fill.push_back(make_probe_row(rng));
    MoeDecodeWht post_only = *w;
    post_only.sign_in_mask = nullptr;
    // Narrow family.
    const std::vector<uint8_t> ref = probe_out(b, wb, w, probe, fill, 1u, 0u, false, false);
    uint32_t n = 0u, same = 0u;
    for (uint32_t width : {1u, 2u, 3u, 5u, 6u, 8u, 12u, 16u}) {
        for (uint32_t p : {0u, width / 2u, width - 1u}) {
            for (bool graph : {false, true}) {
                const bool eq = probe_out(b, wb, w, probe, fill, width, p, false, graph) == ref;
                n++; same += eq ? 1u : 0u;
                EXPECT(eq, "narrow width %u position %u %s: probe row differs from width 1", width, p,
                       graph ? "graph-style" : "explicit");
            }
        }
    }
    std::printf("  narrow (factored FC1 + Post-WHT Down): probe row byte-identical in %u / %u steps "
                "(widths 1..16, first / middle / last row, explicit and graph-style launch)\n", same, n);
    // Wide family: baseline-form Down as the engine's wide path, and the Post-WHT Down form.
    for (int f = 0; f < 2; f++) {
        const MoeDecodeWht* wf = f ? &post_only : nullptr;
        const std::vector<uint8_t> wref = probe_out(b, wb, wf, probe, fill, 1u, 0u, true, false);
        uint32_t wn = 0u, wsame = 0u;
        for (uint32_t width : {1u, 17u, 24u, 33u, 48u, 64u}) {
            for (uint32_t p : {0u, width / 2u, width - 1u}) {
                const bool eq = probe_out(b, wb, wf, probe, fill, width, p, true, false) == wref;
                wn++; wsame += eq ? 1u : 0u;
                EXPECT(eq, "wide %s width %u position %u: probe row differs from width 1", f ? "post-WHT" : "baseline",
                       width, p);
            }
        }
        std::printf("  wide path (%s Down): probe row byte-identical in %u / %u steps (widths 1..64)\n",
                    f ? "Post-WHT" : "baseline", wsame, wn);
    }
}

#if KIMI_MOE_DOWN_Q1417
// ---- Section 8: Q14.17 decode Down (KIMI_MOE_DOWN_Q1417 builds) ----
constexpr uint32_t QW = MOE_DEC_Q_CLEAR_WORDS;  // accumulator words per row

// One warp per addend set (128 values into block 0 of `row`), sets visited in `perm` order by however many warps
// the launch has.
__global__ void q_add_sets_kernel(int32_t* row, const float* vals, const uint32_t* perm, uint32_t nsets) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nw   = (gridDim.x * blockDim.x) >> 5u;
    for (uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u; i < nsets; i += nw) {
        const uint32_t s = perm[i];
        float v[4];
        for (uint32_t k = 0; k < 4u; k++) v[k] = vals[s * 128u + lane + 32u * k];
        moe_dec_q1417_add(row, 0u, lane, 32u, v);
    }
}

__global__ void q_fold_block_kernel(const float* row_base, uint32_t blk, const uint32_t* mask, float* out) {
    const float4 v = moe_dec_q1417_fold(row_base, blk, mask);
    reinterpret_cast<float4*>(out)[threadIdx.x & 31u] = v;
}

struct QRow {
    float* row = nullptr;  // one partials-slab row
    float* vals = nullptr;
    uint32_t* perm = nullptr;
    float* out = nullptr;
};

// Adds `vals` (nsets x 128) with two schedules, checks they leave identical words, and returns the words + fold.
bool q_unit_run(const QRow& q, const std::vector<float>& vals, std::vector<int32_t>& words, std::vector<float>& fold) {
    const uint32_t nsets = uint32_t(vals.size() / 128u);
    CK(cudaMemcpy(q.vals, vals.data(), vals.size() * 4u, cudaMemcpyHostToDevice));
    std::vector<int32_t> w[2];
    for (int sched = 0; sched < 2; sched++) {
        std::vector<uint32_t> perm(nsets);
        for (uint32_t i = 0; i < nsets; i++) perm[i] = sched ? (nsets - 1u - i) : i;
        CK(cudaMemcpy(q.perm, perm.data(), nsets * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemset(q.row, 0, QW * 4u));
        if (sched == 0) q_add_sets_kernel<<<1, 32u * nsets>>>(reinterpret_cast<int32_t*>(q.row), q.vals, q.perm, nsets);
        else            q_add_sets_kernel<<<nsets, 32>>>(reinterpret_cast<int32_t*>(q.row), q.vals, q.perm, nsets);
        CK(cudaGetLastError());
        w[sched].resize(QW);
        CK(cudaMemcpy(w[sched].data(), q.row, QW * 4u, cudaMemcpyDeviceToHost));
    }
    q_fold_block_kernel<<<1, 32>>>(q.row, 0u, nullptr, q.out);
    CK(cudaGetLastError());
    fold.resize(128u);
    CK(cudaMemcpy(fold.data(), q.out, 128u * 4u, cudaMemcpyDeviceToHost));
    words = w[0];
    return w[0] == w[1];
}

// Host model of moe_dec_q1417_add / moe_dec_q1417_fold for block 0 without signs.
void q_host_model(const std::vector<float>& vals, std::vector<int64_t>& fine, std::vector<int64_t>& esc, uint32_t& flags) {
    fine.assign(128u, 0); esc.assign(128u, 0); flags = 0u;
    for (size_t i = 0; i < vals.size(); i++) {
        const float v = vals[i];
        const uint32_t c = uint32_t(i % 128u);
        if (std::fabs(v) <= 1023.0f) {
            fine[c] += int64_t(std::nearbyint(double(v) * 131072.0));
        } else if (std::isfinite(v)) {
            const double s = std::min(std::max(double(v) * 8.0, -134217720.0), 134217720.0);
            esc[c] += int64_t(std::nearbyint(s));
            flags |= 1u;
        } else {
            flags |= 2u;
        }
    }
}

void q_unit_suite() {
    QRow q;
    CK(cudaMalloc(&q.row, MOE_DEC_Q_ROW_WORDS * 4u));
    CK(cudaMalloc(&q.vals, 64u * 128u * 4u));
    CK(cudaMalloc(&q.perm, 64u * 4u));
    CK(cudaMalloc(&q.out, 128u * 4u));
    std::mt19937 rng(99u);
    std::normal_distribution<float> n1(0.0f, 1.0f), n600(0.0f, 600.0f);
    struct Case { const char* name; std::vector<float> v; };
    std::vector<Case> cases;
    { Case c{"16 addends N(0,1)", std::vector<float>(16u * 128u)}; for (auto& x : c.v) x = n1(rng); cases.push_back(c); }
    { Case c{"16 x +1023 (largest Q14.17 sum, 2^31 - 2^21)", std::vector<float>(16u * 128u, 1023.0f)}; cases.push_back(c); }
    { Case c{"16 x -1023", std::vector<float>(16u * 128u, -1023.0f)}; cases.push_back(c); }
    { Case c{"16 addends N(0,600): escape lane", std::vector<float>(16u * 128u)}; for (auto& x : c.v) x = n600(rng); cases.push_back(c); }
    { Case c{"16 x 3e7 (beyond the escape clamp)", std::vector<float>(16u * 128u, 3.0e7f)}; cases.push_back(c); }
    { Case c{"NaN and Inf addends", std::vector<float>(16u * 128u)}; for (auto& x : c.v) x = n1(rng);
      c.v[3u * 128u + 5u] = std::numeric_limits<float>::quiet_NaN(); c.v[9u * 128u + 77u] = INFINITY; cases.push_back(c); }
    for (const Case& c : cases) {
        std::vector<int32_t> words; std::vector<float> fold;
        const bool sched_same = q_unit_run(q, c.v, words, fold);
        std::vector<int64_t> fine, esc; uint32_t flags = 0u;
        q_host_model(c.v, fine, esc, flags);
        bool words_ok = (uint32_t(words[MOE_DEC_Q_FLAG_OFF]) == flags);
        bool fold_ok = true;
        for (uint32_t col = 0; col < 128u; col++) {
            words_ok = words_ok && words[col] == int32_t(fine[col]) && words[MOE_DEC_Q_ESC_OFF + col] == int32_t(esc[col]) &&
                       fine[col] >= INT32_MIN && fine[col] <= INT32_MAX && esc[col] >= INT32_MIN && esc[col] <= INT32_MAX;
            float want = float(int32_t(fine[col])) * (1.0f / 131072.0f);
            if (flags & 1u) want += float(int32_t(esc[col])) * 0.125f;
            if (flags & 2u) fold_ok = fold_ok && std::isnan(fold[col]);
            else            fold_ok = fold_ok && std::memcmp(&want, &fold[col], 4u) == 0;
        }
        std::printf("  %-46s schedules %s, words %s, fold %s (flags %u, col 0 -> %.6g)\n", c.name,
                    sched_same ? "identical" : "DIFFER", words_ok ? "= host" : "!= host", fold_ok ? "= host" : "!= host",
                    flags, double(fold[0]));
        EXPECT(sched_same && words_ok && fold_ok, "Q14.17 unit case '%s'", c.name);
    }
    cudaFree(q.row); cudaFree(q.vals); cudaFree(q.perm); cudaFree(q.out);
}

void q_clear(float* slab, uint32_t rows, cudaStream_t st) {
    CK(cudaMemset2DAsync(slab, MOE_DEC_Q_ROW_WORDS * 4u, 0, QW * 4u, rows, st));
}

std::vector<int32_t> q_read(const float* slab, uint32_t rows, cudaStream_t st) {
    std::vector<int32_t> h(size_t(rows) * QW);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy2D(h.data(), QW * 4u, slab, MOE_DEC_Q_ROW_WORDS * 4u, QW * 4u, rows, cudaMemcpyDeviceToHost));
    return h;
}

// Same rows, same picks, other CTA schedules: Down grids of 14 / 42 / 98 / 182 CTAs, the group table permuted (and
// its B tables with it), and the groups split over two Down launches. The accumulator words must not change.
void q_schedule_suite(const Bufs& b, const MoeDecodeWht* w, std::mt19937& rng) {
    ActiveExpertGroup* g2 = nullptr; uint32_t* btab2 = nullptr; uint32_t* ng2 = nullptr;
    CK(cudaMalloc(&g2, 256u * sizeof(ActiveExpertGroup)));
    CK(cudaMalloc(&btab2, BTAB_BYTES));
    CK(cudaMalloc(&ng2, 8u));
    std::vector<uint32_t> all(E);
    for (uint32_t e = 0; e < E; e++) all[e] = e;
    std::vector<uint32_t> ids; std::vector<float> g;
    make_routing(rng, all, ids, g);
    for (uint32_t M : {6u, 16u}) {
        upload_routing(b, ids, g, M);
        launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, nullptr, M, b.st, w, b.x);
        launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, 256u, b.btab, b.st, w, MoeLayout::Full, b.partials, M);
        launch_moe_tp6_k1p5_down_quadob(b.btab, b.blob, b.groups, b.ng, 256u, b.out, b.st, b.partials, nullptr, M,
                                        b.ids, true, w);
        CK(cudaGetLastError());
        const std::vector<int32_t> ref = q_read(b.partials, M, b.st);
        uint32_t ng = 0u;
        CK(cudaMemcpy(&ng, b.ng, 4u, cudaMemcpyDeviceToHost));
        uint32_t n_ok = 0u, n_run = 0u;
        auto check = [&](const char* what) {
            const bool same = (q_read(b.partials, M, b.st) == ref);
            n_ok += same ? 1u : 0u; n_run++;
            EXPECT(same, "M=%u %s: Q14.17 words differ from the reference schedule", M, what);
        };
        for (uint32_t mg : {1u, 3u, 7u, 13u}) {
            q_clear(b.partials, M, b.st);
            launch_moe_tp6_k1p5_down_quadob(b.btab, b.blob, b.groups, b.ng, mg, b.out, b.st, b.partials, nullptr, M,
                                            b.ids, true, w);
            check("grid");
        }
        std::vector<ActiveExpertGroup> hg(ng);
        std::vector<uint32_t> hb(size_t(ng) * 2048u), pb(size_t(ng) * 2048u);
        CK(cudaMemcpy(hg.data(), b.groups, ng * sizeof(ActiveExpertGroup), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b.btab, hb.size() * 4u, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> perm(ng);
        for (uint32_t i = 0; i < ng; i++) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<ActiveExpertGroup> pg(ng);
        for (uint32_t i = 0; i < ng; i++) {
            pg[i] = hg[perm[i]];
            std::memcpy(pb.data() + size_t(i) * 2048u, hb.data() + size_t(perm[i]) * 2048u, 2048u * 4u);
        }
        CK(cudaMemcpy(g2, pg.data(), ng * sizeof(ActiveExpertGroup), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(btab2, pb.data(), pb.size() * 4u, cudaMemcpyHostToDevice));
        const uint32_t half = ng / 2u, rest = ng - half;
        CK(cudaMemcpy(ng2, &ng, 4u, cudaMemcpyHostToDevice));
        q_clear(b.partials, M, b.st);
        launch_moe_tp6_k1p5_down_quadob(btab2, b.blob, g2, ng2, 256u, b.out, b.st, b.partials, nullptr, M, b.ids,
                                        true, w);
        check("permuted groups");
        CK(cudaMemcpy(ng2, &half, 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ng2 + 1, &rest, 4u, cudaMemcpyHostToDevice));
        q_clear(b.partials, M, b.st);
        launch_moe_tp6_k1p5_down_quadob(btab2, b.blob, g2, ng2, half, b.out, b.st, b.partials, nullptr, M, b.ids,
                                        true, w);
        launch_moe_tp6_k1p5_down_quadob(btab2 + size_t(half) * 2048u, b.blob, g2 + half, ng2 + 1, rest, b.out, b.st,
                                        b.partials, nullptr, M, b.ids, true, w);
        check("two launches");
        std::printf("  M=%-2u %u groups: %u / %u schedules leave identical Q14.17 words (grids 14..192 CTAs, "
                    "permuted groups, split launch)\n", M, ng, n_ok, n_run);
    }
    cudaFree(g2); cudaFree(btab2); cudaFree(ng2);
}

struct QErr { double rel_max = 0.0, rel_elem = 0.0, max_addend = 0.0; };

// Q14.17 against the FP32 form (default build arithmetic) for the same rows: max|diff| / max|ref|, the largest
// element-wise relative error over elements with |ref| >= 1e-2 * max|ref|, and the largest |addend| (read from
// the FP32 partials).
QErr q_vs_f32(const Bufs& b, const MoeDecodeWht* w, uint32_t M) {
    QErr r;
    const uint32_t mg = M * K;
    std::vector<float> o[2];
    for (int f = 0; f < 2; f++) {
        launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, nullptr, M, b.st, w, b.x);
        launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, mg, b.btab, b.st, w, MoeLayout::Full, b.partials, M);
        if (f == 0) {
            launch_moe_tp6_k1p5_down_quadob_f32ref(b.btab, b.blob, b.groups, b.ng, mg, b.out, b.st, b.partials, nullptr,
                                                   M, b.ids, w, MoeLayout::Full, false);
            CK(cudaStreamSynchronize(b.st));
            std::vector<float> part(size_t(M) * K * W);
            CK(cudaMemcpy(part.data(), b.partials, part.size() * 4u, cudaMemcpyDeviceToHost));
            for (float v : part) r.max_addend = std::max(r.max_addend, double(std::fabs(v)));
        } else {
            launch_moe_tp6_k1p5_down_quadob(b.btab, b.blob, b.groups, b.ng, mg, b.out, b.st, b.partials, nullptr, M,
                                            b.ids, false, w);
        }
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(b.st));
        o[f].resize(size_t(M) * W);
        CK(cudaMemcpy(o[f].data(), b.out, o[f].size() * 4u, cudaMemcpyDeviceToHost));
    }
    bool fin = false;
    r.rel_max = rel_err(o[0], o[1], &fin);
    double mr = 0.0;
    for (float v : o[0]) mr = std::max(mr, double(std::fabs(v)));
    for (size_t i = 0; i < o[0].size(); i++) {
        if (std::fabs(o[0][i]) >= 1e-2 * mr) {
            r.rel_elem = std::max(r.rel_elem, std::fabs(double(o[1][i]) - double(o[0][i])) / std::fabs(double(o[0][i])));
        }
    }
    EXPECT(fin, "Q14.17 vs FP32 form: non-finite output");
    return r;
}

void q_error_report(const Bufs& b, const MoeDecodeWht* w, const char* tag, std::mt19937& rng) {
    std::vector<uint32_t> all(E);
    for (uint32_t e = 0; e < E; e++) all[e] = e;
    std::vector<uint32_t> ids; std::vector<float> g;
    make_routing(rng, all, ids, g);
    for (uint32_t m = 0; m < KIMI_MAX_DECODE_M; m++) {  // normalized gates, as the router writes them
        float s = 0.0f;
        for (uint32_t k = 0; k < K; k++) s += g[m * K + k];
        for (uint32_t k = 0; k < K; k++) g[m * K + k] /= s;
    }
    for (uint32_t M : {1u, 6u, 16u}) {
        upload_routing(b, ids, g, M);
        const QErr e = q_vs_f32(b, w, M);
        std::printf("  %-12s M=%-2u Q14.17 vs FP32: max|diff|/max|ref| %.3e, max element rel %.3e (|ref| >= 1%% "
                    "of max), max |addend| %.4g\n", tag, M, e.rel_max, e.rel_elem, e.max_addend);
        EXPECT(e.rel_max <= TOL, "%s M=%u: Q14.17 differs from FP32 by %.3e", tag, M, e.rel_max);
    }
}

// Down (+ fold) timing, FP32 form against Q14.17, with routing rotated over all experts (L2-cold weights).
// Narrow M: factored FC1 + Post-WHT Down as the decode graphs; wide M: the engine's wide path (baseline forms).
void q_timing_suite(const Bufs& b, const WideBufs& wb, const MoeDecodeWht* w) {
    constexpr uint32_t ROT = 16u, ITERS = 120u, WARM = 6u;
    std::mt19937 rng(5150u);
    std::vector<uint32_t> all(E);
    for (uint32_t e = 0; e < E; e++) all[e] = e;
    std::vector<std::vector<uint32_t>> ids(ROT);
    std::vector<float> g;
    for (uint32_t r = 0; r < ROT; r++) {
        std::vector<uint32_t> a, b2; std::vector<float> ga;
        for (uint32_t part = 0; part < WR / KIMI_MAX_DECODE_M; part++) {
            make_routing(rng, all, a, ga);
            b2.insert(b2.end(), a.begin(), a.end());
        }
        ids[r] = b2;
    }
    g.assign(size_t(WR) * K, 1.0f / 16.0f);
    CK(cudaMemcpy(wb.gates, g.data(), g.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.gates, g.data(), size_t(KIMI_MAX_DECODE_M) * K * 4u, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::printf("  %-4s %-24s %-24s %s\n", "M", "FP32: Down / Down+reduce", "Q14.17: Down / Down+reduce",
                "delta Down / Down+reduce (us)");
    for (uint32_t M : {1u, 6u, 12u, 16u, 48u, 64u}) {
        const bool wide = M > KIMI_MAX_DECODE_M;
        const uint32_t mg = M * K;
        const uint32_t* bt = wide ? wb.btab : b.btab;
        const ActiveExpertGroup* gr = wide ? wb.groups : b.groups;
        const uint32_t* ngp = wide ? wb.ng : b.ng;
        float* out = wide ? wb.out : b.out;
        float* part = wide ? wb.partials : b.partials;
        const uint32_t* idp = wide ? wb.ids : b.ids;
        const MoeDecodeWht* wd = wide ? nullptr : w;
        // Dispatch + FC1 (which also clears the Q14.17 words) before every timed Down.
        auto prep = [&](uint32_t it) {
            if (wide) {
                CK(cudaMemcpyAsync(wb.ids, ids[it % ROT].data(), size_t(M) * K * 4u, cudaMemcpyHostToDevice, b.st));
                launch_moe_group_dispatch_wide(wb.ids, wb.gates, wb.groups, wb.ng, M, b.st);
                launch_moe_tp6_k1p5_fc1_fused(wb.x, b.blob, wb.groups, wb.ng, mg, wb.btab, b.st, nullptr,
                                              MoeLayout::Full, wb.partials, M);
            } else {
                CK(cudaMemcpyAsync(b.ids, ids[it % ROT].data(), size_t(M) * K * 4u, cudaMemcpyHostToDevice, b.st));
                launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, nullptr, M, b.st, w, b.x);
                launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, mg, b.btab, b.st, w, MoeLayout::Full,
                                              b.partials, M);
            }
        };
        auto down = [&](int form, bool skip) {
            if (form == 0) {
                launch_moe_tp6_k1p5_down_quadob_f32ref(bt, b.blob, gr, ngp, mg, out, b.st, part, nullptr, M, idp, wd,
                                                       MoeLayout::Full, skip);
            } else {
                launch_moe_tp6_k1p5_down_quadob(bt, b.blob, gr, ngp, mg, out, b.st, part, nullptr, M, idp, skip, wd);
            }
        };
        std::vector<float> t[2][2];
        for (uint32_t it = 0; it < ITERS + WARM; it++) {
            for (int q = 0; q < 2; q++) {
                const int form = (it & 1u) ? 1 - q : q;
                for (int with_reduce = 0; with_reduce < 2; with_reduce++) {
                    prep(it);
                    CK(cudaEventRecord(e0, b.st));
                    down(form, with_reduce == 0);
                    CK(cudaEventRecord(e1, b.st));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0.0f;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    if (it >= WARM) t[form][with_reduce].push_back(1000.0f * ms);
                }
            }
        }
        float med[2][2];
        for (int f = 0; f < 2; f++) {
            for (int k = 0; k < 2; k++) {
                std::sort(t[f][k].begin(), t[f][k].end());
                med[f][k] = t[f][k][ITERS / 2u];
            }
        }
        std::printf("  %-4u %9.1f / %-12.1f %9.1f / %-12.1f %+7.1f / %+7.1f\n", M, med[0][0], med[0][1], med[1][0],
                    med[1][1], med[1][0] - med[0][0], med[1][1] - med[0][1]);
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
}
#endif  // KIMI_MOE_DOWN_Q1417

// ---- Section 9: the routed c_ms stage on an in-process six-rank mesh (kimi_comm_v5_sim_*) ----
// Every rank runs the MoE of the same rows into its own partials slab, then the six ranks run the fused routed c_ms
// (fold, rank-order FP32 sum, routed RMSNorm, MXFP8 quant) in the engine's pieces. Timed from one start event to the
// last rank's end event, median of ITERS; the collective only reads the slab, so it repeats on the same data. The
// fold is the build's (FP32 top-16 fold, or the Q14.17 read with KIMI_MOE_DOWN_Q1417=1): compare two builds.
constexpr uint32_t kRanks = 6u;
struct CmsBufs {
    CommV5SimMesh* mesh = nullptr;
    cudaStream_t st[kRanks] = {};
    float* part[kRanks] = {};
    uint8_t* q[kRanks] = {};
    uint8_t* s[kRanks] = {};
    float* sum[kRanks] = {};
    __nv_bfloat16* norm = nullptr;
    cudaStream_t s0 = nullptr;
};

bool cms_ok(const CmsBufs& c, const char* what) {
    bool ok = true;
    for (uint32_t r = 0; r < kRanks; r++) {
        const CommV5Status st = kimi_comm_v5_sim_get_error(c.mesh, r);
        if (st != COMM_V5_OK) { std::fprintf(stderr, "  %s: rank %u comm status %d\n", what, r, int(st)); ok = false; }
    }
    return ok;
}

void cms_new_mesh(CmsBufs& c) {
    for (uint32_t r = 0; r < kRanks; r++) CK(cudaStreamSynchronize(c.st[r]));
    if (c.mesh) kimi_comm_v5_sim_destroy(c.mesh);
    c.mesh = nullptr;
    const CommV5Status st = kimi_comm_v5_sim_create(kRanks, 256u * 1024u, 0u, COMM_V5_DEFAULT_SINGLE_RAIL, &c.mesh);
    EXPECT(st == COMM_V5_OK && c.mesh != nullptr, "kimi_comm_v5_sim_create failed: %d", int(st));
}

// One rank's MoE for the step's rows into `slab` (no reduce): the decode graph form up to 16 rows, the engine's wide
// path above.
void cms_rank_moe(const Bufs& b, const WideBufs& wb, const MoeDecodeWht* w, uint32_t M, float* slab) {
    if (M <= KIMI_MAX_DECODE_M) {
        launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, nullptr, M, b.st, w, b.x);
        launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, M * K, b.btab, b.st, w, MoeLayout::Full, slab, M);
        launch_moe_tp6_k1p5_down_quadob(b.btab, b.blob, b.groups, b.ng, M * K, b.out, b.st, slab, nullptr, M, b.ids,
                                        true, w);
    } else {
        launch_moe_group_dispatch_wide(wb.ids, wb.gates, wb.groups, wb.ng, M, b.st);
        launch_moe_tp6_k1p5_fc1_fused(wb.x, b.blob, wb.groups, wb.ng, M * K, wb.btab, b.st, nullptr, MoeLayout::Full,
                                      slab, M);
        launch_moe_tp6_k1p5_down_quadob(wb.btab, b.blob, wb.groups, wb.ng, M * K, wb.out, b.st, slab, nullptr, M,
                                        wb.ids, true, nullptr);
    }
    CK(cudaGetLastError());
}

void cms_suite(const Bufs& b, const WideBufs& wb, const MoeDecodeWht* w) {
    constexpr uint32_t ITERS = 60u, WARM = 5u;
    CmsBufs c;
    CK(cudaDeviceSynchronize());
    CK(cudaStreamCreateWithFlags(&c.s0, cudaStreamNonBlocking));
    for (uint32_t r = 0; r < kRanks; r++) {
        CK(cudaStreamCreateWithFlags(&c.st[r], cudaStreamNonBlocking));
        CK(cudaMalloc(&c.part[r], size_t(WR) * K * W * 4u));
        CK(cudaMalloc(&c.q[r], size_t(WR) * W));
        CK(cudaMalloc(&c.s[r], size_t(WR) * (W / 32u)));
        CK(cudaMalloc(&c.sum[r], size_t(KIMI_MAX_DECODE_M) * W * 4u));
    }
    {
        std::vector<uint16_t> nw(W);
        std::mt19937 rng(11u);
        std::uniform_real_distribution<float> u(0.5f, 1.5f);
        for (auto& v : nw) v = f2bf(u(rng));
        CK(cudaMalloc(&c.norm, W * 2u));
        CK(cudaMemcpy(c.norm, nw.data(), W * 2u, cudaMemcpyHostToDevice));
    }
    cms_new_mesh(c);
    std::mt19937 rng(31337u);
    std::vector<uint32_t> all(E);
    for (uint32_t e = 0; e < E; e++) all[e] = e;
    std::vector<uint32_t> ids, part_ids; std::vector<float> g, part_g;
    for (uint32_t i = 0; i < WR / KIMI_MAX_DECODE_M; i++) {
        make_routing(rng, all, part_ids, part_g);
        ids.insert(ids.end(), part_ids.begin(), part_ids.end());
        g.insert(g.end(), part_g.begin(), part_g.end());
    }
    for (uint32_t m = 0; m < WR; m++) {
        float s = 0.0f;
        for (uint32_t k = 0; k < K; k++) s += g[m * K + k];
        for (uint32_t k = 0; k < K; k++) g[m * K + k] /= s;
    }
    CK(cudaMemcpy(wb.ids, ids.data(), size_t(WR) * K * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(wb.gates, g.data(), size_t(WR) * K * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.ids, ids.data(), size_t(KIMI_MAX_DECODE_M) * K * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.gates, g.data(), size_t(KIMI_MAX_DECODE_M) * K * 4u, cudaMemcpyHostToDevice));
    cudaEvent_t ev0, ev1[kRanks];
    CK(cudaEventCreate(&ev0));
    for (auto& e : ev1) CK(cudaEventCreate(&e));
    std::printf("  build fold: %s\n", KIMI_MOE_DOWN_Q1417 ? "Q14.17 (one read per column)" : "FP32 top-16 fold");
    std::printf("  %-4s %-7s %14s %s\n", "M", "pieces", "c_ms stage us", "ranks agree");
    for (uint32_t M : {1u, 6u, 12u, 16u, 48u, 64u}) {
        const bool wide = M > KIMI_MAX_DECODE_M;
        const uint32_t* mask = wide ? nullptr : moe_dec_postwht_mask(w);
        const uint32_t* d_ids = wide ? wb.ids : b.ids;
        for (uint32_t r = 0; r < kRanks; r++) cms_rank_moe(b, wb, w, M, c.part[r]);
        CK(cudaStreamSynchronize(b.st));
        const uint32_t pieces = (M + COMM_V5_MS_ROUTED_SLOT_ROWS - 1u) / COMM_V5_MS_ROUTED_SLOT_ROWS;
        const uint32_t step = (M + pieces - 1u) / pieces;
        std::vector<float> t;
        bool ok = true;
        for (uint32_t it = 0; it < ITERS + WARM && ok; it++) {
            CK(cudaEventRecord(ev0, c.s0));
            for (uint32_t r = 0; r < kRanks; r++) CK(cudaStreamWaitEvent(c.st[r], ev0, 0));
            for (uint32_t off = 0; off < M; off += step) {
                const uint32_t rows = std::min(step, M - off);
                for (uint32_t r = 0; r < kRanks; r++) {
                    CommV5DevMem mem = kimi_comm_v5_sim_dev_mem(c.mesh, r);
                    kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(
                        &mem, c.part[r] + size_t(off) * K * W, d_ids + size_t(off) * K, mask, c.norm,
                        c.q[r] + size_t(off) * W, c.s[r] + size_t(off) * (W / 32u), rows, nullptr,
                        COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, c.st[r]);
                }
            }
            float worst = 0.0f;
            for (uint32_t r = 0; r < kRanks; r++) {
                CK(cudaEventRecord(ev1[r], c.st[r]));
                CK(cudaEventSynchronize(ev1[r]));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1[r]));
                worst = std::max(worst, ms);
            }
            ok = cms_ok(c, "c_ms");
            if (it >= WARM) t.push_back(1000.0f * worst);
        }
        bool agree = ok;
        if (ok) {
            std::vector<uint8_t> q0(size_t(M) * W), qr(size_t(M) * W);
            CK(cudaMemcpy(q0.data(), c.q[0], q0.size(), cudaMemcpyDeviceToHost));
            for (uint32_t r = 1; r < kRanks; r++) {
                CK(cudaMemcpy(qr.data(), c.q[r], qr.size(), cudaMemcpyDeviceToHost));
                agree = agree && qr == q0;
            }
        } else {
            cms_new_mesh(c);
        }
        EXPECT(ok && agree, "c_ms M=%u: comm error or ranks disagree", M);
        std::sort(t.begin(), t.end());
        std::printf("  %-4u %-7u %14.1f %s\n", M, pieces, t.empty() ? 0.0f : t[t.size() / 2u],
                    agree ? "yes" : "NO");
    }
    // --turbo BF16-wire c_ms reads the same slab: its FP32 sum must be the rank-order sum of the six BF16-rounded
    // local folds (all ranks hold identical slabs here), with the local fold taken from the build's top-16 reduce.
    for (uint32_t M : {6u, 16u}) {
        const uint32_t* mask = moe_dec_postwht_mask(w);
        for (uint32_t r = 0; r < kRanks; r++) cms_rank_moe(b, wb, w, M, c.part[r]);
        launch_moe_group_dispatch(b.ids, b.gates, b.groups, b.ng, nullptr, M, b.st, w, b.x);
        launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, M * K, b.btab, b.st, w, MoeLayout::Full, b.partials, M);
        launch_moe_tp6_k1p5_down_quadob(b.btab, b.blob, b.groups, b.ng, M * K, b.out, b.st, b.partials, nullptr, M,
                                        b.ids, false, w);
        CK(cudaStreamSynchronize(b.st));
        std::vector<float> fold(size_t(M) * W);
        CK(cudaMemcpy(fold.data(), b.out, fold.size() * 4u, cudaMemcpyDeviceToHost));
        for (uint32_t r = 0; r < kRanks; r++) {
            CommV5DevMem mem = kimi_comm_v5_sim_dev_mem(c.mesh, r);
            kimi_comm_v5_ar_bf16w_routed_norm_quant_fused(&mem, c.part[r], b.ids, mask, nullptr, c.norm, c.q[r], c.s[r],
                                                          c.sum[r], M, nullptr, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u,
                                                          c.st[r]);
        }
        for (uint32_t r = 0; r < kRanks; r++) CK(cudaStreamSynchronize(c.st[r]));
        bool ok = cms_ok(c, "bf16w c_ms");
        uint32_t bad = 0u;
        if (ok) {
            std::vector<float> got(size_t(M) * W);
            for (uint32_t r = 0; r < kRanks; r++) {
                CK(cudaMemcpy(got.data(), c.sum[r], got.size() * 4u, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < got.size(); i++) {
                    const uint32_t hb = uint32_t(f2bf(fold[i])) << 16u;
                    float bv; std::memcpy(&bv, &hb, 4u);
                    float want = 0.0f;
                    for (uint32_t k = 0; k < kRanks; k++) want = want + bv;
                    bad += (std::memcmp(&want, &got[i], 4u) != 0) ? 1u : 0u;
                }
            }
        } else {
            cms_new_mesh(c);
        }
        std::printf("  --turbo BF16-wire c_ms M=%-2u: %s, %u / %zu sums differ from the BF16 rank-order sum of the "
                    "local fold\n", M, ok ? "ok" : "COMM ERROR", bad, size_t(kRanks) * M * W);
        EXPECT(ok && bad == 0u, "bf16w c_ms M=%u", M);
    }
    CK(cudaEventDestroy(ev0));
    for (auto& e : ev1) CK(cudaEventDestroy(e));
    for (uint32_t r = 0; r < kRanks; r++) {
        cudaFree(c.part[r]); cudaFree(c.q[r]); cudaFree(c.s[r]); cudaFree(c.sum[r]);
        cudaStreamDestroy(c.st[r]);
    }
    cudaFree(c.norm);
    cudaStreamDestroy(c.s0);
    if (c.mesh) kimi_comm_v5_sim_destroy(c.mesh);
}

// ---- Section 6: real pack_v6 file (manifest mirror; kimi_pack_v6.h cannot share a TU with kimi_fast.h macros) ----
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

void real_pack_suite(const char* path, const Bufs& b, std::mt19937& rng, std::vector<std::string>& fc1_lines) {
    const int fd = ::open(path, O_RDONLY);
    EXPECT(fd >= 0, "cannot open %s", path);
    if (fd < 0) return;
    PkHeader h{};
    EXPECT(pread_full(fd, &h, sizeof(h), 0u) && h.magic == 0x36564B50494D494Bull, "bad pack_v6 header");
    const uint64_t want = uint64_t(h.num_sections) * sizeof(PkSection) + uint64_t(h.num_layers) * sizeof(PkLayer) +
                          uint64_t(h.num_tensors) * sizeof(PkTensor);
    EXPECT(h.manifest_bytes == want && h.expert_stride_bytes == KIMI_EXPERT_STRIDE_BYTES && (h.flags & 2u) == 0u,
           "unexpected manifest/stride/flags (stride=%u flags=0x%x)", h.expert_stride_bytes, h.flags);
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
    std::vector<uint32_t> all(E);
    for (uint32_t e = 0; e < E; e++) all[e] = e;
    std::vector<uint32_t> ids; std::vector<float> g;
    make_routing(rng, all, ids, g);
    uint32_t n = 0u, n_in = 0u, n_out = 0u, n_par = 0u;
    double worst = 0.0, bound_max = 0.0;
    uint32_t bound_layer = 0u;
#if KIMI_MOE_DOWN_Q1417
    std::mt19937 qrng(1417u);
#endif
    for (uint32_t l = 0u; l < KIMI_NUM_LAYERS; l++) {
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
        n++; n_in += tab.n_in_ok; n_out += tab.n_out_ok;
        const double bound = down_addend_bound(stage + OFF_SC, KIMI_EXPERT_STRIDE_BYTES);
        if (bound > bound_max) { bound_max = bound; bound_layer = l; }
        if (tab.n_in_ok != 1u || tab.n_out_ok != 1u) std::printf("  layer %2u: in_ok=%u out_ok=%u\n", l, tab.n_in_ok, tab.n_out_ok);
        if (tab.get(0u) != nullptr && (l == 1u || l % 23u == 0u || l == 92u)) {
            for (uint32_t M : {1u, 6u, 16u}) {
                upload_routing(b, ids, g, M);
                bool fin = false;
                const double r = rel_err(run_get(b, nullptr, M, std::min<uint32_t>(256u, M * K), false),
                                         run_get(b, tab.get(0u), M, std::min<uint32_t>(256u, M * K), false), &fin);
                std::printf("  real layer %2u M=%-2u max|diff|/max|ref| = %.3e\n", l, M, r);
                EXPECT(fin && r <= TOL, "real layer %u M=%u rel %.3e", l, M, r);
                worst = std::max(worst, r);
                n_par++;
            }
            char tag[16];
            std::snprintf(tag, sizeof(tag), "L%02u", l);
            std::printf("  real layer %2u static bound on one Down addend: %.4g (Post-WHT), %.4g (baseline)\n", l,
                        bound, bound * std::sqrt(128.0));
            fc1_digest_suite(b, tab.get(0u), tag, fc1_lines);
#if KIMI_MOE_DOWN_Q1417
            q_error_report(b, tab.get(0u), tag, qrng);
#endif
        }
    }
    std::printf("  largest static addend bound over all layers: %.4g (Post-WHT), %.4g (baseline), layer %u; the "
                "Q14.17 lane takes |v| <= 1023, the escape lane |v| <= 1.68e7\n", bound_max,
                bound_max * std::sqrt(128.0), bound_layer);
    std::printf("  %s: %u MoE layers, Pre-WHT verified %u/%u, Post-WHT verified %u/%u, parity runs %u (worst %.3e)\n",
                path, n, n_in, n, n_out, n, n_par, worst);
    EXPECT(n > 0u, "no MoE layers found");
    CK(cudaFreeHost(stage));
    ::close(fd);
}

#if KIMI_C1_SHORT_UNFUSED
constexpr uint32_t scales_per_row = W / 32u;
constexpr uint32_t short_rows = 12u;
constexpr uint32_t routed_slot = COMM_V5_SLOT_MOE_SHARED_AR;

struct RoutedRank {
    CommV5DevMem mem;
    cudaStream_t stream;
    float *partials, *fold, *sum;
    uint32_t *ids, *signs;
    uint8_t* output;
};

void init_routed_rank(RoutedRank& b, CommV5SimMesh* mesh, unsigned rank) {
    b.mem = kimi_comm_v5_sim_dev_mem(mesh, rank);
    CK(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking));
    std::mt19937 rng(1857u + rank);
    std::vector<uint32_t> ids(short_rows * K), signs(scales_per_row);
    std::vector<float> partials(ids.size() * W);
    for (auto& mask : signs) mask = rng();
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = (i % 7 == 0) ? E : rng() % E;
        for (unsigned c = 0; c < W; ++c) {
            partials[i * W + c] = ids[i] == E ? std::numeric_limits<float>::quiet_NaN() :
                std::ldexp(float(int(rng() % 65536u) - 32768), -int(5u + rng() % 22u));
        }
    }
#if KIMI_MOE_DOWN_Q1417
    // Q14.17 builds: each row's slab holds the Down accumulators (fine lanes, escape lanes and per-block flags), which
    // the fused collective and the standalone fold both read with moe_dec_q1417_fold; the other words stay poison.
    for (uint32_t row = 0; row < short_rows; ++row) {
        float* base = partials.data() + size_t(row) * K * W;
        for (unsigned c = 0; c < W; ++c) {
            const int32_t fine = int32_t(rng() % (1u << 22)) - (1 << 21);
            const int32_t esc  = (rng() % 4u == 0u) ? int32_t(rng() % 129u) - 64 : 0;
            std::memcpy(base + c, &fine, sizeof(fine));
            std::memcpy(base + MOE_DEC_Q_ESC_OFF + c, &esc, sizeof(esc));
        }
        for (unsigned blk = 0; blk < W / 128u; ++blk) {
            const uint32_t flag = rng() % 2u;
            std::memcpy(base + MOE_DEC_Q_FLAG_OFF + blk, &flag, sizeof(flag));
        }
    }
#endif
    CK(cudaMalloc(&b.partials, partials.size() * sizeof(float)));
    CK(cudaMalloc(&b.fold, short_rows * W * sizeof(float)));
    CK(cudaMalloc(&b.sum, short_rows * W * sizeof(float)));
    CK(cudaMalloc(&b.ids, ids.size() * sizeof(uint32_t)));
    CK(cudaMalloc(&b.signs, signs.size() * sizeof(uint32_t)));
    CK(cudaMalloc(&b.output, short_rows * (W + scales_per_row)));
    CK(cudaMemcpy(b.partials, partials.data(), partials.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.ids, ids.data(), ids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.signs, signs.data(), signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

enum class FoldMode { fused, unfused, mixed };

struct RoutedCase {
    RoutedRank (&ranks)[6];
    CommV5SimMesh* mesh;
    const __nv_bfloat16* norm;
    KimiStepState* state;

    cudaGraphExec_t graphs[6][2]{};

    RoutedPartials inputs(const RoutedRank& b, uint32_t rows, const MoeDecodeWht* wht, bool explicit_rows) const {
        return {b.mem, b.partials, b.ids, wht, b.fold, b.sum, norm, b.output, b.output + rows * W,
                explicit_rows ? nullptr : state, rows, b.stream};
    }

    cudaGraph_t capture(const RoutedRank& b, uint32_t rows, bool wht, bool reference,
                        bool short_decode, bool turbo = false, bool explicit_rows = false) const {
        MoeDecodeWht layer{};
        layer.sign_out_mask = wht ? b.signs : nullptr;
        // The fold only tests magnitude-table presence; its input is already Down partials.
        layer.mags = reinterpret_cast<const __half*>(b.fold);
        auto routed = inputs(b, rows, &layer, explicit_rows);
        const auto* active = routed.state ? &routed.state->active_rows : nullptr;
        CK(cudaStreamBeginCapture(b.stream, cudaStreamCaptureModeThreadLocal));
        if (!reference) {
            routed.launch(short_decode, turbo, nullptr, 0u);
        } else if (turbo) {
            kimi_comm_v5_ar_bf16w_routed_norm_quant_fused(&b.mem, b.partials, b.ids, layer.sign_out_mask,
                nullptr, norm, b.output, routed.scales, nullptr, rows, active, routed_slot, nullptr, 0, b.stream);
        } else {
            kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(&b.mem, b.partials, b.ids, layer.sign_out_mask,
                norm, b.output, routed.scales, rows, active, routed_slot, nullptr, 0, b.stream);
        }
        cudaGraph_t graph;
        CK(cudaStreamEndCapture(b.stream, &graph));
        return graph;
    }

    // Identify the actual fused kernel in a captured graph, including the BF16-wire variant.
    static void* single_kernel(cudaGraph_t graph) {
        size_t count = 0;
        CK(cudaGraphGetNodes(graph, nullptr, &count));
        if (count != 1) return nullptr;
        cudaGraphNode_t node;
        CK(cudaGraphGetNodes(graph, &node, &count));
        cudaKernelNodeParams params{};
        CK(cudaGraphKernelNodeGetParams(node, &params));
        return params.func;
    }

    void check_selection() const {
        struct Case { uint32_t seqs, committed, rows; bool prefill, turbo; unsigned launches; };
        for (Case c : {Case{1, 0, 4, true, false, 1}, Case{1, 2032, 1, false, false, 3},
                       Case{1, 2036, 12, false, false, 3}, Case{1, 2037, 12, false, false, 1},
                       Case{1, 2042, 6, false, true, 1}, Case{2, 4, 6, false, false, 1}}) {
            const bool select = short_decode_shape(c.seqs, c.prefill, c.rows, c.committed);
            cudaGraph_t graph = capture(ranks[0], c.rows, true, false, select, c.turbo);
            size_t count = 0;
            CK(cudaGraphGetNodes(graph, nullptr, &count));
            EXPECT(count == c.launches, "unexpected routed launch count");
            if (c.launches == 1) {
                cudaGraph_t ref = capture(ranks[0], c.rows, true, true, false, c.turbo);
                EXPECT(single_kernel(ref) && single_kernel(ref) == single_kernel(graph), "wrong fused wire kernel");
                CK(cudaGraphDestroy(ref));
            }
            CK(cudaGraphDestroy(graph));
        }
    }

    void capture_pair(uint32_t rows, uint32_t active, bool wht, bool explicit_rows) {
        for (unsigned r = 0; r < 6; ++r) {
            for (unsigned variant = 0; variant < 2; ++variant) {
                // Capture at the inclusive context boundary with the serving launch bucket.
                auto graph = capture(ranks[r], rows, wht, variant == 0,
                                     short_decode_shape(1u, false, active, KIMI_IDX_KEEP - active), false, explicit_rows);
                size_t count = 0;
                CK(cudaGraphGetNodes(graph, nullptr, &count));
                EXPECT(count == (variant == 0 ? 1u : 3u), "unexpected routed launch count");
                CK(cudaGraphInstantiate(&graphs[r][variant], graph, nullptr, nullptr, 0));
                CK(cudaGraphDestroy(graph));
            }
        }
    }

    static uint64_t slot_sequence(const CommV5DevMem& mem) {
        if (!mem.credit_fast || !mem.gpu_ctl) return mem.ctl->decode_slot_seq[routed_slot];
        uint64_t seq;
        CK(cudaMemcpy(&seq, &mem.gpu_ctl->decode_slot_seq[routed_slot], sizeof(seq), cudaMemcpyDeviceToHost));
        return seq;
    }

    static uint8_t* wire_bank(const CommV5DevMem& mem, uint64_t seq) {
        return mem.decode_send + (COMM_V5_DECODE_SLOTS + routed_slot * COMM_V5_DECODE_PARITIES +
                                  (seq & 1u)) * COMM_V5_DECODE_SLOT_BYTES;
    }

    double run(FoldMode mode) {
        auto start = std::chrono::steady_clock::now();
        for (unsigned r = 0; r < 6; ++r) {
            const bool unfused = mode == FoldMode::unfused || (mode == FoldMode::mixed && r % 2 == 1);
            CK(cudaGraphLaunch(graphs[r][unfused], ranks[r].stream));
        }
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        for (unsigned r = 0; r < 6; ++r) {
            if (kimi_comm_v5_sim_get_error(mesh, r) != COMM_V5_OK) {
                std::fprintf(stderr, "routed collective failed on rank %u\n", r);
                std::exit(2);
            }
        }
        return us;
    }

    void check(uint32_t rows, uint32_t active, bool wht, bool explicit_rows = false) {
        const size_t out_bytes = rows * (W + scales_per_row);
        const size_t wire_bytes = rows * W * sizeof(float);
        std::vector<uint8_t> reference[6];
        size_t bad = 0;
        CK(cudaMemcpy(&state->active_rows, &active, sizeof(active), cudaMemcpyHostToDevice));
        capture_pair(rows, active, wht, explicit_rows);
        for (FoldMode mode : {FoldMode::fused, FoldMode::unfused, FoldMode::mixed}) {
            uint64_t next[6];
            for (unsigned r = 0; r < 6; ++r) {
                const auto& b = ranks[r];
                next[r] = slot_sequence(b.mem) + 1;
                EXPECT(next[r] == next[0], "routed slot sequences diverged");
                auto* bank = wire_bank(b.mem, next[r]);
                if (mode == FoldMode::fused) {
                    CK(cudaMemset(bank, 0x7f, wire_bytes));
                } else {
                    std::vector<uint8_t> poison(reference[r].begin() + out_bytes, reference[r].end());
                    for (auto& byte : poison) byte ^= 0xffu;
                    CK(cudaMemcpy(bank, poison.data(), wire_bytes, cudaMemcpyHostToDevice));
                }
                CK(cudaMemset(b.output, 0xa5, out_bytes));
                CK(cudaMemset(b.fold, 0xff, wire_bytes));
            }
            CK(cudaDeviceSynchronize());
            run(mode);
            for (unsigned r = 0; r < 6; ++r) {
                const auto& b = ranks[r];
                std::vector<uint8_t> bytes(out_bytes + wire_bytes);
                CK(cudaMemcpy(bytes.data(), b.output, out_bytes, cudaMemcpyDeviceToHost));
                EXPECT(slot_sequence(b.mem) == next[r], "routed slot did not advance exactly once");
                CK(cudaMemcpy(bytes.data() + out_bytes, wire_bank(b.mem, next[r]),
                              wire_bytes, cudaMemcpyDeviceToHost));
                if (mode == FoldMode::fused) {
                    reference[r] = bytes;
                    for (size_t i = 0; i < out_bytes; ++i) bad += bytes[i] != reference[0][i];
                    for (size_t i = active * W; i < rows * W; ++i) bad += bytes[i] != 0xa5;
                    for (size_t i = rows * W + active * scales_per_row; i < out_bytes; ++i) bad += bytes[i] != 0xa5;
                    for (size_t i = out_bytes + active * W * sizeof(float); i < bytes.size(); ++i) bad += bytes[i] != 0;
                } else {
                    for (size_t i = 0; i < bytes.size(); ++i) bad += bytes[i] != reference[r][i];
                }
            }
        }
        std::vector<double> fused, unfused;
        for (int i = 0; i < 18; ++i) {
            double f = run(FoldMode::fused);
            double u = run(FoldMode::unfused);
            if (i >= 3) { fused.push_back(f); unfused.push_back(u); }
        }
        std::sort(fused.begin(), fused.end());
        std::sort(unfused.begin(), unfused.end());
        std::printf("rows=%u active=%u post_wht=%d explicit_rows=%d mismatches=%zu fused_us=%.2f unfused_us=%.2f\n",
                    rows, active, int(wht), int(explicit_rows), bad, fused[7], unfused[7]);
        EXPECT(bad == 0, "short routed parity failed");
        for (auto& pair : graphs) {
            for (auto exec : pair) CK(cudaGraphExecDestroy(exec));
        }
    }
};

int test_short_unfused() {
    CommV5SimMesh* mesh = nullptr;
    if (kimi_comm_v5_sim_create(6, 256u * 1024u, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) != COMM_V5_OK) {
        std::fprintf(stderr, "cannot create six-rank SimMesh\n");
        return 2;
    }
    RoutedRank ranks[6]{};
    int device, sms;
    CK(cudaGetDevice(&device));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    for (unsigned r = 0; r < 6; ++r) {
        init_routed_rank(ranks[r], mesh, r);
        // The fused kernel admits two waiting CTAs per SM (six 16-CTA grids on GB10).
        ranks[r].mem.max_wait_ctas = std::min(16, std::max(1, 2 * sms / 6));
    }
    std::vector<__nv_bfloat16> weights(W);
    for (unsigned c = 0; c < W; ++c) weights[c] = __float2bfloat16_rn(0.7f + 0.008f * float(c % 101u));
    __nv_bfloat16* norm;
    KimiStepState* state;
    CK(cudaMalloc(&norm, W * sizeof(*norm)));
    CK(cudaMalloc(&state, sizeof(*state)));
    CK(cudaMemcpy(norm, weights.data(), W * sizeof(*norm), cudaMemcpyHostToDevice));
    RoutedCase bench{ranks, mesh, norm, state};
    bench.check_selection();
    for (bool wht : {false, true}) {
        for (uint32_t m = 1; m <= short_rows; ++m) bench.check(m, m, wht, true);
        bench.check(1u, 1u, wht);
        uint32_t first = 1u;
        for (uint32_t rows : {4u, 6u, 8u, 10u, 12u}) {
            for (uint32_t active = rows == 8u ? 1u : first; active <= rows; ++active) bench.check(rows, active, wht);
            first = rows + 1;
        }
    }
    for (auto& b : ranks) {
        CK(cudaFree(b.partials)); CK(cudaFree(b.ids)); CK(cudaFree(b.signs));
        CK(cudaFree(b.fold)); CK(cudaFree(b.sum)); CK(cudaFree(b.output));
        CK(cudaStreamDestroy(b.stream));
    }
    CK(cudaFree(norm)); CK(cudaFree(state));
    kimi_comm_v5_sim_destroy(mesh);
    return g_fail != 0;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--short-unfused") == 0) {
#if KIMI_C1_SHORT_UNFUSED
        return test_short_unfused();
#else
        std::puts("[SKIP] short routed parity (KIMI_C1_SHORT_UNFUSED=0)");
        return 77;
#endif
    }
    const char* pack_path = nullptr;
    const char* dump_path = nullptr;
    const char* check_path = nullptr;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--fc1-dump") == 0 && i + 1 < argc) dump_path = argv[++i];
        else if (std::strcmp(argv[i], "--fc1-check") == 0 && i + 1 < argc) check_path = argv[++i];
        else pack_path = argv[i];
    }
    std::printf("=== Decode MoE sign factoring parity (Pre-WHT FC1 + Post-WHT Down + compact magnitudes) ===\n");
    std::printf("build: KIMI_MOE_FC1_DBUF=%d KIMI_MOE_DOWN_Q1417=%d\n", KIMI_MOE_FC1_DBUF_BUILD, KIMI_MOE_DOWN_Q1417);
    std::mt19937 rng(20261208u);
    Bufs b;
    CK(cudaStreamCreateWithFlags(&b.st, cudaStreamNonBlocking));
    CK(cudaMalloc(&b.blob, size_t(E) * KIMI_EXPERT_STRIDE_BYTES));
    CK(cudaMalloc(&b.x, size_t(KIMI_MAX_DECODE_M) * W * 2u));
    CK(cudaMalloc(&b.ids, size_t(KIMI_MAX_DECODE_M) * K * 4u));
    CK(cudaMalloc(&b.gates, size_t(KIMI_MAX_DECODE_M) * K * 4u));
    CK(cudaMalloc(&b.groups, 256u * sizeof(ActiveExpertGroup)));
    CK(cudaMalloc(&b.ng, 256u));
    CK(cudaMalloc(&b.btab, 256u * 4u * 512u * 4u));
    CK(cudaMalloc(&b.partials, size_t(KIMI_MAX_DECODE_M) * K * W * 4u));
    CK(cudaMalloc(&b.out, size_t(KIMI_MAX_DECODE_M) * W * 4u));
    CK(cudaMalloc(&b.state, sizeof(KimiStepState)));
    CK(cudaMemset(b.state, 0, sizeof(KimiStepState)));

    const Layer L = make_layer(rng);
    fill_codes_kernel<<<1024, 256>>>(b.blob);
    CK(cudaGetLastError());
    CK(cudaMemcpy2D(b.blob + OFF_SC, KIMI_EXPERT_STRIDE_BYTES, L.sc.data(), KIMI_EXPERT_SCALES_BYTES,
                    KIMI_EXPERT_SCALES_BYTES, E, cudaMemcpyHostToDevice));
    {
        std::vector<uint16_t> hx(size_t(KIMI_MAX_DECODE_M) * W);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : hx) { const float f = nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }
        CK(cudaMemcpy(b.x, hx.data(), hx.size() * 2u, cudaMemcpyHostToDevice));
    }
    CK(cudaDeviceSynchronize());

    std::printf("[1] build + magnitude table\n");
    MoeDecodeWhtTable t;
    const uint8_t* blobs[1] = {b.blob};
    EXPECT(t.build(blobs, 1u, true, true, b.st), "build failed");
    std::printf("  in_ok=%u out_ok=%u n_moe=%u bytes=%zu\n", t.n_in_ok, t.n_out_ok, t.n_moe, t.bytes);
    const MoeDecodeWht* w = t.get(0u);
    EXPECT(w && w->sign_in_mask && w->sign_out_mask && t.n_in_ok == 1u && t.n_out_ok == 1u, "intact layer must verify");
    if (w == nullptr) { std::fprintf(stderr, "cannot continue\n"); return 1; }
    check_mags(L, w);

    std::printf("[2,3] parity vs baseline (tol %.0e)\n", TOL);
    parity_suite(b, L, w, rng);
    std::printf("[4] fail-closed verification\n");
    fail_closed_suite(b, L, *w, rng);
    std::printf("[5] timing, one layer: dispatch + FC1 + Down + reduce (x92 layers per decode step)\n");
    timing_suite(b, w, rng);

    std::vector<std::string> fc1_lines;
    std::printf("[7] FC1 B tables (digests for --fc1-dump / --fc1-check across builds) and FC1 timing\n");
    fc1_digest_suite(b, w, "synthetic", fc1_lines);
    std::printf("  %zu digests (synthetic layer)\n", fc1_lines.size());
    fc1_timing_suite(b, w);
    WideBufs wb;
    wide_alloc(wb);
#if KIMI_MOE_DOWN_Q1417
    {
        std::mt19937 qrng(1417u);
        std::printf("[8a] Q14.17 accumulator semantics (fine / escape lanes, clamp, non-finite, two schedules)\n");
        q_unit_suite();
        std::printf("[8b] CTA schedule and launch-split invariance (real Down kernel)\n");
        q_schedule_suite(b, w, qrng);
        std::printf("[8d] Q14.17 vs FP32 form (synthetic layer); static addend bound %.4g\n",
                    down_addend_bound(reinterpret_cast<const uint8_t*>(L.sc.data()), size_t(NSC) * 2u));
        q_error_report(b, w, "synthetic", qrng);
        std::printf("[8e] Down and Down + top-16 reduce timing, FP32 form vs Q14.17 (L2-cold weights)\n");
        q_timing_suite(b, wb, w);
    }
#endif
    {
        std::mt19937 wrng(8080u);
        std::printf("[8c] row position and step width invariance (%s Down)\n",
                    KIMI_MOE_DOWN_Q1417 ? "Q14.17" : "FP32 partials");
        q_width_suite(b, wb, w, wrng);
    }
    std::printf("[9] routed c_ms on an in-process six-rank mesh\n");
    cms_suite(b, wb, w);
    wide_free(wb);

    if (pack_path) {
        std::printf("[6] real pack_v6 layers\n");
        real_pack_suite(pack_path, b, rng, fc1_lines);
    }
    fc1_digest_io(fc1_lines, dump_path, check_path);

    t.release();
    cudaFree(b.blob); cudaFree(b.x); cudaFree(b.ids); cudaFree(b.gates); cudaFree(b.groups); cudaFree(b.ng);
    cudaFree(b.btab); cudaFree(b.partials); cudaFree(b.out); cudaFree(b.state);
    cudaStreamDestroy(b.st);
    std::printf("%s (%d failure(s))\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
    return g_fail ? 1 : 0;
}
