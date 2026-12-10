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
//      (counts verified sides) and sampled layers are checked for parity with real weights.
#include "kimi_kernels.cuh"
#include "kimi_moe_decode_wht.h"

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
#include <random>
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
    launch_moe_tp6_k1p5_fc1_fused(b.x, b.blob, b.groups, b.ng, max_groups, b.btab, b.st, w);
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

void real_pack_suite(const char* path, const Bufs& b, std::mt19937& rng) {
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
    double worst = 0.0;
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
        }
    }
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
    std::printf("=== Decode MoE sign factoring parity (Pre-WHT FC1 + Post-WHT Down + compact magnitudes) ===\n");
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
    if (argc > 1) {
        std::printf("[6] real pack_v6 layers\n");
        real_pack_suite(argv[1], b, rng);
    }

    t.release();
    cudaFree(b.blob); cudaFree(b.x); cudaFree(b.ids); cudaFree(b.gates); cudaFree(b.groups); cudaFree(b.ng);
    cudaFree(b.btab); cudaFree(b.partials); cudaFree(b.out); cudaFree(b.state);
    cudaStreamDestroy(b.st);
    std::printf("%s (%d failure(s))\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
    return g_fail ? 1 : 0;
}
