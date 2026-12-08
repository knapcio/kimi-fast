// bench/probe_turbo_w6a8_layout.cu — GB10 silicon probe of the E2M3 (FP6) B-operand register layout of
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0
//
// Nothing here is guessed: every candidate encoding of an E2M3 code inside the two 32-bit B registers is driven
// with single-element impulses and must reproduce the exact host value at the predicted (k, n) output before the
// W6A8 kernels (src/kernels_turbo_w6a8.cu) rely on it.
//
// Phases (exit code 1 on any FAIL):
//   1. Encoding discovery: E2M3 1.0 placed in one byte of b0/b1 of one lane, for each candidate container
//      (6-bit code in bits [5:0], in bits [7:2], or 6-bit codes packed contiguously in the low 24 bits).
//      A is a 0/1 selector matrix (A[m][k] = 1 iff k == m + 16*half), so the single non-zero D element names (k, n).
//   2. Exhaustive impulses for the winning container: all 64 codes x 32 lanes x 8 B elements, with D compared
//      bit-exactly against the host E2M3 value (max_abs_err must be 0).
//   3. Padding bits [7:6] set to 1 on top of each code: reports whether the hardware ignores them.
//   4. Scale plumbing: per-row A scales and per-column B scales (the lane convention of the W4A8 kernels).
//   5. Dense random fragments (E4M3 x E2M3, bounded exponents so every fp32 partial sum is exact) vs host.
//   6. Control: the already verified E2M1 path (code in bits [5:2]) through the same harness.
//   7. FP32 accumulation semantics: D = C + dot must equal turbo_mma_acc_ref bit for bit (6 operand regimes,
//      one at UE8M0 95 + 95).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "kimi_turbo_w6a8.cuh"

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));      \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

// One warp-wide MMA per test case. Per lane: a[4], b[2], sfa, sfb in; d[4] out.
struct Case {
    uint32_t a[32][4];
    uint32_t b[32][2];
    uint32_t sfa[32];
    uint32_t sfb[32];
    float    c[32][4];  // accumulator input C (zero unless a phase sets it)
};

template <int KIND>  // 0 = e4m3 x e2m3, 1 = e4m3 x e2m1
__global__ void probe_kernel(const Case* __restrict__ cases, float* __restrict__ out, uint32_t n)
{
    const uint32_t c = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    if (c >= n) return;
    const Case& cs = cases[c];
    float d[4] = {cs.c[lane][0], cs.c[lane][1], cs.c[lane][2], cs.c[lane][3]};
    const uint32_t a0 = cs.a[lane][0], a1 = cs.a[lane][1], a2 = cs.a[lane][2], a3 = cs.a[lane][3];
    const uint32_t b0 = cs.b[lane][0], b1 = cs.b[lane][1];
    const uint32_t sfa = cs.sfa[lane], sfb = cs.sfb[lane];
    if (KIND == 0) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(sfa), "h"(uint16_t(0)), "h"(uint16_t(0)),
              "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(sfa), "h"(uint16_t(0)), "h"(uint16_t(0)),
              "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
    }
    float* o = out + (size_t(c) * 32u + lane) * 4u;
    o[0] = d[0]; o[1] = d[1]; o[2] = d[2]; o[3] = d[3];
}

int g_fail = 0;
void check(bool ok, const char* what, const char* detail) {
    std::printf("  [%s] %s %s\n", ok ? "PASS" : "FAIL", what, detail);
    if (!ok) g_fail++;
}

// Value of an E2M3 code (s e1 e0 m2 m1 m0, bias 1): subnormal m/8, normal (1 + m/8) * 2^(e-1).
double e2m3_val(uint32_t code) {
    const uint32_t e = (code >> 3u) & 3u, m = code & 7u;
    const double mag = (e == 0u) ? m / 8.0 : (1.0 + m / 8.0) * std::ldexp(1.0, int(e) - 1);
    return (code & 0x20u) ? -mag : mag;
}
double e2m1_val(uint32_t code) {
    static const double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return (code & 8u) ? -v[code & 7u] : v[code & 7u];
}
double e4m3_val(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const double mag = (e == 0) ? m * std::ldexp(1.0, -9) : (8 + m) * std::ldexp(1.0, e - 10);
    return (b & 0x80) ? -mag : mag;
}

// Standard m16n8k32 fragment ownership (8-bit containers): lane = 4*g + t.
//   A: a0 (row g, k 4t+i), a1 (row g+8, k 4t+i), a2 (row g, k 16+4t+i), a3 (row g+8, k 16+4t+i)
//   B: b0 (col g, k 4t+i), b1 (col g, k 16+4t+i)
//   D: d0 (row g, col 2t), d1 (row g, col 2t+1), d2 (row g+8, col 2t), d3 (row g+8, col 2t+1)
void set_a(Case& c, uint32_t m, uint32_t k, uint8_t v) {
    const uint32_t g = m & 7u, hi = m >> 3u, t = (k & 15u) >> 2u, i = k & 3u, kh = k >> 4u;
    const uint32_t reg = hi + 2u * kh;
    c.a[4u * g + t][reg] = (c.a[4u * g + t][reg] & ~(0xFFu << (8u * i))) | (uint32_t(v) << (8u * i));
}
double get_d(const float* o, uint32_t m, uint32_t n) {
    const uint32_t g = m & 7u, hi = m >> 3u, t = n >> 1u, j = n & 1u;
    return double(o[(4u * g + t) * 4u + 2u * hi + j]);
}

std::vector<float> run(const std::vector<Case>& cs, int kind) {
    Case* d_c = nullptr;
    float* d_o = nullptr;
    CK(cudaMalloc(&d_c, cs.size() * sizeof(Case)));
    CK(cudaMalloc(&d_o, cs.size() * 32u * 4u * sizeof(float)));
    CK(cudaMemcpy(d_c, cs.data(), cs.size() * sizeof(Case), cudaMemcpyHostToDevice));
    const uint32_t n = uint32_t(cs.size());
    const uint32_t blocks = (n + 3u) / 4u;
    if (kind == 0) probe_kernel<0><<<blocks, 128>>>(d_c, d_o, n);
    else           probe_kernel<1><<<blocks, 128>>>(d_c, d_o, n);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> o(cs.size() * 32u * 4u);
    CK(cudaMemcpy(o.data(), d_o, o.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_c);
    cudaFree(d_o);
    return o;
}

Case blank(uint32_t sfa = 127u, uint32_t sfb = 127u) {
    Case c;
    std::memset(&c, 0, sizeof(c));
    for (int l = 0; l < 32; l++) { c.sfa[l] = sfa; c.sfb[l] = sfb; }
    return c;
}

// Selector A for half h: A[m][k] = 1.0 (E4M3 0x38) iff k == m + 16*h.
void selector_a(Case& c, uint32_t h) {
    for (uint32_t m = 0; m < 16u; m++) set_a(c, m, m + 16u * h, 0x38u);
}

// Candidate placements of 6-bit code `code` as B element e (0..7) of a lane (e < 4 -> b0 byte e, else b1).
enum Enc { kLow6 = 0, kHigh6 = 1, kPacked24 = 2, kNumEnc = 3 };
const char* enc_name(int e) {
    return e == kLow6 ? "one code per byte, bits [5:0]"
         : e == kHigh6 ? "one code per byte, bits [7:2]"
                       : "contiguous 6-bit codes in the low 24 bits";
}
void place(uint32_t (&b)[2], int enc, uint32_t e, uint32_t code) {
    const uint32_t r = e >> 2u, i = e & 3u;
    if (enc == kLow6)       b[r] |= (code & 63u) << (8u * i);
    else if (enc == kHigh6) b[r] |= (code & 63u) << (8u * i + 2u);
    else                    b[r] |= (code & 63u) << (6u * i);
}

// Locates every non-zero D element; returns the count and the last (m, n, value).
int scan(const float* o, uint32_t& m_out, uint32_t& n_out, double& v_out) {
    int nz = 0;
    for (uint32_t m = 0; m < 16u; m++)
        for (uint32_t n = 0; n < 8u; n++) {
            const double v = get_d(o, m, n);
            if (v != 0.0) { nz++; m_out = m; n_out = n; v_out = v; }
        }
    return nz;
}

// Phase 1: which container puts E2M3 1.0 (code 0x08) at the predicted (k = 4t + i + 16*(e >= 4), n = g)?
int discover() {
    std::printf("[1] encoding discovery (E2M3 1.0 = code 0x08, A = 0/1 selector, both K halves)\n");
    int winner = -1;
    for (int enc = 0; enc < kNumEnc; enc++) {
        std::vector<Case> cs;
        for (uint32_t lane = 0; lane < 32u; lane++)
            for (uint32_t e = 0; e < 8u; e++)
                for (uint32_t h = 0; h < 2u; h++) {
                    Case c = blank();
                    selector_a(c, h);
                    place(c.b[lane], enc, e, 0x08u);
                    cs.push_back(c);
                }
        const std::vector<float> o = run(cs, 0);
        int ok = 0, total = 0;
        for (uint32_t lane = 0, ci = 0; lane < 32u; lane++)
            for (uint32_t e = 0; e < 8u; e++) {
                const uint32_t g = lane >> 2u, t = lane & 3u;
                const uint32_t k = 4u * t + (e & 3u) + 16u * (e >> 2u);
                int hits = 0;
                bool exact = true;
                for (uint32_t h = 0; h < 2u; h++, ci++) {
                    uint32_t m = 0, n = 0;
                    double v = 0;
                    const int nz = scan(&o[size_t(ci) * 128u], m, n, v);
                    const bool expect_here = (k >> 4u) == h;
                    if (expect_here) {
                        hits += (nz == 1 && m == (k & 15u) && n == g && v == 1.0) ? 1 : 0;
                        exact = exact && nz == 1;
                    } else {
                        exact = exact && nz == 0;
                    }
                }
                total++;
                ok += (hits == 1 && exact) ? 1 : 0;
            }
        char det[160];
        std::snprintf(det, sizeof(det), "%-44s %3d / %d impulses land exactly at (k, n) with value 1.0",
                      enc_name(enc), ok, total);
        std::printf("    %s\n", det);
        if (ok == total && winner < 0) winner = enc;
    }
    char det[128];
    std::snprintf(det, sizeof(det), "-> %s", winner >= 0 ? enc_name(winner) : "no candidate matched");
    check(winner >= 0, "E2M3 B-operand container identified", det);
    return winner;
}

// Phase 2 + 3: all 64 codes at all 256 positions; then the same with padding bits [7:6] = 1.
void exhaustive(int enc, bool pad) {
    std::printf("[%d] %s\n", pad ? 3 : 2,
                pad ? "padding bits [7:6] = 1 on every impulse (are they ignored?)"
                    : "exhaustive impulses: 64 codes x 32 lanes x 8 B elements, bit-exact");
    std::vector<Case> cs;
    std::vector<uint32_t> meta;  // lane << 16 | e << 8 | code
    for (uint32_t lane = 0; lane < 32u; lane++)
        for (uint32_t e = 0; e < 8u; e++)
            for (uint32_t code = 0; code < 64u; code++) {
                Case c = blank(127u, 127u + (code % 5u) - 2u);  // also exercise the B scale: 2^-2 .. 2^2
                selector_a(c, e >> 2u);
                place(c.b[lane], enc, e, code);
                if (pad) c.b[lane][e >> 2u] |= 0xC0u << (8u * (e & 3u));
                cs.push_back(c);
                meta.push_back((lane << 16u) | (e << 8u) | code);
            }
    const std::vector<float> o = run(cs, 0);
    double max_err = 0.0;
    int bad = 0;
    for (size_t ci = 0; ci < cs.size(); ci++) {
        const uint32_t lane = meta[ci] >> 16u, e = (meta[ci] >> 8u) & 255u, code = meta[ci] & 255u;
        const uint32_t g = lane >> 2u, t = lane & 3u;
        const uint32_t k = 4u * t + (e & 3u) + 16u * (e >> 2u);
        const double sc = std::ldexp(1.0, int(code % 5u) - 2);
        for (uint32_t m = 0; m < 16u; m++)
            for (uint32_t n = 0; n < 8u; n++) {
                const double want = (m == (k & 15u) && n == g) ? e2m3_val(code) * sc : 0.0;
                const double got = get_d(&o[ci * 128u], m, n);
                const double err = std::fabs(got - want);
                if (err > max_err) max_err = err;
                if (got != want) bad++;
            }
    }
    char det[160];
    std::snprintf(det, sizeof(det), "%zu cases, %d mismatching D elements, max_abs_err = %.9g", cs.size(), bad, max_err);
    check(pad ? true : (bad == 0 && max_err == 0.0), pad ? "padding probe (informational)" : "exhaustive E2M3 impulses",
          det);
    if (pad) std::printf("    -> padding bits [7:6] are %s by the hardware\n", bad == 0 ? "IGNORED" : "NOT ignored");
}

// Phase 4: per-row A scales and per-column B scales with the W4A8 lane convention:
//   sfa of lane l = scale of row (l odd ? g + 8 : g); sfb of lane l = scale of column g.
void scales(int enc) {
    std::printf("[4] scale plumbing: per-row UE8M0 A scales, per-column UE8M0 B scales\n");
    std::vector<Case> cs;
    uint32_t rs[16], cscl[8];
    for (uint32_t m = 0; m < 16u; m++) rs[m] = 120u + (m * 5u) % 15u;
    for (uint32_t n = 0; n < 8u; n++) cscl[n] = 122u + (n * 3u) % 11u;
    for (uint32_t h = 0; h < 2u; h++) {
        Case c = blank();
        for (uint32_t m = 0; m < 16u; m++)
            for (uint32_t k = 0; k < 32u; k++) set_a(c, m, k, 0x38u);  // A = 1
        for (uint32_t l = 0; l < 32u; l++) {
            const uint32_t g = l >> 2u;
            c.sfa[l] = rs[(l & 1u) ? g + 8u : g];
            c.sfb[l] = cscl[g];
            for (uint32_t e = 0; e < 8u; e++) place(c.b[l], enc, e, (h == 0u) ? 0x08u : ((l * 8u + e) % 64u));
        }
        cs.push_back(c);
    }
    const std::vector<float> o = run(cs, 0);
    int bad = 0;
    double max_err = 0.0;
    for (uint32_t h = 0; h < 2u; h++)
        for (uint32_t m = 0; m < 16u; m++)
            for (uint32_t n = 0; n < 8u; n++) {
                double s = 0.0;
                for (uint32_t k = 0; k < 32u; k++) {
                    const uint32_t t = (k & 15u) >> 2u, e = (k & 3u) + 4u * (k >> 4u), l = 4u * n + t;
                    s += (h == 0u) ? 1.0 : e2m3_val((l * 8u + e) % 64u);
                }
                const double want = s * std::ldexp(1.0, int(rs[m]) - 127) * std::ldexp(1.0, int(cscl[n]) - 127);
                const double got = get_d(&o[size_t(h) * 128u], m, n);
                max_err = std::max(max_err, std::fabs(got - want));
                bad += (got != want) ? 1 : 0;
            }
    char det[128];
    std::snprintf(det, sizeof(det), "%d mismatches, max_abs_err = %.9g", bad, max_err);
    check(bad == 0, "row/column scale mapping", det);
}

// Phase 5 (kind 0) / 6 (kind 1): dense random fragments. E4M3 exponent fields 6..9 and small UE8M0 spreads keep
// every product and fp32 partial sum exactly representable, so the hardware result must equal the exact sum.
void dense_random(int enc, int kind) {
    std::printf("[%d] dense random fragments, %s (exact-sum regime)\n", kind == 0 ? 5 : 6,
                kind == 0 ? "E4M3 x E2M3" : "control: E4M3 x E2M1, code in bits [5:2]");
    uint64_t s = 0x1234567ull + uint64_t(kind);
    auto rnd = [&]() { s = s * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(s >> 33); };
    std::vector<Case> cs(512);
    std::vector<double> want(cs.size() * 128u);
    for (size_t ci = 0; ci < cs.size(); ci++) {
        Case& c = cs[ci];
        c = blank();
        uint8_t A[16][32];
        uint32_t B[32][8];
        uint32_t rs[16], cscl[8];
        for (uint32_t m = 0; m < 16u; m++) rs[m] = 125u + rnd() % 5u;
        for (uint32_t n = 0; n < 8u; n++) cscl[n] = 125u + rnd() % 5u;
        for (uint32_t m = 0; m < 16u; m++)
            for (uint32_t k = 0; k < 32u; k++) {
                A[m][k] = uint8_t(((rnd() & 1u) << 7) | ((6u + rnd() % 4u) << 3) | (rnd() & 7u));
                set_a(c, m, k, A[m][k]);
            }
        for (uint32_t n = 0; n < 8u; n++)
            for (uint32_t k = 0; k < 32u; k++) B[k][n] = (kind == 0) ? (rnd() & 63u) : (rnd() & 15u);
        for (uint32_t l = 0; l < 32u; l++) {
            const uint32_t g = l >> 2u, t = l & 3u;
            c.sfa[l] = rs[(l & 1u) ? g + 8u : g];
            c.sfb[l] = cscl[g];
            for (uint32_t e = 0; e < 8u; e++) {
                const uint32_t k = 4u * t + (e & 3u) + 16u * (e >> 2u);
                if (kind == 0) place(c.b[l], enc, e, B[k][g]);
                else           c.b[l][e >> 2u] |= B[k][g] << (8u * (e & 3u) + 2u);
            }
        }
        for (uint32_t m = 0; m < 16u; m++)
            for (uint32_t n = 0; n < 8u; n++) {
                double acc = 0.0;
                for (uint32_t k = 0; k < 32u; k++)
                    acc += e4m3_val(A[m][k]) * (kind == 0 ? e2m3_val(B[k][n]) : e2m1_val(B[k][n]));
                want[ci * 128u + m * 8u + n] =
                    acc * std::ldexp(1.0, int(rs[m]) - 127) * std::ldexp(1.0, int(cscl[n]) - 127);
            }
    }
    const std::vector<float> o = run(cs, kind);
    int bad = 0;
    double max_err = 0.0;
    for (size_t ci = 0; ci < cs.size(); ci++)
        for (uint32_t m = 0; m < 16u; m++)
            for (uint32_t n = 0; n < 8u; n++) {
                const double w = want[ci * 128u + m * 8u + n];
                const double got = get_d(&o[ci * 128u], m, n);
                max_err = std::max(max_err, std::fabs(got - w));
                bad += (double(float(w)) != got) ? 1 : 0;
            }
    char det[160];
    std::snprintf(det, sizeof(det), "%zu fragments x 128 outputs, %d mismatches, max_abs_err = %.9g",
                  cs.size(), bad, max_err);
    check(bad == 0, kind == 0 ? "dense E4M3 x E2M3 == exact host sum" : "control E4M3 x E2M1 == exact host sum",
          det);
}

// ---------------------------------------------------------------------------------------------
// Phase 7: fp32 accumulation semantics of D = C + sum_k A*B, the basis of the bit-exact host FP32 reference.
// The hardware does not round C + exact dot once: it aligns every term to the largest format exponent bound
// (non-zero products) or leading bit of C, truncates toward zero at 2^(E - 25) and rounds the sum toward zero
// (turbo_mma_acc_ref). Six operand regimes, the last at tiny scales (UE8M0 95 + 95, products near 2^-64, C = 0: the
// reference's zero C term must not be shifted); any mismatch fails.
// ---------------------------------------------------------------------------------------------
void accum_semantics() {
    std::printf("[7] fp32 accumulation semantics vs turbo_mma_acc_ref (random C, full-range E4M3, 6 regimes)\n");
    uint64_t s = 0xC0FFEEull;
    auto rnd = [&]() { s = s * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(s >> 33); };
    constexpr int kModes = 6;
    const char* regime[kModes] = {"dense, C = 0", "dense, random C", "1 product + C", "2 products, C = 0",
                                  "~4 products + C", "UE8M0 95+95, C = 0"};
    size_t total_bad = 0, total_out = 0;
    for (int mode = 0; mode < kModes; mode++) {
        const size_t NC = 1024;
        std::vector<Case> cs(NC);
        std::vector<uint8_t> A(NC * 512u), B(NC * 256u);
        std::vector<uint32_t> RS(NC * 16u), CS(NC * 8u);
        for (size_t ci = 0; ci < NC; ci++) {
            Case& c = cs[ci];
            c = blank();
            for (uint32_t m = 0; m < 16u; m++) RS[ci * 16u + m] = (mode == 5) ? 95u : 120u + rnd() % 15u;
            for (uint32_t n = 0; n < 8u; n++) CS[ci * 8u + n] = (mode == 5) ? 95u : 120u + rnd() % 15u;
            for (uint32_t m = 0; m < 16u; m++)
                for (uint32_t k = 0; k < 32u; k++) {
                    uint8_t b = uint8_t(rnd() & 0xFFu);
                    if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;  // no NaN
                    A[ci * 512u + m * 32u + k] = b;
                    set_a(c, m, k, b);
                }
            for (uint32_t n = 0; n < 8u; n++) {
                const uint32_t k1 = rnd() % 32u, k2 = rnd() % 32u;
                for (uint32_t k = 0; k < 32u; k++) {
                    uint32_t v = rnd() & 63u;
                    if ((mode == 2 && k != k1) || (mode == 3 && k != k1 && k != k2) || (mode == 4 && rnd() % 8u))
                        v = 0u;
                    B[ci * 256u + k * 8u + n] = uint8_t(v);
                }
            }
            for (uint32_t l = 0; l < 32u; l++) {
                const uint32_t g = l >> 2u, t = l & 3u;
                c.sfa[l] = RS[ci * 16u + ((l & 1u) ? g + 8u : g)];
                c.sfb[l] = CS[ci * 8u + g];
                for (uint32_t e = 0; e < 8u; e++)
                    place(c.b[l], kLow6, e, B[ci * 256u + (4u * t + (e & 3u) + 16u * (e >> 2u)) * 8u + g]);
            }
            for (uint32_t m = 0; m < 16u; m++)
                for (uint32_t n = 0; n < 8u; n++) {
                    float cf = 0.0f;
                    if (mode == 1 || mode == 2 || mode == 4) {
                        const double mag = std::ldexp(1.0 + (rnd() & 0xFFFFFFu) / 16777216.0,
                                                      int(RS[ci * 16u + m] + CS[ci * 8u + n]) - 254 + int(rnd() % 24u) - 8);
                        cf = float((rnd() & 1u) ? -mag : mag);
                    }
                    c.c[4u * (m & 7u) + (n >> 1u)][2u * (m >> 3u) + (n & 1u)] = cf;
                }
        }
        const std::vector<float> o = run(cs, 0);
        size_t bad = 0, bad_rne = 0;
        for (size_t ci = 0; ci < NC; ci++)
            for (uint32_t m = 0; m < 16u; m++)
                for (uint32_t n = 0; n < 8u; n++) {
                    int32_t p[32], pe[32];
                    double exact = 0.0;
                    const int32_t ss = int32_t(RS[ci * 16u + m] + CS[ci * 8u + n]);
                    for (uint32_t k = 0; k < 32u; k++) {
                        const uint8_t a = A[ci * 512u + m * 32u + k];
                        const uint32_t b = B[ci * 256u + k * 8u + n];
                        const int32_t mb = (b & 0x20u) ? -kimi::turbo_e2m3_mag8(b) : kimi::turbo_e2m3_mag8(b);
                        p[k] = kimi::turbo_e4m3_to_q9(a) * mb;
                        pe[k] = kimi::turbo_e4m3_fmt_exp(a) + kimi::turbo_e2m3_fmt_exp(b);
                        exact += std::ldexp(double(p[k]), ss - 266);
                    }
                    const float cf = cs[ci].c[4u * (m & 7u) + (n >> 1u)][2u * (m >> 3u) + (n & 1u)];
                    const float hw = float(get_d(&o[ci * 128u], m, n));
                    bad += (kimi::turbo_mma_acc_ref(cf, p, pe, ss) != hw) ? 1u : 0u;
                    bad_rne += (float(exact + double(cf)) != hw) ? 1u : 0u;  // naive "exact sum, one RNE" model
                }
        std::printf("    %-18s turbo_mma_acc_ref %6zu / %zu mismatches   (naive exact+RNE: %6zu)\n", regime[mode], bad,
                    NC * 128u, bad_rne);
        total_bad += bad;
        total_out += NC * 128u;
    }
    char det[96];
    std::snprintf(det, sizeof(det), "%zu mismatches over %zu outputs", total_bad, total_out);
    check(total_bad == 0, "fp32 accumulation == turbo_mma_acc_ref (bit-exact)", det);
}

}  // namespace

int main() {
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("probe_turbo_w6a8_layout on %s (sm_%d%d)\n", p.name, p.major, p.minor);
    const int enc = discover();
    if (enc >= 0) {
        exhaustive(enc, false);
        exhaustive(enc, true);
        scales(enc);
        dense_random(enc, 0);
    }
    dense_random(0, 1);
    accum_semantics();
    std::printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASS", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
