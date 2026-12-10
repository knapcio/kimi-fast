// kernels_z2b_mxfp8.cu — Lossless Z2B-MXFP8 v2 decode-to-TC GEMV and decode-to-L1 for sm_121a.
//
// kimi_z2b_mxfp8_gemv_kernel is kimi_mxfp8_gemv_q4_kernel (MT = 1, non-V7, no RDMA hook) with the
// per-lane 16 B weight load replaced by an in-register rebuild of the same 16 bytes:
//   - panel records: coalesced 8 B/lane nibbles + 4 B/lane 2-bit codes from one contiguous 384 B
//     record per panel (ld.global.L1::no_allocate + L2 evict_first), E0..E2 decoded with PRMT,
//   - one warp-contiguous 4-bit ESC stream: lanes locate their codes with a 5-ballot prefix sum of
//     their ESC count and gather them branch-free (nibble prefix sums + PRMT). The stream comes
//     from a per-warp SMEM ring (eight resident 128 B windows, two more in flight, advanced once
//     per Z2B_BATCH panels) or, when every walked range fits in 64 words, from two registers per
//     lane via __shfl_sync (no SMEM ring, no refills, no __syncwarp).
//   - KS = 8 (small N): two warps per split-K slice. The helper warp decodes the slice's second
//     half into SMEM while the owner decodes the first half and runs its MMAs, then the owner runs
//     the staged half's MMAs. Every slice keeps one MMA chain in panel order, so it stays 0-ULP.
// UE8M0 scales come from 4-bit row-base deltas (or raw bytes). The rebuilt uint4 feeds the identical
// shuffle + m16n8k32 MMA sequence, split-K slices (WK = 4) and SMEM reduction order, so outputs are
// bit-identical (0 ULP) to the raw MXFP8 kernel. Format: include/kimi_z2b_mxfp8.h.
#include "kimi_kernels.cuh"
#include "kimi_l1_gemm_fused.cuh"
#include "kimi_ptx.cuh"
#include "kimi_z2b_mxfp8_cuda.h"

#include <cstdio>
#include <cstring>

namespace kimi {

namespace {

using kimi_z2b::Z2bView;
using kimi_z2b::Z2bWords4;

constexpr uint32_t Z2B_FULL_MASK     = 0xFFFFFFFFu;
constexpr uint32_t Z2B_GEMV_MAX_SEGS = 8u;
constexpr uint32_t Z2B_RW            = kimi_z2b::Z2B_RING_WORDS;
constexpr uint32_t Z2B_WW            = kimi_z2b::Z2B_WIN_WORDS;
constexpr uint32_t Z2B_NWIN          = kimi_z2b::Z2B_RING_WINDOWS;
constexpr uint32_t Z2B_WBITS         = kimi_z2b::Z2B_WIN_BITS;
constexpr uint32_t Z2B_KU            = kimi_z2b::Z2B_BATCH;
constexpr uint32_t Z2B_PW            = kimi_z2b::Z2B_PANEL_WORDS;
constexpr uint32_t Z2B_STAGE_MAX     = 16u;  // KS = 8: 4 slices x 16 panels x 512 B = 32 KB dynamic SMEM
constexpr uint32_t Z2B_NO_SKIP       = 0xFFFFFFFFu;

static_assert(kimi_z2b::Z2B_RING_PREFETCH == 2u, "Z2bEsc<false> keeps two prefetch registers");

__device__ __forceinline__ uint2 z2b_ld_v2(const void* p, uint64_t pol) {
    uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(pol));
#else
    v = *reinterpret_cast<const uint2*>(p);
#endif
    return v;
}

__device__ __forceinline__ uint32_t z2b_ld_u32(const void* p, uint64_t pol) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(p), "l"(pol));
#else
    v = *reinterpret_cast<const uint32_t*>(p);
#endif
    return v;
}

// Escape reader over the words [b0, b1) of one walked range (a slice or a half-group).
template <bool REG>
struct Z2bEsc;

// SMEM ring: windows [win, win + NWIN) resident (window w in slot w % NWIN), windows win + NWIN and
// win + NWIN + 1 in flight in pf0 / pf1. Window loads depend only on (range, window index) and are
// predicated to the range's own words.
template <>
struct Z2bEsc<false> {
    uint32_t*       sm;
    const uint32_t* g;
    uint32_t        n;
    uint32_t        win;
    uint32_t        pf0, pf1;

    __device__ __forceinline__ uint32_t fetch(uint32_t w, uint32_t lane, uint64_t pol) const {
        const uint32_t i = w * Z2B_WW + lane;
        return (i < n) ? z2b_ld_u32(g + i, pol) : 0u;
    }

    // Issues every resident and prefetch window before the first SMEM store waits on any of them.
    __device__ __forceinline__ void begin(uint32_t* ring, const uint32_t* words, uint32_t b0, uint32_t b1,
                                          uint32_t lane, uint64_t pol) {
        sm = ring;
        g = words + b0;
        n = b1 - b0;
        win = 0u;
        uint32_t w0[Z2B_NWIN];
#pragma unroll
        for (uint32_t w = 0; w < Z2B_NWIN; w++) w0[w] = fetch(w, lane, pol);
        pf0 = fetch(Z2B_NWIN, lane, pol);
        pf1 = fetch(Z2B_NWIN + 1u, lane, pol);
#pragma unroll
        for (uint32_t w = 0; w < Z2B_NWIN; w++) sm[w * Z2B_WW + lane] = w0[w];
        __syncwarp();
    }

    __device__ __forceinline__ void bits64(uint32_t pos, uint32_t& lo, uint32_t& hi) const {
        kimi_z2b::z2b_ring_bits64(sm, pos, lo, hi);
    }

    // Warp-uniform. Retires every window wholly below bit `cur` and refills its slot.
    __device__ __forceinline__ void advance(uint32_t cur, uint32_t lane, uint64_t pol) {
        if (cur / Z2B_WBITS <= win) return;
        __syncwarp();  // every lane finished reading the batch before a slot is recycled
        do {
            sm[(win & (Z2B_NWIN - 1u)) * Z2B_WW + lane] = pf0;
            pf0 = pf1;
            pf1 = fetch(win + Z2B_NWIN + 2u, lane, pol);
            win++;
        } while (cur / Z2B_WBITS > win);
        __syncwarp();
    }
};

// Register path (range <= 64 words): word k of the range is lane k & 31 of r0 (k < 32) or r1.
// Indices wrap mod 64, so any position stays inside the two registers.
template <>
struct Z2bEsc<true> {
    uint32_t r0, r1;

    __device__ __forceinline__ void begin(uint32_t*, const uint32_t* words, uint32_t b0, uint32_t b1,
                                          uint32_t lane, uint64_t pol) {
        const uint32_t* g = words + b0;
        const uint32_t n = b1 - b0;
        r0 = (lane < n) ? z2b_ld_u32(g + lane, pol) : 0u;
        r1 = (lane + 32u < n) ? z2b_ld_u32(g + lane + 32u, pol) : 0u;
    }

    __device__ __forceinline__ void bits64(uint32_t pos, uint32_t& lo, uint32_t& hi) const {
        const uint32_t q = pos >> 5;
        uint32_t w[3];
#pragma unroll
        for (uint32_t j = 0; j < 3u; j++) {
            const uint32_t k = q + j;
            const uint32_t a = __shfl_sync(Z2B_FULL_MASK, r0, int(k & 31u));
            const uint32_t b = __shfl_sync(Z2B_FULL_MASK, r1, int(k & 31u));
            w[j] = (k & 32u) ? b : a;
        }
        lo = kimi_z2b::z2b_funnel_r(w[0], w[1], pos & 31u);
        hi = kimi_z2b::z2b_funnel_r(w[1], w[2], pos & 31u);
    }

    __device__ __forceinline__ void advance(uint32_t, uint32_t, uint64_t) {}
};

// Exclusive warp prefix sum and warp total of v <= 16 (5 bits): five independent ballots instead of
// a dependent 5-step shuffle scan.
__device__ __forceinline__ uint32_t z2b_warp_excl_count(uint32_t v, uint32_t lt_mask, uint32_t& total) {
    uint32_t ex = 0u, tot = 0u;
#pragma unroll
    for (uint32_t b = 0u; b < 5u; b++) {
        const uint32_t m = __ballot_sync(Z2B_FULL_MASK, (v >> b) & 1u);
        ex += uint32_t(__popc(m & lt_mask)) << b;
        tot += uint32_t(__popc(m)) << b;
    }
    total = tot;
    return ex;
}

// Rebuild this lane's 16 E4M3 bytes of panels p .. p + KU - 1 (those < pend); warp-collective.
// `cur` is the range bit offset of panel p's escapes; at panel pskip it jumps to skip_bits (the
// word-aligned start of the slice's second half-group). The ring advances once per batch.
template <bool REG>
__device__ __forceinline__ void z2b_decode_batch(Z2bEsc<REG>& es, uint32_t& cur, const uint2 (&x)[Z2B_KU],
                                                 const uint32_t (&cc)[Z2B_KU], uint32_t p, uint32_t pend,
                                                 uint32_t pskip, uint32_t skip_bits, uint32_t t0, uint32_t lane,
                                                 uint64_t pol, Z2bWords4 (&w)[Z2B_KU]) {
    const uint32_t lt = (1u << lane) - 1u;
    uint32_t pos[Z2B_KU];
#pragma unroll
    for (uint32_t u = 0; u < Z2B_KU; u++) {
        uint32_t tot;
        const uint32_t pre = z2b_warp_excl_count((p + u < pend) ? kimi_z2b::z2b_esc_count(cc[u]) : 0u, lt, tot);
        if (p + u == pskip) cur = skip_bits;
        pos[u] = cur + 4u * pre;
        cur += 4u * tot;
    }
#pragma unroll
    for (uint32_t u = 0; u < Z2B_KU; u++) {
        if (p + u < pend) {
            uint32_t lo, hi;
            es.bits64(pos[u], lo, hi);
            w[u] = kimi_z2b::z2b_lane_decode(x[u].x, x[u].y, cc[u], lo, hi, t0);
        }
    }
    es.advance(cur, lane, pol);
}

// Coalesced plane loads of panels p .. p + KU - 1 (zero beyond pend).
__device__ __forceinline__ void z2b_load_planes(const uint32_t* pan, uint32_t p, uint32_t pend, uint32_t lane,
                                                uint64_t pol, uint2 (&x)[Z2B_KU], uint32_t (&cc)[Z2B_KU]) {
#pragma unroll
    for (uint32_t u = 0; u < Z2B_KU; u++) {
        x[u] = make_uint2(0u, 0u);
        cc[u] = 0u;
        if (p + u < pend) {
            const uint32_t* rec = pan + size_t(p + u) * Z2B_PW;
            x[u] = z2b_ld_v2(rec + 2u * lane, pol);
            cc[u] = z2b_ld_u32(rec + kimi_z2b::Z2B_P1_WORD + lane, pol);
        }
    }
}

// Per-lane MMA operands of one output row tile: activation rows, activation scales, weight scales.
struct Z2bMma {
    const uint8_t* arow0;
    const uint8_t* arow1;
    const uint8_t* srowa;
    const uint8_t* srow;
    uint32_t       sbase;
    uint32_t       t;
    bool           live0, live1, slive, sc4;
    // Multi-tile (17..64 explicit rows) only: rows g / g + 8 of tile i are 16 * i + g / + 8.
    const uint8_t* xq0;    // xq + off (row 0)
    const uint8_t* xs0;    // xs
    uint32_t       K, KB, g, M;

    // Identical operand loads, shuffle and m16n8k32 pair as kimi_mxfp8_gemv_q4_kernel for panel p.
    __device__ __forceinline__ void panel(float (&c)[4], const Z2bWords4& w, uint32_t p) const {
        const uint32_t kb0 = 2u * p;
        const uint32_t kb1 = kb0 + 1u;
        const uint2 a0_0 = live0 ? __ldg(reinterpret_cast<const uint2*>(arow0 + kb0 * 32u)) : make_uint2(0u, 0u);
        const uint2 a0_1 = live0 ? __ldg(reinterpret_cast<const uint2*>(arow0 + kb1 * 32u)) : make_uint2(0u, 0u);
        const uint2 a1_0 = live1 ? __ldg(reinterpret_cast<const uint2*>(arow1 + kb0 * 32u)) : make_uint2(0u, 0u);
        const uint2 a1_1 = live1 ? __ldg(reinterpret_cast<const uint2*>(arow1 + kb1 * 32u)) : make_uint2(0u, 0u);
        const uint32_t sfap = slive ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srowa + kb0))) : 0x7F7Fu;
        const uint32_t sfa0 = sfap & 0xFFu;
        const uint32_t sfa1 = sfap >> 8u;
        uint32_t sfb0, sfb1;
        if (sc4) {
            const uint32_t d = __ldg(srow + p);
            sfb0 = sbase + (d & 15u);
            sfb1 = sbase + (d >> 4u);
        } else {
            const uint32_t sfbp = uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srow + kb0)));
            sfb0 = sfbp & 0xFFu;
            sfb1 = sfbp >> 8u;
        }
        const bool lo = (t < 2u);
        const uint32_t s0 = lo ? w.z : w.x;
        const uint32_t s1 = lo ? w.w : w.y;
        const uint32_t q0 = __shfl_xor_sync(Z2B_FULL_MASK, s0, 2);
        const uint32_t q1 = __shfl_xor_sync(Z2B_FULL_MASK, s1, 2);
        mma_mxfp8_m16n8k32(c, a0_0.x, a1_0.x, a0_0.y, a1_0.y, lo ? w.x : q0, lo ? w.y : q1, sfa0, sfb0);
        mma_mxfp8_m16n8k32(c, a0_1.x, a1_1.x, a0_1.y, a1_1.y, lo ? q0 : w.z, lo ? q1 : w.w, sfa1, sfb1);
    }

    // T activation tiles of 16 rows share one decoded weight fragment and its scales; every tile runs the
    // exact operand loads and m16n8k32 pair of the single-tile panel() on its own rows (0 ULP per row).
    template <int T>
    __device__ __forceinline__ void panel(float (&c)[T][4], const Z2bWords4& w, uint32_t p) const {
        const uint32_t kb0 = 2u * p;
        const uint32_t kb1 = kb0 + 1u;
        uint32_t sfb0, sfb1;
        if (sc4) {
            const uint32_t d = __ldg(srow + p);
            sfb0 = sbase + (d & 15u);
            sfb1 = sbase + (d >> 4u);
        } else {
            const uint32_t sfbp = uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srow + kb0)));
            sfb0 = sfbp & 0xFFu;
            sfb1 = sfbp >> 8u;
        }
        const bool lo = (t < 2u);
        const uint32_t s0 = lo ? w.z : w.x;
        const uint32_t s1 = lo ? w.w : w.y;
        const uint32_t q0 = __shfl_xor_sync(Z2B_FULL_MASK, s0, 2);
        const uint32_t q1 = __shfl_xor_sync(Z2B_FULL_MASK, s1, 2);
        const uint32_t b00 = lo ? w.x : q0, b01 = lo ? w.y : q1, b10 = lo ? q0 : w.z, b11 = lo ? q1 : w.w;
        const bool odd = (threadIdx.x & 1u) != 0u;
#pragma unroll
        for (int i = 0; i < T; i++) {
            const uint32_t r0 = 16u * uint32_t(i) + g, r1 = r0 + 8u;
            const bool l0 = r0 < M, l1 = r1 < M, ls = odd ? l1 : l0;
            // A row past M points at row 0 (never past the activation buffer) and its products are discarded,
            // as in the dense MXFP8 GEMV.
            const uint32_t safe_r0 = l0 ? r0 : 0u, safe_r1 = l1 ? r1 : 0u;
            const uint8_t* a0 = xq0 + uint64_t(safe_r0) * K;
            const uint8_t* a1 = xq0 + uint64_t(safe_r1) * K;
            const uint8_t* sa = xs0 + uint64_t(odd ? safe_r1 : safe_r0) * KB;
            const uint2 a0_0 = l0 ? __ldg(reinterpret_cast<const uint2*>(a0 + kb0 * 32u)) : make_uint2(0u, 0u);
            const uint2 a0_1 = l0 ? __ldg(reinterpret_cast<const uint2*>(a0 + kb1 * 32u)) : make_uint2(0u, 0u);
            const uint2 a1_0 = l1 ? __ldg(reinterpret_cast<const uint2*>(a1 + kb0 * 32u)) : make_uint2(0u, 0u);
            const uint2 a1_1 = l1 ? __ldg(reinterpret_cast<const uint2*>(a1 + kb1 * 32u)) : make_uint2(0u, 0u);
            const uint32_t sfap = ls ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(sa + kb0))) : 0x7F7Fu;
            mma_mxfp8_m16n8k32(c[i], a0_0.x, a1_0.x, a0_0.y, a1_0.y, b00, b01, sfap & 0xFFu, sfb0);
            mma_mxfp8_m16n8k32(c[i], a0_1.x, a1_1.x, a0_1.y, a1_1.y, b10, b11, sfap >> 8u, sfb1);
        }
    }
};

// One warp's walk over panels [pa, pb) of its row tile. Escape words are [b[g0], b[g1]); with
// pskip != Z2B_NO_SKIP the walk spans both half-groups of a slice (g1 = g0 + 2) and jumps to
// half-group g0 + 1 at panel pskip. STAGE: store decoded fragments to stage[(p - pa) * 32 + lane]
// instead of running the MMAs.
struct Z2bWalk {
    const uint32_t* pan;   // row tile's first panel record
    const uint32_t* esc;
    const uint32_t* boff;
    uint32_t*       ring;
    uint32_t        pa, pb, pskip, g0, g1;
    uint32_t        t0, lane;
    uint64_t        pol;

    template <bool REG, bool STAGE, bool USE_PDL = true, class Acc>
    __device__ __forceinline__ void run(const Z2bMma& mm, Acc& c, uint4* stage) const {
        if (pa >= pb) {
            if constexpr (!STAGE && USE_PDL) pdl_wait();
            return;  // warp-uniform
        }
        uint2 xa[Z2B_KU], xb[Z2B_KU];
        uint32_t ca[Z2B_KU], cb[Z2B_KU];
        // Start-up: both plane batches, then the range offsets, then every escape window in flight.
        // All startup reads touch only immutable Z2B weights, so they overlap the predecessor before pdl_wait().
        z2b_load_planes(pan, pa, pb, lane, pol, xa, ca);
        z2b_load_planes(pan, pa + Z2B_KU, pb, lane, pol, xb, cb);
        const uint32_t b0 = __ldg(boff + g0), b1 = __ldg(boff + g1);
        const uint32_t skip_bits = (pskip != Z2B_NO_SKIP) ? 32u * (__ldg(boff + g0 + 1u) - b0) : 0u;
        Z2bEsc<REG> es;
        es.begin(ring, esc, b0, b1, lane, pol);
        if constexpr (!STAGE && USE_PDL) pdl_wait();
        uint32_t cur = 0u;
        auto batch = [&](const uint2 (&x)[Z2B_KU], const uint32_t (&cc)[Z2B_KU], uint32_t p) {
            Z2bWords4 w[Z2B_KU];
            z2b_decode_batch<REG>(es, cur, x, cc, p, pb, pskip, skip_bits, t0, lane, pol, w);
#pragma unroll
            for (uint32_t u = 0; u < Z2B_KU; u++) {
                if (p + u >= pb) break;
                if (STAGE) {
                    stage[size_t(p + u - pa) * 32u + lane] = make_uint4(w[u].x, w[u].y, w[u].z, w[u].w);
                } else {
                    mm.panel(c, w[u], p + u);
                }
            }
        };
        // Each buffer is reloaded right after it is consumed: KU..2KU panels stay in flight.
        for (uint32_t p = pa; p < pb; p += 2u * Z2B_KU) {
            batch(xa, ca, p);
            if (p + 2u * Z2B_KU < pb) z2b_load_planes(pan, p + 2u * Z2B_KU, pb, lane, pol, xa, ca);
            if (p + Z2B_KU < pb) batch(xb, cb, p + Z2B_KU);
            if (p + 3u * Z2B_KU < pb) z2b_load_planes(pan, p + 3u * Z2B_KU, pb, lane, pol, xb, cb);
        }
    }
};

// KS = 8 owner warp: MMAs of the staged second half [pa, pb) in panel order.
template <class Acc>
__device__ __forceinline__ void z2b_mma_staged(const Z2bMma& mm, Acc& c, const uint4* stage, uint32_t pa,
                                               uint32_t pb, uint32_t lane) {
#pragma unroll 2
    for (uint32_t p = pa; p < pb; p++) {
        const uint4 v = stage[size_t(p - pa) * 32u + lane];
        mm.panel(c, Z2bWords4{v.x, v.y, v.z, v.w}, p);
    }
}

struct Z2bSegDev {
    Z2bView        w;
    __nv_bfloat16* out;
};

struct Z2bSegPack {
    Z2bSegDev s[Z2B_GEMV_MAX_SEGS];
    uint32_t  row0[Z2B_GEMV_MAX_SEGS + 1u];
    uint32_t  num;
};

}  // namespace

// ============================================================================
// 1. Z2B-MXFP8 decode GEMV (M = 1..16), bit-exact with kimi_mxfp8_gemv_q4_kernel<1, WN, 4, *, *>
// ============================================================================
template <int WN, int KS, bool REG, int OCC>
__global__ __launch_bounds__(WN * KS * 32, OCC)
void kimi_z2b_mxfp8_gemv_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    Z2bSegPack segs,
    uint32_t K,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    static_assert(KS == 4 || KS == 8, "KS is 4 (one warp per slice) or 8 (warp pair per slice)");
    constexpr int WK = 4;
    constexpr int ROWS_CTA = WN * 8;
    constexpr uint32_t NRING = REG ? 1u : uint32_t(WN * KS);

    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;
    if (M > KIMI_MAX_DECODE_M) M = KIMI_MAX_DECODE_M;

    __shared__ float sm_red[WK][16][ROWS_CTA + 4];
    __shared__ uint32_t sm_ring[NRING][REG ? 1u : Z2B_RW];
    extern __shared__ uint4 sm_stage[];  // KS = 8: [WN * WK][z2b_stage_panels(P)][32 lanes]

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t wi_n = warp % WN;
    const uint32_t wi_k = warp / WN;
    const uint32_t slice = (KS == 8) ? (wi_k >> 1u) : wi_k;
    const uint32_t half = (KS == 8) ? (wi_k & 1u) : 0u;

    const uint32_t r_cta = blockIdx.x * ROWS_CTA;
    uint32_t si = 0u;
    while (si + 1u < segs.num && r_cta >= segs.row0[si + 1u]) si++;
    // Fields are read individually (no reference into the dynamically indexed parameter pack).
    const uint32_t N = segs.s[si].w.N;
    const uint32_t n_cta = r_cta - segs.row0[si];
    if (n_cta >= N) return;  // uniform per CTA
    __nv_bfloat16* Y = segs.s[si].out;

    const uint32_t n0 = n_cta + wi_n * 8u;
    const uint32_t nr = (n0 < N) ? n0 : 0u;
    const uint32_t r8 = nr >> 3u;
    const uint32_t KB = K >> 5u;
    const uint32_t P  = K >> 6u;
    uint32_t s0, s1;
    kimi_z2b::z2b_slice_panels(P, slice, s0, s1);
    const uint32_t mid = kimi_z2b::z2b_half_mid(s0, s1);

    // UE8M0 weight scales of output row nr + g: 4-bit deltas D[N][P] over row_base, or raw S[N][K/32].
    Z2bMma mm;
    const uint32_t srow_n = min(nr + g, N - 1u);
    mm.sc4 = (segs.s[si].w.scale4 != 0u);
    mm.srow = segs.s[si].w.scale + uint64_t(srow_n) * (mm.sc4 ? P : KB);
    mm.sbase = mm.sc4 ? uint32_t(__ldg(segs.s[si].w.rbase + srow_n)) : 0u;
    const uint32_t off = 16u * (t & 1u) + 8u * (t >> 1u);
    mm.t = t;
    mm.live0 = (g < M);
    mm.live1 = (g + 8u < M);
    const bool odd = (lane & 1u) != 0u;
    mm.arow0 = xq + uint64_t(mm.live0 ? g : 0u) * K + off;
    mm.arow1 = xq + uint64_t(mm.live1 ? (g + 8u) : 0u) * K + off;
    mm.srowa = xs + uint64_t(odd ? (mm.live1 ? g + 8u : 0u) : (mm.live0 ? g : 0u)) * KB;
    mm.slive = odd ? mm.live1 : mm.live0;

    Z2bWalk wk;
    wk.pan = segs.s[si].w.panels + size_t(r8) * P * Z2B_PW;
    wk.esc = segs.s[si].w.esc;
    wk.boff = segs.s[si].w.b;
    wk.ring = sm_ring[REG ? 0u : warp];
    wk.t0 = segs.s[si].w.t0;
    wk.lane = lane;
    wk.pol = l2_evict_first_policy();
    const uint32_t gs = r8 * kimi_z2b::Z2B_GPR + 2u * slice;  // slice's first half-group
    uint4* stage = sm_stage + size_t(wi_n * WK + slice) * kimi_z2b::z2b_stage_panels(P) * 32u;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (KS == 4) {
        wk.pa = s0; wk.pb = s1; wk.pskip = mid; wk.g0 = gs; wk.g1 = gs + 2u;
        wk.template run<REG, false>(mm, c, stage);
    } else if (half == 0u) {
        wk.pa = s0; wk.pb = mid; wk.pskip = Z2B_NO_SKIP; wk.g0 = gs; wk.g1 = gs + 1u;
        wk.template run<REG, false>(mm, c, stage);
    } else {
        wk.pa = mid; wk.pb = s1; wk.pskip = Z2B_NO_SKIP; wk.g0 = gs + 1u; wk.g1 = gs + 2u;
        wk.template run<REG, true>(mm, c, stage);
    }
    if (KS == 8) {
        if (half != 0u) pdl_wait();
        __syncthreads();  // every second half is staged
        if (half == 0u) z2b_mma_staged(mm, c, stage, mid, s1, lane);
    }

    // Identical split-K partial store and WK-ordered reduction as the raw kernel.
    const uint32_t col_base = wi_n * 8u + 2u * t;
    if (half == 0u) {
        if (mm.live0) {
            sm_red[slice][g][col_base]      = c[0];
            sm_red[slice][g][col_base + 1u] = c[1];
        }
        if (mm.live1) {
            sm_red[slice][g + 8u][col_base]      = c[2];
            sm_red[slice][g + 8u][col_base + 1u] = c[3];
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    const uint32_t total_out = M * ROWS_CTA;
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        const uint32_t r = idx / ROWS_CTA;
        const uint32_t lc = idx - r * ROWS_CTA;
        const uint32_t col = n_cta + lc;
        if (col < N) {
            float sum = sm_red[0][r][lc];
#pragma unroll
            for (int k = 1; k < WK; k++) sum += sm_red[k][r][lc];
            Y[uint64_t(r) * N + col] = __float2bfloat16_rn(sum);
        }
    }
}

// ============================================================================
// 1b. Wide verification GEMV: explicit 17..64 rows as T = 2..4 tiles of 16 rows in one launch (KS = 4).
//     Each weight fragment is decoded once and feeds every tile; per row the operands, the m16n8k32 order,
//     the WK = 4 split-K slices and the SMEM reduction are those of the single-tile kernel, which matches the
//     MXFP8 17..64-row kernel bit for bit (0 ULP).
// ============================================================================
template <int WN, bool REG, int OCC, int T>
__global__ __launch_bounds__(WN * 4 * 32, OCC)
void kimi_z2b_mxfp8_gemv_tiles_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    Z2bSegPack segs,
    uint32_t K,
    uint32_t M)
{
    static_assert(T >= 2 && T <= 4, "2..4 row tiles");
    constexpr int WK = 4;
    constexpr int ROWS_CTA = WN * 8;
    constexpr uint32_t NRING = REG ? 1u : uint32_t(WN * WK);
    if (M > 16u * T) M = 16u * T;

    __shared__ float sm_red[T][WK][16][ROWS_CTA + 4];
    __shared__ uint32_t sm_ring[NRING][REG ? 1u : Z2B_RW];

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t wi_n = warp % WN;
    const uint32_t slice = warp / WN;

    const uint32_t r_cta = blockIdx.x * ROWS_CTA;
    uint32_t si = 0u;
    while (si + 1u < segs.num && r_cta >= segs.row0[si + 1u]) si++;
    const uint32_t N = segs.s[si].w.N;
    const uint32_t n_cta = r_cta - segs.row0[si];
    if (n_cta >= N) return;  // uniform per CTA
    __nv_bfloat16* Y = segs.s[si].out;

    const uint32_t n0 = n_cta + wi_n * 8u;
    const uint32_t nr = (n0 < N) ? n0 : 0u;
    const uint32_t r8 = nr >> 3u;
    const uint32_t KB = K >> 5u;
    const uint32_t P  = K >> 6u;
    uint32_t s0, s1;
    kimi_z2b::z2b_slice_panels(P, slice, s0, s1);
    const uint32_t mid = kimi_z2b::z2b_half_mid(s0, s1);

    Z2bMma mm;
    const uint32_t srow_n = min(nr + g, N - 1u);
    mm.sc4 = (segs.s[si].w.scale4 != 0u);
    mm.srow = segs.s[si].w.scale + uint64_t(srow_n) * (mm.sc4 ? P : KB);
    mm.sbase = mm.sc4 ? uint32_t(__ldg(segs.s[si].w.rbase + srow_n)) : 0u;
    mm.t = t;
    mm.xq0 = xq + 16u * (t & 1u) + 8u * (t >> 1u);
    mm.xs0 = xs;
    mm.K = K;
    mm.KB = KB;
    mm.g = g;
    mm.M = M;

    Z2bWalk wk;
    wk.pan = segs.s[si].w.panels + size_t(r8) * P * Z2B_PW;
    wk.esc = segs.s[si].w.esc;
    wk.boff = segs.s[si].w.b;
    wk.ring = sm_ring[REG ? 0u : warp];
    wk.t0 = segs.s[si].w.t0;
    wk.lane = lane;
    wk.pol = l2_evict_first_policy();
    const uint32_t gs = r8 * kimi_z2b::Z2B_GPR + 2u * slice;
    wk.pa = s0; wk.pb = s1; wk.pskip = mid; wk.g0 = gs; wk.g1 = gs + 2u;

    float c[T][4];
#pragma unroll
    for (int i = 0; i < T; i++) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;
    wk.template run<REG, false, false>(mm, c, nullptr);

    const uint32_t col_base = wi_n * 8u + 2u * t;
#pragma unroll
    for (int i = 0; i < T; i++) {
        if (16u * i + g < M) {
            sm_red[i][slice][g][col_base]      = c[i][0];
            sm_red[i][slice][g][col_base + 1u] = c[i][1];
        }
        if (16u * i + g + 8u < M) {
            sm_red[i][slice][g + 8u][col_base]      = c[i][2];
            sm_red[i][slice][g + 8u][col_base + 1u] = c[i][3];
        }
    }
    __syncthreads();

    const uint32_t total_out = M * ROWS_CTA;
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        const uint32_t r = idx / ROWS_CTA;
        const uint32_t lc = idx - r * ROWS_CTA;
        const uint32_t col = n_cta + lc;
        if (col < N) {
            const uint32_t ti = r >> 4u, rr = r & 15u;
            float sum = sm_red[ti][0][rr][lc];
#pragma unroll
            for (int k = 1; k < WK; k++) sum += sm_red[ti][k][rr][lc];
            Y[uint64_t(r) * N + col] = __float2bfloat16_rn(sum);
        }
    }
}

// ============================================================================
// 2. Decode to L1 tiles + UE8M0 scales (one CTA per row tile, one warp per half-group)
// ============================================================================
__global__ __launch_bounds__(256)
void kimi_z2b_mxfp8_decode_l1_kernel(Z2bView V, uint8_t* __restrict__ w_out, uint8_t* __restrict__ s_out)
{
    __shared__ uint32_t sm_ring[kimi_z2b::Z2B_GPR][Z2B_RW];
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r8 = blockIdx.x;
    const uint32_t P = V.K >> 6u, KB = V.K >> 5u;
    const uint64_t pol = l2_evict_first_policy();

    uint32_t pa, pb;
    kimi_z2b::z2b_group_panels(P, warp, pa, pb);
    if (pa < pb) {
        const uint32_t grp = r8 * kimi_z2b::Z2B_GPR + warp;
        const uint32_t* pan = V.panels + size_t(r8) * P * Z2B_PW;
        Z2bEsc<false> es;
        es.begin(sm_ring[warp], V.esc, __ldg(V.b + grp), __ldg(V.b + grp + 1u), lane, pol);
        uint32_t cur = 0u;
        for (uint32_t p = pa; p < pb; p += Z2B_KU) {
            uint2 x[Z2B_KU];
            uint32_t cc[Z2B_KU];
            Z2bWords4 w[Z2B_KU];
            z2b_load_planes(pan, p, pb, lane, pol, x, cc);
            z2b_decode_batch<false>(es, cur, x, cc, p, pb, Z2B_NO_SKIP, 0u, V.t0, lane, pol, w);
#pragma unroll
            for (uint32_t u = 0; u < Z2B_KU; u++) {
                if (p + u >= pb) break;
                *reinterpret_cast<uint4*>(w_out + (size_t(r8) * P + p + u) * 512u + size_t(lane) * 16u) =
                    make_uint4(w[u].x, w[u].y, w[u].z, w[u].w);
            }
        }
    }
    for (uint32_t idx = threadIdx.x; idx < 8u * KB; idx += blockDim.x) {
        const uint32_t row = r8 * 8u + idx / KB, kb = idx % KB;
        uint32_t s;
        if (V.scale4 != 0u) {
            const uint32_t d = V.scale[size_t(row) * P + (kb >> 1u)];
            s = uint32_t(V.rbase[row]) + ((kb & 1u) ? (d >> 4u) : (d & 15u));  // validated <= 254
        } else {
            s = V.scale[size_t(row) * KB + kb];
        }
        s_out[size_t(row) * KB + kb] = uint8_t(s);
    }
}

// ============================================================================
// 3. Decode straight into the prefill_v7 repacked layout (one CTA per row tile, one warp per half-group): the
//    bytes repack_mxfp8_v7_kernel writes from the MXFP8 source (l1f_v7_store), with no MXFP8 copy in DRAM.
// ============================================================================
__global__ __launch_bounds__(256)
void kimi_z2b_mxfp8_decode_v7_kernel(Z2bView V, uint2* __restrict__ w_v7, uint16_t* __restrict__ ws_v7)
{
    __shared__ uint32_t sm_ring[kimi_z2b::Z2B_GPR][Z2B_RW];
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r8 = blockIdx.x;
    const uint32_t P = V.K >> 6u, KB = V.K >> 5u;
    const uint64_t pol = l2_evict_first_policy();

    uint32_t pa, pb;
    kimi_z2b::z2b_group_panels(P, warp, pa, pb);
    if (pa < pb) {
        const uint32_t grp = r8 * kimi_z2b::Z2B_GPR + warp;
        const uint32_t* pan = V.panels + size_t(r8) * P * Z2B_PW;
        Z2bEsc<false> es;
        es.begin(sm_ring[warp], V.esc, __ldg(V.b + grp), __ldg(V.b + grp + 1u), lane, pol);
        uint32_t cur = 0u;
        for (uint32_t p = pa; p < pb; p += Z2B_KU) {
            uint2 x[Z2B_KU];
            uint32_t cc[Z2B_KU];
            Z2bWords4 w[Z2B_KU];
            z2b_load_planes(pan, p, pb, lane, pol, x, cc);
            z2b_decode_batch<false>(es, cur, x, cc, p, pb, Z2B_NO_SKIP, 0u, V.t0, lane, pol, w);
#pragma unroll
            for (uint32_t u = 0; u < Z2B_KU; u++) {
                if (p + u >= pb) break;  // warp-uniform
                l1f_v7_store(w_v7, V.N, P, r8, p + u, make_uint4(w[u].x, w[u].y, w[u].z, w[u].w), lane);
            }
        }
    }
    for (uint32_t idx = threadIdx.x; idx < 8u * P; idx += blockDim.x) {
        const uint32_t p = idx >> 3u, row = r8 * 8u + (idx & 7u);
        uint32_t s0, s1;
        if (V.scale4 != 0u) {
            const uint32_t d = V.scale[size_t(row) * P + p];
            const uint32_t b = V.rbase[row];
            s0 = b + (d & 15u);  // validated <= 254
            s1 = b + (d >> 4u);
        } else {
            s0 = V.scale[size_t(row) * KB + 2u * p];
            s1 = V.scale[size_t(row) * KB + 2u * p + 1u];
        }
        l1f_v7_store_scale(ws_v7, V.N, P, row, p, s0 | (s1 << 8u));
    }
}

// ============================================================================
// 4. Z2B prefill GEMM (M < 256 in the engine): l1f_gemm_tile with a Z2B B producer.
// ============================================================================
constexpr uint32_t Z2B_PG_PF = 4u;  // panel records prefetched into L2 ahead of their register load

struct Z2bGemmSegDev {
    Z2bView        w;
    __nv_bfloat16* out;
    uint32_t       ld;
};

struct Z2bGemmPack {
    Z2bGemmSegDev s[kZ2bGemmMaxSegs];
    uint32_t      tile_end[kZ2bGemmMaxSegs];  // cumulative kL1fBN-column tiles
    uint32_t      num;
};

__device__ __forceinline__ void z2b_prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

// B producer: one warp walks every panel of its row tile, half-group after half-group. Escapes of a panel are read
// straight from the (L1-cached) escape words of the current half-group; every read stays inside [b[g], b[g + 1]).
// Entering half-group h prefetches the escape words of half-group h + 1 into L2 (h = 0 also its own), and every panel
// record is prefetched into L2 Z2B_PG_PF panels ahead of its register load.
struct Z2bL1Prod {
    struct Regs {
        uint2    x;  // plane0
        uint32_t c;  // plane1
    };
    struct Loc {
        uint32_t e[3];
        uint32_t sh;
    };
    const Z2bView&  V;
    const uint32_t* pan;
    const uint32_t* boff;   // row tile's half-group offsets
    const uint32_t* esc;    // current half-group's first escape word
    uint32_t        n;      // its word count
    uint32_t        cur;    // bit offset of the next panel's escapes in it
    uint32_t        gend;   // first panel past it
    uint32_t        h;      // its index (0..7)
    uint32_t        P, lane;
    uint64_t        pol;
    bool            live;

    __device__ __forceinline__ Z2bL1Prod(const Z2bView& v, uint32_t r8, uint32_t ln)
        : V(v), pan(nullptr), boff(nullptr), esc(nullptr), n(0u), cur(0u), gend(0u), h(0u), P(v.K >> 6u), lane(ln),
          pol(l2_evict_first_policy()), live(r8 < (v.N >> 3u)) {
        if (!live) return;
        pan = V.panels + size_t(r8) * P * Z2B_PW;
        boff = V.b + size_t(r8) * kimi_z2b::Z2B_GPR;
        enter_group();
        for (uint32_t p = lane / 3u; p < min(P, Z2B_PG_PF); p += 32u / 3u) {
            if (lane < 30u) z2b_prefetch_l2(pan + size_t(p) * Z2B_PW + 32u * (lane % 3u));
        }
    }

    // Lane l prefetches line l of escape words [b0, b1) (one 128 B line per 32 words, plus a misaligned tail).
    __device__ __forceinline__ void prefetch_esc(uint32_t b0, uint32_t b1) const {
        const uint32_t w = b0 + 32u * lane;
        if (w < b1) z2b_prefetch_l2(V.esc + w);
        if (lane == 0u && b1 > b0) z2b_prefetch_l2(V.esc + (b1 - 1u));
    }

    __device__ __forceinline__ void enter_group() {
        uint32_t pa;
        kimi_z2b::z2b_group_panels(P, h, pa, gend);
        const uint32_t b0 = __ldg(boff + h), b1 = __ldg(boff + h + 1u);
        esc = V.esc + b0;
        n = b1 - b0;
        cur = 0u;
        if (h == 0u) prefetch_esc(b0, b1);
        if (h + 1u < kimi_z2b::Z2B_GPR) prefetch_esc(b1, __ldg(boff + h + 2u));
    }

    __device__ __forceinline__ void load(uint32_t p, Regs& r) const {
        const uint32_t* rec = pan + size_t(p) * Z2B_PW;
        r.x = z2b_ld_v2(rec + 2u * lane, pol);
        r.c = z2b_ld_u32(rec + kimi_z2b::Z2B_P1_WORD + lane, pol);
        if (lane < 3u && p + Z2B_PG_PF < P) z2b_prefetch_l2(rec + size_t(Z2B_PG_PF) * Z2B_PW + 32u * lane);
    }

    __device__ __forceinline__ void locate(uint32_t p, const Regs& r, Loc& l) {
        while (p >= gend) {  // warp-uniform; skips empty half-groups
            h++;
            enter_group();
        }
        uint32_t tot;
        const uint32_t pre = z2b_warp_excl_count(kimi_z2b::z2b_esc_count(r.c), (1u << lane) - 1u, tot);
        const uint32_t pos = cur + 4u * pre;
        cur += 4u * tot;
        const uint32_t q = pos >> 5u;
        l.sh = pos & 31u;
#pragma unroll
        for (uint32_t j = 0; j < 3u; j++) l.e[j] = (q + j < n) ? __ldg(esc + q + j) : 0u;
    }

    __device__ __forceinline__ uint4 decode(const Regs& r, const Loc& l) const {
        const Z2bWords4 w = kimi_z2b::z2b_lane_decode(r.x.x, r.x.y, r.c, kimi_z2b::z2b_funnel_r(l.e[0], l.e[1], l.sh),
                                                      kimi_z2b::z2b_funnel_r(l.e[1], l.e[2], l.sh), V.t0);
        return make_uint4(w.x, w.y, w.z, w.w);
    }

    __device__ __forceinline__ uint32_t sinit(uint32_t row) const {
        return (V.scale4 != 0u) ? uint32_t(V.rbase[row]) : 0u;
    }

    __device__ __forceinline__ uint32_t spair(uint32_t row, uint32_t p, uint32_t base) const {
        if (V.scale4 != 0u) {
            const uint32_t d = __ldg(V.scale + size_t(row) * P + p);
            return (base + (d & 15u)) | ((base + (d >> 4u)) << 8u);  // validated <= 254
        }
        return uint32_t(__ldg(reinterpret_cast<const uint16_t*>(V.scale + size_t(row) * (V.K >> 5u) + 2u * p)));
    }
};

__global__ __launch_bounds__(256, 2)
void kimi_z2b_mxfp8_prefill_gemm_kernel(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                        const Z2bGemmPack pk, uint32_t M, uint32_t K, uint32_t grid_m)
{
    const uint32_t tm = blockIdx.x % grid_m;
    const uint32_t tg = blockIdx.x / grid_m;
    uint32_t seg = 0u, tbase = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < kZ2bGemmMaxSegs; s++) {
        if (s < pk.num && tg >= pk.tile_end[s]) {
            seg = s + 1u;
            tbase = pk.tile_end[s];
        }
    }
    if (seg >= pk.num) return;
    const Z2bView& V = pk.s[seg].w;
    const uint32_t n_cta = (tg - tbase) * kL1fBN;
    Z2bL1Prod pr(V, (n_cta >> 3u) + (threadIdx.x >> 5u), threadIdx.x & 31u);
    l1f_gemm_tile(pr, xq, xs, pk.s[seg].out, pk.s[seg].ld, V.N, M, K, tm * kL1fBM, n_cta);
}

namespace {

template <int WN, int KS, bool REG, int OCC>
void launch_z2b_gemv_chunk(const uint8_t* xq, const uint8_t* xs, const Z2bSeg* segs, uint32_t num_segs,
                           uint32_t K, const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    constexpr uint32_t ROWS_CTA = WN * 8;
    Z2bSegPack sp{};
    sp.num = num_segs;
    sp.row0[0] = 0u;
    for (uint32_t i = 0u; i < num_segs; i++) {
        sp.s[i] = Z2bSegDev{segs[i].w, segs[i].out};
        uint32_t next_r = sp.row0[i] + segs[i].w.N;
        if (i + 1u < num_segs) next_r = ((next_r + ROWS_CTA - 1u) / ROWS_CTA) * ROWS_CTA;
        sp.row0[i + 1u] = next_r;
    }
    const uint32_t total_n = sp.row0[num_segs];
    if (total_n == 0u) return;
    const uint32_t grid = (total_n + ROWS_CTA - 1u) / ROWS_CTA;
    const size_t smem = (KS == 8) ? size_t(WN) * kimi_z2b::Z2B_WK * kimi_z2b::z2b_stage_panels(K >> 6u) * 512u : 0u;
    (void)launch_pdl(dim3(grid), dim3(WN * KS * 32), smem, stream,
                     kimi_z2b_mxfp8_gemv_kernel<WN, KS, REG, OCC>,
                     xq, xs, sp, K, d_state, explicit_m);
}

// Same CTA shapes as the raw dispatch (WN only changes the CTA row grouping, never the per-row MMA /
// reduction order). <1, *> CTAs use 128 threads x OCC 4 or 256 threads x OCC 2, <2, 4> 256 x 2:
// every kernel is held to 128 registers (make z2b-spill-check: 0 B stack / spills).
void launch_z2b_plan(const Z2bGemvPlan& pl, const uint8_t* xq, const uint8_t* xs, const Z2bSeg* segs, uint32_t n,
                     uint32_t K, const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    if (pl.ks == 8u) {
        if (pl.reg) launch_z2b_gemv_chunk<1, 8, true, 2>(xq, xs, segs, n, K, d_state, explicit_m, stream);
        else        launch_z2b_gemv_chunk<1, 8, false, 2>(xq, xs, segs, n, K, d_state, explicit_m, stream);
    } else if (pl.wn == 1u) {
        if (pl.reg) launch_z2b_gemv_chunk<1, 4, true, 4>(xq, xs, segs, n, K, d_state, explicit_m, stream);
        else        launch_z2b_gemv_chunk<1, 4, false, 4>(xq, xs, segs, n, K, d_state, explicit_m, stream);
    } else {
        if (pl.reg) launch_z2b_gemv_chunk<2, 4, true, 2>(xq, xs, segs, n, K, d_state, explicit_m, stream);
        else        launch_z2b_gemv_chunk<2, 4, false, 2>(xq, xs, segs, n, K, d_state, explicit_m, stream);
    }
}

template <int WN, bool REG, int OCC, int T>
void launch_z2b_tiles_chunk(const uint8_t* xq, const uint8_t* xs, const Z2bSeg* segs, uint32_t num_segs, uint32_t K,
                            uint32_t M, cudaStream_t stream) {
    constexpr uint32_t ROWS_CTA = WN * 8;
    Z2bSegPack sp{};
    sp.num = num_segs;
    sp.row0[0] = 0u;
    for (uint32_t i = 0u; i < num_segs; i++) {
        sp.s[i] = Z2bSegDev{segs[i].w, segs[i].out};
        uint32_t next_r = sp.row0[i] + segs[i].w.N;
        if (i + 1u < num_segs) next_r = ((next_r + ROWS_CTA - 1u) / ROWS_CTA) * ROWS_CTA;
        sp.row0[i + 1u] = next_r;
    }
    const uint32_t total_n = sp.row0[num_segs];
    if (total_n == 0u) return;
    // Wide 17..64-row Z2B GEMVs run eagerly (ungraphed); keep plain launch with zero PDL overhead.
    kimi_z2b_mxfp8_gemv_tiles_kernel<WN, REG, OCC, T><<<(total_n + ROWS_CTA - 1u) / ROWS_CTA, WN * 4 * 32, 0, stream>>>(
        xq, xs, sp, K, M);
}

// Launch bounds: three / four tiles need about 160 / 185 registers, so they allow up to 255 (256-thread CTAs) or
// 170 / 256 (128-thread CTAs) and never spill (make z2b-spill-check). Two tiles fit 128 registers at two 256-thread
// CTAs per SM, which is best for short slices (K <= 2048, o_proj); long slices (K = 7168: KDA, lm_head) run faster
// with one CTA per SM and the extra registers. The default wn = 2 plan measured fastest for every tile count on
// GB10 (bench/test_z2b_engine_wire; wn = 1 was 2.4x slower at 48 rows).
template <int T>
void launch_z2b_tiles_plan(const Z2bGemvPlan& pl, const uint8_t* xq, const uint8_t* xs, const Z2bSeg* segs, uint32_t n,
                           uint32_t K, uint32_t M, cudaStream_t stream) {
    constexpr int OCC1 = (T == 2) ? 4 : (T == 3 ? 3 : 2);
    if (pl.wn == 1u) {
        if (pl.reg) launch_z2b_tiles_chunk<1, true, OCC1, T>(xq, xs, segs, n, K, M, stream);
        else        launch_z2b_tiles_chunk<1, false, OCC1, T>(xq, xs, segs, n, K, M, stream);
        return;
    }
    if constexpr (T == 2) {
        if (K <= 2048u) {
            if (pl.reg) launch_z2b_tiles_chunk<2, true, 2, T>(xq, xs, segs, n, K, M, stream);
            else        launch_z2b_tiles_chunk<2, false, 2, T>(xq, xs, segs, n, K, M, stream);
            return;
        }
    }
    if (pl.reg) launch_z2b_tiles_chunk<2, true, 1, T>(xq, xs, segs, n, K, M, stream);
    else        launch_z2b_tiles_chunk<2, false, 1, T>(xq, xs, segs, n, K, M, stream);
}

// Explicit 17..64 rows. KS = 4 plans decode once for every 16-row tile; KS = 8 plans run consecutive 16-row
// launches of the single-tile kernel (activations, scales and outputs offset by the tile's first row).
void launch_z2b_wide(const Z2bGemvPlan& pl, const uint8_t* xq, const uint8_t* xs, const Z2bSeg* segs, uint32_t n,
                     uint32_t K, uint32_t M, cudaStream_t stream) {
    const uint32_t tiles = (M + KIMI_MAX_DECODE_M - 1u) / KIMI_MAX_DECODE_M;
    if (pl.ks == 4u) {
        if (tiles == 2u)      launch_z2b_tiles_plan<2>(pl, xq, xs, segs, n, K, M, stream);
        else if (tiles == 3u) launch_z2b_tiles_plan<3>(pl, xq, xs, segs, n, K, M, stream);
        else                  launch_z2b_tiles_plan<4>(pl, xq, xs, segs, n, K, M, stream);
        return;
    }
    Z2bSeg tile[Z2B_GEMV_MAX_SEGS];
    for (uint32_t r0 = 0u; r0 < M; r0 += KIMI_MAX_DECODE_M) {
        const uint32_t m = min(KIMI_MAX_DECODE_M, M - r0);
        for (uint32_t i = 0u; i < n; i++) {
            tile[i] = segs[i];
            tile[i].out = segs[i].out + uint64_t(r0) * segs[i].w.N;
        }
        launch_z2b_plan(pl, xq + uint64_t(r0) * K, xs + uint64_t(r0) * (K >> 5u), tile, n, K, nullptr, m, stream);
    }
}

bool z2b_mis(const void* p, uintptr_t m) { return (reinterpret_cast<uintptr_t>(p) & m) != 0u; }

bool z2b_view_ok(const Z2bView& w) {
    return w.panels && w.esc && w.b && w.scale && (w.rbase || !w.scale4) && kimi_z2b::z2b_shape_ok(w.N, w.K) &&
           !z2b_mis(w.panels, 7u) && !z2b_mis(w.esc, 3u) && !z2b_mis(w.b, 3u) && !z2b_mis(w.scale, 1u);
}

}  // namespace

Z2bGemvPlan z2b_gemv_plan(const Z2bSeg* segs, uint32_t num_segs, uint32_t K) {
    uint32_t sum_n = 0u;
    for (uint32_t i = 0u; i < num_segs; i++) sum_n += segs[i].w.N;
    Z2bGemvPlan pl;
    // KS = 8 pays off only for very few row tiles: on GB10 (rank 4 pack, bench/bench_z2b_moe_dense) it is the
    // fastest plan for 576 x 7168, but 1.2-1.3x slower than WN = 2 / KS = 4 for the TP6 MoE up_proj (1184 x 3584).
    const bool small = (sum_n <= 768u && K >= 2048u);
    pl.wn = small ? 1u : 2u;
    pl.ks = (small && kimi_z2b::z2b_stage_panels(K >> 6u) <= Z2B_STAGE_MAX) ? 8u : 4u;
    pl.reg = true;
    pl.reg = z2b_gemv_plan_ok(pl, segs, num_segs, K);
    return pl;
}

bool z2b_gemv_plan_ok(const Z2bGemvPlan& pl, const Z2bSeg* segs, uint32_t num_segs, uint32_t K) {
    if ((pl.wn != 1u && pl.wn != 2u) || (pl.ks != 4u && pl.ks != 8u)) return false;
    if (pl.ks == 8u && (pl.wn != 1u || kimi_z2b::z2b_stage_panels(K >> 6u) > Z2B_STAGE_MAX)) return false;
    for (uint32_t i = 0u; pl.reg && i < num_segs; i++) {
        const uint32_t words = (pl.ks == 8u) ? segs[i].w.max_half_words : segs[i].w.max_slice_words;
        if (words > kimi_z2b::Z2B_REG_WORDS) return false;
    }
    return true;
}

bool launch_z2b_mxfp8_gemv_multi(
    const uint8_t* xq,
    const uint8_t* xs,
    const Z2bSeg* segs,
    uint32_t num_segs,
    uint32_t K,
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream,
    const Z2bGemvPlan* force)
{
    if (!xq || !xs || !segs || num_segs == 0u || !kimi_z2b::z2b_shape_ok(8u, K) || z2b_mis(xq, 7u) ||
        z2b_mis(xs, 1u) || (!d_state && (explicit_m == 0u || explicit_m > KIMI_MAX_VERIFY_ROWS)) ||
        (d_state && explicit_m > KIMI_MAX_DECODE_M)) {
        std::fprintf(stderr, "[kimi_z2b_mxfp8] invalid GEMV args (num_segs=%u K=%u M=%u)\n", num_segs, K, explicit_m);
        return false;
    }
    for (uint32_t i = 0u; i < num_segs; i++) {
        const Z2bSeg& sg = segs[i];
        if (!sg.out || z2b_mis(sg.out, 1u) || !z2b_view_ok(sg.w) || sg.w.K != K) {
            std::fprintf(stderr, "[kimi_z2b_mxfp8] invalid seg[%u] (N=%u K=%u)\n", i, sg.w.N, K);
            return false;
        }
    }
    for (uint32_t off = 0u; force && off < num_segs; off += Z2B_GEMV_MAX_SEGS) {
        if (!z2b_gemv_plan_ok(*force, segs + off, min(num_segs - off, Z2B_GEMV_MAX_SEGS), K)) {
            std::fprintf(stderr, "[kimi_z2b_mxfp8] forced plan wn=%u ks=%u reg=%d not valid (K=%u)\n", force->wn,
                         force->ks, int(force->reg), K);
            return false;
        }
    }
    for (uint32_t off = 0u; off < num_segs; off += Z2B_GEMV_MAX_SEGS) {
        const uint32_t n = min(num_segs - off, Z2B_GEMV_MAX_SEGS);
        const Z2bGemvPlan pl = force ? *force : z2b_gemv_plan(segs + off, n, K);
        if (!d_state && explicit_m > KIMI_MAX_DECODE_M) {
#if KIMI_WIDE_DECODE_FAST
            // Single-pass multi-tile decode for small-N wide steps (w_kva, w_fa, w_b, w_idx_wk, w_idx_w):
            // ks=4 decodes weights once for all 2..4 row tiles instead of 2-4x serial ks=8 launches (0-ULP).
            Z2bGemvPlan pl_wide = pl;
            if (!force && pl_wide.ks == 8u) {
                pl_wide.ks = 4u;
                pl_wide.reg = true;
                pl_wide.reg = z2b_gemv_plan_ok(pl_wide, segs + off, n, K);
            }
            launch_z2b_wide(pl_wide, xq, xs, segs + off, n, K, explicit_m, stream);
#else
            launch_z2b_wide(pl, xq, xs, segs + off, n, K, explicit_m, stream);
#endif
        } else {
            launch_z2b_plan(pl, xq, xs, segs + off, n, K, d_state, explicit_m, stream);
        }
    }
    return true;
}

bool launch_z2b_mxfp8_decode_l1(const Z2bView& w, uint8_t* w_l1_out, uint8_t* scales_out, cudaStream_t stream) {
    if (!z2b_view_ok(w) || !w_l1_out || !scales_out || z2b_mis(w_l1_out, 15u)) {
        std::fprintf(stderr, "[kimi_z2b_mxfp8] invalid decode args\n");
        return false;
    }
    kimi_z2b_mxfp8_decode_l1_kernel<<<w.N >> 3u, 256, 0, stream>>>(w, w_l1_out, scales_out);
    return true;
}

bool launch_z2b_mxfp8_decode_v7(const Z2bView& w, uint2* w_v7, uint16_t* ws_v7, cudaStream_t stream) {
    if (!z2b_view_ok(w) || !w_v7 || !ws_v7 || z2b_mis(w_v7, 15u) || z2b_mis(ws_v7, 15u)) {
        std::fprintf(stderr, "[kimi_z2b_mxfp8] invalid decode_v7 args\n");
        return false;
    }
    kimi_z2b_mxfp8_decode_v7_kernel<<<w.N >> 3u, 256, 0, stream>>>(w, w_v7, ws_v7);
    return true;
}

bool launch_z2b_mxfp8_prefill_gemm(const uint8_t* xq, const uint8_t* xs, const Z2bGemmSeg* segs, uint32_t num_segs,
                                   uint32_t M, uint32_t K, cudaStream_t stream) {
    if (!xq || !xs || !segs || num_segs == 0u || num_segs > kZ2bGemmMaxSegs || M == 0u || z2b_mis(xq, 15u) ||
        z2b_mis(xs, 1u) || (K & 63u) != 0u) {
        std::fprintf(stderr, "[kimi_z2b_mxfp8] invalid prefill GEMM args (M=%u K=%u segs=%u)\n", M, K, num_segs);
        return false;
    }
    Z2bGemmPack pk{};
    pk.num = num_segs;
    uint64_t tiles = 0u;
    for (uint32_t i = 0u; i < num_segs; i++) {
        const Z2bGemmSeg& s = segs[i];
        if (!z2b_view_ok(s.w) || s.w.K != K || !s.out || z2b_mis(s.out, 3u) || s.ld < s.w.N || (s.ld & 1u) != 0u) {
            std::fprintf(stderr, "[kimi_z2b_mxfp8] invalid prefill GEMM segment %u (N=%u K=%u ld=%u)\n", i, s.w.N,
                         s.w.K, s.ld);
            return false;
        }
        pk.s[i] = Z2bGemmSegDev{s.w, s.out, s.ld};
        tiles += (s.w.N + kL1fBN - 1u) / kL1fBN;
        pk.tile_end[i] = uint32_t(tiles);
    }
    const uint64_t grid_m = (uint64_t(M) + kL1fBM - 1u) / kL1fBM;
    if (tiles * grid_m > 0x7FFFFFFFull) return false;
    kimi_z2b_mxfp8_prefill_gemm_kernel<<<uint32_t(tiles * grid_m), 256, 0, stream>>>(xq, xs, pk, M, K,
                                                                                      uint32_t(grid_m));
    return true;
}

bool z2b_upload(const std::vector<uint8_t>& blob, Z2bDeviceTensor& out) {
    out = Z2bDeviceTensor{};
    if (!kimi_z2b::z2b_validate_blob(blob.data(), blob.size())) return false;
    std::memcpy(&out.hdr, blob.data(), sizeof(out.hdr));
    if (cudaMalloc(&out.blob, blob.size()) != cudaSuccess) {
        out = Z2bDeviceTensor{};
        return false;
    }
    if (cudaMemcpy(out.blob, blob.data(), blob.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        z2b_free_device_tensor(out);
        return false;
    }
    out.size = blob.size();
    out.view = kimi_z2b::z2b_view_from_blob(out.blob, out.hdr);
    return true;
}

void z2b_free_device_tensor(Z2bDeviceTensor& t) {
    if (t.blob) cudaFree(t.blob);
    t = Z2bDeviceTensor{};
}

}  // namespace kimi
