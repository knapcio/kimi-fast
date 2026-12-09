// kernels_turbo_w4a8.cu — Opt-in `--turbo` W4A8 dense decode path for Blackwell sm_121a.
//
//   * Boot quantizer: MXFP8 L1 tiles -> MXFP4 W4 tiles (E2M1 + UE8M0 / 32, see include/kimi_turbo.cuh).
//   * Decode GEMV (M = 1..16): mma.sync m16n8k32 kind::mxf8f6f4 with E4M3 activations x E2M1 weights.
//   * Exact W4 -> MXFP8 L1 expansion into a per-stream scratch for prefill kernels that read L1 tiles; below 256
//     rows a prefill GEMM and the prefill_v7 repack rebuild W4 / W6 tiles on chip instead (no expansion in DRAM).
//   * Pointer registry: converted tensors keep their original MXFP8 pointers as lookup keys, so every
//     existing call site keeps passing LoadedLayer pointers and the launchers pick the W4 or W6 data
//     (W6 kernels: src/kernels_turbo_w6a8.cu). The hooks below dispatch on each entry's format.
#include "kimi_kernels.cuh"
#include "kimi_l1_gemm_fused.cuh"
#include "kimi_ptx.cuh"
#include "kimi_turbo.cuh"
#include "kimi_turbo_w6a8.cuh"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <shared_mutex>
#include <vector>

namespace kimi {

namespace {

__device__ __forceinline__ uint2 ld_evict_u2(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(pol));
    return v;
}

// Four E2M1 codes (one per byte, low nibble) -> four E4M3 bytes.
__device__ __forceinline__ uint32_t e2m1x4_to_e4m3x4(uint32_t nib) {
    const uint32_t c = nib & 0x07070707u;
    const uint32_t t = c | (c >> 4u);
    const uint32_t sel = (t & 0xFFu) | ((t >> 8u) & 0xFF00u);
    // Table bytes 0..7 = E4M3 of {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
    return __byte_perm(0x3C383000u, 0x4C484440u, sel) | ((nib & 0x08080808u) << 4u);
}

// ============================================================================
// 1. Boot quantizer: one thread per (row, 32-K block). 128 threads/CTA keeps all 130 registers spill-free.
// ============================================================================
__global__ __launch_bounds__(128)
void turbo_quant_l1_to_w4_kernel(const uint8_t* __restrict__ w8, const uint8_t* __restrict__ s8,
                                 uint8_t* __restrict__ w4, uint8_t* __restrict__ s4,
                                 uint32_t N, uint32_t K, uint32_t* __restrict__ bad)
{
    const uint32_t KB = K >> 5u;
    const uint32_t P  = K >> 6u;
    const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= uint64_t(N) * KB) return;
    const uint32_t n  = uint32_t(idx / KB);
    const uint32_t kb = uint32_t(idx - uint64_t(n) * KB);
    const uint32_t g = n & 7u, p = kb >> 1u, half = kb & 1u;
    const uint64_t tile = uint64_t(n >> 3u) * P + p;

    const uint4* sp = reinterpret_cast<const uint4*>(w8 + tile * 512ull + g * 64u + half * 32u);
    const uint4 v0 = sp[0], v1 = sp[1];
    const uint32_t q8[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    uint32_t words[4];
    const uint8_t sc = s8[idx];
    if (bad && !turbo_block32_valid(q8, sc)) atomicOr(bad, 1u);
    s4[idx] = turbo_quant_block32(q8, sc, words);
    // Lane t owns bytes [t*8, t*8 + 8) of row g; this block is word `half` of that pair.
    uint32_t* dst = reinterpret_cast<uint32_t*>(w4 + tile * 256ull + g * 32u + half * 4u);
#pragma unroll
    for (uint32_t t = 0u; t < 4u; t++) dst[t * 2u] = words[t];
}

// ============================================================================
// 2. Exact W4 -> MXFP8 L1 expansion: one thread per 16-byte L1 segment.
// ============================================================================
__global__ __launch_bounds__(256)
void turbo_expand_w4_to_l1_kernel(const uint8_t* __restrict__ w4, uint8_t* __restrict__ w8, uint64_t total_segs)
{
    const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_segs) return;
    const uint64_t tile = idx >> 5u;           // 32 segments (8 rows x 4) per 512-byte L1 tile
    const uint32_t g    = uint32_t(idx >> 2u) & 7u;
    const uint32_t seg  = uint32_t(idx) & 3u;  // L1 bytes [16*seg, 16*seg + 16) of row g
    const uint32_t blk  = seg >> 1u;
    const uint32_t t0   = seg & 1u;
    const uint8_t* src  = w4 + tile * 256ull + g * 32u + blk * 4u;
    const uint32_t wa = *reinterpret_cast<const uint32_t*>(src + t0 * 8u);
    const uint32_t wb = *reinterpret_cast<const uint32_t*>(src + (t0 | 2u) * 8u);
    uint4 out;
    out.x = e2m1x4_to_e4m3x4(wa);
    out.y = e2m1x4_to_e4m3x4(wa >> 4u);
    out.z = e2m1x4_to_e4m3x4(wb);
    out.w = e2m1x4_to_e4m3x4(wb >> 4u);
    *reinterpret_cast<uint4*>(w8 + tile * 512ull + g * 64u + seg * 16u) = out;
}

// ============================================================================
// 2b. Prefill consumers that rebuild the MXFP8 L1 tiles on chip (kimi_l1_gemm_fused.cuh): a W4 / W6 B producer for
//     the fused prefill GEMM (M < 256) and a W4 / W6 -> prefill_v7 repacked-layout expansion. Each lane rebuilds the
//     16 bytes turbo_expand_w{4,6}_to_l1_kernel writes for (row g, L1 bytes 16 seg .. 16 seg + 15), so both match the
//     expand-then-MXFP8 paths byte for byte.
// ============================================================================
constexpr uint32_t kTurboPgPf = 4u;  // tiles prefetched into L2 ahead of their register load

__device__ __forceinline__ void turbo_prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

template <bool W6>
struct TurboL1Prod {
    static constexpr uint32_t kTile = W6 ? kW6TileBytes : 256u;
    struct Regs {
        uint32_t a, b;    // low-plane words of t0 and t0 | 2 (W4: the E2M1 words)
        uint32_t ha, hb;  // W6 high-plane words
    };
    struct Loc {};
    const uint8_t* tiles;  // this row tile's first tile
    const uint8_t* ts;     // scales [N][K/32]
    uint32_t       KB, lane, blk, olo0, olo1, ohi0, ohi1;
    uint64_t       pol;
    bool           live;

    __device__ __forceinline__ TurboL1Prod(const uint8_t* tw, const uint8_t* s, uint32_t N, uint32_t K, uint32_t r8,
                                           uint32_t ln)
        : tiles(tw + size_t(r8) * (K >> 6u) * kTile), ts(s), KB(K >> 5u), lane(ln), pol(l2_evict_first_policy()),
          live(r8 < (N >> 3u)) {
        const uint32_t g = lane >> 2u, seg = lane & 3u, t0 = seg & 1u;
        blk = seg >> 1u;
        olo0 = g * 32u + t0 * 8u + blk * 4u;
        olo1 = g * 32u + (t0 | 2u) * 8u + blk * 4u;
        ohi0 = kW6HiOffset + g * 16u + t0 * 4u;
        ohi1 = kW6HiOffset + g * 16u + (t0 | 2u) * 4u;
        // Prologue prefetch of panels 0 .. kTurboPgPf - 1, clamped to this row tile's P = K / 64 panels.
        const uint32_t pf = lane / (kTile / 128u);
        if (live && lane < kTile / 128u * kTurboPgPf && pf < (KB >> 1u)) {
            turbo_prefetch_l2(tiles + size_t(pf) * kTile + 128u * (lane % (kTile / 128u)));
        }
    }

    __device__ __forceinline__ uint32_t ld(const uint8_t* p) const {
        uint32_t v;
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
        return v;
    }

    __device__ __forceinline__ void load(uint32_t p, Regs& r) const {
        const uint8_t* tile = tiles + size_t(p) * kTile;
        r.a = ld(tile + olo0);
        r.b = ld(tile + olo1);
        if (W6) {
            r.ha = ld(tile + ohi0);
            r.hb = ld(tile + ohi1);
        }
        // Never past the last panel of this row tile (nor the tensor end on the last row tile).
        if (lane < kTile / 128u && p + kTurboPgPf < (KB >> 1u)) {
            turbo_prefetch_l2(tile + size_t(kTurboPgPf) * kTile + 128u * lane);
        }
    }

    __device__ __forceinline__ void locate(uint32_t, const Regs&, Loc&) const {}

    __device__ __forceinline__ uint4 decode(const Regs& r, const Loc&) const {
        if constexpr (!W6) {
            return make_uint4(e2m1x4_to_e4m3x4(r.a), e2m1x4_to_e4m3x4(r.a >> 4u), e2m1x4_to_e4m3x4(r.b),
                              e2m1x4_to_e4m3x4(r.b >> 4u));
        } else {
            // Byte i (K index 16 seg + i) = E2M3 code of turbo_w6_tile_code: low nibble h of byte (i & 3) of the low
            // word, high 2 bits at 2 (2 blk + h) of the same byte of the high word; i < 8 -> t0 words, else t0 | 2.
            uint32_t w[4];
#pragma unroll
            for (uint32_t q = 0u; q < 4u; q++) {
                uint32_t word = 0u;
#pragma unroll
                for (uint32_t b = 0u; b < 4u; b++) {
                    const uint32_t i = 4u * q + b;
                    const uint32_t j = i & 7u, byte = j & 3u, h = j >> 2u;
                    const uint32_t lo = ((i < 8u ? r.a : r.b) >> (8u * byte + 4u * h)) & 15u;
                    const uint32_t hi = ((i < 8u ? r.ha : r.hb) >> (8u * byte + 2u * (2u * blk + h))) & 3u;
                    word |= uint32_t(turbo_e2m3_to_e4m3(lo | (hi << 4u))) << (8u * b);
                }
                w[q] = word;
            }
            return make_uint4(w[0], w[1], w[2], w[3]);
        }
    }

    __device__ __forceinline__ uint32_t sinit(uint32_t) const { return 0u; }

    __device__ __forceinline__ uint32_t spair(uint32_t row, uint32_t p, uint32_t) const {
        const uint8_t* s = ts + size_t(row) * KB + 2u * p;
        return uint32_t(__ldg(s)) | (uint32_t(__ldg(s + 1u)) << 8u);
    }
};

constexpr uint32_t kTurboGemmMaxSegs = 4u;

struct TurboGemmSegDev {
    const uint8_t* tw;
    const uint8_t* ts;
    __nv_bfloat16* out;
    uint32_t       N, ld;
};

struct TurboGemmPack {
    TurboGemmSegDev s[kTurboGemmMaxSegs];
    uint32_t        tile_end[kTurboGemmMaxSegs];  // cumulative kL1fBN-column tiles
    uint32_t        num;
};

template <bool W6>
__global__ __launch_bounds__(256, 2)
void turbo_prefill_gemm_kernel(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                               const TurboGemmPack pk, uint32_t M, uint32_t K, uint32_t grid_m)
{
    const uint32_t tm = blockIdx.x % grid_m;
    const uint32_t tg = blockIdx.x / grid_m;
    uint32_t seg = 0u, tbase = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < kTurboGemmMaxSegs; s++) {
        if (s < pk.num && tg >= pk.tile_end[s]) {
            seg = s + 1u;
            tbase = pk.tile_end[s];
        }
    }
    if (seg >= pk.num) return;
    const TurboGemmSegDev& S = pk.s[seg];
    const uint32_t n_cta = (tg - tbase) * kL1fBN;
    TurboL1Prod<W6> pr(S.tw, S.ts, S.N, K, (n_cta >> 3u) + (threadIdx.x >> 5u), threadIdx.x & 31u);
    l1f_gemm_tile(pr, xq, xs, S.out, S.ld, S.N, M, K, tm * kL1fBM, n_cta);
}

// One CTA per row tile; warps take panels warp, warp + 8, ...
template <bool W6>
__global__ __launch_bounds__(256)
void turbo_expand_v7_kernel(const uint8_t* __restrict__ tw, const uint8_t* __restrict__ ts, uint32_t N, uint32_t K,
                            uint2* __restrict__ w_v7, uint16_t* __restrict__ ws_v7)
{
    const uint32_t r8 = blockIdx.x, warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t P = K >> 6u, KB = K >> 5u;
    const TurboL1Prod<W6> pr(tw, ts, N, K, r8, lane);
    for (uint32_t p = warp; p < P; p += 8u) {
        typename TurboL1Prod<W6>::Regs r{};
        pr.load(p, r);
        l1f_v7_store(w_v7, N, P, r8, p, pr.decode(r, {}), lane);
    }
    for (uint32_t idx = threadIdx.x; idx < 8u * P; idx += blockDim.x) {
        const uint32_t p = idx >> 3u, row = r8 * 8u + (idx & 7u);
        const uint8_t* s = ts + size_t(row) * KB + 2u * p;
        l1f_v7_store_scale(ws_v7, N, P, row, p, uint32_t(s[0]) | (uint32_t(s[1]) << 8u));
    }
}

// ============================================================================
// 3. W4A8 decode GEMV (M = 1..16, and 17..64 explicit rows), multi-segment, split-K across WK warps.
//    Same activation fragments, scale handling and reduction order as kimi_mxfp8_gemv_q4_kernel;
//    each lane streams one 8-byte W4 word pair per 8x64 tile instead of 16 MXFP8 bytes + 2 shuffles.
//    TILES > 1 serves 17..64 explicit rows (wide verification, C >= 6 batches): every CTA streams its weight
//    tiles once and applies each one to all TILES 16-row activation tiles, like the MXFP8 and W6A8 GEMVs. Each
//    accumulator sees the same MMA sequence (same weights, scales and K order) as in a 16-row launch, so every
//    output is bit-identical to the 16-row path; only the weight traffic drops (TILES x -> 1 x).
// ============================================================================
struct W4SegPack {
    W4Seg    s[8];
    uint32_t row0[9];
    uint32_t num;
};

template <int MT, int WN, int WK, int KU, int OCC, int TILES = 1>
__global__ __launch_bounds__(WN * WK * 32, (TILES > 1 && OCC > 2) ? 2 : OCC)
void kimi_w4a8_gemv_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    W4SegPack segs,
    uint32_t K,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    static_assert(TILES >= 1 && TILES <= 4, "W4A8 GEMV covers 1..4 activation tiles (<= 64 rows)");
    constexpr int ROWS_CTA = WN * 8 * MT;
    constexpr uint32_t MAX_ROWS = 16u * TILES;
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;
    if (M > MAX_ROWS) M = MAX_ROWS;

    __shared__ float sm_red[WK][MAX_ROWS][ROWS_CTA + 4];

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t wi_n = warp % WN;
    const uint32_t wi_k = warp / WN;

    const uint32_t r_cta = blockIdx.x * ROWS_CTA;
    uint32_t si = 0u;
    while (si + 1u < segs.num && r_cta >= segs.row0[si + 1u]) si++;
    const uint8_t* W = segs.s[si].w4;
    const uint8_t* S = segs.s[si].s4;
    __nv_bfloat16* Y = segs.s[si].out;
    const uint32_t N = segs.s[si].N;
    const uint32_t n_cta = r_cta - segs.row0[si];
    if (n_cta >= N) return;

    const uint32_t n0 = n_cta + wi_n * 8u * MT;
    const uint32_t KB = K >> 5u;
    const uint32_t P  = K >> 6u;
    const uint32_t p0 = (P * wi_k) / WK;
    const uint32_t p1 = (P * (wi_k + 1u)) / WK;
    const uint64_t pol = l2_evict_first_policy();

    float c[TILES][MT][4];
    const uint8_t* wrow[MT];
    const uint8_t* srow[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
#pragma unroll
        for (int tt = 0; tt < TILES; tt++) c[tt][i][0] = c[tt][i][1] = c[tt][i][2] = c[tt][i][3] = 0.0f;
        uint32_t nr = n0 + 8u * i;
        nr = (nr < N) ? nr : 0u;
        wrow[i] = W + uint64_t(nr >> 3u) * (uint64_t(K) * 4u) + lane * 8u;
        srow[i] = S + uint64_t(min(nr + g, N - 1u)) * KB;
    }

    const uint32_t off = 16u * (t & 1u) + 8u * (t >> 1u);
    const bool odd = (lane & 1u) != 0u;
    // Activation tile tt covers rows 16*tt .. 16*tt+15; a row past M reads row 0 and its products are discarded.
    bool live0[TILES], live1[TILES], slive[TILES];
    const uint8_t* arow0[TILES];
    const uint8_t* arow1[TILES];
    const uint8_t* srowa[TILES];
#pragma unroll
    for (int tt = 0; tt < TILES; tt++) {
        const uint32_t r0 = 16u * tt + g;
        const uint32_t r1 = r0 + 8u;
        live0[tt] = (r0 < M);
        live1[tt] = (r1 < M);
        arow0[tt] = xq + uint64_t(live0[tt] ? r0 : 0u) * K + off;
        arow1[tt] = xq + uint64_t(live1[tt] ? r1 : 0u) * K + off;
        srowa[tt] = xs + uint64_t(odd ? (live1[tt] ? r1 : 0u) : (live0[tt] ? r0 : 0u)) * KB;
        slive[tt] = odd ? live1[tt] : live0[tt];
    }

    uint2 ba[KU][MT], bb[KU][MT];
    auto load_w = [&](uint2 (&b)[KU][MT], uint32_t p) {
#pragma unroll
        for (int u = 0; u < KU; u++) {
            if (p + u < p1) {
#pragma unroll
                for (int i = 0; i < MT; i++) b[u][i] = ld_evict_u2(wrow[i] + uint64_t(p + u) * 256u, pol);
            }
        }
    };

    auto compute = [&](const uint2 (&b)[KU][MT], uint32_t p) {
#pragma unroll
        for (int u = 0; u < KU; u++) {
            if (p + u >= p1) break;
            const uint32_t kb0 = 2u * (p + u);
            const uint32_t kb1 = kb0 + 1u;
            uint2 a0_0[TILES], a0_1[TILES], a1_0[TILES], a1_1[TILES];
            uint32_t sfa0[TILES], sfa1[TILES];
            auto load_a = [&](int tt) {
                a0_0[tt] = live0[tt] ? __ldg(reinterpret_cast<const uint2*>(arow0[tt] + kb0 * 32u)) : make_uint2(0u, 0u);
                a0_1[tt] = live0[tt] ? __ldg(reinterpret_cast<const uint2*>(arow0[tt] + kb1 * 32u)) : make_uint2(0u, 0u);
                a1_0[tt] = live1[tt] ? __ldg(reinterpret_cast<const uint2*>(arow1[tt] + kb0 * 32u)) : make_uint2(0u, 0u);
                a1_1[tt] = live1[tt] ? __ldg(reinterpret_cast<const uint2*>(arow1[tt] + kb1 * 32u)) : make_uint2(0u, 0u);
                const uint32_t sfap = slive[tt] ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srowa[tt] + kb0)))
                                                : 0x7F7Fu;
                sfa0[tt] = sfap & 0xFFu;
                sfa1[tt] = sfap >> 8u;
            };
            if constexpr (TILES == 1) load_a(0);
#pragma unroll
            for (int i = 0; i < MT; i++) {
                const uint32_t sfbp = uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srow[i] + kb0)));
                uint32_t b00, b01, b10, b11;
                w4_word_to_b(b[u][i].x, b00, b01);
                w4_word_to_b(b[u][i].y, b10, b11);
#pragma unroll
                for (int tt = 0; tt < TILES; tt++) {
                    if constexpr (TILES > 1) load_a(tt);
                    mma_a8w4_m16n8k32(c[tt][i], a0_0[tt].x, a1_0[tt].x, a0_0[tt].y, a1_0[tt].y, b00, b01,
                                      sfa0[tt], sfbp & 0xFFu);
                    mma_a8w4_m16n8k32(c[tt][i], a0_1[tt].x, a1_1[tt].x, a0_1[tt].y, a1_1[tt].y, b10, b11,
                                      sfa1[tt], sfbp >> 8u);
                }
            }
        }
    };

    if (p0 < p1) {
        load_w(ba, p0);
        uint32_t p = p0;
        for (; p + KU < p1; p += 2u * KU) {
            load_w(bb, p + KU);
            compute(ba, p);
            if (p + 2u * KU < p1) load_w(ba, p + 2u * KU);
            compute(bb, p + KU);
        }
        if (p < p1) compute(ba, p);
    }

#pragma unroll
    for (int tt = 0; tt < TILES; tt++) {
#pragma unroll
        for (int i = 0; i < MT; i++) {
            const uint32_t col_base = wi_n * 8u * MT + i * 8u + 2u * t;
            const uint32_t r0 = 16u * tt + g;
            if (live0[tt]) {
                sm_red[wi_k][r0][col_base]      = c[tt][i][0];
                sm_red[wi_k][r0][col_base + 1u] = c[tt][i][1];
            }
            if (live1[tt]) {
                sm_red[wi_k][r0 + 8u][col_base]      = c[tt][i][2];
                sm_red[wi_k][r0 + 8u][col_base + 1u] = c[tt][i][3];
            }
        }
    }
    __syncthreads();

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

template <int MT, int WN, int WK, int KU, int OCC>
void launch_w4a8_chunk(const uint8_t* xq, const uint8_t* xs, const W4Seg* segs, uint32_t num_segs,
                       uint32_t K, const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream)
{
    constexpr uint32_t ROWS_CTA = WN * 8 * MT;
    W4SegPack sp{};
    sp.num = num_segs;
    sp.row0[0] = 0u;
    for (uint32_t i = 0u; i < num_segs; i++) {
        sp.s[i] = segs[i];
        uint32_t next_r = sp.row0[i] + segs[i].N;
        if (i + 1u < num_segs) next_r = ((next_r + ROWS_CTA - 1u) / ROWS_CTA) * ROWS_CTA;
        sp.row0[i + 1u] = next_r;
    }
    const uint32_t total_n = sp.row0[num_segs];
    if (total_n == 0u) return;
    const uint32_t grid = (total_n + ROWS_CTA - 1u) / ROWS_CTA;
    // 17..64 explicit rows: one wide launch (weights streamed once). 3 (4) activation tiles cap the weight prefetch
    // depth at 2 (1) tiles so the extra accumulators and activation fragments stay in registers (ptxas -v: 0 spills).
    // KU only sets the prefetch depth, never the K order, so the outputs stay bit-identical to 16-row launches.
    constexpr int KU_W = KU > 2 ? 2 : KU;
    constexpr int KU_4 = 1;
    const uint32_t tiles = d_state ? 1u : (explicit_m + KIMI_MAX_DECODE_M - 1u) / KIMI_MAX_DECODE_M;
    if constexpr (MT > 1) {
        // MT = 2 holds 2 x TILES accumulator sets and spills when wide: it keeps 16-row launches (same results).
        if (tiles > 1u) {
            for (uint32_t r0 = 0u; r0 < explicit_m; r0 += KIMI_MAX_DECODE_M) {
                W4SegPack tp = sp;
                for (uint32_t i = 0u; i < num_segs; i++) tp.s[i].out = sp.s[i].out + uint64_t(r0) * sp.s[i].N;
                kimi_w4a8_gemv_kernel<MT, WN, WK, KU, OCC><<<grid, WN * WK * 32, 0, stream>>>(
                    xq + uint64_t(r0) * K, xs + uint64_t(r0) * (K >> 5u), tp, K, nullptr,
                    std::min<uint32_t>(KIMI_MAX_DECODE_M, explicit_m - r0));
            }
            return;
        }
        kimi_w4a8_gemv_kernel<MT, WN, WK, KU, OCC><<<grid, WN * WK * 32, 0, stream>>>(
            xq, xs, sp, K, d_state, explicit_m);
    } else {
        switch (tiles) {
        case 2u:
            kimi_w4a8_gemv_kernel<MT, WN, WK, KU, OCC, 2><<<grid, WN * WK * 32, 0, stream>>>(
                xq, xs, sp, K, nullptr, explicit_m);
            return;
        case 3u:
            kimi_w4a8_gemv_kernel<MT, WN, WK, KU_W, OCC, 3><<<grid, WN * WK * 32, 0, stream>>>(
                xq, xs, sp, K, nullptr, explicit_m);
            return;
        case 4u:
            kimi_w4a8_gemv_kernel<MT, WN, WK, KU_4, OCC, 4><<<grid, WN * WK * 32, 0, stream>>>(
                xq, xs, sp, K, nullptr, explicit_m);
            return;
        default:
            kimi_w4a8_gemv_kernel<MT, WN, WK, KU, OCC><<<grid, WN * WK * 32, 0, stream>>>(
                xq, xs, sp, K, d_state, explicit_m);
            return;
        }
    }
}

using W4ChunkFn = void (*)(const uint8_t*, const uint8_t*, const W4Seg*, uint32_t, uint32_t,
                           const KimiStepState*, uint32_t, cudaStream_t);
struct W4Cfg {
    const char* name;
    W4ChunkFn   fn;
};
// Index 0 is the default for every decode shape: on GB10 (cold L2, M = 1/6/16) it is the fastest or within ~2%
// of the fastest config for kda_qkvg, o_proj and the TP6 MoE down/up projections (build/test_turbo_nvfp4).
// The WK=4 entries share the MXFP8 kernel's split-K order and are kept as 0-ULP parity references.
const W4Cfg kW4Cfgs[] = {
    {"MT1_WN1_WK8_KU2_OCC2",  &launch_w4a8_chunk<1, 1, 8, 2, 2>},
    {"MT1_WN1_WK8_KU4_OCC2",  &launch_w4a8_chunk<1, 1, 8, 4, 2>},
    {"MT1_WN1_WK16_KU4_OCC1", &launch_w4a8_chunk<1, 1, 16, 4, 1>},
    {"MT1_WN2_WK4_KU4_OCC2",  &launch_w4a8_chunk<1, 2, 4, 4, 2>},
    {"MT1_WN1_WK4_KU4_OCC4",  &launch_w4a8_chunk<1, 1, 4, 4, 4>},
    {"MT2_WN2_WK4_KU4_OCC2",  &launch_w4a8_chunk<2, 2, 4, 4, 2>},
};
constexpr int kNumW4Cfgs = int(sizeof(kW4Cfgs) / sizeof(kW4Cfgs[0]));

// Automatic config of an explicit wide launch (17..48 rows of one 8-segment chunk; 49..64 rows run as <= 32-row
// launches). Cold-L2 sweep on GB10 (bench/test_turbo_nvfp4, rank-0 L01 slices, one launch per config, interleaved):
//   17..32 rows: WK8 (index 1 for total_n >= 4096 = kda_qkvg, else 0) — the 16-row split-K order, so these rows
//                stay bit-identical to 16-row launches; qkvg M=24 ~174 us vs ~290 us as two 16-row launches.
//   33..48 rows: WK4 (index 4 for small-N large-K = MoE down_proj, else 3) — the MXFP8 GEMV split-K order; qkvg
//                M=48 ~260 us vs ~429 us as three 16-row launches (and ~330 us MXFP8). WK8 / WK16 4-tile launches
//                lose (qkvg M=64: >= 567 us), hence the 32-row split above 48 rows.
int w4_wide_cfg(uint64_t total_n, uint32_t K, uint32_t m) {
    if (m <= 2u * KIMI_MAX_DECODE_M) return total_n >= 4096u ? 1 : 0;
    return (total_n <= 1536u && K >= 4096u) ? 4 : 3;
}
constexpr uint32_t kMaxSplitSegs = 64u;  // segments one launch_mxfp8_gemv_multi call may split

// ============================================================================
// 4. Registry (one owner per process) and per-stream expansion scratch
// ============================================================================
struct TurboEntry {
    uintptr_t      kw;
    uintptr_t      ks;
    const uint8_t* tw;   // W4 or W6 tiles
    const uint8_t* ts;   // UE8M0 [N][K/32]
    uint32_t       N;
    uint32_t       K;
    TurboFmt       fmt;
};

// Readers (launch hooks, possibly from other engines' threads) take the shared lock; claim, register and
// unregister take it exclusively. The W4/W6 data an entry points to belongs to the owner and outlives its entries.
struct Registry {
    std::shared_mutex       mu;
    const void*             owner = nullptr;
    std::vector<TurboEntry> entries;  // sorted by kw, non-overlapping
};

Registry& registry() {
    static Registry r;
    return r;
}

struct StreamScratch {
    cudaStream_t st;
    uint8_t*     ptr;
    size_t       cap;
};

// Guards the scratch list. Never held while acquiring the registry lock (lock order: registry, then scratch).
std::mutex& scratch_mutex() {
    static std::mutex m;
    return m;
}

std::vector<StreamScratch>& scratches() {
    static std::vector<StreamScratch> v;
    return v;
}

constexpr size_t kMinScratchBytes = 96ull << 20;

inline size_t align256(size_t v) { return (v + 255ull) & ~size_t(255); }

// Owns one device allocation until release(); keeps a fresh buffer safe if bookkeeping throws.
struct DeviceBuf {
    uint8_t* p = nullptr;
    DeviceBuf() = default;
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    ~DeviceBuf() { if (p) cudaFree(p); }
    uint8_t* release() { uint8_t* r = p; p = nullptr; return r; }
};

// Returns the expansion scratch of `st` with at least `need` bytes, allocating or growing it outside capture.
// On allocation failure the CUDA error stays set so the caller's failure path reports "out of memory".
uint8_t* scratch_for_stream(cudaStream_t st, size_t need) {
    std::lock_guard<std::mutex> lk(scratch_mutex());
    auto& list = scratches();
    StreamScratch* sc = nullptr;
    for (auto& e : list) {
        if (e.st == st) { sc = &e; break; }
    }
    if (sc && sc->cap >= need) return sc->ptr;
    if (!sc) list.reserve(list.size() + 1u);  // the push_back below cannot throw after the allocation
    if (sc && sc->ptr) {
        if (cudaStreamSynchronize(st) != cudaSuccess) return nullptr;  // queued kernels may still read it
        cudaFree(sc->ptr);
        sc->ptr = nullptr;
        sc->cap = 0u;
    }
    const size_t cap = std::max(need, kMinScratchBytes);
    DeviceBuf buf;
    if (cudaMalloc(&buf.p, cap) != cudaSuccess) {
        buf.p = nullptr;
        std::fprintf(stderr, "[turbo] expansion scratch cudaMalloc(%zu B) on stream %p failed: %s\n",
                     cap, static_cast<void*>(st), cudaGetErrorString(cudaPeekAtLastError()));
        return nullptr;
    }
    if (sc) {
        sc->ptr = buf.release();
        sc->cap = cap;
        return sc->ptr;
    }
    list.push_back({st, buf.p, cap});
    return buf.release();
}

// Caller holds registry().mu (shared or exclusive). Returns 0, -1, kTurboKeyW4 or kTurboKeyW6.
int resolve_locked(const Registry& reg, const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K,
                   const uint8_t** tw, const uint8_t** ts)
{
    const auto& r = reg.entries;
    if (r.empty() || !w) return 0;
    const uintptr_t p = reinterpret_cast<uintptr_t>(w);
    auto it = std::upper_bound(r.begin(), r.end(), p,
                               [](uintptr_t v, const TurboEntry& e) { return v < e.kw; });
    if (it == r.begin()) return 0;
    --it;
    if (p >= it->kw + uint64_t(it->N) * it->K) return 0;
    const uint64_t off = p - it->kw;
    if (K != it->K || (off % (8ull * K)) != 0ull) return -1;
    const uint64_t r0 = off / K;
    if (r0 + rows > it->N) return -1;
    if (reinterpret_cast<uintptr_t>(s) != it->ks + r0 * (K >> 5u)) return -1;
    *tw = it->tw + r0 * turbo_fmt_row_bytes(it->fmt, K);
    *ts = it->ts + r0 * (K >> 5u);
    return (it->fmt == TurboFmt::kW6) ? kTurboKeyW6 : kTurboKeyW4;
}

bool turbo_materialize_impl(const uint8_t** w, const uint8_t** s, const uint32_t* rows,
                            uint32_t count, uint32_t K, cudaStream_t stream)
{
    constexpr uint32_t kMax = 8u;
    if (count == 0u) return true;
    if (count > kMax) {
        std::fprintf(stderr, "[turbo] materialize: %u segments > %u\n", count, kMax);
        return false;
    }
    const uint8_t* tw[kMax] = {};
    const uint8_t* ts[kMax] = {};
    int kind[kMax] = {};
    size_t need = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        kind[i] = turbo_resolve(w[i], s[i], rows[i], K, &tw[i], &ts[i]);
        if (kind[i] < 0) {
            std::fprintf(stderr, "[turbo] materialize: misaligned turbo key w=%p s=%p rows=%u K=%u\n",
                         static_cast<const void*>(w[i]), static_cast<const void*>(s[i]), rows[i], K);
            return false;
        }
        if (kind[i] > 0) need += align256(size_t(rows[i]) * K);
    }
    if (need == 0u) return true;
    // A graph must never record a scratch pointer: a later growth (or teardown) would free it under the graph.
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        std::fprintf(stderr, "[turbo] materialize: W4/W6 -> MXFP8 expansion cannot be recorded into a CUDA graph "
                     "(stream %p is capturing)\n", static_cast<void*>(stream));
        return false;
    }
    uint8_t* base = scratch_for_stream(stream, need);
    if (!base) return false;
    size_t off = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        if (kind[i] == 0) continue;
        const bool ok = (kind[i] == kTurboKeyW6) ? launch_turbo_expand_w6_to_l1(tw[i], base + off, rows[i], K, stream)
                                                 : launch_turbo_expand_w4_to_l1(tw[i], base + off, rows[i], K, stream);
        if (!ok) {
            std::fprintf(stderr, "[turbo] materialize: %s -> MXFP8 expansion launch failed (rows=%u K=%u)\n",
                         kind[i] == kTurboKeyW6 ? "W6" : "W4", rows[i], K);
            return false;
        }
        w[i] = base + off;
        s[i] = ts[i];  // W4/W6 scales share the MXFP8 [N][K/32] layout
        off += align256(size_t(rows[i]) * K);
    }
    return true;
}

void turbo_prefetch_impl(const void** p, uint32_t* bytes) {
    Registry& reg = registry();
    std::shared_lock<std::shared_mutex> lk(reg.mu);
    const auto& r = reg.entries;
    const uintptr_t v = reinterpret_cast<uintptr_t>(*p);
    auto it = std::upper_bound(r.begin(), r.end(), v,
                               [](uintptr_t x, const TurboEntry& e) { return x < e.kw; });
    if (it == r.begin()) return;
    --it;
    const uint64_t span = uint64_t(it->N) * it->K;
    if (v >= it->kw + span) return;
    // W4 / W6 tiles keep the MXFP8 L1 row-group order at 1/2 / 3/4 of the bytes (per 512-byte tile: 256 / 384),
    // so byte offsets and lengths scale by the same factor.
    auto scale = [&](uint64_t b) -> uint64_t { return (it->fmt == TurboFmt::kW6) ? (b >> 2u) * 3u : (b >> 1u); };
    const uint64_t off = scale(v - it->kw);
    const uint64_t tile_span = scale(span);
    *p = it->tw + off;
    *bytes = uint32_t(std::min<uint64_t>(scale(*bytes), tile_span - std::min(off, tile_span)));
}

cudaError_t w4a8_gemv_launch(const uint8_t* xq, const uint8_t* xs, const W4Seg* segs, uint32_t num_segs,
                             uint32_t K, const KimiStepState* d_state, uint32_t explicit_m,
                             cudaStream_t stream, int cfg)
{
    const uint32_t max_m = d_state ? KIMI_MAX_DECODE_M : KIMI_MAX_VERIFY_ROWS;  // 17..64: one wide launch
    if (!xq || !xs || !segs || num_segs == 0u || K < 64u || (K & 63u) != 0u ||
        (!d_state && explicit_m == 0u) || explicit_m > max_m || cfg >= kNumW4Cfgs) {
        std::fprintf(stderr, "[turbo] launch_w4a8_gemv_multi invalid args (num_segs=%u K=%u M=%u cfg=%d)\n",
                     num_segs, K, explicit_m, cfg);
        return cudaErrorInvalidValue;
    }
    for (uint32_t i = 0u; i < num_segs; i++) {
        const W4Seg& sg = segs[i];
        if (!sg.w4 || !sg.s4 || !sg.out || sg.N == 0u || (sg.N & 7u) != 0u ||
            (reinterpret_cast<uintptr_t>(sg.w4) & 7u) != 0u || (reinterpret_cast<uintptr_t>(sg.s4) & 1u) != 0u) {
            std::fprintf(stderr, "[turbo] launch_w4a8_gemv_multi invalid seg[%u] (N=%u K=%u)\n", i, sg.N, K);
            return cudaErrorInvalidValue;
        }
    }
    // The automatic config splits explicit 49..64 rows into launches of <= 32 rows (rows, outputs offset).
    const bool split = cfg < 0 && !d_state && explicit_m > 3u * KIMI_MAX_DECODE_M;
    const uint32_t step = split ? 2u * KIMI_MAX_DECODE_M : std::max(explicit_m, 1u);
    for (uint32_t off = 0u; off < num_segs; off += 8u) {
        const uint32_t n = std::min(num_segs - off, 8u);
        uint64_t total_n = 0ull;
        for (uint32_t i = 0u; i < n; i++) total_n += segs[off + i].N;
        for (uint32_t r0 = 0u; r0 == 0u || r0 < explicit_m; r0 += step) {
            const uint32_t m = d_state ? explicit_m : std::min(step, explicit_m - r0);
            W4Seg part[8];
            for (uint32_t i = 0u; i < n; i++) {
                part[i] = segs[off + i];
                part[i].out = segs[off + i].out + uint64_t(r0) * segs[off + i].N;
            }
            const int c = cfg >= 0 ? cfg : (d_state || m <= KIMI_MAX_DECODE_M) ? 0 : w4_wide_cfg(total_n, K, m);
            kW4Cfgs[c].fn(xq + uint64_t(r0) * K, xs + uint64_t(r0) * (K >> 5u), part, n, K, d_state, m, stream);
            const cudaError_t err = cudaGetLastError();  // each launch is checked before the next
            if (err != cudaSuccess) return err;
        }
    }
    return cudaSuccess;
}

// Latches and reports a failed W4/W6 dispatch; the caller returns TurboSplit::kFailed.
TurboSplit split_fail(cudaError_t err, const char* what, uint32_t seg, uint32_t N, uint32_t K, uint32_t m) {
    latch_launch_error(err != cudaSuccess ? err : cudaErrorInvalidValue);
    std::fprintf(stderr, "[turbo] decode GEMV not launched: %s (seg=%u N=%u K=%u M=%u, %s)\n",
                 what, seg, N, K, m, cudaGetErrorString(err));
    return TurboSplit::kFailed;
}

// Launches the W4 segments with the automatic config: up to 16 rows (or d_state-driven rows) as one launch, explicit
// 17..64 rows (wide verification) as wide launches that stream the W4 tiles once per <= 48 rows (w4_wide_cfg).
// v1.3.0 ran 16-row launches here and re-read the weights per 16 rows (3x at C=16, B=48). 17..32 and 49..64 rows
// stay bit-identical to that; 33..48 rows use the WK4 split-K order (= the MXFP8 GEMV on the expanded weights).
cudaError_t launch_w4_rows(const uint8_t* xq, const uint8_t* xs, const W4Seg* w4s, uint32_t n4, uint32_t K,
                           const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream)
{
    return w4a8_gemv_launch(xq, xs, w4s, n4, K, d_state, explicit_m, stream, -1);
}

// Segments of one launch_mxfp8_gemv_multi call, partitioned by registry format.
struct SplitSegs {
    W4Seg    w4[kMaxSplitSegs];
    W6Seg    w6[kMaxSplitSegs];
    Fp8Seg   f8[kMaxSplitSegs];
    uint32_t n4 = 0u, n6 = 0u, n8 = 0u;
};

// Returns the index of the first misaligned key, -2 for too many segments with a turbo key, or -1 when every
// segment was classified. Caller holds registry().mu.
long classify_locked(const Registry& reg, const Fp8Seg* segs, uint32_t num_segs, uint32_t K, SplitSegs& out) {
    for (uint32_t i = 0u; i < num_segs; i++) {
        const uint8_t* tw = nullptr;
        const uint8_t* ts = nullptr;
        const int kind = resolve_locked(reg, segs[i].w, segs[i].s, segs[i].N, K, &tw, &ts);
        if (kind < 0) return long(i);
        if (kind > 0 && num_segs > kMaxSplitSegs) return -2;
        if (num_segs > kMaxSplitSegs) continue;
        if (kind == kTurboKeyW4)      out.w4[out.n4++] = {tw, ts, segs[i].out, segs[i].N};
        else if (kind == kTurboKeyW6) out.w6[out.n6++] = {tw, ts, segs[i].out, segs[i].N};
        else                          out.f8[out.n8++] = segs[i];
    }
    return -1;
}

TurboSplit turbo_split_gemv_multi(const uint8_t* xq, const uint8_t* xs, const Fp8Seg* segs, uint32_t num_segs,
                                  uint32_t K, const KimiStepState* d_state, uint32_t explicit_m,
                                  const RdmaQuarterHook* rdma, cudaStream_t stream)
{
    SplitSegs sp;
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        if (reg.entries.empty()) return TurboSplit::kNotTurbo;
        const long bad = classify_locked(reg, segs, num_segs, K, sp);
        if (bad == -2) return split_fail(cudaErrorInvalidValue, "too many segments", 0u, segs[0].N, K, explicit_m);
        if (bad >= 0) {
            return split_fail(cudaErrorInvalidValue, "misaligned turbo key", uint32_t(bad), segs[bad].N, K, explicit_m);
        }
    }
    if (sp.n4 + sp.n6 == 0u) return TurboSplit::kNotTurbo;
    if (rdma && rdma->stage_buf) {
        return split_fail(cudaErrorNotSupported, "RDMA quarter staging is not supported on W4/W6 weights", 0u,
                          sp.n4 ? sp.w4[0].N : sp.w6[0].N, K, explicit_m);
    }
    if (sp.n4 > 0u) {
        const cudaError_t err = launch_w4_rows(xq, xs, sp.w4, sp.n4, K, d_state, explicit_m, stream);
        if (err != cudaSuccess) return split_fail(err, "W4A8 GEMV launch failed", 0u, sp.w4[0].N, K, explicit_m);
    }
    if (sp.n6 > 0u) {
        const cudaError_t err = launch_w6a8_gemv_multi_err(xq, xs, sp.w6, sp.n6, K, d_state, explicit_m, stream, -1);
        if (err != cudaSuccess) return split_fail(err, "W6A8 GEMV launch failed", 0u, sp.w6[0].N, K, explicit_m);
    }
    if (sp.n8 > 0u && !launch_mxfp8_gemv_multi(xq, xs, sp.f8, sp.n8, K, d_state, explicit_m, rdma, stream, false)) {
        return split_fail(cudaErrorInvalidValue, "MXFP8 remainder launch failed", 0u, sp.f8[0].N, K, explicit_m);
    }
    return TurboSplit::kLaunched;
}

// Fused prefill GEMM below kFusedGemmMaxM rows on W4 / W6 keys (all of one format): the tiles are read once and
// rebuilt into SMEM. At 256 rows and above the prefill paths repack (turbo_repack_v7_impl) or expand into the scratch.
constexpr uint32_t kFusedGemmMaxM = 256u;

TurboSplit turbo_prefill_gemm_impl(const uint8_t* xq, const uint8_t* xs, const L1GemmTarget* t, uint32_t count,
                                   uint32_t M, uint32_t K, cudaStream_t stream) {
    if (M == 0u || M >= kFusedGemmMaxM || count == 0u || count > kTurboGemmMaxSegs || !t) return TurboSplit::kNotTurbo;
    // The fused GEMM reads each activation scale pair as one uint16; byte-aligned scales keep the caller's
    // expand-then-MXFP8 path (its previous behavior) instead of failing.
    if ((reinterpret_cast<uintptr_t>(xs) & 1u) != 0u) return TurboSplit::kNotTurbo;
    TurboGemmPack pk{};
    int fmt = 0;
    uint64_t tiles = 0u;
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        if (reg.entries.empty()) return TurboSplit::kNotTurbo;
        for (uint32_t i = 0u; i < count; i++) {
            const uint8_t* tw = nullptr;
            const uint8_t* ts = nullptr;
            const int kind = resolve_locked(reg, t[i].w, t[i].s, t[i].rows, K, &tw, &ts);
            if (kind == 0 || (fmt != 0 && kind != fmt)) return TurboSplit::kNotTurbo;  // MXFP8 / mixed: caller's path
            if (kind < 0) {
                latch_launch_error(cudaErrorInvalidValue);
                std::fprintf(stderr, "[turbo] prefill GEMM: misaligned turbo key w=%p rows=%u K=%u\n",
                             static_cast<const void*>(t[i].w), t[i].rows, K);
                return TurboSplit::kFailed;
            }
            fmt = kind;
            pk.s[i] = TurboGemmSegDev{tw, ts, t[i].out, t[i].rows, t[i].ld};
            tiles += (t[i].rows + kL1fBN - 1u) / kL1fBN;
            pk.tile_end[i] = uint32_t(tiles);
        }
    }
    pk.num = count;
    const auto mis = [](const void* p, uintptr_t m) { return (reinterpret_cast<uintptr_t>(p) & m) != 0u; };
    bool ok = xq && xs && !mis(xq, 15u) && (K & 63u) == 0u;
    for (uint32_t i = 0u; i < count; i++) {
        ok = ok && pk.s[i].out && !mis(pk.s[i].out, 3u) && pk.s[i].ld >= pk.s[i].N && (pk.s[i].ld & 1u) == 0u &&
             !mis(pk.s[i].tw, 3u);
    }
    const uint64_t grid_m = (uint64_t(M) + kL1fBM - 1u) / kL1fBM;
    if (!ok || tiles * grid_m > 0x7FFFFFFFull) {
        latch_launch_error(cudaErrorInvalidValue);
        std::fprintf(stderr, "[turbo] prefill GEMM: invalid arguments (M=%u K=%u segs=%u)\n", M, K, count);
        return TurboSplit::kFailed;
    }
    const dim3 grid(uint32_t(tiles * grid_m));
    const uint32_t gm = uint32_t(grid_m);
    if (fmt == kTurboKeyW6) turbo_prefill_gemm_kernel<true><<<grid, 256, 0, stream>>>(xq, xs, pk, M, K, gm);
    else                    turbo_prefill_gemm_kernel<false><<<grid, 256, 0, stream>>>(xq, xs, pk, M, K, gm);
    const cudaError_t err = cudaPeekAtLastError();
    if (err == cudaSuccess) return TurboSplit::kLaunched;
    latch_launch_error(err);
    return TurboSplit::kFailed;
}

int turbo_repack_v7_impl(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K, uint2* d_w, uint16_t* d_s,
                         cudaStream_t stream) {
    const uint8_t* tw = nullptr;
    const uint8_t* ts = nullptr;
    int kind;
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        kind = resolve_locked(reg, w, s, rows, K, &tw, &ts);
    }
    if (kind == 0) return 0;
    // l1f_v7_store writes uint4: the repacked destination must be 16 B aligned (as for the multi repack and Z2B).
    const auto mis = [](const void* p, uintptr_t m) { return (reinterpret_cast<uintptr_t>(p) & m) != 0u; };
    if (kind < 0 || !d_w || !d_s || mis(tw, 3u) || mis(d_w, 15u) || mis(d_s, 15u)) {
        latch_launch_error(cudaErrorInvalidValue);
        std::fprintf(stderr, "[turbo] repack: misaligned turbo key or destination w=%p d_w=%p rows=%u K=%u\n",
                     static_cast<const void*>(w), static_cast<const void*>(d_w), rows, K);
        return -1;
    }
    if (kind == kTurboKeyW6) turbo_expand_v7_kernel<true><<<rows >> 3u, 256, 0, stream>>>(tw, ts, rows, K, d_w, d_s);
    else                     turbo_expand_v7_kernel<false><<<rows >> 3u, 256, 0, stream>>>(tw, ts, rows, K, d_w, d_s);
    const cudaError_t err = cudaPeekAtLastError();
    if (err == cudaSuccess) return 1;
    latch_launch_error(err);
    return -1;
}

void install_hooks() {
    TurboHooks& h = turbo_hooks();
    h.latch_error.store(&latch_launch_error, std::memory_order_release);
    h.materialize.store(&turbo_materialize_impl, std::memory_order_release);
    h.resolve.store(&turbo_resolve, std::memory_order_release);
    h.split_gemv.store(&turbo_split_gemv_multi, std::memory_order_release);
    h.prefetch.store(&turbo_prefetch_impl, std::memory_order_release);
    h.prefill_gemm.store(&turbo_prefill_gemm_impl, std::memory_order_release);
    h.repack_v7.store(&turbo_repack_v7_impl, std::memory_order_release);
}

void clear_hooks() {
    TurboHooks& h = turbo_hooks();
    h.repack_v7.store(nullptr, std::memory_order_release);
    h.prefill_gemm.store(nullptr, std::memory_order_release);
    h.prefetch.store(nullptr, std::memory_order_release);
    h.split_gemv.store(nullptr, std::memory_order_release);
    h.resolve.store(nullptr, std::memory_order_release);
    h.materialize.store(nullptr, std::memory_order_release);
    h.latch_error.store(nullptr, std::memory_order_release);
}

}  // namespace

// ============================================================================
// Public API
// ============================================================================
bool turbo_active() {
    Registry& reg = registry();
    std::shared_lock<std::shared_mutex> lk(reg.mu);
    return reg.owner != nullptr;
}

int turbo_resolve(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K,
                  const uint8_t** tw, const uint8_t** ts)
{
    Registry& reg = registry();
    std::shared_lock<std::shared_mutex> lk(reg.mu);
    return resolve_locked(reg, w, s, rows, K, tw, ts);
}

bool turbo_claim(const void* owner) {
    if (!owner) return false;
    Registry& reg = registry();
    std::unique_lock<std::shared_mutex> lk(reg.mu);
    if (reg.owner && reg.owner != owner) {
        std::fprintf(stderr, "[turbo] another --turbo engine is live in this process; only one is supported\n");
        return false;
    }
    reg.owner = owner;
    install_hooks();
    return true;
}

bool turbo_register(const void* owner, const uint8_t* key_w, const uint8_t* key_s, const uint8_t* tiles,
                    const uint8_t* scales, uint32_t N, uint32_t K, TurboFmt fmt)
{
    if (!owner || !key_w || !key_s || !tiles || !scales || N == 0u || (N & 7u) != 0u || K < 64u ||
        (K & 63u) != 0u || (fmt != TurboFmt::kW4 && fmt != TurboFmt::kW6) ||
        (reinterpret_cast<uintptr_t>(tiles) & 15u) != 0u || (reinterpret_cast<uintptr_t>(scales) & 1u) != 0u) {
        return false;
    }
    Registry& reg = registry();
    std::unique_lock<std::shared_mutex> lk(reg.mu);
    if (reg.owner != owner) return false;
    auto& r = reg.entries;
    const uintptr_t kw = reinterpret_cast<uintptr_t>(key_w);
    const uint64_t span = uint64_t(N) * K;
    for (const auto& e : r) {
        if (kw < e.kw + uint64_t(e.N) * e.K && e.kw < kw + span) return false;  // overlapping keys
    }
    const TurboEntry entry{kw, reinterpret_cast<uintptr_t>(key_s), tiles, scales, N, K, fmt};
    r.insert(std::upper_bound(r.begin(), r.end(), kw,
                              [](uintptr_t v, const TurboEntry& e) { return v < e.kw; }),
             entry);  // may throw bad_alloc before anything changed; callers treat that as a failed boot
    return true;
}

bool turbo_reserve_scratch(const void* owner, cudaStream_t stream, size_t bytes) {
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        if (!owner || reg.owner != owner) return false;
    }
    return scratch_for_stream(stream, bytes) != nullptr;
}

void turbo_unregister_all(const void* owner) {
    Registry& reg = registry();
    std::unique_lock<std::shared_mutex> lk(reg.mu);
    if (!owner || reg.owner != owner) return;  // never tear down another engine's registry
    clear_hooks();
    reg.entries.clear();
    reg.entries.shrink_to_fit();
    reg.owner = nullptr;
    std::lock_guard<std::mutex> slk(scratch_mutex());
    if (!scratches().empty()) cudaDeviceSynchronize();  // queued expansions/consumers may still use the scratch
    for (auto& sc : scratches()) {
        if (sc.ptr) cudaFree(sc.ptr);
    }
    scratches().clear();
}

bool launch_turbo_quant_l1_to_w4(const uint8_t* w8, const uint8_t* s8, uint8_t* w4, uint8_t* s4,
                                 uint32_t N, uint32_t K, cudaStream_t stream, uint32_t* d_bad)
{
    if (!w8 || !s8 || !w4 || !s4 || N == 0u || (N & 7u) != 0u || K < 64u || (K & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(w8) & 15u) != 0u || (reinterpret_cast<uintptr_t>(w4) & 3u) != 0u) {
        return false;
    }
    const uint64_t threads = uint64_t(N) * (K >> 5u);
    const uint64_t blocks = (threads + 127ull) / 128ull;
    if (blocks > 0x7FFFFFFFull) return false;
    turbo_quant_l1_to_w4_kernel<<<uint32_t(blocks), 128, 0, stream>>>(w8, s8, w4, s4, N, K, d_bad);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_turbo_expand_w4_to_l1(const uint8_t* w4, uint8_t* w8, uint32_t N, uint32_t K, cudaStream_t stream)
{
    if (!w4 || !w8 || N == 0u || (N & 7u) != 0u || K < 64u || (K & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(w4) & 3u) != 0u || (reinterpret_cast<uintptr_t>(w8) & 15u) != 0u) {
        return false;
    }
    const uint64_t segs = uint64_t(N) * K / 16ull;
    const uint64_t blocks = (segs + 255ull) / 256ull;
    if (blocks > 0x7FFFFFFFull) return false;
    turbo_expand_w4_to_l1_kernel<<<uint32_t(blocks), 256, 0, stream>>>(w4, w8, segs);
    return cudaGetLastError() == cudaSuccess;
}

int turbo_w4a8_gemv_num_cfgs() { return kNumW4Cfgs; }

const char* turbo_w4a8_gemv_cfg_name(int cfg) {
    return (cfg >= 0 && cfg < kNumW4Cfgs) ? kW4Cfgs[cfg].name : "auto";
}

bool launch_w4a8_gemv_multi(const uint8_t* xq, const uint8_t* xs, const W4Seg* segs, uint32_t num_segs,
                            uint32_t K, const KimiStepState* d_state, uint32_t explicit_m,
                            cudaStream_t stream, int cfg)
{
    return w4a8_gemv_launch(xq, xs, segs, num_segs, K, d_state, explicit_m, stream, cfg) == cudaSuccess;
}

}  // namespace kimi
