// kernels_turbo_w6a8.cu — W6A8 dense decode path for Blackwell sm_121a (--turbo profiles 1 and 2).
//
//   * Boot quantizer: MXFP8 L1 tiles -> MXFP6 W6 tiles (E2M3 + UE8M0 / 32, see include/kimi_turbo_w6a8.cuh).
//   * Exact W6 -> MXFP8 L1 expansion (prefill consumers via the --turbo materialize hook, parity reference).
//   * Decode GEMV (M = 1..16, and 17..64 explicit rows in one weight pass): mma.sync m16n8k32
//     kind::mxf8f6f4 with E4M3 activations x E2M3 weights.
#include "kimi_kernels.cuh"
#include "kimi_ptx.cuh"
#include "kimi_turbo_w6a8.cuh"

#include <algorithm>
#include <cstdio>

namespace kimi {

namespace {

__device__ __forceinline__ uint2 ld_evict_lo(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t ld_evict_hi(const void* p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

// E4M3 activations (A) x E2M3 weights (B) with UE8M0 block-32 scales.
__device__ __forceinline__ void mma_a8w6_m16n8k32(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(uint16_t(0)), "h"(uint16_t(0)),
          "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
}

// One LOP3: bits [3:0] of each byte from `lo`, bits [7:4] from `hi` (only [5:4] matter; [7:6] are ignored by the
// MMA, verified on GB10).
__device__ __forceinline__ uint32_t merge_lo_hi(uint32_t lo, uint32_t hi) {
    return (lo & 0x0F0F0F0Fu) | (hi & 0xF0F0F0F0u);  // ptxas folds this into one LOP3
}

// One lane's W6 data of an 8x64 tile -> the four m16n8k32 B registers (see the layout in the header).
__device__ __forceinline__ void w6_to_b(uint2 lo, uint32_t hi, uint32_t& b00, uint32_t& b01, uint32_t& b10,
                                        uint32_t& b11) {
    b00 = merge_lo_hi(lo.x, hi << 4u);
    b01 = merge_lo_hi(lo.x >> 4u, hi << 2u);
    b10 = merge_lo_hi(lo.y, hi);
    b11 = merge_lo_hi(lo.y >> 4u, hi >> 2u);
}

// ============================================================================
// 1. Boot quantizer: one thread per (row, 64-K tile), both 32-K blocks (they share the lane's HI word).
// ============================================================================
__global__ __launch_bounds__(128)
void turbo_quant_l1_to_w6_kernel(const uint8_t* __restrict__ w8, const uint8_t* __restrict__ s8,
                                 uint8_t* __restrict__ w6, uint8_t* __restrict__ s6,
                                 uint32_t N, uint32_t K, uint32_t* __restrict__ bad)
{
    const uint32_t P = K >> 6u;
    const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= uint64_t(N) * P) return;
    const uint32_t n = uint32_t(idx / P);
    const uint32_t p = uint32_t(idx - uint64_t(n) * P);
    const uint32_t g = n & 7u;
    const uint64_t tile = uint64_t(n >> 3u) * P + p;
    const uint4* sp = reinterpret_cast<const uint4*>(w8 + tile * 512ull + g * 64u);
    const uint64_t sidx = uint64_t(n) * (K >> 5u) + 2u * p;

    uint32_t lo[2][4], hi[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (uint32_t blk = 0u; blk < 2u; blk++) {
        const uint4 v0 = sp[2u * blk], v1 = sp[2u * blk + 1u];
        const uint32_t q8[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        const uint8_t sc = s8[sidx + blk];
        if (bad && !turbo_block32_valid(q8, sc)) atomicOr(bad, 1u);
        s6[sidx + blk] = turbo_w6_quant_block32(q8, sc, blk, lo[blk], hi);
    }
    uint8_t* dst = w6 + tile * kW6TileBytes;
#pragma unroll
    for (uint32_t t = 0u; t < 4u; t++) {
        *reinterpret_cast<uint2*>(dst + g * 32u + t * 8u) = make_uint2(lo[0][t], lo[1][t]);
        *reinterpret_cast<uint32_t*>(dst + kW6HiOffset + g * 16u + t * 4u) = hi[t];
    }
}

// ============================================================================
// 2. Exact W6 -> MXFP8 L1 expansion: one thread per (row, 64-K tile), 64 output bytes.
// ============================================================================
__global__ __launch_bounds__(256)
void turbo_expand_w6_to_l1_kernel(const uint8_t* __restrict__ w6, uint8_t* __restrict__ w8, uint64_t total)
{
    const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint64_t tile = idx >> 3u;
    const uint32_t g = uint32_t(idx) & 7u;
    const uint8_t* src = w6 + tile * kW6TileBytes;
    uint4* dst = reinterpret_cast<uint4*>(w8 + tile * 512ull + g * 64u);
#pragma unroll
    for (uint32_t q = 0u; q < 4u; q++) {
        uint32_t w[4];
#pragma unroll
        for (uint32_t v = 0u; v < 4u; v++) {
            uint32_t word = 0u;
#pragma unroll
            for (uint32_t b = 0u; b < 4u; b++) {
                const uint32_t kk = 16u * q + 4u * v + b;
                word |= uint32_t(turbo_e2m3_to_e4m3(turbo_w6_tile_code(src, g, kk))) << (8u * b);
            }
            w[v] = word;
        }
        dst[q] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// ============================================================================
// 3. W6A8 decode GEMV, multi-segment, split-K across WK warps, TILES 16-row activation tiles per weight pass.
//    Same activation fragments, scale handling and reduction order as kimi_mxfp8_gemv_q4_kernel, so configs
//    with the same (MT, WK) are 0-ULP identical to the MXFP8 GEMV on the exactly expanded weights.
// ============================================================================
struct W6SegPack {
    W6Seg    s[8];
    uint32_t row0[9];
    uint32_t num;
};

#if KIMI_W6A8_REG80 && KIMI_W6A8_REG80_CHECK
__device__ W6CheckCounts w6_counts;

template <int MT, int WN, int WK, int KU, int TILES, W6Store Store>
__device__ __forceinline__ void w6_body(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
    W6SegPack segs, uint32_t K, const KimiStepState* __restrict__ d_state, uint32_t explicit_m, uint16_t* ref)
#else
template <int MT, int WN, int WK, int KU, int OCC, int TILES>
__global__ __launch_bounds__(WN * WK * 32, (TILES > 1 && OCC > 2) ? 2 : OCC)
void kimi_w6a8_gemv_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    W6SegPack segs,
    uint32_t K,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
#endif
{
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
    const uint8_t* W = segs.s[si].w6;
    const uint8_t* S = segs.s[si].s6;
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
        wrow[i] = W + uint64_t(nr >> 3u) * (uint64_t(P) * kW6TileBytes);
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

    uint2 la[KU][MT], lb[KU][MT];
    uint32_t ha[KU][MT], hb[KU][MT];
    auto load_w = [&](uint2 (&l)[KU][MT], uint32_t (&h)[KU][MT], uint32_t p) {
#pragma unroll
        for (int u = 0; u < KU; u++) {
            if (p + u < p1) {
#pragma unroll
                for (int i = 0; i < MT; i++) {
                    const uint8_t* tp = wrow[i] + uint64_t(p + u) * kW6TileBytes;
                    l[u][i] = ld_evict_lo(tp + lane * 8u, pol);
                    h[u][i] = ld_evict_hi(tp + kW6HiOffset + lane * 4u, pol);
                }
            }
        }
    };

    auto compute = [&](const uint2 (&l)[KU][MT], const uint32_t (&h)[KU][MT], uint32_t p) {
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
                w6_to_b(l[u][i], h[u][i], b00, b01, b10, b11);
#pragma unroll
                for (int tt = 0; tt < TILES; tt++) {
                    if constexpr (TILES > 1) load_a(tt);
                    mma_a8w6_m16n8k32(c[tt][i], a0_0[tt].x, a1_0[tt].x, a0_0[tt].y, a1_0[tt].y, b00, b01,
                                      sfa0[tt], sfbp & 0xFFu);
                    mma_a8w6_m16n8k32(c[tt][i], a0_1[tt].x, a1_1[tt].x, a0_1[tt].y, a1_1[tt].y, b10, b11,
                                      sfa1[tt], sfbp >> 8u);
                }
            }
        }
    };

#if KIMI_W6A8_REG80
    // The 512-thread, two-CTA budget is only 64 registers. Consume one packed
    // tile before loading its successor to keep the second bank out of the loop.
    if constexpr (WK == 16 && KU == 1 && TILES == 1) {
#pragma unroll 1
        for (uint32_t p = p0; p < p1; ++p) {
            load_w(la, ha, p);
            compute(la, ha, p);
        }
    } else
#endif
    if (p0 < p1) {
        load_w(la, ha, p0);
        uint32_t p = p0;
        for (; p + KU < p1; p += 2u * KU) {
            load_w(lb, hb, p + KU);
            compute(la, ha, p);
            if (p + 2u * KU < p1) load_w(la, ha, p + 2u * KU);
            compute(lb, hb, p + KU);
        }
        if (p < p1) compute(la, ha, p);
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
#if KIMI_W6A8_REG80 && KIMI_W6A8_REG80_CHECK
            w6_store<Store>(w6_counts, ref, idx, Y + uint64_t(r) * N + col, __float2bfloat16_rn(sum));
#else
            Y[uint64_t(r) * N + col] = __float2bfloat16_rn(sum);
#endif
        }
    }
}

#if KIMI_W6A8_REG80 && KIMI_W6A8_REG80_CHECK
template <int MT, int WN, int WK, int KU, int OCC, int TILES>
__global__ __launch_bounds__(WN * WK * 32, (TILES > 1 && OCC > 2) ? 2 : OCC)
void kimi_w6a8_gemv_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    W6SegPack segs,
    uint32_t K,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    w6_body<MT, WN, WK, KU, TILES, W6Store::output>(xq, xs, segs, K, d_state, explicit_m, nullptr);
}
#endif

#if KIMI_W6A8_REG80
#if KIMI_W6A8_REG80_CHECK
template <int MT, int WN, int WK, int KU>
__global__ __launch_bounds__(WN * WK * 32)
void w6_checked(const uint8_t* xq, const uint8_t* xs, W6SegPack sp, uint32_t K,
                const KimiStepState* state, uint32_t m) {
    __shared__ uint16_t ref[16 * WN * 8 * MT];
    w6_body<MT, WN, WK, KU, 1, W6Store::reference>(xq, xs, sp, K, state, m, ref);
    __syncthreads();
    w6_body<MT, WN, WK, 1, 1, W6Store::compare>(xq, xs, sp, K, state, m, ref);
}
#endif

template <int MT, int WN, int WK, int KU, int OCC, bool Original = false>
#else
template <int MT, int WN, int WK, int KU, int OCC>
#endif
cudaError_t launch_w6a8_chunk(const uint8_t* xq, const uint8_t* xs, const W6Seg* segs, uint32_t num_segs,
                              uint32_t K, const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream)
{
    constexpr uint64_t ROWS_CTA = WN * 8 * MT;
    W6SegPack sp{};
    sp.num = num_segs;
    sp.row0[0] = 0u;
    uint64_t row = 0ull;  // segment starts in 64 bits: the kernel indexes rows in 32 bits, so reject overflow
    for (uint32_t i = 0u; i < num_segs; i++) {
        sp.s[i] = segs[i];
        row += segs[i].N;
        if (i + 1u < num_segs) row = ((row + ROWS_CTA - 1ull) / ROWS_CTA) * ROWS_CTA;
        if (row > 0xFFFFFFFFull - ROWS_CTA) return cudaErrorInvalidValue;
        sp.row0[i + 1u] = uint32_t(row);
    }
    const uint32_t total_n = sp.row0[num_segs];
    if (total_n == 0u) return cudaErrorInvalidValue;
    const uint32_t grid = uint32_t((uint64_t(total_n) + ROWS_CTA - 1ull) / ROWS_CTA);
    const dim3 block(WN * WK * 32);
    // 3 (4) activation tiles cap the weight prefetch depth at 2 (1) tiles so the extra accumulators and
    // activation fragments stay in registers at the 128-register OCC=2 bound (0 B spills, ptxas -v).
    constexpr int KU_W = KU > 2 ? 2 : KU;
    constexpr int KU_4 = 1;
    const uint32_t tiles = d_state ? 1u : (explicit_m + KIMI_MAX_DECODE_M - 1u) / KIMI_MAX_DECODE_M;
    switch (tiles) {
    case 2u:
        kimi_w6a8_gemv_kernel<MT, WN, WK, KU, OCC, 2><<<grid, block, 0, stream>>>(xq, xs, sp, K, nullptr, explicit_m);
        break;
    case 3u:
        kimi_w6a8_gemv_kernel<MT, WN, WK, KU_W, OCC, 3><<<grid, block, 0, stream>>>(xq, xs, sp, K, nullptr, explicit_m);
        break;
    case 4u:
        kimi_w6a8_gemv_kernel<MT, WN, WK, KU_4, OCC, 4><<<grid, block, 0, stream>>>(xq, xs, sp, K, nullptr, explicit_m);
        break;
    default:
#if KIMI_W6A8_REG80
        if constexpr (!Original) {
#if KIMI_W6A8_REG80_CHECK
            w6_checked<MT, WN, WK, KU><<<grid, block, 0, stream>>>(xq, xs, sp, K, d_state, explicit_m);
#else
            kimi_w6a8_gemv_kernel<MT, WN, WK, 1, w6_reg80_min_blocks(WN * WK * 32), 1>
                <<<grid, block, 0, stream>>>(xq, xs, sp, K, d_state, explicit_m);
#endif
            break;
        }
#endif
        kimi_w6a8_gemv_kernel<MT, WN, WK, KU, OCC, 1><<<grid, block, 0, stream>>>(xq, xs, sp, K, d_state, explicit_m);
        break;
    }
    return cudaGetLastError();
}

using W6ChunkFn = cudaError_t (*)(const uint8_t*, const uint8_t*, const W6Seg*, uint32_t, uint32_t,
                                  const KimiStepState*, uint32_t, cudaStream_t);
struct W6Cfg {
    const char* name;
    W6ChunkFn   fn;
    int         wk;
#if KIMI_W6A8_REG80
    W6ChunkFn reference;
#endif
};
#if KIMI_W6A8_REG80
#define W6_CFG(name, wn, wk, ku, occ) {name, &launch_w6a8_chunk<1, wn, wk, ku, occ>, wk, \
    &launch_w6a8_chunk<1, wn, wk, ku, occ, true>}
#else
#define W6_CFG(name, wn, wk, ku, occ) {name, &launch_w6a8_chunk<1, wn, wk, ku, occ>, wk}
#endif
// The WK=4 entries share the MXFP8 kernel's split-K order (its large-shape <1,2,4,4,2> and small-N <1,1,4,2,4>
// dispatches) and are 0-ULP parity references against the MXFP8 GEMV on the expanded weights.
const W6Cfg kW6Cfgs[] = {
    W6_CFG("MT1_WN1_WK8_KU2_OCC2",  1,  8, 2, 2),
    W6_CFG("MT1_WN1_WK8_KU4_OCC2",  1,  8, 4, 2),
    W6_CFG("MT1_WN1_WK16_KU2_OCC1", 1, 16, 2, 1),
    W6_CFG("MT1_WN2_WK4_KU4_OCC2",  2,  4, 4, 2),
    W6_CFG("MT1_WN1_WK4_KU2_OCC4",  1,  4, 2, 4),
    W6_CFG("MT1_WN1_WK4_KU4_OCC4",  1,  4, 4, 4),
};
#undef W6_CFG
constexpr int kNumW6Cfgs = int(sizeof(kW6Cfgs) / sizeof(kW6Cfgs[0]));

// Tuned on GB10 with cold L2 (bench/test_turbo_w6a8 on rank2.kimi, results/turbo_w6a8/):
//   M <= 16: K <= 1024 (kv_b) -> WN2_WK4; large N*K (qkvg, o_proj, lm_head) -> WK16; else (TP6 MoE, q_b) -> WK8.
//   M 17..32: N >= 8192 (qkvg, lm_head) -> WN2_WK4 (WK8/WK16 lose 20-55% there); small N with 2048 < K < 7168
//             (TP6 MoE up_proj 1184 x 3584) -> WN1_WK4_KU2 (26.43 us vs 32.61 us for WK8); else -> WK8.
//   M 33..64: K <= 2048 (o_proj, q_b, kv_b) -> WN2_WK4; else (qkvg, MoE, lm_head) -> WK16.
int default_cfg(uint64_t total_n, uint32_t K, uint32_t m) {
    if (m > 2u * KIMI_MAX_DECODE_M) return (K <= 2048u) ? 3 : 2;
    if (m > KIMI_MAX_DECODE_M) {
        if (total_n >= 8192u) return 3;
        if (total_n <= 2048u && K > 2048u && K < 7168u) return 4;
        return 0;
    }
    if (K <= 1024u) return 3;
    if (total_n >= 4096u && K >= 2048u) return 2;
    return 0;
}

}  // namespace

// ============================================================================
// Public API
// ============================================================================
bool launch_turbo_quant_l1_to_w6(const uint8_t* w8, const uint8_t* s8, uint8_t* w6, uint8_t* s6,
                                 uint32_t N, uint32_t K, cudaStream_t stream, uint32_t* d_bad)
{
    if (!w8 || !s8 || !w6 || !s6 || N == 0u || (N & 7u) != 0u || K < 64u || (K & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(w8) & 15u) != 0u || (reinterpret_cast<uintptr_t>(w6) & 7u) != 0u) {
        return false;
    }
    const uint64_t threads = uint64_t(N) * (K >> 6u);
    const uint64_t blocks = (threads + 127ull) / 128ull;
    if (blocks > 0x7FFFFFFFull) return false;
    turbo_quant_l1_to_w6_kernel<<<uint32_t(blocks), 128, 0, stream>>>(w8, s8, w6, s6, N, K, d_bad);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_turbo_expand_w6_to_l1(const uint8_t* w6, uint8_t* w8, uint32_t N, uint32_t K, cudaStream_t stream)
{
    if (!w6 || !w8 || N == 0u || (N & 7u) != 0u || K < 64u || (K & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(w8) & 15u) != 0u) {
        return false;
    }
    const uint64_t total = uint64_t(N) * (K >> 6u);
    const uint64_t blocks = (total + 255ull) / 256ull;
    if (blocks > 0x7FFFFFFFull) return false;
    turbo_expand_w6_to_l1_kernel<<<uint32_t(blocks), 256, 0, stream>>>(w6, w8, total);
    return cudaGetLastError() == cudaSuccess;
}

#if KIMI_W6A8_REG80
cudaError_t turbo_w6_reference_chunk(const uint8_t* xq, const uint8_t* xs, const W6Seg* segs, uint32_t num_segs,
                                     uint32_t K, const KimiStepState* state, uint32_t m, cudaStream_t stream, int cfg) {
    if (cfg < 0 || cfg >= kNumW6Cfgs || num_segs == 0 || num_segs > 8) return cudaErrorInvalidValue;
    return kW6Cfgs[cfg].reference(xq, xs, segs, num_segs, K, state, m, stream);
}
#if KIMI_W6A8_REG80_CHECK
cudaError_t turbo_w6_check_counts(W6CheckCounts* h) { return cudaMemcpyFromSymbol(h, w6_counts, sizeof(*h)); }
#endif
#endif

int turbo_w6a8_gemv_num_cfgs() { return kNumW6Cfgs; }

const char* turbo_w6a8_gemv_cfg_name(int cfg) {
    return (cfg >= 0 && cfg < kNumW6Cfgs) ? kW6Cfgs[cfg].name : "auto";
}

int turbo_w6a8_gemv_cfg_wk(int cfg) { return (cfg >= 0 && cfg < kNumW6Cfgs) ? kW6Cfgs[cfg].wk : 0; }

int turbo_w6a8_gemv_default_cfg(uint32_t total_n, uint32_t K, uint32_t m) { return default_cfg(total_n, K, m); }

cudaError_t launch_w6a8_gemv_multi_err(const uint8_t* xq, const uint8_t* xs, const W6Seg* segs, uint32_t num_segs,
                                       uint32_t K, const KimiStepState* d_state, uint32_t explicit_m,
                                       cudaStream_t stream, int cfg)
{
    const uint32_t max_m = d_state ? KIMI_MAX_DECODE_M : KIMI_MAX_VERIFY_ROWS;
    // The kernel reads activations as 8-byte words (rows start at r * K, K % 64 == 0) and scale pairs as u16.
    if (!xq || !xs || !segs || num_segs == 0u || K < 64u || (K & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(xq) & 7u) != 0u || (reinterpret_cast<uintptr_t>(xs) & 1u) != 0u ||
        (!d_state && explicit_m == 0u) || explicit_m > max_m || cfg >= kNumW6Cfgs) {
        std::fprintf(stderr, "[w6a8] launch_w6a8_gemv_multi invalid args (num_segs=%u K=%u M=%u cfg=%d xq=%p xs=%p)\n",
                     num_segs, K, explicit_m, cfg, static_cast<const void*>(xq), static_cast<const void*>(xs));
        return cudaErrorInvalidValue;
    }
    uint64_t total_n = 0ull;
    for (uint32_t i = 0u; i < num_segs; i++) {
        const W6Seg& sg = segs[i];
        if (!sg.w6 || !sg.s6 || !sg.out || sg.N == 0u || (sg.N & 7u) != 0u ||
            (reinterpret_cast<uintptr_t>(sg.w6) & 7u) != 0u || (reinterpret_cast<uintptr_t>(sg.s6) & 1u) != 0u) {
            std::fprintf(stderr, "[w6a8] launch_w6a8_gemv_multi invalid seg[%u] (N=%u K=%u)\n", i, sg.N, K);
            return cudaErrorInvalidValue;
        }
        total_n += sg.N;
    }
    const W6ChunkFn fn = kW6Cfgs[cfg >= 0 ? cfg : default_cfg(total_n, K, d_state ? KIMI_MAX_DECODE_M : explicit_m)].fn;
    for (uint32_t off = 0u; off < num_segs; off += 8u) {
        const cudaError_t err = fn(xq, xs, segs + off, std::min(num_segs - off, 8u), K, d_state, explicit_m, stream);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[w6a8] launch_w6a8_gemv_multi chunk %u launch failed: %s\n", off / 8u,
                         cudaGetErrorString(err));
            return err;
        }
    }
    return cudaSuccess;
}

bool launch_w6a8_gemv_multi(const uint8_t* xq, const uint8_t* xs, const W6Seg* segs, uint32_t num_segs,
                            uint32_t K, const KimiStepState* d_state, uint32_t explicit_m,
                            cudaStream_t stream, int cfg)
{
    return launch_w6a8_gemv_multi_err(xq, xs, segs, num_segs, K, d_state, explicit_m, stream, cfg) == cudaSuccess;
}

}  // namespace kimi
