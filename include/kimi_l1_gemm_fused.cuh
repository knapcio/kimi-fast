// kimi_l1_gemm_fused.cuh — Prefill consumers of compressed dense weights (default-mode Z2B, --turbo W4 / W6) that
// rebuild the exact MXFP8 L1 tile bytes on chip, so no MXFP8 copy of a tensor ever round-trips through DRAM:
//
//   * l1f_gemm_tile: a 128 x 64 prefill GEMM tile. Every warp owns one of the tile's 8 weight row tiles (8 rows) and
//     rebuilds its panel p + 1 (8 rows x 64 K) into the SMEM B stage while the MMAs of panel p run. The rebuilt 16 B
//     of lane (g, t) are the bytes kimi_mxfp8_prefill_gemm_kernel stages for row g, bytes 16 t .. 16 t + 15, and every
//     output runs that kernel's m16n8k32 pair (kb0, kb1) per K = 64 step, in panel order, on identical operands, so
//     the result is bit-identical (0 ULP) with it and with the prefill_v7 L1-direct GEMMs on the MXFP8 source.
//   * l1f_v7_store: the per-warp shuffle permutation of repack_mxfp8_v7_kernel (prefill_v7/dense_mxfp8_v7.cu), so a
//     rebuilt panel is written straight into the prefill_v7 repacked layout.
//
// A B producer Prod provides (per warp; `live` and every call except decode are warp-uniform / warp-collective):
//   struct Regs; struct Loc;                 per-lane registers of one panel / decode inputs located from them
//   bool live;                               this warp's row tile exists (row tile < N / 8)
//   void load(uint32_t p, Regs&);            issue the loads of panel p (p < P; called only when live)
//   void locate(uint32_t p, const Regs&, Loc&);  warp-collective, panels in increasing order (only when live)
//   uint4 decode(const Regs&, const Loc&);   the 16 rebuilt E4M3 bytes of this lane
//   uint32_t sinit(uint32_t row);            row-constant scale state (row < N)
//   uint32_t spair(uint32_t row, uint32_t p, uint32_t st);  UE8M0 scales s(2p) | s(2p + 1) << 8 of row
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "kimi_ptx.cuh"

namespace kimi {

constexpr uint32_t kL1fBM = 128u;
constexpr uint32_t kL1fBN = 64u;  // 8 weight row tiles, one per warp

template <class Prod>
__device__ __forceinline__ void l1f_gemm_tile(Prod& pr, const uint8_t* __restrict__ xq,
                                              const uint8_t* __restrict__ xs, __nv_bfloat16* __restrict__ out,
                                              uint32_t ld, uint32_t N, uint32_t M, uint32_t K, uint32_t m_cta,
                                              uint32_t n_cta) {
    const uint32_t P = K >> 6u, KB = K >> 5u;
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t wy = warp >> 1u, wx = warp & 1u;
    const uint32_t g = lane >> 2u, t = lane & 3u;
    const bool odd = (lane & 1u) != 0u, lo = (t < 2u);

    __shared__ alignas(16) uint8_t sm_a[2][kL1fBM][64];  // XOR-swizzled 16 B segments (seg ^ (row & 3))
    __shared__ alignas(16) uint8_t sm_b[2][8][512];      // L1 tile bytes of each weight row tile
    __shared__ alignas(4) uint8_t  sm_sa[2][kL1fBM][2];
    __shared__ alignas(4) uint8_t  sm_sb[2][kL1fBN][2];

    // Scales of step p: threads 0..127 activation rows, 128..191 weight rows (loaded early, stored late).
    const uint32_t srow = threadIdx.x - 128u;
    const uint32_t sn = n_cta + srow;
    const bool sb_live = threadIdx.x >= 128u && threadIdx.x < 128u + kL1fBN && sn < N;
    const uint32_t sstate = sb_live ? pr.sinit(sn) : 0u;
    auto load_scales = [&](uint32_t p) -> uint32_t {
        if (threadIdx.x < 128u) {
            const uint32_t gr = m_cta + threadIdx.x;
            return (gr < M) ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(xs + uint64_t(gr) * KB + 2u * p)))
                            : 0x7F7Fu;
        }
        return sb_live ? pr.spair(sn, p, sstate) : 0x7F7Fu;
    };
    auto store_scales = [&](uint32_t st, uint32_t v) {
        if (threadIdx.x < 128u) {
            *reinterpret_cast<uint16_t*>(&sm_sa[st][threadIdx.x][0]) = uint16_t(v);
        } else if (threadIdx.x < 128u + kL1fBN) {
            *reinterpret_cast<uint16_t*>(&sm_sb[st][srow][0]) = uint16_t(v);
        }
    };
    auto load_a = [&](uint32_t st, uint32_t p) {
#pragma unroll
        for (uint32_t c = 0u; c < 2u; c++) {
            const uint32_t idx = threadIdx.x + c * 256u;
            const uint32_t r = idx >> 2u, sg = idx & 3u;
            const uint32_t gr = m_cta + r;
            uint8_t* dst = &sm_a[st][r][(sg ^ (r & 3u)) * 16u];
            if (gr < M) cp_async16(dst, xq + uint64_t(gr) * K + uint64_t(p) * 64u + sg * 16u);
            else        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_commit();
    };
    auto store_b = [&](uint32_t st, const typename Prod::Regs& r, const typename Prod::Loc& l) {
        const uint4 v = pr.live ? pr.decode(r, l) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sm_b[st][warp][lane * 16u]) = v;
    };

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 4; ni++) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const uint32_t seg0 = t & 1u, seg1 = 2u + (t & 1u), h8 = (t >> 1u) * 8u;
    auto mma_step = [&](uint32_t st) {
        uint2 a0_0[2], a1_0[2], a0_1[2], a1_1[2];
        uint32_t sfa0[2], sfa1[2];
#pragma unroll
        for (uint32_t mi = 0u; mi < 2u; mi++) {
            const uint32_t r0 = wy * 32u + mi * 16u + g, r1 = r0 + 8u;
            a0_0[mi] = *reinterpret_cast<const uint2*>(&sm_a[st][r0][((seg0 ^ (r0 & 3u)) << 4u) + h8]);
            a1_0[mi] = *reinterpret_cast<const uint2*>(&sm_a[st][r1][((seg0 ^ (r1 & 3u)) << 4u) + h8]);
            a0_1[mi] = *reinterpret_cast<const uint2*>(&sm_a[st][r0][((seg1 ^ (r0 & 3u)) << 4u) + h8]);
            a1_1[mi] = *reinterpret_cast<const uint2*>(&sm_a[st][r1][((seg1 ^ (r1 & 3u)) << 4u) + h8]);
            const uint32_t sr = odd ? r1 : r0;
            sfa0[mi] = uint32_t(sm_sa[st][sr][0]);
            sfa1[mi] = uint32_t(sm_sa[st][sr][1]);
        }
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ni++) {
            const uint32_t t8 = wx * 4u + ni;
            const uint32_t sfb0 = uint32_t(sm_sb[st][t8 * 8u + g][0]);
            const uint32_t sfb1 = uint32_t(sm_sb[st][t8 * 8u + g][1]);
            const uint4 w = *reinterpret_cast<const uint4*>(&sm_b[st][t8][g * 64u + t * 16u]);
            const uint32_t s0 = lo ? w.z : w.x;
            const uint32_t s1 = lo ? w.w : w.y;
            const uint32_t x0 = __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
            const uint32_t x1 = __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
            const uint32_t b0_0 = lo ? w.x : x0, b1_0 = lo ? w.y : x1;
            const uint32_t b0_1 = lo ? x0 : w.z, b1_1 = lo ? x1 : w.w;
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; mi++) {
                mma_mxfp8_m16n8k32(acc[mi][ni], a0_0[mi].x, a1_0[mi].x, a0_0[mi].y, a1_0[mi].y, b0_0, b1_0, sfa0[mi],
                                   sfb0);
                mma_mxfp8_m16n8k32(acc[mi][ni], a0_1[mi].x, a1_1[mi].x, a0_1[mi].y, a1_1[mi].y, b0_1, b1_1, sfa1[mi],
                                   sfb1);
            }
        }
    };

    // Prologue: stage 0 complete, registers of panels 1 and 2 in flight.
    typename Prod::Regs ra{}, rb{};
    typename Prod::Loc loc{};
    load_a(0u, 0u);
    store_scales(0u, load_scales(0u));
    if (pr.live) {
        pr.load(0u, ra);
        if (P > 1u) pr.load(1u, rb);
        pr.locate(0u, ra, loc);
    }
    store_b(0u, ra, loc);
    ra = rb;
    if (pr.live && P > 2u) pr.load(2u, rb);
    cp_async_wait<0>();
    __syncthreads();

    for (uint32_t p = 0u; p < P; p++) {
        const uint32_t st = p & 1u, nx = st ^ 1u;
        const bool more = (p + 1u < P);
        uint32_t sc = 0u;
        if (more) {
            load_a(nx, p + 1u);
            sc = load_scales(p + 1u);
            if (pr.live) pr.locate(p + 1u, ra, loc);
        }
        mma_step(st);
        if (more) {
            store_scales(nx, sc);
            store_b(nx, ra, loc);
            ra = rb;
            if (pr.live && p + 3u < P) pr.load(p + 3u, rb);
            cp_async_wait<0>();
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; mi++) {
        const uint32_t gr0 = m_cta + wy * 32u + mi * 16u + g, gr1 = gr0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ni++) {
            const uint32_t gc = n_cta + wx * 32u + ni * 8u + 2u * t;
            if (gc + 1u < N) {
                if (gr0 < M) {
                    *reinterpret_cast<uint32_t*>(out + uint64_t(gr0) * ld + gc) =
                        f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (gr1 < M) {
                    *reinterpret_cast<uint32_t*>(out + uint64_t(gr1) * ld + gc) =
                        f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
}

// Warp-collective: writes the rebuilt panel p of weight row tile r8 (lane's 16 L1 bytes in v) into the prefill_v7
// repacked weights w_v7 [N/128][K/64][rem_t8][2][32] uint2, with the exact shuffle permutation of
// repack_mxfp8_v7_kernel.
__device__ __forceinline__ void l1f_v7_store(uint2* __restrict__ w_v7, uint32_t N, uint32_t P, uint32_t r8,
                                             uint32_t p, const uint4& v, uint32_t lane) {
    const uint32_t n128 = r8 >> 4u, t8 = r8 & 15u;
    const uint32_t rem_t8 = (n128 >= (N >> 7u)) ? ((N >> 3u) & 15u) : 16u;
    const uint32_t g = lane >> 2u, seg = lane & 3u;
    const uint32_t src_k0 = (g << 2u) | (seg & 1u);
    const uint32_t src_k1 = (g << 2u) | (2u + (seg & 1u));
    const uint32_t x0 = __shfl_sync(0xFFFFFFFFu, v.x, src_k0);
    const uint32_t y0 = __shfl_sync(0xFFFFFFFFu, v.y, src_k0);
    const uint32_t z0 = __shfl_sync(0xFFFFFFFFu, v.z, src_k0);
    const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, v.w, src_k0);
    const uint32_t x1 = __shfl_sync(0xFFFFFFFFu, v.x, src_k1);
    const uint32_t y1 = __shfl_sync(0xFFFFFFFFu, v.y, src_k1);
    const uint32_t z1 = __shfl_sync(0xFFFFFFFFu, v.z, src_k1);
    const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, v.w, src_k1);
    const uint32_t kb0_0 = (seg < 2u) ? x0 : z0, kb0_1 = (seg < 2u) ? y0 : w0;
    const uint32_t kb1_0 = (seg < 2u) ? x1 : z1, kb1_1 = (seg < 2u) ? y1 : w1;
    const uint32_t o0 = __shfl_xor_sync(0xFFFFFFFFu, kb0_0, 1);
    const uint32_t o1 = __shfl_xor_sync(0xFFFFFFFFu, kb0_1, 1);
    const uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, kb1_0, 1);
    const uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, kb1_1, 1);
    if ((lane & 1u) == 0u) {
        uint4* d = reinterpret_cast<uint4*>(w_v7 + size_t(n128) * P * 1024u + size_t(p) * rem_t8 * 64u +
                                            size_t(t8) * 64u);
        d[lane >> 1u]         = make_uint4(kb0_0, kb0_1, o0, o1);
        d[16u + (lane >> 1u)] = make_uint4(kb1_0, kb1_1, q0, q1);
    }
}

// Scale pair of weight row `row` at panel p into the prefill_v7 repacked scales ws_v7 [N/128][K/64][rem_n] uint16.
__device__ __forceinline__ void l1f_v7_store_scale(uint16_t* __restrict__ ws_v7, uint32_t N, uint32_t P, uint32_t row,
                                                   uint32_t p, uint32_t pair) {
    const uint32_t n128 = row >> 7u;
    const uint32_t rem_n = (n128 >= (N >> 7u)) ? (N & 127u) : 128u;
    ws_v7[size_t(n128) * P * 128u + size_t(p) * rem_n + (row & 127u)] = uint16_t(pair);
}

}  // namespace kimi
