#pragma once

#include "../include/kimi_ptx.cuh"

namespace kimi_v7 {
namespace {

__device__ __forceinline__ uint32_t pf_bfe_u32(uint32_t src, uint32_t pos, uint32_t len) {
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(src), "r"(pos), "r"(len));
    return out;
}

__device__ __forceinline__ void pf_decode_tile_k1p5(
    const uint32_t* tw, const kimi::WordMap& wm, uint32_t frag[4])
{
    uint32_t a = tw[wm.i0];
    uint32_t b = tw[wm.i1];
    uint32_t hi = kimi::shf_l(b, a, wm.sh);
    frag[0] = kimi::decode_pmul1x_f16_int_f16x2(hi >> 12u);
    frag[2] = kimi::decode_pmul1x_f16_int_f16x2(pf_bfe_u32(hi, 9u, 20u));
    frag[1] = kimi::decode_pmul1x_f16_int_f16x2(pf_bfe_u32(hi, 6u, 20u));
    frag[3] = kimi::decode_pmul1x_f16_int_f16x2(pf_bfe_u32(hi, 3u, 20u));
}

__device__ __forceinline__ void ldmatrix_x2_b16(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    uint32_t out;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
#else
    const __half2 ha = __halves2half2(__ushort_as_half(static_cast<unsigned short>(a & 0xFFFFu)),
                                      __ushort_as_half(static_cast<unsigned short>(a >> 16u)));
    const __half2 hb = __halves2half2(__ushort_as_half(static_cast<unsigned short>(b & 0xFFFFu)),
                                      __ushort_as_half(static_cast<unsigned short>(b >> 16u)));
    const __half2 hc = __hmul2(ha, hb);
    return static_cast<uint32_t>(__half_as_ushort(__low2half(hc))) |
           (static_cast<uint32_t>(__half_as_ushort(__high2half(hc))) << 16u);
#endif
}

#if KIMI_PREFILL_ALPHA_ON_WEIGHTS
// The pre-WHT FC1 MMA with the alpha step as a template choice: token fragments (release) or the FP32 K-block
// partial (SCALE_BLOCK, --turbo). Without the switch moe_prefill_v7.cu keeps its own forms (with KIMI_PREFILL_TILE_REUSE).
template <uint32_t NT, bool SCALE_TOKENS>
__device__ __forceinline__ void pf_mma_k1p5_prewht_inner(
    const uint32_t* wtiles, const uint4* sm_b_u4, uint32_t alpha_h2, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc[][4])
{
    const uint32_t ld_r = lane & 7u;
    const uint32_t ld_m = (lane >> 3u) & 1u;
    const uint32_t ld_t = lane >> 4u;
    uint32_t fa_cur[4];
    pf_decode_tile_k1p5(wtiles + j * 12u, wm, fa_cur);
#pragma unroll
    for (uint32_t u = 0u; u < 8u; u++) {
        uint32_t fa_nxt[4];
        if (u + 1u < 8u) pf_decode_tile_k1p5(wtiles + ((u + 1u) * 8u + j) * 12u, wm, fa_nxt);
        const uint32_t ld_swz = ((u << 1u) + ld_m) ^ ld_r;
        const uint4* b_u2 = sm_b_u4 + (ld_r << 4u) + ld_swz;
        const uint4* b_u4 = b_u2 + (ld_t << 7u);
#pragma unroll
        for (uint32_t ti = 0u; ti + 1u < NT; ti += 2u) {
            uint32_t fb0[2], fb1[2];
            ldmatrix_x4_b16(fb0[0], fb0[1], fb1[0], fb1[1], b_u4 + (ti << 7u));
            if constexpr (SCALE_TOKENS) {
                fb0[0] = mul_f16x2(fb0[0], alpha_h2);
                fb0[1] = mul_f16x2(fb0[1], alpha_h2);
            }
            kimi::mma_m16n8k16_f16(acc[ti], fa_cur, fb0);
            if constexpr (SCALE_TOKENS) {
                fb1[0] = mul_f16x2(fb1[0], alpha_h2);
                fb1[1] = mul_f16x2(fb1[1], alpha_h2);
            }
            kimi::mma_m16n8k16_f16(acc[ti + 1u], fa_cur, fb1);
        }
        if constexpr ((NT & 1u) != 0u) {
            constexpr uint32_t ti_last = NT - 1u;
            uint32_t fb[2];
            ldmatrix_x2_b16(fb[0], fb[1], b_u2 + (ti_last << 7u));
            if constexpr (SCALE_TOKENS) {
                fb[0] = mul_f16x2(fb[0], alpha_h2);
                fb[1] = mul_f16x2(fb[1], alpha_h2);
            }
            kimi::mma_m16n8k16_f16(acc[ti_last], fa_cur, fb);
        }
        if (u + 1u < 8u) {
            fa_cur[0] = fa_nxt[0]; fa_cur[1] = fa_nxt[1];
            fa_cur[2] = fa_nxt[2]; fa_cur[3] = fa_nxt[3];
        }
    }
}

template <uint32_t NT, bool SCALE_BLOCK>
__device__ __forceinline__ void pf_mma_k1p5_prewht_sub(
    const uint32_t* wtiles, const uint4* sm_b_u4, uint32_t alpha_h2, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc[][4])
{
    if constexpr (SCALE_BLOCK) {
        // Alpha varies by expert, gate/up half and kb. Only this 128-column subtotal is scaled.
        float block[NT][4] = {};
        pf_mma_k1p5_prewht_inner<NT, false>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, block);
        const float alpha = __half2float(__ushort_as_half(static_cast<unsigned short>(alpha_h2)));
#pragma unroll
        for (uint32_t ti = 0u; ti < NT; ++ti) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[ti][i] = __fmaf_rn(alpha, block[ti][i], acc[ti][i]);
        }
    } else {
        pf_mma_k1p5_prewht_inner<NT, true>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc);
    }
}

template <bool SCALE_BLOCK>
__device__ __forceinline__ void pf_mma_k1p5_prewht_dispatch(
    uint32_t ati, const uint32_t* wtiles, const uint4* sm_b_u4, uint32_t alpha_h2, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc[][4])
{
    switch (ati) {
        case 1u: pf_mma_k1p5_prewht_sub<1u, SCALE_BLOCK>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 2u: pf_mma_k1p5_prewht_sub<2u, SCALE_BLOCK>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 3u: pf_mma_k1p5_prewht_sub<3u, SCALE_BLOCK>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 4u: pf_mma_k1p5_prewht_sub<4u, SCALE_BLOCK>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 5u: pf_mma_k1p5_prewht_sub<5u, SCALE_BLOCK>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 6u: pf_mma_k1p5_prewht_sub<6u, SCALE_BLOCK>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 7u: pf_mma_k1p5_prewht_sub<7u, SCALE_BLOCK>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 8u: pf_mma_k1p5_prewht_sub<8u, SCALE_BLOCK>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 9u: pf_mma_k1p5_prewht_sub<9u, SCALE_BLOCK>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        default: pf_mma_k1p5_prewht_sub<10u, SCALE_BLOCK>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
    }
}

#endif  // KIMI_PREFILL_ALPHA_ON_WEIGHTS

}  // namespace
}  // namespace kimi_v7
