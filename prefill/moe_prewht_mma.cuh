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


}  // namespace
}  // namespace kimi_v7
