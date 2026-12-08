// dspark_w6_quant.cu — Draft-only boot quantizer for the W6A8 DSpark layers (MXFP8 L1 tiles -> MXFP6 W6 tiles).
// Kept in its own translation unit: compiling the (non-forceinline) block quantizer next to the GEMV kernels in
// dspark_kernels.cu perturbs their sm_121a code generation.
#include "dspark_kernels.cuh"
#include "../include/kimi_turbo_w6a8.cuh"

namespace kimi::dspark {

namespace {

// Draft-only boot quantizer: MXFP8 L1 tiles -> W6 tiles (bit-exact with kimi::turbo_w6_quant_block32), one thread
// per (row, 64-K tile) so both 32-K blocks share the lane's HI word. Raises *bad for an E4M3 NaN byte or a reserved
// 0xff scale, which dspark_tree_init rejects instead of turning NaNs into finite draft weights.
__global__ __launch_bounds__(128)
void dspark_quant_w6_kernel(const uint8_t* __restrict__ w8, const uint8_t* __restrict__ s8,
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

}  // namespace

bool launch_dspark_quant_w6(const uint8_t* w8, const uint8_t* s8, uint8_t* w6, uint8_t* s6,
                            uint32_t N, uint32_t K, uint32_t* d_bad, cudaStream_t stream)
{
    if (!w8 || !s8 || !w6 || !s6 || N == 0u || (N & 7u) != 0u || K < 64u || (K & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(w8) & 15u) != 0u || (reinterpret_cast<uintptr_t>(w6) & 7u) != 0u) {
        return false;
    }
    const uint64_t threads = uint64_t(N) * (K >> 6u);
    const uint64_t blocks = (threads + 127ull) / 128ull;
    if (blocks > 0x7FFFFFFFull) return false;
    dspark_quant_w6_kernel<<<uint32_t(blocks), 128, 0, stream>>>(w8, s8, w6, s6, N, K, d_bad);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace kimi::dspark
