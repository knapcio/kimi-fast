// kimi_turbo_w6a8.cuh — MXFP6 W6 weight tiles (E2M3 + UE8M0 / 32) for MXFP8 E4M3 activations on sm_121a.
//
// Bit-exact format helpers shared by the GPU quantizer and host test references. Same tile layout and helpers as
// the --turbo W6A8 prototype (branch feat/turbo-w6a8-fp6); here they back the draft-only W6A8 DSpark layers
// (dspark_tree/), which never change the verified target distribution.
//
// Hardware path: Blackwell sm_121a
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0
// A = the existing MXFP8 activations (E4M3 + UE8M0 / 32), unchanged.
// B = E2M3 weights + UE8M0 / 32. Register layout (verified on GB10 silicon):
//     one 6-bit code per byte in bits [5:0]; b0 byte i = K index 4t + i, b1 byte i = K index 16 + 4t + i of
//     column g (lane = 4g + t); bits [7:6] of every byte are ignored by the hardware.
//
// E2M3 (s e1 e0 m2 m1 m0, bias 1): subnormals 0.125 .. 0.875, normals 1.0 .. 7.5. Its 3-bit mantissa equals E4M3's,
// so every E4M3 value in the top three binades of a block is kept exactly, and every E2M3 value is an E4M3 value
// (W6 -> MXFP8 expansion is exact with the scales reused unchanged).
//
// W6 tile layout (replaces the MXFP8 L1 tile W[N/8][K/64][8][64]), 4 + 2 bit planes, 384 B per 8x64 tile:
//   bytes [  0, 256): low plane  LO[8 rows g][4 lanes t][8 bytes]  = the W4 tile layout holding code bits [3:0]
//   bytes [256, 384): high plane HI[8 rows g][4 lanes t][4 bytes]  = code bits [5:4]
//   Lane (g, t) loads one 8-byte LO word pair and one 4-byte HI word per tile (both coalesced across the warp).
//   LO word b (b = 0, 1 = 32-K block b of the tile), byte i:
//     low nibble  = bits [3:0] of K index  b*32 + off(t) + i
//     high nibble = bits [3:0] of K index  b*32 + off(t) + 4 + i,      off(t) = 16*(t & 1) + 8*(t >> 1)
//   HI word, byte i, bits [2j+1 : 2j] = bits [5:4] of K index  (j >> 1)*32 + off(t) + 4*(j & 1) + i   (j = 0..3)
//   so the four m16n8k32 B registers of a K=64 step are
//     b00 = LO.x | HI << 4,  b01 = LO.x >> 4 | HI << 2,  b10 = LO.y | HI,  b11 = LO.y >> 4 | HI >> 2
//   each merged with one LOP3 (low nibble from LO, bits [5:4] from HI, bits [7:6] don't care).
// Scales: UE8M0 S6[N][K/32] row-major, the same shape and layout as the MXFP8 scale tensor.
// Footprint: N*K*3/4 + N*K/32 bytes = 6.25 bits/weight (MXFP8: 8.25, W4A8: 4.25).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "kimi_turbo.cuh"

namespace kimi {

constexpr uint32_t kW6TileBytes = 384u;  // one 8 x 64 tile: 256 B low plane + 128 B high plane
constexpr uint32_t kW6HiOffset  = 256u;

// ---------------------------------------------------------------------------------------------
// Bit-exact host/device helpers (shared by the GPU quantizer and the host test reference).
// ---------------------------------------------------------------------------------------------

// E2M3 magnitude code (0..31) -> magnitude in units of 1/8 (0..60).
__host__ __device__ __forceinline__ int32_t turbo_e2m3_mag8(uint32_t code) {
    code &= 31u;
    return (code < 16u) ? int32_t(code) : (code < 24u) ? int32_t(2u * code - 16u) : int32_t(4u * code - 64u);
}

// Round-to-nearest-even E2M3 magnitude code of x * 2^-d, saturating at 7.5.
// x is in units of 2^-14 and -11 <= d <= 7 (callers guarantee it), so every step is a power-of-two shift.
__host__ __device__ __forceinline__ uint32_t turbo_e2m3_code(int32_t x, int32_t d) {
    const int32_t u = int32_t(1) << (d + 11);              // 0.125 * 2^d in units of 2^-14
    const int32_t k = (x >= 32 * u) ? 2 : (x >= 16 * u) ? 1 : 0;  // grid step u << k
    const int32_t sh = d + 11 + k;
    int32_t n = x >> sh;
    if (sh > 0) {
        const int32_t rem = x & ((int32_t(1) << sh) - 1);
        const int32_t half = int32_t(1) << (sh - 1);
        n += (rem > half || (rem == half && (n & 1))) ? 1 : 0;
    }
    int32_t v = n << k;  // magnitude in units of u, 0..64
    v = (v > 60) ? 60 : v;
    return uint32_t((v < 16) ? v : (v < 32) ? 16 + ((v - 16) >> 1) : 24 + ((v - 32) >> 2));
}

// Re-quantizes one 32-element MXFP8 block (E4M3 bytes + UE8M0 scale) to MXFP6 (E2M3 codes + UE8M0 scale).
// The new exponent is the smallest one that needs no clipping (max |x| / 2^d <= 7.5), which keeps the top three
// binades of the block exact. q8 = the 32 E4M3 bytes as 8 little-endian words; `blk` is the block's position
// (0, 1) inside its 64-K tile. lo[t] receives the LO word of lane t for this block (overwritten); hi[t] gets this
// block's 16 HI bits OR-ed in (callers zero it before block 0). Returns the new UE8M0 scale.
__host__ __device__ inline uint8_t turbo_w6_quant_block32(const uint32_t* q8, uint8_t s8, uint32_t blk,
                                                         uint32_t* lo, uint32_t* hi) {
    int32_t x[32];  // |value| in units of 2^-14 (max 448 * 2^14 < 2^23)
    int32_t amax = 0;
    KIMI_TURBO_UNROLL
    for (int i = 0; i < 32; i++) {
        const int32_t q = turbo_e4m3_to_q9(uint8_t(q8[i >> 2] >> (8 * (i & 3))));
        x[i] = (q < 0 ? -q : q) << 5;
        amax = (x[i] > amax) ? x[i] : amax;
    }
    lo[0] = lo[1] = lo[2] = lo[3] = 0u;
    if (amax == 0) return s8;
    // e0 = smallest d with amax <= 7.5 * 2^d = 60 * 2^(d + 11); E4M3 amax in [2^-9, 448] gives -11 <= e0 <= 6.
    int32_t d = -11;
    while ((int64_t(60) << (d + 11)) < int64_t(amax)) d++;
    if (int32_t(s8) + d < 0) d = -int32_t(s8);            // coarser scale (no clipping); never hit by real weights
    if (int32_t(s8) + d > 254) d = 254 - int32_t(s8);     // finer scale (saturates); never hit by real weights
    KIMI_TURBO_UNROLL
    for (int i = 0; i < 32; i++) {
        const uint32_t neg  = (q8[i >> 2] >> (8 * (i & 3) + 7)) & 1u;
        const uint32_t mag  = turbo_e2m3_code(x[i], d);
        const uint32_t code = mag | ((neg && mag != 0u) ? 0x20u : 0u);
        // K index i of the block -> lane t = bit4 | bit3 << 1, byte i & 3, LO high nibble / HI field j for bit 2.
        const uint32_t t = uint32_t(((i >> 4) & 1) | (((i >> 3) & 1) << 1));
        const uint32_t byte = uint32_t(i & 3), h = uint32_t((i >> 2) & 1);
        lo[t] |= (code & 15u) << (8u * byte + 4u * h);
        hi[t] |= (code >> 4u) << (8u * byte + 2u * (2u * blk + h));
    }
    return uint8_t(int32_t(s8) + d);
}

// E2M3 code (sign << 5 | magnitude) -> E4M3 byte with the same value (exact).
__host__ __device__ __forceinline__ uint8_t turbo_e2m3_to_e4m3(uint32_t code) {
    const uint32_t mag = code & 31u;
    // Subnormals m/8 -> E4M3 {0, 2^-3, 2^-2, 1.5*2^-2, 2^-1, 1.25*2^-1, 1.5*2^-1, 1.75*2^-1}; normals add bias 6.
    const uint32_t sub = (0x36343230u >> (8u * (mag & 3u))) & 0xFFu;
    const uint32_t sub0 = (0x2C282000u >> (8u * (mag & 3u))) & 0xFFu;
    const uint32_t e4 = (mag >= 8u) ? (mag + 0x30u) : ((mag & 4u) ? sub : sub0);
    return uint8_t(e4 | ((code & 0x20u) ? 0x80u : 0u));
}

// E2M3 code of K index kk (0..63) of row g inside one 384-byte W6 tile.
__host__ __device__ __forceinline__ uint32_t turbo_w6_tile_code(const uint8_t* tile, uint32_t g, uint32_t kk) {
    const uint32_t blk = kk >> 5u;
    const uint32_t k32 = kk & 31u;
    const uint32_t t = ((k32 >> 4u) & 1u) | (((k32 >> 3u) & 1u) << 1u);
    const uint32_t j = k32 & 7u;
    const uint32_t byte = j & 3u, h = j >> 2u;
    const uint32_t lo = (tile[g * 32u + t * 8u + blk * 4u + byte] >> (4u * h)) & 15u;
    const uint32_t hi = (tile[kW6HiOffset + g * 16u + t * 4u + byte] >> (2u * (2u * blk + h))) & 3u;
    return lo | (hi << 4u);
}

}  // namespace kimi
