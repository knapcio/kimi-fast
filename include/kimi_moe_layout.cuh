// kimi_moe_layout.cuh — Device view of the routed MoE expert blob for both layouts (kimi_moe_compact_scales.h).
//
// Every kernel that reads expert blobs takes `bool COMPACT` as a template parameter. COMPACT = false keeps the
// exact full-layout addressing (same constants, same loads); COMPACT = true uses the 1,035,520 B stride and
// rebuilds any per-column gate_su / up_su / down_sv value bit-exactly from its block value and the layer sign
// tail, so both layouts feed the arithmetic identical F16 operands.
#pragma once

#include "kimi_fast.h"
#include "kimi_moe_compact_scales.h"
#include <cuda_fp16.h>
#include <stdint.h>

namespace kimi {

static_assert(moe_cs::kExperts == KIMI_EXPERTS && moe_cs::kCodesBytes == KIMI_EXPERT_CODES_BYTES &&
              moe_cs::kFullScalesBytes == KIMI_EXPERT_SCALES_BYTES && moe_cs::kFullStride == KIMI_EXPERT_STRIDE_BYTES &&
              moe_cs::kCols == KIMI_ROUTED_HIDDEN,
              "kimi_moe_compact_scales.h must match kimi_fast.h");

template <bool COMPACT>
struct MoeBlobLayout {
    static constexpr uint32_t STRIDE  = COMPACT ? moe_cs::kCompactStride : uint32_t(KIMI_EXPERT_STRIDE_BYTES);
    // Per-hidden scale tables (halves from the scale base, blob + 3 * KIMI_EXPERT_CODES_BYTES).
    static constexpr uint32_t GATE_SV = COMPACT ? moe_cs::kCsGateSv : moe_cs::kFullGateSv;
    static constexpr uint32_t UP_SV   = COMPACT ? moe_cs::kCsUpSv   : moe_cs::kFullUpSv;
    static constexpr uint32_t DOWN_SU = COMPACT ? moe_cs::kCsDownSu : moe_cs::kFullDownSu;
};

// Signed per-column tables of the compact record: which block values and which sign mask rebuild them.
enum : uint32_t {
    MOE_CS_GATE_SU = 0u,  // block values at halves 2b,      signs.in
    MOE_CS_UP_SU   = 1u,  // block values at halves 2b + 1,  signs.in
    MOE_CS_DOWN_SV = 2u,  // block values at halves 56 + b,  signs.out
};

__device__ __forceinline__ const uint32_t* moe_cs_mask(const uint8_t* moe_blobs, uint32_t table) {
    return reinterpret_cast<const uint32_t*>(moe_blobs + moe_cs::kSignTailOff) +
           (table == MOE_CS_DOWN_SV ? moe_cs::kMaskWords : 0u);
}

// Full-layout scale table pointer, `tab` halves from the scale base `sc`. Only the full instantiation forms it:
// in a compact expert that offset lies past the 3,328 B record (for the last expert, past the layer). COMPACT
// code reads those tables through the moe_cs_* accessors and gets nullptr here.
template <bool COMPACT>
__device__ __forceinline__ const __half* moe_full_scale_ptr(const __half* sc, uint32_t tab) {
    if constexpr (COMPACT) {
        (void)sc; (void)tab;
        return nullptr;
    } else {
        return sc + tab;
    }
}

// F16 bits of block value `blk` (column 128 * blk) of a compact table. `sc` = blob + 3 * KIMI_EXPERT_CODES_BYTES.
__device__ __forceinline__ uint16_t moe_cs_block_bits(const __half* sc, uint32_t table, uint32_t blk) {
    const uint32_t idx = (table == MOE_CS_DOWN_SV) ? moe_cs::kMagDown + blk : moe_cs::kMagGateUp + 2u * blk + table;
    return __ldg(reinterpret_cast<const unsigned short*>(sc) + idx);
}

// {gate_su, up_su} block values of block `blk` as one half2 (the decode magnitude record's pair).
__device__ __forceinline__ __half2 moe_cs_gate_up_block(const __half* sc, uint32_t blk) {
    return __ldg(reinterpret_cast<const __half2*>(sc) + blk);
}

// Per-CTA shared copy of a compact layer's signs.in mask. Only COMPACT instantiations reference it, so full-layout
// kernels allocate nothing. Fill with moe_cs_stage_in_mask before the kernel's first __syncthreads.
__device__ __forceinline__ uint32_t* moe_cs_smem_in_mask() {
    __shared__ uint32_t mask[moe_cs::kMaskWords];
    return mask;
}

__device__ __forceinline__ void moe_cs_stage_in_mask(const uint8_t* moe_blobs, uint32_t tid) {
    if (tid < moe_cs::kMaskWords) moe_cs_smem_in_mask()[tid] = __ldg(moe_cs_mask(moe_blobs, MOE_CS_GATE_SU) + tid);
}

// Per-CTA shared copy of the current compact expert's 28 {gate_su, up_su} block-value pairs (decode baseline FC1;
// staged per task before the task's first __syncthreads).
__device__ __forceinline__ __half2* moe_cs_smem_gate_up() {
    __shared__ __half2 gate_up[moe_cs::kBlocks];
    return gate_up;
}

// signs.in bits of columns col .. col + 3 (col % 4 == 0).
__device__ __forceinline__ uint32_t moe_cs_in_nibble(const uint8_t* moe_blobs, uint32_t col) {
    return (__ldg(moe_cs_mask(moe_blobs, MOE_CS_GATE_SU) + (col >> 5u)) >> (col & 31u)) & 0xFu;
}

// Columns col .. col + 3 (col % 4 == 0) of a compact table, packed exactly like a uint2 load of the full table.
__device__ __forceinline__ uint2 moe_cs_scale4(const uint8_t* moe_blobs, const __half* sc, uint32_t table, uint32_t col) {
    const uint32_t b0   = moe_cs_block_bits(sc, table, col >> 7u);
    const uint32_t nib  = (__ldg(moe_cs_mask(moe_blobs, table) + (col >> 5u)) >> (col & 31u)) & 0xFu;
    const uint32_t pair = b0 * 0x10001u;
    return make_uint2(pair ^ ((nib & 1u) << 15u) ^ ((nib & 2u) << 30u),
                      pair ^ ((nib & 4u) << 13u) ^ ((nib & 8u) << 28u));
}

// gate_su and up_su columns col .. col + 3 together: both share the signs.in mask word (one load, one nibble)
// and the block values are one half2 load.
__device__ __forceinline__ void moe_cs_su4_pair(const uint8_t* moe_blobs, const __half* sc, uint32_t col,
                                                uint2& gsu, uint2& usu) {
    const uint32_t nib = moe_cs_in_nibble(moe_blobs, col);
    const uint32_t f0  = ((nib & 1u) << 15u) ^ ((nib & 2u) << 30u);
    const uint32_t f1  = ((nib & 4u) << 13u) ^ ((nib & 8u) << 28u);
    const uint32_t gu  = __ldg(reinterpret_cast<const unsigned int*>(sc) + (col >> 7u));
    const uint32_t g   = (gu & 0xFFFFu) * 0x10001u;
    const uint32_t u   = (gu >> 16u) * 0x10001u;
    gsu = make_uint2(g ^ f0, g ^ f1);
    usu = make_uint2(u ^ f0, u ^ f1);
}

}  // namespace kimi
