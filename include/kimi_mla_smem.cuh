// kimi_mla_smem.cuh — shared-memory layout of the key latent staged by the absorbed MLA attention kernels
// (ctx_v6/tree_mla_paged.cu, src/kernels_kda_mla.cu).
//
// These kernels convert one 576-dim key to FP32 in shared memory per iteration and lane l of every warp then
// reads latent floats [16l, 16l + 16) as four 16-byte loads at word l * pitch + 4j. A 16-byte load is served
// in four phases of 8 lanes. With the dense pitch of 16 the 8 lanes of a phase start at banks 0 and 16 only, so
// 4 lanes share each bank group: 4 wavefronts per phase, 16 per load instead of 4. Pitch 20 keeps the 16-byte
// alignment and the 8 lanes start at banks 0, 20, 8, 28, 16, 4, 24, 12, which covers all 32 banks once. An odd
// pitch would also spread the banks but breaks the alignment and turns each 16-byte load into four 4-byte loads.
// The padded layout holds the same values and every kernel keeps its FMA order, so outputs are bit-identical.
#pragma once

#include <stdint.h>

// 1 = padded 20-float pitch (default since v1.5.1), 0 = dense 16-float pitch.
#ifndef KIMI_MLA_SMEM_PITCH17
#define KIMI_MLA_SMEM_PITCH17 1
#endif

constexpr bool KIMI_MLA_LAT_PAD = (KIMI_MLA_SMEM_PITCH17 != 0);

template <bool Pad>
struct MlaLatSmem {
    static constexpr uint32_t PITCH  = Pad ? 20u : 16u;   // floats per lane slice
    static constexpr uint32_t FLOATS = 32u * PITCH;       // shared array length for the 512-float latent

    // Thread tid (0..255) stages latent floats 2tid and 2tid + 1, which belong to lane slice tid / 8.
    __device__ __forceinline__ static uint32_t store_idx(uint32_t tid) {
        return Pad ? ((tid >> 3u) * PITCH + ((tid * 2u) & 15u)) : tid * 2u;
    }
};
