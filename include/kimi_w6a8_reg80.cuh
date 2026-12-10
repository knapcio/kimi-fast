// Narrow W6A8 GEMV register budget and optional device-side parity counters.
#pragma once

// Shorten the packed-weight pipeline for one 16-row activation tile.
#ifndef KIMI_W6A8_REG80
#define KIMI_W6A8_REG80 0
#endif
// Replay the original pipeline in the CTA and compare every stored BF16 bit.
#ifndef KIMI_W6A8_REG80_CHECK
#define KIMI_W6A8_REG80_CHECK 0
#endif

#if KIMI_W6A8_REG80
#include <cuda_runtime.h>
#include <stdint.h>
#if KIMI_W6A8_REG80_CHECK
#include <cuda_bf16.h>
#endif

namespace kimi {
// A warp receives registers in units of 256 (eight per lane). Exclude the next
// allocation above 80 by asking ptxas for one more CTA than fits at 88.
constexpr int w6_reg80_min_blocks(int threads) { return 65536 / (threads * 88) + 1; }
static_assert(w6_reg80_min_blocks(128) == 6 && w6_reg80_min_blocks(256) == 3 && w6_reg80_min_blocks(512) == 2);

#if KIMI_W6A8_REG80_CHECK
struct W6CheckCounts {
    unsigned long long outputs, mismatches;
};
cudaError_t turbo_w6_check_counts(W6CheckCounts* h);
namespace dspark { cudaError_t draft_w6_check_counts(W6CheckCounts* h); }

#ifdef __CUDACC__
// Reference and candidate CTAs visit the same output indices in the same threads.
enum class W6Store { output, reference, compare };

template <W6Store Mode>
__device__ __forceinline__ void w6_store(W6CheckCounts& counts, uint16_t* ref, uint32_t idx,
                                          __nv_bfloat16* out, __nv_bfloat16 value) {
    if constexpr (Mode == W6Store::reference) {
        ref[idx] = __bfloat16_as_ushort(value);
    } else {
        if constexpr (Mode == W6Store::compare) {
            const unsigned int lanes = __activemask();
            const unsigned int bad = __ballot_sync(lanes, ref[idx] != __bfloat16_as_ushort(value));
            if ((threadIdx.x & 31u) == unsigned(__ffs(lanes) - 1)) {
                atomicAdd(&counts.outputs, __popc(lanes));
                if (bad) atomicAdd(&counts.mismatches, __popc(bad));
            }
        }
        *out = value;
    }
}
#endif
#endif
}  // namespace kimi
#endif
