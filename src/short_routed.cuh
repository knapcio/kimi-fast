#pragma once

#include "../include/kimi_fast.h"

namespace kimi {

constexpr bool short_decode_shape(uint32_t sequences, bool prefill, uint32_t rows, uint32_t committed) {
    return sequences == 1u && !prefill && rows >= 1u && rows <= 12u &&
           uint64_t(committed) + rows <= KIMI_IDX_KEEP;
}

// The comparison vote is common to all ranks; release reports do not count as verifies.
inline bool short_check_due(bool release, bool compared, unsigned long long& steps) {
    if (release) return true;
    if (!compared) return false;
    ++steps;
    return steps == 1 || steps % 64 == 0;
}

}  // namespace kimi

#ifdef __CUDACC__
#include "kimi_kernels.cuh"
#include "../comm_v5/comm_decode_v5.cuh"

#if KIMI_C1_SHORT_UNFUSED
namespace kimi {

// Both recorders use the same consumer for the Down kernel's unfolded TP6 partials.
struct RoutedPartials {
    const CommV5DevMem& mem;
    const float* partials;
    const uint32_t* ids;
    const MoeDecodeWht* wht;
    float* fold;
    float* sum;
    const __nv_bfloat16* norm;
    uint8_t* quant;
    uint8_t* scales;
    const KimiStepState* state;
    uint32_t rows;
    cudaStream_t stream;
#if KIMI_C1_SHORT_UNFUSED_CHECK
    uint8_t* ref = nullptr;
    unsigned long long* counts = nullptr;
#endif

    void launch(bool short_decode, bool bf16_wire, const void* pf, uint32_t pf_bytes) const {
        constexpr auto slot = COMM_V5_SLOT_MOE_SHARED_AR;
        const auto* active = state ? &state->active_rows : nullptr;
        const auto* mask = moe_dec_postwht_mask(wht);
        if (bf16_wire) {
            kimi_comm_v5_ar_bf16w_routed_norm_quant_fused(&mem, partials, ids, mask, nullptr, norm, quant,
                scales, nullptr, rows, active, slot, pf, pf_bytes, stream);
        } else if (short_decode) {
            launch_short_routed_fold(partials, ids, fold, state, rows, rows * KIMI_TOP_K, mask, stream);
            kimi_comm_v5_ar_f32_plain_fused(&mem, fold, sum, rows * KIMI_ROUTED_HIDDEN, slot, pf, pf_bytes, stream);
            launch_routed_norm_quant(sum, norm, quant, scales, state, rows, stream);
#if KIMI_C1_SHORT_UNFUSED_CHECK
            if (ref) {
                kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(&mem, partials, ids, mask, norm, ref,
                    ref + kShortRefScaleOffset, rows, active, slot, nullptr, 0u, stream);
                launch_compare_short_routed(ref, quant, scales, state, rows, counts, stream);
            }
#endif
        } else {
            kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(&mem, partials, ids, mask, norm, quant,
                scales, rows, active, slot, pf, pf_bytes, stream);
        }
    }
};

}  // namespace kimi
#endif
#endif
