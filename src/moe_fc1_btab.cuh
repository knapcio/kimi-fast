// moe_fc1_btab.cuh — Algebraic FP16 B-table decode MoE FC1 (--turbo only, KIMI_TURBO_FC1_BTAB=1).
// Pre-packs WHT128(x * signs.in) / sqrt(128) ONCE per layer as m16n8k16 FP16 B-fragments (falling back to FP32
// replay per out-of-range / subnormal block), then scales each 128-dim tile's FP32 MMA accumulator by m_gate / m_up
// once per kb block instead of scaling and converting x_wht per expert task.
#pragma once

#include <stdint.h>

#ifndef KIMI_TURBO_FC1_BTAB
#define KIMI_TURBO_FC1_BTAB 0
#endif

namespace kimi {

// Used at every decode launch width (M = 1..16) so root-row arithmetic is width-invariant and prefix-cacheable
// under StartupDigest sched_ready bit 31.
constexpr bool moe_fc1_uses_packed(bool turbo, bool verified, uint32_t max_groups) {
    return turbo && verified && max_groups > 0u;
}

}  // namespace kimi

#if (KIMI_TURBO_FC1_BTAB || defined(KIMI_FC1_BTAB_AB_TEST)) && defined(__CUDACC__)
#include "kimi_kernels.cuh"

namespace kimi {

struct MoeFc1Mode {
    const MoeDecodeWht* wht;
    bool packed_fc1;
};

inline MoeFc1Mode moe_dec_fc1_mode(const MoeDecodeWht* wht, bool turbo, uint32_t max_groups) {
    return {wht, moe_fc1_uses_packed(turbo, moe_dec_prewht_on(wht), max_groups)};
}

void launch_moe_group_dispatch(
    const uint32_t* topk_ids, const float* topk_gates,
    ActiveExpertGroup* groups, uint32_t* d_num_groups,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream,
    MoeFc1Mode mode, const __nv_bfloat16* x_latent,
    const float* edv_path_prob = nullptr, uint32_t edv_max_u = 0u, bool edv_renorm = true
#if KIMI_TURBO_DECODE_DYNK
    , bool dynk = false
#if KIMI_TURBO_DECODE_DYNK_STATS
    , unsigned long long* dynk_counts = nullptr
#endif
#endif
    );

void launch_moe_tp6_k1p5_fc1_fused(
    const __nv_bfloat16* x_latent, const uint8_t* moe_blobs,
    const ActiveExpertGroup* groups, const uint32_t* d_num_groups,
    uint32_t max_groups, uint32_t* down_btab, cudaStream_t stream,
    MoeFc1Mode mode, MoeLayout layout = MoeLayout::Full,
    float* moe_partials = nullptr, uint32_t partial_rows = 0u);

}  // namespace kimi
#endif
