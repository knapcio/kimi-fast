#pragma once
#include <cstdint>
#include <type_traits>
#ifdef __CUDACC__
#include "kimi_kernels.cuh"
#include "../comm_v5/comm_decode_v5.cuh"
#endif

// Select only the attention and dense-FFN residual epilogues for C=1 sharded decode.
#ifndef KIMI_C1_RESIDUAL_FUSED
#define KIMI_C1_RESIDUAL_FUSED 0
#endif
// Check the local residual against a standalone add from the same wire payload.
#ifndef KIMI_C1_RESIDUAL_FUSED_CHECK
#define KIMI_C1_RESIDUAL_FUSED_CHECK 0
#endif
// With residual-only mode off, 1 selects separate epilogues and 0 enables both fusions.
#ifndef KIMI_C1_FUSION_LEGACY
#define KIMI_C1_FUSION_LEGACY 1
#endif
namespace kimi {
template <auto Value>
constexpr bool c1_binary_flag = std::is_integral_v<decltype(Value)> &&
                                !std::is_same_v<decltype(Value), bool> && (Value == 0 || Value == 1);
static_assert(c1_binary_flag<KIMI_C1_FUSION_LEGACY>, "KIMI_C1_FUSION_LEGACY must be the integer constant 0 or 1");
static_assert(c1_binary_flag<KIMI_C1_RESIDUAL_FUSED> && c1_binary_flag<KIMI_C1_RESIDUAL_FUSED_CHECK>,
              "C1 residual flags must be integer constants 0 or 1");
static_assert(!KIMI_C1_RESIDUAL_FUSED_CHECK || KIMI_C1_RESIDUAL_FUSED,
              "KIMI_C1_RESIDUAL_FUSED_CHECK requires KIMI_C1_RESIDUAL_FUSED=1");

struct C1Fusion {
    bool residual;
    bool routed;
};
constexpr C1Fusion c1_fusion(bool legacy, bool residual_only) {
    return {residual_only || !legacy, !residual_only && !legacy};
}
constexpr C1Fusion kC1Fusion = c1_fusion(KIMI_C1_FUSION_LEGACY, KIMI_C1_RESIDUAL_FUSED);

enum class C1RoutedPath { fp32_accum, fp32_partials, bf16_accum, bf16_partials };

constexpr C1RoutedPath c1_routed_path(C1Fusion policy, bool bf16_wire, uint32_t rows, bool have_partials) {
    const bool fold = policy.routed && have_partials && rows >= 1u && rows <= 12u;
    if (bf16_wire) return fold ? C1RoutedPath::bf16_partials : C1RoutedPath::bf16_accum;
    return fold ? C1RoutedPath::fp32_partials : C1RoutedPath::fp32_accum;
}

constexpr bool c1_collective_folds(C1RoutedPath path) {
    return path == C1RoutedPath::fp32_partials || path == C1RoutedPath::bf16_partials;
}

#ifdef __CUDACC__
// The profiling boundary follows the collective, before any standalone norm/quant.
template <typename AfterCollective>
inline void c1_reduce_routed(C1RoutedPath path, const CommV5DevMem& mem, const float* partials,
                             const uint32_t* ids, const uint32_t* mask, const float* accum, float* sum,
                             const __nv_bfloat16* norm, uint8_t* quant, uint8_t* scales, uint32_t rows,
                             const KimiStepState* state, const void* prefetch, uint32_t prefetch_bytes,
                             cudaStream_t stream, AfterCollective after_collective) {
    constexpr uint32_t slot = COMM_V5_SLOT_MOE_SHARED_AR;
    const uint32_t* active = state ? &state->active_rows : nullptr;
    if (path == C1RoutedPath::fp32_accum) {
        kimi_comm_v5_ar_f32_plain_fused(&mem, accum, sum, rows * KIMI_ROUTED_HIDDEN, slot,
                                        prefetch, prefetch_bytes, stream);
    } else if (path == C1RoutedPath::fp32_partials) {
        kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(&mem, partials, ids, mask, norm, quant, scales,
                                                            rows, active, slot, prefetch, prefetch_bytes, stream);
    } else {
        const bool fold = c1_collective_folds(path);
        kimi_comm_v5_ar_bf16w_routed_norm_quant_fused(&mem, fold ? partials : nullptr, fold ? ids : nullptr,
            fold ? mask : nullptr, fold ? nullptr : accum, norm, quant, scales, nullptr, rows, active,
            slot, prefetch, prefetch_bytes, stream);
    }
    after_collective();
    if (path == C1RoutedPath::fp32_accum) launch_routed_norm_quant(sum, norm, quant, scales, state, rows, stream);
}

template <bool Fused>
inline void c1_reduce_residual(const CommV5DevMem& mem, const __nv_bfloat16* input,
                               __nv_bfloat16* prefix, __nv_bfloat16* delta, const KimiStepState* state,
                               uint32_t rows, uint32_t slot, const void* prefetch, uint32_t prefetch_bytes,
                               cudaStream_t stream) {
    if constexpr (Fused) {
        kimi_comm_v5_ar_bf16_fused_add_residual(&mem, input, prefix, rows * KIMI_HIDDEN, KIMI_HIDDEN,
                                                state ? &state->active_rows : nullptr, slot,
                                                prefetch, prefetch_bytes, stream);
    } else {
        kimi_comm_v5_ar_bf16_fused(&mem, input, delta, rows * KIMI_HIDDEN, slot, prefetch, prefetch_bytes, stream);
        launch_add_residual_bf16(prefix, delta, nullptr, KIMI_HIDDEN, state, rows, stream);
    }
}
#endif
}  // namespace kimi
