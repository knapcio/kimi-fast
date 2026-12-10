// Capture the requested build before the production header supplies its defaults.
#if defined(KIMI_C1_FUSION_LEGACY) && KIMI_C1_FUSION_LEGACY == 0
constexpr bool full_requested = true;
#else
constexpr bool full_requested = false;
#endif

#if !defined(KIMI_C1_RESIDUAL_FUSED) || KIMI_C1_RESIDUAL_FUSED  // the header default is 1
constexpr bool residual_only_requested = true;
#else
constexpr bool residual_only_requested = false;
#endif

#include "c1_residual_fusion.h"

static_assert(kimi::kC1Fusion.residual == (full_requested || residual_only_requested));
static_assert(kimi::kC1Fusion.routed == (full_requested && !residual_only_requested));

constexpr bool selected_routed_paths_match() {
    using kimi::C1RoutedPath;
    for (uint32_t rows = 0; rows <= 16; ++rows) {
        for (unsigned have_partials = 0; have_partials <= 1; ++have_partials) {
            const bool fold = full_requested && !residual_only_requested && have_partials && rows > 0 && rows <= 12;
            const auto fp32 = kimi::c1_routed_path(kimi::kC1Fusion, false, rows, have_partials);
            const auto bf16 = kimi::c1_routed_path(kimi::kC1Fusion, true, rows, have_partials);
            if (fp32 != (fold ? C1RoutedPath::fp32_partials : C1RoutedPath::fp32_accum) ||
                bf16 != (fold ? C1RoutedPath::bf16_partials : C1RoutedPath::bf16_accum) ||
                kimi::c1_collective_folds(fp32) != fold || kimi::c1_collective_folds(bf16) != fold) return false;
        }
    }
    return true;
}
static_assert(selected_routed_paths_match());
