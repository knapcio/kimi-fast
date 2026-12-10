// Post-WHT Down accumulator footprint and output-block pass selection.
#pragma once

#include <cstdint>

// Split the single post-WHT pass at 512..1170 rows for column-sliced ReduceScatter.
#ifndef KIMI_PREFILL_DOWN_TWO_PASS
#define KIMI_PREFILL_DOWN_TWO_PASS 0
#endif
// Also split a local Down with no ReduceScatter pack to overlap.
#ifndef KIMI_PREFILL_DOWN_TWO_PASS_LOCAL
#define KIMI_PREFILL_DOWN_TWO_PASS_LOCAL 0
#endif
// Compare each split Down with the original 28-block pass on the same FC1 tiles.
#ifndef KIMI_PREFILL_DOWN_TWO_PASS_CHECK
#define KIMI_PREFILL_DOWN_TWO_PASS_CHECK 0
#endif

namespace kimi_v7 {
enum class DownBuild { Single, Split, Checked };

static constexpr DownBuild kDownBuild = !KIMI_PREFILL_DOWN_TWO_PASS ? DownBuild::Single :
    (KIMI_PREFILL_DOWN_TWO_PASS_CHECK ? DownBuild::Checked : DownBuild::Split);
DownBuild linked_down_build();

constexpr uint64_t kDownL2Budget = 16ull << 20;
constexpr uint32_t kDownSinglePassRows = kDownL2Budget / (28u * 128u * sizeof(float));

constexpr bool moe_down_two_pass_rows(uint32_t rows) {
    return rows >= 512u && rows <= kDownSinglePassRows;
}

constexpr uint32_t postwht_down_ob_step(uint32_t rows, bool two_pass) {
    if (two_pass && moe_down_two_pass_rows(rows)) return 14u;
    if (rows <= kDownSinglePassRows) return 28u;
    if (rows <= kDownL2Budget / (14u * 128u * sizeof(float))) return 14u;
    return 8u;
}
}  // namespace kimi_v7
