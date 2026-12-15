// Post-WHT Down accumulator footprint and output-block pass selection.
#pragma once

#include <cstdint>

// Split the single post-WHT pass at 512..1170 rows for column-sliced ReduceScatter.
// Also split a local Down with no ReduceScatter pack to overlap.
// Compare each split Down with the original 28-block pass on the same FC1 tiles.

namespace kimi_v7 {
enum class DownBuild { Single, Split, Checked };

static constexpr DownBuild kDownBuild = DownBuild::Single;
DownBuild linked_down_build();

constexpr bool prefill_split_moe_rs_enabled(bool comm_opt, bool superchunk_check) {
    return comm_opt && !superchunk_check;
}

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
