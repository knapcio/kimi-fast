#include "../prefill_v7/kda_wy_v7.cuh"

using namespace kimi_v7;

// Each checkpoint restarts the 64-row grid. A half boundary can coincide with
// a checkpoint or fall on a full chunk after it, including after an odd cut.
constexpr KdaWyCheckpoints ck{3, {2, 256, 511}};
static_assert(kda_wy_range_valid({}, 903, false, &ck));
static_assert(kda_wy_range_valid({0, 256}, 903, true, &ck));
static_assert(kda_wy_range_valid({256, 0}, 903, true, &ck));
static_assert(!kda_wy_range_valid({0, 256}, 903, false, &ck));
static_assert(!kda_wy_range_valid({0, 512}, 903, true, &ck));
static_assert(!kda_wy_range_valid({512, 0}, 903, true, &ck));
static_assert(kda_wy_range_valid({575, 0}, 903, true, &ck));
static_assert(!kda_wy_range_valid({0, 64}, 903, true, &ck));
static_assert(kda_wy_range_valid({64, 0}, 65, true, nullptr));
static_assert(!kda_wy_range_valid({64, 64}, 65, true, nullptr));
static_assert(!kda_wy_range_valid({0, 66}, 65, true, nullptr));
static_assert(!kda_wy_range_valid({0, 0, 193}, 257, true, nullptr));
static_assert(!kda_wy_range_valid({0, 0, 448}, 257, true, nullptr));
static_assert(!kda_wy_range_valid({0, 0, 0}, 257, true, nullptr));
