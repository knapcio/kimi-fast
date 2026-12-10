#pragma once

#include "kimi_dspark_tree.h"
#include "tip_window.hpp"

namespace kimi::dspark {

// Snapshots pack each plane in chronological order. Live graphs retain their
// captured ring pointers. A wrapped interval takes two copies per plane.
inline cudaError_t copy_tip_planes(__nv_bfloat16* const* keys, __nv_bfloat16* const* values,
                                   uint32_t capacity, uint32_t dim, TipRange rows,
                                   __nv_bfloat16* slot, bool restore, cudaStream_t stream) {
    const uint32_t offset = rows.first % capacity;
    const uint32_t count = rows.end - rows.first;
    const uint32_t head = std::min(count, capacity - offset);
    for (unsigned plane = 0; plane < 2 * DSPARK_NUM_LAYERS; ++plane) {
        auto* ring = (plane % 2 ? values : keys)[plane / 2];
        auto* saved = slot + size_t(plane) * DSPARK_SLIDING_WINDOW * dim;
        auto transfer = [&](uint32_t at, uint32_t packed, uint32_t n) {
            auto* live = ring + size_t(at) * dim;
            auto* buf = saved + size_t(packed) * dim;
            return cudaMemcpyAsync(restore ? live : buf, restore ? buf : live, size_t(n) * dim * sizeof(*live),
                                   cudaMemcpyDeviceToDevice, stream);
        };
        auto rc = transfer(offset, 0, head);
        if (rc == cudaSuccess && head < count) rc = transfer(0, head, count - head);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

}  // namespace kimi::dspark
