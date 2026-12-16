#include "../src/tp5_moe_decode.h"

#include <cassert>

int main() {
    using kimi::launch_tp5_moe_decode;
    using kimi::tp5_moe_workspace_floats;

    constexpr size_t small_blob = 896ull * 1056768ull;
    constexpr size_t large_blob = 896ull * 1315584ull;
    constexpr size_t large_blob_compact = 896ull * 1294336ull + 4096ull;
    constexpr size_t small_workspace = 16u * (512u + 3584u);
    constexpr size_t large_workspace = 16u * (640u + 3584u);
    assert(tp5_moe_workspace_floats(0u, 1u) == small_workspace);
    assert(tp5_moe_workspace_floats(4u, 1u) == large_workspace);
    assert(tp5_moe_workspace_floats(4u, 16u) == 16u * large_workspace);
    assert(tp5_moe_workspace_floats(5u, 1u) == 0u);
    assert(tp5_moe_workspace_floats(0u, 0u) == 0u);
    assert(tp5_moe_workspace_floats(0u, 17u) == 0u);
    assert(tp5_moe_workspace_floats(0u, 1u, 2u) == large_workspace);
    assert(tp5_moe_workspace_floats(1u, 1u, 2u) == small_workspace);
    assert(tp5_moe_workspace_floats(0u, 1u, 93u) == 0u);

    // The launcher must reject these combinations before any CUDA work.
    alignas(16) __nv_bfloat16 x[1];
    alignas(16) uint32_t ids[1];
    alignas(16) uint8_t blobs[32];
    alignas(16) float scratch[1], gates[1], out[1];
    auto invalid = [&](const uint8_t* weights, size_t bytes, uint32_t rank, uint32_t rows, size_t elements) {
        return launch_tp5_moe_decode(x, ids, gates, weights, bytes, rank, rows, scratch,
                                      elements, out, nullptr) == cudaErrorInvalidValue;
    };
    assert(invalid(blobs, small_blob, 4u, 1u, large_workspace));
    assert(invalid(blobs, large_blob, 0u, 1u, small_workspace));
    assert(invalid(blobs, large_blob - 1u, 4u, 1u, large_workspace));
    assert(invalid(blobs, large_blob_compact, 4u, 1u, large_workspace));
    assert(launch_tp5_moe_decode(x, ids, gates, blobs, large_blob, 4u, 1u, scratch,
                                 large_workspace, out, nullptr, kimi::MoeLayout::Compact) == cudaErrorInvalidValue);
    assert(invalid(blobs, large_blob, 4u, 1u, large_workspace - 1u));
    assert(invalid(blobs + 1u, large_blob, 4u, 1u, large_workspace));
    assert(invalid(blobs, large_blob, 5u, 1u, large_workspace));
    assert(invalid(blobs, large_blob, 4u, 17u, 17u * large_workspace));
    assert(invalid(nullptr, large_blob, 4u, 1u, large_workspace));
}
