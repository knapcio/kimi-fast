#pragma once

#include "../include/kimi_prefill_dynk.cuh"

#if KIMI_TURBO_PREFILL_DYNK
#include "../kernels_v5/moe_prefill_full.cuh"
#include "../prefill_v7/moe_prefill_v7.cuh"

// Serving dispatch after the global router merge. Each chunk has a contiguous prefix of eligible rows.
namespace kimi_v5 {
static inline bool launch_moe_prefill_full(
    uint32_t layer, uint32_t eligible, const __nv_bfloat16* latent, uint32_t* ids, float* gates,
    const uint8_t* blobs, float* out, uint32_t rows, MoePrefillScratch& scratch, cudaStream_t stream,
    uint32_t* tiles, kimi::MoeLayout layout) {
    return eligible <= rows && kimi::prefill_dynk::filter(ids, gates, eligible, layer, stream) &&
           launch_moe_prefill_full(latent, ids, gates, blobs, out, rows, scratch, stream, tiles, layout);
}
}  // namespace kimi_v5

namespace kimi_v7 {
static inline bool launch_moe_prefill_v7(
    uint32_t layer, uint32_t eligible, const __nv_bfloat16* latent, uint32_t* ids, float* gates,
    const uint8_t* blobs, float* out, uint32_t rows, MoeV7Scratch& scratch, cudaStream_t stream,
    float* ext, uint32_t ext_rows, const MoeDownPassCallbacks* callbacks, int prewht, int postwht,
    const MoeV7SignMeta* meta, kimi::MoeLayout layout, uint32_t* trace = nullptr, uint32_t turbo_fp8 = 0u) {
    // KIMI_TURBO_PREFILL_FP8 composes: the filter only removes pairs (sentinel ids), the FP8 FC1 runs on the rest.
    return eligible <= rows && kimi::prefill_dynk::filter(ids, gates, eligible, layer, stream) &&
           launch_moe_prefill_v7(latent, ids, gates, blobs, out, rows, scratch, stream, ext, ext_rows,
                                 callbacks, prewht, postwht, meta, layout, trace, turbo_fp8);
}
}  // namespace kimi_v7
#endif
