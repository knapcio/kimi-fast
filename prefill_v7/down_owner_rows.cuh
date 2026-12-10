// The wire row is copied verbatim by the sequence-parallel BF16 gather.
#pragma once
#include "../src/prefill_down_owner.h"
#if KIMI_PREFILL_DOWN_OWNER_ROWS
#include "dense_mxfp8_v7.cuh"
#include <cmath>
#include "../comm_v5/kimi_comm_v5.h"

namespace kimi_prefill_v7::owner_down {

inline bool project(const kimi_v7::Mxfp8WeightV7 (&weights)[KIMI_TP_RANKS], const uint8_t* xq,
                    const uint8_t* xs, __nv_bfloat16* out, uint32_t rows, uint32_t grid_rows, cudaStream_t stream) {
    kimi_v7::Mxfp8MultiSeg seg[KIMI_TP_RANKS];
    for (uint32_t r = 0; r < KIMI_TP_RANKS; ++r) {
        seg[r] = {weights[r].d_w, weights[r].d_s, out + size_t(rows) * offset(r), cols(r)};
    }
    return kimi_v7::launch_dense_mxfp8_multi_v7(xq, xs, seg, KIMI_TP_RANKS, rows, KIMI_HIDDEN, stream, grid_rows);
}

// One block per owned row. Segments are rank-major with a common owner-row count across both halves.
static __global__ void pack(const __nv_bfloat16* segments, uint32_t owner_rows, uint32_t packed_begin,
                            const CommV5RouterCand* winners, float scale, __nv_bfloat16* wire) {
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    __nv_bfloat16* dst = wire + size_t(row) * wire_cols;
    for (uint32_t v = t; v < KIMI_ROUTED_HIDDEN / 8; v += blockDim.x) {
        const size_t src = segment_index(v * 8, packed_begin + row, owner_rows);
        reinterpret_cast<uint4*>(dst)[v] = *reinterpret_cast<const uint4*>(segments + src);
    }
    if (t < 32) {
        const CommV5RouterCand win = t < KIMI_TOP_K ? winners[size_t(row) * KIMI_TOP_K + t]
                                                    : CommV5RouterCand{-INFINITY, 0.0f, ~0u};
        float sum = 0.0f;
        for (uint32_t i = 0; i < KIMI_TOP_K; ++i) sum += __shfl_sync(0xffffffffu, win.sig, i);
        if (t < KIMI_TOP_K) {
            auto* ids = reinterpret_cast<uint32_t*>(dst + KIMI_ROUTED_HIDDEN);
            ids[t] = win.id;
            reinterpret_cast<float*>(ids + KIMI_TOP_K)[t] =
                win.id != ~0u && sum > 0.0f ? (win.sig / sum) * scale : 0.0f;
        }
    }
}

static __global__ void unpack(const __nv_bfloat16* wire, __nv_bfloat16* latent, uint32_t* ids, float* gates,
                              [[maybe_unused]] unsigned long long* counts) {
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const auto* src = reinterpret_cast<const uint32_t*>(wire + size_t(row) * wire_cols);
    auto* out = reinterpret_cast<uint32_t*>(latent + size_t(row) * KIMI_ROUTED_HIDDEN);
    for (uint32_t i = t; i < wire_cols / 2; i += blockDim.x) {
        const uint32_t route = i - KIMI_ROUTED_HIDDEN / 2;
        uint32_t* dst;
        if (i < KIMI_ROUTED_HIDDEN / 2) dst = out + i;
        else if (route < KIMI_TOP_K) dst = ids + size_t(row) * KIMI_TOP_K + route;
        else dst = reinterpret_cast<uint32_t*>(gates) + size_t(row) * KIMI_TOP_K + (route - KIMI_TOP_K);
#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
        if (counts && *dst != src[i]) atomicAdd(counts + 1, 1ull);
#endif
        *dst = src[i];
    }
#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
    if (counts && t == 0) atomicAdd(counts, 1ull);
#endif
}

}  // namespace kimi_prefill_v7::owner_down
#endif
