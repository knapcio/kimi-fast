#pragma once
#include "decode_l2_replay.cuh"

namespace kimi {

static __global__ void compare_projection(const uint8_t* actual, const uint8_t* ref, uint32_t row_bytes,
                                          const KimiStepState* state, unsigned long long* counts) {
    const uint32_t row = blockIdx.y;
    if (state && row >= state->active_rows) return;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t i = row * row_bytes + col;
    const bool live = col < row_bytes;
    const unsigned mismatch = __ballot_sync(0xffffffffu, live && actual[i] != ref[i]);
    const unsigned checked = __ballot_sync(0xffffffffu, live);
    if ((threadIdx.x & 31u) == 0 && checked) {
        atomicAdd(counts, static_cast<unsigned long long>(__popc(checked)));
        if (mismatch) atomicAdd(counts + 1, static_cast<unsigned long long>(__popc(mismatch)));
    }
}

// Re-run the projection with the legacy c_up hint on a cold L2. Use private destinations
// for the reference so graphs, recurrent state and all wire operations stay single-pass.
void KimiEngine::check_attn_projection(const uint8_t* x, const uint8_t* scales, const Fp8Seg* segs,
                                       uint32_t n, const KimiStepState* state, uint32_t rows, cudaStream_t st) {
    if (!rows || rows > KIMI_MAX_VERIFY_ROWS) return;
    Fp8Seg ref[6];
    auto* out = l2_ref;
    for (uint32_t i = 0; i < n; ++i) {
        ref[i] = segs[i];
        ref[i].out = out;
        out += rows * segs[i].N;
    }
    decode_l2::flush_cache<<<128, 256, 0, st>>>(l2_cold);
    const void* p = segs[0].w;
    uint32_t bytes = rows <= KIMI_MAX_DECODE_M ? std::min(4u << 20, segs[0].N * KIMI_HIDDEN) : 0u;
    turbo_l2_prefetch_target(p, bytes);
    const uint32_t cap = !state && rows > KIMI_MAX_DECODE_M ? 16u : 4u;
    decode_l2::idle_window<4><<<std::min(rows, cap), 256, 0, st>>>(decode_l2::Range{p, bytes}, 30000u);
    if (!launch_mxfp8_gemv_multi(x, scales, ref, n, KIMI_HIDDEN, state, rows, nullptr, st, weights_v7_repacked)) {
        latch_launch_error(cudaErrorLaunchFailure);
        return;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t stride = segs[i].N * sizeof(__nv_bfloat16);
        compare_projection<<<dim3((stride + 255u) / 256u, rows), 256, 0, st>>>(
            reinterpret_cast<const uint8_t*>(segs[i].out), reinterpret_cast<const uint8_t*>(ref[i].out),
            stride, state, l2_counts);
    }
    latch_launch_error(cudaPeekAtLastError());
}

}  // namespace kimi
