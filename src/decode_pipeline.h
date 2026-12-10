#pragma once
#include "kimi_kernels.cuh"
#if KIMI_MOE_DOWN_PIPELINED
#include "kimi_comm_v5.h"
#include "decode_pipeline_layout.h"

namespace kimi {

struct DecodePipeline {
    static constexpr uint32_t rows_max = KIMI_MOE_WIDE_ROWS;
    static constexpr uint32_t qa = MlaInputShard::qa_cols;
    cudaStream_t wire = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;
    DownPiece* pieces = nullptr;
    __nv_bfloat16 *local = nullptr, *gathered = nullptr;
#if KIMI_MOE_DOWN_PIPELINED_CHECK
    void* reference_workspace = nullptr;  // MLA outputs or the two unfused Down accumulators, in stream order
    float* reference = nullptr;
    uint8_t* reference_q = nullptr;
    unsigned long long* counts = nullptr;
    uint64_t steps = 0;
    bool report(uint32_t rank, uint32_t world, CommV5Handle* comm, cudaStream_t main, bool release, bool local_ok);
#endif
    static constexpr size_t packet_bytes = rows_max * MlaInputShard::max_packet_cols * sizeof(__nv_bfloat16);
#if KIMI_MOE_DOWN_PIPELINED_CHECK
    static constexpr size_t mla_ref_bytes = rows_max * (1536u + 576u + 2048u + 128u + 32u) * sizeof(__nv_bfloat16);
    static constexpr size_t fold_ref_bytes = 2u * rows_max * KIMI_ROUTED_HIDDEN * sizeof(float);
    static constexpr size_t workspace_bytes = mla_ref_bytes > fold_ref_bytes ? mla_ref_bytes : fold_ref_bytes;
    static constexpr size_t partial_bytes = size_t(rows_max) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * sizeof(float);
    static constexpr size_t quant_bytes = rows_max * (KIMI_ROUTED_HIDDEN + KIMI_ROUTED_HIDDEN / 32u);
    static constexpr size_t check_bytes = workspace_bytes + partial_bytes + quant_bytes + 3u * sizeof(*counts);
#else
    static constexpr size_t check_bytes = 0;
#endif
    static constexpr size_t resident_bytes = 2u * sizeof(DownPiece) + 7u * packet_bytes + check_bytes;
    bool init();
    void free();
    bool down(const DownInputs& d, const CommV5DevMem& mem, const KimiStepState* state,
              uint32_t rows, const __nv_bfloat16* norm, uint8_t* q, uint8_t* sc,
              float* accum, float* ar, bool fused, const void* pf, uint32_t bytes, cudaStream_t st);
    bool mla(const CommV5DevMem& mem, const uint8_t* x, const uint8_t* xs, const Fp8Seg* segs,
             uint32_t n, const KimiStepState* state, uint32_t rows, cudaStream_t st, bool v7);
};
}
#endif
