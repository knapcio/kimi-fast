#pragma once

#include "kimi_loader.h"
#include "../comm/kimi_comm_v5.h"

namespace kimi {

constexpr uint32_t TP5_EMBED_SLOT_ROWS = COMM_V5_DECODE_SLOT_BYTES / (KIMI_HIDDEN * sizeof(__nv_bfloat16));

// Each rank supplies its contiguous 32,768-row vocabulary shard. Use scratch for
// min(rows, TP5_EMBED_SLOT_ROWS) rows of activations and their device owner IDs.
cudaError_t launch_tp5_embed_gather(
    const CommV5DevMem& comm, const __nv_bfloat16* local_table, __nv_bfloat16* out,
    const KimiStepState* state, const uint32_t* tokens, uint32_t rows,
    __nv_bfloat16* local_rows, uint32_t* row_owners, cudaStream_t stream);

// Scratch owned by the caller for one target token. The widths are the local
// packed head count times KIMI_HEAD_DIM and the local packed dense FFN width.
struct RootKdaScratch {
    __nv_bfloat16* qkvg;       // four attention-width vectors
    __nv_bfloat16* fa;         // 128
    __nv_bfloat16* fb;         // attention width
    __nv_bfloat16* beta;       // packed head count
    __nv_bfloat16* output;     // attention width
    uint8_t* output_fp8;       // attention width
    uint8_t* output_scale;     // attention width / 32
};

struct RootKdaProjections {
    __nv_bfloat16* qkvg[4];   // four separate [rows, attention width] matrices
    __nv_bfloat16* fa;        // [rows, 128]
    __nv_bfloat16* fb;        // [rows, attention width]
    __nv_bfloat16* beta;      // [rows, packed heads]
};

struct RootKdaPrefillScratch {
    RootKdaProjections input;
    __nv_bfloat16* output;   // scratch for one recurrent output row
    uint8_t* output_fp8;     // [rows, attention width]
    uint8_t* output_scale;   // [rows, attention width / 32]
};

struct RootDenseScratch {
    __nv_bfloat16* gate;
    __nv_bfloat16* up;
    uint8_t* hidden_fp8;
    uint8_t* hidden_scale;
};

// One target token, with rank-local projections laid out at the packed head width.
struct RootMlaScratch {
    __nv_bfloat16* qa;          // 1536
    uint8_t* qa_fp8;            // 1536
    uint8_t* qa_scale;          // 1536 / 32
    __nv_bfloat16* qb;          // heads * 192
    __nv_bfloat16* gate;        // heads * 128
    __nv_bfloat16* kva;         // 576, before cache normalization
    __nv_bfloat16* index_q;     // 32 * 128
    __nv_bfloat16* index_k;     // 128, before index normalization
    __nv_bfloat16* index_w;     // 32
    __nv_bfloat16* q_abs;       // heads * 512
    __nv_bfloat16* q_rope;      // heads * 64
    __nv_bfloat16* output;      // heads * 128
    uint8_t* output_fp8;        // heads * 128
    uint8_t* output_scale;      // heads * 128 / 32
};

cudaError_t launch_target_mla_root_prepare(
    const LoadedLayer& layer, uint32_t world, uint32_t rank,
    const uint8_t* norm_fp8, const uint8_t* norm_scale,
    const RootMlaScratch& scratch, cudaStream_t stream);

// Call after attention over the selected cache positions. The rank partial is
// FP32 so the caller can delay the BF16 conversion until after its reduction.
cudaError_t launch_target_mla_root_partial_fp32(
    const LoadedLayer& layer, uint32_t world, uint32_t rank, const __nv_bfloat16* latent,
    const RootMlaScratch& scratch, float* partial, cudaStream_t stream);

// Rank-local attention projection consumed by the ordinary BF16 all-reduce.
// The KDA convolution history and recurrent state advance in place.
cudaError_t launch_target_kda_root_partial(
    const LoadedLayer& layer, uint32_t world, uint32_t rank,
    const uint8_t* norm_fp8, const uint8_t* norm_scale,
    __nv_bfloat16* conv_history, float* state,
    const RootKdaScratch& scratch, __nv_bfloat16* partial, cudaStream_t stream);

cudaError_t launch_target_kda_root_partial_fp32(
    const LoadedLayer& layer, uint32_t world, uint32_t rank,
    const uint8_t* norm_fp8, const uint8_t* norm_scale,
    __nv_bfloat16* conv_history, float* state,
    const RootKdaScratch& scratch, float* partial, cudaStream_t stream);

// Projects the whole block together, advances one shared KDA state in causal
// order, then projects all recurrent outputs to rank-local FP32 partials.
cudaError_t launch_target_kda_prefill_partial_fp32(
    const LoadedLayer& layer, uint32_t rank, const uint8_t* norm_fp8, const uint8_t* norm_scale,
    __nv_bfloat16* conv_history, float* state, const RootKdaPrefillScratch& scratch,
    float* partial, uint32_t rows, cudaStream_t stream);

cudaError_t launch_target_dense_root_partial(
    const LoadedLayer& layer, uint32_t world, uint32_t rank,
    const uint8_t* norm_fp8, const uint8_t* norm_scale,
    const RootDenseScratch& scratch, __nv_bfloat16* partial, cudaStream_t stream,
    uint32_t rows = 1u);

}  // namespace kimi
