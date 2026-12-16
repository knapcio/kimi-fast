#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include "kimi_moe_compact_scales.h"

namespace kimi {

// Workspace size in float elements. Set rotated_layer to the layer number for a
// rotated pack, or keep it at zero for fixed shards. Zero size means invalid geometry.
size_t tp5_moe_workspace_floats(uint32_t rank, uint32_t rows, uint32_t rotated_layer = 0u);

// Full F16 or validated CompactExpertScales records for one TP5 rank.
// Inputs are device arrays: latent [rows, 3584],
// picks and gates [rows, 16]. IDs outside [0, 896) are inactive. Output [rows, 3584]
// is the local FP32 sum, ready for the rank all-reduce. The caller owns all buffers
// and supplies blobs and workspace aligned to at least 16 bytes.
cudaError_t launch_tp5_moe_decode(const __nv_bfloat16* latent, const uint32_t* picks,
                                  const float* gates, const uint8_t* blobs, size_t blob_bytes,
                                  uint32_t rank, uint32_t rows, float* workspace,
                                  size_t workspace_floats, float* output, cudaStream_t stream,
                                  MoeLayout scales = MoeLayout::Full, uint32_t rotated_layer = 0u);

}  // namespace kimi
