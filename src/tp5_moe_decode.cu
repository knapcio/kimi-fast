#include "tp5_moe_decode.h"

#include "kimi_fast.h"
#include "kimi_ptx.cuh"
#include "../pack/kimi_routed_expert_shard.h"

namespace kimi {
namespace {

using shards::kRoutedCodeTileBytes;
using shards::kRoutedOutputTiles;
using shards::kRoutedUnitChannels;

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kMaxRows = 16u;
static_assert(kRoutedOutputTiles * kRoutedUnitChannels == KIMI_ROUTED_HIDDEN);

__device__ const __half* expert_scales(const uint8_t* expert, size_t offset) {
    return reinterpret_cast<const __half*>(expert + offset);
}

constexpr shards::FullExpertLayout compact_scale_view(uint32_t units) {
    const auto layout = shards::compact_expert_layout(units);
    const size_t scales = 3u * layout.code_bytes;
    return {layout.code_bytes, {scales, scales, scales},
            {layout.local_scale_offsets[0], layout.local_scale_offsets[1], layout.local_scale_offsets[2]},
            layout.record_bytes};
}

__device__ shards::FullExpertLayout expert_layout(uint32_t units, MoeLayout scales) {
    constexpr auto full_small = shards::full_expert_layout(4u);
    constexpr auto full_large = shards::full_expert_layout(5u);
    constexpr auto compact_small = compact_scale_view(4u);
    constexpr auto compact_large = compact_scale_view(5u);
    if (scales == MoeLayout::Compact) return units == 4u ? compact_small : compact_large;
    return units == 4u ? full_small : full_large;
}

template <uint32_t First, uint32_t Step>
__device__ float replicated_scale(const __half* scales, const uint32_t* signs, uint32_t col) {
    if (signs == nullptr) return __half2float(scales[col]);
    const uint16_t magnitude = __half_as_ushort(scales[First + Step * (col / kRoutedUnitChannels)]);
    const uint32_t sign = ((signs[col / 32u] >> (col % 32u)) & 1u) << 15u;
    return __half2float(__ushort_as_half(static_cast<uint16_t>(magnitude ^ sign)));
}

__device__ const uint32_t* compact_signs(const uint8_t* blobs, size_t stride, MoeLayout scales) {
    return scales == MoeLayout::Compact
        ? reinterpret_cast<const uint32_t*>(blobs + size_t(KIMI_EXPERTS) * stride)
        : nullptr;
}

__device__ void stage_expert_tile(uint32_t* dst, const uint8_t* codes) {
    constexpr uint32_t vectors = kRoutedCodeTileBytes / sizeof(uint4);
    if (threadIdx.x < vectors) {
        reinterpret_cast<uint4*>(dst)[threadIdx.x] = reinterpret_cast<const uint4*>(codes)[threadIdx.x];
    }
}

__device__ void store_first_row(float* dst, const float acc[4], uint32_t warp, uint32_t lane) {
    // The tensor core computes 8 token rows. Only its first row is live here.
    if ((lane & 3u) == 0u) {
        const uint32_t col = (warp << 4u) + (lane >> 2u);
        dst[col] = acc[0] * MUL1_SCALE;
        dst[col + 8u] = acc[2] * MUL1_SCALE;
    }
}

}  // namespace

extern "C" __global__ void kimi_tp5_moe_fc1(const __nv_bfloat16* latent, const uint32_t* picks,
                                            const uint8_t* blobs, uint32_t units, float* mid, MoeLayout scales) {
    const uint32_t pick = blockIdx.x / units;
    const uint32_t out_tile = blockIdx.x % units;
    const uint32_t expert_id = picks[pick];
    if (expert_id >= KIMI_EXPERTS) return;

    const auto layout = expert_layout(units, scales);
    const auto* signs = compact_signs(blobs, layout.record_bytes, scales);
    const auto* expert = blobs + size_t(expert_id) * layout.record_bytes;
    const auto* input = latent + size_t(pick / KIMI_TOP_K) * KIMI_ROUTED_HIDDEN;
    const auto* gate_su = expert_scales(expert, layout.replica_scale_offsets[0]);
    const auto* up_su = expert_scales(expert, layout.replica_scale_offsets[1]);
    const auto* gate_sv = expert_scales(expert, layout.local_scale_offsets[0]);
    const auto* up_sv = expert_scales(expert, layout.local_scale_offsets[1]);
    const auto* down_su = expert_scales(expert, layout.local_scale_offsets[2]);

    __shared__ alignas(16) uint32_t gate_codes[kRoutedCodeTileBytes / sizeof(uint32_t)];
    __shared__ alignas(16) uint32_t up_codes[kRoutedCodeTileBytes / sizeof(uint32_t)];
    __shared__ alignas(16) uint32_t gate_b[512], up_b[512];
    __shared__ alignas(16) float gate_out[kRoutedUnitChannels], up_out[kRoutedUnitChannels];
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const WordMap map = map_word_pair<3u>(lane);
    float gate[4] = {}, up[4] = {};
    for (uint32_t in_tile = 0u; in_tile < kRoutedOutputTiles; ++in_tile) {
        const uint32_t offset = (out_tile * kRoutedOutputTiles + in_tile) * kRoutedCodeTileBytes;
        stage_expert_tile(gate_codes, expert + offset);
        stage_expert_tile(up_codes, expert + layout.code_bytes + offset);
        if (warp == 0u) {
            const uint32_t col = in_tile * kRoutedUnitChannels + lane * 4u;
            float g[4], u[4];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float value = __bfloat162float(input[col + i]);
                g[i] = value * replicated_scale<moe_cs::kMagGateUp, 2u>(gate_su, signs, col + i);
                u[i] = value * replicated_scale<moe_cs::kMagGateUp + 1u, 2u>(up_su, signs, col + i);
            }
            wht128(g, INV_SQRT128);
            wht128(u, INV_SQRT128);
            store_bfrag(gate_b, 0u, lane, g);
            store_bfrag(up_b, 0u, lane, u);
        } else if (in_tile == 0u) {
            const float zero[4] = {};
            store_bfrag(gate_b, warp, lane, zero);
            store_bfrag(up_b, warp, lane, zero);
        }
        __syncthreads();
        blk_mma_pmul1x<3u>(gate_codes, gate_b, warp, lane, map, gate);
        blk_mma_pmul1x<3u>(up_codes, up_b, warp, lane, map, up);
        __syncthreads();
    }

    store_first_row(gate_out, gate, warp, lane);
    store_first_row(up_out, up, warp, lane);
    __syncthreads();
    if (warp == 0u) {
        const uint32_t col = out_tile * kRoutedUnitChannels + lane * 4u;
        const auto g_vec = reinterpret_cast<const float4*>(gate_out)[lane];
        const auto u_vec = reinterpret_cast<const float4*>(up_out)[lane];
        float g[4] = {g_vec.x, g_vec.y, g_vec.z, g_vec.w};
        float u[4] = {u_vec.x, u_vec.y, u_vec.z, u_vec.w};
        wht128(g, INV_SQRT128);
        wht128(u, INV_SQRT128);
        float out[4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            out[i] = situ_join_f32(g[i] * __half2float(gate_sv[col + i]),
                                   u[i] * __half2float(up_sv[col + i]),
                                   KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * __half2float(down_su[col + i]);
        }
        wht128(out, INV_SQRT128);
        float* dst = mid + size_t(blockIdx.x) * kRoutedUnitChannels;
        reinterpret_cast<float4*>(dst)[lane] = make_float4(out[0], out[1], out[2], out[3]);
    }
}

extern "C" __global__ void kimi_tp5_moe_down(const uint32_t* picks, const uint8_t* blobs,
                                             uint32_t units, const float* mid, float* partials, MoeLayout scales) {
    const uint32_t pick = blockIdx.x / kRoutedOutputTiles;
    const uint32_t out_tile = blockIdx.x % kRoutedOutputTiles;
    const uint32_t expert_id = picks[pick];
    if (expert_id >= KIMI_EXPERTS) return;

    const auto layout = expert_layout(units, scales);
    const auto* signs = compact_signs(blobs, layout.record_bytes, scales);
    if (signs) signs += moe_cs::kMaskWords;
    const auto* expert = blobs + size_t(expert_id) * layout.record_bytes;
    const auto* down_sv = expert_scales(expert, layout.replica_scale_offsets[2]);
    const auto* weights = expert + 2u * layout.code_bytes + out_tile * units * kRoutedCodeTileBytes;
    const auto* input = reinterpret_cast<const float4*>(mid + size_t(pick) * units * kRoutedUnitChannels);
    __shared__ alignas(16) uint32_t codes[kRoutedCodeTileBytes / sizeof(uint32_t)], input_b[512];
    __shared__ alignas(16) float output[kRoutedUnitChannels];
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const WordMap map = map_word_pair<3u>(lane);
    float acc[4] = {};
    for (uint32_t in_tile = 0u; in_tile < units; ++in_tile) {
        stage_expert_tile(codes, weights + in_tile * kRoutedCodeTileBytes);
        if (warp == 0u) {
            const auto v = input[in_tile * 32u + lane];
            const float values[4] = {v.x, v.y, v.z, v.w};
            store_bfrag(input_b, 0u, lane, values);
        } else if (in_tile == 0u) {
            const float zero[4] = {};
            store_bfrag(input_b, warp, lane, zero);
        }
        __syncthreads();
        blk_mma_pmul1x<3u>(codes, input_b, warp, lane, map, acc);
        __syncthreads();
    }

    store_first_row(output, acc, warp, lane);
    __syncthreads();
    if (warp == 0u) {
        const uint32_t col = out_tile * kRoutedUnitChannels + lane * 4u;
        const auto v = reinterpret_cast<const float4*>(output)[lane];
        float values[4] = {v.x, v.y, v.z, v.w};
        wht128(values, INV_SQRT128);
        auto* dst = partials + size_t(pick) * KIMI_ROUTED_HIDDEN + col;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            dst[i] = values[i] * replicated_scale<moe_cs::kMagDown, 1u>(down_sv, signs, col + i);
        }
    }
}

extern "C" __global__ void kimi_tp5_moe_fold(const uint32_t* picks, const float* gates,
                                             const float* partials, float* output) {
    const uint32_t row = blockIdx.x / kRoutedOutputTiles;
    const uint32_t col = (blockIdx.x % kRoutedOutputTiles) * kRoutedUnitChannels + threadIdx.x;
    const uint32_t start = row * KIMI_TOP_K;
    float result = 0.0f;
    for (uint32_t pick = start; pick < start + KIMI_TOP_K; ++pick) {
        if (picks[pick] < KIMI_EXPERTS) {
            result = fmaf(gates[pick], partials[size_t(pick) * KIMI_ROUTED_HIDDEN + col], result);
        }
    }
    output[size_t(row) * KIMI_ROUTED_HIDDEN + col] = result;
}

size_t tp5_moe_workspace_floats(uint32_t rank, uint32_t rows, uint32_t rotated_layer) {
    const uint32_t units = shards::tp5_routed_units(rank, rotated_layer).count;
    if (units == 0u || rows == 0u || rows > kMaxRows || rotated_layer >= KIMI_NUM_LAYERS) return 0u;
    return size_t(rows) * KIMI_TOP_K * (units * kRoutedUnitChannels + KIMI_ROUTED_HIDDEN);
}

cudaError_t launch_tp5_moe_decode(const __nv_bfloat16* latent, const uint32_t* picks,
                                  const float* gates, const uint8_t* blobs, size_t blob_bytes,
                                  uint32_t rank, uint32_t rows, float* workspace,
                                  size_t workspace_floats, float* output, cudaStream_t stream, MoeLayout scales,
                                  uint32_t rotated_layer) {
    const size_t required = tp5_moe_workspace_floats(rank, rows, rotated_layer);
    const uint32_t units = shards::tp5_routed_units(rank, rotated_layer).count;
    if (scales != MoeLayout::Full && scales != MoeLayout::Compact) return cudaErrorInvalidValue;
    const size_t expected = scales == MoeLayout::Compact
        ? shards::compact_expert_layout(units).record_bytes * KIMI_EXPERTS + moe_cs::kSignTailBytes
        : shards::full_expert_layout(units).record_bytes * KIMI_EXPERTS;
    if (required == 0u || workspace_floats < required || !latent || !picks || !gates ||
        !blobs || !workspace || !output ||
        (reinterpret_cast<uintptr_t>(blobs) | reinterpret_cast<uintptr_t>(workspace)) % alignof(float4) != 0u ||
        blob_bytes != expected) {
        return cudaErrorInvalidValue;
    }

    const uint32_t count = rows * KIMI_TOP_K;
    float* partials = workspace + size_t(count) * units * kRoutedUnitChannels;
    kimi_tp5_moe_fc1<<<count * units, kThreads, 0u, stream>>>(latent, picks, blobs, units, workspace, scales);
    if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
    kimi_tp5_moe_down<<<count * kRoutedOutputTiles, kThreads, 0u, stream>>>(picks, blobs, units, workspace, partials, scales);
    if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
    kimi_tp5_moe_fold<<<rows * kRoutedOutputTiles, kRoutedUnitChannels, 0u, stream>>>(picks, gates, partials, output);
    return cudaPeekAtLastError();
}

}  // namespace kimi
