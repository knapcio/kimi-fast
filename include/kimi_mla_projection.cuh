#pragma once

#include "kimi_fast.h"
#include "kimi_ptx.cuh"

namespace kimi {

// Absorb q_nope[M, heads, 128] @ W_uk[heads, 128, 512] -> q_abs[M, heads, 512] + copy q_pe -> q_rope[M, heads, 64]
// Grid: (heads, M), 256 threads (each thread computes 2 latent dims of 512!)
template <uint32_t PackedHeads>
__global__ __launch_bounds__(256, 2)
void kimi_mla_absorb_q_kernel(
    const __nv_bfloat16* __restrict__ q_b_out,  // [M, heads, 192] (128 nope + 64 pe)
    const __nv_bfloat16* __restrict__ kv_b_w,   // [heads, wuk_stride_rows, 512] (first 128 rows = W_uk)
    __nv_bfloat16* __restrict__ out_q_abs,      // [M, heads, 512]
    __nv_bfloat16* __restrict__ out_q_pe,       // [M, heads, 64]
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    uint32_t wuk_stride_rows, uint32_t live_heads)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    uint32_t h   = blockIdx.x;
    if (row >= M || h >= PackedHeads) return;
    pdl_wait();
    pdl_launch_dependents();
    uint32_t tid = threadIdx.x;

    if constexpr (PackedHeads != KIMI_HEADS_TP6) {
        if (h >= live_heads) {
            const uint64_t row_head = uint64_t(row) * PackedHeads + h;
            auto* abs = out_q_abs + row_head * KIMI_KV_LATENT + tid * 2u;
            *reinterpret_cast<uint32_t*>(abs) = 0u;
            if (tid < KIMI_ROPE_DIM) out_q_pe[row_head * KIMI_ROPE_DIM + tid] = __float2bfloat16_rn(0.0f);
            return;
        }
    }

    __shared__ float sm_qn[KIMI_NOPE_DIM];
    const __nv_bfloat16* qb = q_b_out + (uint64_t(row) * PackedHeads + h) * (KIMI_NOPE_DIM + KIMI_ROPE_DIM);
    if (tid < KIMI_NOPE_DIM) sm_qn[tid] = __bfloat162float(qb[tid]);
    if (tid < KIMI_ROPE_DIM) {
        out_q_pe[(uint64_t(row) * PackedHeads + h) * KIMI_ROPE_DIM + tid] = qb[KIMI_NOPE_DIM + tid];
    }
    __syncthreads();

    const __nv_bfloat16* wuk = kv_b_w + uint64_t(h) * (uint64_t(wuk_stride_rows) * KIMI_KV_LATENT);
    float a0 = 0.0f, a1 = 0.0f;
    uint32_t d0 = tid * 2u;
    for (uint32_t i = 0u; i < KIMI_NOPE_DIM; i++) {
        float qv = sm_qn[i];
        __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(wuk + uint64_t(i) * KIMI_KV_LATENT + d0);
        a0 = fmaf(qv, __bfloat162float(w2.x), a0);
        a1 = fmaf(qv, __bfloat162float(w2.y), a1);
    }
    __nv_bfloat16* dst = out_q_abs + (uint64_t(row) * PackedHeads + h) * KIMI_KV_LATENT + d0;
    *reinterpret_cast<uint32_t*>(dst) = f32x2_to_bf16x2(a0, a1);
}

// Coalesced W_uv unabsorb * sigmoid(g) + optional MXFP8 act_quant (331x faster W_uv, d_state Graph-safe!)
// Reads wuv_packed[h][lp=0..255][d=0..127] as contiguous 128-thread coalesced 32-bit bf16x2 loads!
template <uint32_t PackedHeads>
__global__ __launch_bounds__(128, 4)
void kimi_mla_unabsorb_v_coalesced_state_kernel(
    const __nv_bfloat16* __restrict__ out_latent,
    const __nv_bfloat162* __restrict__ wuv_packed,
    const __nv_bfloat16* __restrict__ g_raw,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m, uint32_t live_heads)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    uint32_t h   = blockIdx.x;
    if (row >= M || h >= PackedHeads) return;
    uint32_t tid = threadIdx.x;   // 0..127
    uint32_t warp = tid >> 5u, lane = tid & 31u;
    pdl_wait();
    pdl_launch_dependents();

    constexpr uint32_t width = PackedHeads * KIMI_HEAD_DIM;
    if constexpr (PackedHeads != KIMI_HEADS_TP6) {
        if (h >= live_heads) {
            const uint64_t col = uint64_t(row) * width + h * KIMI_HEAD_DIM + tid;
            if (out_bf16) out_bf16[col] = __float2bfloat16_rn(0.0f);
            if (out_q && out_s) {
                out_q[col] = 0u;
                if (lane == 0u) out_s[col / 32u] = 127u;
            }
            return;
        }
    }

    __shared__ float sm_lat[KIMI_KV_LATENT];
    const __nv_bfloat16* lp = out_latent + (uint64_t(row) * PackedHeads + h) * KIMI_KV_LATENT;
    for (uint32_t i = tid; i < KIMI_KV_LATENT; i += 128u) sm_lat[i] = __bfloat162float(lp[i]);
    __syncthreads();

    const __nv_bfloat162* wbase = wuv_packed + uint64_t(h) * (256ull * 128ull) + tid;
    float acc = 0.0f;
#pragma unroll 8
    for (uint32_t p = 0u; p < 256u; p++) {
        __nv_bfloat162 w2 = wbase[uint64_t(p) * 128u];
        acc = fmaf(sm_lat[p * 2u],      __bfloat162float(w2.x), acc);
        acc = fmaf(sm_lat[p * 2u + 1u], __bfloat162float(w2.y), acc);
    }
    uint32_t ch = h * KIMI_HEAD_DIM + tid;
    float gs = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[uint64_t(row) * width + ch])));
    float y = acc * gs;
    if (out_bf16) out_bf16[uint64_t(row) * width + ch] = __float2bfloat16_rn(y);
    if (out_q && out_s) {
        float amax = warp_max_f32(fabsf(y));
        uint32_t sb = act_scale_ue8m0(amax);
        out_q[uint64_t(row) * width + ch] = quant_e4m3_byte(y, sb);
        if (lane == 0u) out_s[uint64_t(row) * (width / 32u) + h * 4u + warp] = static_cast<uint8_t>(sb);
    }
}

}  // namespace kimi
