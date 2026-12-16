#pragma once

#include "kimi_fast.h"
#include "kimi_ptx.cuh"

namespace kimi {

// ============================================================================
// Fused KDA Decode/Tree-Verify Kernel (one 128-thread CTA per packed head)
//    Kimi-K3.1-Pro KDA delta-rule recurrence:
//      q = silu(conv(q_raw, conv_q)) -> rms(L2_EPS / 128)
//      k = silu(conv(k_raw, conv_k)) -> rms(L2_EPS / 128) * (1 / sqrt(128))
//      v = silu(conv(v_raw, conv_v))
//      decay = sigmoid((fb + dt_bias) * exp(a_log)) * gate_lower_bound (-5.0)
//      rate  = sigmoid(b)
//      S_new = exp(decay) * S_parent + rate * outer(k, v - k^T (exp(decay) * S_parent))
//      y     = rms_norm(q^T S_new, o_norm, eps) * sigmoid(g)
//      (+ fused MXFP8 act_quant directly into out_fp8 for o_proj!)
//
//    Each CTA (128 threads = 4 warps) keeps 1 row of S[128, 128] per thread (128 floats in
//    register/L1 or 32-element tile in registers -> 4 passes of 32 V-cols = ZERO spill!).
//    Supports arbitrary SpecTree topology via d_state->tree_parent[r]!
// ============================================================================
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

template <uint32_t PackedHeads>
__global__ __launch_bounds__(128, 2)
void kimi_kda_fused_decode_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ g_raw,
    const __nv_bfloat16* __restrict__ fb_raw,
    const __nv_bfloat16* __restrict__ b_raw,
    const __nv_bfloat16* __restrict__ conv_q,
    const __nv_bfloat16* __restrict__ conv_k,
    const __nv_bfloat16* __restrict__ conv_v,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ o_norm,
    const __nv_bfloat16* __restrict__ conv_hist_q,  // [3, PackedHeads * 128]
    const __nv_bfloat16* __restrict__ conv_hist_k,  // [3, PackedHeads * 128]
    const __nv_bfloat16* __restrict__ conv_hist_v,  // [3, PackedHeads * 128]
    const float* __restrict__ kda_state,            // [PackedHeads, 128, 128] committed root
    float* __restrict__ kda_tree_states,            // [M, PackedHeads, 128, 128] per-node scratch
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_fp8_scales,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    __nv_bfloat16* __restrict__ conv_tree_hist,
    uint32_t live_heads)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;

    constexpr uint32_t width = PackedHeads * KIMI_HEAD_DIM;
    uint32_t h   = blockIdx.x;
    uint32_t tid = threadIdx.x;   // 0..127 dimension index (d = tid)
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t ch   = h * KIMI_HEAD_DIM + tid;

    if constexpr (PackedHeads != KIMI_HEADS_TP6) {
        if (h >= live_heads) {
            pdl_wait();
            pdl_launch_dependents();
            // Supply a well-formed zero activation to the padded projection. Padded
            // heads have no recurrent or convolution history to replay.
            for (uint32_t r = 0u; r < M; ++r) {
                out_bf16[uint64_t(r) * width + ch] = __float2bfloat16_rn(0.0f);
                if (out_fp8) {
                    out_fp8[uint64_t(r) * width + ch] = 0u;
                    if (lane == 0u) out_fp8_scales[uint64_t(r) * (width / 32u) + ch / 32u] = 127u;
                }
            }
            return;
        }
    }

    __shared__ float sm_q[KIMI_HEAD_DIM];
    __shared__ float sm_k[KIMI_HEAD_DIM];
    __shared__ float sm_v[KIMI_HEAD_DIM];
    __shared__ float sm_dec[KIMI_HEAD_DIM];
    __shared__ float sm_red[4];
    __shared__ float sm_q_inv;
    __shared__ float sm_k_inv;
    __shared__ float sm_y_inv;

    // Load depthwise conv taps [4] and head constants once
    float cq[4], ck[4], cv[4];
#pragma unroll
    for (uint32_t w = 0u; w < 4u; w++) {
        cq[w] = __bfloat162float(conv_q[uint64_t(ch) * 4u + w]);
        ck[w] = __bfloat162float(conv_k[uint64_t(ch) * 4u + w]);
        cv[w] = __bfloat162float(conv_v[uint64_t(ch) * 4u + w]);
    }
    float dtb    = dt_bias[ch];
    float a_exp  = expf(a_log[h]);
    float on_w   = __bfloat162float(o_norm[tid]);
    pdl_wait();
    pdl_launch_dependents();

    // Walk candidate nodes r = 0..M-1 in topological tree order (parent < r, -1 = committed root)
    for (uint32_t r = 0u; r < M; r++) {
        // Gather 3 preceding raw inputs along this node's tree ancestor chain (causal window=4)
        float hq[3], hk[3], hv[3];
        int32_t cur = d_state ? d_state->tree_parent[r] : (int32_t(r) - 1);
        int32_t hist_pos = 2;
        for (int32_t lag = 2; lag >= 0; lag--) {
            if (cur >= 0) {
                hq[lag] = __bfloat162float(q_raw[uint64_t(cur) * width + ch]);
                hk[lag] = __bfloat162float(k_raw[uint64_t(cur) * width + ch]);
                hv[lag] = __bfloat162float(v_raw[uint64_t(cur) * width + ch]);
                cur = d_state ? d_state->tree_parent[cur] : (cur - 1);
            } else {
                hq[lag] = __bfloat162float(conv_hist_q[uint64_t(hist_pos) * width + ch]);
                hk[lag] = __bfloat162float(conv_hist_k[uint64_t(hist_pos) * width + ch]);
                hv[lag] = __bfloat162float(conv_hist_v[uint64_t(hist_pos) * width + ch]);
                hist_pos--;
            }
        }
        float rq = __bfloat162float(q_raw[uint64_t(r) * width + ch]);
        float rk = __bfloat162float(k_raw[uint64_t(r) * width + ch]);
        float rv = __bfloat162float(v_raw[uint64_t(r) * width + ch]);

        // Record exact post-node 3-step conv history for winning leaf commit (zero extra reads!)
        if (conv_tree_hist) {
            __nv_bfloat16* ch_dst = conv_tree_hist + uint64_t(r) * (9ull * width);
            ch_dst[0u * width + ch] = __float2bfloat16_rn(hq[1]);
            ch_dst[1u * width + ch] = __float2bfloat16_rn(hq[2]);
            ch_dst[2u * width + ch] = q_raw[uint64_t(r) * width + ch];
            ch_dst[3u * width + ch] = __float2bfloat16_rn(hk[1]);
            ch_dst[4u * width + ch] = __float2bfloat16_rn(hk[2]);
            ch_dst[5u * width + ch] = k_raw[uint64_t(r) * width + ch];
            ch_dst[6u * width + ch] = __float2bfloat16_rn(hv[1]);
            ch_dst[7u * width + ch] = __float2bfloat16_rn(hv[2]);
            ch_dst[8u * width + ch] = v_raw[uint64_t(r) * width + ch];
        } else if (kda_tree_states == nullptr && M == 1u) {
            // In-place M=1 commit (0-byte extra copy — hq/hk/hv already in registers!)
            const_cast<__nv_bfloat16*>(conv_hist_q)[0u * width + ch] = __float2bfloat16_rn(hq[1]);
            const_cast<__nv_bfloat16*>(conv_hist_q)[1u * width + ch] = __float2bfloat16_rn(hq[2]);
            const_cast<__nv_bfloat16*>(conv_hist_q)[2u * width + ch] = q_raw[ch];
            const_cast<__nv_bfloat16*>(conv_hist_k)[0u * width + ch] = __float2bfloat16_rn(hk[1]);
            const_cast<__nv_bfloat16*>(conv_hist_k)[1u * width + ch] = __float2bfloat16_rn(hk[2]);
            const_cast<__nv_bfloat16*>(conv_hist_k)[2u * width + ch] = k_raw[ch];
            const_cast<__nv_bfloat16*>(conv_hist_v)[0u * width + ch] = __float2bfloat16_rn(hv[1]);
            const_cast<__nv_bfloat16*>(conv_hist_v)[1u * width + ch] = __float2bfloat16_rn(hv[2]);
            const_cast<__nv_bfloat16*>(conv_hist_v)[2u * width + ch] = v_raw[ch];
        }

        float qv = silu_f32(hq[0] * cq[0] + hq[1] * cq[1] + hq[2] * cq[2] + rq * cq[3]);
        float kv = silu_f32(hk[0] * ck[0] + hk[1] * ck[1] + hk[2] * ck[2] + rk * ck[3]);
        float vv = silu_f32(hv[0] * cv[0] + hv[1] * cv[1] + hv[2] * cv[2] + rv * cv[3]);

        // Head-wise L2-RMS normalization: q.rms(L2_EPS / 128), k.rms(L2_EPS / 128) * inv_sqrt(128)
        // [P0-2 FIX] Dedicated sm_q_inv / sm_k_inv + barrier before reusing sm_red!
        float qsq = warp_sum_f32(qv * qv);
        float ksq = warp_sum_f32(kv * kv);
        if (lane == 0u) sm_red[warp] = qsq;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 4u) ? sm_red[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm_q_inv = rsqrtf(t * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f));
        }
        __syncthreads();
        float q_inv = sm_q_inv;

        if (lane == 0u) sm_red[warp] = ksq;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 4u) ? sm_red[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm_k_inv = rsqrtf(t * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f)) * INV_SQRT128;
        }
        __syncthreads();
        float k_inv = sm_k_inv;

        // Exact KDA per-channel decay & scalar beta rate
        float fb = __bfloat162float(fb_raw[uint64_t(r) * width + ch]) + dtb;
        float dec_log = (1.0f / (1.0f + expf(-(fb * a_exp)))) * KIMI_GATE_LB;
        float rate    = 1.0f / (1.0f + expf(-__bfloat162float(b_raw[uint64_t(r) * PackedHeads + h])));

        sm_q[tid]   = qv * q_inv * (1.0f / 128.0f);  // fold delta scale (1/width) into q
        sm_k[tid]   = kv * k_inv;
        sm_v[tid]   = vv;
        sm_dec[tid] = expf(dec_log);
        __syncthreads();

        // Delta-rule state update: S[k_dim][v_dim] where thread tid owns column v_dim = tid!
        // State stored row-major [128_k][128_v] -> coalesced 128-thread loads across v_dim!
        // When kda_tree_states == nullptr (M=1 fast path), updates kda_state IN-PLACE (zero 143 MiB commit copy!)
        int32_t par = d_state ? d_state->tree_parent[r] : (int32_t(r) - 1);
        const float* s_in = (par < 0 || kda_tree_states == nullptr)
            ? (kda_state + uint64_t(h) * 16384u)
            : (kda_tree_states + (uint64_t(par) * PackedHeads + h) * 16384u);
        float* s_out = (kda_tree_states == nullptr)
            ? (const_cast<float*>(kda_state) + uint64_t(h) * 16384u)
            : (kda_tree_states + (uint64_t(r) * PackedHeads + h) * 16384u);

        // Pass 1: compute pred_v[tid] = sum_i (k[i] * dec[i] * S_in[i, tid])
        float pred_v = 0.0f;
        for (uint32_t i = 0u; i < KIMI_HEAD_DIM; i++) {
            float s_ij = s_in[i * KIMI_HEAD_DIM + tid] * sm_dec[i];
            pred_v = fmaf(sm_k[i], s_ij, pred_v);
        }
        float delta_v = (sm_v[tid] - pred_v) * rate;

        // Pass 2: update S_out[i, tid] and accumulate y[tid] = sum_i (q[i] * S_out[i, tid])
        float y_val = 0.0f;
        for (uint32_t i = 0u; i < KIMI_HEAD_DIM; i++) {
            float s_new = fmaf(sm_k[i], delta_v, s_in[i * KIMI_HEAD_DIM + tid] * sm_dec[i]);
            s_out[i * KIMI_HEAD_DIM + tid] = s_new;
            y_val = fmaf(sm_q[i], s_new, y_val);
        }

        // Fused o_norm (per-head RMSNorm) * sigmoid(g)
        float ysq = warp_sum_f32(y_val * y_val);
        if (lane == 0u) sm_red[warp] = ysq;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 4u) ? sm_red[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm_y_inv = rsqrtf(t * (1.0f / 128.0f) + KIMI_RMS_EPS);
        }
        __syncthreads();
        float g_sig = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[uint64_t(r) * width + ch])));
        float final_y = (y_val * sm_y_inv * on_w) * g_sig;

        out_bf16[uint64_t(r) * width + ch] = __float2bfloat16_rn(final_y);

        // Fused MXFP8 act_quant (each warp = 32 contiguous channels!) directly for o_proj!
        if (out_fp8) {
            float amax = warp_max_f32(fabsf(final_y));
            uint32_t sb = act_scale_ue8m0(amax);
            out_fp8[uint64_t(r) * width + ch] = quant_e4m3_byte(final_y, sb);
            if (lane == 0u) {
                out_fp8_scales[uint64_t(r) * (width / 32u) + h * 4u + warp] = static_cast<uint8_t>(sb);
            }
        }
        __syncthreads();
    }
}

}  // namespace kimi
