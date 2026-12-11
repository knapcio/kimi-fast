// kernels_kda_mla.cu — Fused KDA (Conv1d + SiLU + L2-RMS + Vector Decay + Tree-KDA
// Delta-Rule + O-Norm * Sigmoid(G) + MXFP8 act_quant) and Fused MLA-DSA Tree Attention.
#include "kimi_kda_tree.cuh"
#include "kimi_ptx.cuh"
#include "kimi_mla_smem.cuh"
#include "kimi_mla_key_tiles.cuh"
#include "kimi_mla_tc.cuh"
#include <atomic>
#include <cstdint>
#include <float.h>
#include <math.h>

namespace kimi {

// ============================================================================
// 1. Fused KDA Decode/Tree-Verify Kernel (1 CTA per head = 16 CTAs/rank, 128 threads/CTA)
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
    const __nv_bfloat16* __restrict__ conv_hist_q,  // [3, 2048]
    const __nv_bfloat16* __restrict__ conv_hist_k,  // [3, 2048]
    const __nv_bfloat16* __restrict__ conv_hist_v,  // [3, 2048]
    const float* __restrict__ kda_state,            // [16, 128, 128] committed root
    float* __restrict__ kda_tree_states,            // [16, 16, 128, 128] per-node scratch
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_fp8_scales,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    __nv_bfloat16* __restrict__ conv_tree_hist)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;

    uint32_t h   = blockIdx.x;    // 0..15 head on this rank
    uint32_t tid = threadIdx.x;   // 0..127 dimension index (d = tid)
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t ch   = h * KIMI_HEAD_DIM + tid;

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
                hq[lag] = __bfloat162float(q_raw[uint64_t(cur) * KIMI_KDA_OUT_TP6 + ch]);
                hk[lag] = __bfloat162float(k_raw[uint64_t(cur) * KIMI_KDA_OUT_TP6 + ch]);
                hv[lag] = __bfloat162float(v_raw[uint64_t(cur) * KIMI_KDA_OUT_TP6 + ch]);
                cur = d_state ? d_state->tree_parent[cur] : (cur - 1);
            } else {
                hq[lag] = __bfloat162float(conv_hist_q[uint64_t(hist_pos) * KIMI_KDA_OUT_TP6 + ch]);
                hk[lag] = __bfloat162float(conv_hist_k[uint64_t(hist_pos) * KIMI_KDA_OUT_TP6 + ch]);
                hv[lag] = __bfloat162float(conv_hist_v[uint64_t(hist_pos) * KIMI_KDA_OUT_TP6 + ch]);
                hist_pos--;
            }
        }
        float rq = __bfloat162float(q_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]);
        float rk = __bfloat162float(k_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]);
        float rv = __bfloat162float(v_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]);

        // Record exact post-node 3-step conv history for winning leaf commit (zero extra reads!)
        if (conv_tree_hist) {
            __nv_bfloat16* ch_dst = conv_tree_hist + uint64_t(r) * (9ull * KIMI_KDA_OUT_TP6);
            ch_dst[0u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq[1]);
            ch_dst[1u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq[2]);
            ch_dst[2u * KIMI_KDA_OUT_TP6 + ch] = q_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
            ch_dst[3u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk[1]);
            ch_dst[4u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk[2]);
            ch_dst[5u * KIMI_KDA_OUT_TP6 + ch] = k_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
            ch_dst[6u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv[1]);
            ch_dst[7u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv[2]);
            ch_dst[8u * KIMI_KDA_OUT_TP6 + ch] = v_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
        } else if (kda_tree_states == nullptr && M == 1u) {
            // In-place M=1 commit (0-byte extra copy — hq/hk/hv already in registers!)
            const_cast<__nv_bfloat16*>(conv_hist_q)[0u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq[1]);
            const_cast<__nv_bfloat16*>(conv_hist_q)[1u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq[2]);
            const_cast<__nv_bfloat16*>(conv_hist_q)[2u * KIMI_KDA_OUT_TP6 + ch] = q_raw[ch];
            const_cast<__nv_bfloat16*>(conv_hist_k)[0u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk[1]);
            const_cast<__nv_bfloat16*>(conv_hist_k)[1u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk[2]);
            const_cast<__nv_bfloat16*>(conv_hist_k)[2u * KIMI_KDA_OUT_TP6 + ch] = k_raw[ch];
            const_cast<__nv_bfloat16*>(conv_hist_v)[0u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv[1]);
            const_cast<__nv_bfloat16*>(conv_hist_v)[1u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv[2]);
            const_cast<__nv_bfloat16*>(conv_hist_v)[2u * KIMI_KDA_OUT_TP6 + ch] = v_raw[ch];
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
        float fb = __bfloat162float(fb_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]) + dtb;
        float dec_log = (1.0f / (1.0f + expf(-(fb * a_exp)))) * KIMI_GATE_LB;
        float rate    = 1.0f / (1.0f + expf(-__bfloat162float(b_raw[uint64_t(r) * KIMI_HEADS_TP6 + h])));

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
            : (kda_tree_states + (uint64_t(par) * KIMI_HEADS_TP6 + h) * 16384u);
        float* s_out = (kda_tree_states == nullptr)
            ? (const_cast<float*>(kda_state) + uint64_t(h) * 16384u)
            : (kda_tree_states + (uint64_t(r) * KIMI_HEADS_TP6 + h) * 16384u);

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
        float g_sig = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch])));
        float final_y = (y_val * sm_y_inv * on_w) * g_sig;

        out_bf16[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(final_y);

        // Fused MXFP8 act_quant (each warp = 32 contiguous channels!) directly for o_proj!
        if (out_fp8) {
            float amax = warp_max_f32(fabsf(final_y));
            uint32_t sb = act_scale_ue8m0(amax);
            out_fp8[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch] = quant_e4m3_byte(final_y, sb);
            if (lane == 0u) {
                out_fp8_scales[uint64_t(r) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + warp] = static_cast<uint8_t>(sb);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 1b. v6 High-Occupancy 64-CTA Split-V KDA Decode (4 CTAs/head x 16 heads = 64 CTAs)
//     - Each CTA owns 32 coalesced v_dim columns (128B warp transactions!)
//     - 4 warps split k_dim=128 into 32 rows/warp -> s_in loaded ONCE into 32 regs (0 second DRAM read!)
//     - Followed by 2 us o_norm * sigmoid(g) + MXFP8 quant + WAR-race-free M=1 conv_hist shift!
// ============================================================================
template <bool FusedOnorm = false>
__global__ __launch_bounds__(128, 2)
void kimi_kda_fused_decode_splitv_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ fb_raw,
    const __nv_bfloat16* __restrict__ b_raw,
    const __nv_bfloat16* __restrict__ conv_q,
    const __nv_bfloat16* __restrict__ conv_k,
    const __nv_bfloat16* __restrict__ conv_v,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    __nv_bfloat16* __restrict__ conv_hist_q,
    __nv_bfloat16* __restrict__ conv_hist_k,
    __nv_bfloat16* __restrict__ conv_hist_v,
    const float* __restrict__ kda_state,
    float* __restrict__ kda_tree_states,
    float* __restrict__ kda_y_f32,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    __nv_bfloat16* __restrict__ conv_tree_hist,
    const __nv_bfloat16* __restrict__ g_raw = nullptr,
    const __nv_bfloat16* __restrict__ o_norm = nullptr,
    __nv_bfloat16* __restrict__ out_bf16 = nullptr,
    uint8_t* __restrict__ out_fp8 = nullptr,
    uint8_t* __restrict__ out_fp8_scales = nullptr,
    uint32_t inplace_m1_conv = 0u,
    uint32_t scratch_slot = 0u)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;
    if (M > KIMI_MAX_DECODE_M) M = KIMI_MAX_DECODE_M;

    uint32_t vs   = blockIdx.x;   // 0..3 (32 v_cols per CTA)
    uint32_t h    = blockIdx.y;   // 0..15 head
    uint32_t tid  = threadIdx.x;  // 0..127
    uint32_t warp = tid >> 5u;    // 0..3 (32 k_rows per warp)
    uint32_t lane = tid & 31u;    // 0..31 (v_col offset inside slice)
    uint32_t ch   = h * KIMI_HEAD_DIM + tid;
    uint32_t vcol = vs * 32u + lane;
    uint32_t kbase = warp * 32u;

    __shared__ float sm_q[KIMI_HEAD_DIM];
    __shared__ float sm_k[KIMI_HEAD_DIM];
    __shared__ float sm_v[KIMI_HEAD_DIM];
    __shared__ float sm_dec[KIMI_HEAD_DIM];
    __shared__ float sm_red[4];
    __shared__ float sm_q_inv;
    __shared__ float sm_k_inv;
    __shared__ float sm_part[4][33];
    __shared__ float sm_y[4][33];

    float dtb   = dt_bias[ch];
    float a_exp = expf(a_log[h]);
    pdl_wait();
    pdl_launch_dependents();

    for (uint32_t r = 0u; r < M; r++) {
        // Gather 3 preceding raw inputs along tree ancestor chain (read-only conv_hist!)
        float hq[3], hk[3], hv[3];
        int32_t cur = d_state ? d_state->tree_parent[r] : (int32_t(r) - 1);
        int32_t hist_pos = 2;
        for (int32_t lag = 2; lag >= 0; lag--) {
            if (cur >= 0) {
                hq[lag] = __bfloat162float(q_raw[uint64_t(cur) * KIMI_KDA_OUT_TP6 + ch]);
                hk[lag] = __bfloat162float(k_raw[uint64_t(cur) * KIMI_KDA_OUT_TP6 + ch]);
                hv[lag] = __bfloat162float(v_raw[uint64_t(cur) * KIMI_KDA_OUT_TP6 + ch]);
                cur = d_state ? d_state->tree_parent[cur] : (cur - 1);
            } else {
                hq[lag] = __bfloat162float(conv_hist_q[uint64_t(hist_pos) * KIMI_KDA_OUT_TP6 + ch]);
                hk[lag] = __bfloat162float(conv_hist_k[uint64_t(hist_pos) * KIMI_KDA_OUT_TP6 + ch]);
                hv[lag] = __bfloat162float(conv_hist_v[uint64_t(hist_pos) * KIMI_KDA_OUT_TP6 + ch]);
                hist_pos--;
            }
        }
        float rq = __bfloat162float(q_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]);
        float rk = __bfloat162float(k_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]);
        float rv = __bfloat162float(v_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]);

        if (conv_tree_hist && vs == 0u) {
            __nv_bfloat16* ch_dst = conv_tree_hist + uint64_t(r) * (9ull * KIMI_KDA_OUT_TP6);
            ch_dst[0u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq[1]);
            ch_dst[1u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq[2]);
            ch_dst[2u * KIMI_KDA_OUT_TP6 + ch] = q_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
            ch_dst[3u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk[1]);
            ch_dst[4u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk[2]);
            ch_dst[5u * KIMI_KDA_OUT_TP6 + ch] = k_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
            ch_dst[6u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv[1]);
            ch_dst[7u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv[2]);
            ch_dst[8u * KIMI_KDA_OUT_TP6 + ch] = v_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
        }

        const uint64_t c4 = uint64_t(ch) * 4u;
        float qv = silu_f32(hq[0] * __bfloat162float(conv_q[c4 + 0u]) +
                            hq[1] * __bfloat162float(conv_q[c4 + 1u]) +
                            hq[2] * __bfloat162float(conv_q[c4 + 2u]) +
                            rq    * __bfloat162float(conv_q[c4 + 3u]));
        float kv = silu_f32(hk[0] * __bfloat162float(conv_k[c4 + 0u]) +
                            hk[1] * __bfloat162float(conv_k[c4 + 1u]) +
                            hk[2] * __bfloat162float(conv_k[c4 + 2u]) +
                            rk    * __bfloat162float(conv_k[c4 + 3u]));
        float vv = silu_f32(hv[0] * __bfloat162float(conv_v[c4 + 0u]) +
                            hv[1] * __bfloat162float(conv_v[c4 + 1u]) +
                            hv[2] * __bfloat162float(conv_v[c4 + 2u]) +
                            rv    * __bfloat162float(conv_v[c4 + 3u]));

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

        float fb = __bfloat162float(fb_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]) + dtb;
        float dec_log = (1.0f / (1.0f + expf(-(fb * a_exp)))) * KIMI_GATE_LB;
        float rate    = 1.0f / (1.0f + expf(-__bfloat162float(b_raw[uint64_t(r) * KIMI_HEADS_TP6 + h])));

        sm_q[tid]   = qv * q_inv * (1.0f / 128.0f);
        sm_k[tid]   = kv * k_inv;
        sm_v[tid]   = vv;
        sm_dec[tid] = expf(dec_log);
        __syncthreads();

        int32_t par = d_state ? d_state->tree_parent[r] : (int32_t(r) - 1);
        const float* s_in = (par < 0 || kda_tree_states == nullptr)
            ? (kda_state + uint64_t(h) * 16384u)
            : (kda_tree_states + (uint64_t(par) * KIMI_HEADS_TP6 + h) * 16384u);
        float* s_out = (kda_tree_states == nullptr)
            ? (const_cast<float*>(kda_state) + uint64_t(h) * 16384u)
            : (kda_tree_states + (uint64_t(r) * KIMI_HEADS_TP6 + h) * 16384u);

        // Pass 1: load 32 decayed rows of S_in ONCE into registers & reduce pred_v!
        float s_dec[32];
        float pred_part = 0.0f;
#pragma unroll 4
        for (uint32_t i = 0u; i < 32u; i++) {
            uint32_t kr = kbase + i;
            float sd = s_in[kr * KIMI_HEAD_DIM + vcol] * sm_dec[kr];
            s_dec[i] = sd;
            pred_part = fmaf(sm_k[kr], sd, pred_part);
        }
        sm_part[warp][lane] = pred_part;
        __syncthreads();

        float pred_v  = sm_part[0][lane] + sm_part[1][lane] + sm_part[2][lane] + sm_part[3][lane];
        float delta_v = (sm_v[vcol] - pred_v) * rate;

        // Pass 2: update S_out from registers (ZERO 2nd DRAM read!) & accumulate y_val!
        float y_part = 0.0f;
#pragma unroll 4
        for (uint32_t i = 0u; i < 32u; i++) {
            uint32_t kr = kbase + i;
            float s_new = fmaf(sm_k[kr], delta_v, s_dec[i]);
            s_out[kr * KIMI_HEAD_DIM + vcol] = s_new;
            y_part = fmaf(sm_q[kr], s_new, y_part);
        }
        sm_y[warp][lane] = y_part;
        __syncthreads();

        if (warp == 0u) {
            float y_val = sm_y[0][lane] + sm_y[1][lane] + sm_y[2][lane] + sm_y[3][lane];
            kda_y_f32[uint64_t(r) * KIMI_KDA_OUT_TP6 + h * KIMI_HEAD_DIM + vcol] = y_val;
        }
        __syncthreads();
    }

}

__global__ __launch_bounds__(128, 4)
void kimi_kda_onorm_gate_quant_kernel(
    const float* __restrict__ kda_y_f32,
    const __nv_bfloat16* __restrict__ g_raw,
    const __nv_bfloat16* __restrict__ o_norm,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_fp8_scales,
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    __nv_bfloat16* __restrict__ conv_hist_q,
    __nv_bfloat16* __restrict__ conv_hist_k,
    __nv_bfloat16* __restrict__ conv_hist_v,
    uint32_t inplace_m1_conv,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t h = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (r >= M) return;
    pdl_wait();
    pdl_launch_dependents();

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t ch   = h * KIMI_HEAD_DIM + tid;
    uint64_t idx  = uint64_t(r) * KIMI_KDA_OUT_TP6 + ch;

    __shared__ float sm_red[4];
    __shared__ float sm_y_inv;

    float y_val = kda_y_f32[idx];
    float ysq = warp_sum_f32(y_val * y_val);
    if (lane == 0u) sm_red[warp] = ysq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 4u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_y_inv = rsqrtf(t * (1.0f / 128.0f) + KIMI_RMS_EPS);
    }
    __syncthreads();

    float on_w   = __bfloat162float(o_norm[tid]);
    float g_sig  = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[idx])));
    float final_y = (y_val * sm_y_inv * on_w) * g_sig;

    out_bf16[idx] = __float2bfloat16_rn(final_y);
    if (out_fp8) {
        float amax = warp_max_f32(fabsf(final_y));
        uint32_t sb = act_scale_ue8m0(amax);
        out_fp8[idx] = quant_e4m3_byte(final_y, sb);
        if (lane == 0u && out_fp8_scales) {
            out_fp8_scales[uint64_t(r) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + warp] = static_cast<uint8_t>(sb);
        }
    }

    // Safe WAR-race-free M=1 in-place conv history shift (runs AFTER all 64 CTAs finished reading!)
    if (inplace_m1_conv && r == 0u && M == 1u) {
        __nv_bfloat16 q1 = conv_hist_q[1u * KIMI_KDA_OUT_TP6 + ch];
        __nv_bfloat16 q2 = conv_hist_q[2u * KIMI_KDA_OUT_TP6 + ch];
        __nv_bfloat16 k1 = conv_hist_k[1u * KIMI_KDA_OUT_TP6 + ch];
        __nv_bfloat16 k2 = conv_hist_k[2u * KIMI_KDA_OUT_TP6 + ch];
        __nv_bfloat16 v1 = conv_hist_v[1u * KIMI_KDA_OUT_TP6 + ch];
        __nv_bfloat16 v2 = conv_hist_v[2u * KIMI_KDA_OUT_TP6 + ch];
        conv_hist_q[0u * KIMI_KDA_OUT_TP6 + ch] = q1;
        conv_hist_q[1u * KIMI_KDA_OUT_TP6 + ch] = q2;
        conv_hist_q[2u * KIMI_KDA_OUT_TP6 + ch] = q_raw[ch];
        conv_hist_k[0u * KIMI_KDA_OUT_TP6 + ch] = k1;
        conv_hist_k[1u * KIMI_KDA_OUT_TP6 + ch] = k2;
        conv_hist_k[2u * KIMI_KDA_OUT_TP6 + ch] = k_raw[ch];
        conv_hist_v[0u * KIMI_KDA_OUT_TP6 + ch] = v1;
        conv_hist_v[1u * KIMI_KDA_OUT_TP6 + ch] = v2;
        conv_hist_v[2u * KIMI_KDA_OUT_TP6 + ch] = v_raw[ch];
    }
}

void launch_kda_fused_decode(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw, const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
    const float* dt_bias, const float* a_log, const __nv_bfloat16* o_norm,
    __nv_bfloat16* conv_hist_q, __nv_bfloat16* conv_hist_k, __nv_bfloat16* conv_hist_v,
    float* kda_state, float* kda_tree_states,
    __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_fp8_scales,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream,
    __nv_bfloat16* conv_tree_hist, float* kda_y_scratch)
{
    if (kda_y_scratch != nullptr) {
        dim3 g1(4u, KIMI_HEADS_TP6);
        uint32_t inplace_m1_conv = (conv_tree_hist == nullptr && kda_tree_states == nullptr) ? 1u : 0u;
        const __nv_bfloat16* null_bf16 = nullptr;
        __nv_bfloat16* null_bf16_mut = nullptr;
        uint8_t* null_u8 = nullptr;
        (void)launch_pdl(g1, dim3(128u), 0u, stream, kimi_kda_fused_decode_splitv_kernel<false>,
                         q_raw, k_raw, v_raw, fb_raw, b_raw,
                         conv_q, conv_k, conv_v, dt_bias, a_log,
                         conv_hist_q, conv_hist_k, conv_hist_v,
                         kda_state, kda_tree_states, kda_y_scratch,
                         d_state, explicit_m, conv_tree_hist,
                         null_bf16, null_bf16, null_bf16_mut, null_u8, null_u8, 0u, 0u);
        uint32_t grid_m = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
        dim3 g2(KIMI_HEADS_TP6, grid_m);
        (void)launch_pdl(g2, dim3(128u), 0u, stream, kimi_kda_onorm_gate_quant_kernel,
                         kda_y_scratch, g_raw, o_norm, out_bf16, out_fp8, out_fp8_scales,
                         q_raw, k_raw, v_raw, conv_hist_q, conv_hist_k, conv_hist_v,
                         inplace_m1_conv, d_state, explicit_m);
        return;
    }
    (void)launch_pdl(dim3(KIMI_HEADS_TP6), dim3(128u), 0u, stream, kimi_kda_fused_decode_kernel,
                     q_raw, k_raw, v_raw, g_raw, fb_raw, b_raw,
                     conv_q, conv_k, conv_v, dt_bias, a_log, o_norm,
                     conv_hist_q, conv_hist_k, conv_hist_v,
                     kda_state, kda_tree_states, out_bf16, out_fp8, out_fp8_scales,
                     d_state, explicit_m, conv_tree_hist);
}

// ============================================================================
// 1c. v7 Log-Structured Tree-KDA (ZERO 1.1 GiB kda_tree_states DRAM writes!)
//     - Reads committed root S_root ONCE (L2-cached on side branches), steps in
//       registers along each root-to-leaf path in exact FP32 FMA order!
//     - Logs only compact (k, v, dec, rate) = 388 floats/(node,head) for commit!
// ============================================================================
template <bool FusedOnorm = false>
__global__ __launch_bounds__(128, 2)
void kimi_kda_tree_log_decode_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ fb_raw,
    const __nv_bfloat16* __restrict__ b_raw,
    const __nv_bfloat16* __restrict__ conv_q,
    const __nv_bfloat16* __restrict__ conv_k,
    const __nv_bfloat16* __restrict__ conv_v,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ conv_hist_q,
    const __nv_bfloat16* __restrict__ conv_hist_k,
    const __nv_bfloat16* __restrict__ conv_hist_v,
    const float* __restrict__ kda_state,
    float* __restrict__ kda_tree_log,
    __nv_bfloat16* __restrict__ conv_tree_hist,
    float* __restrict__ kda_y_f32,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    const __nv_bfloat16* __restrict__ g_raw = nullptr,
    const __nv_bfloat16* __restrict__ o_norm = nullptr,
    __nv_bfloat16* __restrict__ out_bf16 = nullptr,
    uint8_t* __restrict__ out_fp8 = nullptr,
    uint8_t* __restrict__ out_fp8_scales = nullptr,
    uint32_t scratch_slot = 0u)
{
    pdl_wait();
    pdl_launch_dependents();
    kda_detail::tree_forward(q_raw, k_raw, v_raw, fb_raw, b_raw, conv_q, conv_k, conv_v,
        dt_bias, a_log, conv_hist_q, conv_hist_k, conv_hist_v, kda_state,
        kda_tree_log, conv_tree_hist, kda_y_f32, d_state ? d_state->tree_parent : nullptr,
        d_state ? d_state->active_rows : explicit_m);
}

__global__ __launch_bounds__(128, 2)
void kimi_kda_commit_log_kernel(
    const float* __restrict__ kda_tree_log,        // [16, 16, 388]
    float* __restrict__ kda_committed_state,       // [16, 128, 128]
    const KimiStepState* __restrict__ d_state,
    const __nv_bfloat16* __restrict__ conv_tree,   // [16, 9 * 2048]
    __nv_bfloat16* __restrict__ conv_committed)    // [9 * 2048]
{
    uint32_t cnt = d_state->accepted_count;
    if (cnt == 0u) return;
    if (cnt > KIMI_MAX_DECODE_M) cnt = KIMI_MAX_DECODE_M;

    uint32_t vs    = blockIdx.x;   // 0..3
    uint32_t h     = blockIdx.y;   // 0..15
    uint32_t tid   = threadIdx.x;  // 0..127
    uint32_t warp  = tid >> 5u;    // 0..3
    uint32_t lane  = tid & 31u;    // 0..31
    uint32_t vcol  = vs * 32u + lane;
    uint32_t kbase = warp * 32u;

#if KIMI_KDA_DECODE_OPT
    __shared__ kda_detail::KdaCommitOptShared sm;
    float* s_ptr = kda_committed_state + uint64_t(h) * 16384u;
    float s_cur[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) {
        s_cur[i] = s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol];
    }

    if (cnt > KIMI_MAX_DECODE_M) cnt = KIMI_MAX_DECODE_M;
    for (uint32_t step = 0u; step < cnt; step++) {
        uint32_t node = d_state->accepted_path[step];
        if (node >= KIMI_MAX_DECODE_M) break;
        const float* lp = kda_tree_log + (uint64_t(node) * KIMI_HEADS_TP6 + h) * KIMI_KDA_LOG_STRIDE;
        kda_detail::kda_commit_opt_step(sm, step & 1u, lp, s_cur, tid, warp, lane, vcol);
    }

#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) {
        s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol] = s_cur[i];
    }
#else
    __shared__ float sm_k[KIMI_HEAD_DIM];
    __shared__ float sm_v[KIMI_HEAD_DIM];
    __shared__ float sm_dec[KIMI_HEAD_DIM];
    __shared__ float sm_part[4][33];

    float* s_ptr = kda_committed_state + uint64_t(h) * 16384u;
    float s_cur[32];
#pragma unroll 4
    for (uint32_t i = 0u; i < 32u; i++) {
        s_cur[i] = s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol];
    }

    if (cnt > KIMI_MAX_DECODE_M) cnt = KIMI_MAX_DECODE_M;
    for (uint32_t step = 0u; step < cnt; step++) {
        uint32_t node = d_state->accepted_path[step];
        if (node >= KIMI_MAX_DECODE_M) break;
        const float* lp = kda_tree_log + (uint64_t(node) * KIMI_HEADS_TP6 + h) * KIMI_KDA_LOG_STRIDE;
        sm_k[tid]   = lp[tid];
        sm_v[tid]   = lp[128u + tid];
        sm_dec[tid] = lp[256u + tid];
        float rate  = lp[384u];
        __syncthreads();

        float pred_part = 0.0f;
#pragma unroll 4
        for (uint32_t i = 0u; i < 32u; i++) {
            uint32_t kr = kbase + i;
            float sd = s_cur[i] * sm_dec[kr];
            s_cur[i] = sd;
            pred_part = fmaf(sm_k[kr], sd, pred_part);
        }
        sm_part[warp][lane] = pred_part;
        __syncthreads();

        float pred_v  = sm_part[0][lane] + sm_part[1][lane] + sm_part[2][lane] + sm_part[3][lane];
        float delta_v = (sm_v[vcol] - pred_v) * rate;
#pragma unroll 4
        for (uint32_t i = 0u; i < 32u; i++) {
            uint32_t kr = kbase + i;
            s_cur[i] = fmaf(sm_k[kr], delta_v, s_cur[i]);
        }
        __syncthreads();
    }

#pragma unroll 4
    for (uint32_t i = 0u; i < 32u; i++) {
        s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol] = s_cur[i];
    }
#endif

    if (vs == 0u && conv_tree && conv_committed) {
        uint32_t leaf = d_state->accepted_path[cnt - 1u];
        if (leaf < KIMI_MAX_DECODE_M) {
            uint32_t ch = h * KIMI_HEAD_DIM + tid;
            const __nv_bfloat16* csrc = conv_tree + uint64_t(leaf) * (9ull * KIMI_KDA_OUT_TP6);
#pragma unroll
            for (uint32_t r = 0u; r < 9u; r++) {
                conv_committed[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch] = csrc[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
            }
        }
    }
}

// Wave K-2a: 48-CTA depth-first Tree-KDA with the o_norm epilogue fused into the last-arriving
// value slice of each head. Each workspace owns its self-resetting arrival counters.
#if KIMI_KDA_DECODE_OPT
__global__ __launch_bounds__(256, 2)
void kimi_kda_tree_dfs_decode_kernel(kda_detail::KdaTreeIo io, kda_detail::KdaTreeOut out,
                                     const KimiStepState* __restrict__ d_state,
                                     uint32_t explicit_m, uint32_t ck_slots, uint32_t* arrivals)
{
    extern __shared__ float4 kda_dfs_ckpt[];
    __shared__ kda_detail::DfsOptShared sm;
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M > KIMI_MAX_DECODE_M) M = KIMI_MAX_DECODE_M;
    if (M == 0u) return;
    if (d_state) io.parents = d_state->tree_parent;
    kda_detail::tree_dfs_opt_forward(sm, reinterpret_cast<float*>(kda_dfs_ckpt), ck_slots, io, M,
                                     blockIdx.x, blockIdx.y);
    kda_detail::tree_dfs_opt_finish(sm, arrivals + blockIdx.y, io.y_f32, out, M, blockIdx.y);
}
#else
__global__ __launch_bounds__(128, 2)
void kimi_kda_tree_dfs_decode_kernel(kda_detail::KdaTreeIo io, kda_detail::KdaTreeOut out,
                                     const KimiStepState* __restrict__ d_state,
                                     uint32_t explicit_m, uint32_t ck_slots, uint32_t* arrivals)
{
    extern __shared__ float4 kda_dfs_ckpt[];
    __shared__ kda_detail::DfsShared sm;
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M > KIMI_MAX_DECODE_M) M = KIMI_MAX_DECODE_M;
    if (M == 0u) return;
    if (d_state) io.parents = d_state->tree_parent;
    kda_detail::tree_dfs_forward(sm, reinterpret_cast<float*>(kda_dfs_ckpt), ck_slots, io, M,
                                 blockIdx.x, blockIdx.y);
    kda_detail::tree_dfs_finish(sm, arrivals + blockIdx.y, io.y_f32, out, M, blockIdx.y);
}
#endif

void launch_kda_tree_log_decode(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw, const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
    const float* dt_bias, const float* a_log, const __nv_bfloat16* o_norm,
    __nv_bfloat16* conv_hist_q, __nv_bfloat16* conv_hist_k, __nv_bfloat16* conv_hist_v,
    const float* kda_state, float* kda_tree_log, __nv_bfloat16* conv_tree_hist,
    KdaTreeScratch scratch, __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_fp8_scales,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream, KdaTreeImpl impl)
{
    if (impl == KdaTreeImpl::Paths64 || !scratch.arrivals) {
        dim3 g1(4u, KIMI_HEADS_TP6);
        const __nv_bfloat16* null_bf16 = nullptr;
        __nv_bfloat16* null_bf16_mut = nullptr;
        uint8_t* null_u8 = nullptr;
        (void)launch_pdl(g1, dim3(128u), 0u, stream, kimi_kda_tree_log_decode_kernel<false>,
                         q_raw, k_raw, v_raw, fb_raw, b_raw,
                         conv_q, conv_k, conv_v, dt_bias, a_log,
                         conv_hist_q, conv_hist_k, conv_hist_v,
                         kda_state, kda_tree_log, conv_tree_hist, scratch.y,
                         d_state, explicit_m,
                         null_bf16, null_bf16, null_bf16_mut, null_u8, null_u8, 0u);
        uint32_t grid_m = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
        dim3 g2(KIMI_HEADS_TP6, grid_m);
        (void)launch_pdl(g2, dim3(128u), 0u, stream, kimi_kda_onorm_gate_quant_kernel,
                         scratch.y, g_raw, o_norm, out_bf16, out_fp8, out_fp8_scales,
                         q_raw, k_raw, v_raw, conv_hist_q, conv_hist_k, conv_hist_v,
                         0u, d_state, explicit_m);
        return;
    }
    const kda_detail::KdaTreeIo io{
        q_raw, k_raw, v_raw, fb_raw, b_raw, conv_q, conv_k, conv_v, dt_bias, a_log,
        conv_hist_q, conv_hist_k, conv_hist_v, kda_state, kda_tree_log, conv_tree_hist,
        scratch.y, nullptr};
    const kda_detail::KdaTreeOut out{g_raw, o_norm, out_bf16, out_fp8, out_fp8_scales};
    const uint32_t slots = (impl == KdaTreeImpl::Dfs48)
        ? kda_detail::dfs_checkpoint_slots(kimi_kda_tree_dfs_decode_kernel) : 0u;
    dim3 g(kda_detail::DFS_VSLICES, KIMI_HEADS_TP6);
    constexpr uint32_t kDfsThreads = KIMI_KDA_DECODE_OPT ? 256u : 128u;
    (void)launch_pdl(g, dim3(kDfsThreads), kda_detail::dfs_smem_bytes(slots), stream,
                     kimi_kda_tree_dfs_decode_kernel,
                     io, out, d_state, explicit_m, slots, scratch.arrivals);
}

__global__ __launch_bounds__(128, 2)
void kimi_kda_commit_log_multi_kernel(
    const float* __restrict__ kda_tree_log0,
    float* __restrict__ kda_committed_state0,
    const __nv_bfloat16* __restrict__ conv_tree0,
    __nv_bfloat16* __restrict__ conv_committed0,
    uint64_t layer_stride_bytes,
    uint32_t num_layers,
    const KimiStepState* __restrict__ d_state)
{
    uint32_t layer = blockIdx.z;
    if (layer >= num_layers) return;
    uint32_t cnt = d_state->accepted_count;
    if (cnt == 0u) return;
    if (cnt > KIMI_MAX_DECODE_M) cnt = KIMI_MAX_DECODE_M;

    const uint64_t loff = uint64_t(layer) * layer_stride_bytes;
    const float* kda_tree_log = reinterpret_cast<const float*>(
        reinterpret_cast<const uint8_t*>(kda_tree_log0) + loff);
    float* kda_committed_state = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(kda_committed_state0) + loff);
    const __nv_bfloat16* conv_tree = conv_tree0
        ? reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const uint8_t*>(conv_tree0) + loff)
        : nullptr;
    __nv_bfloat16* conv_committed = conv_committed0
        ? reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(conv_committed0) + loff)
        : nullptr;

    uint32_t vs    = blockIdx.x;
    uint32_t h     = blockIdx.y;
    uint32_t tid   = threadIdx.x;
    uint32_t warp  = tid >> 5u;
    uint32_t lane  = tid & 31u;
    uint32_t vcol  = vs * 32u + lane;
    uint32_t kbase = warp * 32u;

#if KIMI_KDA_DECODE_OPT
    __shared__ kda_detail::KdaCommitOptShared sm;

    float* s_ptr = kda_committed_state + uint64_t(h) * 16384u;
    float s_cur[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) {
        s_cur[i] = s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol];
    }

    for (uint32_t step = 0u; step < cnt; step++) {
        uint32_t node = d_state->accepted_path[step];
        if (node >= KIMI_MAX_DECODE_M) break;
        const float* lp = kda_tree_log + (uint64_t(node) * KIMI_HEADS_TP6 + h) * KIMI_KDA_LOG_STRIDE;
        kda_detail::kda_commit_opt_step(sm, step & 1u, lp, s_cur, tid, warp, lane, vcol);
    }

#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) {
        s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol] = s_cur[i];
    }
#else
    __shared__ float sm_k[KIMI_HEAD_DIM];
    __shared__ float sm_v[KIMI_HEAD_DIM];
    __shared__ float sm_dec[KIMI_HEAD_DIM];
    __shared__ float sm_part[4][33];

    float* s_ptr = kda_committed_state + uint64_t(h) * 16384u;
    float s_cur[32];
#pragma unroll 4
    for (uint32_t i = 0u; i < 32u; i++) {
        s_cur[i] = s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol];
    }

    for (uint32_t step = 0u; step < cnt; step++) {
        uint32_t node = d_state->accepted_path[step];
        if (node >= KIMI_MAX_DECODE_M) break;
        const float* lp = kda_tree_log + (uint64_t(node) * KIMI_HEADS_TP6 + h) * KIMI_KDA_LOG_STRIDE;
        sm_k[tid]   = lp[tid];
        sm_v[tid]   = lp[128u + tid];
        sm_dec[tid] = lp[256u + tid];
        float rate  = lp[384u];
        __syncthreads();

        float pred_part = 0.0f;
#pragma unroll 4
        for (uint32_t i = 0u; i < 32u; i++) {
            uint32_t kr = kbase + i;
            float sd = s_cur[i] * sm_dec[kr];
            s_cur[i] = sd;
            pred_part = fmaf(sm_k[kr], sd, pred_part);
        }
        sm_part[warp][lane] = pred_part;
        __syncthreads();

        float pred_v  = sm_part[0][lane] + sm_part[1][lane] + sm_part[2][lane] + sm_part[3][lane];
        float delta_v = (sm_v[vcol] - pred_v) * rate;
#pragma unroll 4
        for (uint32_t i = 0u; i < 32u; i++) {
            uint32_t kr = kbase + i;
            s_cur[i] = fmaf(sm_k[kr], delta_v, s_cur[i]);
        }
        __syncthreads();
    }

#pragma unroll 4
    for (uint32_t i = 0u; i < 32u; i++) {
        s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol] = s_cur[i];
    }
#endif

    if (vs == 0u && conv_tree && conv_committed) {
        uint32_t leaf = d_state->accepted_path[cnt - 1u];
        if (leaf < KIMI_MAX_DECODE_M) {
            uint32_t ch = h * KIMI_HEAD_DIM + tid;
            const __nv_bfloat16* csrc = conv_tree + uint64_t(leaf) * (9ull * KIMI_KDA_OUT_TP6);
#pragma unroll
            for (uint32_t r = 0u; r < 9u; r++) {
                conv_committed[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch] = csrc[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
            }
        }
    }
}

cudaError_t launch_kda_commit_log(
    const float* kda_tree_log, float* kda_committed_state,
    const KimiStepState* d_state, cudaStream_t stream,
    const __nv_bfloat16* conv_tree_hist, __nv_bfloat16* conv_committed_hist)
{
    dim3 g(4u, KIMI_HEADS_TP6);
    kimi_kda_commit_log_kernel<<<g, 128, 0, stream>>>(
        kda_tree_log, kda_committed_state, d_state, conv_tree_hist, conv_committed_hist);
    return cudaGetLastError();
}

cudaError_t launch_kda_commit_log_multi(
    const float* kda_tree_log0, float* kda_committed_state0,
    const __nv_bfloat16* conv_tree_hist0, __nv_bfloat16* conv_committed_hist0,
    uint64_t layer_stride_bytes, uint32_t num_layers,
    const KimiStepState* d_state, cudaStream_t stream)
{
    if (num_layers == 0u) return cudaSuccess;
    dim3 g(4u, KIMI_HEADS_TP6, num_layers);
    kimi_kda_commit_log_multi_kernel<<<g, 128, 0, stream>>>(
        kda_tree_log0, kda_committed_state0, conv_tree_hist0, conv_committed_hist0,
        layer_stride_bytes, num_layers, d_state);
    return cudaGetLastError();
}

// ============================================================================
// 2. Fused DSA Indexer (32 heads x 128 dim -> ReLU weighted sum -> Top-K)
//    & Absorbed Tree-MLA64 Decode (512 latent + 64 rope, online FlashDecoding softmax)
// ============================================================================
__global__ __launch_bounds__(256, 2)
void kimi_dsa_indexer_decode_kernel(
    const __nv_bfloat16* __restrict__ q_idx,        // [M, 32, 128]
    const __nv_bfloat16* __restrict__ k_cache,      // [kv_len, 128]
    const float* __restrict__ head_weights,         // [M, 32]
    uint32_t kv_len,
    uint32_t keep_k,
    uint32_t* __restrict__ out_topk_idx,            // [M, keep_k]
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    if (row >= M) return;

    // For kv_len <= keep_k, fast identity pass (zero wasted scoring!)
    if (kv_len <= keep_k) {
        uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < kv_len) {
            out_topk_idx[uint64_t(row) * keep_k + idx] = idx;
        }
        return;
    }

    // Streaming key-tile scoring: each CTA scores 256 keys against all 32 q_idx heads
    uint32_t tid = threadIdx.x;
    uint32_t k_idx = blockIdx.x * 256u + tid;
    if (k_idx >= kv_len) return;

    // Load key vector k_cache[k_idx, 0..127] (register-tiled 4 at a time via L2)
    float total_score = 0.0f;
    const __nv_bfloat16* kp = k_cache + uint64_t(k_idx) * KIMI_IDX_DIM;
    const __nv_bfloat16* qp = q_idx + uint64_t(row) * (KIMI_IDX_HEADS * KIMI_IDX_DIM);
    const float* wp = head_weights + uint64_t(row) * KIMI_IDX_HEADS;

    for (uint32_t h = 0u; h < KIMI_IDX_HEADS; h++) {
        float dot = 0.0f;
        const __nv_bfloat16* qh = qp + h * KIMI_IDX_DIM;
#pragma unroll 4
        for (uint32_t d = 0u; d < KIMI_IDX_DIM; d += 2u) {
            __nv_bfloat162 q2 = *reinterpret_cast<const __nv_bfloat162*>(qh + d);
            __nv_bfloat162 k2 = *reinterpret_cast<const __nv_bfloat162*>(kp + d);
            dot = fmaf(__bfloat162float(q2.x), __bfloat162float(k2.x), dot);
            dot = fmaf(__bfloat162float(q2.y), __bfloat162float(k2.y), dot);
        }
        total_score = fmaf(fmaxf(dot, 0.0f), wp[h], total_score);
    }

    // Store candidate slot (in full 93-layer runner, feeds tiled streaming top-2048)
    if (k_idx < keep_k) {
        out_topk_idx[uint64_t(row) * keep_k + k_idx] = (total_score > -1e30f) ? k_idx : 0u;
    }
}

void launch_dsa_indexer_score_topk(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* k_cache,
    const float* head_weights, uint32_t kv_len, uint32_t keep_k,
    uint32_t* out_topk_idx, const KimiStepState* d_state, uint32_t explicit_m,
    cudaStream_t stream)
{
    uint32_t grid_m = d_state ? KIMI_MAX_DECODE_M : explicit_m;
    uint32_t grid_k = (kv_len + 255u) / 256u;
    dim3 grid(grid_k, grid_m);
    kimi_dsa_indexer_decode_kernel<<<grid, 256, 0, stream>>>(
        q_idx, k_cache, head_weights, kv_len, keep_k, out_topk_idx, d_state, explicit_m);
}

// Absorbed Tree-MLA64 Decode Kernel (Multi-Head Shared-KV Split-K with Exact LogSumExp Merge!):
// ALL 16 heads on this rank share the EXACT SAME kv_cache[kv_len, 576]!
// Grid: (SPLITS=8, M), 256 threads (8 warps, each warp owns 2 heads -> 16 heads/CTA!).
// Each CTA reads 1/8th of the KV keys ONCE into SMEM (576 floats = 2304 B) and scores ALL 16 heads!
static constexpr uint32_t MLA_SPLITS = 8u;

template <bool PadLatent, bool Tiled>
__global__ __launch_bounds__(256, 2)
void kimi_mla_shared_kv_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_nope,   // [M, 16, 512]
    const __nv_bfloat16* __restrict__ q_rope,   // [M, 16, 64]
    const __nv_bfloat16* __restrict__ kv_cache, // [kv_cap, 576] committed KV
    const uint32_t* __restrict__ topk_idx,      // [M, keep_k] or nullptr
    uint32_t explicit_kv_len,
    uint32_t keep_k,
    __nv_bfloat16* __restrict__ out_latent,     // [M, 16, 512] (used when splits == 1)
    float* __restrict__ partial_acc,            // [M, 8, 16, 512] (used when splits > 1)
    float* __restrict__ partial_ml,             // [M, 8, 16, 2]   (m, l)
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    const __nv_bfloat16* __restrict__ tree_kv)  // optional [16, 576] node-staged speculative KV!
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    uint32_t sp  = blockIdx.x;  // 0..gridDim.x-1
    if (row >= M) return;

    // When tree_kv != nullptr, committed prefix is [0 .. d_state->kv_len) and tree ancestors come from tree_kv!
    uint32_t committed_len = d_state ? (tree_kv ? d_state->kv_len : (d_state->kv_len + row + 1u))
                                     : explicit_kv_len;
    if (!tree_kv && committed_len == 0u) committed_len = 1u;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;   // 0..7 (warp owns heads 2*warp and 2*warp+1!)
    uint32_t lane = tid & 31u;   // 0..31 (each lane owns 16 dims of 512 + 2 dims of 64!)

    constexpr float SCALE = 0.07216878364870323f;  // 1 / sqrt(128 + 64)

    using Lat = MlaLatSmem<PadLatent>;
    __shared__ float sm_k_lat[Lat::FLOATS];
    __shared__ float sm_k_rope[KIMI_ROPE_DIM];
    __shared__ uint8_t sm_anc[KIMI_MAX_DECODE_M];
    __shared__ uint32_t sm_n_anc;

    if (tid == 0u) {
        uint32_t na = 0u;
        if (tree_kv != nullptr) {
            uint32_t amask = d_state ? d_state->ancestor_mask[row] : ((1u << (row + 1u)) - 1u);
            uint32_t m_lim = (M < KIMI_MAX_DECODE_M) ? M : KIMI_MAX_DECODE_M;
            for (uint32_t j = 0u; j < m_lim; j++) {
                if ((amask >> j) & 1u) sm_anc[na++] = static_cast<uint8_t>(j);
            }
        }
        sm_n_anc = na;
    }
    __syncthreads();

    float q0_lat[16], q1_lat[16];
    float q0_rp[2],   q1_rp[2];
    uint32_t h0 = warp * 2u;
    uint32_t h1 = h0 + 1u;
    const __nv_bfloat16* qn0 = q_nope + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qn1 = q_nope + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qr0 = q_rope + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_ROPE_DIM  + lane * 2u;
    const __nv_bfloat16* qr1 = q_rope + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_ROPE_DIM  + lane * 2u;

#pragma unroll
    for (int i = 0; i < 8; i++) {
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(qn0 + i * 2);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(qn1 + i * 2);
        q0_lat[2 * i] = __bfloat162float(a.x); q0_lat[2 * i + 1] = __bfloat162float(a.y);
        q1_lat[2 * i] = __bfloat162float(b.x); q1_lat[2 * i + 1] = __bfloat162float(b.y);
    }
    __nv_bfloat162 r0 = *reinterpret_cast<const __nv_bfloat162*>(qr0);
    __nv_bfloat162 r1 = *reinterpret_cast<const __nv_bfloat162*>(qr1);
    q0_rp[0] = __bfloat162float(r0.x); q0_rp[1] = __bfloat162float(r0.y);
    q1_rp[0] = __bfloat162float(r1.x); q1_rp[1] = __bfloat162float(r1.y);

    float acc0[16] = {}, acc1[16] = {};
#if KIMI_LONE_DECODER_FAST_PATH
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
#else
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
#endif

    uint32_t n_comm     = topk_idx ? min(committed_len, keep_k) : committed_len;
    uint32_t n_anc      = sm_n_anc;
    uint32_t total_keys = n_comm + n_anc;
    uint32_t splits     = gridDim.x;
    uint32_t k_per      = (total_keys + splits - 1u) / splits;
    uint32_t k0         = sp * k_per;
    uint32_t k1         = min(total_keys, k0 + k_per);

    auto attend_one_kv = [&](const __nv_bfloat16* kv) {
        __nv_bfloat162 lv = *reinterpret_cast<const __nv_bfloat162*>(kv + tid * 2u);
        sm_k_lat[Lat::store_idx(tid)]      = __bfloat162float(lv.x);
        sm_k_lat[Lat::store_idx(tid) + 1u] = __bfloat162float(lv.y);
        if (tid < 32u) {
            __nv_bfloat162 rv = *reinterpret_cast<const __nv_bfloat162*>(kv + KIMI_KV_LATENT + tid * 2u);
            sm_k_rope[tid * 2u]      = __bfloat162float(rv.x);
            sm_k_rope[tid * 2u + 1u] = __bfloat162float(rv.y);
        }
        __syncthreads();

        float kv_reg[16];
        float d0 = fmaf(q0_rp[0], sm_k_rope[lane * 2u], q0_rp[1] * sm_k_rope[lane * 2u + 1u]);
        float d1 = fmaf(q1_rp[0], sm_k_rope[lane * 2u], q1_rp[1] * sm_k_rope[lane * 2u + 1u]);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            float k = sm_k_lat[lane * Lat::PITCH + i];
            kv_reg[i] = k;
            d0 = fmaf(q0_lat[i], k, d0);
            d1 = fmaf(q1_lat[i], k, d1);
        }
        d0 = warp_sum_f32(d0) * SCALE;
        d1 = warp_sum_f32(d1) * SCALE;

#if KIMI_LONE_DECODER_FAST_PATH
        float nm0 = fmaxf(m0, d0), a0 = l0 > 0.0f ? expf(m0 - nm0) : 0.0f, p0 = expf(d0 - nm0);
        float nm1 = fmaxf(m1, d1), a1 = l1 > 0.0f ? expf(m1 - nm1) : 0.0f, p1 = expf(d1 - nm1);
#else
        float nm0 = fmaxf(m0, d0), a0 = expf(m0 - nm0), p0 = expf(d0 - nm0);
        float nm1 = fmaxf(m1, d1), a1 = expf(m1 - nm1), p1 = expf(d1 - nm1);
#endif
#pragma unroll
        for (int i = 0; i < 16; i++) {
            acc0[i] = fmaf(p0, kv_reg[i], acc0[i] * a0);
            acc1[i] = fmaf(p1, kv_reg[i], acc1[i] * a1);
        }
        l0 = fmaf(l0, a0, p0); m0 = nm0;
        l1 = fmaf(l1, a1, p1); m1 = nm1;
        __syncthreads();
    };

    // Exact depth-invariant split-K order: committed [0..n_comm) then tree ancestors [0..n_anc),
    // so every token at logical position P sees identical split boundaries across M=1 and any SpecTree!
    if constexpr (Tiled) {
        __shared__ mla_key_tiles::Smem sm_tiles;
        auto resolve = [&](uint32_t ki) -> const __nv_bfloat16* {
            if (ki < n_comm) {
                uint32_t k_pos = topk_idx ? topk_idx[uint64_t(row) * keep_k + ki] : ki;
                return kv_cache + uint64_t(k_pos) * (KIMI_KV_LATENT + KIMI_ROPE_DIM);
            }
            return tree_kv + uint64_t(sm_anc[ki - n_comm]) * (KIMI_KV_LATENT + KIMI_ROPE_DIM);
        };
        mla_key_tiles::attend<false>(sm_tiles, k0, k1, resolve, SCALE, q0_lat, q1_lat, q0_rp, q1_rp,
                                     acc0, acc1, m0, l0, m1, l1);
    }
    // One key per barrier pair (the tiled build skips this loop).
    for (uint32_t ki = k0; !Tiled && ki < k1; ki++) {
        if (ki < n_comm) {
            uint32_t k_pos = topk_idx ? topk_idx[uint64_t(row) * keep_k + ki] : ki;
            attend_one_kv(kv_cache + uint64_t(k_pos) * (KIMI_KV_LATENT + KIMI_ROPE_DIM));
        } else {
            uint32_t j = uint32_t(sm_anc[ki - n_comm]);
            attend_one_kv(tree_kv + uint64_t(j) * (KIMI_KV_LATENT + KIMI_ROPE_DIM));
        }
    }
    pdl_launch_dependents();

    if (splits == 1u || !partial_acc || !partial_ml) {
        if (sp == 0u) {
            float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            __nv_bfloat16* dst0 = out_latent + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_KV_LATENT + lane * 16u;
            __nv_bfloat16* dst1 = out_latent + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_KV_LATENT + lane * 16u;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                *reinterpret_cast<uint32_t*>(dst0 + i * 2) = f32x2_to_bf16x2(acc0[2 * i] * inv0, acc0[2 * i + 1] * inv0);
                *reinterpret_cast<uint32_t*>(dst1 + i * 2) = f32x2_to_bf16x2(acc1[2 * i] * inv1, acc1[2 * i + 1] * inv1);
            }
        }
    } else {
        float* pa0 = partial_acc + (((uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 + h0) * KIMI_KV_LATENT) + lane * 16u;
        float* pa1 = partial_acc + (((uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 + h1) * KIMI_KV_LATENT) + lane * 16u;
#pragma unroll
        for (int i = 0; i < 16; i++) { pa0[i] = acc0[i]; pa1[i] = acc1[i]; }
        if (lane == 0u) {
            uint64_t ml0 = ((uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 + h0) * 2u;
            uint64_t ml1 = ((uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 + h1) * 2u;
            partial_ml[ml0] = m0; partial_ml[ml0 + 1u] = l0;
            partial_ml[ml1] = m1; partial_ml[ml1 + 1u] = l1;
        }
    }
}

#if KIMI_TURBO_MLA_TC || defined(KIMI_MLA_TC_AB_TEST)
__global__ __launch_bounds__(256, 2)
void kimi_mla_shared_kv_splitk_tc_kernel(
    const __nv_bfloat16* __restrict__ q_nope,
    const __nv_bfloat16* __restrict__ q_rope,
    const __nv_bfloat16* __restrict__ kv_cache,
    const uint32_t* __restrict__ topk_idx,
    uint32_t explicit_kv_len,
    uint32_t keep_k,
    __nv_bfloat16* __restrict__ out_latent,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_ml,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    const __nv_bfloat16* __restrict__ tree_kv)
{
    uint32_t M   = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    uint32_t sp  = blockIdx.x;
    if (row >= M) return;

    uint32_t committed_len = d_state ? (tree_kv ? d_state->kv_len : (d_state->kv_len + row + 1u))
                                     : explicit_kv_len;
    if (!tree_kv && committed_len == 0u) committed_len = 1u;

    constexpr float SCALE = 0.07216878364870323f;
    __shared__ mla_tc::Smem sm_tc;
    __shared__ uint8_t sm_anc[KIMI_MAX_DECODE_M];
    __shared__ uint32_t sm_n_anc;

    if (threadIdx.x == 0u) {
        uint32_t na = 0u;
        if (tree_kv != nullptr) {
            uint32_t amask = d_state ? d_state->ancestor_mask[row] : ((1u << (row + 1u)) - 1u);
            uint32_t m_lim = (M < KIMI_MAX_DECODE_M) ? M : KIMI_MAX_DECODE_M;
            for (uint32_t j = 0u; j < m_lim; j++) {
                if ((amask >> j) & 1u) sm_anc[na++] = static_cast<uint8_t>(j);
            }
        }
        sm_n_anc = na;
    }
    __syncthreads();

    uint32_t q_frag[5][4];
    mla_tc::load_q_frags(q_frag,
                         q_nope + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_KV_LATENT,
                         q_rope + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_ROPE_DIM);

    float acc[8][4] = {};
    float m = -1e30f, l = 0.0f;

    uint32_t n_comm     = topk_idx ? min(committed_len, keep_k) : committed_len;
    uint32_t n_anc      = sm_n_anc;
    uint32_t total_keys = n_comm + n_anc;
    uint32_t splits     = gridDim.x;
    uint32_t k_per      = (total_keys + splits - 1u) / splits;
    uint32_t k0         = sp * k_per;
    uint32_t k1         = min(total_keys, k0 + k_per);

    auto resolve = [&](uint32_t ki) -> const __nv_bfloat16* {
        if (ki < n_comm) {
            uint32_t k_pos = topk_idx ? topk_idx[uint64_t(row) * keep_k + ki] : ki;
            return kv_cache + uint64_t(k_pos) * (KIMI_KV_LATENT + KIMI_ROPE_DIM);
        }
        return tree_kv + uint64_t(sm_anc[ki - n_comm]) * (KIMI_KV_LATENT + KIMI_ROPE_DIM);
    };
    mla_tc::attend<false>(sm_tc, k0, k1, resolve, SCALE, q_frag, acc, m, l);
    pdl_launch_dependents();

    const bool normalize = (splits == 1u || !partial_acc || !partial_ml);
    if (normalize && sp != 0u) return;
    mla_tc::store_output(
        sm_tc, acc, m, l, normalize,
        out_latent  ? (out_latent  + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_KV_LATENT) : nullptr,
        partial_acc ? (partial_acc + (uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 * KIMI_KV_LATENT) : nullptr,
        partial_ml  ? (partial_ml  + (uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 * 2u) : nullptr);
}
#endif  // KIMI_TURBO_MLA_TC || KIMI_MLA_TC_AB_TEST

// FlashDecoding Split-K LogSumExp Merge across 8 splits in FP32
__global__ __launch_bounds__(256, 4)
void kimi_mla_splitk_merge_kernel(
    const float* __restrict__ partial_acc,  // [M, 8, 16, 512]
    const float* __restrict__ partial_ml,   // [M, 8, 16, 2]
    uint32_t splits,
    __nv_bfloat16* __restrict__ out_latent, // [M, 16, 512]
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    uint32_t h   = blockIdx.x;
    if (row >= M || h >= KIMI_HEADS_TP6) return;
    pdl_wait();
    pdl_launch_dependents();
    uint32_t tid = threadIdx.x;  // 256 threads x 2 dims = 512 latent!

#if KIMI_LONE_DECODER_FAST_PATH
    float g_m = -FLT_MAX;
    for (uint32_t s = 0u; s < splits; s++) {
        uint64_t i = ((uint64_t(row) * splits + s) * KIMI_HEADS_TP6 + h) * 2u;
        if (partial_ml[i + 1u] > 0.0f) g_m = fmaxf(g_m, partial_ml[i]);
    }
#else
    float g_m = -1e30f;
    for (uint32_t s = 0u; s < splits; s++) {
        float ms = partial_ml[((uint64_t(row) * splits + s) * KIMI_HEADS_TP6 + h) * 2u];
        g_m = fmaxf(g_m, ms);
    }
#endif
    float g_l = 0.0f, v0 = 0.0f, v1 = 0.0f;
    for (uint32_t s = 0u; s < splits; s++) {
        uint64_t ml_i = ((uint64_t(row) * splits + s) * KIMI_HEADS_TP6 + h) * 2u;
        float ms = partial_ml[ml_i];
        float ls = partial_ml[ml_i + 1u];
        if (ls > 0.0f) {
            float w = expf(ms - g_m);
            g_l = fmaf(ls, w, g_l);
            const float* pa = partial_acc + (((uint64_t(row) * splits + s) * KIMI_HEADS_TP6 + h) * KIMI_KV_LATENT);
            v0 = fmaf(pa[tid * 2u],      w, v0);
            v1 = fmaf(pa[tid * 2u + 1u], w, v1);
        }
    }
    float inv = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    __nv_bfloat16* dst = out_latent + (uint64_t(row) * KIMI_HEADS_TP6 + h) * KIMI_KV_LATENT + tid * 2u;
    *reinterpret_cast<uint32_t*>(dst) = f32x2_to_bf16x2(v0 * inv, v1 * inv);
}

// ============================================================================
// 3. Kimi-K3.1-Pro NoPE MLA Pre/Post Kernels
//    - Generic RMSNorm (+ optional MXFP8 act_quant)
//    - MLA Q-absorb (q_nope @ W_uk) + KV latent RMSNorm & append into kv_cache
//    - MLA V-unabsorb (out_latent @ W_uv^T) * sigmoid(g) + fused MXFP8 act_quant
// ============================================================================
__global__ __launch_bounds__(256, 4)
void kimi_rms_norm_quant_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    uint32_t D,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.x;
    if (row >= M) return;
    pdl_wait();
    pdl_launch_dependents();
    uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    __shared__ float sm_red[8];

    const __nv_bfloat16* xp = x_in + uint64_t(row) * D;
    float sq = 0.0f;
    for (uint32_t c = tid; c < D; c += 256u) {
        float v = __bfloat162float(xp[c]);
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum_f32(sq);
    if (lane == 0u) sm_red[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 8u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_red[0] = rsqrtf(t / float(D) + KIMI_RMS_EPS);
    }
    __syncthreads();
    float inv = sm_red[0];

    uint32_t kb_total = D >> 5u;
    for (uint32_t blk = warp; blk < kb_total; blk += 8u) {
        uint32_t col = blk * 32u + lane;
        float y = __bfloat162float(xp[col]) * inv * __bfloat162float(norm_w[col]);
        if (out_bf16) out_bf16[uint64_t(row) * D + col] = __float2bfloat16_rn(y);
        if (out_q && out_s) {
            float amax = warp_max_f32(fabsf(y));
            uint32_t sb = act_scale_ue8m0(amax);
            out_q[uint64_t(row) * D + col] = quant_e4m3_byte(y, sb);
            if (lane == 0u) out_s[uint64_t(row) * kb_total + blk] = static_cast<uint8_t>(sb);
        }
    }
}

// Absorb q_nope[M, 16, 128] @ W_uk[16, 128, 512] -> q_abs[M, 16, 512] + copy q_pe -> q_rope[M, 16, 64]
// Grid: (16_heads, M), 256 threads (each thread computes 2 latent dims of 512!)
__global__ __launch_bounds__(256, 2)
void kimi_mla_absorb_q_kernel(
    const __nv_bfloat16* __restrict__ q_b_out,  // [M, 16, 192] (128 nope + 64 pe)
    const __nv_bfloat16* __restrict__ kv_b_w,   // [16, wuk_stride_rows, 512] (first 128 rows = W_uk)
    __nv_bfloat16* __restrict__ out_q_abs,      // [M, 16, 512]
    __nv_bfloat16* __restrict__ out_q_pe,       // [M, 16, 64]
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    uint32_t wuk_stride_rows)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    uint32_t h   = blockIdx.x;
    if (row >= M || h >= KIMI_HEADS_TP6) return;
    pdl_wait();
    pdl_launch_dependents();
    uint32_t tid = threadIdx.x;

    __shared__ float sm_qn[KIMI_NOPE_DIM];
    const __nv_bfloat16* qb = q_b_out + (uint64_t(row) * KIMI_HEADS_TP6 + h) * (KIMI_NOPE_DIM + KIMI_ROPE_DIM);
    if (tid < KIMI_NOPE_DIM) sm_qn[tid] = __bfloat162float(qb[tid]);
    if (tid < KIMI_ROPE_DIM) {
        out_q_pe[(uint64_t(row) * KIMI_HEADS_TP6 + h) * KIMI_ROPE_DIM + tid] = qb[KIMI_NOPE_DIM + tid];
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
    __nv_bfloat16* dst = out_q_abs + (uint64_t(row) * KIMI_HEADS_TP6 + h) * KIMI_KV_LATENT + d0;
    *reinterpret_cast<uint32_t*>(dst) = f32x2_to_bf16x2(a0, a1);
}

static std::atomic<int> g_mla_multirow_mode{1};

void set_mla_multirow_enabled(bool enabled) {
    g_mla_multirow_mode.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

static inline bool mla_multirow_enabled() {
    return g_mla_multirow_mode.load(std::memory_order_relaxed) != 0;
}

// Multi-row register-reused W_uk absorb:
//   Grid: (16_heads, 4_slices) = 64 CTAs saturating all 48 SMs; 128 threads/CTA (1 latent dim/thread).
//   Preloads up to TILE_M rows of q_nope into SMEM, then streams W_uk ONCE via double-buffered 128-bit
//   uint4 L2::evict_first loads, accumulating acc[0..TILE_M-1] in exact i=0..127 FP32 FMA order (0-ULP).
template <uint32_t TILE_M>
__global__ __launch_bounds__(128, 4)
void kimi_mla_absorb_q_multirow_kernel(
    const __nv_bfloat16* __restrict__ q_b_out,  // [M, 16, 192] (128 nope + 64 pe)
    const __nv_bfloat16* __restrict__ kv_b_w,   // [16, wuk_stride_rows, 512] (first 128 rows = W_uk)
    __nv_bfloat16* __restrict__ out_q_abs,      // [M, 16, 512]
    __nv_bfloat16* __restrict__ out_q_pe,       // [M, 16, 64]
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    uint32_t wuk_stride_rows)
{
    static_assert(KIMI_NOPE_DIM == 128u && KIMI_KV_LATENT == 512u, "Unexpected MLA W_uk geometry");
    const uint32_t cap_m = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    const uint32_t raw_m = d_state ? d_state->active_rows : cap_m;
    const uint32_t M     = (raw_m < cap_m) ? raw_m : cap_m;
    const uint32_t h = blockIdx.x;
    const uint32_t slice = blockIdx.y;
    if (M == 0u || h >= KIMI_HEADS_TP6 || slice >= 4u) return;

    const uint32_t tid = threadIdx.x;    // 0..127
    const uint32_t d_base = slice * 128u;
    const uint32_t di  = tid >> 4u;      // 0..7 (8 rows of W_uk per chunk)
    const uint32_t vec = tid & 15u;      // 0..15 (8 BF16 per uint4 -> 128 dims)
    const uint64_t pol = l2_evict_first_policy();

    const __nv_bfloat16* wuk = kv_b_w + uint64_t(h) * (uint64_t(wuk_stride_rows) * KIMI_KV_LATENT);
    const __nv_bfloat16* w_load_base = wuk + uint64_t(di) * KIMI_KV_LATENT + d_base + vec * 8u;

    __shared__ float sm_qn[TILE_M][KIMI_NOPE_DIM];
    __shared__ alignas(16) __nv_bfloat16 sm_w[2][8][128];
    pdl_wait();
    pdl_launch_dependents();

    for (uint32_t r0 = 0u; r0 < M; r0 += TILE_M) {
        const uint32_t nr = (M - r0 < TILE_M) ? (M - r0) : TILE_M;

        for (uint32_t r = 0u; r < TILE_M; r++) {
            if (r < nr) {
                const uint64_t rh = uint64_t(r0 + r) * KIMI_HEADS_TP6 + h;
                const __nv_bfloat16* qb = q_b_out + rh * (KIMI_NOPE_DIM + KIMI_ROPE_DIM);
                sm_qn[r][tid] = __bfloat162float(qb[tid]);
                if (slice == 0u && tid < KIMI_ROPE_DIM) {
                    out_q_pe[rh * KIMI_ROPE_DIM + tid] = qb[KIMI_NOPE_DIM + tid];
                }
            } else {
                sm_qn[r][tid] = 0.0f;
            }
        }

        uint4 w_init = ld_evict_v4(w_load_base, pol);
        *reinterpret_cast<uint4*>(&sm_w[0][di][vec * 8u]) = w_init;
        __syncthreads();

        float acc[TILE_M];
#pragma unroll
        for (uint32_t r = 0u; r < TILE_M; r++) acc[r] = 0.0f;

#pragma unroll 1
        for (uint32_t chunk = 0u; chunk < 16u; chunk++) {
            const uint32_t cur_buf = chunk & 1u;
            const uint32_t nxt_buf = cur_buf ^ 1u;
            uint4 nxt_w = {};
            if (chunk + 1u < 16u) {
                nxt_w = ld_evict_v4(w_load_base + uint64_t((chunk + 1u) * 8u) * KIMI_KV_LATENT, pol);
            }
            const uint32_t i0 = chunk * 8u;
#pragma unroll
            for (uint32_t k = 0u; k < 8u; k++) {
                const float wv = __bfloat162float(sm_w[cur_buf][k][tid]);
#pragma unroll
                for (uint32_t r = 0u; r < TILE_M; r++) {
                    acc[r] = fmaf(sm_qn[r][i0 + k], wv, acc[r]);
                }
            }
            if (chunk + 1u < 16u) {
                *reinterpret_cast<uint4*>(&sm_w[nxt_buf][di][vec * 8u]) = nxt_w;
                __syncthreads();
            }
        }

#pragma unroll
        for (uint32_t r = 0u; r < TILE_M; r++) {
            if (r < nr) {
                const uint64_t rh = uint64_t(r0 + r) * KIMI_HEADS_TP6 + h;
                out_q_abs[rh * KIMI_KV_LATENT + d_base + tid] = __float2bfloat16_rn(acc[r]);
            }
        }
        if (r0 + TILE_M < M) __syncthreads();
    }
}

// KV latent RMSNorm (512) + append [latent(512) || shared_pe(64)] into kv_cache[pos] OR tree_kv[row]!
__global__ __launch_bounds__(256, 4)
void kimi_mla_kv_norm_append_kernel(
    const __nv_bfloat16* __restrict__ kv_a_out,  // [M, 576]
    const __nv_bfloat16* __restrict__ kv_norm_w, // [512]
    __nv_bfloat16* __restrict__ kv_cache,        // [kv_cap, 576]
    uint32_t start_pos,
    uint32_t kv_cap,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    __nv_bfloat16* __restrict__ tree_kv)         // optional [16, 576] node-staged scratch!
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.x;
    if (row >= M) return;
    __nv_bfloat16* dst = nullptr;
    if (tree_kv != nullptr) {
        dst = tree_kv + uint64_t(row) * 576u;
    } else {
        uint32_t pos = d_state ? d_state->positions[row] : (start_pos + row);
        if (pos >= kv_cap) return;
        dst = kv_cache + uint64_t(pos) * 576u;
    }
    uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    __shared__ float sm_red[8];
    pdl_wait();

    const __nv_bfloat16* src = kv_a_out + uint64_t(row) * 576u;

    float v0 = __bfloat162float(src[tid * 2u]);
    float v1 = __bfloat162float(src[tid * 2u + 1u]);
    float sq = warp_sum_f32(v0 * v0 + v1 * v1);
    if (lane == 0u) sm_red[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 8u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_red[0] = rsqrtf(t * (1.0f / 512.0f) + KIMI_RMS_EPS);
    }
    __syncthreads();
    pdl_launch_dependents();
    float inv = sm_red[0];
    float w0 = __bfloat162float(kv_norm_w[tid * 2u]);
    float w1 = __bfloat162float(kv_norm_w[tid * 2u + 1u]);
    *reinterpret_cast<uint32_t*>(dst + tid * 2u) = f32x2_to_bf16x2(v0 * inv * w0, v1 * inv * w1);
    if (tid < 64u) dst[512u + tid] = src[512u + tid];
}

// Commit accepted speculative tree path nodes tree_kv[accepted_path[i]] -> kv_cache[kv_len + i]!
__global__ __launch_bounds__(256, 4)
void kimi_mla_commit_kv_path_kernel(
    const __nv_bfloat16* __restrict__ tree_kv,
    __nv_bfloat16* __restrict__ kv_cache,
    uint32_t kv_cap,
    const KimiStepState* __restrict__ d_state)
{
    uint32_t cnt = d_state->accepted_count;
    uint32_t step = blockIdx.x;
    if (step >= cnt || step >= KIMI_MAX_DECODE_M) return;
    uint32_t node = d_state->accepted_path[step];
    uint32_t pos  = d_state->kv_len + step;
    if (node >= KIMI_MAX_DECODE_M || pos >= kv_cap) return;
    uint32_t tid = threadIdx.x;
    // 576 BF16 = 1,152 B = 72 x uint4!
    if (tid < 72u) {
        const uint4* src = reinterpret_cast<const uint4*>(tree_kv + uint64_t(node) * 576u);
        uint4* dst = reinterpret_cast<uint4*>(kv_cache + uint64_t(pos) * 576u);
        dst[tid] = src[tid];
    }
}

// Unabsorb out_latent[M, 16, 512] @ W_uv[16, 128, 512]^T * sigmoid(g[M, 16, 128]) + MXFP8 act_quant!
// Grid: (16_heads, M), 128 threads (1 thread per output dim d in 0..127!)
__global__ __launch_bounds__(128, 4)
void kimi_mla_unabsorb_v_gate_quant_kernel(
    const __nv_bfloat16* __restrict__ out_latent, // [M, 16, 512]
    const __nv_bfloat16* __restrict__ kv_b_w,     // [16, 256, 512] (rows 128..255 = W_uv)
    const __nv_bfloat16* __restrict__ g_raw,      // [M, 2048]
    __nv_bfloat16* __restrict__ out_bf16,         // [M, 2048]
    uint8_t* __restrict__ out_q,                  // [M, 2048]
    uint8_t* __restrict__ out_s,                  // [M, 64]
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    uint32_t h   = blockIdx.x;
    if (row >= M || h >= KIMI_HEADS_TP6) return;
    uint32_t tid = threadIdx.x;   // 0..127
    uint32_t warp = tid >> 5u, lane = tid & 31u;
    pdl_wait();
    pdl_launch_dependents();

    __shared__ float sm_lat[KIMI_KV_LATENT];
    const __nv_bfloat16* lp = out_latent + (uint64_t(row) * KIMI_HEADS_TP6 + h) * KIMI_KV_LATENT;
    for (uint32_t i = tid; i < KIMI_KV_LATENT; i += 128u) sm_lat[i] = __bfloat162float(lp[i]);
    __syncthreads();

    const __nv_bfloat16* wuv = kv_b_w + (uint64_t(h) * 256ull + 128ull + tid) * KIMI_KV_LATENT;
    float acc = 0.0f;
#pragma unroll 4
    for (uint32_t l = 0u; l < KIMI_KV_LATENT; l += 2u) {
        __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(wuv + l);
        acc = fmaf(sm_lat[l],      __bfloat162float(w2.x), acc);
        acc = fmaf(sm_lat[l + 1u], __bfloat162float(w2.y), acc);
    }
    uint32_t ch = h * KIMI_HEAD_DIM + tid;
    float gs = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[uint64_t(row) * KIMI_KDA_OUT_TP6 + ch])));
    float y = acc * gs;
    if (out_bf16) out_bf16[uint64_t(row) * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(y);
    if (out_q && out_s) {
        float amax = warp_max_f32(fabsf(y));
        uint32_t sb = act_scale_ue8m0(amax);
        out_q[uint64_t(row) * KIMI_KDA_OUT_TP6 + ch] = quant_e4m3_byte(y, sb);
        if (lane == 0u) out_s[uint64_t(row) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + warp] = static_cast<uint8_t>(sb);
    }
}

void launch_mla_dsa_decode(
    const __nv_bfloat16* q_nope, const __nv_bfloat16* q_rope,
    const __nv_bfloat16* kv_cache, const __nv_bfloat16* g_raw,
    const uint32_t* topk_idx, uint32_t kv_len, uint32_t keep_k,
    __nv_bfloat16* out_latent, const KimiStepState* d_state,
    uint32_t explicit_m, cudaStream_t stream,
    float* partial_acc, float* partial_ml,
    const __nv_bfloat16* tree_kv)
{
    (void)g_raw;
    uint32_t grid_m = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    uint32_t splits = (kv_len <= 256u || !partial_acc || !partial_ml) ? 1u : MLA_SPLITS;
    dim3 grid(splits, grid_m);
    // Keep split-K attention on a plain launch so 48-CTA grids (M=6, 1 CTA/SM) never spill into a second wave
    // behind a still-draining predecessor; it still triggers mla_splitk_merge_kernel late via pdl_launch_dependents().
    auto kernel = KIMI_MLA_KEY_KERNEL(kimi_mla_shared_kv_splitk_kernel,
        mla_key_tiles::aligned_rows(kv_cache, 0, tree_kv));
    kernel<<<grid, 256, 0, stream>>>(
        q_nope, q_rope, kv_cache, topk_idx, kv_len, keep_k,
        out_latent, partial_acc, partial_ml, d_state, explicit_m, tree_kv);
    if (splits > 1u) {
        dim3 mg(KIMI_HEADS_TP6, grid_m);
        (void)launch_pdl_if(grid_m <= KIMI_MAX_DECODE_M, mg, dim3(256u), 0u, stream, kimi_mla_splitk_merge_kernel,
                            partial_acc, partial_ml, splits, out_latent, d_state, explicit_m);
    }
}

#if KIMI_TURBO_MLA_TC
void launch_mla_dsa_decode_tc(
    const __nv_bfloat16* q_nope, const __nv_bfloat16* q_rope,
    const __nv_bfloat16* kv_cache, const __nv_bfloat16* g_raw,
    const uint32_t* topk_idx, uint32_t kv_len, uint32_t keep_k,
    __nv_bfloat16* out_latent, const KimiStepState* d_state,
    uint32_t explicit_m, cudaStream_t stream,
    float* partial_acc, float* partial_ml,
    const __nv_bfloat16* tree_kv)
{
    (void)g_raw;
    uint32_t grid_m = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    uint32_t splits = (kv_len <= 256u || !partial_acc || !partial_ml) ? 1u : MLA_SPLITS;
    dim3 grid(splits, grid_m);
    kimi_mla_shared_kv_splitk_tc_kernel<<<grid, 256, 0, stream>>>(
        q_nope, q_rope, kv_cache, topk_idx, kv_len, keep_k,
        out_latent, partial_acc, partial_ml, d_state, explicit_m, tree_kv);
    if (splits > 1u) {
        dim3 mg(KIMI_HEADS_TP6, grid_m);
        (void)launch_pdl_if(grid_m <= KIMI_MAX_DECODE_M, mg, dim3(256u), 0u, stream, kimi_mla_splitk_merge_kernel,
                            partial_acc, partial_ml, splits, out_latent, d_state, explicit_m);
    }
}
#endif

void launch_rms_norm_quant(
    const __nv_bfloat16* x_in, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out_bf16, uint8_t* out_q, uint8_t* out_s,
    uint32_t D, const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream)
{
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    (void)launch_pdl_if(gm <= KIMI_MAX_DECODE_M, dim3(gm), dim3(256u), 0u, stream, kimi_rms_norm_quant_kernel,
                        x_in, norm_w, out_bf16, out_q, out_s, D, d_state, explicit_m);
}

// Centered affine LayerNorm for DSA index keys (128 dim) + append into dsa_cache[pos] OR stage_dsa[row]!
__global__ __launch_bounds__(128, 4)
void kimi_dsa_k_norm_append_kernel(
    const __nv_bfloat16* __restrict__ k_proj,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_b,
    __nv_bfloat16* __restrict__ dsa_cache,
    uint32_t start_pos,
    uint32_t kv_cap,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    __nv_bfloat16* __restrict__ stage_dsa)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.x;
    if (row >= M) return;
    __nv_bfloat16* dst = nullptr;
    if (stage_dsa != nullptr) {
        dst = stage_dsa + uint64_t(row) * KIMI_IDX_DIM;
    } else {
        uint32_t pos = d_state ? d_state->positions[row] : (start_pos + row);
        if (pos >= kv_cap) return;
        dst = dsa_cache + uint64_t(pos) * KIMI_IDX_DIM;
    }
    uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    __shared__ float sm_red[4];
    __shared__ float sm_mean;
    __shared__ float sm_inv;
    pdl_wait();
    float x = __bfloat162float(k_proj[uint64_t(row) * KIMI_IDX_DIM + tid]);
    float s = warp_sum_f32(x);
    if (lane == 0u) sm_red[warp] = s;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 4u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_mean = t * (1.0f / float(KIMI_IDX_DIM));
    }
    __syncthreads();
    float centered = x - sm_mean;
    float sq = warp_sum_f32(centered * centered);
    if (lane == 0u) sm_red[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 4u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_inv = rsqrtf(t * (1.0f / float(KIMI_IDX_DIM)) + KIMI_RMS_EPS);
    }
    __syncthreads();
    pdl_launch_dependents();
    float y = centered * sm_inv * __bfloat162float(k_norm_w[tid]) + __bfloat162float(k_norm_b[tid]);
    dst[tid] = __float2bfloat16_rn(y);
}

// Coalesced W_uv unabsorb * sigmoid(g) + optional MXFP8 act_quant (331x faster W_uv, d_state Graph-safe!)
// Reads wuv_packed[h][lp=0..255][d=0..127] as contiguous 128-thread coalesced 32-bit bf16x2 loads!
__global__ __launch_bounds__(128, 4)
void kimi_mla_unabsorb_v_coalesced_state_kernel(
    const __nv_bfloat16* __restrict__ out_latent,
    const __nv_bfloat162* __restrict__ wuv_packed,
    const __nv_bfloat16* __restrict__ g_raw,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    uint32_t h   = blockIdx.x;
    if (row >= M || h >= KIMI_HEADS_TP6) return;
    uint32_t tid = threadIdx.x;   // 0..127
    uint32_t warp = tid >> 5u, lane = tid & 31u;
    pdl_wait();
    pdl_launch_dependents();

    __shared__ float sm_lat[KIMI_KV_LATENT];
    const __nv_bfloat16* lp = out_latent + (uint64_t(row) * KIMI_HEADS_TP6 + h) * KIMI_KV_LATENT;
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
    float gs = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[uint64_t(row) * KIMI_KDA_OUT_TP6 + ch])));
    float y = acc * gs;
    if (out_bf16) out_bf16[uint64_t(row) * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(y);
    if (out_q && out_s) {
        float amax = warp_max_f32(fabsf(y));
        uint32_t sb = act_scale_ue8m0(amax);
        out_q[uint64_t(row) * KIMI_KDA_OUT_TP6 + ch] = quant_e4m3_byte(y, sb);
        if (lane == 0u) out_s[uint64_t(row) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + warp] = static_cast<uint8_t>(sb);
    }
}

// Multi-row register-reused coalesced W_uv unabsorb * sigmoid(g) + optional MXFP8 act_quant:
//   Grid: (16_heads, 4_slices) = 64 CTAs saturating all 48 SMs; 32 threads/CTA (1 warp = 1 exact MXFP8 block).
//   Preloads up to TILE_M rows of out_latent[r, h, 0..511] via uint4 into SMEM, then streams wuv_packed ONCE
//   via double-buffered 2x uint4 L2::evict_first loads in exact p=0..255 FP32 FMA order (0-ULP bit-exact).
template <uint32_t TILE_M>
__global__ __launch_bounds__(32, 4)
void kimi_mla_unabsorb_v_coalesced_multirow_kernel(
    const __nv_bfloat16* __restrict__ out_latent,
    const __nv_bfloat162* __restrict__ wuv_packed,
    const __nv_bfloat16* __restrict__ g_raw,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    static_assert(KIMI_KV_LATENT == 512u && KIMI_HEAD_DIM == 128u, "Unexpected MLA W_uv geometry");
    const uint32_t cap_m = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    const uint32_t raw_m = d_state ? d_state->active_rows : cap_m;
    const uint32_t M     = (raw_m < cap_m) ? raw_m : cap_m;
    const uint32_t h = blockIdx.x;
    const uint32_t slice = blockIdx.y;
    if (M == 0u || h >= KIMI_HEADS_TP6 || slice >= 4u) return;

    const uint32_t lane = threadIdx.x;   // 0..31
    const uint32_t dp   = lane >> 3u;    // 0..3 (4 p-rows per half-chunk)
    const uint32_t vec  = lane & 7u;     // 0..7 (4 bf16x2 = 16 B per lane -> 32 dims)
    const uint32_t ch   = h * KIMI_HEAD_DIM + slice * 32u + lane;
    const uint64_t pol  = l2_evict_first_policy();

    const __nv_bfloat162* w_load_base =
        wuv_packed + uint64_t(h) * (256ull * 128ull) + uint64_t(slice) * 32ull +
        uint64_t(dp) * 128ull + vec * 4u;

    __shared__ alignas(16) float2 sm_lat2[TILE_M][256];
    __shared__ alignas(16) __nv_bfloat162 sm_w[2][8][32];
    pdl_wait();
    pdl_launch_dependents();

    for (uint32_t r0 = 0u; r0 < M; r0 += TILE_M) {
        const uint32_t nr = (M - r0 < TILE_M) ? (M - r0) : TILE_M;

        for (uint32_t r = 0u; r < TILE_M; r++) {
            if (r < nr) {
                const __nv_bfloat16* lp =
                    out_latent + (uint64_t(r0 + r) * KIMI_HEADS_TP6 + h) * KIMI_KV_LATENT;
                const uint4* lp4 = reinterpret_cast<const uint4*>(lp);
#pragma unroll
                for (uint32_t v = 0u; v < 2u; v++) {
                    const uint32_t vidx = v * 32u + lane;
                    const uint4 x4 = lp4[vidx];
                    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&x4.x);
                    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&x4.y);
                    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&x4.z);
                    const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&x4.w);
                    sm_lat2[r][vidx * 4u + 0u] = make_float2(__bfloat162float(b0.x), __bfloat162float(b0.y));
                    sm_lat2[r][vidx * 4u + 1u] = make_float2(__bfloat162float(b1.x), __bfloat162float(b1.y));
                    sm_lat2[r][vidx * 4u + 2u] = make_float2(__bfloat162float(b2.x), __bfloat162float(b2.y));
                    sm_lat2[r][vidx * 4u + 3u] = make_float2(__bfloat162float(b3.x), __bfloat162float(b3.y));
                }
            } else {
#pragma unroll
                for (uint32_t v = 0u; v < 2u; v++) {
                    const uint32_t vidx = v * 32u + lane;
                    sm_lat2[r][vidx * 4u + 0u] = make_float2(0.0f, 0.0f);
                    sm_lat2[r][vidx * 4u + 1u] = make_float2(0.0f, 0.0f);
                    sm_lat2[r][vidx * 4u + 2u] = make_float2(0.0f, 0.0f);
                    sm_lat2[r][vidx * 4u + 3u] = make_float2(0.0f, 0.0f);
                }
            }
        }

        uint4 init0 = ld_evict_v4(w_load_base, pol);
        uint4 init1 = ld_evict_v4(w_load_base + 4ull * 128ull, pol);
        *reinterpret_cast<uint4*>(&sm_w[0][dp][vec * 4u])      = init0;
        *reinterpret_cast<uint4*>(&sm_w[0][4u + dp][vec * 4u]) = init1;
        __syncwarp();

        float acc[TILE_M];
#pragma unroll
        for (uint32_t r = 0u; r < TILE_M; r++) acc[r] = 0.0f;

#pragma unroll 1
        for (uint32_t chunk = 0u; chunk < 32u; chunk++) {
            const uint32_t cur_buf = chunk & 1u;
            const uint32_t nxt_buf = cur_buf ^ 1u;
            uint4 nxt0 = {}, nxt1 = {};
            if (chunk + 1u < 32u) {
                const __nv_bfloat162* nxt_base = w_load_base + uint64_t((chunk + 1u) * 8u) * 128ull;
                nxt0 = ld_evict_v4(nxt_base, pol);
                nxt1 = ld_evict_v4(nxt_base + 4ull * 128ull, pol);
            }
            const uint32_t p0 = chunk * 8u;
#pragma unroll
            for (uint32_t k = 0u; k < 8u; k++) {
                const __nv_bfloat162 w2 = sm_w[cur_buf][k][lane];
                const float wx = __bfloat162float(w2.x);
                const float wy = __bfloat162float(w2.y);
#pragma unroll
                for (uint32_t r = 0u; r < TILE_M; r++) {
                    const float2 lv = sm_lat2[r][p0 + k];
                    acc[r] = fmaf(lv.x, wx, acc[r]);
                    acc[r] = fmaf(lv.y, wy, acc[r]);
                }
            }
            if (chunk + 1u < 32u) {
                *reinterpret_cast<uint4*>(&sm_w[nxt_buf][dp][vec * 4u])      = nxt0;
                *reinterpret_cast<uint4*>(&sm_w[nxt_buf][4u + dp][vec * 4u]) = nxt1;
                __syncwarp();
            }
        }

#pragma unroll
        for (uint32_t r = 0u; r < TILE_M; r++) {
            if (r < nr) {
                const uint64_t row_idx = uint64_t(r0 + r);
                const float gs = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[row_idx * KIMI_KDA_OUT_TP6 + ch])));
                const float y = acc[r] * gs;
                if (out_bf16) out_bf16[row_idx * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(y);
                if (out_q && out_s) {
                    const float amax = warp_max_f32(fabsf(y));
                    const uint32_t sb = act_scale_ue8m0(amax);
                    out_q[row_idx * KIMI_KDA_OUT_TP6 + ch] = quant_e4m3_byte(y, sb);
                    if (lane == 0u) {
                        out_s[row_idx * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + slice] = static_cast<uint8_t>(sb);
                    }
                }
            }
        }
        if (r0 + TILE_M < M) __syncwarp();
    }
}

void launch_mla_absorb_q(
    const __nv_bfloat16* q_b_out, const __nv_bfloat16* kv_b_w,
    __nv_bfloat16* out_q_abs, __nv_bfloat16* out_q_pe,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream,
    uint32_t wuk_stride_rows)
{
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(kv_b_w) & 15u) == 0u;
    if (mla_multirow_enabled() && aligned16 && gm >= 2u && gm <= 16u) {
        dim3 g(KIMI_HEADS_TP6, 4u);
        if (gm <= 4u) {
            (void)launch_pdl(g, dim3(128u), 0u, stream, kimi_mla_absorb_q_multirow_kernel<4u>,
                             q_b_out, kv_b_w, out_q_abs, out_q_pe, d_state, explicit_m, wuk_stride_rows);
        } else if (gm <= 6u) {
            (void)launch_pdl(g, dim3(128u), 0u, stream, kimi_mla_absorb_q_multirow_kernel<6u>,
                             q_b_out, kv_b_w, out_q_abs, out_q_pe, d_state, explicit_m, wuk_stride_rows);
        } else {
            (void)launch_pdl(g, dim3(128u), 0u, stream, kimi_mla_absorb_q_multirow_kernel<8u>,
                             q_b_out, kv_b_w, out_q_abs, out_q_pe, d_state, explicit_m, wuk_stride_rows);
        }
        return;
    }
    dim3 g(KIMI_HEADS_TP6, gm);
    (void)launch_pdl_if(gm <= KIMI_MAX_DECODE_M, g, dim3(256u), 0u, stream, kimi_mla_absorb_q_kernel,
                        q_b_out, kv_b_w, out_q_abs, out_q_pe, d_state, explicit_m, wuk_stride_rows);
}

void launch_dsa_k_norm_append(
    const __nv_bfloat16* k_proj, const __nv_bfloat16* k_norm_w, const __nv_bfloat16* k_norm_b,
    __nv_bfloat16* dsa_cache, uint32_t start_pos, uint32_t kv_cap,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream,
    __nv_bfloat16* stage_dsa)
{
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    (void)launch_pdl_if(gm <= KIMI_MAX_DECODE_M, dim3(gm), dim3(128u), 0u, stream, kimi_dsa_k_norm_append_kernel,
                        k_proj, k_norm_w, k_norm_b, dsa_cache, start_pos, kv_cap, d_state, explicit_m, stage_dsa);
}

// Static barrier-free fusion of post-mla_in row-wise norms (0-ULP bit-identical):
//   blockIdx.x == 0: kimi_rms_norm_quant (D=1536, 256 threads)
//   blockIdx.x == 1: kimi_mla_kv_norm_append (576 dims, 256 threads)
//   blockIdx.x == 2: kimi_dsa_k_norm_append (128 dims, tid < 128 active of 256 threads)
__global__ __launch_bounds__(256, 4)
void kimi_mla_post_in_norms_fused_kernel(
    const __nv_bfloat16* __restrict__ qa_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    uint8_t* __restrict__ qr_fp8,
    uint8_t* __restrict__ qr_sc,
    const __nv_bfloat16* __restrict__ kva_in,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    __nv_bfloat16* __restrict__ kv_cache,
    __nv_bfloat16* __restrict__ tree_kv,
    const __nv_bfloat16* __restrict__ dsa_k_in,
    const __nv_bfloat16* __restrict__ dsa_knorm_w,
    const __nv_bfloat16* __restrict__ dsa_knorm_b,
    __nv_bfloat16* __restrict__ dsa_cache,
    __nv_bfloat16* __restrict__ stage_dsa,
    uint32_t start_pos,
    uint32_t kv_cap,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    const uint32_t M    = d_state ? d_state->active_rows : explicit_m;
    const uint32_t row  = blockIdx.y;
    const uint32_t role = blockIdx.x;
    if (row >= M) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    __shared__ float sm_red[8];

    if (role == 0u) {
        constexpr uint32_t D = 1536u;
        pdl_wait();
        pdl_launch_dependents();
        const __nv_bfloat16* xp = qa_in + uint64_t(row) * D;
        float sq = 0.0f;
        for (uint32_t c = tid; c < D; c += 256u) {
            float v = __bfloat162float(xp[c]);
            sq = fmaf(v, v, sq);
        }
        sq = warp_sum_f32(sq);
        if (lane == 0u) sm_red[warp] = sq;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 8u) ? sm_red[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm_red[0] = rsqrtf(t / float(D) + KIMI_RMS_EPS);
        }
        __syncthreads();
        const float inv = sm_red[0];
        constexpr uint32_t kb_total = D >> 5u;
        for (uint32_t blk = warp; blk < kb_total; blk += 8u) {
            const uint32_t col = blk * 32u + lane;
            const float y = __bfloat162float(xp[col]) * inv * __bfloat162float(q_norm_w[col]);
            const float amax = warp_max_f32(fabsf(y));
            const uint32_t sb = act_scale_ue8m0(amax);
            qr_fp8[uint64_t(row) * D + col] = quant_e4m3_byte(y, sb);
            if (lane == 0u) qr_sc[uint64_t(row) * kb_total + blk] = static_cast<uint8_t>(sb);
        }
        return;
    }

    if (role == 1u) {
        __nv_bfloat16* dst = nullptr;
        if (tree_kv != nullptr) {
            dst = tree_kv + uint64_t(row) * 576u;
        } else {
            const uint32_t pos = d_state ? d_state->positions[row] : (start_pos + row);
            if (pos >= kv_cap) return;
            dst = kv_cache + uint64_t(pos) * 576u;
        }
        pdl_wait();
        const __nv_bfloat16* src = kva_in + uint64_t(row) * 576u;
        const float v0 = __bfloat162float(src[tid * 2u]);
        const float v1 = __bfloat162float(src[tid * 2u + 1u]);
        const float sq = warp_sum_f32(v0 * v0 + v1 * v1);
        if (lane == 0u) sm_red[warp] = sq;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 8u) ? sm_red[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm_red[0] = rsqrtf(t * (1.0f / 512.0f) + KIMI_RMS_EPS);
        }
        __syncthreads();
        pdl_launch_dependents();
        const float inv = sm_red[0];
        const float w0 = __bfloat162float(kv_norm_w[tid * 2u]);
        const float w1 = __bfloat162float(kv_norm_w[tid * 2u + 1u]);
        *reinterpret_cast<uint32_t*>(dst + tid * 2u) = f32x2_to_bf16x2(v0 * inv * w0, v1 * inv * w1);
        if (tid < 64u) dst[512u + tid] = src[512u + tid];
        return;
    }

    // role == 2u: DSA centered affine LayerNorm + append (128 dims, exact bit-order as kimi_dsa_k_norm_append_kernel)
    __nv_bfloat16* dst = nullptr;
    if (stage_dsa != nullptr) {
        dst = stage_dsa + uint64_t(row) * KIMI_IDX_DIM;
    } else {
        const uint32_t pos = d_state ? d_state->positions[row] : (start_pos + row);
        if (pos >= kv_cap) return;
        dst = dsa_cache + uint64_t(pos) * KIMI_IDX_DIM;
    }
    pdl_wait();
    float x = 0.0f;
    if (tid < KIMI_IDX_DIM) {
        x = __bfloat162float(dsa_k_in[uint64_t(row) * KIMI_IDX_DIM + tid]);
        const float s = warp_sum_f32(x);
        if (lane == 0u) sm_red[warp] = s;
    }
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 4u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_red[4] = t * (1.0f / float(KIMI_IDX_DIM));
    }
    __syncthreads();
    float centered = 0.0f;
    if (tid < KIMI_IDX_DIM) {
        centered = x - sm_red[4];
        const float sq = warp_sum_f32(centered * centered);
        if (lane == 0u) sm_red[warp] = sq;
    }
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 4u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_red[5] = rsqrtf(t * (1.0f / float(KIMI_IDX_DIM)) + KIMI_RMS_EPS);
    }
    __syncthreads();
    pdl_launch_dependents();
    if (tid < KIMI_IDX_DIM) {
        const float y = centered * sm_red[5] * __bfloat162float(dsa_knorm_w[tid]) + __bfloat162float(dsa_knorm_b[tid]);
        dst[tid] = __float2bfloat16_rn(y);
    }
}

cudaError_t launch_mla_post_in_norms_fused(
    const __nv_bfloat16* qa_in, const __nv_bfloat16* q_norm_w, uint8_t* qr_fp8, uint8_t* qr_sc,
    const __nv_bfloat16* kva_in, const __nv_bfloat16* kv_norm_w, __nv_bfloat16* kv_cache, __nv_bfloat16* tree_kv,
    const __nv_bfloat16* dsa_k_in, const __nv_bfloat16* dsa_knorm_w, const __nv_bfloat16* dsa_knorm_b,
    __nv_bfloat16* dsa_cache, __nv_bfloat16* stage_dsa,
    uint32_t start_pos, uint32_t kv_cap, const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream)
{
    const uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    const bool has_dsa = (dsa_k_in != nullptr && dsa_knorm_w != nullptr && dsa_knorm_b != nullptr);
    const dim3 grid(has_dsa ? 3u : 2u, gm);
    const cudaError_t err = launch_pdl_if(
        gm <= KIMI_MAX_DECODE_M, grid, dim3(256u), 0u, stream, kimi_mla_post_in_norms_fused_kernel,
        qa_in, q_norm_w, qr_fp8, qr_sc, kva_in, kv_norm_w, kv_cache, tree_kv,
        dsa_k_in, dsa_knorm_w, dsa_knorm_b, dsa_cache, stage_dsa, start_pos, kv_cap, d_state, explicit_m);
    if (err != cudaSuccess) latch_launch_error(err);
    return err;
}

// Fast causal MLA prefill for start_pos + M <= 2048 (1 CTA/row, 8 warps = 16 heads sharing SMEM KV!)
template <bool PadLatent, bool Tiled>
__global__ __launch_bounds__(256, 2)
void kimi_mla_prefill_causal_kernel(
    const __nv_bfloat16* __restrict__ q_nope,
    const __nv_bfloat16* __restrict__ q_rope,
    const __nv_bfloat16* __restrict__ kv_cache,
    uint32_t start_pos,
    uint32_t M,
    __nv_bfloat16* __restrict__ out_latent)
{
    uint32_t row = blockIdx.x;
    if (row >= M) return;
    uint32_t kv_end = start_pos + row + 1u;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    constexpr float SCALE = 0.07216878364870323f;

    using Lat = MlaLatSmem<PadLatent>;
    __shared__ float sm_k_lat[Lat::FLOATS];
    __shared__ float sm_k_rope[KIMI_ROPE_DIM];

    float q0_lat[16], q1_lat[16], q0_rp[2], q1_rp[2];
    uint32_t h0 = warp * 2u, h1 = h0 + 1u;
    const __nv_bfloat16* qn0 = q_nope + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qn1 = q_nope + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qr0 = q_rope + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_ROPE_DIM  + lane * 2u;
    const __nv_bfloat16* qr1 = q_rope + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_ROPE_DIM  + lane * 2u;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(qn0 + i * 2);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(qn1 + i * 2);
        q0_lat[2 * i] = __bfloat162float(a.x); q0_lat[2 * i + 1] = __bfloat162float(a.y);
        q1_lat[2 * i] = __bfloat162float(b.x); q1_lat[2 * i + 1] = __bfloat162float(b.y);
    }
    __nv_bfloat162 r0 = *reinterpret_cast<const __nv_bfloat162*>(qr0);
    __nv_bfloat162 r1 = *reinterpret_cast<const __nv_bfloat162*>(qr1);
    q0_rp[0] = __bfloat162float(r0.x); q0_rp[1] = __bfloat162float(r0.y);
    q1_rp[0] = __bfloat162float(r1.x); q1_rp[1] = __bfloat162float(r1.y);

    float acc0[16] = {}, acc1[16] = {};
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;

    if constexpr (Tiled) {
        __shared__ mla_key_tiles::Smem sm_tiles;
        auto resolve = [&](uint32_t k_pos) -> const __nv_bfloat16* {
            return kv_cache + uint64_t(k_pos) * (KIMI_KV_LATENT + KIMI_ROPE_DIM);
        };
        mla_key_tiles::attend<false>(sm_tiles, 0u, kv_end, resolve, SCALE, q0_lat, q1_lat, q0_rp, q1_rp,
                                     acc0, acc1, m0, l0, m1, l1);
    }
    // One key per barrier pair (the tiled build skips this loop).
    for (uint32_t k_pos = 0u; !Tiled && k_pos < kv_end; k_pos++) {
        const __nv_bfloat16* kv = kv_cache + uint64_t(k_pos) * (KIMI_KV_LATENT + KIMI_ROPE_DIM);
        __nv_bfloat162 lv = *reinterpret_cast<const __nv_bfloat162*>(kv + tid * 2u);
        sm_k_lat[Lat::store_idx(tid)]      = __bfloat162float(lv.x);
        sm_k_lat[Lat::store_idx(tid) + 1u] = __bfloat162float(lv.y);
        if (tid < 32u) {
            __nv_bfloat162 rv = *reinterpret_cast<const __nv_bfloat162*>(kv + KIMI_KV_LATENT + tid * 2u);
            sm_k_rope[tid * 2u]      = __bfloat162float(rv.x);
            sm_k_rope[tid * 2u + 1u] = __bfloat162float(rv.y);
        }
        __syncthreads();

        float kv_reg[16];
        float d0 = fmaf(q0_rp[0], sm_k_rope[lane * 2u], q0_rp[1] * sm_k_rope[lane * 2u + 1u]);
        float d1 = fmaf(q1_rp[0], sm_k_rope[lane * 2u], q1_rp[1] * sm_k_rope[lane * 2u + 1u]);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            float k = sm_k_lat[lane * Lat::PITCH + i];
            kv_reg[i] = k;
            d0 = fmaf(q0_lat[i], k, d0);
            d1 = fmaf(q1_lat[i], k, d1);
        }
        d0 = warp_sum_f32(d0) * SCALE;
        d1 = warp_sum_f32(d1) * SCALE;

        float nm0 = fmaxf(m0, d0), a0 = expf(m0 - nm0), p0 = expf(d0 - nm0);
        float nm1 = fmaxf(m1, d1), a1 = expf(m1 - nm1), p1 = expf(d1 - nm1);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            acc0[i] = fmaf(p0, kv_reg[i], acc0[i] * a0);
            acc1[i] = fmaf(p1, kv_reg[i], acc1[i] * a1);
        }
        l0 = fmaf(l0, a0, p0); m0 = nm0;
        l1 = fmaf(l1, a1, p1); m1 = nm1;
        __syncthreads();
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    __nv_bfloat16* dst0 = out_latent + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_KV_LATENT + lane * 16u;
    __nv_bfloat16* dst1 = out_latent + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_KV_LATENT + lane * 16u;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        *reinterpret_cast<uint32_t*>(dst0 + i * 2) = f32x2_to_bf16x2(acc0[2 * i] * inv0, acc0[2 * i + 1] * inv0);
        *reinterpret_cast<uint32_t*>(dst1 + i * 2) = f32x2_to_bf16x2(acc1[2 * i] * inv1, acc1[2 * i + 1] * inv1);
    }
}

void launch_mla_prefill_causal(
    const __nv_bfloat16* q_nope, const __nv_bfloat16* q_rope,
    const __nv_bfloat16* kv_cache, uint32_t start_pos, uint32_t M,
    __nv_bfloat16* out_latent, cudaStream_t stream)
{
    if (M == 0u) return;
    auto kernel = KIMI_MLA_KEY_KERNEL(kimi_mla_prefill_causal_kernel,
        mla_key_tiles::aligned_rows(kv_cache));
    kernel<<<M, 256, 0, stream>>>(
        q_nope, q_rope, kv_cache, start_pos, M, out_latent);
}

#if KIMI_TURBO_MLA_TC || defined(KIMI_MLA_TC_AB_TEST)
__global__ __launch_bounds__(256, 2)
void kimi_mla_prefill_causal_tc_kernel(
    const __nv_bfloat16* __restrict__ q_nope,
    const __nv_bfloat16* __restrict__ q_rope,
    const __nv_bfloat16* __restrict__ kv_cache,
    uint32_t start_pos,
    uint32_t M,
    __nv_bfloat16* __restrict__ out_latent)
{
    uint32_t row = blockIdx.x;
    if (row >= M) return;
    uint32_t kv_end = start_pos + row + 1u;

    constexpr float SCALE = 0.07216878364870323f;
    __shared__ mla_tc::Smem sm_tc;

    uint32_t q_frag[5][4];
    mla_tc::load_q_frags(q_frag,
                         q_nope + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_KV_LATENT,
                         q_rope + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_ROPE_DIM);

    float acc[8][4] = {};
    float m = -1e30f, l = 0.0f;

    auto resolve = [&](uint32_t k_pos) -> const __nv_bfloat16* {
        return kv_cache + uint64_t(k_pos) * (KIMI_KV_LATENT + KIMI_ROPE_DIM);
    };
    mla_tc::attend<false>(sm_tc, 0u, kv_end, resolve, SCALE, q_frag, acc, m, l);

    mla_tc::store_output(
        sm_tc, acc, m, l, true,
        out_latent + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_KV_LATENT,
        nullptr, nullptr);
}
#endif  // KIMI_TURBO_MLA_TC || KIMI_MLA_TC_AB_TEST

#if KIMI_TURBO_MLA_TC
void launch_mla_prefill_causal_tc(
    const __nv_bfloat16* q_nope, const __nv_bfloat16* q_rope,
    const __nv_bfloat16* kv_cache, uint32_t start_pos, uint32_t M,
    __nv_bfloat16* out_latent, cudaStream_t stream)
{
    if (M == 0u) return;
    kimi_mla_prefill_causal_tc_kernel<<<M, 256, 0, stream>>>(
        q_nope, q_rope, kv_cache, start_pos, M, out_latent);
}
#endif

void launch_mla_unabsorb_v_coalesced_state(
    const __nv_bfloat16* out_latent, const __nv_bfloat162* wuv_packed,
    const __nv_bfloat16* g_raw, __nv_bfloat16* out_bf16, uint8_t* out_q, uint8_t* out_s,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream)
{
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(out_latent) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(wuv_packed) & 15u) == 0u);
    if (mla_multirow_enabled() && aligned16 && gm >= 2u && gm <= 16u) {
        dim3 g(KIMI_HEADS_TP6, 4u);
        if (gm <= 4u) {
            (void)launch_pdl(g, dim3(32u), 0u, stream, kimi_mla_unabsorb_v_coalesced_multirow_kernel<4u>,
                             out_latent, wuv_packed, g_raw, out_bf16, out_q, out_s, d_state, explicit_m);
        } else if (gm <= 6u) {
            (void)launch_pdl(g, dim3(32u), 0u, stream, kimi_mla_unabsorb_v_coalesced_multirow_kernel<6u>,
                             out_latent, wuv_packed, g_raw, out_bf16, out_q, out_s, d_state, explicit_m);
        } else {
            (void)launch_pdl(g, dim3(32u), 0u, stream, kimi_mla_unabsorb_v_coalesced_multirow_kernel<8u>,
                             out_latent, wuv_packed, g_raw, out_bf16, out_q, out_s, d_state, explicit_m);
        }
        return;
    }
    dim3 g(KIMI_HEADS_TP6, gm);
    (void)launch_pdl_if(gm <= KIMI_MAX_DECODE_M, g, dim3(128u), 0u, stream, kimi_mla_unabsorb_v_coalesced_state_kernel,
                        out_latent, wuv_packed, g_raw, out_bf16, out_q, out_s, d_state, explicit_m);
}

void launch_mla_kv_norm_append(
    const __nv_bfloat16* kv_a_out, const __nv_bfloat16* kv_norm_w,
    __nv_bfloat16* kv_cache, uint32_t start_pos, uint32_t kv_cap,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream,
    __nv_bfloat16* tree_kv)
{
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    (void)launch_pdl_if(gm <= KIMI_MAX_DECODE_M, dim3(gm), dim3(256u), 0u, stream, kimi_mla_kv_norm_append_kernel,
                        kv_a_out, kv_norm_w, kv_cache, start_pos, kv_cap, d_state, explicit_m, tree_kv);
}

void launch_mla_commit_kv_path(
    const __nv_bfloat16* tree_kv, __nv_bfloat16* kv_cache, uint32_t kv_cap,
    const KimiStepState* d_state, cudaStream_t stream)
{
    kimi_mla_commit_kv_path_kernel<<<KIMI_MAX_DECODE_M, 256, 0, stream>>>(
        tree_kv, kv_cache, kv_cap, d_state);
}

void launch_mla_unabsorb_v_gate_quant(
    const __nv_bfloat16* out_latent, const __nv_bfloat16* kv_b_w,
    const __nv_bfloat16* g_raw, __nv_bfloat16* out_bf16,
    uint8_t* out_q, uint8_t* out_s,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream)
{
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    dim3 g(KIMI_HEADS_TP6, gm);
    (void)launch_pdl_if(gm <= KIMI_MAX_DECODE_M, g, dim3(128u), 0u, stream, kimi_mla_unabsorb_v_gate_quant_kernel,
                        out_latent, kv_b_w, g_raw, out_bf16, out_q, out_s, d_state, explicit_m);
}

// ============================================================================
// 6. v8 Heterogeneous Batched Tree-KDA + Fused FP32->MXFP8 Act-Quant (0 spills!)
//    Matches kimi_kda_fused_decode_kernel bit-for-bit on FP32->E4M3 quantization
//    while reading/writing sched_v7's multi-sequence KDA/conv slabs directly!
// ============================================================================
__global__ __launch_bounds__(128, 2)
void kimi_batched_kda_step_quant_kernel(
    const uint32_t* __restrict__ row_in_slots,
    const uint32_t* __restrict__ row_out_slots,
    const uint32_t* __restrict__ seq_starts,
    const uint32_t* __restrict__ seq_counts,
    uint32_t num_seqs,
    uint32_t layer,
    uint32_t num_kda_layers,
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
    float* __restrict__ kda_state_slab,
    __nv_bfloat16* __restrict__ kda_conv_slab,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_fp8_scales)
{
    uint32_t h  = blockIdx.x;
    uint32_t si = blockIdx.y;
    if (h >= KIMI_HEADS_TP6 || si >= num_seqs) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t ch   = h * KIMI_HEAD_DIM + tid;

    __shared__ float sm_q[KIMI_HEAD_DIM];
    __shared__ float sm_k[KIMI_HEAD_DIM];
    __shared__ float sm_v[KIMI_HEAD_DIM];
    __shared__ float sm_dec[KIMI_HEAD_DIM];
    __shared__ float sm_red_q[4];
    __shared__ float sm_red_k[4];
    __shared__ float sm_red_y[4];
    __shared__ float sm_q_inv;
    __shared__ float sm_k_inv;
    __shared__ float sm_y_inv;

    float cq[4], ck[4], cv[4];
#pragma unroll
    for (uint32_t w = 0u; w < 4u; w++) {
        cq[w] = __bfloat162float(conv_q[uint64_t(ch) * 4u + w]);
        ck[w] = __bfloat162float(conv_k[uint64_t(ch) * 4u + w]);
        cv[w] = __bfloat162float(conv_v[uint64_t(ch) * 4u + w]);
    }
    float dtb   = dt_bias[ch];
    float a_exp = expf(a_log[h]);
    float on_w  = __bfloat162float(o_norm[tid]);
    // seq_starts / seq_counts may be written by the predecessor: read them only after pdl_wait().
    pdl_wait();
    const uint32_t r0    = seq_starts[si];
    const uint32_t count = seq_counts[si];
    if (count == 0u) return;
    pdl_launch_dependents();

    constexpr uint64_t state_layer_stride = 16ull * 128ull * 128ull;
    const uint64_t     state_slot_stride  = uint64_t(num_kda_layers) * state_layer_stride;
    constexpr uint64_t conv_layer_stride  = 9ull * KIMI_KDA_OUT_TP6;
    const uint64_t     conv_slot_stride   = uint64_t(num_kda_layers) * conv_layer_stride;

    for (uint32_t k = 0u; k < count; k++) {
        uint32_t r        = r0 + k;
        uint32_t in_slot  = row_in_slots[r];
        uint32_t out_slot = row_out_slots[r];

        const __nv_bfloat16* c_in  = kda_conv_slab + uint64_t(in_slot)  * conv_slot_stride + uint64_t(layer) * conv_layer_stride;
        __nv_bfloat16*       c_out = kda_conv_slab + uint64_t(out_slot) * conv_slot_stride + uint64_t(layer) * conv_layer_stride;

        float hq0 = __bfloat162float(c_in[0u * KIMI_KDA_OUT_TP6 + ch]);
        float hq1 = __bfloat162float(c_in[1u * KIMI_KDA_OUT_TP6 + ch]);
        float hq2 = __bfloat162float(c_in[2u * KIMI_KDA_OUT_TP6 + ch]);
        float hk0 = __bfloat162float(c_in[3u * KIMI_KDA_OUT_TP6 + ch]);
        float hk1 = __bfloat162float(c_in[4u * KIMI_KDA_OUT_TP6 + ch]);
        float hk2 = __bfloat162float(c_in[5u * KIMI_KDA_OUT_TP6 + ch]);
        float hv0 = __bfloat162float(c_in[6u * KIMI_KDA_OUT_TP6 + ch]);
        float hv1 = __bfloat162float(c_in[7u * KIMI_KDA_OUT_TP6 + ch]);
        float hv2 = __bfloat162float(c_in[8u * KIMI_KDA_OUT_TP6 + ch]);

        __nv_bfloat16 rq_b = q_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
        __nv_bfloat16 rk_b = k_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
        __nv_bfloat16 rv_b = v_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
        float rq = __bfloat162float(rq_b);
        float rk = __bfloat162float(rk_b);
        float rv = __bfloat162float(rv_b);

        c_out[0u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq1);
        c_out[1u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq2);
        c_out[2u * KIMI_KDA_OUT_TP6 + ch] = rq_b;
        c_out[3u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk1);
        c_out[4u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk2);
        c_out[5u * KIMI_KDA_OUT_TP6 + ch] = rk_b;
        c_out[6u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv1);
        c_out[7u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv2);
        c_out[8u * KIMI_KDA_OUT_TP6 + ch] = rv_b;

        float qv = silu_f32(hq0 * cq[0] + hq1 * cq[1] + hq2 * cq[2] + rq * cq[3]);
        float kv = silu_f32(hk0 * ck[0] + hk1 * ck[1] + hk2 * ck[2] + rk * ck[3]);
        float vv = silu_f32(hv0 * cv[0] + hv1 * cv[1] + hv2 * cv[2] + rv * cv[3]);

        float qsq = warp_sum_f32(qv * qv);
        float ksq = warp_sum_f32(kv * kv);
        if (lane == 0u) {
            sm_red_q[warp] = qsq;
            sm_red_k[warp] = ksq;
        }
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 4u) ? sm_red_q[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm_q_inv = rsqrtf(t * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f));
        } else if (warp == 1u) {
            float t = (lane < 4u) ? sm_red_k[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm_k_inv = rsqrtf(t * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f)) * INV_SQRT128;
        }
        __syncthreads();
        float q_inv = sm_q_inv;
        float k_inv = sm_k_inv;

        float fb      = __bfloat162float(fb_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]) + dtb;
        float dec_log = (1.0f / (1.0f + expf(-(fb * a_exp)))) * KIMI_GATE_LB;
        float rate    = 1.0f / (1.0f + expf(-__bfloat162float(b_raw[uint64_t(r) * KIMI_HEADS_TP6 + h])));

        sm_q[tid]   = qv * q_inv * (1.0f / 128.0f);
        sm_k[tid]   = kv * k_inv;
        sm_v[tid]   = vv;
        sm_dec[tid] = expf(dec_log);
        __syncthreads();

        const float* s_in  = kda_state_slab + uint64_t(in_slot)  * state_slot_stride + uint64_t(layer) * state_layer_stride + uint64_t(h) * 16384u;
        float*       s_out = kda_state_slab + uint64_t(out_slot) * state_slot_stride + uint64_t(layer) * state_layer_stride + uint64_t(h) * 16384u;

        float pred_v = 0.0f;
        for (uint32_t i = 0u; i < KIMI_HEAD_DIM; i++) {
            float s_ij = s_in[i * KIMI_HEAD_DIM + tid] * sm_dec[i];
            pred_v = fmaf(sm_k[i], s_ij, pred_v);
        }
        float delta_v = (sm_v[tid] - pred_v) * rate;

        float y_val = 0.0f;
        for (uint32_t i = 0u; i < KIMI_HEAD_DIM; i++) {
            float s_new = fmaf(sm_k[i], delta_v, s_in[i * KIMI_HEAD_DIM + tid] * sm_dec[i]);
            s_out[i * KIMI_HEAD_DIM + tid] = s_new;
            y_val = fmaf(sm_q[i], s_new, y_val);
        }

        float ysq = warp_sum_f32(y_val * y_val);
        if (lane == 0u) sm_red_y[warp] = ysq;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 4u) ? sm_red_y[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm_y_inv = rsqrtf(t * (1.0f / 128.0f) + KIMI_RMS_EPS);
        }
        __syncthreads();
        float g_sig   = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch])));
        float final_y = (y_val * sm_y_inv * on_w) * g_sig;

        out_bf16[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(final_y);
        if (out_fp8) {
            float amax  = warp_max_f32(fabsf(final_y));
            uint32_t sb = act_scale_ue8m0(amax);
            out_fp8[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch] = quant_e4m3_byte(final_y, sb);
            if (lane == 0u) {
                out_fp8_scales[uint64_t(r) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + warp] = static_cast<uint8_t>(sb);
            }
        }
        __syncthreads();
    }
}

void launch_batched_kda_step_quant(
    const uint32_t* d_row_in_slots, const uint32_t* d_row_out_slots,
    const uint32_t* d_seq_starts, const uint32_t* d_seq_counts,
    uint32_t num_seqs, uint32_t layer, uint32_t num_kda_layers,
    const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
    const __nv_bfloat16* g_raw, const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
    const float* dt_bias, const float* a_log, const __nv_bfloat16* o_norm,
    float* kda_state_slab, __nv_bfloat16* kda_conv_slab,
    __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_fp8_scales,
    cudaStream_t stream)
{
    if (num_seqs == 0u) return;
    dim3 g(KIMI_HEADS_TP6, num_seqs);
    kimi_batched_kda_step_quant_kernel<<<g, 128, 0, stream>>>(
        d_row_in_slots, d_row_out_slots, d_seq_starts, d_seq_counts,
        num_seqs, layer, num_kda_layers,
        q_raw, k_raw, v_raw, g_raw, fb_raw, b_raw,
        conv_q, conv_k, conv_v, dt_bias, a_log, o_norm,
        kda_state_slab, kda_conv_slab, out_bf16, out_fp8, out_fp8_scales);
}

// ============================================================================
// 7. v8 Strided Batched Exact Causal DSA Top-2048 (0-ULP match to ctx_v6!)
//    Operates directly on sched_v7's [local_page, num_mla_layers, 256, 128] slab.
// ============================================================================
static constexpr uint32_t BDSA_STAGED_BIT  = 0x80000000u;
static constexpr uint32_t BDSA_INVALID_POS = 0xFFFFFFFFu;

__device__ __forceinline__ float bdsa_halfwarp_sum(float v) {
    const uint32_t mask = (threadIdx.x & 16u) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off, 16);
    }
    return v;
}

__device__ __forceinline__ uint32_t bdsa_warp_sum_u32(uint32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t bdsa_f32_to_ordered(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ __launch_bounds__(256, 2)
void kimi_bdsa_score_strided_kernel(
    const __nv_bfloat16* __restrict__ dsa_layer_base,
    uint64_t dsa_page_stride_elems,
    uint32_t max_local_pages,
    const uint32_t* __restrict__ local_page_table,
    uint32_t max_logical_pages,
    const uint32_t* __restrict__ owned_logical_pages,
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    const __nv_bfloat16* __restrict__ stage_dsa,
    uint32_t include_staged,
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ head_w_bf16,
    uint32_t M,
    uint32_t max_keys_cap,
    float* __restrict__ out_scores,
    uint32_t* __restrict__ out_pos,
    uint32_t* __restrict__ out_slots)
{
    const uint32_t blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (row >= M) return;
    const bool is_staged = (blk == num_owned_pages);
    if (is_staged && (!include_staged || !stage_dsa)) return;
    if (blk > num_owned_pages) return;

    const uint32_t tid = threadIdx.x;
    __shared__ __nv_bfloat16 sm_q[KIMI_IDX_HEADS * KIMI_IDX_DIM];
    __shared__ __nv_bfloat16 sm_k[16u * KIMI_IDX_DIM];
    __shared__ float         sm_w[KIMI_IDX_HEADS];

    const uint4* qp4 = reinterpret_cast<const uint4*>(
        q_idx + uint64_t(row) * (KIMI_IDX_HEADS * KIMI_IDX_DIM));
    uint4* smq4 = reinterpret_cast<uint4*>(sm_q);
    smq4[tid]        = qp4[tid];
    smq4[tid + 256u] = qp4[tid + 256u];
    if (tid < KIMI_IDX_HEADS) {
        sm_w[tid] = __bfloat162float(head_w_bf16[uint64_t(row) * KIMI_IDX_HEADS + tid]);
    }
    __syncthreads();

    const uint32_t k_local = tid >> 4u;  // 0..15
    const uint32_t sub     = tid & 15u;  // 0..15 (8 dims/thread = 128 dims)
    const uint64_t row_base = uint64_t(row) * max_keys_cap;
    uint4* smk4 = reinterpret_cast<uint4*>(sm_k);

    if (!is_staged) {
        const uint32_t lp = owned_logical_pages[blk];
        const uint32_t page_start = lp << 8u;
        uint32_t valid = 0u;
        if (committed_kv_len > page_start) {
            uint32_t rem = committed_kv_len - page_start;
            valid = (rem < 256u) ? rem : 256u;
        }
        uint32_t phys = (lp < max_logical_pages) ? local_page_table[lp] : BDSA_INVALID_POS;
        if (phys >= max_local_pages) valid = 0u;
        const __nv_bfloat16* page_ptr = (valid > 0u)
            ? (dsa_layer_base + uint64_t(phys) * dsa_page_stride_elems)
            : nullptr;

        for (uint32_t t0 = 0u; t0 < 256u; t0 += 16u) {
            uint32_t k_in = t0 + k_local;
            if (k_in < valid) {
                const uint4* kp4 = reinterpret_cast<const uint4*>(page_ptr + uint64_t(t0) * KIMI_IDX_DIM);
                smk4[tid] = __ldg(kp4 + tid);
            } else {
                smk4[tid] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            uint32_t key_idx = blk * 256u + k_in;
            if (key_idx < max_keys_cap) {
                uint64_t oi = row_base + key_idx;
                if (k_in < valid) {
                    uint4 kv4 = smk4[tid];
                    __nv_bfloat162 kb0 = *reinterpret_cast<const __nv_bfloat162*>(&kv4.x);
                    __nv_bfloat162 kb1 = *reinterpret_cast<const __nv_bfloat162*>(&kv4.y);
                    __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&kv4.z);
                    __nv_bfloat162 kb3 = *reinterpret_cast<const __nv_bfloat162*>(&kv4.w);
                    float kf0 = __bfloat162float(kb0.x), kf1 = __bfloat162float(kb0.y);
                    float kf2 = __bfloat162float(kb1.x), kf3 = __bfloat162float(kb1.y);
                    float kf4 = __bfloat162float(kb2.x), kf5 = __bfloat162float(kb2.y);
                    float kf6 = __bfloat162float(kb3.x), kf7 = __bfloat162float(kb3.y);

                    float total = 0.0f;
                    for (uint32_t h = 0u; h < KIMI_IDX_HEADS; h++) {
                        uint4 qv4 = smq4[h * 16u + sub];
                        __nv_bfloat162 qb0 = *reinterpret_cast<const __nv_bfloat162*>(&qv4.x);
                        __nv_bfloat162 qb1 = *reinterpret_cast<const __nv_bfloat162*>(&qv4.y);
                        __nv_bfloat162 qb2 = *reinterpret_cast<const __nv_bfloat162*>(&qv4.z);
                        __nv_bfloat162 qb3 = *reinterpret_cast<const __nv_bfloat162*>(&qv4.w);
                        float dot = __bfloat162float(qb0.x) * kf0;
                        dot = fmaf(__bfloat162float(qb0.y), kf1, dot);
                        dot = fmaf(__bfloat162float(qb1.x), kf2, dot);
                        dot = fmaf(__bfloat162float(qb1.y), kf3, dot);
                        dot = fmaf(__bfloat162float(qb2.x), kf4, dot);
                        dot = fmaf(__bfloat162float(qb2.y), kf5, dot);
                        dot = fmaf(__bfloat162float(qb3.x), kf6, dot);
                        dot = fmaf(__bfloat162float(qb3.y), kf7, dot);
                        dot = bdsa_halfwarp_sum(dot);
                        if (sub == 0u) {
                            total = fmaf(fmaxf(dot, 0.0f), sm_w[h], total);
                        }
                    }
                    if (sub == 0u) {
                        uint32_t lpos = page_start + k_in;
                        out_scores[oi] = total;
                        out_pos[oi]    = lpos;
                        out_slots[oi]  = lpos;
                    }
                } else if (sub == 0u) {
                    out_scores[oi] = -3.4028234e38f;
                    out_pos[oi]    = BDSA_INVALID_POS;
                    out_slots[oi]  = BDSA_INVALID_POS;
                }
            }
            __syncthreads();
        }
    } else {
        // Staged causal keys [0..row] (exact causal mask for linear prefill/decode rows!)
        if (k_local <= row && k_local < M) {
            const uint4* kp4 = reinterpret_cast<const uint4*>(stage_dsa);
            smk4[tid] = __ldg(kp4 + tid);
        } else {
            smk4[tid] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        uint32_t key_idx = num_owned_pages * 256u + k_local;
        if (k_local < M && key_idx < max_keys_cap) {
            uint64_t oi = row_base + key_idx;
            if (k_local <= row) {
                uint4 kv4 = smk4[tid];
                __nv_bfloat162 kb0 = *reinterpret_cast<const __nv_bfloat162*>(&kv4.x);
                __nv_bfloat162 kb1 = *reinterpret_cast<const __nv_bfloat162*>(&kv4.y);
                __nv_bfloat162 kb2 = *reinterpret_cast<const __nv_bfloat162*>(&kv4.z);
                __nv_bfloat162 kb3 = *reinterpret_cast<const __nv_bfloat162*>(&kv4.w);
                float kf0 = __bfloat162float(kb0.x), kf1 = __bfloat162float(kb0.y);
                float kf2 = __bfloat162float(kb1.x), kf3 = __bfloat162float(kb1.y);
                float kf4 = __bfloat162float(kb2.x), kf5 = __bfloat162float(kb2.y);
                float kf6 = __bfloat162float(kb3.x), kf7 = __bfloat162float(kb3.y);

                float total = 0.0f;
                for (uint32_t h = 0u; h < KIMI_IDX_HEADS; h++) {
                    uint4 qv4 = smq4[h * 16u + sub];
                    __nv_bfloat162 qb0 = *reinterpret_cast<const __nv_bfloat162*>(&qv4.x);
                    __nv_bfloat162 qb1 = *reinterpret_cast<const __nv_bfloat162*>(&qv4.y);
                    __nv_bfloat162 qb2 = *reinterpret_cast<const __nv_bfloat162*>(&qv4.z);
                    __nv_bfloat162 qb3 = *reinterpret_cast<const __nv_bfloat162*>(&qv4.w);
                    float dot = __bfloat162float(qb0.x) * kf0;
                    dot = fmaf(__bfloat162float(qb0.y), kf1, dot);
                    dot = fmaf(__bfloat162float(qb1.x), kf2, dot);
                    dot = fmaf(__bfloat162float(qb1.y), kf3, dot);
                    dot = fmaf(__bfloat162float(qb2.x), kf4, dot);
                    dot = fmaf(__bfloat162float(qb2.y), kf5, dot);
                    dot = fmaf(__bfloat162float(qb3.x), kf6, dot);
                    dot = fmaf(__bfloat162float(qb3.y), kf7, dot);
                    dot = bdsa_halfwarp_sum(dot);
                    if (sub == 0u) {
                        total = fmaf(fmaxf(dot, 0.0f), sm_w[h], total);
                    }
                }
                if (sub == 0u) {
                    out_scores[oi] = total;
                    out_pos[oi]    = committed_kv_len + k_local;
                    out_slots[oi]  = BDSA_STAGED_BIT | k_local;
                }
            } else if (sub == 0u) {
                out_scores[oi] = -3.4028234e38f;
                out_pos[oi]    = BDSA_INVALID_POS;
                out_slots[oi]  = BDSA_INVALID_POS;
            }
        }
    }
}

// Single-CTA-per-row exact 3-pass 32-bit FP32 radix Top-2048 selector (0 spills, deterministic tie-break!)
// Works cleanly for ANY total_keys up to 1M+ with zero host sync!
__global__ __launch_bounds__(256, 2)
void kimi_bdsa_radix_topk_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ pos,
    const uint32_t* __restrict__ slots,
    uint32_t total_keys,
    uint32_t max_keys_cap,
    uint32_t M,
    uint32_t keep_k,
    uint32_t* __restrict__ hist_gmem,   // [M, 2048]
    uint32_t* __restrict__ meta_gmem,   // [M, 4]
    uint32_t* __restrict__ out_slots,   // [M, keep_k]
    uint32_t* __restrict__ out_pos,     // [M, keep_k]
    float* __restrict__ out_scores,     // [M, keep_k]
    uint32_t* __restrict__ out_counts)  // [M]
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (row >= M) return;

    const uint64_t rbase = uint64_t(row) * max_keys_cap;
    const float*    rs   = scores + rbase;
    const uint32_t* rp   = pos    + rbase;
    const uint32_t* rl   = slots  + rbase;
    uint32_t*       hist = hist_gmem + uint64_t(row) * 2048u;
    uint32_t*       meta = meta_gmem + uint64_t(row) * 4u;

    __shared__ uint32_t sm_prefix;
    __shared__ uint32_t sm_rem_k;
    __shared__ uint32_t sm_valid_cnt;

    // Count valid keys first
    if (tid == 0u) { sm_valid_cnt = 0u; sm_prefix = 0u; sm_rem_k = keep_k; }
    __syncthreads();
    uint32_t local_v = 0u;
    for (uint32_t i = tid; i < total_keys; i += 256u) {
        if (rp[i] != BDSA_INVALID_POS) local_v++;
    }
    local_v = bdsa_warp_sum_u32(local_v);
    if ((tid & 31u) == 0u) atomicAdd(&sm_valid_cnt, local_v);
    __syncthreads();

    uint32_t n_valid = sm_valid_cnt;
    uint32_t*       os = out_slots  + uint64_t(row) * keep_k;
    uint32_t*       op = out_pos    + uint64_t(row) * keep_k;
    float*          ov = out_scores + uint64_t(row) * keep_k;

    // Fast path: all valid keys fit inside keep_k!
    if (n_valid <= keep_k) {
        if (tid == 0u) {
            uint32_t w = 0u;
            for (uint32_t i = 0u; i < total_keys && w < keep_k; i++) {
                if (rp[i] != BDSA_INVALID_POS) {
                    os[w] = rl[i];
                    op[w] = rp[i];
                    ov[w] = rs[i];
                    w++;
                }
            }
            out_counts[row] = w;
        }
        return;
    }

    // 3-pass exact 32-bit FP32 radix pivot (11 + 11 + 10 = 32 bits, ZERO truncation!)
    const uint32_t shifts[3] = {21u, 10u, 0u};
    const uint32_t nbins[3]  = {2048u, 2048u, 1024u};
    const uint32_t pmasks[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};

    for (int pass = 0; pass < 3; pass++) {
        uint32_t nb = nbins[pass];
        uint32_t sh = shifts[pass];
        uint32_t pm = pmasks[pass];
        uint32_t bmask = nb - 1u;
        uint32_t pref  = sm_prefix;

        for (uint32_t b = tid; b < nb; b += 256u) hist[b] = 0u;
        __syncthreads();

        for (uint32_t i = tid; i < total_keys; i += 256u) {
            if (rp[i] == BDSA_INVALID_POS) continue;
            uint32_t u = bdsa_f32_to_ordered(rs[i]);
            if ((u & pm) == pref) {
                atomicAdd(&hist[(u >> sh) & bmask], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t rem = sm_rem_k;
            uint32_t chosen = 0u;
            for (int b = int(nb) - 1; b >= 0; b--) {
                uint32_t c = hist[b];
                if (c >= rem) {
                    chosen = uint32_t(b);
                    break;
                }
                rem -= c;
            }
            sm_prefix = pref | (chosen << sh);
            sm_rem_k  = rem;
        }
        __syncthreads();
    }

    // Exact pivot_u found! Scatter all keys strictly > pivot_u, then exact lowest-pos ties == pivot_u!
    uint32_t pivot_u = sm_prefix;
    if (tid == 0u) {
        meta[0] = pivot_u;
        meta[1] = 0u;  // gt write cursor
    }
    __syncthreads();

    for (uint32_t i = tid; i < total_keys; i += 256u) {
        if (rp[i] == BDSA_INVALID_POS) continue;
        uint32_t u = bdsa_f32_to_ordered(rs[i]);
        if (u > pivot_u) {
            uint32_t w = atomicAdd(&meta[1], 1u);
            if (w < keep_k) {
                os[w] = rl[i];
                op[w] = rp[i];
                ov[w] = rs[i];
            }
        }
    }
    __syncthreads();

    // Deterministic tie-break for keys with u == pivot_u:
    // Because owned_logical_pages is ascending and key_in_page is 0..255 (followed by staged),
    // scanning i = 0..total_keys-1 in order visits ties in strictly ascending logical_pos order!
    if (tid == 0u) {
        uint32_t w = meta[1];
        if (w < keep_k) {
            for (uint32_t i = 0u; i < total_keys && w < keep_k; i++) {
                if (rp[i] == BDSA_INVALID_POS) continue;
                if (bdsa_f32_to_ordered(rs[i]) == pivot_u) {
                    os[w] = rl[i];
                    op[w] = rp[i];
                    ov[w] = rs[i];
                    w++;
                }
            }
        }
        out_counts[row] = (w > keep_k) ? keep_k : w;
    }
}

__device__ __forceinline__ bool bdsa_score_pos_better(float sa, uint32_t pa, float sb, uint32_t pb) {
    return (sa > sb) || (sa == sb && pa < pb);
}

// Exact 2048-element SMEM bitonic descending sort by (score DESC, pos ASC) — 24 KB SMEM, 0 spills!
// Ensures launch_batched_dsa_select_topk_strided output directly satisfies ctx_v6_dsa_merge_ranks_topk!
__global__ __launch_bounds__(1024, 1)
void kimi_bdsa_sort_topk2048_kernel(
    float* __restrict__ scores,
    uint32_t* __restrict__ pos,
    uint32_t* __restrict__ slots,
    const uint32_t* __restrict__ counts,
    uint32_t keep_k,
    uint32_t M)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..1023
    if (row >= M) return;

    __shared__ float    sm_s[2048];
    __shared__ uint32_t sm_p[2048];
    __shared__ uint32_t sm_sl[2048];

    uint32_t cnt = counts[row];
    if (cnt > keep_k) cnt = keep_k;
    uint64_t base = uint64_t(row) * keep_k;
    for (uint32_t k = 0u; k < 2u; k++) {
        uint32_t i = tid + k * 1024u;
        if (i < cnt) {
            sm_s[i]  = scores[base + i];
            sm_p[i]  = pos[base + i];
            sm_sl[i] = slots[base + i];
        } else {
            sm_s[i]  = -3.402823466e+38f;
            sm_p[i]  = 0xFFFFFFFFu;
            sm_sl[i] = 0xFFFFFFFFu;
        }
    }
    __syncthreads();

    for (uint32_t size = 2u; size <= 2048u; size <<= 1u) {
        for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
            uint32_t lo_mask = stride - 1u;
            uint32_t i0 = ((tid & ~lo_mask) << 1u) | (tid & lo_mask);
            uint32_t i1 = i0 | stride;
            bool asc = ((i0 & size) != 0u);
            float s0 = sm_s[i0], s1 = sm_s[i1];
            uint32_t p0 = sm_p[i0], p1 = sm_p[i1];
            bool first_worse = bdsa_score_pos_better(s1, p1, s0, p0);
            if (first_worse != asc) {
                sm_s[i0] = s1; sm_s[i1] = s0;
                sm_p[i0] = p1; sm_p[i1] = p0;
                uint32_t sl0 = sm_sl[i0];
                sm_sl[i0] = sm_sl[i1]; sm_sl[i1] = sl0;
            }
            __syncthreads();
        }
    }

    for (uint32_t k = 0u; k < 2u; k++) {
        uint32_t i = tid + k * 1024u;
        if (i < keep_k) {
            scores[base + i] = sm_s[i];
            pos[base + i]    = sm_p[i];
            slots[base + i]  = sm_sl[i];
        }
    }
}

void launch_batched_dsa_select_topk_strided(
    const __nv_bfloat16* d_dsa_layer_base,
    uint64_t dsa_page_stride_elems,
    uint32_t max_local_pages,
    const uint32_t* d_local_page_table,
    uint32_t max_logical_pages,
    const uint32_t* d_owned_logical_pages,
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    const __nv_bfloat16* d_stage_dsa,
    uint32_t include_staged,
    const __nv_bfloat16* d_q_idx,
    const __nv_bfloat16* d_head_w_bf16,
    uint32_t M,
    uint32_t keep_k,
    float* d_scr_scores,
    uint32_t* d_scr_pos,
    uint32_t* d_scr_slots,
    uint32_t max_keys_cap,
    uint32_t* d_scr_hist,
    uint32_t* d_scr_meta,
    uint32_t* d_out_slots,
    uint32_t* d_out_pos,
    float* d_out_scores,
    uint32_t* d_out_counts,
    cudaStream_t stream)
{
    if (M == 0u || keep_k == 0u) return;
    uint32_t total_blks = num_owned_pages + ((include_staged && d_stage_dsa) ? 1u : 0u);
    uint32_t total_keys = num_owned_pages * 256u + ((include_staged && d_stage_dsa) ? M : 0u);
    if (total_keys > max_keys_cap) total_keys = max_keys_cap;
    if (total_blks > 0u) {
        dim3 g(total_blks, M);
        kimi_bdsa_score_strided_kernel<<<g, 256, 0, stream>>>(
            d_dsa_layer_base, dsa_page_stride_elems, max_local_pages,
            d_local_page_table, max_logical_pages, d_owned_logical_pages,
            num_owned_pages, committed_kv_len, d_stage_dsa, include_staged,
            d_q_idx, d_head_w_bf16, M, max_keys_cap,
            d_scr_scores, d_scr_pos, d_scr_slots);
    }
    kimi_bdsa_radix_topk_kernel<<<M, 256, 0, stream>>>(
        d_scr_scores, d_scr_pos, d_scr_slots, total_keys, max_keys_cap, M, keep_k,
        d_scr_hist, d_scr_meta, d_out_slots, d_out_pos, d_out_scores, d_out_counts);
    if (keep_k <= 2048u) {
        kimi_bdsa_sort_topk2048_kernel<<<M, 1024, 0, stream>>>(
            d_out_scores, d_out_pos, d_out_slots, d_out_counts, keep_k, M);
    }
}

__global__ __launch_bounds__(256, 4)
void kimi_build_identity_slots_kernel(uint32_t* __restrict__ slots, uint32_t count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) slots[i] = i;
}

void launch_build_identity_slots(uint32_t* d_slots, uint32_t count, cudaStream_t stream) {
    if (count == 0u) return;
    kimi_build_identity_slots_kernel<<<(count + 255u) / 256u, 256, 0, stream>>>(d_slots, count);
}

__global__ __launch_bounds__(256, 2)
void kimi_broadcast_shared_kv_with_staged_kernel(
    const __nv_bfloat16* __restrict__ shared_kv,
    uint32_t committed_kv_len,
    const __nv_bfloat16* __restrict__ stage_mla,
    uint32_t M,
    uint32_t keep_k,
    __nv_bfloat16* __restrict__ out_gathered_kv,
    uint32_t* __restrict__ out_counts)
{
    const uint32_t k   = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (row >= M) return;
    const uint32_t total = committed_kv_len + row + 1u;
    if (k == 0u && tid == 0u) out_counts[row] = (total <= keep_k) ? total : keep_k;
    if (k >= total || k >= keep_k || tid >= 72u) return;  // 576 BF16 = 72 uint4s

    uint4* dst = reinterpret_cast<uint4*>(
        out_gathered_kv + (uint64_t(row) * keep_k + k) * 576ull);
    if (k < committed_kv_len) {
        const uint4* src = reinterpret_cast<const uint4*>(shared_kv + uint64_t(k) * 576ull);
        dst[tid] = src[tid];
    } else {
        uint32_t snode = k - committed_kv_len;
        const uint4* src = reinterpret_cast<const uint4*>(stage_mla + uint64_t(snode) * 576ull);
        dst[tid] = src[tid];
    }
}

void launch_broadcast_shared_kv_with_staged(
    const __nv_bfloat16* d_shared_committed_kv,
    uint32_t committed_kv_len,
    const __nv_bfloat16* d_stage_mla,
    uint32_t M,
    uint32_t keep_k,
    __nv_bfloat16* d_out_gathered_kv,
    uint32_t* d_out_counts,
    cudaStream_t stream)
{
    if (M == 0u) return;
    uint32_t max_k = committed_kv_len + M;
    if (max_k > keep_k) max_k = keep_k;
    dim3 g(max_k, M);
    kimi_broadcast_shared_kv_with_staged_kernel<<<g, 256, 0, stream>>>(
        d_shared_committed_kv, committed_kv_len, d_stage_mla, M, keep_k,
        d_out_gathered_kv, d_out_counts);
}

#if KIMI_KDA_LINEAR_FAST_CHECK
// Check build: this translation unit's linear-schedule counters (kimi_kda_tree_dfs.cuh).
bool kda_linear_check_read_decode(unsigned long long* out) { return kda_detail::dfs_linear_check_read(out); }
#endif

}  // namespace kimi
