// kda_mla_v5.cu — Register-Resident Chronological KDA Prefill + Coalesced W_uv MLA
#include "kda_mla_v5.cuh"
#include "../include/kimi_ptx.cuh"
#include <math.h>

namespace kimi_v5 {

bool KdaPrefillScratch::alloc() {
    free();
    size_t n = size_t(KDA_PF_MAX_SUB) * KIMI_KDA_OUT_TP6;
    size_t nr = size_t(KDA_PF_MAX_SUB) * KIMI_HEADS_TP6;
    if (cudaMalloc(&q_prep,    n * sizeof(float)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&k_prep,    n * sizeof(float)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&v_prep,    n * sizeof(float)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&dec_prep,  n * sizeof(float)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&rate_prep, nr * sizeof(float)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&y_tmp,     n * sizeof(float)) != cudaSuccess) { free(); return false; }
    return true;
}

void KdaPrefillScratch::free() {
    if (q_prep)    { cudaFree(q_prep);    q_prep = nullptr; }
    if (k_prep)    { cudaFree(k_prep);    k_prep = nullptr; }
    if (v_prep)    { cudaFree(v_prep);    v_prep = nullptr; }
    if (dec_prep)  { cudaFree(dec_prep);  dec_prep = nullptr; }
    if (rate_prep) { cudaFree(rate_prep); rate_prep = nullptr; }
    if (y_tmp)     { cudaFree(y_tmp);     y_tmp = nullptr; }
}

namespace {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// ============================================================================
// Step A: Precompute Conv1d + SiLU + L2-RMS + Decay + Rate for chunk [0, M_sub)
// Grid: (16 heads, M_sub), 128 threads/CTA (100% parallel across all heads x tokens!)
// Bit-identical to kimi_kda_fused_decode_kernel lines 88-169!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void kda_prefill_prep_kernel(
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
    const __nv_bfloat16* __restrict__ conv_hist_q,  // [3, 2048]
    const __nv_bfloat16* __restrict__ conv_hist_k,  // [3, 2048]
    const __nv_bfloat16* __restrict__ conv_hist_v,  // [3, 2048]
    float* __restrict__ q_prep,                     // [M_sub, 2048]
    float* __restrict__ k_prep,                     // [M_sub, 2048]
    float* __restrict__ v_prep,                     // [M_sub, 2048]
    float* __restrict__ dec_prep,                   // [M_sub, 2048]
    float* __restrict__ rate_prep,                  // [M_sub, 16]
    uint32_t M_sub)
{
    uint32_t h   = blockIdx.x;
    uint32_t r   = blockIdx.y;
    if (r >= M_sub || h >= KIMI_HEADS_TP6) return;

    uint32_t tid  = threadIdx.x;  // 0..127
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t ch   = h * KIMI_HEAD_DIM + tid;

    __shared__ float sm_red[4];
    __shared__ float sm_q_inv;
    __shared__ float sm_k_inv;

    auto fetch_tap = [&](const __nv_bfloat16* raw, const __nv_bfloat16* hist, int32_t src_r) -> float {
        if (src_r >= 0) return __bfloat162float(raw[uint64_t(src_r) * KIMI_KDA_OUT_TP6 + ch]);
        return __bfloat162float(hist[uint64_t(3 + src_r) * KIMI_KDA_OUT_TP6 + ch]);
    };

    float hq0 = fetch_tap(q_raw, conv_hist_q, int32_t(r) - 3);
    float hq1 = fetch_tap(q_raw, conv_hist_q, int32_t(r) - 2);
    float hq2 = fetch_tap(q_raw, conv_hist_q, int32_t(r) - 1);
    float rq  = __bfloat162float(q_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]);

    float hk0 = fetch_tap(k_raw, conv_hist_k, int32_t(r) - 3);
    float hk1 = fetch_tap(k_raw, conv_hist_k, int32_t(r) - 2);
    float hk2 = fetch_tap(k_raw, conv_hist_k, int32_t(r) - 1);
    float rk  = __bfloat162float(k_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]);

    float hv0 = fetch_tap(v_raw, conv_hist_v, int32_t(r) - 3);
    float hv1 = fetch_tap(v_raw, conv_hist_v, int32_t(r) - 2);
    float hv2 = fetch_tap(v_raw, conv_hist_v, int32_t(r) - 1);
    float rv  = __bfloat162float(v_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]);

    const __nv_bfloat16* cq = conv_q + uint64_t(ch) * 4u;
    const __nv_bfloat16* ck = conv_k + uint64_t(ch) * 4u;
    const __nv_bfloat16* cv = conv_v + uint64_t(ch) * 4u;

    // Exact same left-to-right tap accumulation order as kimi_kda_fused_decode_kernel:133-135
    float qv = silu_f32(hq0 * __bfloat162float(cq[0]) + hq1 * __bfloat162float(cq[1])
                      + hq2 * __bfloat162float(cq[2]) + rq  * __bfloat162float(cq[3]));
    float kv = silu_f32(hk0 * __bfloat162float(ck[0]) + hk1 * __bfloat162float(ck[1])
                      + hk2 * __bfloat162float(ck[2]) + rk  * __bfloat162float(ck[3]));
    float vv = silu_f32(hv0 * __bfloat162float(cv[0]) + hv1 * __bfloat162float(cv[1])
                      + hv2 * __bfloat162float(cv[2]) + rv  * __bfloat162float(cv[3]));

    float qsq = kimi::warp_sum_f32(qv * qv);
    float ksq = kimi::warp_sum_f32(kv * kv);
    if (lane == 0u) sm_red[warp] = qsq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 4u) ? sm_red[lane] : 0.0f;
        t = kimi::warp_sum_f32(t);
        if (lane == 0u) sm_q_inv = rsqrtf(t * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f));
    }
    __syncthreads();
    float q_inv = sm_q_inv;

    if (lane == 0u) sm_red[warp] = ksq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 4u) ? sm_red[lane] : 0.0f;
        t = kimi::warp_sum_f32(t);
        if (lane == 0u) sm_k_inv = rsqrtf(t * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f)) * kimi::INV_SQRT128;
    }
    __syncthreads();
    float k_inv = sm_k_inv;

    float fb = __bfloat162float(fb_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]) + dt_bias[ch];
    float dec_log = (1.0f / (1.0f + expf(-(fb * expf(a_log[h]))))) * KIMI_GATE_LB;

    uint64_t out_idx = uint64_t(r) * KIMI_KDA_OUT_TP6 + ch;
    q_prep[out_idx]   = qv * q_inv * (1.0f / 128.0f);
    k_prep[out_idx]   = kv * k_inv;
    v_prep[out_idx]   = vv;
    dec_prep[out_idx] = expf(dec_log);

    if (tid == 0u) {
        rate_prep[uint64_t(r) * KIMI_HEADS_TP6 + h] =
            1.0f / (1.0f + expf(-__bfloat162float(b_raw[uint64_t(r) * KIMI_HEADS_TP6 + h])));
    }
}

// Update 3-step conv history after processing M_sub tokens (exact bit copy!)
__global__ __launch_bounds__(256, 4)
void kda_prefill_update_conv_hist_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    __nv_bfloat16* __restrict__ conv_hist_q,
    __nv_bfloat16* __restrict__ conv_hist_k,
    __nv_bfloat16* __restrict__ conv_hist_v,
    uint32_t M_sub)
{
    uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= KIMI_KDA_OUT_TP6) return;

    // Match kimi_kda_fused_decode_kernel's BF16->FP32->BF16 canonicalization on shifted history taps
    auto get_last = [&](const __nv_bfloat16* raw, const __nv_bfloat16* hist, int32_t src_r) -> __nv_bfloat16 {
        __nv_bfloat16 v = (src_r >= 0)
            ? raw[uint64_t(src_r) * KIMI_KDA_OUT_TP6 + ch]
            : hist[uint64_t(3 + src_r) * KIMI_KDA_OUT_TP6 + ch];
        return __float2bfloat16_rn(__bfloat162float(v));
    };

    __nv_bfloat16 nq0 = get_last(q_raw, conv_hist_q, int32_t(M_sub) - 3);
    __nv_bfloat16 nq1 = get_last(q_raw, conv_hist_q, int32_t(M_sub) - 2);
    __nv_bfloat16 nq2 = get_last(q_raw, conv_hist_q, int32_t(M_sub) - 1);

    __nv_bfloat16 nk0 = get_last(k_raw, conv_hist_k, int32_t(M_sub) - 3);
    __nv_bfloat16 nk1 = get_last(k_raw, conv_hist_k, int32_t(M_sub) - 2);
    __nv_bfloat16 nk2 = get_last(k_raw, conv_hist_k, int32_t(M_sub) - 1);

    __nv_bfloat16 nv0 = get_last(v_raw, conv_hist_v, int32_t(M_sub) - 3);
    __nv_bfloat16 nv1 = get_last(v_raw, conv_hist_v, int32_t(M_sub) - 2);
    __nv_bfloat16 nv2 = get_last(v_raw, conv_hist_v, int32_t(M_sub) - 1);

    conv_hist_q[0u * KIMI_KDA_OUT_TP6 + ch] = nq0;
    conv_hist_q[1u * KIMI_KDA_OUT_TP6 + ch] = nq1;
    conv_hist_q[2u * KIMI_KDA_OUT_TP6 + ch] = nq2;
    conv_hist_k[0u * KIMI_KDA_OUT_TP6 + ch] = nk0;
    conv_hist_k[1u * KIMI_KDA_OUT_TP6 + ch] = nk1;
    conv_hist_k[2u * KIMI_KDA_OUT_TP6 + ch] = nk2;
    conv_hist_v[0u * KIMI_KDA_OUT_TP6 + ch] = nv0;
    conv_hist_v[1u * KIMI_KDA_OUT_TP6 + ch] = nv1;
    conv_hist_v[2u * KIMI_KDA_OUT_TP6 + ch] = nv2;
}

// ============================================================================
// Step B: Register + Conflict-Free SMEM Resident Chronological KDA Recurrence (0 B SPILLS!)
//   Grid: (4 V-slices, 16 heads) = 64 CTAs saturating ALL 48 GB10 SMs!
//   Threads: 32 (1 single warp/CTA -> ZERO __syncthreads(), 100% lockstep!)
//   Each lane holds s_lo[0..95] in 96 registers + sm_s[0..31][lane] in 4 KB bank-conflict-free
//   SMEM -> 0 B stack frame, 0 B spills, state loaded ONCE & written ONCE!
//   Exact ascending i = 0..127 FMA chains -> BITWISE IDENTICAL (0 ULP)!
// ============================================================================
static constexpr uint32_t KDA_T_BLK = 4u;  // 4 tokens prefetched per SMEM slab (6 KB SMEM)
static constexpr uint32_t KDA_S_REG = 96u; // 96 elems in regs + 32 elems in conflict-free SMEM -> 0 spills!
static constexpr uint32_t KDA_S_SM  = KIMI_HEAD_DIM - KDA_S_REG;  // 32

__global__ __launch_bounds__(32, 8)
void kda_prefill_recurrence_reg_kernel(
    const float* __restrict__ q_prep,     // [M_sub, 2048]
    const float* __restrict__ k_prep,     // [M_sub, 2048]
    const float* __restrict__ v_prep,     // [M_sub, 2048]
    const float* __restrict__ dec_prep,   // [M_sub, 2048]
    const float* __restrict__ rate_prep,  // [M_sub, 16]
    float* __restrict__ kda_state,        // [16, 128, 128]
    float* __restrict__ y_tmp,            // [M_sub, 2048]
    uint32_t M_sub)
{
    uint32_t v_slice = blockIdx.x;   // 0..3
    uint32_t h       = blockIdx.y;   // 0..15
    uint32_t lane    = threadIdx.x;  // 0..31
    uint32_t v_col   = v_slice * 32u + lane;
    uint32_t h_base  = h * KIMI_HEAD_DIM;

    __shared__ alignas(16) float sm_q[KDA_T_BLK][KIMI_HEAD_DIM];
    __shared__ alignas(16) float sm_k[KDA_T_BLK][KIMI_HEAD_DIM];
    __shared__ alignas(16) float sm_d[KDA_T_BLK][KIMI_HEAD_DIM];
    __shared__ alignas(16) float sm_s[KDA_S_SM][32];  // 4 KB, 100% bank-conflict-free ([i][lane])!

    float* st_ptr = kda_state + uint64_t(h) * 16384u + v_col;

    // 1. Load entire 128-element state column ONCE (0..95 in regs, 96..127 in conflict-free SMEM)
    float s_lo[KDA_S_REG];
#pragma unroll
    for (uint32_t i = 0u; i < KDA_S_REG; i++) {
        s_lo[i] = st_ptr[i * KIMI_HEAD_DIM];
    }
#pragma unroll 4
    for (uint32_t i = 0u; i < KDA_S_SM; i++) {
        sm_s[i][lane] = st_ptr[(KDA_S_REG + i) * KIMI_HEAD_DIM];
    }

    // 2. Walk tokens in strict chronological order r = 0..M_sub-1
    for (uint32_t r0 = 0u; r0 < M_sub; r0 += KDA_T_BLK) {
        uint32_t nt = min(KDA_T_BLK, M_sub - r0);

        for (uint32_t t = 0u; t < nt; t++) {
            uint64_t row_off = uint64_t(r0 + t) * KIMI_KDA_OUT_TP6 + h_base + lane * 4u;
            *reinterpret_cast<float4*>(&sm_q[t][lane * 4u]) = *reinterpret_cast<const float4*>(q_prep + row_off);
            *reinterpret_cast<float4*>(&sm_k[t][lane * 4u]) = *reinterpret_cast<const float4*>(k_prep + row_off);
            *reinterpret_cast<float4*>(&sm_d[t][lane * 4u]) = *reinterpret_cast<const float4*>(dec_prep + row_off);
        }
        __syncwarp();

        for (uint32_t t = 0u; t < nt; t++) {
            uint32_t r = r0 + t;
            float v_val = v_prep[uint64_t(r) * KIMI_KDA_OUT_TP6 + h_base + v_col];
            float rate  = rate_prep[uint64_t(r) * KIMI_HEADS_TP6 + h];

            // Pass 1: exact ascending-i pred_v = sum_{i=0..127} k[i] * (s[i] * dec[i])
            float pred_v = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < KDA_S_REG; i++) {
                float s_ij = s_lo[i] * sm_d[t][i];
                s_lo[i] = s_ij;
                pred_v = fmaf(sm_k[t][i], s_ij, pred_v);
            }
#pragma unroll 4
            for (uint32_t i = 0u; i < KDA_S_SM; i++) {
                float s_ij = sm_s[i][lane] * sm_d[t][KDA_S_REG + i];
                sm_s[i][lane] = s_ij;
                pred_v = fmaf(sm_k[t][KDA_S_REG + i], s_ij, pred_v);
            }
            float delta_v = (v_val - pred_v) * rate;

            // Pass 2: exact ascending-i state update & y_val = sum_{i=0..127} q[i] * s_new[i]
            float y_val = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < KDA_S_REG; i++) {
                float s_new = fmaf(sm_k[t][i], delta_v, s_lo[i]);
                s_lo[i] = s_new;
                y_val = fmaf(sm_q[t][i], s_new, y_val);
            }
#pragma unroll 4
            for (uint32_t i = 0u; i < KDA_S_SM; i++) {
                float s_new = fmaf(sm_k[t][KDA_S_REG + i], delta_v, sm_s[i][lane]);
                sm_s[i][lane] = s_new;
                y_val = fmaf(sm_q[t][KDA_S_REG + i], s_new, y_val);
            }

            y_tmp[uint64_t(r) * KIMI_KDA_OUT_TP6 + h_base + v_col] = y_val;
        }
        __syncwarp();
    }

    // 3. Write final state column ONCE back to global memory (100% coalesced 128B warp stores!)
#pragma unroll
    for (uint32_t i = 0u; i < KDA_S_REG; i++) {
        st_ptr[i * KIMI_HEAD_DIM] = s_lo[i];
    }
#pragma unroll 4
    for (uint32_t i = 0u; i < KDA_S_SM; i++) {
        st_ptr[(KDA_S_REG + i) * KIMI_HEAD_DIM] = sm_s[i][lane];
    }
}

// ============================================================================
// Step C: Per-head O-Norm RMSNorm * Sigmoid(G) (+ optional fused MXFP8 act_quant)
// Grid: (16 heads, M_sub), 128 threads/CTA -> bit-identical to kimi_kda_fused_decode_kernel:199-222!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void kda_prefill_onorm_gate_quant_kernel(
    const float* __restrict__ y_tmp,          // [M_sub, 2048]
    const __nv_bfloat16* __restrict__ g_raw,  // [M_sub, 2048]
    const __nv_bfloat16* __restrict__ o_norm, // [128]
    __nv_bfloat16* __restrict__ out_bf16,     // [M_sub, 2048]
    uint8_t* __restrict__ out_fp8,            // [M_sub, 2048] or nullptr
    uint8_t* __restrict__ out_fp8_scales,     // [M_sub, 64] or nullptr
    uint32_t M_sub)
{
    uint32_t h   = blockIdx.x;
    uint32_t r   = blockIdx.y;
    if (r >= M_sub || h >= KIMI_HEADS_TP6) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t ch   = h * KIMI_HEAD_DIM + tid;

    __shared__ float sm_red[4];
    __shared__ float sm_y_inv;

    uint64_t idx = uint64_t(r) * KIMI_KDA_OUT_TP6 + ch;
    float y_val = y_tmp[idx];
    float ysq = kimi::warp_sum_f32(y_val * y_val);
    if (lane == 0u) sm_red[warp] = ysq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 4u) ? sm_red[lane] : 0.0f;
        t = kimi::warp_sum_f32(t);
        if (lane == 0u) sm_y_inv = rsqrtf(t * (1.0f / 128.0f) + KIMI_RMS_EPS);
    }
    __syncthreads();

    float g_sig   = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[idx])));
    float final_y = (y_val * sm_y_inv * __bfloat162float(o_norm[tid])) * g_sig;

    if (out_bf16) out_bf16[idx] = __float2bfloat16_rn(final_y);
    if (out_fp8 && out_fp8_scales) {
        float amax = kimi::warp_max_f32(fabsf(final_y));
        uint32_t sb = kimi::act_scale_ue8m0(amax);
        out_fp8[idx] = kimi::quant_e4m3_byte(final_y, sb);
        if (lane == 0u) {
            out_fp8_scales[uint64_t(r) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + warp] = static_cast<uint8_t>(sb);
        }
    }
}

// ============================================================================
// Coalesced W_uv Packer & Unabsorb Kernels (Decode M=1..16 + Prefill Tiled BM=8)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void pack_wuv_coalesced_kernel(
    const __nv_bfloat16* __restrict__ kv_b_w,     // [16, 256, 512]
    __nv_bfloat162* __restrict__ wuv_packed)      // [16, 256, 128]
{
    // Total elements: 16 * 256 * 128 = 524,288 bf16x2 pairs
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= KIMI_HEADS_TP6 * 256u * KIMI_HEAD_DIM) return;
    uint32_t d  = idx & 127u;
    uint32_t lp = (idx >> 7u) & 255u;
    uint32_t h  = idx >> 15u;
    const __nv_bfloat16* src = kv_b_w + (uint64_t(h) * 256ull + 128ull + d) * KIMI_KV_LATENT + lp * 2u;
    wuv_packed[idx] = *reinterpret_cast<const __nv_bfloat162*>(src);
}

// Decode (M = 1..16): 1 token per CTA, 128 threads (adjacent lanes load adjacent bf16x2 pairs!)
__global__ __launch_bounds__(128, 4)
void mla_unabsorb_v_coalesced_decode_kernel(
    const __nv_bfloat16* __restrict__ out_latent, // [M, 16, 512]
    const __nv_bfloat162* __restrict__ wuv_packed,// [16, 256, 128]
    const __nv_bfloat16* __restrict__ g_raw,      // [M, 2048]
    __nv_bfloat16* __restrict__ out_bf16,         // [M, 2048]
    uint8_t* __restrict__ out_q,                  // [M, 2048]
    uint8_t* __restrict__ out_s,                  // [M, 64]
    uint32_t M)
{
    uint32_t row = blockIdx.y;
    uint32_t h   = blockIdx.x;
    if (row >= M || h >= KIMI_HEADS_TP6) return;

    uint32_t tid  = threadIdx.x;  // 0..127 output channel
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    __shared__ float sm_lat[KIMI_KV_LATENT];
    const __nv_bfloat16* lp_src = out_latent + (uint64_t(row) * KIMI_HEADS_TP6 + h) * KIMI_KV_LATENT;
    for (uint32_t i = tid; i < KIMI_KV_LATENT; i += 128u) sm_lat[i] = __bfloat162float(lp_src[i]);
    __syncthreads();

    const __nv_bfloat162* w_base = wuv_packed + uint64_t(h) * (256ull * KIMI_HEAD_DIM) + tid;
    float acc = 0.0f;
#pragma unroll 4
    for (uint32_t lp = 0u; lp < 256u; lp++) {
        // 100% coalesced 128-byte warp load across tid = 0..127!
        __nv_bfloat162 w2 = __ldg(w_base + uint64_t(lp) * KIMI_HEAD_DIM);
        acc = fmaf(sm_lat[lp * 2u],      __bfloat162float(w2.x), acc);
        acc = fmaf(sm_lat[lp * 2u + 1u], __bfloat162float(w2.y), acc);
    }

    uint32_t ch = h * KIMI_HEAD_DIM + tid;
    uint64_t out_idx = uint64_t(row) * KIMI_KDA_OUT_TP6 + ch;
    float gs = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[out_idx])));
    float y  = acc * gs;
    if (out_bf16) out_bf16[out_idx] = __float2bfloat16_rn(y);
    if (out_q && out_s) {
        float amax = kimi::warp_max_f32(fabsf(y));
        uint32_t sb = kimi::act_scale_ue8m0(amax);
        out_q[out_idx] = kimi::quant_e4m3_byte(y, sb);
        if (lane == 0u) out_s[uint64_t(row) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + warp] = static_cast<uint8_t>(sb);
    }
}

// Prefill (M > 16): BM = 8 tokens per CTA -> reuses every coalesced W_uv load 8x in registers!
// Preserves exact ascending lp = 0..255 FMA order -> BITWISE IDENTICAL (0 ULP)!
static constexpr uint32_t MLA_PF_BM = 8u;

__global__ __launch_bounds__(128, 3)
void mla_unabsorb_v_coalesced_prefill_kernel(
    const __nv_bfloat16* __restrict__ out_latent, // [M, 16, 512]
    const __nv_bfloat162* __restrict__ wuv_packed,// [16, 256, 128]
    const __nv_bfloat16* __restrict__ g_raw,      // [M, 2048]
    __nv_bfloat16* __restrict__ out_bf16,         // [M, 2048]
    uint8_t* __restrict__ out_q,                  // [M, 2048]
    uint8_t* __restrict__ out_s,                  // [M, 64]
    uint32_t M)
{
    uint32_t h  = blockIdx.x;
    uint32_t r0 = blockIdx.y * MLA_PF_BM;
    if (r0 >= M || h >= KIMI_HEADS_TP6) return;
    uint32_t nr = min(MLA_PF_BM, M - r0);

    uint32_t tid  = threadIdx.x;  // 0..127
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    // 8 tokens x 512 floats = 16 KB SMEM (fits 3+ CTAs/SM!)
    __shared__ float sm_lat[MLA_PF_BM][KIMI_KV_LATENT];
    for (uint32_t b = 0u; b < nr; b++) {
        const __nv_bfloat16* lp_src = out_latent + (uint64_t(r0 + b) * KIMI_HEADS_TP6 + h) * KIMI_KV_LATENT;
        for (uint32_t i = tid; i < KIMI_KV_LATENT; i += 128u) {
            sm_lat[b][i] = __bfloat162float(lp_src[i]);
        }
    }
    __syncthreads();

    const __nv_bfloat162* w_base = wuv_packed + uint64_t(h) * (256ull * KIMI_HEAD_DIM) + tid;
    float acc[MLA_PF_BM];
#pragma unroll
    for (uint32_t b = 0u; b < MLA_PF_BM; b++) acc[b] = 0.0f;

#pragma unroll 4
    for (uint32_t lp = 0u; lp < 256u; lp++) {
        __nv_bfloat162 w2 = __ldg(w_base + uint64_t(lp) * KIMI_HEAD_DIM);
        float wx = __bfloat162float(w2.x);
        float wy = __bfloat162float(w2.y);
#pragma unroll
        for (uint32_t b = 0u; b < MLA_PF_BM; b++) {
            if (b < nr) {
                acc[b] = fmaf(sm_lat[b][lp * 2u],      wx, acc[b]);
                acc[b] = fmaf(sm_lat[b][lp * 2u + 1u], wy, acc[b]);
            }
        }
    }

    uint32_t ch = h * KIMI_HEAD_DIM + tid;
    for (uint32_t b = 0u; b < nr; b++) {
        uint32_t row = r0 + b;
        uint64_t out_idx = uint64_t(row) * KIMI_KDA_OUT_TP6 + ch;
        float gs = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[out_idx])));
        float y  = acc[b] * gs;
        if (out_bf16) out_bf16[out_idx] = __float2bfloat16_rn(y);
        if (out_q && out_s) {
            float amax = kimi::warp_max_f32(fabsf(y));
            uint32_t sb = kimi::act_scale_ue8m0(amax);
            out_q[out_idx] = kimi::quant_e4m3_byte(y, sb);
            if (lane == 0u) {
                out_s[uint64_t(row) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + warp] = static_cast<uint8_t>(sb);
            }
        }
    }
}

}  // namespace

void launch_kda_prefill_chronological(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw, const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
    const float* dt_bias, const float* a_log, const __nv_bfloat16* o_norm,
    __nv_bfloat16* conv_hist_q, __nv_bfloat16* conv_hist_k, __nv_bfloat16* conv_hist_v,
    float* kda_state, __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_fp8_scales,
    uint32_t M, const KdaPrefillScratch& scratch, cudaStream_t stream)
{
    for (uint32_t off = 0u; off < M; off += KDA_PF_MAX_SUB) {
        uint32_t m_sub = min(KDA_PF_MAX_SUB, M - off);
        uint64_t ch_off = uint64_t(off) * KIMI_KDA_OUT_TP6;
        uint64_t b_off  = uint64_t(off) * KIMI_HEADS_TP6;
        uint64_t s_off  = uint64_t(off) * (KIMI_KDA_OUT_TP6 / 32u);

        dim3 g_prep(KIMI_HEADS_TP6, m_sub);
        kda_prefill_prep_kernel<<<g_prep, 128, 0, stream>>>(
            q_raw + ch_off, k_raw + ch_off, v_raw + ch_off,
            fb_raw + ch_off, b_raw + b_off,
            conv_q, conv_k, conv_v, dt_bias, a_log,
            conv_hist_q, conv_hist_k, conv_hist_v,
            scratch.q_prep, scratch.k_prep, scratch.v_prep,
            scratch.dec_prep, scratch.rate_prep, m_sub);

        uint32_t g_hist = (KIMI_KDA_OUT_TP6 + 255u) / 256u;
        kda_prefill_update_conv_hist_kernel<<<g_hist, 256, 0, stream>>>(
            q_raw + ch_off, k_raw + ch_off, v_raw + ch_off,
            conv_hist_q, conv_hist_k, conv_hist_v, m_sub);

        dim3 g_rec(4u, KIMI_HEADS_TP6);
        kda_prefill_recurrence_reg_kernel<<<g_rec, 32, 0, stream>>>(
            scratch.q_prep, scratch.k_prep, scratch.v_prep,
            scratch.dec_prep, scratch.rate_prep,
            kda_state, scratch.y_tmp, m_sub);

        kda_prefill_onorm_gate_quant_kernel<<<g_prep, 128, 0, stream>>>(
            scratch.y_tmp, g_raw + ch_off, o_norm,
            out_bf16 ? (out_bf16 + ch_off) : nullptr,
            out_fp8  ? (out_fp8  + ch_off) : nullptr,
            out_fp8_scales ? (out_fp8_scales + s_off) : nullptr,
            m_sub);
    }
}

void pack_wuv_coalesced_host(const __nv_bfloat16* kv_b_w_host, __nv_bfloat162* wuv_packed_host) {
    for (uint32_t h = 0u; h < KIMI_HEADS_TP6; h++) {
        for (uint32_t lp = 0u; lp < 256u; lp++) {
            for (uint32_t d = 0u; d < KIMI_HEAD_DIM; d++) {
                const __nv_bfloat16* src = kv_b_w_host + (uint64_t(h) * 256ull + 128ull + d) * KIMI_KV_LATENT + lp * 2u;
                __nv_bfloat162 pair;
                pair.x = src[0];
                pair.y = src[1];
                wuv_packed_host[(uint64_t(h) * 256ull + lp) * KIMI_HEAD_DIM + d] = pair;
            }
        }
    }
}

void launch_pack_wuv_coalesced(
    const __nv_bfloat16* kv_b_w, __nv_bfloat162* wuv_packed, cudaStream_t stream)
{
    uint32_t total = KIMI_HEADS_TP6 * 256u * KIMI_HEAD_DIM;
    pack_wuv_coalesced_kernel<<<(total + 255u) / 256u, 256, 0, stream>>>(kv_b_w, wuv_packed);
}

void launch_mla_unabsorb_v_coalesced(
    const __nv_bfloat16* out_latent, const __nv_bfloat162* wuv_packed,
    const __nv_bfloat16* g_raw, __nv_bfloat16* out_bf16,
    uint8_t* out_q, uint8_t* out_s, uint32_t M, cudaStream_t stream)
{
    if (M == 0u) return;
    if (M <= 16u) {
        dim3 g(KIMI_HEADS_TP6, M);
        mla_unabsorb_v_coalesced_decode_kernel<<<g, 128, 0, stream>>>(
            out_latent, wuv_packed, g_raw, out_bf16, out_q, out_s, M);
    } else {
        dim3 g(KIMI_HEADS_TP6, (M + MLA_PF_BM - 1u) / MLA_PF_BM);
        mla_unabsorb_v_coalesced_prefill_kernel<<<g, 128, 0, stream>>>(
            out_latent, wuv_packed, g_raw, out_bf16, out_q, out_s, M);
    }
}

}  // namespace kimi_v5
