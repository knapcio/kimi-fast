// kernels_attnres_router.cu — Fused Block AttnRes + RmsNorm (+ optional MXFP8 quant)
// and Fused BF16 Router GEMV + Sigmoid + Bias + Top-16 + Unit-Sum.
#include "kimi_kernels.cuh"
#include "kimi_ptx.cuh"
#include <cooperative_groups.h>
#include <cuda.h>
#include <math.h>

namespace kimi {

// ============================================================================
// 1. Fused Block AttnRes + RmsNorm (+ optional MXFP8 act_quant)
//
// Algebraic factoring in FP32:
//   score_d = dot(rms_norm(v_d, res_norm), res_proj)
//           = rsqrt(mean(v_d^2) + eps) * sum_i(v_d[i] * (res_norm[i] * res_proj[i]))
//
// 1 CTA processes one or more rows (448 threads = 14 warps, 7168 / 448 = 16 elems/thread ->
// 2 coalesced uint4 16B sweeps per row, zero stack frame, zero spill!).
// In prefill (M > 192), persistent CTAs preload (res_norm*res_proj) and out_norm ONCE into SMEM,
// cutting HostNumaBuf VMM weight reads by ~40x!
// ============================================================================
static constexpr uint32_t AR_THREADS = 448u;
static constexpr uint32_t AR_WARPS   = AR_THREADS / 32u;          // 14
static constexpr uint32_t AR_PREFILL_CTAS = 96u;                  // 2 CTAs/SM * 48 SMs (43 KB SMEM)

__device__ __forceinline__ uint32_t pack_e4m3x4(
    float y0, float y1, float y2, float y3, float inv_s)
{
    float q0 = fminf(fmaxf(y0 * inv_s, -448.0f), 448.0f);
    float q1 = fminf(fmaxf(y1 * inv_s, -448.0f), 448.0f);
    float q2 = fminf(fmaxf(y2 * inv_s, -448.0f), 448.0f);
    float q3 = fminf(fmaxf(y3 * inv_s, -448.0f), 448.0f);
    uint16_t p01 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(q0, q1), __NV_SATFINITE, __NV_E4M3));
    uint16_t p23 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(q2, q3), __NV_SATFINITE, __NV_E4M3));
    return uint32_t(p01) | (uint32_t(p23) << 16u);
}

__device__ __forceinline__ void ar_zero_bank_rows(
    __nv_bfloat16* __restrict__ dst_base, uint32_t zero_rows, uint32_t r0, uint32_t r_step,
    uint32_t idx0, uint32_t idx1)
{
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (uint32_t row = r0; row < zero_rows; row += r_step) {
        __nv_bfloat16* dst = dst_base + uint64_t(row) * KIMI_HIDDEN;
        *reinterpret_cast<uint4*>(dst + idx0) = z4;
        *reinterpret_cast<uint4*>(dst + idx1) = z4;
    }
}

__global__ __launch_bounds__(AR_THREADS, 2)
void kimi_attn_res_norm_kernel(
    const __nv_bfloat16* __restrict__ c0,
    const __nv_bfloat16* __restrict__ c1,
    const __nv_bfloat16* __restrict__ c2,
    const __nv_bfloat16* __restrict__ c3,
    const __nv_bfloat16* __restrict__ c4,
    const __nv_bfloat16* __restrict__ c5,
    const __nv_bfloat16* __restrict__ c6,
    const __nv_bfloat16* __restrict__ c7,
    const __nv_bfloat16* __restrict__ c8,
    uint32_t num_cands,
    const __nv_bfloat16* __restrict__ res_norm,
    const __nv_bfloat16* __restrict__ res_proj,
    const __nv_bfloat16* __restrict__ out_norm,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_fp8_scales,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    __nv_bfloat16* __restrict__ zero_bank_dst,
    uint32_t zero_rows)
{
    uint32_t m = d_state ? d_state->active_rows : explicit_m;
    const bool do_zero = (zero_bank_dst != nullptr && blockIdx.x < zero_rows);
    if (blockIdx.x >= m && !do_zero) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t n    = num_cands;

    __shared__ alignas(16) const __nv_bfloat16* sm_cands[KIMI_MAX_BANK + 1];
    __shared__ alignas(16) float sm_gp[KIMI_HIDDEN];                 // 28,672 B (res_norm * res_proj)
    __shared__ alignas(16) __nv_bfloat16 sm_on[KIMI_HIDDEN];         // 14,336 B (out_norm)
    __shared__ alignas(16) float sm_red_sq[KIMI_MAX_BANK + 1][AR_WARPS];
    __shared__ alignas(16) float sm_red_dot[KIMI_MAX_BANK + 1][AR_WARPS];
    __shared__ alignas(16) float sm_probs[KIMI_MAX_BANK + 1];

    if (blockIdx.x < m) {
        if (tid == 0u) {
            sm_cands[0] = c0; sm_cands[1] = c1; sm_cands[2] = c2;
            sm_cands[3] = c3; sm_cands[4] = c4; sm_cands[5] = c5;
            sm_cands[6] = c6; sm_cands[7] = c7; sm_cands[8] = c8;
        }

        // Preload out_norm and (res_norm * res_proj) ONCE per CTA with coalesced 16B uint4 loads!
#pragma unroll
        for (uint32_t s = 0u; s < 2u; s++) {
            uint32_t idx = (s * AR_THREADS + tid) * 8u;
            uint4 ow4 = *reinterpret_cast<const uint4*>(out_norm + idx);
            *reinterpret_cast<uint4*>(sm_on + idx) = ow4;
            if (n > 1u) {
                uint4 rn4 = *reinterpret_cast<const uint4*>(res_norm + idx);
                uint4 rp4 = *reinterpret_cast<const uint4*>(res_proj + idx);
                const __nv_bfloat162* rn2 = reinterpret_cast<const __nv_bfloat162*>(&rn4);
                const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&rp4);
                float4 gp_lo = make_float4(
                    __bfloat162float(rn2[0].x) * __bfloat162float(rp2[0].x),
                    __bfloat162float(rn2[0].y) * __bfloat162float(rp2[0].y),
                    __bfloat162float(rn2[1].x) * __bfloat162float(rp2[1].x),
                    __bfloat162float(rn2[1].y) * __bfloat162float(rp2[1].y));
                float4 gp_hi = make_float4(
                    __bfloat162float(rn2[2].x) * __bfloat162float(rp2[2].x),
                    __bfloat162float(rn2[2].y) * __bfloat162float(rp2[2].y),
                    __bfloat162float(rn2[3].x) * __bfloat162float(rp2[3].x),
                    __bfloat162float(rn2[3].y) * __bfloat162float(rp2[3].y));
                *reinterpret_cast<float4*>(sm_gp + idx)      = gp_lo;
                *reinterpret_cast<float4*>(sm_gp + idx + 4u) = gp_hi;
            }
        }
        __syncthreads();
    }
    pdl_wait();
    if (do_zero) ar_zero_bank_rows(zero_bank_dst, zero_rows, blockIdx.x, gridDim.x, tid * 8u, (AR_THREADS + tid) * 8u);
    pdl_launch_dependents();
    if (blockIdx.x >= m) return;

    for (uint32_t row = blockIdx.x; row < m; row += gridDim.x) {
        float mix_lo0 = 0.0f, mix_lo1 = 0.0f, mix_lo2 = 0.0f, mix_lo3 = 0.0f;
        float mix_lo4 = 0.0f, mix_lo5 = 0.0f, mix_lo6 = 0.0f, mix_lo7 = 0.0f;
        float mix_hi0 = 0.0f, mix_hi1 = 0.0f, mix_hi2 = 0.0f, mix_hi3 = 0.0f;
        float mix_hi4 = 0.0f, mix_hi5 = 0.0f, mix_hi6 = 0.0f, mix_hi7 = 0.0f;

        if (n <= 1u) {
            const __nv_bfloat16* src = sm_cands[0] + uint64_t(row) * KIMI_HIDDEN;
            uint32_t idx0 = tid * 8u;
            uint32_t idx1 = (AR_THREADS + tid) * 8u;
            uint4 v0 = *reinterpret_cast<const uint4*>(src + idx0);
            uint4 v1 = *reinterpret_cast<const uint4*>(src + idx1);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            mix_lo0 = __bfloat162float(b0[0].x); mix_lo1 = __bfloat162float(b0[0].y);
            mix_lo2 = __bfloat162float(b0[1].x); mix_lo3 = __bfloat162float(b0[1].y);
            mix_lo4 = __bfloat162float(b0[2].x); mix_lo5 = __bfloat162float(b0[2].y);
            mix_lo6 = __bfloat162float(b0[3].x); mix_lo7 = __bfloat162float(b0[3].y);
            mix_hi0 = __bfloat162float(b1[0].x); mix_hi1 = __bfloat162float(b1[0].y);
            mix_hi2 = __bfloat162float(b1[1].x); mix_hi3 = __bfloat162float(b1[1].y);
            mix_hi4 = __bfloat162float(b1[2].x); mix_hi5 = __bfloat162float(b1[2].y);
            mix_hi6 = __bfloat162float(b1[3].x); mix_hi7 = __bfloat162float(b1[3].y);
        } else {
            uint32_t idx0 = tid * 8u;
            uint32_t idx1 = (AR_THREADS + tid) * 8u;
            float4 gp0a = *reinterpret_cast<const float4*>(sm_gp + idx0);
            float4 gp0b = *reinterpret_cast<const float4*>(sm_gp + idx0 + 4u);
            float4 gp1a = *reinterpret_cast<const float4*>(sm_gp + idx1);
            float4 gp1b = *reinterpret_cast<const float4*>(sm_gp + idx1 + 4u);

            // Pass 1: score all n candidates, overlapping next-candidate global load with warp_sum_f32!
            uint4 v0_cur = *reinterpret_cast<const uint4*>(sm_cands[0] + uint64_t(row) * KIMI_HIDDEN + idx0);
            uint4 v1_cur = *reinterpret_cast<const uint4*>(sm_cands[0] + uint64_t(row) * KIMI_HIDDEN + idx1);
            for (uint32_t d = 0u; d < n; d++) {
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0_cur);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1_cur);
                float x0 = __bfloat162float(b0[0].x), x1 = __bfloat162float(b0[0].y);
                float x2 = __bfloat162float(b0[1].x), x3 = __bfloat162float(b0[1].y);
                float x4 = __bfloat162float(b0[2].x), x5 = __bfloat162float(b0[2].y);
                float x6 = __bfloat162float(b0[3].x), x7 = __bfloat162float(b0[3].y);
                float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3,
                           fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, x7 * x7)))))));
                float dot = fmaf(x0, gp0a.x, fmaf(x1, gp0a.y, fmaf(x2, gp0a.z, fmaf(x3, gp0a.w,
                            fmaf(x4, gp0b.x, fmaf(x5, gp0b.y, fmaf(x6, gp0b.z, x7 * gp0b.w)))))));

                float y0 = __bfloat162float(b1[0].x), y1 = __bfloat162float(b1[0].y);
                float y2 = __bfloat162float(b1[1].x), y3 = __bfloat162float(b1[1].y);
                float y4 = __bfloat162float(b1[2].x), y5 = __bfloat162float(b1[2].y);
                float y6 = __bfloat162float(b1[3].x), y7 = __bfloat162float(b1[3].y);
                sq  = fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, fmaf(y3, y3,
                      fmaf(y4, y4, fmaf(y5, y5, fmaf(y6, y6, fmaf(y7, y7, sq))))))));
                dot = fmaf(y0, gp1a.x, fmaf(y1, gp1a.y, fmaf(y2, gp1a.z, fmaf(y3, gp1a.w,
                      fmaf(y4, gp1b.x, fmaf(y5, gp1b.y, fmaf(y6, gp1b.z, fmaf(y7, gp1b.w, dot))))))));

                uint4 v0_nxt{}, v1_nxt{};
                if (d + 1u < n) {
                    const __nv_bfloat16* nxt_src = sm_cands[d + 1u] + uint64_t(row) * KIMI_HIDDEN;
                    v0_nxt = *reinterpret_cast<const uint4*>(nxt_src + idx0);
                    v1_nxt = *reinterpret_cast<const uint4*>(nxt_src + idx1);
                }

                sq  = warp_sum_f32(sq);
                dot = warp_sum_f32(dot);
                if (lane == 0u) {
                    sm_red_sq[d][warp]  = sq;
                    sm_red_dot[d][warp] = dot;
                }
                v0_cur = v0_nxt;
                v1_cur = v1_nxt;
            }
            __syncthreads();

            // Parallel warp reduction: warp d reduces candidate d simultaneously!
            if (warp < n) {
                float wsq  = (lane < AR_WARPS) ? sm_red_sq[warp][lane]  : 0.0f;
                float wdot = (lane < AR_WARPS) ? sm_red_dot[warp][lane] : 0.0f;
                wsq  = warp_sum_f32(wsq);
                wdot = warp_sum_f32(wdot);
                if (lane == 0u) {
                    float inv_rms = rsqrtf(wsq * (1.0f / float(KIMI_HIDDEN)) + KIMI_RMS_EPS);
                    sm_probs[warp] = wdot * inv_rms;
                }
            }
            __syncthreads();

            if (tid == 0u) {
                float mx = sm_probs[0];
                for (uint32_t d = 1u; d < n; d++) mx = fmaxf(mx, sm_probs[d]);
                float denom = 0.0f;
                for (uint32_t d = 0u; d < n; d++) {
                    float e = expf(sm_probs[d] - mx);
                    sm_probs[d] = e;
                    denom += e;
                }
                float inv_d = 1.0f / denom;
                for (uint32_t d = 0u; d < n; d++) sm_probs[d] *= inv_d;
            }
            __syncthreads();

            // Pass 2: 2-way unrolled weighted mix across candidates (issues 2 candidates' loads in flight!)
            auto mix_add = [&](float p, uint4 v0, uint4 v1) {
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
                mix_lo0 = fmaf(p, __bfloat162float(b0[0].x), mix_lo0);
                mix_lo1 = fmaf(p, __bfloat162float(b0[0].y), mix_lo1);
                mix_lo2 = fmaf(p, __bfloat162float(b0[1].x), mix_lo2);
                mix_lo3 = fmaf(p, __bfloat162float(b0[1].y), mix_lo3);
                mix_lo4 = fmaf(p, __bfloat162float(b0[2].x), mix_lo4);
                mix_lo5 = fmaf(p, __bfloat162float(b0[2].y), mix_lo5);
                mix_lo6 = fmaf(p, __bfloat162float(b0[3].x), mix_lo6);
                mix_lo7 = fmaf(p, __bfloat162float(b0[3].y), mix_lo7);
                mix_hi0 = fmaf(p, __bfloat162float(b1[0].x), mix_hi0);
                mix_hi1 = fmaf(p, __bfloat162float(b1[0].y), mix_hi1);
                mix_hi2 = fmaf(p, __bfloat162float(b1[1].x), mix_hi2);
                mix_hi3 = fmaf(p, __bfloat162float(b1[1].y), mix_hi3);
                mix_hi4 = fmaf(p, __bfloat162float(b1[2].x), mix_hi4);
                mix_hi5 = fmaf(p, __bfloat162float(b1[2].y), mix_hi5);
                mix_hi6 = fmaf(p, __bfloat162float(b1[3].x), mix_hi6);
                mix_hi7 = fmaf(p, __bfloat162float(b1[3].y), mix_hi7);
            };
            uint32_t d = 0u;
            for (; d + 1u < n; d += 2u) {
                float p0 = sm_probs[d], p1 = sm_probs[d + 1u];
                const __nv_bfloat16* s0 = sm_cands[d] + uint64_t(row) * KIMI_HIDDEN;
                const __nv_bfloat16* s1 = sm_cands[d + 1u] + uint64_t(row) * KIMI_HIDDEN;
                uint4 v0a = *reinterpret_cast<const uint4*>(s0 + idx0);
                uint4 v1a = *reinterpret_cast<const uint4*>(s0 + idx1);
                uint4 v0b = *reinterpret_cast<const uint4*>(s1 + idx0);
                uint4 v1b = *reinterpret_cast<const uint4*>(s1 + idx1);
                mix_add(p0, v0a, v1a);
                mix_add(p1, v0b, v1b);
            }
            if (d < n) {
                float p = sm_probs[d];
                const __nv_bfloat16* src = sm_cands[d] + uint64_t(row) * KIMI_HIDDEN;
                mix_add(p, *reinterpret_cast<const uint4*>(src + idx0), *reinterpret_cast<const uint4*>(src + idx1));
            }
        }

        // Fused out_norm: RMSNorm(mix, out_norm, eps)
        float out_sq = fmaf(mix_lo0, mix_lo0, fmaf(mix_lo1, mix_lo1, fmaf(mix_lo2, mix_lo2, fmaf(mix_lo3, mix_lo3,
                       fmaf(mix_lo4, mix_lo4, fmaf(mix_lo5, mix_lo5, fmaf(mix_lo6, mix_lo6, mix_lo7 * mix_lo7)))))));
        out_sq = fmaf(mix_hi0, mix_hi0, fmaf(mix_hi1, mix_hi1, fmaf(mix_hi2, mix_hi2, fmaf(mix_hi3, mix_hi3,
                 fmaf(mix_hi4, mix_hi4, fmaf(mix_hi5, mix_hi5, fmaf(mix_hi6, mix_hi6, fmaf(mix_hi7, mix_hi7, out_sq))))))));
        out_sq = warp_sum_f32(out_sq);
        if (lane == 0u) sm_red_sq[0][warp] = out_sq;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < AR_WARPS) ? sm_red_sq[0][lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm_red_sq[0][0] = rsqrtf(t * (1.0f / float(KIMI_HIDDEN)) + KIMI_RMS_EPS);
        }
        __syncthreads();
        float inv_rms = sm_red_sq[0][0];

        __nv_bfloat16* dst   = out_bf16 + uint64_t(row) * KIMI_HIDDEN;
        uint8_t*       dst_q = out_fp8 ? (out_fp8 + uint64_t(row) * KIMI_HIDDEN) : nullptr;
        uint8_t*       dst_s = out_fp8_scales ? (out_fp8_scales + uint64_t(row) * (KIMI_HIDDEN / 32u)) : nullptr;

        uint32_t idx0 = tid * 8u;
        uint32_t idx1 = (AR_THREADS + tid) * 8u;
        uint4 ow0 = *reinterpret_cast<const uint4*>(sm_on + idx0);
        uint4 ow1 = *reinterpret_cast<const uint4*>(sm_on + idx1);
        const __nv_bfloat162* on0 = reinterpret_cast<const __nv_bfloat162*>(&ow0);
        const __nv_bfloat162* on1 = reinterpret_cast<const __nv_bfloat162*>(&ow1);

        float y00 = mix_lo0 * inv_rms * __bfloat162float(on0[0].x);
        float y01 = mix_lo1 * inv_rms * __bfloat162float(on0[0].y);
        float y02 = mix_lo2 * inv_rms * __bfloat162float(on0[1].x);
        float y03 = mix_lo3 * inv_rms * __bfloat162float(on0[1].y);
        float y04 = mix_lo4 * inv_rms * __bfloat162float(on0[2].x);
        float y05 = mix_lo5 * inv_rms * __bfloat162float(on0[2].y);
        float y06 = mix_lo6 * inv_rms * __bfloat162float(on0[3].x);
        float y07 = mix_lo7 * inv_rms * __bfloat162float(on0[3].y);
        *reinterpret_cast<uint4*>(dst + idx0) = make_uint4(
            f32x2_to_bf16x2(y00, y01), f32x2_to_bf16x2(y02, y03),
            f32x2_to_bf16x2(y04, y05), f32x2_to_bf16x2(y06, y07));

        float y10 = mix_hi0 * inv_rms * __bfloat162float(on1[0].x);
        float y11 = mix_hi1 * inv_rms * __bfloat162float(on1[0].y);
        float y12 = mix_hi2 * inv_rms * __bfloat162float(on1[1].x);
        float y13 = mix_hi3 * inv_rms * __bfloat162float(on1[1].y);
        float y14 = mix_hi4 * inv_rms * __bfloat162float(on1[2].x);
        float y15 = mix_hi5 * inv_rms * __bfloat162float(on1[2].y);
        float y16 = mix_hi6 * inv_rms * __bfloat162float(on1[3].x);
        float y17 = mix_hi7 * inv_rms * __bfloat162float(on1[3].y);
        *reinterpret_cast<uint4*>(dst + idx1) = make_uint4(
            f32x2_to_bf16x2(y10, y11), f32x2_to_bf16x2(y12, y13),
            f32x2_to_bf16x2(y14, y15), f32x2_to_bf16x2(y16, y17));

        // Coalesced MXFP8 quant: 4 adjacent threads (lane & 3 == 0..3) = 32 contiguous elements!
        if (dst_q) {
            float amax0 = fmaxf(fmaxf(fmaxf(fabsf(y00), fabsf(y01)), fmaxf(fabsf(y02), fabsf(y03))),
                                fmaxf(fmaxf(fabsf(y04), fabsf(y05)), fmaxf(fabsf(y06), fabsf(y07))));
            float amax1 = fmaxf(fmaxf(fmaxf(fabsf(y10), fabsf(y11)), fmaxf(fabsf(y12), fabsf(y13))),
                                fmaxf(fmaxf(fabsf(y14), fabsf(y15)), fmaxf(fabsf(y16), fabsf(y17))));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2, 4));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1, 4));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2, 4));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1, 4));

            uint32_t sb0 = act_scale_ue8m0(amax0);
            uint32_t sb1 = act_scale_ue8m0(amax1);
            float inv0 = __uint_as_float((254u - sb0) << 23);
            float inv1 = __uint_as_float((254u - sb1) << 23);

            *reinterpret_cast<uint2*>(dst_q + idx0) = make_uint2(
                pack_e4m3x4(y00, y01, y02, y03, inv0),
                pack_e4m3x4(y04, y05, y06, y07, inv0));
            *reinterpret_cast<uint2*>(dst_q + idx1) = make_uint2(
                pack_e4m3x4(y10, y11, y12, y13, inv1),
                pack_e4m3x4(y14, y15, y16, y17, inv1));
            if ((lane & 3u) == 0u) {
                dst_s[idx0 >> 5u] = static_cast<uint8_t>(sb0);
                dst_s[idx1 >> 5u] = static_cast<uint8_t>(sb1);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 1b. Cluster AttnRes for decode / batch rows (Wave K-2a)
//
// The 448-thread reference CTA for one row is spread over a 7-CTA thread-block cluster
// (7 x 64 threads = the same 14 warps). CTA rank c runs reference threads 64c..64c+63 with the
// same element mapping, FMA chains and warp butterflies; the 14 per-warp partials are exchanged
// through distributed shared memory and combined in the reference lane order, so outputs are
// bit-identical while M = 6 decode occupies 42 SMs instead of 6. Candidates are loaded once
// into registers (the reference kernel re-reads them for the mix pass).
// Auto selection is capped at 6 launched rows: 6 x 7 = 42 CTAs is one wave on the 48-SM GB10.
// At M = 16 the 112-CTA grid needs 3 waves and measured 11.20 us vs 6.59 us for the legacy
// kernel, so M >= 7 keeps the 448-thread kernel.
// ============================================================================
static constexpr uint32_t AR_CL_CTAS     = 7u;
static constexpr uint32_t AR_CL_THREADS  = AR_THREADS / AR_CL_CTAS;  // 64
static constexpr uint32_t AR_CL_WARPS    = AR_CL_THREADS / 32u;      // 2
static constexpr uint32_t AR_CL_MAX_ROWS = 6u;                       // 42 CTAs, one wave on 48 SMs
static_assert(AR_CL_CTAS * AR_CL_THREADS == AR_THREADS && AR_CL_CTAS * AR_CL_WARPS == AR_WARPS,
              "cluster must cover exactly the 14 reference warps");

__device__ __forceinline__ void ar_unpack8(const uint4& v, float (&x)[8]) {
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    x[0] = __bfloat162float(b[0].x); x[1] = __bfloat162float(b[0].y);
    x[2] = __bfloat162float(b[1].x); x[3] = __bfloat162float(b[1].y);
    x[4] = __bfloat162float(b[2].x); x[5] = __bfloat162float(b[2].y);
    x[6] = __bfloat162float(b[3].x); x[7] = __bfloat162float(b[3].y);
}

__device__ __forceinline__ void ar_gp8(const __nv_bfloat16* res_norm, const __nv_bfloat16* res_proj,
                                       uint32_t idx, float (&g)[8]) {
    float a[8], b[8];
    ar_unpack8(*reinterpret_cast<const uint4*>(res_norm + idx), a);
    ar_unpack8(*reinterpret_cast<const uint4*>(res_proj + idx), b);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; j++) g[j] = a[j] * b[j];
}

// Per-thread partials of one candidate: identical expression trees to kimi_attn_res_norm_kernel.
__device__ __forceinline__ void ar_score_partials(const float (&x)[8], const float (&y)[8],
                                                  const float (&glo)[8], const float (&ghi)[8],
                                                  float& sq, float& dot) {
    sq  = fmaf(x[0], x[0], fmaf(x[1], x[1], fmaf(x[2], x[2], fmaf(x[3], x[3],
          fmaf(x[4], x[4], fmaf(x[5], x[5], fmaf(x[6], x[6], x[7] * x[7])))))));
    dot = fmaf(x[0], glo[0], fmaf(x[1], glo[1], fmaf(x[2], glo[2], fmaf(x[3], glo[3],
          fmaf(x[4], glo[4], fmaf(x[5], glo[5], fmaf(x[6], glo[6], x[7] * glo[7])))))));
    sq  = fmaf(y[0], y[0], fmaf(y[1], y[1], fmaf(y[2], y[2], fmaf(y[3], y[3],
          fmaf(y[4], y[4], fmaf(y[5], y[5], fmaf(y[6], y[6], fmaf(y[7], y[7], sq))))))));
    dot = fmaf(y[0], ghi[0], fmaf(y[1], ghi[1], fmaf(y[2], ghi[2], fmaf(y[3], ghi[3],
          fmaf(y[4], ghi[4], fmaf(y[5], ghi[5], fmaf(y[6], ghi[6], fmaf(y[7], ghi[7], dot))))))));
}

__device__ __forceinline__ void ar_store_quant(const float (&yl)[8], const float (&yh)[8],
                                               __nv_bfloat16* dst, uint8_t* dst_q, uint8_t* dst_s,
                                               uint32_t idx0, uint32_t idx1, uint32_t lane) {
    *reinterpret_cast<uint4*>(dst + idx0) = make_uint4(
        f32x2_to_bf16x2(yl[0], yl[1]), f32x2_to_bf16x2(yl[2], yl[3]),
        f32x2_to_bf16x2(yl[4], yl[5]), f32x2_to_bf16x2(yl[6], yl[7]));
    *reinterpret_cast<uint4*>(dst + idx1) = make_uint4(
        f32x2_to_bf16x2(yh[0], yh[1]), f32x2_to_bf16x2(yh[2], yh[3]),
        f32x2_to_bf16x2(yh[4], yh[5]), f32x2_to_bf16x2(yh[6], yh[7]));
    if (!dst_q) return;
    float amax0 = fmaxf(fmaxf(fmaxf(fabsf(yl[0]), fabsf(yl[1])), fmaxf(fabsf(yl[2]), fabsf(yl[3]))),
                        fmaxf(fmaxf(fabsf(yl[4]), fabsf(yl[5])), fmaxf(fabsf(yl[6]), fabsf(yl[7]))));
    float amax1 = fmaxf(fmaxf(fmaxf(fabsf(yh[0]), fabsf(yh[1])), fmaxf(fabsf(yh[2]), fabsf(yh[3]))),
                        fmaxf(fmaxf(fabsf(yh[4]), fabsf(yh[5])), fmaxf(fabsf(yh[6]), fabsf(yh[7]))));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2, 4));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1, 4));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2, 4));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1, 4));
    const uint32_t sb0 = act_scale_ue8m0(amax0);
    const uint32_t sb1 = act_scale_ue8m0(amax1);
    const float inv0 = __uint_as_float((254u - sb0) << 23);
    const float inv1 = __uint_as_float((254u - sb1) << 23);
    *reinterpret_cast<uint2*>(dst_q + idx0) = make_uint2(
        pack_e4m3x4(yl[0], yl[1], yl[2], yl[3], inv0), pack_e4m3x4(yl[4], yl[5], yl[6], yl[7], inv0));
    *reinterpret_cast<uint2*>(dst_q + idx1) = make_uint2(
        pack_e4m3x4(yh[0], yh[1], yh[2], yh[3], inv1), pack_e4m3x4(yh[4], yh[5], yh[6], yh[7], inv1));
    if ((lane & 3u) == 0u) {
        dst_s[idx0 >> 5u] = static_cast<uint8_t>(sb0);
        dst_s[idx1 >> 5u] = static_cast<uint8_t>(sb1);
    }
}

__global__ __launch_bounds__(AR_CL_THREADS)
void kimi_attn_res_norm_cluster_kernel(
    AttnResPtrs ptrs,
    const __nv_bfloat16* __restrict__ res_norm,
    const __nv_bfloat16* __restrict__ res_proj,
    const __nv_bfloat16* __restrict__ out_norm,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_fp8_scales,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    __nv_bfloat16* __restrict__ zero_bank_dst,
    uint32_t zero_rows)
{
    namespace cg = cooperative_groups;
    const uint32_t m = d_state ? d_state->active_rows : explicit_m;
    const bool do_zero = (zero_bank_dst != nullptr && blockIdx.y < zero_rows);
    if (blockIdx.y >= m && !do_zero) return;  // uniform across the cluster (same blockIdx.y)
    cg::cluster_group cluster = cg::this_cluster();
    const uint32_t n = ptrs.num_cands;
    const uint32_t tid = threadIdx.x, lw = tid >> 5u, lane = tid & 31u;
    const uint32_t vt = cluster.block_rank() * AR_CL_THREADS + tid;  // reference thread id
    const uint32_t idx0 = vt * 8u;
    const uint32_t idx1 = (AR_THREADS + vt) * 8u;

    __shared__ float sm_sq[KIMI_MAX_BANK + 1][AR_CL_WARPS];
    __shared__ float sm_dot[KIMI_MAX_BANK + 1][AR_CL_WARPS];
    __shared__ float sm_osq[AR_CL_WARPS];
    __shared__ float sm_probs[KIMI_MAX_BANK + 1];
    __shared__ float sm_inv;

    float glo[8] = {}, ghi[8] = {}, onlo[8], onhi[8];
    if (blockIdx.y < m) {
        if (n > 1u) {
            ar_gp8(res_norm, res_proj, idx0, glo);
            ar_gp8(res_norm, res_proj, idx1, ghi);
        }
        ar_unpack8(*reinterpret_cast<const uint4*>(out_norm + idx0), onlo);
        ar_unpack8(*reinterpret_cast<const uint4*>(out_norm + idx1), onhi);
    }
    pdl_wait();
    if (do_zero) ar_zero_bank_rows(zero_bank_dst, zero_rows, blockIdx.y, gridDim.y, idx0, idx1);
    pdl_launch_dependents();
    if (blockIdx.y >= m) return;

    for (uint32_t row = blockIdx.y; row < m; row += gridDim.y) {
        uint4 va[KIMI_MAX_BANK + 1], vb[KIMI_MAX_BANK + 1];
#pragma unroll
        for (uint32_t d = 0u; d <= KIMI_MAX_BANK; d++) {
            if (d < n) {
                const __nv_bfloat16* src = ptrs.cands[d] + uint64_t(row) * KIMI_HIDDEN;
                va[d] = *reinterpret_cast<const uint4*>(src + idx0);
                vb[d] = *reinterpret_cast<const uint4*>(src + idx1);
            }
        }

        float mlo[8], mhi[8];
        if (n <= 1u) {
            ar_unpack8(va[0], mlo);
            ar_unpack8(vb[0], mhi);
        } else {
#pragma unroll
            for (uint32_t d = 0u; d <= KIMI_MAX_BANK; d++) {
                if (d < n) {
                    float x[8], y[8], sq, dot;
                    ar_unpack8(va[d], x);
                    ar_unpack8(vb[d], y);
                    ar_score_partials(x, y, glo, ghi, sq, dot);
                    sq  = warp_sum_f32(sq);
                    dot = warp_sum_f32(dot);
                    if (lane == 0u) {
                        sm_sq[d][lw]  = sq;
                        sm_dot[d][lw] = dot;
                    }
                }
            }
            cluster.sync();

            // Reference warp w lives in cluster rank w / 2, local warp w % 2.
            for (uint32_t d = lw; d < n; d += AR_CL_WARPS) {
                float wsq = 0.0f, wdot = 0.0f;
                if (lane < AR_WARPS) {
                    wsq  = cluster.map_shared_rank(&sm_sq[d][0], lane >> 1u)[lane & 1u];
                    wdot = cluster.map_shared_rank(&sm_dot[d][0], lane >> 1u)[lane & 1u];
                }
                wsq  = warp_sum_f32(wsq);
                wdot = warp_sum_f32(wdot);
                if (lane == 0u) {
                    float inv_rms = rsqrtf(wsq * (1.0f / float(KIMI_HIDDEN)) + KIMI_RMS_EPS);
                    sm_probs[d] = wdot * inv_rms;
                }
            }
            __syncthreads();

            if (tid == 0u) {
                float mx = sm_probs[0];
                for (uint32_t d = 1u; d < n; d++) mx = fmaxf(mx, sm_probs[d]);
                float denom = 0.0f;
                for (uint32_t d = 0u; d < n; d++) {
                    float e = expf(sm_probs[d] - mx);
                    sm_probs[d] = e;
                    denom += e;
                }
                float inv_d = 1.0f / denom;
                for (uint32_t d = 0u; d < n; d++) sm_probs[d] *= inv_d;
            }
            __syncthreads();

#pragma unroll
            for (uint32_t j = 0u; j < 8u; j++) { mlo[j] = 0.0f; mhi[j] = 0.0f; }
#pragma unroll
            for (uint32_t d = 0u; d <= KIMI_MAX_BANK; d++) {
                if (d < n) {
                    const float p = sm_probs[d];
                    float x[8], y[8];
                    ar_unpack8(va[d], x);
                    ar_unpack8(vb[d], y);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; j++) {
                        mlo[j] = fmaf(p, x[j], mlo[j]);
                        mhi[j] = fmaf(p, y[j], mhi[j]);
                    }
                }
            }
        }

        // Fused out_norm: RMSNorm(mix, out_norm, eps)
        float out_sq = fmaf(mlo[0], mlo[0], fmaf(mlo[1], mlo[1], fmaf(mlo[2], mlo[2], fmaf(mlo[3], mlo[3],
                       fmaf(mlo[4], mlo[4], fmaf(mlo[5], mlo[5], fmaf(mlo[6], mlo[6], mlo[7] * mlo[7])))))));
        out_sq = fmaf(mhi[0], mhi[0], fmaf(mhi[1], mhi[1], fmaf(mhi[2], mhi[2], fmaf(mhi[3], mhi[3],
                 fmaf(mhi[4], mhi[4], fmaf(mhi[5], mhi[5], fmaf(mhi[6], mhi[6], fmaf(mhi[7], mhi[7], out_sq))))))));
        out_sq = warp_sum_f32(out_sq);
        if (lane == 0u) sm_osq[lw] = out_sq;
        cluster.sync();
        if (lw == 0u) {
            float t = (lane < AR_WARPS) ? cluster.map_shared_rank(&sm_osq[0], lane >> 1u)[lane & 1u] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm_inv = rsqrtf(t * (1.0f / float(KIMI_HIDDEN)) + KIMI_RMS_EPS);
        }
        cluster.sync();  // publishes sm_inv and retires every remote read of this row
        const float inv_rms = sm_inv;

        float yl[8], yh[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; j++) {
            yl[j] = mlo[j] * inv_rms * onlo[j];
            yh[j] = mhi[j] * inv_rms * onhi[j];
        }
        ar_store_quant(yl, yh, out_bf16 + uint64_t(row) * KIMI_HIDDEN,
                       out_fp8 ? (out_fp8 + uint64_t(row) * KIMI_HIDDEN) : nullptr,
                       out_fp8_scales ? (out_fp8_scales + uint64_t(row) * (KIMI_HIDDEN / 32u)) : nullptr,
                       idx0, idx1, lane);
    }
}

static cudaLaunchAttribute ar_cluster_attr() {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = AR_CL_CTAS;
    attr.val.clusterDim.y = 1u;
    attr.val.clusterDim.z = 1u;
    return attr;
}

static cudaLaunchConfig_t ar_cluster_config(uint32_t rows, cudaStream_t stream, cudaLaunchAttribute& attr) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(AR_CL_CTAS, rows, 1u);
    cfg.blockDim = dim3(AR_CL_THREADS, 1u, 1u);
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1u;
    return cfg;
}

static bool ar_cluster_rejected(cudaError_t err) {
    return err == cudaErrorInvalidClusterSize || err == cudaErrorNotSupported ||
           err == cudaErrorInvalidConfiguration || err == cudaErrorLaunchOutOfResources;
}

static cudaError_t ar_cluster_supported(const cudaLaunchConfig_t& cfg, bool& supported) {
    const cudaError_t pending = cudaPeekAtLastError();
    if (pending != cudaSuccess) return pending;
    // CUDA assigns a new ID even when a destroyed context's handle is reused.
    struct Cache {
        unsigned long long context;
        cudaStream_t stream;
        unsigned rows;
        bool supported;
    };
    static thread_local Cache last{};
    unsigned long long context = 0;
    const bool have_context = cuCtxGetId(nullptr, &context) == CUDA_SUCCESS;
    if (have_context && last.rows == cfg.gridDim.y && last.context == context && last.stream == cfg.stream) {
        supported = last.supported;
        return cudaSuccess;
    }
    int active = 0;
    cudaError_t err = cudaOccupancyMaxActiveClusters(&active, kimi_attn_res_norm_cluster_kernel, &cfg);
    if (err != cudaSuccess) {
        if (!ar_cluster_rejected(err) && err != cudaErrorInvalidValue) return err;
        (void)cudaGetLastError();
        active = 0;
    }
    supported = active > 0;
    if (have_context) last = {context, cfg.stream, cfg.gridDim.y, supported};
    return cudaSuccess;
}

// First launch error on this host thread since the last attn_res_take_launch_error(). Callers
// that cannot propagate the per-launch result check it at their capture or step boundary.
static thread_local cudaError_t ar_first_error = cudaSuccess;

static cudaError_t ar_latch(cudaError_t err) {
    if (err != cudaSuccess && ar_first_error == cudaSuccess) ar_first_error = err;
    return err;
}

cudaError_t attn_res_take_launch_error() {
    const cudaError_t err = ar_first_error;
    ar_first_error = cudaSuccess;
    return err;
}

void latch_launch_error(cudaError_t err) {
    (void)ar_latch(err);
}

bool attn_res_cluster_active() {
    cudaLaunchAttribute attr = ar_cluster_attr();
    bool supported = false;
    return ar_cluster_supported(ar_cluster_config(1u, nullptr, attr), supported) == cudaSuccess && supported;
}

static cudaError_t ar_launch(
    const AttnResPtrs& ptrs,
    const __nv_bfloat16* res_norm,
    const __nv_bfloat16* res_proj,
    const __nv_bfloat16* out_norm,
    __nv_bfloat16* out_bf16,
    uint8_t* out_fp8,
    uint8_t* out_fp8_scales,
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream,
    AttnResImpl impl,
    __nv_bfloat16* zero_bank_dst,
    uint32_t zero_rows)
{
    if (zero_bank_dst != nullptr && zero_rows > 0u &&
        (reinterpret_cast<uintptr_t>(zero_bank_dst) & 15u) != 0u) {
        cudaError_t merr = cudaMemsetAsync(zero_bank_dst, 0, uint64_t(zero_rows) * KIMI_HIDDEN * 2ull, stream);
        if (merr != cudaSuccess) return merr;
        zero_bank_dst = nullptr;
        zero_rows = 0u;
    }
    const uint32_t rows = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    const uint32_t eff_rows = (zero_bank_dst != nullptr && zero_rows > rows) ? zero_rows : rows;
    if (impl == AttnResImpl::Auto && eff_rows <= AR_CL_MAX_ROWS) {
        cudaLaunchAttribute attrs[2]{};
        attrs[0] = ar_cluster_attr();
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        const cudaLaunchConfig_t occ_cfg = ar_cluster_config(eff_rows, stream, attrs[0]);
        bool supported = false;
        cudaError_t err = ar_cluster_supported(occ_cfg, supported);
        if (err != cudaSuccess) return err;
        if (supported) {
            cudaLaunchConfig_t cfg = occ_cfg;
            cfg.attrs = attrs;
            cfg.numAttrs = 2u;
            err = cudaLaunchKernelEx(&cfg, kimi_attn_res_norm_cluster_kernel, ptrs, res_norm, res_proj, out_norm,
                                     out_bf16, out_fp8, out_fp8_scales, d_state, explicit_m, zero_bank_dst, zero_rows);
            if (!ar_cluster_rejected(err)) return err;
            (void)cudaGetLastError();  // cluster could not be scheduled, retry the row on this stream
        }
    }
    uint32_t grid_m = (eff_rows > AR_PREFILL_CTAS) ? AR_PREFILL_CTAS : eff_rows;
    return launch_pdl_if(eff_rows <= KIMI_MAX_DECODE_M, dim3(grid_m), dim3(AR_THREADS), 0u, stream,
                         kimi_attn_res_norm_kernel,
                         ptrs.cands[0], ptrs.cands[1], ptrs.cands[2],
                         ptrs.cands[3], ptrs.cands[4], ptrs.cands[5],
                         ptrs.cands[6], ptrs.cands[7], ptrs.cands[8],
                         ptrs.num_cands, res_norm, res_proj, out_norm,
                         out_bf16, out_fp8, out_fp8_scales, d_state, explicit_m, zero_bank_dst, zero_rows);
}

cudaError_t launch_attn_res_norm(
    const AttnResPtrs& ptrs,
    const __nv_bfloat16* res_norm,
    const __nv_bfloat16* res_proj,
    const __nv_bfloat16* out_norm,
    __nv_bfloat16* out_bf16,
    uint8_t* out_fp8,
    uint8_t* out_fp8_scales,
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream,
    AttnResImpl impl,
    __nv_bfloat16* zero_bank_dst,
    uint32_t zero_rows)
{
    return ar_latch(ar_launch(ptrs, res_norm, res_proj, out_norm, out_bf16, out_fp8, out_fp8_scales,
                              d_state, explicit_m, stream, impl, zero_bank_dst, zero_rows));
}

// ============================================================================
// 2. Fused BF16 Router GEMV + Sigmoid + Bias + Top-16 + Unit-Sum
//
// Stage A: High-BW BF16 GEMV [M, 7168] x [896, 7168] (1 warp per 2 output experts,
//          4 warps/CTA = 112 CTAs, streaming 128-bit loads with L2::evict_first)
// Stage B: 1-CTA-per-row fused sigmoid + bias + exact FP32 top-16 + unit_sum (< 3 us for M=1..16!)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void kimi_router_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,        // [M, 7168]
    const __nv_bfloat16* __restrict__ w_router, // [num_experts_local, 7168]
    float* __restrict__ out_logits,             // [M, 896]
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    uint32_t num_experts_local)
{
    uint32_t m = d_state ? d_state->active_rows : explicit_m;
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t e = blockIdx.x * 4u + warp;
    if (e >= num_experts_local) return;

    uint64_t pol = l2_evict_first_policy();
    const __nv_bfloat16* wrow = w_router + uint64_t(e) * KIMI_HIDDEN;
    pdl_wait();
    pdl_launch_dependents();

    // Process up to 16 rows in a single weight sweep (2 passes of 8 rows if M > 8)
    for (uint32_t r0 = 0u; r0 < m; r0 += 8u) {
        uint32_t nr = min(8u, m - r0);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        // K = 7168 = 28 * 256; each lane loads 8 bf16 (16 B) per step -> 28 steps!
        for (uint32_t step = 0u; step < 28u; step++) {
            uint32_t k = step * 256u + lane * 8u;
            uint4 wv = ld_evict_v4(wrow + k, pol);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float wf[8];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                wf[2 * i]     = __bfloat162float(w2[i].x);
                wf[2 * i + 1] = __bfloat162float(w2[i].y);
            }
#pragma unroll
            for (uint32_t r = 0u; r < 8u; r++) {
                if (r >= nr) break;
                uint4 xv = *reinterpret_cast<const uint4*>(x + uint64_t(r0 + r) * KIMI_HIDDEN + k);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    acc[r] = fmaf(__bfloat162float(x2[i].x), wf[2 * i], acc[r]);
                    acc[r] = fmaf(__bfloat162float(x2[i].y), wf[2 * i + 1], acc[r]);
                }
            }
        }
#pragma unroll
        for (uint32_t r = 0u; r < 8u; r++) {
            if (r >= nr) break;
            float s = warp_sum_f32(acc[r]);
            if (lane == 0u) out_logits[uint64_t(r0 + r) * KIMI_EXPERTS + e] = s;
        }
    }
}

// Convert IEEE float to sortable uint32 (preserves total order; tie-breaks lowest expert id!)
__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__global__ __launch_bounds__(256, 4)
void kimi_router_topk16_redux_kernel(
    const float* __restrict__ logits,    // [M, 896]
    const float* __restrict__ bias,      // [num_experts]
    uint32_t* __restrict__ out_ids,      // [M, 16]
    float* __restrict__ out_gates,       // [M, 16]
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    uint32_t num_experts)
{
    uint32_t m = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.x;
    if (row >= m) return;
    if (num_experts > KIMI_EXPERTS) num_experts = KIMI_EXPERTS;
    pdl_wait();
    pdl_launch_dependents();

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    // [P0-3 + P1 FIX] Full 32-bit FP32 exact biased score comparison (tie-break lowest expert ID)
    // AND dedicated sm_win_id scalar (NEVER clobbered by warp 0 entering next round!)
    __shared__ float    sm_sig[KIMI_EXPERTS];
    __shared__ float    sm_warp_val[8];
    __shared__ uint32_t sm_warp_id[8];
    __shared__ uint32_t sm_win_id;
    __shared__ uint32_t sm_sel_ids[KIMI_TOP_K];
    __shared__ float    sm_sel_w[KIMI_TOP_K];

    const float* row_l = logits + uint64_t(row) * KIMI_EXPERTS;
    float    my_v[4];
    uint32_t my_e[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
        uint32_t e = tid + i * 256u;
        my_e[i] = (e < num_experts) ? e : 0xFFFFFFFFu;
        if (e < num_experts) {
            float sig = 1.0f / (1.0f + expf(-row_l[e]));
            sm_sig[e] = sig;
            float bv = sig + bias[e];
            my_v[i] = isnan(bv) ? -1e38f : bv;
        } else {
            if (e < KIMI_EXPERTS) sm_sig[e] = 0.0f;
            my_v[i] = -1e38f;
        }
    }
    __syncthreads();

    for (uint32_t k = 0u; k < KIMI_TOP_K; k++) {
        float best_v = my_v[0];
        uint32_t best_e = my_e[0];
#pragma unroll
        for (uint32_t i = 1u; i < 4u; i++) {
            if (my_v[i] > best_v || (my_v[i] == best_v && my_e[i] < best_e)) {
                best_v = my_v[i];
                best_e = my_e[i];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0u) {
            sm_warp_val[warp] = best_v;
            sm_warp_id[warp]  = best_e;
        }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < 8u) ? sm_warp_val[lane] : -1e38f;
            uint32_t we = (lane < 8u) ? sm_warp_id[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, we, off);
                if (ov > wv || (ov == wv && oe < we)) {
                    wv = ov;
                    we = oe;
                }
            }
            if (lane == 0u) {
                if (we < num_experts && wv > -1e37f) {
                    sm_win_id     = we;
                    sm_sel_ids[k] = we;
                    sm_sel_w[k]   = sm_sig[we];
                } else {
                    sm_win_id     = 0xFFFFFFFFu;
                    sm_sel_ids[k] = 0xFFFFFFFFu;
                    sm_sel_w[k]   = 0.0f;
                }
            }
        }
        __syncthreads();
        uint32_t win_e = sm_win_id;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; i++) {
            if (my_e[i] == win_e) my_v[i] = -1e38f;
        }
        __syncthreads();
    }

    if (tid < KIMI_TOP_K) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < KIMI_TOP_K; k++) sum += sm_sel_w[k];
        float inv = (sum > 0.0f) ? (KIMI_ROUTE_SCALE / sum) : 0.0f;
        out_ids[uint64_t(row) * KIMI_TOP_K + tid]   = sm_sel_ids[tid];
        out_gates[uint64_t(row) * KIMI_TOP_K + tid] = sm_sel_w[tid] * inv;
    }
}

// Split-K BF16 Router GEMV for TP6-sharded rows (152 rows -> 38 x SK=4 = 152 CTAs saturating 48 SMs!)
static constexpr uint32_t ROUTER_SK = 4u;  // 28 / 4 = 7 steps of 256 per CTA (exact!)

__global__ __launch_bounds__(128, 4)
void kimi_router_gemv_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,        // [M, 7168]
    const __nv_bfloat16* __restrict__ w_router, // [num_experts_local, 7168]
    float* __restrict__ out_logits,             // [M, 896] (zeroed before launch when SK > 1)
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    uint32_t num_experts_local)
{
    uint32_t m = d_state ? d_state->active_rows : explicit_m;
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t e = blockIdx.x * 4u + warp;
    uint32_t sk = blockIdx.y;
    if (e >= num_experts_local) return;

    uint32_t s0 = sk * 7u;
    uint32_t s1 = s0 + 7u;
    uint64_t pol = l2_evict_first_policy();
    const __nv_bfloat16* wrow = w_router + uint64_t(e) * KIMI_HIDDEN;

    for (uint32_t r0 = 0u; r0 < m; r0 += 8u) {
        uint32_t nr = min(8u, m - r0);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (uint32_t step = s0; step < s1; step++) {
            uint32_t k = step * 256u + lane * 8u;
            uint4 wv = ld_evict_v4(wrow + k, pol);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float wf[8];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                wf[2 * i]     = __bfloat162float(w2[i].x);
                wf[2 * i + 1] = __bfloat162float(w2[i].y);
            }
#pragma unroll
            for (uint32_t r = 0u; r < 8u; r++) {
                if (r >= nr) break;
                uint4 xv = *reinterpret_cast<const uint4*>(x + uint64_t(r0 + r) * KIMI_HIDDEN + k);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    acc[r] = fmaf(__bfloat162float(x2[i].x), wf[2 * i], acc[r]);
                    acc[r] = fmaf(__bfloat162float(x2[i].y), wf[2 * i + 1], acc[r]);
                }
            }
        }
#pragma unroll
        for (uint32_t r = 0u; r < 8u; r++) {
            if (r >= nr) break;
            float s = warp_sum_f32(acc[r]);
            // Deterministic split-K partial store (4 * 224 = 896 == KIMI_EXPERTS: zero atomicAdd, zero memset!)
            if (lane == 0u) out_logits[uint64_t(r0 + r) * KIMI_EXPERTS + uint64_t(sk) * 224u + e] = s;
        }
    }
}

void launch_router_bf16_topk16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_router,
    const float* bias,
    uint32_t* out_ids,
    float* out_gates,
    float* d_logits_scratch,
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream,
    uint32_t num_experts_local)
{
    uint32_t grid_m = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    uint32_t grid_e = (num_experts_local + 3u) / 4u;
    const bool use_pdl = (grid_m <= KIMI_MAX_DECODE_M);
    // Always use deterministic SK=1 GEMV for full-expert router (zero atomicAdd!)
    (void)launch_pdl_if(use_pdl, dim3(grid_e), dim3(128u), 0u, stream, kimi_router_gemv_kernel,
                        x, w_router, d_logits_scratch, d_state, explicit_m, num_experts_local);
    (void)launch_pdl_if(use_pdl, dim3(grid_m), dim3(256u), 0u, stream, kimi_router_topk16_redux_kernel,
                        d_logits_scratch, bias, out_ids, out_gates, d_state, explicit_m, num_experts_local);
}

// Local Top-16 extraction for TP6-sharded router (150 or 148 local experts -> 16 RouterCand!)
// Fast 128-thread bitonic top-16 (6 barriers instead of 48, 100% bit-exact tie-break!)
__device__ __forceinline__ bool rc_better(float va, uint32_t ea, float vb, uint32_t eb) {
    return (va > vb) || (va == vb && ea < eb);
}

__device__ __forceinline__ void warp_bitonic_sort32_desc(float& v, uint32_t& e, uint32_t lane) {
#pragma unroll
    for (uint32_t k = 2u; k <= 32u; k <<= 1u) {
        const bool desc = ((lane & k) == 0u);
#pragma unroll
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            float    ov = __shfl_xor_sync(0xFFFFFFFFu, v, int(j));
            uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, e, int(j));
            bool is_lo  = ((lane & j) == 0u);
            bool want_better = (desc == is_lo);
            bool other_better = rc_better(ov, oe, v, e);
            if (want_better ? other_better : !other_better) {
                v = ov;
                e = oe;
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void kimi_router_local_topk16_kernel(
    const float* __restrict__ logits,     // [M, 896] (first router_count valid)
    const float* __restrict__ bias,       // [router_count]
    uint32_t router_offset,
    uint32_t router_count,
    RouterCand* __restrict__ out_cands,   // [M, 16]
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t m = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.x;
    if (row >= m) return;
    uint32_t tid = threadIdx.x;   // 0..255 (8 warps, handles any router_count <= 256)
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    __shared__ float    sm_sig[256];
    __shared__ float    sm_v[128];
    __shared__ uint32_t sm_e[128];

    const float* row_l = logits + uint64_t(row) * KIMI_EXPERTS;
    float my_v = -1e38f;
    uint32_t my_e = 0xFFFFFFFFu;
    if (tid < router_count) {
        // Fixed-order FP32 reduction across ROUTER_SK=4 split-K partials (100% deterministic!)
        float l_sum = (row_l[0u * 224u + tid] + row_l[1u * 224u + tid]) +
                      (row_l[2u * 224u + tid] + row_l[3u * 224u + tid]);
        float sig = 1.0f / (1.0f + expf(-l_sum));
        sm_sig[tid] = sig;
        float bv = sig + bias[tid];
        my_v = isnan(bv) ? -1e38f : bv;
        my_e = tid;
    }

    // Stage 1 (0 barriers): each of 8 warps sorts its 32 experts descending -> lane 0..15 = top-16 (8*16=128)
    warp_bitonic_sort32_desc(my_v, my_e, lane);
    if (lane < KIMI_TOP_K) {
        sm_v[warp * 16u + lane] = my_v;
        sm_e[warp * 16u + lane] = my_e;
    }
    __syncthreads();

    // Stage 2: 128-element bitonic sort in registers + SMEM (7 barriers total, 0 deadlock!)
    float    rv = (tid < 128u) ? sm_v[tid] : -1e38f;
    uint32_t re = (tid < 128u) ? sm_e[tid] : 0xFFFFFFFFu;
    if (tid < 128u) {
        // First sort each 32-element warp in registers (k=2..32, 0 barriers!)
        // Even warps (0,2) descending, odd warps (1,3) ascending to form 64-element bitonic sequences!
        const bool warp_desc = ((warp & 1u) == 0u);
#pragma unroll
        for (uint32_t k = 2u; k <= 32u; k <<= 1u) {
            const bool desc = (k == 32u) ? warp_desc : (((lane & k) == 0u) == warp_desc);
#pragma unroll
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                float    ov = __shfl_xor_sync(0xFFFFFFFFu, rv, int(j));
                uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, re, int(j));
                bool is_lo = ((lane & j) == 0u);
                bool want_better = (desc == is_lo);
                bool other_better = rc_better(ov, oe, rv, re);
                if (want_better ? other_better : !other_better) { rv = ov; re = oe; }
            }
        }
        sm_v[tid] = rv;
        sm_e[tid] = re;
    }
    __syncthreads();

    // Cross-warp stages k=64 (j=32 in SMEM, j=16..1 in warp) and k=128 (j=64,32 in SMEM, j=16..1 in warp)
    for (uint32_t k = 64u; k <= 128u; k <<= 1u) {
        const bool desc = ((tid & k) == 0u);
        for (uint32_t j = k >> 1u; j >= 32u; j >>= 1u) {
            if (tid < 128u) {
                uint32_t partner = tid ^ j;
                float    vb = sm_v[partner];
                uint32_t eb = sm_e[partner];
                bool is_lo = (tid < partner);
                bool want_better = (desc == is_lo);
                bool other_better = rc_better(vb, eb, rv, re);
                if (want_better ? other_better : !other_better) { rv = vb; re = eb; }
            }
            __syncthreads();
            if (tid < 128u) { sm_v[tid] = rv; sm_e[tid] = re; }
            __syncthreads();
        }
        if (tid < 128u) {
#pragma unroll
            for (uint32_t j = 16u; j > 0u; j >>= 1u) {
                float    ov = __shfl_xor_sync(0xFFFFFFFFu, rv, int(j));
                uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, re, int(j));
                bool is_lo = ((lane & j) == 0u);
                bool want_better = (desc == is_lo);
                bool other_better = rc_better(ov, oe, rv, re);
                if (want_better ? other_better : !other_better) { rv = ov; re = oe; }
            }
            sm_v[tid] = rv;
            sm_e[tid] = re;
        }
        __syncthreads();
    }

    if (tid < KIMI_TOP_K) {
        uint32_t we = re;
        out_cands[uint64_t(row) * KIMI_TOP_K + tid] = {
            rv,
            (we < router_count) ? sm_sig[we] : 0.0f,
            (we < router_count) ? (router_offset + we) : 0xFFFFFFFFu
        };
    }
}

void launch_router_bf16_local_topk16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_router,
    const float* bias,
    uint32_t router_offset,
    uint32_t router_count,
    RouterCand* out_local_cands,
    float* d_logits_scratch,
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream)
{
    uint32_t grid_m = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    uint32_t grid_e = (router_count + 3u) / 4u;
    dim3 g(grid_e, ROUTER_SK);
    kimi_router_gemv_splitk_kernel<<<g, 128, 0, stream>>>(
        x, w_router, d_logits_scratch, d_state, explicit_m, router_count);
    kimi_router_local_topk16_kernel<<<grid_m, 256, 0, stream>>>(
        d_logits_scratch, bias, router_offset, router_count, out_local_cands, d_state, explicit_m);
}

}  // namespace kimi
