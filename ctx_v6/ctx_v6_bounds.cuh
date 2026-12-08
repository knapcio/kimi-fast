// ctx_v6_bounds.cuh — Internal shared device code for certified DSA key bounds.
// Included by dsa_indexer.cu (bulk ingest / full rebuild) and tree_mla_paged.cu (commit),
// so all four bounds writers produce bit-identical page + sub-page metadata.
#pragma once

#include "kimi_ctx_v6.h"

#include <cuda_bf16.h>
#include <float.h>
#include <math.h>

static_assert(sizeof(CtxV6SubBounds) == 400u, "CtxV6SubBounds layout");
static_assert(CTX_V6_SUBS_PER_PAGE == 4u, "4 sub-pages per page");

namespace ctx_v6_bnd {

// Decode frame of a page box: step >= (k_max - k_min) / 255 exactly (round-up subtract times
// the float 0x1.010102p-8 >= 1/255, product rounded up), so dec(255) >= k_max and
// dec(0) == k_min exactly.
__device__ __forceinline__ float code_step(float page_min, float page_max) {
    return __fmul_ru(__fsub_ru(page_max, page_min), 0x1.010102p-8f);
}

// The ONE decode used by the builder (verification) and by the pruning kernel (bound).
__device__ __forceinline__ float code_decode(uint32_t code, float step, float page_min) {
    return fmaf(float(code), step, page_min);
}

// Largest code with dec(code) <= v (dec(0) == page_min <= v always holds).
__device__ __forceinline__ uint32_t encode_floor(float v, float step, float page_min) {
    if (!(step > 0.0f) || !isfinite(step) || !isfinite(v) || !isfinite(page_min)) return 0u;
    float g = floorf((v - page_min) / step);
    if (!isfinite(g)) return 0u;
    uint32_t c = (g <= 0.0f) ? 0u : (g >= 255.0f ? 255u : uint32_t(g));
    while (c > 0u && code_decode(c, step, page_min) > v) c--;
    while (c < 255u && code_decode(c + 1u, step, page_min) <= v) c++;
    return c;
}

// Smallest code with dec(code) >= v (dec(255) >= page_max >= v always holds).
__device__ __forceinline__ uint32_t encode_ceil(float v, float step, float page_min) {
    if (!(step > 0.0f) || !isfinite(step) || !isfinite(v) || !isfinite(page_min)) return 255u;
    float g = ceilf((v - page_min) / step);
    if (!isfinite(g)) return 255u;
    uint32_t c = (g <= 0.0f) ? 0u : (g >= 255.0f ? 255u : uint32_t(g));
    while (c < 255u && code_decode(c, step, page_min) < v) c++;
    while (c > 0u && code_decode(c - 1u, step, page_min) >= v) c--;
    return c;
}

__device__ __forceinline__ uint32_t encode_nearest(float v, float step, float page_min) {
    if (!(step > 0.0f) || !isfinite(step) || !isfinite(v) || !isfinite(page_min)) return 0u;
    float g = rintf((v - page_min) / step);
    if (!isfinite(g)) return 0u;
    return (g <= 0.0f) ? 0u : (g >= 255.0f ? 255u : uint32_t(g));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ uint32_t sub_valid(uint32_t page_valid, uint32_t s) {
    uint32_t t0 = s * CTX_V6_SUB_TOKENS;
    if (page_valid <= t0) return 0u;
    uint32_t r = page_valid - t0;
    return (r < CTX_V6_SUB_TOKENS) ? r : CTX_V6_SUB_TOKENS;
}

// Zero the page bounds (+ its 4 sub-page bounds) of an empty page. 128 threads, tid = dim.
__device__ __forceinline__ void clear_bounds(uint32_t tid, CtxV6PageBounds* dst, CtxV6SubBounds* sub4) {
    dst->k_min[tid]  = 0.0f;
    dst->k_max[tid]  = 0.0f;
    dst->center[tid] = 0.0f;
    if (tid == 0u) {
        dst->radius = 0.0f;
        dst->valid_count = 0u;
    }
    if (sub4) {
#pragma unroll
        for (uint32_t s = 0u; s < CTX_V6_SUBS_PER_PAGE; s++) {
            sub4[s].lo_code[tid] = 0u;
            sub4[s].hi_code[tid] = 0u;
            sub4[s].c_code[tid]  = 0u;
            if (tid == 0u) {
                sub4[s].radius = 0.0f;
                sub4[s].valid_count = 0u;
                sub4[s].reserved[0] = 0u;
                sub4[s].reserved[1] = 0u;
            }
        }
    }
}

// Exact page bounds (box, mean, radius — identical arithmetic to the legacy builder) plus the
// 4 certified sub-page bounds of one page. Requirements: blockDim.x == 128 (tid = dim),
// block-uniform call with valid in 1..256, sub4 may be nullptr (page bounds only).
__device__ __forceinline__ void build_bounds(const __nv_bfloat16* __restrict__ page_base,
                                             uint32_t valid, uint32_t tid,
                                             CtxV6PageBounds* __restrict__ dst,
                                             CtxV6SubBounds* __restrict__ sub4)
{
    float mn = FLT_MAX, mx = -FLT_MAX, sum = 0.0f;
    float smn[CTX_V6_SUBS_PER_PAGE], smx[CTX_V6_SUBS_PER_PAGE], ssum[CTX_V6_SUBS_PER_PAGE];
    uint32_t nonfinite = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < CTX_V6_SUBS_PER_PAGE; s++) {
        smn[s] = FLT_MAX; smx[s] = -FLT_MAX; ssum[s] = 0.0f;
        uint32_t t1 = s * CTX_V6_SUB_TOKENS + sub_valid(valid, s);
        for (uint32_t t = s * CTX_V6_SUB_TOKENS; t < t1; t++) {
            float v = __bfloat162float(page_base[uint64_t(t) * CTX_V6_DSA_DIM + tid]);
            mn = fminf(mn, v);
            mx = fmaxf(mx, v);
            sum += v;
            smn[s] = fminf(smn[s], v);
            smx[s] = fmaxf(smx[s], v);
            ssum[s] += v;
            if (!isfinite(v)) nonfinite |= (1u << s);
        }
    }
    float mu = sum / float(valid);
    dst->k_min[tid]  = mn;
    dst->k_max[tid]  = mx;
    dst->center[tid] = mu;

    // Sub-page codes inside the page box + decoded ball centers.
    float cdec[CTX_V6_SUBS_PER_PAGE];
    const float step = code_step(mn, mx);
#pragma unroll
    for (uint32_t s = 0u; s < CTX_V6_SUBS_PER_PAGE; s++) {
        uint32_t sv = sub_valid(valid, s);
        uint32_t lo = 0u, hi = 0u, cc = 0u;
        if (sv > 0u) {
            lo = encode_floor(smn[s], step, mn);
            hi = encode_ceil(smx[s], step, mn);
            cc = encode_nearest(ssum[s] / float(sv), step, mn);
        }
        cdec[s] = code_decode(cc, step, mn);
        if (sub4) {
            sub4[s].lo_code[tid] = uint8_t(lo);
            sub4[s].hi_code[tid] = uint8_t(hi);
            sub4[s].c_code[tid]  = uint8_t(cc);
        }
    }

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    __shared__ float sm_red[2][4];
    __shared__ float sm_r2_max;
    __shared__ float sm_sub_r2[CTX_V6_SUBS_PER_PAGE];
    __shared__ uint32_t sm_nonfinite;
    if (tid == 0u) {
        sm_r2_max = 0.0f;
        sm_nonfinite = 0u;
#pragma unroll
        for (uint32_t s = 0u; s < CTX_V6_SUBS_PER_PAGE; s++) sm_sub_r2[s] = 0.0f;
    }
    __syncthreads();
    if (nonfinite) atomicOr(&sm_nonfinite, nonfinite);

    // Exact max_t ||k_t - mu||_2 (page) and max_t ||k_t - dec(c_s)||_2 (sub-page s).
#pragma unroll
    for (uint32_t s = 0u; s < CTX_V6_SUBS_PER_PAGE; s++) {
        uint32_t t1 = s * CTX_V6_SUB_TOKENS + sub_valid(valid, s);
        for (uint32_t t = s * CTX_V6_SUB_TOKENS; t < t1; t++) {
            float v = __bfloat162float(page_base[uint64_t(t) * CTX_V6_DSA_DIM + tid]);
            float diff = v - mu;
            float sdiff = v - cdec[s];
            float wsq = warp_sum(diff * diff);
            float ssq = warp_sum(sdiff * sdiff);
            if (lane == 0u) { sm_red[0][warp] = wsq; sm_red[1][warp] = ssq; }
            __syncthreads();
            if (warp == 0u) {
                float a = (lane < 4u) ? sm_red[0][lane] : 0.0f;
                float b = (lane < 4u) ? sm_red[1][lane] : 0.0f;
                a = warp_sum(a);
                b = warp_sum(b);
                if (lane == 0u) {
                    sm_r2_max = fmaxf(sm_r2_max, a);
                    sm_sub_r2[s] = fmaxf(sm_sub_r2[s], b);
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0u) {
        // Conservative inflation (1 + 2e-4) + 1e-5 covers FP32 rounding in center & norm
        dst->radius = sqrtf(sm_r2_max) * 1.0002f + 1e-5f;
        dst->valid_count = valid;
        if (sub4) {
            bool frame_ok = isfinite(step);
#pragma unroll
            for (uint32_t s = 0u; s < CTX_V6_SUBS_PER_PAGE; s++) {
                uint32_t sv = sub_valid(valid, s);
                bool bad = (sv > 0u) && (!frame_ok || ((sm_nonfinite >> s) & 1u));
                sub4[s].radius = (sv == 0u) ? 0.0f
                               : (bad ? INFINITY : sqrtf(sm_sub_r2[s]) * 1.0002f + 1e-5f);
                sub4[s].valid_count = sv;
                sub4[s].reserved[0] = 0u;
                sub4[s].reserved[1] = 0u;
            }
        }
    }
}

}  // namespace ctx_v6_bnd
