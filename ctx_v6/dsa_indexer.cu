// dsa_indexer.cu — Exact Kimi-K3.1-Pro Causal / Tree-Causal Top-2048 DSA Indexer
// (Replicated + 6-Way Token-Page Sharded 1M Context + Certified Lossless Page Pruning)
// Target: NVIDIA GB10 (sm_121a), 0 register spills / 0 stack frame.
#include "kimi_ctx_v6.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// ============================================================================
// Device Helpers (Exact Order-Preserving FP32 <-> u32 & Warp Reductions)
// ============================================================================
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    // Map NaN to lowest possible ordered value (0)
    if (isnan(f)) return 0u;
    uint32_t bits = __float_as_uint(f);
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t u) {
    uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(u ^ mask);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float halfwarp_sum_f32(float v) {
    uint32_t hmask = (threadIdx.x & 16u) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(hmask, v, off);
    }
    return v;
}

__device__ __forceinline__ bool score_pos_better(float sa, uint32_t pa, float sb, uint32_t pb) {
    return (sa > sb) || (sa == sb && pa < pb);
}

// ============================================================================
// 1. Kimi-K3.1-Pro Centered Affine DSA Index Keys
//    k = rms_norm(center(k_proj), k_norm_w, eps=1e-5) + k_norm_b
//    1 CTA (128 threads) per row -> 0 spills!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void dsa_stage_keys_kernel(
    const __nv_bfloat16* __restrict__ k_proj,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_b,
    __nv_bfloat16* __restrict__ out_stage_dsa,
    uint32_t M)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..127
    if (row >= M) return;

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    __shared__ float sm_red[4];
    __shared__ float sm_mean;
    __shared__ float sm_inv;

    float x = __bfloat162float(k_proj[uint64_t(row) * CTX_V6_DSA_DIM + tid]);

    // Step 1: Center (subtract exact mean over 128 dims)
    float ws = warp_sum_f32(x);
    if (lane == 0u) sm_red[warp] = ws;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 4u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_mean = t * (1.0f / float(CTX_V6_DSA_DIM));
    }
    __syncthreads();
    float xc = x - sm_mean;

    // Step 2: RMSNorm(xc, k_norm_w, eps=1e-5) + k_norm_b
    float sq = warp_sum_f32(xc * xc);
    if (lane == 0u) sm_red[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 4u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_inv = rsqrtf(t * (1.0f / float(CTX_V6_DSA_DIM)) + KIMI_RMS_EPS);
    }
    __syncthreads();

    float w = __bfloat162float(k_norm_w[tid]);
    float b = __bfloat162float(k_norm_b[tid]);
    float y = fmaf(xc * sm_inv, w, b);
    out_stage_dsa[uint64_t(row) * CTX_V6_DSA_DIM + tid] = __float2bfloat16_rn(y);
}

// ============================================================================
// 2. Bulk Ingest Committed DSA Keys into Owned Pages (Zero Clamping!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dsa_ingest_committed_kernel(
    const __nv_bfloat16* __restrict__ src_k,
    uint32_t start_pos,
    uint32_t num_tokens,
    const uint32_t* __restrict__ page_table,
    uint32_t max_logical_pages,
    __nv_bfloat16* __restrict__ dsa_pages)
{
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..255 (use first 128 threads)
    if (tok >= num_tokens || tid >= CTX_V6_DSA_DIM) return;

    uint32_t pos = start_pos + tok;
    uint32_t lp  = pos >> CTX_V6_PAGE_SHIFT;
    if (lp >= max_logical_pages) return;
    uint32_t phys = page_table[lp];
    if (phys == CTX_V6_INVALID_SLOT) return;  // Owned by another rank in sharded mode

    uint32_t off = pos & CTX_V6_PAGE_MASK;
    uint64_t dst_idx = (uint64_t(phys) * CTX_V6_PAGE_TOKENS + off) * CTX_V6_DSA_DIM + tid;
    dsa_pages[dst_idx] = src_k[uint64_t(tok) * CTX_V6_DSA_DIM + tid];
}

// ============================================================================
// 3. Certified Per-Page Key Bounds Builder (Exact Box [k_min, k_max] + Ball)
//    1 CTA (128 threads) per owned page -> 0 spills!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void dsa_rebuild_bounds_kernel(
    const __nv_bfloat16* __restrict__ dsa_pages,
    const uint32_t* __restrict__ owned_pages,
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    CtxV6PageBounds* __restrict__ out_bounds)
{
    uint32_t phys = blockIdx.x;
    uint32_t tid  = threadIdx.x;  // 0..127 (1 thread per dim d!)
    if (phys >= num_owned_pages) return;

    uint32_t lp = owned_pages[phys];
    uint32_t page_start = lp << CTX_V6_PAGE_SHIFT;
    uint32_t valid = 0u;
    if (committed_kv_len > page_start) {
        uint32_t rem = committed_kv_len - page_start;
        valid = (rem < CTX_V6_PAGE_TOKENS) ? rem : CTX_V6_PAGE_TOKENS;
    }

    CtxV6PageBounds* dst = out_bounds + phys;
    if (valid == 0u) {
        dst->k_min[tid]  = 0.0f;
        dst->k_max[tid]  = 0.0f;
        dst->center[tid] = 0.0f;
        if (tid == 0u) {
            dst->radius = 0.0f;
            dst->valid_count = 0u;
        }
        return;
    }

    const __nv_bfloat16* page_base = dsa_pages + uint64_t(phys) * CTX_V6_PAGE_TOKENS * CTX_V6_DSA_DIM;

    float mn = FLT_MAX;
    float mx = -FLT_MAX;
    float sum = 0.0f;
    for (uint32_t t = 0u; t < valid; t++) {
        float v = __bfloat162float(page_base[uint64_t(t) * CTX_V6_DSA_DIM + tid]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
        sum += v;
    }
    float mu = sum / float(valid);
    dst->k_min[tid]  = mn;
    dst->k_max[tid]  = mx;
    dst->center[tid] = mu;

    // Pass 2: compute exact max_t ||k_t - center||_2 across all valid tokens in page
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    __shared__ float sm_red[4];
    __shared__ float sm_r2_max;
    if (tid == 0u) sm_r2_max = 0.0f;
    __syncthreads();

    for (uint32_t t = 0u; t < valid; t++) {
        float v = __bfloat162float(page_base[uint64_t(t) * CTX_V6_DSA_DIM + tid]);
        float diff = v - mu;
        float wsq = warp_sum_f32(diff * diff);
        if (lane == 0u) sm_red[warp] = wsq;
        __syncthreads();
        if (warp == 0u) {
            float s = (lane < 4u) ? sm_red[lane] : 0.0f;
            s = warp_sum_f32(s);
            if (lane == 0u) sm_r2_max = fmaxf(sm_r2_max, s);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        // Conservative inflation (1 + 2e-4) + 1e-5 covers FP32 rounding in center & norm
        dst->radius = sqrtf(sm_r2_max) * 1.0002f + 1e-5f;
        dst->valid_count = valid;
    }
}

// Incremental O(new_tokens) bounds rebuild for ONLY logical pages [lp_first .. lp_first + gridDim.x - 1]!
__global__ __launch_bounds__(128, 4)
void dsa_rebuild_bounds_range_kernel(
    const __nv_bfloat16* __restrict__ dsa_pages,
    const uint32_t* __restrict__ page_table,
    uint32_t max_logical_pages,
    uint32_t lp_first,
    uint32_t committed_kv_len,
    CtxV6PageBounds* __restrict__ out_bounds)
{
    uint32_t lp  = lp_first + blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..127
    if (lp >= max_logical_pages) return;
    uint32_t phys = page_table[lp];
    if (phys == CTX_V6_INVALID_SLOT) return;  // Owned by another rank in sharded mode

    uint32_t page_start = lp << CTX_V6_PAGE_SHIFT;
    uint32_t valid = 0u;
    if (committed_kv_len > page_start) {
        uint32_t rem = committed_kv_len - page_start;
        valid = (rem < CTX_V6_PAGE_TOKENS) ? rem : CTX_V6_PAGE_TOKENS;
    }

    CtxV6PageBounds* dst = out_bounds + phys;
    if (valid == 0u) {
        dst->k_min[tid]  = 0.0f;
        dst->k_max[tid]  = 0.0f;
        dst->center[tid] = 0.0f;
        if (tid == 0u) {
            dst->radius = 0.0f;
            dst->valid_count = 0u;
        }
        return;
    }

    const __nv_bfloat16* page_base = dsa_pages + uint64_t(phys) * CTX_V6_PAGE_TOKENS * CTX_V6_DSA_DIM;

    float mn = FLT_MAX;
    float mx = -FLT_MAX;
    float sum = 0.0f;
    for (uint32_t t = 0u; t < valid; t++) {
        float v = __bfloat162float(page_base[uint64_t(t) * CTX_V6_DSA_DIM + tid]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
        sum += v;
    }
    float mu = sum / float(valid);
    dst->k_min[tid]  = mn;
    dst->k_max[tid]  = mx;
    dst->center[tid] = mu;

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    __shared__ float sm_red[4];
    __shared__ float sm_r2_max;
    if (tid == 0u) sm_r2_max = 0.0f;
    __syncthreads();

    for (uint32_t t = 0u; t < valid; t++) {
        float diff = __bfloat162float(page_base[uint64_t(t) * CTX_V6_DSA_DIM + tid]) - mu;
        float wsq = warp_sum_f32(diff * diff);
        if (lane == 0u) sm_red[warp] = wsq;
        __syncthreads();
        if (warp == 0u) {
            float s = (lane < 4u) ? sm_red[lane] : 0.0f;
            s = warp_sum_f32(s);
            if (lane == 0u) sm_r2_max = fmaxf(sm_r2_max, s);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        dst->radius = sqrtf(sm_r2_max) * 1.0002f + 1e-5f;
        dst->valid_count = valid;
    }
}

// ============================================================================
// 4. Precompute Per-Row Query Head Norms ||q[r, h]||_2 (for Certified Ball Bound)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void dsa_q_norms_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    uint32_t M,
    float* __restrict__ out_q_norms)
{
    uint32_t row = blockIdx.y;
    uint32_t h   = blockIdx.x;  // 0..31
    uint32_t tid = threadIdx.x; // 0..127
    if (row >= M || h >= CTX_V6_DSA_HEADS) return;

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    __shared__ float sm_red[4];

    float q = __bfloat162float(
        q_idx[(uint64_t(row) * CTX_V6_DSA_HEADS + h) * CTX_V6_DSA_DIM + tid]);
    float sq = warp_sum_f32(q * q);
    if (lane == 0u) sm_red[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 4u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) {
            out_q_norms[row * CTX_V6_DSA_HEADS + h] = sqrtf(t) * 1.0002f + 1e-6f;
        }
    }
}

// ============================================================================
// 5. Certified Lossless Page Upper-Bound Kernel (Box ∩ Ball, Signed Weights!)
//    1 CTA (256 threads) per (page_group_of_8, row): loads Q[32,128] once into SMEM,
//    then each warp computes exact certified upper bound U(P) for 1 page!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void dsa_page_bounds_ub_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ head_w_bf16,
    const float* __restrict__ head_w_f32,
    const float* __restrict__ q_norms,
    const CtxV6PageBounds* __restrict__ bounds,
    uint32_t num_owned_pages,
    uint32_t max_local_pages,
    uint32_t M,
    float* __restrict__ out_page_ub)
{
    uint32_t row = blockIdx.y;
    if (row >= M) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;   // 0..7 -> 8 pages per CTA!
    uint32_t lane = tid & 31u;   // 0..31 -> 4 dims per lane (4 * 32 = 128)
    uint32_t phys = blockIdx.x * 8u + warp;

    __shared__ __nv_bfloat16 sm_q[CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM];
    __shared__ float sm_w[CTX_V6_DSA_HEADS];
    __shared__ float sm_qn[CTX_V6_DSA_HEADS];

    // Coalesced load of Q[row, 32, 128] (4096 BF16 = 8192 B -> 2 uint4 per thread!)
    const uint4* qp4 = reinterpret_cast<const uint4*>(
        q_idx + uint64_t(row) * (CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM));
    uint4* smq4 = reinterpret_cast<uint4*>(sm_q);
    smq4[tid]        = qp4[tid];
    smq4[tid + 256u] = qp4[tid + 256u];
    if (tid < CTX_V6_DSA_HEADS) {
        sm_w[tid]  = head_w_bf16 ? __bfloat162float(head_w_bf16[row * CTX_V6_DSA_HEADS + tid])
                                 : head_w_f32[row * CTX_V6_DSA_HEADS + tid];
        sm_qn[tid] = q_norms[row * CTX_V6_DSA_HEADS + tid];
    }
    __syncthreads();

    if (phys >= num_owned_pages) return;
    const CtxV6PageBounds* b = bounds + phys;
    if (b->valid_count == 0u) {
        if (lane == 0u) out_page_ub[uint64_t(row) * max_local_pages + phys] = -FLT_MAX;
        return;
    }

    // Load 4 dims of k_min, k_max, center into registers (12 floats -> 0 spills!)
    float kmin[4], kmax[4], kcen[4], kabs[4];
    uint32_t d0 = lane * 4u;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        kmin[i] = b->k_min[d0 + i];
        kmax[i] = b->k_max[d0 + i];
        kcen[i] = b->center[d0 + i];
        kabs[i] = fmaxf(fabsf(kmin[i]), fabsf(kmax[i]));
    }
    float radius = b->radius;

    float total_ub = 0.0f;
    float outer_abs = 0.0f;

    for (uint32_t h = 0u; h < CTX_V6_DSA_HEADS; h++) {
        const __nv_bfloat16* qh = sm_q + h * CTX_V6_DSA_DIM + d0;
        __nv_bfloat162 q01 = *reinterpret_cast<const __nv_bfloat162*>(qh);
        __nv_bfloat162 q23 = *reinterpret_cast<const __nv_bfloat162*>(qh + 2u);
        float qv[4] = {
            __bfloat162float(q01.x), __bfloat162float(q01.y),
            __bfloat162float(q23.x), __bfloat162float(q23.y)
        };

        float d_hi_box = 0.0f;
        float d_lo_box = 0.0f;
        float d_cen    = 0.0f;
        float d_abs    = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float q = qv[i];
            float pmin = q * kmin[i];
            float pmax = q * kmax[i];
            d_hi_box += fmaxf(pmin, pmax);
            d_lo_box += fminf(pmin, pmax);
            d_cen = fmaf(q, kcen[i], d_cen);
            d_abs = fmaf(fabsf(q), kabs[i], d_abs);
        }

        d_hi_box = warp_sum_f32(d_hi_box);
        d_lo_box = warp_sum_f32(d_lo_box);
        d_cen    = warp_sum_f32(d_cen);
        d_abs    = warp_sum_f32(d_abs);

        if (lane == 0u) {
            // Conservative FP32 rounding slack (>2x worst-case 128-FMA ulp bound)
            float eps_dot = 1.6e-5f * d_abs + 1e-6f;
            float ball_rad = sm_qn[h] * radius;
            float dot_hi = fminf(d_hi_box, d_cen + ball_rad) + eps_dot;
            float dot_lo = fmaxf(d_lo_box, d_cen - ball_rad) - eps_dot;

            float w = sm_w[h];
            float term;
            if (w >= 0.0f) {
                term = w * fmaxf(0.0f, dot_hi);
            } else {
                // Negative head weight: upper bound achieved at MINIMUM dot product!
                term = w * fmaxf(0.0f, dot_lo);
            }
            total_ub += term;
            outer_abs += fabsf(term);
        }
    }

    if (lane == 0u) {
        // Conservative outer summation slack across 32 heads
        float ub = total_ub + 8e-6f * outer_abs + 1e-5f;
        out_page_ub[uint64_t(row) * max_local_pages + phys] = ub;
    }
}

// ============================================================================
// 6. Seed Wave Selector: Picks top-SEED_PAGES pages by U(P) -> flag = 1
//    1 CTA (256 threads) per row, 0 spills!
// ============================================================================
static constexpr uint32_t DSA_SEED_PAGES = 16u;  // 16 * 256 = 4096 keys >= 2048!

__global__ __launch_bounds__(256, 4)
void dsa_select_seed_pages_kernel(
    const float* __restrict__ page_ub,
    uint32_t num_owned_pages,
    uint32_t max_local_pages,
    uint32_t M,
    uint32_t* __restrict__ page_flags,
    uint32_t* __restrict__ pruned_count,
    uint32_t* __restrict__ active_count)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= M) return;

    __shared__ float sm_v[8];
    __shared__ uint32_t sm_i[8];

    uint32_t* flags = page_flags + uint64_t(row) * max_local_pages;
    const float* ub = page_ub + uint64_t(row) * max_local_pages;

    for (uint32_t p = tid; p < num_owned_pages; p += 256u) {
        flags[p] = 0u;
    }
    if (tid == 0u) {
        pruned_count[row] = 0u;
        active_count[row] = 0u;
    }
    __syncthreads();

    uint32_t n_seed = (num_owned_pages < DSA_SEED_PAGES) ? num_owned_pages : DSA_SEED_PAGES;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    for (uint32_t s = 0u; s < n_seed; s++) {
        float best_v = -FLT_MAX;
        uint32_t best_p = 0xFFFFFFFFu;
        for (uint32_t p = tid; p < num_owned_pages; p += 256u) {
            if (flags[p] == 0u) {
                float v = ub[p];
                if (v > best_v || (v == best_v && p < best_p)) {
                    best_v = v;
                    best_p = p;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            uint32_t op = __shfl_xor_sync(0xFFFFFFFFu, best_p, off);
            if (ov > best_v || (ov == best_v && op < best_p)) { best_v = ov; best_p = op; }
        }
        if (lane == 0u) { sm_v[warp] = best_v; sm_i[warp] = best_p; }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < 8u) ? sm_v[lane] : -FLT_MAX;
            uint32_t wp = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                uint32_t op = __shfl_xor_sync(0xFFFFFFFFu, wp, off);
                if (ov > wv || (ov == wv && op < wp)) { wv = ov; wp = op; }
            }
            if (lane == 0u && wp < num_owned_pages) {
                flags[wp] = 1u;  // Wave-1 seed page!
                active_count[row] += 1u;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 7. Wave-2 Certified Pruning Filter: marks remaining pages with U(P) >= tau
//    as flag = 2 (MUST SCORE), leaves strictly U(P) < tau as flag = 0 (PRUNED!).
//    Strict '<' guarantees exact ties are NEVER pruned!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dsa_filter_wave2_pages_kernel(
    const float* __restrict__ page_ub,
    const uint32_t* __restrict__ pivot_u,
    uint32_t num_owned_pages,
    uint32_t max_local_pages,
    uint32_t M,
    uint32_t* __restrict__ page_flags,
    uint32_t* __restrict__ pruned_count,
    uint32_t* __restrict__ active_count)
{
    uint32_t row = blockIdx.y;
    uint32_t p   = blockIdx.x * 256u + threadIdx.x;
    if (row >= M || p >= num_owned_pages) return;

    uint32_t* flags = page_flags + uint64_t(row) * max_local_pages;
    if (flags[p] != 0u) return;  // Already scored in Wave 1

    uint32_t pu = pivot_u[row];
    float tau = ordered_u32_to_float(pu);
    float ub  = page_ub[uint64_t(row) * max_local_pages + p];

    // Strict '<' check! If ub is NaN or >= tau, conservatively score the page.
    if (!isnan(ub) && !isnan(tau) && ub < tau) {
        atomicAdd(pruned_count + row, 1u);
    } else {
        flags[p] = 2u;  // Wave-2 active page!
        atomicAdd(active_count + row, 1u);
    }
}

// ============================================================================
// 8. High-Speed 128B-Coalesced Exact FP32 DSA Page Scoring Kernel (0 spills!)
//    Grid: (num_owned_pages + include_staged, M), Block: 256 threads.
//    Each CTA scores 1 page (up to 256 keys) OR the staged ancestor block (<= 16 keys).
//    - Loads Q[row, 32, 128] (8 KB) into SMEM once.
//    - Tiles 16 keys at a time into SMEM (4 KB) via 128B-coalesced uint4 loads.
//    - 16 threads/key (8 dims/thread in regs across all 32 heads, 4-shuffle halfwarp dot).
//    - When target_flag != 0, skips pages whose page_flags[p] != target_flag in ~10 ns!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void dsa_score_pages_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ head_w_bf16,
    const float* __restrict__ head_w_f32,
    const __nv_bfloat16* __restrict__ dsa_pages,
    const uint32_t* __restrict__ owned_pages,
    uint32_t num_owned_pages,
    uint32_t max_local_pages,
    uint32_t committed_kv_len,
    const __nv_bfloat16* __restrict__ stage_dsa,
    const uint32_t* __restrict__ ancestor_mask,
    const uint32_t* __restrict__ node_depths,
    uint32_t include_staged,
    uint32_t M,
    const uint32_t* __restrict__ page_flags,
    uint32_t target_flag,           // 0 = score all, 1 = Wave-1 seed only, 2 = Wave-2 active only
    uint32_t max_local_keys,
    float* __restrict__ out_scores,
    uint32_t* __restrict__ out_logical_pos,
    uint32_t* __restrict__ out_phys_slots)
{
    uint32_t row = blockIdx.y;
    uint32_t blk = blockIdx.x;
    if (row >= M) return;

    bool is_staged_blk = (blk == num_owned_pages);
    if (is_staged_blk && !include_staged) return;

    // Fast skip for pruned / other-wave pages!
    if (!is_staged_blk && page_flags != nullptr && target_flag != 0u) {
        if (page_flags[uint64_t(row) * max_local_pages + blk] != target_flag) return;
    }
    if (is_staged_blk && target_flag == 2u) return;  // Staged ancestors already scored in Wave 1!

    uint32_t tid = threadIdx.x;

    __shared__ __nv_bfloat16 sm_q[CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM];  // 8192 B
    __shared__ __nv_bfloat16 sm_k[16u * CTX_V6_DSA_DIM];               // 4096 B
    __shared__ float sm_w[CTX_V6_DSA_HEADS];                           //  128 B

    // 128B-coalesced load of Q[row, 32, 128]
    const uint4* qp4 = reinterpret_cast<const uint4*>(
        q_idx + uint64_t(row) * (CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM));
    uint4* smq4 = reinterpret_cast<uint4*>(sm_q);
    smq4[tid]        = qp4[tid];
    smq4[tid + 256u] = qp4[tid + 256u];
    if (tid < CTX_V6_DSA_HEADS) {
        sm_w[tid] = head_w_bf16 ? __bfloat162float(head_w_bf16[row * CTX_V6_DSA_HEADS + tid])
                                : head_w_f32[row * CTX_V6_DSA_HEADS + tid];
    }
    __syncthreads();

    uint32_t k_local = tid >> 4u;  // 0..15 (key inside 16-key tile)
    uint32_t sub     = tid & 15u;  // 0..15 (8 dims per thread -> 16 * 8 = 128 dims!)

    uint64_t row_out_base = uint64_t(row) * max_local_keys;

    if (!is_staged_blk) {
        uint32_t lp = owned_pages[blk];
        uint32_t page_start = lp << CTX_V6_PAGE_SHIFT;
        uint32_t valid = 0u;
        if (committed_kv_len > page_start) {
            uint32_t rem = committed_kv_len - page_start;
            valid = (rem < CTX_V6_PAGE_TOKENS) ? rem : CTX_V6_PAGE_TOKENS;
        }
        const __nv_bfloat16* page_ptr =
            dsa_pages + uint64_t(blk) * CTX_V6_PAGE_TOKENS * CTX_V6_DSA_DIM;

        for (uint32_t t0 = 0u; t0 < CTX_V6_PAGE_TOKENS; t0 += 16u) {
            // 128B-coalesced load of 16 keys (256 threads x 1 uint4 = 4096 B = 16 x 128 BF16!)
            uint32_t load_k = t0 + k_local;
            uint4* smk4 = reinterpret_cast<uint4*>(sm_k);
            if (load_k < valid) {
                const uint4* kp4 = reinterpret_cast<const uint4*>(
                    page_ptr + uint64_t(t0) * CTX_V6_DSA_DIM);
                smk4[tid] = __ldg(kp4 + tid);
            } else {
                smk4[tid] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            uint32_t key_in_page = t0 + k_local;
            uint64_t out_idx = row_out_base + uint64_t(blk) * CTX_V6_PAGE_TOKENS + key_in_page;
            if (key_in_page < valid) {
                // Keep 8 dims of this key in registers across ALL 32 heads!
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
                for (uint32_t h = 0u; h < CTX_V6_DSA_HEADS; h++) {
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
                    dot = halfwarp_sum_f32(dot);
                    if (sub == 0u) {
                        total = fmaf(fmaxf(dot, 0.0f), sm_w[h], total);
                    }
                }
                if (sub == 0u) {
                    uint32_t lpos = page_start + key_in_page;
                    out_scores[out_idx]      = total;
                    out_logical_pos[out_idx] = lpos;
                    out_phys_slots[out_idx]  = lpos;
                }
            } else if (sub == 0u) {
                out_scores[out_idx]      = -FLT_MAX;
                out_logical_pos[out_idx] = CTX_V6_INVALID_SLOT;
                out_phys_slots[out_idx]  = CTX_V6_INVALID_SLOT;
            }
            __syncthreads();
        }
    } else {
        // Staged speculative ancestors block (<= 16 nodes, exact tree-causal mask!)
        uint32_t mask = ancestor_mask ? ancestor_mask[row] : ((2u << row) - 1u);
        uint4* smk4 = reinterpret_cast<uint4*>(sm_k);
        if (k_local < M && ((mask >> k_local) & 1u)) {
            const uint4* kp4 = reinterpret_cast<const uint4*>(stage_dsa);
            smk4[tid] = __ldg(kp4 + tid);
        } else {
            smk4[tid] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        uint64_t out_idx = row_out_base + uint64_t(num_owned_pages) * CTX_V6_PAGE_TOKENS + k_local;
        if (k_local < M && ((mask >> k_local) & 1u)) {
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
            for (uint32_t h = 0u; h < CTX_V6_DSA_HEADS; h++) {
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
                dot = halfwarp_sum_f32(dot);
                if (sub == 0u) {
                    total = fmaf(fmaxf(dot, 0.0f), sm_w[h], total);
                }
            }
            if (sub == 0u) {
                uint32_t dep = node_depths ? node_depths[k_local] : k_local;
                out_scores[out_idx]      = total;
                out_logical_pos[out_idx] = committed_kv_len + dep;
                out_phys_slots[out_idx]  = CTX_V6_STAGED_BIT | k_local;
            }
        } else if (sub == 0u) {
            out_scores[out_idx]      = -FLT_MAX;
            out_logical_pos[out_idx] = CTX_V6_INVALID_SLOT;
            out_phys_slots[out_idx]  = CTX_V6_INVALID_SLOT;
        }
    }
}

// ============================================================================
// 9. Identity Fast Path when committed_kv_len + popcount(mask) <= keep_k
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dsa_identity_fastpath_kernel(
    uint32_t committed_kv_len,
    const uint32_t* __restrict__ ancestor_mask,
    const uint32_t* __restrict__ node_depths,
    uint32_t include_staged,
    uint32_t M,
    uint32_t keep_k,
    uint32_t* __restrict__ out_slots,
    uint32_t* __restrict__ out_pos,
    float* __restrict__ out_scores,
    uint32_t* __restrict__ out_counts)
{
    uint32_t row = blockIdx.y;
    uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    if (row >= M) return;

    uint64_t base = uint64_t(row) * keep_k;
    if (tid < committed_kv_len) {
        out_slots[base + tid]  = tid;
        out_pos[base + tid]    = tid;
        out_scores[base + tid] = 0.0f;
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        uint32_t cnt = committed_kv_len;
        if (include_staged) {
            uint32_t mask = ancestor_mask ? ancestor_mask[row] : ((2u << row) - 1u);
            for (uint32_t j = 0u; j < M; j++) {
                if (((mask >> j) & 1u) && cnt < keep_k) {
                    uint32_t dep = node_depths ? node_depths[j] : j;
                    out_slots[base + cnt]  = CTX_V6_STAGED_BIT | j;
                    out_pos[base + cnt]    = committed_kv_len + dep;
                    out_scores[base + cnt] = 0.0f;
                    cnt++;
                }
            }
        }
        out_counts[row] = cnt;
    }
}

// ============================================================================
// 10. 3-Pass Exact 32-Bit FP32 Radix-Bucket Top-2048 Selection (ZERO Bit Loss!)
//     Handles up to 1M keys AND 1M identical-score ties with ZERO overflow!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dsa_radix_zero_hist_kernel(
    uint32_t M,
    uint32_t* __restrict__ hist1,
    uint32_t* __restrict__ hist2,
    uint32_t* __restrict__ hist3,
    uint32_t* __restrict__ pivot_u,
    uint32_t* __restrict__ cnt_gt,
    uint32_t* __restrict__ gt_write)
{
    uint32_t row = blockIdx.y;
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (row >= M) return;
    if (idx < 2048u) {
        hist1[row * 2048u + idx] = 0u;
        hist2[row * 2048u + idx] = 0u;
    }
    if (idx < 1024u) {
        hist3[row * 1024u + idx] = 0u;
    }
    if (idx == 0u) {
        pivot_u[row]  = 0u;
        cnt_gt[row]   = 0u;
        gt_write[row] = 0u;
    }
}

// Pass 1: 11-bit MSB histogram (bits 31..21 -> 2048 bins)
__global__ __launch_bounds__(256, 4)
void dsa_radix_hist1_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ phys_slots,
    const uint32_t* __restrict__ page_flags,
    uint32_t num_owned_pages,
    uint32_t max_local_pages,
    uint32_t include_staged,
    uint32_t max_local_keys,
    uint32_t M,
    uint32_t* __restrict__ hist1)
{
    uint32_t row = blockIdx.y;
    uint32_t blk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= M) return;

    bool is_staged = (blk == num_owned_pages);
    if (is_staged && (!include_staged || tid >= CTX_V6_MAX_M)) return;
    if (!is_staged && page_flags != nullptr &&
        page_flags[uint64_t(row) * max_local_pages + blk] == 0u) {
        return;
    }

    uint64_t idx = uint64_t(row) * max_local_keys + uint64_t(blk) * CTX_V6_PAGE_TOKENS + tid;
    if (phys_slots[idx] == CTX_V6_INVALID_SLOT) return;

    uint32_t u = float_to_ordered_u32(scores[idx]);
    atomicAdd(hist1 + row * 2048u + (u >> 21u), 1u);
}

// Find pivot bucket for a 2048-bin (or 1024-bin) histogram descending from high -> low
__global__ __launch_bounds__(256, 4)
void dsa_radix_find_pivot_kernel(
    const uint32_t* __restrict__ hist,
    uint32_t num_bins,      // 2048 (pass 1/2) or 1024 (pass 3)
    uint32_t shift_bits,    // 21, 10, or 0
    uint32_t keep_k,
    uint32_t M,
    uint32_t* __restrict__ pivot_u,
    uint32_t* __restrict__ cnt_gt)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= M) return;

    // 1 thread scans 2048/1024 bins in SMEM in ~3 us (zero race, 100% deterministic!)
    __shared__ uint32_t sm_h[2048];
    const uint32_t* hp = hist + uint64_t(row) * num_bins;
    for (uint32_t i = tid; i < num_bins; i += 256u) sm_h[i] = hp[i];
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = cnt_gt[row];
        uint32_t target = (keep_k > 0u) ? keep_k : 1u;
        uint32_t chosen = 0u;
        for (int b = int(num_bins) - 1; b >= 0; b--) {
            uint32_t c = sm_h[b];
            if (acc + c >= target) {
                chosen = uint32_t(b);
                break;
            }
            acc += c;
        }
        pivot_u[row] |= (chosen << shift_bits);
        cnt_gt[row] = acc;  // Exact count strictly ABOVE chosen bucket!
    }
}

// Pass 2: 11-bit mid histogram (bits 20..10) filtered to (u >> 21) == B1
__global__ __launch_bounds__(256, 4)
void dsa_radix_hist2_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ phys_slots,
    const uint32_t* __restrict__ page_flags,
    const uint32_t* __restrict__ pivot_u,
    uint32_t num_owned_pages,
    uint32_t max_local_pages,
    uint32_t include_staged,
    uint32_t max_local_keys,
    uint32_t M,
    uint32_t* __restrict__ hist2)
{
    uint32_t row = blockIdx.y;
    uint32_t blk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= M) return;

    bool is_staged = (blk == num_owned_pages);
    if (is_staged && (!include_staged || tid >= CTX_V6_MAX_M)) return;
    if (!is_staged && page_flags != nullptr &&
        page_flags[uint64_t(row) * max_local_pages + blk] == 0u) {
        return;
    }

    uint64_t idx = uint64_t(row) * max_local_keys + uint64_t(blk) * CTX_V6_PAGE_TOKENS + tid;
    if (phys_slots[idx] == CTX_V6_INVALID_SLOT) return;

    uint32_t u = float_to_ordered_u32(scores[idx]);
    uint32_t b1_want = pivot_u[row] >> 21u;
    if ((u >> 21u) == b1_want) {
        atomicAdd(hist2 + row * 2048u + ((u >> 10u) & 2047u), 1u);
    }
}

// Pass 3: 10-bit LSB histogram (bits 9..0) filtered to (u >> 10) == (B1, B2)
__global__ __launch_bounds__(256, 4)
void dsa_radix_hist3_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ phys_slots,
    const uint32_t* __restrict__ page_flags,
    const uint32_t* __restrict__ pivot_u,
    uint32_t num_owned_pages,
    uint32_t max_local_pages,
    uint32_t include_staged,
    uint32_t max_local_keys,
    uint32_t M,
    uint32_t* __restrict__ hist3)
{
    uint32_t row = blockIdx.y;
    uint32_t blk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= M) return;

    bool is_staged = (blk == num_owned_pages);
    if (is_staged && (!include_staged || tid >= CTX_V6_MAX_M)) return;
    if (!is_staged && page_flags != nullptr &&
        page_flags[uint64_t(row) * max_local_pages + blk] == 0u) {
        return;
    }

    uint64_t idx = uint64_t(row) * max_local_keys + uint64_t(blk) * CTX_V6_PAGE_TOKENS + tid;
    if (phys_slots[idx] == CTX_V6_INVALID_SLOT) return;

    uint32_t u = float_to_ordered_u32(scores[idx]);
    uint32_t hi_want = pivot_u[row] >> 10u;
    if ((u >> 10u) == hi_want) {
        atomicAdd(hist3 + row * 1024u + (u & 1023u), 1u);
    }
}

// Pass 4a: Count exact ties (u == u_thresh) per page block -> guarantees exact pos-ASC tie break!
__global__ __launch_bounds__(256, 4)
void dsa_radix_count_eq_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ phys_slots,
    const uint32_t* __restrict__ page_flags,
    const uint32_t* __restrict__ pivot_u,
    uint32_t num_owned_pages,
    uint32_t max_local_pages,
    uint32_t include_staged,
    uint32_t max_local_keys,
    uint32_t M,
    uint32_t* __restrict__ eq_per_blk)
{
    uint32_t row = blockIdx.y;
    uint32_t blk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t num_blks = num_owned_pages + include_staged;
    if (row >= M || blk >= num_blks) return;

    uint32_t stride_b = max_local_pages + 1u;
    bool is_staged = (blk == num_owned_pages);
    if (!is_staged && page_flags != nullptr &&
        page_flags[uint64_t(row) * max_local_pages + blk] == 0u) {
        if (tid == 0u) eq_per_blk[uint64_t(row) * stride_b + blk] = 0u;
        return;
    }

    uint32_t u_th = pivot_u[row];
    uint32_t is_eq = 0u;
    if (!is_staged || tid < CTX_V6_MAX_M) {
        uint64_t idx = uint64_t(row) * max_local_keys + uint64_t(blk) * CTX_V6_PAGE_TOKENS + tid;
        if (phys_slots[idx] != CTX_V6_INVALID_SLOT && float_to_ordered_u32(scores[idx]) == u_th) {
            is_eq = 1u;
        }
    }

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    __shared__ uint32_t sm_c[8];
    uint32_t wc = __popc(__ballot_sync(0xFFFFFFFFu, is_eq != 0u));
    if (lane == 0u) sm_c[warp] = wc;
    __syncthreads();
    if (tid == 0u) {
        uint32_t tot = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; w++) tot += sm_c[w];
        eq_per_blk[uint64_t(row) * stride_b + blk] = tot;
    }
}

// Pass 4b: Exclusive prefix sum of eq_per_blk across <= 4097 blocks (1 CTA per row, ~3 us!)
__global__ __launch_bounds__(256, 4)
void dsa_radix_scan_eq_kernel(
    const uint32_t* __restrict__ eq_per_blk,
    const uint32_t* __restrict__ cnt_gt,
    uint32_t num_blks,
    uint32_t max_local_pages,
    uint32_t keep_k,
    uint32_t M,
    uint32_t* __restrict__ eq_prefix,
    uint32_t* __restrict__ out_counts)
{
    uint32_t row = blockIdx.x;
    if (row >= M || threadIdx.x != 0u) return;

    uint32_t stride_b = max_local_pages + 1u;
    const uint32_t* src = eq_per_blk + uint64_t(row) * stride_b;
    uint32_t* dst       = eq_prefix  + uint64_t(row) * stride_b;

    uint32_t run = 0u;
    for (uint32_t b = 0u; b < num_blks; b++) {
        dst[b] = run;
        run += src[b];
    }
    uint32_t total_avail = cnt_gt[row] + run;
    out_counts[row] = (total_avail < keep_k) ? total_avail : keep_k;
}

// Pass 4c: Exact Extract into [M, keep_k] (zero overflow even with 1M ties!)
__global__ __launch_bounds__(256, 4)
void dsa_radix_extract_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ logical_pos,
    const uint32_t* __restrict__ phys_slots,
    const uint32_t* __restrict__ page_flags,
    const uint32_t* __restrict__ pivot_u,
    const uint32_t* __restrict__ cnt_gt,
    const uint32_t* __restrict__ eq_prefix,
    uint32_t num_owned_pages,
    uint32_t max_local_pages,
    uint32_t include_staged,
    uint32_t max_local_keys,
    uint32_t keep_k,
    uint32_t M,
    uint32_t* __restrict__ gt_write,
    uint32_t* __restrict__ out_slots,
    uint32_t* __restrict__ out_pos,
    float* __restrict__ out_scores)
{
    uint32_t row = blockIdx.y;
    uint32_t blk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t num_blks = num_owned_pages + include_staged;
    if (row >= M || blk >= num_blks) return;

    bool is_staged = (blk == num_owned_pages);
    if (!is_staged && page_flags != nullptr &&
        page_flags[uint64_t(row) * max_local_pages + blk] == 0u) {
        return;
    }

    uint32_t u_th = pivot_u[row];
    uint32_t base_gt = cnt_gt[row];
    uint32_t need_eq = (keep_k > base_gt) ? (keep_k - base_gt) : 0u;
    uint32_t stride_b = max_local_pages + 1u;
    uint32_t eq_base = eq_prefix[uint64_t(row) * stride_b + blk];

    bool valid = (!is_staged || tid < CTX_V6_MAX_M);
    uint64_t idx = uint64_t(row) * max_local_keys + uint64_t(blk) * CTX_V6_PAGE_TOKENS + tid;
    uint32_t slot = valid ? phys_slots[idx] : CTX_V6_INVALID_SLOT;
    valid = valid && (slot != CTX_V6_INVALID_SLOT);
    float sc = valid ? scores[idx] : -FLT_MAX;
    uint32_t u = valid ? float_to_ordered_u32(sc) : 0u;

    uint64_t out_row = uint64_t(row) * keep_k;

    // 1) Strictly greater than u_th -> guaranteed in Top-K!
    if (valid && u > u_th) {
        uint32_t dst_i = atomicAdd(gt_write + row, 1u);
        if (dst_i < base_gt) {
            out_slots[out_row + dst_i]  = slot;
            out_pos[out_row + dst_i]    = logical_pos[idx];
            out_scores[out_row + dst_i] = sc;
        }
    }

    // 2) Exact ties (u == u_th) -> preserve exact ascending logical_pos order!
    //    For committed pages, tid = 0..255 is ALREADY strictly ascending logical_pos!
    //    For staged block (<= 16), sort ties by ascending logical_pos if needed via prefix mask.
    bool is_eq = valid && (u == u_th) && (eq_base < need_eq);
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    __shared__ uint32_t sm_wcnt[8];
    uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
    if (lane == 0u) sm_wcnt[warp] = __popc(ballot);
    __syncthreads();

    if (is_eq) {
        uint32_t in_blk_rank = 0u;
        if (!is_staged) {
            for (uint32_t w = 0u; w < warp; w++) in_blk_rank += sm_wcnt[w];
            uint32_t lower_mask = (1u << lane) - 1u;
            in_blk_rank += __popc(ballot & lower_mask);
        } else {
            // Staged block (<= 16 items): rank by exact ascending logical_pos!
            uint32_t my_pos = logical_pos[idx];
            for (uint32_t j = 0u; j < CTX_V6_MAX_M; j++) {
                if (j == tid) continue;
                uint64_t jidx = uint64_t(row) * max_local_keys +
                                uint64_t(blk) * CTX_V6_PAGE_TOKENS + j;
                if (phys_slots[jidx] != CTX_V6_INVALID_SLOT &&
                    float_to_ordered_u32(scores[jidx]) == u_th) {
                    uint32_t jp = logical_pos[jidx];
                    if (jp < my_pos || (jp == my_pos && j < tid)) in_blk_rank++;
                }
            }
        }
        uint32_t eq_rank = eq_base + in_blk_rank;
        if (eq_rank < need_eq) {
            uint32_t dst_i = base_gt + eq_rank;
            out_slots[out_row + dst_i]  = slot;
            out_pos[out_row + dst_i]    = logical_pos[idx];
            out_scores[out_row + dst_i] = sc;
        }
    }
}

// Pass 5: Exact 2048-Element Bitonic Sort in SMEM -> (score DESC, logical_pos ASC), 0 spills!
__global__ __launch_bounds__(1024, 1)
void dsa_bitonic_sort_2048_kernel(
    uint32_t* __restrict__ slots,
    uint32_t* __restrict__ pos,
    float* __restrict__ scores,
    const uint32_t* __restrict__ counts,
    uint32_t keep_k,
    uint32_t M)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..1023 (2 elements per thread = 2048!)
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
            sm_s[i]  = -FLT_MAX;
            sm_p[i]  = CTX_V6_INVALID_SLOT;
            sm_sl[i] = CTX_V6_INVALID_SLOT;
        }
    }
    __syncthreads();

    // Full 2048-element bitonic sort descending by (score DESC, pos ASC)
    for (uint32_t size = 2u; size <= 2048u; size <<= 1u) {
        for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
            uint32_t lo_mask = stride - 1u;
            uint32_t i0 = ((tid & ~lo_mask) << 1u) | (tid & lo_mask);
            uint32_t i1 = i0 | stride;
            bool asc = ((i0 & size) != 0u);  // size=2048 -> asc=false (descending overall!)
            float s0 = sm_s[i0], s1 = sm_s[i1];
            uint32_t p0 = sm_p[i0], p1 = sm_p[i1];
            bool first_worse = score_pos_better(s1, p1, s0, p0);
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

// ============================================================================
// 11. Exact 6-Rank Global Top-2048 Bitonic Merge Kernel (40 KB SMEM, 0 spills!)
//     Each rank supplies a sorted descending (score DESC, pos ASC) Top-2048 list.
//     Merges up to 6 ranks in 5 x 12-barrier bitonic merges (~6 us!).
// ============================================================================
__global__ __launch_bounds__(1024, 1)
void dsa_merge_6ranks_topk2048_kernel(
    const float* __restrict__ rank_scores,   // [M, num_ranks, keep_k]
    const uint32_t* __restrict__ rank_pos,   // [M, num_ranks, keep_k]
    const uint32_t* __restrict__ rank_slots, // [M, num_ranks, keep_k]
    const uint32_t* __restrict__ rank_counts,// [M, num_ranks]
    uint32_t num_ranks,
    uint32_t keep_k,
    uint32_t M,
    uint32_t* __restrict__ out_slots,
    uint32_t* __restrict__ out_pos,
    float* __restrict__ out_scores,
    uint32_t* __restrict__ out_counts)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..1023
    if (row >= M) return;

    // 4096 * (4 + 4 + 2) = 40,960 B <= 48 KB default SMEM!
    __shared__ float    sm_s[4096];
    __shared__ uint32_t sm_p[4096];
    __shared__ uint16_t sm_idx[4096];

    uint64_t row_base = uint64_t(row) * num_ranks * keep_k;

    // Load Rank 0 into sm[0..2047]
    uint32_t c0 = rank_counts[row * num_ranks + 0u];
    uint32_t total_valid = c0;
    for (uint32_t k = 0u; k < 2u; k++) {
        uint32_t i = tid + k * 1024u;
        if (i < c0 && i < keep_k) {
            sm_s[i]   = rank_scores[row_base + i];
            sm_p[i]   = rank_pos[row_base + i];
            sm_idx[i] = static_cast<uint16_t>(i);
        } else {
            sm_s[i]   = -FLT_MAX;
            sm_p[i]   = CTX_V6_INVALID_SLOT;
            sm_idx[i] = 0xFFFFu;
        }
    }
    __syncthreads();

    // Iteratively merge Ranks 1 .. num_ranks - 1 via exact bitonic half-cleaner + merge!
    for (uint32_t r = 1u; r < num_ranks; r++) {
        uint32_t cr = rank_counts[row * num_ranks + r];
        total_valid += cr;
        uint64_t rbase = row_base + uint64_t(r) * keep_k;

        // Place Rank r REVERSED into sm[2048..4095] -> [0..2047] desc + [2048..4095] asc = bitonic!
        for (uint32_t k = 0u; k < 2u; k++) {
            uint32_t i = tid + k * 1024u;
            uint32_t rev = 2047u - i;
            if (rev < cr && rev < keep_k) {
                sm_s[2048u + i]   = rank_scores[rbase + rev];
                sm_p[2048u + i]   = rank_pos[rbase + rev];
                sm_idx[2048u + i] = static_cast<uint16_t>(r * keep_k + rev);
            } else {
                sm_s[2048u + i]   = -FLT_MAX;
                sm_p[2048u + i]   = CTX_V6_INVALID_SLOT;
                sm_idx[2048u + i] = 0xFFFFu;
            }
        }
        __syncthreads();

        // Step A: Half-cleaner (stride 2048): puts exact Top-2048 (unordered bitonic) into [0..2047]!
        for (uint32_t k = 0u; k < 2u; k++) {
            uint32_t i0 = tid + k * 1024u;
            uint32_t i1 = i0 + 2048u;
            if (score_pos_better(sm_s[i1], sm_p[i1], sm_s[i0], sm_p[i0])) {
                float ts = sm_s[i0]; sm_s[i0] = sm_s[i1]; sm_s[i1] = ts;
                uint32_t tp = sm_p[i0]; sm_p[i0] = sm_p[i1]; sm_p[i1] = tp;
                uint16_t ti = sm_idx[i0]; sm_idx[i0] = sm_idx[i1]; sm_idx[i1] = ti;
            }
        }
        __syncthreads();

        // Step B: Bitonic merge ONLY on [0..2047] (stride = 1024 -> 1 = 11 barriers!) -> sorted DESC!
        for (uint32_t stride = 1024u; stride > 0u; stride >>= 1u) {
            uint32_t lo_mask = stride - 1u;
            uint32_t i0 = ((tid & ~lo_mask) << 1u) | (tid & lo_mask);
            uint32_t i1 = i0 | stride;
            if (score_pos_better(sm_s[i1], sm_p[i1], sm_s[i0], sm_p[i0])) {
                float ts = sm_s[i0]; sm_s[i0] = sm_s[i1]; sm_s[i1] = ts;
                uint32_t tp = sm_p[i0]; sm_p[i0] = sm_p[i1]; sm_p[i1] = tp;
                uint16_t ti = sm_idx[i0]; sm_idx[i0] = sm_idx[i1]; sm_idx[i1] = ti;
            }
            __syncthreads();
        }
    }

    uint64_t obase = uint64_t(row) * keep_k;
    for (uint32_t k = 0u; k < 2u; k++) {
        uint32_t i = tid + k * 1024u;
        if (i < keep_k) {
            uint16_t src_i = sm_idx[i];
            out_scores[obase + i] = sm_s[i];
            out_pos[obase + i]    = sm_p[i];
            out_slots[obase + i]  = (src_i != 0xFFFFu) ? rank_slots[row_base + src_i]
                                                       : CTX_V6_INVALID_SLOT;
        }
    }
    if (tid == 0u) {
        out_counts[row] = (total_valid < keep_k) ? total_valid : keep_k;
    }
}

// ============================================================================
// 12. Strided Single-Seq & Multi-Seq Batched Exact DSA Top-2048 Pipeline
// ============================================================================
template <bool Batched>
__device__ __forceinline__ CtxV6BatchDsaSeqDesc load_dsa_seq_desc(
    const CtxV6BatchDsaSeqDesc* __restrict__ seq_descs,
    const uint32_t* __restrict__ row_seq_map,
    uint32_t num_seqs,
    uint32_t row,
    CtxV6BatchDsaSeqDesc single_desc)
{
    if (!Batched) return single_desc;
    uint32_t si = row_seq_map[row];
    return (si < num_seqs) ? seq_descs[si] : CtxV6BatchDsaSeqDesc{};
}

__host__ __device__ __forceinline__ uint32_t dsa_seq_staged_blks(const CtxV6BatchDsaSeqDesc& d) {
    return (d.include_staged && d.d_stage_dsa != nullptr && d.staged_count > 0u)
        ? ((d.staged_count + CTX_V6_PAGE_TOKENS - 1u) >> CTX_V6_PAGE_SHIFT)
        : 0u;
}

template <bool Batched>
__global__ __launch_bounds__(256, 2)
void dsa_strided_batched_score_kernel(
    const __nv_bfloat16* __restrict__ dsa_layer_base,
    uint64_t dsa_page_stride_elems,
    uint32_t max_local_pages,
    const CtxV6BatchDsaSeqDesc* __restrict__ seq_descs,
    const uint32_t* __restrict__ row_seq_map,
    uint32_t num_seqs,
    CtxV6BatchDsaSeqDesc single_desc,
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ head_w_bf16,
    const float* __restrict__ head_w_f32,
    uint32_t total_rows,
    uint32_t max_keys_cap,
    float* __restrict__ out_scores,
    uint32_t* __restrict__ out_logical_pos,
    uint32_t* __restrict__ out_phys_slots)
{
    uint32_t row = blockIdx.y;
    uint32_t blk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= total_rows) return;

    __shared__ CtxV6BatchDsaSeqDesc sm_desc;
    __shared__ uint32_t sm_r_in_seq;
    __shared__ uint32_t sm_st_blks;
    __shared__ uint32_t sm_mask;
    if (tid == 0u) {
        sm_desc = load_dsa_seq_desc<Batched>(seq_descs, row_seq_map, num_seqs, row, single_desc);
        sm_st_blks = dsa_seq_staged_blks(sm_desc);
        const uint32_t global_row = row + (Batched ? single_desc.row_start : 0u);
        uint32_t r_in = global_row >= sm_desc.row_start ? global_row - sm_desc.row_start : 0u;
        sm_r_in_seq = r_in;
        sm_mask = (sm_desc.d_ancestor_mask != nullptr && r_in < sm_desc.row_count)
            ? sm_desc.d_ancestor_mask[r_in]
            : 0u;
    }
    __syncthreads();

    if (!sm_desc.need_dsa || sm_r_in_seq >= sm_desc.row_count) return;
    if (blk >= sm_desc.num_owned_pages + sm_st_blks) return;

    __shared__ __nv_bfloat16 sm_q[CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM];
    __shared__ __nv_bfloat16 sm_k[16u * CTX_V6_DSA_DIM];
    __shared__ float         sm_w[CTX_V6_DSA_HEADS];

    const uint4* qp4 = reinterpret_cast<const uint4*>(
        q_idx + uint64_t(row) * (CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM));
    uint4* smq4 = reinterpret_cast<uint4*>(sm_q);
    smq4[tid]        = __ldg(qp4 + tid);
    smq4[tid + 256u] = __ldg(qp4 + tid + 256u);
    if (tid < CTX_V6_DSA_HEADS) {
        sm_w[tid] = head_w_bf16
            ? __bfloat162float(head_w_bf16[uint64_t(row) * CTX_V6_DSA_HEADS + tid])
            : head_w_f32[uint64_t(row) * CTX_V6_DSA_HEADS + tid];
    }
    __syncthreads();

    const uint32_t k_local = tid >> 4u;
    const uint32_t sub     = tid & 15u;
    const uint64_t row_out_base = uint64_t(row) * max_keys_cap;
    const uint64_t stride_elems = (dsa_page_stride_elems > 0ull)
        ? dsa_page_stride_elems
        : (uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_DSA_DIM);
    uint4* smk4 = reinterpret_cast<uint4*>(sm_k);

    bool is_staged_blk = (blk >= sm_desc.num_owned_pages);
    if (!is_staged_blk) {
        uint32_t lp = sm_desc.d_owned_logical_pages
            ? sm_desc.d_owned_logical_pages[blk]
            : blk;
        uint32_t page_start = lp << CTX_V6_PAGE_SHIFT;
        uint32_t valid = 0u;
        if (sm_desc.committed_kv_len > page_start) {
            uint32_t rem = sm_desc.committed_kv_len - page_start;
            valid = (rem < CTX_V6_PAGE_TOKENS) ? rem : CTX_V6_PAGE_TOKENS;
        }
        uint32_t phys = (sm_desc.d_local_page_table != nullptr && lp < sm_desc.max_logical_pages)
            ? sm_desc.d_local_page_table[lp]
            : CTX_V6_INVALID_SLOT;
        if (phys >= max_local_pages || dsa_layer_base == nullptr) valid = 0u;
        const __nv_bfloat16* page_ptr = (valid > 0u)
            ? (dsa_layer_base + uint64_t(phys) * stride_elems)
            : nullptr;

        for (uint32_t t0 = 0u; t0 < CTX_V6_PAGE_TOKENS; t0 += 16u) {
            uint32_t k_in = t0 + k_local;
            if (k_in < valid) {
                const uint4* kp4 = reinterpret_cast<const uint4*>(
                    page_ptr + uint64_t(t0) * CTX_V6_DSA_DIM);
                smk4[tid] = __ldg(kp4 + tid);
            } else {
                smk4[tid] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            uint32_t key_idx = blk * CTX_V6_PAGE_TOKENS + k_in;
            if (key_idx < max_keys_cap) {
                uint64_t oi = row_out_base + key_idx;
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
                    for (uint32_t h = 0u; h < CTX_V6_DSA_HEADS; h++) {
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
                        dot = halfwarp_sum_f32(dot);
                        if (sub == 0u) total = fmaf(fmaxf(dot, 0.0f), sm_w[h], total);
                    }
                    if (sub == 0u) {
                        uint32_t lpos = page_start + k_in;
                        out_scores[oi]      = total;
                        out_logical_pos[oi] = lpos;
                        out_phys_slots[oi]  = lpos;
                    }
                } else if (sub == 0u) {
                    out_scores[oi]      = -FLT_MAX;
                    out_logical_pos[oi] = CTX_V6_INVALID_SLOT;
                    out_phys_slots[oi]  = CTX_V6_INVALID_SLOT;
                }
            }
            __syncthreads();
        }
    } else {
        uint32_t st_blk = blk - sm_desc.num_owned_pages;
        uint32_t s0     = st_blk * CTX_V6_PAGE_TOKENS;
        for (uint32_t t0 = 0u; t0 < CTX_V6_PAGE_TOKENS; t0 += 16u) {
            uint32_t k_in_page = t0 + k_local;
            uint32_t k_in      = s0 + k_in_page;
            bool k_ok = (k_in < sm_desc.staged_count) &&
                ((sm_desc.d_ancestor_mask != nullptr)
                     ? ((k_in < 32u) && (((sm_mask >> k_in) & 1u) != 0u))
                     : (k_in <= sm_r_in_seq));
            if (k_ok) {
                const uint4* kp4 = reinterpret_cast<const uint4*>(
                    sm_desc.d_stage_dsa + uint64_t(s0 + t0) * CTX_V6_DSA_DIM);
                smk4[tid] = __ldg(kp4 + tid);
            } else {
                smk4[tid] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            uint32_t key_idx = blk * CTX_V6_PAGE_TOKENS + k_in_page;
            if (key_idx < max_keys_cap) {
                uint64_t oi = row_out_base + key_idx;
                if (k_ok) {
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
                    for (uint32_t h = 0u; h < CTX_V6_DSA_HEADS; h++) {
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
                        dot = halfwarp_sum_f32(dot);
                        if (sub == 0u) total = fmaf(fmaxf(dot, 0.0f), sm_w[h], total);
                    }
                    if (sub == 0u) {
                        uint32_t dep = sm_desc.d_node_depths ? sm_desc.d_node_depths[k_in] : k_in;
                        out_scores[oi]      = total;
                        out_logical_pos[oi] = sm_desc.committed_kv_len + dep;
                        out_phys_slots[oi]  = CTX_V6_STAGED_BIT | k_in;
                    }
                } else if (sub == 0u) {
                    out_scores[oi]      = -FLT_MAX;
                    out_logical_pos[oi] = CTX_V6_INVALID_SLOT;
                    out_phys_slots[oi]  = CTX_V6_INVALID_SLOT;
                }
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256, 4)
void dsa_strided_zero_meta_kernel(
    uint32_t total_rows,
    uint32_t keep_k,
    uint32_t* __restrict__ hist_gmem,
    uint32_t* __restrict__ meta_gmem)
{
    uint32_t row = blockIdx.y;
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (row >= total_rows) return;
    if (idx < 2048u) hist_gmem[uint64_t(row) * 2048u + idx] = 0u;
    if (idx == 0u) meta_gmem[uint64_t(row) * 4u + 0u] = 0u;
    if (idx == 1u) meta_gmem[uint64_t(row) * 4u + 1u] = keep_k;
    if (idx == 2u) meta_gmem[uint64_t(row) * 4u + 2u] = 0u;
    if (idx == 3u) meta_gmem[uint64_t(row) * 4u + 3u] = 0u;
}

template <int PASS, bool Batched>
__global__ __launch_bounds__(256, 2)
void dsa_strided_hist_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ phys_slots,
    const CtxV6BatchDsaSeqDesc* __restrict__ seq_descs,
    const uint32_t* __restrict__ row_seq_map,
    uint32_t num_seqs,
    CtxV6BatchDsaSeqDesc single_desc,
    uint32_t total_rows,
    uint32_t max_keys_cap,
    uint32_t keep_k,
    uint32_t* __restrict__ hist_gmem,
    uint32_t* __restrict__ meta_gmem)
{
    uint32_t row = blockIdx.y;
    uint32_t t   = blockIdx.x;
    uint32_t sg  = gridDim.x;
    uint32_t tid = threadIdx.x;
    if (row >= total_rows) return;

    __shared__ CtxV6BatchDsaSeqDesc sm_desc;
    __shared__ uint32_t sm_seq_blks;
    __shared__ uint32_t sm_pivot;
    __shared__ uint32_t sm_skip;
    __shared__ uint32_t sm_wsum[8];
    if (tid == 0u) {
        sm_desc = load_dsa_seq_desc<Batched>(seq_descs, row_seq_map, num_seqs, row, single_desc);
        uint32_t blks = sm_desc.num_owned_pages + dsa_seq_staged_blks(sm_desc);
        uint32_t cap_blks = max_keys_cap >> CTX_V6_PAGE_SHIFT;
        if (blks > cap_blks) blks = cap_blks;
        sm_seq_blks = blks;
        sm_pivot    = meta_gmem[uint64_t(row) * 4u + 0u];
        uint32_t nv = meta_gmem[uint64_t(row) * 4u + 3u];
        sm_skip     = (!sm_desc.need_dsa) || (PASS > 1 && nv <= keep_k) ? 1u : 0u;
    }
    __syncthreads();
    if (sm_skip) return;

    uint32_t b0 = static_cast<uint32_t>((uint64_t(t) * sm_seq_blks) / sg);
    uint32_t b1 = static_cast<uint32_t>((uint64_t(t + 1u) * sm_seq_blks) / sg);
    uint32_t* row_hist = hist_gmem + uint64_t(row) * 2048u;
    uint64_t row_base  = uint64_t(row) * max_keys_cap;
    uint32_t local_valid = 0u;
    uint32_t p1 = sm_pivot >> 21u;
    uint32_t p2 = sm_pivot >> 10u;

    for (uint32_t blk = b0; blk < b1; blk++) {
        uint32_t key_idx = blk * CTX_V6_PAGE_TOKENS + tid;
        if (key_idx >= max_keys_cap) continue;
        uint64_t idx = row_base + key_idx;
        if (phys_slots[idx] == CTX_V6_INVALID_SLOT) continue;
        uint32_t u = float_to_ordered_u32(scores[idx]);
        if (PASS == 1) {
            local_valid++;
            atomicAdd(row_hist + (u >> 21u), 1u);
        } else if (PASS == 2) {
            if ((u >> 21u) == p1) atomicAdd(row_hist + ((u >> 10u) & 2047u), 1u);
        } else {
            if ((u >> 10u) == p2) atomicAdd(row_hist + (u & 1023u), 1u);
        }
    }

    if (PASS == 1) {
        uint32_t warp = tid >> 5u;
        uint32_t lane = tid & 31u;
        uint32_t v = local_valid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) sm_wsum[warp] = v;
        __syncthreads();
        if (tid == 0u) {
            uint32_t tot = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; w++) tot += sm_wsum[w];
            if (tot > 0u) atomicAdd(meta_gmem + uint64_t(row) * 4u + 3u, tot);
        }
    }
}

template <int PASS, bool Batched>
__global__ __launch_bounds__(256, 2)
void dsa_strided_pivot_zero_kernel(
    const CtxV6BatchDsaSeqDesc* __restrict__ seq_descs,
    const uint32_t* __restrict__ row_seq_map,
    uint32_t num_seqs,
    CtxV6BatchDsaSeqDesc single_desc,
    uint32_t total_rows,
    uint32_t keep_k,
    uint32_t* __restrict__ hist_gmem,
    uint32_t* __restrict__ meta_gmem)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= total_rows) return;

    __shared__ uint32_t sm_skip;
    __shared__ uint32_t sm_h[2048];
    uint32_t* meta = meta_gmem + uint64_t(row) * 4u;
    if (tid == 0u) {
        CtxV6BatchDsaSeqDesc d = load_dsa_seq_desc<Batched>(seq_descs, row_seq_map, num_seqs, row, single_desc);
        sm_skip = (!d.need_dsa || meta[3] <= keep_k) ? 1u : 0u;
    }
    __syncthreads();
    if (sm_skip) return;

    constexpr uint32_t NB = (PASS < 3) ? 2048u : 1024u;
    constexpr uint32_t SH = (PASS == 1) ? 21u : ((PASS == 2) ? 10u : 0u);
    uint32_t* hp = hist_gmem + uint64_t(row) * 2048u;
    for (uint32_t b = tid; b < NB; b += 256u) sm_h[b] = hp[b];
    __syncthreads();

    if (PASS < 3) {
        for (uint32_t b = tid; b < 2048u; b += 256u) hp[b] = 0u;
    }
    if (tid == 0u) {
        uint32_t rem = meta[1];
        uint32_t above = 0u;
        uint32_t chosen = 0u;
        for (int b = int(NB) - 1; b >= 0; b--) {
            uint32_t c = sm_h[b];
            if (above + c >= rem) {
                chosen = uint32_t(b);
                break;
            }
            above += c;
        }
        meta[0] |= (chosen << SH);
        meta[1]  = (PASS < 3) ? ((rem > above) ? (rem - above) : 1u) : 0u;
        meta[2] += above;
    }
}

template <bool Batched>
__global__ __launch_bounds__(256, 2)
void dsa_strided_count_eq_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ phys_slots,
    const CtxV6BatchDsaSeqDesc* __restrict__ seq_descs,
    const uint32_t* __restrict__ row_seq_map,
    uint32_t num_seqs,
    CtxV6BatchDsaSeqDesc single_desc,
    uint32_t total_rows,
    uint32_t max_keys_cap,
    uint32_t keep_k,
    uint32_t* __restrict__ hist_gmem,
    const uint32_t* __restrict__ meta_gmem,
    uint32_t* __restrict__ out_counts)
{
    uint32_t row = blockIdx.y;
    uint32_t t   = blockIdx.x;
    uint32_t sg  = gridDim.x;
    uint32_t tid = threadIdx.x;
    if (row >= total_rows) return;

    __shared__ CtxV6BatchDsaSeqDesc sm_desc;
    __shared__ uint32_t sm_seq_blks;
    __shared__ uint32_t sm_pivot;
    __shared__ uint32_t sm_all_fit;
    __shared__ uint32_t sm_wcnt[8];
    if (tid == 0u) {
        sm_desc = load_dsa_seq_desc<Batched>(seq_descs, row_seq_map, num_seqs, row, single_desc);
        uint32_t blks = sm_desc.num_owned_pages + dsa_seq_staged_blks(sm_desc);
        uint32_t cap_blks = max_keys_cap >> CTX_V6_PAGE_SHIFT;
        if (blks > cap_blks) blks = cap_blks;
        sm_seq_blks = blks;
        sm_pivot    = meta_gmem[uint64_t(row) * 4u + 0u];
        sm_all_fit  = (meta_gmem[uint64_t(row) * 4u + 3u] <= keep_k) ? 1u : 0u;
    }
    __syncthreads();

    if (!sm_desc.need_dsa) {
        if (t == 0u && tid == 0u) out_counts[row] = 0u;
        return;
    }

    uint32_t b0 = static_cast<uint32_t>((uint64_t(t) * sm_seq_blks) / sg);
    uint32_t b1 = static_cast<uint32_t>((uint64_t(t + 1u) * sm_seq_blks) / sg);
    uint64_t row_base = uint64_t(row) * max_keys_cap;
    uint32_t cnt = 0u;

    for (uint32_t blk = b0; blk < b1; blk++) {
        uint32_t key_idx = blk * CTX_V6_PAGE_TOKENS + tid;
        if (key_idx >= max_keys_cap) continue;
        uint64_t idx = row_base + key_idx;
        if (phys_slots[idx] != CTX_V6_INVALID_SLOT &&
            (sm_all_fit || float_to_ordered_u32(scores[idx]) == sm_pivot)) {
            cnt++;
        }
    }

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, off);
    if (lane == 0u) sm_wcnt[warp] = cnt;
    __syncthreads();
    if (tid == 0u) {
        uint32_t tot = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; w++) tot += sm_wcnt[w];
        hist_gmem[uint64_t(row) * 2048u + t] = tot;
    }
}

template <bool Batched>
__global__ __launch_bounds__(256, 2)
void dsa_strided_scan_eq_kernel(
    const CtxV6BatchDsaSeqDesc* __restrict__ seq_descs,
    const uint32_t* __restrict__ row_seq_map,
    uint32_t num_seqs,
    CtxV6BatchDsaSeqDesc single_desc,
    uint32_t sg,
    uint32_t total_rows,
    uint32_t keep_k,
    uint32_t* __restrict__ hist_gmem,
    uint32_t* __restrict__ meta_gmem,
    uint32_t* __restrict__ out_counts)
{
    uint32_t row = blockIdx.x;
    if (row >= total_rows || threadIdx.x != 0u) return;

    CtxV6BatchDsaSeqDesc d = load_dsa_seq_desc<Batched>(seq_descs, row_seq_map, num_seqs, row, single_desc);
    if (!d.need_dsa) {
        out_counts[row] = 0u;
        return;
    }

    uint32_t* row_hist = hist_gmem + uint64_t(row) * 2048u;
    uint32_t* meta     = meta_gmem + uint64_t(row) * 4u;
    uint32_t run = 0u;
    for (uint32_t t = 0u; t < sg; t++) {
        uint32_t c = row_hist[t];
        row_hist[t] = run;
        run += c;
    }
    bool all_fit = (meta[3] <= keep_k);
    if (all_fit) {
        out_counts[row] = (run < keep_k) ? run : keep_k;
    } else {
        uint32_t avail = meta[2] + run;
        out_counts[row] = (avail < keep_k) ? avail : keep_k;
    }
    meta[1] = 0u;  // Reset gt_write cursor
}

template <bool Batched>
__global__ __launch_bounds__(256, 2)
void dsa_strided_extract_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ logical_pos,
    const uint32_t* __restrict__ phys_slots,
    const CtxV6BatchDsaSeqDesc* __restrict__ seq_descs,
    const uint32_t* __restrict__ row_seq_map,
    uint32_t num_seqs,
    CtxV6BatchDsaSeqDesc single_desc,
    uint32_t total_rows,
    uint32_t max_keys_cap,
    uint32_t keep_k,
    const uint32_t* __restrict__ hist_gmem,
    uint32_t* __restrict__ meta_gmem,
    uint32_t* __restrict__ out_slots,
    uint32_t* __restrict__ out_pos,
    float* __restrict__ out_scores)
{
    uint32_t row = blockIdx.y;
    uint32_t t   = blockIdx.x;
    uint32_t sg  = gridDim.x;
    uint32_t tid = threadIdx.x;
    if (row >= total_rows) return;

    __shared__ CtxV6BatchDsaSeqDesc sm_desc;
    __shared__ uint32_t sm_seq_blks;
    __shared__ uint32_t sm_pivot;
    __shared__ uint32_t sm_all_fit;
    __shared__ uint32_t sm_base_gt;
    __shared__ uint32_t sm_need_eq;
    __shared__ uint32_t sm_eq_cur;
    __shared__ uint32_t sm_wcnt[8];
    __shared__ uint32_t sm_gt_base;
    __shared__ uint32_t sm_eq_tot;
    __shared__ uint32_t sm_st_pos[32];
    __shared__ uint32_t sm_st_eq[32];

    if (tid == 0u) {
        sm_desc = load_dsa_seq_desc<Batched>(seq_descs, row_seq_map, num_seqs, row, single_desc);
        uint32_t blks = sm_desc.num_owned_pages + dsa_seq_staged_blks(sm_desc);
        uint32_t cap_blks = max_keys_cap >> CTX_V6_PAGE_SHIFT;
        if (blks > cap_blks) blks = cap_blks;
        sm_seq_blks = blks;
        const uint32_t* meta = meta_gmem + uint64_t(row) * 4u;
        sm_pivot   = meta[0];
        sm_all_fit = (meta[3] <= keep_k) ? 1u : 0u;
        sm_base_gt = sm_all_fit ? 0u : meta[2];
        sm_need_eq = sm_all_fit ? keep_k : ((keep_k > sm_base_gt) ? (keep_k - sm_base_gt) : 0u);
        sm_eq_cur  = hist_gmem[uint64_t(row) * 2048u + t];
    }
    __syncthreads();
    if (!sm_desc.need_dsa) return;

    uint32_t b0 = static_cast<uint32_t>((uint64_t(t) * sm_seq_blks) / sg);
    uint32_t b1 = static_cast<uint32_t>((uint64_t(t + 1u) * sm_seq_blks) / sg);
    uint64_t row_base = uint64_t(row) * max_keys_cap;
    uint64_t out_row  = uint64_t(row) * keep_k;
    uint32_t warp     = tid >> 5u;
    uint32_t lane     = tid & 31u;
    uint32_t eq_cur   = sm_eq_cur;
    bool staged_tree_depth = (sm_desc.d_ancestor_mask != nullptr &&
                              sm_desc.d_node_depths != nullptr &&
                              sm_desc.staged_count <= 32u);

    for (uint32_t blk = b0; blk < b1; blk++) {
        uint32_t key_idx = blk * CTX_V6_PAGE_TOKENS + tid;
        bool valid = (key_idx < max_keys_cap);
        uint64_t idx = row_base + key_idx;
        uint32_t slot = valid ? phys_slots[idx] : CTX_V6_INVALID_SLOT;
        valid = valid && (slot != CTX_V6_INVALID_SLOT);
        float sc = valid ? scores[idx] : -FLT_MAX;
        uint32_t u = valid ? float_to_ordered_u32(sc) : 0u;

        if (!sm_all_fit) {
            bool is_gt = valid && (u > sm_pivot);
            uint32_t gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
            if (lane == 0u) sm_wcnt[warp] = __popc(gt_ballot);
            __syncthreads();
            if (tid == 0u) {
                uint32_t blk_gt = 0u;
#pragma unroll
                for (uint32_t w = 0u; w < 8u; w++) blk_gt += sm_wcnt[w];
                sm_gt_base = (blk_gt > 0u)
                    ? atomicAdd(meta_gmem + uint64_t(row) * 4u + 1u, blk_gt)
                    : 0u;
            }
            __syncthreads();
            if (is_gt) {
                uint32_t in_blk_gt = 0u;
                for (uint32_t w = 0u; w < warp; w++) in_blk_gt += sm_wcnt[w];
                in_blk_gt += __popc(gt_ballot & ((1u << lane) - 1u));
                uint32_t dst_i = sm_gt_base + in_blk_gt;
                if (dst_i < sm_base_gt) {
                    out_slots[out_row + dst_i]  = slot;
                    out_pos[out_row + dst_i]    = logical_pos[idx];
                    out_scores[out_row + dst_i] = sc;
                }
            }
            __syncthreads();
        }

        if (eq_cur < sm_need_eq) {
            bool is_eq = valid && (sm_all_fit || u == sm_pivot);
            uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (lane == 0u) sm_wcnt[warp] = __popc(eq_ballot);
            bool use_tree_tie = (blk >= sm_desc.num_owned_pages) && staged_tree_depth;
            if (use_tree_tie && tid < 32u) {
                sm_st_pos[tid] = is_eq ? logical_pos[idx] : CTX_V6_INVALID_SLOT;
                sm_st_eq[tid]  = is_eq ? 1u : 0u;
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t blk_eq = 0u;
#pragma unroll
                for (uint32_t w = 0u; w < 8u; w++) blk_eq += sm_wcnt[w];
                sm_eq_tot = blk_eq;
            }
            __syncthreads();
            if (is_eq) {
                uint32_t in_blk_rank = 0u;
                if (use_tree_tie && tid < 32u) {
                    uint32_t my_p = sm_st_pos[tid];
                    for (uint32_t j = 0u; j < 32u; j++) {
                        if (j != tid && sm_st_eq[j]) {
                            uint32_t jp = sm_st_pos[j];
                            if (jp < my_p || (jp == my_p && j < tid)) in_blk_rank++;
                        }
                    }
                } else {
                    for (uint32_t w = 0u; w < warp; w++) in_blk_rank += sm_wcnt[w];
                    in_blk_rank += __popc(eq_ballot & ((1u << lane) - 1u));
                }
                uint32_t eq_rank = eq_cur + in_blk_rank;
                if (eq_rank < sm_need_eq) {
                    uint32_t dst_i = sm_base_gt + eq_rank;
                    out_slots[out_row + dst_i]  = slot;
                    out_pos[out_row + dst_i]    = logical_pos[idx];
                    out_scores[out_row + dst_i] = sc;
                }
            }
            eq_cur += sm_eq_tot;
            __syncthreads();
        }
    }
}

template <bool Batched>
__global__ __launch_bounds__(1024, 1)
void dsa_strided_allfit_sort_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ logical_pos,
    const uint32_t* __restrict__ phys_slots,
    const CtxV6BatchDsaSeqDesc* __restrict__ seq_descs,
    const uint32_t* __restrict__ row_seq_map,
    uint32_t num_seqs,
    CtxV6BatchDsaSeqDesc single_desc,
    uint32_t total_rows,
    uint32_t max_blks,
    uint32_t max_keys_cap,
    uint32_t keep_k,
    uint32_t* __restrict__ out_slots,
    uint32_t* __restrict__ out_pos,
    float* __restrict__ out_scores,
    uint32_t* __restrict__ out_counts)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..1023 (2 elements per thread = 2048!)
    if (row >= total_rows) return;

    __shared__ CtxV6BatchDsaSeqDesc sm_desc;
    __shared__ uint32_t sm_active;
    __shared__ uint32_t sm_n_slots;
    __shared__ uint32_t sm_wcnt[32];
    __shared__ float    sm_s[2048];
    __shared__ uint32_t sm_p[2048];
    __shared__ uint32_t sm_sl[2048];

    if (tid == 0u) {
        sm_desc = load_dsa_seq_desc<Batched>(seq_descs, row_seq_map, num_seqs, row, single_desc);
        const uint32_t global_row = row + (Batched ? single_desc.row_start : 0u);
        bool ok = sm_desc.need_dsa && global_row >= sm_desc.row_start &&
                  global_row - sm_desc.row_start < sm_desc.row_count;
        sm_active = ok ? 1u : 0u;
        uint32_t blks = sm_desc.num_owned_pages + dsa_seq_staged_blks(sm_desc);
        uint32_t cap_blks = max_keys_cap >> CTX_V6_PAGE_SHIFT;
        if (blks > max_blks) blks = max_blks;
        if (blks > cap_blks) blks = cap_blks;
        uint32_t ns = blks << CTX_V6_PAGE_SHIFT;
        if (ns > keep_k) ns = keep_k;
        sm_n_slots = ns;
    }
    __syncthreads();

    uint64_t out_base = uint64_t(row) * keep_k;
    if (!sm_active || sm_n_slots == 0u) {
        for (uint32_t k = 0u; k < 2u; k++) {
            uint32_t i = tid + k * 1024u;
            if (i < keep_k) {
                out_scores[out_base + i] = -FLT_MAX;
                out_pos[out_base + i]    = CTX_V6_INVALID_SLOT;
                out_slots[out_base + i]  = CTX_V6_INVALID_SLOT;
            }
        }
        if (tid == 0u) out_counts[row] = 0u;
        return;
    }

    uint64_t row_base = uint64_t(row) * max_keys_cap;
    uint32_t n_slots  = sm_n_slots;
    uint32_t local_valid = 0u;
    for (uint32_t k = 0u; k < 2u; k++) {
        uint32_t i = tid + k * 1024u;
        if (i < n_slots) {
            uint32_t sl = phys_slots[row_base + i];
            if (sl != CTX_V6_INVALID_SLOT) {
                sm_s[i]  = scores[row_base + i];
                sm_p[i]  = logical_pos[row_base + i];
                sm_sl[i] = sl;
                local_valid++;
                continue;
            }
        }
        sm_s[i]  = -FLT_MAX;
        sm_p[i]  = CTX_V6_INVALID_SLOT;
        sm_sl[i] = CTX_V6_INVALID_SLOT;
    }

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t wsum = local_valid;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
    if (lane == 0u) sm_wcnt[warp] = wsum;
    __syncthreads();

    if (warp == 0u) {
        uint32_t v = sm_wcnt[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) out_counts[row] = (v < keep_k) ? v : keep_k;
    }

    // Exact 2048-element bitonic sort descending by (score DESC, logical_pos ASC)
    for (uint32_t size = 2u; size <= 2048u; size <<= 1u) {
        for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
            uint32_t lo_mask = stride - 1u;
            uint32_t i0 = ((tid & ~lo_mask) << 1u) | (tid & lo_mask);
            uint32_t i1 = i0 | stride;
            bool asc = ((i0 & size) != 0u);  // size=2048 -> asc=false (descending overall!)
            float s0 = sm_s[i0], s1 = sm_s[i1];
            uint32_t p0 = sm_p[i0], p1 = sm_p[i1];
            bool first_worse = score_pos_better(s1, p1, s0, p0);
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
            out_scores[out_base + i] = sm_s[i];
            out_pos[out_base + i]    = sm_p[i];
            out_slots[out_base + i]  = sm_sl[i];
        }
    }
}

template <bool Batched>
static KimiFastStatus launch_dsa_strided_pipeline(
    const __nv_bfloat16* d_dsa_layer_base,
    uint64_t dsa_page_stride_elems,
    uint32_t max_local_pages,
    const CtxV6BatchDsaSeqDesc* d_seq_descs,
    const uint32_t* d_row_seq_map,
    uint32_t num_seqs,
    CtxV6BatchDsaSeqDesc single_desc,
    uint32_t total_rows,
    uint32_t max_blks,
    const __nv_bfloat16* d_q_idx,
    const __nv_bfloat16* d_head_w_bf16,
    const float* d_head_w_f32,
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
    if (total_rows == 0u || keep_k == 0u || keep_k > CTX_V6_DSA_KEEP) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (!d_q_idx || (!d_head_w_bf16 && !d_head_w_f32) ||
        !d_scr_scores || !d_scr_pos || !d_scr_slots || !d_scr_hist || !d_scr_meta ||
        !d_out_slots || !d_out_pos || !d_out_scores || !d_out_counts) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (Batched && (!d_seq_descs || !d_row_seq_map || num_seqs == 0u)) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    uint32_t cap_blks = max_keys_cap >> CTX_V6_PAGE_SHIFT;
    if (max_blks == 0u || cap_blks == 0u) {
        cudaMemsetAsync(d_out_counts, 0, uint64_t(total_rows) * sizeof(uint32_t), stream);
        return (cudaGetLastError() == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
    }
    if (max_blks > cap_blks) return KIMI_FAST_ERR_OOM;

    dim3 g_score(max_blks, total_rows);
    dsa_strided_batched_score_kernel<Batched><<<g_score, 256, 0, stream>>>(
        d_dsa_layer_base, dsa_page_stride_elems, max_local_pages,
        d_seq_descs, d_row_seq_map, num_seqs, single_desc,
        d_q_idx, d_head_w_bf16, d_head_w_f32,
        total_rows, max_keys_cap, d_scr_scores, d_scr_pos, d_scr_slots);

    // Direct-emit all-fit fast path when every local key fits in keep_k (<= 8 local blocks = <= 12K sharded):
    // replaces the 10-kernel radix histogram/pivot/extract pipeline + separate sort with 1 fused SMEM sort!
    if ((max_blks * CTX_V6_PAGE_TOKENS <= keep_k)) {
        dsa_strided_allfit_sort_kernel<Batched><<<total_rows, 1024, 0, stream>>>(
            d_scr_scores, d_scr_pos, d_scr_slots,
            d_seq_descs, d_row_seq_map, num_seqs, single_desc,
            total_rows, max_blks, max_keys_cap, keep_k,
            d_out_slots, d_out_pos, d_out_scores, d_out_counts);
        return (cudaGetLastError() == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
    }

    uint32_t sg = (max_blks < 48u) ? max_blks : 48u;
    if (sg == 0u) sg = 1u;
    dim3 g_zero(8u, total_rows);
    dim3 g_tiles(sg, total_rows);

    dsa_strided_zero_meta_kernel<<<g_zero, 256, 0, stream>>>(
        total_rows, keep_k, d_scr_hist, d_scr_meta);

    dsa_strided_hist_kernel<1, Batched><<<g_tiles, 256, 0, stream>>>(
        d_scr_scores, d_scr_slots, d_seq_descs, d_row_seq_map, num_seqs, single_desc,
        total_rows, max_keys_cap, keep_k, d_scr_hist, d_scr_meta);
    dsa_strided_pivot_zero_kernel<1, Batched><<<total_rows, 256, 0, stream>>>(
        d_seq_descs, d_row_seq_map, num_seqs, single_desc,
        total_rows, keep_k, d_scr_hist, d_scr_meta);

    dsa_strided_hist_kernel<2, Batched><<<g_tiles, 256, 0, stream>>>(
        d_scr_scores, d_scr_slots, d_seq_descs, d_row_seq_map, num_seqs, single_desc,
        total_rows, max_keys_cap, keep_k, d_scr_hist, d_scr_meta);
    dsa_strided_pivot_zero_kernel<2, Batched><<<total_rows, 256, 0, stream>>>(
        d_seq_descs, d_row_seq_map, num_seqs, single_desc,
        total_rows, keep_k, d_scr_hist, d_scr_meta);

    dsa_strided_hist_kernel<3, Batched><<<g_tiles, 256, 0, stream>>>(
        d_scr_scores, d_scr_slots, d_seq_descs, d_row_seq_map, num_seqs, single_desc,
        total_rows, max_keys_cap, keep_k, d_scr_hist, d_scr_meta);
    dsa_strided_pivot_zero_kernel<3, Batched><<<total_rows, 256, 0, stream>>>(
        d_seq_descs, d_row_seq_map, num_seqs, single_desc,
        total_rows, keep_k, d_scr_hist, d_scr_meta);

    dsa_strided_count_eq_kernel<Batched><<<g_tiles, 256, 0, stream>>>(
        d_scr_scores, d_scr_slots, d_seq_descs, d_row_seq_map, num_seqs, single_desc,
        total_rows, max_keys_cap, keep_k, d_scr_hist, d_scr_meta, d_out_counts);
    dsa_strided_scan_eq_kernel<Batched><<<total_rows, 256, 0, stream>>>(
        d_seq_descs, d_row_seq_map, num_seqs, single_desc,
        sg, total_rows, keep_k, d_scr_hist, d_scr_meta, d_out_counts);
    dsa_strided_extract_kernel<Batched><<<g_tiles, 256, 0, stream>>>(
        d_scr_scores, d_scr_pos, d_scr_slots, d_seq_descs, d_row_seq_map, num_seqs, single_desc,
        total_rows, max_keys_cap, keep_k, d_scr_hist, d_scr_meta,
        d_out_slots, d_out_pos, d_out_scores);

    dsa_bitonic_sort_2048_kernel<<<total_rows, 1024, 0, stream>>>(
        d_out_slots, d_out_pos, d_out_scores, d_out_counts, keep_k, total_rows);

    return (cudaGetLastError() == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

}  // namespace

// ============================================================================
// Public C API Implementations (Pool, Scratch, Exact DSA Indexer & 6-Rank Merge)
// ============================================================================
extern "C" {

KimiFastStatus ctx_v6_pool_init(const CtxV6PoolConfig* cfg, CtxV6LayerPool* out_pool) {
    if (!cfg || !out_pool || cfg->max_context == 0u || cfg->world_size == 0u ||
        cfg->rank >= cfg->world_size) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    std::memset(out_pool, 0, sizeof(*out_pool));
    out_pool->cfg = *cfg;
    out_pool->max_logical_pages = (cfg->max_context + CTX_V6_PAGE_TOKENS - 1u) >> CTX_V6_PAGE_SHIFT;

    std::vector<uint32_t> h_page_table(out_pool->max_logical_pages, CTX_V6_INVALID_SLOT);
    std::vector<uint32_t> h_owned;
    h_owned.reserve((out_pool->max_logical_pages + cfg->world_size - 1u) / cfg->world_size);

    for (uint32_t lp = 0u; lp < out_pool->max_logical_pages; lp++) {
        if ((lp % cfg->world_size) == cfg->rank) {
            uint32_t phys = static_cast<uint32_t>(h_owned.size());
            h_page_table[lp] = phys;
            h_owned.push_back(lp);
        }
    }
    out_pool->max_local_pages = static_cast<uint32_t>(h_owned.size());
    if (out_pool->max_local_pages == 0u) return KIMI_FAST_ERR_INVALID_ARG;

    auto dalloc = [](auto*& ptr, size_t n) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(*ptr)) == cudaSuccess;
    };

    bool ok = true;
    ok = ok && dalloc(out_pool->d_mla_pages,
                      size_t(out_pool->max_local_pages) * CTX_V6_PAGE_TOKENS * CTX_V6_MLA_DIM);
    ok = ok && dalloc(out_pool->d_dsa_pages,
                      size_t(out_pool->max_local_pages) * CTX_V6_PAGE_TOKENS * CTX_V6_DSA_DIM);
    if (cfg->enable_bounds) {
        ok = ok && dalloc(out_pool->d_page_bounds, out_pool->max_local_pages);
        if (ok) {
            cudaMemset(out_pool->d_page_bounds, 0,
                       size_t(out_pool->max_local_pages) * sizeof(CtxV6PageBounds));
        }
    }
    ok = ok && dalloc(out_pool->d_page_table, out_pool->max_logical_pages);
    ok = ok && dalloc(out_pool->d_owned_pages, out_pool->max_local_pages);
    ok = ok && dalloc(out_pool->d_stage_mla, size_t(CTX_V6_MAX_M) * CTX_V6_MLA_DIM);
    ok = ok && dalloc(out_pool->d_stage_dsa, size_t(CTX_V6_MAX_M) * CTX_V6_DSA_DIM);

    if (!ok) {
        ctx_v6_pool_free(out_pool);
        return KIMI_FAST_ERR_OOM;
    }

    cudaMemcpy(out_pool->d_page_table, h_page_table.data(),
               h_page_table.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(out_pool->d_owned_pages, h_owned.data(),
               h_owned.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    out_pool->committed_kv_len = 0u;
    out_pool->staged_count     = 0u;
    out_pool->staged_mla_count = 0u;
    out_pool->staged_dsa_count = 0u;
    out_pool->bounds_valid     = (out_pool->d_page_bounds != nullptr) ? 1u : 0u;
    return KIMI_FAST_OK;
}

void ctx_v6_pool_free(CtxV6LayerPool* pool) {
    if (!pool) return;
    auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    dfree(pool->d_mla_pages);
    dfree(pool->d_dsa_pages);
    dfree(pool->d_page_bounds);
    dfree(pool->d_page_table);
    dfree(pool->d_owned_pages);
    dfree(pool->d_stage_mla);
    dfree(pool->d_stage_dsa);
    pool->committed_kv_len = 0u;
    pool->staged_count     = 0u;
    pool->staged_mla_count = 0u;
    pool->staged_dsa_count = 0u;
}

KimiFastStatus ctx_v6_pool_reset(CtxV6LayerPool* pool) {
    if (!pool) return KIMI_FAST_ERR_INVALID_ARG;
    pool->committed_kv_len = 0u;
    pool->staged_count     = 0u;
    pool->staged_mla_count = 0u;
    pool->staged_dsa_count = 0u;
    if (pool->d_page_bounds) {
        cudaMemset(pool->d_page_bounds, 0,
                   size_t(pool->max_local_pages) * sizeof(CtxV6PageBounds));
        pool->bounds_valid = 1u;
    } else {
        pool->bounds_valid = 0u;
    }
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_dsa_scratch_init(uint32_t max_local_pages, uint32_t max_m,
                                       CtxV6DsaScratch* out_s) {
    if (!out_s || max_local_pages == 0u || max_m == 0u || max_m > CTX_V6_MAX_M) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    std::memset(out_s, 0, sizeof(*out_s));
    out_s->max_local_pages = max_local_pages;
    out_s->max_local_keys  = max_local_pages * CTX_V6_PAGE_TOKENS + CTX_V6_MAX_M;
    out_s->max_m           = max_m;

    auto dalloc = [](auto*& p, size_t n) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(*p)) == cudaSuccess;
    };

    bool ok = true;
    ok = ok && dalloc(out_s->d_scores,       size_t(max_m) * out_s->max_local_keys);
    ok = ok && dalloc(out_s->d_logical_pos,  size_t(max_m) * out_s->max_local_keys);
    ok = ok && dalloc(out_s->d_phys_slots,   size_t(max_m) * out_s->max_local_keys);
    ok = ok && dalloc(out_s->d_page_ub,      size_t(max_m) * max_local_pages);
    ok = ok && dalloc(out_s->d_page_order,   size_t(max_m) * max_local_pages);
    ok = ok && dalloc(out_s->d_page_flags,   size_t(max_m) * max_local_pages);
    ok = ok && dalloc(out_s->d_pruned_count, max_m);
    ok = ok && dalloc(out_s->d_active_count, max_m);
    ok = ok && dalloc(out_s->d_seed_tau,     max_m);
    ok = ok && dalloc(out_s->d_hist1,        size_t(max_m) * 2048u);
    ok = ok && dalloc(out_s->d_hist2,        size_t(max_m) * 2048u);
    ok = ok && dalloc(out_s->d_hist3,        size_t(max_m) * 1024u);
    ok = ok && dalloc(out_s->d_pivot_u,      max_m);
    ok = ok && dalloc(out_s->d_cnt_gt,       max_m);
    ok = ok && dalloc(out_s->d_gt_write,     max_m);
    ok = ok && dalloc(out_s->d_eq_per_blk,   size_t(max_m) * (max_local_pages + 1u));
    ok = ok && dalloc(out_s->d_eq_prefix,    size_t(max_m) * (max_local_pages + 1u));
    ok = ok && dalloc(out_s->d_q_norms,      size_t(max_m) * CTX_V6_DSA_HEADS);
    ok = ok && dalloc(out_s->d_merge_scores, size_t(max_m) * CTX_V6_MAX_RANKS * CTX_V6_DSA_KEEP);
    ok = ok && dalloc(out_s->d_merge_pos,    size_t(max_m) * CTX_V6_MAX_RANKS * CTX_V6_DSA_KEEP);
    ok = ok && dalloc(out_s->d_merge_slots,  size_t(max_m) * CTX_V6_MAX_RANKS * CTX_V6_DSA_KEEP);

    if (!ok) {
        ctx_v6_dsa_scratch_free(out_s);
        return KIMI_FAST_ERR_OOM;
    }
    return KIMI_FAST_OK;
}

void ctx_v6_dsa_scratch_free(CtxV6DsaScratch* s) {
    if (!s) return;
    auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    dfree(s->d_scores); dfree(s->d_logical_pos); dfree(s->d_phys_slots);
    dfree(s->d_page_ub); dfree(s->d_page_order); dfree(s->d_page_flags);
    dfree(s->d_pruned_count); dfree(s->d_active_count); dfree(s->d_seed_tau);
    dfree(s->d_hist1); dfree(s->d_hist2); dfree(s->d_hist3);
    dfree(s->d_pivot_u); dfree(s->d_cnt_gt); dfree(s->d_gt_write);
    dfree(s->d_eq_per_blk); dfree(s->d_eq_prefix); dfree(s->d_q_norms);
    dfree(s->d_merge_scores); dfree(s->d_merge_pos); dfree(s->d_merge_slots);
}

KimiFastStatus ctx_v6_dsa_stage_keys(
    CtxV6LayerPool* pool,
    const __nv_bfloat16* d_k_proj,
    const __nv_bfloat16* d_k_norm_w,
    const __nv_bfloat16* d_k_norm_b,
    uint32_t M,
    cudaStream_t stream)
{
    if (!pool || !d_k_proj || !d_k_norm_w || !d_k_norm_b || M == 0u || M > CTX_V6_MAX_TREE_M) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    dsa_stage_keys_kernel<<<M, 128, 0, stream>>>(
        d_k_proj, d_k_norm_w, d_k_norm_b, pool->d_stage_dsa, M);
    if (cudaGetLastError() != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }
    pool->staged_dsa_count = M;
    pool->staged_count = (pool->staged_mla_count < M) ? pool->staged_mla_count : M;
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_dsa_ingest_committed(
    CtxV6LayerPool* pool,
    const __nv_bfloat16* d_k_idx,
    uint32_t start_pos,
    uint32_t num_tokens,
    cudaStream_t stream)
{
    if (!pool || !d_k_idx) return KIMI_FAST_ERR_INVALID_ARG;
    if (num_tokens == 0u) return KIMI_FAST_OK;
    if (start_pos > pool->cfg.max_context || num_tokens > pool->cfg.max_context - start_pos) {
        return KIMI_FAST_ERR_OOM;  // Explicit admission failure — never clamp!
    }
    dsa_ingest_committed_kernel<<<num_tokens, 256, 0, stream>>>(
        d_k_idx, start_pos, num_tokens, pool->d_page_table,
        pool->max_logical_pages, pool->d_dsa_pages);
    if (cudaGetLastError() != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }
    uint32_t new_kv = (start_pos + num_tokens > pool->committed_kv_len)
                          ? (start_pos + num_tokens)
                          : pool->committed_kv_len;
    if (pool->d_page_bounds) {
        // Incremental O(new_tokens) bounds update for ONLY the touched logical page(s)!
        uint32_t lp_first  = start_pos >> CTX_V6_PAGE_SHIFT;
        uint32_t lp_last   = (start_pos + num_tokens - 1u) >> CTX_V6_PAGE_SHIFT;
        uint32_t n_touched = lp_last - lp_first + 1u;
        dsa_rebuild_bounds_range_kernel<<<n_touched, 128, 0, stream>>>(
            pool->d_dsa_pages, pool->d_page_table, pool->max_logical_pages,
            lp_first, new_kv, pool->d_page_bounds);
        if (cudaGetLastError() != cudaSuccess) {
            return KIMI_FAST_ERR_CUDA;
        }
    }
    pool->committed_kv_len = new_kv;
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_dsa_rebuild_bounds(
    CtxV6LayerPool* pool,
    uint32_t committed_kv_len,
    cudaStream_t stream)
{
    if (!pool || !pool->d_page_bounds) return KIMI_FAST_ERR_INVALID_ARG;
    if (committed_kv_len > pool->cfg.max_context) return KIMI_FAST_ERR_OOM;

    uint32_t total_logical = (committed_kv_len + CTX_V6_PAGE_TOKENS - 1u) >> CTX_V6_PAGE_SHIFT;
    uint32_t num_owned = 0u;
    if (total_logical > pool->cfg.rank) {
        num_owned = (total_logical - 1u - pool->cfg.rank) / pool->cfg.world_size + 1u;
    }
    if (num_owned == 0u) {
        pool->bounds_valid = 1u;
        return KIMI_FAST_OK;
    }

    dsa_rebuild_bounds_kernel<<<num_owned, 128, 0, stream>>>(
        pool->d_dsa_pages, pool->d_owned_pages, num_owned, committed_kv_len, pool->d_page_bounds);
    if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    pool->bounds_valid = 1u;
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_dsa_select_topk(
    const CtxV6LayerPool* pool,
    CtxV6DsaScratch* scratch,
    const __nv_bfloat16* d_q_idx,
    const __nv_bfloat16* d_head_w_bf16,
    const float*         d_head_w_f32,
    const uint32_t*      d_ancestor_mask,
    const uint32_t*      d_node_depths,
    uint32_t M,
    uint32_t keep_k,
    uint32_t include_staged,
    uint32_t enable_certified_pruning,
    uint32_t* out_topk_slots,
    uint32_t* out_topk_pos,
    float*    out_topk_scores,
    uint32_t* out_topk_counts,
    CtxV6DsaStats* out_stats_host,
    cudaStream_t stream)
{
    if (!pool || !scratch || !d_q_idx || (!d_head_w_bf16 && !d_head_w_f32) ||
        !out_topk_slots || !out_topk_pos || !out_topk_scores || !out_topk_counts ||
        M == 0u || M > scratch->max_m || keep_k == 0u || keep_k > CTX_V6_DSA_KEEP) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    uint32_t kv_len = pool->committed_kv_len;

    // 1) Identity Fast Path when replicated and ALL committed + max staged <= keep_k!
    if (pool->cfg.world_size == 1u && kv_len + (include_staged ? M : 0u) <= keep_k) {
        dim3 g((kv_len + 255u) / 256u + (kv_len == 0u ? 1u : 0u), M);
        dsa_identity_fastpath_kernel<<<g, 256, 0, stream>>>(
            kv_len, d_ancestor_mask, d_node_depths, include_staged, M, keep_k,
            out_topk_slots, out_topk_pos, out_topk_scores, out_topk_counts);
        if (out_stats_host) {
            out_stats_host->total_pages  = (kv_len + CTX_V6_PAGE_TOKENS - 1u) >> CTX_V6_PAGE_SHIFT;
            out_stats_host->scored_pages = 0u;
            out_stats_host->pruned_pages = out_stats_host->total_pages;
            out_stats_host->prune_ratio  = 1.0f;
        }
        return (cudaGetLastError() == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
    }

    // Number of committed local pages owned by this rank
    uint32_t total_logical = (kv_len + CTX_V6_PAGE_TOKENS - 1u) >> CTX_V6_PAGE_SHIFT;
    uint32_t num_owned = 0u;
    if (total_logical > pool->cfg.rank) {
        num_owned = (total_logical - 1u - pool->cfg.rank) / pool->cfg.world_size + 1u;
    }
    if (num_owned > scratch->max_local_pages) return KIMI_FAST_ERR_OOM;

    uint32_t num_blks = num_owned + (include_staged ? 1u : 0u);
    if (num_blks == 0u) {
        cudaMemsetAsync(out_topk_counts, 0, M * sizeof(uint32_t), stream);
        return KIMI_FAST_OK;
    }

    // Only activate 2-wave certified pruning when local pages > 64 (> 16K local keys)
    // so short contexts (<= 16K) pay zero Wave-1 launch overhead!
    bool use_pruning = (enable_certified_pruning != 0u) && (pool->d_page_bounds != nullptr) &&
                       (pool->bounds_valid != 0u) && (num_owned > 64u);
    const uint32_t* active_flags = use_pruning ? scratch->d_page_flags : nullptr;

    // 2) Score Pages: Either Exhaustive OR 2-Wave Certified Lossless Pruning!
    if (!use_pruning) {
        dim3 g_score(num_blks, M);
        dsa_score_pages_kernel<<<g_score, 256, 0, stream>>>(
            d_q_idx, d_head_w_bf16, d_head_w_f32,
            pool->d_dsa_pages, pool->d_owned_pages,
            num_owned, scratch->max_local_pages, kv_len,
            pool->d_stage_dsa, d_ancestor_mask, d_node_depths,
            include_staged, M, nullptr, 0u, scratch->max_local_keys,
            scratch->d_scores, scratch->d_logical_pos, scratch->d_phys_slots);
    } else {
        // Wave 0: Compute per-row query head norms + certified Box∩Ball upper bounds U(P)
        dim3 g_qn(CTX_V6_DSA_HEADS, M);
        dsa_q_norms_kernel<<<g_qn, 128, 0, stream>>>(d_q_idx, M, scratch->d_q_norms);

        dim3 g_ub((num_owned + 7u) / 8u, M);
        dsa_page_bounds_ub_kernel<<<g_ub, 256, 0, stream>>>(
            d_q_idx, d_head_w_bf16, d_head_w_f32, scratch->d_q_norms,
            pool->d_page_bounds, num_owned, scratch->max_local_pages, M, scratch->d_page_ub);

        // Select top-16 seed pages -> flag = 1
        dsa_select_seed_pages_kernel<<<M, 256, 0, stream>>>(
            scratch->d_page_ub, num_owned, scratch->max_local_pages, M,
            scratch->d_page_flags, scratch->d_pruned_count, scratch->d_active_count);

        // Wave 1: Score ONLY the 16 seed pages (+ staged ancestors)
        dim3 g_score(num_blks, M);
        dsa_score_pages_kernel<<<g_score, 256, 0, stream>>>(
            d_q_idx, d_head_w_bf16, d_head_w_f32,
            pool->d_dsa_pages, pool->d_owned_pages,
            num_owned, scratch->max_local_pages, kv_len,
            pool->d_stage_dsa, d_ancestor_mask, d_node_depths,
            include_staged, M, scratch->d_page_flags, 1u, scratch->max_local_keys,
            scratch->d_scores, scratch->d_logical_pos, scratch->d_phys_slots);

        // Exact 3-pass radix pivot on Wave-1 seed scores -> exact threshold tau_2048!
        dim3 g_zero(8u, M);
        dsa_radix_zero_hist_kernel<<<g_zero, 256, 0, stream>>>(
            M, scratch->d_hist1, scratch->d_hist2, scratch->d_hist3,
            scratch->d_pivot_u, scratch->d_cnt_gt, scratch->d_gt_write);

        dsa_radix_hist1_kernel<<<g_score, 256, 0, stream>>>(
            scratch->d_scores, scratch->d_phys_slots, scratch->d_page_flags,
            num_owned, scratch->max_local_pages, include_staged, scratch->max_local_keys, M,
            scratch->d_hist1);
        dsa_radix_find_pivot_kernel<<<M, 256, 0, stream>>>(
            scratch->d_hist1, 2048u, 21u, keep_k, M, scratch->d_pivot_u, scratch->d_cnt_gt);

        dsa_radix_hist2_kernel<<<g_score, 256, 0, stream>>>(
            scratch->d_scores, scratch->d_phys_slots, scratch->d_page_flags, scratch->d_pivot_u,
            num_owned, scratch->max_local_pages, include_staged, scratch->max_local_keys, M,
            scratch->d_hist2);
        dsa_radix_find_pivot_kernel<<<M, 256, 0, stream>>>(
            scratch->d_hist2, 2048u, 10u, keep_k, M, scratch->d_pivot_u, scratch->d_cnt_gt);

        dsa_radix_hist3_kernel<<<g_score, 256, 0, stream>>>(
            scratch->d_scores, scratch->d_phys_slots, scratch->d_page_flags, scratch->d_pivot_u,
            num_owned, scratch->max_local_pages, include_staged, scratch->max_local_keys, M,
            scratch->d_hist3);
        dsa_radix_find_pivot_kernel<<<M, 256, 0, stream>>>(
            scratch->d_hist3, 1024u, 0u, keep_k, M, scratch->d_pivot_u, scratch->d_cnt_gt);

        // Certified Filter: skip pages with strict U(P) < tau_2048, mark surviving as flag = 2!
        dim3 g_filt((num_owned + 255u) / 256u, M);
        dsa_filter_wave2_pages_kernel<<<g_filt, 256, 0, stream>>>(
            scratch->d_page_ub, scratch->d_pivot_u, num_owned, scratch->max_local_pages, M,
            scratch->d_page_flags, scratch->d_pruned_count, scratch->d_active_count);

        // Wave 2: Score ONLY surviving unpruned pages (flag == 2)!
        dsa_score_pages_kernel<<<g_score, 256, 0, stream>>>(
            d_q_idx, d_head_w_bf16, d_head_w_f32,
            pool->d_dsa_pages, pool->d_owned_pages,
            num_owned, scratch->max_local_pages, kv_len,
            pool->d_stage_dsa, d_ancestor_mask, d_node_depths,
            include_staged, M, scratch->d_page_flags, 2u, scratch->max_local_keys,
            scratch->d_scores, scratch->d_logical_pos, scratch->d_phys_slots);
    }

    // 3) Final Exact 32-Bit FP32 3-Pass Radix Top-2048 Extraction + Bitonic Sort!
    dim3 g_zero(8u, M);
    dim3 g_blks(num_blks, M);

    dsa_radix_zero_hist_kernel<<<g_zero, 256, 0, stream>>>(
        M, scratch->d_hist1, scratch->d_hist2, scratch->d_hist3,
        scratch->d_pivot_u, scratch->d_cnt_gt, scratch->d_gt_write);

    dsa_radix_hist1_kernel<<<g_blks, 256, 0, stream>>>(
        scratch->d_scores, scratch->d_phys_slots, active_flags,
        num_owned, scratch->max_local_pages, include_staged, scratch->max_local_keys, M,
        scratch->d_hist1);
    dsa_radix_find_pivot_kernel<<<M, 256, 0, stream>>>(
        scratch->d_hist1, 2048u, 21u, keep_k, M, scratch->d_pivot_u, scratch->d_cnt_gt);

    dsa_radix_hist2_kernel<<<g_blks, 256, 0, stream>>>(
        scratch->d_scores, scratch->d_phys_slots, active_flags, scratch->d_pivot_u,
        num_owned, scratch->max_local_pages, include_staged, scratch->max_local_keys, M,
        scratch->d_hist2);
    dsa_radix_find_pivot_kernel<<<M, 256, 0, stream>>>(
        scratch->d_hist2, 2048u, 10u, keep_k, M, scratch->d_pivot_u, scratch->d_cnt_gt);

    dsa_radix_hist3_kernel<<<g_blks, 256, 0, stream>>>(
        scratch->d_scores, scratch->d_phys_slots, active_flags, scratch->d_pivot_u,
        num_owned, scratch->max_local_pages, include_staged, scratch->max_local_keys, M,
        scratch->d_hist3);
    dsa_radix_find_pivot_kernel<<<M, 256, 0, stream>>>(
        scratch->d_hist3, 1024u, 0u, keep_k, M, scratch->d_pivot_u, scratch->d_cnt_gt);

    // Exact tie count + prefix scan + zero-overflow extract
    dsa_radix_count_eq_kernel<<<g_blks, 256, 0, stream>>>(
        scratch->d_scores, scratch->d_phys_slots, active_flags, scratch->d_pivot_u,
        num_owned, scratch->max_local_pages, include_staged, scratch->max_local_keys, M,
        scratch->d_eq_per_blk);
    dsa_radix_scan_eq_kernel<<<M, 256, 0, stream>>>(
        scratch->d_eq_per_blk, scratch->d_cnt_gt, num_blks, scratch->max_local_pages,
        keep_k, M, scratch->d_eq_prefix, out_topk_counts);
    dsa_radix_extract_kernel<<<g_blks, 256, 0, stream>>>(
        scratch->d_scores, scratch->d_logical_pos, scratch->d_phys_slots, active_flags,
        scratch->d_pivot_u, scratch->d_cnt_gt, scratch->d_eq_prefix,
        num_owned, scratch->max_local_pages, include_staged, scratch->max_local_keys,
        keep_k, M, scratch->d_gt_write, out_topk_slots, out_topk_pos, out_topk_scores);

    // Exact 2048-element bitonic sort -> (score DESC, logical_pos ASC)
    dsa_bitonic_sort_2048_kernel<<<M, 1024, 0, stream>>>(
        out_topk_slots, out_topk_pos, out_topk_scores, out_topk_counts, keep_k, M);

    if (out_stats_host) {
        out_stats_host->total_pages = num_owned;
        if (use_pruning) {
            uint32_t h_pruned[CTX_V6_MAX_M] = {};
            uint32_t h_active[CTX_V6_MAX_M] = {};
            cudaMemcpyAsync(h_pruned, scratch->d_pruned_count, M * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_active, scratch->d_active_count, M * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            uint64_t sum_p = 0, sum_a = 0;
            for (uint32_t r = 0u; r < M; r++) { sum_p += h_pruned[r]; sum_a += h_active[r]; }
            out_stats_host->pruned_pages = static_cast<uint32_t>(sum_p / M);
            out_stats_host->scored_pages = static_cast<uint32_t>(sum_a / M);
            out_stats_host->prune_ratio =
                (num_owned > 0u) ? (float(sum_p) / float(uint64_t(num_owned) * M)) : 0.0f;
        } else {
            out_stats_host->pruned_pages = 0u;
            out_stats_host->scored_pages = num_owned;
            out_stats_host->prune_ratio  = 0.0f;
        }
    }

    return (cudaGetLastError() == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

KimiFastStatus ctx_v6_dsa_merge_ranks_topk(
    const float*    d_rank_scores,
    const uint32_t* d_rank_pos,
    const uint32_t* d_rank_slots,
    const uint32_t* d_rank_counts,
    uint32_t M,
    uint32_t num_ranks,
    uint32_t keep_k,
    uint32_t* out_global_slots,
    uint32_t* out_global_pos,
    float*    out_global_scores,
    uint32_t* out_global_counts,
    cudaStream_t stream)
{
    if (!d_rank_scores || !d_rank_pos || !d_rank_slots || !d_rank_counts ||
        !out_global_slots || !out_global_pos || !out_global_scores || !out_global_counts ||
        M == 0u || M > CTX_V6_MAX_M || num_ranks == 0u || num_ranks > CTX_V6_MAX_RANKS ||
        keep_k == 0u || keep_k > CTX_V6_DSA_KEEP) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    dsa_merge_6ranks_topk2048_kernel<<<M, 1024, 0, stream>>>(
        d_rank_scores, d_rank_pos, d_rank_slots, d_rank_counts,
        num_ranks, keep_k, M, out_global_slots, out_global_pos,
        out_global_scores, out_global_counts);
    return (cudaPeekAtLastError() == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

KimiFastStatus ctx_v6_dsa_select_topk_strided(
    const __nv_bfloat16* d_dsa_layer_base,
    uint64_t dsa_page_stride_elems,
    uint32_t max_local_pages,
    const uint32_t* d_local_page_table,
    uint32_t max_logical_pages,
    const uint32_t* d_owned_logical_pages,
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    const __nv_bfloat16* d_stage_dsa,
    uint32_t staged_count,
    uint32_t include_staged,
    const __nv_bfloat16* d_q_idx,
    const __nv_bfloat16* d_head_w_bf16,
    const float*         d_head_w_f32,
    const uint32_t*      d_ancestor_mask,
    const uint32_t*      d_node_depths,
    uint32_t M,
    uint32_t keep_k,
    float*    d_scr_scores,
    uint32_t* d_scr_pos,
    uint32_t* d_scr_slots,
    uint32_t  max_keys_cap,
    uint32_t* d_scr_hist,
    uint32_t* d_scr_meta,
    uint32_t* d_out_slots,
    uint32_t* d_out_pos,
    float*    d_out_scores,
    uint32_t* d_out_counts,
    cudaStream_t stream)
{
    CtxV6BatchDsaSeqDesc single{};
    single.d_local_page_table    = d_local_page_table;
    single.d_owned_logical_pages = d_owned_logical_pages;
    single.d_stage_dsa           = d_stage_dsa;
    single.d_ancestor_mask       = d_ancestor_mask;
    single.d_node_depths         = d_node_depths;
    single.row_start             = 0u;
    single.row_count             = M;
    single.max_logical_pages     = max_logical_pages;
    single.num_owned_pages       = num_owned_pages;
    single.committed_kv_len      = committed_kv_len;
    single.staged_count          = staged_count;
    single.include_staged        = include_staged;
    single.need_dsa              = 1u;

    uint32_t st_blks = dsa_seq_staged_blks(single);
    uint32_t max_blks = num_owned_pages + st_blks;
    return launch_dsa_strided_pipeline<false>(
        d_dsa_layer_base, dsa_page_stride_elems, max_local_pages,
        nullptr, nullptr, 0u, single, M, max_blks,
        d_q_idx, d_head_w_bf16, d_head_w_f32, keep_k,
        d_scr_scores, d_scr_pos, d_scr_slots, max_keys_cap,
        d_scr_hist, d_scr_meta,
        d_out_slots, d_out_pos, d_out_scores, d_out_counts, stream);
}

KimiFastStatus ctx_v6_dsa_select_topk_strided_batched(
    const __nv_bfloat16* d_dsa_layer_base,
    uint64_t dsa_page_stride_elems,
    uint32_t max_local_pages,
    const CtxV6BatchDsaSeqDesc* d_seq_descs,
    const uint32_t* d_row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t max_blks,
    const __nv_bfloat16* d_q_idx,
    const __nv_bfloat16* d_head_w_bf16,
    const float*         d_head_w_f32,
    uint32_t keep_k,
    float*    d_scr_scores,
    uint32_t* d_scr_pos,
    uint32_t* d_scr_slots,
    uint32_t  max_keys_cap,
    uint32_t* d_scr_hist,
    uint32_t* d_scr_meta,
    uint32_t* d_out_slots,
    uint32_t* d_out_pos,
    float*    d_out_scores,
    uint32_t* d_out_counts,
    cudaStream_t stream)
{
    if (!total_rows || !d_q_idx || !d_row_seq_map ||
        !d_out_slots || !d_out_pos || !d_out_scores || !d_out_counts) return KIMI_FAST_ERR_INVALID_ARG;
    // Keep absolute positions in descriptors. Each wave reuses the same score,
    // histogram and radix buffers while writing its own compact result rows.
    for (uint32_t off = 0; off < total_rows; off += CTX_V6_MAX_TREE_M) {
        const uint32_t rows = std::min(total_rows - off, CTX_V6_MAX_TREE_M);
        CtxV6BatchDsaSeqDesc wave{};
        wave.row_start = off;
        const size_t out = size_t(off) * keep_k;
        auto status = launch_dsa_strided_pipeline<true>(
            d_dsa_layer_base, dsa_page_stride_elems, max_local_pages,
            d_seq_descs, d_row_seq_map + off, num_seqs, wave, rows, max_blks,
            d_q_idx + size_t(off) * CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM,
            d_head_w_bf16 ? d_head_w_bf16 + off * CTX_V6_DSA_HEADS : nullptr,
            d_head_w_f32 ? d_head_w_f32 + off * CTX_V6_DSA_HEADS : nullptr, keep_k,
            d_scr_scores, d_scr_pos, d_scr_slots, max_keys_cap, d_scr_hist, d_scr_meta,
            d_out_slots + out, d_out_pos + out, d_out_scores + out, d_out_counts + off, stream);
        if (status != KIMI_FAST_OK) return status;
    }
    return KIMI_FAST_OK;
}

}  // extern "C"
