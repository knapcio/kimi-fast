// dsa_indexer.cu — Exact Kimi-K3.1-Pro Causal / Tree-Causal Top-2048 DSA Indexer
// (Replicated + 6-Way Token-Page Sharded 1M Context + Certified Lossless Sub-Page Pruning)
// Target: NVIDIA GB10 (sm_121a), 0 register spills / 0 stack frame.
#include "kimi_ctx_v6.h"
#include "ctx_v6_bounds.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

// 1 = the strided DSA scorer keeps each thread's 16-byte key fragment in registers instead of staging the
// 16-key tile in shared memory between two barriers. Same values, same FMA order, bit-identical scores;
// default 0.
#ifndef KIMI_DSA_KEY_REGS
#define KIMI_DSA_KEY_REGS 0
#endif

// 1 = the strided DSA scorer scores 64 keys per step with the half-warp reduce-scatter of
// score_keys_to_smem (each node of the xor-8/4/2/1 butterfly tree is added once, by one lane, instead of by all
// 16) and FP32 Q in shared memory; one thread per key then accumulates the heads in order. Same products, same
// addition tree, same head order: bit-identical scores; default 0. Includes the effect of KIMI_DSA_KEY_REGS.
#ifndef KIMI_DSA_SCORE_TREE
#define KIMI_DSA_SCORE_TREE 0
#endif

// 1 = compile --turbo Tensor-Core BF16 m16n8k16 strided DSA scorer, 0 = compiled out (default, identical ptxas).
#ifndef KIMI_TURBO_DSA_TC
#define KIMI_TURBO_DSA_TC 0
#endif
// Largest local key count (this rank's pages x 256) scored by the tensor-core kernel; the A/B test lifts the limit
// so that it keeps timing the kernel itself at every size.
#ifndef KIMI_TURBO_DSA_TC_MAX_LOCAL_KEYS
#ifdef KIMI_DSA_TC_AB_TEST
#define KIMI_TURBO_DSA_TC_MAX_LOCAL_KEYS 0xffffffffu
#else
#define KIMI_TURBO_DSA_TC_MAX_LOCAL_KEYS 65536u
#endif
#endif

#if KIMI_TURBO_DSA_TC || defined(KIMI_DSA_TC_AB_TEST)
#include "../include/kimi_ptx.cuh"
#endif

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
    if (pa == CTX_V6_INVALID_SLOT || pb == CTX_V6_INVALID_SLOT) {
        return pb == CTX_V6_INVALID_SLOT && pa != CTX_V6_INVALID_SLOT;
    }
    const uint32_t ua = float_to_ordered_u32(sa);
    const uint32_t ub = float_to_ordered_u32(sb);
    return (ua > ub) || (ua == ub && pa < pb);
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
// 3. Certified Page + 64-Token Sub-Page Key Bounds Builders
//    1 CTA (128 threads, tid = dim) per owned page -> 0 spills! Shared with the
//    commit path through ctx_v6_bounds.cuh so all writers are bit-identical.
// ============================================================================
__global__ __launch_bounds__(128, 4)
void dsa_rebuild_bounds_kernel(
    const __nv_bfloat16* __restrict__ dsa_pages,
    const uint32_t* __restrict__ owned_pages,
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    CtxV6PageBounds* __restrict__ out_bounds,
    CtxV6SubBounds* __restrict__ out_sub_bounds)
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
    CtxV6SubBounds* sub4 = out_sub_bounds ? out_sub_bounds + uint64_t(phys) * CTX_V6_SUBS_PER_PAGE : nullptr;
    if (valid == 0u) {
        ctx_v6_bnd::clear_bounds(tid, out_bounds + phys, sub4);
        return;
    }
    const __nv_bfloat16* page_base = dsa_pages + uint64_t(phys) * CTX_V6_PAGE_TOKENS * CTX_V6_DSA_DIM;
    ctx_v6_bnd::build_bounds(page_base, valid, tid, out_bounds + phys, sub4);
}

// Incremental O(new_tokens) bounds rebuild for ONLY logical pages [lp_first .. lp_first + gridDim.x - 1]!
__global__ __launch_bounds__(128, 4)
void dsa_rebuild_bounds_range_kernel(
    const __nv_bfloat16* __restrict__ dsa_pages,
    const uint32_t* __restrict__ page_table,
    uint32_t max_logical_pages,
    uint32_t lp_first,
    uint32_t committed_kv_len,
    CtxV6PageBounds* __restrict__ out_bounds,
    CtxV6SubBounds* __restrict__ out_sub_bounds)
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
    CtxV6SubBounds* sub4 = out_sub_bounds ? out_sub_bounds + uint64_t(phys) * CTX_V6_SUBS_PER_PAGE : nullptr;
    if (valid == 0u) {
        ctx_v6_bnd::clear_bounds(tid, out_bounds + phys, sub4);
        return;
    }
    const __nv_bfloat16* page_base = dsa_pages + uint64_t(phys) * CTX_V6_PAGE_TOKENS * CTX_V6_DSA_DIM;
    ctx_v6_bnd::build_bounds(page_base, valid, tid, out_bounds + phys, sub4);
}

// ============================================================================
// 4. Certified Lossless Sub-Page Upper-Bound Kernel (Box ∩ Ball, Signed Weights!)
//    Score s(k) = sum_h w_h * ReLU(q_h . k). Per head with q'_h = sign(w_h) * q_h:
//      t_h = min( sum_d q'_hd * (q'_hd >= 0 ? hi_d : lo_d),  q'_h . c + ||q_h|| * r ) + eps_h
//    bounds q'_h . k for every key k of the sub-page, so w_h * ReLU(q_h . k) <=
//    w_h * ReLU(sign(w_h) * t_h). eps_h = 1.6e-5 * ||q_h|| * ||kabs|| + 1e-6 covers the FP32
//    rounding of both this bound and the score kernel (gamma_128 + gamma_12 < 1.6e-5);
//    the outer 8e-6 * sum|term| + 1e-5 covers the 32-head sums (gamma_32 + gamma_6).
//    lane = head: no shuffles in the 128-dim loop; 1 warp per sub-page, 8 per CTA pass.
//    Rows with any non-finite q / w get U = +INF (never pruned). Empty sub-pages get -FLT_MAX.
// ============================================================================
// Per-lane metadata of one sub-page (lane owns dims [4*lane, 4*lane+4)).
struct SubMeta {
    float4   mn, mx;           // page box (decode frame)
    uint32_t lo, hi, c;        // 4 packed codes each
    float    radius;
    uint32_t valid;            // stored valid_count
    uint32_t lp;               // owning logical page
};

__device__ __forceinline__ SubMeta load_sub_meta(const CtxV6PageBounds* __restrict__ page_bounds,
                                                 const CtxV6SubBounds* __restrict__ sub_bounds,
                                                 const uint32_t* __restrict__ owned_pages,
                                                 uint32_t page, uint32_t si, uint32_t lane) {
    SubMeta m;
    const CtxV6SubBounds* sb = sub_bounds + si;
    m.mn = reinterpret_cast<const float4*>(page_bounds[page].k_min)[lane];
    m.mx = reinterpret_cast<const float4*>(page_bounds[page].k_max)[lane];
    m.lo = reinterpret_cast<const uint32_t*>(sb->lo_code)[lane];
    m.hi = reinterpret_cast<const uint32_t*>(sb->hi_code)[lane];
    m.c  = reinterpret_cast<const uint32_t*>(sb->c_code)[lane];
    m.radius = sb->radius;
    m.valid  = sb->valid_count;
    m.lp     = owned_pages[page];
    return m;
}

__global__ __launch_bounds__(256, 2)
void dsa_sub_bounds_ub_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ head_w_bf16,
    const float* __restrict__ head_w_f32,
    const CtxV6PageBounds* __restrict__ page_bounds,
    const CtxV6SubBounds* __restrict__ sub_bounds,
    const uint32_t* __restrict__ owned_pages,
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    uint32_t max_local_pages,
    uint32_t M,
    float* __restrict__ out_sub_ub)
{
    const uint32_t row = blockIdx.y;
    if (row >= M) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ uint32_t sm_qT[64u * 33u];   // q'[h, 2j..2j+1] (BF16x2) at [j * 33 + h]
    __shared__ float    sm_w[CTX_V6_DSA_HEADS];
    __shared__ float    sm_qsq[8][CTX_V6_DSA_HEADS];
    __shared__ float4   sm_box[8][3][32];   // per warp: decoded lo / hi / center (4 dims per float4)

    // Issue the first pass's metadata loads before the Q prologue.
    const uint32_t s = warp & 3u;
    uint32_t pair = blockIdx.x;
    uint32_t page = pair * 2u + (warp >> 2u);
    SubMeta cur{};
    if (page < num_owned_pages) {
        cur = load_sub_meta(page_bounds, sub_bounds, owned_pages, page, page * CTX_V6_SUBS_PER_PAGE + s, lane);
    }

    if (tid < CTX_V6_DSA_HEADS) {
        sm_w[tid] = head_w_bf16 ? __bfloat162float(head_w_bf16[row * CTX_V6_DSA_HEADS + tid])
                                : head_w_f32[row * CTX_V6_DSA_HEADS + tid];
    }
    __syncthreads();
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(
        q_idx + uint64_t(row) * (CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM));
    for (uint32_t i = tid; i < CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM / 2u; i += 256u) {
        uint32_t h = i >> 6u, j = i & 63u;
        uint32_t v = q32[i];
        if (sm_w[h] < 0.0f) v ^= 0x80008000u;  // exact sign flip of both BF16 halves
        sm_qT[j * 33u + h] = v;
    }
    __syncthreads();
    {
        // ||q_h||^2: warp w sums dims [16w, 16w+16) of head `lane`
        float sq = 0.0f;
#pragma unroll
        for (uint32_t j = warp * 8u; j < warp * 8u + 8u; j++) {
            uint32_t v = sm_qT[j * 33u + lane];
            float q0 = __uint_as_float(v << 16u), q1 = __uint_as_float(v & 0xFFFF0000u);
            sq = fmaf(q0, q0, sq);
            sq = fmaf(q1, q1, sq);
        }
        sm_qsq[warp][lane] = sq;
    }
    __syncthreads();
    float qsq = 0.0f;
#pragma unroll
    for (uint32_t w8 = 0u; w8 < 8u; w8++) qsq += sm_qsq[w8][lane];
    const float qn = sqrtf(qsq) * 1.0002f + 1e-6f;
    const float w  = sm_w[lane];
    const bool row_bad = __any_sync(0xFFFFFFFFu, !(qn <= FLT_MAX) || !(fabsf(w) <= FLT_MAX));
    const uint64_t sub_stride = uint64_t(max_local_pages) * CTX_V6_SUBS_PER_PAGE;

    while (pair * 2u < num_owned_pages) {
        const uint32_t next_pair = pair + gridDim.x;
        const uint32_t next_page = next_pair * 2u + (warp >> 2u);
        SubMeta nxt{};
        if (next_page < num_owned_pages) {
            nxt = load_sub_meta(page_bounds, sub_bounds, owned_pages, next_page,
                                next_page * CTX_V6_SUBS_PER_PAGE + s, lane);
        }
        if (page < num_owned_pages) {  // warp-uniform
            const uint32_t si = page * CTX_V6_SUBS_PER_PAGE + s;
            const uint32_t sub_start = (cur.lp << CTX_V6_PAGE_SHIFT) + s * CTX_V6_SUB_TOKENS;
            uint32_t sv_exp = 0u;
            if (committed_kv_len > sub_start) {
                uint32_t rem = committed_kv_len - sub_start;
                sv_exp = (rem < CTX_V6_SUB_TOKENS) ? rem : CTX_V6_SUB_TOKENS;
            }
            float ub = -FLT_MAX;
            if (sv_exp != 0u) {
                const float mnv[4] = {cur.mn.x, cur.mn.y, cur.mn.z, cur.mn.w};
                const float mxv[4] = {cur.mx.x, cur.mx.y, cur.mx.z, cur.mx.w};
                float lo[4], hi[4], cc[4];
                float ka2 = 0.0f;
                bool frame_ok = true;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    float step = ctx_v6_bnd::code_step(mnv[i], mxv[i]);
                    frame_ok = frame_ok && isfinite(step);
                    lo[i] = ctx_v6_bnd::code_decode((cur.lo >> (8 * i)) & 0xFFu, step, mnv[i]);
                    hi[i] = ctx_v6_bnd::code_decode((cur.hi >> (8 * i)) & 0xFFu, step, mnv[i]);
                    cc[i] = ctx_v6_bnd::code_decode((cur.c  >> (8 * i)) & 0xFFu, step, mnv[i]);
                    float ka = fmaxf(fmaxf(fabsf(lo[i]), fabsf(hi[i])), fabsf(cc[i]));
                    ka2 = fmaf(ka, ka, ka2);
                }
                sm_box[warp][0][lane] = make_float4(lo[0], lo[1], lo[2], lo[3]);
                sm_box[warp][1][lane] = make_float4(hi[0], hi[1], hi[2], hi[3]);
                sm_box[warp][2][lane] = make_float4(cc[0], cc[1], cc[2], cc[3]);
                const float kabsn = sqrtf(ctx_v6_bnd::warp_sum(ka2)) * 1.0002f + 1e-6f;
                const bool ok = __all_sync(0xFFFFFFFFu, frame_ok) && !row_bad &&
                                (cur.valid == sv_exp) && (cur.radius <= FLT_MAX) && (kabsn <= FLT_MAX);
                __syncwarp();
                if (!ok) {
                    ub = INFINITY;
                } else {
                    float box0 = 0.0f, box1 = 0.0f, cen0 = 0.0f, cen1 = 0.0f;
                    const float4* bl = sm_box[warp][0];
                    const float4* bh = sm_box[warp][1];
                    const float4* bc = sm_box[warp][2];
#pragma unroll 4
                    for (uint32_t jj = 0u; jj < 32u; jj++) {
                        const float4 l = bl[jj], u = bh[jj], c = bc[jj];
                        const uint32_t qa = sm_qT[(2u * jj) * 33u + lane];
                        const uint32_t qb = sm_qT[(2u * jj + 1u) * 33u + lane];
                        const float q0 = __uint_as_float(qa << 16u), q1 = __uint_as_float(qa & 0xFFFF0000u);
                        const float q2 = __uint_as_float(qb << 16u), q3 = __uint_as_float(qb & 0xFFFF0000u);
                        box0 = fmaf(q0, (q0 >= 0.0f) ? u.x : l.x, box0);
                        box1 = fmaf(q1, (q1 >= 0.0f) ? u.y : l.y, box1);
                        box0 = fmaf(q2, (q2 >= 0.0f) ? u.z : l.z, box0);
                        box1 = fmaf(q3, (q3 >= 0.0f) ? u.w : l.w, box1);
                        cen0 = fmaf(q0, c.x, cen0);
                        cen1 = fmaf(q1, c.y, cen1);
                        cen0 = fmaf(q2, c.z, cen0);
                        cen1 = fmaf(q3, c.w, cen1);
                    }
                    const float box = box0 + box1;
                    const float cen = cen0 + cen1;
                    const float eps = 1.6e-5f * qn * kabsn + 1e-6f;
                    const float t = fminf(box, cen + qn * cur.radius) + eps;
                    const float term = (w < 0.0f) ? w * fmaxf(0.0f, -t) : w * fmaxf(0.0f, t);
                    const float tot = ctx_v6_bnd::warp_sum(term);
                    const float tab = ctx_v6_bnd::warp_sum(fabsf(term));
                    ub = tot + 8e-6f * tab + 1e-5f;
                }
                __syncwarp();  // sm_box[warp] is rewritten by the next pass
            }
            if (lane == 0u) out_sub_ub[uint64_t(row) * sub_stride + si] = ub;
        }
        pair = next_pair;
        page = next_page;
        cur = nxt;
    }
}

// ============================================================================
// 5. Seed Wave Selector: exact radix-select of the n_seed largest sub-page U(S)
//    (ties included) -> flag = 1, everything else -> 0. Emits the compact wave-1
//    work list (+ staged item); wave 2 later appends survivors behind it, so the final
//    radix walks one list [0, total). 1 CTA (1024 thr) per row.
// ============================================================================
__global__ __launch_bounds__(1024, 1)
void dsa_select_seed_subs_kernel(
    const float* __restrict__ sub_ub,
    uint32_t n_sub,
    uint32_t max_local_pages,
    uint32_t n_seed,
    uint32_t include_staged,
    uint32_t M,
    uint32_t* __restrict__ sub_flags,
    uint32_t* __restrict__ items,        // [M, max_local_pages*4 + 1]
    uint32_t* __restrict__ wave1_count,  // [M] end of the wave-1 items
    uint32_t* __restrict__ total_count)  // [M] end of all items (wave 2 appends here)
{
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint64_t stride = uint64_t(max_local_pages) * CTX_V6_SUBS_PER_PAGE;
    const float* ub = sub_ub + uint64_t(row) * stride;
    uint32_t* fl = sub_flags + uint64_t(row) * stride;

    __shared__ uint32_t sm_hist[256];
    __shared__ uint32_t sm_prefix, sm_need;
    uint32_t prefix = 0u;
    if (n_sub > n_seed) {
        uint32_t mask = 0u, need = n_seed;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < 256u) sm_hist[tid] = 0u;
            __syncthreads();
            for (uint32_t i = tid; i < n_sub; i += 1024u) {
                uint32_t u = float_to_ordered_u32(ub[i]);
                if ((u & mask) == prefix) atomicAdd(&sm_hist[(u >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid < 32u) {
                // lane owns bins [8*lane, 8*lane + 8); above = count in bins owned by higher lanes
                uint32_t c[8], sum = 0u;
#pragma unroll
                for (int b = 0; b < 8; b++) { c[b] = sm_hist[lane * 8u + b]; sum += c[b]; }
                uint32_t incl = sum;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    uint32_t v = __shfl_down_sync(0xFFFFFFFFu, incl, off);
                    if (lane + uint32_t(off) < 32u) incl += v;
                }
                uint32_t acc = incl - sum;
                if (acc < need && acc + sum >= need) {
#pragma unroll
                    for (int b = 7; b >= 0; b--) {
                        if (acc + c[b] >= need) {
                            sm_prefix = prefix | ((lane * 8u + uint32_t(b)) << shift);
                            sm_need = need - acc;
                            break;
                        }
                        acc += c[b];
                    }
                }
            }
            __syncthreads();
            prefix = sm_prefix;
            need = sm_need;
            mask |= 0xFFu << shift;
        }
    }
    __shared__ uint32_t sm_cnt;
    if (tid == 0u) sm_cnt = 0u;
    __syncthreads();
    uint32_t* list = items + uint64_t(row) * (stride + 1u);
    for (uint32_t i = tid; i < n_sub; i += 1024u) {
        float v = ub[i];
        uint32_t f = (v != -FLT_MAX && float_to_ordered_u32(v) >= prefix) ? 1u : 0u;
        fl[i] = f;
        if (f) list[atomicAdd(&sm_cnt, 1u)] = i;
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t n = sm_cnt;
        if (include_staged) list[n++] = n_sub;  // staged ancestors are always scored in wave 1
        wave1_count[row] = n;
        total_count[row] = n;
    }
}

// ============================================================================
// 6. Wave-2 Certified Pruning Filter: unseeded sub-pages with U(S) >= tau (or NaN)
//    -> flag = 2 (MUST SCORE); strictly U(S) < tau stays 0 (PRUNED!).
//    Strict '<' guarantees exact ties are NEVER pruned!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dsa_filter_wave2_subs_kernel(
    const float* __restrict__ sub_ub,
    const uint32_t* __restrict__ pivot_u,
    uint32_t n_sub,
    uint32_t max_local_pages,
    uint32_t M,
    uint32_t* __restrict__ sub_flags,
    uint32_t* __restrict__ items,        // [M, max_local_pages*4 + 1]
    uint32_t* __restrict__ total_count)  // [M] list end; starts at the wave-1 end
{
    uint32_t row = blockIdx.y;
    uint32_t i   = blockIdx.x * 256u + threadIdx.x;
    if (row >= M) return;
    const uint64_t stride = uint64_t(max_local_pages) * CTX_V6_SUBS_PER_PAGE;
    const uint64_t idx = uint64_t(row) * stride + i;
    bool survive = false;
    if (i < n_sub && sub_flags[idx] == 0u) {  // flag 1 = seed: already scored in Wave 1
        float tau = ordered_u32_to_float(pivot_u[row]);
        float ub  = sub_ub[idx];
        survive = !(!isnan(ub) && !isnan(tau) && ub < tau);
        if (survive) sub_flags[idx] = 2u;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t bal = __ballot_sync(0xFFFFFFFFu, survive);
    if (bal == 0u) return;
    const uint32_t leader = __ffs(bal) - 1u;
    uint32_t base = 0u;
    if (lane == leader) base = atomicAdd(total_count + row, __popc(bal));
    base = __shfl_sync(0xFFFFFFFFu, base, leader);
    if (survive) items[uint64_t(row) * (stride + 1u) + base + __popc(bal & ((1u << lane) - 1u))] = i;
}

// ============================================================================
// 7. Persistent Exact FP32 DSA Scoring Kernel over 64-key sub-page work items
//    Grid: G persistent CTAs (all rows' items balanced over the grid), Block: 256 threads.
//    Item = sub-page index
//    (0 .. num_owned*4-1) or num_owned*4 for the staged ancestor block (<= 16 keys).
//    Items come from a compact per-row list (pruned waves) or are implicit 0..n-1.
//    16 threads/key, thread j owns dims [8j, 8j+8) of 4 keys and computes the 8-term
//    partials of all 32 heads (FP32 Q read once per head for 4 keys); a half-warp
//    reduce-scatter (8 shuffles per key per 8 heads) applies EXACTLY the xor-8/4/2/1
//    butterfly tree of halfwarp_sum_f32 per head, and 1 thread per key accumulates
//    sum_h fmaf(ReLU(dot_h), w_h, .) in head order. The next item's keys are prefetched.
//    Per-key arithmetic is therefore bit-identical to the strided pipeline scorer.
// ============================================================================
__device__ __forceinline__ void unpack_bf16x8(const uint4& v, float f[8]) {
    __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
    __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
    f[0] = __bfloat162float(b0.x); f[1] = __bfloat162float(b0.y);
    f[2] = __bfloat162float(b1.x); f[3] = __bfloat162float(b1.y);
    f[4] = __bfloat162float(b2.x); f[5] = __bfloat162float(b2.y);
    f[6] = __bfloat162float(b3.x); f[7] = __bfloat162float(b3.y);
}

// Same FP32 op sequence as the strided scorer: 1 multiply then 7 chained FMAs.
__device__ __forceinline__ float dot8_partial(const float4& qa, const float4& qb, const float k[8]) {
    float dot = qa.x * k[0];
    dot = fmaf(qa.y, k[1], dot);
    dot = fmaf(qa.z, k[2], dot);
    dot = fmaf(qa.w, k[3], dot);
    dot = fmaf(qb.x, k[4], dot);
    dot = fmaf(qb.y, k[5], dot);
    dot = fmaf(qb.z, k[6], dot);
    dot = fmaf(qb.w, k[7], dot);
    return dot;
}

// Item geometry: 64 keys (sub-page) or the staged block (16 keys). Thread (k_local = tid >> 4,
// j = tid & 15) owns dims [8j, 8j+8) of keys k_local + 16i, i = 0..3.
struct ScoreItem {
    const __nv_bfloat16* key_ptr0;
    uint32_t live_keys;    // sub-page: keys [0, live_keys) are committed
    uint32_t staged_mask;  // staged block: bit k = key k is a live ancestor
    bool     staged;
};

__device__ __forceinline__ bool score_key_live(const ScoreItem& it, uint32_t key) {
    return it.staged ? (key < 16u && ((it.staged_mask >> key) & 1u) != 0u) : (key < it.live_keys);
}

__device__ __forceinline__ void load_item_keys(const ScoreItem& it, uint32_t k_local, uint32_t j,
                                               uint4 (&kv)[4]) {
#pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
        const uint32_t key = k_local + 16u * i;
        kv[i] = make_uint4(0u, 0u, 0u, 0u);
        if (score_key_live(it, key)) {
            kv[i] = __ldg(reinterpret_cast<const uint4*>(it.key_ptr0 + uint64_t(key) * CTX_V6_DSA_DIM) + j);
        }
    }
}

// Computes the 32 head dots of the 4 keys owned by this thread's half-warp and stores them in
// sm_dot[key][h] (row stride 33). Per head quarter (8 heads) every lane computes 8-term
// partials for 8 heads x 4 keys, then a select-free half-warp reduce-scatter reproduces EXACTLY
// the xor-8/4/2/1 butterfly of halfwarp_sum_f32: lane j evaluates head slot i as head
// 8*quarter + (i ^ m), m = 4*b8 + 2*b4 + b2 (b = lane bits 3/2/1), so at every level the kept
// slots [0, N/2) of both partners name the same heads and each level adds own + partner.
// After xor-8/4/2 (7 shuffles) and the final xor-1 all-reduce step, lanes j and j^1 hold head
// 8*quarter + (j >> 1).
__device__ __forceinline__ void score_keys_to_smem(const float4* __restrict__ sm_q4,
                                                   const uint4 (&kv)[4], float* __restrict__ sm_dot)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t k_local = tid >> 4u;
    const uint32_t j = tid & 15u;
    const uint32_t hmask = (tid & 16u) ? 0xFFFF0000u : 0x0000FFFFu;
    const uint32_t m = (j >> 1u) & 7u;  // 4*b8 + 2*b4 + b2
    float kf[4][8];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) unpack_bf16x8(kv[i], kf[i]);
#pragma unroll 1
    for (uint32_t quarter = 0u; quarter < 4u; quarter++) {
        float p[4][8];
#pragma unroll
        for (uint32_t s = 0u; s < 8u; s++) {
            const uint32_t h = quarter * 8u + (s ^ m);
            const float4 qa = sm_q4[h * 32u + j];
            const float4 qb = sm_q4[h * 32u + 16u + j];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; i++) p[i][s] = dot8_partial(qa, qb, kf[i]);
        }
        float r[4];
#pragma unroll
        for (uint32_t i = 0u; i < 4u; i++) {
            float a[4], b[2];
#pragma unroll
            for (uint32_t s = 0u; s < 4u; s++) a[s] = p[i][s] + __shfl_xor_sync(hmask, p[i][s + 4u], 8);
#pragma unroll
            for (uint32_t s = 0u; s < 2u; s++) b[s] = a[s] + __shfl_xor_sync(hmask, a[s + 2u], 4);
            float c = b[0] + __shfl_xor_sync(hmask, b[1], 2);
            r[i] = c + __shfl_xor_sync(hmask, c, 1);
        }
        const uint32_t h = quarter * 8u + (j >> 1u);
#pragma unroll
        for (uint32_t i = 0u; i < 4u; i++) {
            if ((i >> 1u) == (j & 1u)) {  // even lane stores keys 0,1; odd lane keys 2,3
                sm_dot[(k_local + 16u * i) * (CTX_V6_DSA_HEADS + 1u) + h] = r[i];
            }
        }
    }
}

static constexpr uint32_t DSA_SCORE_STAGE_SMEM = CTX_V6_SUB_TOKENS * (CTX_V6_DSA_HEADS + 1u);
static constexpr uint32_t DSA_SCORE_LIST_STRIDE_PAD = 1u;  // + staged item per row

// Loads Q[row] (BF16 -> exact FP32) and w[row] into shared memory. Layout: head h, 8-dim
// chunk j -> sm_q4[h*32 + j] = dims [8j, 8j+4), sm_q4[h*32 + 16 + j] = dims [8j+4, 8j+8), so
// the 16 lanes of a key read 16 consecutive float4 (conflict-free).
__device__ __forceinline__ void load_q_row(const __nv_bfloat16* __restrict__ q_idx,
                                           const __nv_bfloat16* __restrict__ head_w_bf16,
                                           const float* __restrict__ head_w_f32, uint32_t row,
                                           float4* __restrict__ sm_q4, float* __restrict__ sm_w) {
    const uint32_t tid = threadIdx.x;
    const uint4* qp4 = reinterpret_cast<const uint4*>(
        q_idx + uint64_t(row) * (CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM));
    const uint32_t h  = tid >> 3u;
    const uint32_t j0 = (tid & 7u) * 2u;
    float f[8];
#pragma unroll
    for (uint32_t c = 0u; c < 2u; c++) {
        unpack_bf16x8(qp4[2u * tid + c], f);
        sm_q4[h * 32u + j0 + c]       = make_float4(f[0], f[1], f[2], f[3]);
        sm_q4[h * 32u + 16u + j0 + c] = make_float4(f[4], f[5], f[6], f[7]);
    }
    if (tid < CTX_V6_DSA_HEADS) {
        sm_w[tid] = head_w_bf16 ? __bfloat162float(head_w_bf16[row * CTX_V6_DSA_HEADS + tid])
                                : head_w_f32[row * CTX_V6_DSA_HEADS + tid];
    }
}

// Flattened (row, list index) work cursor over all rows' item ranges [lo[r], hi[r]).
struct ScoreCursor {
    uint32_t row, it;
};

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
    const uint32_t* __restrict__ items,       // [M, max_local_pages*4 + 1] or nullptr (implicit)
    const uint32_t* __restrict__ item_lo,     // [M] first list index (nullptr => 0)
    const uint32_t* __restrict__ item_count,  // [M] list end (used when items != nullptr)
    uint32_t max_local_keys,
    float* __restrict__ out_scores,
    uint32_t* __restrict__ out_logical_pos,
    uint32_t* __restrict__ out_phys_slots)
{
    const uint32_t n_sub = num_owned_pages * CTX_V6_SUBS_PER_PAGE;
    const uint64_t list_stride = uint64_t(max_local_pages) * CTX_V6_SUBS_PER_PAGE + DSA_SCORE_LIST_STRIDE_PAD;
    const uint32_t tid = threadIdx.x;

    // Balance all rows' items over the whole grid: CTA c owns the contiguous flattened range
    // [c*chunk, (c+1)*chunk) of sum_r (hi[r] - lo[r]) items.
    uint32_t total = 0u;
    for (uint32_t r = 0u; r < M; r++) {
        const uint32_t lo = (items && item_lo) ? item_lo[r] : 0u;
        const uint32_t hi = items ? item_count[r] : n_sub + (include_staged ? 1u : 0u);
        total += (hi > lo) ? hi - lo : 0u;
    }
    const uint32_t chunk = (total + gridDim.x - 1u) / gridDim.x;
    const uint32_t g0 = blockIdx.x * chunk;
    const uint32_t g1 = min(total, g0 + chunk);
    if (g0 >= g1) return;

    auto row_lo = [&](uint32_t r) { return (items && item_lo) ? item_lo[r] : 0u; };
    auto row_hi = [&](uint32_t r) { return items ? item_count[r] : n_sub + (include_staged ? 1u : 0u); };
    // Locate flattened index g0.
    ScoreCursor cur{0u, 0u};
    {
        uint32_t g = g0;
        for (uint32_t r = 0u; r < M; r++) {
            const uint32_t lo = row_lo(r), hi = row_hi(r);
            const uint32_t len = (hi > lo) ? hi - lo : 0u;
            if (g < len) { cur.row = r; cur.it = lo + g; break; }
            g -= len;
        }
    }
    auto advance = [&](ScoreCursor c) {
        c.it++;
        while (c.row < M && c.it >= row_hi(c.row)) {
            c.row++;
            if (c.row < M) c.it = row_lo(c.row);
        }
        return c;
    };
    auto make_item = [&](ScoreCursor c, uint32_t& item) {
        item = items ? items[uint64_t(c.row) * list_stride + c.it] : c.it;
        ScoreItem si{};
        si.staged = (item >= n_sub);
        if (!si.staged) {
            const uint32_t page = item >> 2u;
            const uint32_t s0 = (item & 3u) * CTX_V6_SUB_TOKENS;
            const uint32_t sub_start = (owned_pages[page] << CTX_V6_PAGE_SHIFT) + s0;
            if (committed_kv_len > sub_start) {
                uint32_t rem = committed_kv_len - sub_start;
                si.live_keys = (rem < CTX_V6_SUB_TOKENS) ? rem : CTX_V6_SUB_TOKENS;
            }
            si.key_ptr0 = dsa_pages + (uint64_t(page) * CTX_V6_PAGE_TOKENS + s0) * CTX_V6_DSA_DIM;
        } else {
            uint32_t mask = ancestor_mask ? ancestor_mask[c.row] : ((2u << c.row) - 1u);
            si.staged_mask = (M >= 32u) ? mask : (mask & ((1u << M) - 1u));
            si.key_ptr0 = stage_dsa;
        }
        return si;
    };

    __shared__ float4 sm_q4[CTX_V6_DSA_HEADS * 32u];          // Q[row] FP32 (16 KB)
    __shared__ float  sm_w[CTX_V6_DSA_HEADS];
    __shared__ float  sm_dot[DSA_SCORE_STAGE_SMEM];           // [64 keys][33]

    const uint32_t k_local = tid >> 4u, j = tid & 15u;
    uint32_t item = 0u;
    ScoreItem si = make_item(cur, item);
    uint4 kv[4];
    load_item_keys(si, k_local, j, kv);
    uint32_t q_row = 0xFFFFFFFFu;
    for (uint32_t g = g0; g < g1; g++) {
        if (cur.row != q_row) {  // CTA-uniform; previous item's smem use ended at the last sync
            load_q_row(q_idx, head_w_bf16, head_w_f32, cur.row, sm_q4, sm_w);
            q_row = cur.row;
            __syncthreads();
        }
        score_keys_to_smem(sm_q4, kv, sm_dot);
        // Prefetch the next item's keys before the per-key head accumulation.
        ScoreCursor nxt_c = cur;
        ScoreItem nxt{};
        uint32_t item_next = 0u;
        if (g + 1u < g1) {
            nxt_c = advance(cur);
            nxt = make_item(nxt_c, item_next);
            load_item_keys(nxt, k_local, j, kv);
        }
        __syncthreads();
        const uint32_t n_keys = si.staged ? 16u : CTX_V6_SUB_TOKENS;
        if (tid < n_keys) {
            const bool live = score_key_live(si, tid);
            float total_s = 0.0f;
#pragma unroll 8
            for (uint32_t h = 0u; h < CTX_V6_DSA_HEADS; h++) {
                total_s = fmaf(fmaxf(sm_dot[tid * (CTX_V6_DSA_HEADS + 1u) + h], 0.0f), sm_w[h], total_s);
            }
            const uint64_t row_out_base = uint64_t(cur.row) * max_local_keys;
            uint32_t lpos = CTX_V6_INVALID_SLOT, slot = CTX_V6_INVALID_SLOT;
            uint64_t out0;
            if (si.staged) {
                out0 = row_out_base + uint64_t(num_owned_pages) * CTX_V6_PAGE_TOKENS;
                if (live) {
                    lpos = committed_kv_len + (node_depths ? node_depths[tid] : tid);
                    slot = CTX_V6_STAGED_BIT | tid;
                }
            } else {
                out0 = row_out_base + uint64_t(item) * CTX_V6_SUB_TOKENS;
                if (live) {
                    lpos = (owned_pages[item >> 2u] << CTX_V6_PAGE_SHIFT) + (item & 3u) * CTX_V6_SUB_TOKENS + tid;
                    slot = lpos;
                }
            }
            out_scores[out0 + tid]      = live ? total_s : -FLT_MAX;
            out_logical_pos[out0 + tid] = lpos;
            out_phys_slots[out0 + tid]  = slot;
        }
        __syncthreads();  // sm_dot / sm_q4 are rewritten by the next item
        cur = nxt_c;
        item = item_next;
        si = nxt;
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

// Find pivot bucket for a 2048-bin (or 1024-bin) histogram descending from high -> low.
// Block-parallel suffix scan (256 threads x 8 / 4 bins) with the exact semantics of a serial
// high -> low scan: chosen = first bin b with acc + h[b] >= target, cnt_gt = acc above it;
// if no bin qualifies: chosen = 0, cnt_gt = acc0 + total.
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
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    const uint32_t per = num_bins >> 8u;  // 8 or 4 bins per thread (thread t owns [t*per, t*per+per))
    const uint32_t* hp = hist + uint64_t(row) * num_bins + tid * per;
    uint32_t c[8];
    uint32_t sum = 0u;
#pragma unroll
    for (uint32_t b = 0u; b < 8u; b++) {
        c[b] = (b < per) ? hp[b] : 0u;
        sum += c[b];
    }
    const uint32_t acc0 = cnt_gt[row];
    const uint32_t target = (keep_k > 0u) ? keep_k : 1u;

    // above = count in bins owned by higher threads (suffix scan, exact integer math)
    uint32_t incl = sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t v = __shfl_down_sync(0xFFFFFFFFu, incl, off);
        if (lane + uint32_t(off) < 32u) incl += v;
    }
    __shared__ uint32_t sm_wt[8];
    if (lane == 0u) sm_wt[warp] = incl;
    __syncthreads();
    uint32_t above = incl - sum;
    for (uint32_t w = warp + 1u; w < 8u; w++) above += sm_wt[w];

    uint32_t acc = acc0 + above;
    if ((tid == 255u || acc < target) && acc + sum >= target) {
        uint32_t chosen = 0u;
#pragma unroll
        for (int b = 7; b >= 0; b--) {
            if (uint32_t(b) >= per) continue;
            if (acc + c[b] >= target) {
                chosen = tid * per + uint32_t(b);
                break;
            }
            acc += c[b];
        }
        pivot_u[row] |= (chosen << shift_bits);
        cnt_gt[row] = acc;  // Exact count strictly ABOVE chosen bucket!
    } else if (tid == 0u && acc + sum < target) {
        cnt_gt[row] = acc + sum - c[0];  // No bucket reaches target: chosen = 0, strictly above bin 0
    }
}

// ============================================================================
// 10b. Work-list driven exact radix passes. Items are 64-key sub-pages (index
//      0 .. n_sub-1) or the staged ancestor block (index n_sub, <= 16 keys).
//      Each CTA processes 4 items per iteration (64 threads per item); the
//      iteration count is uniform across the CTA, so __syncthreads is legal.
// ============================================================================
struct RadixItems {
    const uint32_t* items;   // [M, list_stride] compact list, or nullptr => implicit 0 .. n_implicit-1
    const uint32_t* lo;      // [M] first list index (nullptr => 0)
    const uint32_t* hi;      // [M] list end (used when items != nullptr)
    uint32_t n_implicit;     // n_sub + include_staged
    uint32_t n_sub;          // num_owned_pages * 4
    uint32_t num_owned_pages;
    uint32_t list_stride;    // max_local_pages * 4 + 1
};

__device__ __forceinline__ void radix_item_range(const RadixItems& ri, uint32_t row, uint32_t& b, uint32_t& e) {
    b = (ri.items && ri.lo) ? ri.lo[row] : 0u;
    e = ri.items ? ri.hi[row] : ri.n_implicit;
}

__device__ __forceinline__ uint32_t radix_item_at(const RadixItems& ri, uint32_t row, uint32_t it) {
    return ri.items ? ri.items[uint64_t(row) * ri.list_stride + it] : it;
}

// Score-buffer index of key k (0..63) of `item`; false when the key does not exist.
__device__ __forceinline__ bool radix_key_index(const RadixItems& ri, uint32_t row, uint32_t max_local_keys,
                                                uint32_t item, uint32_t k, uint64_t& idx) {
    const uint64_t base = uint64_t(row) * max_local_keys;
    if (item < ri.n_sub) {
        idx = base + uint64_t(item) * CTX_V6_SUB_TOKENS + k;
        return true;
    }
    idx = base + uint64_t(ri.num_owned_pages) * CTX_V6_PAGE_TOKENS + k;
    return k < CTX_V6_MAX_M;
}

// Warp-aggregated histogram increment: one atomic per distinct bin per warp (exact counts).
// Must be called by all 32 lanes of the warp.
__device__ __forceinline__ void hist_add_warp(uint32_t* __restrict__ hist, uint32_t bin, bool act) {
    const uint32_t peers = __match_any_sync(0xFFFFFFFFu, act ? bin : 0xFFFFFFFFu);
    if (act && (threadIdx.x & 31u) == uint32_t(__ffs(peers) - 1)) atomicAdd(hist + bin, __popc(peers));
}

// PASS 1: bits 31..21 -> 2048 bins; PASS 2: bits 20..10 of keys with (u >> 21) == B1;
// PASS 3: bits 9..0 of keys with (u >> 10) == (B1, B2).
template <int PASS>
__global__ __launch_bounds__(256, 4)
void dsa_radix_hist_items_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ phys_slots,
    RadixItems ri,
    const uint32_t* __restrict__ pivot_u,
    uint32_t max_local_keys,
    uint32_t M,
    uint32_t* __restrict__ hist)
{
    const uint32_t row = blockIdx.y;
    if (row >= M) return;
    uint32_t b, e;
    radix_item_range(ri, row, b, e);
    const uint32_t slot = threadIdx.x >> 6u, k = threadIdx.x & 63u;
    const uint32_t piv = (PASS == 1) ? 0u : pivot_u[row];
    uint32_t* h = hist + uint64_t(row) * ((PASS == 3) ? 1024u : 2048u);
    for (uint32_t base = b + blockIdx.x * 4u; base < e; base += gridDim.x * 4u) {
        const uint32_t it = base + slot;  // warp-uniform
        bool act = false;
        uint32_t u = 0u;
        if (it < e) {
            uint64_t idx;
            act = radix_key_index(ri, row, max_local_keys, radix_item_at(ri, row, it), k, idx) &&
                  (phys_slots[idx] != CTX_V6_INVALID_SLOT);
            if (act) u = float_to_ordered_u32(scores[idx]);
        }
        if (PASS == 1) {
            hist_add_warp(h, u >> 21u, act);
        } else if (PASS == 2) {
            hist_add_warp(h, (u >> 10u) & 2047u, act && ((u >> 21u) == (piv >> 21u)));
        } else {
            hist_add_warp(h, u & 1023u, act && ((u >> 10u) == (piv >> 10u)));
        }
    }
}

// Pass 4a: exact tie count (u == u_thresh) per item -> eq_per_item[row][item index].
__global__ __launch_bounds__(256, 4)
void dsa_radix_count_eq_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ phys_slots,
    RadixItems ri,
    const uint32_t* __restrict__ pivot_u,
    uint32_t max_local_keys,
    uint32_t M,
    uint32_t* __restrict__ eq_per_item)
{
    const uint32_t row = blockIdx.y;
    if (row >= M) return;
    uint32_t b, e;
    radix_item_range(ri, row, b, e);
    const uint32_t tid = threadIdx.x, slot = tid >> 6u, k = tid & 63u;
    const uint32_t warp = tid >> 5u, lane = tid & 31u;
    const uint32_t u_th = pivot_u[row];
    __shared__ uint32_t sm_c[8];
    for (uint32_t base = b + blockIdx.x * 4u; base < e; base += gridDim.x * 4u) {
        const uint32_t it = base + slot;
        uint32_t item = 0u;
        bool is_eq = false;
        if (it < e) {
            item = radix_item_at(ri, row, it);
            uint64_t idx;
            is_eq = radix_key_index(ri, row, max_local_keys, item, k, idx) &&
                    phys_slots[idx] != CTX_V6_INVALID_SLOT && float_to_ordered_u32(scores[idx]) == u_th;
        }
        const uint32_t wc = __popc(__ballot_sync(0xFFFFFFFFu, is_eq));
        if (lane == 0u) sm_c[warp] = wc;
        __syncthreads();
        if (it < e && k == 0u) {
            eq_per_item[uint64_t(row) * ri.list_stride + item] = sm_c[2u * slot] + sm_c[2u * slot + 1u];
        }
        __syncthreads();
    }
}

// Pass 4b: exclusive prefix sum of the per-item tie counts in item-index order (= ascending
// logical position; the staged block is last). Items that were not scored count 0.
__global__ __launch_bounds__(1024, 1)
void dsa_radix_scan_eq_kernel(
    const uint32_t* __restrict__ eq_per_item,
    const uint32_t* __restrict__ cnt_gt,
    const uint32_t* __restrict__ sub_flags,   // [M, max_local_pages*4] or nullptr (all scored)
    uint32_t n_sub,
    uint32_t include_staged,
    uint32_t list_stride,
    uint32_t keep_k,
    uint32_t M,
    uint32_t* __restrict__ eq_prefix,
    uint32_t* __restrict__ out_counts)
{
    uint32_t row = blockIdx.x;
    if (row >= M) return;
    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    const uint32_t n = n_sub + (include_staged ? 1u : 0u);
    const uint32_t* src = eq_per_item + uint64_t(row) * list_stride;
    const uint32_t* fl  = sub_flags ? sub_flags + uint64_t(row) * (list_stride - 1u) : nullptr;
    uint32_t* dst       = eq_prefix + uint64_t(row) * list_stride;
    auto val = [&](uint32_t i) -> uint32_t {
        return (fl && i < n_sub && fl[i] == 0u) ? 0u : src[i];
    };

    // Thread t owns the contiguous chunk [t*per, min((t+1)*per, n)).
    uint32_t per = (n + 1023u) >> 10u;
    uint32_t b0 = tid * per;
    uint32_t b1 = min(b0 + per, n);
    uint32_t sum = 0u;
    for (uint32_t i = b0; i < b1; i++) sum += val(i);

    uint32_t incl = sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t v = __shfl_up_sync(0xFFFFFFFFu, incl, off);
        if (lane >= uint32_t(off)) incl += v;
    }
    __shared__ uint32_t sm_wt[32];
    if (lane == 31u) sm_wt[warp] = incl;
    __syncthreads();
    if (warp == 0u) {
        uint32_t v = sm_wt[lane];
        uint32_t x = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t y = __shfl_up_sync(0xFFFFFFFFu, x, off);
            if (lane >= uint32_t(off)) x += y;
        }
        sm_wt[lane] = x - v;  // exclusive warp offsets
    }
    __syncthreads();
    uint32_t run = sm_wt[warp] + incl - sum;
    for (uint32_t i = b0; i < b1; i++) {
        dst[i] = run;
        run += val(i);
    }
    if (tid == 1023u) {
        uint32_t total_avail = cnt_gt[row] + run;  // thread 1023 ends at the global total
        out_counts[row] = (total_avail < keep_k) ? total_avail : keep_k;
    }
}

// Pass 4c: Exact Extract into [M, keep_k] (zero overflow even with 1M ties!)
__global__ __launch_bounds__(256, 4)
void dsa_radix_extract_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ logical_pos,
    const uint32_t* __restrict__ phys_slots,
    RadixItems ri,
    const uint32_t* __restrict__ pivot_u,
    const uint32_t* __restrict__ cnt_gt,
    const uint32_t* __restrict__ eq_prefix,
    uint32_t max_local_keys,
    uint32_t keep_k,
    uint32_t M,
    uint32_t* __restrict__ gt_write,
    uint32_t* __restrict__ out_slots,
    uint32_t* __restrict__ out_pos,
    float* __restrict__ out_scores)
{
    const uint32_t row = blockIdx.y;
    if (row >= M) return;
    uint32_t b, e;
    radix_item_range(ri, row, b, e);
    const uint32_t tid = threadIdx.x, slot = tid >> 6u, k = tid & 63u;
    const uint32_t warp = tid >> 5u, lane = tid & 31u;
    const uint32_t u_th = pivot_u[row];
    const uint32_t base_gt = cnt_gt[row];
    const uint32_t need_eq = (keep_k > base_gt) ? (keep_k - base_gt) : 0u;
    const uint64_t out_row = uint64_t(row) * keep_k;
    __shared__ uint32_t sm_wcnt[8];

    for (uint32_t base = b + blockIdx.x * 4u; base < e; base += gridDim.x * 4u) {
        const uint32_t it = base + slot;
        bool valid = false;
        uint32_t item = 0u, slot_v = CTX_V6_INVALID_SLOT, u = 0u, eq_base = 0u;
        float sc = -FLT_MAX;
        uint64_t idx = 0u;
        if (it < e) {
            item = radix_item_at(ri, row, it);
            if (radix_key_index(ri, row, max_local_keys, item, k, idx)) {
                slot_v = phys_slots[idx];
                valid = (slot_v != CTX_V6_INVALID_SLOT);
            }
            if (valid) {
                sc = scores[idx];
                u = float_to_ordered_u32(sc);
            }
            eq_base = eq_prefix[uint64_t(row) * ri.list_stride + item];
        }

        // 1) Strictly greater than u_th -> guaranteed in Top-K!
        if (valid && u > u_th) {
            uint32_t dst_i = atomicAdd(gt_write + row, 1u);
            if (dst_i < base_gt) {
                out_slots[out_row + dst_i]  = slot_v;
                out_pos[out_row + dst_i]    = logical_pos[idx];
                out_scores[out_row + dst_i] = sc;
            }
        }

        // 2) Exact ties (u == u_th) -> preserve exact ascending logical_pos order! Keys of a
        //    committed sub-page are ascending in k; the staged block ranks by logical_pos.
        const bool is_eq = valid && (u == u_th) && (eq_base < need_eq);
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0u) sm_wcnt[warp] = __popc(ballot);
        __syncthreads();
        if (is_eq) {
            uint32_t in_item_rank = 0u;
            if (item < ri.n_sub) {
                if (warp & 1u) in_item_rank += sm_wcnt[warp - 1u];
                in_item_rank += __popc(ballot & ((1u << lane) - 1u));
            } else {
                const uint32_t my_pos = logical_pos[idx];
                const uint64_t sbase = uint64_t(row) * max_local_keys +
                                       uint64_t(ri.num_owned_pages) * CTX_V6_PAGE_TOKENS;
                for (uint32_t jk = 0u; jk < CTX_V6_MAX_M; jk++) {
                    if (jk == k) continue;
                    if (phys_slots[sbase + jk] != CTX_V6_INVALID_SLOT &&
                        float_to_ordered_u32(scores[sbase + jk]) == u_th) {
                        uint32_t jp = logical_pos[sbase + jk];
                        if (jp < my_pos || (jp == my_pos && jk < k)) in_item_rank++;
                    }
                }
            }
            const uint32_t eq_rank = eq_base + in_item_rank;
            if (eq_rank < need_eq) {
                const uint32_t dst_i = base_gt + eq_rank;
                out_slots[out_row + dst_i]  = slot_v;
                out_pos[out_row + dst_i]    = logical_pos[idx];
                out_scores[out_row + dst_i] = sc;
            }
        }
        __syncthreads();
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
            sm_s[i]  = -INFINITY;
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

#if KIMI_TURBO_DSA_TC || defined(KIMI_DSA_TC_AB_TEST)
// --turbo Tensor-Core (BF16 m16n8k16) strided DSA scorer: 1 CTA (128 threads = 4 warps) per (256-key page, row).
// Loads Q[32, 128] BF16 once per page into XOR-swizzled SMEM (8 KiB) and double-buffers 64-key K tiles (2 x 16 KiB)
// via 16-byte cp.async. Each warp scores 16 keys x 32 heads with 32 mma_m16n8k16_bf16 + 0-conflict ldmatrix.x4,
// applies ReLU + head weights in registers with a 4-lane warp shuffle (no SMEM reduction), and writes 16 contiguous
// keys per warp. 41.2 KiB SMEM -> 2 resident CTAs/SM.
struct alignas(16) DsaTcSmem {
    uint4 q[CTX_V6_DSA_HEADS][16];             // 32 x 128 BF16 =  8,192 B
    uint4 k[2][CTX_V6_SUB_TOKENS][16];         // 2 x 64 x 128 BF16 = 32,768 B
    float w[CTX_V6_DSA_HEADS];                 // 128 B
};
static_assert(sizeof(DsaTcSmem) == 41088u, "DsaTcSmem must stay under 48 KiB for 2 CTAs/SM");

__device__ __forceinline__ uint32_t dsa_tc_swizzle(uint32_t row, uint32_t c) {
    return c ^ (row & 7u);
}

__device__ __forceinline__ void dsa_tc_cp_async16(void* smem_dst, const void* gmem_src) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void dsa_tc_ldmatrix_x4(const void* smem_ptr, uint32_t (&reg)[4]) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
                 : "r"(addr) : "memory");
}

template <bool Batched>
__global__ __launch_bounds__(128, 2)
void dsa_strided_tc_score_kernel(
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
    static_assert(CTX_V6_PAGE_TOKENS == 256u && CTX_V6_SUB_TOKENS == 64u &&
                  CTX_V6_DSA_HEADS == 32u && CTX_V6_DSA_DIM == 128u);
    const uint32_t row = blockIdx.y;
    const uint32_t blk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (row >= total_rows) return;

    __shared__ CtxV6BatchDsaSeqDesc sm_desc;
    __shared__ uint32_t sm_r_in_seq;
    __shared__ uint32_t sm_st_blks;
    __shared__ uint32_t sm_mask;
    __shared__ DsaTcSmem sm;

    if (tid == 0u) {
        sm_desc    = load_dsa_seq_desc<Batched>(seq_descs, row_seq_map, num_seqs, row, single_desc);
        sm_st_blks = dsa_seq_staged_blks(sm_desc);
        const uint32_t global_row = row + (Batched ? single_desc.row_start : 0u);
        const uint32_t r_in       = (global_row >= sm_desc.row_start) ? (global_row - sm_desc.row_start) : 0u;
        sm_r_in_seq = r_in;
        sm_mask     = (sm_desc.d_ancestor_mask != nullptr && r_in < sm_desc.row_count)
                          ? sm_desc.d_ancestor_mask[r_in]
                          : 0u;
    }
    __syncthreads();

    if (!sm_desc.need_dsa || sm_r_in_seq >= sm_desc.row_count) return;
    if (blk >= sm_desc.num_owned_pages + sm_st_blks) return;

    const uint32_t r_in_seq = sm_r_in_seq;
    const uint32_t mask     = sm_mask;
    const bool staged       = (blk >= sm_desc.num_owned_pages);
    const uint64_t stride_elems = (dsa_page_stride_elems > 0ull)
        ? dsa_page_stride_elems
        : (uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_DSA_DIM);

    const __nv_bfloat16* base = nullptr;
    uint32_t page_start = 0u, s0 = 0u, live_end = 0u;
    if (!staged) {
        const uint32_t lp = sm_desc.d_owned_logical_pages ? sm_desc.d_owned_logical_pages[blk] : blk;
        page_start = lp << CTX_V6_PAGE_SHIFT;
        uint32_t valid = 0u;
        if (sm_desc.committed_kv_len > page_start) {
            const uint32_t rem = sm_desc.committed_kv_len - page_start;
            valid = (rem < CTX_V6_PAGE_TOKENS) ? rem : CTX_V6_PAGE_TOKENS;
        }
        const uint32_t phys = (sm_desc.d_local_page_table != nullptr && lp < sm_desc.max_logical_pages)
            ? sm_desc.d_local_page_table[lp]
            : CTX_V6_INVALID_SLOT;
        if (phys >= max_local_pages || dsa_layer_base == nullptr) valid = 0u;
        if (valid > 0u) base = dsa_layer_base + uint64_t(phys) * stride_elems;
        live_end = valid;
    } else {
        s0       = (blk - sm_desc.num_owned_pages) * CTX_V6_PAGE_TOKENS;
        base     = sm_desc.d_stage_dsa + uint64_t(s0) * CTX_V6_DSA_DIM;
        live_end = (sm_desc.staged_count > s0) ? min(sm_desc.staged_count - s0, CTX_V6_PAGE_TOKENS) : 0u;
    }

    const uint64_t row_out_base = uint64_t(row) * max_keys_cap;
    if (live_end == 0u) {
        for (uint32_t k = tid; k < CTX_V6_PAGE_TOKENS; k += 128u) {
            const uint32_t key_idx = blk * CTX_V6_PAGE_TOKENS + k;
            if (key_idx < max_keys_cap) {
                const uint64_t oi = row_out_base + key_idx;
                out_scores[oi]      = -FLT_MAX;
                out_logical_pos[oi] = CTX_V6_INVALID_SLOT;
                out_phys_slots[oi]  = CTX_V6_INVALID_SLOT;
            }
        }
        return;
    }

    auto live = [&](uint32_t k_in_page) -> bool {
        if (!staged) return k_in_page < live_end;
        const uint32_t k_in = s0 + k_in_page;
        return (k_in < sm_desc.staged_count) &&
            ((sm_desc.d_ancestor_mask != nullptr) ? ((k_in < 32u) && (((mask >> k_in) & 1u) != 0u))
                                                  : (k_in <= r_in_seq));
    };

    auto load_k_tile = [&](uint32_t buf, uint32_t t0) {
#pragma unroll
        for (uint32_t i = tid; i < 1024u; i += 128u) {
            const uint32_t lk = i >> 4u;   // 0..63
            const uint32_t c  = i & 15u;   // 0..15
            const uint32_t kp = t0 + lk;
            if (live(kp)) {
                dsa_tc_cp_async16(&sm.k[buf][lk][dsa_tc_swizzle(lk, c)],
                                  base + uint64_t(kp) * CTX_V6_DSA_DIM + c * 8u);
            } else {
                sm.k[buf][lk][dsa_tc_swizzle(lk, c)] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // Prologue: load Q[32, 128], head weights w[32], and step-0 K[64, 128] into sm.k[0].
    const uint4* qp4 = reinterpret_cast<const uint4*>(
        q_idx + uint64_t(row) * (CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM));
#pragma unroll
    for (uint32_t i = tid; i < 512u; i += 128u) {
        const uint32_t h = i >> 4u;
        const uint32_t c = i & 15u;
        dsa_tc_cp_async16(&sm.q[h][dsa_tc_swizzle(h, c)], qp4 + i);
    }
    if (tid < CTX_V6_DSA_HEADS) {
        sm.w[tid] = head_w_bf16
            ? __bfloat162float(head_w_bf16[uint64_t(row) * CTX_V6_DSA_HEADS + tid])
            : head_w_f32[uint64_t(row) * CTX_V6_DSA_HEADS + tid];
    }
    load_k_tile(0u, 0u);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    const uint32_t warp = tid >> 5u;   // 0..3 -> 16 keys per warp
    const uint32_t lane = tid & 31u;
    const uint32_t t_in = lane & 3u;   // 0..3 -> 2 heads per 8-head tile
    float w_reg[4][2];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; h++) {
        w_reg[h][0] = sm.w[h * 8u + t_in * 2u];
        w_reg[h][1] = sm.w[h * 8u + t_in * 2u + 1u];
    }

    const uint32_t a_row = lane & 15u;
    const uint32_t a_col = lane >> 4u;
    const uint32_t b_row = (lane & 7u) | ((lane >> 4u) << 3u);
    const uint32_t b_col = (lane >> 3u) & 1u;

    for (uint32_t s = 0u; s < 4u; s++) {
        const uint32_t t0 = s * CTX_V6_SUB_TOKENS;
        const bool scored   = (t0 < live_end);
        const bool prefetch = (s + 1u < 4u) && ((t0 + CTX_V6_SUB_TOKENS) < live_end);

        if (prefetch) {
            load_k_tile((s + 1u) & 1u, t0 + CTX_V6_SUB_TOKENS);
        }

        if (scored) {
            const uint32_t buf = s & 1u;
            float dot[4][4] = {};
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ks++) {
                const uint32_t c0 = ks * 2u;
                uint32_t a[4];
                dsa_tc_ldmatrix_x4(&sm.k[buf][warp * 16u + a_row][dsa_tc_swizzle(a_row, c0 + a_col)], a);
#pragma unroll
                for (uint32_t hp = 0u; hp < 2u; hp++) {
                    uint32_t b[4];
                    dsa_tc_ldmatrix_x4(&sm.q[hp * 16u + b_row][dsa_tc_swizzle(b_row, c0 + b_col)], b);
                    kimi::mma_m16n8k16_bf16(dot[hp * 2u],      a, &b[0]);
                    kimi::mma_m16n8k16_bf16(dot[hp * 2u + 1u], a, &b[2]);
                }
            }

            float s0_val = 0.0f, s1_val = 0.0f;
#pragma unroll
            for (uint32_t h = 0u; h < 4u; h++) {
                s0_val = fmaf(fmaxf(dot[h][0], 0.0f), w_reg[h][0], s0_val);
                s0_val = fmaf(fmaxf(dot[h][1], 0.0f), w_reg[h][1], s0_val);
                s1_val = fmaf(fmaxf(dot[h][2], 0.0f), w_reg[h][0], s1_val);
                s1_val = fmaf(fmaxf(dot[h][3], 0.0f), w_reg[h][1], s1_val);
            }
            s0_val += __shfl_xor_sync(0xFFFFFFFFu, s0_val, 1);
            s0_val += __shfl_xor_sync(0xFFFFFFFFu, s0_val, 2);
            s1_val += __shfl_xor_sync(0xFFFFFFFFu, s1_val, 1);
            s1_val += __shfl_xor_sync(0xFFFFFFFFu, s1_val, 2);

            // Gather 16 key scores into lanes 0..15 for coalesced 64-byte stores.
            const uint32_t src_lane = (lane & 7u) * 4u;
            const float g0 = __shfl_sync(0xFFFFFFFFu, s0_val, src_lane);
            const float g1 = __shfl_sync(0xFFFFFFFFu, s1_val, src_lane);
            if (lane < 16u) {
                const uint32_t k_in_page = t0 + warp * 16u + lane;
                const uint32_t key_idx   = blk * CTX_V6_PAGE_TOKENS + k_in_page;
                if (key_idx < max_keys_cap) {
                    const uint64_t oi = row_out_base + key_idx;
                    if (live(k_in_page)) {
                        out_scores[oi] = (lane < 8u) ? g0 : g1;
                        if (staged) {
                            const uint32_t k_in = s0 + k_in_page;
                            const uint32_t dep  = sm_desc.d_node_depths ? sm_desc.d_node_depths[k_in] : k_in;
                            out_logical_pos[oi] = sm_desc.committed_kv_len + dep;
                            out_phys_slots[oi]  = CTX_V6_STAGED_BIT | k_in;
                        } else {
                            out_logical_pos[oi] = page_start + k_in_page;
                            out_phys_slots[oi]  = page_start + k_in_page;
                        }
                    } else {
                        out_scores[oi]      = -FLT_MAX;
                        out_logical_pos[oi] = CTX_V6_INVALID_SLOT;
                        out_phys_slots[oi]  = CTX_V6_INVALID_SLOT;
                    }
                }
            }
        } else if (lane < 16u) {
            const uint32_t k_in_page = t0 + warp * 16u + lane;
            const uint32_t key_idx   = blk * CTX_V6_PAGE_TOKENS + k_in_page;
            if (key_idx < max_keys_cap) {
                const uint64_t oi = row_out_base + key_idx;
                out_scores[oi]      = -FLT_MAX;
                out_logical_pos[oi] = CTX_V6_INVALID_SLOT;
                out_phys_slots[oi]  = CTX_V6_INVALID_SLOT;
            }
        }

        if (prefetch) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }
}
#endif  // KIMI_TURBO_DSA_TC || KIMI_DSA_TC_AB_TEST

// Tree path of dsa_strided_batched_score_kernel for one (page block, row): 4 steps of 64 keys. Thread
// (k_local = tid >> 4, j = tid & 15) holds dims [8j, 8j + 8) of keys k_local + 16i (i = 0..3) of the step, the
// next step's keys are loaded while the current step's head dots are accumulated. The head dots are the 8-term
// partials (1 multiply + 7 fmaf, as the 16-key path) summed over the 16 lanes by the same butterfly tree as
// halfwarp_sum_f32 (see score_keys_to_smem); thread k then forms sum_h fmaf(max(dot_h, 0), w_h, .) for h = 0..31.
// Outputs, including the -FLT_MAX / INVALID entries of dead keys, are the 16-key path's.
__device__ __forceinline__ void strided_score_block_tree(
    const CtxV6BatchDsaSeqDesc& d, uint32_t blk, uint32_t row, uint32_t r_in_seq, uint32_t mask,
    const __nv_bfloat16* __restrict__ dsa_layer_base, uint64_t stride_elems, uint32_t max_local_pages,
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ head_w_bf16,
    const float* __restrict__ head_w_f32, uint32_t max_keys_cap,
    float* __restrict__ out_scores, uint32_t* __restrict__ out_logical_pos, uint32_t* __restrict__ out_phys_slots)
{
    __shared__ float4 sm_q4[CTX_V6_DSA_HEADS * 32u];   // Q[row] FP32 (16 KB)
    __shared__ float  sm_w[CTX_V6_DSA_HEADS];
    __shared__ float  sm_dot[DSA_SCORE_STAGE_SMEM];     // [64 keys][33]

    const uint32_t tid = threadIdx.x;
    const uint32_t k_local = tid >> 4u, j = tid & 15u;
    load_q_row(q_idx, head_w_bf16, head_w_f32, row, sm_q4, sm_w);

    const bool staged = (blk >= d.num_owned_pages);
    const __nv_bfloat16* base = nullptr;
    uint32_t page_start = 0u, s0 = 0u, live_end = 0u;   // keys at or after live_end are never live
    if (!staged) {
        const uint32_t lp = d.d_owned_logical_pages ? d.d_owned_logical_pages[blk] : blk;
        page_start = lp << CTX_V6_PAGE_SHIFT;
        uint32_t valid = 0u;
        if (d.committed_kv_len > page_start) {
            const uint32_t rem = d.committed_kv_len - page_start;
            valid = (rem < CTX_V6_PAGE_TOKENS) ? rem : CTX_V6_PAGE_TOKENS;
        }
        const uint32_t phys = (d.d_local_page_table != nullptr && lp < d.max_logical_pages)
            ? d.d_local_page_table[lp]
            : CTX_V6_INVALID_SLOT;
        if (phys >= max_local_pages || dsa_layer_base == nullptr) valid = 0u;
        if (valid > 0u) base = dsa_layer_base + uint64_t(phys) * stride_elems;
        live_end = valid;
    } else {
        s0 = (blk - d.num_owned_pages) * CTX_V6_PAGE_TOKENS;
        base = d.d_stage_dsa + uint64_t(s0) * CTX_V6_DSA_DIM;
        live_end = (d.staged_count > s0) ? min(d.staged_count - s0, CTX_V6_PAGE_TOKENS) : 0u;
    }
    auto live = [&](uint32_t k_in_page) -> bool {
        if (!staged) return k_in_page < live_end;
        const uint32_t k_in = s0 + k_in_page;
        return (k_in < d.staged_count) &&
            ((d.d_ancestor_mask != nullptr) ? ((k_in < 32u) && (((mask >> k_in) & 1u) != 0u))
                                            : (k_in <= r_in_seq));
    };
    auto load_keys = [&](uint32_t t0, uint4 (&kv)[4]) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; i++) {
            const uint32_t key = t0 + k_local + 16u * i;
            kv[i] = make_uint4(0u, 0u, 0u, 0u);
            if (live(key)) kv[i] = __ldg(reinterpret_cast<const uint4*>(base + uint64_t(key) * CTX_V6_DSA_DIM) + j);
        }
    };

    uint4 kv[4];
    if (live_end > 0u) load_keys(0u, kv);
    __syncthreads();   // sm_q4 / sm_w written
    const uint64_t row_out_base = uint64_t(row) * max_keys_cap;
    for (uint32_t t0 = 0u; t0 < CTX_V6_PAGE_TOKENS; t0 += CTX_V6_SUB_TOKENS) {
        const bool scored = (t0 < live_end);   // CTA-uniform
        if (scored) {
            score_keys_to_smem(sm_q4, kv, sm_dot);
            if (t0 + CTX_V6_SUB_TOKENS < live_end) load_keys(t0 + CTX_V6_SUB_TOKENS, kv);
        }
        __syncthreads();   // sm_dot complete
        if (tid < CTX_V6_SUB_TOKENS) {
            const uint32_t k_in_page = t0 + tid;
            const uint32_t key_idx = blk * CTX_V6_PAGE_TOKENS + k_in_page;
            if (key_idx < max_keys_cap) {
                const uint64_t oi = row_out_base + key_idx;
                if (scored && live(k_in_page)) {
                    float total = 0.0f;
#pragma unroll 8
                    for (uint32_t h = 0u; h < CTX_V6_DSA_HEADS; h++) {
                        total = fmaf(fmaxf(sm_dot[tid * (CTX_V6_DSA_HEADS + 1u) + h], 0.0f), sm_w[h], total);
                    }
                    out_scores[oi] = total;
                    if (staged) {
                        const uint32_t k_in = s0 + k_in_page;
                        const uint32_t dep = d.d_node_depths ? d.d_node_depths[k_in] : k_in;
                        out_logical_pos[oi] = d.committed_kv_len + dep;
                        out_phys_slots[oi]  = CTX_V6_STAGED_BIT | k_in;
                    } else {
                        out_logical_pos[oi] = page_start + k_in_page;
                        out_phys_slots[oi]  = page_start + k_in_page;
                    }
                } else {
                    out_scores[oi]      = -FLT_MAX;
                    out_logical_pos[oi] = CTX_V6_INVALID_SLOT;
                    out_phys_slots[oi]  = CTX_V6_INVALID_SLOT;
                }
            }
        }
        __syncthreads();   // sm_dot is rewritten by the next step
    }
}

template <bool Batched, bool KeyRegs, bool Tree>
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
    if constexpr (Tree) {
        strided_score_block_tree(sm_desc, blk, row, sm_r_in_seq, sm_mask, dsa_layer_base, dsa_page_stride_elems,
                                 max_local_pages, q_idx, head_w_bf16, head_w_f32, max_keys_cap,
                                 out_scores, out_logical_pos, out_phys_slots);
        return;
    }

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
            if constexpr (!KeyRegs) {
                if (k_in < valid) {
                    const uint4* kp4 = reinterpret_cast<const uint4*>(
                        page_ptr + uint64_t(t0) * CTX_V6_DSA_DIM);
                    smk4[tid] = __ldg(kp4 + tid);
                } else {
                    smk4[tid] = make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
            }

            uint32_t key_idx = blk * CTX_V6_PAGE_TOKENS + k_in;
            if (key_idx < max_keys_cap) {
                uint64_t oi = row_out_base + key_idx;
                if (k_in < valid) {
                    // Thread tid only ever reads the 16 bytes it loaded itself (key tid / 16, chunk tid % 16).
                    uint4 kv4 = KeyRegs
                        ? __ldg(reinterpret_cast<const uint4*>(page_ptr + uint64_t(t0) * CTX_V6_DSA_DIM) + tid)
                        : smk4[tid];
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
            if constexpr (!KeyRegs) __syncthreads();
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
            if constexpr (!KeyRegs) {
                if (k_ok) {
                    const uint4* kp4 = reinterpret_cast<const uint4*>(
                        sm_desc.d_stage_dsa + uint64_t(s0 + t0) * CTX_V6_DSA_DIM);
                    smk4[tid] = __ldg(kp4 + tid);
                } else {
                    smk4[tid] = make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
            }

            uint32_t key_idx = blk * CTX_V6_PAGE_TOKENS + k_in_page;
            if (key_idx < max_keys_cap) {
                uint64_t oi = row_out_base + key_idx;
                if (k_ok) {
                    uint4 kv4 = KeyRegs
                        ? __ldg(reinterpret_cast<const uint4*>(
                              sm_desc.d_stage_dsa + uint64_t(s0 + t0) * CTX_V6_DSA_DIM) + tid)
                        : smk4[tid];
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
            if constexpr (!KeyRegs) __syncthreads();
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

template <bool Batched, bool TensorCore = false>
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
    bool use_tc = false;
#if KIMI_TURBO_DSA_TC
    // The tensor-core scorer runs 128 threads x 2 blocks per SM (8 warps; 41 KB of shared memory per block) against
    // the tree scorer's 16 warps, so once the local keys leave L2 it no longer hides the DRAM latency: measured on
    // one GB10 with 6 rows, 32,768 local keys -26..-41 %, 131,072 local keys +16..+18 %. Above the limit the
    // bit-exact tree scorer runs. The count is this rank's keys (max_blks pages), about a sixth of the context.
    if constexpr (TensorCore) {
        use_tc = uint64_t(max_blks) * CTX_V6_PAGE_TOKENS <= uint64_t(KIMI_TURBO_DSA_TC_MAX_LOCAL_KEYS);
        if (use_tc) dsa_strided_tc_score_kernel<Batched><<<g_score, 128, 0, stream>>>(
            d_dsa_layer_base, dsa_page_stride_elems, max_local_pages,
            d_seq_descs, d_row_seq_map, num_seqs, single_desc,
            d_q_idx, d_head_w_bf16, d_head_w_f32,
            total_rows, max_keys_cap, d_scr_scores, d_scr_pos, d_scr_slots);
    }
#endif
    if (!use_tc) dsa_strided_batched_score_kernel<Batched, (KIMI_DSA_KEY_REGS != 0), (KIMI_DSA_SCORE_TREE != 0)>
        <<<g_score, 256, 0, stream>>>(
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


// ============================================================================
// Host orchestration helpers for ctx_v6_dsa_select_topk
// ============================================================================
// Seed sub-pages: 2x the minimum count that can hold keep_k keys (64 sub-pages for 2048).
inline uint32_t dsa_seed_subpages(uint32_t keep_k) {
    return 2u * ((keep_k + CTX_V6_SUB_TOKENS - 1u) / CTX_V6_SUB_TOKENS);
}

struct DsaSelectArgs {
    const CtxV6LayerPool* pool;
    CtxV6DsaScratch*      sc;
    const __nv_bfloat16*  q;
    const __nv_bfloat16*  w_bf16;
    const float*          w_f32;
    const uint32_t*       amask;
    const uint32_t*       depths;
    uint32_t M, keep_k, include_staged, num_owned, kv_len;
};

uint32_t device_sm_count() {
    static const uint32_t n = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return uint32_t(v > 0 ? v : 1);
    }();
    return n;
}

template <typename Kernel>
uint32_t resident_ctas(Kernel kernel, int threads) {
    int per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, threads, 0);
    return uint32_t(per_sm > 0 ? per_sm : 1) * device_sm_count();
}

// Persistent scorer: items == nullptr scores every sub-page (+ staged block); otherwise the
// listed items [lo[r], hi[r]) of every row r.
void launch_score(const DsaSelectArgs& a, const uint32_t* items, const uint32_t* lo, const uint32_t* hi,
                  uint32_t max_items, cudaStream_t stream) {
    static const uint32_t resident = resident_ctas(dsa_score_pages_kernel, 256);
    uint32_t g = std::max(1u, std::min(resident, max_items * a.M));
    dsa_score_pages_kernel<<<g, 256, 0, stream>>>(
        a.q, a.w_bf16, a.w_f32, a.pool->d_dsa_pages, a.pool->d_owned_pages,
        a.num_owned, a.sc->max_local_pages, a.kv_len,
        a.pool->d_stage_dsa, a.amask, a.depths,
        a.include_staged, a.M, items, lo, hi, a.sc->max_local_keys,
        a.sc->d_scores, a.sc->d_logical_pos, a.sc->d_phys_slots);
}

RadixItems make_radix_items(const DsaSelectArgs& a, const uint32_t* items, const uint32_t* lo,
                            const uint32_t* hi) {
    RadixItems ri{};
    ri.items = items;
    ri.lo = lo;
    ri.hi = hi;
    ri.n_sub = a.num_owned * CTX_V6_SUBS_PER_PAGE;
    ri.n_implicit = ri.n_sub + (a.include_staged ? 1u : 0u);
    ri.num_owned_pages = a.num_owned;
    ri.list_stride = a.sc->max_local_pages * CTX_V6_SUBS_PER_PAGE + 1u;
    return ri;
}

// Grid x for the item-walking radix kernels (4 items per CTA iteration).
uint32_t radix_grid_x(uint32_t max_items, uint32_t M) {
    static const uint32_t resident = resident_ctas(dsa_radix_count_eq_kernel, 256);
    return std::max(1u, std::min((max_items + 3u) / 4u, (resident + M - 1u) / M));
}

// Zero + 3-pass exact radix pivot over the listed items.
void launch_radix_pivot(const DsaSelectArgs& a, const RadixItems& ri, uint32_t max_items,
                        cudaStream_t stream) {
    const CtxV6DsaScratch* sc = a.sc;
    const uint32_t M = a.M;
    dim3 g(radix_grid_x(max_items, M), M);
    dsa_radix_zero_hist_kernel<<<dim3(8u, M), 256, 0, stream>>>(
        M, sc->d_hist1, sc->d_hist2, sc->d_hist3, sc->d_pivot_u, sc->d_cnt_gt, sc->d_gt_write);
    dsa_radix_hist_items_kernel<1><<<g, 256, 0, stream>>>(
        sc->d_scores, sc->d_phys_slots, ri, sc->d_pivot_u, sc->max_local_keys, M, sc->d_hist1);
    dsa_radix_find_pivot_kernel<<<M, 256, 0, stream>>>(
        sc->d_hist1, 2048u, 21u, a.keep_k, M, sc->d_pivot_u, sc->d_cnt_gt);
    dsa_radix_hist_items_kernel<2><<<g, 256, 0, stream>>>(
        sc->d_scores, sc->d_phys_slots, ri, sc->d_pivot_u, sc->max_local_keys, M, sc->d_hist2);
    dsa_radix_find_pivot_kernel<<<M, 256, 0, stream>>>(
        sc->d_hist2, 2048u, 10u, a.keep_k, M, sc->d_pivot_u, sc->d_cnt_gt);
    dsa_radix_hist_items_kernel<3><<<g, 256, 0, stream>>>(
        sc->d_scores, sc->d_phys_slots, ri, sc->d_pivot_u, sc->max_local_keys, M, sc->d_hist3);
    dsa_radix_find_pivot_kernel<<<M, 256, 0, stream>>>(
        sc->d_hist3, 1024u, 0u, a.keep_k, M, sc->d_pivot_u, sc->d_cnt_gt);
}

// Final exact Top-keep_k: pivot, tie count, prefix scan, extract and bitonic sort.
void launch_final_topk(const DsaSelectArgs& a, const RadixItems& ri, const uint32_t* flags,
                       uint32_t* out_slots, uint32_t* out_pos, float* out_scores, uint32_t* out_counts,
                       cudaStream_t stream) {
    const CtxV6DsaScratch* sc = a.sc;
    const uint32_t M = a.M;
    launch_radix_pivot(a, ri, ri.n_implicit, stream);
    dim3 g(radix_grid_x(ri.n_implicit, M), M);
    dsa_radix_count_eq_kernel<<<g, 256, 0, stream>>>(
        sc->d_scores, sc->d_phys_slots, ri, sc->d_pivot_u, sc->max_local_keys, M, sc->d_eq_per_blk);
    dsa_radix_scan_eq_kernel<<<M, 1024, 0, stream>>>(
        sc->d_eq_per_blk, sc->d_cnt_gt, flags, ri.n_sub, a.include_staged ? 1u : 0u, ri.list_stride,
        a.keep_k, M, sc->d_eq_prefix, out_counts);
    dsa_radix_extract_kernel<<<g, 256, 0, stream>>>(
        sc->d_scores, sc->d_logical_pos, sc->d_phys_slots, ri, sc->d_pivot_u, sc->d_cnt_gt,
        sc->d_eq_prefix, sc->max_local_keys, a.keep_k, M, sc->d_gt_write, out_slots, out_pos, out_scores);
    dsa_bitonic_sort_2048_kernel<<<M, 1024, 0, stream>>>(
        out_slots, out_pos, out_scores, out_counts, a.keep_k, M);
}

// Certified sub-page pruning: U(S) for every sub-page -> score the top sub-pages (seed wave)
// -> exact seed threshold tau -> skip every sub-page with U(S) < tau -> score the rest.
void launch_certified_waves(const DsaSelectArgs& a, cudaStream_t stream) {
    const CtxV6DsaScratch* sc = a.sc;
    const uint32_t n_sub = a.num_owned * CTX_V6_SUBS_PER_PAGE;
    const uint32_t pairs = (a.num_owned + 1u) / 2u;
    const uint32_t n_items = n_sub + (a.include_staged ? 1u : 0u);
    static const uint32_t ub_resident = resident_ctas(dsa_sub_bounds_ub_kernel, 256);
    uint32_t ctas_x = std::max(1u, std::min(ub_resident / a.M, pairs));
    dsa_sub_bounds_ub_kernel<<<dim3(ctas_x, a.M), 256, 0, stream>>>(
        a.q, a.w_bf16, a.w_f32, a.pool->d_page_bounds, a.pool->d_sub_bounds, a.pool->d_owned_pages,
        a.num_owned, a.kv_len, sc->max_local_pages, a.M, sc->d_page_ub);
    // d_page_order holds the compact work list: wave-1 items [0, d_active_count) then wave-2
    // survivors [d_active_count, d_pruned_count).
    const uint32_t n_seed = dsa_seed_subpages(a.keep_k);
    dsa_select_seed_subs_kernel<<<a.M, 1024, 0, stream>>>(
        sc->d_page_ub, n_sub, sc->max_local_pages, n_seed, a.include_staged ? 1u : 0u, a.M,
        sc->d_page_flags, sc->d_page_order, sc->d_active_count, sc->d_pruned_count);
    // Wave 1: seeds (+ staged). Ties at the seed threshold can exceed n_seed, so size by n_items.
    launch_score(a, sc->d_page_order, nullptr, sc->d_active_count, n_items, stream);
    launch_radix_pivot(a, make_radix_items(a, sc->d_page_order, nullptr, sc->d_active_count),
                       std::min(n_items, 4u * n_seed), stream);
    dsa_filter_wave2_subs_kernel<<<dim3((n_sub + 255u) / 256u, a.M), 256, 0, stream>>>(
        sc->d_page_ub, sc->d_pivot_u, n_sub, sc->max_local_pages, a.M, sc->d_page_flags,
        sc->d_page_order, sc->d_pruned_count);
    // Wave 2: survivors
    launch_score(a, sc->d_page_order, sc->d_active_count, sc->d_pruned_count, n_items, stream);
}

// Host-side diagnostics from the final sub-page flags (synchronizes the stream).
void fill_prune_stats(const DsaSelectArgs& a, bool pruned, cudaStream_t stream, CtxV6DsaStats* st) {
    const uint32_t rank = a.pool->cfg.rank, world = a.pool->cfg.world_size;
    std::vector<uint32_t> sub_valid(size_t(a.num_owned) * CTX_V6_SUBS_PER_PAGE, 0u);
    uint32_t total_sub = 0u;
    for (uint32_t p = 0u; p < a.num_owned; p++) {
        uint32_t start = (rank + p * world) << CTX_V6_PAGE_SHIFT;
        for (uint32_t s = 0u; s < CTX_V6_SUBS_PER_PAGE; s++) {
            uint32_t s0 = start + s * CTX_V6_SUB_TOKENS;
            sub_valid[p * CTX_V6_SUBS_PER_PAGE + s] = (a.kv_len > s0) ? 1u : 0u;
            total_sub += sub_valid[p * CTX_V6_SUBS_PER_PAGE + s];
        }
    }
    st->total_pages = a.num_owned;
    st->total_subpages = total_sub;
    if (!pruned) {
        st->scored_pages = a.num_owned;
        st->pruned_pages = 0u;
        st->pruned_subpages = 0u;
        st->prune_ratio = 0.0f;
        return;
    }
    const size_t stride = size_t(a.sc->max_local_pages) * CTX_V6_SUBS_PER_PAGE;
    std::vector<uint32_t> flags(size_t(a.M) * stride);
    cudaMemcpyAsync(flags.data(), a.sc->d_page_flags, flags.size() * sizeof(uint32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    uint64_t pr_sub = 0u, pr_pg = 0u, sc_pg = 0u;
    for (uint32_t r = 0u; r < a.M; r++) {
        for (uint32_t p = 0u; p < a.num_owned; p++) {
            bool any = false;
            for (uint32_t s = 0u; s < CTX_V6_SUBS_PER_PAGE; s++) {
                size_t i = size_t(p) * CTX_V6_SUBS_PER_PAGE + s;
                if (!sub_valid[i]) continue;
                if (flags[size_t(r) * stride + i] != 0u) any = true;
                else pr_sub++;
            }
            if (any) sc_pg++; else pr_pg++;
        }
    }
    st->pruned_subpages = uint32_t(pr_sub / a.M);
    st->pruned_pages    = uint32_t(pr_pg / a.M);
    st->scored_pages    = uint32_t(sc_pg / a.M);
    st->prune_ratio = total_sub ? float(double(pr_sub) / (double(total_sub) * a.M)) : 0.0f;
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
        const size_t n_sub = size_t(out_pool->max_local_pages) * CTX_V6_SUBS_PER_PAGE;
        ok = ok && dalloc(out_pool->d_page_bounds, out_pool->max_local_pages);
        ok = ok && dalloc(out_pool->d_sub_bounds, n_sub);
        if (ok) {
            cudaMemset(out_pool->d_page_bounds, 0,
                       size_t(out_pool->max_local_pages) * sizeof(CtxV6PageBounds));
            cudaMemset(out_pool->d_sub_bounds, 0, n_sub * sizeof(CtxV6SubBounds));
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
    dfree(pool->d_sub_bounds);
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
        if (pool->d_sub_bounds) {
            cudaMemset(pool->d_sub_bounds, 0, size_t(pool->max_local_pages) *
                       CTX_V6_SUBS_PER_PAGE * sizeof(CtxV6SubBounds));
        }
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
    ok = ok && dalloc(out_s->d_page_ub,      size_t(max_m) * max_local_pages * CTX_V6_SUBS_PER_PAGE);
    ok = ok && dalloc(out_s->d_page_order,   size_t(max_m) * (max_local_pages * CTX_V6_SUBS_PER_PAGE + 1u));
    ok = ok && dalloc(out_s->d_page_flags,   size_t(max_m) * max_local_pages * CTX_V6_SUBS_PER_PAGE);
    ok = ok && dalloc(out_s->d_pruned_count, max_m);
    ok = ok && dalloc(out_s->d_active_count, max_m);
    ok = ok && dalloc(out_s->d_seed_tau,     max_m);
    ok = ok && dalloc(out_s->d_hist1,        size_t(max_m) * 2048u);
    ok = ok && dalloc(out_s->d_hist2,        size_t(max_m) * 2048u);
    ok = ok && dalloc(out_s->d_hist3,        size_t(max_m) * 1024u);
    ok = ok && dalloc(out_s->d_pivot_u,      max_m);
    ok = ok && dalloc(out_s->d_cnt_gt,       max_m);
    ok = ok && dalloc(out_s->d_gt_write,     max_m);
    ok = ok && dalloc(out_s->d_eq_per_blk,   size_t(max_m) * (max_local_pages * CTX_V6_SUBS_PER_PAGE + 1u));
    ok = ok && dalloc(out_s->d_eq_prefix,    size_t(max_m) * (max_local_pages * CTX_V6_SUBS_PER_PAGE + 1u));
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
            lp_first, new_kv, pool->d_page_bounds, pool->d_sub_bounds);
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
        pool->d_dsa_pages, pool->d_owned_pages, num_owned, committed_kv_len, pool->d_page_bounds,
        pool->d_sub_bounds);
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
            std::memset(out_stats_host, 0, sizeof(*out_stats_host));
            out_stats_host->total_pages  = (kv_len + CTX_V6_PAGE_TOKENS - 1u) >> CTX_V6_PAGE_SHIFT;
            out_stats_host->scored_pages = 0u;
            out_stats_host->pruned_pages = out_stats_host->total_pages;
            out_stats_host->total_subpages  = (kv_len + CTX_V6_SUB_TOKENS - 1u) >> CTX_V6_SUB_SHIFT;
            out_stats_host->pruned_subpages = out_stats_host->total_subpages;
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

    // Only activate certified pruning when local pages > 64 (> 16K local keys) and the scoring
    // work (pages x rows) is large enough to amortize the bound + seed-wave pass.
    bool use_pruning = (enable_certified_pruning != 0u) && (pool->d_page_bounds != nullptr) &&
                       (pool->d_sub_bounds != nullptr) && (pool->bounds_valid != 0u) &&
                       (num_owned > 64u) && (num_owned * M > 256u);
    const uint32_t* active_flags = use_pruning ? scratch->d_page_flags : nullptr;

    const DsaSelectArgs args{pool, scratch, d_q_idx, d_head_w_bf16, d_head_w_f32, d_ancestor_mask,
                             d_node_depths, M, keep_k, include_staged, num_owned, kv_len};

    // 2) Score: exhaustive OR seed wave + certified sub-page pruning + survivor wave
    if (!use_pruning) {
        launch_score(args, nullptr, nullptr, nullptr,
                     num_owned * CTX_V6_SUBS_PER_PAGE + (include_staged ? 1u : 0u), stream);
    } else {
        launch_certified_waves(args, stream);
    }

    // 3) Final Exact 32-Bit FP32 3-Pass Radix Top-2048 + tie-exact extract + bitonic sort
    //    over every scored item (all sub-pages, or the seed + survivor work list).
    const RadixItems final_items = use_pruning
        ? make_radix_items(args, scratch->d_page_order, nullptr, scratch->d_pruned_count)
        : make_radix_items(args, nullptr, nullptr, nullptr);
    launch_final_topk(args, final_items, active_flags, out_topk_slots, out_topk_pos, out_topk_scores,
                      out_topk_counts, stream);

    if (out_stats_host) fill_prune_stats(args, use_pruning, stream, out_stats_host);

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

uint32_t ctx_v6_dsa_tc_compiled(void) {
    return (KIMI_TURBO_DSA_TC != 0) ? 1u : 0u;
}

#if KIMI_TURBO_DSA_TC
KimiFastStatus ctx_v6_dsa_select_topk_strided_tc(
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

    uint32_t st_blks  = dsa_seq_staged_blks(single);
    uint32_t max_blks = num_owned_pages + st_blks;
    return launch_dsa_strided_pipeline<false, true>(
        d_dsa_layer_base, dsa_page_stride_elems, max_local_pages,
        nullptr, nullptr, 0u, single, M, max_blks,
        d_q_idx, d_head_w_bf16, d_head_w_f32, keep_k,
        d_scr_scores, d_scr_pos, d_scr_slots, max_keys_cap,
        d_scr_hist, d_scr_meta,
        d_out_slots, d_out_pos, d_out_scores, d_out_counts, stream);
}

KimiFastStatus ctx_v6_dsa_select_topk_strided_batched_tc(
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
    for (uint32_t off = 0; off < total_rows; off += CTX_V6_MAX_TREE_M) {
        const uint32_t rows = std::min(total_rows - off, CTX_V6_MAX_TREE_M);
        CtxV6BatchDsaSeqDesc wave{};
        wave.row_start = off;
        const size_t out = size_t(off) * keep_k;
        auto status = launch_dsa_strided_pipeline<true, true>(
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
#endif

}  // extern "C"
