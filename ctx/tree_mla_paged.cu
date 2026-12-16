// tree_mla_paged.cu — Node-Staged Tree-Causal Paged MLA Attention (Dynamic Split-K)
// & Accepted-Path Commit (MLA Latent KV + DSA Index Keys + Incremental Certified Bounds).
//
// Target: NVIDIA GB10 (sm_121a), 0 register spills / 0 stack frame.
#include "kimi_ctx_v6.h"
#include "ctx_v6_bounds.cuh"
#include "../include/kimi_mla_smem.cuh"
#include "../include/kimi_mla_key_tiles.cuh"
#include "../include/kimi_mla_tc.cuh"
#include "../pack/kimi_shard_geometry.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <cstring>

namespace {

constexpr uint32_t kTp5Heads = kimi::shards::packed_attention_heads(5u, 0u);

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    uint32_t out;
    memcpy(&out, &p, sizeof(out));
    return out;
}

static inline uint32_t choose_dynamic_splits(uint32_t n_keys, uint32_t M) {
    (void)M;
    if (n_keys <= 128u) return 1u;
    if (n_keys <= 256u) return 2u;
    if (n_keys <= 512u) return 4u;
    return 8u;
}

// ============================================================================
// 1. Node-Staged MLA KV Norm & Staging (NEVER overwrites committed KV or siblings!)
//    1 CTA (256 threads) per row -> 0 spills!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void mla_stage_kv_kernel(
    const __nv_bfloat16* __restrict__ kv_a_out,   // [M, 576]
    const __nv_bfloat16* __restrict__ kv_norm_w,  // [512]
    __nv_bfloat16* __restrict__ stage_mla,        // [16, 576]
    uint32_t M)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..255 (2 dims/thread -> 512 latent!)
    if (row >= M) return;

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    __shared__ float sm_red[8];

    const __nv_bfloat16* src = kv_a_out + uint64_t(row) * CTX_V6_MLA_DIM;
    __nv_bfloat16* dst       = stage_mla + uint64_t(row) * CTX_V6_MLA_DIM;

    __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(src + tid * 2u);
    float v0 = __bfloat162float(x2.x);
    float v1 = __bfloat162float(x2.y);

    float sq = warp_sum_f32(v0 * v0 + v1 * v1);
    if (lane == 0u) sm_red[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 8u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_red[0] = rsqrtf(t * (1.0f / float(KIMI_KV_LATENT)) + KIMI_RMS_EPS);
    }
    __syncthreads();

    float inv = sm_red[0];
    __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(kv_norm_w + tid * 2u);
    *reinterpret_cast<uint32_t*>(dst + tid * 2u) =
        f32x2_to_bf16x2(v0 * inv * __bfloat162float(w2.x), v1 * inv * __bfloat162float(w2.y));

    if (tid < KIMI_ROPE_DIM) {
        dst[KIMI_KV_LATENT + tid] = src[KIMI_KV_LATENT + tid];
    }
}

// ============================================================================
// 2. Bulk Ingest Committed MLA Latent KV into Owned Pages (Zero Clamping!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void mla_ingest_committed_kernel(
    const __nv_bfloat16* __restrict__ src_kv,
    uint32_t start_pos,
    uint32_t num_tokens,
    const uint32_t* __restrict__ page_table,
    uint32_t max_logical_pages,
    __nv_bfloat16* __restrict__ mla_pages)
{
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..255
    if (tok >= num_tokens) return;

    uint32_t pos = start_pos + tok;
    uint32_t lp  = pos >> CTX_V6_PAGE_SHIFT;
    if (lp >= max_logical_pages) return;
    uint32_t phys = page_table[lp];
    if (phys == CTX_V6_INVALID_SLOT) return;  // Owned by another rank

    uint32_t off = pos & CTX_V6_PAGE_MASK;
    const __nv_bfloat16* sp = src_kv + uint64_t(tok) * CTX_V6_MLA_DIM;
    __nv_bfloat16* dp = mla_pages + (uint64_t(phys) * CTX_V6_PAGE_TOKENS + off) * CTX_V6_MLA_DIM;

    // 576 BF16 = 288 bf16x2 pairs -> threads 0..255 copy 0..511, threads 0..31 copy 512..575
    *reinterpret_cast<uint32_t*>(dp + tid * 2u) = *reinterpret_cast<const uint32_t*>(sp + tid * 2u);
    if (tid < 32u) {
        *reinterpret_cast<uint32_t*>(dp + KIMI_KV_LATENT + tid * 2u) =
            *reinterpret_cast<const uint32_t*>(sp + KIMI_KV_LATENT + tid * 2u);
    }
}

// ============================================================================
// 3. Dynamic Split-K Tree-Causal Paged MLA Attention Kernel (0 spills!)
//    All 16 local heads share 1 KV read per CTA via SMEM (576 floats = 2304 B).
//    Supports BOTH:
//      - Sparse DSA Top-K mode (topk_slots != nullptr): committed paged + STAGED_BIT nodes
//      - Dense Tree-Causal mode (topk_slots == nullptr): committed [0..kv_len) + ancestor_mask[row]
// ============================================================================
template <bool PadLatent, bool Tiled>
__global__ __launch_bounds__(256, 2)
void mla_tree_paged_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_abs,        // [M, 16, 512]
    const __nv_bfloat16* __restrict__ q_pe,         // [M, 16, 64]
    const __nv_bfloat16* __restrict__ mla_pages,    // [max_local_pages, ..., 256, 576]
    uint64_t kv_page_stride_elems,                  // BF16 elements between consecutive local pages
    const uint32_t* __restrict__ page_table,        // [max_logical_pages]
    uint32_t max_logical_pages,
    const __nv_bfloat16* __restrict__ stage_mla,    // [16, 576]
    uint32_t staged_mla_count,
    uint32_t committed_kv_len,
    const uint32_t* __restrict__ ancestor_mask,     // [M] or nullptr
    const uint32_t* __restrict__ topk_slots,        // [M, keep_k] or nullptr
    const uint32_t* __restrict__ topk_counts,       // [M] or nullptr
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* __restrict__ out_latent,         // [M, 16, 512] (splits == 1)
    float* __restrict__ partial_acc,                // [M, splits, 16, 512]
    float* __restrict__ partial_ml)                 // [M, splits, 16, 2]
{
    uint32_t row = blockIdx.y;
    uint32_t sp  = blockIdx.x;
    uint32_t splits = gridDim.x;
    if (row >= M) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;   // 0..7 -> heads 2*warp, 2*warp+1
    uint32_t lane = tid & 31u;   // 0..31 -> 16 dims of 512 + 2 dims of 64

    constexpr float SCALE = 0.07216878364870323f;  // 1 / sqrt(128 + 64)

    using Lat = MlaLatSmem<PadLatent>;
    __shared__ float sm_k_lat[Lat::FLOATS];
    __shared__ float sm_k_pe[KIMI_ROPE_DIM];
    __shared__ uint32_t sm_anc[CTX_V6_MAX_TREE_M];
    __shared__ uint32_t sm_n_anc;

    if (topk_slots == nullptr && tid == 0u) {
        uint32_t mask = ancestor_mask ? ancestor_mask[row] : ((2u << row) - 1u);
        uint32_t lim = (M < staged_mla_count) ? M : staged_mla_count;
        if (lim > CTX_V6_MAX_TREE_M) lim = CTX_V6_MAX_TREE_M;
        uint32_t c = 0u;
        for (uint32_t j = 0u; j < lim; j++) {
            if ((mask >> j) & 1u) sm_anc[c++] = j;
        }
        sm_n_anc = c;
    }
    __syncthreads();

    uint32_t h0 = warp * 2u;
    uint32_t h1 = h0 + 1u;

    float q0_lat[16], q1_lat[16];
    float q0_pe[2],   q1_pe[2];
    const __nv_bfloat16* qn0 = q_abs + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qn1 = q_abs + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qr0 = q_pe  + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_ROPE_DIM  + lane * 2u;
    const __nv_bfloat16* qr1 = q_pe  + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_ROPE_DIM  + lane * 2u;

#pragma unroll
    for (int i = 0; i < 8; i++) {
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(qn0 + i * 2);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(qn1 + i * 2);
        q0_lat[2 * i] = __bfloat162float(a.x); q0_lat[2 * i + 1] = __bfloat162float(a.y);
        q1_lat[2 * i] = __bfloat162float(b.x); q1_lat[2 * i + 1] = __bfloat162float(b.y);
    }
    __nv_bfloat162 r0 = *reinterpret_cast<const __nv_bfloat162*>(qr0);
    __nv_bfloat162 r1 = *reinterpret_cast<const __nv_bfloat162*>(qr1);
    q0_pe[0] = __bfloat162float(r0.x); q0_pe[1] = __bfloat162float(r0.y);
    q1_pe[0] = __bfloat162float(r1.x); q1_pe[1] = __bfloat162float(r1.y);

    float acc0[16], acc1[16];
#pragma unroll
    for (int i = 0; i < 16; i++) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    // P0 #5: Clamp device topk_counts[row] <= keep_k before indexing topk_slots!
    uint32_t raw_cnt = topk_counts ? topk_counts[row] : keep_k;
    uint32_t n_keys = topk_slots
        ? ((raw_cnt < keep_k) ? raw_cnt : keep_k)
        : (committed_kv_len + sm_n_anc);
    uint32_t k_per = (n_keys + splits - 1u) / splits;
    uint32_t k0 = sp * k_per;
    uint32_t k1 = (k0 + k_per < n_keys) ? (k0 + k_per) : n_keys;

    if constexpr (Tiled) {
        // Same key order and skips as the loop below, 16 keys per barrier pair.
        auto resolve = [&](uint32_t ki) -> const __nv_bfloat16* {
            const __nv_bfloat16* kv = nullptr;
            if (topk_slots != nullptr) {
                uint32_t slot = topk_slots[uint64_t(row) * keep_k + ki];
                if (slot == CTX_V6_INVALID_SLOT) return nullptr;
                if (slot & CTX_V6_STAGED_BIT) {
                    uint32_t snode = slot & 0x7FFFFFFFu;
                    if (!stage_mla || snode >= staged_mla_count || snode >= CTX_V6_MAX_TREE_M) return nullptr;
                    kv = stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
                } else {
                    if (slot >= committed_kv_len) return nullptr;
                    uint32_t lp = slot >> CTX_V6_PAGE_SHIFT;
                    if (lp >= max_logical_pages) return nullptr;
                    uint32_t phys = page_table[lp];
                    if (phys == CTX_V6_INVALID_SLOT) return nullptr;
                    uint32_t off = slot & CTX_V6_PAGE_MASK;
                    kv = mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
                }
            } else {
                if (ki < committed_kv_len) {
                    uint32_t lp = ki >> CTX_V6_PAGE_SHIFT;
                    if (lp >= max_logical_pages) return nullptr;
                    uint32_t phys = page_table[lp];
                    if (phys == CTX_V6_INVALID_SLOT) return nullptr;
                    uint32_t off = ki & CTX_V6_PAGE_MASK;
                    kv = mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
                } else {
                    uint32_t snode = sm_anc[ki - committed_kv_len];
                    if (!stage_mla || snode >= staged_mla_count || snode >= CTX_V6_MAX_TREE_M) return nullptr;
                    kv = stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
                }
            }
            return kv;
        };
        __shared__ mla_key_tiles::Smem sm_tiles;
        mla_key_tiles::attend<true>(sm_tiles, k0, k1, resolve, SCALE, q0_lat, q1_lat, q0_pe, q1_pe,
                                    acc0, acc1, m0, l0, m1, l1);
    }
    for (uint32_t ki = k0; !Tiled && ki < k1; ki++) {
        const __nv_bfloat16* kv = nullptr;
        if (topk_slots != nullptr) {
            uint32_t slot = topk_slots[uint64_t(row) * keep_k + ki];
            if (slot == CTX_V6_INVALID_SLOT) continue;
            if (slot & CTX_V6_STAGED_BIT) {
                uint32_t snode = slot & 0x7FFFFFFFu;
                if (!stage_mla || snode >= staged_mla_count || snode >= CTX_V6_MAX_TREE_M) continue;
                kv = stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
            } else {
                if (slot >= committed_kv_len) continue;
                uint32_t lp = slot >> CTX_V6_PAGE_SHIFT;
                if (lp >= max_logical_pages) continue;
                uint32_t phys = page_table[lp];
                if (phys == CTX_V6_INVALID_SLOT) continue;
                uint32_t off = slot & CTX_V6_PAGE_MASK;
                kv = mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
            }
        } else {
            if (ki < committed_kv_len) {
                uint32_t lp = ki >> CTX_V6_PAGE_SHIFT;
                if (lp >= max_logical_pages) continue;
                uint32_t phys = page_table[lp];
                if (phys == CTX_V6_INVALID_SLOT) continue;
                uint32_t off = ki & CTX_V6_PAGE_MASK;
                kv = mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
            } else {
                uint32_t snode = sm_anc[ki - committed_kv_len];
                if (!stage_mla || snode >= staged_mla_count || snode >= CTX_V6_MAX_TREE_M) continue;
                kv = stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
            }
        }

        // Coalesced load of 576 BF16 into SMEM (256 threads x bf16x2 = 512 + 32 threads x bf16x2 = 64)
        __nv_bfloat162 lv = *reinterpret_cast<const __nv_bfloat162*>(kv + tid * 2u);
        sm_k_lat[Lat::store_idx(tid)]      = __bfloat162float(lv.x);
        sm_k_lat[Lat::store_idx(tid) + 1u] = __bfloat162float(lv.y);
        if (tid < 32u) {
            __nv_bfloat162 rv = *reinterpret_cast<const __nv_bfloat162*>(kv + KIMI_KV_LATENT + tid * 2u);
            sm_k_pe[tid * 2u]      = __bfloat162float(rv.x);
            sm_k_pe[tid * 2u + 1u] = __bfloat162float(rv.y);
        }
        __syncthreads();

        float d0 = fmaf(q0_pe[0], sm_k_pe[lane * 2u], q0_pe[1] * sm_k_pe[lane * 2u + 1u]);
        float d1 = fmaf(q1_pe[0], sm_k_pe[lane * 2u], q1_pe[1] * sm_k_pe[lane * 2u + 1u]);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            float kv_i = sm_k_lat[lane * Lat::PITCH + i];
            d0 = fmaf(q0_lat[i], kv_i, d0);
            d1 = fmaf(q1_lat[i], kv_i, d1);
        }
        d0 = warp_sum_f32(d0) * SCALE;
        d1 = warp_sum_f32(d1) * SCALE;

        float nm0 = fmaxf(m0, d0);
        float a0  = (l0 > 0.0f) ? expf(m0 - nm0) : 0.0f;
        float p0  = expf(d0 - nm0);
        float nm1 = fmaxf(m1, d1);
        float a1  = (l1 > 0.0f) ? expf(m1 - nm1) : 0.0f;
        float p1  = expf(d1 - nm1);

#pragma unroll
        for (int i = 0; i < 16; i++) {
            float kv_i = sm_k_lat[lane * Lat::PITCH + i];
            acc0[i] = fmaf(p0, kv_i, acc0[i] * a0);
            acc1[i] = fmaf(p1, kv_i, acc1[i] * a1);
        }
        l0 = fmaf(l0, a0, p0); m0 = nm0;
        l1 = fmaf(l1, a1, p1); m1 = nm1;
        __syncthreads();
    }

    if (splits == 1u) {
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

// ============================================================================
// 4. Contiguous Gathered-KV Split-K MLA Attention (for 6-Way Sharded 1M Mode!)
// ============================================================================
template <bool PadLatent, bool Tiled>
__global__ __launch_bounds__(256, 2)
void mla_gathered_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_abs,        // [M, 16, 512]
    const __nv_bfloat16* __restrict__ q_pe,         // [M, 16, 64]
    const __nv_bfloat16* __restrict__ gathered_kv,  // [M, keep_k, 576]
    const uint32_t* __restrict__ counts,            // [M]
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* __restrict__ out_latent,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_ml)
{
    uint32_t row = blockIdx.y;
    uint32_t sp  = blockIdx.x;
    uint32_t splits = gridDim.x;
    if (row >= M) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    constexpr float SCALE = 0.07216878364870323f;

    using Lat = MlaLatSmem<PadLatent>;
    __shared__ float sm_k_lat[Lat::FLOATS];
    __shared__ float sm_k_pe[KIMI_ROPE_DIM];

    uint32_t h0 = warp * 2u;
    uint32_t h1 = h0 + 1u;

    float q0_lat[16], q1_lat[16];
    float q0_pe[2],   q1_pe[2];
    const __nv_bfloat16* qn0 = q_abs + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qn1 = q_abs + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qr0 = q_pe  + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_ROPE_DIM  + lane * 2u;
    const __nv_bfloat16* qr1 = q_pe  + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_ROPE_DIM  + lane * 2u;

#pragma unroll
    for (int i = 0; i < 8; i++) {
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(qn0 + i * 2);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(qn1 + i * 2);
        q0_lat[2 * i] = __bfloat162float(a.x); q0_lat[2 * i + 1] = __bfloat162float(a.y);
        q1_lat[2 * i] = __bfloat162float(b.x); q1_lat[2 * i + 1] = __bfloat162float(b.y);
    }
    __nv_bfloat162 r0 = *reinterpret_cast<const __nv_bfloat162*>(qr0);
    __nv_bfloat162 r1 = *reinterpret_cast<const __nv_bfloat162*>(qr1);
    q0_pe[0] = __bfloat162float(r0.x); q0_pe[1] = __bfloat162float(r0.y);
    q1_pe[0] = __bfloat162float(r1.x); q1_pe[1] = __bfloat162float(r1.y);

    float acc0[16], acc1[16];
#pragma unroll
    for (int i = 0; i < 16; i++) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;

    uint32_t raw_cnt = counts ? counts[row] : keep_k;
    uint32_t n_keys = (raw_cnt < keep_k) ? raw_cnt : keep_k;
    uint32_t k_per = (n_keys + splits - 1u) / splits;
    uint32_t k0 = sp * k_per;
    uint32_t k1 = (k0 + k_per < n_keys) ? (k0 + k_per) : n_keys;

    const __nv_bfloat16* row_kv = gathered_kv + uint64_t(row) * keep_k * CTX_V6_MLA_DIM;
    if constexpr (Tiled) {
        // Same key order and skips as the loop below, 16 keys per barrier pair.
        auto resolve = [&](uint32_t ki) -> const __nv_bfloat16* {
            const __nv_bfloat16* kv = row_kv + uint64_t(ki) * CTX_V6_MLA_DIM;
            return kv;
        };
        __shared__ mla_key_tiles::Smem sm_tiles;
        mla_key_tiles::attend<true>(sm_tiles, k0, k1, resolve, SCALE, q0_lat, q1_lat, q0_pe, q1_pe,
                                    acc0, acc1, m0, l0, m1, l1);
    }
    for (uint32_t ki = k0; !Tiled && ki < k1; ki++) {
        const __nv_bfloat16* kv = row_kv + uint64_t(ki) * CTX_V6_MLA_DIM;
        __nv_bfloat162 lv = *reinterpret_cast<const __nv_bfloat162*>(kv + tid * 2u);
        sm_k_lat[Lat::store_idx(tid)]      = __bfloat162float(lv.x);
        sm_k_lat[Lat::store_idx(tid) + 1u] = __bfloat162float(lv.y);
        if (tid < 32u) {
            __nv_bfloat162 rv = *reinterpret_cast<const __nv_bfloat162*>(kv + KIMI_KV_LATENT + tid * 2u);
            sm_k_pe[tid * 2u]      = __bfloat162float(rv.x);
            sm_k_pe[tid * 2u + 1u] = __bfloat162float(rv.y);
        }
        __syncthreads();

        float d0 = fmaf(q0_pe[0], sm_k_pe[lane * 2u], q0_pe[1] * sm_k_pe[lane * 2u + 1u]);
        float d1 = fmaf(q1_pe[0], sm_k_pe[lane * 2u], q1_pe[1] * sm_k_pe[lane * 2u + 1u]);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            float kv_i = sm_k_lat[lane * Lat::PITCH + i];
            d0 = fmaf(q0_lat[i], kv_i, d0);
            d1 = fmaf(q1_lat[i], kv_i, d1);
        }
        d0 = warp_sum_f32(d0) * SCALE;
        d1 = warp_sum_f32(d1) * SCALE;

        float nm0 = fmaxf(m0, d0);
        float a0  = (l0 > 0.0f) ? expf(m0 - nm0) : 0.0f;
        float p0  = expf(d0 - nm0);
        float nm1 = fmaxf(m1, d1);
        float a1  = (l1 > 0.0f) ? expf(m1 - nm1) : 0.0f;
        float p1  = expf(d1 - nm1);

#pragma unroll
        for (int i = 0; i < 16; i++) {
            float kv_i = sm_k_lat[lane * Lat::PITCH + i];
            acc0[i] = fmaf(p0, kv_i, acc0[i] * a0);
            acc1[i] = fmaf(p1, kv_i, acc1[i] * a1);
        }
        l0 = fmaf(l0, a0, p0); m0 = nm0;
        l1 = fmaf(l1, a1, p1); m1 = nm1;
        __syncthreads();
    }

    if (splits == 1u) {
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

// ============================================================================
// 5. Exact FlashDecoding Split-K LogSumExp Merge Kernel (0 spills!)
// ============================================================================
template <uint32_t Heads = KIMI_HEADS_TP6>
__global__ __launch_bounds__(256, 4)
void mla_splitk_merge_kernel(
    const float* __restrict__ partial_acc,
    const float* __restrict__ partial_ml,
    uint32_t splits,
    uint32_t M,
    __nv_bfloat16* __restrict__ out_latent)
{
    uint32_t row = blockIdx.y;
    uint32_t h   = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..255 (2 dims/thread = 512!)
    if (row >= M || h >= Heads) return;

    float g_m = -FLT_MAX;
    for (uint32_t s = 0u; s < splits; s++) {
        uint64_t ml_i = ((uint64_t(row) * splits + s) * Heads + h) * 2u;
        float ls = partial_ml[ml_i + 1u];
        if (ls > 0.0f) g_m = fmaxf(g_m, partial_ml[ml_i]);
    }
    float g_l = 0.0f, v0 = 0.0f, v1 = 0.0f;
    for (uint32_t s = 0u; s < splits; s++) {
        uint64_t ml_i = ((uint64_t(row) * splits + s) * Heads + h) * 2u;
        float ms = partial_ml[ml_i];
        float ls = partial_ml[ml_i + 1u];
        if (ls > 0.0f) {
            float w = expf(ms - g_m);
            g_l = fmaf(ls, w, g_l);
            const float* pa = partial_acc + (((uint64_t(row) * splits + s) * Heads + h) * KIMI_KV_LATENT);
            v0 = fmaf(pa[tid * 2u],      w, v0);
            v1 = fmaf(pa[tid * 2u + 1u], w, v1);
        }
    }
    float inv = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    __nv_bfloat16* dst = out_latent + (uint64_t(row) * Heads + h) * KIMI_KV_LATENT + tid * 2u;
    *reinterpret_cast<uint32_t*>(dst) = f32x2_to_bf16x2(v0 * inv, v1 * inv);
}

// ============================================================================
// 6. Accepted-Path Commit Kernel (MLA KV + DSA Keys -> Owned Pages, 0 spills!)
//    Plus incremental certified page bounds rebuild for ONLY touched pages!
// ============================================================================
struct AcceptedPathPack {
    uint32_t nodes[CTX_V6_MAX_M];
};

__global__ __launch_bounds__(256, 4)
void mla_commit_tree_path_kernel(
    const __nv_bfloat16* __restrict__ stage_mla,
    const __nv_bfloat16* __restrict__ stage_dsa,
    const uint32_t* __restrict__ d_path,
    AcceptedPathPack h_path,
    uint32_t use_dev_path,
    uint32_t staged_count,
    uint32_t base_kv_len,
    uint32_t accepted_count,
    const uint32_t* __restrict__ page_table,
    uint32_t max_logical_pages,
    __nv_bfloat16* __restrict__ mla_pages,
    __nv_bfloat16* __restrict__ dsa_pages)
{
    uint32_t step = blockIdx.x;
    uint32_t tid  = threadIdx.x;  // 0..255
    if (step >= accepted_count) return;

    // Constant-switch unpack of h_path -> 0 local stack frame!
    uint32_t node = 0u;
    if (use_dev_path) {
        node = d_path[step];
    } else {
        switch (step) {
            case 0u:  node = h_path.nodes[0];  break;
            case 1u:  node = h_path.nodes[1];  break;
            case 2u:  node = h_path.nodes[2];  break;
            case 3u:  node = h_path.nodes[3];  break;
            case 4u:  node = h_path.nodes[4];  break;
            case 5u:  node = h_path.nodes[5];  break;
            case 6u:  node = h_path.nodes[6];  break;
            case 7u:  node = h_path.nodes[7];  break;
            case 8u:  node = h_path.nodes[8];  break;
            case 9u:  node = h_path.nodes[9];  break;
            case 10u: node = h_path.nodes[10]; break;
            case 11u: node = h_path.nodes[11]; break;
            case 12u: node = h_path.nodes[12]; break;
            case 13u: node = h_path.nodes[13]; break;
            case 14u: node = h_path.nodes[14]; break;
            default:  node = h_path.nodes[15]; break;
        }
    }
    if (node >= staged_count || node >= CTX_V6_MAX_TREE_M) return;

    uint32_t pos = base_kv_len + step;
    uint32_t lp  = pos >> CTX_V6_PAGE_SHIFT;
    if (lp >= max_logical_pages) return;
    uint32_t phys = page_table[lp];
    if (phys == CTX_V6_INVALID_SLOT) return;  // Owned by another rank

    uint32_t off = pos & CTX_V6_PAGE_MASK;
    // Copy MLA latent KV (576 BF16)
    const __nv_bfloat16* sm = stage_mla + uint64_t(node) * CTX_V6_MLA_DIM;
    __nv_bfloat16* dm = mla_pages + (uint64_t(phys) * CTX_V6_PAGE_TOKENS + off) * CTX_V6_MLA_DIM;
    *reinterpret_cast<uint32_t*>(dm + tid * 2u) = *reinterpret_cast<const uint32_t*>(sm + tid * 2u);
    if (tid < 32u) {
        *reinterpret_cast<uint32_t*>(dm + KIMI_KV_LATENT + tid * 2u) =
            *reinterpret_cast<const uint32_t*>(sm + KIMI_KV_LATENT + tid * 2u);
    }

    // Copy DSA index key (128 BF16)
    if (tid < CTX_V6_DSA_DIM) {
        dsa_pages[(uint64_t(phys) * CTX_V6_PAGE_TOKENS + off) * CTX_V6_DSA_DIM + tid] =
            stage_dsa[uint64_t(node) * CTX_V6_DSA_DIM + tid];
    }
}

// Incremental exact bounds rebuild for ONLY the [lp_first .. lp_last] logical pages touched by commit!
__global__ __launch_bounds__(128, 4)
void mla_update_touched_bounds_kernel(
    const __nv_bfloat16* __restrict__ dsa_pages,
    const uint32_t* __restrict__ page_table,
    uint32_t max_logical_pages,
    uint32_t lp_first,
    uint32_t new_committed_kv_len,
    CtxV6PageBounds* __restrict__ bounds,
    CtxV6SubBounds* __restrict__ sub_bounds)
{
    uint32_t lp  = lp_first + blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..127
    if (lp >= max_logical_pages) return;
    uint32_t phys = page_table[lp];
    if (phys == CTX_V6_INVALID_SLOT) return;

    uint32_t page_start = lp << CTX_V6_PAGE_SHIFT;
    uint32_t valid = 0u;
    if (new_committed_kv_len > page_start) {
        uint32_t rem = new_committed_kv_len - page_start;
        valid = (rem < CTX_V6_PAGE_TOKENS) ? rem : CTX_V6_PAGE_TOKENS;
    }
    if (valid == 0u) return;

    const __nv_bfloat16* page_base = dsa_pages + uint64_t(phys) * CTX_V6_PAGE_TOKENS * CTX_V6_DSA_DIM;
    ctx_v6_bnd::build_bounds(page_base, valid, tid, bounds + phys,
                             sub_bounds ? sub_bounds + uint64_t(phys) * CTX_V6_SUBS_PER_PAGE : nullptr);
}

struct MultiLayerCommitPack {
    const __nv_bfloat16* stage_mla[32];
    const __nv_bfloat16* stage_dsa[32];
    const uint32_t*      page_table[32];
    __nv_bfloat16*       mla_pages[32];
    __nv_bfloat16*       dsa_pages[32];
    CtxV6PageBounds*     bounds[32];
    CtxV6SubBounds*      sub_bounds[32];
};

__global__ __launch_bounds__(256, 4)
void mla_commit_tree_path_multi_kernel(
    MultiLayerCommitPack pack,
    uint32_t num_layers,
    AcceptedPathPack h_path,
    uint32_t staged_count,
    uint32_t base_kv_len,
    uint32_t accepted_count,
    uint32_t max_logical_pages)
{
    uint32_t step  = blockIdx.x;
    uint32_t layer = blockIdx.y;
    uint32_t tid   = threadIdx.x;
    if (step >= accepted_count || layer >= num_layers) return;

    uint32_t node = 0u;
    switch (step) {
        case 0u:  node = h_path.nodes[0];  break;
        case 1u:  node = h_path.nodes[1];  break;
        case 2u:  node = h_path.nodes[2];  break;
        case 3u:  node = h_path.nodes[3];  break;
        case 4u:  node = h_path.nodes[4];  break;
        case 5u:  node = h_path.nodes[5];  break;
        case 6u:  node = h_path.nodes[6];  break;
        case 7u:  node = h_path.nodes[7];  break;
        case 8u:  node = h_path.nodes[8];  break;
        case 9u:  node = h_path.nodes[9];  break;
        case 10u: node = h_path.nodes[10]; break;
        case 11u: node = h_path.nodes[11]; break;
        case 12u: node = h_path.nodes[12]; break;
        case 13u: node = h_path.nodes[13]; break;
        case 14u: node = h_path.nodes[14]; break;
        default:  node = h_path.nodes[15]; break;
    }
    if (node >= staged_count || node >= CTX_V6_MAX_TREE_M) return;

    uint32_t pos = base_kv_len + step;
    uint32_t lp  = pos >> CTX_V6_PAGE_SHIFT;
    if (lp >= max_logical_pages) return;
    uint32_t phys = pack.page_table[layer][lp];
    if (phys == CTX_V6_INVALID_SLOT) return;

    uint32_t off = pos & CTX_V6_PAGE_MASK;
    const __nv_bfloat16* sm = pack.stage_mla[layer] + uint64_t(node) * CTX_V6_MLA_DIM;
    __nv_bfloat16* dm = pack.mla_pages[layer] + (uint64_t(phys) * CTX_V6_PAGE_TOKENS + off) * CTX_V6_MLA_DIM;
    *reinterpret_cast<uint32_t*>(dm + tid * 2u) = *reinterpret_cast<const uint32_t*>(sm + tid * 2u);
    if (tid < 32u) {
        *reinterpret_cast<uint32_t*>(dm + KIMI_KV_LATENT + tid * 2u) =
            *reinterpret_cast<const uint32_t*>(sm + KIMI_KV_LATENT + tid * 2u);
    }
    if (tid < CTX_V6_DSA_DIM) {
        pack.dsa_pages[layer][(uint64_t(phys) * CTX_V6_PAGE_TOKENS + off) * CTX_V6_DSA_DIM + tid] =
            pack.stage_dsa[layer][uint64_t(node) * CTX_V6_DSA_DIM + tid];
    }
}

__global__ __launch_bounds__(128, 4)
void mla_update_touched_bounds_multi_kernel(
    MultiLayerCommitPack pack,
    uint32_t num_layers,
    uint32_t max_logical_pages,
    uint32_t lp_first,
    uint32_t new_committed_kv_len)
{
    uint32_t lp    = lp_first + blockIdx.x;
    uint32_t layer = blockIdx.y;
    uint32_t tid   = threadIdx.x;
    if (layer >= num_layers || lp >= max_logical_pages) return;
    CtxV6PageBounds* bounds = pack.bounds[layer];
    if (!bounds) return;
    uint32_t phys = pack.page_table[layer][lp];
    if (phys == CTX_V6_INVALID_SLOT) return;

    uint32_t page_start = lp << CTX_V6_PAGE_SHIFT;
    uint32_t valid = 0u;
    if (new_committed_kv_len > page_start) {
        uint32_t rem = new_committed_kv_len - page_start;
        valid = (rem < CTX_V6_PAGE_TOKENS) ? rem : CTX_V6_PAGE_TOKENS;
    }
    if (valid == 0u) return;

    const __nv_bfloat16* page_base = pack.dsa_pages[layer] + uint64_t(phys) * CTX_V6_PAGE_TOKENS * CTX_V6_DSA_DIM;
    CtxV6SubBounds* sub = pack.sub_bounds[layer];
    ctx_v6_bnd::build_bounds(page_base, valid, tid, bounds + phys,
                             sub ? sub + uint64_t(phys) * CTX_V6_SUBS_PER_PAGE : nullptr);
}

// ============================================================================
// 7. Gather Selected BF16 Latent KV across 1..6 Sharded Rank Pools (0 spills!)
// ============================================================================
struct RankPoolsPack {
    const __nv_bfloat16* mla_pages[CTX_V6_MAX_RANKS];
    const uint32_t*      page_table[CTX_V6_MAX_RANKS];
    const __nv_bfloat16* stage_mla0;
    uint32_t             max_logical_pages;
    uint32_t             committed_kv_len;
    uint32_t             staged_mla_count0;
    uint32_t             num_ranks;
};

__global__ __launch_bounds__(256, 4)
void mla_gather_selected_kv_kernel(
    RankPoolsPack pools,
    const uint32_t* __restrict__ global_slots,   // [M, keep_k]
    const uint32_t* __restrict__ global_counts,  // [M]
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* __restrict__ out_gathered_kv) // [M, keep_k, 576]
{
    uint32_t row = blockIdx.y;
    uint32_t ki  = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..255
    if (row >= M || ki >= keep_k) return;
    uint32_t raw_cnt = global_counts ? global_counts[row] : keep_k;
    uint32_t valid_cnt = (raw_cnt < keep_k) ? raw_cnt : keep_k;
    if (ki >= valid_cnt) return;

    uint32_t slot = global_slots[uint64_t(row) * keep_k + ki];
    if (slot == CTX_V6_INVALID_SLOT) return;

    const __nv_bfloat16* src = nullptr;
    if (slot & CTX_V6_STAGED_BIT) {
        uint32_t snode = slot & 0x7FFFFFFFu;
        if (!pools.stage_mla0 || snode >= pools.staged_mla_count0 || snode >= CTX_V6_MAX_TREE_M) return;
        src = pools.stage_mla0 + uint64_t(snode) * CTX_V6_MLA_DIM;
    } else {
        if (slot >= pools.committed_kv_len) return;
        uint32_t lp = slot >> CTX_V6_PAGE_SHIFT;
        if (lp >= pools.max_logical_pages) return;
        uint32_t owner = lp % pools.num_ranks;
        const __nv_bfloat16* mp = nullptr;
        const uint32_t* pt = nullptr;
        switch (owner) {
            case 0u: mp = pools.mla_pages[0]; pt = pools.page_table[0]; break;
            case 1u: mp = pools.mla_pages[1]; pt = pools.page_table[1]; break;
            case 2u: mp = pools.mla_pages[2]; pt = pools.page_table[2]; break;
            case 3u: mp = pools.mla_pages[3]; pt = pools.page_table[3]; break;
            case 4u: mp = pools.mla_pages[4]; pt = pools.page_table[4]; break;
            default: mp = pools.mla_pages[5]; pt = pools.page_table[5]; break;
        }
        uint32_t phys = pt[lp];
        if (phys == CTX_V6_INVALID_SLOT) return;
        uint32_t off = slot & CTX_V6_PAGE_MASK;
        src = mp + (uint64_t(phys) * CTX_V6_PAGE_TOKENS + off) * CTX_V6_MLA_DIM;
    }

    __nv_bfloat16* dst = out_gathered_kv + (uint64_t(row) * keep_k + ki) * CTX_V6_MLA_DIM;
    *reinterpret_cast<uint32_t*>(dst + tid * 2u) = *reinterpret_cast<const uint32_t*>(src + tid * 2u);
    if (tid < 32u) {
        *reinterpret_cast<uint32_t*>(dst + KIMI_KV_LATENT + tid * 2u) =
            *reinterpret_cast<const uint32_t*>(src + KIMI_KV_LATENT + tid * 2u);
    }
}

// ============================================================================
// 8. 6-Way Sharded 1M-4M Local Partial MLA Attention (Unnormalized FP32 acc + (m, l))
//    Supports BOTH CtxV6LayerPool AND zero-copy strided sched_v7 slabs + arbitrary
//    rank-local page tables! Strict bounds on count<=keep_k, committed_kv_len, staged_mla_count.
// ============================================================================
template <bool PadLatent, bool Tiled>
__global__ __launch_bounds__(256, 2)
void mla_tree_paged_local_partial_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_abs,        // [M, 16, 512]
    const __nv_bfloat16* __restrict__ q_pe,         // [M, 16, 64]
    const __nv_bfloat16* __restrict__ mla_pages,    // Layer base pointer ([local_page, ..., 256, 576])
    uint64_t kv_page_stride_elems,                  // BF16 elements between consecutive local pages
    const uint32_t* __restrict__ page_table,        // [max_logical_pages] -> rank-local page or INVALID
    const uint32_t* __restrict__ owned_pages,       // [num_owned_active_pages] logical page IDs owned here
    uint32_t num_owned_active_pages,
    uint32_t max_logical_pages,
    const __nv_bfloat16* __restrict__ stage_mla,    // [16, 576] or nullptr
    uint32_t staged_mla_count,
    uint32_t committed_kv_len,
    uint32_t include_staged,
    const uint32_t* __restrict__ ancestor_mask,     // [M] or nullptr
    const uint32_t* __restrict__ topk_slots,        // [M, keep_k] or nullptr
    const uint32_t* __restrict__ topk_counts,       // [M] or nullptr
    uint32_t keep_k,
    uint32_t M,
    float* __restrict__ partial_acc,                // [M, splits, 16, 512] (or [M, 16, 512] if splits==1)
    float* __restrict__ partial_ml)                 // [M, splits, 16, 2]   (or [M, 16, 2]   if splits==1)
{
    uint32_t row    = blockIdx.y;
    uint32_t sp     = blockIdx.x;
    uint32_t splits = gridDim.x;
    if (row >= M) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;   // 0..7 -> heads 2*warp, 2*warp+1
    uint32_t lane = tid & 31u;   // 0..31 -> 16 dims of 512 + 2 dims of 64
    constexpr float SCALE = 0.07216878364870323f;

    using Lat = MlaLatSmem<PadLatent>;
    __shared__ float sm_k_lat[Lat::FLOATS];
    __shared__ float sm_k_pe[KIMI_ROPE_DIM];
    __shared__ uint32_t sm_anc[CTX_V6_MAX_TREE_M];
    __shared__ uint32_t sm_n_anc;

    if (topk_slots == nullptr && tid == 0u) {
        if (include_staged && stage_mla != nullptr && staged_mla_count > 0u) {
            uint32_t mask = ancestor_mask ? ancestor_mask[row] : ((2u << row) - 1u);
            uint32_t lim = (M < staged_mla_count) ? M : staged_mla_count;
            if (lim > CTX_V6_MAX_TREE_M) lim = CTX_V6_MAX_TREE_M;
            uint32_t c = 0u;
            for (uint32_t j = 0u; j < lim; j++) {
                if ((mask >> j) & 1u) sm_anc[c++] = j;
            }
            sm_n_anc = c;
        } else {
            sm_n_anc = 0u;
        }
    }
    __syncthreads();

    uint32_t h0 = warp * 2u;
    uint32_t h1 = h0 + 1u;

    float q0_lat[16], q1_lat[16];
    float q0_pe[2],   q1_pe[2];
    const __nv_bfloat16* qn0 = q_abs + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qn1 = q_abs + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qr0 = q_pe  + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_ROPE_DIM  + lane * 2u;
    const __nv_bfloat16* qr1 = q_pe  + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_ROPE_DIM  + lane * 2u;

#pragma unroll
    for (int i = 0; i < 8; i++) {
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(qn0 + i * 2);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(qn1 + i * 2);
        q0_lat[2 * i] = __bfloat162float(a.x); q0_lat[2 * i + 1] = __bfloat162float(a.y);
        q1_lat[2 * i] = __bfloat162float(b.x); q1_lat[2 * i + 1] = __bfloat162float(b.y);
    }
    __nv_bfloat162 r0 = *reinterpret_cast<const __nv_bfloat162*>(qr0);
    __nv_bfloat162 r1 = *reinterpret_cast<const __nv_bfloat162*>(qr1);
    q0_pe[0] = __bfloat162float(r0.x); q0_pe[1] = __bfloat162float(r0.y);
    q1_pe[0] = __bfloat162float(r1.x); q1_pe[1] = __bfloat162float(r1.y);

    float acc0[16], acc1[16];
#pragma unroll
    for (int i = 0; i < 16; i++) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
    // Genuine empty-shard sentinel: m = -INFINITY, l = 0.0f (P1 #11)
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    uint32_t local_comm_slots = (owned_pages != nullptr)
                                    ? (num_owned_active_pages << CTX_V6_PAGE_SHIFT)
                                    : 0u;
    uint32_t raw_cnt = topk_counts ? topk_counts[row] : keep_k;
    uint32_t clamped_cnt = (raw_cnt < keep_k) ? raw_cnt : keep_k;
    uint32_t n_keys = topk_slots ? clamped_cnt : (local_comm_slots + sm_n_anc);
    uint32_t k_per = (n_keys + splits - 1u) / splits;
    uint32_t k0 = sp * k_per;
    uint32_t k1 = (k0 + k_per < n_keys) ? (k0 + k_per) : n_keys;

    if constexpr (Tiled) {
        // Same key order and skips as the loop below, 16 keys per barrier pair.
        auto resolve = [&](uint32_t ki) -> const __nv_bfloat16* {
            const __nv_bfloat16* kv = nullptr;
            if (topk_slots != nullptr) {
                uint32_t slot = topk_slots[uint64_t(row) * keep_k + ki];
                if (slot == CTX_V6_INVALID_SLOT) return nullptr;
                if (slot & CTX_V6_STAGED_BIT) {
                    if (!include_staged || !stage_mla) return nullptr;
                    uint32_t snode = slot & 0x7FFFFFFFu;
                    if (snode >= staged_mla_count || snode >= CTX_V6_MAX_TREE_M) return nullptr;
                    kv = stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
                } else {
                    if (slot >= committed_kv_len) return nullptr;
                    uint32_t lp = slot >> CTX_V6_PAGE_SHIFT;
                    if (lp >= max_logical_pages) return nullptr;
                    uint32_t phys = page_table[lp];
                    if (phys == CTX_V6_INVALID_SLOT) return nullptr;  // Owned by another rank
                    uint32_t off = slot & CTX_V6_PAGE_MASK;
                    kv = mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
                }
            } else {
                if (ki < local_comm_slots) {
                    uint32_t oidx = ki >> CTX_V6_PAGE_SHIFT;
                    uint32_t off  = ki & CTX_V6_PAGE_MASK;
                    uint32_t lp   = owned_pages[oidx];
                    if (lp >= max_logical_pages) return nullptr;
                    uint32_t logical_pos = (lp << CTX_V6_PAGE_SHIFT) | off;
                    if (logical_pos >= committed_kv_len) return nullptr;
                    // P0 #4: Look up arbitrary rank-local physical page via page_table[lp]!
                    uint32_t phys = page_table[lp];
                    if (phys == CTX_V6_INVALID_SLOT) return nullptr;
                    kv = mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
                } else {
                    uint32_t snode = sm_anc[ki - local_comm_slots];
                    if (!stage_mla || snode >= staged_mla_count || snode >= CTX_V6_MAX_TREE_M) return nullptr;
                    kv = stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
                }
            }
            return kv;
        };
        __shared__ mla_key_tiles::Smem sm_tiles;
        mla_key_tiles::attend<true>(sm_tiles, k0, k1, resolve, SCALE, q0_lat, q1_lat, q0_pe, q1_pe,
                                    acc0, acc1, m0, l0, m1, l1);
    }
    for (uint32_t ki = k0; !Tiled && ki < k1; ki++) {
        const __nv_bfloat16* kv = nullptr;
        if (topk_slots != nullptr) {
            uint32_t slot = topk_slots[uint64_t(row) * keep_k + ki];
            if (slot == CTX_V6_INVALID_SLOT) continue;
            if (slot & CTX_V6_STAGED_BIT) {
                if (!include_staged || !stage_mla) continue;
                uint32_t snode = slot & 0x7FFFFFFFu;
                if (snode >= staged_mla_count || snode >= CTX_V6_MAX_TREE_M) continue;
                kv = stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
            } else {
                if (slot >= committed_kv_len) continue;
                uint32_t lp = slot >> CTX_V6_PAGE_SHIFT;
                if (lp >= max_logical_pages) continue;
                uint32_t phys = page_table[lp];
                if (phys == CTX_V6_INVALID_SLOT) continue;  // Owned by another rank
                uint32_t off = slot & CTX_V6_PAGE_MASK;
                kv = mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
            }
        } else {
            if (ki < local_comm_slots) {
                uint32_t oidx = ki >> CTX_V6_PAGE_SHIFT;
                uint32_t off  = ki & CTX_V6_PAGE_MASK;
                uint32_t lp   = owned_pages[oidx];
                if (lp >= max_logical_pages) continue;
                uint32_t logical_pos = (lp << CTX_V6_PAGE_SHIFT) | off;
                if (logical_pos >= committed_kv_len) continue;
                // P0 #4: Look up arbitrary rank-local physical page via page_table[lp]!
                uint32_t phys = page_table[lp];
                if (phys == CTX_V6_INVALID_SLOT) continue;
                kv = mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
            } else {
                uint32_t snode = sm_anc[ki - local_comm_slots];
                if (!stage_mla || snode >= staged_mla_count || snode >= CTX_V6_MAX_TREE_M) continue;
                kv = stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
            }
        }

        __nv_bfloat162 lv = *reinterpret_cast<const __nv_bfloat162*>(kv + tid * 2u);
        sm_k_lat[Lat::store_idx(tid)]      = __bfloat162float(lv.x);
        sm_k_lat[Lat::store_idx(tid) + 1u] = __bfloat162float(lv.y);
        if (tid < 32u) {
            __nv_bfloat162 rv = *reinterpret_cast<const __nv_bfloat162*>(kv + KIMI_KV_LATENT + tid * 2u);
            sm_k_pe[tid * 2u]      = __bfloat162float(rv.x);
            sm_k_pe[tid * 2u + 1u] = __bfloat162float(rv.y);
        }
        __syncthreads();

        float d0 = fmaf(q0_pe[0], sm_k_pe[lane * 2u], q0_pe[1] * sm_k_pe[lane * 2u + 1u]);
        float d1 = fmaf(q1_pe[0], sm_k_pe[lane * 2u], q1_pe[1] * sm_k_pe[lane * 2u + 1u]);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            float kv_i = sm_k_lat[lane * Lat::PITCH + i];
            d0 = fmaf(q0_lat[i], kv_i, d0);
            d1 = fmaf(q1_lat[i], kv_i, d1);
        }
        d0 = warp_sum_f32(d0) * SCALE;
        d1 = warp_sum_f32(d1) * SCALE;

        float nm0 = fmaxf(m0, d0);
        float a0  = (l0 > 0.0f) ? expf(m0 - nm0) : 0.0f;
        float p0  = expf(d0 - nm0);
        float nm1 = fmaxf(m1, d1);
        float a1  = (l1 > 0.0f) ? expf(m1 - nm1) : 0.0f;
        float p1  = expf(d1 - nm1);

#pragma unroll
        for (int i = 0; i < 16; i++) {
            float kv_i = sm_k_lat[lane * Lat::PITCH + i];
            acc0[i] = fmaf(p0, kv_i, acc0[i] * a0);
            acc1[i] = fmaf(p1, kv_i, acc1[i] * a1);
        }
        l0 = fmaf(l0, a0, p0); m0 = nm0;
        l1 = fmaf(l1, a1, p1); m1 = nm1;
        __syncthreads();
    }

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

// Merges local Split-K FP32 partials into one unnormalized FP32 (out_acc, out_ml) pair per rank!
__global__ __launch_bounds__(256, 4)
void mla_splitk_merge_to_f32_kernel(
    const float* __restrict__ partial_acc,
    const float* __restrict__ partial_ml,
    uint32_t splits,
    uint32_t M,
    float* __restrict__ out_acc,   // [M, 16, 512] FP32
    float* __restrict__ out_ml)    // [M, 16, 2]   FP32
{
    uint32_t row = blockIdx.y;
    uint32_t h   = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..255 (2 dims/thread = 512)
    if (row >= M || h >= KIMI_HEADS_TP6) return;

    bool has_nonfinite = false;
    float g_m = -INFINITY;
    for (uint32_t s = 0u; s < splits; s++) {
        uint64_t ml_i = ((uint64_t(row) * splits + s) * KIMI_HEADS_TP6 + h) * 2u;
        float ms = partial_ml[ml_i];
        float ls = partial_ml[ml_i + 1u];
        bool empty_sp = (ls == 0.0f) && (ms == -INFINITY || ms == -FLT_MAX);
        if (empty_sp) continue;
        if (!isfinite(ms) || !isfinite(ls) || ls < 0.0f) {
            has_nonfinite = true;
            continue;
        }
        if (ls > 0.0f) g_m = fmaxf(g_m, ms);
    }

    float g_l = 0.0f, v0 = 0.0f, v1 = 0.0f;
    if (has_nonfinite) {
        g_m = NAN;
        g_l = NAN;
        v0  = NAN;
        v1  = NAN;
    } else {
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
    }
    float* dst = out_acc + (uint64_t(row) * KIMI_HEADS_TP6 + h) * KIMI_KV_LATENT;
    dst[tid * 2u]      = v0;
    dst[tid * 2u + 1u] = v1;
    if (tid == 0u) {
        uint64_t oml = (uint64_t(row) * KIMI_HEADS_TP6 + h) * 2u;
        out_ml[oml]      = g_m;
        out_ml[oml + 1u] = g_l;
    }
}

// ============================================================================
// 9. Exact 6-Rank Online-Softmax Split-KV Merge Kernel (0 spills!)
//    Combines R (1..6) per-rank FP32 (acc, m, l) partials (only 32.1 KiB/row/layer!)
//    in fixed deterministic rank order 0..R-1 into exact [M, 16, 512] BF16 output.
//    P1 #11: Distinguishes genuine empty shards (l == 0 && m == -INFINITY/-FLT_MAX)
//    from nonfinite NaN/+Inf states, propagating NaN explicitly on corrupted shards!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void mla_sharded_merge_f32_kernel(
    const float* __restrict__ rank_acc,  // [R, M, 16, 512] (row_major==0) or [M, R, 16, 512]
    const float* __restrict__ rank_ml,   // [R, M, 16, 2]   (row_major==0) or [M, R, 16, 2]
    uint32_t num_ranks,
    uint32_t M,
    uint32_t row_major_ranks,
    __nv_bfloat16* __restrict__ out_latent)
{
    uint32_t row = blockIdx.y;
    uint32_t h   = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..255 (2 dims/thread = 512)
    if (row >= M || h >= KIMI_HEADS_TP6) return;

    bool has_nonfinite = false;
    float g_m = -INFINITY;
    for (uint32_t r = 0u; r < num_ranks; r++) {
        uint64_t slot = row_major_ranks ? (uint64_t(row) * num_ranks + r)
                                        : (uint64_t(r) * M + row);
        uint64_t ml_i = (slot * KIMI_HEADS_TP6 + h) * 2u;
        float mr = rank_ml[ml_i];
        float lr = rank_ml[ml_i + 1u];
        bool empty_shard = (lr == 0.0f) && (mr == -INFINITY || mr == -FLT_MAX);
        if (empty_shard) continue;
        if (!isfinite(mr) || !isfinite(lr) || lr < 0.0f) {
            has_nonfinite = true;
            continue;
        }
        if (lr > 0.0f) g_m = fmaxf(g_m, mr);
    }

    __nv_bfloat16* dst = out_latent + (uint64_t(row) * KIMI_HEADS_TP6 + h) * KIMI_KV_LATENT + tid * 2u;
    if (has_nonfinite) {
        *reinterpret_cast<uint32_t*>(dst) = f32x2_to_bf16x2(NAN, NAN);
        return;
    }

    float g_l = 0.0f, v0 = 0.0f, v1 = 0.0f;
    for (uint32_t r = 0u; r < num_ranks; r++) {
        uint64_t slot = row_major_ranks ? (uint64_t(row) * num_ranks + r)
                                        : (uint64_t(r) * M + row);
        uint64_t ml_i = (slot * KIMI_HEADS_TP6 + h) * 2u;
        float mr = rank_ml[ml_i];
        float lr = rank_ml[ml_i + 1u];
        if (lr > 0.0f) {
            float w = expf(mr - g_m);
            g_l = fmaf(lr, w, g_l);
            const float* pa = rank_acc + (slot * KIMI_HEADS_TP6 + h) * KIMI_KV_LATENT;
            v0 = fmaf(pa[tid * 2u],      w, v0);
            v1 = fmaf(pa[tid * 2u + 1u], w, v1);
        }
    }

    float inv = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    *reinterpret_cast<uint32_t*>(dst) = f32x2_to_bf16x2(v0 * inv, v1 * inv);
}

// ============================================================================
// 10. Multi-Sequence Batched Paged & Gathered/Unique-Indexed MLA Attention
//     Eliminates per-sequence host descriptor uploads & 24*C kernel launches!
// ============================================================================
template <bool PadLatent, bool Tiled>
__global__ __launch_bounds__(256, 2)
void mla_tree_paged_batched_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_abs,        // [total_rows, 16, 512]
    const __nv_bfloat16* __restrict__ q_pe,         // [total_rows, 16, 64]
    const __nv_bfloat16* __restrict__ mla_pages,    // Layer base pointer ([local_page, ..., 256, 576])
    uint64_t kv_page_stride_elems,
    const CtxV6BatchSeqMlaDesc* __restrict__ seq_descs,
    const uint32_t* __restrict__ row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t row_offset,
    __nv_bfloat16* __restrict__ out_latent,         // [total_rows, 16, 512] if non-null (splits==1)
    float* __restrict__ partial_acc,                // [chunk_rows, splits, 16, 512]
    float* __restrict__ partial_ml)                 // [chunk_rows, splits, 16, 2]
{
    uint32_t l_row  = blockIdx.y;
    uint32_t row    = row_offset + l_row;
    uint32_t sp     = blockIdx.x;
    uint32_t splits = gridDim.x;
    if (row >= total_rows) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    constexpr float SCALE = 0.07216878364870323f;

    __shared__ CtxV6BatchSeqMlaDesc sm_desc;
    using Lat = MlaLatSmem<PadLatent>;
    __shared__ float sm_k_lat[Lat::FLOATS];
    __shared__ float sm_k_pe[KIMI_ROPE_DIM];
    __shared__ uint32_t sm_anc[CTX_V6_MAX_TREE_M];
    __shared__ uint32_t sm_n_anc;
    __shared__ uint32_t sm_causal_staged;
    __shared__ uint32_t sm_r_in_seq;

    if (tid == 0u) {
        uint32_t si = row_seq_map[row];
        if (si < num_seqs) {
            sm_desc = seq_descs[si];
        } else {
            sm_desc = CtxV6BatchSeqMlaDesc{};
        }
        uint32_t r_in_seq = (row >= sm_desc.row_start) ? (row - sm_desc.row_start) : 0u;
        sm_r_in_seq = r_in_seq;
        sm_n_anc = 0u;
        sm_causal_staged = 0u;
        if (sm_desc.d_topk_slots == nullptr && sm_desc.include_staged &&
            sm_desc.d_stage_mla != nullptr && sm_desc.staged_mla_count > 0u) {
            if (sm_desc.d_ancestor_mask != nullptr) {
                uint32_t mask = (r_in_seq < sm_desc.row_count) ? sm_desc.d_ancestor_mask[r_in_seq] : 0u;
                uint32_t lim = (sm_desc.staged_mla_count < CTX_V6_MAX_TREE_M)
                                   ? sm_desc.staged_mla_count : CTX_V6_MAX_TREE_M;
                uint32_t c = 0u;
                for (uint32_t j = 0u; j < lim; j++) {
                    if ((mask >> j) & 1u) sm_anc[c++] = j;
                }
                sm_n_anc = c;
            } else {
                uint32_t lim = r_in_seq + 1u;
                if (lim > sm_desc.staged_mla_count) lim = sm_desc.staged_mla_count;
                sm_n_anc = lim;
                sm_causal_staged = 1u;
            }
        }
    }
    __syncthreads();

    uint32_t h0 = warp * 2u;
    uint32_t h1 = h0 + 1u;
    float q0_lat[16], q1_lat[16];
    float q0_pe[2],   q1_pe[2];
    const __nv_bfloat16* qn0 = q_abs + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qn1 = q_abs + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qr0 = q_pe  + (uint64_t(row) * KIMI_HEADS_TP6 + h0) * KIMI_ROPE_DIM  + lane * 2u;
    const __nv_bfloat16* qr1 = q_pe  + (uint64_t(row) * KIMI_HEADS_TP6 + h1) * KIMI_ROPE_DIM  + lane * 2u;

#pragma unroll
    for (int i = 0; i < 8; i++) {
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(qn0 + i * 2);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(qn1 + i * 2);
        q0_lat[2 * i] = __bfloat162float(a.x); q0_lat[2 * i + 1] = __bfloat162float(a.y);
        q1_lat[2 * i] = __bfloat162float(b.x); q1_lat[2 * i + 1] = __bfloat162float(b.y);
    }
    __nv_bfloat162 r0 = *reinterpret_cast<const __nv_bfloat162*>(qr0);
    __nv_bfloat162 r1 = *reinterpret_cast<const __nv_bfloat162*>(qr1);
    q0_pe[0] = __bfloat162float(r0.x); q0_pe[1] = __bfloat162float(r0.y);
    q1_pe[0] = __bfloat162float(r1.x); q1_pe[1] = __bfloat162float(r1.y);

    float acc0[16], acc1[16];
#pragma unroll
    for (int i = 0; i < 16; i++) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    uint32_t r_in_seq = sm_r_in_seq;
    uint32_t local_comm_slots = sm_desc.committed_kv_len;
    if (sm_desc.d_owned_logical_pages != nullptr) {
        if (sm_desc.committed_kv_len == 0u || sm_desc.num_owned_pages == 0u) {
            local_comm_slots = 0u;
        } else {
            local_comm_slots = (sm_desc.num_owned_pages << CTX_V6_PAGE_SHIFT);
            uint32_t tail_valid = sm_desc.committed_kv_len & CTX_V6_PAGE_MASK;
            uint32_t last_lp = (sm_desc.committed_kv_len - 1u) >> CTX_V6_PAGE_SHIFT;
            if (tail_valid != 0u &&
                sm_desc.d_owned_logical_pages[sm_desc.num_owned_pages - 1u] == last_lp) {
                local_comm_slots -= (CTX_V6_PAGE_TOKENS - tail_valid);
            }
        }
    }

    uint32_t n_keys = 0u;
    if (r_in_seq < sm_desc.row_count) {
        if (sm_desc.d_topk_slots != nullptr) {
            uint32_t raw_cnt = sm_desc.d_topk_counts ? sm_desc.d_topk_counts[r_in_seq] : sm_desc.keep_k;
            n_keys = (raw_cnt < sm_desc.keep_k) ? raw_cnt : sm_desc.keep_k;
        } else {
            n_keys = local_comm_slots + sm_n_anc;
        }
    }

    uint32_t k_per = (n_keys + splits - 1u) / splits;
    uint32_t k0 = sp * k_per;
    uint32_t k1 = (k0 + k_per < n_keys) ? (k0 + k_per) : n_keys;

    if constexpr (Tiled) {
        // Same key order and skips as the loop below, 16 keys per barrier pair.
        auto resolve = [&](uint32_t ki) -> const __nv_bfloat16* {
            const __nv_bfloat16* kv = nullptr;
            if (sm_desc.d_topk_slots != nullptr) {
                uint32_t slot = sm_desc.d_topk_slots[uint64_t(r_in_seq) * sm_desc.keep_k + ki];
                if (slot == CTX_V6_INVALID_SLOT) return nullptr;
                if (slot & CTX_V6_STAGED_BIT) {
                    if (!sm_desc.include_staged || !sm_desc.d_stage_mla) return nullptr;
                    uint32_t snode = slot & 0x7FFFFFFFu;
                    if (snode >= sm_desc.staged_mla_count) return nullptr;
                    kv = sm_desc.d_stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
                } else {
                    if (!mla_pages || !sm_desc.d_local_page_table || slot >= sm_desc.committed_kv_len) return nullptr;
                    uint32_t lp = slot >> CTX_V6_PAGE_SHIFT;
                    if (lp >= sm_desc.max_logical_pages) return nullptr;
                    uint32_t phys = sm_desc.d_local_page_table[lp];
                    if (phys == CTX_V6_INVALID_SLOT) return nullptr;
                    uint32_t off = slot & CTX_V6_PAGE_MASK;
                    kv = mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
                }
            } else {
                if (ki < local_comm_slots) {
                    if (!mla_pages || !sm_desc.d_local_page_table) return nullptr;
                    uint32_t oidx = ki >> CTX_V6_PAGE_SHIFT;
                    uint32_t off  = ki & CTX_V6_PAGE_MASK;
                    uint32_t lp   = (sm_desc.d_owned_logical_pages != nullptr)
                                        ? sm_desc.d_owned_logical_pages[oidx]
                                        : oidx;
                    if (lp >= sm_desc.max_logical_pages) return nullptr;
                    uint32_t logical_pos = (lp << CTX_V6_PAGE_SHIFT) | off;
                    if (logical_pos >= sm_desc.committed_kv_len) return nullptr;
                    uint32_t phys = sm_desc.d_local_page_table[lp];
                    if (phys == CTX_V6_INVALID_SLOT) return nullptr;
                    kv = mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
                } else {
                    uint32_t snode = sm_causal_staged ? (ki - local_comm_slots) : sm_anc[ki - local_comm_slots];
                    if (!sm_desc.d_stage_mla || snode >= sm_desc.staged_mla_count) return nullptr;
                    kv = sm_desc.d_stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
                }
            }
            return kv;
        };
        __shared__ mla_key_tiles::Smem sm_tiles;
        mla_key_tiles::attend<true>(sm_tiles, k0, k1, resolve, SCALE, q0_lat, q1_lat, q0_pe, q1_pe,
                                    acc0, acc1, m0, l0, m1, l1);
    }
    for (uint32_t ki = k0; !Tiled && ki < k1; ki++) {
        const __nv_bfloat16* kv = nullptr;
        if (sm_desc.d_topk_slots != nullptr) {
            uint32_t slot = sm_desc.d_topk_slots[uint64_t(r_in_seq) * sm_desc.keep_k + ki];
            if (slot == CTX_V6_INVALID_SLOT) continue;
            if (slot & CTX_V6_STAGED_BIT) {
                if (!sm_desc.include_staged || !sm_desc.d_stage_mla) continue;
                uint32_t snode = slot & 0x7FFFFFFFu;
                if (snode >= sm_desc.staged_mla_count) continue;
                kv = sm_desc.d_stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
            } else {
                if (!mla_pages || !sm_desc.d_local_page_table || slot >= sm_desc.committed_kv_len) continue;
                uint32_t lp = slot >> CTX_V6_PAGE_SHIFT;
                if (lp >= sm_desc.max_logical_pages) continue;
                uint32_t phys = sm_desc.d_local_page_table[lp];
                if (phys == CTX_V6_INVALID_SLOT) continue;
                uint32_t off = slot & CTX_V6_PAGE_MASK;
                kv = mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
            }
        } else {
            if (ki < local_comm_slots) {
                if (!mla_pages || !sm_desc.d_local_page_table) continue;
                uint32_t oidx = ki >> CTX_V6_PAGE_SHIFT;
                uint32_t off  = ki & CTX_V6_PAGE_MASK;
                uint32_t lp   = (sm_desc.d_owned_logical_pages != nullptr)
                                    ? sm_desc.d_owned_logical_pages[oidx]
                                    : oidx;
                if (lp >= sm_desc.max_logical_pages) continue;
                uint32_t logical_pos = (lp << CTX_V6_PAGE_SHIFT) | off;
                if (logical_pos >= sm_desc.committed_kv_len) continue;
                uint32_t phys = sm_desc.d_local_page_table[lp];
                if (phys == CTX_V6_INVALID_SLOT) continue;
                kv = mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
            } else {
                uint32_t snode = sm_causal_staged ? (ki - local_comm_slots) : sm_anc[ki - local_comm_slots];
                if (!sm_desc.d_stage_mla || snode >= sm_desc.staged_mla_count) continue;
                kv = sm_desc.d_stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
            }
        }

        __nv_bfloat162 lv = *reinterpret_cast<const __nv_bfloat162*>(kv + tid * 2u);
        sm_k_lat[Lat::store_idx(tid)]      = __bfloat162float(lv.x);
        sm_k_lat[Lat::store_idx(tid) + 1u] = __bfloat162float(lv.y);
        if (tid < 32u) {
            __nv_bfloat162 rv = *reinterpret_cast<const __nv_bfloat162*>(kv + KIMI_KV_LATENT + tid * 2u);
            sm_k_pe[tid * 2u]      = __bfloat162float(rv.x);
            sm_k_pe[tid * 2u + 1u] = __bfloat162float(rv.y);
        }
        __syncthreads();

        float d0 = fmaf(q0_pe[0], sm_k_pe[lane * 2u], q0_pe[1] * sm_k_pe[lane * 2u + 1u]);
        float d1 = fmaf(q1_pe[0], sm_k_pe[lane * 2u], q1_pe[1] * sm_k_pe[lane * 2u + 1u]);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            float kv_i = sm_k_lat[lane * Lat::PITCH + i];
            d0 = fmaf(q0_lat[i], kv_i, d0);
            d1 = fmaf(q1_lat[i], kv_i, d1);
        }
        d0 = warp_sum_f32(d0) * SCALE;
        d1 = warp_sum_f32(d1) * SCALE;

        float nm0 = fmaxf(m0, d0);
        float a0  = (l0 > 0.0f) ? expf(m0 - nm0) : 0.0f;
        float p0  = expf(d0 - nm0);
        float nm1 = fmaxf(m1, d1);
        float a1  = (l1 > 0.0f) ? expf(m1 - nm1) : 0.0f;
        float p1  = expf(d1 - nm1);

#pragma unroll
        for (int i = 0; i < 16; i++) {
            float kv_i = sm_k_lat[lane * Lat::PITCH + i];
            acc0[i] = fmaf(p0, kv_i, acc0[i] * a0);
            acc1[i] = fmaf(p1, kv_i, acc1[i] * a1);
        }
        l0 = fmaf(l0, a0, p0); m0 = nm0;
        l1 = fmaf(l1, a1, p1); m1 = nm1;
        __syncthreads();
    }

    if (splits == 1u && out_latent != nullptr) {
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
        float* pa0 = partial_acc + (((uint64_t(l_row) * splits + sp) * KIMI_HEADS_TP6 + h0) * KIMI_KV_LATENT) + lane * 16u;
        float* pa1 = partial_acc + (((uint64_t(l_row) * splits + sp) * KIMI_HEADS_TP6 + h1) * KIMI_KV_LATENT) + lane * 16u;
#pragma unroll
        for (int i = 0; i < 16; i++) { pa0[i] = acc0[i]; pa1[i] = acc1[i]; }
        if (lane == 0u) {
            uint64_t ml0 = ((uint64_t(l_row) * splits + sp) * KIMI_HEADS_TP6 + h0) * 2u;
            uint64_t ml1 = ((uint64_t(l_row) * splits + sp) * KIMI_HEADS_TP6 + h1) * 2u;
            partial_ml[ml0] = m0; partial_ml[ml0 + 1u] = l0;
            partial_ml[ml1] = m1; partial_ml[ml1 + 1u] = l1;
        }
    }
}

template <bool PadLatent, bool Tiled, uint32_t Heads = KIMI_HEADS_TP6>
__global__ __launch_bounds__(Heads * 16u, 2)
void mla_gathered_batched_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_abs,        // [total_rows, Heads, 512]
    const __nv_bfloat16* __restrict__ q_pe,         // [total_rows, Heads, 64]
    const CtxV6BatchGatheredSeqDesc* __restrict__ seq_descs,
    const uint32_t* __restrict__ row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    __nv_bfloat16* __restrict__ out_latent,         // [total_rows, Heads, 512]
    float* __restrict__ partial_acc,
    float* __restrict__ partial_ml,
    uint32_t live_heads = Heads)
{
    uint32_t row    = blockIdx.y;
    uint32_t sp     = blockIdx.x;
    uint32_t splits = gridDim.x;
    if (row >= total_rows) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    constexpr float SCALE = 0.07216878364870323f;

    __shared__ CtxV6BatchGatheredSeqDesc sm_desc;
    using Lat = MlaLatSmem<PadLatent>;
    __shared__ float sm_k_lat[Lat::FLOATS];
    __shared__ float sm_k_pe[KIMI_ROPE_DIM];
    __shared__ uint32_t sm_anc[CTX_V6_MAX_TREE_M];
    __shared__ uint32_t sm_n_anc;
    __shared__ uint32_t sm_causal_staged;
    __shared__ uint32_t sm_r_in_seq;

    if (tid == 0u) {
        uint32_t si = row_seq_map[row];
        if (si < num_seqs) {
            sm_desc = seq_descs[si];
        } else {
            sm_desc = CtxV6BatchGatheredSeqDesc{};
        }
        uint32_t r_in_seq = (row >= sm_desc.row_start) ? (row - sm_desc.row_start) : 0u;
        sm_r_in_seq = r_in_seq;
        sm_n_anc = 0u;
        sm_causal_staged = 0u;
        if (sm_desc.mode == CTX_V6_GATH_SHARED_PLUS_STAGED &&
            sm_desc.d_stage_mla != nullptr && sm_desc.staged_mla_count > 0u) {
            if (sm_desc.d_ancestor_mask != nullptr) {
                uint32_t mask = (r_in_seq < sm_desc.row_count) ? sm_desc.d_ancestor_mask[r_in_seq] : 0u;
                uint32_t lim = (sm_desc.staged_mla_count < CTX_V6_MAX_TREE_M)
                                   ? sm_desc.staged_mla_count : CTX_V6_MAX_TREE_M;
                uint32_t c = 0u;
                for (uint32_t j = 0u; j < lim; j++) {
                    if ((mask >> j) & 1u) sm_anc[c++] = j;
                }
                sm_n_anc = c;
            } else {
                uint32_t lim = r_in_seq + 1u;
                if (lim > sm_desc.staged_mla_count) lim = sm_desc.staged_mla_count;
                sm_n_anc = lim;
                sm_causal_staged = 1u;
            }
        }
    }
    __syncthreads();

    uint32_t h0 = warp * 2u;
    uint32_t h1 = h0 + 1u;
    const bool live0 = Heads == KIMI_HEADS_TP6 || h0 < live_heads;
    const bool live1 = Heads == KIMI_HEADS_TP6 || h1 < live_heads;
    float q0_lat[16], q1_lat[16];
    float q0_pe[2],   q1_pe[2];
    const uint64_t head0 = uint64_t(row) * Heads + (live0 ? h0 : 0u);
    const uint64_t head1 = uint64_t(row) * Heads + (live1 ? h1 : 0u);
    const __nv_bfloat16* qn0 = q_abs + head0 * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qn1 = q_abs + head1 * KIMI_KV_LATENT + lane * 16u;
    const __nv_bfloat16* qr0 = q_pe  + head0 * KIMI_ROPE_DIM  + lane * 2u;
    const __nv_bfloat16* qr1 = q_pe  + head1 * KIMI_ROPE_DIM  + lane * 2u;

#pragma unroll
    for (int i = 0; i < 8; i++) {
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(qn0 + i * 2);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(qn1 + i * 2);
        q0_lat[2 * i] = __bfloat162float(a.x); q0_lat[2 * i + 1] = __bfloat162float(a.y);
        q1_lat[2 * i] = __bfloat162float(b.x); q1_lat[2 * i + 1] = __bfloat162float(b.y);
    }
    __nv_bfloat162 r0 = *reinterpret_cast<const __nv_bfloat162*>(qr0);
    __nv_bfloat162 r1 = *reinterpret_cast<const __nv_bfloat162*>(qr1);
    q0_pe[0] = __bfloat162float(r0.x); q0_pe[1] = __bfloat162float(r0.y);
    q1_pe[0] = __bfloat162float(r1.x); q1_pe[1] = __bfloat162float(r1.y);

    float acc0[16], acc1[16];
#pragma unroll
    for (int i = 0; i < 16; i++) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    uint32_t r_in_seq = sm_r_in_seq;
    uint32_t n_keys = 0u;
    if (r_in_seq < sm_desc.row_count) {
        if (sm_desc.mode == CTX_V6_GATH_SHARED_PLUS_STAGED) {
            uint32_t comm_n = (sm_desc.d_kv_base != nullptr) ? sm_desc.committed_kv_len : 0u;
            n_keys = comm_n + sm_n_anc;
        } else {
            uint32_t raw_cnt = sm_desc.d_topk_counts ? sm_desc.d_topk_counts[r_in_seq] : sm_desc.keep_k;
            n_keys = (raw_cnt < sm_desc.keep_k) ? raw_cnt : sm_desc.keep_k;
        }
    }

    uint32_t k_per = (n_keys + splits - 1u) / splits;
    uint32_t k0 = sp * k_per;
    uint32_t k1 = (k0 + k_per < n_keys) ? (k0 + k_per) : n_keys;

    if constexpr (Tiled) {
        // Same key order and skips as the loop below, 16 keys per barrier pair.
        auto resolve = [&](uint32_t ki) -> const __nv_bfloat16* {
            const __nv_bfloat16* kv = nullptr;
            if (sm_desc.mode == CTX_V6_GATH_SHARED_PLUS_STAGED) {
                uint32_t comm_n = (sm_desc.d_kv_base != nullptr) ? sm_desc.committed_kv_len : 0u;
                if (ki < comm_n) {
                    kv = sm_desc.d_kv_base + uint64_t(ki) * CTX_V6_MLA_DIM;
                } else {
                    uint32_t snode = sm_causal_staged ? (ki - comm_n) : sm_anc[ki - comm_n];
                    if (!sm_desc.d_stage_mla || snode >= sm_desc.staged_mla_count) return nullptr;
                    kv = sm_desc.d_stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
                }
            } else if (sm_desc.mode == CTX_V6_GATH_PER_ROW) {
                if (!sm_desc.d_kv_base) return nullptr;
                kv = sm_desc.d_kv_base + (uint64_t(r_in_seq) * sm_desc.keep_k + ki) * CTX_V6_MLA_DIM;
            } else {
                if (!sm_desc.d_topk_slots) return nullptr;
                uint32_t slot = sm_desc.d_topk_slots[uint64_t(r_in_seq) * sm_desc.keep_k + ki];
                if (slot == CTX_V6_INVALID_SLOT) return nullptr;
                if (slot & CTX_V6_STAGED_BIT) {
                    uint32_t snode = slot & 0x7FFFFFFFu;
                    if (!sm_desc.d_stage_mla || snode >= sm_desc.staged_mla_count) return nullptr;
                    kv = sm_desc.d_stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
                } else {
                    if (!sm_desc.d_kv_base || slot >= sm_desc.committed_kv_len) return nullptr;
                    kv = sm_desc.d_kv_base + uint64_t(slot) * CTX_V6_MLA_DIM;
                }
            }
            return kv;
        };
        __shared__ mla_key_tiles::Smem sm_tiles;
        mla_key_tiles::attend<true, Heads * 16u>(sm_tiles, k0, k1, resolve, SCALE, q0_lat, q1_lat, q0_pe, q1_pe,
                                                acc0, acc1, m0, l0, m1, l1);
    }
    for (uint32_t ki = k0; !Tiled && ki < k1; ki++) {
        const __nv_bfloat16* kv = nullptr;
        if (sm_desc.mode == CTX_V6_GATH_SHARED_PLUS_STAGED) {
            uint32_t comm_n = (sm_desc.d_kv_base != nullptr) ? sm_desc.committed_kv_len : 0u;
            if (ki < comm_n) {
                kv = sm_desc.d_kv_base + uint64_t(ki) * CTX_V6_MLA_DIM;
            } else {
                uint32_t snode = sm_causal_staged ? (ki - comm_n) : sm_anc[ki - comm_n];
                if (!sm_desc.d_stage_mla || snode >= sm_desc.staged_mla_count) continue;
                kv = sm_desc.d_stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
            }
        } else if (sm_desc.mode == CTX_V6_GATH_PER_ROW) {
            if (!sm_desc.d_kv_base) continue;
            kv = sm_desc.d_kv_base + (uint64_t(r_in_seq) * sm_desc.keep_k + ki) * CTX_V6_MLA_DIM;
        } else {
            if (!sm_desc.d_topk_slots) continue;
            uint32_t slot = sm_desc.d_topk_slots[uint64_t(r_in_seq) * sm_desc.keep_k + ki];
            if (slot == CTX_V6_INVALID_SLOT) continue;
            if (slot & CTX_V6_STAGED_BIT) {
                uint32_t snode = slot & 0x7FFFFFFFu;
                if (!sm_desc.d_stage_mla || snode >= sm_desc.staged_mla_count) continue;
                kv = sm_desc.d_stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
            } else {
                if (!sm_desc.d_kv_base || slot >= sm_desc.committed_kv_len) continue;
                kv = sm_desc.d_kv_base + uint64_t(slot) * CTX_V6_MLA_DIM;
            }
        }

        if (Heads == KIMI_HEADS_TP6 || tid < KIMI_KV_LATENT / 2u) {
            __nv_bfloat162 lv = *reinterpret_cast<const __nv_bfloat162*>(kv + tid * 2u);
            sm_k_lat[Lat::store_idx(tid)]      = __bfloat162float(lv.x);
            sm_k_lat[Lat::store_idx(tid) + 1u] = __bfloat162float(lv.y);
        }
        if (tid < 32u) {
            __nv_bfloat162 rv = *reinterpret_cast<const __nv_bfloat162*>(kv + KIMI_KV_LATENT + tid * 2u);
            sm_k_pe[tid * 2u]      = __bfloat162float(rv.x);
            sm_k_pe[tid * 2u + 1u] = __bfloat162float(rv.y);
        }
        __syncthreads();

        float d0 = fmaf(q0_pe[0], sm_k_pe[lane * 2u], q0_pe[1] * sm_k_pe[lane * 2u + 1u]);
        float d1 = fmaf(q1_pe[0], sm_k_pe[lane * 2u], q1_pe[1] * sm_k_pe[lane * 2u + 1u]);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            float kv_i = sm_k_lat[lane * Lat::PITCH + i];
            d0 = fmaf(q0_lat[i], kv_i, d0);
            d1 = fmaf(q1_lat[i], kv_i, d1);
        }
        d0 = warp_sum_f32(d0) * SCALE;
        d1 = warp_sum_f32(d1) * SCALE;

        float nm0 = fmaxf(m0, d0);
        float a0  = (l0 > 0.0f) ? expf(m0 - nm0) : 0.0f;
        float p0  = expf(d0 - nm0);
        float nm1 = fmaxf(m1, d1);
        float a1  = (l1 > 0.0f) ? expf(m1 - nm1) : 0.0f;
        float p1  = expf(d1 - nm1);

#pragma unroll
        for (int i = 0; i < 16; i++) {
            float kv_i = sm_k_lat[lane * Lat::PITCH + i];
            acc0[i] = fmaf(p0, kv_i, acc0[i] * a0);
            acc1[i] = fmaf(p1, kv_i, acc1[i] * a1);
        }
        l0 = fmaf(l0, a0, p0); m0 = nm0;
        l1 = fmaf(l1, a1, p1); m1 = nm1;
        __syncthreads();
    }

    if (splits == 1u) {
        if (sp == 0u) {
            float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            __nv_bfloat16* dst0 = out_latent + (uint64_t(row) * Heads + h0) * KIMI_KV_LATENT + lane * 16u;
            __nv_bfloat16* dst1 = out_latent + (uint64_t(row) * Heads + h1) * KIMI_KV_LATENT + lane * 16u;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                *reinterpret_cast<uint32_t*>(dst0 + i * 2) = live0
                    ? f32x2_to_bf16x2(acc0[2 * i] * inv0, acc0[2 * i + 1] * inv0) : 0u;
                *reinterpret_cast<uint32_t*>(dst1 + i * 2) = live1
                    ? f32x2_to_bf16x2(acc1[2 * i] * inv1, acc1[2 * i + 1] * inv1) : 0u;
            }
        }
    } else {
        float* pa0 = partial_acc + (((uint64_t(row) * splits + sp) * Heads + h0) * KIMI_KV_LATENT) + lane * 16u;
        float* pa1 = partial_acc + (((uint64_t(row) * splits + sp) * Heads + h1) * KIMI_KV_LATENT) + lane * 16u;
#pragma unroll
        for (int i = 0; i < 16; i++) { pa0[i] = live0 ? acc0[i] : 0.0f; pa1[i] = live1 ? acc1[i] : 0.0f; }
        if (lane == 0u) {
            uint64_t ml0 = ((uint64_t(row) * splits + sp) * Heads + h0) * 2u;
            uint64_t ml1 = ((uint64_t(row) * splits + sp) * Heads + h1) * 2u;
            partial_ml[ml0] = live0 ? m0 : -INFINITY; partial_ml[ml0 + 1u] = live0 ? l0 : 0.0f;
            partial_ml[ml1] = live1 ? m1 : -INFINITY; partial_ml[ml1 + 1u] = live1 ? l1 : 0.0f;
        }
    }
}

#if KIMI_TURBO_MLA_TC || defined(KIMI_MLA_TC_AB_TEST)
// ============================================================================
// 11. --turbo Tensor-Core (BF16 m16n8k16) Variants of All 5 MLA Kernels
//     Compiled out completely when KIMI_TURBO_MLA_TC == 0 (identical ptxas).
// ============================================================================
__global__ __launch_bounds__(256, 2)
void mla_tree_paged_splitk_tc_kernel(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ q_pe,
    const __nv_bfloat16* __restrict__ mla_pages,
    uint64_t kv_page_stride_elems,
    const uint32_t* __restrict__ page_table,
    uint32_t max_logical_pages,
    const __nv_bfloat16* __restrict__ stage_mla,
    uint32_t staged_mla_count,
    uint32_t committed_kv_len,
    const uint32_t* __restrict__ ancestor_mask,
    const uint32_t* __restrict__ topk_slots,
    const uint32_t* __restrict__ topk_counts,
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* __restrict__ out_latent,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_ml)
{
    uint32_t row    = blockIdx.y;
    uint32_t sp     = blockIdx.x;
    uint32_t splits = gridDim.x;
    if (row >= M) return;

    constexpr float SCALE = 0.07216878364870323f;
    __shared__ mla_tc::Smem sm_tc;
    __shared__ uint32_t sm_anc[CTX_V6_MAX_TREE_M];
    __shared__ uint32_t sm_n_anc;

    if (topk_slots == nullptr && threadIdx.x == 0u) {
        uint32_t mask = ancestor_mask ? ancestor_mask[row] : ((2u << row) - 1u);
        uint32_t lim  = (M < staged_mla_count) ? M : staged_mla_count;
        if (lim > CTX_V6_MAX_TREE_M) lim = CTX_V6_MAX_TREE_M;
        uint32_t c = 0u;
        for (uint32_t j = 0u; j < lim; j++) {
            if ((mask >> j) & 1u) sm_anc[c++] = j;
        }
        sm_n_anc = c;
    }
    __syncthreads();

    uint32_t q_frag[5][4];
    mla_tc::load_q_frags(q_frag,
                         q_abs + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_KV_LATENT,
                         q_pe  + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_ROPE_DIM);

    float acc[8][4] = {};
    float m = -INFINITY, l = 0.0f;

    uint32_t raw_cnt = topk_counts ? topk_counts[row] : keep_k;
    uint32_t n_keys  = topk_slots
        ? ((raw_cnt < keep_k) ? raw_cnt : keep_k)
        : (committed_kv_len + sm_n_anc);
    uint32_t k_per = (n_keys + splits - 1u) / splits;
    uint32_t k0    = sp * k_per;
    uint32_t k1    = (k0 + k_per < n_keys) ? (k0 + k_per) : n_keys;

    auto resolve = [&](uint32_t ki) -> const __nv_bfloat16* {
        if (topk_slots != nullptr) {
            uint32_t slot = topk_slots[uint64_t(row) * keep_k + ki];
            if (slot == CTX_V6_INVALID_SLOT) return nullptr;
            if (slot & CTX_V6_STAGED_BIT) {
                uint32_t snode = slot & 0x7FFFFFFFu;
                if (!stage_mla || snode >= staged_mla_count || snode >= CTX_V6_MAX_TREE_M) return nullptr;
                return stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
            }
            if (slot >= committed_kv_len) return nullptr;
            uint32_t lp = slot >> CTX_V6_PAGE_SHIFT;
            if (lp >= max_logical_pages) return nullptr;
            uint32_t phys = page_table[lp];
            if (phys == CTX_V6_INVALID_SLOT) return nullptr;
            uint32_t off = slot & CTX_V6_PAGE_MASK;
            return mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
        }
        if (ki < committed_kv_len) {
            uint32_t lp = ki >> CTX_V6_PAGE_SHIFT;
            if (lp >= max_logical_pages) return nullptr;
            uint32_t phys = page_table[lp];
            if (phys == CTX_V6_INVALID_SLOT) return nullptr;
            uint32_t off = ki & CTX_V6_PAGE_MASK;
            return mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
        }
        uint32_t snode = sm_anc[ki - committed_kv_len];
        if (!stage_mla || snode >= staged_mla_count || snode >= CTX_V6_MAX_TREE_M) return nullptr;
        return stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
    };

    mla_tc::attend<true>(sm_tc, k0, k1, resolve, SCALE, q_frag, acc, m, l);

    const bool normalize = (splits == 1u);
    if (normalize && sp != 0u) return;
    mla_tc::store_output(
        sm_tc, acc, m, l, normalize,
        out_latent  ? (out_latent  + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_KV_LATENT) : nullptr,
        partial_acc ? (partial_acc + (uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 * KIMI_KV_LATENT) : nullptr,
        partial_ml  ? (partial_ml  + (uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 * 2u) : nullptr);
}

__global__ __launch_bounds__(256, 2)
void mla_gathered_splitk_tc_kernel(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ q_pe,
    const __nv_bfloat16* __restrict__ gathered_kv,
    const uint32_t* __restrict__ counts,
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* __restrict__ out_latent,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_ml)
{
    uint32_t row    = blockIdx.y;
    uint32_t sp     = blockIdx.x;
    uint32_t splits = gridDim.x;
    if (row >= M) return;

    constexpr float SCALE = 0.07216878364870323f;
    __shared__ mla_tc::Smem sm_tc;

    uint32_t q_frag[5][4];
    mla_tc::load_q_frags(q_frag,
                         q_abs + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_KV_LATENT,
                         q_pe  + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_ROPE_DIM);

    float acc[8][4] = {};
    float m = -FLT_MAX, l = 0.0f;

    uint32_t raw_cnt = counts ? counts[row] : keep_k;
    uint32_t n_keys  = (raw_cnt < keep_k) ? raw_cnt : keep_k;
    uint32_t k_per   = (n_keys + splits - 1u) / splits;
    uint32_t k0      = sp * k_per;
    uint32_t k1      = (k0 + k_per < n_keys) ? (k0 + k_per) : n_keys;

    const __nv_bfloat16* row_kv = gathered_kv + uint64_t(row) * keep_k * CTX_V6_MLA_DIM;
    auto resolve = [&](uint32_t ki) -> const __nv_bfloat16* {
        return row_kv + uint64_t(ki) * CTX_V6_MLA_DIM;
    };

    mla_tc::attend<true>(sm_tc, k0, k1, resolve, SCALE, q_frag, acc, m, l);

    const bool normalize = (splits == 1u);
    if (normalize && sp != 0u) return;
    mla_tc::store_output(
        sm_tc, acc, m, l, normalize,
        out_latent  ? (out_latent  + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_KV_LATENT) : nullptr,
        partial_acc ? (partial_acc + (uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 * KIMI_KV_LATENT) : nullptr,
        partial_ml  ? (partial_ml  + (uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 * 2u) : nullptr);
}

__global__ __launch_bounds__(256, 2)
void mla_tree_paged_local_partial_splitk_tc_kernel(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ q_pe,
    const __nv_bfloat16* __restrict__ mla_pages,
    uint64_t kv_page_stride_elems,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ owned_pages,
    uint32_t num_owned_active_pages,
    uint32_t max_logical_pages,
    const __nv_bfloat16* __restrict__ stage_mla,
    uint32_t staged_mla_count,
    uint32_t committed_kv_len,
    uint32_t include_staged,
    const uint32_t* __restrict__ ancestor_mask,
    const uint32_t* __restrict__ topk_slots,
    const uint32_t* __restrict__ topk_counts,
    uint32_t keep_k,
    uint32_t M,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_ml)
{
    uint32_t row    = blockIdx.y;
    uint32_t sp     = blockIdx.x;
    uint32_t splits = gridDim.x;
    if (row >= M) return;

    constexpr float SCALE = 0.07216878364870323f;
    __shared__ mla_tc::Smem sm_tc;
    __shared__ uint32_t sm_anc[CTX_V6_MAX_TREE_M];
    __shared__ uint32_t sm_n_anc;

    if (topk_slots == nullptr && threadIdx.x == 0u) {
        if (include_staged && stage_mla != nullptr && staged_mla_count > 0u) {
            uint32_t mask = ancestor_mask ? ancestor_mask[row] : ((2u << row) - 1u);
            uint32_t lim  = (M < staged_mla_count) ? M : staged_mla_count;
            if (lim > CTX_V6_MAX_TREE_M) lim = CTX_V6_MAX_TREE_M;
            uint32_t c = 0u;
            for (uint32_t j = 0u; j < lim; j++) {
                if ((mask >> j) & 1u) sm_anc[c++] = j;
            }
            sm_n_anc = c;
        } else {
            sm_n_anc = 0u;
        }
    }
    __syncthreads();

    uint32_t q_frag[5][4];
    mla_tc::load_q_frags(q_frag,
                         q_abs + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_KV_LATENT,
                         q_pe  + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_ROPE_DIM);

    float acc[8][4] = {};
    float m = -INFINITY, l = 0.0f;

    uint32_t local_comm_slots = (owned_pages != nullptr)
                                    ? (num_owned_active_pages << CTX_V6_PAGE_SHIFT)
                                    : 0u;
    uint32_t raw_cnt     = topk_counts ? topk_counts[row] : keep_k;
    uint32_t clamped_cnt = (raw_cnt < keep_k) ? raw_cnt : keep_k;
    uint32_t n_keys      = topk_slots ? clamped_cnt : (local_comm_slots + sm_n_anc);
    uint32_t k_per       = (n_keys + splits - 1u) / splits;
    uint32_t k0          = sp * k_per;
    uint32_t k1          = (k0 + k_per < n_keys) ? (k0 + k_per) : n_keys;

    auto resolve = [&](uint32_t ki) -> const __nv_bfloat16* {
        if (topk_slots != nullptr) {
            uint32_t slot = topk_slots[uint64_t(row) * keep_k + ki];
            if (slot == CTX_V6_INVALID_SLOT) return nullptr;
            if (slot & CTX_V6_STAGED_BIT) {
                if (!include_staged || !stage_mla) return nullptr;
                uint32_t snode = slot & 0x7FFFFFFFu;
                if (snode >= staged_mla_count || snode >= CTX_V6_MAX_TREE_M) return nullptr;
                return stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
            }
            if (slot >= committed_kv_len) return nullptr;
            uint32_t lp = slot >> CTX_V6_PAGE_SHIFT;
            if (lp >= max_logical_pages) return nullptr;
            uint32_t phys = page_table[lp];
            if (phys == CTX_V6_INVALID_SLOT) return nullptr;
            uint32_t off = slot & CTX_V6_PAGE_MASK;
            return mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
        }
        if (ki < local_comm_slots) {
            uint32_t oidx = ki >> CTX_V6_PAGE_SHIFT;
            uint32_t off  = ki & CTX_V6_PAGE_MASK;
            uint32_t lp   = owned_pages[oidx];
            if (lp >= max_logical_pages) return nullptr;
            uint32_t logical_pos = (lp << CTX_V6_PAGE_SHIFT) | off;
            if (logical_pos >= committed_kv_len) return nullptr;
            uint32_t phys = page_table[lp];
            if (phys == CTX_V6_INVALID_SLOT) return nullptr;
            return mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
        }
        uint32_t snode = sm_anc[ki - local_comm_slots];
        if (!stage_mla || snode >= staged_mla_count || snode >= CTX_V6_MAX_TREE_M) return nullptr;
        return stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
    };

    mla_tc::attend<true>(sm_tc, k0, k1, resolve, SCALE, q_frag, acc, m, l);

    mla_tc::store_output(
        sm_tc, acc, m, l, false, nullptr,
        partial_acc + (uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 * KIMI_KV_LATENT,
        partial_ml  + (uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 * 2u);
}

__global__ __launch_bounds__(256, 2)
void mla_tree_paged_batched_splitk_tc_kernel(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ q_pe,
    const __nv_bfloat16* __restrict__ mla_pages,
    uint64_t kv_page_stride_elems,
    const CtxV6BatchSeqMlaDesc* __restrict__ seq_descs,
    const uint32_t* __restrict__ row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t row_offset,
    __nv_bfloat16* __restrict__ out_latent,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_ml)
{
    uint32_t l_row  = blockIdx.y;
    uint32_t row    = row_offset + l_row;
    uint32_t sp     = blockIdx.x;
    uint32_t splits = gridDim.x;
    if (row >= total_rows) return;

    constexpr float SCALE = 0.07216878364870323f;
    __shared__ mla_tc::Smem sm_tc;
    __shared__ CtxV6BatchSeqMlaDesc sm_desc;
    __shared__ uint32_t sm_anc[CTX_V6_MAX_TREE_M];
    __shared__ uint32_t sm_n_anc;
    __shared__ uint32_t sm_causal_staged;
    __shared__ uint32_t sm_r_in_seq;

    if (threadIdx.x == 0u) {
        uint32_t si = row_seq_map[row];
        if (si < num_seqs) {
            sm_desc = seq_descs[si];
        } else {
            sm_desc = CtxV6BatchSeqMlaDesc{};
        }
        uint32_t r_in_seq = (row >= sm_desc.row_start) ? (row - sm_desc.row_start) : 0u;
        sm_r_in_seq = r_in_seq;
        sm_n_anc = 0u;
        sm_causal_staged = 0u;
        if (sm_desc.d_topk_slots == nullptr && sm_desc.include_staged &&
            sm_desc.d_stage_mla != nullptr && sm_desc.staged_mla_count > 0u) {
            if (sm_desc.d_ancestor_mask != nullptr) {
                uint32_t mask = (r_in_seq < sm_desc.row_count) ? sm_desc.d_ancestor_mask[r_in_seq] : 0u;
                uint32_t lim  = (sm_desc.staged_mla_count < CTX_V6_MAX_TREE_M)
                                    ? sm_desc.staged_mla_count : CTX_V6_MAX_TREE_M;
                uint32_t c = 0u;
                for (uint32_t j = 0u; j < lim; j++) {
                    if ((mask >> j) & 1u) sm_anc[c++] = j;
                }
                sm_n_anc = c;
            } else {
                uint32_t lim = r_in_seq + 1u;
                if (lim > sm_desc.staged_mla_count) lim = sm_desc.staged_mla_count;
                sm_n_anc = lim;
                sm_causal_staged = 1u;
            }
        }
    }
    __syncthreads();

    uint32_t q_frag[5][4];
    mla_tc::load_q_frags(q_frag,
                         q_abs + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_KV_LATENT,
                         q_pe  + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_ROPE_DIM);

    float acc[8][4] = {};
    float m = -INFINITY, l = 0.0f;

    uint32_t r_in_seq         = sm_r_in_seq;
    uint32_t local_comm_slots = sm_desc.committed_kv_len;
    if (sm_desc.d_owned_logical_pages != nullptr) {
        if (sm_desc.committed_kv_len == 0u || sm_desc.num_owned_pages == 0u) {
            local_comm_slots = 0u;
        } else {
            local_comm_slots    = (sm_desc.num_owned_pages << CTX_V6_PAGE_SHIFT);
            uint32_t tail_valid = sm_desc.committed_kv_len & CTX_V6_PAGE_MASK;
            uint32_t last_lp    = (sm_desc.committed_kv_len - 1u) >> CTX_V6_PAGE_SHIFT;
            if (tail_valid != 0u &&
                sm_desc.d_owned_logical_pages[sm_desc.num_owned_pages - 1u] == last_lp) {
                local_comm_slots -= (CTX_V6_PAGE_TOKENS - tail_valid);
            }
        }
    }

    uint32_t n_keys = 0u;
    if (r_in_seq < sm_desc.row_count) {
        if (sm_desc.d_topk_slots != nullptr) {
            uint32_t raw_cnt = sm_desc.d_topk_counts ? sm_desc.d_topk_counts[r_in_seq] : sm_desc.keep_k;
            n_keys = (raw_cnt < sm_desc.keep_k) ? raw_cnt : sm_desc.keep_k;
        } else {
            n_keys = local_comm_slots + sm_n_anc;
        }
    }

    uint32_t k_per = (n_keys + splits - 1u) / splits;
    uint32_t k0    = sp * k_per;
    uint32_t k1    = (k0 + k_per < n_keys) ? (k0 + k_per) : n_keys;

    auto resolve = [&](uint32_t ki) -> const __nv_bfloat16* {
        if (sm_desc.d_topk_slots != nullptr) {
            uint32_t slot = sm_desc.d_topk_slots[uint64_t(r_in_seq) * sm_desc.keep_k + ki];
            if (slot == CTX_V6_INVALID_SLOT) return nullptr;
            if (slot & CTX_V6_STAGED_BIT) {
                if (!sm_desc.include_staged || !sm_desc.d_stage_mla) return nullptr;
                uint32_t snode = slot & 0x7FFFFFFFu;
                if (snode >= sm_desc.staged_mla_count) return nullptr;
                return sm_desc.d_stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
            }
            if (!mla_pages || !sm_desc.d_local_page_table || slot >= sm_desc.committed_kv_len) return nullptr;
            uint32_t lp = slot >> CTX_V6_PAGE_SHIFT;
            if (lp >= sm_desc.max_logical_pages) return nullptr;
            uint32_t phys = sm_desc.d_local_page_table[lp];
            if (phys == CTX_V6_INVALID_SLOT) return nullptr;
            uint32_t off = slot & CTX_V6_PAGE_MASK;
            return mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
        }
        if (ki < local_comm_slots) {
            if (!mla_pages || !sm_desc.d_local_page_table) return nullptr;
            uint32_t oidx = ki >> CTX_V6_PAGE_SHIFT;
            uint32_t off  = ki & CTX_V6_PAGE_MASK;
            uint32_t lp   = (sm_desc.d_owned_logical_pages != nullptr)
                                ? sm_desc.d_owned_logical_pages[oidx]
                                : oidx;
            if (lp >= sm_desc.max_logical_pages) return nullptr;
            uint32_t logical_pos = (lp << CTX_V6_PAGE_SHIFT) | off;
            if (logical_pos >= sm_desc.committed_kv_len) return nullptr;
            uint32_t phys = sm_desc.d_local_page_table[lp];
            if (phys == CTX_V6_INVALID_SLOT) return nullptr;
            return mla_pages + uint64_t(phys) * kv_page_stride_elems + uint64_t(off) * CTX_V6_MLA_DIM;
        }
        uint32_t snode = sm_causal_staged ? (ki - local_comm_slots) : sm_anc[ki - local_comm_slots];
        if (!sm_desc.d_stage_mla || snode >= sm_desc.staged_mla_count) return nullptr;
        return sm_desc.d_stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
    };

    mla_tc::attend<true>(sm_tc, k0, k1, resolve, SCALE, q_frag, acc, m, l);

    const bool normalize = (splits == 1u && out_latent != nullptr);
    if (normalize && sp != 0u) return;
    mla_tc::store_output(
        sm_tc, acc, m, l, normalize,
        out_latent  ? (out_latent  + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_KV_LATENT) : nullptr,
        partial_acc ? (partial_acc + (uint64_t(l_row) * splits + sp) * KIMI_HEADS_TP6 * KIMI_KV_LATENT) : nullptr,
        partial_ml  ? (partial_ml  + (uint64_t(l_row) * splits + sp) * KIMI_HEADS_TP6 * 2u) : nullptr);
}

__global__ __launch_bounds__(256, 2)
void mla_gathered_batched_splitk_tc_kernel(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ q_pe,
    const CtxV6BatchGatheredSeqDesc* __restrict__ seq_descs,
    const uint32_t* __restrict__ row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    __nv_bfloat16* __restrict__ out_latent,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_ml)
{
    uint32_t row    = blockIdx.y;
    uint32_t sp     = blockIdx.x;
    uint32_t splits = gridDim.x;
    if (row >= total_rows) return;

    constexpr float SCALE = 0.07216878364870323f;
    __shared__ mla_tc::Smem sm_tc;
    __shared__ CtxV6BatchGatheredSeqDesc sm_desc;
    __shared__ uint32_t sm_anc[CTX_V6_MAX_TREE_M];
    __shared__ uint32_t sm_n_anc;
    __shared__ uint32_t sm_causal_staged;
    __shared__ uint32_t sm_r_in_seq;

    if (threadIdx.x == 0u) {
        uint32_t si = row_seq_map[row];
        if (si < num_seqs) {
            sm_desc = seq_descs[si];
        } else {
            sm_desc = CtxV6BatchGatheredSeqDesc{};
        }
        uint32_t r_in_seq = (row >= sm_desc.row_start) ? (row - sm_desc.row_start) : 0u;
        sm_r_in_seq = r_in_seq;
        sm_n_anc = 0u;
        sm_causal_staged = 0u;
        if (sm_desc.mode == CTX_V6_GATH_SHARED_PLUS_STAGED &&
            sm_desc.d_stage_mla != nullptr && sm_desc.staged_mla_count > 0u) {
            if (sm_desc.d_ancestor_mask != nullptr) {
                uint32_t mask = (r_in_seq < sm_desc.row_count) ? sm_desc.d_ancestor_mask[r_in_seq] : 0u;
                uint32_t lim  = (sm_desc.staged_mla_count < CTX_V6_MAX_TREE_M)
                                    ? sm_desc.staged_mla_count : CTX_V6_MAX_TREE_M;
                uint32_t c = 0u;
                for (uint32_t j = 0u; j < lim; j++) {
                    if ((mask >> j) & 1u) sm_anc[c++] = j;
                }
                sm_n_anc = c;
            } else {
                uint32_t lim = r_in_seq + 1u;
                if (lim > sm_desc.staged_mla_count) lim = sm_desc.staged_mla_count;
                sm_n_anc = lim;
                sm_causal_staged = 1u;
            }
        }
    }
    __syncthreads();

    uint32_t q_frag[5][4];
    mla_tc::load_q_frags(q_frag,
                         q_abs + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_KV_LATENT,
                         q_pe  + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_ROPE_DIM);

    float acc[8][4] = {};
    float m = -INFINITY, l = 0.0f;

    uint32_t r_in_seq = sm_r_in_seq;
    uint32_t n_keys   = 0u;
    if (r_in_seq < sm_desc.row_count) {
        if (sm_desc.mode == CTX_V6_GATH_SHARED_PLUS_STAGED) {
            uint32_t comm_n = (sm_desc.d_kv_base != nullptr) ? sm_desc.committed_kv_len : 0u;
            n_keys = comm_n + sm_n_anc;
        } else {
            uint32_t raw_cnt = sm_desc.d_topk_counts ? sm_desc.d_topk_counts[r_in_seq] : sm_desc.keep_k;
            n_keys = (raw_cnt < sm_desc.keep_k) ? raw_cnt : sm_desc.keep_k;
        }
    }

    uint32_t k_per = (n_keys + splits - 1u) / splits;
    uint32_t k0    = sp * k_per;
    uint32_t k1    = (k0 + k_per < n_keys) ? (k0 + k_per) : n_keys;

    auto resolve = [&](uint32_t ki) -> const __nv_bfloat16* {
        if (sm_desc.mode == CTX_V6_GATH_SHARED_PLUS_STAGED) {
            uint32_t comm_n = (sm_desc.d_kv_base != nullptr) ? sm_desc.committed_kv_len : 0u;
            if (ki < comm_n) {
                return sm_desc.d_kv_base + uint64_t(ki) * CTX_V6_MLA_DIM;
            }
            uint32_t snode = sm_causal_staged ? (ki - comm_n) : sm_anc[ki - comm_n];
            if (!sm_desc.d_stage_mla || snode >= sm_desc.staged_mla_count) return nullptr;
            return sm_desc.d_stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
        }
        if (sm_desc.mode == CTX_V6_GATH_PER_ROW) {
            if (!sm_desc.d_kv_base) return nullptr;
            return sm_desc.d_kv_base + (uint64_t(r_in_seq) * sm_desc.keep_k + ki) * CTX_V6_MLA_DIM;
        }
        if (!sm_desc.d_topk_slots) return nullptr;
        uint32_t slot = sm_desc.d_topk_slots[uint64_t(r_in_seq) * sm_desc.keep_k + ki];
        if (slot == CTX_V6_INVALID_SLOT) return nullptr;
        if (slot & CTX_V6_STAGED_BIT) {
            uint32_t snode = slot & 0x7FFFFFFFu;
            if (!sm_desc.d_stage_mla || snode >= sm_desc.staged_mla_count) return nullptr;
            return sm_desc.d_stage_mla + uint64_t(snode) * CTX_V6_MLA_DIM;
        }
        if (!sm_desc.d_kv_base || slot >= sm_desc.committed_kv_len) return nullptr;
        return sm_desc.d_kv_base + uint64_t(slot) * CTX_V6_MLA_DIM;
    };

    mla_tc::attend<true>(sm_tc, k0, k1, resolve, SCALE, q_frag, acc, m, l);

    const bool normalize = (splits == 1u);
    if (normalize && sp != 0u) return;
    mla_tc::store_output(
        sm_tc, acc, m, l, normalize,
        out_latent  ? (out_latent  + uint64_t(row) * KIMI_HEADS_TP6 * KIMI_KV_LATENT) : nullptr,
        partial_acc ? (partial_acc + (uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 * KIMI_KV_LATENT) : nullptr,
        partial_ml  ? (partial_ml  + (uint64_t(row) * splits + sp) * KIMI_HEADS_TP6 * 2u) : nullptr);
}
#endif  // KIMI_TURBO_MLA_TC || KIMI_MLA_TC_AB_TEST

template <uint32_t Heads>
KimiFastStatus attend_gathered_batched(
    CtxV6DescKeyAlignment alignment, const CtxV6BatchGatheredSeqDesc* d_seq_descs,
    const uint32_t* d_row_seq_map, uint32_t num_seqs, uint32_t total_rows, uint32_t live_heads,
    CtxV6MlaScratch* scratch, const __nv_bfloat16* d_q_abs, const __nv_bfloat16* d_q_pe,
    __nv_bfloat16* d_out_latent, cudaStream_t stream)
{
    if (!d_seq_descs || !d_row_seq_map || !d_q_abs || !d_q_pe || !d_out_latent ||
        num_seqs == 0u || total_rows == 0u || live_heads == 0u || live_heads > Heads) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    const uint32_t splits = (scratch && scratch->max_m >= total_rows) ? 8u : 1u;
    const dim3 grid(splits, total_rows);
    const auto kernel = KIMI_MLA_TILED && alignment == CTX_V6_DESC_KEYS_ALIGNED16
        ? mla_gathered_batched_splitk_kernel<KIMI_MLA_LAT_PAD, KIMI_MLA_TILED, Heads>
        : mla_gathered_batched_splitk_kernel<KIMI_MLA_LAT_PAD, false, Heads>;
    kernel<<<grid, Heads * 16u, 0, stream>>>(
        d_q_abs, d_q_pe, d_seq_descs, d_row_seq_map, num_seqs, total_rows, d_out_latent,
        scratch ? scratch->d_partial_acc : nullptr, scratch ? scratch->d_partial_ml : nullptr,
        live_heads);
    if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;

    if (splits > 1u) {
        mla_splitk_merge_kernel<Heads><<<dim3(Heads, total_rows), 256, 0, stream>>>(
            scratch->d_partial_acc, scratch->d_partial_ml, splits, total_rows, d_out_latent);
        if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    }
    return KIMI_FAST_OK;
}

KimiFastStatus init_mla_scratch(uint32_t max_m, uint32_t heads, CtxV6MlaScratch* out_s) {
    if (!out_s || max_m == 0u || max_m > CTX_V6_MAX_M) return KIMI_FAST_ERR_INVALID_ARG;
    std::memset(out_s, 0, sizeof(*out_s));
    out_s->max_m = max_m;
    const size_t acc_n = size_t(max_m) * CTX_V6_MAX_SPLITS * heads * KIMI_KV_LATENT;
    const size_t ml_n  = size_t(max_m) * CTX_V6_MAX_SPLITS * heads * 2u;
    if (cudaMalloc(&out_s->d_partial_acc, acc_n * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&out_s->d_partial_ml, ml_n * sizeof(float)) != cudaSuccess) {
        ctx_v6_mla_scratch_free(out_s);
        return KIMI_FAST_ERR_OOM;
    }
    return KIMI_FAST_OK;
}

}  // namespace

// ============================================================================
// Public C API Implementations (Tree-Causal Paged MLA & Accepted-Path Commit)
// ============================================================================
extern "C" {

KimiFastStatus ctx_v6_mla_scratch_init(uint32_t max_m, CtxV6MlaScratch* out_s) {
    return init_mla_scratch(max_m, KIMI_HEADS_TP6, out_s);
}

void ctx_v6_mla_scratch_free(CtxV6MlaScratch* s) {
    if (!s) return;
    if (s->d_partial_acc) { cudaFree(s->d_partial_acc); s->d_partial_acc = nullptr; }
    if (s->d_partial_ml)  { cudaFree(s->d_partial_ml);  s->d_partial_ml  = nullptr; }
}

KimiFastStatus ctx_v6_mla_scratch_init_tp5(uint32_t max_m, CtxV6MlaScratchTp5* scratch) {
    return init_mla_scratch(max_m, kTp5Heads, scratch ? &scratch->storage : nullptr);
}

void ctx_v6_mla_scratch_free_tp5(CtxV6MlaScratchTp5* scratch) {
    if (!scratch) return;
    ctx_v6_mla_scratch_free(&scratch->storage);
    scratch->storage.max_m = 0u;
}

KimiFastStatus ctx_v6_mla_stage_kv(
    CtxV6LayerPool* pool,
    const __nv_bfloat16* d_kv_a_out,
    const __nv_bfloat16* d_kv_norm_w,
    uint32_t M,
    cudaStream_t stream)
{
    if (!pool || !d_kv_a_out || !d_kv_norm_w || M == 0u || M > CTX_V6_MAX_TREE_M) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    mla_stage_kv_kernel<<<M, 256, 0, stream>>>(d_kv_a_out, d_kv_norm_w, pool->d_stage_mla, M);
    if (cudaGetLastError() != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }
    pool->staged_mla_count = M;
    pool->staged_count = (pool->staged_dsa_count < M) ? pool->staged_dsa_count : M;
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_mla_ingest_committed(
    CtxV6LayerPool* pool,
    const __nv_bfloat16* d_kv_normed,
    uint32_t start_pos,
    uint32_t num_tokens,
    cudaStream_t stream)
{
    if (!pool || !d_kv_normed) return KIMI_FAST_ERR_INVALID_ARG;
    if (num_tokens == 0u) return KIMI_FAST_OK;
    if (start_pos > pool->cfg.max_context || num_tokens > pool->cfg.max_context - start_pos) {
        return KIMI_FAST_ERR_OOM;  // Explicit bounds check — never clamp!
    }
    mla_ingest_committed_kernel<<<num_tokens, 256, 0, stream>>>(
        d_kv_normed, start_pos, num_tokens, pool->d_page_table,
        pool->max_logical_pages, pool->d_mla_pages);
    if (cudaGetLastError() != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }
    if (start_pos + num_tokens > pool->committed_kv_len) {
        pool->committed_kv_len = start_pos + num_tokens;
    }
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_tree_mla_attend(
    const CtxV6LayerPool* pool,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    const uint32_t* d_ancestor_mask,
    const uint32_t* d_topk_slots,
    const uint32_t* d_topk_counts,
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* d_out_latent,
    cudaStream_t stream)
{
    if (!pool || !d_q_abs || !d_q_pe || !d_out_latent || M == 0u || M > CTX_V6_MAX_TREE_M) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    // P0 #11: Dense paged attention requires every committed logical page to reside locally.
    // On sharded pools (world_size > 1), callers MUST gather selected KV across ranks first!
    if (d_topk_slots == nullptr && pool->cfg.world_size > 1u) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (d_topk_slots != nullptr && keep_k == 0u) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    uint64_t stride = pool->mla_page_stride_elems
                          ? pool->mla_page_stride_elems
                          : (uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_MLA_DIM);
    uint32_t eff_keys = d_topk_slots ? keep_k : (pool->committed_kv_len + M);
    uint32_t splits = (scratch && scratch->max_m >= M) ? choose_dynamic_splits(eff_keys, M) : 1u;

    dim3 g(splits, M);
    auto kernel = KIMI_MLA_KEY_KERNEL(mla_tree_paged_splitk_kernel,
        mla_key_tiles::aligned_rows(pool->d_mla_pages, stride, pool->d_stage_mla));
    kernel<<<g, 256, 0, stream>>>(
        d_q_abs, d_q_pe,
        pool->d_mla_pages, stride, pool->d_page_table, pool->max_logical_pages,
        pool->d_stage_mla, pool->staged_mla_count, pool->committed_kv_len,
        d_ancestor_mask, d_topk_slots, d_topk_counts, keep_k, M,
        d_out_latent,
        scratch ? scratch->d_partial_acc : nullptr,
        scratch ? scratch->d_partial_ml  : nullptr);
    if (cudaGetLastError() != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }
    if (splits > 1u) {
        dim3 mg(KIMI_HEADS_TP6, M);
        mla_splitk_merge_kernel<<<mg, 256, 0, stream>>>(
            scratch->d_partial_acc, scratch->d_partial_ml, splits, M, d_out_latent);
        if (cudaGetLastError() != cudaSuccess) {
            return KIMI_FAST_ERR_CUDA;
        }
    }
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_mla_attend_gathered(
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    const __nv_bfloat16* d_gathered_kv,
    const uint32_t* d_counts,
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* d_out_latent,
    cudaStream_t stream)
{
    if (!d_q_abs || !d_q_pe || !d_gathered_kv || !d_out_latent ||
        M == 0u || M > CTX_V6_MAX_M || keep_k == 0u) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    uint32_t splits = (scratch && scratch->max_m >= M) ? choose_dynamic_splits(keep_k, M) : 1u;

    dim3 g(splits, M);
    auto kernel = KIMI_MLA_KEY_KERNEL(mla_gathered_splitk_kernel,
        mla_key_tiles::aligned_rows(d_gathered_kv));
    kernel<<<g, 256, 0, stream>>>(
        d_q_abs, d_q_pe, d_gathered_kv, d_counts, keep_k, M,
        d_out_latent,
        scratch ? scratch->d_partial_acc : nullptr,
        scratch ? scratch->d_partial_ml  : nullptr);
    if (splits > 1u) {
        dim3 mg(KIMI_HEADS_TP6, M);
        mla_splitk_merge_kernel<<<mg, 256, 0, stream>>>(
            scratch->d_partial_acc, scratch->d_partial_ml, splits, M, d_out_latent);
    }
    return (cudaGetLastError() == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

static KimiFastStatus commit_tree_path_single_impl(
    CtxV6LayerPool* pool,
    const uint32_t* h_or_d_accepted_path,
    uint32_t accepted_count,
    uint32_t path_is_device_ptr,
    uint32_t skip_bounds,
    cudaStream_t stream)
{
    if (!pool || !h_or_d_accepted_path || accepted_count == 0u || accepted_count > CTX_V6_MAX_TREE_M) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    uint32_t staged_limit = (pool->staged_count < CTX_V6_MAX_TREE_M)
                                ? pool->staged_count
                                : CTX_V6_MAX_TREE_M;
    if (staged_limit == 0u || accepted_count > staged_limit) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    AcceptedPathPack hpack{};
    if (!path_is_device_ptr) {
        for (uint32_t i = 0u; i < accepted_count; i++) hpack.nodes[i] = h_or_d_accepted_path[i];
    } else {
        if (cudaMemcpyAsync(hpack.nodes, h_or_d_accepted_path,
                            accepted_count * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return KIMI_FAST_ERR_CUDA;
        }
    }

    uint32_t seen_mask = 0u;
    for (uint32_t i = 0u; i < accepted_count; i++) {
        uint32_t node = hpack.nodes[i];
        if (node >= staged_limit || node >= CTX_V6_MAX_TREE_M) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        uint32_t bit = 1u << node;
        if (seen_mask & bit) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        seen_mask |= bit;
    }

    KimiFastStatus cap_st = ctx_v6_check_capacity(pool, accepted_count);
    if (cap_st != KIMI_FAST_OK) return cap_st;

    uint32_t base_kv = pool->committed_kv_len;
    uint32_t new_kv  = base_kv + accepted_count;
    mla_commit_tree_path_kernel<<<accepted_count, 256, 0, stream>>>(
        pool->d_stage_mla, pool->d_stage_dsa,
        nullptr,
        hpack, 0u,
        staged_limit,
        base_kv, accepted_count,
        pool->d_page_table, pool->max_logical_pages,
        pool->d_mla_pages, pool->d_dsa_pages);
    if (cudaGetLastError() != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }

    if (pool->d_page_bounds) {
        if (skip_bounds) {
            pool->bounds_valid = 0u;
        } else {
            uint32_t lp_first  = base_kv >> CTX_V6_PAGE_SHIFT;
            uint32_t lp_last   = (new_kv - 1u) >> CTX_V6_PAGE_SHIFT;
            uint32_t n_touched = lp_last - lp_first + 1u;
            mla_update_touched_bounds_kernel<<<n_touched, 128, 0, stream>>>(
                pool->d_dsa_pages, pool->d_page_table, pool->max_logical_pages,
                lp_first, new_kv, pool->d_page_bounds, pool->d_sub_bounds);
            if (cudaGetLastError() != cudaSuccess) {
                return KIMI_FAST_ERR_CUDA;
            }
        }
    }

    pool->committed_kv_len = new_kv;
    pool->staged_count     = 0u;
    pool->staged_mla_count = 0u;
    pool->staged_dsa_count = 0u;
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_commit_tree_path(
    CtxV6LayerPool* pool,
    const uint32_t* h_or_d_accepted_path,
    uint32_t accepted_count,
    uint32_t path_is_device_ptr,
    cudaStream_t stream)
{
    return commit_tree_path_single_impl(
        pool, h_or_d_accepted_path, accepted_count, path_is_device_ptr, 0u, stream);
}

KimiFastStatus ctx_v6_commit_tree_path_multi(
    CtxV6LayerPool* pools,
    uint32_t num_layers,
    const uint32_t* h_accepted_path,
    uint32_t accepted_count,
    uint32_t skip_bounds,
    cudaStream_t stream)
{
    if (!pools || !h_accepted_path || num_layers == 0u ||
        accepted_count == 0u || accepted_count > CTX_V6_MAX_TREE_M) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    // Prevalidate EVERY pool's capacity, staged_count, and accepted path uniqueness BEFORE any launch!
    AcceptedPathPack hpack{};
    uint32_t seen_mask = 0u;
    for (uint32_t i = 0u; i < accepted_count; i++) {
        uint32_t node = h_accepted_path[i];
        if (node >= CTX_V6_MAX_TREE_M) return KIMI_FAST_ERR_INVALID_ARG;
        uint32_t bit = 1u << node;
        if (seen_mask & bit) return KIMI_FAST_ERR_INVALID_ARG;
        seen_mask |= bit;
        hpack.nodes[i] = node;
    }
    const uint32_t base_kv = pools[0].committed_kv_len;
    const uint32_t max_lp  = pools[0].max_logical_pages;
    const uint32_t staged0 = (pools[0].staged_count < CTX_V6_MAX_TREE_M)
                                 ? pools[0].staged_count
                                 : CTX_V6_MAX_TREE_M;
    bool uniform = (num_layers <= 32u);
    for (uint32_t l = 0u; l < num_layers; l++) {
        uint32_t sl = (pools[l].staged_count < CTX_V6_MAX_TREE_M) ? pools[l].staged_count : CTX_V6_MAX_TREE_M;
        if (sl == 0u || accepted_count > sl) return KIMI_FAST_ERR_INVALID_ARG;
        for (uint32_t i = 0u; i < accepted_count; i++) {
            if (hpack.nodes[i] >= sl) return KIMI_FAST_ERR_INVALID_ARG;
        }
        KimiFastStatus cap_st = ctx_v6_check_capacity(&pools[l], accepted_count);
        if (cap_st != KIMI_FAST_OK) return cap_st;
        if (pools[l].committed_kv_len != base_kv ||
            pools[l].max_logical_pages != max_lp ||
            sl != staged0) {
            uniform = false;
        }
    }
    if (!uniform) {
        for (uint32_t l = 0u; l < num_layers; l++) {
            KimiFastStatus st = commit_tree_path_single_impl(
                &pools[l], h_accepted_path, accepted_count, 0u, skip_bounds, stream);
            if (st != KIMI_FAST_OK) return st;
        }
        return KIMI_FAST_OK;
    }

    MultiLayerCommitPack pack{};
    bool any_bounds = false;
    for (uint32_t l = 0u; l < num_layers; l++) {
        pack.stage_mla[l]  = pools[l].d_stage_mla;
        pack.stage_dsa[l]  = pools[l].d_stage_dsa;
        pack.page_table[l] = pools[l].d_page_table;
        pack.mla_pages[l]  = pools[l].d_mla_pages;
        pack.dsa_pages[l]  = pools[l].d_dsa_pages;
        pack.bounds[l]     = pools[l].d_page_bounds;
        pack.sub_bounds[l] = pools[l].d_sub_bounds;
        if (pools[l].d_page_bounds) any_bounds = true;
    }

    const uint32_t new_kv = base_kv + accepted_count;
    mla_commit_tree_path_multi_kernel<<<dim3(accepted_count, num_layers), 256, 0, stream>>>(
        pack, num_layers, hpack, staged0, base_kv, accepted_count, max_lp);
    if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;

    if (!skip_bounds && any_bounds) {
        uint32_t lp_first  = base_kv >> CTX_V6_PAGE_SHIFT;
        uint32_t lp_last   = (new_kv - 1u) >> CTX_V6_PAGE_SHIFT;
        uint32_t n_touched = lp_last - lp_first + 1u;
        mla_update_touched_bounds_multi_kernel<<<dim3(n_touched, num_layers), 128, 0, stream>>>(
            pack, num_layers, max_lp, lp_first, new_kv);
        if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    }

    for (uint32_t l = 0u; l < num_layers; l++) {
        if (skip_bounds && pools[l].d_page_bounds) {
            pools[l].bounds_valid = 0u;
        }
        pools[l].committed_kv_len = new_kv;
        pools[l].staged_count     = 0u;
        pools[l].staged_mla_count = 0u;
        pools[l].staged_dsa_count = 0u;
    }
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_mla_gather_selected_kv(
    const CtxV6LayerPool* const* pools_by_rank,
    uint32_t num_ranks,
    const uint32_t* d_global_slots,
    const uint32_t* d_global_counts,
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* d_out_gathered_kv,
    cudaStream_t stream)
{
    if (!pools_by_rank || !d_global_slots || !d_out_gathered_kv ||
        num_ranks == 0u || num_ranks > CTX_V6_MAX_RANKS || M == 0u || M > CTX_V6_MAX_M || keep_k == 0u) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    RankPoolsPack pack{};
    pack.num_ranks = num_ranks;
    pack.max_logical_pages = pools_by_rank[0]->max_logical_pages;
    pack.committed_kv_len  = pools_by_rank[0]->committed_kv_len;
    pack.staged_mla_count0 = pools_by_rank[0]->staged_mla_count;
    pack.stage_mla0 = pools_by_rank[0]->d_stage_mla;
    for (uint32_t r = 0u; r < num_ranks; r++) {
        if (!pools_by_rank[r]) return KIMI_FAST_ERR_INVALID_ARG;
        pack.mla_pages[r]  = pools_by_rank[r]->d_mla_pages;
        pack.page_table[r] = pools_by_rank[r]->d_page_table;
    }
    dim3 g(keep_k, M);
    mla_gather_selected_kv_kernel<<<g, 256, 0, stream>>>(
        pack, d_global_slots, d_global_counts, keep_k, M, d_out_gathered_kv);
    return (cudaGetLastError() == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

KimiFastStatus ctx_v6_tree_mla_attend_partial_strided(
    const __nv_bfloat16* d_mla_layer_base,
    uint64_t kv_page_stride_elems,
    const uint32_t* d_local_page_table,
    uint32_t max_logical_pages,
    const uint32_t* d_owned_logical_pages,
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    const __nv_bfloat16* d_stage_mla,
    uint32_t staged_mla_count,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    const uint32_t* d_ancestor_mask,
    const uint32_t* d_topk_slots,
    const uint32_t* d_topk_counts,
    uint32_t keep_k,
    uint32_t M,
    uint32_t include_staged,
    float* d_out_acc,
    float* d_out_ml,
    cudaStream_t stream)
{
    if (!d_mla_layer_base || !d_local_page_table || !d_q_abs || !d_q_pe ||
        !d_out_acc || !d_out_ml || M == 0u || M > CTX_V6_MAX_TREE_M) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (d_topk_slots != nullptr && keep_k == 0u) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (d_topk_slots == nullptr && num_owned_pages > 0u && !d_owned_logical_pages) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    uint64_t stride = kv_page_stride_elems
                          ? kv_page_stride_elems
                          : (uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_MLA_DIM);
    uint32_t eff_keys = d_topk_slots
                            ? keep_k
                            : (num_owned_pages * CTX_V6_PAGE_TOKENS +
                               ((include_staged && staged_mla_count > 0u) ? M : 0u));
    uint32_t splits = (scratch && scratch->max_m >= M) ? choose_dynamic_splits(eff_keys, M) : 1u;

    dim3 g(splits, M);
    auto kernel = KIMI_MLA_KEY_KERNEL(mla_tree_paged_local_partial_splitk_kernel,
        mla_key_tiles::aligned_rows(d_mla_layer_base, stride, d_stage_mla));
    kernel<<<g, 256, 0, stream>>>(
        d_q_abs, d_q_pe,
        d_mla_layer_base, stride, d_local_page_table, d_owned_logical_pages,
        num_owned_pages, max_logical_pages,
        d_stage_mla, staged_mla_count, committed_kv_len, include_staged,
        d_ancestor_mask, d_topk_slots, d_topk_counts, keep_k, M,
        (splits == 1u) ? d_out_acc : scratch->d_partial_acc,
        (splits == 1u) ? d_out_ml  : scratch->d_partial_ml);
    if (cudaGetLastError() != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }

    if (splits > 1u) {
        dim3 mg(KIMI_HEADS_TP6, M);
        mla_splitk_merge_to_f32_kernel<<<mg, 256, 0, stream>>>(
            scratch->d_partial_acc, scratch->d_partial_ml, splits, M, d_out_acc, d_out_ml);
        if (cudaGetLastError() != cudaSuccess) {
            return KIMI_FAST_ERR_CUDA;
        }
    }
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_tree_mla_attend_partial(
    const CtxV6LayerPool* pool,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    const uint32_t* d_ancestor_mask,
    const uint32_t* d_topk_slots,
    const uint32_t* d_topk_counts,
    uint32_t keep_k,
    uint32_t M,
    uint32_t include_staged,
    float* d_out_acc,
    float* d_out_ml,
    cudaStream_t stream)
{
    if (!pool) return KIMI_FAST_ERR_INVALID_ARG;
    uint32_t total_logical = (pool->committed_kv_len + CTX_V6_PAGE_TOKENS - 1u) >> CTX_V6_PAGE_SHIFT;
    uint32_t num_owned_active = 0u;
    if (total_logical > pool->cfg.rank) {
        num_owned_active = (total_logical - 1u - pool->cfg.rank) / pool->cfg.world_size + 1u;
    }
    if (num_owned_active > pool->max_local_pages) num_owned_active = pool->max_local_pages;
    return ctx_v6_tree_mla_attend_partial_strided(
        pool->d_mla_pages, pool->mla_page_stride_elems,
        pool->d_page_table, pool->max_logical_pages,
        pool->d_owned_pages, num_owned_active,
        pool->committed_kv_len,
        pool->d_stage_mla, pool->staged_mla_count,
        scratch, d_q_abs, d_q_pe, d_ancestor_mask, d_topk_slots, d_topk_counts,
        keep_k, M, include_staged, d_out_acc, d_out_ml, stream);
}

KimiFastStatus ctx_v6_sharded_mla_merge_f32(
    const float* d_rank_acc,
    const float* d_rank_ml,
    uint32_t num_ranks,
    uint32_t M,
    uint32_t row_major_ranks,
    __nv_bfloat16* d_out_latent,
    cudaStream_t stream)
{
    if (!d_rank_acc || !d_rank_ml || !d_out_latent ||
        num_ranks == 0u || num_ranks > CTX_V6_MAX_RANKS ||
        M == 0u || M > CTX_V6_MAX_TREE_M) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    dim3 g(KIMI_HEADS_TP6, M);
    mla_sharded_merge_f32_kernel<<<g, 256, 0, stream>>>(
        d_rank_acc, d_rank_ml, num_ranks, M, row_major_ranks, d_out_latent);
    return (cudaGetLastError() == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

KimiFastStatus ctx_v6_tree_mla_attend_partial_batched(
    const __nv_bfloat16* d_mla_layer_base,
    uint64_t kv_page_stride_elems,
    const CtxV6BatchSeqMlaDesc* d_seq_descs,
    const uint32_t* d_row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t max_eff_keys,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    __nv_bfloat16* d_out_latent,
    float* d_out_acc,
    float* d_out_ml,
    cudaStream_t stream)
{
    return ctx_v6_tree_mla_attend_partial_batched_with_layout(CTX_V6_DESC_KEYS_UNCHECKED,
        d_mla_layer_base, kv_page_stride_elems, d_seq_descs, d_row_seq_map, num_seqs, total_rows, max_eff_keys,
        scratch, d_q_abs, d_q_pe, d_out_latent, d_out_acc, d_out_ml, stream);
}

KimiFastStatus ctx_v6_tree_mla_attend_partial_batched_with_layout(
    CtxV6DescKeyAlignment alignment,
    const __nv_bfloat16* d_mla_layer_base,
    uint64_t kv_page_stride_elems,
    const CtxV6BatchSeqMlaDesc* d_seq_descs,
    const uint32_t* d_row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t max_eff_keys,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    __nv_bfloat16* d_out_latent,
    float* d_out_acc,
    float* d_out_ml,
    cudaStream_t stream)
{
    if (!d_seq_descs || !d_row_seq_map || !d_q_abs || !d_q_pe ||
        num_seqs == 0u || total_rows == 0u ||
        (d_out_latent == nullptr && (!d_out_acc || !d_out_ml))) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    uint64_t stride = kv_page_stride_elems
                          ? kv_page_stride_elems
                          : (uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_MLA_DIM);
    const bool chunked_8 = d_out_latent && ctx_v6_batched_latent_scratch(scratch, total_rows, max_eff_keys);
    uint32_t splits = chunked_8
                          ? 8u
                          : ((scratch && scratch->max_m >= total_rows)
                                 ? choose_dynamic_splits(max_eff_keys, total_rows)
                                 : 1u);

    auto kernel = KIMI_MLA_KEY_KERNEL(mla_tree_paged_batched_splitk_kernel,
        alignment == CTX_V6_DESC_KEYS_ALIGNED16 && mla_key_tiles::aligned_rows(d_mla_layer_base, stride));
    if (splits > 1u && d_out_latent != nullptr && total_rows > scratch->max_m) {
        const uint32_t chunk_m = scratch->max_m;
        for (uint32_t r0 = 0u; r0 < total_rows; r0 += chunk_m) {
            uint32_t rc = (total_rows - r0 < chunk_m) ? (total_rows - r0) : chunk_m;
            dim3 g(splits, rc);
            kernel<<<g, 256, 0, stream>>>(
                d_q_abs, d_q_pe, d_mla_layer_base, stride,
                d_seq_descs, d_row_seq_map, num_seqs, total_rows, r0,
                d_out_latent, scratch->d_partial_acc, scratch->d_partial_ml);
            if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
            dim3 mg(KIMI_HEADS_TP6, rc);
            mla_splitk_merge_kernel<<<mg, 256, 0, stream>>>(
                scratch->d_partial_acc, scratch->d_partial_ml, splits, rc,
                d_out_latent + uint64_t(r0) * KIMI_HEADS_TP6 * KIMI_KV_LATENT);
            if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
        }
        return KIMI_FAST_OK;
    }

    float* p_acc = (splits == 1u) ? d_out_acc : scratch->d_partial_acc;
    float* p_ml  = (splits == 1u) ? d_out_ml  : scratch->d_partial_ml;
    dim3 g(splits, total_rows);
    kernel<<<g, 256, 0, stream>>>(
        d_q_abs, d_q_pe, d_mla_layer_base, stride,
        d_seq_descs, d_row_seq_map, num_seqs, total_rows, 0u,
        d_out_latent, p_acc, p_ml);
    if (cudaGetLastError() != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }

    if (splits > 1u) {
        dim3 mg(KIMI_HEADS_TP6, total_rows);
        if (d_out_latent != nullptr) {
            mla_splitk_merge_kernel<<<mg, 256, 0, stream>>>(
                scratch->d_partial_acc, scratch->d_partial_ml, splits, total_rows, d_out_latent);
        } else {
            mla_splitk_merge_to_f32_kernel<<<mg, 256, 0, stream>>>(
                scratch->d_partial_acc, scratch->d_partial_ml, splits, total_rows, d_out_acc, d_out_ml);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return KIMI_FAST_ERR_CUDA;
        }
    }
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_mla_attend_gathered_batched(
    const CtxV6BatchGatheredSeqDesc* d_seq_descs,
    const uint32_t* d_row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t max_eff_keys,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    __nv_bfloat16* d_out_latent,
    cudaStream_t stream)
{
    return ctx_v6_mla_attend_gathered_batched_with_layout(CTX_V6_DESC_KEYS_UNCHECKED,
        d_seq_descs, d_row_seq_map, num_seqs, total_rows, max_eff_keys, scratch, d_q_abs, d_q_pe, d_out_latent, stream);
}

KimiFastStatus ctx_v6_mla_attend_gathered_batched_with_layout(
    CtxV6DescKeyAlignment alignment,
    const CtxV6BatchGatheredSeqDesc* d_seq_descs,
    const uint32_t* d_row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t /*max_eff_keys*/,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    __nv_bfloat16* d_out_latent,
    cudaStream_t stream)
{
    return attend_gathered_batched<KIMI_HEADS_TP6>(alignment, d_seq_descs, d_row_seq_map, num_seqs,
        total_rows, KIMI_HEADS_TP6, scratch, d_q_abs, d_q_pe, d_out_latent, stream);
}

KimiFastStatus ctx_v6_mla_attend_gathered_batched_tp5(
    CtxV6DescKeyAlignment alignment, const CtxV6BatchGatheredSeqDesc* d_seq_descs, const uint32_t* d_row_seq_map,
    uint32_t num_seqs, uint32_t total_rows, uint32_t rank, CtxV6MlaScratchTp5* scratch,
    const __nv_bfloat16* d_q_abs, const __nv_bfloat16* d_q_pe, __nv_bfloat16* d_out_latent, cudaStream_t stream)
{
    const auto heads = kimi::shards::attention_heads(5u, rank).count;
    return attend_gathered_batched<kTp5Heads>(alignment, d_seq_descs, d_row_seq_map, num_seqs, total_rows,
        heads, scratch ? &scratch->storage : nullptr, d_q_abs, d_q_pe, d_out_latent, stream);
}

uint32_t ctx_v6_mla_tc_compiled(void) {
    return (KIMI_TURBO_MLA_TC != 0) ? 1u : 0u;
}

#if KIMI_TURBO_MLA_TC
KimiFastStatus ctx_v6_tree_mla_attend_tc(
    const CtxV6LayerPool* pool,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    const uint32_t* d_ancestor_mask,
    const uint32_t* d_topk_slots,
    const uint32_t* d_topk_counts,
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* d_out_latent,
    cudaStream_t stream)
{
    if (!pool || !d_q_abs || !d_q_pe || !d_out_latent || M == 0u || M > CTX_V6_MAX_TREE_M) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (d_topk_slots == nullptr && pool->cfg.world_size > 1u) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (d_topk_slots != nullptr && keep_k == 0u) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    uint64_t stride = pool->mla_page_stride_elems
                          ? pool->mla_page_stride_elems
                          : (uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_MLA_DIM);
    uint32_t eff_keys = d_topk_slots ? keep_k : (pool->committed_kv_len + M);
    uint32_t splits   = (scratch && scratch->max_m >= M) ? choose_dynamic_splits(eff_keys, M) : 1u;

    dim3 g(splits, M);
    mla_tree_paged_splitk_tc_kernel<<<g, 256, 0, stream>>>(
        d_q_abs, d_q_pe,
        pool->d_mla_pages, stride, pool->d_page_table, pool->max_logical_pages,
        pool->d_stage_mla, pool->staged_mla_count, pool->committed_kv_len,
        d_ancestor_mask, d_topk_slots, d_topk_counts, keep_k, M,
        d_out_latent,
        scratch ? scratch->d_partial_acc : nullptr,
        scratch ? scratch->d_partial_ml  : nullptr);
    if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    if (splits > 1u) {
        dim3 mg(KIMI_HEADS_TP6, M);
        mla_splitk_merge_kernel<<<mg, 256, 0, stream>>>(
            scratch->d_partial_acc, scratch->d_partial_ml, splits, M, d_out_latent);
        if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    }
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_mla_attend_gathered_tc(
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    const __nv_bfloat16* d_gathered_kv,
    const uint32_t* d_counts,
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* d_out_latent,
    cudaStream_t stream)
{
    if (!d_q_abs || !d_q_pe || !d_gathered_kv || !d_out_latent ||
        M == 0u || M > CTX_V6_MAX_M || keep_k == 0u) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    uint32_t splits = (scratch && scratch->max_m >= M) ? choose_dynamic_splits(keep_k, M) : 1u;

    dim3 g(splits, M);
    mla_gathered_splitk_tc_kernel<<<g, 256, 0, stream>>>(
        d_q_abs, d_q_pe, d_gathered_kv, d_counts, keep_k, M,
        d_out_latent,
        scratch ? scratch->d_partial_acc : nullptr,
        scratch ? scratch->d_partial_ml  : nullptr);
    if (splits > 1u) {
        dim3 mg(KIMI_HEADS_TP6, M);
        mla_splitk_merge_kernel<<<mg, 256, 0, stream>>>(
            scratch->d_partial_acc, scratch->d_partial_ml, splits, M, d_out_latent);
    }
    return (cudaGetLastError() == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

KimiFastStatus ctx_v6_tree_mla_attend_partial_strided_tc(
    const __nv_bfloat16* d_mla_layer_base,
    uint64_t kv_page_stride_elems,
    const uint32_t* d_local_page_table,
    uint32_t max_logical_pages,
    const uint32_t* d_owned_logical_pages,
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    const __nv_bfloat16* d_stage_mla,
    uint32_t staged_mla_count,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    const uint32_t* d_ancestor_mask,
    const uint32_t* d_topk_slots,
    const uint32_t* d_topk_counts,
    uint32_t keep_k,
    uint32_t M,
    uint32_t include_staged,
    float* d_out_acc,
    float* d_out_ml,
    cudaStream_t stream)
{
    if (!d_mla_layer_base || !d_local_page_table || !d_q_abs || !d_q_pe ||
        !d_out_acc || !d_out_ml || M == 0u || M > CTX_V6_MAX_TREE_M) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (d_topk_slots != nullptr && keep_k == 0u) return KIMI_FAST_ERR_INVALID_ARG;
    if (d_topk_slots == nullptr && num_owned_pages > 0u && !d_owned_logical_pages) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    uint64_t stride = kv_page_stride_elems
                          ? kv_page_stride_elems
                          : (uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_MLA_DIM);
    uint32_t eff_keys = d_topk_slots
                            ? keep_k
                            : (num_owned_pages * CTX_V6_PAGE_TOKENS +
                               ((include_staged && staged_mla_count > 0u) ? M : 0u));
    uint32_t splits = (scratch && scratch->max_m >= M) ? choose_dynamic_splits(eff_keys, M) : 1u;

    dim3 g(splits, M);
    mla_tree_paged_local_partial_splitk_tc_kernel<<<g, 256, 0, stream>>>(
        d_q_abs, d_q_pe,
        d_mla_layer_base, stride, d_local_page_table, d_owned_logical_pages,
        num_owned_pages, max_logical_pages,
        d_stage_mla, staged_mla_count, committed_kv_len, include_staged,
        d_ancestor_mask, d_topk_slots, d_topk_counts, keep_k, M,
        (splits == 1u) ? d_out_acc : scratch->d_partial_acc,
        (splits == 1u) ? d_out_ml  : scratch->d_partial_ml);
    if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;

    if (splits > 1u) {
        dim3 mg(KIMI_HEADS_TP6, M);
        mla_splitk_merge_to_f32_kernel<<<mg, 256, 0, stream>>>(
            scratch->d_partial_acc, scratch->d_partial_ml, splits, M, d_out_acc, d_out_ml);
        if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    }
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_tree_mla_attend_partial_tc(
    const CtxV6LayerPool* pool,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    const uint32_t* d_ancestor_mask,
    const uint32_t* d_topk_slots,
    const uint32_t* d_topk_counts,
    uint32_t keep_k,
    uint32_t M,
    uint32_t include_staged,
    float* d_out_acc,
    float* d_out_ml,
    cudaStream_t stream)
{
    if (!pool) return KIMI_FAST_ERR_INVALID_ARG;
    uint32_t total_logical = (pool->committed_kv_len + CTX_V6_PAGE_TOKENS - 1u) >> CTX_V6_PAGE_SHIFT;
    uint32_t num_owned_active = 0u;
    if (total_logical > pool->cfg.rank) {
        num_owned_active = (total_logical - 1u - pool->cfg.rank) / pool->cfg.world_size + 1u;
    }
    if (num_owned_active > pool->max_local_pages) num_owned_active = pool->max_local_pages;
    return ctx_v6_tree_mla_attend_partial_strided_tc(
        pool->d_mla_pages, pool->mla_page_stride_elems,
        pool->d_page_table, pool->max_logical_pages,
        pool->d_owned_pages, num_owned_active,
        pool->committed_kv_len,
        pool->d_stage_mla, pool->staged_mla_count,
        scratch, d_q_abs, d_q_pe, d_ancestor_mask, d_topk_slots, d_topk_counts,
        keep_k, M, include_staged, d_out_acc, d_out_ml, stream);
}

KimiFastStatus ctx_v6_tree_mla_attend_partial_batched_tc(
    const __nv_bfloat16* d_mla_layer_base,
    uint64_t kv_page_stride_elems,
    const CtxV6BatchSeqMlaDesc* d_seq_descs,
    const uint32_t* d_row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t max_eff_keys,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    __nv_bfloat16* d_out_latent,
    float* d_out_acc,
    float* d_out_ml,
    cudaStream_t stream)
{
    if (!d_seq_descs || !d_row_seq_map || !d_q_abs || !d_q_pe ||
        num_seqs == 0u || total_rows == 0u ||
        (d_out_latent == nullptr && (!d_out_acc || !d_out_ml))) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    uint64_t stride = kv_page_stride_elems
                          ? kv_page_stride_elems
                          : (uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_MLA_DIM);
    const bool chunked_8 = (d_out_latent != nullptr && scratch != nullptr && scratch->max_m > 0u &&
                            (scratch->max_m >= total_rows || max_eff_keys >= 2048u));
    uint32_t splits = chunked_8
                          ? 8u
                          : ((scratch && scratch->max_m >= total_rows)
                                 ? choose_dynamic_splits(max_eff_keys, total_rows)
                                 : 1u);

    if (splits > 1u && d_out_latent != nullptr && total_rows > scratch->max_m) {
        const uint32_t chunk_m = scratch->max_m;
        for (uint32_t r0 = 0u; r0 < total_rows; r0 += chunk_m) {
            uint32_t rc = (total_rows - r0 < chunk_m) ? (total_rows - r0) : chunk_m;
            dim3 g(splits, rc);
            mla_tree_paged_batched_splitk_tc_kernel<<<g, 256, 0, stream>>>(
                d_q_abs, d_q_pe, d_mla_layer_base, stride,
                d_seq_descs, d_row_seq_map, num_seqs, total_rows, r0,
                d_out_latent, scratch->d_partial_acc, scratch->d_partial_ml);
            if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
            dim3 mg(KIMI_HEADS_TP6, rc);
            mla_splitk_merge_kernel<<<mg, 256, 0, stream>>>(
                scratch->d_partial_acc, scratch->d_partial_ml, splits, rc,
                d_out_latent + uint64_t(r0) * KIMI_HEADS_TP6 * KIMI_KV_LATENT);
            if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
        }
        return KIMI_FAST_OK;
    }

    float* p_acc = (splits == 1u) ? d_out_acc : scratch->d_partial_acc;
    float* p_ml  = (splits == 1u) ? d_out_ml  : scratch->d_partial_ml;
    dim3 g(splits, total_rows);
    mla_tree_paged_batched_splitk_tc_kernel<<<g, 256, 0, stream>>>(
        d_q_abs, d_q_pe, d_mla_layer_base, stride,
        d_seq_descs, d_row_seq_map, num_seqs, total_rows, 0u,
        d_out_latent, p_acc, p_ml);
    if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;

    if (splits > 1u) {
        dim3 mg(KIMI_HEADS_TP6, total_rows);
        if (d_out_latent != nullptr) {
            mla_splitk_merge_kernel<<<mg, 256, 0, stream>>>(
                scratch->d_partial_acc, scratch->d_partial_ml, splits, total_rows, d_out_latent);
        } else {
            mla_splitk_merge_to_f32_kernel<<<mg, 256, 0, stream>>>(
                scratch->d_partial_acc, scratch->d_partial_ml, splits, total_rows, d_out_acc, d_out_ml);
        }
        if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    }
    return KIMI_FAST_OK;
}

KimiFastStatus ctx_v6_mla_attend_gathered_batched_tc(
    const CtxV6BatchGatheredSeqDesc* d_seq_descs,
    const uint32_t* d_row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t max_eff_keys,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    __nv_bfloat16* d_out_latent,
    cudaStream_t stream)
{
    if (!d_seq_descs || !d_row_seq_map || !d_q_abs || !d_q_pe || !d_out_latent ||
        num_seqs == 0u || total_rows == 0u) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    uint32_t splits = (scratch && scratch->max_m >= total_rows)
                          ? (d_out_latent ? 8u : choose_dynamic_splits(max_eff_keys, total_rows))
                          : 1u;

    dim3 g(splits, total_rows);
    mla_gathered_batched_splitk_tc_kernel<<<g, 256, 0, stream>>>(
        d_q_abs, d_q_pe, d_seq_descs, d_row_seq_map, num_seqs, total_rows,
        d_out_latent,
        scratch ? scratch->d_partial_acc : nullptr,
        scratch ? scratch->d_partial_ml  : nullptr);
    if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;

    if (splits > 1u) {
        dim3 mg(KIMI_HEADS_TP6, total_rows);
        mla_splitk_merge_kernel<<<mg, 256, 0, stream>>>(
            scratch->d_partial_acc, scratch->d_partial_ml, splits, total_rows, d_out_latent);
        if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    }
    return KIMI_FAST_OK;
}
#endif  // KIMI_TURBO_MLA_TC

}  // extern "C"
