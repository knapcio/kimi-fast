// batched_kda_swap.cu — Blackwell sm_121a Zero-Spill Heterogeneous Batched Tree-KDA +
// Conv1d, 0-Byte Pointer-Swap KDA Commit, Split-V=4 Single-Read KDA, and Paged KV Kernels.
#include "sched_internal.h"
#include <type_traits>
#include "../include/kimi_kda_tree.cuh"
#include "../include/kimi_ptx.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

static constexpr float INV_SQRT128 = 0.08838834764831845f;

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// ============================================================================
// 1. Heterogeneous Batched Tree-KDA + Depthwise Conv1d Kernel (0 spills!)
//    Grid:  (16_heads, num_seqs_in_batch)  -> 16*C CTAs saturating GB10 SMs!
//    Block: 128 threads (tid = v_dim / channel index within head)
//
//    Each CTA executes ONE sequence's contiguous slice [row_start .. row_start+row_count-1]
//    in exact topological order, reading kda_slab[row.kda_in_slot] + conv_slab[row.kda_in_slot]
//    and writing kda_slab[row.kda_out_slot] + conv_slab[row.kda_out_slot].
//    Zero cross-sequence interference -> BIT-EXACT match to isolated single-session runs!
// ============================================================================
struct SeqSlicePack {
    uint32_t row_start;
    uint32_t row_count;
};

__global__ __launch_bounds__(128, 2)
void batched_kda_heterogeneous_step_kernel(
    const SchedRowDesc* __restrict__ rows,
    const uint32_t* __restrict__ seq_row_starts,  // [num_seqs]
    const uint32_t* __restrict__ seq_row_counts,  // [num_seqs]
    uint32_t num_seqs,
    uint32_t layer,
    uint32_t num_kda_layers,
    const __nv_bfloat16* __restrict__ q_raw,      // [B, 2048]
    const __nv_bfloat16* __restrict__ k_raw,      // [B, 2048]
    const __nv_bfloat16* __restrict__ v_raw,      // [B, 2048]
    const __nv_bfloat16* __restrict__ g_raw,      // [B, 2048]
    const __nv_bfloat16* __restrict__ fb_raw,     // [B, 2048]
    const __nv_bfloat16* __restrict__ b_raw,      // [B, 16]
    const __nv_bfloat16* __restrict__ conv_q,     // [2048, 4]
    const __nv_bfloat16* __restrict__ conv_k,     // [2048, 4]
    const __nv_bfloat16* __restrict__ conv_v,     // [2048, 4]
    const float* __restrict__ dt_bias,            // [2048]
    const float* __restrict__ a_log,              // [16]
    const __nv_bfloat16* __restrict__ o_norm,     // [128]
    float* __restrict__ kda_state_slab,           // [slots, num_kda_layers, 16, 128, 128]
    __nv_bfloat16* __restrict__ kda_conv_slab,    // [slots, num_kda_layers, 9, 2048]
    __nv_bfloat16* __restrict__ out_bf16)         // [B, 2048]
{
    uint32_t h  = blockIdx.x;  // 0..15
    uint32_t si = blockIdx.y;  // 0..num_seqs-1
    if (h >= SCHED_KDA_HEADS_TP6 || si >= num_seqs) return;

    uint32_t r0    = seq_row_starts[si];
    uint32_t count = seq_row_counts[si];
    if (count == 0u) return;

    uint32_t tid  = threadIdx.x;  // 0..127
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t ch   = h * SCHED_KDA_HEAD_DIM + tid;

    __shared__ float sm_q[SCHED_KDA_HEAD_DIM];
    __shared__ float sm_k[SCHED_KDA_HEAD_DIM];
    __shared__ float sm_v[SCHED_KDA_HEAD_DIM];
    __shared__ float sm_dec[SCHED_KDA_HEAD_DIM];
    __shared__ float sm_red_q[4];
    __shared__ float sm_red_k[4];
    __shared__ float sm_red_y[4];
    __shared__ float sm_q_inv;
    __shared__ float sm_k_inv;
    __shared__ float sm_y_inv;

    // Load immutable layer weights once into registers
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

    const uint64_t state_layer_stride = uint64_t(SCHED_KDA_STATE_FLOATS);
    const uint64_t state_slot_stride  = uint64_t(num_kda_layers) * state_layer_stride;
    const uint64_t conv_layer_stride  = uint64_t(SCHED_KDA_CONV_ELEMS);
    const uint64_t conv_slot_stride   = uint64_t(num_kda_layers) * conv_layer_stride;

    for (uint32_t k = 0u; k < count; k++) {
        uint32_t r = r0 + k;
        uint32_t in_slot  = rows[r].kda_in_slot;
        uint32_t out_slot = rows[r].kda_out_slot;

        // Read 3-step conv history directly from in_slot (O(1) for both linear & branching SpecTree!)
        const __nv_bfloat16* c_in =
            kda_conv_slab + uint64_t(in_slot) * conv_slot_stride + uint64_t(layer) * conv_layer_stride;
        __nv_bfloat16* c_out =
            kda_conv_slab + uint64_t(out_slot) * conv_slot_stride + uint64_t(layer) * conv_layer_stride;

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

        // Write updated 3-step conv history into out_slot (safe even if out_slot == in_slot!)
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

        // Head-wise L2-RMS normalization (Kimi-K3.1-Pro KDA)
        // P0 #2: Separate sm_red_q / sm_red_k buffers eliminate any Q/K shared-memory race!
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

        float fb = __bfloat162float(fb_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]) + dtb;
        float dec_log = (1.0f / (1.0f + expf(-(fb * a_exp)))) * KIMI_GATE_LB;
        float rate    = 1.0f / (1.0f + expf(-__bfloat162float(b_raw[uint64_t(r) * SCHED_KDA_HEADS_TP6 + h])));

        sm_q[tid]   = qv * q_inv * (1.0f / 128.0f);
        sm_k[tid]   = kv * k_inv;
        sm_v[tid]   = vv;
        sm_dec[tid] = expf(dec_log);
        __syncthreads();

        const float* s_in = kda_state_slab + uint64_t(in_slot) * state_slot_stride +
                            uint64_t(layer) * state_layer_stride + uint64_t(h) * 16384u;
        float* s_out      = kda_state_slab + uint64_t(out_slot) * state_slot_stride +
                            uint64_t(layer) * state_layer_stride + uint64_t(h) * 16384u;

        // Exact C=1 4x32-term FMA reduction order: (((p0 + p1) + p2) + p3)
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll 4
        for (uint32_t i = 0u; i < 32u; i++) {
            p0 = fmaf(sm_k[0u  + i], s_in[(0u  + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[0u  + i], p0);
            p1 = fmaf(sm_k[32u + i], s_in[(32u + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[32u + i], p1);
            p2 = fmaf(sm_k[64u + i], s_in[(64u + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[64u + i], p2);
            p3 = fmaf(sm_k[96u + i], s_in[(96u + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[96u + i], p3);
        }
        float pred_v  = ((p0 + p1) + p2) + p3;
        float delta_v = (sm_v[tid] - pred_v) * rate;

        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
#pragma unroll 4
        for (uint32_t i = 0u; i < 32u; i++) {
            float s0 = fmaf(sm_k[0u  + i], delta_v, s_in[(0u  + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[0u  + i]);
            float s1 = fmaf(sm_k[32u + i], delta_v, s_in[(32u + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[32u + i]);
            float s2 = fmaf(sm_k[64u + i], delta_v, s_in[(64u + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[64u + i]);
            float s3 = fmaf(sm_k[96u + i], delta_v, s_in[(96u + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[96u + i]);
            s_out[(0u  + i) * SCHED_KDA_HEAD_DIM + tid] = s0;
            s_out[(32u + i) * SCHED_KDA_HEAD_DIM + tid] = s1;
            s_out[(64u + i) * SCHED_KDA_HEAD_DIM + tid] = s2;
            s_out[(96u + i) * SCHED_KDA_HEAD_DIM + tid] = s3;
            y0 = fmaf(sm_q[0u  + i], s0, y0);
            y1 = fmaf(sm_q[32u + i], s1, y1);
            y2 = fmaf(sm_q[64u + i], s2, y2);
            y3 = fmaf(sm_q[96u + i], s3, y3);
        }
        float y_val = ((y0 + y1) + y2) + y3;

        float ysq = warp_sum_f32(y_val * y_val);
        if (lane == 0u) sm_red_y[warp] = ysq;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 4u) ? sm_red_y[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm_y_inv = rsqrtf(t * (1.0f / 128.0f) + KIMI_RMS_EPS);
        }
        __syncthreads();
        float g_sig = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch])));
        out_bf16[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn((y_val * sm_y_inv * on_w) * g_sig);
        __syncthreads();
    }
}

// ============================================================================
// 2. 0-Byte Pointer-Swap KDA Root Commit Kernel (updates 4B indirection only!)
// ============================================================================
__global__ __launch_bounds__(64, 4)
void batched_kda_pointer_swap_kernel(
    const uint32_t* __restrict__ swap_seqs,
    const uint32_t* __restrict__ swap_slots,
    uint32_t num_swaps,
    uint32_t* __restrict__ seq_kda_roots)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_swaps) {
        seq_kda_roots[swap_seqs[i]] = swap_slots[i];
    }
}

// ============================================================================
// 3. Zero-Spill KDA Slot Copy (only for explicit checkpoint clone if needed)
// ============================================================================
#if KIMI_REPL_HEAD_DEMOTE
template<class T>
__device__ __forceinline__ void copy_slab_range(T* dst, const T* src, uint64_t count) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride)
        dst[i] = src[i];
}

struct PageSpan {
    uint4* base;
    uint64_t vectors;
};

__global__ __launch_bounds__(256, 4)
void copy_head_page_kernel(PageSpan mla, PageSpan dsa, PageSpan bounds, uint32_t src, uint32_t dst) {
    copy_slab_range(mla.base + dst * mla.vectors, mla.base + src * mla.vectors, mla.vectors);
    copy_slab_range(dsa.base + dst * dsa.vectors, dsa.base + src * dsa.vectors, dsa.vectors);
    copy_slab_range(bounds.base + dst * bounds.vectors, bounds.base + src * bounds.vectors, bounds.vectors);
}
#endif

__global__ __launch_bounds__(256, 4)
void batched_kda_slot_copy_kernel(
    float* __restrict__ dst_state,
    const float* __restrict__ src_state,
    uint64_t state_count,
    __nv_bfloat16* __restrict__ dst_conv,
    const __nv_bfloat16* __restrict__ src_conv,
    uint64_t conv_count)
{
#if KIMI_REPL_HEAD_DEMOTE
    copy_slab_range(dst_state, src_state, state_count);
    copy_slab_range(dst_conv, src_conv, conv_count);
#else
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = idx; i < state_count; i += stride) {
        dst_state[i] = src_state[i];
    }
    for (uint64_t i = idx; i < conv_count; i += stride) {
        dst_conv[i] = src_conv[i];
    }
#endif
}

// ============================================================================
// 4. Batched MLA Paged KV Write Kernel (commits accepted rows into phys pages!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void batched_mla_kv_write_kernel(
    const __nv_bfloat16* __restrict__ src_kv_rows,  // [B, 576]
    const uint32_t* __restrict__ src_row_indices,   // [num_writes]
    const uint32_t* __restrict__ dst_phys_pages,    // [num_writes] global pool page IDs
    const uint32_t* __restrict__ dst_page_offs,     // [num_writes]
    uint32_t num_writes,
    uint32_t mla_layer,
    uint32_t num_mla_layers,
    uint32_t rank,
    uint32_t world_size,
    uint32_t gpu_kv_pages_cap,
    __nv_bfloat16* __restrict__ mla_kv_slab)        // [local_pages, num_mla_layers, 256, 576]
{
    uint32_t wi  = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..255
    if (wi >= num_writes) return;

    uint32_t srow = src_row_indices[wi];
    uint32_t gpage = dst_phys_pages[wi];
    uint32_t off  = dst_page_offs[wi];
    if (off >= SCHED_PAGE_TOKENS) return;

    // 6-way sharded page ownership: only write pages owned by this rank into local slab!
    uint32_t local_page;
    if (!sched_page_decode_local(gpage, 0u, rank, world_size, true, &local_page)) return;
    if (local_page >= gpu_kv_pages_cap) return;

    const __nv_bfloat16* sp = src_kv_rows + uint64_t(srow) * CTX_V6_MLA_DIM;
    uint64_t dst_tok = ((uint64_t(local_page) * num_mla_layers + mla_layer) * SCHED_PAGE_TOKENS + off);
    __nv_bfloat16* dp = mla_kv_slab + dst_tok * CTX_V6_MLA_DIM;

    *reinterpret_cast<uint32_t*>(dp + tid * 2u) = *reinterpret_cast<const uint32_t*>(sp + tid * 2u);
    if (tid < 32u) {
        *reinterpret_cast<uint32_t*>(dp + KIMI_KV_LATENT + tid * 2u) =
            *reinterpret_cast<const uint32_t*>(sp + KIMI_KV_LATENT + tid * 2u);
    }
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_rn(float x) {
    uint32_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (!(ax > 0.0f)) return static_cast<uint8_t>(sign);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    uint32_t bits = __float_as_uint(ax);
    int exp = int((bits >> 23u) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp < -9) return static_cast<uint8_t>(sign);
    if (exp < -6) {
        // Subnormal E4M3 (min normal 2^-6 = 0.015625)
        float scaled = ldexpf(ax, 9);
        uint32_t m = static_cast<uint32_t>(rintf(scaled));
        if (m >= 8u) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | m);
    }
    uint32_t e_biased = static_cast<uint32_t>(exp + 7);
    uint32_t m3 = (mant + (1u << 19u)) >> 20u;
    if (m3 >= 8u) { m3 = 0u; e_biased++; }
    if (e_biased >= 15u && m3 >= 7u) { e_biased = 15u; m3 = 6u; }
    return static_cast<uint8_t>(sign | (e_biased << 3u) | (m3 & 7u));
}

// ============================================================================
// 4b. Batched FP8-MLA + UE8M0 Block-32 Paged KV Write Kernel (594 B/tok, 0 spills!)
//     192 threads = 6 warps; each warp quantizes 3 blocks of 32 dims -> 18 blocks = 576 dims!
// ============================================================================
__global__ __launch_bounds__(192, 4)
void batched_mla_kv_write_fp8_kernel(
    const __nv_bfloat16* __restrict__ src_kv_rows,  // [B, 576]
    const uint32_t* __restrict__ src_row_indices,   // [num_writes]
    const uint32_t* __restrict__ dst_phys_pages,    // [num_writes]
    const uint32_t* __restrict__ dst_page_offs,     // [num_writes]
    uint32_t num_writes,
    uint32_t mla_layer,
    uint32_t num_mla_layers,
    uint32_t rank,
    uint32_t world_size,
    uint32_t gpu_kv_pages_cap,
    uint8_t* __restrict__ mla_kv_slab_fp8)          // [local_pages, num_mla_layers, 256, 594]
{
    uint32_t wi = blockIdx.x;
    if (wi >= num_writes) return;

    uint32_t srow  = src_row_indices[wi];
    uint32_t gpage = dst_phys_pages[wi];
    uint32_t off   = dst_page_offs[wi];
    if (off >= SCHED_PAGE_TOKENS) return;
    uint32_t local_page;
    if (!sched_page_decode_local(gpage, 0u, rank, world_size, true, &local_page)) return;
    if (local_page >= gpu_kv_pages_cap) return;

    uint32_t warp = threadIdx.x >> 5u;  // 0..5
    uint32_t lane = threadIdx.x & 31u;  // 0..31

    const __nv_bfloat16* sp = src_kv_rows + uint64_t(srow) * CTX_V6_MLA_DIM;
    uint64_t dst_tok = ((uint64_t(local_page) * num_mla_layers + mla_layer) * SCHED_PAGE_TOKENS + off);
    uint8_t* dp = mla_kv_slab_fp8 + dst_tok * SCHED_KV_FP8_MLA_BYTES;

#pragma unroll
    for (uint32_t bi = 0u; bi < 3u; bi++) {
        uint32_t blk = warp * 3u + bi;  // 0..17 (18 blocks x 32 dims = 576!)
        float v = __bfloat162float(sp[blk * 32u + lane]);
        float amax = warp_max_f32(fabsf(v));
        uint8_t ue8m0 = 127u;
        float inv_scale = 1.0f;
        if (amax > 0.0f) {
            int e = static_cast<int>(ceilf(log2f(amax * (1.0f / 448.0f))));
            int biased = e + 127;
            if (biased < 1) biased = 1;
            if (biased > 254) biased = 254;
            ue8m0 = static_cast<uint8_t>(biased);
            inv_scale = ldexpf(1.0f, 127 - biased);
        }
        dp[blk * 32u + lane] = f32_to_fp8_e4m3_rn(v * inv_scale);
        if (lane == 0u) {
            dp[CTX_V6_MLA_DIM + blk] = ue8m0;
        }
    }
}

// ============================================================================
// 5. Split-V=4 Single-Read Heterogeneous Batched KDA + Fused O-Norm Quant (0 spills!)
//    64*C CTAs (4 V-column slices x 16 heads x C sequences): reads kda_state ONCE into
//    s_cur[32] registers, supports in_slot == out_slot, writes kda_y_f32[B, 2048].
// ============================================================================
#if KIMI_KDA_DECODE_OPT
__device__ __forceinline__ void batched_kda_splitv_opt_row(
    uint32_t buf, uint32_t r, uint32_t k, uint32_t count,
    uint32_t h, uint32_t tid, uint32_t warp, uint32_t lane,
    uint32_t ch, uint32_t vcol, uint32_t kbase,
    uint32_t out_slot, uint64_t state_slot_stride, uint64_t state_layer_stride, uint32_t layer,
    float qv, float kv, float vv, float dtb, float a_exp,
    const __nv_bfloat16* __restrict__ fb_raw,
    const __nv_bfloat16* __restrict__ b_raw,
    const uint32_t* __restrict__ row_in_slots,
    const uint32_t* __restrict__ row_out_slots,
    float* __restrict__ kda_state_slab,
    float* __restrict__ kda_y_f32,
    float (&s_cur)[32],
    float (&sm_q)[2][SCHED_KDA_HEAD_DIM], float (&sm_k)[2][SCHED_KDA_HEAD_DIM],
    float (&sm_v)[2][SCHED_KDA_HEAD_DIM], float (&sm_dec)[2][SCHED_KDA_HEAD_DIM],
    float (&sm_red_q)[2][4], float (&sm_red_k)[2][4],
    float (&sm_q_inv)[2], float (&sm_k_inv)[2],
    float (&sm_part)[2][4][33], float (&sm_y)[2][4][33])
{
    float qsq = warp_sum_f32(qv * qv);
    float ksq = warp_sum_f32(kv * kv);
    if (lane == 0u) {
        sm_red_q[buf][warp] = qsq;
        sm_red_k[buf][warp] = ksq;
    }
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 4u) ? sm_red_q[buf][lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_q_inv[buf] = rsqrtf(t * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f));
    } else if (warp == 1u) {
        float t = (lane < 4u) ? sm_red_k[buf][lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_k_inv[buf] = rsqrtf(t * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f)) * INV_SQRT128;
    }
    __syncthreads();
    float q_inv = sm_q_inv[buf];
    float k_inv = sm_k_inv[buf];

    float fb      = __bfloat162float(fb_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch]) + dtb;
    float dec_log = (1.0f / (1.0f + expf(-(fb * a_exp)))) * KIMI_GATE_LB;
    float rate    = 1.0f / (1.0f + expf(-__bfloat162float(b_raw[uint64_t(r) * SCHED_KDA_HEADS_TP6 + h])));

    sm_q[buf][tid]   = qv * q_inv * (1.0f / 128.0f);
    sm_k[buf][tid]   = kv * k_inv;
    sm_v[buf][tid]   = vv;
    sm_dec[buf][tid] = expf(dec_log);
    __syncthreads();

    const float4* dec4 = reinterpret_cast<const float4*>(&sm_dec[buf][kbase]);
    const float4* k4   = reinterpret_cast<const float4*>(&sm_k[buf][kbase]);
    const float4* q4   = reinterpret_cast<const float4*>(&sm_q[buf][kbase]);
    float pred_part = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; j++) {
        const float4 dv4 = dec4[j];
        const float4 kv4 = k4[j];
        const float d0 = s_cur[j * 4u + 0u] * dv4.x;
        const float d1 = s_cur[j * 4u + 1u] * dv4.y;
        const float d2 = s_cur[j * 4u + 2u] * dv4.z;
        const float d3 = s_cur[j * 4u + 3u] * dv4.w;
        s_cur[j * 4u + 0u] = d0;
        s_cur[j * 4u + 1u] = d1;
        s_cur[j * 4u + 2u] = d2;
        s_cur[j * 4u + 3u] = d3;
        pred_part = fmaf(kv4.x, d0, pred_part);
        pred_part = fmaf(kv4.y, d1, pred_part);
        pred_part = fmaf(kv4.z, d2, pred_part);
        pred_part = fmaf(kv4.w, d3, pred_part);
    }
    sm_part[buf][warp][lane] = pred_part;
    __syncthreads();

    float pred_v  = sm_part[buf][0][lane] + sm_part[buf][1][lane] +
                    sm_part[buf][2][lane] + sm_part[buf][3][lane];
    float delta_v = (sm_v[buf][vcol] - pred_v) * rate;

    float y_part = 0.0f;
    const bool skip_s_store =
        (k + 1u < count) && (out_slot == row_in_slots[r + 1u]) && (out_slot == row_out_slots[r + 1u]);
    float* s_out = kda_state_slab + uint64_t(out_slot) * state_slot_stride +
                   uint64_t(layer) * state_layer_stride + uint64_t(h) * 16384u;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; j++) {
        const float4 kv4 = k4[j];
        const float4 qv4 = q4[j];
        const float n0 = fmaf(kv4.x, delta_v, s_cur[j * 4u + 0u]);
        const float n1 = fmaf(kv4.y, delta_v, s_cur[j * 4u + 1u]);
        const float n2 = fmaf(kv4.z, delta_v, s_cur[j * 4u + 2u]);
        const float n3 = fmaf(kv4.w, delta_v, s_cur[j * 4u + 3u]);
        s_cur[j * 4u + 0u] = n0;
        s_cur[j * 4u + 1u] = n1;
        s_cur[j * 4u + 2u] = n2;
        s_cur[j * 4u + 3u] = n3;
        if (!skip_s_store) {
            const uint32_t kr0 = kbase + j * 4u;
            s_out[(kr0 + 0u) * SCHED_KDA_HEAD_DIM + vcol] = n0;
            s_out[(kr0 + 1u) * SCHED_KDA_HEAD_DIM + vcol] = n1;
            s_out[(kr0 + 2u) * SCHED_KDA_HEAD_DIM + vcol] = n2;
            s_out[(kr0 + 3u) * SCHED_KDA_HEAD_DIM + vcol] = n3;
        }
        y_part = fmaf(qv4.x, n0, y_part);
        y_part = fmaf(qv4.y, n1, y_part);
        y_part = fmaf(qv4.z, n2, y_part);
        y_part = fmaf(qv4.w, n3, y_part);
    }
    sm_y[buf][warp][lane] = y_part;
    __syncthreads();

    if (warp == 0u) {
        float y_val = sm_y[buf][0][lane] + sm_y[buf][1][lane] +
                      sm_y[buf][2][lane] + sm_y[buf][3][lane];
        kda_y_f32[uint64_t(r) * KIMI_KDA_OUT_TP6 + h * SCHED_KDA_HEAD_DIM + vcol] = y_val;
    }
}
#endif

__global__ __launch_bounds__(128, 2)
void batched_kda_splitv_step_quant_kernel(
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
    const __nv_bfloat16* __restrict__ fb_raw,
    const __nv_bfloat16* __restrict__ b_raw,
    const __nv_bfloat16* __restrict__ conv_q,
    const __nv_bfloat16* __restrict__ conv_k,
    const __nv_bfloat16* __restrict__ conv_v,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    float* __restrict__ kda_state_slab,
    __nv_bfloat16* __restrict__ kda_conv_slab,
    float* __restrict__ kda_y_f32)
{
    uint32_t vs = blockIdx.x;   // 0..3 (32 V-cols)
    uint32_t h  = blockIdx.y;   // 0..15
    uint32_t si = blockIdx.z;   // 0..num_seqs-1
    if (vs >= 4u || h >= SCHED_KDA_HEADS_TP6 || si >= num_seqs) return;

    uint32_t r0    = seq_starts[si];
    uint32_t count = seq_counts[si];
    if (count == 0u) return;

    uint32_t tid   = threadIdx.x;  // 0..127
    uint32_t warp  = tid >> 5u;    // 0..3 (32 K-rows)
    uint32_t lane  = tid & 31u;    // 0..31
    uint32_t ch    = h * SCHED_KDA_HEAD_DIM + tid;
    uint32_t vcol  = vs * 32u + lane;
    uint32_t kbase = warp * 32u;

#if KIMI_KDA_DECODE_OPT
    __shared__ alignas(128) float sm_q[2][SCHED_KDA_HEAD_DIM];
    __shared__ alignas(128) float sm_k[2][SCHED_KDA_HEAD_DIM];
    __shared__ alignas(128) float sm_v[2][SCHED_KDA_HEAD_DIM];
    __shared__ alignas(128) float sm_dec[2][SCHED_KDA_HEAD_DIM];
    __shared__ float sm_red_q[2][4];
    __shared__ float sm_red_k[2][4];
    __shared__ float sm_q_inv[2];
    __shared__ float sm_k_inv[2];
    __shared__ float sm_part[2][4][33];
    __shared__ float sm_y[2][4][33];
    __shared__ int32_t sm_par[16];

    float cq[4], ck[4], cv[4];
    kimi::kda_detail::dfs_opt_load_bf16x4(conv_q + uint64_t(ch) * 4u, cq[0], cq[1], cq[2], cq[3]);
    kimi::kda_detail::dfs_opt_load_bf16x4(conv_k + uint64_t(ch) * 4u, ck[0], ck[1], ck[2], ck[3]);
    kimi::kda_detail::dfs_opt_load_bf16x4(conv_v + uint64_t(ch) * 4u, cv[0], cv[1], cv[2], cv[3]);
#else
    __shared__ float sm_q[SCHED_KDA_HEAD_DIM];
    __shared__ float sm_k[SCHED_KDA_HEAD_DIM];
    __shared__ float sm_v[SCHED_KDA_HEAD_DIM];
    __shared__ float sm_dec[SCHED_KDA_HEAD_DIM];
    __shared__ float sm_red_q[4];
    __shared__ float sm_red_k[4];
    __shared__ float sm_q_inv;
    __shared__ float sm_k_inv;
    __shared__ float sm_part[4][33];
    __shared__ float sm_y[4][33];
    __shared__ int32_t sm_par[16];

    float cq[4], ck[4], cv[4];
#pragma unroll
    for (uint32_t w = 0u; w < 4u; w++) {
        cq[w] = __bfloat162float(conv_q[uint64_t(ch) * 4u + w]);
        ck[w] = __bfloat162float(conv_k[uint64_t(ch) * 4u + w]);
        cv[w] = __bfloat162float(conv_v[uint64_t(ch) * 4u + w]);
    }
#endif
    float dtb   = dt_bias[ch];
    float a_exp = expf(a_log[h]);

    const uint64_t state_layer_stride = uint64_t(SCHED_KDA_STATE_FLOATS);
    const uint64_t state_slot_stride  = uint64_t(num_kda_layers) * state_layer_stride;
    const uint64_t conv_layer_stride  = uint64_t(SCHED_KDA_CONV_ELEMS);
    const uint64_t conv_slot_stride   = uint64_t(num_kda_layers) * conv_layer_stride;

    uint32_t first_in_slot = row_in_slots[r0];
    const __nv_bfloat16* c_in0 =
        kda_conv_slab + uint64_t(first_in_slot) * conv_slot_stride + uint64_t(layer) * conv_layer_stride;
    float hq0 = __bfloat162float(c_in0[0u * KIMI_KDA_OUT_TP6 + ch]);
    float hq1 = __bfloat162float(c_in0[1u * KIMI_KDA_OUT_TP6 + ch]);
    float hq2 = __bfloat162float(c_in0[2u * KIMI_KDA_OUT_TP6 + ch]);
    float hk0 = __bfloat162float(c_in0[3u * KIMI_KDA_OUT_TP6 + ch]);
    float hk1 = __bfloat162float(c_in0[4u * KIMI_KDA_OUT_TP6 + ch]);
    float hk2 = __bfloat162float(c_in0[5u * KIMI_KDA_OUT_TP6 + ch]);
    float hv0 = __bfloat162float(c_in0[6u * KIMI_KDA_OUT_TP6 + ch]);
    float hv1 = __bfloat162float(c_in0[7u * KIMI_KDA_OUT_TP6 + ch]);
    float hv2 = __bfloat162float(c_in0[8u * KIMI_KDA_OUT_TP6 + ch]);

    const float init_hq0 = hq0, init_hq1 = hq1, init_hq2 = hq2;
    const float init_hk0 = hk0, init_hk1 = hk1, init_hk2 = hk2;
    const float init_hv0 = hv0, init_hv1 = hv1, init_hv2 = hv2;
    if (tid == 0u && count > 1u && count <= 16u) {
        for (uint32_t j = 0u; j < count; j++) {
            uint32_t in_s = row_in_slots[r0 + j];
            int32_t p = -1;
            if (j > 0u && in_s != first_in_slot) {
                for (int32_t pj = int32_t(j) - 1; pj >= 0; pj--) {
                    if (row_out_slots[r0 + uint32_t(pj)] == in_s) { p = pj; break; }
                }
            }
            sm_par[j] = p;
        }
    }
    __syncthreads();

    const float* s_init = kda_state_slab + uint64_t(first_in_slot) * state_slot_stride +
                          uint64_t(layer) * state_layer_stride + uint64_t(h) * 16384u;
    float s_cur[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) {
        s_cur[i] = s_init[(kbase + i) * SCHED_KDA_HEAD_DIM + vcol];
    }

    for (uint32_t k = 0u; k < count; k++) {
        uint32_t r        = r0 + k;
        uint32_t in_slot  = row_in_slots[r];
        uint32_t out_slot = row_out_slots[r];
        if (k > 0u && in_slot != row_out_slots[r - 1u]) {
            if (count <= 16u) {
                // Reconstruct exact 3-lag conv history along parent chain (eliminates cross-CTA conv slab race)
                int32_t p1 = sm_par[k];
                int32_t p2 = (p1 >= 0) ? sm_par[p1] : -1;
                int32_t p3 = (p2 >= 0) ? sm_par[p2] : -1;
                auto ld_q = [&](int32_t idx) -> float { return __bfloat162float(q_raw[uint64_t(r0 + uint32_t(idx)) * KIMI_KDA_OUT_TP6 + ch]); };
                auto ld_k = [&](int32_t idx) -> float { return __bfloat162float(k_raw[uint64_t(r0 + uint32_t(idx)) * KIMI_KDA_OUT_TP6 + ch]); };
                auto ld_v = [&](int32_t idx) -> float { return __bfloat162float(v_raw[uint64_t(r0 + uint32_t(idx)) * KIMI_KDA_OUT_TP6 + ch]); };
                if (p1 < 0) {
                    hq0 = init_hq0; hq1 = init_hq1; hq2 = init_hq2;
                    hk0 = init_hk0; hk1 = init_hk1; hk2 = init_hk2;
                    hv0 = init_hv0; hv1 = init_hv1; hv2 = init_hv2;
                } else if (p2 < 0) {
                    hq0 = init_hq1; hq1 = init_hq2; hq2 = ld_q(p1);
                    hk0 = init_hk1; hk1 = init_hk2; hk2 = ld_k(p1);
                    hv0 = init_hv1; hv1 = init_hv2; hv2 = ld_v(p1);
                } else if (p3 < 0) {
                    hq0 = init_hq2; hq1 = ld_q(p2); hq2 = ld_q(p1);
                    hk0 = init_hk2; hk1 = ld_k(p2); hk2 = ld_k(p1);
                    hv0 = init_hv2; hv1 = ld_v(p2); hv2 = ld_v(p1);
                } else {
                    hq0 = ld_q(p3); hq1 = ld_q(p2); hq2 = ld_q(p1);
                    hk0 = ld_k(p3); hk1 = ld_k(p2); hk2 = ld_k(p1);
                    hv0 = ld_v(p3); hv1 = ld_v(p2); hv2 = ld_v(p1);
                }
            } else {
                const __nv_bfloat16* c_in =
                    kda_conv_slab + uint64_t(in_slot) * conv_slot_stride + uint64_t(layer) * conv_layer_stride;
                hq0 = __bfloat162float(c_in[0u * KIMI_KDA_OUT_TP6 + ch]);
                hq1 = __bfloat162float(c_in[1u * KIMI_KDA_OUT_TP6 + ch]);
                hq2 = __bfloat162float(c_in[2u * KIMI_KDA_OUT_TP6 + ch]);
                hk0 = __bfloat162float(c_in[3u * KIMI_KDA_OUT_TP6 + ch]);
                hk1 = __bfloat162float(c_in[4u * KIMI_KDA_OUT_TP6 + ch]);
                hk2 = __bfloat162float(c_in[5u * KIMI_KDA_OUT_TP6 + ch]);
                hv0 = __bfloat162float(c_in[6u * KIMI_KDA_OUT_TP6 + ch]);
                hv1 = __bfloat162float(c_in[7u * KIMI_KDA_OUT_TP6 + ch]);
                hv2 = __bfloat162float(c_in[8u * KIMI_KDA_OUT_TP6 + ch]);
            }
            const float* s_reload = kda_state_slab + uint64_t(in_slot) * state_slot_stride +
                                    uint64_t(layer) * state_layer_stride + uint64_t(h) * 16384u;
#pragma unroll
            for (uint32_t i = 0u; i < 32u; i++) {
                s_cur[i] = s_reload[(kbase + i) * SCHED_KDA_HEAD_DIM + vcol];
            }
        }

        __nv_bfloat16 rq_b = q_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
        __nv_bfloat16 rk_b = k_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
        __nv_bfloat16 rv_b = v_raw[uint64_t(r) * KIMI_KDA_OUT_TP6 + ch];
        float rq = __bfloat162float(rq_b);
        float rk = __bfloat162float(rk_b);
        float rv = __bfloat162float(rv_b);

        float qv = silu_f32(hq0 * cq[0] + hq1 * cq[1] + hq2 * cq[2] + rq * cq[3]);
        float kv = silu_f32(hk0 * ck[0] + hk1 * ck[1] + hk2 * ck[2] + rk * ck[3]);
        float vv = silu_f32(hv0 * cv[0] + hv1 * cv[1] + hv2 * cv[2] + rv * cv[3]);

        // Advance conv taps in registers for next token in linear chain
        hq0 = hq1; hq1 = hq2; hq2 = rq;
        hk0 = hk1; hk1 = hk2; hk2 = rk;
        hv0 = hv1; hv1 = hv2; hv2 = rv;

        // If writing to a distinct non-aliased slot, vs==0 writes conv directly;
        // if out_slot == first_in_slot, Pass 2 updates conv cleanly with zero WAR race!
        if (vs == 0u && out_slot != first_in_slot) {
            __nv_bfloat16* c_out =
                kda_conv_slab + uint64_t(out_slot) * conv_slot_stride + uint64_t(layer) * conv_layer_stride;
            c_out[0u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq0);
            c_out[1u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq1);
            c_out[2u * KIMI_KDA_OUT_TP6 + ch] = rq_b;
            c_out[3u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk0);
            c_out[4u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk1);
            c_out[5u * KIMI_KDA_OUT_TP6 + ch] = rk_b;
            c_out[6u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv0);
            c_out[7u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv1);
            c_out[8u * KIMI_KDA_OUT_TP6 + ch] = rv_b;
        }

#if KIMI_KDA_DECODE_OPT
        batched_kda_splitv_opt_row(
            k & 1u, r, k, count, h, tid, warp, lane, ch, vcol, kbase,
            out_slot, state_slot_stride, state_layer_stride, layer,
            qv, kv, vv, dtb, a_exp, fb_raw, b_raw, row_in_slots, row_out_slots,
            kda_state_slab, kda_y_f32, s_cur,
            sm_q, sm_k, sm_v, sm_dec, sm_red_q, sm_red_k, sm_q_inv, sm_k_inv, sm_part, sm_y);
#else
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
        float rate    = 1.0f / (1.0f + expf(-__bfloat162float(b_raw[uint64_t(r) * SCHED_KDA_HEADS_TP6 + h])));

        sm_q[tid]   = qv * q_inv * (1.0f / 128.0f);
        sm_k[tid]   = kv * k_inv;
        sm_v[tid]   = vv;
        sm_dec[tid] = expf(dec_log);
        __syncthreads();

        float pred_part = 0.0f;
#pragma unroll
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

        float y_part = 0.0f;
        const bool skip_s_store =
            (k + 1u < count) && (out_slot == row_in_slots[r + 1u]) && (out_slot == row_out_slots[r + 1u]);
        float* s_out = kda_state_slab + uint64_t(out_slot) * state_slot_stride +
                       uint64_t(layer) * state_layer_stride + uint64_t(h) * 16384u;
#pragma unroll
        for (uint32_t i = 0u; i < 32u; i++) {
            uint32_t kr = kbase + i;
            float s_new = fmaf(sm_k[kr], delta_v, s_cur[i]);
            s_cur[i] = s_new;
            if (!skip_s_store) s_out[kr * SCHED_KDA_HEAD_DIM + vcol] = s_new;
            y_part = fmaf(sm_q[kr], s_new, y_part);
        }
        sm_y[warp][lane] = y_part;
        __syncthreads();

        if (warp == 0u) {
            float y_val = sm_y[0][lane] + sm_y[1][lane] + sm_y[2][lane] + sm_y[3][lane];
            kda_y_f32[uint64_t(r) * KIMI_KDA_OUT_TP6 + h * SCHED_KDA_HEAD_DIM + vcol] = y_val;
        }
        __syncthreads();
#endif
    }
}

__device__ __forceinline__ void kda_output(
    const float* kda_y_f32, const __nv_bfloat16* g_raw, const __nv_bfloat16* o_norm,
    __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_fp8_scales, uint32_t r, uint32_t h) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    const uint64_t idx = uint64_t(r) * KIMI_KDA_OUT_TP6 + h * SCHED_KDA_HEAD_DIM + tid;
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

    float on_w    = __bfloat162float(o_norm[tid]);
    float g_sig   = 1.0f / (1.0f + expf(-__bfloat162float(g_raw[idx])));
    float final_y = (y_val * sm_y_inv * on_w) * g_sig;

    out_bf16[idx] = __float2bfloat16_rn(final_y);
    if (out_fp8) {
        float amax = warp_max_f32(fabsf(final_y));
        uint32_t sb = kimi::act_scale_ue8m0(amax);
        out_fp8[idx] = kimi::quant_e4m3_byte(final_y, sb);
        if (lane == 0u && out_fp8_scales) {
            out_fp8_scales[uint64_t(r) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + warp] = static_cast<uint8_t>(sb);
        }
    }
}

__global__ __launch_bounds__(128, 4)
void batched_kda_onorm_gate_quant_kernel(
    const float* __restrict__ kda_y_f32,
    const __nv_bfloat16* __restrict__ g_raw,
    const __nv_bfloat16* __restrict__ o_norm,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_fp8_scales,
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
    __nv_bfloat16* __restrict__ kda_conv_slab,
    uint32_t total_rows)
{
    uint32_t h = blockIdx.x;
    uint32_t r = blockIdx.y;
    if (h >= SCHED_KDA_HEADS_TP6 || r >= total_rows) return;

    uint32_t tid  = threadIdx.x;
    uint32_t ch   = h * SCHED_KDA_HEAD_DIM + tid;
    uint64_t idx  = uint64_t(r) * KIMI_KDA_OUT_TP6 + ch;

    kda_output(kda_y_f32, g_raw, o_norm, out_bf16, out_fp8, out_fp8_scales, r, h);

    // Safe WAR-race-free conv shift ONLY on the tail row of sequences running in-place!
    bool is_tail = false;
    uint32_t tail_r0 = r;
    uint32_t tail_cnt = 1u;
    for (uint32_t si = 0u; si < num_seqs; si++) {
        uint32_t rs = seq_starts[si];
        uint32_t rc = seq_counts[si];
        if (rc > 0u && r == rs + rc - 1u) {
            is_tail  = true;
            tail_r0  = rs;
            tail_cnt = rc;
            break;
        }
    }
    if (is_tail) {
        uint32_t out_slot = row_out_slots[r];
        uint32_t in_slot0 = row_in_slots[tail_r0];
        if (out_slot == in_slot0) {
            const uint64_t conv_layer_stride = uint64_t(SCHED_KDA_CONV_ELEMS);
            const uint64_t conv_slot_stride  = uint64_t(num_kda_layers) * conv_layer_stride;
            __nv_bfloat16* c =
                kda_conv_slab + uint64_t(out_slot) * conv_slot_stride + uint64_t(layer) * conv_layer_stride;
            if (tail_cnt == 1u) {
                __nv_bfloat16 q1 = c[1u * KIMI_KDA_OUT_TP6 + ch], q2 = c[2u * KIMI_KDA_OUT_TP6 + ch];
                __nv_bfloat16 k1 = c[4u * KIMI_KDA_OUT_TP6 + ch], k2 = c[5u * KIMI_KDA_OUT_TP6 + ch];
                __nv_bfloat16 v1 = c[7u * KIMI_KDA_OUT_TP6 + ch], v2 = c[8u * KIMI_KDA_OUT_TP6 + ch];
                c[0u * KIMI_KDA_OUT_TP6 + ch] = q1; c[1u * KIMI_KDA_OUT_TP6 + ch] = q2;
                c[2u * KIMI_KDA_OUT_TP6 + ch] = q_raw[idx];
                c[3u * KIMI_KDA_OUT_TP6 + ch] = k1; c[4u * KIMI_KDA_OUT_TP6 + ch] = k2;
                c[5u * KIMI_KDA_OUT_TP6 + ch] = k_raw[idx];
                c[6u * KIMI_KDA_OUT_TP6 + ch] = v1; c[7u * KIMI_KDA_OUT_TP6 + ch] = v2;
                c[8u * KIMI_KDA_OUT_TP6 + ch] = v_raw[idx];
            } else if (tail_cnt == 2u) {
                __nv_bfloat16 q2 = c[2u * KIMI_KDA_OUT_TP6 + ch];
                __nv_bfloat16 k2 = c[5u * KIMI_KDA_OUT_TP6 + ch];
                __nv_bfloat16 v2 = c[8u * KIMI_KDA_OUT_TP6 + ch];
                uint64_t p0 = uint64_t(r - 1u) * KIMI_KDA_OUT_TP6 + ch;
                c[0u * KIMI_KDA_OUT_TP6 + ch] = q2; c[1u * KIMI_KDA_OUT_TP6 + ch] = q_raw[p0];
                c[2u * KIMI_KDA_OUT_TP6 + ch] = q_raw[idx];
                c[3u * KIMI_KDA_OUT_TP6 + ch] = k2; c[4u * KIMI_KDA_OUT_TP6 + ch] = k_raw[p0];
                c[5u * KIMI_KDA_OUT_TP6 + ch] = k_raw[idx];
                c[6u * KIMI_KDA_OUT_TP6 + ch] = v2; c[7u * KIMI_KDA_OUT_TP6 + ch] = v_raw[p0];
                c[8u * KIMI_KDA_OUT_TP6 + ch] = v_raw[idx];
            } else {
                uint64_t p0 = uint64_t(r - 2u) * KIMI_KDA_OUT_TP6 + ch;
                uint64_t p1 = uint64_t(r - 1u) * KIMI_KDA_OUT_TP6 + ch;
                c[0u * KIMI_KDA_OUT_TP6 + ch] = q_raw[p0]; c[1u * KIMI_KDA_OUT_TP6 + ch] = q_raw[p1];
                c[2u * KIMI_KDA_OUT_TP6 + ch] = q_raw[idx];
                c[3u * KIMI_KDA_OUT_TP6 + ch] = k_raw[p0]; c[4u * KIMI_KDA_OUT_TP6 + ch] = k_raw[p1];
                c[5u * KIMI_KDA_OUT_TP6 + ch] = k_raw[idx];
                c[6u * KIMI_KDA_OUT_TP6 + ch] = v_raw[p0]; c[7u * KIMI_KDA_OUT_TP6 + ch] = v_raw[p1];
                c[8u * KIMI_KDA_OUT_TP6 + ch] = v_raw[idx];
            }
        }
    }
}

// ============================================================================
// 6. Single-Launch Fused Multi-Layer MLA + DSA KV Write (0 spills!)
//    Grid: (num_writes, num_mla_layers), Block: 256 threads
// ============================================================================
template<class Columns>
__global__ __launch_bounds__(256, 4)
void batched_all_mla_dsa_kv_write_kernel(
    const __nv_bfloat16* __restrict__ d_stage_mla_all, // [num_mla_layers, stage_row_stride, 576]
    const __nv_bfloat16* __restrict__ d_stage_dsa_all, // [num_mla_layers, stage_row_stride, 128]
    uint32_t stage_row_stride,
    kimi::sched::KvWriteRows<Columns> rows,
    uint32_t num_writes,
    uint32_t num_mla_layers,
    uint32_t rank,
    uint32_t world_size,
    uint32_t gpu_kv_pages_cap,
    __nv_bfloat16* __restrict__ mla_kv_slab,
    __nv_bfloat16* __restrict__ dsa_kv_slab)
{
    uint32_t wi  = blockIdx.x;
    uint32_t ml  = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (wi >= num_writes || ml >= num_mla_layers) return;

    uint32_t gpage = rows.page[wi];
    uint32_t local_page;
    if (!sched_page_decode_local(gpage, 0u, rank, world_size, true, &local_page)) return;
    if (local_page >= gpu_kv_pages_cap) return;
    uint32_t off = rows.offset[wi];
    if (off >= SCHED_PAGE_TOKENS) return;
    uint32_t srow = rows.src[wi];

    if (mla_kv_slab && d_stage_mla_all) {
        const __nv_bfloat16* sp = d_stage_mla_all + (uint64_t(ml) * stage_row_stride + srow) * CTX_V6_MLA_DIM;
        uint64_t dst_tok = (uint64_t(local_page) * num_mla_layers + ml) * SCHED_PAGE_TOKENS + off;
        __nv_bfloat16* dp = mla_kv_slab + dst_tok * CTX_V6_MLA_DIM;
        *reinterpret_cast<uint32_t*>(dp + tid * 2u) = *reinterpret_cast<const uint32_t*>(sp + tid * 2u);
        if (tid < 32u) {
            *reinterpret_cast<uint32_t*>(dp + KIMI_KV_LATENT + tid * 2u) =
                *reinterpret_cast<const uint32_t*>(sp + KIMI_KV_LATENT + tid * 2u);
        }
    }
    if (dsa_kv_slab && d_stage_dsa_all && tid < 64u) {
        const __nv_bfloat16* sd = d_stage_dsa_all + (uint64_t(ml) * stage_row_stride + srow) * CTX_V6_DSA_DIM;
        uint64_t dst_tok = (uint64_t(local_page) * num_mla_layers + ml) * SCHED_PAGE_TOKENS + off;
        __nv_bfloat16* dd = dsa_kv_slab + dst_tok * CTX_V6_DSA_DIM;
        *reinterpret_cast<uint32_t*>(dd + tid * 2u) = *reinterpret_cast<const uint32_t*>(sd + tid * 2u);
    }
}

// ============================================================================
// 7. Single-CTA Batched KDA + O-Norm + MXFP8 Quant (0 spills!)
//    LINEAR_REDUCE=false: exact C=1 decode 4x32 partial order (((p0+p1)+p2)+p3)
//    LINEAR_REDUCE=true:  exact prefill ascending 0..127 FMA order (B > 16)
// ============================================================================
template <bool LINEAR_REDUCE>
__global__ __launch_bounds__(128, 2)
void batched_kda_step_quant_exact_kernel(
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
    if (h >= SCHED_KDA_HEADS_TP6 || si >= num_seqs) return;

    uint32_t r0    = seq_starts[si];
    uint32_t count = seq_counts[si];
    if (count == 0u) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t ch   = h * SCHED_KDA_HEAD_DIM + tid;

    __shared__ float sm_q[SCHED_KDA_HEAD_DIM];
    __shared__ float sm_k[SCHED_KDA_HEAD_DIM];
    __shared__ float sm_v[SCHED_KDA_HEAD_DIM];
    __shared__ float sm_dec[SCHED_KDA_HEAD_DIM];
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

    const uint64_t state_layer_stride = uint64_t(SCHED_KDA_STATE_FLOATS);
    const uint64_t state_slot_stride  = uint64_t(num_kda_layers) * state_layer_stride;
    const uint64_t conv_layer_stride  = uint64_t(SCHED_KDA_CONV_ELEMS);
    const uint64_t conv_slot_stride   = uint64_t(num_kda_layers) * conv_layer_stride;

    for (uint32_t k = 0u; k < count; k++) {
        uint32_t r        = r0 + k;
        uint32_t in_slot  = row_in_slots[r];
        uint32_t out_slot = row_out_slots[r];

        const __nv_bfloat16* c_in =
            kda_conv_slab + uint64_t(in_slot) * conv_slot_stride + uint64_t(layer) * conv_layer_stride;
        __nv_bfloat16* c_out =
            kda_conv_slab + uint64_t(out_slot) * conv_slot_stride + uint64_t(layer) * conv_layer_stride;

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
        float rate    = 1.0f / (1.0f + expf(-__bfloat162float(b_raw[uint64_t(r) * SCHED_KDA_HEADS_TP6 + h])));

        sm_q[tid]   = qv * q_inv * (1.0f / 128.0f);
        sm_k[tid]   = kv * k_inv;
        sm_v[tid]   = vv;
        sm_dec[tid] = expf(dec_log);
        __syncthreads();

        const float* s_in = kda_state_slab + uint64_t(in_slot) * state_slot_stride +
                            uint64_t(layer) * state_layer_stride + uint64_t(h) * 16384u;
        float* s_out      = kda_state_slab + uint64_t(out_slot) * state_slot_stride +
                            uint64_t(layer) * state_layer_stride + uint64_t(h) * 16384u;

        float pred_v = 0.0f;
        if constexpr (LINEAR_REDUCE) {
            for (uint32_t i = 0u; i < SCHED_KDA_HEAD_DIM; i++) {
                float s_ij = s_in[i * SCHED_KDA_HEAD_DIM + tid] * sm_dec[i];
                pred_v = fmaf(sm_k[i], s_ij, pred_v);
            }
        } else {
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll 4
            for (uint32_t i = 0u; i < 32u; i++) {
                p0 = fmaf(sm_k[0u  + i], s_in[(0u  + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[0u  + i], p0);
                p1 = fmaf(sm_k[32u + i], s_in[(32u + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[32u + i], p1);
                p2 = fmaf(sm_k[64u + i], s_in[(64u + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[64u + i], p2);
                p3 = fmaf(sm_k[96u + i], s_in[(96u + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[96u + i], p3);
            }
            pred_v = ((p0 + p1) + p2) + p3;
        }
        float delta_v = (sm_v[tid] - pred_v) * rate;

        float y_val = 0.0f;
        if constexpr (LINEAR_REDUCE) {
            for (uint32_t i = 0u; i < SCHED_KDA_HEAD_DIM; i++) {
                float s_new = fmaf(sm_k[i], delta_v, s_in[i * SCHED_KDA_HEAD_DIM + tid] * sm_dec[i]);
                s_out[i * SCHED_KDA_HEAD_DIM + tid] = s_new;
                y_val = fmaf(sm_q[i], s_new, y_val);
            }
        } else {
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
#pragma unroll 4
            for (uint32_t i = 0u; i < 32u; i++) {
                float s0 = fmaf(sm_k[0u  + i], delta_v, s_in[(0u  + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[0u  + i]);
                float s1 = fmaf(sm_k[32u + i], delta_v, s_in[(32u + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[32u + i]);
                float s2 = fmaf(sm_k[64u + i], delta_v, s_in[(64u + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[64u + i]);
                float s3 = fmaf(sm_k[96u + i], delta_v, s_in[(96u + i) * SCHED_KDA_HEAD_DIM + tid] * sm_dec[96u + i]);
                s_out[(0u  + i) * SCHED_KDA_HEAD_DIM + tid] = s0;
                s_out[(32u + i) * SCHED_KDA_HEAD_DIM + tid] = s1;
                s_out[(64u + i) * SCHED_KDA_HEAD_DIM + tid] = s2;
                s_out[(96u + i) * SCHED_KDA_HEAD_DIM + tid] = s3;
                y0 = fmaf(sm_q[0u  + i], s0, y0);
                y1 = fmaf(sm_q[32u + i], s1, y1);
                y2 = fmaf(sm_q[64u + i], s2, y2);
                y3 = fmaf(sm_q[96u + i], s3, y3);
            }
            y_val = ((y0 + y1) + y2) + y3;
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

        uint64_t idx = uint64_t(r) * KIMI_KDA_OUT_TP6 + ch;
        out_bf16[idx] = __float2bfloat16_rn(final_y);
        if (out_fp8) {
            float amax  = warp_max_f32(fabsf(final_y));
            uint32_t sb = kimi::act_scale_ue8m0(amax);
            out_fp8[idx] = kimi::quant_e4m3_byte(final_y, sb);
            if (lane == 0u && out_fp8_scales) {
                out_fp8_scales[uint64_t(r) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + warp] = static_cast<uint8_t>(sb);
            }
        }
        __syncthreads();
    }
}

template <bool LINEAR_REDUCE>
static SchedStatus launch_batched_kda_step_quant_mode(
    SchedEngine* eng,
    const uint32_t* d_row_in_slots,
    const uint32_t* d_row_out_slots,
    const uint32_t* d_seq_starts,
    const uint32_t* d_seq_counts,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t layer,
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw,
    const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q,
    const __nv_bfloat16* conv_k,
    const __nv_bfloat16* conv_v,
    const float*         dt_bias,
    const float*         a_log,
    const __nv_bfloat16* o_norm,
    __nv_bfloat16*       out_bf16,
    uint8_t*             out_fp8,
    uint8_t*             out_fp8_scales,
    cudaStream_t         stream)
{
    if (!eng || !eng->cfg.allocate_gpu_slabs || layer >= eng->cfg.num_kda_layers ||
        !d_row_in_slots || !d_row_out_slots || !d_seq_starts || !d_seq_counts || !out_bf16) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (num_seqs == 0u || total_rows == 0u) return SCHED_OK;
    dim3 g(SCHED_KDA_HEADS_TP6, num_seqs);
    batched_kda_step_quant_exact_kernel<LINEAR_REDUCE><<<g, 128, 0, stream>>>(
        d_row_in_slots, d_row_out_slots, d_seq_starts, d_seq_counts,
        num_seqs, layer, eng->cfg.num_kda_layers,
        q_raw, k_raw, v_raw, g_raw, fb_raw, b_raw,
        conv_q, conv_k, conv_v, dt_bias, a_log, o_norm,
        eng->d_kda_state_slab, eng->d_kda_conv_slab,
        out_bf16, out_fp8, out_fp8_scales);
    return (cudaGetLastError() == cudaSuccess) ? SCHED_OK : SCHED_ERR_CUDA;
}

// One-wave Tree-DFS KDA per sequence: 3 value slices x 16 heads x num_seqs CTAs. The last
// value slice of each head applies o_norm * sigmoid(g) -> BF16 + MXFP8 for the whole head
// without spinning or requiring the slices to be co-resident. Steps of at most
// KIMI_MAX_DECODE_M rows (the graphed decode path) use this kernel.
#if KIMI_KDA_DECODE_OPT
__global__ __launch_bounds__(256, 2)
void batch_tree_forward(const uint32_t* roots, const uint32_t* ids, const int32_t* parents,
                        const uint32_t* starts, const uint32_t* counts, uint32_t layers, uint32_t layer,
                        const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                        const __nv_bfloat16* fb, const __nv_bfloat16* b,
                        const __nv_bfloat16* cq, const __nv_bfloat16* ck, const __nv_bfloat16* cv,
                        const float* dt, const float* a, const float* states, const __nv_bfloat16* hist,
                        float* logs, __nv_bfloat16* histories, float* y, uint32_t* arrivals,
                        const __nv_bfloat16* g, const __nv_bfloat16* o_norm, __nv_bfloat16* out,
                        uint8_t* fp8, uint8_t* scales, uint32_t ck_slots) {
    extern __shared__ float4 tree_ckpt[];
    __shared__ kimi::kda_detail::DfsOptShared sm;
    const uint32_t si = blockIdx.z, r = starts[si];
    const uint32_t count = counts[si] < KIMI_MAX_DECODE_M ? counts[si] : KIMI_MAX_DECODE_M;
    if (!count) return;
    const uint64_t root = uint64_t(roots[ids[si]]) * layers + layer;
    const uint32_t off = r * KIMI_KDA_OUT_TP6;
    const auto* c = hist + root * SCHED_KDA_CONV_ELEMS;
    const kimi::kda_detail::KdaTreeIo io{
        q + off, k + off, v + off, fb + off, b + r * KIMI_HEADS_TP6, cq, ck, cv, dt, a,
        c, c + 3u * KIMI_KDA_OUT_TP6, c + 6u * KIMI_KDA_OUT_TP6,
        states + root * SCHED_KDA_STATE_FLOATS, logs + r * KIMI_HEADS_TP6 * kimi::KIMI_KDA_LOG_STRIDE,
        histories + r * SCHED_KDA_CONV_ELEMS, y + off, parents + r};
    kimi::kda_detail::tree_dfs_opt_forward(sm, reinterpret_cast<float*>(tree_ckpt), ck_slots, io, count,
                                           blockIdx.x, blockIdx.y);
    const kimi::kda_detail::KdaTreeOut o{g + off, o_norm, out + off, fp8 ? fp8 + off : nullptr,
                                         scales ? scales + r * (KIMI_KDA_OUT_TP6 / 32u) : nullptr};
    kimi::kda_detail::tree_dfs_opt_finish(sm, arrivals + ids[si] * SCHED_KDA_HEADS_TP6 + blockIdx.y,
                                          y + off, o, count, blockIdx.y);
}
#else
__global__ __launch_bounds__(128, 2)
void batch_tree_forward(const uint32_t* roots, const uint32_t* ids, const int32_t* parents,
                        const uint32_t* starts, const uint32_t* counts, uint32_t layers, uint32_t layer,
                        const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                        const __nv_bfloat16* fb, const __nv_bfloat16* b,
                        const __nv_bfloat16* cq, const __nv_bfloat16* ck, const __nv_bfloat16* cv,
                        const float* dt, const float* a, const float* states, const __nv_bfloat16* hist,
                        float* logs, __nv_bfloat16* histories, float* y, uint32_t* arrivals,
                        const __nv_bfloat16* g, const __nv_bfloat16* o_norm, __nv_bfloat16* out,
                        uint8_t* fp8, uint8_t* scales, uint32_t ck_slots) {
    extern __shared__ float4 tree_ckpt[];
    __shared__ kimi::kda_detail::DfsShared sm;
    const uint32_t si = blockIdx.z, r = starts[si];
    const uint32_t count = counts[si] < KIMI_MAX_DECODE_M ? counts[si] : KIMI_MAX_DECODE_M;
    if (!count) return;
    const uint64_t root = uint64_t(roots[ids[si]]) * layers + layer;
    const uint32_t off = r * KIMI_KDA_OUT_TP6;
    const auto* c = hist + root * SCHED_KDA_CONV_ELEMS;
    const kimi::kda_detail::KdaTreeIo io{
        q + off, k + off, v + off, fb + off, b + r * KIMI_HEADS_TP6, cq, ck, cv, dt, a,
        c, c + 3u * KIMI_KDA_OUT_TP6, c + 6u * KIMI_KDA_OUT_TP6,
        states + root * SCHED_KDA_STATE_FLOATS, logs + r * KIMI_HEADS_TP6 * kimi::KIMI_KDA_LOG_STRIDE,
        histories + r * SCHED_KDA_CONV_ELEMS, y + off, parents + r};
    kimi::kda_detail::tree_dfs_forward(sm, reinterpret_cast<float*>(tree_ckpt), ck_slots, io, count,
                                       blockIdx.x, blockIdx.y);
    const kimi::kda_detail::KdaTreeOut o{g + off, o_norm, out + off, fp8 ? fp8 + off : nullptr,
                                         scales ? scales + r * (KIMI_KDA_OUT_TP6 / 32u) : nullptr};
    kimi::kda_detail::tree_dfs_finish(sm, arrivals + ids[si] * SCHED_KDA_HEADS_TP6 + blockIdx.y,
                                      y + off, o, count, blockIdx.y);
}
#endif

// Wide verify steps (17..64 rows): 4 value slices x 16 heads x num_seqs CTAs. A linear
// copy longer than KIMI_MAX_DECODE_M carries its 32-column state across 16-row SMEM
// tiles, and histories use the compact 64-row q/k/v planes read by the wide commit.
__global__ __launch_bounds__(128, 2)
void batch_tree_forward_wide(const uint32_t* roots, const uint32_t* ids, const int32_t* parents,
                             const uint32_t* starts, const uint32_t* counts, uint32_t layers, uint32_t layer,
                             const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                             const __nv_bfloat16* fb, const __nv_bfloat16* b,
                             const __nv_bfloat16* cq, const __nv_bfloat16* ck, const __nv_bfloat16* cv,
                             const float* dt, const float* a, const float* states, const __nv_bfloat16* hist,
                             float* logs, __nv_bfloat16* histories, float* y, uint32_t* arrivals,
                             const __nv_bfloat16* g, const __nv_bfloat16* o_norm, __nv_bfloat16* out,
                             uint8_t* fp8, uint8_t* scales, uint32_t max_seqs, uint32_t slots,
                             uint32_t total_rows) {
    const uint32_t si = blockIdx.z, r = starts[si], count = counts[si], id = ids[si];
    // Skip malformed slices before they can index outside the row planes, roots or arrivals.
    if (!count || id >= max_seqs || r >= total_rows || count > total_rows - r ||
        count > SCHED_MAX_BATCH_ROWS) return;
    const uint32_t slot = roots[id];
    if (slot >= slots) return;
    const uint64_t root = uint64_t(slot) * layers + layer;
    const uint32_t off = r * KIMI_KDA_OUT_TP6;
    const auto* c = hist + root * SCHED_KDA_CONV_ELEMS;
    const auto* local_parents = count > KIMI_MAX_DECODE_M ? nullptr : parents + r;
    kimi::kda_detail::tree_forward<32, true>(q + off, k + off, v + off, fb + off, b + r * KIMI_HEADS_TP6,
        cq, ck, cv, dt, a, c, c + 3u * KIMI_KDA_OUT_TP6, c + 6u * KIMI_KDA_OUT_TP6,
        states + root * SCHED_KDA_STATE_FLOATS, logs + r * KIMI_HEADS_TP6 * kimi::KIMI_KDA_LOG_STRIDE,
        histories + r * KIMI_KDA_OUT_TP6, y + off, local_parents, count);

    // Publish each slice's output. The fourth CTA normalizes the entire head
    // without spinning or requiring all four CTAs to be resident together.
    __shared__ bool last_slice;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t* counter = arrivals + id * SCHED_KDA_HEADS_TP6 + blockIdx.y;
        uint32_t previous;
        asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], 3;"
                     : "=r"(previous) : "l"(counter) : "memory");
        last_slice = previous == 3u;
    }
    __syncthreads();
    if (last_slice) {
        for (uint32_t j = r; j < r + count; ++j)
            kda_output(y, g, o_norm, out, fp8, scales, j, blockIdx.y);
    }
}

// SMEM checkpoints only pay off when a single sequence owns the whole grid; with several
// sequences the 31 KiB no-checkpoint footprint keeps up to three CTAs per SM (exact replay).
static uint32_t batch_tree_ckpt_slots(uint32_t num_seqs) {
    if (num_seqs != 1u) return 0u;
    return kimi::kda_detail::dfs_checkpoint_slots(batch_tree_forward);
}

template<bool Wide>
__global__ __launch_bounds__(128, 2)
void commit_tree_logs(std::conditional_t<Wide, SchedKdaLogBatchWide, SchedKdaLogBatch> batch,
                      const float* logs, const __nv_bfloat16* histories,
                      uint64_t stride, float* states, __nv_bfloat16* conv, uint32_t layers,
                      uint32_t* roots) {
    const uint32_t layer = blockIdx.z % layers;
    const auto item = batch.seqs[blockIdx.z / layers];
    if (!item.row_mask) return;
    const uint64_t offset = uint64_t(layer) * stride;
    const float* kda_tree_log = logs + offset / sizeof(float);
    const auto* conv_tree = histories + offset / sizeof(__nv_bfloat16);
    const float* in_state = states + (uint64_t(item.in_slot) * layers + layer) * SCHED_KDA_STATE_FLOATS;
    float* out_state = states + (uint64_t(item.out_slot) * layers + layer) * SCHED_KDA_STATE_FLOATS;
    auto* conv_committed = conv + (uint64_t(item.out_slot) * layers + layer) * SCHED_KDA_CONV_ELEMS;
    uint32_t vs    = blockIdx.x;   // 0..3
    uint32_t h     = blockIdx.y;   // 0..15
    uint32_t tid   = threadIdx.x;  // 0..127
    uint32_t warp  = tid >> 5u;    // 0..3
    uint32_t lane  = tid & 31u;    // 0..31
    uint32_t vcol  = vs * 32u + lane;
    uint32_t kbase = warp * 32u;

#if KIMI_KDA_DECODE_OPT
    __shared__ kimi::kda_detail::KdaCommitOptShared sm;

    const float* s_ptr = in_state + uint64_t(h) * 16384u;
    float s_cur[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) {
        s_cur[i] = s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol];
    }

    auto remaining = static_cast<std::conditional_t<Wide, uint64_t, uint32_t>>(item.row_mask);
    uint32_t step = 0u;
    while (remaining) {
        uint32_t node = (Wide ? __ffsll(remaining) : __ffs(uint32_t(remaining))) - 1u;
        remaining &= remaining - 1u;
        const float* lp = kda_tree_log + (uint64_t(node) * KIMI_HEADS_TP6 + h) * kimi::KIMI_KDA_LOG_STRIDE;
        kimi::kda_detail::kda_commit_opt_step(sm, step & 1u, lp, s_cur, tid, warp, lane, vcol);
        step++;
    }
#else
    __shared__ float sm_k[KIMI_HEAD_DIM];
    __shared__ float sm_v[KIMI_HEAD_DIM];
    __shared__ float sm_dec[KIMI_HEAD_DIM];
    __shared__ float sm_part[4][33];

    const float* s_ptr = in_state + uint64_t(h) * 16384u;
    float s_cur[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) {
        s_cur[i] = s_ptr[(kbase + i) * KIMI_HEAD_DIM + vcol];
    }

    auto remaining = static_cast<std::conditional_t<Wide, uint64_t, uint32_t>>(item.row_mask);
    while (remaining) {
        uint32_t node = (Wide ? __ffsll(remaining) : __ffs(uint32_t(remaining))) - 1u;
        remaining &= remaining - 1u;
        const float* lp = kda_tree_log + (uint64_t(node) * KIMI_HEADS_TP6 + h) * kimi::KIMI_KDA_LOG_STRIDE;
        sm_k[tid]   = lp[tid];
        sm_v[tid]   = lp[128u + tid];
        sm_dec[tid] = lp[256u + tid];
        float rate  = lp[384u];
        __syncthreads();

        float pred_part = 0.0f;
#pragma unroll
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
#pragma unroll
        for (uint32_t i = 0u; i < 32u; i++) {
            uint32_t kr = kbase + i;
            s_cur[i] = fmaf(sm_k[kr], delta_v, s_cur[i]);
        }
        __syncthreads();
    }
#endif

#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) {
        out_state[(uint64_t(h) * 128u + kbase + i) * 128u + vcol] = s_cur[i];
    }

    if (vs == 0u && conv_tree && conv_committed) {
        const uint32_t ch = h * KIMI_HEAD_DIM + tid;
        if constexpr (Wide) {
            // Recover the trailing three inputs on the accepted path. Read old
            // lags first so in-place root promotion is safe for short paths.
            const auto* old = conv + (uint64_t(item.in_slot) * layers + layer) * SCHED_KDA_CONV_ELEMS;
            uint64_t mask = item.row_mask;
            int32_t nodes[3];
#pragma unroll
            for (int lag = 2; lag >= 0; --lag) {
                nodes[lag] = mask ? int32_t(63 - __clzll(mask)) : -1;
                if (mask) mask ^= uint64_t(1) << nodes[lag];
            }
            const uint32_t advance = min(3u, uint32_t(__popcll(item.row_mask)));
#pragma unroll
            for (uint32_t v = 0; v < 3; ++v) {
#pragma unroll
                for (uint32_t lag = 0; lag < 3; ++lag) {
                    const uint32_t dest = (3u * v + lag) * KIMI_KDA_OUT_TP6 + ch;
                    conv_committed[dest] = nodes[lag] < 0 ? old[dest + advance * KIMI_KDA_OUT_TP6] :
                        conv_tree[(v * SCHED_MAX_BATCH_ROWS + uint32_t(nodes[lag])) * KIMI_KDA_OUT_TP6 + ch];
                }
            }
        } else {
            const uint32_t leaf = 31u - __clz(uint32_t(item.row_mask));
            const auto* csrc = conv_tree + uint64_t(leaf) * SCHED_KDA_CONV_ELEMS;
#pragma unroll
            for (uint32_t r = 0; r < 9; ++r)
                conv_committed[r * KIMI_KDA_OUT_TP6 + ch] = csrc[r * KIMI_KDA_OUT_TP6 + ch];
        }
    }
    if (layer == 0 && vs == 0 && h == 0 && tid == 0) roots[item.sid] = item.out_slot;
}

}  // namespace

#if KIMI_REPL_HEAD_DEMOTE
bool SchedEngine::copy_head_page(uint32_t src, uint32_t dst) {
    static_assert(SCHED_PAGE_TOKENS % sizeof(uint4) == 0 && sizeof(CtxV6PageBounds) % sizeof(uint4) == 0);
    if (src >= gpu_kv_pages_allocated || dst >= gpu_kv_pages_allocated) return false;
    auto span = [](void* base, uint64_t bytes) { return PageSpan{static_cast<uint4*>(base), bytes / sizeof(uint4)}; };
    void* mla = d_mla_kv_slab ? static_cast<void*>(d_mla_kv_slab) : static_cast<void*>(d_mla_kv_slab_fp8);
    copy_head_page_kernel<<<192, 256>>>(span(mla, physical_plan.local_mla_page_bytes),
        span(d_dsa_kv_slab, physical_plan.local_dsa_page_bytes), span(d_kv_page_bounds, physical_plan.local_bounds_page_bytes),
        src, dst);
    return cudaGetLastError() == cudaSuccess;
}
#endif

SchedStatus kimi::sched::launch_accepted_kv(SchedEngine* eng, const SchedStagedKv& kv,
                                          const AcceptedKvRows& rows, uint32_t count, cudaStream_t stream) {
    if (!kv.mla || !eng->d_mla_kv_slab || eng->cfg.kv_precision != SCHED_KV_BF16_EXACT)
        return SCHED_ERR_INVALID_ARG;
    dim3 grid(count, eng->cfg.num_mla_layers);
    batched_all_mla_dsa_kv_write_kernel<<<grid, 256, 0, stream>>>(
        kv.mla, kv.dsa, kv.row_stride, rows, count, eng->cfg.num_mla_layers,
        eng->cfg.rank, std::max(1u, eng->cfg.world_size), eng->gpu_kv_pages_allocated,
        eng->d_mla_kv_slab, eng->d_dsa_kv_slab);
    return cudaGetLastError() == cudaSuccess ? SCHED_OK : SCHED_ERR_CUDA;
}

// Validates host descriptors before either commit kernel reads them.
template <bool Wide, typename Batch>
static SchedStatus launch_commit_tree_logs(SchedEngine* eng, const Batch* batch, uint32_t n,
                                           const float* logs, const __nv_bfloat16* histories,
                                           uint64_t layer_stride, cudaStream_t stream) {
    if (!eng || !eng->d_kda_state_slab || !batch || !logs || !histories ||
        !n || n > KIMI_MAX_DECODE_M) return SCHED_ERR_INVALID_ARG;
    constexpr size_t log_bytes = KIMI_HEADS_TP6 * kimi::KIMI_KDA_LOG_STRIDE * sizeof(float);
    constexpr size_t conv_bytes = SCHED_KDA_CONV_ELEMS * sizeof(__nv_bfloat16);
    for (uint32_t i = 0; i < n; ++i) {
        const auto& seq = batch->seqs[i];
        const uint64_t mask = seq.row_mask;
        if (seq.sid >= eng->cfg.max_seqs || seq.in_slot >= eng->cfg.kda_slab_slots ||
            seq.out_slot >= eng->cfg.kda_slab_slots || (!Wide && (mask >> KIMI_MAX_DECODE_M)))
            return SCHED_ERR_INVALID_ARG;
        if (eng->cfg.num_kda_layers > 1u && mask) {
            const uint32_t rows = 64u - static_cast<uint32_t>(__builtin_clzll(mask));
            const size_t need = Wide ? SCHED_MAX_BATCH_ROWS * (log_bytes + conv_bytes / 3u)
                                     : rows * std::max(log_bytes, conv_bytes);
            if (layer_stride % sizeof(float) || layer_stride < need) return SCHED_ERR_INVALID_ARG;
        }
    }
    const uint32_t layers = eng->cfg.num_kda_layers;
    commit_tree_logs<Wide><<<dim3(4u, KIMI_HEADS_TP6, n * layers), 128, 0, stream>>>(
        *batch, logs, histories, layer_stride, eng->d_kda_state_slab, eng->d_kda_conv_slab,
        layers, eng->arena.d_seq_kda_roots);
    return cudaGetLastError() == cudaSuccess ? SCHED_OK : SCHED_ERR_CUDA;
}

extern "C" {

SchedStatus sched_v7_launch_batched_kda_layer(
    SchedEngine* eng,
    const BatchedStepDescriptor* batch,
    uint32_t layer,
    const __nv_bfloat16* d_q_raw,
    const __nv_bfloat16* d_k_raw,
    const __nv_bfloat16* d_v_raw,
    const __nv_bfloat16* d_g_raw,
    const __nv_bfloat16* d_fb_raw,
    const __nv_bfloat16* d_b_raw,
    const __nv_bfloat16* d_conv_q,
    const __nv_bfloat16* d_conv_k,
    const __nv_bfloat16* d_conv_v,
    const float*         d_dt_bias,
    const float*         d_a_log,
    const __nv_bfloat16* d_o_norm,
    __nv_bfloat16*       d_out_bf16,
    cudaStream_t         stream)
{
    if (!eng || !batch || !eng->cfg.allocate_gpu_slabs || layer >= eng->cfg.num_kda_layers) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (batch->num_rows == 0u || batch->num_seqs == 0u) return SCHED_OK;

    // Upload per-sequence slice starts/counts into arena scratch
    uint32_t h_starts[SCHED_MAX_SEQS];
    uint32_t h_counts[SCHED_MAX_SEQS];
    for (uint32_t i = 0u; i < batch->num_seqs; i++) {
        h_starts[i] = batch->seqs[i].row_start;
        h_counts[i] = batch->seqs[i].row_count;
    }
    if (cudaMemcpyAsync(eng->arena.d_swap_seqs,  h_starts, batch->num_seqs * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->arena.d_swap_slots, h_counts, batch->num_seqs * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return SCHED_ERR_CUDA;
    }

    dim3 g(SCHED_KDA_HEADS_TP6, batch->num_seqs);
    batched_kda_heterogeneous_step_kernel<<<g, 128, 0, stream>>>(
        eng->arena.d_rows, eng->arena.d_swap_seqs, eng->arena.d_swap_slots,
        batch->num_seqs, layer, eng->cfg.num_kda_layers,
        d_q_raw, d_k_raw, d_v_raw, d_g_raw, d_fb_raw, d_b_raw,
        d_conv_q, d_conv_k, d_conv_v, d_dt_bias, d_a_log, d_o_norm,
        eng->d_kda_state_slab, eng->d_kda_conv_slab, d_out_bf16);

    return (cudaGetLastError() == cudaSuccess) ? SCHED_OK : SCHED_ERR_CUDA;
}

SchedStatus sched_v7_launch_pointer_swap_commit(
    SchedEngine* eng,
    const uint32_t* h_seq_ids,
    const uint32_t* h_new_root_slots,
    uint32_t num_swaps,
    cudaStream_t stream)
{
    if (!eng || !eng->cfg.allocate_gpu_slabs) return SCHED_ERR_INVALID_ARG;
    if (num_swaps == 0u) return SCHED_OK;
    if (num_swaps > eng->cfg.max_seqs || !h_seq_ids || !h_new_root_slots) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (cudaMemcpyAsync(eng->arena.d_swap_seqs,  h_seq_ids,        num_swaps * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->arena.d_swap_slots, h_new_root_slots, num_swaps * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return SCHED_ERR_CUDA;
    }
    batched_kda_pointer_swap_kernel<<<(num_swaps + 63u) / 64u, 64, 0, stream>>>(
        eng->arena.d_swap_seqs, eng->arena.d_swap_slots, num_swaps, eng->arena.d_seq_kda_roots);
    return (cudaGetLastError() == cudaSuccess) ? SCHED_OK : SCHED_ERR_CUDA;
}

SchedStatus sched_v7_launch_kda_slot_zero(SchedEngine* eng, uint32_t slot, cudaStream_t stream) {
    if (!eng || !eng->cfg.allocate_gpu_slabs || slot >= eng->cfg.kda_slab_slots) {
        return SCHED_ERR_INVALID_ARG;
    }
    size_t st_elems = size_t(eng->cfg.num_kda_layers) * SCHED_KDA_STATE_FLOATS;
    size_t cv_elems = size_t(eng->cfg.num_kda_layers) * SCHED_KDA_CONV_ELEMS;
    if (cudaMemsetAsync(eng->d_kda_state_slab + size_t(slot) * st_elems, 0,
                        st_elems * sizeof(float), stream) != cudaSuccess ||
        cudaMemsetAsync(eng->d_kda_conv_slab + size_t(slot) * cv_elems, 0,
                        cv_elems * sizeof(__nv_bfloat16), stream) != cudaSuccess) {
        return SCHED_ERR_CUDA;
    }
    return (cudaGetLastError() == cudaSuccess) ? SCHED_OK : SCHED_ERR_CUDA;
}

SchedStatus sched_v7_launch_kda_slot_copy(
    SchedEngine* eng, uint32_t dst_slot, uint32_t src_slot, cudaStream_t stream)
{
    if (!eng || !eng->cfg.allocate_gpu_slabs ||
        dst_slot >= eng->cfg.kda_slab_slots || src_slot >= eng->cfg.kda_slab_slots) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (dst_slot == src_slot) return SCHED_OK;
    uint64_t st_elems = uint64_t(eng->cfg.num_kda_layers) * SCHED_KDA_STATE_FLOATS;
    uint64_t cv_elems = uint64_t(eng->cfg.num_kda_layers) * SCHED_KDA_CONV_ELEMS;
    batched_kda_slot_copy_kernel<<<192, 256, 0, stream>>>(
        eng->d_kda_state_slab + uint64_t(dst_slot) * st_elems,
        eng->d_kda_state_slab + uint64_t(src_slot) * st_elems, st_elems,
        eng->d_kda_conv_slab  + uint64_t(dst_slot) * cv_elems,
        eng->d_kda_conv_slab  + uint64_t(src_slot) * cv_elems, cv_elems);
    return (cudaGetLastError() == cudaSuccess) ? SCHED_OK : SCHED_ERR_CUDA;
}

SchedStatus sched_v7_launch_batched_mla_kv_write(
    SchedEngine* eng,
    uint32_t mla_layer,
    const __nv_bfloat16* d_kv_rows,
    const uint32_t* h_row_indices,
    const uint32_t* h_phys_pages,
    const uint32_t* h_page_offs,
    uint32_t num_writes,
    cudaStream_t stream)
{
    if (!eng || !eng->cfg.allocate_gpu_slabs || !d_kv_rows || mla_layer >= eng->cfg.num_mla_layers) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (num_writes == 0u) return SCHED_OK;
    if (num_writes > eng->cfg.max_batch_rows || !h_row_indices || !h_phys_pages || !h_page_offs) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (cudaMemcpyAsync(eng->arena.d_kv_src_rows,  h_row_indices, num_writes * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->arena.d_kv_dst_pages, h_phys_pages,  num_writes * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->arena.d_kv_dst_offs,  h_page_offs,   num_writes * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return SCHED_ERR_CUDA;
    }
    uint32_t world = eng->cfg.world_size ? eng->cfg.world_size : 1u;
    if (eng->cfg.kv_precision == SCHED_KV_FP8_MLA_BF16_DSA) {
        if (!eng->d_mla_kv_slab_fp8) return SCHED_ERR_STATE;
        batched_mla_kv_write_fp8_kernel<<<num_writes, 192, 0, stream>>>(
            d_kv_rows, eng->arena.d_kv_src_rows, eng->arena.d_kv_dst_pages, eng->arena.d_kv_dst_offs,
            num_writes, mla_layer, eng->cfg.num_mla_layers, eng->cfg.rank, world,
            eng->gpu_kv_pages_allocated, eng->d_mla_kv_slab_fp8);
    } else {
        if (!eng->d_mla_kv_slab) return SCHED_ERR_STATE;
        batched_mla_kv_write_kernel<<<num_writes, 256, 0, stream>>>(
            d_kv_rows, eng->arena.d_kv_src_rows, eng->arena.d_kv_dst_pages, eng->arena.d_kv_dst_offs,
            num_writes, mla_layer, eng->cfg.num_mla_layers, eng->cfg.rank, world,
            eng->gpu_kv_pages_allocated, eng->d_mla_kv_slab);
    }
    return (cudaGetLastError() == cudaSuccess) ? SCHED_OK : SCHED_ERR_CUDA;
}

SchedStatus sched_v7_launch_batched_mla_kv_write_dev(
    SchedEngine* eng,
    uint32_t mla_layer,
    const __nv_bfloat16* d_kv_rows,
    const uint32_t* d_row_indices,
    const uint32_t* d_phys_pages,
    const uint32_t* d_page_offs,
    uint32_t num_writes,
    cudaStream_t stream)
{
    if (!eng || !eng->cfg.allocate_gpu_slabs || !d_kv_rows || mla_layer >= eng->cfg.num_mla_layers) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (num_writes == 0u) return SCHED_OK;
    if (!d_row_indices || !d_phys_pages || !d_page_offs) {
        return SCHED_ERR_INVALID_ARG;
    }
    uint32_t world = eng->cfg.world_size ? eng->cfg.world_size : 1u;
    if (eng->cfg.kv_precision == SCHED_KV_FP8_MLA_BF16_DSA) {
        if (!eng->d_mla_kv_slab_fp8) return SCHED_ERR_STATE;
        batched_mla_kv_write_fp8_kernel<<<num_writes, 192, 0, stream>>>(
            d_kv_rows, d_row_indices, d_phys_pages, d_page_offs,
            num_writes, mla_layer, eng->cfg.num_mla_layers, eng->cfg.rank, world,
            eng->gpu_kv_pages_allocated, eng->d_mla_kv_slab_fp8);
    } else {
        if (!eng->d_mla_kv_slab) return SCHED_ERR_STATE;
        batched_mla_kv_write_kernel<<<num_writes, 256, 0, stream>>>(
            d_kv_rows, d_row_indices, d_phys_pages, d_page_offs,
            num_writes, mla_layer, eng->cfg.num_mla_layers, eng->cfg.rank, world,
            eng->gpu_kv_pages_allocated, eng->d_mla_kv_slab);
    }
    return (cudaGetLastError() == cudaSuccess) ? SCHED_OK : SCHED_ERR_CUDA;
}

SchedStatus sched_v7_launch_batched_kda_tree_log(
    SchedEngine* eng,
    const uint32_t* ids,
    const int32_t* parents,
    const uint32_t* d_seq_starts,
    const uint32_t* d_seq_counts,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t layer,
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw,
    const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q,
    const __nv_bfloat16* conv_k,
    const __nv_bfloat16* conv_v,
    const float*         dt_bias,
    const float*         a_log,
    const __nv_bfloat16* o_norm,
    float*               d_kda_y_scratch,
    __nv_bfloat16*       out_bf16,
    uint8_t*             out_fp8,
    uint8_t*             out_fp8_scales,
    float* logs, __nv_bfloat16* histories, cudaStream_t stream)
{
    if (!eng || !eng->arena.d_tree_head_arrivals || layer >= eng->cfg.num_kda_layers ||
        num_seqs > eng->cfg.max_seqs || num_seqs > total_rows || total_rows > SCHED_MAX_BATCH_ROWS ||
        !ids || !parents || !d_seq_starts || !d_seq_counts || !logs || !histories ||
        !q_raw || !k_raw || !v_raw || !g_raw || !fb_raw || !b_raw || !conv_q || !conv_k || !conv_v ||
        !dt_bias || !a_log || !o_norm || !d_kda_y_scratch || !out_bf16) return SCHED_ERR_INVALID_ARG;
    if (!num_seqs || !total_rows) return SCHED_OK;
    uint32_t* arrivals = eng->arena.d_tree_head_arrivals + size_t(layer) * eng->cfg.max_seqs * SCHED_KDA_HEADS_TP6;
    if (total_rows <= KIMI_MAX_DECODE_M) {
        const uint32_t ck_slots = batch_tree_ckpt_slots(num_seqs);
        dim3 g1(kimi::kda_detail::DFS_VSLICES, SCHED_KDA_HEADS_TP6, num_seqs);
        constexpr uint32_t kBatchDfsThreads = KIMI_KDA_DECODE_OPT ? 256u : 128u;
        batch_tree_forward<<<g1, kBatchDfsThreads, kimi::kda_detail::dfs_smem_bytes(ck_slots), stream>>>(
            eng->arena.d_seq_kda_roots, ids, parents, d_seq_starts, d_seq_counts,
            eng->cfg.num_kda_layers, layer,
            q_raw, k_raw, v_raw, fb_raw, b_raw,
            conv_q, conv_k, conv_v, dt_bias, a_log,
            eng->d_kda_state_slab, eng->d_kda_conv_slab, logs, histories, d_kda_y_scratch, arrivals,
            g_raw, o_norm, out_bf16, out_fp8, out_fp8_scales, ck_slots);
    } else {
        dim3 g1(4u, SCHED_KDA_HEADS_TP6, num_seqs);
        batch_tree_forward_wide<<<g1, 128, 0, stream>>>(
            eng->arena.d_seq_kda_roots, ids, parents, d_seq_starts, d_seq_counts,
            eng->cfg.num_kda_layers, layer,
            q_raw, k_raw, v_raw, fb_raw, b_raw,
            conv_q, conv_k, conv_v, dt_bias, a_log,
            eng->d_kda_state_slab, eng->d_kda_conv_slab, logs, histories, d_kda_y_scratch, arrivals,
            g_raw, o_norm, out_bf16, out_fp8, out_fp8_scales,
            eng->cfg.max_seqs, eng->cfg.kda_slab_slots, total_rows);
    }
    return (cudaGetLastError() == cudaSuccess) ? SCHED_OK : SCHED_ERR_CUDA;
}

SchedStatus sched_v7_launch_batched_kda_commit_log(
    SchedEngine* eng, const SchedKdaLogBatch* batch, uint32_t n,
    const float* logs, const __nv_bfloat16* histories, uint64_t layer_stride, cudaStream_t stream)
{
    return launch_commit_tree_logs<false>(eng, batch, n, logs, histories, layer_stride, stream);
}

SchedStatus sched_v7_launch_kda_commit_tree_logs_wide(
    SchedEngine* eng, const SchedKdaLogBatchWide* batch, uint32_t n,
    const float* logs, const __nv_bfloat16* histories, uint64_t layer_stride, cudaStream_t stream)
{
    return launch_commit_tree_logs<true>(eng, batch, n, logs, histories, layer_stride, stream);
}

SchedStatus sched_v7_launch_batched_kda_step_quant_splitv(
    SchedEngine* eng,
    const uint32_t* d_row_in_slots,
    const uint32_t* d_row_out_slots,
    const uint32_t* d_seq_starts,
    const uint32_t* d_seq_counts,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t layer,
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw,
    const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q,
    const __nv_bfloat16* conv_k,
    const __nv_bfloat16* conv_v,
    const float*         dt_bias,
    const float*         a_log,
    const __nv_bfloat16* o_norm,
    float*               d_kda_y_scratch,
    __nv_bfloat16*       out_bf16,
    uint8_t*             out_fp8,
    uint8_t*             out_fp8_scales,
    cudaStream_t         stream)
{
    if (!eng || !eng->cfg.allocate_gpu_slabs || layer >= eng->cfg.num_kda_layers ||
        !d_row_in_slots || !d_row_out_slots || !d_seq_starts || !d_seq_counts ||
        !d_kda_y_scratch || !out_bf16) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (num_seqs == 0u || total_rows == 0u) return SCHED_OK;
    dim3 g1(4u, SCHED_KDA_HEADS_TP6, num_seqs);
    batched_kda_splitv_step_quant_kernel<<<g1, 128, 0, stream>>>(
        d_row_in_slots, d_row_out_slots, d_seq_starts, d_seq_counts,
        num_seqs, layer, eng->cfg.num_kda_layers,
        q_raw, k_raw, v_raw, fb_raw, b_raw,
        conv_q, conv_k, conv_v, dt_bias, a_log,
        eng->d_kda_state_slab, eng->d_kda_conv_slab, d_kda_y_scratch);
    dim3 g2(SCHED_KDA_HEADS_TP6, total_rows);
    batched_kda_onorm_gate_quant_kernel<<<g2, 128, 0, stream>>>(
        d_kda_y_scratch, g_raw, o_norm, out_bf16, out_fp8, out_fp8_scales,
        d_row_in_slots, d_row_out_slots, d_seq_starts, d_seq_counts, num_seqs,
        layer, eng->cfg.num_kda_layers, q_raw, k_raw, v_raw, eng->d_kda_conv_slab, total_rows);
    return (cudaGetLastError() == cudaSuccess) ? SCHED_OK : SCHED_ERR_CUDA;
}

SchedStatus sched_v7_launch_batched_all_mla_dsa_kv_write(
    SchedEngine* eng,
    const __nv_bfloat16* d_stage_mla_all,
    const __nv_bfloat16* d_stage_dsa_all,
    uint32_t stage_row_stride,
    const uint32_t* h_or_d_row_indices,
    const uint32_t* h_or_d_phys_pages,
    const uint32_t* h_or_d_page_offs,
    uint32_t num_writes,
    uint32_t ptrs_are_device,
    cudaStream_t stream)
{
    if (!eng || !eng->cfg.allocate_gpu_slabs || eng->cfg.num_mla_layers == 0u) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (num_writes == 0u) return SCHED_OK;
    if (num_writes > eng->cfg.max_batch_rows || !h_or_d_row_indices || !h_or_d_phys_pages || !h_or_d_page_offs ||
        eng->cfg.kv_precision != SCHED_KV_BF16_EXACT || !eng->d_mla_kv_slab) {
        return SCHED_ERR_INVALID_ARG;
    }
    const uint32_t* d_sr  = h_or_d_row_indices;
    const uint32_t* d_pg  = h_or_d_phys_pages;
    const uint32_t* d_off = h_or_d_page_offs;
    if (!ptrs_are_device) {
        if (cudaMemcpyAsync(eng->arena.d_kv_src_rows,  h_or_d_row_indices, num_writes * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(eng->arena.d_kv_dst_pages, h_or_d_phys_pages,  num_writes * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(eng->arena.d_kv_dst_offs,  h_or_d_page_offs,   num_writes * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return SCHED_ERR_CUDA;
        }
        d_sr  = eng->arena.d_kv_src_rows;
        d_pg  = eng->arena.d_kv_dst_pages;
        d_off = eng->arena.d_kv_dst_offs;
    }
    uint32_t world = eng->cfg.world_size ? eng->cfg.world_size : 1u;
    dim3 grid(num_writes, eng->cfg.num_mla_layers);
    batched_all_mla_dsa_kv_write_kernel<<<grid, 256, 0, stream>>>(
        d_stage_mla_all, d_stage_dsa_all, stage_row_stride,
        kimi::sched::KvWriteRows<const uint32_t*>{d_sr, d_pg, d_off}, num_writes, eng->cfg.num_mla_layers,
        eng->cfg.rank, world, eng->gpu_kv_pages_allocated,
        eng->d_mla_kv_slab, eng->d_dsa_kv_slab);
    return (cudaGetLastError() == cudaSuccess) ? SCHED_OK : SCHED_ERR_CUDA;
}

SchedStatus sched_v7_launch_batched_kda_step_quant_exact(
    SchedEngine* eng,
    const uint32_t* d_row_in_slots,
    const uint32_t* d_row_out_slots,
    const uint32_t* d_seq_starts,
    const uint32_t* d_seq_counts,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t layer,
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw,
    const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q,
    const __nv_bfloat16* conv_k,
    const __nv_bfloat16* conv_v,
    const float*         dt_bias,
    const float*         a_log,
    const __nv_bfloat16* o_norm,
    __nv_bfloat16*       out_bf16,
    uint8_t*             out_fp8,
    uint8_t*             out_fp8_scales,
    cudaStream_t         stream)
{
    return launch_batched_kda_step_quant_mode<false>(
        eng, d_row_in_slots, d_row_out_slots, d_seq_starts, d_seq_counts,
        num_seqs, total_rows, layer, q_raw, k_raw, v_raw, g_raw, fb_raw, b_raw,
        conv_q, conv_k, conv_v, dt_bias, a_log, o_norm,
        out_bf16, out_fp8, out_fp8_scales, stream);
}

SchedStatus sched_v7_launch_batched_kda_step_quant_linear(
    SchedEngine* eng,
    const uint32_t* d_row_in_slots,
    const uint32_t* d_row_out_slots,
    const uint32_t* d_seq_starts,
    const uint32_t* d_seq_counts,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t layer,
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw,
    const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q,
    const __nv_bfloat16* conv_k,
    const __nv_bfloat16* conv_v,
    const float*         dt_bias,
    const float*         a_log,
    const __nv_bfloat16* o_norm,
    __nv_bfloat16*       out_bf16,
    uint8_t*             out_fp8,
    uint8_t*             out_fp8_scales,
    cudaStream_t         stream)
{
    return launch_batched_kda_step_quant_mode<true>(
        eng, d_row_in_slots, d_row_out_slots, d_seq_starts, d_seq_counts,
        num_seqs, total_rows, layer, q_raw, k_raw, v_raw, g_raw, fb_raw, b_raw,
        conv_q, conv_k, conv_v, dt_bias, a_log, o_norm,
        out_bf16, out_fp8, out_fp8_scales, stream);
}

}  // extern "C"

#if KIMI_KDA_LINEAR_FAST_CHECK
namespace kimi {
// Check build: this translation unit's linear-schedule counters (kimi_kda_tree_dfs.cuh).
bool kda_linear_check_read_batched(unsigned long long* out) { return kda_detail::dfs_linear_check_read(out); }
}  // namespace kimi
#endif
