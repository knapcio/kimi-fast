// dspark_online_ttt.cu — Blackwell sm_121a Online Bigram/Conf Calibration + Async Rank-16 LoRA TTT
// 100% Lossless (KL = 0.0): adapts only DSpark proposal logits/hidden states; target verifier untouched.
#include "dspark_online_ttt.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>

namespace kimi::spec_boost {

namespace {

static constexpr uint64_t EMPTY_BIGRAM = 0xFFFFFFFFFFFFFFFFull;
static constexpr uint32_t BIGRAM_MASK  = SPEC_BOOST_TTT_BIGRAM_SLOTS - 1u;

__device__ __forceinline__ uint64_t dev_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// ============================================================================
// Kernel 1: r[m, j] = <A[j, 0..7168], h[m, 0..7168]>   (grid = (M, rank), block = 256)
// ============================================================================
__global__ __launch_bounds__(256) void k_ttt_project_A(
    const __nv_bfloat16* __restrict__ h,
    const float*         __restrict__ A,
    float*               __restrict__ r_out,
    uint32_t M,
    uint32_t rank)
{
    const uint32_t m = blockIdx.x;
    const uint32_t j = blockIdx.y;
    if (m >= M || j >= rank) return;

    const uint32_t tid = threadIdx.x;
    const __nv_bfloat16* h_row = h + size_t(m) * DSPARK_HIDDEN;
    const float*         a_row = A + size_t(j) * DSPARK_HIDDEN;

    // 7168 / 4 = 1792 float4 / bf16x4 groups; 256 threads -> 7 vectorized iterations each!
    const float4* a4 = reinterpret_cast<const float4*>(a_row);
    const uint2*  h4 = reinterpret_cast<const uint2*>(h_row);

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t idx = tid; idx < (DSPARK_HIDDEN / 4u); idx += 256u) {
        float4 av = a4[idx];
        uint2  hv = h4[idx];
        __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&hv.x);
        __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&hv.y);
        float2 f0 = __bfloat1622float2(b0);
        float2 f1 = __bfloat1622float2(b1);
        acc = fmaf(av.x, f0.x, acc);
        acc = fmaf(av.y, f0.y, acc);
        acc = fmaf(av.z, f1.x, acc);
        acc = fmaf(av.w, f1.y, acc);
    }

    acc = warp_sum(acc);
    __shared__ float smem[8];
    if ((tid & 31u) == 0u) smem[tid >> 5u] = acc;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[w];
        r_out[m * rank + j] = tot;
    }
}

// ============================================================================
// Kernel 2: h_out[m, d] = h_in[m, d] + lora_scale * sum_j B_h[d, j] * r[m, j]
// ============================================================================
__global__ __launch_bounds__(256) void k_ttt_add_hidden_B(
    const __nv_bfloat16* __restrict__ h_in,
    const float*         __restrict__ B_h,
    const float*         __restrict__ r_buf,
    __nv_bfloat16*       __restrict__ h_out,
    float lora_scale,
    uint32_t M,
    uint32_t rank)
{
    const uint32_t m = blockIdx.x;
    const uint32_t d = blockIdx.y * 256u + threadIdx.x;
    if (m >= M || d >= DSPARK_HIDDEN) return;

    __shared__ float s_r[SPEC_BOOST_TTT_RANK];
    if (threadIdx.x < rank) {
        s_r[threadIdx.x] = r_buf[m * rank + threadIdx.x] * lora_scale;
    }
    __syncthreads();

    const float* b_row = B_h + size_t(d) * rank;
    float delta = 0.0f;
    #pragma unroll 4
    for (uint32_t j = 0u; j < rank; ++j) {
        delta = fmaf(b_row[j], s_r[j], delta);
    }
    float base = __bfloat162float(h_in[size_t(m) * DSPARK_HIDDEN + d]);
    h_out[size_t(m) * DSPARK_HIDDEN + d] = __float2bfloat16(base + delta);
}

// ============================================================================
// Kernel 3: d_m[m, c] = lora_scale * sum_j B_m[c, j] * r[m, j]   (grid = M, block = 256)
// ============================================================================
__global__ __launch_bounds__(256) void k_ttt_expand_Bm(
    const float* __restrict__ B_m,
    const float* __restrict__ r_buf,
    float*       __restrict__ dm_out,
    float lora_scale,
    uint32_t M,
    uint32_t rank)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    __shared__ float s_r[SPEC_BOOST_TTT_RANK];
    if (threadIdx.x < rank) {
        s_r[threadIdx.x] = r_buf[m * rank + threadIdx.x] * lora_scale;
    }
    __syncthreads();

    // 512 / 256 = 2 columns per thread; scale by 1/sqrt(512) for unit-scale dot with markov_w2.
    const float inv_sqrt_mk = 0.0441941738f;
    #pragma unroll
    for (uint32_t c = threadIdx.x; c < DSPARK_MARKOV_RANK; c += 256u) {
        const float* b_row = B_m + size_t(c) * rank;
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t j = 0u; j < rank; ++j) {
            acc = fmaf(b_row[j], s_r[j], acc);
        }
        dm_out[size_t(m) * DSPARK_MARKOV_RANK + c] = acc * inv_sqrt_mk;
    }
}

// Device helper: probe L2-resident 4096-slot bigram table for (prev_tok -> next_tok).
__device__ __forceinline__ float lookup_bigram_bias(
    const BigramSlot* __restrict__ tbl,
    uint32_t prev_tok,
    uint32_t next_tok,
    uint32_t cur_step,
    float decay,
    float scale)
{
    if (!tbl || scale <= 0.0f || prev_tok >= DSPARK_VOCAB || prev_tok == DSPARK_MASK_TOKEN) return 0.0f;
    uint64_t key = (uint64_t(prev_tok) << 32) | uint64_t(next_tok);
    uint32_t idx = static_cast<uint32_t>(dev_mix64(key)) & BIGRAM_MASK;
    #pragma unroll 4
    for (uint32_t probe = 0u; probe < 12u; ++probe) {
        const BigramSlot s = tbl[(idx + probe) & BIGRAM_MASK];
        if (s.key == key) {
            uint32_t age = (cur_step >= s.stamp) ? (cur_step - s.stamp) : 0u;
            float eff = (age == 0u) ? s.score : (s.score * __powf(decay, float(age)));
            float boost = 0.45f * log1pf(fmaxf(0.0f, eff));
            return fminf(scale, boost);
        }
        if (s.key == EMPTY_BIGRAM) return 0.0f;
    }
    return 0.0f;
}

// ============================================================================
// Kernel 4: short_vals[m, k] += <d_m[m], markov_w2[id_k]> + bigram_bias(prev[m] -> id_k)
// Grid = (M, 32), Block = 256 (8 warps/block -> 1 warp per shortlist token k in 0..255!)
// ============================================================================
__global__ __launch_bounds__(256) void k_ttt_shortlist_apply(
    const float*         __restrict__ dm_buf,
    const __nv_bfloat16* __restrict__ markov_w2,
    const uint32_t*      __restrict__ short_ids,
    float*               __restrict__ short_vals,
    TokBatch16           prev_toks,
    uint32_t             has_prev_toks,
    const BigramSlot*    __restrict__ bigram_tbl,
    uint32_t bigram_step,
    float    bigram_decay,
    float    bigram_scale,
    uint32_t M,
    uint32_t full_vocab)
{
    const uint32_t m = blockIdx.x;
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t k       = blockIdx.y * 8u + warp_id;
    if (m >= M || k >= DSPARK_SHORTLIST_K) return;

    __shared__ float s_dm[DSPARK_MARKOV_RANK];
    // Load d_m[m, 0..512] once per block (2 KiB smem) only when LoRA markov_w2 path is active.
    if (dm_buf && markov_w2) {
        for (uint32_t c = threadIdx.x; c < DSPARK_MARKOV_RANK; c += 256u) {
            s_dm[c] = dm_buf[size_t(m) * DSPARK_MARKOV_RANK + c];
        }
        __syncthreads();
    }

    const uint32_t tok = short_ids[size_t(m) * DSPARK_SHORTLIST_K + k];
    if (tok >= full_vocab) return;

    float dot = 0.0f;
    if (dm_buf && markov_w2) {
        // 512 / 4 = 128 groups of 4 BF16s -> 4 iterations per 32-lane warp!
        const uint2*  w4  = reinterpret_cast<const uint2*>(markov_w2 + size_t(tok) * DSPARK_MARKOV_RANK);
        const float4* dm4 = reinterpret_cast<const float4*>(s_dm);
        #pragma unroll
        for (uint32_t idx = lane; idx < (DSPARK_MARKOV_RANK / 4u); idx += 32u) {
            uint2  wv = w4[idx];
            float4 dv = dm4[idx];
            __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
            __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
            float2 f0 = __bfloat1622float2(b0);
            float2 f1 = __bfloat1622float2(b1);
            dot = fmaf(dv.x, f0.x, dot);
            dot = fmaf(dv.y, f0.y, dot);
            dot = fmaf(dv.z, f1.x, dot);
            dot = fmaf(dv.w, f1.y, dot);
        }
        dot = warp_sum(dot);
    }

    if (lane == 0u) {
        float bounded = (dm_buf && markov_w2) ? (8.0f * tanhf(dot * 0.125f)) : 0.0f;
        float bias = has_prev_toks
                   ? lookup_bigram_bias(bigram_tbl, prev_toks.tok[m], tok, bigram_step, bigram_decay, bigram_scale)
                   : 0.0f;
        short_vals[size_t(m) * DSPARK_SHORTLIST_K + k] += (bounded + bias);
    }
}

// ============================================================================
// Kernel 5: Async TTT Forward CE + Exact Shortlist Gradient dL/d(d_m)
// Grid = N, Block = 256 (1 CTA per verified row n in 0..N-1)
// ============================================================================
__global__ __launch_bounds__(256) void k_ttt_ce_and_grad_dm(
    const float*         __restrict__ dm_buf,
    const __nv_bfloat16* __restrict__ markov_w2,
    const uint32_t*      __restrict__ short_ids,
    const float*         __restrict__ short_vals_base,
    TokBatch16           target_tokens,
    float*               __restrict__ g_dm_out,
    TttRowMetric*        __restrict__ row_metrics,
    uint32_t N,
    uint32_t full_vocab)
{
    const uint32_t n = blockIdx.x;
    if (n >= N) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    __shared__ float    s_dm[DSPARK_MARKOV_RANK];
    __shared__ uint32_t s_ids[DSPARK_SHORTLIST_K];
    __shared__ float    s_base[DSPARK_SHORTLIST_K];
    __shared__ float    s_ttt[DSPARK_SHORTLIST_K];
    __shared__ float    s_grad_k[DSPARK_SHORTLIST_K];
    __shared__ int32_t  s_tgt_k;
    __shared__ float    s_red[8];
    __shared__ float    s_max_b;
    __shared__ float    s_max_t;
    __shared__ float    s_sum_b;
    __shared__ float    s_sum_t;

    for (uint32_t c = tid; c < DSPARK_MARKOV_RANK; c += 256u) {
        s_dm[c] = dm_buf[size_t(n) * DSPARK_MARKOV_RANK + c];
    }
    const uint32_t tok_id = short_ids[size_t(n) * DSPARK_SHORTLIST_K + tid];
    const float    val_b  = short_vals_base[size_t(n) * DSPARK_SHORTLIST_K + tid];
    s_ids[tid]  = tok_id;
    s_base[tid] = val_b;
    if (tid == 0u) s_tgt_k = -1;
    __syncthreads();

    const uint32_t tgt = target_tokens.tok[n];
    if (tgt < full_vocab && tok_id == tgt) s_tgt_k = static_cast<int32_t>(tid);
    __syncthreads();

    // If target token is outside Top-256 shortlist, zero gradient & per-row metric deterministically.
    const int32_t tgt_k = s_tgt_k;
    if (tgt_k < 0) {
        for (uint32_t c = tid; c < DSPARK_MARKOV_RANK; c += 256u) {
            g_dm_out[size_t(n) * DSPARK_MARKOV_RANK + c] = 0.0f;
        }
        if (tid == 0u && row_metrics) {
            row_metrics[n] = TttRowMetric{0.0f, 0.0f, 0u, 0u, 0u};
        }
        return;
    }

    // 8 warps compute <d_m, markov_w2[s_ids[k]]> for all 256 shortlist entries (32 items/warp).
    const float4* dm4 = reinterpret_cast<const float4*>(s_dm);
    for (uint32_t k = warp_id; k < DSPARK_SHORTLIST_K; k += 8u) {
        uint32_t id = s_ids[k];
        float dot = 0.0f;
        if (id < full_vocab && markov_w2) {
            const uint2* w4 = reinterpret_cast<const uint2*>(markov_w2 + size_t(id) * DSPARK_MARKOV_RANK);
            #pragma unroll
            for (uint32_t idx = lane; idx < (DSPARK_MARKOV_RANK / 4u); idx += 32u) {
                uint2  wv = w4[idx];
                float4 dv = dm4[idx];
                __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
                __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
                float2 f0 = __bfloat1622float2(b0);
                float2 f1 = __bfloat1622float2(b1);
                dot = fmaf(dv.x, f0.x, dot);
                dot = fmaf(dv.y, f0.y, dot);
                dot = fmaf(dv.z, f1.x, dot);
                dot = fmaf(dv.w, f1.y, dot);
            }
            dot = warp_sum(dot);
        }
        if (lane == 0u) {
            float th = tanhf(dot * 0.125f);
            s_ttt[k] = s_base[k] + 8.0f * th;
            s_grad_k[k] = 1.0f - th * th;  // Exact d(8*tanh(dot/8))/d(dot) = sech^2(dot/8)
        }
    }
    __syncthreads();

    // Compute exact softmax & CE loss for both base and TTT logits (256 threads = 1/item).
    // Uses dedicated broadcast scalars (s_max_b/s_max_t/s_sum_b/s_sum_t) so warp 0 can never
    // overwrite a prior broadcast slot in s_red[] before slower warps read it!
    float vb = (s_ids[tid] < full_vocab) ? s_base[tid] : -1e30f;
    float vt = (s_ids[tid] < full_vocab) ? s_ttt[tid]  : -1e30f;

    float mb = warp_max(vb);
    if (lane == 0u) s_red[warp_id] = mb;
    __syncthreads();
    if (tid == 0u) {
        float g = s_red[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) g = fmaxf(g, s_red[w]);
        s_max_b = g;
    }
    __syncthreads();
    float max_b = s_max_b;

    float mt = warp_max(vt);
    if (lane == 0u) s_red[warp_id] = mt;
    __syncthreads();
    if (tid == 0u) {
        float g = s_red[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) g = fmaxf(g, s_red[w]);
        s_max_t = g;
    }
    __syncthreads();
    float max_t = s_max_t;

    float eb = (s_ids[tid] < full_vocab) ? expf(vb - max_b) : 0.0f;
    float et = (s_ids[tid] < full_vocab) ? expf(vt - max_t) : 0.0f;

    float sb = warp_sum(eb);
    if (lane == 0u) s_red[warp_id] = sb;
    __syncthreads();
    if (tid == 0u) {
        float g = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) g += s_red[w];
        s_sum_b = fmaxf(g, 1e-12f);
    }
    __syncthreads();
    float sum_b = s_sum_b;

    float st = warp_sum(et);
    if (lane == 0u) s_red[warp_id] = st;
    __syncthreads();
    if (tid == 0u) {
        float g = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) g += s_red[w];
        s_sum_t = fmaxf(g, 1e-12f);
    }
    __syncthreads();
    float sum_t = s_sum_t;

    // Exact chain-rule gradient w.r.t. raw dot_k: ((p_k - 1[k == tgt_k]) / N) * sech^2(dot_k / 8)
    float pt = et / sum_t;
    float d_logit = (pt - ((static_cast<int32_t>(tid) == tgt_k) ? 1.0f : 0.0f)) / float(N);
    float sech2 = s_grad_k[tid];
    s_grad_k[tid] = (s_ids[tid] < full_vocab) ? (d_logit * sech2) : 0.0f;

    if (tid == 0u && row_metrics) {
        float loss_b = (max_b + logf(sum_b)) - s_base[tgt_k];
        float loss_t = (max_t + logf(sum_t)) - s_ttt[tgt_k];
        TttRowMetric rm{};
        rm.loss_base = loss_b;
        rm.loss_ttt  = loss_t;
        rm.valid     = 1u;
        rm.hit_base  = (s_base[tgt_k] >= max_b - 1e-6f) ? 1u : 0u;
        rm.hit_ttt   = (s_ttt[tgt_k]  >= max_t - 1e-6f) ? 1u : 0u;
        row_metrics[n] = rm;
    }
    __syncthreads();

    // Backprop: g_dm[n, c] = sum_{k=0..255} s_grad_k[k] * markov_w2[s_ids[k], c]
    // 256 threads handle 2 cols each (c = tid, tid + 256).
    float g0 = 0.0f, g1 = 0.0f;
    if (markov_w2) {
        for (uint32_t k = 0u; k < DSPARK_SHORTLIST_K; ++k) {
            float w = s_grad_k[k];
            if (fabsf(w) < 1e-7f) continue;
            uint32_t id = s_ids[k];
            const __nv_bfloat16* row = markov_w2 + size_t(id) * DSPARK_MARKOV_RANK;
            g0 = fmaf(w, __bfloat162float(row[tid]), g0);
            g1 = fmaf(w, __bfloat162float(row[tid + 256u]), g1);
        }
    }
    g_dm_out[size_t(n) * DSPARK_MARKOV_RANK + tid]        = g0;
    g_dm_out[size_t(n) * DSPARK_MARKOV_RANK + tid + 256u] = g1;
}

// ============================================================================
// Kernel 6: Compute g_Bm[512, rank] and g_r[N, rank] + accumulate ||g_Bm||^2
// Grid = 1, Block = 256
// ============================================================================
__global__ __launch_bounds__(256) void k_ttt_grad_Bm_and_gr(
    const float*      __restrict__ g_dm,
    const float*      __restrict__ r_buf,
    const float*      __restrict__ B_m,
    float*            __restrict__ g_Bm_out,
    float*            __restrict__ g_r_out,
    float*            __restrict__ norm_partials,
    float lora_scale,
    uint32_t N,
    uint32_t rank)
{
    const uint32_t tid = threadIdx.x;
    const float eff_scale = lora_scale * 0.0441941738f;  // Matches 1/sqrt(512) in k_ttt_expand_Bm
    float norm_sq = 0.0f;

    // 1) g_Bm[c, j] = eff_scale * sum_n g_dm[n, c] * r[n, j]
    for (uint32_t c = tid; c < DSPARK_MARKOV_RANK; c += 256u) {
        for (uint32_t j = 0u; j < rank; ++j) {
            float acc = 0.0f;
            for (uint32_t n = 0u; n < N; ++n) {
                acc = fmaf(g_dm[size_t(n) * DSPARK_MARKOV_RANK + c], r_buf[n * rank + j], acc);
            }
            acc *= eff_scale;
            g_Bm_out[size_t(c) * rank + j] = acc;
            norm_sq = fmaf(acc, acc, norm_sq);
        }
    }

    // 2) g_r[n, j] = eff_scale * sum_c g_dm[n, c] * B_m[c, j]
    const uint32_t nr = N * rank;
    for (uint32_t idx = tid; idx < nr; idx += 256u) {
        uint32_t n = idx / rank;
        uint32_t j = idx % rank;
        float acc = 0.0f;
        const float* g_row = g_dm + size_t(n) * DSPARK_MARKOV_RANK;
        for (uint32_t c = 0u; c < DSPARK_MARKOV_RANK; ++c) {
            acc = fmaf(g_row[c], B_m[size_t(c) * rank + j], acc);
        }
        g_r_out[idx] = acc * eff_scale;
    }

    norm_sq = warp_sum(norm_sq);
    __shared__ float s_norm[8];
    if ((tid & 31u) == 0u) s_norm[tid >> 5u] = norm_sq;
    __syncthreads();
    if (tid == 0u && norm_partials) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_norm[w];
        norm_partials[0] = tot;
    }
}

// ============================================================================
// Kernel 7: Compute g_A[rank, 7168] = sum_n g_r[n, j] * h_verified[n, d] + deterministic ||g_A||^2 partial
// Grid = (rank, 28), Block = 256
// ============================================================================
__global__ __launch_bounds__(256) void k_ttt_grad_A(
    const float*         __restrict__ g_r,
    const __nv_bfloat16* __restrict__ h_verified,
    float*               __restrict__ g_A_out,
    float*               __restrict__ norm_partials,
    uint32_t N,
    uint32_t rank)
{
    const uint32_t j = blockIdx.x;
    const uint32_t d = blockIdx.y * 256u + threadIdx.x;
    if (j >= rank || d >= DSPARK_HIDDEN) return;

    float acc = 0.0f;
    for (uint32_t n = 0u; n < N; ++n) {
        acc = fmaf(g_r[n * rank + j], __bfloat162float(h_verified[size_t(n) * DSPARK_HIDDEN + d]), acc);
    }
    g_A_out[size_t(j) * DSPARK_HIDDEN + d] = acc;

    float sq = warp_sum(acc * acc);
    __shared__ float s_norm[8];
    if ((threadIdx.x & 31u) == 0u) s_norm[threadIdx.x >> 5u] = sq;
    __syncthreads();
    if (threadIdx.x == 0u && norm_partials) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_norm[w];
        norm_partials[1u + j * gridDim.y + blockIdx.y] = tot;
    }
}

// ============================================================================
// Kernel 7b: 100% Deterministic Reduction of grad_norm_sq, per-row CE losses,
//            and GPU-side EMA + Topic-Shift Rollback Detector (ZERO float atomics!)
// Grid = 1, Block = 256
// ============================================================================
__global__ __launch_bounds__(256) void k_ttt_reduce_metrics_and_rollback(
    const TttRowMetric*     __restrict__ row_metrics,
    const float*            __restrict__ norm_partials,
    TttDeviceRollbackState* __restrict__ rb_state,
    TttDeviceMetrics*       __restrict__ metrics,
    uint32_t N,
    uint32_t num_partials,
    uint32_t step_num,
    float    rollback_margin,
    uint32_t rollback_patience)
{
    const uint32_t tid = threadIdx.x;
    float acc = 0.0f;
    for (uint32_t i = tid; i < num_partials; i += 256u) {
        acc += norm_partials[i];
    }
    acc = warp_sum(acc);
    __shared__ float s_norm[8];
    if ((tid & 31u) == 0u) s_norm[tid >> 5u] = acc;
    __syncthreads();

    if (tid == 0u && metrics) {
        float gnorm_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gnorm_sq += s_norm[w];

        float lb_sum = 0.0f;
        float lt_sum = 0.0f;
        uint32_t valid = 0u;
        uint32_t hb = 0u;
        uint32_t ht = 0u;
        for (uint32_t n = 0u; n < N; ++n) {
            TttRowMetric rm = row_metrics[n];
            if (rm.valid) {
                lb_sum += rm.loss_base;
                lt_sum += rm.loss_ttt;
                valid  += 1u;
                hb     += rm.hit_base;
                ht     += rm.hit_ttt;
            }
        }

        uint32_t triggered = 0u;
        float ema_b = rb_state ? rb_state->ema_loss_base : 0.0f;
        float ema_t = rb_state ? rb_state->ema_loss_ttt  : 0.0f;
        uint32_t rbs = rb_state ? rb_state->rollbacks    : 0u;

        if (valid > 0u && rb_state) {
            float lb = lb_sum / float(valid);
            float lt = lt_sum / float(valid);
            if (!rb_state->has_loss_ema) {
                ema_b = lb;
                ema_t = lt;
                rb_state->has_loss_ema = 1u;
            } else {
                ema_b = 0.85f * ema_b + 0.15f * lb;
                ema_t = 0.85f * ema_t + 0.15f * lt;
            }
            rb_state->ema_loss_base = ema_b;
            rb_state->ema_loss_ttt  = ema_t;

            bool worse = (lt > lb + rollback_margin) || (lt > 1.85f * ema_b + 0.5f);
            if (worse) {
                rb_state->bad_streak += 1u;
                if (rollback_patience > 0u && rb_state->bad_streak >= rollback_patience) {
                    rb_state->bad_streak = 0u;
                    rb_state->rollbacks += 1u;
                    rbs = rb_state->rollbacks;
                    triggered = 1u;
                }
            } else {
                rb_state->bad_streak = 0u;
            }
        }

        metrics->loss_base_sum  = lb_sum;
        metrics->loss_ttt_sum   = lt_sum;
        metrics->grad_norm_sq   = gnorm_sq;
        metrics->valid_rows     = valid;
        metrics->top1_base_hits = hb;
        metrics->top1_ttt_hits  = ht;
        metrics->rollback_flag  = triggered;
        metrics->step_count     = step_num;
        metrics->ema_loss_base  = ema_b;
        metrics->ema_loss_ttt   = ema_t;
        metrics->rollbacks      = rbs;
    }
}

// ============================================================================
// Kernel 8: Clipped AdamW Step on arbitrary FP32 parameter tensor
// ============================================================================
__global__ __launch_bounds__(256) void k_ttt_adamw_apply(
    float*                  __restrict__ param,
    float*                  __restrict__ m1,
    float*                  __restrict__ m2,
    const float*            __restrict__ grad,
    const TttDeviceMetrics* __restrict__ metrics,
    uint32_t numel,
    float lr,
    float weight_decay,
    float grad_clip,
    float beta1,
    float beta2,
    float eps,
    float bc1_inv,
    float bc2_inv)
{
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= numel) return;
    if (metrics && metrics->valid_rows == 0u) return;

    float gnorm = metrics ? sqrtf(fmaxf(0.0f, metrics->grad_norm_sq)) : 0.0f;
    float clip_scale = (grad_clip > 0.0f && gnorm > grad_clip) ? (grad_clip / (gnorm + 1e-8f)) : 1.0f;

    float g = grad[idx] * clip_scale;
    float p = param[idx];
    float v1 = beta1 * m1[idx] + (1.0f - beta1) * g;
    float v2 = beta2 * m2[idx] + (1.0f - beta2) * (g * g);
    m1[idx] = v1;
    m2[idx] = v2;

    float mhat = v1 * bc1_inv;
    float vhat = v2 * bc2_inv;
    p = p * (1.0f - lr * weight_decay) - lr * mhat / (sqrtf(vhat) + eps);
    param[idx] = p;
}

// ============================================================================
// Kernel 9: Optional Pre-LM-Head B_h [7168, rank] alignment step
// Gently aligns B_h * r toward verified hidden direction scaled by small step (stable!)
// ============================================================================
__global__ __launch_bounds__(256) void k_ttt_bh_update(
    const float*            __restrict__ g_r,
    const __nv_bfloat16*    __restrict__ h_verified,
    float*                  __restrict__ B_h,
    float*                  __restrict__ B_h_m1,
    float*                  __restrict__ B_h_m2,
    const TttDeviceMetrics* __restrict__ metrics,
    uint32_t N,
    uint32_t rank,
    float lr,
    float weight_decay,
    float grad_clip,
    float beta1,
    float beta2,
    float eps,
    float bc1_inv,
    float bc2_inv)
{
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (d >= DSPARK_HIDDEN) return;
    if (metrics && metrics->valid_rows == 0u) return;

    float gnorm = metrics ? sqrtf(fmaxf(0.0f, metrics->grad_norm_sq)) : 0.0f;
    float clip_scale = (grad_clip > 0.0f && gnorm > grad_clip) ? (grad_clip / (gnorm + 1e-8f)) : 1.0f;
    // Scale hidden update conservatively (0.1x) to preserve base lm_head scale.
    float step_lr = lr * 0.1f;

    for (uint32_t j = 0u; j < rank; ++j) {
        float g = 0.0f;
        for (uint32_t n = 0u; n < N; ++n) {
            g = fmaf(g_r[n * rank + j], __bfloat162float(h_verified[size_t(n) * DSPARK_HIDDEN + d]), g);
        }
        g *= clip_scale;
        size_t off = size_t(d) * rank + j;
        float v1 = beta1 * B_h_m1[off] + (1.0f - beta1) * g;
        float v2 = beta2 * B_h_m2[off] + (1.0f - beta2) * (g * g);
        B_h_m1[off] = v1;
        B_h_m2[off] = v2;
        float p = B_h[off];
        p = p * (1.0f - step_lr * weight_decay) - step_lr * (v1 * bc1_inv) / (sqrtf(v2 * bc2_inv) + eps);
        B_h[off] = p;
    }
}

// ============================================================================
// Kernel 10: Scale B_m / B_h on Topic-Shift Rollback
// ============================================================================
__global__ __launch_bounds__(256) void k_ttt_scale_f32(float* __restrict__ p, uint32_t n, float scale) {
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx < n) p[idx] *= scale;
}

__global__ __launch_bounds__(256) void k_ttt_cond_scale_f32(
    float*                  __restrict__ p,
    const TttDeviceMetrics* __restrict__ metrics,
    uint32_t n,
    float scale)
{
    if (!metrics || metrics->rollback_flag == 0u) return;
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx < n) p[idx] *= scale;
}

// ============================================================================
// Kernel 11: Update 4096-slot Device Bigram Table (1 block, single thread per transition)
// ============================================================================
__global__ __launch_bounds__(32) void k_ttt_bigram_update(
    BigramSlot* __restrict__ tbl,
    TokBatch16  prev_toks,
    TokBatch16  target_toks,
    uint32_t    N,
    uint32_t    step_num,
    float       decay)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    for (uint32_t n = 0u; n < N; ++n) {
        uint32_t pt = prev_toks.tok[n];
        uint32_t tt = target_toks.tok[n];
        if (pt >= DSPARK_VOCAB || pt == DSPARK_MASK_TOKEN || tt >= DSPARK_VOCAB) continue;
        uint64_t key = (uint64_t(pt) << 32) | uint64_t(tt);
        uint32_t idx = static_cast<uint32_t>(dev_mix64(key)) & BIGRAM_MASK;
        uint32_t victim = idx;
        float    min_eff = 1e30f;
        bool     placed = false;
        for (uint32_t probe = 0u; probe < 12u; ++probe) {
            uint32_t pos = (idx + probe) & BIGRAM_MASK;
            BigramSlot& s = tbl[pos];
            if (s.key == key) {
                uint32_t age = (step_num >= s.stamp) ? (step_num - s.stamp) : 0u;
                float eff = (age == 0u) ? s.score : (s.score * __powf(decay, float(age)));
                s.score = fminf(64.0f, eff + 1.0f);
                s.stamp = step_num;
                placed = true;
                break;
            }
            if (s.key == EMPTY_BIGRAM) {
                s.key = key;
                s.score = 1.0f;
                s.stamp = step_num;
                placed = true;
                break;
            }
            uint32_t age = (step_num >= s.stamp) ? (step_num - s.stamp) : 0u;
            float eff = (age == 0u) ? s.score : (s.score * __powf(decay, float(age)));
            if (eff < min_eff) {
                min_eff = eff;
                victim = pos;
            }
        }
        if (!placed) {
            tbl[victim].key = key;
            tbl[victim].score = 1.0f;
            tbl[victim].stamp = step_num;
        }
    }
}

__global__ __launch_bounds__(256) void k_ttt_init_bigram(BigramSlot* __restrict__ tbl, uint32_t n) {
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx < n) {
        tbl[idx].key = EMPTY_BIGRAM;
        tbl[idx].score = 0.0f;
        tbl[idx].stamp = 0u;
    }
}

// Deterministic Kaiming-like initialization of A [rank, 7168] (B starts at exact 0 -> identity!).
__global__ __launch_bounds__(256) void k_ttt_init_A(float* __restrict__ A, uint32_t rank) {
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    uint32_t total = rank * DSPARK_HIDDEN;
    if (idx >= total) return;
    uint64_t h = dev_mix64(uint64_t(idx) * 0x9e3779b97f4a7c15ull + 0x123456789abcdef0ull);
    float u = (float(h & 0xFFFFFFu) / float(0x1000000u)) * 2.0f - 1.0f;
    // Scale 1 / sqrt(7168) ~ 0.01181 so ||A h||_2 ~ O(1)
    A[idx] = u * 0.01181f;
}

}  // namespace

void launch_ttt_apply_hidden(
    const __nv_bfloat16* h_in,
    const float*         A,
    const float*         B_h,
    float*               r_buf,
    __nv_bfloat16*       h_out,
    float                lora_scale,
    uint32_t             M,
    uint32_t             rank,
    cudaStream_t         stream)
{
    if (M == 0u || rank == 0u) return;
    dim3 gA(M, rank);
    k_ttt_project_A<<<gA, 256, 0, stream>>>(h_in, A, r_buf, M, rank);
    dim3 gB(M, (DSPARK_HIDDEN + 255u) / 256u);
    k_ttt_add_hidden_B<<<gB, 256, 0, stream>>>(h_in, B_h, r_buf, h_out, lora_scale, M, rank);
}

void launch_ttt_apply_shortlist(
    const __nv_bfloat16* h_norm,
    const __nv_bfloat16* markov_w2,
    const float*         A,
    const float*         B_m,
    float*               r_buf,
    float*               dm_buf,
    const uint32_t*      short_ids,
    float*               short_vals,
    TokBatch16           prev_toks,
    uint32_t             has_prev_toks,
    const BigramSlot*    bigram_tbl,
    uint32_t             bigram_step,
    float                bigram_decay,
    float                bigram_scale,
    float                lora_scale,
    uint32_t             M,
    uint32_t             rank,
    uint32_t             full_vocab,
    cudaStream_t         stream)
{
    if (M == 0u) return;
    const bool use_lora = (lora_scale > 0.0f && rank > 0u && A && B_m && markov_w2);
    if (use_lora) {
        dim3 gA(M, rank);
        k_ttt_project_A<<<gA, 256, 0, stream>>>(h_norm, A, r_buf, M, rank);
        k_ttt_expand_Bm<<<M, 256, 0, stream>>>(B_m, r_buf, dm_buf, lora_scale, M, rank);
    }
    dim3 gS(M, DSPARK_SHORTLIST_K / 8u);
    k_ttt_shortlist_apply<<<gS, 256, 0, stream>>>(
        use_lora ? dm_buf : nullptr, use_lora ? markov_w2 : nullptr, short_ids, short_vals,
        prev_toks, has_prev_toks, bigram_tbl, bigram_step, bigram_decay, bigram_scale, M, full_vocab);
}

void launch_ttt_adamw_update(
    const __nv_bfloat16*    h_verified,
    const __nv_bfloat16*    markov_w2,
    const uint32_t*         short_ids,
    const float*            short_vals_base,
    TokBatch16              target_tokens,
    float*                  A,
    float*                  A_m1,
    float*                  A_m2,
    float*                  B_m,
    float*                  B_m_m1,
    float*                  B_m_m2,
    float*                  B_h,
    float*                  B_h_m1,
    float*                  B_h_m2,
    float*                  r_buf,
    float*                  dm_buf,
    float*                  g_dm_buf,
    float*                  g_r_buf,
    float*                  g_A_buf,
    float*                  g_Bm_buf,
    TttRowMetric*           row_metrics,
    float*                  norm_partials,
    TttDeviceRollbackState* rb_state,
    TttDeviceMetrics*       d_metrics,
    float                   lr,
    float                   weight_decay,
    float                   grad_clip,
    float                   beta1,
    float                   beta2,
    float                   eps,
    float                   lora_scale,
    float                   rollback_margin,
    float                   rollback_decay,
    uint32_t                rollback_patience,
    uint32_t                N,
    uint32_t                rank,
    uint32_t                full_vocab,
    uint32_t                step_num,
    cudaStream_t            stream)
{
    if (N == 0u || rank == 0u) return;

    // 1) Forward r = A * h_verified, d_m = lora_scale * B_m * r
    dim3 gA(N, rank);
    k_ttt_project_A<<<gA, 256, 0, stream>>>(h_verified, A, r_buf, N, rank);
    k_ttt_expand_Bm<<<N, 256, 0, stream>>>(B_m, r_buf, dm_buf, lora_scale, N, rank);

    // 2) Shortlist CE loss (base vs TTT) + exact gradient dL/d(d_m) -> deterministic row_metrics[0..N-1]
    k_ttt_ce_and_grad_dm<<<N, 256, 0, stream>>>(
        dm_buf, markov_w2, short_ids, short_vals_base, target_tokens,
        g_dm_buf, row_metrics, N, full_vocab);

    // 3) Gradients g_Bm [512, rank], g_r [N, rank], and g_A [rank, 7168] -> deterministic norm_partials[]
    k_ttt_grad_Bm_and_gr<<<1, 256, 0, stream>>>(
        g_dm_buf, r_buf, B_m, g_Bm_buf, g_r_buf, norm_partials, lora_scale, N, rank);
    const uint32_t a_blocks = (DSPARK_HIDDEN + 255u) / 256u;
    dim3 gGA(rank, a_blocks);
    k_ttt_grad_A<<<gGA, 256, 0, stream>>>(g_r_buf, h_verified, g_A_buf, norm_partials, N, rank);

    // 3b) 100% deterministic reduction of grad_norm_sq, per-row CE losses, & GPU-side rollback check
    const uint32_t num_partials = 1u + rank * a_blocks;
    k_ttt_reduce_metrics_and_rollback<<<1, 256, 0, stream>>>(
        row_metrics, norm_partials, rb_state, d_metrics,
        N, num_partials, step_num, rollback_margin, rollback_patience);

    // 4) Bias-corrected clipped AdamW step on B_m and A (and optional B_h)
    float bc1_inv = 1.0f / fmaxf(1e-6f, 1.0f - std::pow(beta1, float(step_num)));
    float bc2_inv = 1.0f / fmaxf(1e-6f, 1.0f - std::pow(beta2, float(step_num)));

    uint32_t n_bm = DSPARK_MARKOV_RANK * rank;
    k_ttt_adamw_apply<<<(n_bm + 255u) / 256u, 256, 0, stream>>>(
        B_m, B_m_m1, B_m_m2, g_Bm_buf, d_metrics, n_bm,
        lr, weight_decay, grad_clip, beta1, beta2, eps, bc1_inv, bc2_inv);

    // muP width scaling for A [16, 7168]: step width 0.05x lr prevents ||A*h|| blowup.
    uint32_t n_a = rank * DSPARK_HIDDEN;
    k_ttt_adamw_apply<<<(n_a + 255u) / 256u, 256, 0, stream>>>(
        A, A_m1, A_m2, g_A_buf, d_metrics, n_a,
        lr * 0.05f, weight_decay, grad_clip, beta1, beta2, eps, bc1_inv, bc2_inv);

    if (B_h && B_h_m1 && B_h_m2) {
        k_ttt_bh_update<<<(DSPARK_HIDDEN + 255u) / 256u, 256, 0, stream>>>(
            g_r_buf, h_verified, B_h, B_h_m1, B_h_m2, d_metrics, N, rank,
            lr, weight_decay, grad_clip, beta1, beta2, eps, bc1_inv, bc2_inv);
    }

    // 5) Conditional GPU-side rollback scaling (100% deterministic across TP6 ranks; ~1 us no-op otherwise!)
    if (rollback_patience > 0u) {
        k_ttt_cond_scale_f32<<<(n_bm + 255u) / 256u, 256, 0, stream>>>(B_m, d_metrics, n_bm, rollback_decay);
        if (B_h) {
            uint32_t n_bh = DSPARK_HIDDEN * rank;
            k_ttt_cond_scale_f32<<<(n_bh + 255u) / 256u, 256, 0, stream>>>(B_h, d_metrics, n_bh, rollback_decay);
        }
    }
}

void launch_ttt_scale_adapters(float* B_m, float* B_h, float decay, uint32_t rank, cudaStream_t stream) {
    if (B_m) {
        uint32_t n_bm = DSPARK_MARKOV_RANK * rank;
        k_ttt_scale_f32<<<(n_bm + 255u) / 256u, 256, 0, stream>>>(B_m, n_bm, decay);
    }
    if (B_h) {
        uint32_t n_bh = DSPARK_HIDDEN * rank;
        k_ttt_scale_f32<<<(n_bh + 255u) / 256u, 256, 0, stream>>>(B_h, n_bh, decay);
    }
}

void launch_ttt_bigram_update(
    BigramSlot*     bigram_tbl,
    TokBatch16      prev_toks,
    TokBatch16      target_toks,
    uint32_t        N,
    uint32_t        step_num,
    float           bigram_decay,
    cudaStream_t    stream)
{
    if (!bigram_tbl || N == 0u) return;
    k_ttt_bigram_update<<<1, 32, 0, stream>>>(bigram_tbl, prev_toks, target_toks, N, step_num, bigram_decay);
}

}  // namespace kimi::spec_boost

// ============================================================================
// Context Struct & Public C API Implementation
// ============================================================================
struct DSparkOnlineTttCtx {
    DSparkOnlineTttConfig cfg{};
    uint32_t full_vocab = DSPARK_VOCAB;
    uint32_t rank = SPEC_BOOST_TTT_RANK;
    uint64_t step_num = 0ull;
    uint32_t bad_streak = 0u;
    uint32_t rollbacks = 0u;
    float    ema_loss_base = 0.0f;
    float    ema_loss_ttt = 0.0f;
    float    ema_acc_rate = 0.55f;
    float    conf_temp = 1.0f;
    bool     has_loss_ema = false;
    bool     ttt_in_flight = false;
    bool     apply_in_flight = false;
    bool     has_new_metrics = false;
    uint32_t snap_slot = 0u;
    bool     slot_in_flight[2] = {false, false};

    cudaStream_t ttt_stream = nullptr;
    cudaEvent_t  main_ready_ev[2] = {nullptr, nullptr};
    cudaEvent_t  ttt_done_ev = nullptr;
    cudaEvent_t  slot_done_ev[2] = {nullptr, nullptr};
    cudaEvent_t  reset_in_ev = nullptr;
    cudaEvent_t  apply_done_ev = nullptr;

    // L2-resident LoRA weights & AdamW state
    float* d_A = nullptr;      // [16, 7168]
    float* d_A_m1 = nullptr;
    float* d_A_m2 = nullptr;
    float* d_Bm = nullptr;     // [512, 16]
    float* d_Bm_m1 = nullptr;
    float* d_Bm_m2 = nullptr;
    float* d_Bh = nullptr;     // [7168, 16] (optional)
    float* d_Bh_m1 = nullptr;
    float* d_Bh_m2 = nullptr;

    // Scratch buffers
    float* d_r_main = nullptr;   // [16, 16] (main_stream apply)
    float* d_dm_main = nullptr;  // [16, 512] (main_stream apply)
    float* d_r_ttt = nullptr;    // [16, 16] (ttt_stream update)
    float* d_dm_ttt = nullptr;   // [16, 512]
    float* d_g_dm = nullptr;     // [16, 512]
    float* d_g_r = nullptr;      // [16, 16]
    float* d_g_A = nullptr;      // [16, 7168]
    float* d_g_Bm = nullptr;     // [512, 16]

    // Double-buffered private device snapshots for 100% race-free back-to-back async updates!
    __nv_bfloat16* d_snap_h[2] = {nullptr, nullptr};      // [16, 7168] x 2
    uint32_t*      d_snap_ids[2] = {nullptr, nullptr};    // [16, 256] x 2
    float*         d_snap_vals[2] = {nullptr, nullptr};   // [16, 256] x 2

    kimi::spec_boost::BigramSlot*             d_bigram = nullptr;       // [4096]
    kimi::spec_boost::TttRowMetric*           d_row_metrics = nullptr;  // [SPEC_BOOST_TTT_MAX_BATCH]
    float*                                    d_norm_partials = nullptr;// [SPEC_BOOST_TTT_MAX_NORM_PARTIALS]
    kimi::spec_boost::TttDeviceRollbackState* d_rb_state = nullptr;     // [1]
    kimi::spec_boost::TttDeviceMetrics*       d_metrics = nullptr;      // [1]
    kimi::spec_boost::TttDeviceMetrics*       h_metrics = nullptr;      // Pinned [1]

    // Telemetry-only host mirror (NEVER mutates GPU weights or launches kernels -> 100% TP6 deterministic!)
    void harvest_metrics_nonblocking() {
        if (!ttt_in_flight) return;
        if (cudaEventQuery(ttt_done_ev) != cudaSuccess) return;
        ttt_in_flight = false;
        slot_in_flight[0] = false;
        slot_in_flight[1] = false;
        if (!has_new_metrics) return;
        has_new_metrics = false;
        const auto& m = *h_metrics;
        if (m.step_count == 0u) return;
        ema_loss_base = m.ema_loss_base;
        ema_loss_ttt  = m.ema_loss_ttt;
        rollbacks     = m.rollbacks;
        has_loss_ema  = (m.valid_rows > 0u) || (m.ema_loss_base > 0.0f) || has_loss_ema;
    }

    void release() {
        if (apply_in_flight && apply_done_ev) {
            cudaEventSynchronize(apply_done_ev);
            apply_in_flight = false;
        }
        if (ttt_stream) { cudaStreamSynchronize(ttt_stream); }
        auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto hfree = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        dfree(d_A); dfree(d_A_m1); dfree(d_A_m2);
        dfree(d_Bm); dfree(d_Bm_m1); dfree(d_Bm_m2);
        dfree(d_Bh); dfree(d_Bh_m1); dfree(d_Bh_m2);
        dfree(d_r_main); dfree(d_dm_main); dfree(d_r_ttt); dfree(d_dm_ttt);
        dfree(d_g_dm); dfree(d_g_r); dfree(d_g_A); dfree(d_g_Bm);
        for (int s = 0; s < 2; ++s) {
            dfree(d_snap_h[s]); dfree(d_snap_ids[s]); dfree(d_snap_vals[s]);
            if (main_ready_ev[s]) { cudaEventDestroy(main_ready_ev[s]); main_ready_ev[s] = nullptr; }
            if (slot_done_ev[s])  { cudaEventDestroy(slot_done_ev[s]);  slot_done_ev[s] = nullptr; }
        }
        dfree(d_bigram); dfree(d_row_metrics); dfree(d_norm_partials); dfree(d_rb_state); dfree(d_metrics);
        hfree(h_metrics);
        if (ttt_done_ev)   { cudaEventDestroy(ttt_done_ev);   ttt_done_ev = nullptr; }
        if (reset_in_ev)   { cudaEventDestroy(reset_in_ev);   reset_in_ev = nullptr; }
        if (apply_done_ev) { cudaEventDestroy(apply_done_ev); apply_done_ev = nullptr; }
        if (ttt_stream)    { cudaStreamDestroy(ttt_stream);   ttt_stream = nullptr; }
    }
};

extern "C" {

DSparkOnlineTttConfig dspark_online_ttt_default_config(void) {
    DSparkOnlineTttConfig c{};
    c.rank               = SPEC_BOOST_TTT_RANK;
    c.lr                 = 2e-3f;
    c.weight_decay       = 1e-2f;
    c.grad_clip          = 1.0f;
    c.beta1              = 0.9f;
    c.beta2              = 0.999f;
    c.eps                = 1e-6f;
    c.lora_scale         = 1.0f;
    c.bigram_bias_scale  = 1.25f;
    c.bigram_decay       = 0.985f;
    c.rollback_margin    = 0.35f;
    c.rollback_decay     = 0.25f;
    c.rollback_patience  = 3u;
    c.enable_lora        = 1u;
    c.enable_bigram_cal  = 1u;
    c.enable_hidden_lora = 1u;
    return c;
}

KimiFastStatus dspark_online_ttt_init(const DSparkOnlineTttConfig* cfg,
                                      uint32_t full_vocab,
                                      DSparkOnlineTttCtx** out_ctx)
{
    if (!out_ctx) return KIMI_FAST_ERR_INVALID_ARG;
    *out_ctx = nullptr;
    auto* ctx = new (std::nothrow) DSparkOnlineTttCtx();
    if (!ctx) return KIMI_FAST_ERR_OOM;

    ctx->cfg = cfg ? *cfg : dspark_online_ttt_default_config();
    ctx->rank = std::min(std::max(ctx->cfg.rank, 1u), SPEC_BOOST_TTT_RANK);
    ctx->full_vocab = full_vocab ? full_vocab : DSPARK_VOCAB;

    auto dalloc = [](auto*& p, size_t n) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(*p)) == cudaSuccess;
    };
    auto halloc = [](auto*& p, size_t n) -> bool {
        return cudaMallocHost(reinterpret_cast<void**>(&p), n * sizeof(*p)) == cudaSuccess;
    };

    bool ok = true;
    ok = ok && (cudaStreamCreateWithFlags(&ctx->ttt_stream, cudaStreamNonBlocking) == cudaSuccess);
    ok = ok && (cudaEventCreateWithFlags(&ctx->ttt_done_ev, cudaEventDisableTiming) == cudaSuccess);
    ok = ok && (cudaEventCreateWithFlags(&ctx->reset_in_ev, cudaEventDisableTiming) == cudaSuccess);
    ok = ok && (cudaEventCreateWithFlags(&ctx->apply_done_ev, cudaEventDisableTiming) == cudaSuccess);
    for (int s = 0; s < 2; ++s) {
        ok = ok && (cudaEventCreateWithFlags(&ctx->main_ready_ev[s], cudaEventDisableTiming) == cudaSuccess);
        ok = ok && (cudaEventCreateWithFlags(&ctx->slot_done_ev[s], cudaEventDisableTiming) == cudaSuccess);
    }

    size_t n_a  = size_t(ctx->rank) * DSPARK_HIDDEN;
    size_t n_bm = size_t(DSPARK_MARKOV_RANK) * ctx->rank;
    size_t n_bh = size_t(DSPARK_HIDDEN) * ctx->rank;

    ok = ok && dalloc(ctx->d_A, n_a) && dalloc(ctx->d_A_m1, n_a) && dalloc(ctx->d_A_m2, n_a);
    ok = ok && dalloc(ctx->d_Bm, n_bm) && dalloc(ctx->d_Bm_m1, n_bm) && dalloc(ctx->d_Bm_m2, n_bm);
    if (ctx->cfg.enable_hidden_lora) {
        ok = ok && dalloc(ctx->d_Bh, n_bh) && dalloc(ctx->d_Bh_m1, n_bh) && dalloc(ctx->d_Bh_m2, n_bh);
    }
    ok = ok && dalloc(ctx->d_r_main, size_t(SPEC_BOOST_TTT_MAX_BATCH) * ctx->rank);
    ok = ok && dalloc(ctx->d_dm_main, size_t(SPEC_BOOST_TTT_MAX_BATCH) * DSPARK_MARKOV_RANK);
    ok = ok && dalloc(ctx->d_r_ttt, size_t(SPEC_BOOST_TTT_MAX_BATCH) * ctx->rank);
    ok = ok && dalloc(ctx->d_dm_ttt, size_t(SPEC_BOOST_TTT_MAX_BATCH) * DSPARK_MARKOV_RANK);
    ok = ok && dalloc(ctx->d_g_dm, size_t(SPEC_BOOST_TTT_MAX_BATCH) * DSPARK_MARKOV_RANK);
    ok = ok && dalloc(ctx->d_g_r, size_t(SPEC_BOOST_TTT_MAX_BATCH) * ctx->rank);
    ok = ok && dalloc(ctx->d_g_A, n_a);
    ok = ok && dalloc(ctx->d_g_Bm, n_bm);

    for (int s = 0; s < 2; ++s) {
        ok = ok && dalloc(ctx->d_snap_h[s], size_t(SPEC_BOOST_TTT_MAX_BATCH) * DSPARK_HIDDEN);
        ok = ok && dalloc(ctx->d_snap_ids[s], size_t(SPEC_BOOST_TTT_MAX_BATCH) * DSPARK_SHORTLIST_K);
        ok = ok && dalloc(ctx->d_snap_vals[s], size_t(SPEC_BOOST_TTT_MAX_BATCH) * DSPARK_SHORTLIST_K);
    }
    ok = ok && dalloc(ctx->d_bigram, SPEC_BOOST_TTT_BIGRAM_SLOTS);
    ok = ok && dalloc(ctx->d_row_metrics, SPEC_BOOST_TTT_MAX_BATCH);
    ok = ok && dalloc(ctx->d_norm_partials, kimi::spec_boost::SPEC_BOOST_TTT_MAX_NORM_PARTIALS);
    ok = ok && dalloc(ctx->d_rb_state, 1u);
    ok = ok && dalloc(ctx->d_metrics, 1u);

    ok = ok && halloc(ctx->h_metrics, 1u);

    if (!ok) {
        ctx->release();
        delete ctx;
        return KIMI_FAST_ERR_OOM;
    }

    KimiFastStatus st = dspark_online_ttt_reset(ctx, ctx->ttt_stream);
    if (st != KIMI_FAST_OK) {
        ctx->release();
        delete ctx;
        return st;
    }
    if (cudaStreamSynchronize(ctx->ttt_stream) != cudaSuccess) {
        ctx->release();
        delete ctx;
        return KIMI_FAST_ERR_CUDA;
    }
    ctx->ttt_in_flight = false;
    ctx->slot_in_flight[0] = false;
    ctx->slot_in_flight[1] = false;
    *out_ctx = ctx;
    return KIMI_FAST_OK;
}

KimiFastStatus dspark_online_ttt_reset(DSparkOnlineTttCtx* ctx, cudaStream_t stream) {
    if (!ctx) return KIMI_FAST_ERR_INVALID_ARG;
    // Always execute reset kernels on ctx->ttt_stream (FIFO after all prior async updates/reads!),
    // waiting on both caller's `stream` and any in-flight `apply_*` stream before overwriting adapters.
    cudaStream_t s = ctx->ttt_stream;
    bool ok = true;
    if (ctx->apply_in_flight) {
        ok = ok && (cudaStreamWaitEvent(s, ctx->apply_done_ev, 0) == cudaSuccess);
        ctx->apply_in_flight = false;
    }
    if (stream != s) {
        ok = ok && (cudaEventRecord(ctx->reset_in_ev, stream) == cudaSuccess);
        ok = ok && (cudaStreamWaitEvent(s, ctx->reset_in_ev, 0) == cudaSuccess);
    }

    size_t n_a  = size_t(ctx->rank) * DSPARK_HIDDEN;
    size_t n_bm = size_t(DSPARK_MARKOV_RANK) * ctx->rank;
    size_t n_bh = size_t(DSPARK_HIDDEN) * ctx->rank;

    kimi::spec_boost::k_ttt_init_A<<<(n_a + 255u) / 256u, 256, 0, s>>>(ctx->d_A, ctx->rank);
    ok = ok && (cudaGetLastError() == cudaSuccess);
    ok = ok && (cudaMemsetAsync(ctx->d_A_m1, 0, n_a * sizeof(float), s) == cudaSuccess);
    ok = ok && (cudaMemsetAsync(ctx->d_A_m2, 0, n_a * sizeof(float), s) == cudaSuccess);
    ok = ok && (cudaMemsetAsync(ctx->d_Bm,   0, n_bm * sizeof(float), s) == cudaSuccess);  // Exact 0 -> identity at step 0!
    ok = ok && (cudaMemsetAsync(ctx->d_Bm_m1, 0, n_bm * sizeof(float), s) == cudaSuccess);
    ok = ok && (cudaMemsetAsync(ctx->d_Bm_m2, 0, n_bm * sizeof(float), s) == cudaSuccess);
    if (ctx->d_Bh) {
        ok = ok && (cudaMemsetAsync(ctx->d_Bh,   0, n_bh * sizeof(float), s) == cudaSuccess);
        ok = ok && (cudaMemsetAsync(ctx->d_Bh_m1, 0, n_bh * sizeof(float), s) == cudaSuccess);
        ok = ok && (cudaMemsetAsync(ctx->d_Bh_m2, 0, n_bh * sizeof(float), s) == cudaSuccess);
    }
    kimi::spec_boost::k_ttt_init_bigram<<<(SPEC_BOOST_TTT_BIGRAM_SLOTS + 255u) / 256u, 256, 0, s>>>(
        ctx->d_bigram, SPEC_BOOST_TTT_BIGRAM_SLOTS);
    ok = ok && (cudaGetLastError() == cudaSuccess);
    ok = ok && (cudaMemsetAsync(ctx->d_rb_state, 0, sizeof(kimi::spec_boost::TttDeviceRollbackState), s) == cudaSuccess);
    ok = ok && (cudaMemsetAsync(ctx->d_metrics,  0, sizeof(kimi::spec_boost::TttDeviceMetrics), s) == cudaSuccess);
    // Zero pinned h_metrics asynchronously in FIFO order on ttt_stream (avoids racing prior D2H copy!)
    ok = ok && (cudaMemcpyAsync(ctx->h_metrics, ctx->d_metrics, sizeof(kimi::spec_boost::TttDeviceMetrics),
                                cudaMemcpyDeviceToHost, s) == cudaSuccess);

    ok = ok && (cudaEventRecord(ctx->slot_done_ev[0], s) == cudaSuccess);
    ok = ok && (cudaEventRecord(ctx->slot_done_ev[1], s) == cudaSuccess);
    ok = ok && (cudaEventRecord(ctx->ttt_done_ev, s) == cudaSuccess);
    if (stream != s) {
        ok = ok && (cudaStreamWaitEvent(stream, ctx->ttt_done_ev, 0) == cudaSuccess);
    }

    ctx->ttt_in_flight = true;
    ctx->step_num = 0ull;
    ctx->bad_streak = 0u;
    ctx->rollbacks = 0u;
    ctx->ema_loss_base = 0.0f;
    ctx->ema_loss_ttt = 0.0f;
    ctx->ema_acc_rate = 0.55f;
    ctx->conf_temp = 1.0f;
    ctx->has_loss_ema = false;
    ctx->has_new_metrics = false;
    ctx->slot_in_flight[0] = true;
    ctx->slot_in_flight[1] = true;
    ctx->snap_slot = 0u;
    return ok ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

void dspark_online_ttt_free(DSparkOnlineTttCtx* ctx) {
    if (!ctx) return;
    ctx->release();
    delete ctx;
}

KimiFastStatus dspark_online_ttt_apply_hidden(
    DSparkOnlineTttCtx* ctx,
    const __nv_bfloat16* d_h_in,
    __nv_bfloat16* d_h_out,
    uint32_t M,
    cudaStream_t main_stream)
{
    if (!ctx || !d_h_in || !d_h_out || M == 0u || M > SPEC_BOOST_TTT_MAX_BATCH) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (!ctx->cfg.enable_lora || !ctx->cfg.enable_hidden_lora || !ctx->d_Bh || ctx->step_num == 0ull) {
        if (d_h_out != d_h_in) {
            cudaMemcpyAsync(d_h_out, d_h_in, size_t(M) * DSPARK_HIDDEN * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, main_stream);
        }
        return KIMI_FAST_OK;
    }
    if (ctx->apply_in_flight && ctx->apply_done_ev) {
        cudaStreamWaitEvent(main_stream, ctx->apply_done_ev, 0);
    }
    if (ctx->ttt_in_flight) {
        cudaStreamWaitEvent(main_stream, ctx->ttt_done_ev, 0);
    }
    kimi::spec_boost::launch_ttt_apply_hidden(
        d_h_in, ctx->d_A, ctx->d_Bh, ctx->d_r_main, d_h_out,
        ctx->cfg.lora_scale, M, ctx->rank, main_stream);
    cudaEventRecord(ctx->apply_done_ev, main_stream);
    ctx->apply_in_flight = true;
    return KIMI_FAST_OK;
}

KimiFastStatus dspark_online_ttt_apply_shortlist(
    DSparkOnlineTttCtx* ctx,
    const __nv_bfloat16* d_h_norm,
    const __nv_bfloat16* d_markov_w2,
    const uint32_t* d_short_ids,
    float* d_short_vals,
    const uint32_t* h_prev_tokens,
    uint32_t M,
    cudaStream_t main_stream)
{
    if (!ctx || !d_h_norm || !d_short_ids || !d_short_vals ||
        M == 0u || M > SPEC_BOOST_TTT_MAX_BATCH) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    ctx->harvest_metrics_nonblocking();

    bool do_lora   = (ctx->cfg.enable_lora != 0u) && (ctx->step_num > 0ull) && (d_markov_w2 != nullptr);
    bool do_bigram = (ctx->cfg.enable_bigram_cal != 0u) && (h_prev_tokens != nullptr) && (ctx->step_num > 0ull);
    if (!do_lora && !do_bigram) return KIMI_FAST_OK;

    if (ctx->apply_in_flight && ctx->apply_done_ev) {
        cudaStreamWaitEvent(main_stream, ctx->apply_done_ev, 0);
    }
    if (ctx->ttt_in_flight) {
        cudaStreamWaitEvent(main_stream, ctx->ttt_done_ev, 0);
    }

    kimi::spec_boost::TokBatch16 prev_pack{};
    if (do_bigram) {
        for (uint32_t m = 0u; m < M; ++m) prev_pack.tok[m] = h_prev_tokens[m];
    }

    kimi::spec_boost::launch_ttt_apply_shortlist(
        d_h_norm,
        do_lora ? d_markov_w2 : nullptr,
        ctx->d_A, ctx->d_Bm, ctx->d_r_main, ctx->d_dm_main,
        d_short_ids, d_short_vals,
        prev_pack, do_bigram ? 1u : 0u,
        do_bigram ? ctx->d_bigram : nullptr,
        static_cast<uint32_t>(ctx->step_num),
        ctx->cfg.bigram_decay,
        do_bigram ? ctx->cfg.bigram_bias_scale : 0.0f,
        do_lora ? ctx->cfg.lora_scale : 0.0f,
        M, ctx->rank, ctx->full_vocab, main_stream);
    cudaEventRecord(ctx->apply_done_ev, main_stream);
    ctx->apply_in_flight = true;
    return KIMI_FAST_OK;
}

KimiFastStatus dspark_online_ttt_update_async(
    DSparkOnlineTttCtx* ctx,
    const __nv_bfloat16* d_h_verified,
    const __nv_bfloat16* d_markov_w2,
    const uint32_t* d_short_ids,
    const float* d_short_vals_base,
    const uint32_t* h_prev_tokens,
    const uint32_t* h_target_tokens,
    uint32_t N,
    cudaStream_t main_stream)
{
    if (!ctx || !d_h_verified || !d_short_ids || !d_short_vals_base || !h_target_tokens ||
        N == 0u || N > SPEC_BOOST_TTT_MAX_BATCH) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (!ctx->cfg.enable_lora && !ctx->cfg.enable_bigram_cal) return KIMI_FAST_OK;

    ctx->harvest_metrics_nonblocking();

    // Alternate double-buffered snapshot slots (0, 1) so back-to-back async updates never race!
    // Uses GPU-side cudaStreamWaitEvent (zero CPU blocking, 100% deterministic ordering).
    const uint32_t slot = ctx->snap_slot & 1u;
    ctx->snap_slot ^= 1u;
    if (ctx->slot_in_flight[slot]) {
        cudaStreamWaitEvent(main_stream, ctx->slot_done_ev[slot], 0);
        ctx->slot_in_flight[slot] = false;
    }

    // Snapshot verified inputs on main_stream (fast D2D ~2 us) so main_stream can reuse its scratch immediately!
    cudaMemcpyAsync(ctx->d_snap_h[slot], d_h_verified,
                    size_t(N) * DSPARK_HIDDEN * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, main_stream);
    cudaMemcpyAsync(ctx->d_snap_ids[slot], d_short_ids,
                    size_t(N) * DSPARK_SHORTLIST_K * sizeof(uint32_t),
                    cudaMemcpyDeviceToDevice, main_stream);
    cudaMemcpyAsync(ctx->d_snap_vals[slot], d_short_vals_base,
                    size_t(N) * DSPARK_SHORTLIST_K * sizeof(float),
                    cudaMemcpyDeviceToDevice, main_stream);
    cudaEventRecord(ctx->main_ready_ev[slot], main_stream);

    // Side stream waits for prior apply reads, prior reset/update event, and snapshot completion.
    if (ctx->apply_in_flight) {
        cudaStreamWaitEvent(ctx->ttt_stream, ctx->apply_done_ev, 0);
        ctx->apply_in_flight = false;
    }
    if (ctx->ttt_in_flight) {
        cudaStreamWaitEvent(ctx->ttt_stream, ctx->ttt_done_ev, 0);
    }
    cudaStreamWaitEvent(ctx->ttt_stream, ctx->main_ready_ev[slot], 0);

    kimi::spec_boost::TokBatch16 tgt_pack{};
    for (uint32_t n = 0u; n < N; ++n) tgt_pack.tok[n] = h_target_tokens[n];

    ctx->step_num++;

    if (ctx->cfg.enable_bigram_cal && h_prev_tokens) {
        kimi::spec_boost::TokBatch16 prev_pack{};
        for (uint32_t n = 0u; n < N; ++n) prev_pack.tok[n] = h_prev_tokens[n];
        kimi::spec_boost::launch_ttt_bigram_update(
            ctx->d_bigram, prev_pack, tgt_pack, N,
            static_cast<uint32_t>(ctx->step_num), ctx->cfg.bigram_decay, ctx->ttt_stream);
    }

    if (ctx->cfg.enable_lora && d_markov_w2) {
        kimi::spec_boost::launch_ttt_adamw_update(
            ctx->d_snap_h[slot], d_markov_w2, ctx->d_snap_ids[slot], ctx->d_snap_vals[slot], tgt_pack,
            ctx->d_A, ctx->d_A_m1, ctx->d_A_m2,
            ctx->d_Bm, ctx->d_Bm_m1, ctx->d_Bm_m2,
            ctx->cfg.enable_hidden_lora ? ctx->d_Bh : nullptr,
            ctx->cfg.enable_hidden_lora ? ctx->d_Bh_m1 : nullptr,
            ctx->cfg.enable_hidden_lora ? ctx->d_Bh_m2 : nullptr,
            ctx->d_r_ttt, ctx->d_dm_ttt, ctx->d_g_dm, ctx->d_g_r, ctx->d_g_A, ctx->d_g_Bm,
            ctx->d_row_metrics, ctx->d_norm_partials, ctx->d_rb_state, ctx->d_metrics,
            ctx->cfg.lr, ctx->cfg.weight_decay, ctx->cfg.grad_clip,
            ctx->cfg.beta1, ctx->cfg.beta2, ctx->cfg.eps, ctx->cfg.lora_scale,
            ctx->cfg.rollback_margin, ctx->cfg.rollback_decay, ctx->cfg.rollback_patience,
            N, ctx->rank, ctx->full_vocab,
            static_cast<uint32_t>(ctx->step_num), ctx->ttt_stream);
        cudaMemcpyAsync(ctx->h_metrics, ctx->d_metrics, sizeof(kimi::spec_boost::TttDeviceMetrics),
                        cudaMemcpyDeviceToHost, ctx->ttt_stream);
        ctx->has_new_metrics = true;
    }

    cudaEventRecord(ctx->slot_done_ev[slot], ctx->ttt_stream);
    cudaEventRecord(ctx->ttt_done_ev, ctx->ttt_stream);
    ctx->slot_in_flight[slot] = true;
    ctx->ttt_in_flight = true;
    return KIMI_FAST_OK;
}

void dspark_online_ttt_observe_verify(
    DSparkOnlineTttCtx* ctx,
    uint32_t drafted_tokens,
    uint32_t accepted_tokens,
    const float* step_conf,
    uint32_t conf_len,
    DSparkTttCalibAdvice* out_advice)
{
    if (!ctx) return;
    ctx->harvest_metrics_nonblocking();

    if (drafted_tokens > 0u) {
        float acc = float(std::min(accepted_tokens, drafted_tokens)) / float(drafted_tokens);
        ctx->ema_acc_rate = 0.85f * ctx->ema_acc_rate + 0.15f * acc;

        // Online confidence calibration: adjust conf_temp if DSpark over/under-estimates acceptance.
        if (step_conf && conf_len > 0u) {
            float pred_sum = 0.0f;
            float prod = 1.0f;
            uint32_t lim = std::min(conf_len, drafted_tokens);
            for (uint32_t i = 0u; i < lim; ++i) {
                prod *= std::min(std::max(step_conf[i], 0.01f), 0.99f);
                pred_sum += prod;
            }
            float pred_rate = pred_sum / float(lim);
            float err = pred_rate - acc;  // >0 = overconfident -> raise temp; <0 = underconfident
            ctx->conf_temp = std::min(1.6f, std::max(0.65f, ctx->conf_temp + 0.12f * err));
        }
    }

    if (out_advice) {
        dspark_online_ttt_get_advice(ctx, out_advice);
    }
}

KimiFastStatus dspark_online_ttt_sync(DSparkOnlineTttCtx* ctx) {
    if (!ctx) return KIMI_FAST_ERR_INVALID_ARG;
    cudaError_t err = cudaStreamSynchronize(ctx->ttt_stream);
    if (err != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    ctx->harvest_metrics_nonblocking();
    return KIMI_FAST_OK;
}

void dspark_online_ttt_get_advice(const DSparkOnlineTttCtx* ctx, DSparkTttCalibAdvice* out_advice) {
    if (!ctx || !out_advice) return;
    out_advice->ema_acc_rate  = ctx->ema_acc_rate;
    out_advice->ema_loss_base = ctx->ema_loss_base;
    out_advice->ema_loss_ttt  = ctx->ema_loss_ttt;
    out_advice->conf_temp     = ctx->conf_temp;
    out_advice->rollbacks     = ctx->rollbacks;
    out_advice->update_steps  = ctx->step_num;

    // Dynamic SpecTree geometry recommendation (100% lossless, pure proposal tuning):
    // - High acceptance (>0.72, code/agents): deep narrow tree (B=12, W=2, D=7) + SAM tail-stitching
    // - Medium acceptance (0.40..0.72, prose): wide balanced SpecTree (B=12, W=4, D=6)
    // - Low acceptance (<0.40, creative/ambiguous): compact wide root-heavy tree (B=8, W=4, D=4)
    if (ctx->ema_acc_rate >= 0.72f) {
        out_advice->recommended_B = 12u;
        out_advice->recommended_W = 2u;
        out_advice->recommended_D = 7u;
    } else if (ctx->ema_acc_rate >= 0.40f) {
        out_advice->recommended_B = 12u;
        out_advice->recommended_W = 4u;
        out_advice->recommended_D = 6u;
    } else {
        out_advice->recommended_B = 8u;
        out_advice->recommended_W = 4u;
        out_advice->recommended_D = 4u;
    }
}

}  // extern "C"

namespace kimi::spec_boost {

bool debug_get_ttt_state_view(const DSparkOnlineTttCtx* ctx, TttDebugStateView* out) {
    if (!ctx || !out) return false;
    out->d_A      = ctx->d_A;
    out->d_A_m1   = ctx->d_A_m1;
    out->d_A_m2   = ctx->d_A_m2;
    out->d_Bm     = ctx->d_Bm;
    out->d_Bm_m1  = ctx->d_Bm_m1;
    out->d_Bm_m2  = ctx->d_Bm_m2;
    out->d_Bh     = ctx->d_Bh;
    out->d_Bh_m1  = ctx->d_Bh_m1;
    out->d_Bh_m2  = ctx->d_Bh_m2;
    out->d_bigram = ctx->d_bigram;
    out->rank     = ctx->rank;
    return true;
}

}  // namespace kimi::spec_boost
