// kernels_extra_dspark.cu — Auxiliary 93-Layer Runtime Kernels:
//   1. Embed lookup (Role::Ple host/device BF16 embed_tokens)
//   2. Fused SiTU activation + MXFP8 act_quant (Layer 0 dense FFN 33792/6 = 5632)
//   3. Routed RMSNorm + residual add + MXFP8 act_quant
//   4. Uneven Vocab (163,840 across 6 ranks: [27312, 27312, 27312, 27312, 27296, 27296])
//      Local Argmax / Top-256 Shortlist + Fast Top-256 Markov Head for DSpark
//   5. Device-side Tree-KDA / Conv1d / Paged FP8 KV Leaf Commit (zero host sync!)
#include "kimi_kernels.cuh"
#include "kimi_ptx.cuh"

namespace kimi {

// Exact 6-rank uneven vocab partition (sum = 4*27312 + 2*27296 = 163,840, all multiples of 16!)
__host__ __device__ __forceinline__ void vocab_rank_slice(uint32_t rank, uint32_t& offset, uint32_t& count) {
    if (rank < 4u) {
        offset = rank * 27312u;
        count  = 27312u;
    } else {
        offset = 4u * 27312u + (rank - 4u) * 27296u;
        count  = 27296u;
    }
}

// 1. Token Embedding Gather (from pinned HOST_NUMA embed_tokens [163840, 7168] BF16)
__global__ __launch_bounds__(256, 4)
void kimi_embed_gather_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ out_h,
    const KimiStepState* __restrict__ d_state,
    const uint32_t* __restrict__ explicit_tokens,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    if (row >= M) return;
    pdl_launch_dependents();
    uint32_t tok = d_state ? d_state->tokens[row] : explicit_tokens[row];
    if (tok >= KIMI_VOCAB) tok = 0u;

    uint32_t idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t col = idx8 * 8u;
    if (col < KIMI_HIDDEN) {
        *reinterpret_cast<uint4*>(out_h + uint64_t(row) * KIMI_HIDDEN + col) =
            *reinterpret_cast<const uint4*>(embed_table + uint64_t(tok) * KIMI_HIDDEN + col);
    }
}

// 2. Fused SiTU Join + MXFP8 act_quant (for Layer 0 Dense FFN [M, 5632])
__global__ __launch_bounds__(256, 4)
void kimi_situ_quant_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    uint32_t width,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    if (row >= M) return;
    uint32_t blk = blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t kb_total = width >> 5u;
    if (blk >= kb_total) return;
    pdl_wait();
    pdl_launch_dependents();

    uint64_t idx = uint64_t(row) * width + blk * 32u + lane;
    float gv = __bfloat162float(gate[idx]);
    float uv = __bfloat162float(up[idx]);
    float y  = situ_join_f32(gv, uv, KIMI_SITU_BETA, KIMI_SITU_LIN_BETA);
    float amax = warp_max_f32(fabsf(y));
    uint32_t sb = act_scale_ue8m0(amax);
    out_q[idx] = quant_e4m3_byte(y, sb);
    if (lane == 0u) out_s[uint64_t(row) * kb_total + blk] = static_cast<uint8_t>(sb);
}

// 3. Fused Routed RMSNorm (3584) + MXFP8 act_quant for up_proj
__global__ __launch_bounds__(256, 4)
void kimi_routed_norm_quant_kernel(
    const float* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ norm_w,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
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

    // 3584 / 256 = 14 elems/thread
    float vals[14];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 14; i++) {
        uint32_t col = i * 256u + tid;
        float v = x_in[uint64_t(row) * KIMI_ROUTED_HIDDEN + col];
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum_f32(sq);
    if (lane == 0u) sm_red[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 8u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_red[0] = rsqrtf(t * (1.0f / float(KIMI_ROUTED_HIDDEN)) + KIMI_RMS_EPS);
    }
    __syncthreads();
    float inv = sm_red[0];

#pragma unroll
    for (int i = 0; i < 14; i++) {
        uint32_t col = i * 256u + tid;
        float y = vals[i] * inv * __bfloat162float(norm_w[col]);
        float amax = warp_max_f32(fabsf(y));
        uint32_t sb = act_scale_ue8m0(amax);
        out_q[uint64_t(row) * KIMI_ROUTED_HIDDEN + col] = quant_e4m3_byte(y, sb);
        if (lane == 0u) {
            out_s[uint64_t(row) * (KIMI_ROUTED_HIDDEN / 32u) + (col >> 5u)] = static_cast<uint8_t>(sb);
        }
    }
}

// 4. Local Vocab Argmax per Rank (uneven slice: 27312 or 27296 -> outputs {val[M], id[M]})
__global__ __launch_bounds__(256, 4)
void kimi_vocab_local_argmax_kernel(
    const __nv_bfloat16* __restrict__ logits,  // [M, local_vocab]
    uint32_t vocab_offset,
    uint32_t local_vocab,
    float* __restrict__ out_val,               // [M]
    uint32_t* __restrict__ out_id,             // [M]
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.x;
    if (row >= M) return;
    pdl_wait();
    pdl_launch_dependents();
    uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    __shared__ float sm_val[8];
    __shared__ uint32_t sm_id[8];

    float best_v = -1e30f;
    uint32_t best_id = 0u;
    const __nv_bfloat16* rp = logits + uint64_t(row) * local_vocab;
    for (uint32_t i = tid; i < local_vocab; i += 256u) {
        float v = __bfloat162float(rp[i]);
        if (v > best_v || (v == best_v && (vocab_offset + i) < best_id)) {
            best_v = v;
            best_id = vocab_offset + i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
        if (ov > best_v || (ov == best_v && oid < best_id)) { best_v = ov; best_id = oid; }
    }
    if (lane == 0u) { sm_val[warp] = best_v; sm_id[warp] = best_id; }
    __syncthreads();
    if (warp == 0u) {
        best_v = (lane < 8u) ? sm_val[lane] : -1e30f;
        best_id = (lane < 8u) ? sm_id[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            uint32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
            if (ov > best_v || (ov == best_v && oid < best_id)) { best_v = ov; best_id = oid; }
        }
        if (lane == 0u) { out_val[row] = best_v; out_id[row] = best_id; }
    }
}

// 4b. Residual accumulate into AttnRes prefix (optional BF16 + optional F32 shared MLP sum!)
__global__ __launch_bounds__(256, 4)
void kimi_add_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ dst_prefix,
    const __nv_bfloat16* __restrict__ delta_a,
    const float* __restrict__ delta_b_f32,
    uint32_t width,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    if (row >= M) return;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    pdl_wait();
    pdl_launch_dependents();
    uint64_t idx = uint64_t(row) * width + col;
    float v = __bfloat162float(dst_prefix[idx]);
    if (delta_a) v += __bfloat162float(delta_a[idx]);
    if (delta_b_f32) v += delta_b_f32[idx];
    dst_prefix[idx] = __float2bfloat16_rn(v);
}

// 5. Fast Top-256 Shortlist Markov Head for DSpark (L2-resident 256 KB vs 196 MB full vocab!)
//    Computes exact z_i(v | u) = base_logit[v] + dot(W1[u], W2[v]) for v in Top-256 shortlist!
__global__ __launch_bounds__(256, 4)
void kimi_dspark_markov_shortlist_kernel(
    const uint32_t* __restrict__ shortlist_ids,    // [256]
    const float* __restrict__ shortlist_base,      // [256]
    const __nv_bfloat16* __restrict__ markov_w1,   // [163840, 512]
    const __nv_bfloat16* __restrict__ markov_w2,   // [163840, 512]
    uint32_t prev_tok,
    float* __restrict__ out_scores,                // [256]
    uint32_t* __restrict__ out_best_tok)           // [1]
{
    uint32_t tid = threadIdx.x;  // 1 thread per shortlist candidate (256 threads!)
    uint32_t warp = tid >> 5u, lane = tid & 31u;
    __shared__ float sm_w1[512];
    __shared__ float sm_bv[8];
    __shared__ uint32_t sm_bi[8];

    const __nv_bfloat16* w1p = markov_w1 + uint64_t(prev_tok) * 512u;
    sm_w1[tid]        = __bfloat162float(w1p[tid]);
    sm_w1[tid + 256u] = __bfloat162float(w1p[tid + 256u]);
    __syncthreads();

    uint32_t cand_id = shortlist_ids[tid];
    const __nv_bfloat16* w2p = markov_w2 + uint64_t(cand_id) * 512u;
    float dot = 0.0f;
#pragma unroll 4
    for (uint32_t d = 0u; d < 512u; d += 2u) {
        __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(w2p + d);
        dot = fmaf(sm_w1[d], __bfloat162float(v2.x), dot);
        dot = fmaf(sm_w1[d + 1u], __bfloat162float(v2.y), dot);
    }
    float sc = shortlist_base[tid] + dot;
    out_scores[tid] = sc;

    float bv = sc;
    uint32_t bi = cand_id;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sm_bv[warp] = bv; sm_bi[warp] = bi; }
    __syncthreads();
    if (warp == 0u) {
        bv = (lane < 8u) ? sm_bv[lane] : -1e30f;
        bi = (lane < 8u) ? sm_bi[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u && out_best_tok) *out_best_tok = bi;
    }
}

// 6. Device-Side Tree-KDA + Conv1d Leaf Commit (copies winning leaf state + conv history -> committed!)
__global__ __launch_bounds__(256, 4)
void kimi_kda_commit_leaf_kernel(
    const float* __restrict__ kda_tree_states,     // [16_nodes, 16_heads, 16384]
    float* __restrict__ kda_committed_state,       // [16_heads, 16384]
    const __nv_bfloat16* __restrict__ conv_tree,   // optional [16_nodes, 9 * 2048]
    __nv_bfloat16* __restrict__ conv_committed,    // optional [9 * 2048]
    const KimiStepState* __restrict__ d_state)
{
    uint32_t acc_cnt = d_state->accepted_count;
    if (acc_cnt == 0u) return;
    uint32_t leaf = d_state->accepted_path[acc_cnt - 1u];
    uint32_t h = blockIdx.y;
    uint32_t idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 < 4096u) {
        const float4* src = reinterpret_cast<const float4*>(
            kda_tree_states + (uint64_t(leaf) * KIMI_HEADS_TP6 + h) * 16384u);
        float4* dst = reinterpret_cast<float4*>(
            kda_committed_state + uint64_t(h) * 16384u);
        dst[idx4] = src[idx4];
    }
    if (conv_tree && conv_committed && h == 0u) {
        // Copy 9 * 2048 BF16 = 18,432 BF16 = 2,304 uint4 (fits within 4,096 threads of h==0!)
        if (idx4 < 2304u) {
            const uint4* csrc = reinterpret_cast<const uint4*>(
                conv_tree + uint64_t(leaf) * (9ull * KIMI_KDA_OUT_TP6));
            uint4* cdst = reinterpret_cast<uint4*>(conv_committed);
            cdst[idx4] = csrc[idx4];
        }
    }
}

void launch_embed_gather(const __nv_bfloat16* embed_table, __nv_bfloat16* out_h,
                         const KimiStepState* d_state, const uint32_t* explicit_tokens,
                         uint32_t explicit_m, cudaStream_t stream) {
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    dim3 g((KIMI_HIDDEN / 8u + 255u) / 256u, gm);
    kimi_embed_gather_kernel<<<g, 256, 0, stream>>>(embed_table, out_h, d_state, explicit_tokens, explicit_m);
}

void launch_situ_quant(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                       uint8_t* out_q, uint8_t* out_s, uint32_t width,
                       const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    dim3 g(((width >> 5u) + 7u) / 8u, gm);
    (void)launch_pdl_if(gm <= KIMI_MAX_DECODE_M, g, dim3(256u), 0u, stream, kimi_situ_quant_kernel,
                        gate, up, out_q, out_s, width, d_state, explicit_m);
}

void launch_routed_norm_quant(const float* x_in, const __nv_bfloat16* norm_w,
                              uint8_t* out_q, uint8_t* out_s,
                              const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    (void)launch_pdl_if(gm <= KIMI_MAX_DECODE_M, dim3(gm), dim3(256u), 0u, stream, kimi_routed_norm_quant_kernel,
                        x_in, norm_w, out_q, out_s, d_state, explicit_m);
}

void launch_dspark_markov_shortlist(const uint32_t* shortlist_ids, const float* shortlist_base,
                                    const __nv_bfloat16* markov_w1, const __nv_bfloat16* markov_w2,
                                    uint32_t prev_tok, float* out_scores, uint32_t* out_best_tok,
                                    cudaStream_t stream) {
    kimi_dspark_markov_shortlist_kernel<<<1, 256, 0, stream>>>(
        shortlist_ids, shortlist_base, markov_w1, markov_w2, prev_tok, out_scores, out_best_tok);
}

void launch_vocab_local_argmax(const __nv_bfloat16* logits, uint32_t vocab_offset, uint32_t local_vocab,
                               float* out_val, uint32_t* out_id,
                               const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    // The callers ignore the result, so latch a failed launch for the step-boundary check.
    latch_launch_error(launch_pdl_if(gm <= KIMI_MAX_DECODE_M, dim3(gm), dim3(256u), 0u, stream,
                                     kimi_vocab_local_argmax_kernel,
                                     logits, vocab_offset, local_vocab, out_val, out_id, d_state, explicit_m));
}

// 4c. Exact Opt-In Per-Rank Top-K (up to 20) + Exact FP64 Local Logsumexp Shard Extraction
__device__ __forceinline__ bool lp_pair_better(
    float va, uint32_t ia, float vb, uint32_t ib)
{
    const bool a_ok = (ia != 0xFFFFFFFFu) && !isnan(va);
    const bool b_ok = (ib != 0xFFFFFFFFu) && !isnan(vb);
    if (!a_ok) return false;
    if (!b_ok) return true;
    return (va > vb) || (va == vb && ia < ib);
}

__global__ __launch_bounds__(256, 2)
void kimi_vocab_local_logprobs_kernel(
    const __nv_bfloat16* __restrict__ logits,     // [M_total, local_vocab]
    uint32_t vocab_offset,
    uint32_t local_vocab,
    const uint32_t* __restrict__ d_row_indices,   // [num_rows] or nullptr -> identity
    const uint32_t* __restrict__ d_chosen_tokens, // [M_total] indexed by src_row
    uint32_t num_rows,
    uint32_t top_k,
    KimiLogprobShard* __restrict__ out_shards)    // [num_rows]
{
    uint32_t out_row = blockIdx.x;
    if (out_row >= num_rows) return;
    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    uint32_t k_clamped = (top_k > KIMI_MAX_TOP_LOGPROBS) ? KIMI_MAX_TOP_LOGPROBS : top_k;
    if (k_clamped == 0u) k_clamped = 1u;

    uint32_t src_row = d_row_indices ? d_row_indices[out_row] : out_row;
    const __nv_bfloat16* rp = logits + uint64_t(src_row) * local_vocab;

    __shared__ float    sm_s[512];
    __shared__ uint32_t sm_id[512];
    __shared__ double   sm_red[8];
    __shared__ uint32_t sm_inf[8];

    sm_s[tid]  = -INFINITY;
    sm_id[tid] = 0xFFFFFFFFu;
    __syncthreads();

    // Pass A: exact top-K via pruned 512-element bitonic merge over 256-element chunks.
    for (uint32_t base = 0u; base < local_vocab; base += 256u) {
        uint32_t idx = base + tid;
        float v = -INFINITY;
        uint32_t gid = 0xFFFFFFFFu;
        if (idx < local_vocab) {
            float lv = __bfloat162float(rp[idx]);
            if (!isnan(lv)) {
                v   = lv;
                gid = vocab_offset + idx;
            }
        }
        const float kth_v     = sm_s[k_clamped - 1u];
        const uint32_t kth_id = sm_id[k_clamped - 1u];
        const bool takes      = lp_pair_better(v, gid, kth_v, kth_id);
        if (__syncthreads_or(takes ? 1 : 0)) {
            sm_s[256u + tid]  = takes ? v : -INFINITY;
            sm_id[256u + tid] = takes ? gid : 0xFFFFFFFFu;
            for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
                for (uint32_t j = (k >> 1u); j > 0u; j >>= 1u) {
                    __syncthreads();
                    uint32_t lo = tid & (j - 1u);
                    uint32_t hi = (tid - lo) << 1u;
                    uint32_t p  = hi | lo;
                    uint32_t q  = p | j;
                    float vp = sm_s[p], vq = sm_s[q];
                    uint32_t ip = sm_id[p], iq = sm_id[q];
                    bool desc = ((p & k) == 0u);
                    bool sw = desc ? lp_pair_better(vq, iq, vp, ip)
                                   : lp_pair_better(vp, ip, vq, iq);
                    if (sw) {
                        sm_s[p]  = vq; sm_id[p]  = iq;
                        sm_s[q]  = vp; sm_id[q]  = ip;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Pass B: exact FP64 exp(double) shard sum + +Inf entry count.
    const float  local_max_f     = sm_s[0];
    const bool   have_finite_max = (sm_id[0] != 0xFFFFFFFFu) && isfinite(local_max_f);
    const double local_max_d     = have_finite_max ? static_cast<double>(local_max_f) : 0.0;
    double   sum_exp = 0.0;
    uint32_t inf_cnt = 0u;
    if (sm_id[0] != 0xFFFFFFFFu) {
        for (uint32_t i = tid; i < local_vocab; i += 256u) {
            float v = __bfloat162float(rp[i]);
            if (isnan(v)) continue;
            if (isinf(v) && v > 0.0f) {
                inf_cnt += 1u;
            } else if (have_finite_max && isfinite(v)) {
                sum_exp += exp(static_cast<double>(v) - local_max_d);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_exp += __shfl_xor_sync(0xFFFFFFFFu, sum_exp, off);
        inf_cnt += __shfl_xor_sync(0xFFFFFFFFu, inf_cnt, off);
    }
    if (lane == 0u) {
        sm_red[warp] = sum_exp;
        sm_inf[warp] = inf_cnt;
    }
    __syncthreads();

    double   total_sum_exp = 0.0;
    uint32_t total_inf_cnt = 0u;
    if (warp == 0u) {
        double   t = (lane < 8u) ? sm_red[lane] : 0.0;
        uint32_t c = (lane < 8u) ? sm_inf[lane] : 0u;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
            c += __shfl_xor_sync(0xFFFFFFFFu, c, off);
        }
        total_sum_exp = t;
        total_inf_cnt = c;
    }

    if (tid < k_clamped) {
        out_shards[out_row].top_ids[tid]    = sm_id[tid];
        out_shards[out_row].top_logits[tid] = sm_s[tid];
    } else if (tid < KIMI_MAX_TOP_LOGPROBS) {
        out_shards[out_row].top_ids[tid]    = 0xFFFFFFFFu;
        out_shards[out_row].top_logits[tid] = -INFINITY;
    }

    if (tid == 0u) {
        uint32_t cid  = d_chosen_tokens ? d_chosen_tokens[src_row] : 0u;
        float    cl   = 0.0f;
        uint32_t cval = 0u;
        if (cid >= vocab_offset) {
            uint32_t rel = cid - vocab_offset;
            if (rel < local_vocab) {
                float cv = __bfloat162float(rp[rel]);
                cl   = cv;
                cval = isnan(cv) ? 2u : 1u;
            }
        }
        out_shards[out_row].shard_sum    = total_sum_exp;
        out_shards[out_row].local_max    = have_finite_max ? local_max_f : -INFINITY;
        out_shards[out_row].chosen_logit = cl;
        out_shards[out_row].top_k        = k_clamped;
        out_shards[out_row].inf_count    = total_inf_cnt;
        out_shards[out_row].chosen_valid = cval;
        out_shards[out_row].reserved0    = 0u;
    }
}

void launch_vocab_local_logprobs(
    const __nv_bfloat16* logits,
    uint32_t vocab_offset,
    uint32_t local_vocab,
    const uint32_t* d_row_indices,
    const uint32_t* d_chosen_tokens,
    uint32_t num_rows,
    uint32_t top_k,
    KimiLogprobShard* out_shards,
    cudaStream_t stream)
{
    if (num_rows == 0u || local_vocab == 0u || !logits || !out_shards) return;
    kimi_vocab_local_logprobs_kernel<<<num_rows, 256, 0, stream>>>(
        logits, vocab_offset, local_vocab, d_row_indices, d_chosen_tokens,
        num_rows, top_k, out_shards);
}

void launch_add_residual_bf16(__nv_bfloat16* dst_prefix, const __nv_bfloat16* delta_a,
                              const float* delta_b_f32, uint32_t width,
                              const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    dim3 g((width + 255u) / 256u, gm);
    (void)launch_pdl_if(gm <= KIMI_MAX_DECODE_M, g, dim3(256u), 0u, stream, kimi_add_residual_bf16_kernel,
                        dst_prefix, delta_a, delta_b_f32, width, d_state, explicit_m);
}

void launch_kda_commit_leaf(const float* kda_tree_states, float* kda_committed_state,
                            const KimiStepState* d_state, cudaStream_t stream,
                            const __nv_bfloat16* conv_tree_hist,
                            __nv_bfloat16* conv_committed_hist) {
    dim3 g(16u, KIMI_HEADS_TP6);
    kimi_kda_commit_leaf_kernel<<<g, 256, 0, stream>>>(
        kda_tree_states, kda_committed_state, conv_tree_hist, conv_committed_hist, d_state);
}

// 7. Pack [moe_accum(3584) || shared_out(7168)] -> [M, 10752] BF16 for 1 combined FFN AllReduce!
__global__ __launch_bounds__(256, 4)
void kimi_pack_moe_shared_bf16_kernel(
    const float* __restrict__ moe_accum_f32,
    const float* __restrict__ shared_f32,
    __nv_bfloat16* __restrict__ packed_out,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    if (row >= M) return;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= KIMI_MOE_SHARED_COLS) return;
    float v = (col < KIMI_ROUTED_HIDDEN)
        ? moe_accum_f32[uint64_t(row) * KIMI_ROUTED_HIDDEN + col]
        : (shared_f32 ? shared_f32[uint64_t(row) * KIMI_HIDDEN + (col - KIMI_ROUTED_HIDDEN)] : 0.0f);
    packed_out[uint64_t(row) * KIMI_MOE_SHARED_COLS + col] = __float2bfloat16_rn(v);
}

// 8. Post-AllReduce Routed RMSNorm on full [M, 3584] slice of packed_full [M, 10752] -> MXFP8!
__global__ __launch_bounds__(256, 4)
void kimi_routed_norm_quant_packed_bf16_kernel(
    const __nv_bfloat16* __restrict__ packed_full,
    const __nv_bfloat16* __restrict__ norm_w,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.x;
    if (row >= M) return;
    uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    __shared__ float sm_red[8];

    const __nv_bfloat16* rp = packed_full + uint64_t(row) * KIMI_MOE_SHARED_COLS;
    float vals[14];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 14; i++) {
        uint32_t col = i * 256u + tid;
        float v = __bfloat162float(rp[col]);
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum_f32(sq);
    if (lane == 0u) sm_red[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 8u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_red[0] = rsqrtf(t * (1.0f / float(KIMI_ROUTED_HIDDEN)) + KIMI_RMS_EPS);
    }
    __syncthreads();
    float inv = sm_red[0];

#pragma unroll
    for (int i = 0; i < 14; i++) {
        uint32_t col = i * 256u + tid;
        float y = vals[i] * inv * __bfloat162float(norm_w[col]);
        float amax = warp_max_f32(fabsf(y));
        uint32_t sb = act_scale_ue8m0(amax);
        out_q[uint64_t(row) * KIMI_ROUTED_HIDDEN + col] = quant_e4m3_byte(y, sb);
        if (lane == 0u) {
            out_s[uint64_t(row) * (KIMI_ROUTED_HIDDEN / 32u) + (col >> 5u)] = static_cast<uint8_t>(sb);
        }
    }
}

// 9. FFN final add: prefix += up_proj_out + packed_full[:, 3584..10752]
__global__ __launch_bounds__(256, 4)
void kimi_add_routed_shared_residual_kernel(
    __nv_bfloat16* __restrict__ dst_prefix,
    const __nv_bfloat16* __restrict__ up_proj_out,
    const __nv_bfloat16* __restrict__ packed_full,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    if (row >= M) return;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= KIMI_HIDDEN) return;
    uint64_t idx = uint64_t(row) * KIMI_HIDDEN + col;
    float p = __bfloat162float(dst_prefix[idx]);
    float u = __bfloat162float(up_proj_out[idx]);
    float s = __bfloat162float(packed_full[uint64_t(row) * KIMI_MOE_SHARED_COLS + KIMI_ROUTED_HIDDEN + col]);
    dst_prefix[idx] = __float2bfloat16_rn(p + u + s);
}

void launch_pack_moe_shared_bf16(const float* moe_accum_f32, const float* shared_f32,
                                 __nv_bfloat16* packed_out, const KimiStepState* d_state,
                                 uint32_t explicit_m, cudaStream_t stream) {
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    dim3 g((KIMI_MOE_SHARED_COLS + 255u) / 256u, gm);
    kimi_pack_moe_shared_bf16_kernel<<<g, 256, 0, stream>>>(
        moe_accum_f32, shared_f32, packed_out, d_state, explicit_m);
}

void launch_routed_norm_quant_packed_bf16(const __nv_bfloat16* packed_full, const __nv_bfloat16* norm_w,
                                          uint8_t* out_q, uint8_t* out_s,
                                          const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    kimi_routed_norm_quant_packed_bf16_kernel<<<gm, 256, 0, stream>>>(
        packed_full, norm_w, out_q, out_s, d_state, explicit_m);
}

void launch_add_routed_shared_residual(__nv_bfloat16* dst_prefix, const __nv_bfloat16* up_proj_out,
                                       const __nv_bfloat16* packed_full,
                                       const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    dim3 g((KIMI_HIDDEN + 255u) / 256u, gm);
    kimi_add_routed_shared_residual_kernel<<<g, 256, 0, stream>>>(
        dst_prefix, up_proj_out, packed_full, d_state, explicit_m);
}

// Pure-FP32 MoE+Shared pack / post-AllReduce routed_norm / final residual add (zero early BF16 rounding!)
__global__ __launch_bounds__(256, 4)
void kimi_pack_moe_shared_f32_kernel(
    const float* __restrict__ moe_accum_f32,
    const float* __restrict__ shared_f32,
    float* __restrict__ packed_out_f32,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    if (row >= M) return;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= KIMI_MOE_SHARED_COLS) return;
    pdl_wait();
    pdl_launch_dependents();
    float v = (col < KIMI_ROUTED_HIDDEN)
        ? moe_accum_f32[uint64_t(row) * KIMI_ROUTED_HIDDEN + col]
        : (shared_f32 ? shared_f32[uint64_t(row) * KIMI_HIDDEN + (col - KIMI_ROUTED_HIDDEN)] : 0.0f);
    packed_out_f32[uint64_t(row) * KIMI_MOE_SHARED_COLS + col] = v;
}

__global__ __launch_bounds__(256, 4)
void kimi_routed_norm_quant_packed_f32_kernel(
    const float* __restrict__ packed_full_f32,
    const __nv_bfloat16* __restrict__ norm_w,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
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

    const float* rp = packed_full_f32 + uint64_t(row) * KIMI_MOE_SHARED_COLS;
    float vals[14];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 14; i++) {
        uint32_t col = i * 256u + tid;
        float v = rp[col];
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum_f32(sq);
    if (lane == 0u) sm_red[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 8u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_red[0] = rsqrtf(t * (1.0f / float(KIMI_ROUTED_HIDDEN)) + KIMI_RMS_EPS);
    }
    __syncthreads();
    float inv = sm_red[0];

#pragma unroll
    for (int i = 0; i < 14; i++) {
        uint32_t col = i * 256u + tid;
        float y = vals[i] * inv * __bfloat162float(norm_w[col]);
        float amax = warp_max_f32(fabsf(y));
        uint32_t sb = act_scale_ue8m0(amax);
        out_q[uint64_t(row) * KIMI_ROUTED_HIDDEN + col] = quant_e4m3_byte(y, sb);
        if (lane == 0u) {
            out_s[uint64_t(row) * (KIMI_ROUTED_HIDDEN / 32u) + (col >> 5u)] = static_cast<uint8_t>(sb);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void kimi_add_routed_shared_residual_f32_kernel(
    __nv_bfloat16* __restrict__ dst_prefix,
    const __nv_bfloat16* __restrict__ up_proj_out,
    const float* __restrict__ packed_full_f32,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t row = blockIdx.y;
    if (row >= M) return;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= KIMI_HIDDEN) return;
    pdl_wait();
    pdl_launch_dependents();
    uint64_t idx = uint64_t(row) * KIMI_HIDDEN + col;
    float p = __bfloat162float(dst_prefix[idx]);
    float u = __bfloat162float(up_proj_out[idx]);
    float s = packed_full_f32[uint64_t(row) * KIMI_MOE_SHARED_COLS + KIMI_ROUTED_HIDDEN + col];
    dst_prefix[idx] = __float2bfloat16_rn(p + u + s);
}

void launch_pack_moe_shared_f32(const float* moe_accum_f32, const float* shared_f32,
                                float* packed_out_f32, const KimiStepState* d_state,
                                uint32_t explicit_m, cudaStream_t stream) {
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    dim3 g((KIMI_MOE_SHARED_COLS + 255u) / 256u, gm);
    (void)launch_pdl_if(gm <= KIMI_MAX_DECODE_M, g, dim3(256u), 0u, stream, kimi_pack_moe_shared_f32_kernel,
                        moe_accum_f32, shared_f32, packed_out_f32, d_state, explicit_m);
}

void launch_routed_norm_quant_packed_f32(const float* packed_full_f32, const __nv_bfloat16* norm_w,
                                         uint8_t* out_q, uint8_t* out_s,
                                         const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    (void)launch_pdl_if(gm <= KIMI_MAX_DECODE_M, dim3(gm), dim3(256u), 0u, stream,
                        kimi_routed_norm_quant_packed_f32_kernel,
                        packed_full_f32, norm_w, out_q, out_s, d_state, explicit_m);
}

void launch_add_routed_shared_residual_f32(__nv_bfloat16* dst_prefix, const __nv_bfloat16* up_proj_out,
                                           const float* packed_full_f32,
                                           const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    uint32_t gm = (explicit_m > 0u) ? explicit_m : KIMI_MAX_DECODE_M;
    dim3 g((KIMI_HIDDEN + 255u) / 256u, gm);
    (void)launch_pdl_if(gm <= KIMI_MAX_DECODE_M, g, dim3(256u), 0u, stream, kimi_add_routed_shared_residual_f32_kernel,
                        dst_prefix, up_proj_out, packed_full_f32, d_state, explicit_m);
}

// ============================================================================
// Sharded FP64 Philox4x32-10 Gumbel-Max Argmax (T == 0 greedy & T > 0 exact)
// Matches sched_v7/seq_pool.cpp bit-for-bit using explicit IEEE-754 RN ops.
// ============================================================================
namespace gumbel_detail {

static constexpr uint32_t PHILOX_M0 = 0xD2511F53u;
static constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;
static constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;
static constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;
static constexpr double   PHILOX_GUMBEL_MAX_UPPER = 36.736801;

__device__ __forceinline__ void philox4x32_10(uint32_t ctr[4], uint32_t key[2]) {
#pragma unroll
    for (int r = 0; r < 10; r++) {
        uint64_t p0 = uint64_t(PHILOX_M0) * uint64_t(ctr[0]);
        uint64_t p1 = uint64_t(PHILOX_M1) * uint64_t(ctr[2]);
        uint32_t n0 = static_cast<uint32_t>(p1 >> 32u) ^ ctr[1] ^ key[0];
        uint32_t n1 = static_cast<uint32_t>(p1);
        uint32_t n2 = static_cast<uint32_t>(p0 >> 32u) ^ ctr[3] ^ key[1];
        uint32_t n3 = static_cast<uint32_t>(p0);
        ctr[0] = n0; ctr[1] = n1; ctr[2] = n2; ctr[3] = n3;
        key[0] += PHILOX_W0;
        key[1] += PHILOX_W1;
    }
}

__device__ __forceinline__ double philox_uniform_f64(
    uint64_t seed, uint64_t abs_pos, uint32_t global_id)
{
    uint32_t ctr[4] = {
        global_id,
        static_cast<uint32_t>(abs_pos),
        static_cast<uint32_t>(abs_pos >> 32u),
        0u
    };
    uint32_t key[2] = {
        static_cast<uint32_t>(seed),
        static_cast<uint32_t>(seed >> 32u)
    };
    philox4x32_10(ctr, key);
    uint64_t bits = (uint64_t(ctr[0]) << 20u) ^ (uint64_t(ctr[1]) >> 12u);
    return (double(bits & ((1ull << 52u) - 1ull)) + 0.5) * (1.0 / double(1ull << 52u));
}

__device__ __forceinline__ double philox_gumbel_upper_from_u(double u) {
    if (u <= 0.5)    return 0.366513;
    if (u <= 0.9)    return 2.250368;
    if (u <= 0.99)   return 4.600150;
    if (u <= 0.999)  return 6.907256;
    if (u <= 0.9999) return 9.210291;
    return PHILOX_GUMBEL_MAX_UPPER;
}

__device__ __forceinline__ double gumbel_score_from_u_f64(float bf16_logit, double inv_t, double u) {
    double g = -log(-log(u));
    return __dadd_rn(__dmul_rn(double(bf16_logit), inv_t), g);
}

__device__ __forceinline__ double gumbel_score_f64(
    float bf16_logit, float temperature, uint64_t seed, uint64_t abs_pos, uint32_t global_id)
{
    double u = philox_uniform_f64(seed, abs_pos, global_id);
    double inv_t = __ddiv_rn(1.0, double(temperature));
    return gumbel_score_from_u_f64(bf16_logit, inv_t, u);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16u);
}

__device__ __forceinline__ bool pair_is_better_f32(float sa, uint32_t ia, float sb, uint32_t ib) {
    bool na = isnan(sa), nb = isnan(sb);
    if (na != nb) return !na;
    if (na && nb) return ia < ib;
    return (sa > sb) || (sa == sb && ia < ib);
}

__device__ __forceinline__ bool pair_is_better_f64(double sa, uint32_t ia, double sb, uint32_t ib) {
    bool na = isnan(sa), nb = isnan(sb);
    if (na != nb) return !na;
    if (na && nb) return ia < ib;
    return (sa > sb) || (sa == sb && ia < ib);
}

__device__ __forceinline__ bool can_cert_prune_f64(
    double upper_score, uint32_t cand_id, double inc_score, uint32_t inc_id)
{
    if (isnan(upper_score) || isnan(inc_score)) return false;
    return (upper_score < inc_score) || (upper_score == inc_score && cand_id > inc_id);
}

__device__ __forceinline__ void warp_reduce_argmax_f64(double& score, uint32_t& id) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double   os = __shfl_xor_sync(0xFFFFFFFFu, score, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, off);
        if (pair_is_better_f64(os, oi, score, id)) {
            score = os;
            id    = oi;
        }
    }
}

__global__ __launch_bounds__(512, 2)
void sharded_gumbel_argmax_f64_kernel(
    const uint16_t* __restrict__          bf16_logits,
    uint32_t                              M,
    uint32_t                              N_local,
    uint32_t                              vocab_offset,
    float                                 temperature,
    uint64_t                              seed,
    const uint64_t* __restrict__          d_abs_pos,
    KimiLmHeadArgmaxPairF64* __restrict__ out_pairs)
{
    uint32_t row = blockIdx.x;
    if (row >= M) return;

    uint64_t abs_pos = d_abs_pos ? d_abs_pos[row] : uint64_t(row);
    const uint16_t* logits_row = bf16_logits + uint64_t(row) * N_local;

    double   best_s  = NAN;
    uint32_t best_id = 0xFFFFFFFFu;
    const bool use_gumbel = (temperature > 0.0f);

    if (!use_gumbel) {
        for (uint32_t i = threadIdx.x; i < N_local; i += blockDim.x) {
            float v = bf16_bits_to_f32(logits_row[i]);
            uint32_t gid = vocab_offset + i;
            if (pair_is_better_f64(double(v), gid, best_s, best_id)) {
                best_s  = double(v);
                best_id = gid;
            }
        }
    } else {
        const double inv_t = __ddiv_rn(1.0, double(temperature));
        float    max_v  = NAN;
        uint32_t max_id = 0xFFFFFFFFu;
        for (uint32_t i = threadIdx.x; i < N_local; i += blockDim.x) {
            float v = bf16_bits_to_f32(logits_row[i]);
            uint32_t gid = vocab_offset + i;
            if (pair_is_better_f32(v, gid, max_v, max_id)) {
                max_v  = v;
                max_id = gid;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float    ov = __shfl_xor_sync(0xFFFFFFFFu, max_v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, max_id, off);
            if (pair_is_better_f32(ov, oi, max_v, max_id)) { max_v = ov; max_id = oi; }
        }
        __shared__ float    sm_mv[16];
        __shared__ uint32_t sm_mi[16];
        __shared__ double   sm_seed_s;
        __shared__ uint32_t sm_seed_id;
        uint32_t warp = threadIdx.x >> 5u;
        uint32_t lane = threadIdx.x & 31u;
        if (lane == 0u) { sm_mv[warp] = max_v; sm_mi[warp] = max_id; }
        __syncthreads();
        if (warp == 0u) {
            float    wv = (lane < 16u) ? sm_mv[lane] : NAN;
            uint32_t wi = (lane < 16u) ? sm_mi[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float    ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                if (pair_is_better_f32(ov, oi, wv, wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0u) {
                sm_seed_id = wi;
                sm_seed_s  = (wi != 0xFFFFFFFFu) ? gumbel_score_f64(wv, temperature, seed, abs_pos, wi) : NAN;
            }
        }
        __syncthreads();
        best_s  = sm_seed_s;
        best_id = sm_seed_id;

        for (uint32_t i = threadIdx.x; i < N_local; i += blockDim.x) {
            float v = bf16_bits_to_f32(logits_row[i]);
            uint32_t gid = vocab_offset + i;
            double scaled = __dmul_rn(double(v), inv_t);
            if (!isnan(scaled) && !isnan(best_s)) {
                double max_possible = __dadd_rn(scaled, PHILOX_GUMBEL_MAX_UPPER);
                if (can_cert_prune_f64(max_possible, gid, best_s, best_id)) continue;
            }
            double u = philox_uniform_f64(seed, abs_pos, gid);
            if (!isnan(scaled) && !isnan(best_s)) {
                double ub = __dadd_rn(scaled, philox_gumbel_upper_from_u(u));
                if (can_cert_prune_f64(ub, gid, best_s, best_id)) continue;
            }
            double sc = gumbel_score_from_u_f64(v, inv_t, u);
            if (pair_is_better_f64(sc, gid, best_s, best_id)) {
                best_s  = sc;
                best_id = gid;
            }
        }
    }

    warp_reduce_argmax_f64(best_s, best_id);

    __shared__ double   sm_s[16];
    __shared__ uint32_t sm_id[16];
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        sm_s[warp]  = best_s;
        sm_id[warp] = best_id;
    }
    __syncthreads();

    if (warp == 0u) {
        double   ws = (lane < 16u) ? sm_s[lane]  : NAN;
        uint32_t wi = (lane < 16u) ? sm_id[lane] : 0xFFFFFFFFu;
        warp_reduce_argmax_f64(ws, wi);
        if (lane == 0u) {
            out_pairs[row].score     = ws;
            out_pairs[row].global_id = wi;
            out_pairs[row]._pad      = 0u;
        }
    }
}

}  // namespace gumbel_detail

}  // namespace kimi

extern "C" KimiLmHeadCertStatus kimi_lmhead_sharded_gumbel_argmax_f64(
    const uint16_t*          d_bf16_logits,
    uint32_t                 M,
    uint32_t                 N_local,
    uint32_t                 vocab_offset,
    float                    temperature,
    uint64_t                 seed,
    const uint64_t*          d_abs_pos,
    KimiLmHeadArgmaxPairF64* d_out_pairs,
    cudaStream_t             stream)
{
    if (!d_bf16_logits || !d_out_pairs || M == 0u || M > KIMI_MAX_DECODE_M ||
        N_local == 0u || uint64_t(vocab_offset) + uint64_t(N_local) >= uint64_t(0xFFFFFFFFu) ||
        temperature < 0.0f || !isfinite(temperature)) {
        return KIMI_LMHEAD_CERT_ERR_INVALID_ARG;
    }
    kimi::gumbel_detail::sharded_gumbel_argmax_f64_kernel<<<M, 512, 0, stream>>>(
        d_bf16_logits, M, N_local, vocab_offset, temperature, seed, d_abs_pos, d_out_pairs);
    return (cudaGetLastError() == cudaSuccess) ? KIMI_LMHEAD_CERT_OK : KIMI_LMHEAD_CERT_ERR_CUDA;
}
