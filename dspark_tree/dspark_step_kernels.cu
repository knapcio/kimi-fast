// dspark_step_kernels.cu — Kernels of the compile-time DSpark step variants (dspark_step_variants.h).
// Kept in its own translation unit so the default build's dspark_kernels.cu code generation is untouched; with
// every variant at 0 this file compiles to no kernels.
#include "dspark_kernels.cuh"
#include "../include/kimi_ptx.cuh"
#include "../include/kimi_turbo_w6a8.cuh"
#include <math.h>

namespace kimi::dspark {

namespace {

#if KIMI_DSPARK_GQA_TILED
// ============================================================================
// Tiled C=1 sliding-window GQA + output MXFP8 act_quant.
// One CTA per (block row, KV head, chunk of up to 3 query heads[, split]); one warp per query head. The CTA stages 32-key K / V
// tiles of its row's window in shared memory (16-byte cp.async, one ring-slot computation per staged chunk), lane j
// scores key j, and the warp folds the tile's keys into its running (m, d, o) in increasing key order.
// Per key and query the arithmetic equals dspark_gqa_causal_quant_kernel: the score is the same binary tree of
// fmaf(q0, k0, q1 * k1) leaves (lane l: dims l and l + 32) that warp_sum_f32 forms, the running maximum is the
// same fmaxf fold (taken as a prefix maximum over the tile), alpha and w are the same expf terms (alpha is exactly
// 1 when the maximum is unchanged, so its expf is skipped) and o / d take the same fmaf per key. Lane l owns output
// dims 2l and 2l + 1; the epilogue quantizes the same values per 32-dim block.
// ============================================================================
constexpr uint32_t kGqaTile     = 32u;
constexpr uint32_t kGqaKPitch   = 72u;  // BF16 per staged K row: 144 B, conflict-free 16-byte row reads
constexpr uint32_t kGqaMaxWarps = 3u;   // warps (query heads) per CTA
constexpr uint32_t kGqaPartial  = 66u;  // floats per (query, split) partial: o[64], m, d
constexpr float    kGqaScale    = 0.125f;  // 1 / sqrt(64)

__device__ __forceinline__ void gqa_cp_async16(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void gqa_cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void gqa_cp_async_wait1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }

__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16u); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

// warp_sum_f32 over lanes l = 0..31 of fmaf(q[l], k[l], q[l + 32] * k[l + 32]), evaluated by one thread in the
// butterfly's exact pairing: a[i] = v[i] + v[i+16], b[i] = a[i] + a[i+8], c[i] = b[i] + b[i+4], d[i] = c[i] + c[i+2],
// d[0] + d[1] (float addition is commutative, so every lane of the butterfly holds this value).
__device__ __forceinline__ float gqa_tree_score(const float (&q)[64], const __nv_bfloat16* krow) {
    const uint4* kp = reinterpret_cast<const uint4*>(krow);
    float a[16];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        // Chunks h, h + 2, h + 4, h + 6 hold dims 8h + e, 8h + 16 + e, 8h + 32 + e, 8h + 48 + e (e = 0..7).
        const uint4 c0 = kp[h], c1 = kp[h + 2], c2 = kp[h + 4], c3 = kp[h + 6];
        const uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w}, w1[4] = {c1.x, c1.y, c1.z, c1.w};
        const uint32_t w2[4] = {c2.x, c2.y, c2.z, c2.w}, w3[4] = {c3.x, c3.y, c3.z, c3.w};
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int i = 8 * h + e;
            const float k0  = (e & 1) ? bf16_hi(w0[e >> 1]) : bf16_lo(w0[e >> 1]);  // dim i
            const float k16 = (e & 1) ? bf16_hi(w1[e >> 1]) : bf16_lo(w1[e >> 1]);  // dim i + 16
            const float k32 = (e & 1) ? bf16_hi(w2[e >> 1]) : bf16_lo(w2[e >> 1]);  // dim i + 32
            const float k48 = (e & 1) ? bf16_hi(w3[e >> 1]) : bf16_lo(w3[e >> 1]);  // dim i + 48
            const float v_i   = __fmaf_rn(q[i], k0, __fmul_rn(q[i + 32], k32));
            const float v_i16 = __fmaf_rn(q[i + 16], k16, __fmul_rn(q[i + 48], k48));
            a[i] = __fadd_rn(v_i, v_i16);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) a[i] = __fadd_rn(a[i], a[i + 8]);
#pragma unroll
    for (int i = 0; i < 4; i++) a[i] = __fadd_rn(a[i], a[i + 4]);
    a[0] = __fadd_rn(a[0], a[2]);
    a[1] = __fadd_rn(a[1], a[3]);
    return __fadd_rn(a[0], a[1]);
}

// Same epilogue as dspark_gqa_causal_quant_kernel on lane l's dims 2l, 2l + 1: block 0 = lanes 0..15, block 1 = 16..31.
__device__ __forceinline__ void gqa_store_quant(float o0, float o1, float d, uint32_t lane, uint32_t row, uint32_t qh,
                                                uint32_t q_heads, uint8_t* __restrict__ out_q,
                                                uint8_t* __restrict__ out_s) {
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    o0 *= inv_d;
    o1 *= inv_d;
    float amax = fmaxf(fabsf(o0), fabsf(o1));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const uint32_t sb = act_scale_ue8m0(amax);
    const uint32_t out_width = q_heads * DSPARK_HEAD_DIM;
    const uint64_t out_base = uint64_t(row) * out_width + uint64_t(qh) * DSPARK_HEAD_DIM;
    const uint16_t pair = uint16_t(quant_e4m3_byte(o0, sb)) | uint16_t(uint16_t(quant_e4m3_byte(o1, sb)) << 8u);
    *reinterpret_cast<uint16_t*>(out_q + out_base + 2u * lane) = pair;
    if ((lane & 15u) == 0u) {
        out_s[uint64_t(row) * (out_width >> 5u) + qh * 2u + (lane >> 4u)] = static_cast<uint8_t>(sb);
    }
}

template <bool kSplit>
__global__ __launch_bounds__(kGqaMaxWarps * 32u)
void dspark_gqa_tiled_quant_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    const uint32_t* __restrict__ blk_pos,
    uint32_t ctx_kv_len,
    uint32_t ctx_kv_min,
    const uint32_t* __restrict__ ctx_kv_len_dev,
    const uint32_t* __restrict__ ctx_kv_min_dev,
    uint32_t cache_cap,
    uint32_t branch_len,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t qh_per_cta,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    float* __restrict__ partials,
    uint32_t* __restrict__ counters)
{
    __shared__ __align__(16) __nv_bfloat16 sk[2][kGqaTile][kGqaKPitch];
    __shared__ __align__(16) __nv_bfloat16 sv[2][kGqaTile][DSPARK_HEAD_DIM];
    __shared__ float2 saw[kGqaMaxWarps][kGqaTile];
    __shared__ uint32_t s_last;

    const uint32_t row  = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t G = q_heads / kv_heads;
    const uint32_t chunks = (G + qh_per_cta - 1u) / qh_per_cta;
    const uint32_t kvh = blockIdx.x / chunks;
    const uint32_t qh = kvh * G + (blockIdx.x - kvh * chunks) * qh_per_cta + warp;
    const bool active = warp < qh_per_cta && qh < (kvh + 1u) * G;

    const uint32_t kv_len_eff = ctx_kv_len_dev ? (*ctx_kv_len_dev) : ctx_kv_len;
    const uint32_t kv_min_eff = ctx_kv_min_dev ? (*ctx_kv_min_dev) : ctx_kv_min;
    const uint32_t q_pos = blk_pos[row];

    // The row's committed window [win_lo, ctx_hi), as in dspark_gqa_causal_quant_kernel.
    uint32_t win_lo = (q_pos + 1u > DSPARK_SLIDING_WINDOW) ? (q_pos + 1u - DSPARK_SLIDING_WINDOW) : 0u;
    const uint32_t ctx_hi = (kv_len_eff < q_pos + 1u) ? kv_len_eff : (q_pos + 1u);
    if (cache_cap > 0u && kv_len_eff > cache_cap) {
        const uint32_t oldest = kv_len_eff - cache_cap;
        if (win_lo < oldest) win_lo = oldest;
    }
    if (win_lo < kv_min_eff) win_lo = kv_min_eff;

    // This CTA's keys [t_lo, t_hi): the whole window, or its part in split blockIdx.z (fixed absolute ranges of
    // KIMI_DSPARK_GQA_SPLIT_KEYS keys ending at kv_len; the first and last splits are open-ended).
    uint32_t t_lo = win_lo, t_hi = (cache_cap > 0u) ? ctx_hi : win_lo;
    const uint32_t split = kSplit ? blockIdx.z : 0u;
    if constexpr (kSplit) {
        const int64_t anchor = int64_t(kv_len_eff) - int64_t(KIMI_DSPARK_GQA_SPLITS * KIMI_DSPARK_GQA_SPLIT_KEYS);
        const int64_t s_lo = anchor + int64_t(split) * KIMI_DSPARK_GQA_SPLIT_KEYS;
        const int64_t s_hi = s_lo + KIMI_DSPARK_GQA_SPLIT_KEYS;
        if (split > 0u && int64_t(t_lo) < s_lo) t_lo = uint32_t(s_lo);
        if (split + 1u < KIMI_DSPARK_GQA_SPLITS && int64_t(t_hi) > s_hi) t_hi = uint32_t(s_hi > 0 ? s_hi : 0);
    }
    if (t_hi < t_lo) t_hi = t_lo;
    const uint32_t cap_mask = ((cache_cap & (cache_cap - 1u)) == 0u) ? cache_cap - 1u : 0u;

    float qf[64];
    float qb0 = 0.0f, qb1 = 0.0f;  // dims lane, lane + 32 for the block-key butterfly
    if (active) {
        const __nv_bfloat16* qp = q + (uint64_t(row) * q_heads + qh) * DSPARK_HEAD_DIM;
        const uint4* q4 = reinterpret_cast<const uint4*>(qp);
#pragma unroll
        for (int c = 0; c < 8; c++) {
            const uint4 v = q4[c];
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int e = 0; e < 4; e++) {
                qf[8 * c + 2 * e]      = __fmul_rn(bf16_lo(w[e]), kGqaScale);
                qf[8 * c + 2 * e + 1]  = __fmul_rn(bf16_hi(w[e]), kGqaScale);
            }
        }
        qb0 = __fmul_rn(__bfloat162float(qp[lane]), kGqaScale);
        qb1 = __fmul_rn(__bfloat162float(qp[lane + 32u]), kGqaScale);
    }

    float m = -1e38f, d = 0.0f, o0 = 0.0f, o1 = 0.0f;

    auto stage = [&](uint32_t buf, uint32_t t0) {
        for (uint32_t idx = threadIdx.x; idx < kGqaTile * 16u; idx += blockDim.x) {
            const uint32_t j = idx >> 4u, c = idx & 15u, t = t0 + j;
            if (t < t_hi) {
                const uint32_t slot = cap_mask ? (t & cap_mask) : (t % cache_cap);
                const uint64_t base = (uint64_t(slot) * kv_heads + kvh) * DSPARK_HEAD_DIM;
                if (c < 8u) gqa_cp_async16(&sk[buf][j][c * 8u], k_ctx + base + c * 8u);
                else        gqa_cp_async16(&sv[buf][j][(c - 8u) * 8u], v_ctx + base + (c - 8u) * 8u);
            }
        }
        gqa_cp_async_commit();
    };

    const uint32_t ntiles = (t_hi - t_lo + kGqaTile - 1u) / kGqaTile;
    if (ntiles > 0u) stage(0u, t_lo);
    for (uint32_t it = 0u; it < ntiles; it++) {
        const uint32_t buf = it & 1u, t0 = t_lo + it * kGqaTile;
        if (it + 1u < ntiles) stage(buf ^ 1u, t0 + kGqaTile);
        else gqa_cp_async_commit();
        gqa_cp_async_wait1();
        __syncthreads();
        if (active) {
            const uint32_t jhi = min(t_hi - t0, kGqaTile);
            // Lane j scores key t0 + j; keys past the range do not move the maximum.
            const float sc = (lane < jhi) ? gqa_tree_score(qf, &sk[buf][lane][0]) : -INFINITY;
            float pm = sc;
#pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                const float y = __shfl_up_sync(0xFFFFFFFFu, pm, off);
                if (lane >= off) pm = fmaxf(pm, y);
            }
            const float m_new = fmaxf(m, pm);                       // running maximum after key t0 + lane
            float m_old = __shfl_up_sync(0xFFFFFFFFu, m_new, 1u);   // running maximum before it
            if (lane == 0u) m_old = m;
            float alpha = 0.0f;
            if (m_old > -1e30f) alpha = (m_old - m_new == 0.0f) ? 1.0f : expf(m_old - m_new);
            const float w = expf(sc - m_new);
            saw[warp][lane] = make_float2(alpha, w);
            __syncwarp();
            const uint32_t* vrow = reinterpret_cast<const uint32_t*>(&sv[buf][0][0]) + lane;
#pragma unroll 4
            for (uint32_t j = 0u; j < jhi; j++) {
                const float2 aw = saw[warp][j];
                const uint32_t vv = vrow[j * (DSPARK_HEAD_DIM / 2u)];
                o0 = fmaf(o0, aw.x, aw.y * bf16_lo(vv));
                o1 = fmaf(o1, aw.x, aw.y * bf16_hi(vv));
                d  = fmaf(d, aw.x, aw.y);
            }
            m = __shfl_sync(0xFFFFFFFFu, m_new, jhi - 1u);
        }
        __syncthreads();
    }

    // Same-branch causal block keys [0 .. r_in_br] (in the last split), as in dspark_gqa_causal_quant_kernel.
    if (active && (!kSplit || split + 1u == KIMI_DSPARK_GQA_SPLITS)) {
        const uint32_t branch = row / branch_len;
        const uint32_t r_in_br = row - branch * branch_len;
        const uint32_t br_base = branch * branch_len;
        for (uint32_t j = 0u; j <= r_in_br; j++) {
            const uint32_t brow = br_base + j;
            const uint32_t k_pos = blk_pos[brow];
            if (k_pos < win_lo || k_pos > q_pos) continue;
            const uint64_t kv_off = (uint64_t(brow) * kv_heads + kvh) * DSPARK_HEAD_DIM;
            const float k0 = __bfloat162float(k_blk[kv_off + lane]);
            const float k1 = __bfloat162float(k_blk[kv_off + lane + 32u]);
            const float sc = warp_sum_f32(__fmaf_rn(qb0, k0, __fmul_rn(qb1, k1)));
            const float m_new = fmaxf(m, sc);
            const float alpha = (m > -1e30f) ? expf(m - m_new) : 0.0f;
            const float w = expf(sc - m_new);
            const uint32_t vv = *reinterpret_cast<const uint32_t*>(v_blk + kv_off + 2u * lane);
            o0 = fmaf(o0, alpha, w * bf16_lo(vv));
            o1 = fmaf(o1, alpha, w * bf16_hi(vv));
            d = fmaf(d, alpha, w);
            m = m_new;
        }
    }

    if constexpr (!kSplit) {
        if (active) gqa_store_quant(o0, o1, d, lane, row, qh, q_heads, out_q, out_s);
    } else {
        // Partial of this split, then the last split CTA of this (row, KV head chunk) combines all of them in
        // split order.
        const uint32_t S = KIMI_DSPARK_GQA_SPLITS;
        if (active) {
            float* p = partials + ((uint64_t(row) * q_heads + qh) * S + split) * kGqaPartial;
            p[2u * lane] = o0;
            p[2u * lane + 1u] = o1;
            if (lane == 0u) {
                p[64] = m;
                p[65] = d;
            }
        }
        __threadfence();
        __syncthreads();
        uint32_t* counter = counters + uint64_t(row) * gridDim.x + blockIdx.x;
        if (threadIdx.x == 0u) {
            const uint32_t prev = atomicAdd(counter, 1u);
            s_last = (prev + 1u == S) ? 1u : 0u;
            if (s_last) *counter = 0u;  // ready for the next launch
        }
        __syncthreads();
        if (!s_last || !active) return;
        __threadfence();
        const float* p = partials + (uint64_t(row) * q_heads + qh) * S * kGqaPartial;
        float mm = -1e38f;
        for (uint32_t s = 0u; s < S; s++) mm = fmaxf(mm, __ldcg(p + s * kGqaPartial + 64u));
        float c0 = 0.0f, c1 = 0.0f, cd = 0.0f;
        for (uint32_t s = 0u; s < S; s++) {
            const float* ps = p + s * kGqaPartial;
            const float ms = __ldcg(ps + 64u);
            const float f = (ms > -1e30f) ? expf(ms - mm) : 0.0f;
            c0 = fmaf(__ldcg(ps + 2u * lane), f, c0);
            c1 = fmaf(__ldcg(ps + 2u * lane + 1u), f, c1);
            cd = fmaf(__ldcg(ps + 65u), f, cd);
        }
        gqa_store_quant(c0, c1, cd, lane, row, qh, q_heads, out_q, out_s);
    }
}
#endif  // KIMI_DSPARK_GQA_TILED

#if KIMI_DSPARK_EPILOGUE_FUSED
// ============================================================================
// Fused residual add (x += delta, BF16) + RMSNorm (eps = 1e-5) + optional BF16 store + MXFP8 quant: one CTA per
// row. The add is dspark_add_residual_kernel's per-element expression; the sum of squares runs over the updated BF16
// values with dspark_rmsnorm_quant_kernel's thread mapping, fmaf order and block reduction, and the quantisation
// reads the same values from shared memory instead of global memory.
// ============================================================================
__device__ __forceinline__ float epi_block_sum_256(float v, float* sm_red) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    v = warp_sum_f32(v);
    if (lane == 0u) sm_red[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 8u) ? sm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm_red[0] = t;
    }
    __syncthreads();
    float res = sm_red[0];
    __syncthreads();
    return res;
}

__global__ __launch_bounds__(256, 4)
void dspark_add_rmsnorm_quant_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    uint32_t M,
    uint32_t D)
{
    extern __shared__ __align__(16) __nv_bfloat16 sx[];
    __shared__ float sm_red[8];
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __nv_bfloat16* xp = x + uint64_t(row) * D;
    const __nv_bfloat16* dp = delta + uint64_t(row) * D;
    float sq = 0.0f;
    for (uint32_t c = tid * 2u; c < D; c += 512u) {
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(xp + c);
        const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(dp + c);
        __nv_bfloat162 o;
        o.x = __float2bfloat16_rn(__bfloat162float(a.x) + __bfloat162float(b.x));
        o.y = __float2bfloat16_rn(__bfloat162float(a.y) + __bfloat162float(b.y));
        *reinterpret_cast<__nv_bfloat162*>(xp + c) = o;
        *reinterpret_cast<__nv_bfloat162*>(sx + c) = o;
        const float fa = __bfloat162float(o.x);
        const float fb = __bfloat162float(o.y);
        sq = fmaf(fa, fa, sq);
        sq = fmaf(fb, fb, sq);
    }
    const float total_sq = epi_block_sum_256(sq, sm_red);
    const float inv = rsqrtf(total_sq / float(D) + DSPARK_RMS_EPS);

    const uint32_t kb_total = D >> 5u;
    for (uint32_t blk = warp; blk < kb_total; blk += 8u) {
        const uint32_t col = blk * 32u + lane;
        const float y = __bfloat162float(sx[col]) * inv * __bfloat162float(norm_w[col]);
        if (out_bf16) out_bf16[uint64_t(row) * D + col] = __float2bfloat16_rn(y);
        const float amax = warp_max_f32(fabsf(y));
        const uint32_t sb = act_scale_ue8m0(amax);
        out_q[uint64_t(row) * D + col] = quant_e4m3_byte(y, sb);
        if (lane == 0u) out_s[uint64_t(row) * kb_total + blk] = static_cast<uint8_t>(sb);
    }
}
#endif  // KIMI_DSPARK_EPILOGUE_FUSED

#if KIMI_DSPARK_FC_W6A8
// ============================================================================
// Strided-K W6A8 GEMV for incremental w_fc tap slices: dspark_mxfp8_gemv_kslice_kernel on draft-only W6 tiles
// [N/8][K_full/64][384 B] (k-slice tile p_off + p of each 8-row group) with the B fragments of the W6A8 layer GEMV.
// ============================================================================
__device__ __forceinline__ uint2 ks_ld_evict_u2(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t ks_ld_evict_u32(const void* p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ void ks_mma_a8w6_m16n8k32(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(uint16_t(0)), "h"(uint16_t(0)),
          "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
}

__device__ __forceinline__ uint32_t ks_w6_merge(uint32_t lo, uint32_t hi) {
    return (lo & 0x0F0F0F0Fu) | (hi & 0xF0F0F0F0u);
}

template <int MT, int WN, int WK, int KU, int OCC>
__global__ __launch_bounds__(WN * WK * 32, OCC)
void dspark_w6a8_gemv_kslice_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    float* __restrict__ acc_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    const KimiStepState* __restrict__ d_state,
    uint32_t max_m,
    uint32_t N,
    uint32_t K_slice,
    uint32_t K_full,
    uint32_t k_off,
    uint32_t mode)
{
    constexpr int ROWS_CTA = WN * 8 * MT;
    uint32_t M = d_state ? d_state->active_rows : max_m;
    if (M > max_m) M = max_m;
    if (M > 16u) M = 16u;
    if (M == 0u || N == 0u) return;
    __shared__ float sm_red[WK][16][ROWS_CTA + 4];

    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g = lane >> 2u;
    uint32_t t = lane & 3u;
    uint32_t wi_n = warp % WN;
    uint32_t wi_k = warp / WN;

    uint32_t n_cta  = blockIdx.x * ROWS_CTA;
    uint32_t n0     = n_cta + wi_n * 8u * MT;
    uint32_t KB_s   = K_slice >> 5u;
    uint32_t KB_f   = K_full >> 5u;
    uint32_t kb_off = k_off >> 5u;
    uint32_t p_off  = k_off >> 6u;
    uint32_t P_f    = K_full >> 6u;
    uint32_t P      = K_slice >> 6u;
    uint32_t p0     = (P * wi_k) / WK;
    uint32_t p1     = (P * (wi_k + 1u)) / WK;

    uint64_t pol = l2_evict_first_policy();

    float c[MT][4];
    const uint8_t* wrow[MT];
    const uint8_t* srow[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
        c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;
        uint32_t nr = n0 + 8u * i;
        nr = (nr < N) ? nr : 0u;
        wrow[i] = W + (uint64_t(nr >> 3u) * P_f + p_off) * kW6TileBytes + lane * 8u;
        srow[i] = S + uint64_t(min(nr + g, N - 1u)) * KB_f + kb_off;
    }

    uint32_t off = 16u * (t & 1u) + 8u * (t >> 1u);
    bool live0 = (g < M);
    bool live1 = (g + 8u < M);
    bool odd   = (lane & 1u) != 0u;

    const uint8_t* arow0 = xq + uint64_t(live0 ? g : 0u) * K_slice + off;
    const uint8_t* arow1 = xq + uint64_t(live1 ? (g + 8u) : 0u) * K_slice + off;
    const uint8_t* srowa = xs + uint64_t(odd ? (live1 ? g + 8u : 0u) : (live0 ? g : 0u)) * KB_s;
    bool slive = odd ? live1 : live0;

    uint2 la[KU][MT], lb[KU][MT];
    uint32_t ha[KU][MT], hb[KU][MT];
    auto load_w = [&](uint2 (&lo)[KU][MT], uint32_t (&hi)[KU][MT], uint32_t p) {
#pragma unroll
        for (int u = 0; u < KU; u++) {
            if (p + u < p1) {
#pragma unroll
                for (int i = 0; i < MT; i++) {
                    const uint8_t* tp = wrow[i] + uint64_t(p + u) * kW6TileBytes;
                    lo[u][i] = ks_ld_evict_u2(tp, pol);
                    hi[u][i] = ks_ld_evict_u32(tp + (kW6HiOffset - 4u * lane), pol);
                }
            }
        }
    };

    auto compute = [&](const uint2 (&lo)[KU][MT], const uint32_t (&hi)[KU][MT], uint32_t p) {
#pragma unroll
        for (int u = 0; u < KU; u++) {
            if (p + u >= p1) break;
            uint32_t kb0 = 2u * (p + u);

            uint2 a0_0 = live0 ? __ldg(reinterpret_cast<const uint2*>(arow0 + kb0 * 32u))        : make_uint2(0u, 0u);
            uint2 a0_1 = live0 ? __ldg(reinterpret_cast<const uint2*>(arow0 + (kb0 + 1u) * 32u)) : make_uint2(0u, 0u);
            uint2 a1_0 = live1 ? __ldg(reinterpret_cast<const uint2*>(arow1 + kb0 * 32u))        : make_uint2(0u, 0u);
            uint2 a1_1 = live1 ? __ldg(reinterpret_cast<const uint2*>(arow1 + (kb0 + 1u) * 32u)) : make_uint2(0u, 0u);
            uint16_t sfap = slive ? __ldg(reinterpret_cast<const uint16_t*>(srowa + kb0)) : 0x7F7Fu;
            uint32_t sfa0 = uint32_t(sfap & 0xFFu);
            uint32_t sfa1 = uint32_t(sfap >> 8u);

#pragma unroll
            for (int i = 0; i < MT; i++) {
                uint16_t sfbp = __ldg(reinterpret_cast<const uint16_t*>(srow[i] + kb0));
                uint32_t sfb0 = uint32_t(sfbp & 0xFFu);
                uint32_t sfb1 = uint32_t(sfbp >> 8u);
                const uint2 wl = lo[u][i];
                const uint32_t wh = hi[u][i];
                const uint32_t b00 = ks_w6_merge(wl.x, wh << 4u), b01 = ks_w6_merge(wl.x >> 4u, wh << 2u);
                const uint32_t b10 = ks_w6_merge(wl.y, wh),       b11 = ks_w6_merge(wl.y >> 4u, wh >> 2u);
                ks_mma_a8w6_m16n8k32(c[i], a0_0.x, a1_0.x, a0_0.y, a1_0.y, b00, b01, sfa0, sfb0);
                ks_mma_a8w6_m16n8k32(c[i], a0_1.x, a1_1.x, a0_1.y, a1_1.y, b10, b11, sfa1, sfb1);
            }
        }
    };

    if (p0 < p1) {
        load_w(la, ha, p0);
        uint32_t p = p0;
        for (; p + KU < p1; p += 2u * KU) {
            load_w(lb, hb, p + KU);
            compute(la, ha, p);
            if (p + 2u * KU < p1) load_w(la, ha, p + 2u * KU);
            compute(lb, hb, p + KU);
        }
        if (p < p1) compute(la, ha, p);
    }

#pragma unroll
    for (int i = 0; i < MT; i++) {
        uint32_t col_base = wi_n * 8u * MT + i * 8u + 2u * t;
        if (live0) {
            sm_red[wi_k][g][col_base]      = c[i][0];
            sm_red[wi_k][g][col_base + 1u] = c[i][1];
        }
        if (live1) {
            sm_red[wi_k][g + 8u][col_base]      = c[i][2];
            sm_red[wi_k][g + 8u][col_base + 1u] = c[i][3];
        }
    }
    __syncthreads();

    uint32_t total_out = M * ROWS_CTA;
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        uint32_t r   = idx / ROWS_CTA;
        uint32_t lc  = idx - r * ROWS_CTA;
        uint32_t col = n_cta + lc;
        if (col < N) {
            float sum = sm_red[0][r][lc];
#pragma unroll
            for (int k = 1; k < WK; k++) sum += sm_red[k][r][lc];
            uint64_t oidx = uint64_t(r) * N + col;
            if (mode == 0u) {
                acc_f32[oidx] = sum;
            } else if (mode == 1u) {
                acc_f32[oidx] += sum;
            } else {
                out_bf16[oidx] = __float2bfloat16_rn(acc_f32[oidx] + sum);
            }
        }
    }
}
#endif  // KIMI_DSPARK_FC_W6A8

}  // namespace

#if KIMI_DSPARK_GQA_TILED
size_t dspark_gqa_tiled_partial_floats(uint32_t max_rows, uint32_t q_heads) {
    return (KIMI_DSPARK_GQA_TILED == 2) ? size_t(max_rows) * q_heads * KIMI_DSPARK_GQA_SPLITS * kGqaPartial : 0u;
}

size_t dspark_gqa_tiled_counter_count(uint32_t max_rows, uint32_t q_heads) {
    return (KIMI_DSPARK_GQA_TILED == 2) ? size_t(max_rows) * q_heads : 0u;
}

void launch_dspark_gqa_tiled_quant(
    const __nv_bfloat16* q, const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
    const __nv_bfloat16* k_ctx_cache, const __nv_bfloat16* v_ctx_cache,
    const uint32_t* blk_positions,
    uint32_t ctx_kv_len, uint32_t cache_cap,
    uint32_t num_branches, uint32_t branch_len,
    uint32_t q_heads, uint32_t kv_heads,
    uint8_t* out_q, uint8_t* out_s, cudaStream_t stream, uint32_t ctx_kv_min,
    const uint32_t* ctx_kv_len_dev, const uint32_t* ctx_kv_min_dev,
    float* partials, uint32_t* counters)
{
    const uint32_t M_blk = num_branches * branch_len;
    if (M_blk == 0u || q_heads == 0u || kv_heads == 0u || (q_heads % kv_heads) != 0u) return;
    const uint32_t G = q_heads / kv_heads;
    // Few warps per CTA: the per-query key fold is serial, so spreading the warps over more SMs (one warp per
    // scheduler) beats a larger shared tile; 3 / 2 query heads of a KV head share each staged tile.
    const uint32_t qh_per_cta = (G % 3u == 0u) ? 3u : ((G % 2u == 0u) ? 2u : 1u);
    const uint32_t chunks = G / qh_per_cta;
    const dim3 block(qh_per_cta * 32u);
#if KIMI_DSPARK_GQA_TILED == 2
    const dim3 grid(kv_heads * chunks, M_blk, KIMI_DSPARK_GQA_SPLITS);
    dspark_gqa_tiled_quant_kernel<true><<<grid, block, 0, stream>>>(
        q, k_blk, v_blk, k_ctx_cache, v_ctx_cache, blk_positions, ctx_kv_len, ctx_kv_min, ctx_kv_len_dev,
        ctx_kv_min_dev, cache_cap, branch_len, q_heads, kv_heads, qh_per_cta, out_q, out_s, partials, counters);
#else
    (void)partials;
    (void)counters;
    const dim3 grid(kv_heads * chunks, M_blk, 1u);
    dspark_gqa_tiled_quant_kernel<false><<<grid, block, 0, stream>>>(
        q, k_blk, v_blk, k_ctx_cache, v_ctx_cache, blk_positions, ctx_kv_len, ctx_kv_min, ctx_kv_len_dev,
        ctx_kv_min_dev, cache_cap, branch_len, q_heads, kv_heads, qh_per_cta, out_q, out_s, nullptr, nullptr);
#endif
}
#endif  // KIMI_DSPARK_GQA_TILED

#if KIMI_DSPARK_EPILOGUE_FUSED
void launch_dspark_add_rmsnorm_quant(
    __nv_bfloat16* x, const __nv_bfloat16* delta, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out_bf16, uint8_t* out_q, uint8_t* out_s,
    uint32_t M, uint32_t D, cudaStream_t stream)
{
    if (M == 0u || D == 0u) return;
    dspark_add_rmsnorm_quant_kernel<<<M, 256, size_t(D) * sizeof(__nv_bfloat16), stream>>>(
        x, delta, norm_w, out_bf16, out_q, out_s, M, D);
}
#endif  // KIMI_DSPARK_EPILOGUE_FUSED

#if KIMI_DSPARK_FC_W6A8
void launch_dspark_w6a8_gemv_kslice(
    const uint8_t* xq, const uint8_t* xs, const uint8_t* w6_fc_slice, const uint8_t* s_fc_slice,
    float* acc_f32, __nv_bfloat16* out_bf16, const KimiStepState* d_state,
    uint32_t max_m, uint32_t N_rows, uint32_t K_slice, uint32_t K_full, uint32_t k_off, uint32_t mode,
    cudaStream_t stream)
{
    if (max_m == 0u || N_rows == 0u || K_slice == 0u || K_full == 0u) return;
    if (max_m > 16u) max_m = 16u;
    if (N_rows <= 1536u && K_slice >= 2048u) {
        uint32_t grid_x = (N_rows + 7u) / 8u;
        dspark_w6a8_gemv_kslice_kernel<1, 1, 4, 2, 4><<<grid_x, 128, 0, stream>>>(
            xq, xs, w6_fc_slice, s_fc_slice, acc_f32, out_bf16,
            d_state, max_m, N_rows, K_slice, K_full, k_off, mode);
    } else {
        uint32_t grid_x = (N_rows + 15u) / 16u;
        dspark_w6a8_gemv_kslice_kernel<1, 2, 4, 4, 2><<<grid_x, 256, 0, stream>>>(
            xq, xs, w6_fc_slice, s_fc_slice, acc_f32, out_bf16,
            d_state, max_m, N_rows, K_slice, K_full, k_off, mode);
    }
}
#endif  // KIMI_DSPARK_FC_W6A8

}  // namespace kimi::dspark
