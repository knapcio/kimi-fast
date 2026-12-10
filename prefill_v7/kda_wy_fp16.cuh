// kda_wy_fp16.cuh — Single-Pass FP16 Tensor-Core KDA WY Prefill Kernels (KIMI_TURBO_KDA_FP16=1, --turbo only).
// Replaces the 3-pass split-FP16 (hi@hi + hi@lo + lo@hi) MMA products in all three KDA WY prefill stages
// (intra-chunk, 48-CTA inter-chunk recurrence with FP32 register state, and final Y + fused O-Norm/gate/quant)
// with single-pass FP16 mma_m16n8k16_f16 (3x fewer MMAs, half the SMEM, 2 CTAs/SM without opt-in SMEM).
// Included by prefill_v7/kda_wy_v7.cu inside `namespace kimi_v7 { namespace { ... } }` only when
// KIMI_TURBO_KDA_FP16 != 0 or KIMI_KDA_FP16_AB_TEST is defined.
#pragma once

__device__ __forceinline__ void f32x2_to_f16x2_st(float a, float b, __half* dst) {
    *reinterpret_cast<uint32_t*>(dst) = kimi::f32x2_to_f16x2(a, b);
}

__device__ __forceinline__ uint32_t wy_fp16_swz(uint32_t r, uint32_t col, uint32_t mask) {
    return col ^ ((r & mask) << 3u);
}

// ============================================================================
// Stage 1 (Single-Pass FP16): Intra-Chunk Shifted-Exponent WY Factorization
//   SMEM: 46,336 B (< 48 KiB -> 2 resident CTAs/SM, vs 93,440 B / 1 CTA/SM exact)
// ============================================================================
struct alignas(128) WyIntraFp16Smem {
    union {
        struct {
            float G[64][132];                       // 33,792 B
            union {
                struct {
                    float k[16][128];               //  8,192 B
                    float a[16][16];                //  1,024 B
                } diag;
                struct {
                    __half kr[16][128];             //  4,096 B
                    __half qr[16][128];             //  4,096 B
                    union {
                        __half kc[16][128];         //  4,096 B
                        float  partial[4][16][16];  //  4,096 B
                    };
                } off;
            };
        } dots;                                     // 46,080 B
        struct {
            union {
                float  A[64][68];                   // 17,408 B
                __half T_f16[64][64];               //  8,192 B
            } a;
            union {
                float  T[64][68];                   // 17,408 B
                __half B[64][128];                  // 16,384 B
            };
            float f0[16][16];                       //  1,024 B
            float f1[16][16];                       //  1,024 B
            float f2[16][16];                       //  1,024 B
        } solve;                                    // 37,888 B
    };
    float rate[64];                                 //    256 B
};
static_assert(sizeof(WyIntraFp16Smem) == 46336u, "WyIntraFp16Smem must stay under 48 KiB for 2 CTAs/SM");

__device__ __forceinline__ float wy_fp16_diag_block(
    WyIntraFp16Smem& sm, const float* q, const float* k, float* p_dst, uint32_t bi, uint32_t Lc)
{
    const uint32_t tid = threadIdx.x;
    auto& diag = sm.dots.diag;
    for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
        const uint32_t r = idx >> 7u;
        const uint32_t d = idx & 127u;
        diag.k[r][d] = (bi + r < Lc) ? k[uint64_t(bi + r) * KIMI_KDA_OUT_TP6 + d] : 0.0f;
    }
    __syncthreads();

    const uint32_t tr    = tid >> 4u;
    const uint32_t hl    = tid & 15u;
    const uint32_t d0    = hl << 3u;
    const uint32_t rr    = bi + tr;
    const uint32_t hmask = (tr & 1u) ? 0xFFFF0000u : 0x0000FFFFu;
    if (rr < Lc) {
        const float* qrow = q + uint64_t(rr) * KIMI_KDA_OUT_TP6;
        float4 g4a = *reinterpret_cast<const float4*>(&sm.dots.G[rr][d0]);
        float4 g4b = *reinterpret_cast<const float4*>(&sm.dots.G[rr][d0 + 4u]);
        float4 k4a = *reinterpret_cast<const float4*>(&diag.k[tr][d0]);
        float4 k4b = *reinterpret_cast<const float4*>(&diag.k[tr][d0 + 4u]);
        float4 q4a = *reinterpret_cast<const float4*>(qrow + d0);
        float4 q4b = *reinterpret_cast<const float4*>(qrow + d0 + 4u);
        float gr[8] = {g4a.x, g4a.y, g4a.z, g4a.w, g4b.x, g4b.y, g4b.z, g4b.w};
        float kr[8] = {k4a.x, k4a.y, k4a.z, k4a.w, k4b.x, k4b.y, k4b.z, k4b.w};
        float qr[8] = {q4a.x, q4a.y, q4a.z, q4a.w, q4b.x, q4b.y, q4b.z, q4b.w};
        const float rate_r = sm.rate[rr];

        for (uint32_t sr = 0u; sr <= tr; sr++) {
            const uint32_t cc = bi + sr;
            float4 gc4a = *reinterpret_cast<const float4*>(&sm.dots.G[cc][d0]);
            float4 gc4b = *reinterpret_cast<const float4*>(&sm.dots.G[cc][d0 + 4u]);
            float4 kc4a = *reinterpret_cast<const float4*>(&diag.k[sr][d0]);
            float4 kc4b = *reinterpret_cast<const float4*>(&diag.k[sr][d0 + 4u]);
            float gc[8] = {gc4a.x, gc4a.y, gc4a.z, gc4a.w, gc4b.x, gc4b.y, gc4b.z, gc4b.w};
            float kc[8] = {kc4a.x, kc4a.y, kc4a.z, kc4a.w, kc4b.x, kc4b.y, kc4b.z, kc4b.w};
            float d_kk = 0.0f, d_qk = 0.0f;
#pragma unroll
            for (uint32_t z = 0u; z < 8u; z++) {
                const float ks = kc[z] * __expf(gr[z] - gc[z]);
                if (tr > sr) d_kk = fmaf(kr[z], ks, d_kk);
                d_qk = fmaf(qr[z], ks, d_qk);
            }
#pragma unroll
            for (uint32_t off = 8u; off > 0u; off >>= 1u) {
                d_qk += __shfl_xor_sync(hmask, d_qk, off);
                if (tr > sr) d_kk += __shfl_xor_sync(hmask, d_kk, off);
            }
            if (hl == 0u) {
                p_dst[rr * 64u + cc] = d_qk;
                if (tr > sr) diag.a[tr][sr] = rate_r * d_kk;
            }
        }
    }
    __syncthreads();
    const float a_val = (rr < Lc && hl < tr) ? diag.a[tr][hl] : 0.0f;
    __syncthreads();
    return a_val;
}

__device__ __forceinline__ void wy_fp16_pack_row_block(
    WyIntraFp16Smem& sm, const float* q, const float* k, uint32_t bi, uint32_t Lc)
{
    for (uint32_t idx = threadIdx.x; idx < 2048u; idx += 256u) {
        const uint32_t r   = idx >> 7u;
        const uint32_t d   = idx & 127u;
        const uint32_t swz = wy_fp16_swz(r, d, 7u);
        float vk = 0.0f, vq = 0.0f;
        if (bi + r < Lc) {
            const uint64_t gi = uint64_t(bi + r) * KIMI_KDA_OUT_TP6 + d;
            const float ex    = __expf(sm.dots.G[bi + r][d] - sm.dots.G[bi][d]);
            vk = k[gi] * ex;
            vq = q[gi] * ex;
        }
        sm.dots.off.kr[r][swz] = __float2half_rn(vk);
        sm.dots.off.qr[r][swz] = __float2half_rn(vq);
    }
}

__device__ __forceinline__ float wy_fp16_offdiag_block(
    WyIntraFp16Smem& sm, const float* k, float* p_dst, uint32_t bi, uint32_t bj)
{
    auto& off = sm.dots.off;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t lm_id = lane >> 3u;
    const uint32_t lm_r  = lane & 7u;

    for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
        const uint32_t r  = idx >> 7u;
        const uint32_t d  = idx & 127u;
        const float vc    = k[uint64_t(bj + r) * KIMI_KDA_OUT_TP6 + d] *
                            __expf(sm.dots.G[bi][d] - sm.dots.G[bj + r][d]);
        off.kc[r][wy_fp16_swz(r, d, 7u)] = __float2half_rn(vc);
    }
    __syncthreads();

    const uint32_t is_p  = warp >> 2u;
    const uint32_t khalf = (warp >> 1u) & 1u;
    const uint32_t n0    = (warp & 1u) * 8u;
    const __half (*lhs)[128] = is_p ? off.qr : off.kr;

    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t ar     = (lm_id & 1u) * 8u + lm_r;
    const uint32_t br     = n0 + lm_r;
    const uint32_t k_base = khalf * 4u;
#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; kk++) {
        const uint32_t s_lo  = (k_base + kk) * 2u;
        const uint32_t a_seg = s_lo + (lm_id >> 1u);
        const uint32_t b_seg = s_lo + (lm_id & 1u);
        uint32_t a[4], b[4];
        kda_ldmatrix_x4(a[0], a[1], a[2], a[3], &lhs[ar][(a_seg ^ (ar & 7u)) << 3u]);
        kda_ldmatrix_x4(b[0], b[1], b[2], b[3], &off.kc[br][(b_seg ^ (br & 7u)) << 3u]);
        kimi::mma_m16n8k16_f16(dot, a, b);
    }
    __syncthreads();  // kc is now dead; reuse same 4 KiB for partial[4][16][16]

    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t slot = is_p * 2u + khalf;
    off.partial[slot][g][n0 + 2u * t]           = dot[0];
    off.partial[slot][g][n0 + 2u * t + 1u]      = dot[1];
    off.partial[slot][g + 8u][n0 + 2u * t]      = dot[2];
    off.partial[slot][g + 8u][n0 + 2u * t + 1u] = dot[3];
    __syncthreads();

    const uint32_t rr = tid >> 4u;
    const uint32_t cc = tid & 15u;
    const float a_val = sm.rate[bi + rr] * (off.partial[0][rr][cc] + off.partial[1][rr][cc]);
    p_dst[(bi + rr) * 64u + bj + cc] = off.partial[2][rr][cc] + off.partial[3][rr][cc];
    __syncthreads();
    return a_val;
}

__device__ __forceinline__ void wy_fp16_tb_product(const WyIntraFp16Smem& sm, float* out) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t     = lane & 3u;
    const uint32_t lm_id = lane >> 3u;
    const uint32_t lm_r  = lane & 7u;

    const uint32_t m0     = (warp >> 1u) * 16u;
    const uint32_t n0     = (warp & 1u) * 64u;
    const uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_s = (lm_id >> 1u);

    float acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ni++) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; kk++) {
        const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t a[4];
        kda_ldmatrix_x4(a[0], a[1], a[2], a[3],
                        &sm.solve.a.T_f16[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        const uint32_t br = kk * 16u + b_lm_r;
#pragma unroll
        for (uint32_t dp = 0u; dp < 4u; dp++) {
            const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
            uint32_t b0[2], b1[2];
            kda_ldmatrix_x4_trans(b0[0], b0[1], b1[0], b1[1],
                                  &sm.solve.B[br][(b_seg ^ (br & 7u)) << 3u]);
            kimi::mma_m16n8k16_f16(acc[2u * dp],      a, b0);
            kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], a, b1);
        }
    }
#pragma unroll
    for (uint32_t ni = 0u; ni < 8u; ni++) {
        const uint32_t col = n0 + ni * 8u + 2u * t;
        out[(m0 + g) * 128u + col]           = acc[ni][0];
        out[(m0 + g) * 128u + col + 1u]      = acc[ni][1];
        out[(m0 + g + 8u) * 128u + col]      = acc[ni][2];
        out[(m0 + g + 8u) * 128u + col + 1u] = acc[ni][3];
    }
}

__global__ __launch_bounds__(256, 2)
void kda_wy_intra_fp16_kernel(
    const float* __restrict__ q_prep,
    const float* __restrict__ k_prep,
    const float* __restrict__ v_prep,
    const float* __restrict__ g_log,
    const float* __restrict__ rate_prep,
    float* __restrict__ w_buf,
    float* __restrict__ u_buf,
    float* __restrict__ p_buf,
    float* __restrict__ k_dec,
    float* __restrict__ q_dec,
    float* __restrict__ exp_g63,
    uint32_t M_sub,
    uint32_t num_chunks)
{
    const uint32_t c = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (c >= num_chunks || h >= KIMI_HEADS_TP6) return;

    __shared__ WyIntraFp16Smem sm;

    const uint32_t tid    = threadIdx.x;
    const uint32_t r0     = c * KDA_WY_CHUNK;
    const uint32_t Lc     = (r0 + KDA_WY_CHUNK <= M_sub) ? KDA_WY_CHUNK : (M_sub - r0);
    const uint64_t base   = uint64_t(r0) * KIMI_KDA_OUT_TP6 + uint64_t(h) * KIMI_HEAD_DIM;
    const uint64_t ch_idx = uint64_t(c) * KIMI_HEADS_TP6 + h;

    const float* q = q_prep + base;
    const float* k = k_prep + base;
    const float* v = v_prep + base;
    const float* g = g_log  + base;

    float* p_dst  = p_buf   + ch_idx * 4096ull;
    float* w_dst  = w_buf   + ch_idx * 8192ull;
    float* u_dst  = u_buf   + ch_idx * 8192ull;
    float* kd_dst = k_dec   + ch_idx * 8192ull;
    float* qd_dst = q_dec   + ch_idx * 8192ull;
    float* eg_dst = exp_g63 + ch_idx * 128ull;

    if (tid < 64u) {
        sm.rate[tid] = (tid < Lc) ? rate_prep[uint64_t(r0 + tid) * KIMI_HEADS_TP6 + h] : 0.0f;
    }
    if (tid < 128u) {
        float acc = 0.0f;
        for (uint32_t r = 0u; r < 64u; r++) {
            if (r < Lc) acc += g[uint64_t(r) * KIMI_KDA_OUT_TP6 + tid];
            sm.dots.G[r][tid] = acc;
        }
        eg_dst[tid] = __expf(acc);
    }
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) p_dst[idx] = 0.0f;
    __syncthreads();

    // Compute q_dec, k_dec and keep packed FP16 B_k = rate * K * exp(G) in 16 registers while dots run.
    uint32_t bk_f16x2[16];
#pragma unroll
    for (uint32_t z = 0u; z < 16u; z++) {
        const uint32_t j = (z * 256u + tid) * 2u;
        const uint32_t r = j >> 7u;
        const uint32_t d = j & 127u;
        float b0 = 0.0f, b1 = 0.0f;
        float qd0 = 0.0f, qd1 = 0.0f, kd0 = 0.0f, kd1 = 0.0f;
        if (r < Lc) {
            const uint64_t gi = uint64_t(r) * KIMI_KDA_OUT_TP6 + d;
            const float gr0 = sm.dots.G[r][d],      ex0 = __expf(gr0);
            const float gr1 = sm.dots.G[r][d + 1u], ex1 = __expf(gr1);
            const float kv0 = k[gi],      kv1 = k[gi + 1u];
            const float qv0 = q[gi],      qv1 = q[gi + 1u];
            b0  = sm.rate[r] * kv0 * ex0;
            b1  = sm.rate[r] * kv1 * ex1;
            qd0 = qv0 * ex0;
            qd1 = qv1 * ex1;
            kd0 = kv0 * __expf(sm.dots.G[63][d]      - gr0);
            kd1 = kv1 * __expf(sm.dots.G[63][d + 1u] - gr1);
        }
        *reinterpret_cast<float2*>(qd_dst + j) = make_float2(qd0, qd1);
        *reinterpret_cast<float2*>(kd_dst + j) = make_float2(kd0, kd1);
        bk_f16x2[z] = kimi::f32x2_to_f16x2(b0, b1);
    }

    float lower[4][4] = {};
#pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
        const uint32_t bi = i * 16u;
        if (bi < Lc) {
            lower[i][i] = wy_fp16_diag_block(sm, q, k, p_dst, bi, Lc);
            if (i > 0u) wy_fp16_pack_row_block(sm, q, k, bi, Lc);
#pragma unroll
            for (uint32_t j = 0u; j < i; j++) {
                lower[i][j] = wy_fp16_offdiag_block(sm, k, p_dst, bi, j * 16u);
            }
        }
    }
    __syncthreads();

    // Populate lower-triangular A into sm.solve.a.A and solve T = (I + A)^{-1} in FP32.
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        sm.solve.a.A[idx >> 6u][idx & 63u] = 0.0f;
        sm.solve.T[idx >> 6u][idx & 63u]   = 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
#pragma unroll
        for (uint32_t j = 0u; j <= i; j++) {
            sm.solve.a.A[16u * i + (tid >> 4u)][16u * j + (tid & 15u)] = lower[i][j];
        }
    }
    __syncthreads();

    if (tid < 64u) {
        const uint32_t blk  = tid >> 4u;
        const uint32_t col  = tid & 15u;
        const uint32_t b0   = blk * 16u;
        sm.solve.T[b0 + col][b0 + col] = 1.0f;
        for (uint32_t row = col + 1u; row < 16u; row++) {
            float s = 0.0f;
            for (uint32_t m = col; m < row; m++) {
                s = fmaf(sm.solve.a.A[b0 + row][b0 + m], sm.solve.T[b0 + m][b0 + col], s);
            }
            sm.solve.T[b0 + row][b0 + col] = -s;
        }
    }
    __syncthreads();

    {
        const uint32_t rr = tid >> 4u;
        const uint32_t cc = tid & 15u;
        float m10 = 0.0f, m21 = 0.0f, m32 = 0.0f;
#pragma unroll
        for (uint32_t m = 0u; m < 16u; m++) {
            m10 = fmaf(sm.solve.a.A[16u + rr][m],       sm.solve.T[m][cc],             m10);
            m21 = fmaf(sm.solve.a.A[32u + rr][16u + m], sm.solve.T[16u + m][16u + cc], m21);
            m32 = fmaf(sm.solve.a.A[48u + rr][32u + m], sm.solve.T[32u + m][32u + cc], m32);
        }
        sm.solve.f0[rr][cc] = -m10;
        sm.solve.f1[rr][cc] = -m21;
        sm.solve.f2[rr][cc] = -m32;
        __syncthreads();

        float t10 = 0.0f, t21 = 0.0f, t32 = 0.0f;
#pragma unroll
        for (uint32_t m = 0u; m < 16u; m++) {
            t10 = fmaf(sm.solve.T[16u + rr][16u + m], sm.solve.f0[m][cc], t10);
            t21 = fmaf(sm.solve.T[32u + rr][32u + m], sm.solve.f1[m][cc], t21);
            t32 = fmaf(sm.solve.T[48u + rr][48u + m], sm.solve.f2[m][cc], t32);
        }
        sm.solve.T[16u + rr][cc]       = t10;
        sm.solve.T[32u + rr][16u + cc] = t21;
        sm.solve.T[48u + rr][32u + cc] = t32;
        __syncthreads();

        float m20 = 0.0f, m31 = 0.0f;
#pragma unroll
        for (uint32_t m = 0u; m < 16u; m++) {
            m20 = fmaf(sm.solve.a.A[32u + rr][m],       sm.solve.T[m][cc],             m20);
            m20 = fmaf(sm.solve.a.A[32u + rr][16u + m], sm.solve.T[16u + m][cc],       m20);
            m31 = fmaf(sm.solve.a.A[48u + rr][16u + m], sm.solve.T[16u + m][16u + cc], m31);
            m31 = fmaf(sm.solve.a.A[48u + rr][32u + m], sm.solve.T[32u + m][16u + cc], m31);
        }
        sm.solve.f0[rr][cc] = -m20;
        sm.solve.f1[rr][cc] = -m31;
        __syncthreads();

        float t20 = 0.0f, t31 = 0.0f;
#pragma unroll
        for (uint32_t m = 0u; m < 16u; m++) {
            t20 = fmaf(sm.solve.T[32u + rr][32u + m], sm.solve.f0[m][cc], t20);
            t31 = fmaf(sm.solve.T[48u + rr][48u + m], sm.solve.f1[m][cc], t31);
        }
        sm.solve.T[32u + rr][cc]       = t20;
        sm.solve.T[48u + rr][16u + cc] = t31;
        __syncthreads();

        float m30 = 0.0f;
#pragma unroll
        for (uint32_t m = 0u; m < 16u; m++) {
            m30 = fmaf(sm.solve.a.A[48u + rr][m],       sm.solve.T[m][cc],       m30);
            m30 = fmaf(sm.solve.a.A[48u + rr][16u + m], sm.solve.T[16u + m][cc], m30);
            m30 = fmaf(sm.solve.a.A[48u + rr][32u + m], sm.solve.T[32u + m][cc], m30);
        }
        sm.solve.f0[rr][cc] = -m30;
        __syncthreads();

        float t30 = 0.0f;
#pragma unroll
        for (uint32_t m = 0u; m < 16u; m++) {
            t30 = fmaf(sm.solve.T[48u + rr][48u + m], sm.solve.f0[m][cc], t30);
        }
        sm.solve.T[48u + rr][cc] = t30;
    }
    __syncthreads();

    // Pack FP32 T -> XOR-swizzled FP16 T_f16 (reusing dead A storage), then load B_k -> sm.solve.B.
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        const uint32_t r  = idx >> 6u;
        const uint32_t c_ = idx & 63u;
        sm.solve.a.T_f16[r][wy_fp16_swz(r, c_, 3u)] = __float2half_rn(sm.solve.T[r][c_]);
    }
    __syncthreads();  // FP32 T reads finished; B aliases T

#pragma unroll
    for (uint32_t z = 0u; z < 16u; z++) {
        const uint32_t j = (z * 256u + tid) * 2u;
        const uint32_t r = j >> 7u;
        const uint32_t d = j & 127u;
        *reinterpret_cast<uint32_t*>(&sm.solve.B[r][wy_fp16_swz(r, d, 7u)]) = bk_f16x2[z];
    }
    __syncthreads();
    wy_fp16_tb_product(sm, w_dst);
    __syncthreads();

    // Stage B_v = rate * V -> sm.solve.B and compute U = T @ B_v.
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        const uint32_t j = idx * 2u;
        const uint32_t r = j >> 7u;
        const uint32_t d = j & 127u;
        float b0 = 0.0f, b1 = 0.0f;
        if (r < Lc) {
            const uint64_t gi = uint64_t(r) * KIMI_KDA_OUT_TP6 + d;
            b0 = sm.rate[r] * v[gi];
            b1 = sm.rate[r] * v[gi + 1u];
        }
        f32x2_to_f16x2_st(b0, b1, &sm.solve.B[r][wy_fp16_swz(r, d, 7u)]);
    }
    __syncthreads();
    wy_fp16_tb_product(sm, u_dst);
}

// ============================================================================
// Stage 2 (Single-Pass FP16): 48-CTA Inter-Chunk Recurrence with FP32 State
//   SMEM: 38,400 B (< 48 KiB, vs 76,288 B exact; 3x fewer MMAs in 2A/2B/2C)
// ============================================================================
struct alignas(128) WyInter48Fp16Smem {
    __half S[128][56];              // 14,336 B
    union {
        struct {
            __half X[64][128];      // 16,384 B
        } x;
        struct {
            __half K[64][128];      // 16,384 B
            __half D[64][56];       //  7,168 B
        } kd;
    } u;                            // 23,552 B
    float eg[128];                  //    512 B
};
static_assert(sizeof(WyInter48Fp16Smem) == 38400u, "WyInter48Fp16Smem must be 38,400 B");

__device__ __forceinline__ void wy48_x_times_s_fp16_mma(
    const WyInter48Fp16Smem& sm, uint32_t lm_id, uint32_t a_lm_r, uint32_t b_lm_r,
    uint32_t pair_col, uint32_t single_col, float (&acc)[3][4])
{
#pragma unroll
    for (int ti = 0; ti < 3; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
#pragma unroll
    for (uint32_t kk = 0u; kk < 8u; kk++) {
        const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t a[4];
        kda_ldmatrix_x4(a[0], a[1], a[2], a[3], &sm.u.x.X[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
        const uint32_t sr = kk * 16u + b_lm_r;
        uint32_t b0[2], b1[2], b2[2];
        kda_ldmatrix_x4_trans(b0[0], b0[1], b1[0], b1[1], &sm.S[sr][pair_col]);
        kda_ldmatrix_x2_trans(b2[0], b2[1], &sm.S[sr][single_col]);
        kimi::mma_m16n8k16_f16(acc[0], a, b0);
        kimi::mma_m16n8k16_f16(acc[1], a, b1);
        kimi::mma_m16n8k16_f16(acc[2], a, b2);
    }
}

__global__ __launch_bounds__(256, 2)
void kda_wy_inter_chunk_state_48cta_fp16_kernel(
    const float* __restrict__ w_buf,
    float* __restrict__ u_buf,
    const float* __restrict__ k_dec,
    const float* __restrict__ q_dec,
    const float* __restrict__ exp_g63,
    float* __restrict__ kda_state,
    float* __restrict__ y_tmp,
    uint32_t M_sub,
    uint32_t num_chunks)
{
    const uint32_t vs = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    if (vs >= 3u || h >= KIMI_HEADS_TP6) return;

    __shared__ WyInter48Fp16Smem sm;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t     = lane & 3u;
    const uint32_t lm_id = lane >> 3u;
    const uint32_t lm_r  = lane & 7u;

    const uint32_t v0     = (vs == 0u) ? 0u : ((vs == 1u) ? 48u : 88u);
    const uint32_t v_cols = (vs == 0u) ? 48u : 40u;
    const uint32_t h_off  = h * KIMI_HEAD_DIM;
    float* st_gmem        = kda_state + uint64_t(h) * 16384u;

    const uint32_t s_m0 = warp * 16u;
    const uint32_t s_r0 = s_m0 + g;
    const uint32_t s_r1 = s_r0 + 8u;

    float s_reg[6][4];
#pragma unroll
    for (uint32_t ni = 0u; ni < 6u; ni++) {
        const uint32_t col_local = ni * 8u + 2u * t;
        if (col_local < v_cols) {
            float2 f0 = *reinterpret_cast<const float2*>(st_gmem + uint64_t(s_r0) * 128u + v0 + col_local);
            float2 f1 = *reinterpret_cast<const float2*>(st_gmem + uint64_t(s_r1) * 128u + v0 + col_local);
            s_reg[ni][0] = f0.x; s_reg[ni][1] = f0.y;
            s_reg[ni][2] = f1.x; s_reg[ni][3] = f1.y;
        } else {
            s_reg[ni][0] = s_reg[ni][1] = s_reg[ni][2] = s_reg[ni][3] = 0.0f;
        }
        f32x2_to_f16x2_st(s_reg[ni][0], s_reg[ni][1], &sm.S[s_r0][col_local]);
        f32x2_to_f16x2_st(s_reg[ni][2], s_reg[ni][3], &sm.S[s_r1][col_local]);
    }
    {
        const uint32_t pr = tid >> 1u;
        const uint32_t pc = 48u + (tid & 1u) * 4u;
        *reinterpret_cast<uint2*>(&sm.S[pr][pc]) = make_uint2(0u, 0u);
    }
    __syncthreads();

    const uint32_t wy         = warp >> 1u;
    const uint32_t wx         = warp & 1u;
    const uint32_t m0         = wy * 16u;
    const uint32_t a_lm_r     = m0 + (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_r     = (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_s     = (lm_id >> 1u);
    const uint32_t pair_ni    = wx * 4u;
    const uint32_t single_ni  = 2u + wx;
    const uint32_t tile_ni[3] = {pair_ni, pair_ni + 1u, single_ni};
    const uint32_t pair_col   = (pair_ni + b_lm_s) * 8u;
    const uint32_t single_col = single_ni * 8u;

    auto load_x_fp16 = [&](const float* src) {
#pragma unroll
        for (uint32_t k = 0u; k < 8u; k++) {
            const uint32_t i   = tid + k * 256u;
            const uint32_t r   = i >> 5u;
            const uint32_t f4  = i & 31u;
            const uint32_t seg = f4 >> 1u;
            const uint32_t sub = (f4 & 1u) * 4u;
            const uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
            const float4 v = reinterpret_cast<const float4*>(src)[i];
            f32x2_to_f16x2_st(v.x, v.y, &sm.u.x.X[r][swz + 0u]);
            f32x2_to_f16x2_st(v.z, v.w, &sm.u.x.X[r][swz + 2u]);
        }
    };

    for (uint32_t c = 0u; c < num_chunks; c++) {
        const uint64_t ch_idx = uint64_t(c) * KIMI_HEADS_TP6 + h;
        const float* w_src  = w_buf   + ch_idx * 8192ull;
        float*       u_io   = u_buf   + ch_idx * 8192ull;
        const float* kd_src = k_dec   + ch_idx * 8192ull;
        const float* qd_src = q_dec   + ch_idx * 8192ull;
        const float* eg_src = exp_g63 + ch_idx * 128ull;
        const uint32_t r0   = c * KDA_WY_CHUNK;
        const uint32_t Lc   = (r0 + KDA_WY_CHUNK <= M_sub) ? KDA_WY_CHUNK : (M_sub - r0);

        // 2A. Delta = U - W @ S
        load_x_fp16(w_src);
        if (tid < 128u) sm.eg[tid] = eg_src[tid];
        __syncthreads();
        {
            float acc[3][4];
            wy48_x_times_s_fp16_mma(sm, lm_id, a_lm_r, b_lm_r, pair_col, single_col, acc);
#pragma unroll
            for (uint32_t ti = 0u; ti < 3u; ti++) {
                const uint32_t col_local = tile_ni[ti] * 8u + 2u * t;
                if (col_local < v_cols) {
                    const uint32_t col = v0 + col_local;
                    const uint32_t o0  = (m0 + g) * 128u + col;
                    const uint32_t o1  = (m0 + g + 8u) * 128u + col;
                    u_io[o0]      -= acc[ti][0];
                    u_io[o0 + 1u] -= acc[ti][1];
                    u_io[o1]      -= acc[ti][2];
                    u_io[o1 + 1u] -= acc[ti][3];
                }
            }
        }
        __syncthreads();

        // 2B. Y_inter = Q_dec @ S
        load_x_fp16(qd_src);
        __syncthreads();
        {
            float acc[3][4];
            wy48_x_times_s_fp16_mma(sm, lm_id, a_lm_r, b_lm_r, pair_col, single_col, acc);
            const uint32_t r_a = m0 + g;
            const uint32_t r_b = r_a + 8u;
#pragma unroll
            for (uint32_t ti = 0u; ti < 3u; ti++) {
                const uint32_t col_local = tile_ni[ti] * 8u + 2u * t;
                if (col_local < v_cols) {
                    const uint32_t col = v0 + col_local;
                    if (r_a < Lc) {
                        y_tmp[uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col]      = acc[ti][0];
                        y_tmp[uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col + 1u] = acc[ti][1];
                    }
                    if (r_b < Lc) {
                        y_tmp[uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col]      = acc[ti][2];
                        y_tmp[uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col + 1u] = acc[ti][3];
                    }
                }
            }
        }
        __syncthreads();

        // 2C. S = diag(eg) * S + K_dec^T @ Delta (FP32 state registers!)
#pragma unroll
        for (uint32_t k = 0u; k < 8u; k++) {
            const uint32_t i   = tid + k * 256u;
            const uint32_t r   = i >> 5u;
            const uint32_t f4  = i & 31u;
            const uint32_t seg = f4 >> 1u;
            const uint32_t sub = (f4 & 1u) * 4u;
            const uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
            const float4 v = reinterpret_cast<const float4*>(kd_src)[i];
            f32x2_to_f16x2_st(v.x, v.y, &sm.u.kd.K[r][swz + 0u]);
            f32x2_to_f16x2_st(v.z, v.w, &sm.u.kd.K[r][swz + 2u]);
        }
        {
            const uint32_t r_sub = tid >> 4u;
            const uint32_t f4    = tid & 15u;
#pragma unroll
            for (uint32_t pass = 0u; pass < 4u; pass++) {
                const uint32_t r = pass * 16u + r_sub;
                if (f4 * 4u < v_cols) {
                    const float4 dv = *reinterpret_cast<const float4*>(u_io + r * 128u + v0 + f4 * 4u);
                    f32x2_to_f16x2_st(dv.x, dv.y, &sm.u.kd.D[r][f4 * 4u + 0u]);
                    f32x2_to_f16x2_st(dv.z, dv.w, &sm.u.kd.D[r][f4 * 4u + 2u]);
                } else if (f4 < 14u) {
                    *reinterpret_cast<uint2*>(&sm.u.kd.D[r][f4 * 4u]) = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        float acc[6][4];
#pragma unroll
        for (int ni = 0; ni < 6; ni++) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; kk++) {
            const uint32_t kr    = kk * 16u + (lm_id >> 1u) * 8u + lm_r;
            const uint32_t k_seg = (s_m0 >> 3u) + (lm_id & 1u);
            uint32_t a[4];
            kda_ldmatrix_x4_trans(a[0], a[1], a[2], a[3], &sm.u.kd.K[kr][(k_seg ^ (kr & 7u)) << 3u]);
            const uint32_t dr = kk * 16u + b_lm_r;
#pragma unroll
            for (uint32_t dp = 0u; dp < 3u; dp++) {
                const uint32_t d_col = (dp * 2u + b_lm_s) * 8u;
                uint32_t b0[2], b1[2];
                kda_ldmatrix_x4_trans(b0[0], b0[1], b1[0], b1[1], &sm.u.kd.D[dr][d_col]);
                kimi::mma_m16n8k16_f16(acc[2u * dp],      a, b0);
                kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], a, b1);
            }
        }

        const float eg0 = sm.eg[s_r0];
        const float eg1 = sm.eg[s_r1];
#pragma unroll
        for (uint32_t ni = 0u; ni < 6u; ni++) {
            const uint32_t col_local = ni * 8u + 2u * t;
            if (col_local < v_cols) {
                s_reg[ni][0] = fmaf(s_reg[ni][0], eg0, acc[ni][0]);
                s_reg[ni][1] = fmaf(s_reg[ni][1], eg0, acc[ni][1]);
                s_reg[ni][2] = fmaf(s_reg[ni][2], eg1, acc[ni][2]);
                s_reg[ni][3] = fmaf(s_reg[ni][3], eg1, acc[ni][3]);
            }
        }

        if (c + 1u < num_chunks) {
#pragma unroll
            for (uint32_t ni = 0u; ni < 6u; ni++) {
                const uint32_t col_local = ni * 8u + 2u * t;
                if (col_local < v_cols) {
                    f32x2_to_f16x2_st(s_reg[ni][0], s_reg[ni][1], &sm.S[s_r0][col_local]);
                    f32x2_to_f16x2_st(s_reg[ni][2], s_reg[ni][3], &sm.S[s_r1][col_local]);
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (uint32_t ni = 0u; ni < 6u; ni++) {
        const uint32_t col_local = ni * 8u + 2u * t;
        if (col_local < v_cols) {
            *reinterpret_cast<float2*>(st_gmem + uint64_t(s_r0) * 128u + v0 + col_local) =
                make_float2(s_reg[ni][0], s_reg[ni][1]);
            *reinterpret_cast<float2*>(st_gmem + uint64_t(s_r1) * 128u + v0 + col_local) =
                make_float2(s_reg[ni][2], s_reg[ni][3]);
        }
    }
}

// ============================================================================
// Stage 3 (Single-Pass FP16): Final Intra-Chunk Y += P @ Delta (+ Fused Out)
//   SMEM: 33,792 B (< 48 KiB -> 2-3 CTAs/SM, 3x fewer MMAs)
// ============================================================================
struct alignas(128) WyFinalFp16Smem {
    union {
        struct {
            __half P[64][64];    //  8,192 B (XOR-swizzled seg ^ (r & 3))
            __half D[64][128];   // 16,384 B (XOR-swizzled seg ^ (r & 7))
        } mma;                   // 24,576 B
        float y[64][132];        // 33,792 B
    };
};
static_assert(sizeof(WyFinalFp16Smem) == 33792u, "WyFinalFp16Smem must be 33,792 B");

template <bool FUSE_OUT>
__global__ __launch_bounds__(256, 2)
void kda_wy_final_y_fp16_kernel(
    const float* __restrict__ p_buf,
    const float* __restrict__ delta,
    float* __restrict__ y_tmp,
    const __nv_bfloat16* __restrict__ g_raw_sub,
    const __nv_bfloat16* __restrict__ o_norm,
    __nv_bfloat16* __restrict__ out_bf16_sub,
    uint8_t* __restrict__ out_fp8_sub,
    uint8_t* __restrict__ out_fp8_scales_sub,
    uint32_t M_sub,
    uint32_t num_chunks)
{
    const uint32_t c = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (c >= num_chunks || h >= KIMI_HEADS_TP6) return;

    __shared__ WyFinalFp16Smem sm;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t wy    = warp >> 1u;
    const uint32_t wx    = warp & 1u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t     = lane & 3u;
    const uint32_t lm_id = lane >> 3u;
    const uint32_t lm_r  = lane & 7u;

    const uint64_t ch_idx = uint64_t(c) * KIMI_HEADS_TP6 + h;
    const float* p_src    = p_buf + ch_idx * 4096ull;
    const float* d_src    = delta + ch_idx * 8192ull;

    for (uint32_t i = tid; i < 1024u; i += 256u) {
        const uint32_t r   = i >> 4u;
        const uint32_t f4  = i & 15u;
        const uint32_t seg = f4 >> 1u;
        const uint32_t sub = (f4 & 1u) * 4u;
        const uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
        const float4 v = reinterpret_cast<const float4*>(p_src)[i];
        f32x2_to_f16x2_st(v.x, v.y, &sm.mma.P[r][swz + 0u]);
        f32x2_to_f16x2_st(v.z, v.w, &sm.mma.P[r][swz + 2u]);
    }
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        const uint32_t r   = i >> 5u;
        const uint32_t f4  = i & 31u;
        const uint32_t seg = f4 >> 1u;
        const uint32_t sub = (f4 & 1u) * 4u;
        const uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
        const float4 v = reinterpret_cast<const float4*>(d_src)[i];
        f32x2_to_f16x2_st(v.x, v.y, &sm.mma.D[r][swz + 0u]);
        f32x2_to_f16x2_st(v.z, v.w, &sm.mma.D[r][swz + 2u]);
    }
    __syncthreads();

    const uint32_t m0     = wy * 16u;
    const uint32_t n0     = wx * 64u;
    const uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    const uint32_t b_lm_s = (lm_id >> 1u);

    float acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ni++) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; kk++) {
        const uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t a[4];
        kda_ldmatrix_x4(a[0], a[1], a[2], a[3], &sm.mma.P[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        const uint32_t br = kk * 16u + b_lm_r;
#pragma unroll
        for (uint32_t dp = 0u; dp < 4u; dp++) {
            const uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
            uint32_t b0[2], b1[2];
            kda_ldmatrix_x4_trans(b0[0], b0[1], b1[0], b1[1], &sm.mma.D[br][(b_seg ^ (br & 7u)) << 3u]);
            kimi::mma_m16n8k16_f16(acc[2u * dp],      a, b0);
            kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], a, b1);
        }
    }

    const uint32_t r0    = c * KDA_WY_CHUNK;
    const uint32_t Lc    = (r0 + KDA_WY_CHUNK <= M_sub) ? KDA_WY_CHUNK : (M_sub - r0);
    const uint32_t h_off = h * KIMI_HEAD_DIM;
    const uint32_t r_a   = m0 + g;
    const uint32_t r_b   = r_a + 8u;

    if constexpr (!FUSE_OUT) {
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            const uint32_t col = n0 + ni * 8u + 2u * t;
            if (r_a < Lc) {
                const uint64_t idx = uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col;
                y_tmp[idx]      += acc[ni][0];
                y_tmp[idx + 1u] += acc[ni][1];
            }
            if (r_b < Lc) {
                const uint64_t idx = uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col;
                y_tmp[idx]      += acc[ni][2];
                y_tmp[idx + 1u] += acc[ni][3];
            }
        }
    } else {
        float ya0[8], ya1[8], yb0[8], yb1[8];
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            const uint32_t col = n0 + ni * 8u + 2u * t;
            ya0[ni] = ya1[ni] = yb0[ni] = yb1[ni] = 0.0f;
            if (r_a < Lc) {
                float2 f = *reinterpret_cast<const float2*>(
                    y_tmp + uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col);
                ya0[ni] = f.x + acc[ni][0];
                ya1[ni] = f.y + acc[ni][1];
            }
            if (r_b < Lc) {
                float2 f = *reinterpret_cast<const float2*>(
                    y_tmp + uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col);
                yb0[ni] = f.x + acc[ni][2];
                yb1[ni] = f.y + acc[ni][3];
            }
        }
        __syncthreads();
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            const uint32_t col = n0 + ni * 8u + 2u * t;
            if (r_a < Lc) { sm.y[r_a][col] = ya0[ni]; sm.y[r_a][col + 1u] = ya1[ni]; }
            if (r_b < Lc) { sm.y[r_b][col] = yb0[ni]; sm.y[r_b][col + 1u] = yb1[ni]; }
        }
        __syncthreads();

        const uint32_t col4 = lane << 2u;
        const uint2 on2 = *reinterpret_cast<const uint2*>(o_norm + col4);
        const __nv_bfloat162* onb = reinterpret_cast<const __nv_bfloat162*>(&on2);
        const float on0 = __bfloat162float(onb[0].x), on1 = __bfloat162float(onb[0].y);
        const float on2f = __bfloat162float(onb[1].x), on3 = __bfloat162float(onb[1].y);

        for (uint32_t r = warp; r < Lc; r += 8u) {
            const float4 yv = *reinterpret_cast<const float4*>(&sm.y[r][col4]);
            const float sq  = fmaf(yv.x, yv.x, fmaf(yv.y, yv.y, fmaf(yv.z, yv.z, yv.w * yv.w)));
            const float tot = kimi::warp_sum_f32(sq);
            const float y_inv = rsqrtf(tot * (1.0f / 128.0f) + KIMI_RMS_EPS);

            const uint64_t idx = uint64_t(r0 + r) * KIMI_KDA_OUT_TP6 + h_off + col4;
            const uint2 g2 = *reinterpret_cast<const uint2*>(g_raw_sub + idx);
            const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g2);
            auto calc_fy = [&](float v, float w, __nv_bfloat16 g_b) {
                const float gsig = 1.0f / (1.0f + __expf(-__bfloat162float(g_b)));
                return (v * y_inv * w) * gsig;
            };
            const float fy0 = calc_fy(yv.x, on0,  gb[0].x);
            const float fy1 = calc_fy(yv.y, on1,  gb[0].y);
            const float fy2 = calc_fy(yv.z, on2f, gb[1].x);
            const float fy3 = calc_fy(yv.w, on3,  gb[1].y);

            if (out_bf16_sub) {
                const uint2 out2 = make_uint2(kimi::f32x2_to_bf16x2(fy0, fy1), kimi::f32x2_to_bf16x2(fy2, fy3));
                *reinterpret_cast<uint2*>(out_bf16_sub + idx) = out2;
            }
            if (out_fp8_sub && out_fp8_scales_sub) {
                float mx = fmaxf(fmaxf(fabsf(fy0), fabsf(fy1)), fmaxf(fabsf(fy2), fabsf(fy3)));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                const uint32_t sb = kimi::act_scale_ue8m0(mx);
                const uint32_t q4 = uint32_t(kimi::quant_e4m3_byte(fy0, sb))
                                  | (uint32_t(kimi::quant_e4m3_byte(fy1, sb)) << 8u)
                                  | (uint32_t(kimi::quant_e4m3_byte(fy2, sb)) << 16u)
                                  | (uint32_t(kimi::quant_e4m3_byte(fy3, sb)) << 24u);
                *reinterpret_cast<uint32_t*>(out_fp8_sub + idx) = q4;
                if ((lane & 7u) == 0u) {
                    out_fp8_scales_sub[uint64_t(r0 + r) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + (lane >> 3u)] =
                        static_cast<uint8_t>(sb);
                }
            }
        }
    }
}
