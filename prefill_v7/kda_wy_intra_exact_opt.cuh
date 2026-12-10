#pragma once
// prefill_v7/kda_wy_intra_exact_opt.cuh — Exact (0-ULP) 48 KiB SMEM 2-CTA/SM Intra-Chunk WY Kernel.
// Included inside `namespace kimi_v7 { namespace { ... } }` of prefill_v7/kda_wy_v7.cu.
//
// Build switch: -DKIMI_PREFILL_KDA_SMEM_OPT=1 (default 0 = unchanged 93,440 B baseline kernel).
// Bit-for-bit identical (0 ULP) to kda_wy_intra_chunk_kernel on all outputs (w_buf, u_buf, p_buf,
// k_dec, q_dec, exp_g63) and end-to-end launch_kda_wy_prefill_v7, so no StartupDigest or NVMe
// fingerprint bit is needed.
//
// Why this fits 2 CTAs/SM instead of 1 CTA/SM on GB10 (sm_121a, 100 KiB SMEM/SM):
//   - Baseline WyIntraSmem is 93,440 B (91.25 KiB -> 1 CTA/SM).
//   - Lifetime-aliased WyIntraSmemOpt is EXACTLY 49,152 B (48.00 KiB -> 2 CTAs/SM, 0 opt-in):
//       * Cumulative log-decay G[64][128] is staged in the CTA's private 32 KiB w_dst slice
//         (L2-resident scratch, not written with W until Stage 4A), which also eliminates the
//         32-float bk_reg[32] register drain array (-32 regs/thread -> clean __launch_bounds__(256, 2)).
//       * A[64][64] (16,384 B, XOR-swizzled col ^ ((row & 1) << 4) for 0 bank conflicts) aliases
//         T_hi/T_lo[64][64] (16,384 B).
//       * Stage 2A diag (25,344 B), Stage 2B off-diag + 4x16x17 tile (28,928 B), Stage 3 T[64][68] +
//         3x16x17 scratch (20,672 B), and Stage 4 B_hi/B_lo[64][128] (32,768 B) share one 32 KiB union.

struct alignas(128) WyIntraSmemOpt {
    union {
        float A[64][64];                  // 16,384 B (col XOR ((row & 1) << 4) -> 0 bank conflicts)
        struct {
            __half T_hi[64][64];          //  8,192 B (XOR-swizzled seg ^ (r & 3))
            __half T_lo[64][64];          //  8,192 B
        } th;
    } a;                                  // 16,384 B

    union {
        struct {
            float g_b[16][132];           //  8,448 B (16-byte aligned rows, bank-conflict-free)
            float k_b[16][132];           //  8,448 B
            float q_b[16][132];           //  8,448 B
        } diag;                           // 25,344 B

        struct {
            __half kr_hi[16][128];        //  4,096 B
            __half kr_lo[16][128];        //  4,096 B
            __half kc_hi[16][128];        //  4,096 B
            __half kc_lo[16][128];        //  4,096 B
            __half qr_hi[16][128];        //  4,096 B
            __half qr_lo[16][128];        //  4,096 B
            float  tile[64][17];          //  4,352 B (4x 16x16 MMA outputs, padded to 17)
        } off;                            // 28,928 B

        struct {
            float T[64][68];              // 17,408 B
            float f0[16][17];             //  1,088 B
            float f1[16][17];             //  1,088 B
            float f2[16][17];             //  1,088 B
        } solve;                          // 20,672 B

        struct {
            __half B_hi[64][128];         // 16,384 B (XOR-swizzled seg ^ (r & 7))
            __half B_lo[64][128];         // 16,384 B
        } b;                              // 32,768 B
    } u;                                  // 32,768 B
};
static_assert(sizeof(WyIntraSmemOpt) == 49152u, "WyIntraSmemOpt must be exact 49,152 B (48 KiB -> 2 CTAs/SM)");

__device__ __forceinline__ uint32_t wy_opt_a_col(uint32_t r, uint32_t c) {
    return c ^ ((r & 1u) << 4u);
}

// Exact 2-pass Split-FP16 MMA: dst[64][128] = T[64][64] @ B[64][128] (shared by Stage 4A and 4B).
__device__ __forceinline__ void wy_opt_t_times_b_mma(
    const WyIntraSmemOpt& sm, uint32_t lm_id, uint32_t g, uint32_t t,
    uint32_t m0, uint32_t n0, uint32_t a_lm_r, uint32_t b_lm_r, uint32_t b_lm_s,
    float* __restrict__ dst)
{
    float acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ni++) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    // Cross pass: T_hi @ B_lo + T_lo @ B_hi
#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; kk++) {
        uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t ahi[4], alo[4];
        kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        kda_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.a.th.T_lo[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        uint32_t br = kk * 16u + b_lm_r;
#pragma unroll
        for (uint32_t dp = 0u; dp < 4u; dp++) {
            uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
            uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
            kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.u.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
            kda_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.u.b.B_lo[br][(b_seg ^ (br & 7u)) << 3u]);
            kimi::mma_m16n8k16_f16(acc[2u * dp],      ahi, blo0);
            kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, blo1);
            kimi::mma_m16n8k16_f16(acc[2u * dp],      alo, bhi0);
            kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], alo, bhi1);
        }
    }
#pragma unroll
    for (int ni = 0; ni < 8; ni++) {
        acc[ni][0] *= SPLIT_F16_INV_SCALE; acc[ni][1] *= SPLIT_F16_INV_SCALE;
        acc[ni][2] *= SPLIT_F16_INV_SCALE; acc[ni][3] *= SPLIT_F16_INV_SCALE;
    }
    // Main pass: T_hi @ B_hi
#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; kk++) {
        uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t ahi[4];
        kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.a.th.T_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        uint32_t br = kk * 16u + b_lm_r;
#pragma unroll
        for (uint32_t dp = 0u; dp < 4u; dp++) {
            uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
            uint32_t bhi0[2], bhi1[2];
            kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.u.b.B_hi[br][(b_seg ^ (br & 7u)) << 3u]);
            kimi::mma_m16n8k16_f16(acc[2u * dp],      ahi, bhi0);
            kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, bhi1);
        }
    }
#pragma unroll
    for (uint32_t ni = 0u; ni < 8u; ni++) {
        uint32_t col = n0 + ni * 8u + 2u * t;
        dst[(m0 + g) * 128u + col]           = acc[ni][0];
        dst[(m0 + g) * 128u + col + 1u]      = acc[ni][1];
        dst[(m0 + g + 8u) * 128u + col]      = acc[ni][2];
        dst[(m0 + g + 8u) * 128u + col + 1u] = acc[ni][3];
    }
}

// Exact 4x4 block-triangular solve T = (I + A)^{-1} in SMEM FP32.
__device__ __forceinline__ void wy_opt_solve_t(WyIntraSmemOpt& sm, uint32_t tid) {
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) sm.u.solve.T[idx >> 6u][idx & 63u] = 0.0f;
    __syncthreads();
    if (tid < 64u) {
        uint32_t blk  = tid >> 4u;
        uint32_t col  = tid & 15u;
        uint32_t base = blk * 16u;
        sm.u.solve.T[base + col][base + col] = 1.0f;
        for (uint32_t row = col + 1u; row < 16u; row++) {
            float s = 0.0f;
            for (uint32_t m = col; m < row; m++) {
                s = fmaf(sm.a.A[base + row][wy_opt_a_col(base + row, base + m)],
                         sm.u.solve.T[base + m][base + col], s);
            }
            sm.u.solve.T[base + row][base + col] = -s;
        }
    }
    __syncthreads();

    uint32_t rr = tid >> 4u;
    uint32_t cc = tid & 15u;

    float m10 = 0.0f, m21 = 0.0f, m32 = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 16u; k++) {
        m10 = fmaf(sm.a.A[16u + rr][wy_opt_a_col(16u + rr, k)],       sm.u.solve.T[k][cc],             m10);
        m21 = fmaf(sm.a.A[32u + rr][wy_opt_a_col(32u + rr, 16u + k)], sm.u.solve.T[16u + k][16u + cc], m21);
        m32 = fmaf(sm.a.A[48u + rr][wy_opt_a_col(48u + rr, 32u + k)], sm.u.solve.T[32u + k][32u + cc], m32);
    }
    sm.u.solve.f0[rr][cc] = -m10;
    sm.u.solve.f1[rr][cc] = -m21;
    sm.u.solve.f2[rr][cc] = -m32;
    __syncthreads();

    float t10 = 0.0f, t21 = 0.0f, t32 = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 16u; k++) {
        t10 = fmaf(sm.u.solve.T[16u + rr][16u + k], sm.u.solve.f0[k][cc], t10);
        t21 = fmaf(sm.u.solve.T[32u + rr][32u + k], sm.u.solve.f1[k][cc], t21);
        t32 = fmaf(sm.u.solve.T[48u + rr][48u + k], sm.u.solve.f2[k][cc], t32);
    }
    sm.u.solve.T[16u + rr][cc]       = t10;
    sm.u.solve.T[32u + rr][16u + cc] = t21;
    sm.u.solve.T[48u + rr][32u + cc] = t32;
    __syncthreads();

    float m20 = 0.0f, m31 = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 16u; k++) {
        m20 = fmaf(sm.a.A[32u + rr][wy_opt_a_col(32u + rr, k)],       sm.u.solve.T[k][cc],             m20);
        m20 = fmaf(sm.a.A[32u + rr][wy_opt_a_col(32u + rr, 16u + k)], sm.u.solve.T[16u + k][cc],       m20);
        m31 = fmaf(sm.a.A[48u + rr][wy_opt_a_col(48u + rr, 16u + k)], sm.u.solve.T[16u + k][16u + cc], m31);
        m31 = fmaf(sm.a.A[48u + rr][wy_opt_a_col(48u + rr, 32u + k)], sm.u.solve.T[32u + k][16u + cc], m31);
    }
    sm.u.solve.f0[rr][cc] = -m20;
    sm.u.solve.f1[rr][cc] = -m31;
    __syncthreads();

    float t20 = 0.0f, t31 = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 16u; k++) {
        t20 = fmaf(sm.u.solve.T[32u + rr][32u + k], sm.u.solve.f0[k][cc], t20);
        t31 = fmaf(sm.u.solve.T[48u + rr][48u + k], sm.u.solve.f1[k][cc], t31);
    }
    sm.u.solve.T[32u + rr][cc]       = t20;
    sm.u.solve.T[48u + rr][16u + cc] = t31;
    __syncthreads();

    float m30 = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 16u; k++) {
        m30 = fmaf(sm.a.A[48u + rr][wy_opt_a_col(48u + rr, k)],       sm.u.solve.T[k][cc],       m30);
        m30 = fmaf(sm.a.A[48u + rr][wy_opt_a_col(48u + rr, 16u + k)], sm.u.solve.T[16u + k][cc], m30);
        m30 = fmaf(sm.a.A[48u + rr][wy_opt_a_col(48u + rr, 32u + k)], sm.u.solve.T[32u + k][cc], m30);
    }
    sm.u.solve.f0[rr][cc] = -m30;
    __syncthreads();

    float t30 = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 16u; k++) {
        t30 = fmaf(sm.u.solve.T[48u + rr][48u + k], sm.u.solve.f0[k][cc], t30);
    }
    sm.u.solve.T[48u + rr][cc] = t30;
    __syncthreads();
}

__global__ __launch_bounds__(256, 2)
void kda_wy_intra_chunk_opt_kernel(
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
    uint32_t c = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (c >= num_chunks || h >= KIMI_HEADS_TP6) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    WyIntraSmemOpt& sm = *reinterpret_cast<WyIntraSmemOpt*>(smem_raw);

    uint32_t tid   = threadIdx.x;
    uint32_t warp  = tid >> 5u;
    uint32_t lane  = tid & 31u;
    uint32_t g     = lane >> 2u;
    uint32_t t     = lane & 3u;
    uint32_t lm_id = lane >> 3u;
    uint32_t lm_r  = lane & 7u;

    uint32_t r0 = c * KDA_WY_CHUNK;
    uint32_t Lc = (r0 + KDA_WY_CHUNK <= M_sub) ? KDA_WY_CHUNK : (M_sub - r0);
    uint32_t h_off = h * KIMI_HEAD_DIM;
    uint64_t ch_idx = uint64_t(c) * KIMI_HEADS_TP6 + h;

    float* p_dst  = p_buf   + ch_idx * (64ull * 64ull);
    float* w_dst  = w_buf   + ch_idx * (64ull * 128ull);
    float* u_dst  = u_buf   + ch_idx * (64ull * 128ull);
    float* kd_dst = k_dec   + ch_idx * (64ull * 128ull);
    float* qd_dst = q_dec   + ch_idx * (64ull * 128ull);
    float* eg_dst = exp_g63 + ch_idx * 128ull;

    // 1. Cumulative log-decay G[64][128] into CTA-private w_dst (L2 scratch) + exp_G63 + Q_dec/K_dec.
    if (tid < 128u) {
        float acc = 0.0f;
        for (uint32_t r = 0u; r < 64u; r++) {
            float gl = (r < Lc) ? g_log[uint64_t(r0 + r) * KIMI_KDA_OUT_TP6 + h_off + tid] : 0.0f;
            acc += gl;
            w_dst[r * 128u + tid] = acc;
        }
        eg_dst[tid] = __expf(acc);
        sm.u.diag.g_b[0][tid] = acc;
    }
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        sm.a.A[idx >> 6u][idx & 63u] = 0.0f;
        p_dst[idx] = 0.0f;
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 8192u; idx += 256u) {
        uint32_t r = idx >> 7u;
        uint32_t i = idx & 127u;
        if (r < Lc) {
            uint64_t gi  = uint64_t(r0 + r) * KIMI_KDA_OUT_TP6 + h_off + i;
            float gr     = w_dst[idx];
            float g_last = sm.u.diag.g_b[0][i];
            qd_dst[idx]  = q_prep[gi] * __expf(gr);
            kd_dst[idx]  = k_prep[gi] * __expf(g_last - gr);
        } else {
            qd_dst[idx] = 0.0f;
            kd_dst[idx] = 0.0f;
        }
    }
    __syncthreads();

    // 2A. 4 Diagonal 16x16 sub-blocks (bi == bj).
    for (uint32_t b = 0u; b < 4u; b++) {
        uint32_t bi = b * 16u;
        if (bi >= Lc) break;
        for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
            uint32_t r  = idx >> 7u;
            uint32_t i  = idx & 127u;
            uint32_t gr = bi + r;
            sm.u.diag.g_b[r][i] = w_dst[gr * 128u + i];
            if (gr < Lc) {
                uint64_t gi = uint64_t(r0 + gr) * KIMI_KDA_OUT_TP6 + h_off + i;
                sm.u.diag.k_b[r][i] = k_prep[gi];
                sm.u.diag.q_b[r][i] = q_prep[gi];
            } else {
                sm.u.diag.k_b[r][i] = 0.0f;
                sm.u.diag.q_b[r][i] = 0.0f;
            }
        }
        __syncthreads();

        uint32_t tr    = tid >> 4u;
        uint32_t hl    = tid & 15u;
        uint32_t d0    = hl << 3u;
        uint32_t rr    = bi + tr;
        uint32_t hmask = (tr & 1u) ? 0xFFFF0000u : 0x0000FFFFu;
        if (rr < Lc) {
            float4 g4a = *reinterpret_cast<const float4*>(&sm.u.diag.g_b[tr][d0]);
            float4 g4b = *reinterpret_cast<const float4*>(&sm.u.diag.g_b[tr][d0 + 4u]);
            float4 k4a = *reinterpret_cast<const float4*>(&sm.u.diag.k_b[tr][d0]);
            float4 k4b = *reinterpret_cast<const float4*>(&sm.u.diag.k_b[tr][d0 + 4u]);
            float4 q4a = *reinterpret_cast<const float4*>(&sm.u.diag.q_b[tr][d0]);
            float4 q4b = *reinterpret_cast<const float4*>(&sm.u.diag.q_b[tr][d0 + 4u]);
            float gr[8] = {g4a.x, g4a.y, g4a.z, g4a.w, g4b.x, g4b.y, g4b.z, g4b.w};
            float kr[8] = {k4a.x, k4a.y, k4a.z, k4a.w, k4b.x, k4b.y, k4b.z, k4b.w};
            float qr[8] = {q4a.x, q4a.y, q4a.z, q4a.w, q4b.x, q4b.y, q4b.z, q4b.w};
            float rate_r = rate_prep[uint64_t(r0 + rr) * KIMI_HEADS_TP6 + h];

            for (uint32_t sr = 0u; sr <= tr; sr++) {
                uint32_t cc = bi + sr;
                float4 gc4a = *reinterpret_cast<const float4*>(&sm.u.diag.g_b[sr][d0]);
                float4 gc4b = *reinterpret_cast<const float4*>(&sm.u.diag.g_b[sr][d0 + 4u]);
                float4 kc4a = *reinterpret_cast<const float4*>(&sm.u.diag.k_b[sr][d0]);
                float4 kc4b = *reinterpret_cast<const float4*>(&sm.u.diag.k_b[sr][d0 + 4u]);
                float gc[8] = {gc4a.x, gc4a.y, gc4a.z, gc4a.w, gc4b.x, gc4b.y, gc4b.z, gc4b.w};
                float kc[8] = {kc4a.x, kc4a.y, kc4a.z, kc4a.w, kc4b.x, kc4b.y, kc4b.z, kc4b.w};
                float d_kk = 0.0f, d_qk = 0.0f;
#pragma unroll
                for (uint32_t z = 0u; z < 8u; z++) {
                    float ks = kc[z] * __expf(gr[z] - gc[z]);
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
                    if (tr > sr) sm.a.A[rr][wy_opt_a_col(rr, cc)] = rate_r * d_kk;
                }
            }
        }
        __syncthreads();
    }

    // 2B. 6 Strictly Lower Off-Diagonal 16x16 sub-blocks via exact Pre-Split FP16 TC.
    for (uint32_t bi = 16u; bi < 64u; bi += 16u) {
        if (bi >= Lc) break;

        for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
            uint32_t r       = idx >> 7u;
            uint32_t i       = idx & 127u;
            uint32_t seg     = i >> 3u;
            uint32_t swz_col = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
            float anc        = w_dst[bi * 128u + i];
            uint32_t gr_r    = bi + r;
            float vk = 0.0f, vq = 0.0f;
            if (gr_r < Lc) {
                uint64_t gi = uint64_t(r0 + gr_r) * KIMI_KDA_OUT_TP6 + h_off + i;
                float ex_r  = __expf(w_dst[gr_r * 128u + i] - anc);
                vk = k_prep[gi] * ex_r;
                vq = q_prep[gi] * ex_r;
            }
            split_f16(vk, sm.u.off.kr_hi[r][swz_col], sm.u.off.kr_lo[r][swz_col]);
            split_f16(vq, sm.u.off.qr_hi[r][swz_col], sm.u.off.qr_lo[r][swz_col]);
        }

        for (uint32_t bj = 0u; bj < bi; bj += 16u) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                uint32_t r       = idx >> 7u;
                uint32_t i       = idx & 127u;
                uint32_t seg     = i >> 3u;
                uint32_t swz_col = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
                float anc        = w_dst[bi * 128u + i];
                uint32_t gr_c    = bj + r;
                float vc = (gr_c < Lc)
                    ? (k_prep[uint64_t(r0 + gr_c) * KIMI_KDA_OUT_TP6 + h_off + i] *
                       __expf(anc - w_dst[gr_c * 128u + i]))
                    : 0.0f;
                split_f16(vc, sm.u.off.kc_hi[r][swz_col], sm.u.off.kc_lo[r][swz_col]);
            }
            __syncthreads();

            uint32_t is_p  = warp >> 2u;
            uint32_t khalf = (warp >> 1u) & 1u;
            uint32_t n0    = (warp & 1u) * 8u;
            const __half (*r_hi)[128] = is_p ? sm.u.off.qr_hi : sm.u.off.kr_hi;
            const __half (*r_lo)[128] = is_p ? sm.u.off.qr_lo : sm.u.off.kr_lo;

            float d_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t ar = (lm_id & 1u) * 8u + lm_r;
            uint32_t br = n0 + lm_r;
            uint32_t k_base = khalf * 4u;
#pragma unroll
            for (uint32_t kk = 0u; kk < 4u; kk++) {
                uint32_t s_lo  = (k_base + kk) * 2u;
                uint32_t a_seg = s_lo + (lm_id >> 1u);
                uint32_t b_seg = s_lo + (lm_id & 1u);
                uint32_t ahi[4], alo[4], bhi[4], blo[4];
                kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &r_hi[ar][(a_seg ^ (ar & 7u)) << 3u]);
                kda_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &r_lo[ar][(a_seg ^ (ar & 7u)) << 3u]);
                kda_ldmatrix_x4(bhi[0], bhi[1], bhi[2], bhi[3], &sm.u.off.kc_hi[br][(b_seg ^ (br & 7u)) << 3u]);
                kda_ldmatrix_x4(blo[0], blo[1], blo[2], blo[3], &sm.u.off.kc_lo[br][(b_seg ^ (br & 7u)) << 3u]);
                kimi::mma_m16n8k16_f16(d_hi, ahi, bhi);
                kimi::mma_m16n8k16_f16(d_lo, ahi, blo);
                kimi::mma_m16n8k16_f16(d_lo, alo, bhi);
            }
            uint32_t slot_base = (is_p * 2u + khalf) * 16u;
            sm.u.off.tile[slot_base + g][n0 + 2u * t]           = fmaf(d_lo[0], SPLIT_F16_INV_SCALE, d_hi[0]);
            sm.u.off.tile[slot_base + g][n0 + 2u * t + 1u]      = fmaf(d_lo[1], SPLIT_F16_INV_SCALE, d_hi[1]);
            sm.u.off.tile[slot_base + g + 8u][n0 + 2u * t]      = fmaf(d_lo[2], SPLIT_F16_INV_SCALE, d_hi[2]);
            sm.u.off.tile[slot_base + g + 8u][n0 + 2u * t + 1u] = fmaf(d_lo[3], SPLIT_F16_INV_SCALE, d_hi[3]);
            __syncthreads();

            {
                uint32_t rr = tid >> 4u;
                uint32_t cc = tid & 15u;
                float a_val = sm.u.off.tile[rr][cc] + sm.u.off.tile[16u + rr][cc];
                float p_val = sm.u.off.tile[32u + rr][cc] + sm.u.off.tile[48u + rr][cc];
                uint32_t r_full = bi + rr;
                float rate_r = (r_full < Lc) ? rate_prep[uint64_t(r0 + r_full) * KIMI_HEADS_TP6 + h] : 0.0f;
                sm.a.A[r_full][wy_opt_a_col(r_full, bj + cc)] = rate_r * a_val;
                p_dst[r_full * 64u + bj + cc] = p_val;
            }
            __syncthreads();
        }
    }

    // 3. Exact 4x4 block-triangular solve T = (I + A)^{-1}.
    wy_opt_solve_t(sm, tid);

    // 4. Pre-split T -> sm.a.th.{T_hi, T_lo} (disjoint from sm.u.solve.T), then stream B_k from w_dst.
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        uint32_t r   = idx >> 6u;
        uint32_t c_  = idx & 63u;
        uint32_t seg = c_ >> 3u;
        uint32_t swz = ((seg ^ (r & 3u)) << 3u) | (c_ & 7u);
        split_f16(sm.u.solve.T[r][c_], sm.a.th.T_hi[r][swz], sm.a.th.T_lo[r][swz]);
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 8192u; idx += 256u) {
        uint32_t r   = idx >> 7u;
        uint32_t i   = idx & 127u;
        uint32_t seg = i >> 3u;
        uint32_t swz = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
        float bk = (r < Lc)
            ? (rate_prep[uint64_t(r0 + r) * KIMI_HEADS_TP6 + h] *
               k_prep[uint64_t(r0 + r) * KIMI_KDA_OUT_TP6 + h_off + i] *
               __expf(w_dst[idx]))
            : 0.0f;
        split_f16(bk, sm.u.b.B_hi[r][swz], sm.u.b.B_lo[r][swz]);
    }
    __syncthreads();  // all G reads from w_dst finished before Stage 4A overwrites w_dst!

    uint32_t wy = warp >> 1u;
    uint32_t wx = warp & 1u;
    uint32_t m0 = wy * 16u;
    uint32_t n0 = wx * 64u;
    uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_s = (lm_id >> 1u);

    // 4A. W = T @ B_k
    wy_opt_t_times_b_mma(sm, lm_id, g, t, m0, n0, a_lm_r, b_lm_r, b_lm_s, w_dst);
    __syncthreads();

    // 4B. U = T @ B_v
    for (uint32_t idx = tid; idx < 8192u; idx += 256u) {
        uint32_t r   = idx >> 7u;
        uint32_t i   = idx & 127u;
        uint32_t seg = i >> 3u;
        uint32_t swz = ((seg ^ (r & 7u)) << 3u) | (i & 7u);
        float bv = (r < Lc)
            ? (rate_prep[uint64_t(r0 + r) * KIMI_HEADS_TP6 + h] *
               v_prep[uint64_t(r0 + r) * KIMI_KDA_OUT_TP6 + h_off + i])
            : 0.0f;
        split_f16(bv, sm.u.b.B_hi[r][swz], sm.u.b.B_lo[r][swz]);
    }
    __syncthreads();
    wy_opt_t_times_b_mma(sm, lm_id, g, t, m0, n0, a_lm_r, b_lm_r, b_lm_s, u_dst);
}
