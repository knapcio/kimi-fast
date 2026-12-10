#pragma once
// kimi_kda_tree_dfs_opt.cuh — Exact (0-ULP) optimized 48-CTA Tree-DFS KDA & commit kernels.
// Included at the end of kimi_kda_tree_dfs.cuh.
//
// Build switch: KIMI_KDA_DECODE_OPT (default 1; -DKIMI_KDA_DECODE_OPT=0 = the baseline kernels, identical ptxas).
// Bit-for-bit identical (0 ULP) to Dfs48 / Paths64 / commit_log, so no StartupDigest or NVMe
// fingerprint bit is needed.
//
// Key optimizations over baseline 128-thread Dfs48 (which sits at 255 regs/thread):
//   1. Split-Chain 256 threads/CTA (2 groups x 4 warps) on the same 48-CTA grid (3 slices x 16 heads):
//      each thread holds ONLY ONE 32-float state column s[32] instead of two (sA[32] + sB[32]),
//      cutting live state registers in half (~80-104 regs/thread, 0 spills, __launch_bounds__(256, 2))
//      and doubling warps/SM (8 warps/SM on C=1; up to 2 CTAs/SM = 16 warps/SM on batched trees).
//   2. Aligned 48 / 48 / 32 value slices (v0 = 0, 48, 96) instead of unaligned 43 / 43 / 42:
//      every s_root row load is 64B/128B aligned (16 sectors/row instead of 20 = -20% L2/DRAM
//      state traffic), and slice 2 (vw=32) skips Group 1 completely.
//   3. Single unified dfs_opt_step body (no 3x EMIT/LEAF/STEP template explosion) with 16-byte
//      LDS.128 (float4) warp-uniform broadcasts for sm.dec, sm.k, sm.q (4x fewer SMEM loads).
//   4. Double-buffered sm.part[2][4][48] & sm.y[2][4][48]: eliminates the trailing __syncthreads()
//      on every tree node (3 -> 2 barriers for EMIT/LEAF, 2 -> 1 barrier for STEP).
//   5. 2x parallel Phase 1 (2 rows in parallel across the two 128-thread groups, 64-bit uint2 conv
//      weight loads, zero wasted sm.v pre-zero) and 2x parallel fused o_norm epilogue (hoisted
//      o_norm load, double-buffered reductions -> 3x fewer epilogue barriers).
//   6. Exact commit-log optimization: guaranteed full unroll of s_cur[32] (no local-memory spill
//      from #pragma unroll 4), double-buffered SMEM (3 -> 2 barriers/step), and float4 LDS.128.

#ifndef KIMI_KDA_DECODE_OPT
#define KIMI_KDA_DECODE_OPT 1
#endif
static_assert((KIMI_KDA_DECODE_OPT) == 0 || (KIMI_KDA_DECODE_OPT) == 1,
              "KIMI_KDA_DECODE_OPT must be 0 or 1");

namespace kimi::kda_detail {

static constexpr uint32_t DFS_OPT_VW0 = 48u;  // slices 0, 1: 48 cols; slice 2: 32 cols (48+48+32=128)
static_assert(2u * DFS_OPT_VW0 + 32u == KIMI_HEAD_DIM, "aligned 48/48/32 slices must cover 128 cols");
static_assert(DFS_OPT_VW0 - 32u == 16u, "Group 1 active lanes must match 16-lane checkpoint layout");

struct alignas(128) DfsOptShared {
    float    q[KIMI_MAX_DECODE_M][KIMI_HEAD_DIM];
    float    k[KIMI_MAX_DECODE_M][KIMI_HEAD_DIM];
    float    dec[KIMI_MAX_DECODE_M][KIMI_HEAD_DIM];
    float    v[KIMI_MAX_DECODE_M][DFS_OPT_VW0];
    float    part[2][4][DFS_OPT_VW0];
    float    y[2][4][DFS_OPT_VW0];
    float    red_q[KIMI_MAX_DECODE_M][4];
    float    red_k[KIMI_MAX_DECODE_M][4];
    float    q_inv[KIMI_MAX_DECODE_M];
    float    k_inv[KIMI_MAX_DECODE_M];
    float    rate[KIMI_MAX_DECODE_M];
    float    onorm_red[2][2][4];
    float    onorm_inv[2][2];
    int32_t  par[KIMI_MAX_DECODE_M];
    uint32_t n_ops;
    uint32_t last;
    DfsBuild b;
    uint8_t  ops[DFS_MAX_OPS];
};

__device__ __forceinline__ void dfs_opt_load_bf16x4(const __nv_bfloat16* __restrict__ p,
                                                    float& w0, float& w1, float& w2, float& w3) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
        const uint2 raw = *reinterpret_cast<const uint2*>(p);
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        const float2 f0 = __bfloat1622float2(lo);
        const float2 f1 = __bfloat1622float2(hi);
        w0 = f0.x;
        w1 = f0.y;
        w2 = f1.x;
        w3 = f1.y;
    } else {
        w0 = __bfloat162float(p[0]);
        w1 = __bfloat162float(p[1]);
        w2 = __bfloat162float(p[2]);
        w3 = __bfloat162float(p[3]);
    }
}

// ---------------------------------------------------------------------------------------------
// Phase 1 (256 threads): 2 rows in parallel across two 128-thread groups (gid = 0, 1).
// Every lane reduction, normalization, and conv-history formula is bit-identical to dfs_prepare_nodes.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void dfs_opt_prepare_nodes(DfsOptShared& sm, const KdaTreeIo& io, uint32_t M,
                                                      uint32_t h, uint32_t v0, uint32_t vw, bool lead) {
    const uint32_t tid  = threadIdx.x;        // 0..255
    const uint32_t gid  = tid >> 7u;          // 0..1
    const uint32_t c    = tid & 127u;         // 0..127 channel within head
    const uint32_t gw   = (tid >> 5u) & 3u;   // 0..3 warp within group
    const uint32_t warp = tid >> 5u;          // 0..7 warp within CTA
    const uint32_t lane = tid & 31u;          // 0..31
    const uint32_t ch   = h * KIMI_HEAD_DIM + c;
    const uint64_t c4   = uint64_t(ch) * 4u;

    float wq0, wq1, wq2, wq3, wk0, wk1, wk2, wk3, wv0, wv1, wv2, wv3;
    dfs_opt_load_bf16x4(io.conv_q + c4, wq0, wq1, wq2, wq3);
    dfs_opt_load_bf16x4(io.conv_k + c4, wk0, wk1, wk2, wk3);
    dfs_opt_load_bf16x4(io.conv_v + c4, wv0, wv1, wv2, wv3);
    const float dtb   = io.dt_bias[ch];
    const float a_exp = expf(io.a_log[h]);
    pdl_wait();
    pdl_launch_dependents();

    for (uint32_t r = gid; r < M; r += 2u) {
        float hq[3], hk[3], hv[3];
        int32_t cur = sm.par[r];
        int32_t upper = int32_t(r);
        int32_t hist_pos = 2;
#pragma unroll
        for (int32_t lag = 2; lag >= 0; lag--) {
            if (cur >= 0 && cur < upper) {
                const uint64_t co = uint64_t(cur) * KIMI_KDA_OUT_TP6 + ch;
                hq[lag] = __bfloat162float(io.q_raw[co]);
                hk[lag] = __bfloat162float(io.k_raw[co]);
                hv[lag] = __bfloat162float(io.v_raw[co]);
                upper = cur;
                cur = sm.par[cur];
            } else {
                const uint64_t ho = uint64_t(hist_pos) * KIMI_KDA_OUT_TP6 + ch;
                hq[lag] = __bfloat162float(io.hist_q[ho]);
                hk[lag] = __bfloat162float(io.hist_k[ho]);
                hv[lag] = __bfloat162float(io.hist_v[ho]);
                hist_pos--;
            }
        }
        const uint64_t ro = uint64_t(r) * KIMI_KDA_OUT_TP6 + ch;
        const __nv_bfloat16 rq_b = io.q_raw[ro];
        const __nv_bfloat16 rk_b = io.k_raw[ro];
        const __nv_bfloat16 rv_b = io.v_raw[ro];
        const float rq = __bfloat162float(rq_b);
        const float rk = __bfloat162float(rk_b);
        const float rv = __bfloat162float(rv_b);

        if (io.conv_tree_hist && lead) {
            __nv_bfloat16* ch_dst = io.conv_tree_hist + uint64_t(r) * (9ull * KIMI_KDA_OUT_TP6);
            ch_dst[0u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq[1]);
            ch_dst[1u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq[2]);
            ch_dst[2u * KIMI_KDA_OUT_TP6 + ch] = rq_b;
            ch_dst[3u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk[1]);
            ch_dst[4u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk[2]);
            ch_dst[5u * KIMI_KDA_OUT_TP6 + ch] = rk_b;
            ch_dst[6u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv[1]);
            ch_dst[7u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv[2]);
            ch_dst[8u * KIMI_KDA_OUT_TP6 + ch] = rv_b;
        }

        const float qv = tree_silu(hq[0] * wq0 + hq[1] * wq1 + hq[2] * wq2 + rq * wq3);
        const float kv = tree_silu(hk[0] * wk0 + hk[1] * wk1 + hk[2] * wk2 + rk * wk3);
        const float vv = tree_silu(hv[0] * wv0 + hv[1] * wv1 + hv[2] * wv2 + rv * wv3);
        const float qsq = warp_sum_f32(qv * qv);
        const float ksq = warp_sum_f32(kv * kv);
        if (lane == 0u) {
            sm.red_q[r][gw] = qsq;
            sm.red_k[r][gw] = ksq;
        }

        const float fb      = __bfloat162float(io.fb_raw[ro]) + dtb;
        const float dec_log = (1.0f / (1.0f + expf(-(fb * a_exp)))) * KIMI_GATE_LB;
        const float dec_out = expf(dec_log);
        sm.q[r][c]   = qv;
        sm.k[r][c]   = kv;
        sm.dec[r][c] = dec_out;
        if (c >= v0 && c < v0 + vw) sm.v[r][c - v0] = vv;
        float rate = 0.0f;
        if (c == 0u) {
            rate = 1.0f / (1.0f + expf(-__bfloat162float(io.b_raw[uint64_t(r) * KIMI_HEADS_TP6 + h])));
            sm.rate[r] = rate;
        }
        if (io.tree_log && lead) {
            float* lp = io.tree_log + (uint64_t(r) * KIMI_HEADS_TP6 + h) * KIMI_KDA_LOG_STRIDE;
            lp[128u + c] = vv;
            lp[256u + c] = dec_out;
            if (c == 0u) lp[384u] = rate;
        }
    }
    __syncthreads();

    for (uint32_t r = warp; r < M; r += 8u) {
        float tq = (lane < 4u) ? sm.red_q[r][lane] : 0.0f;
        float tk = (lane < 4u) ? sm.red_k[r][lane] : 0.0f;
        tq = warp_sum_f32(tq);
        tk = warp_sum_f32(tk);
        if (lane == 0u) {
            sm.q_inv[r] = rsqrtf(tq * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f));
            sm.k_inv[r] = rsqrtf(tk * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f)) * INV_SQRT128;
        }
    }
    __syncthreads();

    for (uint32_t r = gid; r < M; r += 2u) {
        const float q_out = sm.q[r][c] * sm.q_inv[r] * (1.0f / 128.0f);
        const float k_out = sm.k[r][c] * sm.k_inv[r];
        sm.q[r][c] = q_out;
        sm.k[r][c] = k_out;
        if (io.tree_log && lead) {
            io.tree_log[(uint64_t(r) * KIMI_HEADS_TP6 + h) * KIMI_KDA_LOG_STRIDE + c] = k_out;
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------
// Phase 2 (256 threads): Split-Chain state stepping (ONE 32-float column s[32] per thread).
// Group 0 (warps 0..3) owns cols v0 + 0..31; Group 1 (warps 4..7, lanes 0..15) owns v0 + 32..47.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void dfs_opt_load_root(float (&s)[32], const float* __restrict__ s_root,
                                                  uint32_t kbase, uint32_t vcol, bool active) {
    if (!active) return;
    const float* p = s_root + kbase * KIMI_HEAD_DIM + vcol;
#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) {
        s[i] = p[i * KIMI_HEAD_DIM];
    }
}

__device__ __forceinline__ void dfs_opt_save(float* __restrict__ ck, const float (&s)[32],
                                             uint32_t gid, uint32_t gw, uint32_t lane, bool active) {
    if (!active) return;
    if (gid == 0u) {
        const uint32_t off = gw * 32u + lane;
#pragma unroll
        for (uint32_t i = 0u; i < 32u; i++) {
            ck[i * KIMI_HEAD_DIM + off] = s[i];
        }
    } else {
        float* ck_b = ck + 32u * KIMI_HEAD_DIM;
#pragma unroll
        for (uint32_t i = 0u; i < 32u; i++) {
            ck_b[(i * 4u + gw) * 16u + lane] = s[i];
        }
    }
}

__device__ __forceinline__ void dfs_opt_restore(const float* __restrict__ ck, float (&s)[32],
                                                uint32_t gid, uint32_t gw, uint32_t lane, bool active) {
    if (!active) return;
    if (gid == 0u) {
        const uint32_t off = gw * 32u + lane;
#pragma unroll
        for (uint32_t i = 0u; i < 32u; i++) {
            s[i] = ck[i * KIMI_HEAD_DIM + off];
        }
    } else {
        const float* ck_b = ck + 32u * KIMI_HEAD_DIM;
#pragma unroll
        for (uint32_t i = 0u; i < 32u; i++) {
            s[i] = ck_b[(i * 4u + gw) * 16u + lane];
        }
    }
}

// Unified single-body step for DFS_OP_EMIT / DFS_OP_LEAF / DFS_OP_STEP.
// Uses float4 LDS.128 broadcasts for sm.dec/k/q and double-buffered sm.part/sm.y (no trailing barrier).
__device__ __forceinline__ void dfs_opt_step(DfsOptShared& sm, uint32_t node, uint32_t kind, uint32_t buf,
                                             float (&s)[32], uint32_t gw, uint32_t col_local,
                                             bool active, float* y_row) {
    const uint32_t kbase = gw * 32u;
    const bool is_leaf = (kind == DFS_OP_LEAF);
    const bool do_emit = (kind != DFS_OP_STEP);
    const float4* dec4 = reinterpret_cast<const float4*>(&sm.dec[node][kbase]);
    const float4* k4   = reinterpret_cast<const float4*>(&sm.k[node][kbase]);

    if (active) {
        float pa = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; j++) {
            const float4 dv = dec4[j];
            const float4 kv = k4[j];
            const float d0 = s[j * 4u + 0u] * dv.x;
            const float d1 = s[j * 4u + 1u] * dv.y;
            const float d2 = s[j * 4u + 2u] * dv.z;
            const float d3 = s[j * 4u + 3u] * dv.w;
            if (!is_leaf) {
                s[j * 4u + 0u] = d0;
                s[j * 4u + 1u] = d1;
                s[j * 4u + 2u] = d2;
                s[j * 4u + 3u] = d3;
            }
            pa = fmaf(kv.x, d0, pa);
            pa = fmaf(kv.y, d1, pa);
            pa = fmaf(kv.z, d2, pa);
            pa = fmaf(kv.w, d3, pa);
        }
        sm.part[buf][gw][col_local] = pa;
    }
    __syncthreads();

    float dv = 0.0f;
    if (active) {
        const float pred = sm.part[buf][0][col_local] + sm.part[buf][1][col_local] +
                           sm.part[buf][2][col_local] + sm.part[buf][3][col_local];
        dv = (sm.v[node][col_local] - pred) * sm.rate[node];
    }

    if (!do_emit) {
        if (active) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; j++) {
                const float4 kv = k4[j];
                s[j * 4u + 0u] = fmaf(kv.x, dv, s[j * 4u + 0u]);
                s[j * 4u + 1u] = fmaf(kv.y, dv, s[j * 4u + 1u]);
                s[j * 4u + 2u] = fmaf(kv.z, dv, s[j * 4u + 2u]);
                s[j * 4u + 3u] = fmaf(kv.w, dv, s[j * 4u + 3u]);
            }
        }
        return;
    }

    if (active) {
        const float4* q4 = reinterpret_cast<const float4*>(&sm.q[node][kbase]);
        float ya = 0.0f;
        if (is_leaf) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; j++) {
                const float4 dv4 = dec4[j];
                const float4 kv  = k4[j];
                const float4 qv  = q4[j];
                const float n0 = fmaf(kv.x, dv, s[j * 4u + 0u] * dv4.x);
                const float n1 = fmaf(kv.y, dv, s[j * 4u + 1u] * dv4.y);
                const float n2 = fmaf(kv.z, dv, s[j * 4u + 2u] * dv4.z);
                const float n3 = fmaf(kv.w, dv, s[j * 4u + 3u] * dv4.w);
                ya = fmaf(qv.x, n0, ya);
                ya = fmaf(qv.y, n1, ya);
                ya = fmaf(qv.z, n2, ya);
                ya = fmaf(qv.w, n3, ya);
            }
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; j++) {
                const float4 kv = k4[j];
                const float4 qv = q4[j];
                const float n0 = fmaf(kv.x, dv, s[j * 4u + 0u]);
                const float n1 = fmaf(kv.y, dv, s[j * 4u + 1u]);
                const float n2 = fmaf(kv.z, dv, s[j * 4u + 2u]);
                const float n3 = fmaf(kv.w, dv, s[j * 4u + 3u]);
                s[j * 4u + 0u] = n0;
                s[j * 4u + 1u] = n1;
                s[j * 4u + 2u] = n2;
                s[j * 4u + 3u] = n3;
                ya = fmaf(qv.x, n0, ya);
                ya = fmaf(qv.y, n1, ya);
                ya = fmaf(qv.z, n2, ya);
                ya = fmaf(qv.w, n3, ya);
            }
        }
        sm.y[buf][gw][col_local] = ya;
    }
    __syncthreads();

    if (gw == 0u && active) {
        y_row[col_local] = sm.y[buf][0][col_local] + sm.y[buf][1][col_local] +
                           sm.y[buf][2][col_local] + sm.y[buf][3][col_local];
    }
}

__device__ __forceinline__ void dfs_opt_run(DfsOptShared& sm, float* ck_base, const float* s_root,
                                            float* y_f32, uint32_t h, uint32_t v0, uint32_t vw) {
    const uint32_t tid       = threadIdx.x;
    const uint32_t gid       = tid >> 7u;
    const uint32_t gw        = (tid >> 5u) & 3u;
    const uint32_t lane      = tid & 31u;
    const uint32_t kbase     = gw * 32u;
    const uint32_t col_local = gid * 32u + lane;
    const bool     active    = (col_local < vw);
    const uint32_t vcol      = v0 + col_local;

    float s[32];
    dfs_opt_load_root(s, s_root, kbase, vcol, active);

    const uint32_t n = sm.n_ops;
    uint32_t step_idx = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t op   = sm.ops[i];
        const uint32_t kind = op >> 4u;
        const uint32_t x    = op & 15u;
        if (kind <= DFS_OP_LEAF) {
            float* y_row = y_f32 + uint64_t(x) * KIMI_KDA_OUT_TP6 + h * KIMI_HEAD_DIM + v0;
            dfs_opt_step(sm, x, kind, step_idx & 1u, s, gw, col_local, active, y_row);
            step_idx++;
        } else if (kind == DFS_OP_SAVE) {
            dfs_opt_save(ck_base + x * DFS_SLOT_FLOATS, s, gid, gw, lane, active);
        } else if (kind == DFS_OP_RESTORE) {
            dfs_opt_restore(ck_base + x * DFS_SLOT_FLOATS, s, gid, gw, lane, active);
        } else {
            dfs_opt_load_root(s, s_root, kbase, vcol, active);
        }
    }
}

// Full 256-thread forward for one (value slice, head) CTA on grid (3, 16[, num_seqs]).
// Requires 1 <= M <= KIMI_MAX_DECODE_M and blockDim.x == 256.
template <uint32_t Sched>
__device__ __forceinline__ void tree_dfs_opt_forward_with(DfsOptShared& sm, float* ck_base, uint32_t nslots,
                                                          const KdaTreeIo& io, uint32_t M,
                                                          uint32_t vs, uint32_t h) {
    const uint32_t tid = threadIdx.x;
    const uint32_t v0  = vs * DFS_OPT_VW0;
    const uint32_t vw  = (vs < 2u) ? DFS_OPT_VW0 : 32u;
    if (tid < M) {
        const int32_t p = io.parents ? io.parents[tid] : (int32_t(tid) - 1);
        sm.par[tid] = (p >= 0 && p < int32_t(tid)) ? p : -1;
    }
    __syncthreads();
    if constexpr (Sched == DFS_SCHED_BUILD) {
        if (tid == 0u) dfs_build_schedule(sm, M, nslots);
    } else if constexpr (Sched == DFS_SCHED_LINEAR) {
        if (tid < 32u) {
            if (dfs_is_chain(sm, M)) dfs_emit_chain(sm, M);
            else if (tid == 0u) dfs_build_schedule(sm, M, nslots);
        }
    } else {
        if (tid < 32u) dfs_schedule_checked(sm, M, nslots);
    }
    dfs_opt_prepare_nodes(sm, io, M, h, v0, vw, vs == 0u);
    dfs_opt_run(sm, ck_base, io.state + uint64_t(h) * 16384u, io.y_f32, h, v0, vw);
}

__device__ __forceinline__ void tree_dfs_opt_forward(DfsOptShared& sm, float* ck_base, uint32_t nslots,
                                                     const KdaTreeIo& io, uint32_t M,
                                                     uint32_t vs, uint32_t h) {
    tree_dfs_opt_forward_with<DFS_SCHED_DEFAULT>(sm, ck_base, nslots, io, M, vs, h);
}

// ---------------------------------------------------------------------------------------------
// Phase 3 (256 threads): 2-rows-in-parallel fused o_norm * sigmoid(g) -> BF16 + MXFP8.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void tree_dfs_opt_finish(DfsOptShared& sm, uint32_t* counter,
                                                    const float* y_f32, const KdaTreeOut& o,
                                                    uint32_t M, uint32_t h) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t prev = atomicInc(counter, DFS_VSLICES - 1u);
        sm.last = (prev == DFS_VSLICES - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (!sm.last) return;
    __threadfence();

    const uint32_t tid  = threadIdx.x;
    const uint32_t gid  = tid >> 7u;
    const uint32_t c    = tid & 127u;
    const uint32_t gw   = (tid >> 5u) & 3u;
    const uint32_t lane = tid & 31u;
    const float on_w    = __bfloat162float(o.o_norm[c]);

    for (uint32_t r0 = 0u, pair = 0u; r0 < M; r0 += 2u, pair++) {
        const uint32_t r = r0 + gid;
        const uint32_t b = pair & 1u;
        const uint64_t idx = uint64_t(r) * KIMI_KDA_OUT_TP6 + h * KIMI_HEAD_DIM + c;
        float y_val = 0.0f;
        if (r < M) {
            y_val = __ldcg(y_f32 + idx);
            const float ysq = warp_sum_f32(y_val * y_val);
            if (lane == 0u) sm.onorm_red[b][gid][gw] = ysq;
        }
        __syncthreads();
        if (gw == 0u && r < M) {
            float t = (lane < 4u) ? sm.onorm_red[b][gid][lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm.onorm_inv[b][gid] = rsqrtf(t * (1.0f / 128.0f) + KIMI_RMS_EPS);
        }
        __syncthreads();
        if (r < M) {
            const float g_sig   = 1.0f / (1.0f + expf(-__bfloat162float(o.g_raw[idx])));
            const float final_y = (y_val * sm.onorm_inv[b][gid] * on_w) * g_sig;
            o.out_bf16[idx] = __float2bfloat16_rn(final_y);
            if (o.out_fp8) {
                const float amax = warp_max_f32(fabsf(final_y));
                const uint32_t sb = act_scale_ue8m0(amax);
                o.out_fp8[idx] = quant_e4m3_byte(final_y, sb);
                if (lane == 0u && o.out_fp8_scales) {
                    o.out_fp8_scales[uint64_t(r) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + gw] =
                        static_cast<uint8_t>(sb);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Exact double-buffered commit-log step helper (128 threads, full register unroll + float4 LDS.128).
// Cuts barriers per accepted token from 3 -> 2 and eliminates local-memory spill risk.
// ---------------------------------------------------------------------------------------------
struct alignas(128) KdaCommitOptShared {
    float k[2][KIMI_HEAD_DIM];
    float v[2][KIMI_HEAD_DIM];
    float dec[2][KIMI_HEAD_DIM];
    float part[2][4][33];
};

__device__ __forceinline__ void kda_commit_opt_step(KdaCommitOptShared& sm, uint32_t buf,
                                                    const float* __restrict__ lp,
                                                    float (&s_cur)[32],
                                                    uint32_t tid, uint32_t warp, uint32_t lane,
                                                    uint32_t vcol) {
    const uint32_t kbase = warp * 32u;
    sm.k[buf][tid]   = lp[tid];
    sm.v[buf][tid]   = lp[128u + tid];
    sm.dec[buf][tid] = lp[256u + tid];
    const float rate = lp[384u];
    __syncthreads();

    const float4* dec4 = reinterpret_cast<const float4*>(&sm.dec[buf][kbase]);
    const float4* k4   = reinterpret_cast<const float4*>(&sm.k[buf][kbase]);
    float pred_part = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; j++) {
        const float4 dv = dec4[j];
        const float4 kv = k4[j];
        const float d0 = s_cur[j * 4u + 0u] * dv.x;
        const float d1 = s_cur[j * 4u + 1u] * dv.y;
        const float d2 = s_cur[j * 4u + 2u] * dv.z;
        const float d3 = s_cur[j * 4u + 3u] * dv.w;
        s_cur[j * 4u + 0u] = d0;
        s_cur[j * 4u + 1u] = d1;
        s_cur[j * 4u + 2u] = d2;
        s_cur[j * 4u + 3u] = d3;
        pred_part = fmaf(kv.x, d0, pred_part);
        pred_part = fmaf(kv.y, d1, pred_part);
        pred_part = fmaf(kv.z, d2, pred_part);
        pred_part = fmaf(kv.w, d3, pred_part);
    }
    sm.part[buf][warp][lane] = pred_part;
    __syncthreads();

    const float pred_v = sm.part[buf][0][lane] + sm.part[buf][1][lane] +
                         sm.part[buf][2][lane] + sm.part[buf][3][lane];
    const float delta_v = (sm.v[buf][vcol] - pred_v) * rate;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; j++) {
        const float4 kv = k4[j];
        s_cur[j * 4u + 0u] = fmaf(kv.x, delta_v, s_cur[j * 4u + 0u]);
        s_cur[j * 4u + 1u] = fmaf(kv.y, delta_v, s_cur[j * 4u + 1u]);
        s_cur[j * 4u + 2u] = fmaf(kv.z, delta_v, s_cur[j * 4u + 2u]);
        s_cur[j * 4u + 3u] = fmaf(kv.w, delta_v, s_cur[j * 4u + 3u]);
    }
}

}  // namespace kimi::kda_detail
