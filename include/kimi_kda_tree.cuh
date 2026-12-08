#pragma once
#include "kimi_kernels.cuh"
#include "kimi_ptx.cuh"

namespace kimi::kda_detail {

__device__ __forceinline__ float tree_silu(float x) { return x / (1.0f + expf(-x)); }

// One CTA owns 32 value columns of a single head throughout the tree.
template <unsigned Unroll = 4, bool Tiled = false>
__device__ __forceinline__ void tree_forward(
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
    const __nv_bfloat16* __restrict__ conv_hist_q,
    const __nv_bfloat16* __restrict__ conv_hist_k,
    const __nv_bfloat16* __restrict__ conv_hist_v,
    const float* __restrict__ kda_state,
    float* __restrict__ kda_tree_log,
    __nv_bfloat16* __restrict__ conv_tree_hist,
    float* __restrict__ kda_y_f32,
    const int32_t* parents, uint32_t M) {
    if (M == 0u) return;
    // Clamp to the SMEM tables and the 64-row compact history planes.
    if ((!Tiled || parents) && M > KIMI_MAX_DECODE_M) M = KIMI_MAX_DECODE_M;
    if (M > KIMI_MAX_VERIFY_ROWS) M = KIMI_MAX_VERIFY_ROWS;

    uint32_t vs    = blockIdx.x;   // 0..3 (32 v_cols per CTA)
    uint32_t h     = blockIdx.y;   // 0..15 head
    uint32_t tid   = threadIdx.x;  // 0..127
    uint32_t warp  = tid >> 5u;    // 0..3 (32 k_rows per warp)
    uint32_t lane  = tid & 31u;    // 0..31
    uint32_t ch    = h * KIMI_HEAD_DIM + tid;
    uint32_t vcol  = vs * 32u + lane;
    uint32_t kbase = warp * 32u;

    __shared__ float   sm_q[KIMI_MAX_DECODE_M][KIMI_HEAD_DIM];
    __shared__ float   sm_k[KIMI_MAX_DECODE_M][KIMI_HEAD_DIM];
    __shared__ float   sm_v[KIMI_MAX_DECODE_M][32];
    __shared__ float   sm_dec[KIMI_MAX_DECODE_M][KIMI_HEAD_DIM];
    __shared__ float   sm_sroot[KIMI_HEAD_DIM][32];  // 16 KB: single DRAM read of S_root across all leaf paths!
    __shared__ float   sm_rate[KIMI_MAX_DECODE_M];
    __shared__ float   sm_red[4];
    __shared__ float   sm_q_inv;
    __shared__ float   sm_k_inv;
    __shared__ float   sm_part[4][33];
    __shared__ float   sm_y[4][33];
    __shared__ uint8_t sm_paths[KIMI_MAX_DECODE_M][KIMI_MAX_DECODE_M];
    __shared__ uint8_t sm_plen[KIMI_MAX_DECODE_M];
    __shared__ uint8_t sm_emit_from[KIMI_MAX_DECODE_M];
    __shared__ uint32_t sm_npaths;

    float dtb   = dt_bias[ch];
    float a_exp = expf(a_log[h]);

    // Linear copies carry the same 32-column state across small SMEM tiles.
    for (uint32_t tile = 0u; tile < M; tile += Tiled ? KIMI_MAX_DECODE_M : M) {
        const uint32_t rows = Tiled ? min(M - tile, KIMI_MAX_DECODE_M) : M;
        // Compute the convolution, normalization, decay and beta for each node.
        for (uint32_t r = 0u; r < rows; r++) {
            const uint32_t row = tile + r;
            float hq[3], hk[3], hv[3];
            int32_t cur = parents ? parents[row] : (int32_t(row) - 1);
            int32_t upper = int32_t(row);
            int32_t hist_pos = 2;
#pragma unroll
            for (int32_t lag = 2; lag >= 0; lag--) {
                if (cur >= 0 && cur < upper) {
                    hq[lag] = __bfloat162float(q_raw[uint64_t(cur) * KIMI_KDA_OUT_TP6 + ch]);
                    hk[lag] = __bfloat162float(k_raw[uint64_t(cur) * KIMI_KDA_OUT_TP6 + ch]);
                    hv[lag] = __bfloat162float(v_raw[uint64_t(cur) * KIMI_KDA_OUT_TP6 + ch]);
                    upper = cur;
                    cur = parents ? parents[cur] : (cur - 1);
                } else {
                    hq[lag] = __bfloat162float(conv_hist_q[uint64_t(hist_pos) * KIMI_KDA_OUT_TP6 + ch]);
                    hk[lag] = __bfloat162float(conv_hist_k[uint64_t(hist_pos) * KIMI_KDA_OUT_TP6 + ch]);
                    hv[lag] = __bfloat162float(conv_hist_v[uint64_t(hist_pos) * KIMI_KDA_OUT_TP6 + ch]);
                    hist_pos--;
                }
            }
            float rq = __bfloat162float(q_raw[uint64_t(row) * KIMI_KDA_OUT_TP6 + ch]);
            float rk = __bfloat162float(k_raw[uint64_t(row) * KIMI_KDA_OUT_TP6 + ch]);
            float rv = __bfloat162float(v_raw[uint64_t(row) * KIMI_KDA_OUT_TP6 + ch]);

            if constexpr (Tiled) {
                if (vs == 0u) {
                    const uint32_t elem = row * KIMI_KDA_OUT_TP6 + ch;
                    constexpr uint32_t plane = KIMI_MAX_VERIFY_ROWS * KIMI_KDA_OUT_TP6;
                    conv_tree_hist[elem] = q_raw[elem];
                    conv_tree_hist[plane + elem] = k_raw[elem];
                    conv_tree_hist[2u * plane + elem] = v_raw[elem];
                }
            } else if (conv_tree_hist && vs == 0u) {
                __nv_bfloat16* ch_dst = conv_tree_hist + uint64_t(row) * (9ull * KIMI_KDA_OUT_TP6);
                ch_dst[0u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq[1]);
                ch_dst[1u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq[2]);
                ch_dst[2u * KIMI_KDA_OUT_TP6 + ch] = q_raw[uint64_t(row) * KIMI_KDA_OUT_TP6 + ch];
                ch_dst[3u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk[1]);
                ch_dst[4u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk[2]);
                ch_dst[5u * KIMI_KDA_OUT_TP6 + ch] = k_raw[uint64_t(row) * KIMI_KDA_OUT_TP6 + ch];
                ch_dst[6u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv[1]);
                ch_dst[7u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv[2]);
                ch_dst[8u * KIMI_KDA_OUT_TP6 + ch] = v_raw[uint64_t(row) * KIMI_KDA_OUT_TP6 + ch];
            }

            const uint64_t c4 = uint64_t(ch) * 4u;
            float qv = tree_silu(hq[0] * __bfloat162float(conv_q[c4 + 0u]) +
                                hq[1] * __bfloat162float(conv_q[c4 + 1u]) +
                                hq[2] * __bfloat162float(conv_q[c4 + 2u]) +
                                rq    * __bfloat162float(conv_q[c4 + 3u]));
            float kv = tree_silu(hk[0] * __bfloat162float(conv_k[c4 + 0u]) +
                                hk[1] * __bfloat162float(conv_k[c4 + 1u]) +
                                hk[2] * __bfloat162float(conv_k[c4 + 2u]) +
                                rk    * __bfloat162float(conv_k[c4 + 3u]));
            float vv = tree_silu(hv[0] * __bfloat162float(conv_v[c4 + 0u]) +
                                hv[1] * __bfloat162float(conv_v[c4 + 1u]) +
                                hv[2] * __bfloat162float(conv_v[c4 + 2u]) +
                                rv    * __bfloat162float(conv_v[c4 + 3u]));

            float qsq = warp_sum_f32(qv * qv);
            float ksq = warp_sum_f32(kv * kv);
            if (lane == 0u) sm_red[warp] = qsq;
            __syncthreads();
            if (warp == 0u) {
                float t = (lane < 4u) ? sm_red[lane] : 0.0f;
                t = warp_sum_f32(t);
                if (lane == 0u) sm_q_inv = rsqrtf(t * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f));
            }
            __syncthreads();
            float q_inv = sm_q_inv;

            if (lane == 0u) sm_red[warp] = ksq;
            __syncthreads();
            if (warp == 0u) {
                float t = (lane < 4u) ? sm_red[lane] : 0.0f;
                t = warp_sum_f32(t);
                if (lane == 0u) sm_k_inv = rsqrtf(t * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f)) * INV_SQRT128;
            }
            __syncthreads();
            float k_inv = sm_k_inv;

            float fb = __bfloat162float(fb_raw[uint64_t(row) * KIMI_KDA_OUT_TP6 + ch]) + dtb;
            float dec_log = (1.0f / (1.0f + expf(-(fb * a_exp)))) * KIMI_GATE_LB;
            float rate    = 1.0f / (1.0f + expf(-__bfloat162float(b_raw[uint64_t(row) * KIMI_HEADS_TP6 + h])));

            float q_out   = qv * q_inv * (1.0f / 128.0f);
            float k_out   = kv * k_inv;
            float dec_out = expf(dec_log);

            sm_q[r][tid]   = q_out;
            sm_k[r][tid]   = k_out;
            if (warp == vs) sm_v[r][lane] = vv;
            sm_dec[r][tid] = dec_out;
            if (tid == 0u) sm_rate[r] = rate;

            if (kda_tree_log && vs == 0u) {
                float* lp = kda_tree_log + (uint64_t(row) * KIMI_HEADS_TP6 + h) * KIMI_KDA_LOG_STRIDE;
                lp[tid]          = k_out;
                lp[128u + tid]   = vv;
                lp[256u + tid]   = dec_out;
                if (tid == 0u) lp[384u] = rate;
            }
            __syncthreads();
        }

        // Build root-to-leaf paths in SMEM (exact tree traversal, zero S writes!)
        if (tid == 0u) {
            uint32_t has_child = 0u;
            for (uint32_t r = 0u; r < rows; r++) {
                int32_t p = parents ? parents[r] : (int32_t(r) - 1);
                if (p >= 0 && uint32_t(p) < rows) has_child |= 1u << p;
            }
            uint32_t emitted = 0u;
            uint32_t np = 0u;
            for (uint32_t u = 0u; u < rows; u++) {
                if (has_child & (1u << u)) continue;
                uint32_t len = 0u;
                int32_t cur = int32_t(u);
                while (cur >= 0 && uint32_t(cur) < rows && len < KIMI_MAX_DECODE_M) {
                    sm_paths[np][KIMI_MAX_DECODE_M - 1u - len++] = static_cast<uint8_t>(cur);
                    cur = parents ? parents[cur] : (cur - 1);
                }
                uint32_t emit_from = len;
                for (uint32_t d = 0u; d < len; d++) {
                    uint8_t node = sm_paths[np][KIMI_MAX_DECODE_M - len + d];
                    sm_paths[np][d] = node;
                    if (emit_from == len && ((emitted & (1u << node)) == 0u)) {
                        emit_from = d;
                    }
                    emitted |= (1u << node);
                }
                sm_plen[np]      = static_cast<uint8_t>(len);
                sm_emit_from[np] = static_cast<uint8_t>(emit_from);
                np++;
            }
            sm_npaths = np;
        }
        __syncthreads();

        // Phase 2: Step in registers along each root-to-leaf path (1 DRAM read of S_root, 0 DRAM writes!)
        const float* s_root = kda_state + uint64_t(h) * 16384u;
        const uint32_t np = sm_npaths;
        for (uint32_t pi = 0u; pi < np; pi++) {
            float s_cur[32];
            if (pi == 0u && tile == 0u) {
#pragma unroll Unroll
                for (uint32_t i = 0u; i < 32u; i++) {
                    float sv = s_root[(kbase + i) * KIMI_HEAD_DIM + vcol];
                    s_cur[i] = sv;
                    if (np > 1u) sm_sroot[kbase + i][lane] = sv;
                }
            } else {
#pragma unroll Unroll
                for (uint32_t i = 0u; i < 32u; i++) {
                    s_cur[i] = sm_sroot[kbase + i][lane];
                }
            }
            uint32_t len  = sm_plen[pi];
            uint32_t ef   = sm_emit_from[pi];
            for (uint32_t d = 0u; d < len; d++) {
                uint32_t node = sm_paths[pi][d];
                float rate = sm_rate[node];
                float pred_part = 0.0f;
#pragma unroll Unroll
                for (uint32_t i = 0u; i < 32u; i++) {
                    uint32_t kr = kbase + i;
                    float sd = s_cur[i] * sm_dec[node][kr];
                    s_cur[i] = sd;
                    pred_part = fmaf(sm_k[node][kr], sd, pred_part);
                }
                sm_part[warp][lane] = pred_part;
                __syncthreads();

                float pred_v  = sm_part[0][lane] + sm_part[1][lane] + sm_part[2][lane] + sm_part[3][lane];
                float delta_v = (sm_v[node][lane] - pred_v) * rate;

                if (d >= ef) {
                    float y_part = 0.0f;
#pragma unroll Unroll
                    for (uint32_t i = 0u; i < 32u; i++) {
                        uint32_t kr = kbase + i;
                        float s_new = fmaf(sm_k[node][kr], delta_v, s_cur[i]);
                        s_cur[i] = s_new;
                        y_part = fmaf(sm_q[node][kr], s_new, y_part);
                    }
                    sm_y[warp][lane] = y_part;
                    __syncthreads();
                    if (warp == 0u) {
                        float y_val = sm_y[0][lane] + sm_y[1][lane] + sm_y[2][lane] + sm_y[3][lane];
                        kda_y_f32[uint64_t(tile + node) * KIMI_KDA_OUT_TP6 + h * KIMI_HEAD_DIM + vcol] = y_val;
                    }
                } else {
#pragma unroll Unroll
                    for (uint32_t i = 0u; i < 32u; i++) {
                        uint32_t kr = kbase + i;
                        s_cur[i] = fmaf(sm_k[node][kr], delta_v, s_cur[i]);
                    }
                }
                __syncthreads();
            }
            if (Tiled && tile + rows < M) {
#pragma unroll
                for (uint32_t i = 0u; i < 32u; ++i) sm_sroot[kbase + i][lane] = s_cur[i];
                __syncthreads();
            }
        }
    }

}
}  // namespace kimi::kda_detail

#include "kimi_kda_tree_dfs.cuh"
