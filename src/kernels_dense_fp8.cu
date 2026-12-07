// kernels_dense_fp8.cu — Blackwell sm_121a L1 Tile-Packed MXFP8 Dense GEMV (M=1..16)
// with Column-Quarter (K_p=4) Epilogue-Direct RDMA Staging + Prefill MXFP8 GEMM.
//
// L1 Weight Layout (exact Pico layout — zero SMEM weight staging, 95-108% of 236 GB/s):
//   W_tiled[N/8][K/64][8 rows][64 bytes E4M3]   (512-byte warp tile)
//   S[N/32][K/32]                               (UE8M0 scale per 32-element block)
#include "kimi_kernels.cuh"
#include "kimi_ptx.cuh"

namespace kimi {

// ============================================================================
// 1. Standalone Act-Quant (BF16 -> MXFP8 E4M3 + UE8M0 scales)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void kimi_act_quant_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ xs,
    uint32_t explicit_m,
    uint32_t K,
    const KimiStepState* __restrict__ d_state)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    uint32_t kb_total = K >> 5u;
    uint32_t blk = blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.y;
    if (row >= M || blk >= kb_total) return;

    uint64_t idx = uint64_t(row) * K + blk * 32u + lane;
    float v = __bfloat162float(x[idx]);
    float amax = warp_max_f32(fabsf(v));
    uint32_t sb = act_scale_ue8m0(amax);
    xq[idx] = quant_e4m3_byte(v, sb);
    if (lane == 0u) xs[uint64_t(row) * kb_total + blk] = static_cast<uint8_t>(sb);
}

void launch_act_quant_bf16_to_mxfp8(
    const __nv_bfloat16* x,
    uint8_t* xq,
    uint8_t* xs,
    uint32_t M, uint32_t K,
    const KimiStepState* d_state,
    cudaStream_t stream)
{
    uint32_t grid_m = (M > 0u) ? M : KIMI_MAX_DECODE_M;
    uint32_t blocks_k = ((K >> 5u) + 7u) / 8u;
    dim3 grid(blocks_k, grid_m);
    kimi_act_quant_kernel<<<grid, 256, 0, stream>>>(x, xq, xs, M, K, d_state);
}

// ============================================================================
// 2. Blackwell sm_121a m16n8k32 MXFP8 Decode/Verify GEMV (M = 1..16 Single Pass!)
//    - Reads active_rows from d_state on device (ONE static CUDA graph for M=1..16!)
//    - Multi-segment dispatch (Q+K+V+G in 1 launch!)
//    - Optional K_p=4 Column-Quarter Epilogue-Direct RDMA staging + sys-scope doorbell!
// ============================================================================
struct SegPack {
    Fp8Seg s[8];
    uint32_t row0[9];
    uint32_t num;
};

template <int MT, int WN, int WK, int KU, int OCC>
__global__ __launch_bounds__(WN * WK * 32, OCC)
void kimi_mxfp8_gemv_q4_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    SegPack segs,
    uint32_t K,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    RdmaQuarterHook rdma)
{
    constexpr int ROWS_CTA = WN * 8 * MT;

    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;

    // Pad last dimension by +4 floats to eliminate 8-way SMEM bank conflicts.
    __shared__ float sm_red[WK][16][ROWS_CTA + 4];

    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g = lane >> 2u;   // 0..7
    uint32_t t = lane & 3u;    // 0..3
    uint32_t wi_n = warp % WN;
    uint32_t wi_k = warp / WN;

    uint32_t r_cta = blockIdx.x * ROWS_CTA;
    uint32_t si = 0u;
    while (si + 1u < segs.num && r_cta >= segs.row0[si + 1u]) si++;

    const uint8_t* W = segs.s[si].w;
    const uint8_t* S = segs.s[si].s;
    __nv_bfloat16* Y = segs.s[si].out;
    uint32_t N = segs.s[si].N;
    uint32_t n_cta = r_cta - segs.row0[si];
    if (n_cta >= N) return;

    uint32_t n0 = n_cta + wi_n * 8u * MT;
    uint32_t KB = K >> 5u;
    uint32_t P  = K >> 6u;
    uint32_t p0 = (P * wi_k) / WK;
    uint32_t p1 = (P * (wi_k + 1u)) / WK;

    uint64_t pol = l2_evict_first_policy();

    float c[MT][4];
    const uint8_t* wrow[MT];
    const uint8_t* srow[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
        c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;
        uint32_t nr = n0 + 8u * i;
        nr = (nr < N) ? nr : 0u;
        // L1 tile-packed: 512 B per (8 rows x 64 K), coalesced 16 B per lane
        wrow[i] = W + uint64_t(nr >> 3u) * (uint64_t(K) * 8u) + g * 64u + t * 16u;
        // OCP MXFP8 per-row scales: S[N][K/32]; lane group g owns output row nr + g
        srow[i] = S + uint64_t(min(nr + g, N - 1u)) * KB;
    }

    uint32_t off = 16u * (t & 1u) + 8u * (t >> 1u);
    bool live0 = (g < M);
    bool live1 = (g + 8u < M);
    bool odd   = (lane & 1u) != 0u;
    bool lo    = (t < 2u);

    const uint8_t* arow0 = xq + uint64_t(live0 ? g : 0u) * K + off;
    const uint8_t* arow1 = xq + uint64_t(live1 ? (g + 8u) : 0u) * K + off;
    const uint8_t* srowa = xs + uint64_t(odd ? (live1 ? g + 8u : 0u) : (live0 ? g : 0u)) * KB;
    bool slive = odd ? live1 : live0;

    uint4 ba[KU][MT], bb[KU][MT];
    auto load_w = [&](uint4 (&b)[KU][MT], uint32_t p) {
#pragma unroll
        for (int u = 0; u < KU; u++) {
            if (p + u < p1) {
#pragma unroll
                for (int i = 0; i < MT; i++) {
                    b[u][i] = ld_evict_v4(wrow[i] + uint64_t(p + u) * 512u, pol);
                }
            }
        }
    };

    auto compute = [&](const uint4 (&b)[KU][MT], uint32_t p) {
#pragma unroll
        for (int u = 0; u < KU; u++) {
            if (p + u >= p1) break;
            uint32_t kb0 = 2u * (p + u);
            uint32_t kb1 = kb0 + 1u;

            uint2 a0_0 = live0 ? __ldg(reinterpret_cast<const uint2*>(arow0 + kb0 * 32u)) : make_uint2(0u, 0u);
            uint2 a0_1 = live0 ? __ldg(reinterpret_cast<const uint2*>(arow0 + kb1 * 32u)) : make_uint2(0u, 0u);
            uint2 a1_0 = live1 ? __ldg(reinterpret_cast<const uint2*>(arow1 + kb0 * 32u)) : make_uint2(0u, 0u);
            uint2 a1_1 = live1 ? __ldg(reinterpret_cast<const uint2*>(arow1 + kb1 * 32u)) : make_uint2(0u, 0u);
            // kb0 is always even and KB = K/32 is always even for K >= 64, so uint16_t loads are aligned.
            uint32_t sfap = slive ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srowa + kb0))) : 0x7F7Fu;
            uint32_t sfa0 = sfap & 0xFFu;
            uint32_t sfa1 = sfap >> 8u;

#pragma unroll
            for (int i = 0; i < MT; i++) {
                uint32_t sfbp = uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srow[i] + kb0)));
                uint32_t sfb0 = sfbp & 0xFFu;
                uint32_t sfb1 = sfbp >> 8u;
                const uint4 w = b[u][i];
                uint32_t s0 = lo ? w.z : w.x;
                uint32_t s1 = lo ? w.w : w.y;
                uint32_t r0 = __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
                uint32_t r1 = __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
                mma_mxfp8_m16n8k32(c[i], a0_0.x, a1_0.x, a0_0.y, a1_0.y,
                                   lo ? w.x : r0, lo ? w.y : r1, sfa0, sfb0);
                mma_mxfp8_m16n8k32(c[i], a0_1.x, a1_1.x, a0_1.y, a1_1.y,
                                   lo ? r0 : w.z, lo ? r1 : w.w, sfa1, sfb1);
            }
        }
    };

    // Software-pipelined double-buffered K loop
    if (p0 < p1) {
        load_w(ba, p0);
        uint32_t p = p0;
        for (; p + KU < p1; p += 2u * KU) {
            load_w(bb, p + KU);
            compute(ba, p);
            if (p + 2u * KU < p1) load_w(ba, p + 2u * KU);
            compute(bb, p + KU);
        }
        if (p < p1) compute(ba, p);
    }

    // Store warp split-K partials to SMEM
    // m16n8k32 output C: d[0]=C[g][2t], d[1]=C[g][2t+1], d[2]=C[g+8][2t], d[3]=C[g+8][2t+1]
#pragma unroll
    for (int i = 0; i < MT; i++) {
        uint32_t col_base = wi_n * 8u * MT + i * 8u + 2u * t;
        if (live0) {
            sm_red[wi_k][g][col_base]           = c[i][0];
            sm_red[wi_k][g][col_base + 1u]      = c[i][1];
        }
        if (live1) {
            sm_red[wi_k][g + 8u][col_base]      = c[i][2];
            sm_red[wi_k][g + 8u][col_base + 1u] = c[i][3];
        }
    }
    __syncthreads();

    // Reduce across WK warps and write to Y (and optional direct RDMA quarter slot!)
    uint32_t total_out = M * ROWS_CTA;
    __nv_bfloat16* dst = (rdma.stage_buf != nullptr && segs.num == 1u) ? rdma.stage_buf : Y;
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        uint32_t r = idx / ROWS_CTA;
        uint32_t lc = idx - r * ROWS_CTA;
        uint32_t col = n_cta + lc;
        if (col < N) {
            float sum = sm_red[0][r][lc];
#pragma unroll
            for (int k = 1; k < WK; k++) sum += sm_red[k][r][lc];
            dst[uint64_t(r) * N + col] = __float2bfloat16_rn(sum);
        }
    }

    // Column-Quarter (K_p = 4) Epilogue-Direct RDMA Doorbell Hook!
    if (rdma.stage_buf != nullptr && segs.num == 1u) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            uint32_t q_cols = N / KIMI_RDMA_QUARTERS;
            uint32_t q = n_cta / q_cols;
            if (q < KIMI_RDMA_QUARTERS) {
                uint32_t ctas_per_q = (q_cols + ROWS_CTA - 1u) / ROWS_CTA;
                fence_sys();
                uint32_t done = atomicAdd(rdma.quarter_counters + q, 1u) + 1u;
                if (done == ctas_per_q) {
                    rdma.quarter_counters[q] = 0u;
                    if (rdma.proxy_doorbell) {
                        asm volatile("st.release.sys.global.u64 [%0], %1;"
                                     :: "l"(rdma.proxy_doorbell + q), "l"(uint64_t(rdma.seq))
                                     : "memory");
                    }
                }
            }
        }
    }
}

template <int MT, int WN, int WK, int KU, int OCC>
static inline void launch_mxfp8_gemv_chunk(
    const uint8_t* xq, const uint8_t* xs,
    const Fp8Seg* segs, uint32_t num_segs,
    uint32_t K, const KimiStepState* d_state, uint32_t explicit_m,
    const RdmaQuarterHook& rh, cudaStream_t stream)
{
    constexpr uint32_t ROWS_CTA = WN * 8 * MT;
    SegPack sp{};
    sp.num = num_segs;
    sp.row0[0] = 0u;
    for (uint32_t i = 0u; i < num_segs; i++) {
        sp.s[i] = segs[i];
        uint32_t next_r = sp.row0[i] + segs[i].N;
        if (i + 1u < num_segs) {
            next_r = ((next_r + ROWS_CTA - 1u) / ROWS_CTA) * ROWS_CTA;
        }
        sp.row0[i + 1u] = next_r;
    }
    uint32_t total_n = sp.row0[num_segs];
    if (total_n == 0u) return;
    uint32_t grid = (total_n + ROWS_CTA - 1u) / ROWS_CTA;
    kimi_mxfp8_gemv_q4_kernel<MT, WN, WK, KU, OCC><<<grid, WN * WK * 32, 0, stream>>>(
        xq, xs, sp, K, d_state, explicit_m, rh);
}

void launch_mxfp8_gemv_multi(
    const uint8_t* xq,
    const uint8_t* xs,
    const Fp8Seg* segs,
    uint32_t num_segs,
    uint32_t K,
    const KimiStepState* d_state,
    uint32_t explicit_m,
    const RdmaQuarterHook* rdma,
    cudaStream_t stream)
{
    if (!segs || num_segs == 0u || K < 64u) return;
    RdmaQuarterHook rh{};
    if (rdma) rh = *rdma;

    for (uint32_t off = 0u; off < num_segs; off += 8u) {
        uint32_t n = min(num_segs - off, 8u);
        uint32_t sum_n = 0u;
        for (uint32_t i = 0u; i < n; i++) sum_n += segs[off + i].N;
        if (sum_n == 0u) continue;

        // Dispatch by (K, total_N), preserving bit-exact 0-ULP reduction across shapes:
        //  - Small-K (K <= 128, e.g. w_fb K=128 P=2): <1,4,2,KU=1,occ=4> eliminates 50% idle warps (WK=2 bit-exact with WK=4; K=192 keeps WK=4!).
        //  - Small-N TP6 (N <= 1536, K >= 2048, e.g. w_down_proj/w_up_proj): <1,1,4,KU=2,occ=4> multiplies CTAs 4x (19->76, 38->152).
        //  - Standard/Large (w_qkvg, 6-seg KDA, mla_in, w_o, w_qb, lm_head): <1,2,4,KU=4,occ=2> hits 249-260 GB/s at 0 spills.
        if (K <= 128u) {
            launch_mxfp8_gemv_chunk<1, 4, 2, 1, 4>(xq, xs, segs + off, n, K, d_state, explicit_m, rh, stream);
        } else if (sum_n <= 1536u && K >= 2048u && !rh.stage_buf) {
            launch_mxfp8_gemv_chunk<1, 1, 4, 2, 4>(xq, xs, segs + off, n, K, d_state, explicit_m, rh, stream);
        } else {
            launch_mxfp8_gemv_chunk<1, 2, 4, 4, 2>(xq, xs, segs + off, n, K, d_state, explicit_m, rh, stream);
        }
    }
}

// ============================================================================
// 3. Blackwell sm_121a MXFP8 Prefill GEMM (M = 1024, 3072) — 128x128 CTA Tile!
//    8 warps = 256 threads arranged 2(M) x 4(N) -> each warp computes 64(4x16) x 32(4x8)
//    OR 4(M) x 2(N) -> each warp computes 32(2x16) x 64(8x8):
//    4x2 with 32x64 per warp: A reused 8x in registers, B reused 2x -> 2x arithmetic intensity!
//    Double-buffered A [2][128][64] (16 KB) + B [2][16][512] (16 KB) + scales (1 KB) = 33 KB!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void kimi_mxfp8_prefill_gemm_kernel(
    const uint8_t* __restrict__ xq,      // [M, K]
    const uint8_t* __restrict__ xs,      // [M, K/32]
    const uint8_t* __restrict__ w_tiled, // L1 tiled [N/8][K/64][8][64]
    const uint8_t* __restrict__ ws,      // [N][K/32]
    __nv_bfloat16* __restrict__ out,     // [M, N]
    uint32_t M, uint32_t N, uint32_t K)
{
    // CTA covers 128 rows (BM=128) x 128 cols (BN=128)
    // 8 warps arranged 4(M) x 2(N): each warp computes 32(2x16) rows x 64(8x8) cols
    // Keep B in two 32-col halves so register count stays <= 128 (0 spills, 2 CTAs/SM!)
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wy = warp >> 1u;   // 0..3 (M)
    uint32_t wx = warp & 1u;    // 0..1 (N)
    uint32_t g  = lane >> 2u;   // 0..7
    uint32_t t  = lane & 3u;    // 0..3
    bool odd = (lane & 1u) != 0u;
    bool lo  = (t < 2u);

    uint32_t m_cta = blockIdx.y * 128u;
    uint32_t n_cta = blockIdx.x * 128u;
    uint32_t m0 = m_cta + wy * 32u;
    uint32_t n0 = n_cta + wx * 64u;

    uint32_t KB = K >> 5u;
    uint32_t P  = K >> 6u;

    // 16 KB + 16 KB + 1 KB = 33 KB SMEM (fits 2 CTAs/SM on GB10 100 KB SMEM!)
    __shared__ alignas(16) uint8_t sm_a[2][128][64];
    __shared__ alignas(16) uint8_t sm_b[2][16][512];
    __shared__ uint8_t sm_sa[2][128][2];
    __shared__ uint8_t sm_sb[2][128][2];

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 8; ni++)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_stage = [&](uint32_t st, uint32_t p) {
        // A: 128 x 64 = 512 x 16B -> 2 loads/thread
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint32_t idx = threadIdx.x + c * 256u;
            uint32_t r = idx >> 2u;
            uint32_t seg = idx & 3u;
            uint32_t gr = m_cta + r;
            if (gr < M) {
                cp_async16(&sm_a[st][r][seg * 16u], xq + uint64_t(gr) * K + p * 64u + seg * 16u);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][seg * 16u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // B: 16 L1-tiles x 512B = 512 x 16B -> 2 loads/thread!
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint32_t idx = threadIdx.x + c * 256u;
            uint32_t tile8 = idx >> 5u;       // 0..15
            uint32_t off16 = (idx & 31u) * 16u;
            uint32_t gn = min(n_cta + tile8 * 8u, N - 8u);
            cp_async16(&sm_b[st][tile8][off16],
                       w_tiled + uint64_t(gn >> 3u) * (uint64_t(K) * 8u) + uint64_t(p) * 512u + off16);
        }
        // Scales: threads 0..127 load A scales, threads 128..255 load B scales
        if (threadIdx.x < 128u) {
            uint32_t gr = m_cta + threadIdx.x;
            sm_sa[st][threadIdx.x][0] = (gr < M) ? xs[uint64_t(gr) * KB + 2u * p] : 127u;
            sm_sa[st][threadIdx.x][1] = (gr < M) ? xs[uint64_t(gr) * KB + 2u * p + 1u] : 127u;
        } else {
            uint32_t ln = threadIdx.x - 128u;
            uint32_t gn = min(n_cta + ln, N - 1u);
            sm_sb[st][ln][0] = ws[uint64_t(gn) * KB + 2u * p];
            sm_sb[st][ln][1] = ws[uint64_t(gn) * KB + 2u * p + 1u];
        }
        cp_async_commit();
    };

    uint32_t off = 16u * (t & 1u) + 8u * (t >> 1u);
    load_stage(0u, 0u);

    for (uint32_t p = 0u; p < P; p++) {
        uint32_t cur = p & 1u;
        uint32_t nxt = cur ^ 1u;
        if (p + 1u < P) load_stage(nxt, p + 1u);

        if (p + 1u < P) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        // Load BOTH M-tiles of A once into registers (reused across all 8 N-tiles!)
        uint2 a0_0[2], a1_0[2], a0_1[2], a1_1[2];
        uint32_t sfa0[2], sfa1[2];
#pragma unroll
        for (int mi = 0; mi < 2; mi++) {
            uint32_t r0 = wy * 32u + mi * 16u + g;
            uint32_t r1 = r0 + 8u;
            a0_0[mi] = *reinterpret_cast<const uint2*>(&sm_a[cur][r0][off]);
            a1_0[mi] = *reinterpret_cast<const uint2*>(&sm_a[cur][r1][off]);
            a0_1[mi] = *reinterpret_cast<const uint2*>(&sm_a[cur][r0][32u + off]);
            a1_1[mi] = *reinterpret_cast<const uint2*>(&sm_a[cur][r1][32u + off]);
            uint32_t sr = odd ? r1 : r0;
            sfa0[mi] = uint32_t(sm_sa[cur][sr][0]);
            sfa1[mi] = uint32_t(sm_sa[cur][sr][1]);
        }

        // Stream 8 N-tiles from SMEM -> 16 m16n8k32 MMAs per K=64 step!
#pragma unroll
        for (int ni = 0; ni < 8; ni++) {
            uint32_t t8 = wx * 8u + ni;
            uint4 w = *reinterpret_cast<const uint4*>(&sm_b[cur][t8][g * 64u + t * 16u]);
            uint32_t sfb0 = uint32_t(sm_sb[cur][t8 * 8u + g][0]);
            uint32_t sfb1 = uint32_t(sm_sb[cur][t8 * 8u + g][1]);
            uint32_t s0 = lo ? w.z : w.x;
            uint32_t s1 = lo ? w.w : w.y;
            uint32_t x0 = __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
            uint32_t x1 = __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
            uint32_t b0_0 = lo ? w.x : x0, b1_0 = lo ? w.y : x1;
            uint32_t b0_1 = lo ? x0 : w.z, b1_1 = lo ? x1 : w.w;
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                mma_mxfp8_m16n8k32(acc[mi][ni], a0_0[mi].x, a1_0[mi].x, a0_0[mi].y, a1_0[mi].y,
                                   b0_0, b1_0, sfa0[mi], sfb0);
                mma_mxfp8_m16n8k32(acc[mi][ni], a0_1[mi].x, a1_1[mi].x, a0_1[mi].y, a1_1[mi].y,
                                   b0_1, b1_1, sfa1[mi], sfb1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        uint32_t gr0 = m0 + mi * 16u + g;
        uint32_t gr1 = gr0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 8; ni++) {
            uint32_t gc = n0 + ni * 8u + 2u * t;
            if (gc + 1u < N) {
                if (gr0 < M) {
                    *reinterpret_cast<uint32_t*>(out + uint64_t(gr0) * N + gc) =
                        f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (gr1 < M) {
                    *reinterpret_cast<uint32_t*>(out + uint64_t(gr1) * N + gc) =
                        f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
}

void launch_mxfp8_prefill_gemm(
    const uint8_t* xq,
    const uint8_t* xs,
    const uint8_t* w_tiled,
    const uint8_t* ws,
    __nv_bfloat16* out,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream)
{
    dim3 grid((N + 127u) / 128u, (M + 127u) / 128u);
    kimi_mxfp8_prefill_gemm_kernel<<<grid, 256, 0, stream>>>(xq, xs, w_tiled, ws, out, M, N, K);
}

}  // namespace kimi
