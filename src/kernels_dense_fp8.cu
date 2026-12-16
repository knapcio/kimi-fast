// kernels_dense_fp8.cu — Blackwell sm_121a L1 Tile-Packed MXFP8 Dense GEMV (M=1..16)
// with Column-Quarter (K_p=4) Epilogue-Direct RDMA Staging + Prefill MXFP8 GEMM.
//
// L1 Weight Layout (exact Pico layout — zero SMEM weight staging, 95-108% of 236 GB/s):
//   W_tiled[N/8][K/64][8 rows][64 bytes E4M3]   (512-byte warp tile)
//   S[N/32][K/32]                               (UE8M0 scale per 32-element block)
#include "kimi_kernels.cuh"
#include "kimi_ptx.cuh"
#include "kimi_turbo.cuh"
#include "../comm/comm_ptx_v5.cuh"
#include <algorithm>
#include <cstdio>
#include <type_traits>
#ifdef KIMI_HAS_PREFILL_V7
#include "../prefill/dense_mxfp8_v7.cuh"
#endif

namespace kimi {

namespace {

__device__ __forceinline__ uint2 ld_evict_v2(const void* p, uint64_t pol) {
    uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(pol));
#else
    v = *reinterpret_cast<const uint2*>(p);
#endif
    return v;
}

}  // namespace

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
    pdl_wait();
    pdl_launch_dependents();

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
    (void)launch_pdl_if(grid_m <= KIMI_MAX_DECODE_M, grid, dim3(256u), 0u, stream, kimi_act_quant_kernel,
                        x, xq, xs, M, K, d_state);
}

// ============================================================================
// 2. Blackwell sm_121a m16n8k32 MXFP8 Decode/Verify GEMV (M = 1..16 Single Pass!)
//    - Reads active_rows from d_state on device (ONE static CUDA graph for M=1..16!)
//    - Multi-segment dispatch (Q+K+V+G in 1 launch!)
//    - Optional K_p=4 Column-Quarter Epilogue-Direct RDMA staging + sys-scope doorbell!
// ============================================================================
struct Fp8SegF32 {
    const uint8_t* w;
    const uint8_t* s;
    float* out;
    uint32_t N;
};

template <typename Segment = Fp8Seg>
struct SegPack {
    Segment s[8];
    uint32_t row0[9];
    uint32_t num;
};

// TILES > 1 serves 17..64 explicit rows. Every CTA streams its weight tiles once and
// applies each one to all TILES 16-row activation tiles, so B=64 reads the weights once
// instead of four times. Per row the MMA sequence, K order and split-K reduction are the
// same as at TILES = 1, so every output is bit-identical to the 16-row path.
template <int MT, int WN, int WK, int KU, int OCC, bool V7_LAYOUT = false, int TILES = 1,
          typename Segment = Fp8Seg>
__global__ __launch_bounds__(WN * WK * 32, (TILES > 1 && OCC > 2) ? 2 : OCC)
void kimi_mxfp8_gemv_q4_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    SegPack<Segment> segs,
    uint32_t K,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    RdmaQuarterHook rdma)
{
    constexpr int ROWS_CTA = WN * 8 * MT;

    constexpr uint32_t MAX_ROWS = 16u * TILES;

    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;
    if (M > MAX_ROWS) M = MAX_ROWS;

    // Pad last dimension by +4 floats to eliminate 8-way SMEM bank conflicts.
    __shared__ float sm_red[WK][MAX_ROWS][ROWS_CTA + 4];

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
    auto* dst = segs.s[si].out;
    if constexpr (std::is_same_v<Segment, Fp8Seg>) {
        if (rdma.stage_buf != nullptr && segs.num == 1u) dst = rdma.stage_buf;
    }
    uint32_t N = segs.s[si].N;
    uint32_t n_cta = r_cta - segs.row0[si];
    if (n_cta >= N) return;

    uint32_t n0 = n_cta + wi_n * 8u * MT;
    uint32_t KB = K >> 5u;
    uint32_t P  = K >> 6u;
    uint32_t p0 = (P * wi_k) / WK;
    uint32_t p1 = (P * (wi_k + 1u)) / WK;

    uint64_t pol = l2_evict_first_policy();

    float c[TILES][MT][4];
    const uint8_t*  wrow[MT];
    const uint8_t*  srow[MT];
    const uint2*    wrow_v7[MT];
    const uint16_t* srow_v7[MT];
    size_t          wstride_v7[MT];
    size_t          sstride_v7[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
#pragma unroll
        for (int tt = 0; tt < TILES; tt++) c[tt][i][0] = c[tt][i][1] = c[tt][i][2] = c[tt][i][3] = 0.0f;
        uint32_t nr = n0 + 8u * i;
        nr = (nr < N) ? nr : 0u;
        if constexpr (V7_LAYOUT) {
            uint32_t n128      = nr >> 7u;
            uint32_t t8        = (nr >> 3u) & 15u;
            bool     is_tail   = (n128 >= (N >> 7u));
            uint32_t rem_t8    = is_tail ? ((N >> 3u) & 15u) : 16u;
            uint32_t rem_n     = is_tail ? (N & 127u) : 128u;
            wrow_v7[i]         = reinterpret_cast<const uint2*>(W)
                               + size_t(n128) * size_t(P) * 1024u + size_t(t8) * 64u + lane;
            wstride_v7[i]      = size_t(rem_t8) * 64u;
            srow_v7[i]         = reinterpret_cast<const uint16_t*>(S)
                               + size_t(n128) * size_t(P) * 128u + (t8 * 8u + g);
            sstride_v7[i]      = size_t(rem_n);
            wrow[i]            = nullptr;
            srow[i]            = nullptr;
        } else {
            // L1 tile-packed: 512 B per (8 rows x 64 K), coalesced 16 B per lane
            wrow[i]       = W + uint64_t(nr >> 3u) * (uint64_t(K) * 8u) + g * 64u + t * 16u;
            // OCP MXFP8 per-row scales: S[N][K/32]; lane group g owns output row nr + g
            srow[i]       = S + uint64_t(min(nr + g, N - 1u)) * KB;
            wrow_v7[i]    = nullptr;
            srow_v7[i]    = nullptr;
            wstride_v7[i] = 0u;
            sstride_v7[i] = 0u;
        }
    }

    (void)wrow;
    (void)srow;
    (void)wrow_v7;
    (void)srow_v7;
    (void)wstride_v7;
    (void)sstride_v7;

    uint32_t off = 16u * (t & 1u) + 8u * (t >> 1u);
    bool odd   = (lane & 1u) != 0u;

    // Activation tile tt covers rows 16*tt .. 16*tt+15. A row past M reads row 0
    // and its products are discarded, exactly as in the 16-row kernel.
    bool live0[TILES], live1[TILES], slive[TILES];
    const uint8_t* arow0[TILES];
    const uint8_t* arow1[TILES];
    const uint8_t* srowa[TILES];
#pragma unroll
    for (int tt = 0; tt < TILES; tt++) {
        const uint32_t r0 = 16u * tt + g;
        const uint32_t r1 = r0 + 8u;
        live0[tt] = (r0 < M);
        live1[tt] = (r1 < M);
        arow0[tt] = xq + uint64_t(live0[tt] ? r0 : 0u) * K + off;
        arow1[tt] = xq + uint64_t(live1[tt] ? r1 : 0u) * K + off;
        srowa[tt] = xs + uint64_t(odd ? (live1[tt] ? r1 : 0u) : (live0[tt] ? r0 : 0u)) * KB;
        slive[tt] = odd ? live1[tt] : live0[tt];
    }

    uint4 ba[KU][MT], bb[KU][MT];
    auto load_w = [&](uint4 (&b)[KU][MT], uint32_t p) {
#pragma unroll
        for (int u = 0; u < KU; u++) {
            if (p + u < p1) {
#pragma unroll
                for (int i = 0; i < MT; i++) {
                    if constexpr (V7_LAYOUT) {
                        const uint2* wp = wrow_v7[i] + size_t(p + u) * wstride_v7[i];
                        uint2 w0 = ld_evict_v2(wp, pol);
                        uint2 w1 = ld_evict_v2(wp + 32u, pol);
                        b[u][i]  = make_uint4(w0.x, w0.y, w1.x, w1.y);
                    } else {
                        b[u][i] = ld_evict_v4(wrow[i] + uint64_t(p + u) * 512u, pol);
                    }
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

            uint2 a0_0[TILES], a0_1[TILES], a1_0[TILES], a1_1[TILES];
            uint32_t sfa0[TILES], sfa1[TILES];
            auto load_a = [&](int tt) {
                a0_0[tt] = live0[tt] ? __ldg(reinterpret_cast<const uint2*>(arow0[tt] + kb0 * 32u)) : make_uint2(0u, 0u);
                a0_1[tt] = live0[tt] ? __ldg(reinterpret_cast<const uint2*>(arow0[tt] + kb1 * 32u)) : make_uint2(0u, 0u);
                a1_0[tt] = live1[tt] ? __ldg(reinterpret_cast<const uint2*>(arow1[tt] + kb0 * 32u)) : make_uint2(0u, 0u);
                a1_1[tt] = live1[tt] ? __ldg(reinterpret_cast<const uint2*>(arow1[tt] + kb1 * 32u)) : make_uint2(0u, 0u);
                // kb0 is always even and KB = K/32 is always even for K >= 64, so uint16_t loads are aligned.
                uint32_t sfap = slive[tt] ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srowa[tt] + kb0))) : 0x7F7Fu;
                sfa0[tt] = sfap & 0xFFu;
                sfa1[tt] = sfap >> 8u;
            };
            // 16 rows keep the original order (activations, then weights). Wide tiles load
            // each tile's activations next to its MMAs to bound register pressure.
            if constexpr (TILES == 1) load_a(0);

#pragma unroll
            for (int i = 0; i < MT; i++) {
                uint32_t sfbp = V7_LAYOUT
                    ? uint32_t(__ldg(srow_v7[i] + size_t(p + u) * sstride_v7[i]))
                    : uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srow[i] + kb0)));
                uint32_t sfb0 = sfbp & 0xFFu;
                uint32_t sfb1 = sfbp >> 8u;
                const uint4 w = b[u][i];
                // Weight operands for the two k32 halves, shared by every activation tile.
                uint32_t b00 = w.x, b01 = w.y, b10 = w.z, b11 = w.w;
                if constexpr (!V7_LAYOUT) {
                    const bool lo = (t < 2u);
                    uint32_t s0 = lo ? w.z : w.x;
                    uint32_t s1 = lo ? w.w : w.y;
                    uint32_t r0 = __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
                    uint32_t r1 = __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
                    b00 = lo ? w.x : r0;
                    b01 = lo ? w.y : r1;
                    b10 = lo ? r0 : w.z;
                    b11 = lo ? r1 : w.w;
                }
#pragma unroll
                for (int tt = 0; tt < TILES; tt++) {
                    if constexpr (TILES > 1) load_a(tt);
                    mma_mxfp8_m16n8k32(c[tt][i], a0_0[tt].x, a1_0[tt].x, a0_0[tt].y, a1_0[tt].y,
                                       b00, b01, sfa0[tt], sfb0);
                    mma_mxfp8_m16n8k32(c[tt][i], a0_1[tt].x, a1_1[tt].x, a0_1[tt].y, a1_1[tt].y,
                                       b10, b11, sfa1[tt], sfb1);
                }
            }
        }
    };

    // Software-pipelined double-buffered K loop (first weight tiles overlap predecessor before pdl_wait() when TILES == 1)
    if (p0 < p1) {
        load_w(ba, p0);
        if constexpr (TILES == 1) pdl_wait();
        uint32_t p = p0;
        for (; p + KU < p1; p += 2u * KU) {
            load_w(bb, p + KU);
            compute(ba, p);
            if (p + 2u * KU < p1) load_w(ba, p + 2u * KU);
            compute(bb, p + KU);
        }
        if (p < p1) compute(ba, p);
    } else {
        if constexpr (TILES == 1) pdl_wait();
    }

    // Store warp split-K partials to SMEM
    // m16n8k32 output C: d[0]=C[g][2t], d[1]=C[g][2t+1], d[2]=C[g+8][2t], d[3]=C[g+8][2t+1]
#pragma unroll
    for (int tt = 0; tt < TILES; tt++) {
#pragma unroll
        for (int i = 0; i < MT; i++) {
            uint32_t col_base = wi_n * 8u * MT + i * 8u + 2u * t;
            uint32_t r0 = 16u * tt + g;
            if (live0[tt]) {
                sm_red[wi_k][r0][col_base]           = c[tt][i][0];
                sm_red[wi_k][r0][col_base + 1u]      = c[tt][i][1];
            }
            if (live1[tt]) {
                sm_red[wi_k][r0 + 8u][col_base]      = c[tt][i][2];
                sm_red[wi_k][r0 + 8u][col_base + 1u] = c[tt][i][3];
            }
        }
    }
    __syncthreads();
    if constexpr (TILES == 1) pdl_launch_dependents();

    // Reduce across WK warps and write to Y (and optional direct RDMA quarter slot!)
    uint32_t total_out = M * ROWS_CTA;
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        uint32_t r = idx / ROWS_CTA;
        uint32_t lc = idx - r * ROWS_CTA;
        uint32_t col = n_cta + lc;
        if (col < N) {
            float sum = sm_red[0][r][lc];
#pragma unroll
            for (int k = 1; k < WK; k++) sum += sm_red[k][r][lc];
            if constexpr (std::is_same_v<Segment, Fp8Seg>) {
                dst[uint64_t(r) * N + col] = __float2bfloat16_rn(sum);
            } else {
                dst[uint64_t(r) * N + col] = sum;
            }
        }
    }

    // Column-Quarter (K_p = 4) Epilogue-Direct RDMA Doorbell Hook!
    if (std::is_same_v<Segment, Fp8Seg> && rdma.stage_buf != nullptr && segs.num == 1u) {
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

template <int MT, int WN, int WK, int KU, int OCC, bool V7_LAYOUT>
static inline void launch_mxfp8_gemv_chunk(
    const uint8_t* xq, const uint8_t* xs,
    const Fp8Seg* segs, uint32_t num_segs,
    uint32_t K, const KimiStepState* d_state, uint32_t explicit_m,
    const RdmaQuarterHook& rh, cudaStream_t stream)
{
    constexpr uint32_t ROWS_CTA = WN * 8 * MT;
    SegPack<> sp{};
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
    // 17..64 rows: one CTA per weight tile carries all rows, so weights are read once.
    // KU only sets the weight prefetch depth (K order is unchanged); 3-4 tiles use
    // KU <= 2 so the extra accumulators fit without spills.
    constexpr int KU_W = KU > 2 ? 2 : KU;
    const uint32_t tiles = d_state ? 1u : (explicit_m + KIMI_MAX_DECODE_M - 1u) / KIMI_MAX_DECODE_M;
    const RdmaQuarterHook empty_rh{};
    switch (tiles) {
    case 2u:
        kimi_mxfp8_gemv_q4_kernel<MT, WN, WK, KU, OCC, V7_LAYOUT, 2><<<grid, WN * WK * 32, 0, stream>>>(
            xq, xs, sp, K, nullptr, explicit_m, empty_rh);
        return;
    case 3u:
        kimi_mxfp8_gemv_q4_kernel<MT, WN, WK, KU_W, OCC, V7_LAYOUT, 3><<<grid, WN * WK * 32, 0, stream>>>(
            xq, xs, sp, K, nullptr, explicit_m, empty_rh);
        return;
    case 4u:
        kimi_mxfp8_gemv_q4_kernel<MT, WN, WK, KU_W, OCC, V7_LAYOUT, 4><<<grid, WN * WK * 32, 0, stream>>>(
            xq, xs, sp, K, nullptr, explicit_m, empty_rh);
        return;
    default:
        (void)launch_pdl(dim3(grid), dim3(WN * WK * 32), 0u, stream,
                         kimi_mxfp8_gemv_q4_kernel<MT, WN, WK, KU, OCC, V7_LAYOUT, 1>,
                         xq, xs, sp, K, d_state, explicit_m, rh);
        return;
    }
}

bool launch_mxfp8_gemv_multi(
    const uint8_t* xq,
    const uint8_t* xs,
    const Fp8Seg* segs,
    uint32_t num_segs,
    uint32_t K,
    const KimiStepState* d_state,
    uint32_t explicit_m,
    const RdmaQuarterHook* rdma,
    cudaStream_t stream,
    bool is_v7)
{
    auto fail_gemv = [](cudaError_t err) {
        if (auto fn = turbo_hooks().latch_error.load(std::memory_order_acquire)) fn(err);
        return false;
    };
    if (!xq || !xs || !segs || num_segs == 0u || K < 64u || (K & 63u) != 0u) {
        std::fprintf(stderr,
                     "[kimi_dense_fp8] launch_mxfp8_gemv_multi invalid args (num_segs=%u K=%u is_v7=%d)\n",
                     num_segs, K, int(is_v7));
        return fail_gemv(cudaErrorInvalidValue);
    }
    const uint32_t max_m = d_state || rdma ? KIMI_MAX_DECODE_M : KIMI_MAX_VERIFY_ROWS;
    if ((!d_state && (explicit_m == 0u || explicit_m > max_m)) ||
        (d_state && explicit_m > KIMI_MAX_DECODE_M)) {
        std::fprintf(stderr,
                     "[kimi_dense_fp8] launch_mxfp8_gemv_multi invalid M=%u (max=%u, d_state=%d)\n",
                     explicit_m, max_m, int(d_state != nullptr));
        return fail_gemv(cudaErrorInvalidValue);
    }
    const uintptr_t w_align_mask = is_v7 ? 7u : 15u;
    for (uint32_t i = 0u; i < num_segs; i++) {
        const Fp8Seg& sg = segs[i];
        const bool dst_ok = (sg.out != nullptr) || (rdma && rdma->stage_buf && num_segs == 1u);
        if (!sg.w || !sg.s || !dst_ok || sg.N == 0u || (sg.N & 7u) != 0u ||
            ((reinterpret_cast<uintptr_t>(sg.w) & w_align_mask) != 0u) ||
            ((reinterpret_cast<uintptr_t>(sg.s) & 1u) != 0u)) {
            std::fprintf(stderr,
                         "[kimi_dense_fp8] launch_mxfp8_gemv_multi invalid seg[%u] (N=%u K=%u is_v7=%d w=%p s=%p out=%p)\n",
                         i, sg.N, K, int(is_v7),
                         static_cast<const void*>(sg.w),
                         static_cast<const void*>(sg.s),
                         static_cast<const void*>(sg.out));
            return fail_gemv(cudaErrorInvalidValue);
        }
    }
    // Opt-in --turbo: segments registered as W4 / W6 weights run on the W4A8 / W6A8 kernels (no-op when turbo is
    // off). A failed W4/W6 dispatch is never reported as handled: the hook latches it and this call returns false.
    if (TurboSplitGemvFn split = turbo_hooks().split_gemv.load(std::memory_order_acquire); !is_v7 && split) {
        const TurboSplit r = split(xq, xs, segs, num_segs, K, d_state, explicit_m, rdma, stream);
        if (r != TurboSplit::kNotTurbo) return r == TurboSplit::kLaunched;
    }
    // Default-mode lossless Z2B: segments registered as Z2B blobs run on the bit-exact Z2B GEMV (no-op when no
    // tensor is Z2B-backed). A failed Z2B dispatch is latched by the hook and reported here as a failure.
    if (Z2bSplitGemvFn split = z2b_hooks().split_gemv.load(std::memory_order_acquire); !is_v7 && split) {
        const Z2bSplit r = split(xq, xs, segs, num_segs, K, d_state, explicit_m, rdma, stream);
        if (r != Z2bSplit::kNotZ2b) return r == Z2bSplit::kLaunched;
    }
    RdmaQuarterHook rh{};
    if (rdma) rh = *rdma;

    for (uint32_t off = 0u; off < num_segs; off += 8u) {
        uint32_t n = std::min(num_segs - off, 8u);
        uint32_t sum_n = 0u;
        for (uint32_t i = 0u; i < n; i++) sum_n += segs[off + i].N;
        if (sum_n == 0u) continue;

        // Dispatch by (K, total_N), preserving bit-exact 0-ULP reduction across shapes:
        //  - Small-K (K <= 128, e.g. w_fb K=128 P=2): <1,4,2,KU=1,occ=4> eliminates 50% idle warps (WK=2 bit-exact with WK=4; K=192 keeps WK=4!).
        //  - Small-N TP6 (N <= 1536, K >= 2048, e.g. w_down_proj/w_up_proj): <1,1,4,KU=2,occ=4> multiplies CTAs 4x (19->76, 38->152).
        //  - Standard/Large (w_qkvg, 6-seg KDA, mla_in, w_o, w_qb, lm_head): <1,2,4,KU=4,occ=2> hits 249-260 GB/s at 0 spills.
        if (K <= 128u) {
            if (is_v7) launch_mxfp8_gemv_chunk<1, 4, 2, 1, 4, true>(xq, xs, segs + off, n, K, d_state, explicit_m, rh, stream);
            else       launch_mxfp8_gemv_chunk<1, 4, 2, 1, 4, false>(xq, xs, segs + off, n, K, d_state, explicit_m, rh, stream);
        } else if (sum_n <= 1536u && K >= 2048u && !rh.stage_buf) {
            if (is_v7) launch_mxfp8_gemv_chunk<1, 1, 4, 2, 4, true>(xq, xs, segs + off, n, K, d_state, explicit_m, rh, stream);
            else       launch_mxfp8_gemv_chunk<1, 1, 4, 2, 4, false>(xq, xs, segs + off, n, K, d_state, explicit_m, rh, stream);
        } else {
            if (is_v7) launch_mxfp8_gemv_chunk<1, 2, 4, 4, 2, true>(xq, xs, segs + off, n, K, d_state, explicit_m, rh, stream);
            else       launch_mxfp8_gemv_chunk<1, 2, 4, 4, 2, false>(xq, xs, segs + off, n, K, d_state, explicit_m, rh, stream);
        }
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[kimi_dense_fp8] launch_mxfp8_gemv_multi CUDA launch failed: %s\n",
                         cudaGetErrorString(err));
            return fail_gemv(err);
        }
    }
    return true;
}

cudaError_t launch_mxfp8_gemv_root_fp32(
    const uint8_t* xq, const uint8_t* xs, const uint8_t* weight, const uint8_t* scales,
    uint32_t n, uint32_t k, float* out, cudaStream_t stream, uint32_t rows)
{
    if (!xq || !xs || !weight || !scales || !out || n == 0u || (n & 7u) ||
        k < 64u || (k & 63u) || rows == 0u || rows > KIMI_MAX_DECODE_M ||
        (reinterpret_cast<uintptr_t>(weight) & 15u) ||
        (reinterpret_cast<uintptr_t>(scales) & 1u)) {
        return cudaErrorInvalidValue;
    }
    SegPack<Fp8SegF32> segment{};
    segment.s[0] = {weight, scales, out, n};
    segment.row0[1] = n;
    segment.num = 1u;
    constexpr uint32_t cols_per_cta = 16u;
    return launch_pdl(dim3(1u + (n - 1u) / cols_per_cta), dim3(256u), 0u, stream,
        kimi_mxfp8_gemv_q4_kernel<1, 2, 4, 4, 2, false, 1, Fp8SegF32>,
        xq, xs, segment, k, nullptr, rows, RdmaQuarterHook{});
}

// ============================================================================
// 2b. Direct-to-decode_send MXFP8 Decode GEMV (16B uint4 stores over NVLink-C2C)
//     Race-free dynamic bank resolution + prior NIC DMA send-credit wait!
// ============================================================================
template <int MT, int WN, int WK, int KU, int OCC, bool V7_LAYOUT = false>
__global__ __launch_bounds__(WN * WK * 32, OCC)
void kimi_mxfp8_gemv_direct_stage_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    uint32_t N,
    uint32_t K,
    uint32_t out_row_stride_bf16,
    CommV5DevMem comm_mem,
    uint32_t comm_slot,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    constexpr int ROWS_CTA = WN * 8 * MT;

    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;
    if (M > KIMI_MAX_DECODE_M) M = KIMI_MAX_DECODE_M;

    uint32_t n_cta = blockIdx.x * ROWS_CTA;
    if (n_cta >= N) return;

    __shared__ alignas(16) float sm_red[WK][16][ROWS_CTA + 4];
    __shared__ __nv_bfloat16* sm_stage_dst;
    __shared__ uint32_t sm_stage_ok;

    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g    = lane >> 2u;
    uint32_t t    = lane & 3u;
    uint32_t wi_n = warp % WN;
    uint32_t wi_k = warp / WN;

    uint32_t n0 = n_cta + wi_n * 8u * MT;
    uint32_t KB = K >> 5u;
    uint32_t P  = K >> 6u;
    uint32_t p0 = (P * wi_k) / WK;
    uint32_t p1 = (P * (wi_k + 1u)) / WK;

    uint64_t pol = l2_evict_first_policy();

    float c[MT][4];
    const uint8_t*  wrow[MT];
    const uint8_t*  srow[MT];
    const uint2*    wrow_v7[MT];
    const uint16_t* srow_v7[MT];
    size_t          wstride_v7[MT];
    size_t          sstride_v7[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
        c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;
        uint32_t nr = n0 + 8u * i;
        nr = (nr < N) ? nr : 0u;
        if constexpr (V7_LAYOUT) {
            uint32_t n128      = nr >> 7u;
            uint32_t t8        = (nr >> 3u) & 15u;
            bool     is_tail   = (n128 >= (N >> 7u));
            uint32_t rem_t8    = is_tail ? ((N >> 3u) & 15u) : 16u;
            uint32_t rem_n     = is_tail ? (N & 127u) : 128u;
            wrow_v7[i]         = reinterpret_cast<const uint2*>(W)
                               + size_t(n128) * size_t(P) * 1024u + size_t(t8) * 64u + lane;
            wstride_v7[i]      = size_t(rem_t8) * 64u;
            srow_v7[i]         = reinterpret_cast<const uint16_t*>(S)
                               + size_t(n128) * size_t(P) * 128u + (t8 * 8u + g);
            sstride_v7[i]      = size_t(rem_n);
            wrow[i]            = nullptr;
            srow[i]            = nullptr;
        } else {
            wrow[i]       = W + uint64_t(nr >> 3u) * (uint64_t(K) * 8u) + g * 64u + t * 16u;
            srow[i]       = S + uint64_t(min(nr + g, N - 1u)) * KB;
            wrow_v7[i]    = nullptr;
            srow_v7[i]    = nullptr;
            wstride_v7[i] = 0u;
            sstride_v7[i] = 0u;
        }
    }

    (void)wrow;
    (void)srow;
    (void)wrow_v7;
    (void)srow_v7;
    (void)wstride_v7;
    (void)sstride_v7;

    uint32_t off = 16u * (t & 1u) + 8u * (t >> 1u);
    bool live0 = (g < M);
    bool live1 = (g + 8u < M);
    bool odd   = (lane & 1u) != 0u;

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
                    if constexpr (V7_LAYOUT) {
                        const uint2* wp = wrow_v7[i] + size_t(p + u) * wstride_v7[i];
                        uint2 w0 = ld_evict_v2(wp, pol);
                        uint2 w1 = ld_evict_v2(wp + 32u, pol);
                        b[u][i]  = make_uint4(w0.x, w0.y, w1.x, w1.y);
                    } else {
                        b[u][i] = ld_evict_v4(wrow[i] + uint64_t(p + u) * 512u, pol);
                    }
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
            uint32_t sfap = slive ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srowa + kb0))) : 0x7F7Fu;
            uint32_t sfa0 = sfap & 0xFFu;
            uint32_t sfa1 = sfap >> 8u;

#pragma unroll
            for (int i = 0; i < MT; i++) {
                uint32_t sfbp = V7_LAYOUT
                    ? uint32_t(__ldg(srow_v7[i] + size_t(p + u) * sstride_v7[i]))
                    : uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srow[i] + kb0)));
                uint32_t sfb0 = sfbp & 0xFFu;
                uint32_t sfb1 = sfbp >> 8u;
                const uint4 w = b[u][i];
                if constexpr (V7_LAYOUT) {
                    mma_mxfp8_m16n8k32(c[i], a0_0.x, a1_0.x, a0_0.y, a1_0.y,
                                       w.x, w.y, sfa0, sfb0);
                    mma_mxfp8_m16n8k32(c[i], a0_1.x, a1_1.x, a0_1.y, a1_1.y,
                                       w.z, w.w, sfa1, sfb1);
                } else {
                    const bool lo = (t < 2u);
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
        }
    };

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

    // Dynamic bank resolution + race-free prior NIC DMA send-credit check before writing decode_send
    if (threadIdx.x == 0u) {
        uint32_t ok = 1u;
        __nv_bfloat16* dst_p = nullptr;
        const bool span_bad = (out_row_stride_bf16 < N) ||
                              (out_row_stride_bf16 > (COMM_V5_DECODE_SLOT_BYTES / 2u)) ||
                              (2ull * (uint64_t(M - 1u) * uint64_t(out_row_stride_bf16) + uint64_t(N)) >
                               uint64_t(COMM_V5_DECODE_SLOT_BYTES));
        if (span_bad) {
            if (blockIdx.x == 0u) kimi_comm_v5::set_gpu_err(comm_mem, COMM_V5_ERR_GPU_OVERFLOW);
            ok = 0u;
        } else if (comm_slot >= COMM_V5_DECODE_SLOTS || kimi_comm_v5::check_fault_fast(comm_mem)) {
            ok = 0u;
        } else {
            const uint64_t next_seq  = *kimi_comm_v5::ptr_decode_slot_seq(comm_mem, comm_slot) + 1ull;
            const uint32_t gslot     = kimi_comm_v5::decode_gslot(comm_slot, next_seq);
            const uint32_t prev_flag = *kimi_comm_v5::ptr_slot_has_sent(comm_mem, gslot);
            if (prev_flag != 0u) {
                const uint64_t prev_seq = *kimi_comm_v5::ptr_slot_last_seq(comm_mem, gslot);
                const bool check_rail1  = (comm_mem.active_rails > 1u) &&
                                          (prev_flag != kimi_comm_v5::COMM_V5_SENT_RAIL0_ONLY);
                const uint64_t t0       = (comm_mem.timeout_ns != 0ull) ? kimi_comm_v5::globaltimer_ns() : 0ull;
                uint32_t spin           = 0u;
                for (;;) {
                    if (spin != 0u && (spin & 63u) == 0u && kimi_comm_v5::check_fault_fast(comm_mem)) {
                        ok = 0u;
                        break;
                    }
                    const bool r0_ok = (kimi_comm_v5::ld_vol_global_u64(&comm_mem.ctl->slot_send_done[0][gslot]) == prev_seq);
                    const bool r1_ok = (!check_rail1) ||
                                       (kimi_comm_v5::ld_vol_global_u64(&comm_mem.ctl->slot_send_done[1][gslot]) == prev_seq);
                    if (r0_ok && r1_ok) {
                        const bool a0_ok = (kimi_comm_v5::ld_acq_sys_u64(&comm_mem.ctl->slot_send_done[0][gslot]) == prev_seq);
                        const bool a1_ok = (!check_rail1) ||
                                           (kimi_comm_v5::ld_acq_sys_u64(&comm_mem.ctl->slot_send_done[1][gslot]) == prev_seq);
                        if (a0_ok && a1_ok) break;
                    }
                    if (++spin >= 256u) {
                        if (comm_mem.timeout_ns != 0ull && (kimi_comm_v5::globaltimer_ns() - t0) > comm_mem.timeout_ns) {
                            kimi_comm_v5::set_gpu_err(comm_mem, COMM_V5_ERR_GPU_TIMEOUT);
                            ok = 0u;
                            break;
                        }
                        kimi_comm_v5::sleep_adaptive(spin, 64u);
                    }
                }
            }
            if (ok != 0u) {
                dst_p = reinterpret_cast<__nv_bfloat16*>(
                    kimi_comm_v5::decode_send_ptr(comm_mem, comm_slot, next_seq));
            }
        }
        sm_stage_dst = dst_p;
        sm_stage_ok  = ok;
    }
    __syncthreads();
    if (sm_stage_ok == 0u) return;

    __nv_bfloat16* dst = sm_stage_dst;
    constexpr uint32_t V8_PER_ROW = ROWS_CTA >> 3u;
    const bool vec16_ok = (((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
                           ((out_row_stride_bf16 & 7u) == 0u) &&
                           ((n_cta & 7u) == 0u) &&
                           ((N & 7u) == 0u));
    if (vec16_ok) {
        const uint32_t total_v8 = M * V8_PER_ROW;
        for (uint32_t idx = threadIdx.x; idx < total_v8; idx += blockDim.x) {
            uint32_t r   = idx / V8_PER_ROW;
            uint32_t g8  = idx - r * V8_PER_ROW;
            uint32_t lc  = g8 * 8u;
            uint32_t col = n_cta + lc;
            if (col + 7u < N) {
                float4 s0 = *reinterpret_cast<const float4*>(&sm_red[0][r][lc]);
                float4 s1 = *reinterpret_cast<const float4*>(&sm_red[0][r][lc + 4u]);
#pragma unroll
                for (int k = 1; k < WK; k++) {
                    float4 a0 = *reinterpret_cast<const float4*>(&sm_red[k][r][lc]);
                    float4 a1 = *reinterpret_cast<const float4*>(&sm_red[k][r][lc + 4u]);
                    s0.x += a0.x; s0.y += a0.y; s0.z += a0.z; s0.w += a0.w;
                    s1.x += a1.x; s1.y += a1.y; s1.z += a1.z; s1.w += a1.w;
                }
                uint4 out4;
                out4.x = f32x2_to_bf16x2(s0.x, s0.y);
                out4.y = f32x2_to_bf16x2(s0.z, s0.w);
                out4.z = f32x2_to_bf16x2(s1.x, s1.y);
                out4.w = f32x2_to_bf16x2(s1.z, s1.w);
                *reinterpret_cast<uint4*>(dst + uint64_t(r) * out_row_stride_bf16 + col) = out4;
            }
        }
    } else {
        uint32_t total_out = M * ROWS_CTA;
        for (uint32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
            uint32_t r   = idx / ROWS_CTA;
            uint32_t lc  = idx - r * ROWS_CTA;
            uint32_t col = n_cta + lc;
            if (col < N) {
                float sum = sm_red[0][r][lc];
#pragma unroll
                for (int k = 1; k < WK; k++) sum += sm_red[k][r][lc];
                dst[uint64_t(r) * out_row_stride_bf16 + col] = __float2bfloat16_rn(sum);
            }
        }
    }
}

void launch_mxfp8_gemv_direct_stage(
    const uint8_t* xq,
    const uint8_t* xs,
    const uint8_t* w_tiled,
    const uint8_t* ws,
    uint32_t N,
    uint32_t K,
    uint32_t out_row_stride_bf16,
    const ::CommV5DevMem* comm_mem,
    uint32_t comm_slot,
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream,
    bool is_v7)
{
    if (!xq || !xs || !w_tiled || !ws || !comm_mem || !comm_mem->ctl ||
        N == 0u || (N & 7u) != 0u || K < 64u || (K & 63u) != 0u ||
        (!d_state && (explicit_m == 0u || explicit_m > KIMI_MAX_DECODE_M)) ||
        (d_state && explicit_m > KIMI_MAX_DECODE_M) ||
        ((reinterpret_cast<uintptr_t>(w_tiled) & (is_v7 ? 7u : 15u)) != 0u) ||
        ((reinterpret_cast<uintptr_t>(ws) & 1u) != 0u)) {
        std::fprintf(stderr,
                     "[kimi_dense_fp8] launch_mxfp8_gemv_direct_stage invalid args (N=%u K=%u M=%u is_v7=%d)\n",
                     N, K, explicit_m, int(is_v7));
        if (comm_mem && comm_mem->ctl) {
            kimi_comm_v5::host_record_err(comm_mem, COMM_V5_ERR_INVALID_ARG);
        }
        return;
    }
    const uint64_t check_m = (explicit_m > 0u && explicit_m < KIMI_MAX_DECODE_M)
        ? uint64_t(explicit_m) : uint64_t(KIMI_MAX_DECODE_M);
    if (out_row_stride_bf16 < N ||
        out_row_stride_bf16 > (COMM_V5_DECODE_SLOT_BYTES / 2u) ||
        2ull * ((check_m - 1ull) * uint64_t(out_row_stride_bf16) + uint64_t(N)) >
            uint64_t(COMM_V5_DECODE_SLOT_BYTES)) {
        kimi_comm_v5::host_record_err(comm_mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    if (K <= 128u) {
        constexpr uint32_t ROWS_CTA = 4u * 8u * 1u;
        uint32_t grid = (N + ROWS_CTA - 1u) / ROWS_CTA;
        if (is_v7) {
            kimi_mxfp8_gemv_direct_stage_kernel<1, 4, 2, 1, 2, true><<<grid, 256, 0, stream>>>(
                xq, xs, w_tiled, ws, N, K, out_row_stride_bf16, *comm_mem, comm_slot, d_state, explicit_m);
        } else {
            kimi_mxfp8_gemv_direct_stage_kernel<1, 4, 2, 1, 2, false><<<grid, 256, 0, stream>>>(
                xq, xs, w_tiled, ws, N, K, out_row_stride_bf16, *comm_mem, comm_slot, d_state, explicit_m);
        }
    } else if (N <= 1536u && K >= 2048u) {
        constexpr uint32_t ROWS_CTA = 1u * 8u * 1u;
        uint32_t grid = (N + ROWS_CTA - 1u) / ROWS_CTA;
        if (is_v7) {
            kimi_mxfp8_gemv_direct_stage_kernel<1, 1, 4, 2, 4, true><<<grid, 128, 0, stream>>>(
                xq, xs, w_tiled, ws, N, K, out_row_stride_bf16, *comm_mem, comm_slot, d_state, explicit_m);
        } else {
            kimi_mxfp8_gemv_direct_stage_kernel<1, 1, 4, 2, 4, false><<<grid, 128, 0, stream>>>(
                xq, xs, w_tiled, ws, N, K, out_row_stride_bf16, *comm_mem, comm_slot, d_state, explicit_m);
        }
    } else {
        constexpr uint32_t ROWS_CTA = 2u * 8u * 1u;
        uint32_t grid = (N + ROWS_CTA - 1u) / ROWS_CTA;
        if (is_v7) {
            kimi_mxfp8_gemv_direct_stage_kernel<1, 2, 4, 4, 2, true><<<grid, 256, 0, stream>>>(
                xq, xs, w_tiled, ws, N, K, out_row_stride_bf16, *comm_mem, comm_slot, d_state, explicit_m);
        } else {
            kimi_mxfp8_gemv_direct_stage_kernel<1, 2, 4, 4, 2, false><<<grid, 256, 0, stream>>>(
                xq, xs, w_tiled, ws, N, K, out_row_stride_bf16, *comm_mem, comm_slot, d_state, explicit_m);
        }
    }
}

// ============================================================================
// 2c. Fused BF16->MXFP8 Prologue + K=128 MXFP8 GEMV (KDA w_fb, M=1..16, OCC=4)
//     +2,112 B SMEM (sm_xq[16][128] + sm_xs[16][4]), 0 B spills, 0-ULP bit-exact!
// ============================================================================
template <bool V7_LAYOUT = false>
__global__ __launch_bounds__(256, 4)
void kimi_mxfp8_gemv_bf16_in_k128_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    __nv_bfloat16* __restrict__ Y,
    uint32_t N,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    constexpr uint32_t K        = 128u;
    constexpr uint32_t KB       = 4u;
    constexpr uint32_t WN       = 4u;
    constexpr uint32_t WK       = 2u;
    constexpr uint32_t ROWS_CTA = WN * 8u;  // 32

    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;
    if (M > KIMI_MAX_DECODE_M) M = KIMI_MAX_DECODE_M;

    uint32_t n_cta = blockIdx.x * ROWS_CTA;
    if (n_cta >= N) return;

    __shared__ alignas(16) uint8_t sm_xq[16][128];         // 2,048 B
    __shared__ alignas(4)  uint8_t sm_xs[16][4];           // 64 B
    __shared__ alignas(16) float   sm_red[WK][16][ROWS_CTA + 4]; // 4,608 B

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;

    // Wait for upstream producer (kda_in_segs writing fa_out) before reading x_bf16!
    pdl_wait();
    // Prologue: quantize L2-hot x_bf16[0..M-1, 0..127] into SMEM (0-ULP identical to kimi_act_quant_kernel)
    const uint32_t total_blks = M * KB;
    for (uint32_t blk_id = warp; blk_id < total_blks; blk_id += 8u) {
        uint32_t r  = blk_id >> 2u;
        uint32_t kb = blk_id & 3u;
        uint32_t c  = kb * 32u + lane;
        float v     = __bfloat162float(x_bf16[uint64_t(r) * K + c]);
        float amax  = warp_max_f32(fabsf(v));
        uint32_t sb = act_scale_ue8m0(amax);
        sm_xq[r][c] = quant_e4m3_byte(v, sb);
        if (lane == 0u) sm_xs[r][kb] = static_cast<uint8_t>(sb);
    }
    __syncthreads();

    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;
    const uint32_t wi_n = warp % WN;
    const uint32_t wi_k = warp / WN;  // 0 or 1 -> p = wi_k (since P = K/64 = 2)

    const uint32_t n0  = n_cta + wi_n * 8u;
    const uint32_t nr  = (n0 < N) ? n0 : 0u;
    const uint64_t pol = l2_evict_first_policy();

    const uint32_t off = 16u * (t & 1u) + 8u * (t >> 1u);
    const bool live0   = (g < M);
    const bool live1   = (g + 8u < M);
    const bool odd     = (lane & 1u) != 0u;
    const bool slive   = odd ? live1 : live0;

    const uint32_t kb0 = 2u * wi_k;
    const uint32_t kb1 = kb0 + 1u;

    uint32_t sfbp = 0u;
    uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
    if constexpr (V7_LAYOUT) {
        const uint32_t n128    = nr >> 7u;
        const uint32_t t8      = (nr >> 3u) & 15u;
        const bool     is_tail = (n128 >= (N >> 7u));
        const uint32_t rem_t8  = is_tail ? ((N >> 3u) & 15u) : 16u;
        const uint32_t rem_n   = is_tail ? (N & 127u) : 128u;
        const uint2*   wp      = reinterpret_cast<const uint2*>(W)
                               + size_t(n128) * 2u * 1024u
                               + size_t(wi_k) * (size_t(rem_t8) * 64u)
                               + size_t(t8) * 64u + lane;
        const uint2 w0 = ld_evict_v2(wp, pol);
        const uint2 w1 = ld_evict_v2(wp + 32u, pol);
        b0_0 = w0.x; b1_0 = w0.y;
        b0_1 = w1.x; b1_1 = w1.y;
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(S)
                           + size_t(n128) * 2u * 128u
                           + size_t(wi_k) * size_t(rem_n)
                           + (t8 * 8u + g);
        sfbp = uint32_t(__ldg(sp));
    } else {
        const bool     lo   = (t < 2u);
        const uint8_t* wrow = W + uint64_t(nr >> 3u) * (uint64_t(K) * 8u) + g * 64u + t * 16u;
        const uint8_t* srow = S + uint64_t(min(nr + g, N - 1u)) * KB;
        const uint4 w       = ld_evict_v4(wrow + uint64_t(wi_k) * 512u, pol);
        sfbp                = uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srow + kb0)));
        const uint32_t s0   = lo ? w.z : w.x;
        const uint32_t s1   = lo ? w.w : w.y;
        const uint32_t r0   = __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
        const uint32_t r1   = __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
        b0_0 = lo ? w.x : r0; b1_0 = lo ? w.y : r1;
        b0_1 = lo ? r0 : w.z; b1_1 = lo ? r1 : w.w;
    }
    const uint32_t sfb0 = sfbp & 0xFFu;
    const uint32_t sfb1 = sfbp >> 8u;

    const uint32_t r0_idx = live0 ? g : 0u;
    const uint32_t r1_idx = live1 ? (g + 8u) : 0u;
    const uint32_t sr_idx = odd ? r1_idx : r0_idx;

    const uint2 a0_0 = live0 ? *reinterpret_cast<const uint2*>(&sm_xq[r0_idx][kb0 * 32u + off]) : make_uint2(0u, 0u);
    const uint2 a0_1 = live0 ? *reinterpret_cast<const uint2*>(&sm_xq[r0_idx][kb1 * 32u + off]) : make_uint2(0u, 0u);
    const uint2 a1_0 = live1 ? *reinterpret_cast<const uint2*>(&sm_xq[r1_idx][kb0 * 32u + off]) : make_uint2(0u, 0u);
    const uint2 a1_1 = live1 ? *reinterpret_cast<const uint2*>(&sm_xq[r1_idx][kb1 * 32u + off]) : make_uint2(0u, 0u);
    const uint32_t sfap = slive ? uint32_t(*reinterpret_cast<const uint16_t*>(&sm_xs[sr_idx][kb0])) : 0x7F7Fu;
    const uint32_t sfa0 = sfap & 0xFFu;
    const uint32_t sfa1 = sfap >> 8u;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_mxfp8_m16n8k32(c, a0_0.x, a1_0.x, a0_0.y, a1_0.y, b0_0, b1_0, sfa0, sfb0);
    mma_mxfp8_m16n8k32(c, a0_1.x, a1_1.x, a0_1.y, a1_1.y, b0_1, b1_1, sfa1, sfb1);

    const uint32_t col_base = wi_n * 8u + 2u * t;
    if (live0) {
        sm_red[wi_k][g][col_base]           = c[0];
        sm_red[wi_k][g][col_base + 1u]      = c[1];
    }
    if (live1) {
        sm_red[wi_k][g + 8u][col_base]      = c[2];
        sm_red[wi_k][g + 8u][col_base + 1u] = c[3];
    }
    __syncthreads();
    pdl_launch_dependents();

    const uint32_t total_out = M * ROWS_CTA;
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        uint32_t r   = idx / ROWS_CTA;
        uint32_t lc  = idx - r * ROWS_CTA;
        uint32_t col = n_cta + lc;
        if (col < N) {
            float sum = sm_red[0][r][lc] + sm_red[1][r][lc];
            Y[uint64_t(r) * N + col] = __float2bfloat16_rn(sum);
        }
    }
}

bool launch_mxfp8_gemv_bf16_in_k128(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_tiled,
    const uint8_t* ws,
    __nv_bfloat16* out,
    uint32_t N,
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream,
    bool is_v7)
{
    auto fail = [](cudaError_t err) {
        if (auto fn = turbo_hooks().latch_error.load(std::memory_order_acquire)) fn(err);
        return false;
    };
    if (!x_bf16 || !w_tiled || !ws || !out ||
        N == 0u || (N & 7u) != 0u ||
        (!d_state && (explicit_m == 0u || explicit_m > KIMI_MAX_DECODE_M)) ||
        (d_state && explicit_m > KIMI_MAX_DECODE_M) ||
        ((reinterpret_cast<uintptr_t>(w_tiled) & (is_v7 ? 7u : 15u)) != 0u) ||
        ((reinterpret_cast<uintptr_t>(ws) & 1u) != 0u)) {
        std::fprintf(stderr,
                     "[kimi_dense_fp8] launch_mxfp8_gemv_bf16_in_k128 invalid args (N=%u M=%u is_v7=%d)\n",
                     N, explicit_m, int(is_v7));
        return fail(cudaErrorInvalidValue);
    }
    constexpr uint32_t ROWS_CTA = 32u;
    uint32_t grid = (N + ROWS_CTA - 1u) / ROWS_CTA;
    cudaError_t err = is_v7
        ? launch_pdl(dim3(grid), dim3(256u), 0u, stream, kimi_mxfp8_gemv_bf16_in_k128_kernel<true>,
                     x_bf16, w_tiled, ws, out, N, d_state, explicit_m)
        : launch_pdl(dim3(grid), dim3(256u), 0u, stream, kimi_mxfp8_gemv_bf16_in_k128_kernel<false>,
                     x_bf16, w_tiled, ws, out, N, d_state, explicit_m);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[kimi_dense_fp8] launch_mxfp8_gemv_bf16_in_k128 launch failed: %s\n",
                     cudaGetErrorString(err));
        return fail(err);
    }
    return true;
}

// ============================================================================
// 3. Blackwell sm_121a MXFP8 Prefill GEMM (M = 1024, 3072) — 128x128 CTA Tile!
//    8 warps = 256 threads arranged 2(M) x 4(N) -> each warp computes 64(4x16) x 32(4x8)
//    OR 4(M) x 2(N) -> each warp computes 32(2x16) x 64(8x8):
//    4x2 with 32x64 per warp: A reused 8x in registers, B reused 2x -> 2x arithmetic intensity!
//    Double-buffered A [2][128][64] (16 KB) + B [2][16][512] (16 KB) + scales (1 KB) = 33 KB!
//    W4 = true (opt-in --turbo): B is W4 tiles [N/8][K/64][256 B] of E2M1 (include/kimi_turbo.cuh), staged in
//    the first 256 B of each B row; fragments come straight from SMEM without shuffles.
// ============================================================================
template <bool W4 = false>
__global__ __launch_bounds__(256, 2)
void kimi_mxfp8_prefill_gemm_kernel(
    const uint8_t* __restrict__ xq,      // [M, K]
    const uint8_t* __restrict__ xs,      // [M, K/32]
    const uint8_t* __restrict__ w_tiled, // L1 tiled [N/8][K/64][8][64] (W4: [N/8][K/64][256 B])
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
        if constexpr (W4) {
            // B: 16 W4 tiles x 256B = 256 x 16B -> 1 load/thread
            uint32_t tile8 = threadIdx.x >> 4u;
            uint32_t off16 = (threadIdx.x & 15u) * 16u;
            uint32_t gn = min(n_cta + tile8 * 8u, N - 8u);
            cp_async16(&sm_b[st][tile8][off16],
                       w_tiled + uint64_t(gn >> 3u) * (uint64_t(K) * 4u) + uint64_t(p) * 256u + off16);
        } else {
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
            uint32_t sfb0 = uint32_t(sm_sb[cur][t8 * 8u + g][0]);
            uint32_t sfb1 = uint32_t(sm_sb[cur][t8 * 8u + g][1]);
            if constexpr (W4) {
                const uint2 q = *reinterpret_cast<const uint2*>(&sm_b[cur][t8][g * 32u + t * 8u]);
                uint32_t b0_0, b1_0, b0_1, b1_1;
                w4_word_to_b(q.x, b0_0, b1_0);
                w4_word_to_b(q.y, b0_1, b1_1);
#pragma unroll
                for (int mi = 0; mi < 2; mi++) {
                    mma_a8w4_m16n8k32(acc[mi][ni], a0_0[mi].x, a1_0[mi].x, a0_0[mi].y, a1_0[mi].y,
                                      b0_0, b1_0, sfa0[mi], sfb0);
                    mma_a8w4_m16n8k32(acc[mi][ni], a0_1[mi].x, a1_1[mi].x, a0_1[mi].y, a1_1[mi].y,
                                      b0_1, b1_1, sfa1[mi], sfb1);
                }
                continue;
            }
            uint4 w = *reinterpret_cast<const uint4*>(&sm_b[cur][t8][g * 64u + t * 16u]);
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

bool launch_mxfp8_prefill_gemm(
    const uint8_t* xq,
    const uint8_t* xs,
    const uint8_t* w_tiled,
    const uint8_t* ws,
    __nv_bfloat16* out,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream,
    bool is_v7)
{
    if (!xq || !xs || !w_tiled || !ws || !out ||
        M == 0u || N == 0u || K == 0u ||
        (N & 7u) != 0u || (K & 63u) != 0u) {
        std::fprintf(stderr,
                     "[kimi_dense_fp8] launch_mxfp8_prefill_gemm invalid args (M=%u N=%u K=%u is_v7=%d)\n",
                     M, N, K, int(is_v7));
        return false;
    }
    // Opt-in --turbo (no-op when turbo is off): registered W4 weights run on the W4A8 variant of this GEMM;
    // registered W6 weights run on a GEMM that rebuilds the MXFP8 tiles in SMEM below 256 rows, otherwise they are
    // expanded exactly to an MXFP8 L1 copy in the stream's turbo scratch (the same materialize hook prefill_v7
    // uses) and then run on the MXFP8 GEMM below.
    if (TurboResolveFn resolve = turbo_hooks().resolve.load(std::memory_order_acquire); !is_v7 && resolve) {
        const uint8_t* tw = nullptr;
        const uint8_t* ts = nullptr;
        const int kind = resolve(w_tiled, ws, N, K, &tw, &ts);
        if (kind < 0) {
            std::fprintf(stderr, "[kimi_dense_fp8] launch_mxfp8_prefill_gemm misaligned turbo key (N=%u K=%u)\n", N, K);
            return false;
        }
        if (kind == kTurboKeyW4) return launch_w4a8_prefill_gemm(xq, xs, tw, ts, out, M, N, K, stream);
        if (kind == kTurboKeyW6) {
            // Below 256 rows a GEMM that rebuilds the MXFP8 tiles in its B producer (no expansion in DRAM).
            const L1GemmTarget tt{w_tiled, ws, out, N, N};
            if (const TurboSplit r = turbo_prefill_gemm(xq, xs, &tt, 1u, M, K, stream); r != TurboSplit::kNotTurbo) {
                if (r == TurboSplit::kLaunched) return true;
                std::fprintf(stderr, "[kimi_dense_fp8] launch_mxfp8_prefill_gemm W6 GEMM failed (M=%u N=%u K=%u)\n",
                             M, N, K);
                return false;
            }
            uint32_t rows = N;
            if (!turbo_materialize_l1(&w_tiled, &ws, &rows, 1u, K, stream)) {
                std::fprintf(stderr, "[kimi_dense_fp8] launch_mxfp8_prefill_gemm W6 -> MXFP8 expansion failed "
                             "(N=%u K=%u)\n", N, K);
                return false;
            }
        } else if (kind != 0) {
            std::fprintf(stderr, "[kimi_dense_fp8] launch_mxfp8_prefill_gemm unknown turbo key kind %d\n", kind);
            return false;
        }
    }
    // Default-mode Z2B: below 256 rows a GEMM that decodes the weights in its B producer; otherwise decode an exact
    // MXFP8 copy into the stream's scratch first (both no-ops for raw weights).
    if (!is_v7) {
        const L1GemmTarget zt{w_tiled, ws, out, N, N};
        if (const Z2bSplit z = z2b_prefill_gemm(xq, xs, &zt, 1u, M, K, stream); z != Z2bSplit::kNotZ2b) {
            if (z == Z2bSplit::kLaunched) return true;
            std::fprintf(stderr, "[kimi_dense_fp8] launch_mxfp8_prefill_gemm Z2B GEMM failed (M=%u N=%u K=%u)\n",
                         M, N, K);
            return false;
        }
    }
    if (!is_v7 && !z2b_materialize_l1(&w_tiled, &ws, &N, 1u, K, stream)) {
        std::fprintf(stderr, "[kimi_dense_fp8] launch_mxfp8_prefill_gemm Z2B decode failed (N=%u K=%u)\n", N, K);
        return false;
    }
    if (is_v7) {
#ifdef KIMI_HAS_PREFILL_V7
        if (((reinterpret_cast<uintptr_t>(w_tiled) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(ws) & 15u) != 0u)) {
            std::fprintf(stderr,
                         "[kimi_dense_fp8] launch_mxfp8_prefill_gemm unaligned v7 weight/scale ptr\n");
            return false;
        }
        kimi_v7::Mxfp8WeightV7 wv7{};
        wv7.N   = N;
        wv7.K   = K;
        wv7.d_w = const_cast<uint2*>(reinterpret_cast<const uint2*>(w_tiled));
        wv7.d_s = const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ws));
        return kimi_v7::launch_dense_mxfp8_prefill_v7(xq, xs, wv7, out, M, stream);
#else
        std::fprintf(stderr,
                     "[kimi_dense_fp8] launch_mxfp8_prefill_gemm rejected is_v7=true (built without KIMI_HAS_PREFILL_V7)\n");
        return false;
#endif
    }
    dim3 grid((N + 127u) / 128u, (M + 127u) / 128u);
    kimi_mxfp8_prefill_gemm_kernel<false><<<grid, 256, 0, stream>>>(xq, xs, w_tiled, ws, out, M, N, K);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_w4a8_prefill_gemm(
    const uint8_t* xq, const uint8_t* xs, const uint8_t* w4, const uint8_t* s4,
    __nv_bfloat16* out, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream)
{
    if (!xq || !xs || !w4 || !s4 || !out || M == 0u || N == 0u || K == 0u ||
        (N & 7u) != 0u || (K & 63u) != 0u || (reinterpret_cast<uintptr_t>(w4) & 15u) != 0u) {
        std::fprintf(stderr, "[kimi_dense_fp8] launch_w4a8_prefill_gemm invalid args (M=%u N=%u K=%u)\n", M, N, K);
        return false;
    }
    dim3 grid((N + 127u) / 128u, (M + 127u) / 128u);
    kimi_mxfp8_prefill_gemm_kernel<true><<<grid, 256, 0, stream>>>(xq, xs, w4, s4, out, M, N, K);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace kimi
