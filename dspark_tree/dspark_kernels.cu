// dspark_kernels.cu — Zero-spill Blackwell sm_121a CUDA kernels for GPU DSpark +
// Top-256 Shortlist Markov Head + Causal Sliding-Window GQA (1-pass & 2-pass Beam-Tree).
#include "dspark_kernels.cuh"
#include "d2_sibling.h"
#include "dspark_margin_math.cuh"
#include "../include/kimi_ptx.cuh"
#include "../include/kimi_turbo_w6a8.cuh"
#include <math.h>

extern "C" void dspark_tree_d2_build_config(uint32_t bits[4]) {
    kimi::dspark::d2_build_config(bits);
}

namespace kimi::dspark {

namespace {

__device__ __forceinline__ float block_sum_256(float v, float* sm_red) {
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

__device__ __forceinline__ void block_argmax_256(
    float val, uint32_t idx, float* sm_v, uint32_t* sm_i, float& out_v, uint32_t& out_i) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
    if (lane == 0u) {
        sm_v[warp] = val;
        sm_i[warp] = idx;
    }
    __syncthreads();
    if (warp == 0u) {
        float bv = (lane < 8u) ? sm_v[lane] : -1e38f;
        uint32_t bi = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            sm_v[0] = bv;
            sm_i[0] = bi;
        }
    }
    __syncthreads();
    float rv = sm_v[0];
    uint32_t ri = sm_i[0];
    __syncthreads();
    out_v = rv;
    out_i = ri;
}

// ============================================================================
// 1. Fused 5-Tap Gather + MXFP8 Act-Quant ([num_rows, 35840])
// ============================================================================
struct TapPtrs5 {
    const __nv_bfloat16* p[DSPARK_NUM_TAPS];
};

__global__ __launch_bounds__(256, 4)
void dspark_taps5_quant_kernel(
    TapPtrs5 taps,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    uint32_t num_rows,
    uint32_t tap_col_offset,
    uint32_t total_k)
{
    uint32_t row = blockIdx.y;
    uint32_t blk = blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t kb_total = total_k >> 5u;
    if (row >= num_rows || blk >= kb_total) return;

    uint32_t global_col = tap_col_offset + blk * 32u + lane;
    uint32_t tap_idx = global_col / DSPARK_HIDDEN;
    uint32_t tap_col = global_col - tap_idx * DSPARK_HIDDEN;
    const __nv_bfloat16* tp = nullptr;
    switch (tap_idx) {
        case 0u: tp = taps.p[0]; break;
        case 1u: tp = taps.p[1]; break;
        case 2u: tp = taps.p[2]; break;
        case 3u: tp = taps.p[3]; break;
        case 4u: tp = taps.p[4]; break;
        default: break;
    }
    float v = tp ? __bfloat162float(tp[uint64_t(row) * DSPARK_HIDDEN + tap_col]) : 0.0f;
    float amax = warp_max_f32(fabsf(v));
    uint32_t sb = act_scale_ue8m0(amax);
    out_q[uint64_t(row) * total_k + blk * 32u + lane] = quant_e4m3_byte(v, sb);
    if (lane == 0u) {
        out_s[uint64_t(row) * kb_total + blk] = static_cast<uint8_t>(sb);
    }
}

// ============================================================================
// 2. Standalone BF16 -> MXFP8 Act-Quant
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dspark_act_quant_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    uint32_t M,
    uint32_t K)
{
    uint32_t row = blockIdx.y;
    uint32_t blk = blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t kb_total = K >> 5u;
    if (row >= M || blk >= kb_total) return;

    uint64_t idx = uint64_t(row) * K + blk * 32u + lane;
    float v = __bfloat162float(x[idx]);
    float amax = warp_max_f32(fabsf(v));
    uint32_t sb = act_scale_ue8m0(amax);
    out_q[idx] = quant_e4m3_byte(v, sb);
    if (lane == 0u) out_s[uint64_t(row) * kb_total + blk] = static_cast<uint8_t>(sb);
}

// CUDA-Graph-safe single-tap BF16 -> MXFP8 act_quant reading runtime active_rows from d_state
// (incremental tap overlap inspired by kindlingai/tessera PR #2367 by mmastrac).
__global__ __launch_bounds__(256, 4)
void dspark_act_quant_state_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    const KimiStepState* __restrict__ d_state,
    uint32_t max_m,
    uint32_t K)
{
    uint32_t M = d_state ? d_state->active_rows : max_m;
    if (M > max_m) M = max_m;
    uint32_t row = blockIdx.y;
    uint32_t blk = blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t kb_total = K >> 5u;
    if (row >= M || blk >= kb_total) return;

    uint64_t idx = uint64_t(row) * K + blk * 32u + lane;
    float v = __bfloat162float(x[idx]);
    float amax = warp_max_f32(fabsf(v));
    uint32_t sb = act_scale_ue8m0(amax);
    out_q[idx] = quant_e4m3_byte(v, sb);
    if (lane == 0u) out_s[uint64_t(row) * kb_total + blk] = static_cast<uint8_t>(sb);
}

// ============================================================================
// 3. Token Embedding Gather [M] -> [M, 7168] BF16
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dspark_embed_gather_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const uint32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out_h,
    uint32_t M)
{
    uint32_t row = blockIdx.y;
    if (row >= M) return;
    uint32_t tok = token_ids[row];
    if (tok >= DSPARK_VOCAB) tok = 0u;
    uint32_t col = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (col < DSPARK_HIDDEN) {
        *reinterpret_cast<uint4*>(out_h + uint64_t(row) * DSPARK_HIDDEN + col) =
            *reinterpret_cast<const uint4*>(embed_table + uint64_t(tok) * DSPARK_HIDDEN + col);
    }
}

// ============================================================================
// 4. Fused RMSNorm (eps=1e-5) + Optional BF16 Store + Optional MXFP8 Quant
// ============================================================================
template<bool Projected = false>
__global__ __launch_bounds__(256, 4)
void dspark_rmsnorm_quant_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    uint32_t M,
    uint32_t D,
    const uint32_t* __restrict__ M_dev,
    const DSparkBatchTapRow* projected = nullptr)
{
    uint32_t M_eff = M_dev ? *M_dev : M;
    if (M_eff > M) M_eff = M;
    uint32_t row = blockIdx.x;
    if (row >= M_eff) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    __shared__ float sm_red[8];

    const __nv_bfloat16* xp = Projected ? projected[row].p[0] : x_in + uint64_t(row) * D;
    float sq = 0.0f;
    for (uint32_t c = tid * 2u; c < D; c += 512u) {
        __nv_bfloat162 h2 = *reinterpret_cast<const __nv_bfloat162*>(xp + c);
        float a = __bfloat162float(h2.x);
        float b = __bfloat162float(h2.y);
        sq = fmaf(a, a, sq);
        sq = fmaf(b, b, sq);
    }
    float total_sq = block_sum_256(sq, sm_red);
    float inv = rsqrtf(total_sq / float(D) + DSPARK_RMS_EPS);

    uint32_t kb_total = D >> 5u;
    for (uint32_t blk = warp; blk < kb_total; blk += 8u) {
        uint32_t col = blk * 32u + lane;
        float y = __bfloat162float(xp[col]) * inv * __bfloat162float(norm_w[col]);
        if (out_bf16) out_bf16[uint64_t(row) * D + col] = __float2bfloat16_rn(y);
        if (out_q && out_s) {
            float amax = warp_max_f32(fabsf(y));
            uint32_t sb = act_scale_ue8m0(amax);
            out_q[uint64_t(row) * D + col] = quant_e4m3_byte(y, sb);
            if (lane == 0u) out_s[uint64_t(row) * kb_total + blk] = static_cast<uint8_t>(sb);
        }
    }
}

// Each warp fits 32 real MXFP8 weights. Store 16 bytes of nibbles and a
// 16-bit affine descriptor (positive FP16 step with five fraction bits,
// six-bit quarter-integer zero point). No target weights are modified.
__device__ __forceinline__ float draft_e4m3(uint8_t v) {
    return __half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(v, __NV_E4M3).x));
}

__device__ __forceinline__ float draft_step_size(uint16_t code) {
    return __half2float(__ushort_as_half((code >> 6) << 5));
}

__global__ void pack_draft_int4(const uint8_t* weights, const uint8_t* scales,
                                uint4* packed, uint16_t* params, uint32_t groups) {
    constexpr uint32_t K = DSPARK_HIDDEN;
    constexpr uint32_t KB = K / 32;
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t group = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (group >= groups) return;
    const uint32_t row = group / KB, kb = group % KB;
    const size_t tile = size_t(row / 8) * (8 * K) + (kb / 2) * 512 + (row % 8) * 64;
    const float w = draft_e4m3(weights[tile + (kb % 2) * 32 + lane]) *
                    __uint_as_float(uint32_t(scales[group]) << 23);
    const float hi = fmaxf(0.f, warp_max_f32(w));
    const float lo = fminf(0.f, -warp_max_f32(-w));
    float best_error = INFINITY;
    uint16_t best = 0;
    int best_q = 0;
    // Search nearby clipping ranges and origins at pack time. Evaluate the
    // representable descriptor itself so runtime decoding matches the fit.
    for (int clip = -2; clip <= 3; ++clip) {
        const float ideal = fmaxf(0x1p-19f, (hi - lo) * (1.f + clip / 32.f) / 15.f);
        const uint16_t step_bits = (__half_as_ushort(__float2half_rn(ideal)) + 16u) >> 5;
        const float step = draft_step_size(step_bits << 6);
        for (int shift = -1; shift <= 1; ++shift) {
            const int z = max(0, min(60, __float2int_rn(-4.f * lo / step) + shift));
            const int q = max(0, min(15, __float2int_rn(w / step + 0.25f * z)));
            const float diff = w - (q - 0.25f * z) * step;
            // Use one reduction order to break near ties for the whole group.
            const float error = __shfl_sync(0xffffffff, warp_sum_f32(diff * diff), 0);
            if (error < best_error) {
                best_error = error;
                best_q = q;
                best = (step_bits << 6) | z;
            }
        }
    }
    const auto odd = __shfl_down_sync(0xffffffff, best_q, 4);
    if (!(lane & 4)) {
        const auto byte = (lane / 8) * 4 + lane % 4;
        reinterpret_cast<uint8_t*>(packed + group)[byte] = best_q | (odd << 4);
    }
    if (!lane) params[group] = best;
}

// Convert the same quantized activations used by the MXFP8 reference into
// four-byte dot-product operands once per row (shared by all vocabulary rows).
__global__ void draft_int8_activations(const uint8_t* x, const uint8_t* scales,
                                       int8_t* a, float2* factors, uint32_t rows) {
    constexpr auto KB = DSPARK_HIDDEN / 32;
    const uint32_t group = blockIdx.x * 8 + threadIdx.x / 32;
    if (group >= rows * KB) return;
    const uint32_t lane = threadIdx.x % 32;
    const float v = draft_e4m3(x[group * 32 + lane]);
    const float step = fmaxf(warp_max_f32(fabsf(v)) / 127.f, 1.e-10f);
    const int q = __float2int_rn(v / step);
    a[group * 32 + lane] = static_cast<int8_t>(q);
    const float sum = warp_sum_f32(float(q));
    if (!lane) {
        const float scale = step * __uint_as_float(uint32_t(scales[group]) << 23);
        factors[group] = make_float2(scale, 0.25f * sum * scale);
    }
}

template<int M>
__global__ __launch_bounds__(128)
void draft_int4_gemv(const uint4* weights, const uint16_t* params,
                     const int* act, const float2* factors, __nv_bfloat16* out,
                     uint32_t vocab, uint32_t rows) {
    constexpr uint32_t KB = DSPARK_HIDDEN / 32;
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t col = blockIdx.y * 4 + threadIdx.x / 32;
    const uint32_t first = blockIdx.x * M;
    if (col >= vocab) return;
    float acc[M] = {};
    for (uint32_t kb = lane; kb < KB; kb += 32) {
        const uint32_t index = col * KB + kb;
        const uint4 w = weights[index];
        const uint32_t words[4] = {w.x, w.y, w.z, w.w};
        const uint16_t code = params[index];
        const float step = draft_step_size(code);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (first + m >= rows) continue;
            const uint32_t group = (first + m) * KB + kb;
            const int4 a0 = reinterpret_cast<const int4*>(act)[group * 2];
            const int4 a1 = reinterpret_cast<const int4*>(act)[group * 2 + 1];
            const int a[8] = {a0.x,a0.y,a0.z,a0.w,a1.x,a1.y,a1.z,a1.w};
            int dot = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot = __dp4a(int(words[i] & 0x0f0f0f0f), a[2*i], dot);
                dot = __dp4a(int((words[i] >> 4) & 0x0f0f0f0f), a[2*i+1], dot);
            }
            const float2 f = factors[group];
            acc[m] = fmaf(step, fmaf(float(dot), f.x, -float(code & 63) * f.y), acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float sum = warp_sum_f32(acc[m]);
        if (!lane && first + m < rows) out[(first + m) * vocab + col] = __float2bfloat16_rn(sum);
    }
}

// ============================================================================
// 5. Blackwell sm_121a L1 Tile-Packed m16n8k32 GEMV with MXFP8 activations (M = 1..16, 0 spills!)
//    MXFP8 weights (kW6 = false), layout of Exlr8Loader::quantize_bf16_to_l1_mxfp8:
//      W[N/8][K/64][8 rows][64 bytes E4M3], S[N][K/32] UE8M0.
//    W6 weights (kW6 = true, draft-only), the MXFP6 tiles of include/kimi_turbo_w6a8.cuh:
//      W6[N/8][K/64][384 B: LO plane 8 x 4 lanes x 8 B, HI plane 8 x 4 lanes x 4 B], S[N][K/32] UE8M0.
//    Both share activation fragments, scales and split-K reduction order, so the W6 kernel is 0-ULP identical
//    to the MXFP8 kernel on the exactly expanded W6 weights.
// ============================================================================
struct Mxfp8SegPack {
    Mxfp8Seg s[3];
    uint32_t row0[4];
    uint32_t num;
};

struct W6Frag {
    uint2    lo;  // code bits [3:0] of the lane's 16 K values
    uint32_t hi;  // code bits [5:4]
};
template <bool kW6> struct DsparkTileVec { using type = uint4; };  // 16 MXFP8 bytes per lane and 8x64 tile
template <> struct DsparkTileVec<true> { using type = W6Frag; };   // 12 W6 bytes per lane and 8x64 tile

__device__ __forceinline__ uint2 ld_evict_u2(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t ld_evict_u32(const void* p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

// E4M3 activations (A) x E2M3 weights (B) with UE8M0 block-32 scales.
__device__ __forceinline__ void mma_a8w6_m16n8k32(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(uint16_t(0)), "h"(uint16_t(0)),
          "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
}

// Bits [3:0] of each byte from `lo`, bits [7:4] from `hi` (one LOP3; the MMA ignores bits [7:6]).
__device__ __forceinline__ uint32_t w6_merge(uint32_t lo, uint32_t hi) {
    return (lo & 0x0F0F0F0Fu) | (hi & 0xF0F0F0F0u);
}

template <int MT, int WN, int WK, int KU, int OCC, bool kW6>
__global__ __launch_bounds__(WN * WK * 32, OCC)
void dspark_a8_gemv_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    Mxfp8SegPack segs,
    uint32_t M,
    uint32_t K,
    const uint32_t* __restrict__ M_dev)
{
    constexpr int ROWS_CTA = WN * 8 * MT;
    if (M_dev) {
        uint32_t md = *M_dev;
        if (md < M) M = md;
    }
    if (M == 0u) return;
    __shared__ float sm_red[WK][16][ROWS_CTA + 4];

    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g = lane >> 2u;   // 0..7
    uint32_t t = lane & 3u;    // 0..3
    uint32_t wi_n = warp % WN;
    uint32_t wi_k = warp / WN;

    uint32_t r_cta = blockIdx.x * ROWS_CTA;
    uint32_t si = (segs.num > 2u && r_cta >= segs.row0[2]) ? 2u
                : ((segs.num > 1u && r_cta >= segs.row0[1]) ? 1u : 0u);
    const Mxfp8Seg seg = (si == 0u) ? segs.s[0] : ((si == 1u) ? segs.s[1] : segs.s[2]);
    uint32_t seg_row0  = (si == 0u) ? segs.row0[0] : ((si == 1u) ? segs.row0[1] : segs.row0[2]);

    const uint8_t* W = seg.w;
    const uint8_t* S = seg.s;
    __nv_bfloat16* Y = seg.out;
    uint32_t N = seg.N;
    uint32_t add_res = seg.add_residual;
    if (N == 0u) return;
    uint32_t n_cta = r_cta - seg_row0;
    uint32_t n0 = n_cta + wi_n * 8u * MT;
    uint32_t KB = K >> 5u;
    uint32_t P  = K >> 6u;
    uint32_t p0 = (P * wi_k) / WK;
    uint32_t p1 = (P * (wi_k + 1u)) / WK;

    uint64_t pol = l2_evict_first_policy();

    using WVec = typename DsparkTileVec<kW6>::type;
    constexpr uint32_t kTileBytes = kW6 ? kW6TileBytes : 512u;
    float c[MT][4];
    const uint8_t* wrow[MT];
    const uint8_t* srow[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
        c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;
        uint32_t nr = n0 + 8u * i;
        nr = (nr < N) ? nr : 0u;
        wrow[i] = kW6 ? W + uint64_t(nr >> 3u) * (uint64_t(P) * kW6TileBytes) + lane * 8u
                      : W + uint64_t(nr >> 3u) * (uint64_t(K) * 8u) + g * 64u + t * 16u;
        srow[i] = S + uint64_t(min(nr + g, N - 1u)) * KB;
    }

    uint32_t off = 16u * (t & 1u) + 8u * (t >> 1u);
    bool live0 = (g < M);
    bool live1 = (g + 8u < M);
    bool odd   = (lane & 1u) != 0u;
    [[maybe_unused]] bool lo = (t < 2u);  // MXFP8 B-fragment shuffle side (unused by W6)

    const uint8_t* arow0 = xq + uint64_t(live0 ? g : 0u) * K + off;
    const uint8_t* arow1 = xq + uint64_t(live1 ? (g + 8u) : 0u) * K + off;
    const uint8_t* srowa = xs + uint64_t(odd ? (live1 ? g + 8u : 0u) : (live0 ? g : 0u)) * KB;
    bool slive = odd ? live1 : live0;

    WVec ba[KU][MT], bb[KU][MT];
    auto load_w = [&](WVec (&b)[KU][MT], uint32_t p) {
#pragma unroll
        for (int u = 0; u < KU; u++) {
            if (p + u < p1) {
#pragma unroll
                for (int i = 0; i < MT; i++) {
                    const uint8_t* tp = wrow[i] + uint64_t(p + u) * kTileBytes;
                    if constexpr (kW6) {
                        b[u][i].lo = ld_evict_u2(tp, pol);                                 // LO plane: lane * 8
                        b[u][i].hi = ld_evict_u32(tp + (kW6HiOffset - 4u * lane), pol);    // HI plane: lane * 4
                    } else {
                        b[u][i] = ld_evict_v4(tp, pol);
                    }
                }
            }
        }
    };

    auto compute = [&](const WVec (&b)[KU][MT], uint32_t p) {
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
                const WVec w = b[u][i];
                if constexpr (kW6) {
                    const uint32_t b00 = w6_merge(w.lo.x, w.hi << 4u), b01 = w6_merge(w.lo.x >> 4u, w.hi << 2u);
                    const uint32_t b10 = w6_merge(w.lo.y, w.hi),       b11 = w6_merge(w.lo.y >> 4u, w.hi >> 2u);
                    mma_a8w6_m16n8k32(c[i], a0_0.x, a1_0.x, a0_0.y, a1_0.y, b00, b01, sfa0, sfb0);
                    mma_a8w6_m16n8k32(c[i], a0_1.x, a1_1.x, a0_1.y, a1_1.y, b10, b11, sfa1, sfb1);
                } else {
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
        uint32_t r = idx / ROWS_CTA;
        uint32_t lc = idx - r * ROWS_CTA;
        uint32_t col = n_cta + lc;
        if (col < N) {
            float sum = sm_red[0][r][lc];
#pragma unroll
            for (int k = 1; k < WK; k++) sum += sm_red[k][r][lc];
            uint64_t oidx = uint64_t(r) * N + col;
            if (add_res) sum += __bfloat162float(Y[oidx]);
            Y[oidx] = __float2bfloat16_rn(sum);
        }
    }
}


// Strided-K L1-MXFP8 GEMV for incremental w_fc tap slices (K_slice = 7168, K_full = 35840).
// Preserves exact register footprint of dspark_a8_gemv_kernel (0 B spills).
// Design inspired by kindlingai/tessera PR #2367 by mmastrac.
template <int MT, int WN, int WK, int KU, int OCC>
__global__ __launch_bounds__(WN * WK * 32, OCC)
void dspark_mxfp8_gemv_kslice_kernel(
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
        wrow[i] = W + uint64_t(nr >> 3u) * (uint64_t(K_full) * 8u) + uint64_t(p_off) * 512u + g * 64u + t * 16u;
        srow[i] = S + uint64_t(min(nr + g, N - 1u)) * KB_f + kb_off;
    }

    uint32_t off = 16u * (t & 1u) + 8u * (t >> 1u);
    bool live0 = (g < M);
    bool live1 = (g + 8u < M);
    bool odd   = (lane & 1u) != 0u;
    bool lo    = (t < 2u);

    const uint8_t* arow0 = xq + uint64_t(live0 ? g : 0u) * K_slice + off;
    const uint8_t* arow1 = xq + uint64_t(live1 ? (g + 8u) : 0u) * K_slice + off;
    const uint8_t* srowa = xs + uint64_t(odd ? (live1 ? g + 8u : 0u) : (live0 ? g : 0u)) * KB_s;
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

// ============================================================================
// 6. Fused Qwen3 SwiGLU (SiLU(gate) * up) + MXFP8 Act-Quant
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dspark_swiglu_quant_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    uint32_t M,
    uint32_t width)
{
    uint32_t row = blockIdx.y;
    uint32_t blk = blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t kb_total = width >> 5u;
    if (row >= M || blk >= kb_total) return;

    uint64_t idx = uint64_t(row) * width + blk * 32u + lane;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    float y = (g / (1.0f + expf(-g))) * u;
    float amax = warp_max_f32(fabsf(y));
    uint32_t sb = act_scale_ue8m0(amax);
    out_q[idx] = quant_e4m3_byte(y, sb);
    if (lane == 0u) out_s[uint64_t(row) * kb_total + blk] = static_cast<uint8_t>(sb);
}

__global__ __launch_bounds__(256, 4)
void dspark_add_residual_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ delta,
    uint32_t M,
    uint32_t D)
{
    uint32_t row = blockIdx.y;
    if (row >= M) return;
    uint32_t tid2 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t d2   = D >> 1u;
    if (tid2 < d2) {
        uint64_t idx = uint64_t(row) * D + uint64_t(tid2) * 2u;
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(dst + idx);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(delta + idx);
        __nv_bfloat162 o;
        o.x = __float2bfloat16_rn(__bfloat162float(a.x) + __bfloat162float(b.x));
        o.y = __float2bfloat16_rn(__bfloat162float(a.y) + __bfloat162float(b.y));
        *reinterpret_cast<__nv_bfloat162*>(dst + idx) = o;
    }
    if ((D & 1u) != 0u && tid2 == 0u) {
        uint64_t idx = uint64_t(row) * D + (D - 1u);
        dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(delta[idx]));
    }
}

// ============================================================================
// 7. Fused Per-Head QK-RMSNorm (D=64) + RoPE (Pairs::Halves, theta=10000) + KV Store
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dspark_qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ qk,
    const __nv_bfloat16* __restrict__ norm_w,
    const uint32_t* __restrict__ positions,
    uint32_t pos_base,
    const uint32_t* __restrict__ pos_base_dev,
    uint32_t M,
    const uint32_t* __restrict__ M_dev,
    uint32_t num_heads,
    __nv_bfloat16* __restrict__ kv_cache_k,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ kv_cache_v,
    uint32_t cache_cap)
{
    uint32_t M_eff = M_dev ? (*M_dev) : M;
    if (M_eff > M) M_eff = M;
    uint32_t row = blockIdx.y;
    uint32_t head = blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= M_eff || head >= num_heads) return;

    uint64_t h_off = (uint64_t(row) * num_heads + head) * DSPARK_HEAD_DIM;
    float v0 = __bfloat162float(qk[h_off + lane]);
    float v1 = __bfloat162float(qk[h_off + lane + 32u]);

    float sq = warp_sum_f32(v0 * v0 + v1 * v1);
    float inv = rsqrtf(sq * (1.0f / float(DSPARK_HEAD_DIM)) + DSPARK_RMS_EPS);
    float y0 = v0 * inv * __bfloat162float(norm_w[lane]);
    float y1 = v1 * inv * __bfloat162float(norm_w[lane + 32u]);

    uint32_t pbase = pos_base_dev ? (*pos_base_dev) : pos_base;
    uint32_t pos = positions ? positions[row] : (pbase + row);
    float freq = powf(DSPARK_ROPE_THETA, -float(2u * lane) * (1.0f / float(DSPARK_HEAD_DIM)));
    float ang = float(pos) * freq;
    float s, c;
    sincosf(ang, &s, &c);
    __nv_bfloat16 r0 = __float2bfloat16_rn(y0 * c - y1 * s);
    __nv_bfloat16 r1 = __float2bfloat16_rn(y1 * c + y0 * s);

    qk[h_off + lane]       = r0;
    qk[h_off + lane + 32u] = r1;

    if (kv_cache_k != nullptr && cache_cap > 0u) {
        uint32_t slot = pos % cache_cap;
        uint64_t c_off = (uint64_t(slot) * num_heads + head) * DSPARK_HEAD_DIM;
        kv_cache_k[c_off + lane]       = r0;
        kv_cache_k[c_off + lane + 32u] = r1;
        if (v_in != nullptr && kv_cache_v != nullptr) {
            kv_cache_v[c_off + lane]       = v_in[h_off + lane];
            kv_cache_v[c_off + lane + 32u] = v_in[h_off + lane + 32u];
        }
    }
}

// ============================================================================
// 8. Fused Causal Sliding-Window GQA (D=64, W=2048) + Output MXFP8 Act-Quant
//    1 warp per (row, q_head), 8 warps per CTA -> 0 spills, no BF16 staging!
// ============================================================================
__global__ __launch_bounds__(64, 4)
void dspark_gqa_causal_quant_kernel(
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
    uint32_t num_branches,
    uint32_t branch_len,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s)
{
    uint32_t row = blockIdx.y;
    uint32_t qh = blockIdx.x * 2u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t M_blk = num_branches * branch_len;
    if (row >= M_blk || qh >= q_heads) return;

    uint32_t kv_len_eff = ctx_kv_len_dev ? (*ctx_kv_len_dev) : ctx_kv_len;
    uint32_t kv_min_eff = ctx_kv_min_dev ? (*ctx_kv_min_dev) : ctx_kv_min;

    uint32_t kvh = qh / (q_heads / kv_heads);
    uint32_t branch = row / branch_len;
    uint32_t r_in_br = row - branch * branch_len;
    uint32_t q_pos = blk_pos[row];

    uint64_t q_off = (uint64_t(row) * q_heads + qh) * DSPARK_HEAD_DIM;
    constexpr float SCALE = 0.125f;  // 1 / sqrt(64)
    float q0 = __bfloat162float(q[q_off + lane]) * SCALE;
    float q1 = __bfloat162float(q[q_off + lane + 32u]) * SCALE;

    float m = -1e38f;
    float d = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    // 1) Committed context KV within sliding window [max(0, q_pos - 2047), kv_len_eff)
    uint32_t win_lo = (q_pos + 1u > DSPARK_SLIDING_WINDOW) ? (q_pos + 1u - DSPARK_SLIDING_WINDOW) : 0u;
    uint32_t ctx_hi = (kv_len_eff < q_pos + 1u) ? kv_len_eff : (q_pos + 1u);
    if (cache_cap > 0u && kv_len_eff > cache_cap) {
        uint32_t oldest = kv_len_eff - cache_cap;
        if (win_lo < oldest) win_lo = oldest;
    }
    if (win_lo < kv_min_eff) win_lo = kv_min_eff;
    for (uint32_t t = win_lo; t < ctx_hi; t++) {
        uint32_t slot = t % cache_cap;
        uint64_t kv_off = (uint64_t(slot) * kv_heads + kvh) * DSPARK_HEAD_DIM;
        float k0 = __bfloat162float(k_ctx[kv_off + lane]);
        float k1 = __bfloat162float(k_ctx[kv_off + lane + 32u]);
        float sc = warp_sum_f32(q0 * k0 + q1 * k1);

        float m_new = fmaxf(m, sc);
        float alpha = (m > -1e30f) ? expf(m - m_new) : 0.0f;
        float w = expf(sc - m_new);
        o0 = fmaf(o0, alpha, w * __bfloat162float(v_ctx[kv_off + lane]));
        o1 = fmaf(o1, alpha, w * __bfloat162float(v_ctx[kv_off + lane + 32u]));
        d = fmaf(d, alpha, w);
        m = m_new;
    }

    // 2) Same-branch causal ephemeral block KV [0 .. r_in_br]
    uint32_t br_base = branch * branch_len;
    for (uint32_t j = 0u; j <= r_in_br; j++) {
        uint32_t brow = br_base + j;
        uint32_t k_pos = blk_pos[brow];
        if (k_pos < win_lo || k_pos > q_pos) continue;
        uint64_t kv_off = (uint64_t(brow) * kv_heads + kvh) * DSPARK_HEAD_DIM;
        float k0 = __bfloat162float(k_blk[kv_off + lane]);
        float k1 = __bfloat162float(k_blk[kv_off + lane + 32u]);
        float sc = warp_sum_f32(q0 * k0 + q1 * k1);

        float m_new = fmaxf(m, sc);
        float alpha = (m > -1e30f) ? expf(m - m_new) : 0.0f;
        float w = expf(sc - m_new);
        o0 = fmaf(o0, alpha, w * __bfloat162float(v_blk[kv_off + lane]));
        o1 = fmaf(o1, alpha, w * __bfloat162float(v_blk[kv_off + lane + 32u]));
        d = fmaf(d, alpha, w);
        m = m_new;
    }

    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    o0 *= inv_d;
    o1 *= inv_d;

    // Fused MXFP8 act_quant for both 32-element halves of head_dim = 64!
    uint32_t out_width = q_heads * DSPARK_HEAD_DIM;
    uint32_t kb_total = out_width >> 5u;
    uint64_t out_base = uint64_t(row) * out_width + uint64_t(qh) * DSPARK_HEAD_DIM;

    float amax0 = warp_max_f32(fabsf(o0));
    uint32_t sb0 = act_scale_ue8m0(amax0);
    out_q[out_base + lane] = quant_e4m3_byte(o0, sb0);
    if (lane == 0u) out_s[uint64_t(row) * kb_total + qh * 2u] = static_cast<uint8_t>(sb0);

    float amax1 = warp_max_f32(fabsf(o1));
    uint32_t sb1 = act_scale_ue8m0(amax1);
    out_q[out_base + 32u + lane] = quant_e4m3_byte(o1, sb1);
    if (lane == 0u) out_s[uint64_t(row) * kb_total + qh * 2u + 1u] = static_cast<uint8_t>(sb1);
}

// ============================================================================
// 9. Exact 2-Stage BF16 Top-256 Shortlist + Full-Vocab LogSumExp (0 spills!)
//    Stage 1: 64 CTAs/row -> exact local max, sum_exp, and top-16 per CTA
//             (cyclic CTA stride = 64 so any cluster of high logits spreads evenly!).
//    Stage 2: 1 CTA/row reduces 64 * 16 = 1024 candidates -> exact Top-256 + exact LSE.
// ============================================================================
static constexpr uint32_t TOP256_CTAS = 64u;
static constexpr uint32_t TOP256_PER_CTA = 16u;

// Same dot order as the single-CTA tree builder: 8 lanes, 8 chunks of
// eight consecutive BF16 products per lane. One W2 row per local token.
// Only row zero has an unambiguous parent before the tree is built.
__global__ void root_markov_kernel(const DSparkGraphState* __restrict__ state,
        const __nv_bfloat16* __restrict__ logits, const __nv_bfloat16* __restrict__ w1,
        const __nv_bfloat16* __restrict__ w2, uint32_t offset, uint32_t count,
        float* __restrict__ scores) {
    static_assert(DSPARK_MARKOV_RANK==512);
    __shared__ float x[512];
    const unsigned tid=threadIdx.x, sub=tid%8u;
    const unsigned local=blockIdx.x*32u+tid/8u;
    if (!state->tree_params.root_prebiased) {
        if (local<count && sub==0) scores[local]=__bfloat162float(logits[local]);
        return;
    }
    const auto* a=w1+uint64_t(state->tree_params.root_token)*512u;
    x[tid]=__bfloat162float(a[tid]);
    x[tid+256u]=__bfloat162float(a[tid+256u]);
    __syncthreads();
    float sum=0.f;
    if (local<count) {
        const auto* b=reinterpret_cast<const uint4*>(w2+uint64_t(offset+local)*512u);
#pragma unroll
        for (unsigned j=0;j<8u;++j) {
            const uint4 v=__ldg(b+8u*j+sub);
            const auto* y=reinterpret_cast<const __nv_bfloat16*>(&v);
            const unsigned start=64u*j+8u*sub;
#pragma unroll
            for (unsigned k=0;k<8u;++k) sum=fmaf(x[start+k],__bfloat162float(y[k]),sum);
        }
    }
    // Include all lanes even at the last, partial warp. Each group is eight lanes.
    sum+=__shfl_xor_sync(0xffffffffu,sum,4);
    sum+=__shfl_xor_sync(0xffffffffu,sum,2);
    sum+=__shfl_xor_sync(0xffffffffu,sum,1);
    if (local<count && sub==0) {
        const float base=__bfloat162float(logits[local]);
        scores[local]=(isfinite(base) && base>-1e30f && isfinite(base+sum)) ? base+sum : -1e38f;
    }
}

__global__ __launch_bounds__(256, 4)
void dspark_vocab_top256_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    uint32_t M,
    uint32_t vocab_offset,
    uint32_t local_vocab,
    uint32_t* __restrict__ st1_ids,
    float* __restrict__ st1_vals,
    float* __restrict__ st1_max,
    float* __restrict__ st1_sum
    , const float* __restrict__ root_scores
    )
{
    uint32_t row = blockIdx.y;
    uint32_t cta = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= M) return;

    __shared__ float sm_cand_v[256];
    __shared__ uint32_t sm_cand_i[256];
    __shared__ float sm_red[8];
    __shared__ uint32_t sm_ri[8];

    const __nv_bfloat16* rp = logits + uint64_t(row) * local_vocab;

    // Each thread keeps its own top-2 + running max & sum_exp over strided vocab slice.
    // Stride across 64 CTAs by 16-element coalesced tiles (64 * 16 = 1024 spacing).
    float b0_v = -1e38f, b1_v = -1e38f;
    uint32_t b0_i = 0xFFFFFFFFu, b1_i = 0xFFFFFFFFu;
    float lmax = -1e38f;
    float lsum = 0.0f;

    uint32_t stride = TOP256_CTAS * 256u;
    for (uint32_t idx = cta * 256u + tid; idx < local_vocab; idx += stride) {
        float v = root_scores ? root_scores[uint64_t(row)*local_vocab+idx] : __bfloat162float(rp[idx]);
        uint32_t gid = vocab_offset + idx;
        if (isnan(v)) continue;
        // Online LSE update
        if (v > lmax) {
            lsum = (lmax > -1e30f) ? (lsum * expf(lmax - v) + 1.0f) : 1.0f;
            lmax = v;
        } else {
            lsum += expf(v - lmax);
        }
        // Top-2 update
        if (v > b0_v || (v == b0_v && gid < b0_i)) {
            b1_v = b0_v; b1_i = b0_i;
            b0_v = v;    b0_i = gid;
        } else if (v > b1_v || (v == b1_v && gid < b1_i)) {
            b1_v = v;    b1_i = gid;
        }
    }

    // Reduce CTA max & sum_exp
    float cmax;
    uint32_t dummy_i;
    block_argmax_256(lmax, tid, sm_red, sm_ri, cmax, dummy_i);
    float scaled_sum = (lmax > -1e30f) ? (lsum * expf(lmax - cmax)) : 0.0f;
    float csum = block_sum_256(scaled_sum, sm_red);
    if (tid == 0u) {
        st1_max[row * TOP256_CTAS + cta] = cmax;
        st1_sum[row * TOP256_CTAS + cta] = csum;
    }

    // Extract exact CTA Top-16 across all elements owned by this CTA (exact refill if a lane wins >2x!)
    sm_cand_v[tid] = b0_v;
    sm_cand_i[tid] = b0_i;
    __syncthreads();

    uint32_t lane_pops = 0u;
    uint32_t out_base = (row * TOP256_CTAS + cta) * TOP256_PER_CTA;
    for (uint32_t k = 0u; k < TOP256_PER_CTA; k++) {
        float bv;
        uint32_t bi;
        block_argmax_256(sm_cand_v[tid], sm_cand_i[tid], sm_red, sm_ri, bv, bi);
        if (tid == 0u) {
            st1_vals[out_base + k] = bv;
            st1_ids[out_base + k]  = bi;
        }
        // Replace winning thread's entry with its exact next-highest candidate (100% exact for any local_vocab!)
        if (sm_cand_i[tid] == bi && bi != 0xFFFFFFFFu) {
            if (lane_pops == 0u) {
                sm_cand_v[tid] = b1_v;
                sm_cand_i[tid] = b1_i;
                b1_v = -1e38f;
                b1_i = 0xFFFFFFFFu;
            } else if (local_vocab > stride * 2u) {
                float nv = -1e38f;
                uint32_t ni = 0xFFFFFFFFu;
                for (uint32_t idx = cta * 256u + tid; idx < local_vocab; idx += stride) {
                    float v = __bfloat162float(rp[idx]);
                    uint32_t gid = vocab_offset + idx;
                    if (isnan(v)) continue;
                    bool after_pop = (v < bv) || (v == bv && gid > bi);
                    if (after_pop && (v > nv || (v == nv && gid < ni))) {
                        nv = v;
                        ni = gid;
                    }
                }
                sm_cand_v[tid] = nv;
                sm_cand_i[tid] = ni;
            } else {
                sm_cand_v[tid] = -1e38f;
                sm_cand_i[tid] = 0xFFFFFFFFu;
            }
            lane_pops++;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 4)
void dspark_vocab_top256_stage2_kernel(
    const uint32_t* __restrict__ st1_ids,
    const float* __restrict__ st1_vals,
    const float* __restrict__ st1_max,
    const float* __restrict__ st1_sum,
    uint32_t M,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    float* __restrict__ out_lse)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= M) return;

    __shared__ float sm_v[1024];
    __shared__ uint32_t sm_i[1024];
    __shared__ float sm_red[8];
    __shared__ uint32_t sm_ri[8];

    // 1) Exact global LSE across 64 CTAs
    float pm = (tid < TOP256_CTAS) ? st1_max[row * TOP256_CTAS + tid] : -1e38f;
    float ps = (tid < TOP256_CTAS) ? st1_sum[row * TOP256_CTAS + tid] : 0.0f;
    float gmax;
    uint32_t dummy_i;
    block_argmax_256(pm, tid, sm_red, sm_ri, gmax, dummy_i);
    float scaled = (tid < TOP256_CTAS && pm > -1e30f) ? (ps * expf(pm - gmax)) : 0.0f;
    float gsum = block_sum_256(scaled, sm_red);
    if (tid == 0u) {
        out_lse[row] = (gsum > 0.0f) ? (gmax + logf(gsum)) : gmax;
    }

    // 2) Load 1024 stage-1 candidates into SMEM (4 per thread)
    uint32_t base = row * (TOP256_CTAS * TOP256_PER_CTA);
#pragma unroll
    for (uint32_t j = 0u; j < 4u; j++) {
        uint32_t p = tid + j * 256u;
        sm_v[p] = st1_vals[base + p];
        sm_i[p] = st1_ids[base + p];
    }
    __syncthreads();

    // 3) Bitonic sort 1024 items descending by (val, -id) in SMEM -> exact Top-256!
    for (uint32_t size = 2u; size <= 1024u; size <<= 1u) {
        for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
            for (uint32_t pair = tid; pair < 512u; pair += 256u) {
                uint32_t lo_mask = stride - 1u;
                uint32_t i0 = ((pair & ~lo_mask) << 1u) | (pair & lo_mask);
                uint32_t i1 = i0 | stride;
                bool asc = ((i0 & size) != 0u);  // Descending overall: asc=false for first half
                float v0 = sm_v[i0], v1 = sm_v[i1];
                uint32_t id0 = sm_i[i0], id1 = sm_i[i1];
                bool lt = (v0 < v1) || (v0 == v1 && id0 > id1);
                if (lt != asc) {
                    sm_v[i0] = v1; sm_v[i1] = v0;
                    sm_i[i0] = id1; sm_i[i1] = id0;
                }
            }
            __syncthreads();
        }
    }

    // Write sorted Top-256
    out_ids[row * DSPARK_SHORTLIST_K + tid]  = sm_i[tid];
    out_vals[row * DSPARK_SHORTLIST_K + tid] = sm_v[tid];
}

// ============================================================================
// 10. Base Confidence Head Projection: dot(conf_w[0..7168], draft_h[i]) + conf_b[0]
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dspark_conf_base_kernel(
    const __nv_bfloat16* __restrict__ draft_h,
    const __nv_bfloat16* __restrict__ conf_w,
    const __nv_bfloat16* __restrict__ conf_b,
    float* __restrict__ out_base_conf,
    uint32_t M)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= M) return;
    __shared__ float sm_red[8];

    const __nv_bfloat16* hp = draft_h + uint64_t(row) * DSPARK_HIDDEN;
    float acc = 0.0f;
    for (uint32_t c = tid * 2u; c < DSPARK_HIDDEN; c += 512u) {
        __nv_bfloat162 h2 = *reinterpret_cast<const __nv_bfloat162*>(hp + c);
        __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(conf_w + c);
        acc = fmaf(__bfloat162float(h2.x), __bfloat162float(w2.x), acc);
        acc = fmaf(__bfloat162float(h2.y), __bfloat162float(w2.y), acc);
    }
    float total = block_sum_256(acc, sm_red);
    if (tid == 0u) {
        float bias = conf_b ? __bfloat162float(conf_b[0]) : 0.0f;
        out_base_conf[row] = total + bias;
    }
}

// ============================================================================
// 11. Batched L2-Resident Top-256 Markov + Confidence Head (<100 us!)
//     Computes exact z_i(v | u) = base_logit[v] + dot(W1[u], W2[v])
//     and exact conf(i | u) = sigmoid(base_conf[i] + dot(conf_w[7168..7680], W1[u]))!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dspark_markov_shortlist_batch_kernel(
    const MarkovQuery* __restrict__ queries,
    uint32_t num_queries,
    const uint32_t* __restrict__ shortlist_ids,
    const float* __restrict__ shortlist_base,
    const __nv_bfloat16* __restrict__ markov_w1,
    const __nv_bfloat16* __restrict__ markov_w2,
    const __nv_bfloat16* __restrict__ conf_w,
    const float* __restrict__ base_conf,
    uint32_t* __restrict__ out_top_ids,
    float* __restrict__ out_top_logits,
    float* __restrict__ out_top_probs,
    float* __restrict__ out_conf)
{
    uint32_t q = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 1 thread per shortlist candidate (0..255)
    if (q >= num_queries) return;

    __shared__ float sm_w1[DSPARK_MARKOV_RANK];
    __shared__ float sm_scores[DSPARK_SHORTLIST_K];
    __shared__ uint32_t sm_ids[DSPARK_SHORTLIST_K];
    __shared__ float sm_red[8];
    __shared__ uint32_t sm_ri[8];

    MarkovQuery mq = queries[q];
    uint32_t step = mq.step_idx;
    uint32_t prev_tok = (mq.parent_tok < DSPARK_VOCAB) ? mq.parent_tok : 0u;

    // Load W1[prev_tok] (512 BF16) into SMEM
    const __nv_bfloat16* w1p = markov_w1 + uint64_t(prev_tok) * DSPARK_MARKOV_RANK;
    float w1_lo = __bfloat162float(w1p[tid]);
    float w1_hi = __bfloat162float(w1p[tid + 256u]);
    sm_w1[tid]        = w1_lo;
    sm_w1[tid + 256u] = w1_hi;

    // Cooperatively compute Markov confidence term dot(conf_w[7168..7680], W1[prev_tok])
    float conf_part = 0.0f;
    if (conf_w && base_conf) {
        const __nv_bfloat16* cw = conf_w + DSPARK_HIDDEN;
        conf_part = fmaf(w1_lo, __bfloat162float(cw[tid]),
                         w1_hi * __bfloat162float(cw[tid + 256u]));
    }
    __syncthreads();

    if (out_conf) {
        if (conf_w && base_conf) {
            float csum = block_sum_256(conf_part, sm_red);
            if (tid == 0u) {
                float x = base_conf[step] + csum;
                out_conf[q] = dspark_conf_sigmoid(x);
            }
        } else if (tid == 0u) {
            out_conf[q] = -1.0f;
        }
    }

    // Score shortlist candidate tid: z = base_logit + dot(W1[prev_tok], W2[cand_id])
    uint32_t s_off = step * DSPARK_SHORTLIST_K + tid;
    uint32_t cand_id = shortlist_ids[s_off];
    float base_v = shortlist_base[s_off];
    float sc = -1e38f;
    if (cand_id < DSPARK_VOCAB && base_v > -1e30f && isfinite(base_v)) {
        const uint4* w2_v4 = reinterpret_cast<const uint4*>(
            markov_w2 + uint64_t(cand_id) * DSPARK_MARKOV_RANK);
        float dot = 0.0f;
#pragma unroll 4
        for (uint32_t g = 0u; g < DSPARK_MARKOV_RANK / 8u; g++) {
            uint4 v4 = __ldg(w2_v4 + g);
            uint32_t d = g * 8u;
            __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v4.x);
            __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v4.y);
            __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&v4.z);
            __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&v4.w);
            dot = fmaf(sm_w1[d + 0u], __bfloat162float(b0.x), dot);
            dot = fmaf(sm_w1[d + 1u], __bfloat162float(b0.y), dot);
            dot = fmaf(sm_w1[d + 2u], __bfloat162float(b1.x), dot);
            dot = fmaf(sm_w1[d + 3u], __bfloat162float(b1.y), dot);
            dot = fmaf(sm_w1[d + 4u], __bfloat162float(b2.x), dot);
            dot = fmaf(sm_w1[d + 5u], __bfloat162float(b2.y), dot);
            dot = fmaf(sm_w1[d + 6u], __bfloat162float(b3.x), dot);
            dot = fmaf(sm_w1[d + 7u], __bfloat162float(b3.y), dot);
        }
        float raw_sc = base_v + dot;
        if (isfinite(raw_sc) && raw_sc > -1e30f) {
            sc = raw_sc;
        } else {
            cand_id = 0xFFFFFFFFu;
        }
    } else {
        cand_id = 0xFFFFFFFFu;
    }

    // Exact softmax denominator over Top-256 shortlist (all scores guaranteed finite)
    float zmax;
    uint32_t zmax_id;
    block_argmax_256(sc, cand_id, sm_red, sm_ri, zmax, zmax_id);
    float e = (sc > -1e30f && isfinite(zmax)) ? expf(sc - zmax) : 0.0f;
    float sum_e = block_sum_256(e, sm_red);
    float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

    sm_scores[tid] = sc;
    sm_ids[tid] = cand_id;
    __syncthreads();

    // Extract Top-K (K = 8) sorted (id, repaired_logit, softmax_prob)
    uint32_t out_base = q * DSPARK_TOPK_PER_PARENT;
    for (uint32_t k = 0u; k < DSPARK_TOPK_PER_PARENT; k++) {
        float bv;
        uint32_t bi;
        block_argmax_256(sm_scores[tid], sm_ids[tid], sm_red, sm_ri, bv, bi);
        if (tid == 0u) {
            out_top_ids[out_base + k]    = bi;
            out_top_logits[out_base + k] = bv;
            out_top_probs[out_base + k]  = (bv > -1e30f) ? (expf(bv - zmax) * inv_sum) : 0.0f;
        }
        if (sm_ids[tid] == bi) {
            sm_scores[tid] = -1e38f;
            sm_ids[tid] = 0xFFFFFFFFu;
        }
        __syncthreads();
    }
}

// ============================================================================
// 12. Single-CTA Zero-Sync GPU Best-First Markov SpecTree Builder (<120 us!)
//     Runs ALL <= B-1 Markov+Conf expansions + Best-First PQ inside ONE CTA
//     with ZERO host-GPU round-trips and 0 register spills!
// ============================================================================
static constexpr uint32_t GPU_MAX_FRONTIER = 128u;

__device__ __forceinline__ void gpu_calibrate_probs(
    float* p, uint32_t k, float conf, uint32_t use_conf, uint32_t adaptive)
{
    if (k == 0u) return;
    if (!use_conf || !(conf > 0.0f && conf <= 1.0f)) {
        float s = 0.0f;
        for (uint32_t i = 0u; i < k; i++) {
            p[i] = fmaxf(0.0f, p[i]);
            s += p[i];
        }
        if (s > 1.0f) {
            float inv = 1.0f / s;
            for (uint32_t i = 0u; i < k; i++) p[i] *= inv;
        }
        return;
    }
    float p0_raw = fmaxf(p[0], 1e-6f);
    float c = fminf(fmaxf(conf, 1e-4f), 0.9999f);
    p[0] = c;
    if (adaptive) {
        // Exact residual calibration against the full Top-256 mass (1 - p0_raw),
        // capped by c / p0_raw so uncertain steps never inflate sibling p[1] past p[0]
        // or starve deep chains d=3..5 on B=6/8 budgets.
        float rem_raw = fmaxf(1.0f - p0_raw, 1e-6f);
        float scale = fminf((1.0f - c) / rem_raw, c / p0_raw);
        for (uint32_t i = 1u; i < k; i++) p[i] = fmaxf(0.0f, p[i]) * scale;
        return;
    }
    float tail = 0.0f;
    for (uint32_t i = 1u; i < k; i++) tail += fmaxf(0.0f, p[i]);
    if (tail > 1e-7f) {
        float scale = (1.0f - c) / tail;
        for (uint32_t i = 1u; i < k; i++) p[i] = fmaxf(0.0f, p[i]) * scale;
    } else {
        for (uint32_t i = 1u; i < k; i++) p[i] = 0.0f;
    }
}

__device__ __forceinline__ float block_sum_first256(float v, float* sm) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5u;
    if (warp < 8u) {
        v = warp_sum_f32(v);
        if (lane == 0u) sm[warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        float x = (lane < 8u) ? sm[lane] : 0.0f;
        x = warp_sum_f32(x);
        if (lane == 0u) sm[0] = x;
    }
    __syncthreads();
    float res = sm[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void block_argmax_first256(
    float v, uint32_t id, float* sm_v, uint32_t* sm_i, float& out_v, uint32_t& out_i)
{
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5u;
    if (warp < 8u) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0u) { sm_v[warp] = v; sm_i[warp] = id; }
    }
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < 8u) ? sm_v[lane] : -1e38f;
        uint32_t wi = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0u) { sm_v[0] = wv; sm_i[0] = wi; }
    }
    __syncthreads();
    float rv = sm_v[0];
    uint32_t ri = sm_i[0];
    __syncthreads();
    out_v = rv;
    out_i = ri;
}

struct SpecTreeFrontierSmem {
    int32_t  par[GPU_MAX_FRONTIER];
    uint32_t tok[GPU_MAX_FRONTIER];
    uint32_t dep[GPU_MAX_FRONTIER];
    uint32_t br[GPU_MAX_FRONTIER];
    float    cond[GPU_MAX_FRONTIER];
    float    path[GPU_MAX_FRONTIER];
    uint32_t used[GPU_MAX_FRONTIER];
    uint32_t n;
};

struct SpecTreeExpandState {
    uint32_t active;
    uint32_t step;
    uint32_t par_tok;
    int32_t  par_idx;
    uint32_t depth;
    uint32_t branch;
    float    path_prob;
};

__device__ __forceinline__ void spectree_pop_next_expand(
    const GpuTreeBuildParams& params,
    uint32_t B, uint32_t W_eff, uint32_t D,
    DSparkDraftTree& tree,
    uint32_t* child_cnt,
    SpecTreeFrontierSmem& fr,
    SpecTreeExpandState& exp)
{
    exp.active = 0u;
    while (tree.num_nodes < B) {
        int best = -1;
        float bp = -1.0f;
        uint32_t bt = 0xFFFFFFFFu;
        for (uint32_t i = 0u; i < fr.n; i++) {
            if (fr.used[i]) continue;
            float pp = fr.path[i];
            uint32_t tk = fr.tok[i];
            if (best < 0 || pp > bp || (pp == bp && tk < bt)) {
                best = int(i); bp = pp; bt = tk;
            }
        }
        if (best < 0) break;
        fr.used[best] = 1u;
        int32_t par  = fr.par[best];
        uint32_t tok = fr.tok[best];
        if (child_cnt[par] >= W_eff) continue;
        bool dup = false;
        for (uint32_t j = 1u; j < tree.num_nodes; j++) {
            if (tree.parents[j] == par && tree.tokens[j] == tok) { dup = true; break; }
        }
        if (dup) continue;

        uint32_t idx = tree.num_nodes++;
        uint32_t dep = fr.dep[best];
        uint32_t br  = fr.br[best];
        tree.tokens[idx]        = tok;
        tree.parents[idx]       = par;
        tree.depths[idx]        = dep;
        tree.ancestor_mask[idx] = (1u << idx) | tree.ancestor_mask[par];
        tree.draft_prob[idx]    = fr.cond[best];
        tree.path_prob[idx]     = bp;
        tree.expected_accepted += bp;
        child_cnt[par]++;

        if (dep < D && tree.num_nodes < B) {
            exp.step      = params.ran_beam2 ? (br * params.block_size + dep) : dep;
            exp.par_tok   = tok;
            exp.par_idx   = int32_t(idx);
            exp.depth     = dep;
            exp.branch    = br;
            exp.path_prob = bp;
            exp.active    = 1u;
            break;
        }
    }
}

__device__ __forceinline__ void spectree_finalize_step_conf(
    DSparkDraftTree& tree,
    const float* node_conf)
{
    for (uint32_t d = 0u; d < DSPARK_BLOCK_SIZE; d++) tree.step_conf[d] = -1.0f;
    int best_leaf = -1;
    float best_prob = -1.0f;
    for (uint32_t i = 1u; i < tree.num_nodes; i++) {
        if (tree.depths[i] == 3u && tree.path_prob[i] > best_prob) {
            best_prob = tree.path_prob[i];
            best_leaf = int(i);
        }
    }
    if (best_leaf < 0) {
        uint32_t max_dep = 0u;
        for (uint32_t i = 1u; i < tree.num_nodes; i++) {
            if (tree.depths[i] > max_dep ||
                (tree.depths[i] == max_dep && tree.path_prob[i] > best_prob)) {
                max_dep = tree.depths[i];
                best_prob = tree.path_prob[i];
                best_leaf = int(i);
            }
        }
    }
    if (best_leaf > 0) {
        for (int32_t p = tree.parents[best_leaf]; p >= 0; p = tree.parents[p]) {
            uint32_t d = tree.depths[p];
            if (d < DSPARK_BLOCK_SIZE) tree.step_conf[d] = node_conf[p];
        }
    } else {
        tree.step_conf[0] = node_conf[0];
    }
}

__device__ __forceinline__ void dspark_build_spectree_gpu_impl(
    const GpuTreeBuildParams& params,
    const uint32_t* __restrict__ shortlist_ids,
    const float* __restrict__ shortlist_base,
    const __nv_bfloat16* __restrict__ markov_w1,
    const __nv_bfloat16* __restrict__ markov_w2,
    const __nv_bfloat16* __restrict__ conf_w,
    const float* __restrict__ base_conf,
    DSparkDraftTree* __restrict__ out_tree)
{
    uint32_t tid = threadIdx.x;       // 0..1023
    uint32_t grp = tid >> 3u;         // 0..127 (8 threads per candidate -> 128B coalesced W2 loads!)
    uint32_t sub = tid & 7u;          // 0..7

    __shared__ float    sm_w1[DSPARK_MARKOV_RANK];
    __shared__ float    sm_scores[DSPARK_SHORTLIST_K];
    __shared__ uint32_t sm_ids[DSPARK_SHORTLIST_K];
    __shared__ float    sm_red[8];
    __shared__ uint32_t sm_ri[8];

    __shared__ uint32_t sm_top_ids[DSPARK_TOPK_PER_PARENT];
    __shared__ float    sm_top_probs[DSPARK_TOPK_PER_PARENT];
    __shared__ float    sm_cur_conf;

    __shared__ DSparkDraftTree sm_tree;
    __shared__ uint32_t sm_child_cnt[DSPARK_MAX_TREE_NODES];
    __shared__ float    sm_node_conf[DSPARK_MAX_TREE_NODES];
    __shared__ SpecTreeFrontierSmem sm_fr;
    __shared__ SpecTreeExpandState  sm_exp;

    __shared__ uint32_t sm_beam_forks[DSPARK_MAX_BEAM_FORKS];
    __shared__ uint32_t sm_seed_ids[DSPARK_TOPK_PER_PARENT];
    __shared__ float    sm_seed_cal[DSPARK_TOPK_PER_PARENT];

    uint32_t B = params.budget_B;
    uint32_t W = params.width_W;
    // In EAGLE-2 / OPT-Tree adaptive mode, allow up to max(W, 4) children when W >= 2 so
    // joint path_prob dynamically decides depth vs width (W == 1 remains a strict chain).
    uint32_t W_eff = (params.adaptive && W >= 2u && W < 4u) ? 4u : W;
    uint32_t blk_sz = (params.block_size <= DSPARK_BLOCK_SIZE) ? params.block_size : DSPARK_BLOCK_SIZE;
    uint32_t D = (params.depth_D < blk_sz) ? params.depth_D : blk_sz;

    if (tid == 0u) {
        uint32_t* tp = reinterpret_cast<uint32_t*>(&sm_tree);
        for (uint32_t i = 0u; i < sizeof(DSparkDraftTree) / 4u; i++) tp[i] = 0u;
        for (uint32_t i = 0u; i < DSPARK_MAX_TREE_NODES; i++) {
            sm_child_cnt[i] = 0u;
            sm_node_conf[i] = -1.0f;
            sm_tree.parent_top1_tok[i] = 0xFFFFFFFFu;
            sm_tree.parent_margin[i]   = 0.0f;
            sm_tree.parent_feature[i]  = 0.0f;
            sm_tree.parent_cal_prob[i] = -1.0f;
        }

        sm_tree.root_kv_len = params.root_kv_len;
        sm_tree.num_nodes = 1u;
        sm_tree.tokens[0] = params.root_token;
        sm_tree.parents[0] = -1;
        sm_tree.depths[0] = 0u;
        sm_tree.ancestor_mask[0] = 1u;
        sm_tree.draft_prob[0] = 1.0f;
        sm_tree.path_prob[0] = 1.0f;
        sm_tree.beam_passes_used = params.ran_beam2 ? 2u : 1u;
        sm_fr.n = 0u;

#pragma unroll
        for (uint32_t i = 0u; i < DSPARK_MAX_BEAM_FORKS; i++) sm_beam_forks[i] = params.beam_forks[i];
#pragma unroll
        for (uint32_t i = 0u; i < DSPARK_TOPK_PER_PARENT; i++) {
            sm_seed_ids[i] = params.seed_ids[i];
            sm_seed_cal[i] = params.seed_cal[i];
        }

        if (B <= 1u || D == 0u) {
            sm_exp.active = 0u;
        } else if (params.ran_beam2 == 1u) {
            sm_node_conf[0] = (conf_w && base_conf && params.use_conf) ? params.root_conf : -1.0f;
            sm_tree.parent_top1_tok[0] = params.root_top1_tok;
            sm_tree.parent_margin[0]   = params.root_margin;
            sm_tree.parent_feature[0]  = params.root_feature;
            sm_tree.parent_cal_prob[0] = params.root_cal_prob;
            uint32_t seed_k = (W_eff < DSPARK_TOPK_PER_PARENT) ? W_eff : DSPARK_TOPK_PER_PARENT;
            for (uint32_t k = 0u; k < seed_k; k++) {
                uint32_t cid = sm_seed_ids[k];
                float cp = sm_seed_cal[k];
                if (cid >= params.full_vocab || cp <= 0.0f || sm_fr.n >= GPU_MAX_FRONTIER) continue;
                uint32_t br = 0u;
                for (uint32_t f = 0u; f < params.num_forks; f++) {
                    if (sm_beam_forks[f] == cid) { br = f; break; }
                }
                uint32_t slot = sm_fr.n++;
                sm_fr.par[slot]  = 0;
                sm_fr.tok[slot]  = cid;
                sm_fr.dep[slot]  = 1u;
                sm_fr.br[slot]   = br;
                sm_fr.cond[slot] = cp;
                sm_fr.path[slot] = cp;
                sm_fr.used[slot] = 0u;
            }
            spectree_pop_next_expand(params, B, W_eff, D, sm_tree, sm_child_cnt, sm_fr, sm_exp);
        } else {
            sm_exp.step      = 0u;
            sm_exp.par_tok   = params.root_token;
            sm_exp.par_idx   = 0;
            sm_exp.depth     = 0u;
            sm_exp.branch    = 0u;
            sm_exp.path_prob = 1.0f;
            sm_exp.active    = 1u;
        }
    }
    __syncthreads();

    while (sm_exp.active) {
        uint32_t step     = sm_exp.step;
        uint32_t prev_tok = (sm_exp.par_tok < DSPARK_VOCAB) ? sm_exp.par_tok : 0u;

        // 1) Load W1[prev_tok] (512 BF16) into SMEM + confidence Markov dot (first 256 threads)
        float conf_part = 0.0f;
        if (tid < 256u) {
            const __nv_bfloat16* w1p = markov_w1 + uint64_t(prev_tok) * DSPARK_MARKOV_RANK;
            float w1_lo = __bfloat162float(w1p[tid]);
            float w1_hi = __bfloat162float(w1p[tid + 256u]);
            sm_w1[tid]        = w1_lo;
            sm_w1[tid + 256u] = w1_hi;
            if (conf_w && base_conf) {
                const __nv_bfloat16* cw = conf_w + DSPARK_HIDDEN;
                conf_part = fmaf(w1_lo, __bfloat162float(cw[tid]),
                                 w1_hi * __bfloat162float(cw[tid + 256u]));
            }
        }
        __syncthreads();

        if (conf_w && base_conf) {
            float csum = block_sum_first256(conf_part, sm_red);
            if (tid == 0u) {
                float x = base_conf[step] + csum;
                sm_cur_conf = dspark_conf_sigmoid(x);
            }
        } else if (tid == 0u) {
            sm_cur_conf = -1.0f;
        }

        // 2) 128-Byte COALESCED dot(W1[prev_tok], W2[cand_id]): 8 threads per candidate (100% cache-line!)
#pragma unroll
        for (uint32_t pass = 0u; pass < 2u; pass++) {
            uint32_t cidx = grp + pass * 128u;
            uint32_t s_off = step * DSPARK_SHORTLIST_K + cidx;
            uint32_t cand_id = shortlist_ids[s_off];
            float base_v = shortlist_base[s_off];
            bool valid = (cand_id < DSPARK_VOCAB && base_v > -1e30f && isfinite(base_v));
            float dot = 0.0f;
            // W1 still feeds confidence. Avoid adding W2 twice on the first row.
            if (valid
                && !(step==0u && params.root_prebiased)
            ) {
                const uint4* w2_v4 = reinterpret_cast<const uint4*>(
                    markov_w2 + uint64_t(cand_id) * DSPARK_MARKOV_RANK);
#pragma unroll
                for (uint32_t chunk = 0u; chunk < 8u; chunk++) {
                    uint4 v4 = __ldg(w2_v4 + chunk * 8u + sub);
                    uint32_t d = chunk * 64u + sub * 8u;
                    __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v4.x);
                    __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v4.y);
                    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&v4.z);
                    __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&v4.w);
                    dot = fmaf(sm_w1[d + 0u], __bfloat162float(b0.x), dot);
                    dot = fmaf(sm_w1[d + 1u], __bfloat162float(b0.y), dot);
                    dot = fmaf(sm_w1[d + 2u], __bfloat162float(b1.x), dot);
                    dot = fmaf(sm_w1[d + 3u], __bfloat162float(b1.y), dot);
                    dot = fmaf(sm_w1[d + 4u], __bfloat162float(b2.x), dot);
                    dot = fmaf(sm_w1[d + 5u], __bfloat162float(b2.y), dot);
                    dot = fmaf(sm_w1[d + 6u], __bfloat162float(b3.x), dot);
                    dot = fmaf(sm_w1[d + 7u], __bfloat162float(b3.y), dot);
                }
            }
            // Unconditional 32-lane warp reduction so mixed-validity shortlists never diverge.
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            float raw_sc = valid ? (base_v + dot) : -1e38f;
            bool ok_sc = valid && isfinite(raw_sc) && raw_sc > -1e30f;
            float sc = ok_sc ? raw_sc : -1e38f;
            uint32_t out_id = ok_sc ? cand_id : 0xFFFFFFFFu;
            if (sub == 0u) {
                sm_scores[cidx] = sc;
                sm_ids[cidx]    = out_id;
            }
        }
        __syncthreads();

        // 3) Exact softmax over Top-256 shortlist (first 256 threads; all scores guaranteed finite)
        float my_sc = (tid < 256u) ? sm_scores[tid] : -1e38f;
        uint32_t my_id = (tid < 256u) ? sm_ids[tid] : 0xFFFFFFFFu;
        float zmax;
        uint32_t zmax_id;
        block_argmax_first256(my_sc, my_id, sm_red, sm_ri, zmax, zmax_id);
        float e = (tid < 256u && my_sc > -1e30f && isfinite(zmax)) ? expf(my_sc - zmax) : 0.0f;
        float sum_e = block_sum_first256(e, sm_red);
        float inv_sum = (sum_e > 0.0f && isfinite(sum_e)) ? (1.0f / sum_e) : 0.0f;

        // 4) Extract Top-8 sorted (id, softmax_prob) + zero-cost Top-2 logit margin in registers
        float top1_logit = -1e38f;
        float top2_logit = -1e38f;
        for (uint32_t k = 0u; k < DSPARK_TOPK_PER_PARENT; k++) {
            float bv;
            uint32_t bi;
            block_argmax_first256(my_sc, my_id, sm_red, sm_ri, bv, bi);
            if (tid == 0u) {
                sm_top_ids[k]   = bi;
                sm_top_probs[k] = (bv > -1e30f && isfinite(bv) && isfinite(zmax))
                    ? (expf(bv - zmax) * inv_sum) : 0.0f;
                if (k == 0u) top1_logit = bv;
                if (k == 1u) top2_logit = bv;
            }
            if (tid < 256u && my_id == bi) {
                my_sc = -1e38f;
                my_id = 0xFFFFFFFFu;
            }
        }

        // 5) Thread 0 computes Top-2 Margin + IRLS calibration, pushes W_eff children, pops next node!
        if (tid == 0u) {
            const bool is_greedy = !(params.gumbel_temp > 0.0f);
            const float raw_margin = is_greedy ? dspark_extract_top2_margin(top1_logit, top2_logit) : 0.0f;
            const bool has_conf = (conf_w && base_conf && params.use_conf &&
                                   sm_cur_conf > 0.0f && sm_cur_conf <= 1.0f);
            float eff_conf    = sm_cur_conf;
            float parent_feat = 0.0f;
            float parent_cal  = -1.0f;
            if (has_conf) {
                parent_feat = dspark_margin_feature(sm_cur_conf, raw_margin);
                if (params.use_margin_irls && is_greedy) {
                    parent_cal = dspark_irls_predict_raw(
                        parent_feat, sm_exp.depth, params.irls_slope, params.irls_intercepts);
                    eff_conf = parent_cal;
                }
            }

            gpu_calibrate_probs(sm_top_probs, DSPARK_TOPK_PER_PARENT, eff_conf, params.use_conf, params.adaptive);
            if (sm_exp.par_idx >= 0 && sm_exp.par_idx < int32_t(DSPARK_MAX_TREE_NODES)) {
                sm_node_conf[sm_exp.par_idx]            = has_conf ? eff_conf : -1.0f;
                sm_tree.parent_top1_tok[sm_exp.par_idx] = sm_top_ids[0];
                sm_tree.parent_margin[sm_exp.par_idx]   = raw_margin;
                sm_tree.parent_feature[sm_exp.par_idx]  = parent_feat;
                sm_tree.parent_cal_prob[sm_exp.par_idx] = parent_cal;
            }
            uint32_t ek = (W_eff < DSPARK_TOPK_PER_PARENT) ? W_eff : DSPARK_TOPK_PER_PARENT;
            for (uint32_t k = 0u; k < ek; k++) {
                uint32_t cid = sm_top_ids[k];
                float cp = sm_top_probs[k];
                if (cid >= params.full_vocab || cp <= 0.0f || sm_fr.n >= GPU_MAX_FRONTIER) continue;
                uint32_t slot = sm_fr.n++;
                uint32_t child_br = sm_exp.branch;
                if (params.ran_beam2 == 2u && sm_exp.depth == 0u) {
                    child_br = (cid == sm_beam_forks[0]) ? 1u : 0u;
                }
                sm_fr.par[slot]  = sm_exp.par_idx;
                sm_fr.tok[slot]  = cid;
                sm_fr.dep[slot]  = sm_exp.depth + 1u;
                sm_fr.br[slot]   = child_br;
                sm_fr.cond[slot] = cp;
                sm_fr.path[slot] = sm_exp.path_prob * cp;
                sm_fr.used[slot] = 0u;
            }
            spectree_pop_next_expand(params, B, W_eff, D, sm_tree, sm_child_cnt, sm_fr, sm_exp);
        }
        __syncthreads();
    }

    if (tid == 0u) spectree_finalize_step_conf(sm_tree, sm_node_conf);
    __syncthreads();

    const uint32_t* src = reinterpret_cast<const uint32_t*>(&sm_tree);
    uint32_t* dst = reinterpret_cast<uint32_t*>(out_tree);
    constexpr uint32_t WORDS = sizeof(DSparkDraftTree) / 4u;
    if (tid < WORDS) dst[tid] = src[tid];
}

__global__ __launch_bounds__(1024, 1)
void dspark_build_spectree_gpu_kernel(
    GpuTreeBuildParams params,
    const uint32_t* __restrict__ shortlist_ids,
    const float* __restrict__ shortlist_base,
    const __nv_bfloat16* __restrict__ markov_w1,
    const __nv_bfloat16* __restrict__ markov_w2,
    const __nv_bfloat16* __restrict__ conf_w,
    const float* __restrict__ base_conf,
    DSparkDraftTree* __restrict__ out_tree)
{
    dspark_build_spectree_gpu_impl(
        params, shortlist_ids, shortlist_base, markov_w1, markov_w2, conf_w, base_conf, out_tree);
}

__global__ __launch_bounds__(1024, 1)
void dspark_build_spectree_gpu_dev_kernel(
    const GpuTreeBuildParams* __restrict__ params_dev,
    const uint32_t* __restrict__ shortlist_ids,
    const float* __restrict__ shortlist_base,
    const __nv_bfloat16* __restrict__ markov_w1,
    const __nv_bfloat16* __restrict__ markov_w2,
    const __nv_bfloat16* __restrict__ conf_w,
    const float* __restrict__ base_conf,
    DSparkDraftTree* __restrict__ out_tree)
{
    __shared__ GpuTreeBuildParams sm_params;
    constexpr uint32_t P_WORDS = sizeof(GpuTreeBuildParams) / 4u;
    const uint32_t tid = threadIdx.x;
    if (tid < P_WORDS) {
        reinterpret_cast<uint32_t*>(&sm_params)[tid] =
            reinterpret_cast<const uint32_t*>(params_dev)[tid];
    }
    __syncthreads();
    dspark_build_spectree_gpu_impl(
        sm_params, shortlist_ids, shortlist_base, markov_w1, markov_w2, conf_w, base_conf, out_tree);
}

// ============================================================================
// 13-16. Batched Multi-Sequence DSpark Kernels (C=2..8, 0 spills!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dspark_taps5_quant_batched_kernel(
    const DSparkBatchTapRow* __restrict__ tap_rows,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    uint32_t num_rows,
    const uint32_t* __restrict__ num_rows_dev,
    uint32_t tap_col_offset,
    uint32_t total_k)
{
    uint32_t eff_rows = num_rows_dev ? (*num_rows_dev) : num_rows;
    if (eff_rows > num_rows) eff_rows = num_rows;
    uint32_t row = blockIdx.y;
    uint32_t blk = blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t kb_total = total_k >> 5u;
    if (row >= eff_rows || blk >= kb_total) return;

    uint32_t global_col = tap_col_offset + blk * 32u + lane;
    uint32_t tap_idx = global_col / DSPARK_HIDDEN;
    uint32_t tap_col = global_col - tap_idx * DSPARK_HIDDEN;
    const __nv_bfloat16* tp = (tap_idx < DSPARK_NUM_TAPS) ? tap_rows[row].p[tap_idx] : nullptr;
    float v = tp ? __bfloat162float(tp[tap_col]) : 0.0f;
    float amax = warp_max_f32(fabsf(v));
    uint32_t sb = act_scale_ue8m0(amax);
    out_q[uint64_t(row) * total_k + blk * 32u + lane] = quant_e4m3_byte(v, sb);
    if (lane == 0u) {
        out_s[uint64_t(row) * kb_total + blk] = static_cast<uint8_t>(sb);
    }
}

__global__ __launch_bounds__(256, 4)
void dspark_qk_norm_rope_scatter_kernel(
    __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ norm_w,
    const DSparkBatchTapRow* __restrict__ tap_rows,
    uint32_t M,
    const uint32_t* __restrict__ M_dev,
    uint32_t num_heads,
    uint32_t layer,
    uint32_t slot_kv_window,
    __nv_bfloat16* __restrict__ slot_k_slab,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ slot_v_slab)
{
    uint32_t M_eff = M_dev ? (*M_dev) : M;
    if (M_eff > M) M_eff = M;
    uint32_t row  = blockIdx.y;
    uint32_t head = blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= M_eff || head >= num_heads || slot_kv_window == 0u) return;

    uint64_t h_off = (uint64_t(row) * num_heads + head) * DSPARK_HEAD_DIM;
    float v0 = __bfloat162float(k_in[h_off + lane]);
    float v1 = __bfloat162float(k_in[h_off + lane + 32u]);

    float sq = warp_sum_f32(v0 * v0 + v1 * v1);
    float inv = rsqrtf(sq * (1.0f / float(DSPARK_HEAD_DIM)) + DSPARK_RMS_EPS);
    float y0 = v0 * inv * __bfloat162float(norm_w[lane]);
    float y1 = v1 * inv * __bfloat162float(norm_w[lane + 32u]);

    uint32_t slot_id = tap_rows[row].slot_id;
    uint32_t pos     = tap_rows[row].abs_pos;
    float freq = powf(DSPARK_ROPE_THETA, -float(2u * lane) * (1.0f / float(DSPARK_HEAD_DIM)));
    float ang  = float(pos) * freq;
    float s, c;
    sincosf(ang, &s, &c);
    __nv_bfloat16 r0 = __float2bfloat16_rn(y0 * c - y1 * s);
    __nv_bfloat16 r1 = __float2bfloat16_rn(y1 * c + y0 * s);

    k_in[h_off + lane]       = r0;
    k_in[h_off + lane + 32u] = r1;

    uint32_t ring = pos % slot_kv_window;
    uint64_t tok_base = (uint64_t(slot_id) * DSPARK_NUM_LAYERS + layer) * slot_kv_window + ring;
    uint64_t c_off = (tok_base * num_heads + head) * DSPARK_HEAD_DIM;
    slot_k_slab[c_off + lane]       = r0;
    slot_k_slab[c_off + lane + 32u] = r1;
    if (v_in && slot_v_slab) {
        slot_v_slab[c_off + lane]       = v_in[h_off + lane];
        slot_v_slab[c_off + lane + 32u] = v_in[h_off + lane + 32u];
    }
}

__global__ __launch_bounds__(64, 4)
void dspark_gqa_causal_quant_batched_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ slot_k_slab,
    const __nv_bfloat16* __restrict__ slot_v_slab,
    uint32_t layer,
    uint32_t slot_kv_window,
    const DSparkBatchGqaDesc* __restrict__ gqa_descs,
    const uint32_t* __restrict__ row_to_req,
    const uint32_t* __restrict__ blk_pos,
    uint32_t M_blk,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s)
{
    uint32_t row  = blockIdx.y;
    uint32_t qh   = blockIdx.x * 2u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= M_blk || qh >= q_heads) return;

    uint32_t req = row_to_req[row];
    DSparkBatchGqaDesc desc = gqa_descs[req];
    uint32_t kvh      = qh / (q_heads / kv_heads);
    uint32_t br_base  = desc.row_start;
    uint32_t r_in_br  = row - br_base;
    uint32_t q_pos    = blk_pos[row];
    uint32_t kv_len_e = desc.ctx_kv_len;
    uint32_t kv_min_e = desc.ctx_kv_min;

    uint64_t q_off = (uint64_t(row) * q_heads + qh) * DSPARK_HEAD_DIM;
    constexpr float SCALE = 0.125f;
    float q0 = __bfloat162float(q[q_off + lane]) * SCALE;
    float q1 = __bfloat162float(q[q_off + lane + 32u]) * SCALE;

    float m = -1e38f;
    float d = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    // 1) Isolated committed context KV in slot ring [win_lo .. ctx_hi)
    uint32_t win_lo = (q_pos + 1u > DSPARK_SLIDING_WINDOW) ? (q_pos + 1u - DSPARK_SLIDING_WINDOW) : 0u;
    uint32_t ctx_hi = (kv_len_e < q_pos + 1u) ? kv_len_e : (q_pos + 1u);
    if (slot_kv_window > 0u && kv_len_e > slot_kv_window) {
        uint32_t oldest = kv_len_e - slot_kv_window;
        if (win_lo < oldest) win_lo = oldest;
    }
    if (win_lo < kv_min_e) win_lo = kv_min_e;

    const uint64_t slot_layer_base = (uint64_t(desc.slot_id) * DSPARK_NUM_LAYERS + layer) * slot_kv_window;
    for (uint32_t t = win_lo; t < ctx_hi; t++) {
        uint32_t ring = t % slot_kv_window;
        uint64_t kv_off = ((slot_layer_base + ring) * kv_heads + kvh) * DSPARK_HEAD_DIM;
        float k0 = __bfloat162float(slot_k_slab[kv_off + lane]);
        float k1 = __bfloat162float(slot_k_slab[kv_off + lane + 32u]);
        float sc = warp_sum_f32(q0 * k0 + q1 * k1);

        float m_new = fmaxf(m, sc);
        float alpha = (m > -1e30f) ? expf(m - m_new) : 0.0f;
        float w = expf(sc - m_new);
        o0 = fmaf(o0, alpha, w * __bfloat162float(slot_v_slab[kv_off + lane]));
        o1 = fmaf(o1, alpha, w * __bfloat162float(slot_v_slab[kv_off + lane + 32u]));
        d = fmaf(d, alpha, w);
        m = m_new;
    }

    // 2) Same-request causal ephemeral block KV [0 .. r_in_br] (strictly isolated across streams)
    for (uint32_t j = 0u; j <= r_in_br; j++) {
        uint32_t brow  = br_base + j;
        uint32_t k_pos = blk_pos[brow];
        if (k_pos < win_lo || k_pos > q_pos) continue;
        uint64_t kv_off = (uint64_t(brow) * kv_heads + kvh) * DSPARK_HEAD_DIM;
        float k0 = __bfloat162float(k_blk[kv_off + lane]);
        float k1 = __bfloat162float(k_blk[kv_off + lane + 32u]);
        float sc = warp_sum_f32(q0 * k0 + q1 * k1);

        float m_new = fmaxf(m, sc);
        float alpha = (m > -1e30f) ? expf(m - m_new) : 0.0f;
        float w = expf(sc - m_new);
        o0 = fmaf(o0, alpha, w * __bfloat162float(v_blk[kv_off + lane]));
        o1 = fmaf(o1, alpha, w * __bfloat162float(v_blk[kv_off + lane + 32u]));
        d = fmaf(d, alpha, w);
        m = m_new;
    }

    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    o0 *= inv_d;
    o1 *= inv_d;

    uint32_t out_width = q_heads * DSPARK_HEAD_DIM;
    uint32_t kb_total  = out_width >> 5u;
    uint64_t out_base  = uint64_t(row) * out_width + uint64_t(qh) * DSPARK_HEAD_DIM;

    float amax0 = warp_max_f32(fabsf(o0));
    uint32_t sb0 = act_scale_ue8m0(amax0);
    out_q[out_base + lane] = quant_e4m3_byte(o0, sb0);
    if (lane == 0u) out_s[uint64_t(row) * kb_total + qh * 2u] = static_cast<uint8_t>(sb0);

    float amax1 = warp_max_f32(fabsf(o1));
    uint32_t sb1 = act_scale_ue8m0(amax1);
    out_q[out_base + 32u + lane] = quant_e4m3_byte(o1, sb1);
    if (lane == 0u) out_s[uint64_t(row) * kb_total + qh * 2u + 1u] = static_cast<uint8_t>(sb1);
}

__global__ __launch_bounds__(1024, 1)
void dspark_build_spectree_gpu_batched_kernel(
    const GpuTreeBuildParams* __restrict__ params_arr,
    uint32_t num_reqs,
    const uint32_t* __restrict__ shortlist_ids,
    const float* __restrict__ shortlist_base,
    const __nv_bfloat16* __restrict__ markov_w1,
    const __nv_bfloat16* __restrict__ markov_w2,
    const __nv_bfloat16* __restrict__ conf_w,
    const float* __restrict__ base_conf,
    DSparkDraftTree* __restrict__ out_trees)
{
    uint32_t q = blockIdx.x;
    if (q >= num_reqs) return;
    __shared__ GpuTreeBuildParams sm_params;
    constexpr uint32_t P_WORDS = sizeof(GpuTreeBuildParams) / 4u;
    const uint32_t tid = threadIdx.x;
    if (tid < P_WORDS) {
        reinterpret_cast<uint32_t*>(&sm_params)[tid] =
            reinterpret_cast<const uint32_t*>(params_arr + q)[tid];
    }
    __syncthreads();
    const uint32_t row_off = sm_params.shortlist_row_offset;
    dspark_build_spectree_gpu_impl(
        sm_params,
        shortlist_ids  + uint64_t(row_off) * DSPARK_SHORTLIST_K,
        shortlist_base + uint64_t(row_off) * DSPARK_SHORTLIST_K,
        markov_w1, markov_w2, conf_w,
        base_conf ? (base_conf + row_off) : nullptr,
        out_trees + q);
}

// ============================================================================
// 17. Coupled Gumbel-Max Shortlist Perturbation (T > 0 drafting, draft-only => lossless)
//     Philox4x32-10 counter layout is identical to the target sampler
//     (ctr = {id, pos_lo, pos_hi, 0}, key = {seed_lo, seed_hi}, 52-bit uniform).
// ============================================================================
__device__ __forceinline__ double coupled_philox_gumbel(uint32_t seed_lo, uint32_t seed_hi,
                                                        uint64_t pos, uint32_t id)
{
    uint32_t c0 = id, c1 = uint32_t(pos), c2 = uint32_t(pos >> 32u), c3 = 0u;
    uint32_t k0 = seed_lo, k1 = seed_hi;
#pragma unroll
    for (int r = 0; r < 10; r++) {
        const uint64_t p0 = uint64_t(0xD2511F53u) * uint64_t(c0);
        const uint64_t p1 = uint64_t(0xCD9E8D57u) * uint64_t(c2);
        const uint32_t n0 = uint32_t(p1 >> 32u) ^ c1 ^ k0;
        const uint32_t n1 = uint32_t(p1);
        const uint32_t n2 = uint32_t(p0 >> 32u) ^ c3 ^ k1;
        const uint32_t n3 = uint32_t(p0);
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint64_t bits = (uint64_t(c0) << 20u) ^ (uint64_t(c1) >> 12u);
    const double u = (double(bits & ((1ull << 52u) - 1ull)) + 0.5) * (1.0 / double(1ull << 52u));
    return -log(-log(u));
}

__device__ __forceinline__ void coupled_gumbel_perturb_row(
    float temp, uint32_t seed_lo, uint32_t seed_hi, uint64_t pos,
    const uint32_t* __restrict__ ids, float* __restrict__ vals)
{
    for (uint32_t k = threadIdx.x; k < DSPARK_SHORTLIST_K; k += blockDim.x) {
        const uint32_t id = ids[k];
        const float v = vals[k];
        if (id >= DSPARK_VOCAB || !(v > -1e30f)) continue;
        const double g = coupled_philox_gumbel(seed_lo, seed_hi, pos, id);
        vals[k] = v + float(double(temp) * g);
    }
}

__global__ __launch_bounds__(256, 4)
void dspark_coupled_gumbel_shortlist_kernel(
    GpuTreeBuildParams params,
    const uint32_t* __restrict__ shortlist_ids,
    float* __restrict__ shortlist_vals)
{
    const float temp = params.gumbel_temp;
    if (!(temp > 0.0f) || !isfinite(temp)) return;
    const uint32_t blk = (params.block_size > 0u) ? params.block_size : 1u;
    const uint32_t r   = blockIdx.x;
    const uint64_t row = uint64_t(params.shortlist_row_offset) + r;
    const uint64_t pos = uint64_t(params.root_kv_len) + uint64_t(r % blk);
    coupled_gumbel_perturb_row(temp, params.gumbel_seed_lo, params.gumbel_seed_hi, pos,
                               shortlist_ids + row * DSPARK_SHORTLIST_K,
                               shortlist_vals + row * DSPARK_SHORTLIST_K);
}

__global__ __launch_bounds__(256, 4)
void dspark_coupled_gumbel_shortlist_batched_kernel(
    const GpuTreeBuildParams* __restrict__ params_arr,
    uint32_t num_reqs,
    const uint32_t* __restrict__ shortlist_ids,
    float* __restrict__ shortlist_vals)
{
    const uint32_t q = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (q >= num_reqs) return;
    const GpuTreeBuildParams* gp = params_arr + q;
    const float temp = gp->gumbel_temp;
    if (!(temp > 0.0f) || !isfinite(temp) || r >= gp->block_size) return;
    const uint64_t row = uint64_t(gp->shortlist_row_offset) + r;
    if (row >= DSPARK_MAX_TREE_NODES) return;
    const uint64_t pos = uint64_t(gp->root_kv_len) + uint64_t(r);
    coupled_gumbel_perturb_row(temp, gp->gumbel_seed_lo, gp->gumbel_seed_hi, pos,
                               shortlist_ids + row * DSPARK_SHORTLIST_K,
                               shortlist_vals + row * DSPARK_SHORTLIST_K);
}

}  // namespace

// ============================================================================
// Launcher Definitions
// ============================================================================
void launch_dspark_taps5_quant(
    const __nv_bfloat16* tap0, const __nv_bfloat16* tap1,
    const __nv_bfloat16* tap2, const __nv_bfloat16* tap3,
    const __nv_bfloat16* tap4,
    uint8_t* out_q, uint8_t* out_s,
    uint32_t num_rows, uint32_t tap_col_offset, uint32_t total_k,
    cudaStream_t stream)
{
    if (num_rows == 0u || total_k == 0u) return;
    TapPtrs5 tp{{tap0, tap1, tap2, tap3, tap4}};
    dim3 g(((total_k >> 5u) + 7u) / 8u, num_rows);
    dspark_taps5_quant_kernel<<<g, 256, 0, stream>>>(
        tp, out_q, out_s, num_rows, tap_col_offset, total_k);
}

void launch_dspark_act_quant(
    const __nv_bfloat16* x, uint8_t* out_q, uint8_t* out_s,
    uint32_t M, uint32_t K, cudaStream_t stream)
{
    if (M == 0u || K == 0u) return;
    dim3 g(((K >> 5u) + 7u) / 8u, M);
    dspark_act_quant_kernel<<<g, 256, 0, stream>>>(x, out_q, out_s, M, K);
}

void launch_dspark_act_quant_state(
    const __nv_bfloat16* x, uint8_t* out_q, uint8_t* out_s,
    const KimiStepState* d_state, uint32_t max_m, uint32_t K, cudaStream_t stream)
{
    if (max_m == 0u || K == 0u) return;
    if (max_m > 16u) max_m = 16u;
    dim3 g(((K >> 5u) + 7u) / 8u, max_m);
    dspark_act_quant_state_kernel<<<g, 256, 0, stream>>>(x, out_q, out_s, d_state, max_m, K);
}

void launch_dspark_embed_gather(
    const __nv_bfloat16* embed_table, const uint32_t* token_ids,
    __nv_bfloat16* out_h, uint32_t M, cudaStream_t stream)
{
    if (M == 0u) return;
    dim3 g((DSPARK_HIDDEN / 8u + 255u) / 256u, M);
    dspark_embed_gather_kernel<<<g, 256, 0, stream>>>(embed_table, token_ids, out_h, M);
}

void launch_dspark_rmsnorm_quant(
    const __nv_bfloat16* x_in, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out_bf16, uint8_t* out_q, uint8_t* out_s,
    uint32_t M, uint32_t D, cudaStream_t stream, const uint32_t* M_dev)
{
    if (M == 0u) return;
    dspark_rmsnorm_quant_kernel<false><<<M, 256, 0, stream>>>(x_in, norm_w, out_bf16, out_q, out_s, M, D, M_dev);
}

void launch_pack_draft_head(const uint8_t* weights, const uint8_t* scales, uint4* packed,
                            uint16_t* params, uint32_t vocab, cudaStream_t stream) {
    const auto groups = vocab * (DSPARK_HIDDEN / 32);
    pack_draft_int4<<<(groups + 7) / 8, 256, 0, stream>>>(weights, scales, packed, params, groups);
}

void launch_draft_int4_head(const uint4* weights, const uint16_t* params, const uint8_t* x,
                            const uint8_t* scales, int8_t* act, float2* factors, __nv_bfloat16* out,
                            uint32_t rows, uint32_t vocab, cudaStream_t stream) {
    draft_int8_activations<<<rows * (DSPARK_HIDDEN / 256), 256, 0, stream>>>(x, scales, act, factors, rows);
    // Adjacent CTAs share the same packed weights in L2 for wider batches.
    const dim3 grid((rows + 3) / 4, (vocab + 3) / 4);
    const auto* a = reinterpret_cast<const int*>(act);
    if (rows == 1) draft_int4_gemv<1><<<grid, 128, 0, stream>>>(weights, params, a, factors, out, vocab, rows);
    else if (rows == 2) draft_int4_gemv<2><<<grid, 128, 0, stream>>>(weights, params, a, factors, out, vocab, rows);
    else draft_int4_gemv<4><<<grid, 128, 0, stream>>>(weights, params, a, factors, out, vocab, rows);
}

cudaError_t draft_int4_head_local_bytes(size_t* bytes) {
    cudaFuncAttributes attr{};
    auto activation_err = cudaFuncGetAttributes(&attr, draft_int8_activations);
    if (activation_err != cudaSuccess) return activation_err;
    *bytes = attr.localSizeBytes;
    for (auto kernel : {draft_int4_gemv<1>, draft_int4_gemv<2>, draft_int4_gemv<4>}) {
        auto err = cudaFuncGetAttributes(&attr, kernel);
        if (err != cudaSuccess) return err;
        if (attr.localSizeBytes > *bytes) *bytes = attr.localSizeBytes;
    }
    return cudaSuccess;
}

namespace {

template <bool kW6>
void launch_dspark_a8_gemv(
    const uint8_t* xq, const uint8_t* xs,
    const Mxfp8Seg* segs, uint32_t num_segs,
    uint32_t M, uint32_t K, cudaStream_t stream, const uint32_t* M_dev)
{
    if (M == 0u || num_segs == 0u || K == 0u) return;
    uint32_t kb = K >> 5u;
    uint32_t raw_rows = 0u;
    for (uint32_t i = 0u; i < num_segs; i++) raw_rows += segs[i].N;
    bool use_fine = (raw_rows <= 1536u && K >= 2048u);
    uint32_t rows_cta = use_fine ? 8u : 16u;

    for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
        uint32_t mc = (M - m0 > 16u) ? 16u : (M - m0);
        const uint32_t* mdev_chunk = (M <= 16u) ? M_dev : nullptr;
        Mxfp8SegPack sp{};
        sp.num = num_segs;
        sp.row0[0] = 0u;
        for (uint32_t i = 0u; i < num_segs; i++) {
            sp.s[i] = segs[i];
            sp.s[i].out = segs[i].out + uint64_t(m0) * segs[i].N;
            uint32_t aligned = ((segs[i].N + rows_cta - 1u) / rows_cta) * rows_cta;
            sp.row0[i + 1u] = sp.row0[i] + aligned;
        }
        uint32_t grid_x = sp.row0[num_segs] / rows_cta;
        if (grid_x == 0u) continue;
        if (use_fine) {
            dspark_a8_gemv_kernel<1, 1, 4, 2, 4, kW6><<<grid_x, 128, 0, stream>>>(
                xq + uint64_t(m0) * K, xs + uint64_t(m0) * kb, sp, mc, K, mdev_chunk);
        } else {
            dspark_a8_gemv_kernel<1, 2, 4, 4, 2, kW6><<<grid_x, 256, 0, stream>>>(
                xq + uint64_t(m0) * K, xs + uint64_t(m0) * kb, sp, mc, K, mdev_chunk);
        }
    }
}

}  // namespace

void launch_dspark_mxfp8_gemv(
    const uint8_t* xq, const uint8_t* xs,
    const Mxfp8Seg* segs, uint32_t num_segs,
    uint32_t M, uint32_t K, cudaStream_t stream, const uint32_t* M_dev)
{
    launch_dspark_a8_gemv<false>(xq, xs, segs, num_segs, M, K, stream, M_dev);
}

void launch_dspark_w6a8_gemv(
    const uint8_t* xq, const uint8_t* xs,
    const Mxfp8Seg* segs, uint32_t num_segs,
    uint32_t M, uint32_t K, cudaStream_t stream, const uint32_t* M_dev)
{
    launch_dspark_a8_gemv<true>(xq, xs, segs, num_segs, M, K, stream, M_dev);
}


void launch_dspark_mxfp8_gemv_kslice(
    const uint8_t* xq,
    const uint8_t* xs,
    const uint8_t* w_fc_slice,
    const uint8_t* s_fc_slice,
    float* acc_f32,
    __nv_bfloat16* out_bf16,
    const KimiStepState* d_state,
    uint32_t max_m,
    uint32_t N_rows,
    uint32_t K_slice,
    uint32_t K_full,
    uint32_t k_off,
    uint32_t mode,
    cudaStream_t stream)
{
    if (max_m == 0u || N_rows == 0u || K_slice == 0u || K_full == 0u) return;
    if (max_m > 16u) max_m = 16u;
    if (N_rows <= 1536u && K_slice >= 2048u) {
        uint32_t grid_x = (N_rows + 7u) / 8u;
        dspark_mxfp8_gemv_kslice_kernel<1, 1, 4, 2, 4><<<grid_x, 128, 0, stream>>>(
            xq, xs, w_fc_slice, s_fc_slice, acc_f32, out_bf16,
            d_state, max_m, N_rows, K_slice, K_full, k_off, mode);
    } else {
        uint32_t grid_x = (N_rows + 15u) / 16u;
        dspark_mxfp8_gemv_kslice_kernel<1, 2, 4, 4, 2><<<grid_x, 256, 0, stream>>>(
            xq, xs, w_fc_slice, s_fc_slice, acc_f32, out_bf16,
            d_state, max_m, N_rows, K_slice, K_full, k_off, mode);
    }
}

void launch_dspark_swiglu_quant(
    const __nv_bfloat16* gate, const __nv_bfloat16* up,
    uint8_t* out_q, uint8_t* out_s,
    uint32_t M, uint32_t width, cudaStream_t stream)
{
    if (M == 0u || width == 0u) return;
    dim3 g(((width >> 5u) + 7u) / 8u, M);
    dspark_swiglu_quant_kernel<<<g, 256, 0, stream>>>(gate, up, out_q, out_s, M, width);
}

void launch_dspark_add_residual(
    __nv_bfloat16* dst, const __nv_bfloat16* delta,
    uint32_t M, uint32_t D, cudaStream_t stream)
{
    if (M == 0u || D == 0u) return;
    uint32_t pairs = (D + 1u) >> 1u;
    dim3 g((pairs + 255u) / 256u, M);
    dspark_add_residual_kernel<<<g, 256, 0, stream>>>(dst, delta, M, D);
}

void launch_dspark_qk_norm_rope(
    __nv_bfloat16* q_or_k, const __nv_bfloat16* norm_w, const uint32_t* positions,
    uint32_t M, uint32_t num_heads,
    __nv_bfloat16* kv_cache_k, const __nv_bfloat16* v_in, __nv_bfloat16* kv_cache_v,
    uint32_t cache_cap, cudaStream_t stream, uint32_t pos_base, const uint32_t* pos_base_dev,
    const uint32_t* M_dev)
{
    if (M == 0u || num_heads == 0u) return;
    dim3 g((num_heads + 7u) / 8u, M);
    dspark_qk_norm_rope_kernel<<<g, 256, 0, stream>>>(
        q_or_k, norm_w, positions, pos_base, pos_base_dev, M, M_dev, num_heads,
        kv_cache_k, v_in, kv_cache_v, cache_cap);
}

void launch_dspark_gqa_causal_quant(
    const __nv_bfloat16* q, const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
    const __nv_bfloat16* k_ctx_cache, const __nv_bfloat16* v_ctx_cache,
    const uint32_t* blk_positions,
    uint32_t ctx_kv_len, uint32_t cache_cap,
    uint32_t num_branches, uint32_t branch_len,
    uint32_t q_heads, uint32_t kv_heads,
    uint8_t* out_q, uint8_t* out_s, cudaStream_t stream, uint32_t ctx_kv_min,
    const uint32_t* ctx_kv_len_dev, const uint32_t* ctx_kv_min_dev)
{
    uint32_t M_blk = num_branches * branch_len;
    if (M_blk == 0u || q_heads == 0u) return;
    dim3 g((q_heads + 1u) / 2u, M_blk);
    dspark_gqa_causal_quant_kernel<<<g, 64, 0, stream>>>(
        q, k_blk, v_blk, k_ctx_cache, v_ctx_cache, blk_positions,
        ctx_kv_len, ctx_kv_min, ctx_kv_len_dev, ctx_kv_min_dev, cache_cap,
        num_branches, branch_len, q_heads, kv_heads, out_q, out_s);
}

// The full-vocabulary prior is a deterministic function of frozen Markov weights.
// Estimate the scale of positive logit corrections by a fixed strided sweep of W1.
// It affects *nomination only* for non-root drafts and is removed after TP merge.
__global__ void ast_sift_maximum(const __nv_bfloat16* __restrict__ a,
                                  const __nv_bfloat16* __restrict__ b, float* __restrict__ prior) {
    constexpr unsigned candidates = 256u;
    constexpr float scale = .4200321f;
    static_assert(DSPARK_VOCAB == 163840u && DSPARK_MARKOV_RANK == 512u);
    const unsigned j = blockIdx.x;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    __shared__ float maxima[8];
    float col[16];
    #pragma unroll
    for (unsigned k=0; k<16u; ++k)
        col[k] = __bfloat162float(b[uint64_t(j)*512u+k*32u+lane]);
    float best = -1.e30f;
    for (unsigned i=warp; i<candidates; i+=8u) {
        float s = 0.f;
        const auto* row = a + uint64_t(i)*40u*512u;
        #pragma unroll
        for (unsigned k=0; k<16u; ++k)
            s = fmaf(col[k], __bfloat162float(row[k*32u+lane]), s);
        #pragma unroll
        for (unsigned k=16u; k>0u; k>>=1u) s += __shfl_xor_sync(0xffffffffu, s, k);
        best = fmaxf(best, s);
    }
    if (lane==0u) maxima[warp]=best;
    __syncthreads();
    if (threadIdx.x==0u) {
        #pragma unroll
        for (unsigned k=1u; k<8u; ++k) best = fmaxf(best, maxima[k]);
        const float q = scale * __bfloat162float(__float2bfloat16_rn(best));
        prior[j] = isfinite(q) ? fminf(32.f,fmaxf(-32.f,q)) : 0.f;
    }
}
void ast_sift_init(const __nv_bfloat16* a,const __nv_bfloat16* b,float* prior,cudaStream_t stream) {
    ast_sift_maximum<<<DSPARK_VOCAB,256,0,stream>>>(a,b,prior);
}
__global__ void ast_sift_extra(const DSparkGraphState* __restrict__ state,
                                 const __nv_bfloat16* __restrict__ logits,
                                 const float* __restrict__ prior, float* __restrict__ scores,
                                 unsigned offset,unsigned count) {
    const unsigned j = blockIdx.x*256u+threadIdx.x;
    if (j>=count) return;
    const uint64_t i = uint64_t(blockIdx.y+1u)*count+j;
    const float x = __bfloat162float(logits[i]);
    scores[i] = state->tree_params.root_prebiased ? x+prior[offset+j] : x;
}
void ast_sift_score(const DSparkGraphState* state, const __nv_bfloat16* logits,
                    const float* prior,float* scores,unsigned offset,unsigned count,unsigned rows,cudaStream_t stream) {
    if (rows>1u && count)
        ast_sift_extra<<<dim3((count+255u)/256u,rows-1u),256,0,stream>>>(state,logits,prior,scores,offset,count);
}
__global__ void ast_sift_reset(const DSparkGraphState* __restrict__ state,
                                 const uint32_t* __restrict__ ids,float* __restrict__ vals,
                                 const float* __restrict__ prior) {
    static_assert(DSPARK_SHORTLIST_K == 256);
    if (!state->tree_params.root_prebiased) return;
    const unsigned i=(1u+blockIdx.x)*256u+threadIdx.x;
    if (ids[i]<DSPARK_VOCAB && vals[i]>-1.e30f)
        vals[i]=__bfloat162float(__float2bfloat16_rn(vals[i]-prior[ids[i]]));
}
void ast_sift_undo(const DSparkGraphState* state,const uint32_t* ids,float* vals,
                   const float* prior,unsigned rows,cudaStream_t stream) {
    if (rows>1u) ast_sift_reset<<<rows-1u,256,0,stream>>>(state,ids,vals,prior);
}
void launch_root_markov(const DSparkGraphState* state, const __nv_bfloat16* logits,
                        const __nv_bfloat16* w1, const __nv_bfloat16* w2,
                        uint32_t offset, uint32_t count, float* scores, cudaStream_t stream) {
    if (count) root_markov_kernel<<<(count+31u)/32u,256,0,stream>>>(
        state,logits,w1,w2,offset,count,scores);
}
void launch_dspark_vocab_top256(
    const __nv_bfloat16* logits, uint32_t M, uint32_t vocab_offset, uint32_t local_vocab,
    uint32_t* stage1_ids, float* stage1_vals, float* stage1_max, float* stage1_sum,
    uint32_t* out_ids, float* out_vals, float* out_lse, cudaStream_t stream
    , const float* root_scores
    )
{
    if (M == 0u || local_vocab == 0u) return;
    dim3 g1(TOP256_CTAS, M);
    dspark_vocab_top256_stage1_kernel<<<g1, 256, 0, stream>>>(
        logits, M, vocab_offset, local_vocab, stage1_ids, stage1_vals, stage1_max, stage1_sum
        , root_scores
        );
    dspark_vocab_top256_stage2_kernel<<<M, 256, 0, stream>>>(
        stage1_ids, stage1_vals, stage1_max, stage1_sum, M, out_ids, out_vals, out_lse);
}

void launch_dspark_conf_base(
    const __nv_bfloat16* draft_h, const __nv_bfloat16* conf_w, const __nv_bfloat16* conf_b,
    float* out_base_conf, uint32_t M, cudaStream_t stream)
{
    if (M == 0u || !conf_w) return;
    dspark_conf_base_kernel<<<M, 256, 0, stream>>>(draft_h, conf_w, conf_b, out_base_conf, M);
}

void launch_dspark_markov_shortlist_batch(
    const MarkovQuery* queries, uint32_t num_queries,
    const uint32_t* shortlist_ids, const float* shortlist_base,
    const __nv_bfloat16* markov_w1, const __nv_bfloat16* markov_w2,
    const __nv_bfloat16* conf_w, const float* base_conf,
    uint32_t* out_top_ids, float* out_top_logits, float* out_top_probs, float* out_conf,
    cudaStream_t stream)
{
    if (num_queries == 0u) return;
    dspark_markov_shortlist_batch_kernel<<<num_queries, 256, 0, stream>>>(
        queries, num_queries, shortlist_ids, shortlist_base,
        markov_w1, markov_w2, conf_w, base_conf,
        out_top_ids, out_top_logits, out_top_probs, out_conf);
}

void launch_dspark_build_spectree_gpu(
    const GpuTreeBuildParams& params,
    const uint32_t* shortlist_ids, const float* shortlist_base,
    const __nv_bfloat16* markov_w1, const __nv_bfloat16* markov_w2,
    const __nv_bfloat16* conf_w, const float* base_conf,
    DSparkDraftTree* out_tree_dev,
    cudaStream_t stream)
{
    dspark_build_spectree_gpu_kernel<<<1, 1024, 0, stream>>>(
        params, shortlist_ids, shortlist_base, markov_w1, markov_w2, conf_w, base_conf, out_tree_dev);
}

void launch_dspark_coupled_gumbel_shortlist(
    const GpuTreeBuildParams& params, uint32_t num_rows,
    const uint32_t* shortlist_ids, float* shortlist_vals, cudaStream_t stream)
{
    if (num_rows == 0u || !(params.gumbel_temp > 0.0f) || !shortlist_ids || !shortlist_vals) return;
    dspark_coupled_gumbel_shortlist_kernel<<<num_rows, 256, 0, stream>>>(
        params, shortlist_ids, shortlist_vals);
}

void launch_dspark_coupled_gumbel_shortlist_batched(
    const GpuTreeBuildParams* params_arr_dev, uint32_t num_reqs,
    const uint32_t* shortlist_ids, float* shortlist_vals, cudaStream_t stream)
{
    if (num_reqs == 0u || !params_arr_dev || !shortlist_ids || !shortlist_vals) return;
    dim3 g(num_reqs, DSPARK_BLOCK_SIZE);
    dspark_coupled_gumbel_shortlist_batched_kernel<<<g, 256, 0, stream>>>(
        params_arr_dev, num_reqs, shortlist_ids, shortlist_vals);
}

void launch_dspark_build_spectree_gpu_dev(
    const GpuTreeBuildParams* params_dev,
    const uint32_t* shortlist_ids, const float* shortlist_base,
    const __nv_bfloat16* markov_w1, const __nv_bfloat16* markov_w2,
    const __nv_bfloat16* conf_w, const float* base_conf,
    DSparkDraftTree* out_tree_dev,
    cudaStream_t stream)
{
    dspark_build_spectree_gpu_dev_kernel<<<1, 1024, 0, stream>>>(
        params_dev, shortlist_ids, shortlist_base, markov_w1, markov_w2, conf_w, base_conf, out_tree_dev);
}

void launch_dspark_projected_taps(const DSparkBatchTapRow* rows, const __nv_bfloat16* norm,
                                  uint8_t* q, uint8_t* scales, uint32_t count, cudaStream_t stream)
{
    dspark_rmsnorm_quant_kernel<true><<<count, 256, 0, stream>>>(
        nullptr, norm, nullptr, q, scales, count, DSPARK_HIDDEN, nullptr, rows);
}

void launch_dspark_taps5_quant_batched(
    const DSparkBatchTapRow* tap_rows_dev,
    uint8_t* out_q, uint8_t* out_s,
    uint32_t num_rows, uint32_t tap_col_offset, uint32_t total_k,
    cudaStream_t stream, const uint32_t* num_rows_dev)
{
    if (num_rows == 0u || total_k == 0u) return;
    dim3 g(((total_k >> 5u) + 7u) / 8u, num_rows);
    dspark_taps5_quant_batched_kernel<<<g, 256, 0, stream>>>(
        tap_rows_dev, out_q, out_s, num_rows, num_rows_dev, tap_col_offset, total_k);
}

void launch_dspark_qk_norm_rope_scatter(
    __nv_bfloat16* k_in, const __nv_bfloat16* norm_w,
    const DSparkBatchTapRow* tap_rows_dev,
    uint32_t M, uint32_t num_heads, uint32_t layer, uint32_t slot_kv_window,
    __nv_bfloat16* slot_k_slab, const __nv_bfloat16* v_in, __nv_bfloat16* slot_v_slab,
    cudaStream_t stream, const uint32_t* M_dev)
{
    if (M == 0u || num_heads == 0u || slot_kv_window == 0u) return;
    dim3 g((num_heads + 7u) / 8u, M);
    dspark_qk_norm_rope_scatter_kernel<<<g, 256, 0, stream>>>(
        k_in, norm_w, tap_rows_dev, M, M_dev, num_heads, layer, slot_kv_window,
        slot_k_slab, v_in, slot_v_slab);
}

void launch_dspark_gqa_causal_quant_batched(
    const __nv_bfloat16* q, const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
    const __nv_bfloat16* slot_k_slab, const __nv_bfloat16* slot_v_slab,
    uint32_t layer, uint32_t slot_kv_window,
    const DSparkBatchGqaDesc* gqa_descs_dev, const uint32_t* row_to_req_dev,
    const uint32_t* blk_positions_dev, uint32_t M_blk,
    uint32_t q_heads, uint32_t kv_heads,
    uint8_t* out_q, uint8_t* out_s, cudaStream_t stream)
{
    if (M_blk == 0u || q_heads == 0u) return;
    dim3 g((q_heads + 1u) / 2u, M_blk);
    dspark_gqa_causal_quant_batched_kernel<<<g, 64, 0, stream>>>(
        q, k_blk, v_blk, slot_k_slab, slot_v_slab, layer, slot_kv_window,
        gqa_descs_dev, row_to_req_dev, blk_positions_dev, M_blk,
        q_heads, kv_heads, out_q, out_s);
}

void launch_dspark_build_spectree_gpu_batched(
    const GpuTreeBuildParams* params_arr_dev, uint32_t num_reqs,
    const uint32_t* shortlist_ids, const float* shortlist_base,
    const __nv_bfloat16* markov_w1, const __nv_bfloat16* markov_w2,
    const __nv_bfloat16* conf_w, const float* base_conf,
    DSparkDraftTree* out_trees_dev, cudaStream_t stream)
{
    if (num_reqs == 0u) return;
    dspark_build_spectree_gpu_batched_kernel<<<num_reqs, 1024, 0, stream>>>(
        params_arr_dev, num_reqs, shortlist_ids, shortlist_base,
        markov_w1, markov_w2, conf_w, base_conf, out_trees_dev);
}

}  // namespace kimi::dspark
