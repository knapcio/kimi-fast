// vision_v1/vision_kernels.cu — Standalone Blackwell (sm_121a) BF16 CUDA forward for Kimi-K3.1-Pro
// MoonViT-3D Vision Tower (27 layers, patch 14, width 1024, 12x128 non-causal FlashAttention-2,
// 2D interleaved RoPE, divided_fixed bilinear pos-emb, FP32-accum RMSNorm) + patchmergerv2 (4096->7168).
#include "kimi_vision.h"
#include "../include/kimi_ptx.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace kimi_vision {

namespace {

static bool fail_msg(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
    else std::fprintf(stderr, "[kimi_vision] %s\n", msg.c_str());
    return false;
}

// ----------------------------------------------------------------------------
// 1. Cast FP32 -> BF16 (round-to-nearest-even)
// ----------------------------------------------------------------------------
__global__ void cast_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, uint64_t n) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

// ----------------------------------------------------------------------------
// 2. Learnable 2D Positional Embedding (64x64x1024 -> gh x gw x 1024, bilinear align_corners=False)
//    + Fixed 1D Sin-Cos Temporal Embedding (t > 1, init_pos_emb_time = 4, [sin(0..511) | cos(0..511)]).
//    Exact match to upstream Learnable2DInterpPosEmbDivided_fixed.
// ----------------------------------------------------------------------------
__device__ __forceinline__ float eval_time_sincos_bf16_f32(uint32_t frame, uint32_t ch) {
    constexpr uint32_t HALF = VisionConfig::kHidden >> 1u;  // 512
    const uint32_t i = (ch < HALF) ? ch : (ch - HALF);
    const float omega = static_cast<float>(pow(10000.0, -double(i) / double(HALF)));
    const float ang = float(frame) * omega;
    const float tw = (ch < HALF) ? sinf(ang) : cosf(ang);
    return __bfloat162float(__float2bfloat16_rn(tw));
}

__global__ void add_pos_emb_3d_bilinear_kernel(
    __nv_bfloat16* __restrict__ x,          // [t * gh * gw, 1024] in/out
    const __nv_bfloat16* __restrict__ pos,  // [64, 64, 1024]
    uint32_t t, uint32_t gh, uint32_t gw)
{
    constexpr uint32_t H = VisionConfig::kHidden;  // 1024
    constexpr uint32_t P = VisionConfig::kPosEmbH; // 64
    const uint32_t spatial_L = gh * gw;
    const uint32_t patch = blockIdx.x;
    if (patch >= t * spatial_L) return;

    const uint32_t frame = (t > 1u) ? (patch / spatial_L) : 0u;
    const uint32_t sp    = (t > 1u) ? (patch - frame * spatial_L) : patch;
    const uint32_t r     = sp / gw;
    const uint32_t c     = sp - r * gw;
    const uint32_t tid   = threadIdx.x;  // 256 threads x 4 elems = 1024
    __nv_bfloat16* xrow  = x + uint64_t(patch) * H;

    if (gh == P && gw == P) {
        const __nv_bfloat16* prow = pos + uint64_t(sp) * H;
        for (uint32_t ch = tid; ch < H; ch += blockDim.x) {
            float pb = __bfloat162float(prow[ch]);
            if (t > 1u) {
                pb = __bfloat162float(__float2bfloat16_rn(pb + eval_time_sincos_bf16_f32(frame, ch)));
            }
            xrow[ch] = __float2bfloat16_rn(__bfloat162float(xrow[ch]) + pb);
        }
        return;
    }

    // PyTorch area_pixel_compute_source_index(scale = src/dst, dst_index, align_corners=False)
    float sy = (float(r) + 0.5f) * (float(P) / float(gh)) - 0.5f;
    float sx = (float(c) + 0.5f) * (float(P) / float(gw)) - 0.5f;
    if (sy < 0.0f) sy = 0.0f;
    if (sx < 0.0f) sx = 0.0f;
    uint32_t y0 = static_cast<uint32_t>(floorf(sy));
    uint32_t x0 = static_cast<uint32_t>(floorf(sx));
    if (y0 >= P - 1u) { y0 = P - 1u; sy = float(P - 1u); }
    if (x0 >= P - 1u) { x0 = P - 1u; sx = float(P - 1u); }
    const uint32_t y1 = (y0 + 1u < P) ? (y0 + 1u) : (P - 1u);
    const uint32_t x1 = (x0 + 1u < P) ? (x0 + 1u) : (P - 1u);
    const float wy = sy - float(y0);
    const float wx = sx - float(x0);
    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w01 = (1.0f - wy) * wx;
    const float w10 = wy * (1.0f - wx);
    const float w11 = wy * wx;

    const __nv_bfloat16* p00 = pos + (uint64_t(y0) * P + x0) * H;
    const __nv_bfloat16* p01 = pos + (uint64_t(y0) * P + x1) * H;
    const __nv_bfloat16* p10 = pos + (uint64_t(y1) * P + x0) * H;
    const __nv_bfloat16* p11 = pos + (uint64_t(y1) * P + x1) * H;

    for (uint32_t ch = tid; ch < H; ch += blockDim.x) {
        const float interp = w00 * __bfloat162float(p00[ch]) +
                             w01 * __bfloat162float(p01[ch]) +
                             w10 * __bfloat162float(p10[ch]) +
                             w11 * __bfloat162float(p11[ch]);
        // Match PyTorch BF16: round interpolated 2D pos_emb to BF16, then add BF16 time_weight (t>1), then add to x.
        float pb = __bfloat162float(__float2bfloat16_rn(interp));
        if (t > 1u) {
            pb = __bfloat162float(__float2bfloat16_rn(pb + eval_time_sincos_bf16_f32(frame, ch)));
        }
        xrow[ch] = __float2bfloat16_rn(__bfloat162float(xrow[ch]) + pb);
    }
}

// ----------------------------------------------------------------------------
// 3. 2D Interleaved RoPE cos/sin table [L, 64] FP32
//    Pair 2i rotates by col * f_i, pair 2i+1 rotates by row * f_i, f_i = 10000^(-4i/128), i < 32.
// ----------------------------------------------------------------------------
__global__ void rope_cos_sin_2d_kernel(float* __restrict__ cos_out, float* __restrict__ sin_out,
                                       uint32_t gh, uint32_t gw)
{
    const uint32_t L = gh * gw;
    const uint32_t patch = blockIdx.x * 4u + (threadIdx.x >> 6u);
    const uint32_t pair  = threadIdx.x & 63u;  // 0..63
    if (patch >= L) return;

    const uint32_t r = patch / gw;
    const uint32_t c = patch - r * gw;
    const uint32_t freq_idx = pair >> 1u;  // 0..31
    const float freq = static_cast<float>(pow(10000.0, -double(4u * freq_idx) / 128.0));
    const float pos  = ((pair & 1u) == 0u) ? float(c) : float(r);
    const float ang  = pos * freq;
    float s_v = 0.0f, c_v = 0.0f;
    sincosf(ang, &s_v, &c_v);
    cos_out[uint64_t(patch) * 64u + pair] = c_v;
    sin_out[uint64_t(patch) * 64u + pair] = s_v;
}

// ----------------------------------------------------------------------------
// 4. FP32-accumulating RMSNorm (supports width = 1024 and 7168, exact match to F.rms_norm FP32 accum)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    uint32_t rows, uint32_t width, float eps)
{
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const __nv_bfloat16* xr = x + uint64_t(row) * width;
    __nv_bfloat16*       yr = out + uint64_t(row) * width;

    float sq = 0.0f;
    const uint32_t n_u4 = width >> 3u;
    const uint4* xr4 = reinterpret_cast<const uint4*>(xr);
    for (uint32_t i = tid; i < n_u4; i += blockDim.x) {
        const uint4 v = xr4[i];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float a0 = __bfloat162float(b[k].x);
            float a1 = __bfloat162float(b[k].y);
            sq = fmaf(a0, a0, fmaf(a1, a1, sq));
        }
    }
    sq = kimi::warp_sum_f32(sq);
    __shared__ float sm_red[8];
    if (lane == 0u) sm_red[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 8u) ? sm_red[lane] : 0.0f;
        t = kimi::warp_sum_f32(t);
        if (lane == 0u) sm_red[0] = rsqrtf(t / float(width) + eps);
    }
    __syncthreads();
    const float inv_rms = sm_red[0];

    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4* yr4 = reinterpret_cast<uint4*>(yr);
    for (uint32_t i = tid; i < n_u4; i += blockDim.x) {
        const uint4 xv = xr4[i];
        const uint4 wv = w4[i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ov;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float y0 = (__bfloat162float(xb[k].x) * inv_rms) * __bfloat162float(wb[k].x);
            float y1 = (__bfloat162float(xb[k].y) * inv_rms) * __bfloat162float(wb[k].y);
            ow[k] = kimi::f32x2_to_bf16x2(y0, y1);
        }
        yr4[i] = ov;
    }
}

// ----------------------------------------------------------------------------
// 5. Fused QKV split [L, 3, 12, 128] -> Q,K,V [12, L, 128] + Interleaved 2D RoPE on Q & K (FP32)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void qkv_split_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv,      // [L, 3 * 1536]
    const float* __restrict__ cos_tbl,          // [spatial_L, 64]
    const float* __restrict__ sin_tbl,          // [spatial_L, 64]
    __nv_bfloat16* __restrict__ q_h,            // [12, L, 128]
    __nv_bfloat16* __restrict__ k_h,            // [12, L, 128]
    __nv_bfloat16* __restrict__ v_h,            // [12, L, 128]
    uint32_t L, uint32_t spatial_L)
{
    constexpr uint32_t NH = VisionConfig::kNumHeads;  // 12
    constexpr uint32_t HD = VisionConfig::kHeadDim;   // 128
    constexpr uint32_t QKV_STRIDE = 3u * NH * HD;     // 4608

    const uint32_t patch = blockIdx.x;
    if (patch >= L) return;

    const uint32_t sp = (spatial_L > 0u && spatial_L < L) ? (patch % spatial_L) : patch;
    const uint32_t tid = threadIdx.x;  // 256 threads
    // 12 heads * 64 pairs = 768 pairs per patch (3 iterations per thread)
    const uint32_t total_pairs = NH * (HD / 2u);
    const __nv_bfloat162* q_src = reinterpret_cast<const __nv_bfloat162*>(qkv + uint64_t(patch) * QKV_STRIDE);
    const __nv_bfloat162* k_src = q_src + (NH * HD) / 2u;
    const __nv_bfloat162* v_src = k_src + (NH * HD) / 2u;
    const float* c_row = cos_tbl + uint64_t(sp) * 64u;
    const float* s_row = sin_tbl + uint64_t(sp) * 64u;

    for (uint32_t idx = tid; idx < total_pairs; idx += blockDim.x) {
        const uint32_t h    = idx >> 6u;   // 0..11
        const uint32_t pair = idx & 63u;   // 0..63
        const float c = c_row[pair];
        const float s = s_row[pair];
        const uint64_t dst_pair = (uint64_t(h) * L + patch) * 64u + pair;

        const __nv_bfloat162 q2 = q_src[idx];
        const float qa = __bfloat162float(q2.x), qb = __bfloat162float(q2.y);
        reinterpret_cast<uint32_t*>(q_h)[dst_pair] = kimi::f32x2_to_bf16x2(qa * c - qb * s, qa * s + qb * c);

        const __nv_bfloat162 k2 = k_src[idx];
        const float ka = __bfloat162float(k2.x), kb = __bfloat162float(k2.y);
        reinterpret_cast<uint32_t*>(k_h)[dst_pair] = kimi::f32x2_to_bf16x2(ka * c - kb * s, ka * s + kb * c);

        reinterpret_cast<__nv_bfloat162*>(v_h)[dst_pair] = v_src[idx];
    }
}

// ----------------------------------------------------------------------------
// 6. Blackwell BF16 Tensor-Core Non-Causal FlashAttention-2 (HD = 128, O(L) memory)
//    Br = 64 (4 warps x 16 rows), Bc = 64, XOR-8 swizzled 32 KiB SMEM, 0 spills.
//    Reads Q,K,V [12, L, 128] BF16 -> writes O [L, 12, 128] = [L, 1536] BF16 row-major.
// ----------------------------------------------------------------------------
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ float quad_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

__device__ __forceinline__ float quad_sum_f32(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

__global__ __launch_bounds__(128, 2)
void flash_attn_noncausal_d128_kernel(
    const __nv_bfloat16* __restrict__ q_h,  // [12, L, 128]
    const __nv_bfloat16* __restrict__ k_h,  // [12, L, 128]
    const __nv_bfloat16* __restrict__ v_h,  // [12, L, 128]
    __nv_bfloat16* __restrict__ out_rm,     // [L, 12, 128] = [L, 1536]
    uint32_t L)
{
    constexpr uint32_t BR = 64u;
    constexpr uint32_t BC = 64u;
    constexpr uint32_t HD = 128u;
    constexpr float    SCALE = 0.08838834764831845f;  // 1 / sqrt(128)

    const uint32_t q_tile = blockIdx.x;
    const uint32_t h      = blockIdx.y;
    const uint32_t q0     = q_tile * BR;
    if (q0 >= L) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;   // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u;  // 0..7
    const uint32_t t    = lane & 3u;   // 0..3
    const uint32_t lm_id = lane >> 3u; // 0..3
    const uint32_t lm_r  = lane & 7u;  // 0..7

    __shared__ alignas(16) __nv_bfloat16 sm_q[BR][HD];
    __shared__ alignas(16) __nv_bfloat16 sm_kv[BC][HD];

    const __nv_bfloat16* q_head = q_h + uint64_t(h) * L * HD;
    const __nv_bfloat16* k_head = k_h + uint64_t(h) * L * HD;
    const __nv_bfloat16* v_head = v_h + uint64_t(h) * L * HD;

    // 1. Load Q[q0..q0+63, 128] into XOR-8 swizzled sm_q
    const uint32_t nq = min(BR, L - q0);
#pragma unroll
    for (uint32_t i = 0u; i < 8u; i++) {
        const uint32_t idx = tid + i * 128u;
        const uint32_t r   = idx >> 4u;
        const uint32_t seg = idx & 15u;
        const uint32_t dseg = seg ^ (r & 7u);
        if (r < nq) {
            kimi::cp_async16(&sm_q[r][dseg * 8u], q_head + uint64_t(q0 + r) * HD + seg * 8u);
        } else {
            *reinterpret_cast<uint4*>(&sm_q[r][dseg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    kimi::cp_async_commit();

    float o_acc[16][4];
#pragma unroll
    for (int di = 0; di < 16; di++) o_acc[di][0] = o_acc[di][1] = o_acc[di][2] = o_acc[di][3] = 0.0f;
    float m_row[2] = {-FLT_MAX, -FLT_MAX};
    float l_row[2] = {0.0f, 0.0f};

    kimi::cp_async_wait<0>();
    __syncthreads();

    const uint32_t q_lm_r      = warp * 16u + (lm_id & 1u) * 8u + lm_r;
    const uint32_t k_lm_r_base = (lm_id >> 1u) * 8u + lm_r;
    const uint32_t v_lm_r_off  = (lm_id & 1u) * 8u + lm_r;
    const uint32_t v_lm_s_off  = (lm_id >> 1u);

    // 2. Main loop over all K/V tiles [k0 .. k0 + 63]
    for (uint32_t k0 = 0u; k0 < L; k0 += BC) {
        const uint32_t nk = min(BC, L - k0);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            const uint32_t idx = tid + i * 128u;
            const uint32_t r   = idx >> 4u;
            const uint32_t seg = idx & 15u;
            const uint32_t dseg = seg ^ (r & 7u);
            if (r < nk) {
                kimi::cp_async16(&sm_kv[r][dseg * 8u], k_head + uint64_t(k0 + r) * HD + seg * 8u);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv[r][dseg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        kimi::cp_async_commit();
        kimi::cp_async_wait<0>();
        __syncthreads();

        float s_acc[8][4];
#pragma unroll
        for (int ki = 0; ki < 8; ki++) s_acc[ki][0] = s_acc[ki][1] = s_acc[ki][2] = s_acc[ki][3] = 0.0f;

#pragma unroll
        for (uint32_t kk = 0u; kk < 8u; kk++) {
            const uint32_t s_lo  = kk * 2u;
            const uint32_t q_seg = s_lo + (lm_id >> 1u);
            uint32_t a[4];
            ldmatrix_x4(a[0], a[1], a[2], a[3], &sm_q[q_lm_r][(q_seg ^ (q_lm_r & 7u)) << 3u]);
            const uint32_t k_seg = s_lo + (lm_id & 1u);
#pragma unroll
            for (uint32_t kp = 0u; kp < 4u; kp++) {
                const uint32_t kr = kp * 16u + k_lm_r_base;
                uint32_t b0[2], b1[2];
                ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &sm_kv[kr][(k_seg ^ (kr & 7u)) << 3u]);
                kimi::mma_m16n8k16_bf16(s_acc[2u * kp],      a, b0);
                kimi::mma_m16n8k16_bf16(s_acc[2u * kp + 1u], a, b1);
            }
        }

        // Overlap cp.async of V tile with online softmax!
        __syncthreads();
#pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            const uint32_t idx = tid + i * 128u;
            const uint32_t r   = idx >> 4u;
            const uint32_t seg = idx & 15u;
            const uint32_t dseg = seg ^ (r & 7u);
            if (r < nk) {
                kimi::cp_async16(&sm_kv[r][dseg * 8u], v_head + uint64_t(k0 + r) * HD + seg * 8u);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv[r][dseg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        kimi::cp_async_commit();

        float m_step0 = -FLT_MAX, m_step1 = -FLT_MAX;
#pragma unroll
        for (uint32_t ki = 0u; ki < 8u; ki++) {
            const uint32_t ka = ki * 8u + 2u * t;
            const uint32_t kb = ka + 1u;
            s_acc[ki][0] = (ka < nk) ? (s_acc[ki][0] * SCALE) : -FLT_MAX;
            s_acc[ki][1] = (kb < nk) ? (s_acc[ki][1] * SCALE) : -FLT_MAX;
            s_acc[ki][2] = (ka < nk) ? (s_acc[ki][2] * SCALE) : -FLT_MAX;
            s_acc[ki][3] = (kb < nk) ? (s_acc[ki][3] * SCALE) : -FLT_MAX;
            m_step0 = fmaxf(m_step0, fmaxf(s_acc[ki][0], s_acc[ki][1]));
            m_step1 = fmaxf(m_step1, fmaxf(s_acc[ki][2], s_acc[ki][3]));
        }
        m_step0 = quad_max_f32(m_step0);
        m_step1 = quad_max_f32(m_step1);

        const float m_new0 = fmaxf(m_row[0], m_step0);
        const float m_new1 = fmaxf(m_row[1], m_step1);
        const float alpha0 = (m_row[0] > -1e30f) ? expf(m_row[0] - m_new0) : 0.0f;
        const float alpha1 = (m_row[1] > -1e30f) ? expf(m_row[1] - m_new1) : 0.0f;
        m_row[0] = m_new0;
        m_row[1] = m_new1;

#pragma unroll
        for (int di = 0; di < 16; di++) {
            o_acc[di][0] *= alpha0;
            o_acc[di][1] *= alpha0;
            o_acc[di][2] *= alpha1;
            o_acc[di][3] *= alpha1;
        }

        float l_step0 = 0.0f, l_step1 = 0.0f;
        uint32_t p_frag[4][4];
#pragma unroll
        for (int s = 0; s < 4; s++) {
            const float p00 = (s_acc[2 * s][0]     > -1e30f) ? expf(s_acc[2 * s][0]     - m_new0) : 0.0f;
            const float p01 = (s_acc[2 * s][1]     > -1e30f) ? expf(s_acc[2 * s][1]     - m_new0) : 0.0f;
            const float p10 = (s_acc[2 * s][2]     > -1e30f) ? expf(s_acc[2 * s][2]     - m_new1) : 0.0f;
            const float p11 = (s_acc[2 * s][3]     > -1e30f) ? expf(s_acc[2 * s][3]     - m_new1) : 0.0f;
            const float p02 = (s_acc[2 * s + 1][0] > -1e30f) ? expf(s_acc[2 * s + 1][0] - m_new0) : 0.0f;
            const float p03 = (s_acc[2 * s + 1][1] > -1e30f) ? expf(s_acc[2 * s + 1][1] - m_new0) : 0.0f;
            const float p12 = (s_acc[2 * s + 1][2] > -1e30f) ? expf(s_acc[2 * s + 1][2] - m_new1) : 0.0f;
            const float p13 = (s_acc[2 * s + 1][3] > -1e30f) ? expf(s_acc[2 * s + 1][3] - m_new1) : 0.0f;

            p_frag[s][0] = kimi::f32x2_to_bf16x2(p00, p01);
            p_frag[s][1] = kimi::f32x2_to_bf16x2(p10, p11);
            p_frag[s][2] = kimi::f32x2_to_bf16x2(p02, p03);
            p_frag[s][3] = kimi::f32x2_to_bf16x2(p12, p13);

            l_step0 += (p00 + p01) + (p02 + p03);
            l_step1 += (p10 + p11) + (p12 + p13);
        }
        l_row[0] = fmaf(l_row[0], alpha0, quad_sum_f32(l_step0));
        l_row[1] = fmaf(l_row[1], alpha1, quad_sum_f32(l_step1));

        kimi::cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (uint32_t s = 0u; s < 4u; s++) {
            const uint32_t vr = s * 16u + v_lm_r_off;
#pragma unroll
            for (uint32_t dp = 0u; dp < 8u; dp++) {
                const uint32_t v_seg = dp * 2u + v_lm_s_off;
                uint32_t b0[2], b1[2];
                ldmatrix_x4_trans(b0[0], b0[1], b1[0], b1[1], &sm_kv[vr][(v_seg ^ (vr & 7u)) << 3u]);
                kimi::mma_m16n8k16_bf16(o_acc[2u * dp],      p_frag[s], b0);
                kimi::mma_m16n8k16_bf16(o_acc[2u * dp + 1u], p_frag[s], b1);
            }
        }
        if (k0 + BC < L) __syncthreads();
    }

    // 3. Finalize & store directly to row-major [L, 12, 128] = [L, 1536] BF16
    const uint32_t gq0 = q0 + warp * 16u + g;
    const uint32_t gq1 = gq0 + 8u;
    const float inv_l0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv_l1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    constexpr uint32_t QKV_H = VisionConfig::kQkvHidden;  // 1536

    if (gq0 < L) {
        __nv_bfloat16* dst0 = out_rm + uint64_t(gq0) * QKV_H + h * HD;
#pragma unroll
        for (uint32_t di = 0u; di < 16u; di++) {
            const uint32_t col = di * 8u + 2u * t;
            *reinterpret_cast<uint32_t*>(dst0 + col) =
                kimi::f32x2_to_bf16x2(o_acc[di][0] * inv_l0, o_acc[di][1] * inv_l0);
        }
    }
    if (gq1 < L) {
        __nv_bfloat16* dst1 = out_rm + uint64_t(gq1) * QKV_H + h * HD;
#pragma unroll
        for (uint32_t di = 0u; di < 16u; di++) {
            const uint32_t col = di * 8u + 2u * t;
            *reinterpret_cast<uint32_t*>(dst1 + col) =
                kimi::f32x2_to_bf16x2(o_acc[di][2] * inv_l1, o_acc[di][3] * inv_l1);
        }
    }
}

// ----------------------------------------------------------------------------
// 7. GELU activations (FP32 math -> BF16): tanh approx (tower MLP) & exact erf (patchmergerv2)
// ----------------------------------------------------------------------------
__global__ void gelu_tanh_inplace_kernel(__nv_bfloat16* __restrict__ x, uint64_t n) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff       = 0.044715f;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const float v = __bfloat162float(x[i]);
        const float inner = kSqrt2OverPi * fmaf(kCoeff, v * v * v, v);
        x[i] = __float2bfloat16_rn(0.5f * v * (1.0f + tanhf(inner)));
    }
}

__global__ void gelu_erf_inplace_kernel(__nv_bfloat16* __restrict__ x, uint64_t n) {
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const float v = __bfloat162float(x[i]);
        x[i] = __float2bfloat16_rn(0.5f * v * (1.0f + erff(v * kInvSqrt2)));
    }
}

__global__ void bf16_add_inplace_kernel(__nv_bfloat16* __restrict__ dst,
                                        const __nv_bfloat16* __restrict__ addend,
                                        uint64_t n) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(addend[i]));
    }
}

// ----------------------------------------------------------------------------
// 8. sd2_tpool 2x2 Spatial Merge (t == 1):
//    out[(r, c), 0..4095] = concat(x[2r,2c], x[2r,2c+1], x[2r+1,2c], x[2r+1,2c+1])
// ----------------------------------------------------------------------------
__global__ void sd2_merge_2x2_kernel(
    const __nv_bfloat16* __restrict__ x,  // [gh * gw, 1024]
    __nv_bfloat16* __restrict__ out,      // [(gh/2)*(gw/2), 4096]
    uint32_t gh, uint32_t gw)
{
    constexpr uint32_t H = VisionConfig::kHidden;  // 1024 = 128 uint4s
    const uint32_t mh = gh >> 1u;
    const uint32_t mw = gw >> 1u;
    const uint32_t tok = blockIdx.x;
    if (tok >= mh * mw) return;

    const uint32_t mr = tok / mw;
    const uint32_t mc = tok - mr * mw;
    const uint32_t tid = threadIdx.x;  // 256 threads
    const uint32_t q  = tid >> 7u;     // 0..1 (we do 2 passes of 2 quadrants)
    const uint32_t c4 = tid & 127u;    // 0..127 uint4s = 1024 BF16s

    uint4* dst4 = reinterpret_cast<uint4*>(out + uint64_t(tok) * (4u * H));
    const uint4* src4 = reinterpret_cast<const uint4*>(x);
#pragma unroll
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        const uint32_t quad = pass * 2u + q;  // 0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1)
        const uint32_t pr = (mr << 1u) + (quad >> 1u);
        const uint32_t pc = (mc << 1u) + (quad & 1u);
        const uint64_t patch = uint64_t(pr) * gw + pc;
        dst4[uint64_t(quad) * 128u + c4] = src4[patch * 128u + c4];
    }
}

// ----------------------------------------------------------------------------
// 8b. sd2_tpool Temporal-Mean + 2x2 Spatial Merge (t > 1, 2 <= t <= 4):
//     v = x.view(t, gh/2, 2, gw/2, 2, 1024).mean(dim=0).permute(0, 2, 1, 3, 4).reshape(N, 4096)
// ----------------------------------------------------------------------------
__global__ void sd2_tpool_merge_2x2_kernel(
    const __nv_bfloat16* __restrict__ x,  // [t * gh * gw, 1024]
    __nv_bfloat16* __restrict__ out,      // [(gh/2)*(gw/2), 4096]
    uint32_t t, uint32_t gh, uint32_t gw)
{
    constexpr uint32_t H = VisionConfig::kHidden;  // 1024
    const uint32_t mh = gh >> 1u;
    const uint32_t mw = gw >> 1u;
    const uint32_t tok = blockIdx.x;
    if (tok >= mh * mw) return;

    const uint32_t mr = tok / mw;
    const uint32_t mc = tok - mr * mw;
    const uint32_t tid = threadIdx.x;  // 256 threads
    const uint64_t spatial_L = uint64_t(gh) * gw;
    const float inv_t = 1.0f / float(t);
    __nv_bfloat16* dst = out + uint64_t(tok) * (4u * H);

#pragma unroll
    for (uint32_t quad = 0u; quad < 4u; quad++) {
        const uint32_t pr = (mr << 1u) + (quad >> 1u);
        const uint32_t pc = (mc << 1u) + (quad & 1u);
        const uint64_t sp = uint64_t(pr) * gw + pc;
        __nv_bfloat16* qdst = dst + uint64_t(quad) * H;
        for (uint32_t ch = tid; ch < H; ch += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t f = 0u; f < t; f++) {
                acc += __bfloat162float(x[(uint64_t(f) * spatial_L + sp) * H + ch]);
            }
            qdst[ch] = __float2bfloat16_rn(acc * inv_t);
        }
    }
}

static bool gemm_bf16_rowmajor(cublasHandle_t handle, const __nv_bfloat16* A, const __nv_bfloat16* B,
                               __nv_bfloat16* C, uint32_t M, uint32_t N, uint32_t K, float beta,
                               std::string* err_out)
{
    // Row-major C[M,N] = A[M,K] @ B[N,K]^T + beta * C[M,N]
    // Col-major C^T[N,M] = B^T^T[N,K] @ A^T[K,M] + beta * C^T[N,M]
    const float alpha = 1.0f;
    const cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        int(N), int(M), int(K),
        &alpha,
        B, CUDA_R_16BF, int(K),
        A, CUDA_R_16BF, int(K),
        &beta,
        C, CUDA_R_16BF, int(N),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return fail_msg(err_out, "cublasGemmEx failed with status " + std::to_string(int(st)));
    }
    return true;
}

}  // namespace

namespace kernels {

void launch_cast_f32_to_bf16(const float* src, __nv_bfloat16* dst, uint64_t n, cudaStream_t stream) {
    if (n == 0u) return;
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>((n + 255ull) / 256ull, 4096ull));
    cast_f32_to_bf16_kernel<<<grid, 256u, 0, stream>>>(src, dst, n);
}

void launch_add_pos_emb_3d_bilinear(__nv_bfloat16* x, const __nv_bfloat16* pos_emb_64x64,
                                    uint32_t t, uint32_t gh, uint32_t gw, cudaStream_t stream) {
    const uint32_t L = t * gh * gw;
    if (L == 0u) return;
    add_pos_emb_3d_bilinear_kernel<<<L, 256u, 0, stream>>>(x, pos_emb_64x64, t, gh, gw);
}

void launch_add_pos_emb_bilinear(__nv_bfloat16* x, const __nv_bfloat16* pos_emb_64x64,
                                 uint32_t gh, uint32_t gw, cudaStream_t stream) {
    launch_add_pos_emb_3d_bilinear(x, pos_emb_64x64, 1u, gh, gw, stream);
}

void launch_rope_cos_sin_2d(float* cos_out, float* sin_out, uint32_t gh, uint32_t gw, cudaStream_t stream) {
    const uint32_t L = gh * gw;
    if (L == 0u) return;
    rope_cos_sin_2d_kernel<<<(L + 3u) / 4u, 256u, 0, stream>>>(cos_out, sin_out, gh, gw);
}

void launch_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                         uint32_t rows, uint32_t width, float eps, cudaStream_t stream) {
    if (rows == 0u || width == 0u) return;
    rmsnorm_bf16_kernel<<<rows, 256u, 0, stream>>>(x, w, out, rows, width, eps);
}

void launch_qkv_split_rope(const __nv_bfloat16* qkv, const float* cos_tbl, const float* sin_tbl,
                           __nv_bfloat16* q_h, __nv_bfloat16* k_h, __nv_bfloat16* v_h,
                           uint32_t L, cudaStream_t stream, uint32_t spatial_L) {
    if (L == 0u) return;
    qkv_split_rope_kernel<<<L, 256u, 0, stream>>>(qkv, cos_tbl, sin_tbl, q_h, k_h, v_h, L,
                                                  spatial_L ? spatial_L : L);
}

void launch_flash_attn_noncausal_d128(const __nv_bfloat16* q_h, const __nv_bfloat16* k_h, const __nv_bfloat16* v_h,
                                      __nv_bfloat16* out_row_major, uint32_t L, cudaStream_t stream) {
    if (L == 0u) return;
    const dim3 grid((L + 63u) / 64u, VisionConfig::kNumHeads);
    flash_attn_noncausal_d128_kernel<<<grid, 128u, 0, stream>>>(q_h, k_h, v_h, out_row_major, L);
}

void launch_gelu_tanh_inplace(__nv_bfloat16* x, uint64_t n, cudaStream_t stream) {
    if (n == 0u) return;
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>((n + 255ull) / 256ull, 4096ull));
    gelu_tanh_inplace_kernel<<<grid, 256u, 0, stream>>>(x, n);
}

void launch_gelu_erf_inplace(__nv_bfloat16* x, uint64_t n, cudaStream_t stream) {
    if (n == 0u) return;
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>((n + 255ull) / 256ull, 4096ull));
    gelu_erf_inplace_kernel<<<grid, 256u, 0, stream>>>(x, n);
}

void launch_bf16_add_inplace(__nv_bfloat16* dst, const __nv_bfloat16* addend, uint64_t n, cudaStream_t stream) {
    if (n == 0u) return;
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>((n + 255ull) / 256ull, 4096ull));
    bf16_add_inplace_kernel<<<grid, 256u, 0, stream>>>(dst, addend, n);
}

void launch_sd2_tpool_merge_2x2(const __nv_bfloat16* x, __nv_bfloat16* out,
                                uint32_t t, uint32_t gh, uint32_t gw, cudaStream_t stream) {
    const uint32_t tokens = (gh >> 1u) * (gw >> 1u);
    if (tokens == 0u || t == 0u) return;
    if (t == 1u) {
        sd2_merge_2x2_kernel<<<tokens, 256u, 0, stream>>>(x, out, gh, gw);
    } else {
        sd2_tpool_merge_2x2_kernel<<<tokens, 256u, 0, stream>>>(x, out, t, gh, gw);
    }
}

void launch_sd2_merge_2x2(const __nv_bfloat16* x, __nv_bfloat16* out, uint32_t gh, uint32_t gw, cudaStream_t stream) {
    launch_sd2_tpool_merge_2x2(x, out, 1u, gh, gw, stream);
}

}  // namespace kernels

// ----------------------------------------------------------------------------
// VisionEncoder Implementation (reusable workspace, zero engine dependencies)
// ----------------------------------------------------------------------------
struct VisionEncoder::Impl {
    cublasHandle_t cublas      = nullptr;
    void*          ws_ptr      = nullptr;
    size_t         ws_cap      = 0u;
    cudaEvent_t    done_event  = nullptr;
    cudaStream_t   last_stream = nullptr;
    bool           has_pending = false;

    ~Impl() {
        if (has_pending && done_event) (void)cudaEventSynchronize(done_event);
        if (done_event) cudaEventDestroy(done_event);
        if (ws_ptr) cudaFree(ws_ptr);
        if (cublas) cublasDestroy(cublas);
    }

    bool ensure_workspace(size_t need, cudaStream_t stream, std::string* err_out) {
        if (has_pending && done_event && stream != last_stream) {
            cudaError_t we = cudaStreamWaitEvent(stream, done_event, 0u);
            if (we != cudaSuccess) {
                return fail_msg(err_out, std::string("cudaStreamWaitEvent failed: ") + cudaGetErrorString(we));
            }
        }
        if (need <= ws_cap) return true;
        if (ws_ptr) {
            // Drain any pending work before freeing the old workspace slab.
            if (has_pending && done_event) {
                cudaError_t se = cudaEventSynchronize(done_event);
                if (se != cudaSuccess) {
                    return fail_msg(err_out, std::string("cudaEventSynchronize failed: ") + cudaGetErrorString(se));
                }
                has_pending = false;
            }
            cudaFree(ws_ptr);
            ws_ptr = nullptr;
            ws_cap = 0u;
        }
        cudaError_t err = cudaMalloc(&ws_ptr, need);
        if (err != cudaSuccess) {
            return fail_msg(err_out, std::string("cudaMalloc vision workspace failed: ") + cudaGetErrorString(err));
        }
        ws_cap = need;
        return true;
    }
};

VisionEncoder::VisionEncoder() = default;
VisionEncoder::~VisionEncoder() { release(); }

bool VisionEncoder::init(const char* pack_path, cudaStream_t stream, std::string* err_out) {
    release();
    VisionWeights w{};
    if (!load_vision_pack_cuda(pack_path, w, stream, err_out)) return false;
    if (!init_with_weights(w, err_out)) {
        free_vision_weights(w);
        return false;
    }
    owns_weights_ = true;
    return true;
}

bool VisionEncoder::init_with_weights(const VisionWeights& w, std::string* err_out) {
    release();
    if (!w.valid()) return fail_msg(err_out, "invalid VisionWeights");
    impl_ = new Impl();
    const cublasStatus_t cst = cublasCreate(&impl_->cublas);
    if (cst != CUBLAS_STATUS_SUCCESS) {
        delete impl_;
        impl_ = nullptr;
        return fail_msg(err_out, "cublasCreate failed: " + std::to_string(int(cst)));
    }
    const cudaError_t eev = cudaEventCreateWithFlags(&impl_->done_event, cudaEventDisableTiming);
    if (eev != cudaSuccess) {
        delete impl_;
        impl_ = nullptr;
        return fail_msg(err_out, std::string("cudaEventCreateWithFlags failed: ") + cudaGetErrorString(eev));
    }
    weights_ = w;
    owns_weights_ = false;
    return true;
}

void VisionEncoder::release() {
    if (impl_) {
        delete impl_;
        impl_ = nullptr;
    }
    if (owns_weights_) free_vision_weights(weights_);
    else weights_ = VisionWeights{};
    owns_weights_ = false;
}

namespace {

size_t a256_v(size_t v) { return (v + 255u) & ~size_t(255u); }

size_t vision_ws_bytes_for(const VisionGrid& g) {
    using C = VisionConfig;
    const size_t sp_L       = g.spatial_patches();
    const size_t L          = g.num_patches();
    const size_t N          = g.num_tokens();
    const size_t x_bytes    = a256_v(L * C::kHidden * 2u);
    const size_t h_bytes    = a256_v(L * C::kHidden * 2u);
    const size_t big_elems  = std::max<size_t>(L * (3u * C::kQkvHidden), N * C::kTextHidden);
    const size_t big_bytes  = a256_v(big_elems * 2u);
    const size_t qkv_bytes  = a256_v(L * C::kQkvHidden * 2u);
    const size_t aux_bytes  = a256_v(std::max<size_t>(3u * qkv_bytes, N * C::kMergeDim * 2u * 2u));
    const size_t rope_bytes = a256_v(sp_L * 64u * sizeof(float));
    return x_bytes + h_bytes + big_bytes + aux_bytes + 2u * rope_bytes;
}

bool run_one_clip_ws(cublasHandle_t cublas, const VisionWeights& weights, void* ws_ptr,
                     const float* d_patches_f32, const VisionGrid& grid, __nv_bfloat16* d_out_bf16,
                     cudaStream_t stream, const VisionConfig& cfg, std::string* err_out)
{
    using C = VisionConfig;
    const uint32_t sp_L = grid.spatial_patches();
    const uint32_t L    = grid.num_patches();
    const uint32_t N    = grid.num_tokens();

    const size_t x_bytes    = a256_v(size_t(L) * C::kHidden * 2u);
    const size_t h_bytes    = a256_v(size_t(L) * C::kHidden * 2u);
    const size_t big_elems  = std::max<size_t>(size_t(L) * (3u * C::kQkvHidden), size_t(N) * C::kTextHidden);
    const size_t big_bytes  = a256_v(big_elems * 2u);
    const size_t qkv_bytes  = a256_v(size_t(L) * C::kQkvHidden * 2u);
    const size_t aux_bytes  = a256_v(std::max<size_t>(3u * qkv_bytes, size_t(N) * C::kMergeDim * 2u * 2u));
    const size_t rope_bytes = a256_v(size_t(sp_L) * 64u * sizeof(float));

    uint8_t* base = static_cast<uint8_t*>(ws_ptr);
    auto* x_buf    = reinterpret_cast<__nv_bfloat16*>(base); base += x_bytes;
    auto* h_buf    = reinterpret_cast<__nv_bfloat16*>(base); base += h_bytes;
    auto* big_buf  = reinterpret_cast<__nv_bfloat16*>(base); base += big_bytes;
    auto* aux_base = base;                                    base += aux_bytes;
    auto* cos_tbl  = reinterpret_cast<float*>(base);          base += rope_bytes;
    auto* sin_tbl  = reinterpret_cast<float*>(base);

    auto* q_h = reinterpret_cast<__nv_bfloat16*>(aux_base);
    auto* k_h = reinterpret_cast<__nv_bfloat16*>(aux_base + qkv_bytes);
    auto* v_h = reinterpret_cast<__nv_bfloat16*>(aux_base + 2u * qkv_bytes);

    // 1. Patch embedding: patches [L, 588] -> BF16 -> GEMM [L, 1024] + 2D bilinear (+ 1D sincos when t > 1)
    kernels::launch_cast_f32_to_bf16(d_patches_f32, h_buf, uint64_t(L) * C::kPatchDim, stream);
    if (!gemm_bf16_rowmajor(cublas, h_buf, weights.patch_proj, x_buf, L, C::kHidden, C::kPatchDim, 0.0f, err_out)) {
        return false;
    }
    kernels::launch_add_pos_emb_3d_bilinear(x_buf, weights.pos_emb, grid.t, grid.gh, grid.gw, stream);
    kernels::launch_rope_cos_sin_2d(cos_tbl, sin_tbl, grid.gh, grid.gw, stream);

    // 2. 27 Pre-Norm Encoder Blocks (spatio-temporal bidirectional attention over all L = t * gh * gw patches)
    for (uint32_t l = 0u; l < C::kNumLayers; l++) {
        const VisionBlockWeights& B = weights.blocks[l];
        kernels::launch_rmsnorm_bf16(x_buf, B.norm0, h_buf, L, C::kHidden, cfg.vt_norm_eps, stream);
        if (!gemm_bf16_rowmajor(cublas, h_buf, B.wqkv, big_buf, L, 3u * C::kQkvHidden, C::kHidden, 0.0f, err_out)) {
            return false;
        }
        kernels::launch_qkv_split_rope(big_buf, cos_tbl, sin_tbl, q_h, k_h, v_h, L, stream, sp_L);
        kernels::launch_flash_attn_noncausal_d128(q_h, k_h, v_h, big_buf, L, stream);
        if (!gemm_bf16_rowmajor(cublas, big_buf, B.wo, h_buf, L, C::kHidden, C::kQkvHidden, 0.0f, err_out)) {
            return false;
        }
        kernels::launch_bf16_add_inplace(x_buf, h_buf, uint64_t(L) * C::kHidden, stream);
        kernels::launch_rmsnorm_bf16(x_buf, B.norm1, h_buf, L, C::kHidden, cfg.vt_norm_eps, stream);
        if (!gemm_bf16_rowmajor(cublas, h_buf, B.fc0, big_buf, L, C::kMlpInter, C::kHidden, 0.0f, err_out)) {
            return false;
        }
        kernels::launch_gelu_tanh_inplace(big_buf, uint64_t(L) * C::kMlpInter, stream);
        if (!gemm_bf16_rowmajor(cublas, big_buf, B.fc1, h_buf, L, C::kHidden, C::kMlpInter, 0.0f, err_out)) {
            return false;
        }
        kernels::launch_bf16_add_inplace(x_buf, h_buf, uint64_t(L) * C::kHidden, stream);
    }

    // 3. Final RMSNorm + sd2_tpool (temporal mean over t + 2x2 spatial concat) -> [N, 4096]
    kernels::launch_rmsnorm_bf16(x_buf, weights.final_norm, h_buf, L, C::kHidden, cfg.vt_norm_eps, stream);
    auto* merged_buf = reinterpret_cast<__nv_bfloat16*>(aux_base);
    auto* proj0_buf  = reinterpret_cast<__nv_bfloat16*>(aux_base + a256_v(size_t(N) * C::kMergeDim * 2u));
    kernels::launch_sd2_tpool_merge_2x2(h_buf, merged_buf, grid.t, grid.gh, grid.gw, stream);

    // 4. patchmergerv2 Projector: Linear(4096->4096) -> GELU(erf) -> Linear(4096->7168) -> RMSNorm(1e-5)
    if (!gemm_bf16_rowmajor(cublas, merged_buf, weights.proj0, proj0_buf, N, C::kMergeDim, C::kMergeDim, 0.0f, err_out)) {
        return false;
    }
    kernels::launch_gelu_erf_inplace(proj0_buf, uint64_t(N) * C::kMergeDim, stream);
    if (!gemm_bf16_rowmajor(cublas, proj0_buf, weights.proj2, big_buf, N, C::kTextHidden, C::kMergeDim, 0.0f, err_out)) {
        return false;
    }
    kernels::launch_rmsnorm_bf16(big_buf, weights.post_norm, d_out_bf16, N, C::kTextHidden, cfg.proj_norm_eps, stream);
    return true;
}

}  // namespace

bool VisionEncoder::forward_batch(const float* d_patches_packed_f32, const VisionGrid* grids, uint32_t num_items,
                                  __nv_bfloat16* d_out_packed_bf16, cudaStream_t stream,
                                  const VisionConfig& cfg, std::string* err_out)
{
    if (!impl_ || !weights_.valid()) return fail_msg(err_out, "VisionEncoder not initialized");
    if (num_items == 0u) return true;
    if (!grids || !d_patches_packed_f32 || !d_out_packed_bf16) {
        return fail_msg(err_out, "null input/grid/output pointer in forward_batch");
    }

    size_t max_ws = 0u;
    for (uint32_t i = 0u; i < num_items; i++) {
        if (!grids[i].valid()) {
            return fail_msg(err_out, "invalid VisionGrid at item " + std::to_string(i) +
                                         " (t=" + std::to_string(grids[i].t) +
                                         ", gh=" + std::to_string(grids[i].gh) +
                                         ", gw=" + std::to_string(grids[i].gw) + ")");
        }
        max_ws = std::max(max_ws, vision_ws_bytes_for(grids[i]));
    }
    if (!impl_->ensure_workspace(max_ws, stream, err_out)) return false;
    if (cublasSetStream(impl_->cublas, stream) != CUBLAS_STATUS_SUCCESS) {
        return fail_msg(err_out, "cublasSetStream failed");
    }

    auto mark_pending = [&]() -> bool {
        if (!impl_->done_event) return true;
        const cudaError_t re = cudaEventRecord(impl_->done_event, stream);
        if (re != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            impl_->has_pending = false;
            return fail_msg(err_out, std::string("cudaEventRecord failed: ") + cudaGetErrorString(re));
        }
        impl_->last_stream = stream;
        impl_->has_pending = true;
        return true;
    };

    uint64_t patch_off = 0ull;
    uint64_t tok_off   = 0ull;
    for (uint32_t i = 0u; i < num_items; i++) {
        const VisionGrid& g = grids[i];
        const float* item_in = d_patches_packed_f32 + patch_off * VisionConfig::kPatchDim;
        __nv_bfloat16* item_out = d_out_packed_bf16 + tok_off * VisionConfig::kTextHidden;
        if (!run_one_clip_ws(impl_->cublas, weights_, impl_->ws_ptr, item_in, g, item_out, stream, cfg, err_out)) {
            (void)mark_pending();
            return false;
        }
        patch_off += g.num_patches();
        tok_off   += g.num_tokens();
    }
    if (!mark_pending()) return false;

    const cudaError_t cerr = cudaPeekAtLastError();
    if (cerr != cudaSuccess) {
        return fail_msg(err_out, std::string("CUDA launch error in VisionEncoder::forward_batch: ") +
                                     cudaGetErrorString(cerr));
    }
    return true;
}

bool VisionEncoder::forward_batch_host(const float* h_patches_packed_f32, const VisionGrid* grids, uint32_t num_items,
                                       uint16_t* h_out_packed_bf16, cudaStream_t stream,
                                       const VisionConfig& cfg, std::string* err_out)
{
    if (num_items == 0u) return true;
    if (!grids || !h_patches_packed_f32 || !h_out_packed_bf16) {
        return fail_msg(err_out, "null input/grid/output pointer in forward_batch_host");
    }
    uint64_t total_patches = 0ull;
    uint64_t total_tokens  = 0ull;
    for (uint32_t i = 0u; i < num_items; i++) {
        if (!grids[i].valid()) {
            return fail_msg(err_out, "invalid VisionGrid at item " + std::to_string(i));
        }
        total_patches += grids[i].num_patches();
        total_tokens  += grids[i].num_tokens();
    }
    const size_t in_bytes  = size_t(total_patches) * VisionConfig::kPatchDim * sizeof(float);
    const size_t out_bytes = size_t(total_tokens)  * VisionConfig::kTextHidden * sizeof(uint16_t);
    float* d_in = nullptr;
    __nv_bfloat16* d_out = nullptr;
    if (cudaMalloc(&d_in, in_bytes) != cudaSuccess || cudaMalloc(&d_out, out_bytes) != cudaSuccess) {
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
        return fail_msg(err_out, "cudaMalloc failed in forward_batch_host");
    }
    bool ok = (cudaMemcpyAsync(d_in, h_patches_packed_f32, in_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess) &&
              forward_batch(d_in, grids, num_items, d_out, stream, cfg, err_out) &&
              (cudaMemcpyAsync(h_out_packed_bf16, d_out, out_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess) &&
              (cudaStreamSynchronize(stream) == cudaSuccess);
    if (!ok) (void)cudaStreamSynchronize(stream);
    cudaFree(d_in);
    cudaFree(d_out);
    return ok;
}

bool VisionEncoder::forward_clip(const float* d_patches_f32, VisionGrid grid, __nv_bfloat16* d_out_bf16,
                                 cudaStream_t stream, const VisionConfig& cfg, std::string* err_out)
{
    return forward_batch(d_patches_f32, &grid, 1u, d_out_bf16, stream, cfg, err_out);
}

bool VisionEncoder::forward_clip_host(const float* h_patches_f32, VisionGrid grid, uint16_t* h_out_bf16,
                                      cudaStream_t stream, const VisionConfig& cfg, std::string* err_out)
{
    return forward_batch_host(h_patches_f32, &grid, 1u, h_out_bf16, stream, cfg, err_out);
}

bool VisionEncoder::forward(const float* d_patches_f32, uint32_t gh, uint32_t gw, __nv_bfloat16* d_out_bf16,
                            cudaStream_t stream, const VisionConfig& cfg, std::string* err_out)
{
    return forward_clip(d_patches_f32, VisionGrid{1u, gh, gw}, d_out_bf16, stream, cfg, err_out);
}

bool VisionEncoder::forward_host(const float* h_patches_f32, uint32_t gh, uint32_t gw, uint16_t* h_out_bf16,
                                 cudaStream_t stream, const VisionConfig& cfg, std::string* err_out)
{
    return forward_clip_host(h_patches_f32, VisionGrid{1u, gh, gw}, h_out_bf16, stream, cfg, err_out);
}

}  // namespace kimi_vision
