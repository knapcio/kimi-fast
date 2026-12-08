// shared_k2_prefill_v7.cu — Fast 2-CTA/SM bm=64 Trellis K2=4 Shared MLP Prefill +
// Fused BF16 Tensor-Core Router Prefill + Fast GPU MLA Sparse-Union Bitmask Builder (sm_121a)
#include "shared_k2_prefill_v7.cuh"
#include "../include/kimi_ptx.cuh"

#include <algorithm>
#include <cstdlib>
#include <math.h>

namespace kimi_v7 {

// ============================================================================
// 1. Batched bm=64 Trellis K2=4 Shared MLP Prefill
// ============================================================================
static constexpr uint32_t SHK2_IN_BLKS  = KIMI_HIDDEN / 128u;        // 56
static constexpr uint32_t SHK2_OUT_BLKS = KIMI_SHARED_FFN_TP6 / 128u;// 8
static constexpr uint32_t SHK2_BLK_BYTES = 4096u;                    // 64 tiles * 64 B (K2=4)

static constexpr size_t SHK2_W_GATE_BYTES = size_t(SHK2_OUT_BLKS) * SHK2_IN_BLKS * SHK2_BLK_BYTES; // 1.75 MiB
static constexpr size_t SHK2_W_UP_BYTES   = SHK2_W_GATE_BYTES;                                      // 1.75 MiB
static constexpr size_t SHK2_W_DOWN_BYTES = SHK2_W_GATE_BYTES;                                      // 1.75 MiB
static constexpr size_t SHK2_SC_BYTES     = 24576ull * sizeof(__half);                              // 48 KiB

static constexpr uint32_t SHK2_SC_GATE_SU = 0u;
static constexpr uint32_t SHK2_SC_GATE_SV = 7168u;
static constexpr uint32_t SHK2_SC_UP_SU   = 7168u + 1024u;
static constexpr uint32_t SHK2_SC_UP_SV   = 7168u + 1024u + 7168u;
static constexpr uint32_t SHK2_SC_DOWN_SU = 7168u + 1024u + 7168u + 1024u;
static constexpr uint32_t SHK2_SC_DOWN_SV = 7168u + 1024u + 7168u + 1024u + 1024u;

bool SharedK2PrefillScratch::alloc() {
    free();
    size_t sz_xpre  = size_t(SHK2_BATCH_TILES) * SHK2_IN_BLKS * 4096ull * sizeof(uint32_t);
    size_t sz_gate  = size_t(SHK2_BATCH_TILES) * SHK2_BM * KIMI_SHARED_FFN_TP6 * sizeof(float);
    size_t sz_dnb   = size_t(SHK2_BATCH_TILES) * SHK2_OUT_BLKS * 4096ull * sizeof(uint32_t);
    size_t sz_w_stg = SHK2_W_GATE_BYTES + SHK2_W_UP_BYTES + SHK2_W_DOWN_BYTES + SHK2_SC_BYTES;
    if (cudaMalloc(&xpre_gate, sz_xpre) != cudaSuccess ||
        cudaMalloc(&xpre_up,   sz_xpre) != cudaSuccess ||
        cudaMalloc(&gate_raw,  sz_gate) != cudaSuccess ||
        cudaMalloc(&down_btab, sz_dnb)  != cudaSuccess ||
        cudaMalloc(&w_stage,   sz_w_stg) != cudaSuccess) {
        free();
        return false;
    }
    total_bytes = 2ull * sz_xpre + sz_gate + sz_dnb + sz_w_stg;
    return true;
}

void SharedK2PrefillScratch::free() {
    auto sf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    sf(xpre_gate);
    sf(xpre_up);
    sf(gate_raw);
    sf(down_btab);
    sf(w_stage);
    total_bytes = 0u;
}

namespace {

__device__ __forceinline__ void zero_inactive_btab(
    uint32_t (*sm_btab)[4096], uint32_t n_v4_b, uint32_t tid)
{
    if (n_v4_b < 1024u) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t i = n_v4_b + tid; i < 1024u; i += 256u) {
            reinterpret_cast<uint4*>(sm_btab[0])[i] = z;
            reinterpret_cast<uint4*>(sm_btab[1])[i] = z;
        }
    }
}

__device__ __forceinline__ uint32_t pf_k2_bfe_u32(uint32_t src, uint32_t pos, uint32_t len) {
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(src), "r"(pos), "r"(len));
    return out;
}

__device__ __forceinline__ void pf_decode_tile_k2(
    const uint32_t* tw, const kimi::WordMap& wm, uint32_t frag[4])
{
    uint32_t a = tw[wm.i0];
    uint32_t b = tw[wm.i1];
    uint32_t hi = kimi::shf_l(b, a, wm.sh);
    frag[0] = kimi::decode_pmul1x_f16_int_f16x2(hi >> 12u);
    frag[2] = kimi::decode_pmul1x_f16_int_f16x2(pf_k2_bfe_u32(hi, 8u, 20u));
    frag[1] = kimi::decode_pmul1x_f16_int_f16x2(pf_k2_bfe_u32(hi, 4u, 20u));
    frag[3] = kimi::decode_pmul1x_f16_int_f16x2(pf_k2_bfe_u32(hi, 0u, 20u));
}

template <uint32_t NT>
__device__ __forceinline__ void pf_mma_k2_pipe(
    const uint32_t* wtiles, const uint32_t* btab, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc[NT][4])
{
    const uint32_t* xb = btab + (lane << 1u);
    uint32_t fa_cur[4];
    pf_decode_tile_k2(wtiles + j * 16u, wm, fa_cur);
#pragma unroll
    for (uint32_t u = 0u; u < 8u; u++) {
        uint32_t fa_nxt[4];
        if (u + 1u < 8u) {
            pf_decode_tile_k2(wtiles + ((u + 1u) * 8u + j) * 16u, wm, fa_nxt);
        }
#pragma unroll
        for (uint32_t ti = 0u; ti < NT; ti++) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * 512u + u * 64u);
            uint32_t fb[2] = {b2.x, b2.y};
            kimi::mma_m16n8k16_f16(acc[ti], fa_cur, fb);
        }
        if (u + 1u < 8u) {
            fa_cur[0] = fa_nxt[0]; fa_cur[1] = fa_nxt[1];
            fa_cur[2] = fa_nxt[2]; fa_cur[3] = fa_nxt[3];
        }
    }
}

// Stage 1: Batched 4-subtile WHT128(x * gate_su) and WHT128(x * up_su) -> xpre_gate, xpre_up
// Grid: (56, batch_tiles), Block: 256 threads
__global__ __launch_bounds__(256, 2)
void shared_k2_prep_wht_kernel(
    const __nv_bfloat16* __restrict__ x_ffn,
    const __half* __restrict__ scales_f16,
    uint32_t row_base,
    uint32_t M,
    uint32_t batch_tiles,
    uint32_t* __restrict__ xpre_gate,
    uint32_t* __restrict__ xpre_up)
{
    uint32_t kb = blockIdx.x;
    uint32_t bt = blockIdx.y;
    if (kb >= SHK2_IN_BLKS || bt >= batch_tiles) return;

    uint32_t t_row0 = row_base + bt * SHK2_BM;
    if (t_row0 >= M) return;
    uint32_t nr  = min(SHK2_BM, M - t_row0);
    uint32_t ati = (nr + 7u) >> 3u;

    uint32_t tid  = threadIdx.x;
    uint32_t j    = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t col  = (kb << 7u) + (lane << 2u);

    uint2 gsu2 = *reinterpret_cast<const uint2*>(scales_f16 + SHK2_SC_GATE_SU + col);
    uint2 usu2 = *reinterpret_cast<const uint2*>(scales_f16 + SHK2_SC_UP_SU   + col);
    const __half2* gsu = reinterpret_cast<const __half2*>(&gsu2);
    const __half2* usu = reinterpret_cast<const __half2*>(&usu2);
    float gs0 = __half2float(gsu[0].x), gs1 = __half2float(gsu[0].y);
    float gs2 = __half2float(gsu[1].x), gs3 = __half2float(gsu[1].y);
    float us0 = __half2float(usu[0].x), us1 = __half2float(usu[0].y);
    float us2 = __half2float(usu[1].x), us3 = __half2float(usu[1].y);

    __shared__ alignas(16) uint32_t sm_bg[4][512];
    __shared__ alignas(16) uint32_t sm_bu[4][512];

    for (uint32_t t0 = 0u; t0 < ati; t0 += 4u) {
#pragma unroll
        for (uint32_t k = 0u; k < 4u; k++) {
            uint32_t r = (t0 + k) * 8u + j;
            float vg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float vu[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            if (r < nr) {
                uint2 xv = *reinterpret_cast<const uint2*>(x_ffn + uint64_t(t_row0 + r) * KIMI_HIDDEN + col);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float xf0 = __bfloat162float(x2[0].x), xf1 = __bfloat162float(x2[0].y);
                float xf2 = __bfloat162float(x2[1].x), xf3 = __bfloat162float(x2[1].y);
                vg[0] = xf0 * gs0; vg[1] = xf1 * gs1; vg[2] = xf2 * gs2; vg[3] = xf3 * gs3;
                vu[0] = xf0 * us0; vu[1] = xf1 * us1; vu[2] = xf2 * us2; vu[3] = xf3 * us3;
                kimi::wht128(vg, kimi::INV_SQRT128);
                kimi::wht128(vu, kimi::INV_SQRT128);
            }
            kimi::store_bfrag(sm_bg[k], j, lane, vg);
            kimi::store_bfrag(sm_bu[k], j, lane, vu);
        }
        __syncthreads();

        uint32_t k_cnt = min(4u, ati - t0);
        uint32_t n_u4  = k_cnt * 128u;
        uint64_t dst_off = ((uint64_t(bt) * SHK2_IN_BLKS + kb) * 8u + t0) * 512u;
        if (tid < n_u4) {
            reinterpret_cast<uint4*>(xpre_gate + dst_off)[tid] = reinterpret_cast<const uint4*>(&sm_bg[0][0])[tid];
            reinterpret_cast<uint4*>(xpre_up   + dst_off)[tid] = reinterpret_cast<const uint4*>(&sm_bu[0][0])[tid];
        }
        if (tid + 256u < n_u4) {
            reinterpret_cast<uint4*>(xpre_gate + dst_off)[tid + 256u] = reinterpret_cast<const uint4*>(&sm_bg[0][0])[tid + 256u];
            reinterpret_cast<uint4*>(xpre_up   + dst_off)[tid + 256u] = reinterpret_cast<const uint4*>(&sm_bu[0][0])[tid + 256u];
        }
        __syncthreads();
    }
}

// Stage 2A: bm=64 Double-Buffered K2=4 FC1 Gate (2 CTAs/SM, cp_async w+x, 0-inner-barrier epilogue)
// Grid: (8, batch_tiles), Block: 256 threads (40 KB static SMEM -> 2 CTAs/SM!)
__global__ __launch_bounds__(256, 2)
void shared_k2_fc1_gate_kernel(
    const uint32_t* __restrict__ xpre_gate,
    const uint8_t* __restrict__ gate_k2,
    const __half* __restrict__ scales_f16,
    uint32_t row_base,
    uint32_t M,
    uint32_t batch_tiles,
    float* __restrict__ gate_raw)
{
    uint32_t c  = blockIdx.x;
    uint32_t bt = blockIdx.y;
    if (c >= SHK2_OUT_BLKS || bt >= batch_tiles) return;

    uint32_t t_row0 = row_base + bt * SHK2_BM;
    if (t_row0 >= M) return;
    uint32_t nr  = min(SHK2_BM, M - t_row0);
    uint32_t ati = (nr + 7u) >> 3u;

    uint32_t tid  = threadIdx.x;
    uint32_t j    = tid >> 5u;
    uint32_t lane = tid & 31u;

    __shared__ alignas(16) uint32_t sm_btab[2][4096]; // 32 KB (reused as [8][1024] FP32 in epilogue!)
    __shared__ alignas(16) uint32_t sm_wt[2][1024];   //  8 KB

    const uint8_t* wbase  = gate_k2 + uint64_t(c) * SHK2_IN_BLKS * SHK2_BLK_BYTES;
    const uint32_t* xbase = xpre_gate + uint64_t(bt) * SHK2_IN_BLKS * 4096u;
    kimi::WordMap wm = kimi::map_word_pair<4u>(lane);

    float acc[8][4];
#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;

    uint32_t n_v4_b = ati * 128u;
    auto cp_stage = [&](uint32_t st, uint32_t kb) {
        const uint32_t* src = xbase + uint64_t(kb) * 4096u;
        for (uint32_t i = tid; i < n_v4_b; i += 256u) {
            kimi::cp_async16(sm_btab[st] + (i << 2u), src + (i << 2u));
        }
        kimi::cp_async16(sm_wt[st] + (tid << 2u), wbase + uint64_t(kb) * SHK2_BLK_BYTES + uint64_t(tid) * 16u);
        kimi::cp_async_commit();
    };

    zero_inactive_btab(sm_btab, n_v4_b, tid);
    cp_stage(0u, 0u);
    kimi::cp_async_wait<0>();
    __syncthreads();

    for (uint32_t kb = 0u; kb < SHK2_IN_BLKS; kb++) {
        uint32_t cur = kb & 1u;
        uint32_t nxt = cur ^ 1u;
        if (kb + 1u < SHK2_IN_BLKS) cp_stage(nxt, kb + 1u);
        pf_mma_k2_pipe<8u>(sm_wt[cur], sm_btab[cur], j, lane, wm, acc);
        if (kb + 1u < SHK2_IN_BLKS) {
            kimi::cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    float* sm_out = reinterpret_cast<float*>(sm_btab[0]);
    uint32_t col_o = (j << 4u) + (lane >> 2u);
    uint32_t r2    = (lane & 3u) << 1u;
    uint32_t base  = (c << 7u) + (lane << 2u);
    uint2 gsv2 = *reinterpret_cast<const uint2*>(scales_f16 + SHK2_SC_GATE_SV + base);
    const __half2* gsv = reinterpret_cast<const __half2*>(&gsv2);
    float s0 = __half2float(gsv[0].x), s1 = __half2float(gsv[0].y);
    float s2 = __half2float(gsv[1].x), s3 = __half2float(gsv[1].y);

#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++) {
        if (ti >= ati) break;
        float* tile = sm_out + ti * 1024u;
        tile[r2 * 128u + col_o]             = acc[ti][0] * kimi::MUL1_SCALE;
        tile[r2 * 128u + col_o + 8u]        = acc[ti][2] * kimi::MUL1_SCALE;
        tile[(r2 + 1u) * 128u + col_o]      = acc[ti][1] * kimi::MUL1_SCALE;
        tile[(r2 + 1u) * 128u + col_o + 8u] = acc[ti][3] * kimi::MUL1_SCALE;
    }
    __syncthreads();

#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++) {
        uint32_t r = ti * 8u + j;
        if (r < nr) {
            float4 gf = *reinterpret_cast<const float4*>(sm_out + ti * 1024u + j * 128u + (lane << 2u));
            float gv[4] = { gf.x, gf.y, gf.z, gf.w };
            kimi::wht128(gv, kimi::INV_SQRT128);
            float* dst = gate_raw + (uint64_t(bt) * SHK2_BM + r) * KIMI_SHARED_FFN_TP6 + base;
            *reinterpret_cast<float4*>(dst) = make_float4(gv[0] * s0, gv[1] * s1, gv[2] * s2, gv[3] * s3);
        }
    }
}

// Stage 2B: bm=64 Double-Buffered K2=4 FC1 Up + WHT128 + SiTU + down_su + WHT128 -> down_btab
// Grid: (8, batch_tiles), Block: 256 threads (40 KB static SMEM -> 2 CTAs/SM!)
__global__ __launch_bounds__(256, 2)
void shared_k2_fc1_up_situ_kernel(
    const uint32_t* __restrict__ xpre_up,
    const float* __restrict__ gate_raw,
    const uint8_t* __restrict__ up_k2,
    const __half* __restrict__ scales_f16,
    uint32_t row_base,
    uint32_t M,
    uint32_t batch_tiles,
    uint32_t* __restrict__ down_btab)
{
    uint32_t c  = blockIdx.x;
    uint32_t bt = blockIdx.y;
    if (c >= SHK2_OUT_BLKS || bt >= batch_tiles) return;

    uint32_t t_row0 = row_base + bt * SHK2_BM;
    if (t_row0 >= M) return;
    uint32_t nr  = min(SHK2_BM, M - t_row0);
    uint32_t ati = (nr + 7u) >> 3u;

    uint32_t tid  = threadIdx.x;
    uint32_t j    = tid >> 5u;
    uint32_t lane = tid & 31u;

    __shared__ alignas(16) uint32_t sm_btab[2][4096];
    __shared__ alignas(16) uint32_t sm_wt[2][1024];

    const uint8_t* wbase  = up_k2 + uint64_t(c) * SHK2_IN_BLKS * SHK2_BLK_BYTES;
    const uint32_t* xbase = xpre_up + uint64_t(bt) * SHK2_IN_BLKS * 4096u;
    kimi::WordMap wm = kimi::map_word_pair<4u>(lane);

    float acc[8][4];
#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;

    uint32_t n_v4_b = ati * 128u;
    auto cp_stage = [&](uint32_t st, uint32_t kb) {
        const uint32_t* src = xbase + uint64_t(kb) * 4096u;
        for (uint32_t i = tid; i < n_v4_b; i += 256u) {
            kimi::cp_async16(sm_btab[st] + (i << 2u), src + (i << 2u));
        }
        kimi::cp_async16(sm_wt[st] + (tid << 2u), wbase + uint64_t(kb) * SHK2_BLK_BYTES + uint64_t(tid) * 16u);
        kimi::cp_async_commit();
    };

    zero_inactive_btab(sm_btab, n_v4_b, tid);
    cp_stage(0u, 0u);
    kimi::cp_async_wait<0>();
    __syncthreads();

    for (uint32_t kb = 0u; kb < SHK2_IN_BLKS; kb++) {
        uint32_t cur = kb & 1u;
        uint32_t nxt = cur ^ 1u;
        if (kb + 1u < SHK2_IN_BLKS) cp_stage(nxt, kb + 1u);
        pf_mma_k2_pipe<8u>(sm_wt[cur], sm_btab[cur], j, lane, wm, acc);
        if (kb + 1u < SHK2_IN_BLKS) {
            kimi::cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    float*    sm_out     = reinterpret_cast<float*>(sm_btab[0]);
    uint32_t* sm_wt_flat = reinterpret_cast<uint32_t*>(sm_wt[0]); // 8 KB = 4 * 512 u32!
    uint32_t col_o = (j << 4u) + (lane >> 2u);
    uint32_t r2    = (lane & 3u) << 1u;
    uint32_t base  = (c << 7u) + (lane << 2u);

    uint2 usv2 = *reinterpret_cast<const uint2*>(scales_f16 + SHK2_SC_UP_SV   + base);
    uint2 dsu2 = *reinterpret_cast<const uint2*>(scales_f16 + SHK2_SC_DOWN_SU + base);
    const __half2* usv = reinterpret_cast<const __half2*>(&usv2);
    const __half2* dsu = reinterpret_cast<const __half2*>(&dsu2);
    float u0 = __half2float(usv[0].x), u1 = __half2float(usv[0].y);
    float u2 = __half2float(usv[1].x), u3 = __half2float(usv[1].y);
    float d0 = __half2float(dsu[0].x), d1 = __half2float(dsu[0].y);
    float d2 = __half2float(dsu[1].x), d3 = __half2float(dsu[1].y);

#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++) {
        if (ti >= ati) break;
        float* tile = sm_out + ti * 1024u;
        tile[r2 * 128u + col_o]             = acc[ti][0] * kimi::MUL1_SCALE;
        tile[r2 * 128u + col_o + 8u]        = acc[ti][2] * kimi::MUL1_SCALE;
        tile[(r2 + 1u) * 128u + col_o]      = acc[ti][1] * kimi::MUL1_SCALE;
        tile[(r2 + 1u) * 128u + col_o + 8u] = acc[ti][3] * kimi::MUL1_SCALE;
    }
    __syncthreads();

    for (uint32_t k0 = 0u; k0 < ati; k0 += 4u) {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; q++) {
            uint32_t r = (k0 + q) * 8u + j;
            float dv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            if (r < nr) {
                float4 uf = *reinterpret_cast<const float4*>(sm_out + (k0 + q) * 1024u + j * 128u + (lane << 2u));
                float uv[4] = { uf.x, uf.y, uf.z, uf.w };
                kimi::wht128(uv, kimi::INV_SQRT128);
                float4 gf = *reinterpret_cast<const float4*>(gate_raw + (uint64_t(bt) * SHK2_BM + r) * KIMI_SHARED_FFN_TP6 + base);
                dv[0] = kimi::situ_join_f32(gf.x, uv[0] * u0, KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * d0;
                dv[1] = kimi::situ_join_f32(gf.y, uv[1] * u1, KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * d1;
                dv[2] = kimi::situ_join_f32(gf.z, uv[2] * u2, KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * d2;
                dv[3] = kimi::situ_join_f32(gf.w, uv[3] * u3, KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * d3;
                kimi::wht128(dv, kimi::INV_SQRT128);
            }
            kimi::store_bfrag(sm_wt_flat + q * 512u, j, lane, dv);
        }
        __syncthreads();
        uint32_t k_cnt = min(4u, ati - k0);
        uint32_t n_u4  = k_cnt * 128u;
        uint64_t dst_off = ((uint64_t(bt) * SHK2_OUT_BLKS + c) * 8u + k0) * 512u;
        if (tid < n_u4)          reinterpret_cast<uint4*>(down_btab + dst_off)[tid]        = reinterpret_cast<const uint4*>(sm_wt_flat)[tid];
        if (tid + 256u < n_u4)   reinterpret_cast<uint4*>(down_btab + dst_off)[tid + 256u] = reinterpret_cast<const uint4*>(sm_wt_flat)[tid + 256u];
        __syncthreads();
    }
}

// Stage 3: bm=64 Double-Buffered K2=4 Down GEMM -> WHT128 * down_sv -> out_f32[M, 7168]
// Grid: (56, batch_tiles), Block: 256 threads (40 KB static SMEM -> 2 CTAs/SM!)
// kFold selects the epilogue: SHK2_STORE writes p = y * down_sv (unchanged TP6 path); SHK2_FOLD_FIRST writes
// 0.f + p and SHK2_FOLD_ACC writes out + p, so calling shards 0..5 in order reproduces the comm_v5 owner
// reduce (((((0 + p0) + p1) + p2) + p3) + p4) + p5 bit for bit (_rn intrinsics forbid FMA contraction).
enum : uint32_t { SHK2_STORE = 0u, SHK2_FOLD_FIRST = 1u, SHK2_FOLD_ACC = 2u };

template <uint32_t kFold>
__global__ __launch_bounds__(256, 2)
void shared_k2_down_kernel(
    const uint32_t* __restrict__ down_btab,
    const uint8_t* __restrict__ down_k2,
    const __half* __restrict__ scales_f16,
    uint32_t row_base,
    uint32_t M,
    uint32_t batch_tiles,
    float* __restrict__ out_f32)
{
    uint32_t ob = blockIdx.x;
    uint32_t bt = blockIdx.y;
    if (ob >= SHK2_IN_BLKS || bt >= batch_tiles) return;

    uint32_t t_row0 = row_base + bt * SHK2_BM;
    if (t_row0 >= M) return;
    uint32_t nr  = min(SHK2_BM, M - t_row0);
    uint32_t ati = (nr + 7u) >> 3u;

    uint32_t tid  = threadIdx.x;
    uint32_t j    = tid >> 5u;
    uint32_t lane = tid & 31u;

    __shared__ alignas(16) uint32_t sm_btab[2][4096];
    __shared__ alignas(16) uint32_t sm_wt[2][1024];

    const uint8_t* wbase  = down_k2 + uint64_t(ob) * SHK2_OUT_BLKS * SHK2_BLK_BYTES;
    const uint32_t* xbase = down_btab + uint64_t(bt) * SHK2_OUT_BLKS * 4096u;
    kimi::WordMap wm = kimi::map_word_pair<4u>(lane);

    float acc[8][4];
#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;

    uint32_t n_v4_b = ati * 128u;
    auto cp_stage = [&](uint32_t st, uint32_t kb) {
        const uint32_t* src = xbase + uint64_t(kb) * 4096u;
        for (uint32_t i = tid; i < n_v4_b; i += 256u) {
            kimi::cp_async16(sm_btab[st] + (i << 2u), src + (i << 2u));
        }
        kimi::cp_async16(sm_wt[st] + (tid << 2u), wbase + uint64_t(kb) * SHK2_BLK_BYTES + uint64_t(tid) * 16u);
        kimi::cp_async_commit();
    };

    zero_inactive_btab(sm_btab, n_v4_b, tid);
    cp_stage(0u, 0u);
    kimi::cp_async_wait<0>();
    __syncthreads();

    for (uint32_t kb = 0u; kb < SHK2_OUT_BLKS; kb++) {
        uint32_t cur = kb & 1u;
        uint32_t nxt = cur ^ 1u;
        if (kb + 1u < SHK2_OUT_BLKS) cp_stage(nxt, kb + 1u);
        pf_mma_k2_pipe<8u>(sm_wt[cur], sm_btab[cur], j, lane, wm, acc);
        if (kb + 1u < SHK2_OUT_BLKS) {
            kimi::cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    float* sm_out = reinterpret_cast<float*>(sm_btab[0]);
    uint32_t col_o = (j << 4u) + (lane >> 2u);
    uint32_t r2    = (lane & 3u) << 1u;
    uint32_t base  = (ob << 7u) + (lane << 2u);
    uint2 dsv2 = *reinterpret_cast<const uint2*>(scales_f16 + SHK2_SC_DOWN_SV + base);
    const __half2* dsv = reinterpret_cast<const __half2*>(&dsv2);
    float s0 = __half2float(dsv[0].x), s1 = __half2float(dsv[0].y);
    float s2 = __half2float(dsv[1].x), s3 = __half2float(dsv[1].y);

#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++) {
        if (ti >= ati) break;
        float* tile = sm_out + ti * 1024u;
        tile[r2 * 128u + col_o]             = acc[ti][0] * kimi::MUL1_SCALE;
        tile[r2 * 128u + col_o + 8u]        = acc[ti][2] * kimi::MUL1_SCALE;
        tile[(r2 + 1u) * 128u + col_o]      = acc[ti][1] * kimi::MUL1_SCALE;
        tile[(r2 + 1u) * 128u + col_o + 8u] = acc[ti][3] * kimi::MUL1_SCALE;
    }
    __syncthreads();

#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++) {
        uint32_t r = ti * 8u + j;
        if (r < nr) {
            float4 yf = *reinterpret_cast<const float4*>(sm_out + ti * 1024u + j * 128u + (lane << 2u));
            float yv[4] = { yf.x, yf.y, yf.z, yf.w };
            kimi::wht128(yv, kimi::INV_SQRT128);
            float* dst = out_f32 + uint64_t(t_row0 + r) * KIMI_HIDDEN + base;
            if constexpr (kFold == SHK2_STORE) {
                *reinterpret_cast<float4*>(dst) = make_float4(yv[0] * s0, yv[1] * s1, yv[2] * s2, yv[3] * s3);
            } else {
                const float4 acc = (kFold == SHK2_FOLD_FIRST) ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
                                                              : *reinterpret_cast<const float4*>(dst);
                *reinterpret_cast<float4*>(dst) = make_float4(__fadd_rn(acc.x, __fmul_rn(yv[0], s0)),
                                                              __fadd_rn(acc.y, __fmul_rn(yv[1], s1)),
                                                              __fadd_rn(acc.z, __fmul_rn(yv[2], s2)),
                                                              __fadd_rn(acc.w, __fmul_rn(yv[3], s3)));
            }
        }
    }
}

// ============================================================================
// 2. BF16 Tensor-Core Router Prefill GEMM + Exact FP32 Top-16
//    - For E <= 160 (TP6 sharded): Fused 64x160 3-Stage K=64 GEMM + 1-Warp Top-16
//      (0 d_logits_scratch roundtrip, 0 B stack frame, 0 B spills, id_diff = 0!)
//    - For general E <= 896: 64x64 / 64x128 3-stage BF16 GEMM + fast Top-16
// ============================================================================
struct alignas(128) RouterFused160Smem {
    __nv_bfloat16 a[3][64][64];   // 24,576 B
    __nv_bfloat16 b[3][160][64];  // 61,440 B
};  // Total = 86,016 B (epilogue uses 40,960 B <= 86,016 B!)

// One 64-row tile of one router shard; shared by the single-shard and the multi-shard (replicated) kernels
// so every shard's candidates are computed by the identical instruction sequence.
__device__ __forceinline__ void router_fused_64x160_body(
    const __nv_bfloat16* __restrict__ x,        // [M, 7168]
    const __nv_bfloat16* __restrict__ w_router, // [E, 7168]
    const float* __restrict__ bias,             // [E]
    uint32_t router_offset,
    uint32_t E,                                 // <= 160
    kimi::RouterCand* __restrict__ out_cands,   // [M, 16]
    uint32_t M)
{
    constexpr uint32_t BM = 64u, BN = 160u;
    uint32_t tm = blockIdx.x;
    uint32_t m_base = tm * BM;
    if (m_base >= M) return;

    extern __shared__ uint8_t smem_raw[];
    RouterFused160Smem& sm = *reinterpret_cast<RouterFused160Smem*>(smem_raw);

    uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    uint32_t wy = warp >> 2u, wx = warp & 3u, g = lane >> 2u, t = lane & 3u;

    auto issue_stage = [&](uint32_t st, uint32_t k_off) {
#pragma unroll
        for (uint32_t c = 0u; c < 2u; c++) {
            uint32_t i = tid + c * 256u, r = i >> 3u, seg = i & 7u, swz = seg ^ (r & 7u), gm = m_base + r;
            if (gm < M) kimi::cp_async16(&sm.a[st][r][swz * 8u], x + uint64_t(gm) * KIMI_HIDDEN + k_off + seg * 8u);
            else        *reinterpret_cast<uint4*>(&sm.a[st][r][swz * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (uint32_t c = 0u; c < 5u; c++) {
            uint32_t i = tid + c * 256u, r = i >> 3u, seg = i & 7u, swz = seg ^ (r & 7u);
            if (r < E) kimi::cp_async16(&sm.b[st][r][swz * 8u], w_router + uint64_t(r) * KIMI_HIDDEN + k_off + seg * 8u);
            else       *reinterpret_cast<uint4*>(&sm.b[st][r][swz * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        kimi::cp_async_commit();
    };

    float acc[2][5][4];
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 5; ni++)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    constexpr uint32_t NUM_K = KIMI_HIDDEN / 64u;
    issue_stage(0u, 0u);
    issue_stage(1u, 64u);
    kimi::cp_async_wait<1>();
    __syncthreads();

    uint32_t cur = 0u, nxt2 = 2u;
    for (uint32_t ks = 0u; ks < NUM_K; ks++) {
        if (ks + 2u < NUM_K) issue_stage(nxt2, (ks + 2u) * 64u);
#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; kk++) {
            uint32_t s_lo = kk * 2u, s_hi = s_lo + 1u;
            uint32_t a[2][4];
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; mi++) {
                uint32_t r0 = wy * 32u + mi * 16u + g, r1 = r0 + 8u;
                a[mi][0] = *reinterpret_cast<const uint32_t*>(&sm.a[cur][r0][((s_lo ^ (r0 & 7u)) << 3u) + 2u * t]);
                a[mi][1] = *reinterpret_cast<const uint32_t*>(&sm.a[cur][r1][((s_lo ^ (r1 & 7u)) << 3u) + 2u * t]);
                a[mi][2] = *reinterpret_cast<const uint32_t*>(&sm.a[cur][r0][((s_hi ^ (r0 & 7u)) << 3u) + 2u * t]);
                a[mi][3] = *reinterpret_cast<const uint32_t*>(&sm.a[cur][r1][((s_hi ^ (r1 & 7u)) << 3u) + 2u * t]);
            }
#pragma unroll
            for (uint32_t ni = 0u; ni < 5u; ni++) {
                uint32_t wr = wx * 40u + ni * 8u + g;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&sm.b[cur][wr][((s_lo ^ (wr & 7u)) << 3u) + 2u * t]);
                b[1] = *reinterpret_cast<const uint32_t*>(&sm.b[cur][wr][((s_hi ^ (wr & 7u)) << 3u) + 2u * t]);
                kimi::mma_m16n8k16_bf16(acc[0][ni], a[0], b);
                kimi::mma_m16n8k16_bf16(acc[1][ni], a[1], b);
            }
        }
        if (ks + 2u < NUM_K)      kimi::cp_async_wait<1>();
        else if (ks + 1u < NUM_K) kimi::cp_async_wait<0>();
        if (ks + 1u < NUM_K)      __syncthreads();
        cur  = (cur  == 2u) ? 0u : (cur  + 1u);
        nxt2 = (nxt2 == 2u) ? 0u : (nxt2 + 1u);
    }

    __syncthreads();
    float* sm_log = reinterpret_cast<float*>(smem_raw);
#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; mi++) {
        uint32_t r0 = wy * 32u + mi * 16u + g, r1 = r0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 5u; ni++) {
            uint32_t e0 = wx * 40u + ni * 8u + 2u * t;
            sm_log[r0 * BN + e0]      = acc[mi][ni][0];
            sm_log[r0 * BN + e0 + 1u] = acc[mi][ni][1];
            sm_log[r1 * BN + e0]      = acc[mi][ni][2];
            sm_log[r1 * BN + e0 + 1u] = acc[mi][ni][3];
        }
    }
    __syncthreads();

    uint32_t top_k = (E < KIMI_TOP_K) ? E : KIMI_TOP_K;
    for (uint32_t r = warp; r < BM && (m_base + r) < M; r += 8u) {
        const float* rl = sm_log + r * BN;
        float sig0 = 0.0f, sig1 = 0.0f, sig2 = 0.0f, sig3 = 0.0f, sig4 = 0.0f;
        float val0 = -1e38f, val1 = -1e38f, val2 = -1e38f, val3 = -1e38f, val4 = -1e38f;
        auto load_e = [&](uint32_t e, float& sg, float& vl) {
            if (e < E) {
                sg = 1.0f / (1.0f + expf(-rl[e]));
                float bv = sg + bias[e];
                vl = isnan(bv) ? -1e38f : bv;
            }
        };
        load_e(lane,        sig0, val0);
        load_e(lane + 32u,  sig1, val1);
        load_e(lane + 64u,  sig2, val2);
        load_e(lane + 96u,  sig3, val3);
        load_e(lane + 128u, sig4, val4);

        kimi::RouterCand* dst = out_cands + uint64_t(m_base + r) * KIMI_TOP_K;
        for (uint32_t k = 0u; k < top_k; k++) {
            float bv = val0, bs = sig0;
            uint32_t be = lane;
            auto cmp = [&](float vv, float ss, uint32_t ee) {
                if (vv > bv || (vv == bv && ee < be)) { bv = vv; bs = ss; be = ee; }
            };
            cmp(val1, sig1, lane + 32u);
            cmp(val2, sig2, lane + 64u);
            cmp(val3, sig3, lane + 96u);
            cmp(val4, sig4, lane + 128u);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov    = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
                float os    = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; bs = os; }
            }
            if (lane == 0u) dst[k] = {bv, bs, router_offset + be};
            if (lane == be)        val0 = -1e38f;
            if (lane + 32u == be)  val1 = -1e38f;
            if (lane + 64u == be)  val2 = -1e38f;
            if (lane + 96u == be)  val3 = -1e38f;
            if (lane + 128u == be) val4 = -1e38f;
        }
        if (lane == 0u) {
            for (uint32_t k = top_k; k < KIMI_TOP_K; k++) {
                dst[k] = {-1e38f, 0.0f, 0xFFFFFFFFu};
            }
        }
    }
}

__global__ __launch_bounds__(256, 1)
void router_fused_64x160_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_router,
    const float* __restrict__ bias,
    uint32_t router_offset,
    uint32_t E,
    kimi::RouterCand* __restrict__ out_cands,
    uint32_t M)
{
    router_fused_64x160_body(x, w_router, bias, router_offset, E, out_cands, M);
}

// Replicated router: blockIdx.y selects the TP shard; shard s writes out_cands[s, M, 16].
__global__ __launch_bounds__(256, 1)
void router_fused_64x160_multi_kernel(
    const __nv_bfloat16* __restrict__ x,
    const RouterShardsV7 shards,
    kimi::RouterCand* __restrict__ out_cands,
    uint32_t M)
{
    const uint32_t s = blockIdx.y;
    router_fused_64x160_body(x, shards.w[s], shards.bias[s], shards.offset[s], shards.count[s],
                             out_cands + uint64_t(s) * M * KIMI_TOP_K, M);
}

struct alignas(128) RouterTcSmem {
    __nv_bfloat16 a[2][64][32];  // 8 KB (XOR-swizzled seg ^ (r & 3))
    __nv_bfloat16 b[2][64][32];  // 8 KB (XOR-swizzled seg ^ (r & 3))
};

__global__ __launch_bounds__(128, 4)
void router_bf16_tc_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,        // [M, 7168]
    const __nv_bfloat16* __restrict__ w_router, // [E, 7168]
    float* __restrict__ out_logits,             // [M, 896] (stride = KIMI_EXPERTS)
    uint32_t M,
    uint32_t E)
{
    uint32_t te = blockIdx.x;
    uint32_t tm = blockIdx.y;
    uint32_t m_base = tm * 64u;
    uint32_t e_base = te * 64u;
    if (m_base >= M || e_base >= E) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t wy   = warp >> 1u;
    uint32_t wx   = warp & 1u;
    uint32_t g    = lane >> 2u;
    uint32_t t    = lane & 3u;

    __shared__ RouterTcSmem sm;

    auto issue_stage = [&](uint32_t st, uint32_t k_off) {
#pragma unroll
        for (uint32_t i = 0u; i < 2u; i++) {
            uint32_t idx = tid + i * 128u;
            uint32_t r   = idx >> 2u;
            uint32_t seg = idx & 3u;
            uint32_t swz = seg ^ (r & 3u);

            uint32_t gm = m_base + r;
            if (gm < M) {
                kimi::cp_async16(&sm.a[st][r][swz * 8u], x + uint64_t(gm) * KIMI_HIDDEN + k_off + seg * 8u);
            } else {
                *reinterpret_cast<uint4*>(&sm.a[st][r][swz * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }

            uint32_t ge = e_base + r;
            if (ge < E) {
                kimi::cp_async16(&sm.b[st][r][swz * 8u], w_router + uint64_t(ge) * KIMI_HIDDEN + k_off + seg * 8u);
            } else {
                *reinterpret_cast<uint4*>(&sm.b[st][r][swz * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        kimi::cp_async_commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 4; ni++)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    issue_stage(0u, 0u);
    kimi::cp_async_wait<0>();
    __syncthreads();

    constexpr uint32_t NUM_K = KIMI_HIDDEN / 32u;
    for (uint32_t ks = 0u; ks < NUM_K; ks++) {
        uint32_t cur = ks & 1u;
        uint32_t nxt = cur ^ 1u;
        if (ks + 1u < NUM_K) issue_stage(nxt, (ks + 1u) * 32u);

#pragma unroll
        for (uint32_t kk = 0u; kk < 2u; kk++) {
            uint32_t s_lo = kk * 2u;
            uint32_t s_hi = s_lo + 1u;

            uint32_t a[2][4];
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; mi++) {
                uint32_t r0 = wy * 32u + mi * 16u + g;
                uint32_t r1 = r0 + 8u;
                a[mi][0] = *reinterpret_cast<const uint32_t*>(&sm.a[cur][r0][((s_lo ^ (r0 & 3u)) << 3u) + 2u * t]);
                a[mi][1] = *reinterpret_cast<const uint32_t*>(&sm.a[cur][r1][((s_lo ^ (r1 & 3u)) << 3u) + 2u * t]);
                a[mi][2] = *reinterpret_cast<const uint32_t*>(&sm.a[cur][r0][((s_hi ^ (r0 & 3u)) << 3u) + 2u * t]);
                a[mi][3] = *reinterpret_cast<const uint32_t*>(&sm.a[cur][r1][((s_hi ^ (r1 & 3u)) << 3u) + 2u * t]);
            }

#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ni++) {
                uint32_t wr = wx * 32u + ni * 8u + g;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&sm.b[cur][wr][((s_lo ^ (wr & 3u)) << 3u) + 2u * t]);
                b[1] = *reinterpret_cast<const uint32_t*>(&sm.b[cur][wr][((s_hi ^ (wr & 3u)) << 3u) + 2u * t]);
                kimi::mma_m16n8k16_bf16(acc[0][ni], a[0], b);
                kimi::mma_m16n8k16_bf16(acc[1][ni], a[1], b);
            }
        }

        if (ks + 1u < NUM_K) {
            kimi::cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; mi++) {
        uint32_t gr0 = m_base + wy * 32u + mi * 16u + g;
        uint32_t gr1 = gr0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ni++) {
            uint32_t ge0 = e_base + wx * 32u + ni * 8u + 2u * t;
            uint32_t ge1 = ge0 + 1u;
            if (gr0 < M) {
                if (ge0 < E) out_logits[uint64_t(gr0) * KIMI_EXPERTS + ge0] = acc[mi][ni][0];
                if (ge1 < E) out_logits[uint64_t(gr0) * KIMI_EXPERTS + ge1] = acc[mi][ni][1];
            }
            if (gr1 < M) {
                if (ge0 < E) out_logits[uint64_t(gr1) * KIMI_EXPERTS + ge0] = acc[mi][ni][2];
                if (ge1 < E) out_logits[uint64_t(gr1) * KIMI_EXPERTS + ge1] = acc[mi][ni][3];
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void router_topk16_full_v7_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_gates,
    uint32_t M,
    uint32_t num_experts)
{
    uint32_t row = blockIdx.x;
    if (row >= M) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    __shared__ float    sm_sig[KIMI_EXPERTS];
    __shared__ float    sm_warp_val[8];
    __shared__ uint32_t sm_warp_id[8];
    __shared__ uint32_t sm_win_id;
    __shared__ uint32_t sm_sel_ids[KIMI_TOP_K];
    __shared__ float    sm_sel_w[KIMI_TOP_K];

    const float* row_l = logits + uint64_t(row) * KIMI_EXPERTS;
    float    my_v[4];
    uint32_t my_e[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
        uint32_t e = tid + i * 256u;
        my_e[i] = e;
        if (e < num_experts) {
            float sig = 1.0f / (1.0f + expf(-row_l[e]));
            sm_sig[e] = sig;
            float bv = sig + bias[e];
            my_v[i] = isnan(bv) ? -1e38f : bv;
        } else {
            my_v[i] = -1e38f;
        }
    }
    uint32_t top_k = (num_experts < KIMI_TOP_K) ? num_experts : KIMI_TOP_K;
    if (tid < KIMI_TOP_K) {
        sm_sel_ids[tid] = 0xFFFFFFFFu;
        sm_sel_w[tid]   = 0.0f;
    }
    __syncthreads();

    for (uint32_t k = 0u; k < top_k; k++) {
        float best_v = my_v[0];
        uint32_t best_e = my_e[0];
#pragma unroll
        for (uint32_t i = 1u; i < 4u; i++) {
            if (my_v[i] > best_v || (my_v[i] == best_v && my_e[i] < best_e)) {
                best_v = my_v[i];
                best_e = my_e[i];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0u) {
            sm_warp_val[warp] = best_v;
            sm_warp_id[warp]  = best_e;
        }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < 8u) ? sm_warp_val[lane] : -1e38f;
            uint32_t we = (lane < 8u) ? sm_warp_id[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, we, off);
                if (ov > wv || (ov == wv && oe < we)) {
                    wv = ov;
                    we = oe;
                }
            }
            if (lane == 0u) {
                sm_win_id     = we;
                sm_sel_ids[k] = we;
                sm_sel_w[k]   = (we < num_experts) ? sm_sig[we] : 0.0f;
            }
        }
        __syncthreads();
        uint32_t win_e = sm_win_id;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; i++) {
            if (my_e[i] == win_e) my_v[i] = -1e38f;
        }
        __syncthreads();
    }

    if (tid < KIMI_TOP_K) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < KIMI_TOP_K; k++) sum += sm_sel_w[k];
        float inv = (sum > 0.0f) ? (KIMI_ROUTE_SCALE / sum) : 0.0f;
        out_ids[uint64_t(row) * KIMI_TOP_K + tid]   = sm_sel_ids[tid];
        out_gates[uint64_t(row) * KIMI_TOP_K + tid] = sm_sel_w[tid] * inv;
    }
}

__global__ __launch_bounds__(256, 4)
void router_topk16_local_v7_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t router_offset,
    uint32_t router_count,
    kimi::RouterCand* __restrict__ out_cands,
    uint32_t M)
{
    uint32_t row = blockIdx.x;
    if (row >= M) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    __shared__ float    sm_sig[256];
    __shared__ float    sm_warp_val[8];
    __shared__ uint32_t sm_warp_id[8];
    __shared__ uint32_t sm_win_local;
    __shared__ kimi::RouterCand sm_sel[KIMI_TOP_K];

    const float* row_l = logits + uint64_t(row) * KIMI_EXPERTS;
    float my_v = -1e38f;
    uint32_t my_e = tid;
    if (tid < router_count) {
        float sig = 1.0f / (1.0f + expf(-row_l[tid]));
        sm_sig[tid] = sig;
        float bv = sig + bias[tid];
        my_v = isnan(bv) ? -1e38f : bv;
    }
    __syncthreads();

    uint32_t top_k = (router_count < KIMI_TOP_K) ? router_count : KIMI_TOP_K;
    for (uint32_t k = 0u; k < top_k; k++) {
        float bv = my_v;
        uint32_t be = my_e;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        if (lane == 0u) { sm_warp_val[warp] = bv; sm_warp_id[warp] = be; }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < 8u) ? sm_warp_val[lane] : -1e38f;
            uint32_t we = (lane < 8u) ? sm_warp_id[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, we, off);
                if (ov > wv || (ov == wv && oe < we)) { wv = ov; we = oe; }
            }
            if (lane == 0u) {
                sm_win_local = we;
                sm_sel[k] = {wv, (we < router_count) ? sm_sig[we] : 0.0f, router_offset + we};
            }
        }
        __syncthreads();
        if (tid == sm_win_local) my_v = -1e38f;
        __syncthreads();
    }
    if (tid < KIMI_TOP_K) {
        out_cands[uint64_t(row) * KIMI_TOP_K + tid] =
            (tid < top_k) ? sm_sel[tid] : kimi::RouterCand{-1e38f, 0.0f, 0xFFFFFFFFu};
    }
}

static bool ensure_router_smem_optin(const void* kernel, size_t bytes) {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess) return false;
    if (attr.maxDynamicSharedSizeBytes < int(bytes)) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// 3. Fast GPU Sparse-Union + Per-Query uint64_t Bitmask Builder
// ============================================================================
static constexpr uint32_t SU_WORDS_PER_BLK = 1024u;

__global__ __launch_bounds__(256, 4)
void su_mark_bitmap_kernel(
    const uint32_t* __restrict__ topk_pos,
    uint64_t total_entries,
    uint32_t kv_len,
    uint32_t* __restrict__ word_bitmap)
{
    // 64-bit index/stride: M_slab * keep_k can reach or exceed 2^32 entries,
    // and a 32-bit `i += stride` would wrap and revisit entries.
    const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = idx; i < total_entries; i += stride) {
        uint32_t pos = topk_pos[i];
        if (pos < kv_len) {
            atomicOr(&word_bitmap[pos >> 5u], 1u << (pos & 31u));
        }
    }
}

__global__ __launch_bounds__(256, 4)
void su_block_popcnt_kernel(
    const uint32_t* __restrict__ word_bitmap,
    uint32_t num_words,
    uint32_t* __restrict__ block_counts)
{
    uint32_t blk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t w0 = blk * SU_WORDS_PER_BLK;

    uint32_t cnt = 0u;
#pragma unroll
    for (uint32_t c = 0u; c < 4u; c++) {
        uint32_t w = w0 + tid + c * 256u;
        if (w < num_words) cnt += __popc(word_bitmap[w]);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, off);
    __shared__ uint32_t sm_w[8];
    if (lane == 0u) sm_w[warp] = cnt;
    __syncthreads();
    if (warp == 0u) {
        uint32_t v = (lane < 8u) ? sm_w[lane] : 0u;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) block_counts[blk] = v;
    }
}

__global__ __launch_bounds__(256, 1)
void su_scan_blocks_kernel(
    const uint32_t* __restrict__ block_counts,
    uint32_t num_blocks,
    uint32_t* __restrict__ block_offsets,
    uint32_t* __restrict__ d_num_active)
{
    if (threadIdx.x == 0u) {
        uint32_t acc = 0u;
        for (uint32_t b = 0u; b < num_blocks; b++) {
            block_offsets[b] = acc;
            acc += block_counts[b];
        }
        *d_num_active = acc;
    }
}

__global__ __launch_bounds__(256, 4)
void su_emit_union_kernel(
    const uint32_t* __restrict__ word_bitmap,
    const uint32_t* __restrict__ block_offsets,
    uint32_t num_words,
    uint32_t kv_len,
    uint32_t* __restrict__ active_keys,
    uint32_t* __restrict__ pos_to_uidx)
{
    uint32_t blk  = blockIdx.x;
    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t w_base = blk * SU_WORDS_PER_BLK + tid * 4u;

    uint32_t words[4];
    uint32_t t_cnt = 0u;
#pragma unroll
    for (uint32_t c = 0u; c < 4u; c++) {
        uint32_t w = w_base + c;
        words[c] = (w < num_words) ? word_bitmap[w] : 0u;
        t_cnt += __popc(words[c]);
    }

    uint32_t w_inc = t_cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t v = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
        if (lane >= uint32_t(off)) w_inc += v;
    }
    __shared__ uint32_t sm_wtot[8];
    if (lane == 31u) sm_wtot[warp] = w_inc;
    __syncthreads();
    if (warp == 0u) {
        uint32_t wt = (lane < 8u) ? sm_wtot[lane] : 0u;
        uint32_t ws = wt;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t v = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            if (lane >= uint32_t(off)) ws += v;
        }
        if (lane < 8u) sm_wtot[lane] = ws - wt;
    }
    __syncthreads();

    uint32_t out_off = block_offsets[blk] + sm_wtot[warp] + (w_inc - t_cnt);

#pragma unroll
    for (uint32_t c = 0u; c < 4u; c++) {
        uint32_t mask = words[c];
        uint32_t pos_base = (w_base + c) << 5u;
        while (mask != 0u) {
            uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
            uint32_t pos = pos_base + bit;
            if (pos < kv_len) {
                active_keys[out_off] = pos;
                pos_to_uidx[pos]     = out_off;
                out_off++;
            }
            mask &= (mask - 1u);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void su_build_query_mask_kernel(
    const uint32_t* __restrict__ topk_pos,
    const uint32_t* __restrict__ pos_to_uidx,
    uint32_t M_slab,
    uint32_t keep_k,
    uint32_t kv_len,
    uint32_t mask_words,
    uint64_t* __restrict__ active_mask)
{
    uint32_t q = blockIdx.y;
    if (q >= M_slab) return;
    uint32_t k = blockIdx.x * 256u + threadIdx.x;
    if (k >= keep_k) return;

    uint32_t pos = topk_pos[uint64_t(q) * keep_k + k];
    if (pos < kv_len) {
        uint32_t uidx = pos_to_uidx[pos];
        uint32_t word = uidx >> 6u;
        uint32_t bit  = uidx & 63u;
        atomicOr(reinterpret_cast<unsigned long long*>(&active_mask[uint64_t(q) * mask_words + word]),
                 1ULL << bit);
    }
}

}  // namespace

namespace {

bool launch_shared_k2_impl(
    const __nv_bfloat16* x_ffn,
    const uint8_t* gate_k2,
    const uint8_t* up_k2,
    const uint8_t* down_k2,
    const __half* scales_f16,
    float* out_f32,
    uint32_t M,
    uint32_t fold_mode,
    SharedK2PrefillScratch& sc,
    cudaStream_t stream)
{
    if (M == 0u || !x_ffn || !gate_k2 || !up_k2 || !down_k2 || !scales_f16 || !out_f32 || !sc.xpre_gate) {
        return false;
    }
    const uint8_t* g_ptr = gate_k2;
    const uint8_t* u_ptr = up_k2;
    const uint8_t* d_ptr = down_k2;
    const __half*  s_ptr = scales_f16;

    // Stage 5.30 MiB weights+scales into L2-cached DEV scratch when M >= 256 (eliminates ~336 MiB VMM traffic!)
    if (M >= 256u && sc.w_stage) {
        uint8_t* dg = sc.w_stage;
        uint8_t* du = dg + SHK2_W_GATE_BYTES;
        uint8_t* dd = du + SHK2_W_UP_BYTES;
        __half*  ds = reinterpret_cast<__half*>(dd + SHK2_W_DOWN_BYTES);
        if (cudaMemcpyAsync(dg, gate_k2, SHK2_W_GATE_BYTES, cudaMemcpyDefault, stream) != cudaSuccess ||
            cudaMemcpyAsync(du, up_k2,   SHK2_W_UP_BYTES,   cudaMemcpyDefault, stream) != cudaSuccess ||
            cudaMemcpyAsync(dd, down_k2, SHK2_W_DOWN_BYTES, cudaMemcpyDefault, stream) != cudaSuccess ||
            cudaMemcpyAsync(ds, scales_f16, SHK2_SC_BYTES,  cudaMemcpyDefault, stream) != cudaSuccess) {
            return false;
        }
        g_ptr = dg; u_ptr = du; d_ptr = dd; s_ptr = ds;
    }

    // Keep per-slab working set inside GB10 24 MiB L2 so xpre_gate, xpre_up, gate_raw, and down_btab stay L2-resident
    // (12 tiles = 768 rows = 96 CTAs = 1 exact 2-CTA/SM wave on 48 SMs; 8 tiles = 512 rows -> 14 MiB total xpre).
    constexpr uint32_t slab_tiles = 12u;
    const uint32_t slab_rows = slab_tiles * SHK2_BM;
    for (uint32_t r0 = 0u; r0 < M; r0 += slab_rows) {
        uint32_t rem = M - r0;
        uint32_t rows_this = (rem < slab_rows) ? rem : slab_rows;
        uint32_t b_tiles = (rows_this + SHK2_BM - 1u) / SHK2_BM;

        shared_k2_prep_wht_kernel<<<dim3(SHK2_IN_BLKS, b_tiles), 256, 0, stream>>>(
            x_ffn, s_ptr, r0, M, b_tiles, sc.xpre_gate, sc.xpre_up);
        shared_k2_fc1_gate_kernel<<<dim3(SHK2_OUT_BLKS, b_tiles), 256, 0, stream>>>(
            sc.xpre_gate, g_ptr, s_ptr, r0, M, b_tiles, sc.gate_raw);
        shared_k2_fc1_up_situ_kernel<<<dim3(SHK2_OUT_BLKS, b_tiles), 256, 0, stream>>>(
            sc.xpre_up, sc.gate_raw, u_ptr, s_ptr, r0, M, b_tiles, sc.down_btab);
        const dim3 dn_grid(SHK2_IN_BLKS, b_tiles);
        if (fold_mode == SHK2_FOLD_FIRST) {
            shared_k2_down_kernel<SHK2_FOLD_FIRST><<<dn_grid, 256, 0, stream>>>(
                sc.down_btab, d_ptr, s_ptr, r0, M, b_tiles, out_f32);
        } else if (fold_mode == SHK2_FOLD_ACC) {
            shared_k2_down_kernel<SHK2_FOLD_ACC><<<dn_grid, 256, 0, stream>>>(
                sc.down_btab, d_ptr, s_ptr, r0, M, b_tiles, out_f32);
        } else {
            shared_k2_down_kernel<SHK2_STORE><<<dn_grid, 256, 0, stream>>>(
                sc.down_btab, d_ptr, s_ptr, r0, M, b_tiles, out_f32);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool launch_shared_k2_prefill_v7(
    const __nv_bfloat16* x_ffn,
    const uint8_t* gate_k2,
    const uint8_t* up_k2,
    const uint8_t* down_k2,
    const __half* scales_f16,
    float* out_f32,
    uint32_t M,
    SharedK2PrefillScratch& sc,
    cudaStream_t stream)
{
    return launch_shared_k2_impl(x_ffn, gate_k2, up_k2, down_k2, scales_f16, out_f32, M, SHK2_STORE, sc, stream);
}

bool launch_shared_k2_prefill_v7_fold(
    const __nv_bfloat16* x_ffn,
    const uint8_t* gate_k2,
    const uint8_t* up_k2,
    const uint8_t* down_k2,
    const __half* scales_f16,
    float* acc_f32,
    uint32_t M,
    bool first_shard,
    SharedK2PrefillScratch& sc,
    cudaStream_t stream)
{
    return launch_shared_k2_impl(x_ffn, gate_k2, up_k2, down_k2, scales_f16, acc_f32, M,
                                 first_shard ? SHK2_FOLD_FIRST : SHK2_FOLD_ACC, sc, stream);
}

bool launch_router_bf16_tc_prefill_v7(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_router,
    const float* bias,
    uint32_t* out_ids,
    float* out_gates,
    float* d_logits_scratch,
    uint32_t M,
    uint32_t num_experts,
    cudaStream_t stream)
{
    if (M == 0u || num_experts == 0u || num_experts > KIMI_EXPERTS ||
        !x || !w_router || !bias || !out_ids || !out_gates || !d_logits_scratch) {
        return false;
    }
    dim3 grid_g((num_experts + 63u) / 64u, (M + 63u) / 64u);
    router_bf16_tc_gemm_kernel<<<grid_g, 128, 0, stream>>>(x, w_router, d_logits_scratch, M, num_experts);
    router_topk16_full_v7_kernel<<<M, 256, 0, stream>>>(d_logits_scratch, bias, out_ids, out_gates, M, num_experts);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_router_bf16_tc_local_prefill_v7(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_router,
    const float* bias,
    uint32_t router_offset,
    uint32_t router_count,
    kimi::RouterCand* out_cands,
    float* d_logits_scratch,
    uint32_t M,
    cudaStream_t stream)
{
    if (M == 0u || router_count == 0u || router_count > 256u ||
        !x || !w_router || !bias || !out_cands || !d_logits_scratch) {
        return false;
    }
    if (router_count <= 160u && ensure_router_smem_optin(
            reinterpret_cast<const void*>(router_fused_64x160_kernel), sizeof(RouterFused160Smem))) {
        const __nv_bfloat16* w_ptr = w_router;
        // Stage [router_count, 7168] BF16 (<= 2.19 MiB) into [M, 896] FP32 scratch when M >= 1024 (>= 3.50 MiB)!
        size_t w_bytes = size_t(router_count) * KIMI_HIDDEN * sizeof(__nv_bfloat16);
        size_t scr_cap = size_t(M) * KIMI_EXPERTS * sizeof(float);
        if (M >= 1024u && scr_cap >= w_bytes) {
            if (cudaMemcpyAsync(d_logits_scratch, w_router, w_bytes, cudaMemcpyDefault, stream) != cudaSuccess) {
                return false;
            }
            w_ptr = reinterpret_cast<const __nv_bfloat16*>(d_logits_scratch);
        }
        router_fused_64x160_kernel<<<(M + 63u) / 64u, 256, sizeof(RouterFused160Smem), stream>>>(
            x, w_ptr, bias, router_offset, router_count, out_cands, M);
        return cudaGetLastError() == cudaSuccess;
    }

    dim3 grid_g((router_count + 63u) / 64u, (M + 63u) / 64u);
    router_bf16_tc_gemm_kernel<<<grid_g, 128, 0, stream>>>(x, w_router, d_logits_scratch, M, router_count);
    router_topk16_local_v7_kernel<<<M, 256, 0, stream>>>(
        d_logits_scratch, bias, router_offset, router_count, out_cands, M);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_router_bf16_tc_local_multi_prefill_v7(
    const __nv_bfloat16* x,
    const RouterShardsV7& shards,
    uint32_t n_shards,
    kimi::RouterCand* out_cands,
    float* d_logits_scratch,
    uint32_t M,
    cudaStream_t stream)
{
    if (M == 0u || n_shards == 0u || n_shards > KIMI_TP_RANKS || !x || !out_cands || !d_logits_scratch) {
        return false;
    }
    bool fused = true;
    for (uint32_t s = 0u; s < n_shards; s++) {
        if (!shards.w[s] || !shards.bias[s] || shards.count[s] == 0u || shards.count[s] > 256u) return false;
        fused = fused && shards.count[s] <= 160u;
    }
    // Same kernel family as launch_router_bf16_tc_local_prefill_v7 picks for every shard (fused iff E <= 160
    // and the opt-in succeeds), so the candidates match the per-rank TP6 router bit for bit.
    fused = fused &&
            ensure_router_smem_optin(reinterpret_cast<const void*>(router_fused_64x160_kernel),
                                     sizeof(RouterFused160Smem)) &&
            ensure_router_smem_optin(reinterpret_cast<const void*>(router_fused_64x160_multi_kernel),
                                     sizeof(RouterFused160Smem));
    if (!fused) {
        for (uint32_t s = 0u; s < n_shards; s++) {
            if (!launch_router_bf16_tc_local_prefill_v7(x, shards.w[s], shards.bias[s], shards.offset[s],
                                                        shards.count[s], out_cands + uint64_t(s) * M * KIMI_TOP_K,
                                                        d_logits_scratch, M, stream)) {
                return false;
            }
        }
        return true;
    }
    router_fused_64x160_multi_kernel<<<dim3((M + 63u) / 64u, n_shards), 256, sizeof(RouterFused160Smem), stream>>>(
        x, shards, out_cands, M);
    return cudaGetLastError() == cudaSuccess;
}

bool MlaSparseUnionScratch::alloc(uint32_t max_kv_len_, size_t max_mask_u64_) {
    free();
    if (max_kv_len_ == 0u || max_mask_u64_ == 0u) return false;
    max_kv_len = max_kv_len_;
    uint32_t max_words  = (max_kv_len + 31u) >> 5u;
    uint32_t max_blocks = (max_words + SU_WORDS_PER_BLK - 1u) / SU_WORDS_PER_BLK;
    if (max_blocks == 0u) max_blocks = 1u;
    size_t min_one_row = size_t((max_kv_len + 63u) >> 6u);
    max_mask_u64 = (max_mask_u64_ < min_one_row) ? min_one_row : max_mask_u64_;

    size_t sz_wb   = size_t(max_words) * sizeof(uint32_t);
    size_t sz_blk  = size_t(max_blocks) * sizeof(uint32_t);
    size_t sz_pos  = size_t(max_kv_len) * sizeof(uint32_t);
    size_t sz_mask = max_mask_u64 * sizeof(uint64_t);

    if (cudaMalloc(&d_word_bitmap,   sz_wb)   != cudaSuccess ||
        cudaMalloc(&d_block_counts,  sz_blk)  != cudaSuccess ||
        cudaMalloc(&d_block_offsets, sz_blk)  != cudaSuccess ||
        cudaMalloc(&d_num_active,    sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_pos_to_uidx,   sz_pos)  != cudaSuccess ||
        cudaMalloc(&d_active_keys,   sz_pos)  != cudaSuccess ||
        cudaMalloc(&d_active_mask,   sz_mask) != cudaSuccess ||
        cudaMallocHost(&h_num_active, sizeof(uint32_t)) != cudaSuccess) {
        free();
        return false;
    }
    total_bytes = sz_wb + 2ull * sz_blk + sizeof(uint32_t) + 2ull * sz_pos + sz_mask;
    return true;
}

void MlaSparseUnionScratch::free() {
    auto sf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    sf(d_word_bitmap);
    sf(d_block_counts);
    sf(d_block_offsets);
    sf(d_num_active);
    sf(d_pos_to_uidx);
    sf(d_active_keys);
    sf(d_active_mask);
    if (h_num_active) { cudaFreeHost(h_num_active); h_num_active = nullptr; }
    max_kv_len = 0u;
    max_mask_u64 = 0u;
    total_bytes = 0u;
}

bool launch_build_mla_sparse_union_v7(
    const uint32_t* d_topk_pos,
    uint32_t M_slab,
    uint32_t keep_k,
    uint32_t kv_len,
    MlaSparseUnionScratch& sc,
    uint32_t* out_num_active,
    cudaStream_t stream,
    uint32_t max_active_cap)
{
    if (!d_topk_pos || !out_num_active || M_slab == 0u || keep_k == 0u) return false;
    if (kv_len > sc.max_kv_len) return false;
    if (kv_len == 0u) {
        *out_num_active = 0u;
        return true;
    }

    uint32_t num_words  = (kv_len + 31u) >> 5u;
    uint32_t num_blocks = (num_words + SU_WORDS_PER_BLK - 1u) / SU_WORDS_PER_BLK;
    if (cudaMemsetAsync(sc.d_word_bitmap, 0, size_t(num_words) * sizeof(uint32_t), stream) != cudaSuccess) {
        return false;
    }

    const uint64_t total_entries = uint64_t(M_slab) * keep_k;
    const uint32_t grid_mark = uint32_t(std::min<uint64_t>(512u, (total_entries + 255u) / 256u));
    su_mark_bitmap_kernel<<<grid_mark, 256, 0, stream>>>(d_topk_pos, total_entries, kv_len, sc.d_word_bitmap);
    su_block_popcnt_kernel<<<num_blocks, 256, 0, stream>>>(sc.d_word_bitmap, num_words, sc.d_block_counts);
    su_scan_blocks_kernel<<<1, 256, 0, stream>>>(sc.d_block_counts, num_blocks, sc.d_block_offsets, sc.d_num_active);
    su_emit_union_kernel<<<num_blocks, 256, 0, stream>>>(
        sc.d_word_bitmap, sc.d_block_offsets, num_words, kv_len, sc.d_active_keys, sc.d_pos_to_uidx);

    if (cudaMemcpyAsync(sc.h_num_active, sc.d_num_active, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

    uint32_t num_active = *sc.h_num_active;
    *out_num_active = num_active;
    if (num_active == 0u) return true;
    if (max_active_cap > 0u && num_active > max_active_cap) return true;

    uint32_t mask_words = (num_active + 63u) >> 6u;
    if (size_t(M_slab) * size_t(mask_words) > sc.max_mask_u64) return false;
    if (cudaMemsetAsync(sc.d_active_mask, 0, size_t(M_slab) * size_t(mask_words) * sizeof(uint64_t), stream) != cudaSuccess) {
        return false;
    }
    dim3 grid_mask((keep_k + 255u) / 256u, M_slab);
    su_build_query_mask_kernel<<<grid_mask, 256, 0, stream>>>(
        d_topk_pos, sc.d_pos_to_uidx, M_slab, keep_k, kv_len, mask_words, sc.d_active_mask);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace kimi_v7
