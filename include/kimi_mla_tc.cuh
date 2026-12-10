// kimi_mla_tc.cuh — Tensor-Core (BF16 m16n8k16) tiled attention core for absorbed MLA
// (ctx_v6/tree_mla_paged.cu, src/kernels_kda_mla.cu). Active only with KIMI_TURBO_MLA_TC=1 and --turbo.
//
// Each 256-thread CTA (8 warps) handles all 16 local heads of one query row and one split of keys [k0, k1):
//   - Double-buffered 16-key tiles (576 BF16 = 72 uint4 chunks per key) are staged into SMEM via 16-byte
//     cp.async with a row-XOR swizzle (chunk ^ (row & 7)), giving 0 bank conflicts for both ldmatrix.x4
//     (Q*K^T) and ldmatrix.x4.trans (P*V) with zero row-padding bytes.
//   - Invalid/skipped key slots (resolve(ki) == nullptr) are zero-filled in SMEM so P*V (0 * V) never sees
//     stale NaN/Inf from earlier tiles or uninitialized memory.
//   - Q fragments stay in registers across all tiles: warp w owns latent dims [w*64, w*64+64) (4 k-steps)
//     and warps 0..3 also own RoPE dims [w*16, w*16+16) (1 k-step).
//   - One online-softmax rescale per 16-key tile (skipped when the tile does not raise the running max),
//     producing BF16 P[16][16] (stored at 24-BF16 stride for 0-conflict ldmatrix.x4) and accumulating
//     O = alpha * O + P * V via 8 mma_m16n8k16_bf16 instructions per warp into FP32 acc[8][4].
//   - 3 CTA barriers per 16-key tile, overlapping the next tile's cp.async across all of Q*K^T, softmax, and P*V.
#pragma once

// 1 = compile Tensor-Core --turbo MLA kernels, 0 = compiled out (default, byte-identical ptxas to base).
#ifndef KIMI_TURBO_MLA_TC
#define KIMI_TURBO_MLA_TC 0
#endif

#if KIMI_TURBO_MLA_TC || defined(KIMI_MLA_TC_AB_TEST)

#include "kimi_ptx.cuh"

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace mla_tc {

constexpr uint32_t THREADS    = 256u;
constexpr uint32_t HEADS      = 16u;
constexpr uint32_t TILE_KEYS  = 16u;
constexpr uint32_t ROW_CHUNKS = 72u;   // 64 latent (512 BF16) + 8 rope (64 BF16), 16 B each
constexpr uint32_t P_STRIDE   = 24u;   // 24 BF16 = 48 B = 12 banks -> 0 bank conflicts for ldmatrix.x4

struct alignas(16) Smem {
    uint4 tile[2][TILE_KEYS][ROW_CHUNKS];      // 36,864 B
    float scores[8][HEADS][TILE_KEYS];         //  8,192 B
    __nv_bfloat16 p[HEADS][P_STRIDE];          //    768 B
    const __nv_bfloat16* key[3][TILE_KEYS];    //    384 B
    float alpha[HEADS];                        //     64 B
    float inv[HEADS];                          //     64 B
};
static_assert(sizeof(Smem) == 46336u, "MlaTc Smem must stay under 48 KiB for 2 CTAs/SM without dynamic SMEM");

// Bijection on [0..63] and on [64..71]; spreads 8 consecutive rows across all 8 four-bank groups.
__device__ __forceinline__ uint32_t swizzle_chunk(uint32_t row, uint32_t c) {
    return c ^ (row & 7u);
}

__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

template <bool Transpose>
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&reg)[4], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
                     : "r"(addr) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
                     : "r"(addr) : "memory");
    }
}

// Loads all 16 heads of one query row into m16n8k16 A-fragments distributed across 8 warps.
__device__ __forceinline__ void load_q_frags(
    uint32_t q[5][4],
    const __nv_bfloat16* __restrict__ q_abs_row,  // [16, 512]
    const __nv_bfloat16* __restrict__ q_pe_row)   // [16, 64]
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g    = lane >> 2u;   // 0..7
    const uint32_t t    = lane & 3u;    // 0..3

#pragma unroll
    for (uint32_t step = 0u; step < 4u; step++) {
        const uint32_t col = warp * 64u + step * 16u + t * 2u;
        const __nv_bfloat16* p0 = q_abs_row + uint64_t(g) * 512u + col;
        const __nv_bfloat16* p1 = q_abs_row + uint64_t(g + 8u) * 512u + col;
        q[step][0] = *reinterpret_cast<const uint32_t*>(p0);
        q[step][1] = *reinterpret_cast<const uint32_t*>(p1);
        q[step][2] = *reinterpret_cast<const uint32_t*>(p0 + 8u);
        q[step][3] = *reinterpret_cast<const uint32_t*>(p1 + 8u);
    }
    if (warp < 4u) {
        const uint32_t col = warp * 16u + t * 2u;
        const __nv_bfloat16* p0 = q_pe_row + uint64_t(g) * 64u + col;
        const __nv_bfloat16* p1 = q_pe_row + uint64_t(g + 8u) * 64u + col;
        q[4][0] = *reinterpret_cast<const uint32_t*>(p0);
        q[4][1] = *reinterpret_cast<const uint32_t*>(p1);
        q[4][2] = *reinterpret_cast<const uint32_t*>(p0 + 8u);
        q[4][3] = *reinterpret_cast<const uint32_t*>(p1 + 8u);
    }
}

__device__ __forceinline__ void tc_scores(
    const uint4 (&tile)[TILE_KEYS][ROW_CHUNKS],
    const uint32_t q[5][4],
    float (&scores)[8][HEADS][TILE_KEYS])
{
    const uint32_t warp   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t row    = (lane & 7u) | ((lane >> 4u) << 3u);
    const uint32_t col_u4 = (lane >> 3u) & 1u;

    float dot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (uint32_t step = 0u; step < 4u; step++) {
        const uint32_t c = warp * 8u + step * 2u + col_u4;
        uint32_t b[4];
        ldmatrix_x4<false>(b, &tile[row][swizzle_chunk(row, c)]);
        kimi::mma_m16n8k16_bf16(dot0, q[step], &b[0]);
        kimi::mma_m16n8k16_bf16(dot1, q[step], &b[2]);
    }
    if (warp < 4u) {
        const uint32_t c = 64u + warp * 2u + col_u4;
        uint32_t b[4];
        ldmatrix_x4<false>(b, &tile[row][swizzle_chunk(row, c)]);
        kimi::mma_m16n8k16_bf16(dot0, q[4], &b[0]);
        kimi::mma_m16n8k16_bf16(dot1, q[4], &b[2]);
    }

    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    *reinterpret_cast<float2*>(&scores[warp][g][t * 2u])           = make_float2(dot0[0], dot0[1]);
    *reinterpret_cast<float2*>(&scores[warp][g + 8u][t * 2u])      = make_float2(dot0[2], dot0[3]);
    *reinterpret_cast<float2*>(&scores[warp][g][8u + t * 2u])      = make_float2(dot1[0], dot1[1]);
    *reinterpret_cast<float2*>(&scores[warp][g + 8u][8u + t * 2u]) = make_float2(dot1[2], dot1[3]);
}

template <bool Gated>
__device__ __forceinline__ void tc_softmax(
    Smem& sm,
    const __nv_bfloat16* const* rows,
    float scale,
    float& m,
    float& l)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t h     = tid >> 4u;   // 0..15
    const uint32_t k     = tid & 15u;   // 0..15
    const bool valid     = (rows[k] != nullptr);
    const uint32_t vmask = __ballot_sync(0xFFFFFFFFu, valid);
    const uint32_t hmask = (h & 1u) ? (vmask >> 16u) : (vmask & 0xFFFFu);

    if (hmask == 0u) {
        sm.p[h][k] = __float2bfloat16_rn(0.0f);
        if (k == 0u) sm.alpha[h] = 1.0f;
        return;
    }

    float dot = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; w++) {
        dot += sm.scores[w][h][k];
    }
    const float score = valid ? (dot * scale) : -INFINITY;

    float tile_m = score;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        tile_m = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFu, tile_m, off, 16));
    }

    const float nm = fmaxf(m, tile_m);
    const bool same_max = Gated ? ((l > 0.0f) && (tile_m <= m)) : ((tile_m <= m) && (m < INFINITY));
    float alpha;
    if (same_max) {
        alpha = 1.0f;
    } else if constexpr (Gated) {
        alpha = (l > 0.0f) ? expf(m - nm) : 0.0f;
    } else {
        alpha = expf(m - nm);
    }

    const float p = valid ? expf(score - nm) : 0.0f;
    sm.p[h][k] = __float2bfloat16_rn(p);

    float tile_l = p;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        tile_l += __shfl_xor_sync(0xFFFFFFFFu, tile_l, off, 16);
    }
    l = fmaf(l, alpha, tile_l);
    m = nm;
    if (k == 0u) sm.alpha[h] = alpha;
}

__device__ __forceinline__ void tc_values(
    const uint4 (&tile)[TILE_KEYS][ROW_CHUNKS],
    const __nv_bfloat16 (&sm_p)[HEADS][P_STRIDE],
    const float (&sm_alpha)[HEADS],
    float acc[8][4])
{
    const uint32_t warp   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t g      = lane >> 2u;
    const float a0        = sm_alpha[g];
    const float a1        = sm_alpha[g + 8u];

    if (a0 != 1.0f) {
#pragma unroll
        for (int n = 0; n < 8; n++) {
            acc[n][0] *= a0;
            acc[n][1] *= a0;
        }
    }
    if (a1 != 1.0f) {
#pragma unroll
        for (int n = 0; n < 8; n++) {
            acc[n][2] *= a1;
            acc[n][3] *= a1;
        }
    }

    const uint32_t row    = lane & 15u;
    const uint32_t col_u4 = lane >> 4u;
    uint32_t p_frag[4];
    ldmatrix_x4<false>(p_frag, &sm_p[row][col_u4 * 8u]);

#pragma unroll
    for (uint32_t pair = 0u; pair < 4u; pair++) {
        const uint32_t c = warp * 8u + pair * 2u + col_u4;
        uint32_t b[4];
        ldmatrix_x4<true>(b, &tile[row][swizzle_chunk(row, c)]);
        kimi::mma_m16n8k16_bf16(acc[2u * pair],      p_frag, &b[0]);
        kimi::mma_m16n8k16_bf16(acc[2u * pair + 1u], p_frag, &b[2]);
    }
}

// Attends keys [k0, k1) in 16-key Tensor-Core tiles. resolve(ki) returns a 16-byte-aligned 576-BF16 key row
// or nullptr to skip. Called by all 256 threads with CTA-uniform k0, k1.
template <bool Gated, typename Resolve>
__device__ __forceinline__ void attend(
    Smem& sm,
    uint32_t k0,
    uint32_t k1,
    Resolve&& resolve,
    float scale,
    const uint32_t q[5][4],
    float acc[8][4],
    float& m,
    float& l)
{
    if (k1 <= k0) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_tiles = (k1 - k0 + TILE_KEYS - 1u) / TILE_KEYS;

    auto resolve_tile = [&](uint32_t t) {
        if (tid < TILE_KEYS) {
            const uint32_t ki = k0 + t * TILE_KEYS + tid;
            sm.key[t % 3u][tid] = (ki < k1) ? resolve(ki) : nullptr;
        }
    };
    auto load_tile = [&](uint32_t t) {
        uint4 (*dst)[ROW_CHUNKS] = sm.tile[t & 1u];
        const __nv_bfloat16* const* rows = sm.key[t % 3u];
        for (uint32_t qidx = tid; qidx < TILE_KEYS * ROW_CHUNKS; qidx += THREADS) {
            const uint32_t k = qidx / ROW_CHUNKS;
            const uint32_t c = qidx % ROW_CHUNKS;
            const __nv_bfloat16* src = rows[k];
            if (src != nullptr) {
                if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
                    cp_async_16(&dst[k][swizzle_chunk(k, c)], src + c * 8u);
                } else {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(src + c * 8u);
                    dst[k][swizzle_chunk(k, c)] = make_uint4(p32[0], p32[1], p32[2], p32[3]);
                }
            } else {
                dst[k][swizzle_chunk(k, c)] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    // Prologue: load tile 0 and resolve tile 1 so the main loop needs only 3 barriers/tile.
    resolve_tile(0u);
    __syncthreads();
    load_tile(0u);
    cp_async_wait<0>();
    if (n_tiles > 1u) resolve_tile(1u);
    __syncthreads();

    for (uint32_t t = 0u; t < n_tiles; t++) {
        const bool has_next  = (t + 1u < n_tiles);
        const bool has_next2 = (t + 2u < n_tiles);

        // Start fetching tile t+1 into the alternate buffer (free since the previous iteration's Barrier 3).
        if (has_next) load_tile(t + 1u);

        // 1. Q * K^T on tile t; concurrently resolve pointers for tile t+2 into key[(t+2)%3].
        tc_scores(sm.tile[t & 1u], q, sm.scores);
        if (has_next2) resolve_tile(t + 2u);
        __syncthreads();  // Barrier 1: scores and key[(t+2)%3] visible

        // 2. Online softmax across the 16 keys of tile t.
        tc_softmax<Gated>(sm, sm.key[t % 3u], scale, m, l);
        __syncthreads();  // Barrier 2: sm.p and sm.alpha visible

        // 3. O = alpha * O + P * V on tile t.
        tc_values(sm.tile[t & 1u], sm.p, sm.alpha, acc);

        if (has_next) {
            cp_async_wait<0>();
            __syncthreads();  // Barrier 3: tile t reads done (buffer free) AND tile t+1 landed
        }
    }
}

// Writes either normalized BF16 out_row [16, 512] (when normalize == true) or unnormalized FP32
// pa_row [16, 512] + pml_row [16, 2] (when normalize == false).
__device__ __forceinline__ void store_output(
    Smem& sm,
    const float acc[8][4],
    float m,
    float l,
    bool normalize,
    __nv_bfloat16* __restrict__ out_row,
    float* __restrict__ pa_row,
    float* __restrict__ pml_row)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t h_s = tid >> 4u;
    const uint32_t k_s = tid & 15u;

    if (k_s == 0u) {
        if (normalize) {
            sm.inv[h_s] = (l > 0.0f) ? (1.0f / l) : 0.0f;
        } else {
            pml_row[h_s * 2u]      = m;
            pml_row[h_s * 2u + 1u] = l;
        }
    }
    if (normalize) __syncthreads();

    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;

    if (normalize) {
        const float inv0 = sm.inv[g];
        const float inv1 = sm.inv[g + 8u];
#pragma unroll
        for (uint32_t n = 0u; n < 8u; n++) {
            const uint32_t dim = warp * 64u + n * 8u + t * 2u;
            *reinterpret_cast<uint32_t*>(out_row + uint64_t(g) * 512u + dim) =
                kimi::f32x2_to_bf16x2(acc[n][0] * inv0, acc[n][1] * inv0);
            *reinterpret_cast<uint32_t*>(out_row + uint64_t(g + 8u) * 512u + dim) =
                kimi::f32x2_to_bf16x2(acc[n][2] * inv1, acc[n][3] * inv1);
        }
    } else {
#pragma unroll
        for (uint32_t n = 0u; n < 8u; n++) {
            const uint32_t dim = warp * 64u + n * 8u + t * 2u;
            *reinterpret_cast<float2*>(pa_row + uint64_t(g) * 512u + dim) =
                make_float2(acc[n][0], acc[n][1]);
            *reinterpret_cast<float2*>(pa_row + uint64_t(g + 8u) * 512u + dim) =
                make_float2(acc[n][2], acc[n][3]);
        }
    }
}

}  // namespace mla_tc

#endif  // KIMI_TURBO_MLA_TC || KIMI_MLA_TC_AB_TEST
