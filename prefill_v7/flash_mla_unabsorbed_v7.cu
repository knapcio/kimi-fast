// flash_mla_unabsorbed_v7.cu — Unabsorbed 256-Key L2-Tiled FlashMLA Prefill (sm_121a)
// 1. mla_expand_kv_tile256_tc_kernel:
//    Expands 256 keys of c_kv[256, 512] x kv_b_bf16[H_grp, 256, 512]^T via BF16 TC
//    into <= 2.0 MiB L2-resident (exp_k[H_grp, 256, 128], exp_v[H_grp, 256, 128], exp_kr[256, 64]).
// 2. mla_flash_tile256_tc_kernel:
//    64x64 BF16 TC FlashAttention (4 warps/CTA, 16 queries/warp, O_acc[16][4] in registers,
//    48 KB dynamic SMEM -> 2 CTAs/SM, 0 B spills!). Processes all 4 inner 64-key blocks of
//    each 256-key tile without touching global memory, and fuses O/l * sigmoid(g) + MXFP8
//    quantization directly on each query block's final causal tile!
#include "flash_mla_unabsorbed_v7.cuh"
#include "../include/kimi_ptx.cuh"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <float.h>

namespace kimi_v7 {

bool alloc_flash_mla_v7_scratch(FlashMlaV7Scratch& sc, uint32_t max_m, uint32_t max_hgrp) {
    free_flash_mla_v7_scratch(sc);
    if (max_m == 0u) return false;
    if (max_hgrp == 0u || max_hgrp > MLA_V7_HEADS) max_hgrp = MLA_V7_HEADS;

    const uint32_t exp_hgrp_cap = MLA_V7_HEADS;
    const uint64_t acc_elems_64 = uint64_t(max_hgrp) * uint64_t(max_m) * uint64_t(MLA_V7_V_DIM);
    const uint64_t ml_elems_64  = uint64_t(exp_hgrp_cap) * uint64_t(max_m);
    if (acc_elems_64 > 0xFFFFFFFFull || ml_elems_64 > 0xFFFFFFFFull) return false;

    sc.max_m         = max_m;
    sc.max_hgrp      = max_hgrp;
    sc.exp_hgrp_cap  = exp_hgrp_cap;
    sc.acc_cap_elems = static_cast<uint32_t>(acc_elems_64);
    sc.ml_cap_elems  = static_cast<uint32_t>(ml_elems_64);

    size_t sz_ek  = size_t(exp_hgrp_cap) * MLA_V7_TILE_KEYS * MLA_V7_NOPE_DIM * sizeof(__nv_bfloat16);
    size_t sz_ev  = size_t(exp_hgrp_cap) * MLA_V7_TILE_KEYS * MLA_V7_V_DIM    * sizeof(__nv_bfloat16);
    size_t sz_ekr = size_t(MLA_V7_TILE_KEYS) * MLA_V7_ROPE_DIM * sizeof(__nv_bfloat16);
    size_t sz_o   = size_t(acc_elems_64) * sizeof(float);
    size_t sz_ml  = size_t(ml_elems_64)  * sizeof(float);

    if (cudaMalloc(&sc.d_exp_k,  sz_ek)  != cudaSuccess ||
        cudaMalloc(&sc.d_exp_v,  sz_ev)  != cudaSuccess ||
        cudaMalloc(&sc.d_exp_kr, sz_ekr) != cudaSuccess ||
        cudaMalloc(&sc.d_o_acc,  sz_o)   != cudaSuccess ||
        cudaMalloc(&sc.d_m_row,  sz_ml)  != cudaSuccess ||
        cudaMalloc(&sc.d_l_row,  sz_ml)  != cudaSuccess) {
        free_flash_mla_v7_scratch(sc);
        return false;
    }
    sc.total_bytes = sz_ek + sz_ev + sz_ekr + sz_o + 2u * sz_ml;
    return true;
}

void free_flash_mla_v7_scratch(FlashMlaV7Scratch& sc) {
    auto safe_free = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    safe_free(sc.d_exp_k);
    safe_free(sc.d_exp_v);
    safe_free(sc.d_exp_kr);
    safe_free(sc.d_o_acc);
    safe_free(sc.d_m_row);
    safe_free(sc.d_l_row);
    sc.max_m = 0u;
    sc.max_hgrp = 0u;
    sc.exp_hgrp_cap = 0u;
    sc.acc_cap_elems = 0u;
    sc.ml_cap_elems = 0u;
    sc.total_bytes = 0u;
}

namespace {

// ============================================================================
// 1. 256-Key L2-Tiled kv_b BF16 TC Expansion Kernel
//    Computes C_kv[T, 512] @ kv_b_bf16[h, 256, 512]^T -> exp_k[h_loc, 256, 128] & exp_v[h_loc, 256, 128]
//    Also copies k_rope[T, 64] -> exp_kr[256, 64] once (when h_loc == 0 && out_blk == 0).
//    Grid: (4_tblocks * 4_outblocks = 16, h_grp), Block: 128 threads (4 warps: 2x2 -> 32x32/warp)
//    SMEM: 2-stage cp.async 64x32 BF16 A & B = 16 KB (4 CTAs/SM!)
// ============================================================================
struct alignas(128) ExpandKvSmem {
    __nv_bfloat16 c_tile[2][64][32];  // 8 KB (XOR-swizzled seg ^ (r & 3))
    __nv_bfloat16 w_tile[2][64][32];  // 8 KB (XOR-swizzled seg ^ (r & 3))
};

__global__ __launch_bounds__(128, 4)
void mla_expand_kv_tile256_tc_kernel(
    const __nv_bfloat16* __restrict__ kv_cache,     // [kv_len, 576] or compact [num_active_keys, 576]
    const __nv_bfloat16* __restrict__ kv_b_bf16,    // [16, wuk_stride_rows, 512]
    const __nv_bfloat162* __restrict__ wuv_packed,  // nullable; [16, 256, 128] when wuk_stride_rows==128
    uint32_t wuk_stride_rows,
    const uint32_t* __restrict__ active_keys,       // nullable
    uint32_t kv_is_compact_active,                  // 1 => kv_cache[t_base + tl] directly
    uint32_t t_base,
    uint32_t t_count,                               // <= 256
    uint32_t h_base,
    uint32_t h_grp,
    __nv_bfloat16* __restrict__ exp_k,              // [h_grp, 256, 128]
    __nv_bfloat16* __restrict__ exp_v,              // [h_grp, 256, 128]
    __nv_bfloat16* __restrict__ exp_kr)             // [256, 64]
{
    uint32_t blk     = blockIdx.x;                  // 0..15
    uint32_t h_loc   = blockIdx.y;                  // 0..h_grp-1
    if (h_loc >= h_grp) return;

    uint32_t t_blk   = blk >> 2u;                   // 0..3 (64 keys each)
    uint32_t out_blk = blk & 3u;                    // 0..1 = K_nope[0..127], 2..3 = V[0..127]
    uint32_t t0      = t_blk * 64u;
    if (t0 >= t_count) return;

    uint32_t h       = h_base + h_loc;
    uint32_t tid     = threadIdx.x;                 // 0..127
    uint32_t warp    = tid >> 5u;                   // 0..3
    uint32_t lane    = tid & 31u;
    uint32_t wy      = warp >> 1u;                  // 0..1 (32 keys/warp)
    uint32_t wx      = warp & 1u;                   // 0..1 (32 out dims/warp)
    uint32_t g       = lane >> 2u;                  // 0..7
    uint32_t t       = lane & 3u;                   // 0..3

    __shared__ ExpandKvSmem sm;

    // Copy k_rope[t0..t0+63, 64] once per t_blk (h_loc == 0 && out_blk == 0)
    if (h_loc == 0u && out_blk == 0u) {
        // 64 rows x 64 BF16 = 64 x 8 uint4 = 512 uint4 -> 4 per thread
#pragma unroll
        for (uint32_t i = 0u; i < 4u; i++) {
            uint32_t idx = tid + i * 128u;
            uint32_t r   = idx >> 3u;
            uint32_t seg = idx & 7u;
            uint32_t tl  = t0 + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (tl < t_count) {
                uint32_t kpos = (active_keys && !kv_is_compact_active) ? active_keys[t_base + tl] : (t_base + tl);
                v = *reinterpret_cast<const uint4*>(
                    kv_cache + uint64_t(kpos) * MLA_V7_KV_STRIDE + MLA_V7_KV_LATENT + seg * 8u);
            }
            *reinterpret_cast<uint4*>(exp_kr + uint64_t(tl) * MLA_V7_ROPE_DIM + seg * 8u) = v;
        }
    }

    const bool use_wuv_packed = (out_blk >= 2u && wuk_stride_rows == 128u && wuv_packed != nullptr);
    const __nv_bfloat16* w_base = kv_b_bf16
        + (uint64_t(h) * uint64_t(wuk_stride_rows) + uint64_t(out_blk) * 64ull) * MLA_V7_KV_LATENT;
    const uint32_t v_d0 = (out_blk - 2u) * 64u;

    auto issue_stage = [&](uint32_t st, uint32_t l_off) {
        // 64 rows x 32 BF16 = 64 x 4 uint4 = 256 uint4 -> 2 per thread for C
#pragma unroll
        for (uint32_t i = 0u; i < 2u; i++) {
            uint32_t idx = tid + i * 128u;
            uint32_t r   = idx >> 2u;
            uint32_t seg = idx & 3u;
            uint32_t dst_seg = seg ^ (r & 3u);

            uint32_t tl = t0 + r;
            if (tl < t_count) {
                uint32_t kpos = (active_keys && !kv_is_compact_active) ? active_keys[t_base + tl] : (t_base + tl);
                kimi::cp_async16(&sm.c_tile[st][r][dst_seg * 8u],
                                 kv_cache + uint64_t(kpos) * MLA_V7_KV_STRIDE + l_off + seg * 8u);
            } else {
                *reinterpret_cast<uint4*>(&sm.c_tile[st][r][dst_seg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }

            if (!use_wuv_packed) {
                kimi::cp_async16(&sm.w_tile[st][r][dst_seg * 8u],
                                 w_base + uint64_t(r) * MLA_V7_KV_LATENT + l_off + seg * 8u);
            }
        }
        if (use_wuv_packed) {
            // Coalesced loads from wuv_packed[h, 256, 128] bf16x2:
            // 16 lp_loc x 64 r = 1024 bf16x2 -> 8 per thread (warp reads 32 contiguous d!)
            uint32_t lp_base = l_off >> 1u;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; i++) {
                uint32_t idx    = tid + i * 128u;
                uint32_t lp_loc = idx >> 6u;   // 0..15
                uint32_t r      = idx & 63u;   // 0..63
                uint32_t seg    = lp_loc >> 2u;
                uint32_t dst_seg = seg ^ (r & 3u);
                uint32_t col    = (dst_seg << 3u) + ((lp_loc & 3u) << 1u);
                __nv_bfloat162 v2 = __ldg(
                    wuv_packed + (uint64_t(h) * 256ull + uint64_t(lp_base + lp_loc)) * 128ull + (v_d0 + r));
                *reinterpret_cast<__nv_bfloat162*>(&sm.w_tile[st][r][col]) = v2;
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

    constexpr uint32_t NUM_K = MLA_V7_KV_LATENT / 32u;  // 16
    for (uint32_t ks = 0u; ks < NUM_K; ks++) {
        uint32_t cur = ks & 1u;
        uint32_t nxt = cur ^ 1u;
        if (ks + 1u < NUM_K) issue_stage(nxt, (ks + 1u) * 32u);

        // Two k16 sub-steps inside BK = 32
#pragma unroll
        for (uint32_t kk = 0u; kk < 2u; kk++) {
            uint32_t s_lo = kk * 2u;
            uint32_t s_hi = s_lo + 1u;

            uint32_t a[2][4];
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; mi++) {
                uint32_t r0 = wy * 32u + mi * 16u + g;
                uint32_t r1 = r0 + 8u;
                a[mi][0] = *reinterpret_cast<const uint32_t*>(&sm.c_tile[cur][r0][((s_lo ^ (r0 & 3u)) << 3u) + 2u * t]);
                a[mi][1] = *reinterpret_cast<const uint32_t*>(&sm.c_tile[cur][r1][((s_lo ^ (r1 & 3u)) << 3u) + 2u * t]);
                a[mi][2] = *reinterpret_cast<const uint32_t*>(&sm.c_tile[cur][r0][((s_hi ^ (r0 & 3u)) << 3u) + 2u * t]);
                a[mi][3] = *reinterpret_cast<const uint32_t*>(&sm.c_tile[cur][r1][((s_hi ^ (r1 & 3u)) << 3u) + 2u * t]);
            }

#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ni++) {
                uint32_t wr = wx * 32u + ni * 8u + g;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&sm.w_tile[cur][wr][((s_lo ^ (wr & 3u)) << 3u) + 2u * t]);
                b[1] = *reinterpret_cast<const uint32_t*>(&sm.w_tile[cur][wr][((s_hi ^ (wr & 3u)) << 3u) + 2u * t]);
                kimi::mma_m16n8k16_bf16(acc[0][ni], a[0], b);
                kimi::mma_m16n8k16_bf16(acc[1][ni], a[1], b);
            }
        }

        if (ks + 1u < NUM_K) {
            kimi::cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Store BF16 output into exp_k[h_loc, 256, 128] or exp_v[h_loc, 256, 128]
    __nv_bfloat16* dst_base = (out_blk < 2u)
        ? (exp_k + uint64_t(h_loc) * MLA_V7_TILE_KEYS * MLA_V7_NOPE_DIM)
        : (exp_v + uint64_t(h_loc) * MLA_V7_TILE_KEYS * MLA_V7_V_DIM);
    uint32_t d_base = (out_blk & 1u) * 64u + wx * 32u;

#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; mi++) {
        uint32_t r0 = t0 + wy * 32u + mi * 16u + g;
        uint32_t r1 = r0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ni++) {
            uint32_t col = d_base + ni * 8u + 2u * t;
            if (r0 < t_count) {
                *reinterpret_cast<uint32_t*>(dst_base + uint64_t(r0) * 128u + col) =
                    kimi::f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
            }
            if (r1 < t_count) {
                *reinterpret_cast<uint32_t*>(dst_base + uint64_t(r1) * 128u + col) =
                    kimi::f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
            }
        }
    }
}

// ============================================================================
// 2. 64x64 BF16 Tensor-Core FlashMLA Kernel (processes 1 full 256-key L2 tile)
//    - Grid: (num_active_qb, h_grp), Block: 128 threads (4 warps, 16 queries/warp)
//    - SMEM: 49,152 B (48 KB -> 2 CTAs/SM!):
//        q_nope[64][128] (16 KB) + q_rope[64][64] (8 KB)
//        + union { { k_nope[64][128] (16 KB) + k_rope[64][64] (8 KB) }, v_tile[64][136] (17.4 KB) }
//    - Registers: o_acc[16][4] (64) + s_acc[8][4] (32) + m/l (4) + temps (~26) ~= 126 regs -> 0 B spills!
//    - Fuses O/l * sigmoid(g_raw) + optional MXFP8 act_quant on each CTA's final causal tile!
// ============================================================================
struct alignas(128) FlashMlaSmem {
    __nv_bfloat16 q_nope[64][128];  // 16 KB (XOR-swizzled seg ^ (r & 7))
    __nv_bfloat16 q_rope[64][64];   //  8 KB (XOR-swizzled seg ^ (r & 3))
    union {
        struct {
            __nv_bfloat16 k_nope[64][128];  // 16 KB (XOR-swizzled seg ^ (r & 7))
            __nv_bfloat16 k_rope[64][64];   //  8 KB (XOR-swizzled seg ^ (r & 3))
        } k;
        __nv_bfloat16 v_tile[64][128];      // 16 KB (XOR-swizzled seg ^ (r & 7) -> ldmatrix.x4.trans!)
    } kv;
};
static_assert(sizeof(FlashMlaSmem) == 49152u, "FlashMlaSmem must be exactly 48 KB for 2 CTAs/SM");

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
void mla_flash_tile256_tc_kernel(
    const __nv_bfloat16* __restrict__ q_b_out,      // [M, 16, 192]
    const __nv_bfloat16* __restrict__ exp_k,        // [h_grp, 256, 128]
    const __nv_bfloat16* __restrict__ exp_v,        // [h_grp, 256, 128]
    const __nv_bfloat16* __restrict__ exp_kr,       // [256, 64]
    const __nv_bfloat16* __restrict__ g_raw,        // [M, 2048] (nullable)
    const uint32_t* __restrict__ active_keys,       // nullable (sorted ascending)
    const uint64_t* __restrict__ active_key_mask,   // nullable [M, mask_words]
    uint32_t mask_words,
    uint32_t mask_skip,                             // 1 => 256-key CTA-skip + 64-key step-skip
    uint32_t q_start_pos,
    uint32_t M,
    uint32_t qb_start,
    uint32_t t_base,
    uint32_t t_count,                               // <= 256 (may be 0 when total_keys == 0!)
    uint32_t total_keys,                            // kv_len (or num_active_keys)
    uint32_t h_base,
    uint32_t h_grp,
    float* __restrict__ o_acc_buf,                  // [h_grp, M, 128]
    float* __restrict__ m_row_buf,                  // [h_grp, M]
    float* __restrict__ l_row_buf,                  // [h_grp, M]
    __nv_bfloat16* __restrict__ out_bf16,           // [M, 2048] (nullable)
    uint8_t* __restrict__ out_q,                    // [M, 2048] (nullable)
    uint8_t* __restrict__ out_s)                    // [M, 64]   (nullable)
{
    uint32_t qb    = qb_start + blockIdx.x;
    uint32_t h_loc = blockIdx.y;
    uint32_t q0    = qb * MLA_V7_BQ;
    if (q0 >= M || h_loc >= h_grp) return;

    uint32_t h     = h_base + h_loc;
    uint32_t nq    = min(MLA_V7_BQ, M - q0);
    uint32_t q_last_pos = q_start_pos + q0 + nq - 1u;
    bool has_tile_keys = (t_count > 0u);
    uint32_t first_kpos = has_tile_keys ? (active_keys ? active_keys[t_base] : t_base) : 0xFFFFFFFFu;
    // Only skip on non-first tiles (t_base > 0): on t_base == 0, ALWAYS run through to is_last so
    // query blocks with 0 eligible causal/member keys write canonical zero outputs (never stale data)!
    if (t_base > 0u && first_kpos > q_last_pos) return;

    uint32_t tid  = threadIdx.x;     // 0..127
    uint32_t warp = tid >> 5u;       // 0..3 (16 queries/warp)
    uint32_t lane = tid & 31u;
    uint32_t g    = lane >> 2u;      // 0..7
    uint32_t t    = lane & 3u;       // 0..3

    uint32_t lr0  = warp * 16u + g;
    uint32_t lr1  = lr0 + 8u;
    uint32_t gq0  = q0 + lr0;
    uint32_t gq1  = q0 + lr1;
    uint32_t qp0  = q_start_pos + gq0;
    uint32_t qp1  = q_start_pos + gq1;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    FlashMlaSmem& sm = *reinterpret_cast<FlashMlaSmem*>(smem_raw);

    const uint32_t num_steps = (t_count + MLA_V7_BK - 1u) / MLA_V7_BK;
    const bool is_first = (t_base == 0u);
    const uint32_t next_t_base = t_base + MLA_V7_TILE_KEYS;
    bool is_last = (next_t_base >= total_keys);
    if (!is_last) {
        uint32_t next_kpos = active_keys ? active_keys[next_t_base] : next_t_base;
        if (next_kpos > q_last_pos) is_last = true;
    }

    // 0. Lossless active_key_mask 256-key CTA-skip & 64-key sub-step skip (bit-exact: all-zero mask = -inf!)
    uint32_t step_active_mask = (num_steps > 0u) ? ((1u << num_steps) - 1u) : 0u;
    const bool use_mask_skip = (mask_skip != 0u && active_keys != nullptr &&
                                active_key_mask != nullptr && num_steps > 0u);
    if (use_mask_skip) {
        const uint32_t s = tid & 3u;
        const uint32_t ql0 = tid >> 2u;   // 0..31
        const uint32_t ql1 = ql0 + 32u;   // 32..63
        const uint32_t w_idx = (t_base >> 6u) + s;
        uint64_t v = 0ull;
        if (s < num_steps && w_idx < mask_words) {
            const uint32_t k_loc0 = s * MLA_V7_BK;
            if (active_keys[t_base + k_loc0] <= q_last_pos) {
                const uint32_t nk = min(MLA_V7_BK, t_count - k_loc0);
                const uint64_t valid_bits = (nk >= 64u) ? ~0ull : ((1ull << nk) - 1ull);
                if (ql0 < nq) v |= __ldg(active_key_mask + uint64_t(q0 + ql0) * mask_words + w_idx);
                if (ql1 < nq) v |= __ldg(active_key_mask + uint64_t(q0 + ql1) * mask_words + w_idx);
                v &= valid_bits;
            }
        }
        uint32_t nz = (v != 0ull) ? (1u << s) : 0u;
        nz |= __shfl_xor_sync(0xFFFFFFFFu, nz, 16);
        nz |= __shfl_xor_sync(0xFFFFFFFFu, nz, 8);
        nz |= __shfl_xor_sync(0xFFFFFFFFu, nz, 4);
        nz |= __shfl_xor_sync(0xFFFFFFFFu, nz, 2);
        nz |= __shfl_xor_sync(0xFFFFFFFFu, nz, 1);
        uint32_t* sm_mask = reinterpret_cast<uint32_t*>(smem_raw);
        if (lane == 0u) sm_mask[warp] = nz;
        __syncthreads();
        step_active_mask = sm_mask[0] | sm_mask[1] | sm_mask[2] | sm_mask[3];
        // Middle tile with zero active keys across all queries in this block: scratch state is already exact!
        if (step_active_mask == 0u && !is_first && !is_last) return;
        // Guard smem_raw[0..3] before cp.async loads Q into sm.q_nope when any step is active.
        if (step_active_mask != 0u) __syncthreads();
    }

    // 1. Load Q_nope[64, 128] and Q_rope[64, 64] into XOR-swizzled SMEM via cp.async16
    //    (Skipped completely if step_active_mask == 0 on first/last tile!)
    if (step_active_mask != 0u) {
        // q_nope: 64 * 16 = 1024 uint4 -> 8 per thread
#pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            uint32_t idx = tid + i * 128u;
            uint32_t r   = idx >> 4u;
            uint32_t seg = idx & 15u;
            uint32_t dst_seg = seg ^ (r & 7u);
            uint32_t gr  = q0 + r;
            if (gr < M) {
                kimi::cp_async16(&sm.q_nope[r][dst_seg * 8u],
                                 q_b_out + (uint64_t(gr) * MLA_V7_HEADS + h) * MLA_V7_Q_DIM + seg * 8u);
            } else {
                *reinterpret_cast<uint4*>(&sm.q_nope[r][dst_seg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // q_rope: 64 * 8 = 512 uint4 -> 4 per thread
#pragma unroll
        for (uint32_t i = 0u; i < 4u; i++) {
            uint32_t idx = tid + i * 128u;
            uint32_t r   = idx >> 3u;
            uint32_t seg = idx & 7u;
            uint32_t dst_seg = seg ^ (r & 3u);
            uint32_t gr  = q0 + r;
            if (gr < M) {
                kimi::cp_async16(&sm.q_rope[r][dst_seg * 8u],
                                 q_b_out + (uint64_t(gr) * MLA_V7_HEADS + h) * MLA_V7_Q_DIM + MLA_V7_NOPE_DIM + seg * 8u);
            } else {
                *reinterpret_cast<uint4*>(&sm.q_rope[r][dst_seg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        kimi::cp_async_commit();
    }

    // 2. Initialize or load running (o_acc[16][4], m_row[2], l_row[2])
    float o_acc[16][4];
    float m_row[2];
    float l_row[2];

    float* o_base = o_acc_buf + uint64_t(h_loc) * M * MLA_V7_V_DIM;
    float* m_base = m_row_buf + uint64_t(h_loc) * M;
    float* l_base = l_row_buf + uint64_t(h_loc) * M;

    if (is_first) {
#pragma unroll
        for (int di = 0; di < 16; di++) {
            o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f;
            o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
        }
        m_row[0] = -FLT_MAX; m_row[1] = -FLT_MAX;
        l_row[0] = 0.0f;     l_row[1] = 0.0f;
    } else {
        m_row[0] = (gq0 < M) ? m_base[gq0] : -FLT_MAX;
        m_row[1] = (gq1 < M) ? m_base[gq1] : -FLT_MAX;
        l_row[0] = (gq0 < M) ? l_base[gq0] : 0.0f;
        l_row[1] = (gq1 < M) ? l_base[gq1] : 0.0f;
#pragma unroll
        for (uint32_t di = 0u; di < 16u; di++) {
            uint32_t col = di * 8u + 2u * t;
            if (gq0 < M) {
                float2 v = *reinterpret_cast<const float2*>(o_base + uint64_t(gq0) * 128u + col);
                o_acc[di][0] = v.x; o_acc[di][1] = v.y;
            } else {
                o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f;
            }
            if (gq1 < M) {
                float2 v = *reinterpret_cast<const float2*>(o_base + uint64_t(gq1) * 128u + col);
                o_acc[di][2] = v.x; o_acc[di][3] = v.y;
            } else {
                o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
            }
        }
    }

    // 3. Process active inner 64-key blocks of this 256-key L2 tile!
    if (step_active_mask != 0u) {
        kimi::cp_async_wait<0>();
        __syncthreads();

        const __nv_bfloat16* ek_h = exp_k + uint64_t(h_loc) * MLA_V7_TILE_KEYS * MLA_V7_NOPE_DIM;
        const __nv_bfloat16* ev_h = exp_v + uint64_t(h_loc) * MLA_V7_TILE_KEYS * MLA_V7_V_DIM;

        for (uint32_t step = 0u; step < num_steps; step++) {
            if (((step_active_mask >> step) & 1u) == 0u) continue;
            uint32_t k_loc0 = step * MLA_V7_BK;
            uint32_t step_first_kpos = active_keys ? active_keys[t_base + k_loc0] : (t_base + k_loc0);
            if (step_first_kpos > q_last_pos) break;

        uint32_t nk = min(MLA_V7_BK, t_count - k_loc0);

        // 3a. Load K_nope[64, 128] and K_rope[64, 64] from L2-resident exp_k / exp_kr
#pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            uint32_t idx = tid + i * 128u;
            uint32_t r   = idx >> 4u;
            uint32_t seg = idx & 15u;
            uint32_t dst_seg = seg ^ (r & 7u);
            if (r < nk) {
                kimi::cp_async16(&sm.kv.k.k_nope[r][dst_seg * 8u],
                                 ek_h + uint64_t(k_loc0 + r) * MLA_V7_NOPE_DIM + seg * 8u);
            } else {
                *reinterpret_cast<uint4*>(&sm.kv.k.k_nope[r][dst_seg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (uint32_t i = 0u; i < 4u; i++) {
            uint32_t idx = tid + i * 128u;
            uint32_t r   = idx >> 3u;
            uint32_t seg = idx & 7u;
            uint32_t dst_seg = seg ^ (r & 3u);
            if (r < nk) {
                kimi::cp_async16(&sm.kv.k.k_rope[r][dst_seg * 8u],
                                 exp_kr + uint64_t(k_loc0 + r) * MLA_V7_ROPE_DIM + seg * 8u);
            } else {
                *reinterpret_cast<uint4*>(&sm.kv.k.k_rope[r][dst_seg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        kimi::cp_async_commit();
        kimi::cp_async_wait<0>();
        __syncthreads();

        // 3b. Compute S[16, 64] = Q_nope @ K_nope^T + Q_rope @ K_rope^T via mma_m16n8k16_bf16
        float s_acc[8][4];
#pragma unroll
        for (int ki = 0; ki < 8; ki++) {
            s_acc[ki][0] = 0.0f; s_acc[ki][1] = 0.0f;
            s_acc[ki][2] = 0.0f; s_acc[ki][3] = 0.0f;
        }

        // Q_nope @ K_nope^T (8 k16 steps = 128 dims) using hardware ldmatrix.x4!
        uint32_t lm_id  = lane >> 3u;   // 0..3
        uint32_t lm_r   = lane & 7u;    // 0..7
        uint32_t q_lm_r = warp * 16u + (lm_id & 1u) * 8u + lm_r;
        uint32_t k_lm_r_base = (lm_id >> 1u) * 8u + lm_r;
#pragma unroll
        for (uint32_t kk = 0u; kk < 8u; kk++) {
            uint32_t s_lo = kk * 2u;
            uint32_t q_seg = s_lo + (lm_id >> 1u);
            uint32_t a[4];
            ldmatrix_x4(a[0], a[1], a[2], a[3], &sm.q_nope[q_lm_r][(q_seg ^ (q_lm_r & 7u)) << 3u]);
            uint32_t k_seg = s_lo + (lm_id & 1u);
#pragma unroll
            for (uint32_t kp = 0u; kp < 4u; kp++) {
                uint32_t kr = kp * 16u + k_lm_r_base;
                uint32_t b0[2], b1[2];
                ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &sm.kv.k.k_nope[kr][(k_seg ^ (kr & 7u)) << 3u]);
                kimi::mma_m16n8k16_bf16(s_acc[2u * kp],      a, b0);
                kimi::mma_m16n8k16_bf16(s_acc[2u * kp + 1u], a, b1);
            }
        }

        // Q_rope @ K_rope^T (4 k16 steps = 64 dims) using hardware ldmatrix.x4!
#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; kk++) {
            uint32_t s_lo = kk * 2u;
            uint32_t q_seg = s_lo + (lm_id >> 1u);
            uint32_t a[4];
            ldmatrix_x4(a[0], a[1], a[2], a[3], &sm.q_rope[q_lm_r][(q_seg ^ (q_lm_r & 3u)) << 3u]);
            uint32_t k_seg = s_lo + (lm_id & 1u);
#pragma unroll
            for (uint32_t kp = 0u; kp < 4u; kp++) {
                uint32_t kr = kp * 16u + k_lm_r_base;
                uint32_t b0[2], b1[2];
                ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &sm.kv.k.k_rope[kr][(k_seg ^ (kr & 3u)) << 3u]);
                kimi::mma_m16n8k16_bf16(s_acc[2u * kp],      a, b0);
                kimi::mma_m16n8k16_bf16(s_acc[2u * kp + 1u], a, b1);
            }
        }

        // All warps finished reading K -> load V[64, 128] into XOR-swizzled sm.kv.v_tile[64][128]
        // Overlap cp.async of V with in-register causal mask + online softmax!
        __syncthreads();
#pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            uint32_t idx = tid + i * 128u;
            uint32_t r   = idx >> 4u;
            uint32_t seg = idx & 15u;
            uint32_t dst_seg = seg ^ (r & 7u);
            if (r < nk) {
                kimi::cp_async16(&sm.kv.v_tile[r][dst_seg * 8u],
                                 ev_h + uint64_t(k_loc0 + r) * MLA_V7_V_DIM + seg * 8u);
            } else {
                *reinterpret_cast<uint4*>(&sm.kv.v_tile[r][dst_seg * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        kimi::cp_async_commit();

        // 3c. Causal + per-query sparse membership mask + scale + warp-quad register online softmax (0 SMEM!)
        uint32_t word_idx = (t_base + k_loc0) >> 6u;  // 1 uint64_t bitmask word covers exact 64-key step!
        uint64_t qmask0 = (active_keys && active_key_mask)
            ? ((gq0 < M && word_idx < mask_words) ? active_key_mask[uint64_t(gq0) * mask_words + word_idx] : 0ull)
            : ~0ull;
        uint64_t qmask1 = (active_keys && active_key_mask)
            ? ((gq1 < M && word_idx < mask_words) ? active_key_mask[uint64_t(gq1) * mask_words + word_idx] : 0ull)
            : ~0ull;

        float m_step0 = -FLT_MAX;
        float m_step1 = -FLT_MAX;
#pragma unroll
        for (uint32_t ki = 0u; ki < 8u; ki++) {
            uint32_t ka_loc = ki * 8u + 2u * t;
            uint32_t kb_loc = ka_loc + 1u;
            bool va_in = (ka_loc < nk);
            bool vb_in = (kb_loc < nk);
            uint32_t kpa = va_in ? (active_keys ? active_keys[t_base + k_loc0 + ka_loc] : (t_base + k_loc0 + ka_loc))
                                 : 0xFFFFFFFFu;
            uint32_t kpb = vb_in ? (active_keys ? active_keys[t_base + k_loc0 + kb_loc] : (t_base + k_loc0 + kb_loc))
                                 : 0xFFFFFFFFu;

            bool ma0 = va_in && kpa <= qp0 && gq0 < M && (((qmask0 >> ka_loc) & 1ull) != 0ull);
            bool mb0 = vb_in && kpb <= qp0 && gq0 < M && (((qmask0 >> kb_loc) & 1ull) != 0ull);
            bool ma1 = va_in && kpa <= qp1 && gq1 < M && (((qmask1 >> ka_loc) & 1ull) != 0ull);
            bool mb1 = vb_in && kpb <= qp1 && gq1 < M && (((qmask1 >> kb_loc) & 1ull) != 0ull);

            s_acc[ki][0] = ma0 ? (s_acc[ki][0] * MLA_V7_SCALE) : -FLT_MAX;
            s_acc[ki][1] = mb0 ? (s_acc[ki][1] * MLA_V7_SCALE) : -FLT_MAX;
            s_acc[ki][2] = ma1 ? (s_acc[ki][2] * MLA_V7_SCALE) : -FLT_MAX;
            s_acc[ki][3] = mb1 ? (s_acc[ki][3] * MLA_V7_SCALE) : -FLT_MAX;

            m_step0 = fmaxf(m_step0, fmaxf(s_acc[ki][0], s_acc[ki][1]));
            m_step1 = fmaxf(m_step1, fmaxf(s_acc[ki][2], s_acc[ki][3]));
        }
        m_step0 = quad_max_f32(m_step0);
        m_step1 = quad_max_f32(m_step1);

        // Update m, l, rescale o_acc, compute P = exp(S - m_new)
        float alpha0 = 1.0f, alpha1 = 1.0f;
        float m_new0 = m_row[0], m_new1 = m_row[1];
        bool valid0 = (m_step0 > -1e30f);
        bool valid1 = (m_step1 > -1e30f);
        if (valid0) {
            m_new0 = fmaxf(m_row[0], m_step0);
            alpha0 = (m_row[0] > -1e30f) ? __expf(m_row[0] - m_new0) : 0.0f;
            m_row[0] = m_new0;
        }
        if (valid1) {
            m_new1 = fmaxf(m_row[1], m_step1);
            alpha1 = (m_row[1] > -1e30f) ? __expf(m_row[1] - m_new1) : 0.0f;
            m_row[1] = m_new1;
        }

#pragma unroll
        for (int di = 0; di < 16; di++) {
            o_acc[di][0] *= alpha0;
            o_acc[di][1] *= alpha0;
            o_acc[di][2] *= alpha1;
            o_acc[di][3] *= alpha1;
        }

        float l_step0 = 0.0f, l_step1 = 0.0f;
        uint32_t p_frag[4][4];  // 4 k16 steps x 4 regs = 16 regs, zero SMEM!
#pragma unroll
        for (int s = 0; s < 4; s++) {
            float p00 = (valid0 && s_acc[2 * s][0]     > -1e30f) ? __expf(s_acc[2 * s][0]     - m_new0) : 0.0f;
            float p01 = (valid0 && s_acc[2 * s][1]     > -1e30f) ? __expf(s_acc[2 * s][1]     - m_new0) : 0.0f;
            float p10 = (valid1 && s_acc[2 * s][2]     > -1e30f) ? __expf(s_acc[2 * s][2]     - m_new1) : 0.0f;
            float p11 = (valid1 && s_acc[2 * s][3]     > -1e30f) ? __expf(s_acc[2 * s][3]     - m_new1) : 0.0f;
            float p02 = (valid0 && s_acc[2 * s + 1][0] > -1e30f) ? __expf(s_acc[2 * s + 1][0] - m_new0) : 0.0f;
            float p03 = (valid0 && s_acc[2 * s + 1][1] > -1e30f) ? __expf(s_acc[2 * s + 1][1] - m_new0) : 0.0f;
            float p12 = (valid1 && s_acc[2 * s + 1][2] > -1e30f) ? __expf(s_acc[2 * s + 1][2] - m_new1) : 0.0f;
            float p13 = (valid1 && s_acc[2 * s + 1][3] > -1e30f) ? __expf(s_acc[2 * s + 1][3] - m_new1) : 0.0f;

            // Pack into m16n8k16 BF16 A-fragment AND accumulate exact BF16 weights into l_step so
            // softmax numerator (P_bf16 @ V) and denominator (sum P_bf16) are 100% consistent!
            p_frag[s][0] = kimi::f32x2_to_bf16x2(p00, p01);
            p_frag[s][1] = kimi::f32x2_to_bf16x2(p10, p11);
            p_frag[s][2] = kimi::f32x2_to_bf16x2(p02, p03);
            p_frag[s][3] = kimi::f32x2_to_bf16x2(p12, p13);

            float2 q0a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p_frag[s][0]));
            float2 q0b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p_frag[s][2]));
            float2 q1a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p_frag[s][1]));
            float2 q1b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p_frag[s][3]));
            l_step0 += (q0a.x + q0a.y) + (q0b.x + q0b.y);
            l_step1 += (q1a.x + q1a.y) + (q1b.x + q1b.y);
        }
        l_row[0] = fmaf(l_row[0], alpha0, quad_sum_f32(l_step0));
        l_row[1] = fmaf(l_row[1], alpha1, quad_sum_f32(l_step1));

        // Wait for V_tile cp.async (overlapped with softmax above!)
        kimi::cp_async_wait<0>();
        __syncthreads();

        // 3d. Accumulate O_acc[16, 128] += P[16, 64] @ V[64, 128] using hardware ldmatrix.x4.trans!
        //     0 bank conflicts, 1 ldmatrix.x4.trans loads 2 consecutive N=8 tiles (16 cols) at once!
        uint32_t v_lm_r_off = (lm_id & 1u) * 8u + lm_r;
        uint32_t v_lm_s_off = (lm_id >> 1u);
#pragma unroll
        for (uint32_t s = 0u; s < 4u; s++) {
            uint32_t vr = s * 16u + v_lm_r_off;
#pragma unroll
            for (uint32_t dp = 0u; dp < 8u; dp++) {
                uint32_t v_seg = dp * 2u + v_lm_s_off;
                uint32_t b0[2], b1[2];
                ldmatrix_x4_trans(b0[0], b0[1], b1[0], b1[1], &sm.kv.v_tile[vr][(v_seg ^ (vr & 7u)) << 3u]);
                kimi::mma_m16n8k16_bf16(o_acc[2u * dp],      p_frag[s], b0);
                kimi::mma_m16n8k16_bf16(o_acc[2u * dp + 1u], p_frag[s], b1);
            }
        }

        if ((step_active_mask >> (step + 1u)) != 0u) __syncthreads();
        }
    }

    // 4. Either finalize directly into out_bf16 (+ optional MXFP8 quant) OR persist L2 scratch
    if (!is_last) {
        if (t == 0u) {
            if (gq0 < M) { m_base[gq0] = m_row[0]; l_base[gq0] = l_row[0]; }
            if (gq1 < M) { m_base[gq1] = m_row[1]; l_base[gq1] = l_row[1]; }
        }
#pragma unroll
        for (uint32_t di = 0u; di < 16u; di++) {
            uint32_t col = di * 8u + 2u * t;
            if (gq0 < M) {
                *reinterpret_cast<float2*>(o_base + uint64_t(gq0) * 128u + col) =
                    make_float2(o_acc[di][0], o_acc[di][1]);
            }
            if (gq1 < M) {
                *reinterpret_cast<float2*>(o_base + uint64_t(gq1) * 128u + col) =
                    make_float2(o_acc[di][2], o_acc[di][3]);
            }
        }
    } else {
        float inv0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
        float inv1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
        uint32_t ch_base = h * MLA_V7_V_DIM;

        // Process 4 blocks of 32 dims (di = 4*blk + 0..3) so MXFP8 quantization is exact in registers!
#pragma unroll
        for (uint32_t blk = 0u; blk < 4u; blk++) {
            float y0[8], y1[8];
            float amax0 = 0.0f, amax1 = 0.0f;
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; sub++) {
                uint32_t di  = blk * 4u + sub;
                uint32_t col = di * 8u + 2u * t;
                uint32_t ch  = ch_base + col;

                float v00 = o_acc[di][0] * inv0;
                float v01 = o_acc[di][1] * inv0;
                float v10 = o_acc[di][2] * inv1;
                float v11 = o_acc[di][3] * inv1;

                if (g_raw) {
                    if (gq0 < M) {
                        __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(g_raw + uint64_t(gq0) * 2048u + ch);
                        v00 *= 1.0f / (1.0f + expf(-__bfloat162float(g2.x)));
                        v01 *= 1.0f / (1.0f + expf(-__bfloat162float(g2.y)));
                    }
                    if (gq1 < M) {
                        __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(g_raw + uint64_t(gq1) * 2048u + ch);
                        v10 *= 1.0f / (1.0f + expf(-__bfloat162float(g2.x)));
                        v11 *= 1.0f / (1.0f + expf(-__bfloat162float(g2.y)));
                    }
                }
                y0[2 * sub] = v00; y0[2 * sub + 1] = v01;
                y1[2 * sub] = v10; y1[2 * sub + 1] = v11;
                amax0 = fmaxf(amax0, fmaxf(fabsf(v00), fabsf(v01)));
                amax1 = fmaxf(amax1, fmaxf(fabsf(v10), fabsf(v11)));

                if (out_bf16) {
                    if (gq0 < M) {
                        *reinterpret_cast<uint32_t*>(out_bf16 + uint64_t(gq0) * 2048u + ch) =
                            kimi::f32x2_to_bf16x2(v00, v01);
                    }
                    if (gq1 < M) {
                        *reinterpret_cast<uint32_t*>(out_bf16 + uint64_t(gq1) * 2048u + ch) =
                            kimi::f32x2_to_bf16x2(v10, v11);
                    }
                }
            }

            if (out_q && out_s) {
                amax0 = quad_max_f32(amax0);
                amax1 = quad_max_f32(amax1);
                uint32_t sb0 = kimi::act_scale_ue8m0(amax0);
                uint32_t sb1 = kimi::act_scale_ue8m0(amax1);
#pragma unroll
                for (uint32_t sub = 0u; sub < 4u; sub++) {
                    uint32_t col = (blk * 4u + sub) * 8u + 2u * t;
                    uint32_t ch  = ch_base + col;
                    if (gq0 < M) {
                        out_q[uint64_t(gq0) * 2048u + ch]      = kimi::quant_e4m3_byte(y0[2 * sub],     sb0);
                        out_q[uint64_t(gq0) * 2048u + ch + 1u] = kimi::quant_e4m3_byte(y0[2 * sub + 1], sb0);
                    }
                    if (gq1 < M) {
                        out_q[uint64_t(gq1) * 2048u + ch]      = kimi::quant_e4m3_byte(y1[2 * sub],     sb1);
                        out_q[uint64_t(gq1) * 2048u + ch + 1u] = kimi::quant_e4m3_byte(y1[2 * sub + 1], sb1);
                    }
                }
                if (t == 0u) {
                    uint32_t s_col = h * 4u + blk;
                    if (gq0 < M) out_s[uint64_t(gq0) * 64u + s_col] = static_cast<uint8_t>(sb0);
                    if (gq1 < M) out_s[uint64_t(gq1) * 64u + s_col] = static_cast<uint8_t>(sb1);
                }
            }
        }
    }
}

static bool ensure_flash_mla_smem() {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(mla_flash_tile256_tc_kernel)) != cudaSuccess) {
        return false;
    }
    if (attr.maxDynamicSharedSizeBytes < int(sizeof(FlashMlaSmem))) {
        if (cudaFuncSetAttribute(mla_flash_tile256_tc_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(sizeof(FlashMlaSmem))) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

static inline uint32_t mla_mask_skip_flag() {
    const char* s = std::getenv("KIMI_PF_MLA_MASK_SKIP");
    if (!s || !s[0]) return 0u;  // opt-in (default 0)
    return (std::atoi(s) != 0) ? 1u : 0u;
}

static inline uint32_t mla_hgrp16_flag() {
    const char* s = std::getenv("KIMI_PF_MLA_HGRP16");
    if (!s || !s[0]) return 1u;  // default 1 (enabled); set 0 to disable
    return (std::atoi(s) != 0) ? 1u : 0u;
}

// ============================================================================
// 3. Absorbed Direct Top-K BF16 Tensor-Core Sparse MLA Prefill (O(M * keep_k))
//    3a. mla_absorb_q_tc_kernel:
//        Q_abs[M, 16, 512] = Q_nope[M, 16, 128] @ W_uk[16, 128, 512]
//        64x64 BF16 TC GEMM, 16 KB SMEM (4 CTAs/SM), 0 B spills.
//    3b. mla_absorbed_topk_tc_kernel:
//        1 CTA = 1 query row x all 16 heads (M_mma = 16 exact hardware MMA!).
//        Q_abs held in warp registers (a_q[4][4] = 16 regs, 0 SMEM for Q!),
//        2-stage cp.async16 double-buffered BN=16 KV tiles (45,824 B SMEM ->
//        2 CTAs/SM!), single DRAM read per key, fast-skip on all-invalid tiles,
//        exact -FLT_MAX masking & canonical 0.0f for 0-eligible queries.
//    3c. mla_unabsorb_v_gate_quant_tc_kernel:
//        O[M, 16, 128] = O_abs[M, 16, 512] @ W_uv[16, 128, 512]^T
//        + fused sigmoid(g_raw) + optional BF16 & MXFP8 act_quant.
//        Supports both coalesced wuv_packed and kv_b_bf16 fallback (0-ULP match).
// ============================================================================
struct alignas(128) AbsorbQSmem {
    __nv_bfloat16 q_tile[2][64][32];  // 8,192 B (XOR-swizzled seg ^ (r & 3))
    __nv_bfloat16 w_tile[2][32][64];  // 8,192 B (XOR-swizzled seg ^ (r & 7))
};
static_assert(sizeof(AbsorbQSmem) == 16384u, "AbsorbQSmem must be 16 KB");

__global__ __launch_bounds__(128, 4)
void mla_absorb_q_tc_kernel(
    const __nv_bfloat16* __restrict__ q_b_out,    // [M, 16, 192]
    const __nv_bfloat16* __restrict__ kv_b_bf16,  // [16, wuk_stride_rows, 512]
    uint32_t wuk_stride_rows,
    uint32_t M,
    __nv_bfloat16* __restrict__ q_abs_buf)        // [M, 16, 512]
{
    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t h  = blockIdx.y;
    const uint32_t n0 = blockIdx.z * 64u;
    if (m0 >= M || h >= MLA_V7_HEADS) return;

    const uint32_t tid   = threadIdx.x;  // 0..127
    const uint32_t warp  = tid >> 5u;    // 0..3
    const uint32_t lane  = tid & 31u;
    const uint32_t wy    = warp >> 1u;   // 0..1 (32 M-rows/warp)
    const uint32_t wx    = warp & 1u;    // 0..1 (32 N-cols/warp)
    const uint32_t g     = lane >> 2u;   // 0..7
    const uint32_t t     = lane & 3u;    // 0..3
    const uint32_t lm_id = lane >> 3u;   // 0..3
    const uint32_t lm_r  = lane & 7u;    // 0..7

    __shared__ AbsorbQSmem sm;

    const __nv_bfloat16* wuk_h = kv_b_bf16 + uint64_t(h) * uint64_t(wuk_stride_rows) * MLA_V7_KV_LATENT;

    auto issue_stage = [&](uint32_t st, uint32_t k0) {
#pragma unroll
        for (uint32_t i = 0u; i < 2u; i++) {
            uint32_t idx     = tid + i * 128u;
            uint32_t qr      = idx >> 2u;        // 0..63
            uint32_t qseg    = idx & 3u;         // 0..3
            uint32_t qdst    = qseg ^ (qr & 3u);
            uint32_t gr      = m0 + qr;
            if (gr < M) {
                kimi::cp_async16(&sm.q_tile[st][qr][qdst << 3u],
                                 q_b_out + (uint64_t(gr) * MLA_V7_HEADS + h) * MLA_V7_Q_DIM + k0 + (qseg << 3u));
            } else {
                *reinterpret_cast<uint4*>(&sm.q_tile[st][qr][qdst << 3u]) = make_uint4(0u, 0u, 0u, 0u);
            }

            uint32_t wr      = idx >> 3u;        // 0..31
            uint32_t wseg    = idx & 7u;         // 0..7
            uint32_t wdst    = wseg ^ (wr & 7u);
            kimi::cp_async16(&sm.w_tile[st][wr][wdst << 3u],
                             wuk_h + uint64_t(k0 + wr) * MLA_V7_KV_LATENT + n0 + (wseg << 3u));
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

    constexpr uint32_t NUM_K = MLA_V7_NOPE_DIM / 32u;  // 4
    for (uint32_t ks = 0u; ks < NUM_K; ks++) {
        uint32_t cur = ks & 1u;
        uint32_t nxt = cur ^ 1u;
        if (ks + 1u < NUM_K) issue_stage(nxt, (ks + 1u) * 32u);

#pragma unroll
        for (uint32_t kk = 0u; kk < 2u; kk++) {
            uint32_t q_seg = kk * 2u + (lm_id >> 1u);
            uint32_t a[2][4];
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; mi++) {
                uint32_t q_r = wy * 32u + mi * 16u + (lm_id & 1u) * 8u + lm_r;
                ldmatrix_x4(a[mi][0], a[mi][1], a[mi][2], a[mi][3],
                            &sm.q_tile[cur][q_r][(q_seg ^ (q_r & 3u)) << 3u]);
            }

            uint32_t wr = kk * 16u + (lm_id & 1u) * 8u + lm_r;
#pragma unroll
            for (uint32_t np = 0u; np < 2u; np++) {
                uint32_t w_seg = wx * 4u + np * 2u + (lm_id >> 1u);
                uint32_t b0[2], b1[2];
                ldmatrix_x4_trans(b0[0], b0[1], b1[0], b1[1],
                                  &sm.w_tile[cur][wr][(w_seg ^ (wr & 7u)) << 3u]);
                kimi::mma_m16n8k16_bf16(acc[0][2u * np],      a[0], b0);
                kimi::mma_m16n8k16_bf16(acc[0][2u * np + 1u], a[0], b1);
                kimi::mma_m16n8k16_bf16(acc[1][2u * np],      a[1], b0);
                kimi::mma_m16n8k16_bf16(acc[1][2u * np + 1u], a[1], b1);
            }
        }

        if (ks + 1u < NUM_K) {
            kimi::cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; mi++) {
        uint32_t r0 = m0 + wy * 32u + mi * 16u + g;
        uint32_t r1 = r0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ni++) {
            uint32_t col = n0 + wx * 32u + ni * 8u + 2u * t;
            if (r0 < M) {
                *reinterpret_cast<uint32_t*>(
                    q_abs_buf + (uint64_t(r0) * MLA_V7_HEADS + h) * MLA_V7_KV_LATENT + col) =
                    kimi::f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
            }
            if (r1 < M) {
                *reinterpret_cast<uint32_t*>(
                    q_abs_buf + (uint64_t(r1) * MLA_V7_HEADS + h) * MLA_V7_KV_LATENT + col) =
                    kimi::f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
            }
        }
    }
}

struct alignas(128) AbsorbedTopkSmem {
    __nv_bfloat16 c_kv[2][16][512];     // 32,768 B (XOR-swizzled seg ^ (r & 7))
    __nv_bfloat16 k_pe[2][16][64];      //  4,096 B (XOR-swizzled seg ^ (r & 7))
    float         s_partial[8][16][16]; //  8,192 B
    __nv_bfloat16 p[16][16];            //    512 B
    float         m[16];                //     64 B
    float         l[16];                //     64 B
    float         alpha[16];            //     64 B
    alignas(16) uint8_t valid[2][16];   //     32 B
};
static_assert(sizeof(AbsorbedTopkSmem) <= 49152u, "AbsorbedTopkSmem must fit <= 48 KB for 2 CTAs/SM");

__global__ __launch_bounds__(256, 2)
void mla_absorbed_topk_tc_kernel(
    const __nv_bfloat16* __restrict__ q_abs_buf,   // [M, 16, 512] BF16
    const __nv_bfloat16* __restrict__ q_b_out,     // [M, 16, 192] BF16 (rope at +128)
    const __nv_bfloat16* __restrict__ kv_cache,    // [kv_rows, 576] BF16
    const uint32_t*      __restrict__ topk_idx,    // [M, keep_k]
    const uint32_t*      __restrict__ pos_to_uidx, // nullptr or [kv_len]
    uint32_t M,
    uint32_t kv_len,
    uint32_t kv_rows,
    uint32_t keep_k,
    uint32_t q_start_pos,
    __nv_bfloat16* __restrict__ o_abs_buf)         // [M, 16, 512] BF16
{
    const uint32_t q = blockIdx.x;
    if (q >= M) return;

    const uint32_t tid   = threadIdx.x;  // 0..255
    const uint32_t warp  = tid >> 5u;    // 0..7 (each owns 64 latent dims)
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;   // 0..7
    const uint32_t t     = lane & 3u;    // 0..3
    const uint32_t lm_id = lane >> 3u;   // 0..3
    const uint32_t lm_r  = lane & 7u;    // 0..7
    const uint64_t q_pos = uint64_t(q_start_pos) + uint64_t(q);

    extern __shared__ __align__(128) uint8_t smem_raw[];
    AbsorbedTopkSmem& sm = *reinterpret_cast<AbsorbedTopkSmem*>(smem_raw);

    // 1. Preload Q_abs[q, 0..15, 0..511] and Q_rope[q, 0..15, 0..63] via stage-0 SMEM into warp registers!
    {
        const uint32_t r      = tid >> 4u;  // 0..15 (head)
        const uint32_t lane16 = tid & 15u;  // 0..15
        const __nv_bfloat16* qa_row = q_abs_buf + (uint64_t(q) * MLA_V7_HEADS + r) * MLA_V7_KV_LATENT;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; i++) {
            uint32_t seg     = i * 16u + lane16;  // 0..63
            uint32_t dst_seg = seg ^ (r & 7u);
            kimi::cp_async16(&sm.c_kv[0][r][dst_seg << 3u], qa_row + (seg << 3u));
        }
        if (lane16 < 8u) {
            const __nv_bfloat16* qr_row =
                q_b_out + (uint64_t(q) * MLA_V7_HEADS + r) * MLA_V7_Q_DIM + MLA_V7_NOPE_DIM;
            uint32_t dst_seg = lane16 ^ (r & 7u);
            kimi::cp_async16(&sm.k_pe[0][r][dst_seg << 3u], qr_row + (lane16 << 3u));
        }
        if (tid < MLA_V7_HEADS) {
            sm.m[tid]     = -INFINITY;
            sm.l[tid]     = 0.0f;
            sm.alpha[tid] = 1.0f;
        }
        kimi::cp_async_commit();
        kimi::cp_async_wait<0>();
        __syncthreads();
    }

    uint32_t a_q[4][4];
    uint32_t a_qr[4] = {0u, 0u, 0u, 0u};
    const uint32_t q_lm_r = (lm_id & 1u) * 8u + lm_r;
#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; kk++) {
        uint32_t q_seg = warp * 8u + kk * 2u + (lm_id >> 1u);
        ldmatrix_x4(a_q[kk][0], a_q[kk][1], a_q[kk][2], a_q[kk][3],
                    &sm.c_kv[0][q_lm_r][(q_seg ^ (q_lm_r & 7u)) << 3u]);
    }
    if (warp < 4u) {
        uint32_t qr_seg = warp * 2u + (lm_id >> 1u);
        ldmatrix_x4(a_qr[0], a_qr[1], a_qr[2], a_qr[3],
                    &sm.k_pe[0][q_lm_r][(qr_seg ^ (q_lm_r & 7u)) << 3u]);
    }
    __syncthreads();

    float o_acc[8][4];
#pragma unroll
    for (uint32_t di = 0u; di < 8u; di++) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f;
        o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }

    auto issue_kv_stage = [&](uint32_t st, uint32_t ti) {
        const uint32_t r      = tid >> 4u;  // 0..15 (key slot within 16-key tile)
        const uint32_t lane16 = tid & 15u;  // 0..15 (16 threads per key row)
        const uint32_t k_idx  = ti * 16u + r;

        bool valid = false;
        uint32_t uidx = 0u;
        if (k_idx < keep_k && kv_len > 0u && kv_rows > 0u) {
            uint32_t key_pos = __ldg(topk_idx + uint64_t(q) * keep_k + k_idx);
            if (key_pos != 0xFFFFFFFFu && key_pos < kv_len && uint64_t(key_pos) <= q_pos) {
                uidx = pos_to_uidx ? __ldg(pos_to_uidx + key_pos) : key_pos;
                if (uidx != 0xFFFFFFFFu && uidx < kv_rows) valid = true;
            }
        }
        if (lane16 == 0u) {
            sm.valid[st][r] = valid ? 1u : 0u;
        }

        if (valid) {
            const __nv_bfloat16* row_ptr = kv_cache + uint64_t(uidx) * MLA_V7_KV_STRIDE;
#pragma unroll
            for (uint32_t i = 0u; i < 4u; i++) {
                uint32_t seg     = i * 16u + lane16;
                uint32_t dst_seg = seg ^ (r & 7u);
                kimi::cp_async16(&sm.c_kv[st][r][dst_seg << 3u], row_ptr + (seg << 3u));
            }
            if (lane16 < 8u) {
                uint32_t dst_seg = lane16 ^ (r & 7u);
                kimi::cp_async16(&sm.k_pe[st][r][dst_seg << 3u],
                                 row_ptr + MLA_V7_KV_LATENT + (lane16 << 3u));
            }
        } else {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; i++) {
                uint32_t seg     = i * 16u + lane16;
                uint32_t dst_seg = seg ^ (r & 7u);
                *reinterpret_cast<uint4*>(&sm.c_kv[st][r][dst_seg << 3u]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (lane16 < 8u) {
                uint32_t dst_seg = lane16 ^ (r & 7u);
                *reinterpret_cast<uint4*>(&sm.k_pe[st][r][dst_seg << 3u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        kimi::cp_async_commit();
    };

    // 2. 2-Stage double-buffered loop over topk_idx[q, 0..keep_k-1] in BN=16 key tiles
    const uint32_t num_tiles = (keep_k > 0u && kv_len > 0u && kv_rows > 0u) ? ((keep_k + 15u) >> 4u) : 0u;
    const uint32_t k_lm_r    = (lm_id >> 1u) * 8u + lm_r;
    const uint32_t v_lm_r    = (lm_id & 1u) * 8u + lm_r;
    const uint32_t p_lm_r    = (lm_id & 1u) * 8u + lm_r;
    const uint32_t p_lm_c    = (lm_id >> 1u) * 8u;
    const uint32_t sh        = tid >> 4u;  // 0..15 (head for softmax)
    const uint32_t sk        = tid & 15u;  // 0..15 (key in tile for softmax)

    if (num_tiles > 0u) {
        issue_kv_stage(0u, 0u);

        for (uint32_t ti = 0u; ti < num_tiles; ti++) {
            const uint32_t cur = ti & 1u;
            const uint32_t nxt = cur ^ 1u;
            const bool has_nxt = (ti + 1u < num_tiles);
            if (has_nxt) {
                issue_kv_stage(nxt, ti + 1u);
                kimi::cp_async_wait<1>();
            } else {
                kimi::cp_async_wait<0>();
            }
            __syncthreads();

            // Fast-skip tile when all 16 keys are invalid/non-causal
            const uint4 v4 = *reinterpret_cast<const uint4*>(sm.valid[cur]);
            if ((v4.x | v4.y | v4.z | v4.w) != 0u) {
                // 2a. QK^T partial dot products across 8 warps (K-split: 64 latent + 16 rope/warp)
                float s_acc[2][4];
                s_acc[0][0] = s_acc[0][1] = s_acc[0][2] = s_acc[0][3] = 0.0f;
                s_acc[1][0] = s_acc[1][1] = s_acc[1][2] = s_acc[1][3] = 0.0f;

#pragma unroll
                for (uint32_t kk = 0u; kk < 4u; kk++) {
                    uint32_t k_seg = warp * 8u + kk * 2u + (lm_id & 1u);
                    uint32_t b0[2], b1[2];
                    ldmatrix_x4(b0[0], b0[1], b1[0], b1[1],
                                &sm.c_kv[cur][k_lm_r][(k_seg ^ (k_lm_r & 7u)) << 3u]);
                    kimi::mma_m16n8k16_bf16(s_acc[0], a_q[kk], b0);
                    kimi::mma_m16n8k16_bf16(s_acc[1], a_q[kk], b1);
                }
                if (warp < 4u) {
                    uint32_t kr_seg = warp * 2u + (lm_id & 1u);
                    uint32_t b0[2], b1[2];
                    ldmatrix_x4(b0[0], b0[1], b1[0], b1[1],
                                &sm.k_pe[cur][k_lm_r][(kr_seg ^ (k_lm_r & 7u)) << 3u]);
                    kimi::mma_m16n8k16_bf16(s_acc[0], a_qr, b0);
                    kimi::mma_m16n8k16_bf16(s_acc[1], a_qr, b1);
                }

                // Store warp K-partial [16, 16] scores into sm.s_partial[warp]
                *reinterpret_cast<float2*>(&sm.s_partial[warp][g][2u * t])           = make_float2(s_acc[0][0], s_acc[0][1]);
                *reinterpret_cast<float2*>(&sm.s_partial[warp][g + 8u][2u * t])      = make_float2(s_acc[0][2], s_acc[0][3]);
                *reinterpret_cast<float2*>(&sm.s_partial[warp][g][8u + 2u * t])      = make_float2(s_acc[1][0], s_acc[1][1]);
                *reinterpret_cast<float2*>(&sm.s_partial[warp][g + 8u][8u + 2u * t]) = make_float2(s_acc[1][2], s_acc[1][3]);
                __syncthreads();

                // 2b. Reduce 8 K-partials (scaled before sum to avoid intermediate overflow) & run exact FP32 online softmax
                const bool key_valid = (sm.valid[cur][sk] != 0u);
                float s_val = 0.0f;
#pragma unroll
                for (uint32_t pw = 0u; pw < 8u; pw++) {
                    s_val = fmaf(sm.s_partial[pw][sh][sk], MLA_V7_SCALE, s_val);
                }

                float m_tile = key_valid ? s_val : -INFINITY;
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, 8));
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, 4));
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, 2));
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, 1));

                const float m_old     = sm.m[sh];
                const bool  had_prior = (sm.l[sh] > 0.0f);
                const float m_new     = had_prior ? fmaxf(m_old, m_tile) : m_tile;
                const float alpha     = had_prior ? ((m_old == m_new) ? 1.0f : __expf(m_old - m_new)) : 0.0f;
                const float p_f32     = key_valid ? ((s_val == m_new) ? 1.0f : __expf(s_val - m_new)) : 0.0f;
                const __nv_bfloat16 p_bf = __float2bfloat16_rn(p_f32);
                sm.p[sh][sk] = p_bf;

                float l_tile = __bfloat162float(p_bf);
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 8);
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 4);
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 2);
                l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, 1);
                if (sk == 0u) {
                    sm.m[sh]     = m_new;
                    sm.l[sh]     = fmaf(sm.l[sh], alpha, l_tile);
                    sm.alpha[sh] = alpha;
                }
                __syncthreads();

                // 2c. Rescale O_abs[16, 64] & accumulate P[16, 16] @ C_kv[16, 64] via TC MMA
                const float a0 = sm.alpha[g];
                const float a1 = sm.alpha[g + 8u];
#pragma unroll
                for (uint32_t di = 0u; di < 8u; di++) {
                    o_acc[di][0] *= a0;
                    o_acc[di][1] *= a0;
                    o_acc[di][2] *= a1;
                    o_acc[di][3] *= a1;
                }

                uint32_t p_frag[4];
                ldmatrix_x4(p_frag[0], p_frag[1], p_frag[2], p_frag[3], &sm.p[p_lm_r][p_lm_c]);

#pragma unroll
                for (uint32_t dp = 0u; dp < 4u; dp++) {
                    uint32_t v_seg = warp * 8u + dp * 2u + (lm_id >> 1u);
                    uint32_t b0[2], b1[2];
                    ldmatrix_x4_trans(b0[0], b0[1], b1[0], b1[1],
                                      &sm.c_kv[cur][v_lm_r][(v_seg ^ (v_lm_r & 7u)) << 3u]);
                    kimi::mma_m16n8k16_bf16(o_acc[2u * dp],      p_frag, b0);
                    kimi::mma_m16n8k16_bf16(o_acc[2u * dp + 1u], p_frag, b1);
                }
            }

            if (has_nxt) __syncthreads();
        }
    }

    // 3. Finalize O_abs / l (canonical 0.0f when l == 0) & store o_abs_buf[q, 16, 512] BF16
    const float inv0 = (sm.l[g]      > 0.0f) ? (1.0f / sm.l[g])      : 0.0f;
    const float inv1 = (sm.l[g + 8u] > 0.0f) ? (1.0f / sm.l[g + 8u]) : 0.0f;
    __nv_bfloat16* dst0 = o_abs_buf + (uint64_t(q) * MLA_V7_HEADS + g) * MLA_V7_KV_LATENT;
    __nv_bfloat16* dst1 = o_abs_buf + (uint64_t(q) * MLA_V7_HEADS + g + 8u) * MLA_V7_KV_LATENT;
#pragma unroll
    for (uint32_t di = 0u; di < 8u; di++) {
        uint32_t col = warp * 64u + di * 8u + 2u * t;
        *reinterpret_cast<uint32_t*>(dst0 + col) = kimi::f32x2_to_bf16x2(o_acc[di][0] * inv0, o_acc[di][1] * inv0);
        *reinterpret_cast<uint32_t*>(dst1 + col) = kimi::f32x2_to_bf16x2(o_acc[di][2] * inv1, o_acc[di][3] * inv1);
    }
}

struct alignas(128) UnabsorbVSmem {
    __nv_bfloat16 o_tile[2][64][32];   //  8,192 B (XOR-swizzled seg ^ (r & 3))
    __nv_bfloat16 w_tile[2][128][32];  // 16,384 B (XOR-swizzled seg ^ (r & 3))
};
static_assert(sizeof(UnabsorbVSmem) == 24576u, "UnabsorbVSmem must be 24 KB");

__global__ __launch_bounds__(128, 2)
void mla_unabsorb_v_gate_quant_tc_kernel(
    const __nv_bfloat16*  __restrict__ o_abs_buf,   // [M, 16, 512] BF16
    const __nv_bfloat16*  __restrict__ kv_b_bf16,   // [16, 256, 512] BF16 (used when wuv_packed == nullptr)
    const __nv_bfloat162* __restrict__ wuv_packed,  // [16, 256, 128] bf16x2 (nullable)
    const __nv_bfloat16*  __restrict__ g_raw,       // [M, 2048] BF16 (nullable)
    uint32_t M,
    __nv_bfloat16* __restrict__ out_bf16,           // [M, 2048] BF16 (nullable)
    uint8_t*       __restrict__ out_q,              // [M, 2048] E4M3 (nullable)
    uint8_t*       __restrict__ out_s)              // [M, 64]   UE8M0 (nullable)
{
    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t h  = blockIdx.y;
    if (m0 >= M || h >= MLA_V7_HEADS) return;

    const uint32_t tid   = threadIdx.x;  // 0..127
    const uint32_t warp  = tid >> 5u;    // 0..3 (16 rows/warp, all 128 V-dims in registers!)
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2u;   // 0..7
    const uint32_t t     = lane & 3u;    // 0..3
    const uint32_t lm_id = lane >> 3u;   // 0..3
    const uint32_t lm_r  = lane & 7u;    // 0..7

    __shared__ UnabsorbVSmem sm;

    const bool use_wuv_packed = (wuv_packed != nullptr);

    auto issue_stage = [&](uint32_t st, uint32_t l_off) {
#pragma unroll
        for (uint32_t i = 0u; i < 2u; i++) {
            uint32_t idx     = tid + i * 128u;
            uint32_t r       = idx >> 2u;  // 0..63
            uint32_t seg     = idx & 3u;   // 0..3
            uint32_t dst_seg = seg ^ (r & 3u);
            uint32_t gr      = m0 + r;
            if (gr < M) {
                kimi::cp_async16(&sm.o_tile[st][r][dst_seg << 3u],
                                 o_abs_buf + (uint64_t(gr) * MLA_V7_HEADS + h) * MLA_V7_KV_LATENT + l_off + (seg << 3u));
            } else {
                *reinterpret_cast<uint4*>(&sm.o_tile[st][r][dst_seg << 3u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (use_wuv_packed) {
            // Coalesced loads from wuv_packed[h, 256, 128] bf16x2: 16 lp_loc x 128 d -> 16 per thread
            const uint32_t lp_base = l_off >> 1u;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; i++) {
                uint32_t idx     = tid + i * 128u;
                uint32_t lp_loc  = idx >> 7u;  // 0..15
                uint32_t d       = idx & 127u; // 0..127
                uint32_t seg     = lp_loc >> 2u;
                uint32_t dst_seg = seg ^ (d & 3u);
                uint32_t col     = (dst_seg << 3u) + ((lp_loc & 3u) << 1u);
                __nv_bfloat162 v2 = __ldg(
                    wuv_packed + (uint64_t(h) * 256ull + uint64_t(lp_base + lp_loc)) * 128ull + d);
                *reinterpret_cast<__nv_bfloat162*>(&sm.w_tile[st][d][col]) = v2;
            }
        } else {
            const __nv_bfloat16* wuv_h = kv_b_bf16 + (uint64_t(h) * 256ull + 128ull) * MLA_V7_KV_LATENT;
#pragma unroll
            for (uint32_t i = 0u; i < 4u; i++) {
                uint32_t idx     = tid + i * 128u;
                uint32_t d       = idx >> 2u;  // 0..127
                uint32_t seg     = idx & 3u;   // 0..3
                uint32_t dst_seg = seg ^ (d & 3u);
                kimi::cp_async16(&sm.w_tile[st][d][dst_seg << 3u],
                                 wuv_h + uint64_t(d) * MLA_V7_KV_LATENT + l_off + (seg << 3u));
            }
        }
        kimi::cp_async_commit();
    };

    float acc[16][4];
#pragma unroll
    for (int di = 0; di < 16; di++) {
        acc[di][0] = 0.0f; acc[di][1] = 0.0f;
        acc[di][2] = 0.0f; acc[di][3] = 0.0f;
    }

    issue_stage(0u, 0u);
    kimi::cp_async_wait<0>();
    __syncthreads();

    const uint32_t o_lm_r      = warp * 16u + (lm_id & 1u) * 8u + lm_r;
    const uint32_t w_lm_r_base = (lm_id >> 1u) * 8u + lm_r;
    constexpr uint32_t NUM_K = MLA_V7_KV_LATENT / 32u;  // 16
    for (uint32_t ks = 0u; ks < NUM_K; ks++) {
        uint32_t cur = ks & 1u;
        uint32_t nxt = cur ^ 1u;
        if (ks + 1u < NUM_K) issue_stage(nxt, (ks + 1u) * 32u);

#pragma unroll
        for (uint32_t kk = 0u; kk < 2u; kk++) {
            uint32_t o_seg = kk * 2u + (lm_id >> 1u);
            uint32_t a[4];
            ldmatrix_x4(a[0], a[1], a[2], a[3], &sm.o_tile[cur][o_lm_r][(o_seg ^ (o_lm_r & 3u)) << 3u]);

            uint32_t w_seg = kk * 2u + (lm_id & 1u);
#pragma unroll
            for (uint32_t dp = 0u; dp < 8u; dp++) {
                uint32_t wr = dp * 16u + w_lm_r_base;
                uint32_t b0[2], b1[2];
                ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &sm.w_tile[cur][wr][(w_seg ^ (wr & 3u)) << 3u]);
                kimi::mma_m16n8k16_bf16(acc[2u * dp],      a, b0);
                kimi::mma_m16n8k16_bf16(acc[2u * dp + 1u], a, b1);
            }
        }

        if (ks + 1u < NUM_K) {
            kimi::cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Fused sigmoid(g_raw) + optional BF16 output + optional in-register MXFP8 act_quant
    const uint32_t gq0     = m0 + warp * 16u + g;
    const uint32_t gq1     = gq0 + 8u;
    const uint32_t ch_base = h * MLA_V7_V_DIM;

#pragma unroll
    for (uint32_t blk = 0u; blk < 4u; blk++) {
        float y0[8], y1[8];
        float amax0 = 0.0f, amax1 = 0.0f;
#pragma unroll
        for (uint32_t sub = 0u; sub < 4u; sub++) {
            uint32_t di  = blk * 4u + sub;
            uint32_t col = di * 8u + 2u * t;
            uint32_t ch  = ch_base + col;

            float v00 = acc[di][0];
            float v01 = acc[di][1];
            float v10 = acc[di][2];
            float v11 = acc[di][3];

            if (g_raw) {
                if (gq0 < M) {
                    __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(g_raw + uint64_t(gq0) * 2048u + ch);
                    v00 *= 1.0f / (1.0f + expf(-__bfloat162float(g2.x)));
                    v01 *= 1.0f / (1.0f + expf(-__bfloat162float(g2.y)));
                }
                if (gq1 < M) {
                    __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(g_raw + uint64_t(gq1) * 2048u + ch);
                    v10 *= 1.0f / (1.0f + expf(-__bfloat162float(g2.x)));
                    v11 *= 1.0f / (1.0f + expf(-__bfloat162float(g2.y)));
                }
            }
            y0[2 * sub] = v00; y0[2 * sub + 1] = v01;
            y1[2 * sub] = v10; y1[2 * sub + 1] = v11;
            amax0 = fmaxf(amax0, fmaxf(fabsf(v00), fabsf(v01)));
            amax1 = fmaxf(amax1, fmaxf(fabsf(v10), fabsf(v11)));

            if (out_bf16) {
                if (gq0 < M) {
                    *reinterpret_cast<uint32_t*>(out_bf16 + uint64_t(gq0) * 2048u + ch) =
                        kimi::f32x2_to_bf16x2(v00, v01);
                }
                if (gq1 < M) {
                    *reinterpret_cast<uint32_t*>(out_bf16 + uint64_t(gq1) * 2048u + ch) =
                        kimi::f32x2_to_bf16x2(v10, v11);
                }
            }
        }

        if (out_q && out_s) {
            amax0 = quad_max_f32(amax0);
            amax1 = quad_max_f32(amax1);
            uint32_t sb0 = kimi::act_scale_ue8m0(amax0);
            uint32_t sb1 = kimi::act_scale_ue8m0(amax1);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; sub++) {
                uint32_t col = (blk * 4u + sub) * 8u + 2u * t;
                uint32_t ch  = ch_base + col;
                if (gq0 < M) {
                    out_q[uint64_t(gq0) * 2048u + ch]      = kimi::quant_e4m3_byte(y0[2 * sub],     sb0);
                    out_q[uint64_t(gq0) * 2048u + ch + 1u] = kimi::quant_e4m3_byte(y0[2 * sub + 1], sb0);
                }
                if (gq1 < M) {
                    out_q[uint64_t(gq1) * 2048u + ch]      = kimi::quant_e4m3_byte(y1[2 * sub],     sb1);
                    out_q[uint64_t(gq1) * 2048u + ch + 1u] = kimi::quant_e4m3_byte(y1[2 * sub + 1], sb1);
                }
            }
            if (t == 0u) {
                uint32_t s_col = h * 4u + blk;
                if (gq0 < M) out_s[uint64_t(gq0) * 64u + s_col] = static_cast<uint8_t>(sb0);
                if (gq1 < M) out_s[uint64_t(gq1) * 64u + s_col] = static_cast<uint8_t>(sb1);
            }
        }
    }
}

static bool ensure_absorbed_topk_smem() {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(mla_absorbed_topk_tc_kernel)) != cudaSuccess) {
        return false;
    }
    if (attr.maxDynamicSharedSizeBytes < int(sizeof(AbsorbedTopkSmem))) {
        if (cudaFuncSetAttribute(mla_absorbed_topk_tc_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(sizeof(AbsorbedTopkSmem))) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool mla_absorbed_sparse_flag() {
    const char* s = std::getenv("KIMI_PF_MLA_ABSORBED_SPARSE");
    if (!s || !s[0]) return true;  // default 1 (enabled); set 0 to disable
    return std::atoi(s) != 0;
}

bool launch_flash_mla_unabsorbed_v7(
    const __nv_bfloat16* q_b_out,
    const __nv_bfloat16* kv_cache,
    const __nv_bfloat16* kv_b_bf16,
    const __nv_bfloat16* g_raw,
    const uint32_t* active_keys,
    uint32_t num_active_keys,
    uint32_t q_start_pos,
    uint32_t M,
    uint32_t kv_len,
    __nv_bfloat16* out_bf16,
    uint8_t* out_q,
    uint8_t* out_s,
    FlashMlaV7Scratch& sc,
    cudaStream_t stream,
    const uint64_t* active_key_mask,
    uint32_t wuk_stride_rows,
    const __nv_bfloat162* wuv_packed,
    bool kv_is_compact_active)
{
    if (M == 0u || !q_b_out || !kv_cache || !kv_b_bf16) return false;
    if (wuk_stride_rows != 256u && !(wuk_stride_rows == 128u && wuv_packed != nullptr)) return false;
    if (kv_is_compact_active && !active_keys) return false;
    if (!active_keys && kv_len == 0u) return false;
    if (M > sc.max_m) return false;
    if (!ensure_flash_mla_smem()) return false;

    uint32_t total_keys = active_keys ? num_active_keys : kv_len;
    uint32_t mask_words = (total_keys + 63u) >> 6u;
    uint32_t mask_skip  = mla_mask_skip_flag();

    // Choose L2-optimal head group size so (O_acc + Q + exp_KV) stays <= 16 MiB inside GB10's 24 MiB L2!
    // When KIMI_PF_MLA_HGRP16 != 0 (default 1), dynamically promote h_grp up to 16 whenever
    // M * h_grp fits inside scratch's pre-allocated acc/ml/exp buffers (0-ULP bit-exact!).
    uint32_t h_grp = 1u;
    if (mla_hgrp16_flag() != 0u) {
        constexpr uint32_t kCands[5] = {16u, 8u, 4u, 2u, 1u};
        for (uint32_t c : kCands) {
            if (c <= sc.exp_hgrp_cap &&
                uint64_t(c) * uint64_t(M) * uint64_t(MLA_V7_V_DIM) <= uint64_t(sc.acc_cap_elems) &&
                uint64_t(c) * uint64_t(M) <= uint64_t(sc.ml_cap_elems)) {
                h_grp = c;
                break;
            }
        }
    } else {
        uint32_t target_hgrp = (M <= 1536u) ? 16u : ((M <= 2560u) ? 8u : 4u);
        h_grp = (target_hgrp < sc.max_hgrp) ? target_hgrp : sc.max_hgrp;
    }
    uint32_t num_qb = (M + MLA_V7_BQ - 1u) / MLA_V7_BQ;
    uint32_t max_q_pos = q_start_pos + M - 1u;

    for (uint32_t h_base = 0u; h_base < MLA_V7_HEADS; h_base += h_grp) {
        uint32_t cur_h = (h_base + h_grp <= MLA_V7_HEADS) ? h_grp : (MLA_V7_HEADS - h_base);

        // If total_keys == 0 (empty sparse union), launch one 0-key pass so all outputs are canonically zeroed!
        if (total_keys == 0u) {
            mla_flash_tile256_tc_kernel<<<dim3(num_qb, cur_h), 128, sizeof(FlashMlaSmem), stream>>>(
                q_b_out, sc.d_exp_k, sc.d_exp_v, sc.d_exp_kr, g_raw, active_keys,
                active_key_mask, mask_words, mask_skip,
                q_start_pos, M, 0u, 0u, 0u, 0u,
                h_base, cur_h, sc.d_o_acc, sc.d_m_row, sc.d_l_row,
                out_bf16, out_q, out_s);
            if (cudaGetLastError() != cudaSuccess) return false;
            continue;
        }

        for (uint32_t t_base = 0u; t_base < total_keys; t_base += MLA_V7_TILE_KEYS) {
            if (!active_keys && t_base > 0u && t_base > max_q_pos) break;
            uint32_t rem_keys = total_keys - t_base;
            uint32_t t_count = (MLA_V7_TILE_KEYS < rem_keys) ? MLA_V7_TILE_KEYS : rem_keys;

            // Skip completely non-causal query blocks on subsequent tiles (t_base == 0 always runs all qb
            // so even zero-eligible blocks emit canonical zero outputs!)
            uint32_t qb_start = 0u;
            if (!active_keys && t_base > 0u && t_base > q_start_pos) {
                uint32_t first_q = t_base - q_start_pos;
                qb_start = first_q / MLA_V7_BQ;
            }
            if (qb_start >= num_qb) break;
            uint32_t active_qb = num_qb - qb_start;

            // 1. Expand 256-key tile into <= 2.0 MiB L2-resident (exp_k, exp_v, exp_kr)
            mla_expand_kv_tile256_tc_kernel<<<dim3(16u, cur_h), 128, 0, stream>>>(
                kv_cache, kv_b_bf16, wuv_packed, wuk_stride_rows,
                active_keys, kv_is_compact_active ? 1u : 0u, t_base, t_count,
                h_base, cur_h, sc.d_exp_k, sc.d_exp_v, sc.d_exp_kr);
            if (cudaGetLastError() != cudaSuccess) return false;

            // 2. 64x64 BF16 TC FlashMLA across all causal query blocks reading L2-hot exp_KV
            mla_flash_tile256_tc_kernel<<<dim3(active_qb, cur_h), 128, sizeof(FlashMlaSmem), stream>>>(
                q_b_out, sc.d_exp_k, sc.d_exp_v, sc.d_exp_kr, g_raw, active_keys,
                active_key_mask, mask_words, mask_skip,
                q_start_pos, M, qb_start, t_base, t_count, total_keys,
                h_base, cur_h, sc.d_o_acc, sc.d_m_row, sc.d_l_row,
                out_bf16, out_q, out_s);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }
    return true;
}

bool launch_mla_absorbed_topk_tc_v7(
    const __nv_bfloat16*  q_b_out,
    const __nv_bfloat16*  kv_cache,
    const __nv_bfloat16*  kv_b_bf16,
    const __nv_bfloat162* wuv_packed,
    const __nv_bfloat16*  g_raw,
    const uint32_t*       topk_idx,
    const uint32_t*       pos_to_uidx,
    uint32_t              M,
    uint32_t              kv_len,
    uint32_t              kv_rows,
    uint32_t              keep_k,
    uint32_t              q_start_pos,
    __nv_bfloat16*        q_abs_buf,
    __nv_bfloat16*        o_abs_buf,
    __nv_bfloat16*        out_bf16,
    uint8_t*              out_q,
    uint8_t*              out_s,
    uint32_t              wuk_stride_rows,
    cudaStream_t          stream)
{
    auto is_aligned = [](const void* p, size_t align) -> bool {
        return !p || ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
    };

    if (M == 0u || M > 65536u || keep_k > 2048u) return false;
    if (uint64_t(q_start_pos) + uint64_t(M) > 0xFFFFFFFFull) return false;
    if (!q_b_out || !kv_b_bf16 || !q_abs_buf || !o_abs_buf) return false;
    if ((out_q != nullptr) != (out_s != nullptr)) return false;
    if (keep_k > 0u && !topk_idx) return false;
    if (keep_k > 0u && kv_len > 0u && kv_rows > 0u && !kv_cache) return false;
    if (wuk_stride_rows < MLA_V7_NOPE_DIM) return false;
    if (!wuv_packed && wuk_stride_rows != 256u) return false;
    if (!is_aligned(q_b_out, 16u) || !is_aligned(kv_b_bf16, 16u) ||
        !is_aligned(kv_cache, 16u) || !is_aligned(q_abs_buf, 16u) ||
        !is_aligned(o_abs_buf, 16u)) {
        return false;
    }
    if (!is_aligned(wuv_packed, 4u) || !is_aligned(g_raw, 4u) || !is_aligned(out_bf16, 4u) ||
        !is_aligned(topk_idx, 4u) || !is_aligned(pos_to_uidx, 4u)) {
        return false;
    }
    if (!ensure_absorbed_topk_smem()) return false;

    const uint32_t num_mb = (M + 63u) / 64u;

    // 1. Batched BF16 TC Q_abs = Q_nope @ W_uk  ([M, 16, 128] x [16, 128, 512] -> [M, 16, 512])
    mla_absorb_q_tc_kernel<<<dim3(num_mb, MLA_V7_HEADS, 8u), 128, 0, stream>>>(
        q_b_out, kv_b_bf16, wuk_stride_rows, M, q_abs_buf);
    if (cudaGetLastError() != cudaSuccess) return false;

    // 2. 1-CTA/query 16-head double-buffered BF16 TC Sparse Top-K Attention
    mla_absorbed_topk_tc_kernel<<<M, 256, sizeof(AbsorbedTopkSmem), stream>>>(
        q_abs_buf, q_b_out, kv_cache, topk_idx, pos_to_uidx,
        M, kv_len, kv_rows, keep_k, q_start_pos, o_abs_buf);
    if (cudaGetLastError() != cudaSuccess) return false;

    // 3. Batched BF16 TC O = O_abs @ W_uv + fused sigmoid(g_raw) + optional BF16 & MXFP8 quant
    mla_unabsorb_v_gate_quant_tc_kernel<<<dim3(num_mb, MLA_V7_HEADS), 128, 0, stream>>>(
        o_abs_buf, kv_b_bf16, wuv_packed, g_raw, M, out_bf16, out_q, out_s);
    if (cudaGetLastError() != cudaSuccess) return false;

    return true;
}

}  // namespace kimi_v7
