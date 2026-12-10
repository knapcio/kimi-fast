#pragma once
// dense_mxfp8_v7.cuh — Blackwell sm_121a Swizzled 3-Stage cp.async MXFP8 Prefill GEMM
//
// Strictly lossless (0-ULP / bit-exact parity vs src/kernels_dense_fp8.cu):
//   - Offline/device exact weight & scale repack (supports ANY N % 8 == 0, K % 64 == 0, 0 extra bytes):
//       w_v7  : pre-permuted into exact m16n8k32 B-frag register order (warp-shuffle coalesced u4 repack,
//               0 SMEM & 0 barriers -> ZERO __shfl_xor_sync and ZERO SMEM bank conflicts at GEMM time!)
//       ws_v7 : coalesced (s_kb0 | s_kb1<<8) uint16 pairs (16B coalesced load -> ZERO strided VMM loads!)
//   - 3-stage cp.async circular ring -> strictly ONE __syncthreads() per K=64 step!
//   - XOR-swizzled SMEM for A (seg ^ (row & 3)) -> 100% bank-conflict-free LDS.64!
//   - Tail-safe 128x256 (any N % 8 == 0) & 128x128 (2 CTAs/SM) 3-stage repacked kernels!
//   - L1-Direct 256x128 3-stage with 16-step coalesced scale prefetch & G=1 L2-pinned A reuse!

#include "../include/kimi_fast.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace kimi_v7 {

struct Mxfp8WeightV7 {
    uint32_t  N     = 0u;
    uint32_t  K     = 0u;
    uint2*    d_w   = nullptr;  // Exact N*K bytes packed in [N/128][K/64][16][2][32] (+ tail [rem_t8][2][32]) uint2
    uint16_t* d_s   = nullptr;  // Exact (N*K)/32 bytes packed in [N/128][K/64][128] (+ tail [rem_n]) uint16_t

    bool alloc(uint32_t n, uint32_t k);
    void free();
};

// Exact lossless GPU repack from L1-tiled W[N/8][K/64][8][64] & row-major S[N][K/32]
// Supports ANY N % 8 == 0 and K % 64 == 0 (tail-exact: 0 extra bytes required!).
bool launch_repack_mxfp8_v7(
    const uint8_t* w_l1,
    const uint8_t* ws_rm,
    Mxfp8WeightV7& dst,
    cudaStream_t stream = nullptr);

// 128x256 3-stage cp.async XOR-swizzled MXFP8 Prefill GEMM (2x A-reuse, Z-order L2 raster)
// Supports ANY N % 8 == 0, K % 64 == 0.
bool launch_dense_mxfp8_prefill_128x256(
    const uint8_t* xq,       // [M, K] E4M3 (16-byte aligned)
    const uint8_t* xs,       // [M, K/32] UE8M0
    const Mxfp8WeightV7& w,
    __nv_bfloat16* out,      // [M, N] BF16 (4-byte aligned)
    uint32_t M,
    cudaStream_t stream = nullptr);

// Fused 8192xK QKV-G repacked 128x256 3-stage GEMM: writes directly to 4 [M, 2048] outputs!
bool launch_dense_mxfp8_prefill_128x256_qkvg(
    const uint8_t* xq,
    const uint8_t* xs,
    const Mxfp8WeightV7& w,  // N must be 8192, K % 64 == 0
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    __nv_bfloat16* g_out,
    uint32_t M,
    cudaStream_t stream = nullptr);

// 128x128 3-stage cp.async XOR-swizzled MXFP8 Prefill GEMM (2 CTAs/SM, Z-order L2 raster)
// Supports ANY N % 8 == 0, K % 64 == 0.
bool launch_dense_mxfp8_prefill_128x128(
    const uint8_t* xq,
    const uint8_t* xs,
    const Mxfp8WeightV7& w,
    __nv_bfloat16* out,
    uint32_t M,
    cudaStream_t stream = nullptr);

// Auto-dispatched best v7 prefill GEMM (128x256 for N > 128 & M >= 256, 128x128 otherwise)
bool launch_dense_mxfp8_prefill_v7(
    const uint8_t* xq,
    const uint8_t* xs,
    const Mxfp8WeightV7& w,
    __nv_bfloat16* out,
    uint32_t M,
    cudaStream_t stream = nullptr);

// ============================================================================
// Multi-Segment Swizzled Repacked MXFP8 Prefill GEMM (up to 6 segments, 1 launch!)
// Keeps shared A-tiles (xq/xs) L2-pinned across all segments with 0-ULP bit-exact parity!
// ============================================================================
static constexpr uint32_t MXFP8_MULTI_MAX_SEGS = 6u;

struct Mxfp8RepackSeg {
    const uint8_t* w_l1  = nullptr;  // L1-tiled [N/8][K/64][8][64] E4M3
    const uint8_t* ws_rm = nullptr;  // Row-major [N][K/32] UE8M0
    uint2*         d_w   = nullptr;  // Output repacked w_v7 (N*K bytes, 16-byte aligned)
    uint16_t*      d_s   = nullptr;  // Output repacked ws_v7 (N*K/32 bytes, 16-byte aligned)
    uint32_t       N     = 0u;       // Segment output cols (N > 0, N % 8 == 0)
};

struct Mxfp8MultiSeg {
    const uint2*    d_w  = nullptr;  // Repacked w_v7
    const uint16_t* d_s  = nullptr;  // Repacked ws_v7
    __nv_bfloat16*  out  = nullptr;  // [M, N] BF16 output (4-byte aligned)
    uint32_t        N    = 0u;       // Segment output cols (N > 0, N % 8 == 0)
};

// Batched exact lossless GPU repack of 1..MXFP8_MULTI_MAX_SEGS matrices (same K % 64 == 0) in 1 launch
bool launch_repack_mxfp8_multi_v7(
    const Mxfp8RepackSeg* segs,
    uint32_t num_segs,
    uint32_t K,
    cudaStream_t stream = nullptr);

// Multi-segment swizzled 3-stage cp.async repacked MXFP8 GEMM (auto-dispatches 128x256 or 128x128)
// 0-ULP bit-exact vs standalone launch_dense_mxfp8_prefill_v7 for all M >= 1, N % 8 == 0, K % 64 == 0!
bool launch_dense_mxfp8_multi_v7(
    const uint8_t* xq, const uint8_t* xs, const Mxfp8MultiSeg* segs, uint32_t num_segs,
    uint32_t M, uint32_t K, cudaStream_t stream = nullptr);
#if KIMI_PREFILL_DOWN_OWNER_ROWS
// Use the common TP launch geometry while predicating accesses on the local M.
bool launch_dense_mxfp8_multi_v7(
    const uint8_t* xq, const uint8_t* xs, const Mxfp8MultiSeg* segs, uint32_t num_segs,
    uint32_t M, uint32_t K, cudaStream_t stream, uint32_t grid_rows);
#endif

// Zero-Duplicate L1-Direct 3-stage cp.async XOR-swizzled MXFP8 Prefill GEMM!
// Reads EXISTING L1-tiled w_l1[N/8][K/64][8][64] & row-major ws_rm[N][K/32] directly
// (ZERO extra weight RAM — 0 B duplication, 0-bitdiff parity vs repacked & baseline!).
// Uses 256x128 16-step coalesced-scale kernel for M >= 192 and 128x128 2-CTA/SM for M < 192.
// Constraints: N % 8 == 0, K % 64 == 0, xq/w_l1 16-byte aligned, out 4-byte aligned.
bool launch_dense_mxfp8_l1_direct_v7(
    const uint8_t* xq,       // [M, K] E4M3
    const uint8_t* xs,       // [M, K/32] UE8M0
    const uint8_t* w_l1,     // L1-tiled [N/8][K/64][8][64] E4M3
    const uint8_t* ws_rm,    // Row-major [N][K/32] UE8M0
    __nv_bfloat16* out,      // [M, N] BF16
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr);

// Fused 8192xK KDA QKV-G L1-Direct 256x128 GEMM: reads norm_fp8 ONCE and writes directly
// into 4 separate [M, 2048] outputs (q_out, k_out, v_out, g_out) with ZERO extra buffer!
bool launch_dense_mxfp8_l1_direct_qkvg_v7(
    const uint8_t* xq,       // [M, K] E4M3
    const uint8_t* xs,       // [M, K/32] UE8M0
    const uint8_t* w_qkvg,   // L1-tiled [8192/8][K/64][8][64] E4M3
    const uint8_t* s_qkvg,   // Row-major [8192][K/32] UE8M0
    __nv_bfloat16* q_out,    // [M, 2048]
    __nv_bfloat16* k_out,    // [M, 2048]
    __nv_bfloat16* v_out,    // [M, 2048]
    __nv_bfloat16* g_out,    // [M, 2048]
    uint32_t M, uint32_t K,
    cudaStream_t stream = nullptr);

}  // namespace kimi_v7
