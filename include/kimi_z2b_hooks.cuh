// kimi_z2b_hooks.cuh — Launch hooks for default-mode lossless Z2B-MXFP8 dense weights.
//
// At boot (pack_v6, no --turbo) the engine replaces selected MXFP8 dense tensors (lm_head, KDA qkvg, MLA input
// projections, o_proj, TP6 MoE up projection, layer-0 dense gate / up) with Z2B-MXFP8 blobs and releases the MXFP8
// slabs. Those tensors keep their original MXFP8 pointers as registry keys, so every call site keeps passing
// LoadedLayer pointers and the launchers pick the Z2B data:
//   * decode GEMV (launch_mxfp8_gemv_multi): Z2B segments run on the bit-exact Z2B GEMV, the rest on MXFP8,
//   * prefill GEMMs below 256 rows (launch_mxfp8_prefill_gemm, prefill_v7 L1-direct): a GEMM that decodes the
//     Z2B panels into its SMEM B tiles, with no MXFP8 copy in DRAM,
//   * prefill_v7 repack (launch_repack_mxfp8_v7 / _multi_v7): Z2B decoded straight into the repacked layout,
//   * other prefill / wide consumers of L1 tiles: an exact MXFP8 copy is decoded into a per-stream scratch first,
//   * decode L2 prefetch: retargeted to the Z2B panel records.
// Every result is bit-identical (0 ULP) to the MXFP8 path. Header-only atomics like the --turbo hook table:
// every entry is nullptr unless a Z2B engine owns the registry, so the standalone sub-library tests that
// compile prefill_v7 / kernels_dense_fp8.cu without the Z2B sources see a no-op and need no link dependency.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <atomic>

#include "kimi_fast.h"

namespace kimi {

struct Fp8Seg;
struct RdmaQuarterHook;

// Rewrites Z2B keys w[i], s[i] (rows[i] rows, shared K) to an exact MXFP8 L1 copy (tiles and UE8M0 scales) in
// the per-stream scratch. Returns false on any error (misaligned key, scratch allocation failure, or decoding
// requested while `stream` is capturing). Same scratch contract as TurboMaterializeFn: the decode and its
// consumer are enqueued back to back on `stream` by one host thread and never recorded into a CUDA graph.
using Z2bMaterializeFn = bool (*)(const uint8_t** w, const uint8_t** s, const uint32_t* rows,
                                  uint32_t count, uint32_t K, cudaStream_t stream);

enum class Z2bSplit : int {
    kNotZ2b   = 0,   // no segment is a Z2B key: the caller launches its MXFP8 path unchanged
    kLaunched = 1,   // every segment (Z2B and MXFP8) was launched
    kFailed   = -1,  // a Z2B segment could not be launched; the error is latched (latch_launch_error)
};
using Z2bSplitGemvFn = Z2bSplit (*)(const uint8_t* xq, const uint8_t* xs, const Fp8Seg* segs, uint32_t num_segs,
                                    uint32_t K, const KimiStepState* d_state, uint32_t explicit_m,
                                    const RdmaQuarterHook* rdma, cudaStream_t stream);
// Rewrites (*p, *bytes) to the Z2B panel records of a registered tensor when *p is a Z2B key.
using Z2bPrefetchFn = void (*)(const void** p, uint32_t* bytes);

// One output of a fused prefill GEMM over compressed weights (Z2B here, W4 / W6 in kimi_turbo.cuh): key rows (w, s)
// of `rows` rows, written to out[m * ld + n].
struct L1GemmTarget {
    const uint8_t* w;
    const uint8_t* s;
    __nv_bfloat16* out;
    uint32_t       rows;
    uint32_t       ld;
};
// Prefill GEMM of M rows (shared K) straight from Z2B weights, bit-identical with the MXFP8 prefill GEMMs. Returns
// kNotZ2b (nothing launched) when M >= 256, when xs is not 2 B aligned (the caller's scratch-decode path runs) or
// when any target is not a Z2B key, kFailed on a misaligned key or a failed launch (error latched,
// latch_launch_error), kLaunched otherwise. Never uses the decode scratch, so it may be graph-captured.
using Z2bPrefillGemmFn = Z2bSplit (*)(const uint8_t* xq, const uint8_t* xs, const L1GemmTarget* t, uint32_t count,
                                      uint32_t M, uint32_t K, cudaStream_t stream);
// Decodes the Z2B key (w, s) of `rows` rows straight into the prefill_v7 repacked layout (d_w, d_s, 16 B aligned).
// Returns 1 when launched, 0 for a regular MXFP8 pointer (nothing launched), -1 on a misaligned key or destination
// or a failed launch (error latched, latch_launch_error).
using Z2bRepackV7Fn = int (*)(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K, uint2* d_w,
                              uint16_t* d_s, cudaStream_t stream);

struct Z2bHooks {
    std::atomic<Z2bMaterializeFn> materialize{nullptr};
    std::atomic<Z2bSplitGemvFn>   split_gemv{nullptr};
    std::atomic<Z2bPrefetchFn>    prefetch{nullptr};
    std::atomic<Z2bPrefillGemmFn> prefill_gemm{nullptr};
    std::atomic<Z2bRepackV7Fn>    repack_v7{nullptr};
};

inline Z2bHooks& z2b_hooks() {
    static Z2bHooks h;
    return h;
}

inline bool z2b_materialize_l1(const uint8_t** w, const uint8_t** s, const uint32_t* rows,
                               uint32_t count, uint32_t K, cudaStream_t stream) {
    Z2bMaterializeFn fn = z2b_hooks().materialize.load(std::memory_order_acquire);
    return fn ? fn(w, s, rows, count, K, stream) : true;
}

inline Z2bSplit z2b_prefill_gemm(const uint8_t* xq, const uint8_t* xs, const L1GemmTarget* t, uint32_t count,
                                 uint32_t M, uint32_t K, cudaStream_t stream) {
    Z2bPrefillGemmFn fn = z2b_hooks().prefill_gemm.load(std::memory_order_acquire);
    return fn ? fn(xq, xs, t, count, M, K, stream) : Z2bSplit::kNotZ2b;
}

inline int z2b_repack_v7(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K, uint2* d_w, uint16_t* d_s,
                         cudaStream_t stream) {
    Z2bRepackV7Fn fn = z2b_hooks().repack_v7.load(std::memory_order_acquire);
    return fn ? fn(w, s, rows, K, d_w, d_s, stream) : 0;
}

inline void z2b_l2_prefetch_target(const void*& p, uint32_t& bytes) {
    Z2bPrefetchFn fn = z2b_hooks().prefetch.load(std::memory_order_acquire);
    if (fn && p && bytes) fn(&p, &bytes);
}

}  // namespace kimi
