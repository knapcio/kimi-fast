// kimi_z2b_hooks.cuh — Launch hooks for default-mode lossless Z2B-MXFP8 dense weights.
//
// At boot (pack_v6, no --turbo) the engine replaces selected MXFP8 dense tensors (lm_head, KDA qkvg, MLA input
// projections, o_proj, TP6 MoE up projection, layer-0 dense gate / up) with Z2B-MXFP8 blobs and releases the MXFP8
// slabs. Those tensors keep their original MXFP8 pointers as registry keys, so every call site keeps passing
// LoadedLayer pointers and the launchers pick the Z2B data:
//   * decode GEMV (launch_mxfp8_gemv_multi): Z2B segments run on the bit-exact Z2B GEMV, the rest on MXFP8,
//   * prefill / wide consumers of L1 tiles: an exact MXFP8 copy is decoded into a per-stream scratch first,
//   * decode L2 prefetch: retargeted to the Z2B panel records.
// Every result is bit-identical (0 ULP) to the MXFP8 path. Header-only atomics like the --turbo hook table:
// every entry is nullptr unless a Z2B engine owns the registry, so the standalone sub-library tests that
// compile prefill_v7 / kernels_dense_fp8.cu without the Z2B sources see a no-op and need no link dependency.
#pragma once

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

struct Z2bHooks {
    std::atomic<Z2bMaterializeFn> materialize{nullptr};
    std::atomic<Z2bSplitGemvFn>   split_gemv{nullptr};
    std::atomic<Z2bPrefetchFn>    prefetch{nullptr};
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

inline void z2b_l2_prefetch_target(const void*& p, uint32_t& bytes) {
    Z2bPrefetchFn fn = z2b_hooks().prefetch.load(std::memory_order_acquire);
    if (fn && p && bytes) fn(&p, &bytes);
}

}  // namespace kimi
