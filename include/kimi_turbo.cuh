// kimi_turbo.cuh — Opt-in `--turbo` W4A8 dense decode weights (MXFP4 E2M1 x MXFP8 E4M3 activations), plus the
// registry / hook layer shared with the W6A8 tiles of include/kimi_turbo_w6a8.cuh.
//
// Lossy and OFF by default. Which tensors become W4 and which W6 is the compile-time --turbo weight profile
// (KIMI_TURBO_PROFILE, see src/turbo_boot.h). With turbo off only the turbo_materialize_l1 /
// turbo_l2_prefetch_target wrappers run, and they forward to the default-mode Z2B hooks (kimi_z2b_hooks.cuh).
//
// Hardware path: Blackwell sm_121a
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
// A = the existing MXFP8 activations (E4M3 + UE8M0 / 32), unchanged.
// B = E2M1 weights + UE8M0 / 32. In registers each E2M1 value sits in bits [5:2] of an 8-bit container
//     (verified on GB10 silicon), so packed nibbles are expanded with 3 ALU ops per register.
//
// W4 tile layout (replaces the MXFP8 L1 tile W[N/8][K/64][8][64]):
//   W4[N/8][K/64][8 rows g][4 lanes t][8 bytes] = 256 B per 8x64 tile.
//   Lane (g, t) owns 8 bytes. Word b (b = 0, 1) holds 32-K block b of the tile. Byte i of a word holds
//     low nibble  = K index  b*32 + off(t) + i
//     high nibble = K index  b*32 + off(t) + 4 + i,       off(t) = 16*(t & 1) + 8*(t >> 1)
//   off(t) is the K permutation the MXFP8 L1 kernels already apply to activations, so one 8-byte load per
//   lane and tile gives both m16n8k32 B fragments of a K=64 step with no warp shuffle.
// Scales: UE8M0 S4[N][K/32] row-major, the same shape and layout as the MXFP8 scale tensor.
// Footprint: N*K/2 + N*K/32 bytes = 4.25 bits/weight (MXFP8: 8.25).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <atomic>
#include "kimi_fast.h"
#include "kimi_z2b_hooks.cuh"

// Unroll hint for the shared host/device helpers (host compilers would warn on a bare #pragma unroll).
#if defined(__CUDA_ARCH__)
#define KIMI_TURBO_UNROLL _Pragma("unroll")
#else
#define KIMI_TURBO_UNROLL
#endif

namespace kimi {

// ---------------------------------------------------------------------------------------------
// Bit-exact host/device helpers (shared by the boot quantizer kernel and the host test reference).
// All arithmetic is integer so host and device choose identical scales and codes.
// ---------------------------------------------------------------------------------------------

// E4M3 byte -> signed integer in units of 2^-9 (exact for every finite E4M3 value).
__host__ __device__ __forceinline__ int32_t turbo_e4m3_to_q9(uint8_t b) {
    const int32_t e = int32_t((b >> 3) & 15u);
    const int32_t m = int32_t(b & 7u);
    const int32_t mag = (e == 0) ? m : ((8 + m) << (e - 1));
    return (b & 0x80u) ? -mag : mag;
}

// False when the 32-element block holds an E4M3 NaN byte (0x7f / 0xff, which turbo_e4m3_to_q9 would read as
// +-480 and which would then set the scale of the other 31 values) or the reserved UE8M0 scale 0xff (NaN).
// The boot converter rejects such tensors instead of turning NaNs into finite weights.
__host__ __device__ __forceinline__ bool turbo_block32_valid(const uint32_t* q8, uint8_t s8) {
    bool ok = (s8 != 0xFFu);
    KIMI_TURBO_UNROLL
    for (int i = 0; i < 8; i++) {
        const uint32_t y = (q8[i] & 0x7F7F7F7Fu) ^ 0x7F7F7F7Fu;  // zero byte <=> |byte| == 0x7f
        ok = ok && (((y - 0x01010101u) & ~y & 0x80808080u) == 0u);
    }
    return ok;
}

// Twice the E2M1 magnitude for codes 0..7: {0, 0.5, 1, 1.5, 2, 3, 4, 6} * 2.
__host__ __device__ __forceinline__ int32_t turbo_e2m1_mag2(uint32_t code) {
    return (code < 4u) ? int32_t(code) : int32_t(4u + 2u * (code - 4u));
}

// Round-to-nearest-even E2M1 magnitude code of x * 2^-d, saturating at 6.0.
// x is in units of 2^-14 and -12 <= d <= 7 (callers guarantee it), so every threshold is an exact integer.
__host__ __device__ __forceinline__ uint32_t turbo_e2m1_code(int32_t x, int32_t d) {
    // Midpoints {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5} * 4 = {1, 3, 5, 7, 10, 14, 20}; ties go to the even code.
    const int32_t u = int32_t(1) << (d + 12);   // 0.25 * 2^d in units of 2^-14
    return uint32_t(x > 1 * u) + uint32_t(x >= 3 * u) + uint32_t(x > 5 * u) + uint32_t(x >= 7 * u) +
           uint32_t(x > 10 * u) + uint32_t(x >= 14 * u) + uint32_t(x > 20 * u);
}

// Re-quantizes one 32-element MXFP8 block (E4M3 bytes + UE8M0 scale) to MXFP4 (E2M1 codes + UE8M0 scale).
// The new exponent is chosen by exact minimum squared error among {e0 - 1, e0}, where e0 is the smallest
// exponent that needs no clipping. q8 = the 32 E4M3 bytes as 8 little-endian words; w4[t] receives the W4 tile
// word of lane t (t = 0..3) for this block (see the layout above). Returns the new UE8M0 scale.
__host__ __device__ inline uint8_t turbo_quant_block32(const uint32_t* q8, uint8_t s8, uint32_t* w4) {
    int32_t x[32];  // |value| in units of 2^-14 (max 448 * 2^14 < 2^23)
    int32_t amax = 0;
    KIMI_TURBO_UNROLL
    for (int i = 0; i < 32; i++) {
        const int32_t q = turbo_e4m3_to_q9(uint8_t(q8[i >> 2] >> (8 * (i & 3))));
        x[i] = (q < 0 ? -q : q) << 5;
        amax = (x[i] > amax) ? x[i] : amax;
    }
    w4[0] = w4[1] = w4[2] = w4[3] = 0u;
    if (amax == 0) return s8;
    // e0 = smallest d with amax <= 6 * 2^d; amax >= 2^-9 implies e0 >= -11, and amax <= 448 implies e0 <= 7.
    int32_t e0 = -11;
    while ((int64_t(24) << (e0 + 12)) < int64_t(amax)) e0++;
    int32_t best_d = e0;
    int64_t best_err = -1;
    for (int32_t d = e0 - 1; d <= e0; d++) {
        if (int32_t(s8) + d < 0 || int32_t(s8) + d > 254) continue;
        int64_t err = 0;
        KIMI_TURBO_UNROLL
        for (int i = 0; i < 32; i++) {
            const int64_t deq = int64_t(turbo_e2m1_mag2(turbo_e2m1_code(x[i], d))) << (d + 13);
            const int64_t diff = int64_t(x[i]) - deq;
            err += diff * diff;
        }
        if (best_err < 0 || err < best_err) { best_err = err; best_d = d; }
    }
    if (best_err < 0) {  // scale range clamp (never hit by real weights)
        best_d = (int32_t(s8) + e0 < 0) ? -int32_t(s8) : 254 - int32_t(s8);
        if (best_d < -12) best_d = -12;
    }
    KIMI_TURBO_UNROLL
    for (int i = 0; i < 32; i++) {
        const uint32_t neg  = (q8[i >> 2] >> (8 * (i & 3) + 7)) & 1u;
        const uint32_t code = turbo_e2m1_code(x[i], best_d) | ((neg && x[i] != 0) ? 8u : 0u);
        // K index i of the block -> lane t = bit4 | bit3 << 1, byte i & 3, high nibble for bit 2.
        const int t = ((i >> 4) & 1) | (((i >> 3) & 1) << 1);
        w4[t] |= code << (8 * (i & 3) + 4 * ((i >> 2) & 1));
    }
    return uint8_t(int32_t(s8) + best_d);
}

// E2M1 code (sign << 3 | magnitude) -> E4M3 byte with the same value (exact: every E2M1 value is an E4M3 value).
__host__ __device__ __forceinline__ uint8_t turbo_e2m1_to_e4m3(uint32_t code) {
    const uint32_t mag = code & 7u;
    const uint32_t e4 = (mag == 0u) ? 0x00u : (mag == 1u) ? 0x30u : (0x38u + ((mag - 2u) << 2));
    return uint8_t(e4 | ((code & 8u) ? 0x80u : 0u));
}

// Position of K index kk (0..63) of row g inside a 256-byte W4 tile.
__host__ __device__ __forceinline__ uint32_t turbo_w4_tile_byte(uint32_t g, uint32_t kk, uint32_t* hi_nibble) {
    const uint32_t blk = kk >> 5u;
    const uint32_t k32 = kk & 31u;
    const uint32_t t = ((k32 >> 4u) & 1u) | (((k32 >> 3u) & 1u) << 1u);
    const uint32_t j = k32 & 7u;
    *hi_nibble = j >> 2u;
    return g * 32u + t * 8u + blk * 4u + (j & 3u);
}

// ---------------------------------------------------------------------------------------------
// Hook table. Every entry is nullptr unless a --turbo engine owns the registry in this process, so non-turbo runs
// and the standalone sub-library tests (which compile kernels_dense_fp8.cu / prefill_v7 without the turbo
// sources) see a no-op and need no extra link dependency. The entries are atomics: they are installed by
// turbo_claim() and cleared by turbo_unregister_all() while other engines in the process may be launching.
// ---------------------------------------------------------------------------------------------
struct Fp8Seg;
struct RdmaQuarterHook;

// Storage format of a registered --turbo tensor. Both keep the MXFP8 L1 row-group order and the MXFP8
// UE8M0 [N][K/32] scale layout, so a key at row offset r0 (r0 % 8 == 0) maps to r0 * row_bytes in the tiles.
enum class TurboFmt : uint32_t {
    kW4 = 4u,  // W4 tiles, 256 B per 8 x 64 tile (K / 2 bytes per row), include/kimi_turbo.cuh
    kW6 = 6u,  // W6 tiles, 384 B per 8 x 64 tile (3 K / 4 bytes per row), include/kimi_turbo_w6a8.cuh
};
inline uint64_t turbo_fmt_row_bytes(TurboFmt f, uint32_t K) {
    return (f == TurboFmt::kW6) ? (uint64_t(K) >> 2u) * 3u : (uint64_t(K) >> 1u);
}
// turbo_resolve results: 0 = regular MXFP8 pointer, -1 = misaligned key, otherwise the key's format.
constexpr int kTurboKeyW4 = 1;
constexpr int kTurboKeyW6 = 2;

// prefill_v7 L1 consumers: rewrites turbo keys w[i], s[i] (rows[i] rows, shared K) to a temporary exact MXFP8
// L1 copy in the per-stream expansion scratch. Returns false on any error (misaligned key, scratch allocation
// failure, or expansion requested while `stream` is capturing); the CUDA error, if any, is left set for the caller.
//
// Scratch contract: one scratch per stream, reused by every expansion on that stream. Expansion and the
// consuming kernel must be enqueued back to back on `stream` by one host thread (the engine API is not
// re-entrant), and expansion is never recorded into a CUDA graph, so no graph can keep a scratch pointer.
using TurboMaterializeFn = bool (*)(const uint8_t** w, const uint8_t** s, const uint32_t* rows,
                                    uint32_t count, uint32_t K, cudaStream_t stream);
// Returns kTurboKeyW4 / kTurboKeyW6 and the tile + scale pointers for a turbo key, 0 for a regular MXFP8 pointer,
// -1 for a misaligned key.
using TurboResolveFn = int (*)(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K,
                               const uint8_t** w4, const uint8_t** s4);

// Result of the decode GEMV split hook.
enum class TurboSplit : int {
    kNotTurbo = 0,   // no segment is a turbo key: the caller launches its MXFP8 path unchanged
    kLaunched = 1,   // every segment (W4 and MXFP8) was launched
    kFailed   = -1,  // a turbo segment could not be launched; the error is latched (latch_launch_error)
};
// Decode GEMV split: launches W4 segments on the W4A8 kernel (17..64 explicit rows as 16-row tiles), W6 segments
// on the W6A8 kernel (17..64 explicit rows in one weight pass) and the rest on the MXFP8 kernel. Every launch is
// checked; the first failure is latched (latch_launch_error) and reported as kFailed.
using TurboSplitGemvFn = TurboSplit (*)(const uint8_t* xq, const uint8_t* xs, const Fp8Seg* segs,
                                        uint32_t num_segs, uint32_t K, const KimiStepState* d_state,
                                        uint32_t explicit_m, const RdmaQuarterHook* rdma, cudaStream_t stream);
// L2 prefetch target: rewrites (*p, *bytes) to the W4 / W6 tiles of a converted tensor when *p is a turbo key.
using TurboPrefetchFn = void (*)(const void** p, uint32_t* bytes);
using TurboLatchErrFn = void (*)(cudaError_t err);

// Prefill GEMM of M rows straight from W4 / W6 keys (all of one format), rebuilding the exact MXFP8 L1 tiles in SMEM
// (kimi_l1_gemm_fused.cuh): bit-identical with the MXFP8 GEMM on the expanded weights. kNotTurbo (nothing launched)
// when M >= 256, xs is not 2 B aligned (the caller's expansion path runs), a target is not a turbo key, or the
// targets mix W4 and W6; kFailed (error latched) on a misaligned key or a failed launch. Never uses the expansion scratch, so it may be graph-captured.
using TurboPrefillGemmFn = TurboSplit (*)(const uint8_t* xq, const uint8_t* xs, const L1GemmTarget* t,
                                          uint32_t count, uint32_t M, uint32_t K, cudaStream_t stream);
// Expands the turbo key (w, s) of `rows` rows straight into the prefill_v7 repacked layout (d_w, d_s, 16 B aligned).
// 1 when launched, 0 for a regular MXFP8 pointer, -1 (error latched) on a misaligned key or destination or a failed
// launch.
using TurboRepackV7Fn = int (*)(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K, uint2* d_w,
                                uint16_t* d_s, cudaStream_t stream);

struct TurboHooks {
    std::atomic<TurboMaterializeFn> materialize{nullptr};
    std::atomic<TurboResolveFn>     resolve{nullptr};
    std::atomic<TurboSplitGemvFn>   split_gemv{nullptr};
    std::atomic<TurboPrefetchFn>    prefetch{nullptr};
    std::atomic<TurboLatchErrFn>    latch_error{nullptr};
    std::atomic<TurboPrefillGemmFn> prefill_gemm{nullptr};
    std::atomic<TurboRepackV7Fn>    repack_v7{nullptr};
};

inline TurboHooks& turbo_hooks() {
    static TurboHooks h;
    return h;
}

// Also resolves default-mode Z2B keys (kimi_z2b_hooks.cuh). Turbo and Z2B keys are disjoint, and a pointer
// already rewritten to a scratch copy is neither, so the order of the two hooks does not matter.
inline bool turbo_materialize_l1(const uint8_t** w, const uint8_t** s, const uint32_t* rows,
                                 uint32_t count, uint32_t K, cudaStream_t stream) {
    TurboMaterializeFn fn = turbo_hooks().materialize.load(std::memory_order_acquire);
    if (fn && !fn(w, s, rows, count, K, stream)) return false;
    return z2b_materialize_l1(w, s, rows, count, K, stream);
}

inline TurboSplit turbo_prefill_gemm(const uint8_t* xq, const uint8_t* xs, const L1GemmTarget* t, uint32_t count,
                                     uint32_t M, uint32_t K, cudaStream_t stream) {
    TurboPrefillGemmFn fn = turbo_hooks().prefill_gemm.load(std::memory_order_acquire);
    return fn ? fn(xq, xs, t, count, M, K, stream) : TurboSplit::kNotTurbo;
}

// Prefill GEMM (M < 256) straight from compressed weights: --turbo W4 / W6 keys, else default-mode Z2B keys (the
// two are disjoint). 1 = launched, 0 = not compressed weights (the caller's path runs unchanged), -1 = failed.
inline int fused_prefill_gemm(const uint8_t* xq, const uint8_t* xs, const L1GemmTarget* t, uint32_t count,
                              uint32_t M, uint32_t K, cudaStream_t stream) {
    const TurboSplit r = turbo_prefill_gemm(xq, xs, t, count, M, K, stream);
    if (r != TurboSplit::kNotTurbo) return (r == TurboSplit::kLaunched) ? 1 : -1;
    const Z2bSplit z = z2b_prefill_gemm(xq, xs, t, count, M, K, stream);
    return (z == Z2bSplit::kNotZ2b) ? 0 : ((z == Z2bSplit::kLaunched) ? 1 : -1);
}

// prefill_v7 repack straight from compressed weights (--turbo W4 / W6, else default-mode Z2B): 1 = launched,
// 0 = regular MXFP8 pointer, -1 = failed.
inline int fused_repack_v7(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K, uint2* d_w, uint16_t* d_s,
                           cudaStream_t stream) {
    TurboRepackV7Fn fn = turbo_hooks().repack_v7.load(std::memory_order_acquire);
    if (fn) {
        const int r = fn(w, s, rows, K, d_w, d_s, stream);
        if (r != 0) return r;
    }
    return z2b_repack_v7(w, s, rows, K, d_w, d_s, stream);
}

// Decode L2 weight prefetch: with --turbo (or a default-mode Z2B tensor) the MXFP8 key range of a converted
// tensor is a read-only zero page, so the prefetch is pointed at its W4 tiles (1/2 of the bytes), W6 tiles (3/4)
// or Z2B panel records instead. No-op otherwise.
inline void turbo_l2_prefetch_target(const void*& p, uint32_t& bytes) {
    TurboPrefetchFn fn = turbo_hooks().prefetch.load(std::memory_order_acquire);
    if (fn && p && bytes) fn(&p, &bytes);
    z2b_l2_prefetch_target(p, bytes);
}

// ---------------------------------------------------------------------------------------------
// libkimi_fast entry points (defined in src/kernels_turbo_w4a8.cu).
// ---------------------------------------------------------------------------------------------
struct W4Seg {
    const uint8_t* w4;     // W4 tiles [N/8][K/64][256 B]
    const uint8_t* s4;     // UE8M0 [N][K/32]
    __nv_bfloat16* out;    // [M, N]
    uint32_t N;
};

// True while a --turbo engine owns the registry in this process.
bool turbo_active();

// Resolves an MXFP8 L1 (w, s) pair that may point anywhere inside a registered tensor (row offsets that are
// multiples of 8). Returns kTurboKeyW4 / kTurboKeyW6 and fills the tile / scale pointers (tw, ts) of that format
// for a turbo key, 0 for a regular MXFP8 pointer, -1 on a key that does not line up (wrong row offset, scale
// mismatch, or rows overflow).
int turbo_resolve(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K,
                  const uint8_t** tw, const uint8_t** ts);

// Boot quantizer: MXFP8 L1 tiles + UE8M0 scales -> W4 tiles + UE8M0 scales (bit-exact with
// turbo_quant_block32). N % 8 == 0, K % 64 == 0. When d_bad is non-null, any 32-element block with an E4M3 NaN
// byte (0x7f / 0xff) or the reserved UE8M0 scale 0xff sets *d_bad to 1 (callers reject the tensor).
bool launch_turbo_quant_l1_to_w4(const uint8_t* w8, const uint8_t* s8, uint8_t* w4, uint8_t* s4,
                                 uint32_t N, uint32_t K, cudaStream_t stream, uint32_t* d_bad = nullptr);

// Exact expansion: W4 tiles -> MXFP8 L1 tiles (the scales are reused unchanged).
bool launch_turbo_expand_w4_to_l1(const uint8_t* w4, uint8_t* w8, uint32_t N, uint32_t K, cudaStream_t stream);

// W4A8 decode GEMV, M = 1..16 (reads active_rows from d_state when non-null), up to 8 segments per launch.
// cfg < 0 selects the tuned configuration; cfg >= 0 forces one entry of the internal table (test/bench only).
bool launch_w4a8_gemv_multi(const uint8_t* xq, const uint8_t* xs, const W4Seg* segs, uint32_t num_segs,
                            uint32_t K, const KimiStepState* d_state, uint32_t explicit_m,
                            cudaStream_t stream, int cfg = -1);
int  turbo_w4a8_gemv_num_cfgs();
const char* turbo_w4a8_gemv_cfg_name(int cfg);

// W4A8 prefill/wide GEMM (any M) on W4 tiles; defined in src/kernels_dense_fp8.cu next to the MXFP8 GEMM.
// launch_mxfp8_prefill_gemm forwards registered turbo keys here.
bool launch_w4a8_prefill_gemm(const uint8_t* xq, const uint8_t* xs, const uint8_t* w4, const uint8_t* s4,
                              __nv_bfloat16* out, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream);

// Registry ownership. The registry, hooks and expansion scratch are process-wide, so exactly one --turbo engine
// (the owner token, e.g. its TurboBootState) may hold them at a time:
//   turbo_claim(owner)          installs the hooks; false if a different owner already holds the registry.
//   turbo_register(owner, ...)  adds one converted tensor (W4 or W6 tiles, 16-byte aligned); false unless
//                               `owner` holds the registry.
//   turbo_reserve_scratch(owner, stream, bytes)  pre-allocates the expansion scratch of `stream`.
//   turbo_unregister_all(owner) clears the hooks, entries and scratch; a no-op for any other token, so a
//                               rejected or failed second engine never tears down the live one.
bool turbo_claim(const void* owner);
bool turbo_register(const void* owner, const uint8_t* key_w, const uint8_t* key_s, const uint8_t* tiles,
                    const uint8_t* scales, uint32_t N, uint32_t K, TurboFmt fmt = TurboFmt::kW4);
bool turbo_reserve_scratch(const void* owner, cudaStream_t stream, size_t bytes);
void turbo_unregister_all(const void* owner);

}  // namespace kimi
