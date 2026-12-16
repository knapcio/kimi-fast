// kimi_ptx.cuh — Verified Blackwell sm_121a PTX primitives for libkimi_fast.so
// Blackwell sm_121a math and Trellis codebook primitives for Kimi-K3.1-Pro exlr8-k1p5.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <utility>

namespace kimi {

// ============================================================================
// Trellis Codebook Constants (BOOK_PMUL1X_F16 exlr8-trellis-v4 specification)
// ============================================================================
static constexpr uint32_t PMUL1X_1    = 0x13755EC1u;
static constexpr uint32_t PMUL1X_2    = 0xF8D9B559u;
static constexpr float    INV_SQRT128 = 0.08838834764831844f;
static constexpr float    MUL1_SCALE  = 1774.0f / 262144.0f;

// ============================================================================
// Streaming / L2 Cache Policy & PDL Primitives (sm_121a)
// ============================================================================
__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_evict_v4(const void* p, uint64_t pol) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
#else
    v = *reinterpret_cast<const uint4*>(p);
#endif
    return v;
}

__device__ __forceinline__ uint4 ld_stream_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void l2_prefetch_256b(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(p));
#else
    (void)p;
#endif
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem))), "l"(gmem)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

template <typename... ExpTypes, typename... ActTypes>
inline cudaError_t launch_pdl(
    dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
    void (*kernel)(ExpTypes...), ActTypes&&... args)
{
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1u;
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<ActTypes>(args)...);
}

// Launch with PDL only when enabled (graphed small-M decode M <= 16); wide/prefill launches use
// plain <<<>>> so eager wide batches (B=17..64) and prefill avoid PDL serialization / launch overhead.
template <typename... ExpTypes, typename... ActTypes>
inline cudaError_t launch_pdl_if(
    bool enable_pdl, dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
    void (*kernel)(ExpTypes...), ActTypes&&... args)
{
    if (enable_pdl) {
        return launch_pdl(grid, block, smem, stream, kernel, std::forward<ActTypes>(args)...);
    }
    kernel<<<grid, block, smem, stream>>>(std::forward<ActTypes>(args)...);
    return cudaPeekAtLastError();
}

__device__ __forceinline__ void fence_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

// ============================================================================
// Warp Reductions (using sm_121a redux.sync where applicable)
// ============================================================================
__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_max_u32_redux(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(out) : "r"(v));
    return out;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
#endif
}

// ============================================================================
// Exact Conversion & Packing Helpers
// ============================================================================
__device__ __forceinline__ uint32_t f32x2_to_f16x2(float lo, float hi) {
    uint32_t packed;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
    return packed;
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float lo, float hi) {
    __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ float f16_to_f32(__half v) {
    return __half2float(v);
}

__device__ __forceinline__ uint32_t shf_l(uint32_t lo, uint32_t hi, uint32_t shift) {
    uint32_t out;
    asm("shf.l.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(shift));
    return out;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

// ============================================================================
// Exact Blackwell Tensor Core MMAs
// ============================================================================

// FP16 m16n8k16 MMA (for exact BOOK_PMUL1X_F16 trellis decode — lossless [-510,+510])
__device__ __forceinline__ void mma_m16n8k16_f16(float acc[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// BF16 m16n8k16 MMA
__device__ __forceinline__ void mma_m16n8k16_bf16(float acc[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Blackwell sm_121a MXFP8 block-scaled m16n8k32 MMA (E4M3 x E4M3 with UE8M0 scales)
__device__ __forceinline__ void mma_mxfp8_m16n8k32(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(uint16_t(0)), "h"(uint16_t(0)),
          "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
}

// E4M3 activations (A) x E2M1 weights (B) with UE8M0 block-32 scales (opt-in --turbo W4A8 path).
// B registers hold one E2M1 value per byte in bits [5:2] (verified on GB10 silicon).
__device__ __forceinline__ void mma_a8w4_m16n8k32(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(uint16_t(0)), "h"(uint16_t(0)),
          "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
}

// Expands one packed W4 word (8 E2M1 nibbles, see include/kimi_turbo.cuh) into the two m16n8k32 B registers.
__device__ __forceinline__ void w4_word_to_b(uint32_t q, uint32_t& b0, uint32_t& b1) {
    b0 = (q & 0x0F0F0F0Fu) << 2u;
    b1 = (q >> 2u) & 0x3C3C3C3Cu;
}

// ============================================================================
// Exact BOOK_PMUL1X_F16 Trellis Decode & Register-Only WHT128 (exlr8-trellis-v4)
// ============================================================================
__device__ __forceinline__ uint32_t decode_pmul1x_f16_int_f16x2(uint32_t w) {
    uint32_t x1 = w * PMUL1X_1;
    uint32_t x2 = w * PMUL1X_2;
    uint32_t b0 = prmt(x1, x2, 0x7610u);
    uint32_t b1 = prmt(x1, x2, 0x5432u);
    uint32_t s0, s1, out;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s0) : "r"(b0), "r"(0x01010101u), "r"(0x6400u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s1) : "r"(b1), "r"(0x01010101u), "r"(0x6400u));
    uint32_t sums = prmt(s0, s1, 0x5410u);
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(sums), "r"(0x65FE65FEu));
    return out;
}

struct WordMap {
    uint32_t i0, i1, sh;
};

template <uint32_t K2>
__device__ __forceinline__ WordMap map_word_pair(uint32_t lane) {
    constexpr uint32_t ring = 128u * K2;
    constexpr uint32_t words = 4u * K2;
    uint32_t b0 = (K2 * (4u * lane + 1u) + ring - 20u) % ring;
    uint32_t i0 = b0 >> 5u;
    return {i0, (i0 + 1u) % words, b0 & 31u};
}

__device__ __forceinline__ uint32_t word_at_12(uint32_t hi, uint32_t lo, uint32_t n) {
    if (n <= 12u) return (hi >> (12u - n)) & 0xFFFFFu;
    return shf_l(lo, hi, n) >> 12u;
}

// Register-direct decode of a 16x16 tile from staged SMEM `tw` (4*K2 words) into m16n8k16 A-frag
template <uint32_t K2>
__device__ __forceinline__ void decode_tile_pmul1x_f16(const uint32_t* tw, const WordMap& wm, uint32_t frag[4]) {
    uint32_t a = tw[wm.i0];
    uint32_t b = tw[wm.i1];
    uint32_t hi = shf_l(b, a, wm.sh);
    uint32_t lo = b << wm.sh;
    frag[0] = decode_pmul1x_f16_int_f16x2(word_at_12(hi, lo, 0u));
    frag[2] = decode_pmul1x_f16_int_f16x2(word_at_12(hi, lo, K2));
    frag[1] = decode_pmul1x_f16_int_f16x2(word_at_12(hi, lo, 2u * K2));
    frag[3] = decode_pmul1x_f16_int_f16x2(word_at_12(hi, lo, 3u * K2));
}

// Register-only 128-point Walsh-Hadamard transform over one warp (4 floats/lane)
__device__ __forceinline__ void wht128(float v[4], float scale) {
    uint32_t lane = threadIdx.x & 31u;
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (uint32_t mask = 1u; mask < 32u; mask <<= 1u) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; i++) {
            v[i] = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask) + sign * v[i];
        }
    }
#pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) v[i] *= scale;
}

// Flip v[j] by the per-column sign bit of a 112-word MoeV7SignMeta mask for 128-column block `blk`
// (lane l = columns 4l..4l+3). Exact (sign-bit XOR only).
__device__ __forceinline__ void apply_sign_mask128(float v[4], const uint32_t* __restrict__ sign_mask, uint32_t blk) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sb   = (sign_mask[(blk << 2u) + (lane >> 3u)] >> ((lane & 7u) << 2u)) & 0xFu;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; j++) v[j] = __uint_as_float(__float_as_uint(v[j]) ^ (((sb >> j) & 1u) << 31u));
}

// Post-WHT finalize of one 128-column block: v <- signs.out * WHT128(v) / sqrt(128). Whole warp converged.
__device__ __forceinline__ void postwht_signs128(float v[4], const uint32_t* __restrict__ sign_mask, uint32_t blk) {
    wht128(v, INV_SQRT128);
    apply_sign_mask128(v, sign_mask, blk);
}

// Q14.17 MoE Down accumulator -> FP32 for one 128-column output block `ob` (one warp, lane l = columns 4l..4l+3).
// sign_mask == nullptr: plain int -> float * 2^-17 (baseline Down fallback). Otherwise WHT128 * 1/sqrt(128) and the
// per-column output sign flip; an all-zero block stays +0.0f. Every MoE Down finalizer calls this one function, so
// in-place, staging and test paths are bit-identical. The whole warp must be converged.
__device__ __forceinline__ float4 finalize_down_q14(int4 q, const uint32_t* __restrict__ sign_mask, uint32_t ob) {
    constexpr float kInvQ14_17 = 1.0f / 131072.0f;  // 2^-17, exact
    float v[4] = {__int2float_rn(q.x) * kInvQ14_17, __int2float_rn(q.y) * kInvQ14_17,
                  __int2float_rn(q.z) * kInvQ14_17, __int2float_rn(q.w) * kInvQ14_17};
    if (sign_mask != nullptr) {
        if (__all_sync(0xFFFFFFFFu, (q.x | q.y | q.z | q.w) == 0)) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        postwht_signs128(v, sign_mask, ob);
    }
    return make_float4(v[0], v[1], v[2], v[3]);
}

// ============================================================================
// Decode MoE Down accumulated in Q14.17 (build switch KIMI_MOE_DOWN_Q1417, default 0)
// ============================================================================
// The decode Down kernel adds every pick's output straight into per-row integer accumulators instead of writing
// one FP32 partial per (row, top-k slot); the consumer (top-16 reduce or the routed c_ms fold) converts each row
// once. The accumulators live in the first three slots of each row of the [rows, 16, 3584] FP32 partials slab,
// so the slab, its row stride and every caller's row offsets stay as they are; slots 3..15 are never touched.
//   words [0, 3584)        Q14.17 lane: round(v * 2^17) of every addend with |v| <= 1023 (the prefill v7 Down
//                          scatter's addend and rounding; 16 such addends cannot overflow int32)
//   words [3584, 7168)     escape lane: round(v * 2^3) of every finite addend with |v| > 1023, clamped to
//                          +/-(2^27 - 8) so 16 addends cannot overflow either
//   words [7168, 7196)     one flag word per 128-column block: bit 0 escape lane used, bit 1 non-finite addend
// Integer addition is associative, so a row's sum does not depend on the CTA schedule, the launch split or the
// other rows of the step. The words of [0, MOE_DEC_Q_CLEAR_WORDS) must be zero before the Down launch (the FC1
// launch clears them).
#ifndef KIMI_MOE_DOWN_Q1417
#define KIMI_MOE_DOWN_Q1417 0
#endif
#if KIMI_MOE_DOWN_Q1417
static constexpr uint32_t MOE_DEC_Q_ROW_WORDS   = 16u * 3584u;     // row stride of the partials slab
static constexpr uint32_t MOE_DEC_Q_ESC_OFF     = 3584u;
static constexpr uint32_t MOE_DEC_Q_FLAG_OFF    = 2u * 3584u;
static constexpr uint32_t MOE_DEC_Q_CLEAR_WORDS = 2u * 3584u + 32u;  // both lanes and the flags, whole int4s
static constexpr float    MOE_DEC_Q_FINE_MAX    = 1023.0f;
static constexpr float    MOE_DEC_Q_ESC_QMAX    = 134217720.0f;    // 2^27 - 8, exact in FP32

__device__ __forceinline__ void red_add_s32_global(int32_t* p, int32_t v) {
    asm volatile("red.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// One warp adds four addends per lane to row accumulator `row_q` at columns col0 + i * step (i = 0..3), all inside
// the 128-column block `blk`. The whole warp must be converged.
__device__ __forceinline__ void moe_dec_q1417_add(int32_t* __restrict__ row_q, uint32_t blk, uint32_t col0,
                                                  uint32_t step, const float v[4]) {
    bool esc = false, bad = false;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
        const uint32_t col = col0 + i * step;
        if (fabsf(v[i]) <= MOE_DEC_Q_FINE_MAX) {
            red_add_s32_global(row_q + col, __float2int_rn(v[i] * 131072.0f));
        } else if (isfinite(v[i])) {
            const float s = fminf(fmaxf(v[i] * 8.0f, -MOE_DEC_Q_ESC_QMAX), MOE_DEC_Q_ESC_QMAX);
            red_add_s32_global(row_q + MOE_DEC_Q_ESC_OFF + col, __float2int_rn(s));
            esc = true;
        } else {
            bad = true;
        }
    }
    const uint32_t f = (__any_sync(0xFFFFFFFFu, esc) ? 1u : 0u) | (__any_sync(0xFFFFFFFFu, bad) ? 2u : 0u);
    if (f != 0u && (threadIdx.x & 31u) == 0u) {
        atomicOr(reinterpret_cast<unsigned int*>(row_q + MOE_DEC_Q_FLAG_OFF + blk), f);
    }
}

// Finalized FP32 values of columns 4l..4l+3 (lane l) of 128-column block `blk` of one row (`row_base` = the row's
// start in the partials slab). Without escapes this is finalize_down_q14, the prefill finalizer: int -> float *
// 2^-17, then with sign_mask the Post-WHT signs.out * WHT128 (an all-zero block stays +0.0f). An escaped block adds
// the escape lane * 2^-3 to each column first; a block with a non-finite addend becomes NaN. Whole warp converged.
__device__ __forceinline__ float4 moe_dec_q1417_fold(const float* __restrict__ row_base, uint32_t blk,
                                                     const uint32_t* __restrict__ sign_mask) {
    const int32_t* q   = reinterpret_cast<const int32_t*>(row_base);
    const uint32_t c4  = (blk << 5u) + (threadIdx.x & 31u);
    const uint32_t fl  = reinterpret_cast<const uint32_t*>(q + MOE_DEC_Q_FLAG_OFF)[blk];
    const int4     qf  = reinterpret_cast<const int4*>(q)[c4];
    if (fl == 0u) return finalize_down_q14(qf, sign_mask, blk);
    const int4 qe = reinterpret_cast<const int4*>(q + MOE_DEC_Q_ESC_OFF)[c4];
    constexpr float kInvQ14_17 = 1.0f / 131072.0f;
    float v[4] = {__int2float_rn(qf.x) * kInvQ14_17 + __int2float_rn(qe.x) * 0.125f,
                  __int2float_rn(qf.y) * kInvQ14_17 + __int2float_rn(qe.y) * 0.125f,
                  __int2float_rn(qf.z) * kInvQ14_17 + __int2float_rn(qe.z) * 0.125f,
                  __int2float_rn(qf.w) * kInvQ14_17 + __int2float_rn(qe.w) * 0.125f};
    if ((fl & 2u) != 0u) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; i++) v[i] = __int_as_float(0x7FC00000);
    }
    if (sign_mask != nullptr) postwht_signs128(v, sign_mask, blk);
    return make_float4(v[0], v[1], v[2], v[3]);
}
#endif  // KIMI_MOE_DOWN_Q1417

// Drop one 128 B global line from L2 without writeback (PTX discard.global.L2, sm_80+). The line's contents
// become indeterminate, so call it only on dead scratch whose next access is a full overwrite.
__device__ __forceinline__ void discard_l2_line(const void* line_128b_aligned) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(line_128b_aligned) : "memory");
#else
    (void)line_128b_aligned;
#endif
}

// Exact Kimi-K3.1-Pro SiTU join (beta=4.0, lin_beta=25.0)
__device__ __forceinline__ float situ_join_f32(float gate, float up, float beta, float lin_beta) {
    float half = (beta * tanhf(gate * (1.0f / beta))) * 0.5f;
    float g = half + half * tanhf(0.5f * gate);
    float u = (lin_beta > 0.0f) ? (lin_beta * tanhf(up * (1.0f / lin_beta))) : up;
    return g * u;
}

// Exact activation quantisation to MXFP8 (per-32 block, UE8M0 power-of-2 scale)
__device__ __forceinline__ uint32_t act_scale_ue8m0(float amax) {
    float v = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t b = __float_as_uint(v);
    return ((b >> 23) & 0xFFu) + ((b & 0x7FFFFFu) != 0u);
}

__device__ __forceinline__ uint8_t quant_e4m3_byte(float x, uint32_t e) {
    float inv = __uint_as_float((254u - e) << 23);
    float q = fminf(fmaxf(x * inv, -448.0f), 448.0f);
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
}

// Store 4-element warp row into m16n8k16 B-fragment SMEM table (8 rows x 128 cols)
__device__ __forceinline__ void store_bfrag(uint32_t* tab, uint32_t row, uint32_t lane, const float v[4]) {
    uint32_t ks = lane >> 2u;
    uint32_t q  = lane & 3u;
    uint32_t reg = q >> 1u;
    uint32_t c   = (q & 1u) << 1u;
    uint32_t* p = tab + ((ks * 32u + row * 4u + c) * 2u + reg);
    p[0] = f32x2_to_f16x2(v[0], v[1]);
    p[2] = f32x2_to_f16x2(v[2], v[3]);
}

// Execute 8 x m16n8k16 FP16 MMAs across one 64-tile (128x128) block for 1..8 rows
template <uint32_t K2>
__device__ __forceinline__ void blk_mma_pmul1x(
    const uint32_t* wtiles, const uint32_t* btab, uint32_t j, uint32_t lane,
    const WordMap& wm, float acc[4])
{
    constexpr uint32_t TW = 4u * K2;  // 12 words for K2=3, 16 words for K2=4
    const uint32_t* xb = btab + (lane << 1u);
#pragma unroll
    for (uint32_t u = 0u; u < 8u; u++) {
        uint32_t fa[4];
        decode_tile_pmul1x_f16<K2>(wtiles + (u * 8u + j) * TW, wm, fa);
        uint2 b2 = *reinterpret_cast<const uint2*>(xb + u * 64u);
        uint32_t fb[2] = {b2.x, b2.y};
        mma_m16n8k16_f16(acc, fa, fb);
    }
}

}  // namespace kimi
