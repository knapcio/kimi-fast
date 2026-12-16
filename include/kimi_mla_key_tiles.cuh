// kimi_mla_key_tiles.cuh — tiled key loop shared by the absorbed MLA attention kernels
// (ctx/tree_mla_paged.cu, src/kernels_kda_mla.cu).
//
// The per-key loop of these kernels stages one 576-dim key in shared memory between two CTA barriers. The tiled
// loop below stages TILE_KEYS keys per barrier pair instead: their raw BF16 rows are copied with 16-byte
// cp.async while the previous tile is consumed (double buffer), and each warp then walks the tile key by key with
// exactly the per-key arithmetic of the original loop:
//   - keys in the same order, skipped keys skipped the same way;
//   - the BF16 -> FP32 conversion is exact (a 16-bit shift), so every lane sees the same 16 latent and 2 rope floats;
//   - the same QK chain (rope term first, then 16 fmaf), the same butterfly warp sum and scale;
//   - the same online-softmax update, except that when the running maximum cannot change (see same_max below)
//     the rescale factor is the constant 1.0f instead of expf(m - nm) and the accumulators skip the multiply by it.
// Why the skip is bit-identical: there m - nm is +0 or -0, and the device expf returns exactly 1.0f for both
// (the sequence is FFMA.SAT / FFMA.RM / FADD / 2 FFMA / MUFU.EX2 / SHL / FMUL: the rounding steps give the integer
// part 0 and a reduced argument of +-0, ex2 of +-0 is exactly 1, the scale is 2^0). Multiplying by 1.0f returns its
// operand unchanged for every finite value, signed zero, subnormal (no flush-to-zero in these builds) and
// infinity; for NaN both forms give the device's NaN. l is still updated with fmaf(l, a, p) and m with fmaxf.
#pragma once

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

// 1 = tiled key loop in the MLA attention kernels (default since v1.5.1), 0 = one key per barrier pair.
#ifndef KIMI_MLA_KEY_TILES
#define KIMI_MLA_KEY_TILES 1
#endif

constexpr bool KIMI_MLA_TILED = (KIMI_MLA_KEY_TILES != 0);

// With tiles disabled the condition short-circuits and both arms name the original specialization.
#define KIMI_MLA_KEY_KERNEL(kernel, aligned) \
    (KIMI_MLA_TILED && (aligned) ? kernel<KIMI_MLA_LAT_PAD, KIMI_MLA_TILED> : kernel<KIMI_MLA_LAT_PAD, false>)

namespace mla_key_tiles {

// All within-page and staged row offsets are multiples of 576 BF16 elements.
inline bool aligned_rows(const void* base, uint64_t page_stride_elems = 0, const void* staged = nullptr) {
    return (reinterpret_cast<uintptr_t>(base) % 16u == 0u) &&
           (page_stride_elems % (16u / sizeof(__nv_bfloat16)) == 0u) &&
           (reinterpret_cast<uintptr_t>(staged) % 16u == 0u);
}

constexpr uint32_t THREADS    = 256u;  // every kernel using the loop runs 8 warps, 2 heads per warp
constexpr uint32_t TILE_KEYS  = 16u;
constexpr uint32_t ROW_CHUNKS = 72u;   // 16-byte chunks of one key: 64 latent + 8 rope

struct Smem {
    uint4 tile[2][TILE_KEYS][ROW_CHUNKS];     // 2 x 18 KiB
    const __nv_bfloat16* key[3][TILE_KEYS];   // row of each tile key, nullptr = skipped
};

// Latent chunk c holds dims [8c, 8c + 8); lane l reads chunks 2l and 2l + 1. Swapping the two chunks of the
// upper 4 lanes of every 8-lane group spreads one 16-byte load phase (8 lanes) over all 32 banks.
__device__ __forceinline__ uint32_t chunk_slot(uint32_t c) {
    return (c < 64u) ? (c ^ ((c >> 3u) & 1u)) : c;
}

__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(gmem_src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// Online-softmax update of one head. Gated: the ctx_v6 convention a = (l > 0) ? expf(m - nm) : 0 (start
// m = -inf or -FLT_MAX). Not gated: the src convention a = expf(m - nm) (start m = -1e30).
// The maximum is unchanged when d <= m. Gated, l > 0 also implies a finite m: a key that raises m to +inf or
// leaves it at -inf produces p = NaN and therefore l = NaN. Not gated, m starts finite and only +inf must be
// excluded. In both cases nm then equals m up to the sign of a zero, so a = expf(+-0) = 1.0f.
template <bool Gated>
__device__ __forceinline__ void softmax_update(float d, const float (&kv)[16], float (&acc)[16], float& m, float& l) {
    const float nm = fmaxf(m, d);
    const bool same_max = Gated ? ((l > 0.0f) && (d <= m)) : ((d <= m) && (m < INFINITY));
    float a;
    if (same_max) {
        a = 1.0f;
    } else {
        a = Gated ? ((l > 0.0f) ? expf(m - nm) : 0.0f) : expf(m - nm);
    }
    const float p = expf(d - nm);
    if (same_max) {
#pragma unroll
        for (int i = 0; i < 16; i++) acc[i] = fmaf(p, kv[i], acc[i]);
    } else {
#pragma unroll
        for (int i = 0; i < 16; i++) acc[i] = fmaf(p, kv[i], acc[i] * a);
    }
    l = fmaf(l, a, p);
    m = nm;
}

// Attends keys [k0, k1) in order. resolve(ki) returns the key's 576-dim BF16 row (16-byte aligned) or nullptr to
// skip it. Called by all CTA threads with uniform k0, k1.
template <bool Gated, uint32_t CtaThreads = THREADS, typename Resolve>
__device__ __forceinline__ void attend(Smem& sm, uint32_t k0, uint32_t k1, Resolve&& resolve, float scale,
                                       const float (&q0_lat)[16], const float (&q1_lat)[16],
                                       const float (&q0_pe)[2], const float (&q1_pe)[2],
                                       float (&acc0)[16], float (&acc1)[16],
                                       float& m0, float& l0, float& m1, float& l1) {
    if (k1 <= k0) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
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
        for (uint32_t q = tid; q < TILE_KEYS * ROW_CHUNKS; q += CtaThreads) {
            const uint32_t k = q / ROW_CHUNKS, c = q % ROW_CHUNKS;
            const __nv_bfloat16* src = rows[k];
            if (src != nullptr) cp_async_16(&dst[k][chunk_slot(c)], src + c * 8u);
        }
        cp_async_commit();
    };

    resolve_tile(0u);
    __syncthreads();
    load_tile(0u);
    for (uint32_t t = 0u; t < n_tiles; t++) {
        const bool more = (t + 1u < n_tiles);
        // Slot (t + 1) % 3 was last read for tile t - 2, finished before the previous iteration's barriers.
        if (more) resolve_tile(t + 1u);
        __syncthreads();   // tile t + 1 rows visible; buffer (t + 1) & 1 (tile t - 1) no longer read
        if (more) {
            load_tile(t + 1u);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();   // tile t landed for every thread's copies

        const uint4 (*tile)[ROW_CHUNKS] = sm.tile[t & 1u];
        const __nv_bfloat16* const* rows = sm.key[t % 3u];
#pragma unroll 1
        for (uint32_t k = 0u; k < TILE_KEYS; k++) {
            if (rows[k] == nullptr) continue;
            const uint4 x0 = tile[k][chunk_slot(2u * lane)];
            const uint4 x1 = tile[k][chunk_slot(2u * lane + 1u)];
            const uint32_t pw = reinterpret_cast<const uint32_t*>(tile[k])[256u + lane];
            const uint32_t w[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            float kv[16];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                kv[2 * i]     = __uint_as_float(w[i] << 16);
                kv[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
            }
            const float pe0 = __uint_as_float(pw << 16);
            const float pe1 = __uint_as_float(pw & 0xFFFF0000u);

            float d0 = fmaf(q0_pe[0], pe0, q0_pe[1] * pe1);
            float d1 = fmaf(q1_pe[0], pe0, q1_pe[1] * pe1);
#pragma unroll
            for (int i = 0; i < 16; i++) {
                d0 = fmaf(q0_lat[i], kv[i], d0);
                d1 = fmaf(q1_lat[i], kv[i], d1);
            }
            d0 = warp_sum(d0) * scale;
            d1 = warp_sum(d1) * scale;
            softmax_update<Gated>(d0, kv, acc0, m0, l0);
            softmax_update<Gated>(d1, kv, acc1, m1, l1);
        }
    }
}

}  // namespace mla_key_tiles
