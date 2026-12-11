// bench/test_mla_mirror_compact.cu — Single-GPU CUDA exactness & bytes-per-rank test for KIMI_MLA_MIRROR_COMPACT.
// Allocates real GPU memory matching the compact BatchExecArena layout (36 MiB unique + 162 MiB shared RKV pool +
// 270 MiB Tier-0 extension = 468 MiB vs 1,026 MiB baseline 32K) plus a borrowed 864 MiB Tier-1 arena, runs real
// GPU fill/append/read kernels across 24 MLA layers x 32,768 tokens x 576 BF16, and verifies 0 differing bits.
#include "../src/mla_local_mirror.h"
#include "../src/remote_kv_cache.h"
#include "../sched_v7/sched_page.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                                            \
    do {                                                                                            \
        cudaError_t _e = (expr);                                                                    \
        if (_e != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA FAIL %s:%d (%s): %s\n", __FILE__, __LINE__, #expr,           \
                         cudaGetErrorString(_e));                                                   \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

#define CHECK_TRUE(cond, ...)                                                                       \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "CHECK FAIL %s:%d: ", __FILE__, __LINE__);                         \
            std::fprintf(stderr, __VA_ARGS__);                                                      \
            std::fprintf(stderr, "\n");                                                             \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

constexpr uint32_t kLayers = 24u;
constexpr uint32_t kWidth  = 576u;

__device__ __forceinline__ uint16_t gen_kv_word(uint32_t layer, uint32_t pos, uint32_t col) {
    uint32_t x = (layer * 0x9E3779B9u) ^ (pos * 0x85EBCA6Bu) ^ (col * 0xC2B2AE35u);
    x ^= x >> 13u;
    return uint16_t(0x3C00u | (x & 0x03FFu));
}

__global__ void fill_tier_kernel(__nv_bfloat16* mirror, uint32_t mirror_cap, uint32_t rows, uint32_t start_pos) {
    const uint32_t pos = start_pos + blockIdx.x;
    const uint32_t l   = blockIdx.y;
    if (pos >= start_pos + rows || pos >= mirror_cap || l >= kLayers) return;
    uint16_t* dst = reinterpret_cast<uint16_t*>(
        mirror + uint64_t(l) * kimi::mla_mirror::layer_elems_for(mirror_cap) + uint64_t(pos) * kWidth);
    for (uint32_t c = threadIdx.x; c < kWidth; c += blockDim.x) {
        dst[c] = gen_kv_word(l, pos, c);
    }
}

__global__ void verify_tier_kernel(const __nv_bfloat16* mirror, uint32_t mirror_cap, uint32_t rows,
                                   unsigned long long* bad_cnt) {
    const uint32_t pos = blockIdx.x;
    const uint32_t l   = blockIdx.y;
    if (pos >= rows || l >= kLayers) return;
    const uint16_t* src = reinterpret_cast<const uint16_t*>(
        mirror + uint64_t(l) * kimi::mla_mirror::layer_elems_for(mirror_cap) + uint64_t(pos) * kWidth);
    uint32_t bad = 0u;
    for (uint32_t c = threadIdx.x; c < kWidth; c += blockDim.x) {
        if (src[c] != gen_kv_word(l, pos, c)) bad++;
    }
    if (bad) atomicAdd(bad_cnt, static_cast<unsigned long long>(bad));
}

__global__ void verify_const_byte_kernel(const uint8_t* ptr, uint64_t bytes, uint8_t want,
                                         unsigned long long* bad_cnt) {
    const uint64_t gid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    uint32_t bad = 0u;
    for (uint64_t i = gid; i < bytes; i += stride) {
        if (ptr[i] != want) bad++;
    }
    if (bad) atomicAdd(bad_cnt, static_cast<unsigned long long>(bad));
}

}  // namespace

int main() {
    namespace mm = kimi::mla_mirror;
    static_assert(KIMI_MLA_LOCAL_MIRROR == 1 && KIMI_MLA_MIRROR_COMPACT == 1 && mm::capacity == 32768u,
                  "build with -DKIMI_MLA_MIRROR_CAPACITY_TOKENS=32768 -DKIMI_MLA_MIRROR_COMPACT=1");

    const uint64_t uniq_b   = uint64_t(kimi::rkv::kUniqueRows) * kWidth * 2ull;  // 36 MiB
    const uint64_t rkv_b    = kimi::rkv::ArenaView::pool_bytes(kLayers);         // 162 MiB
    const uint64_t extra_b  = mm::arena_extra_bytes(kLayers, rkv_b);             // 270 MiB
    const uint64_t full32_b = mm::full_bytes(kLayers);                           // 864 MiB
    const double   MiB      = double(1ull << 20);

    std::printf("=== [GPU] KIMI_MLA_MIRROR_COMPACT=1 (24 MLA layers, 32,768 capacity) ===\n");
    std::printf("  Baseline 32K mirror : %.2f MiB (+ %.2f MiB RKV = %.2f MiB total)\n",
                full32_b / MiB, rkv_b / MiB, (full32_b + rkv_b) / MiB);
    std::printf("  Compact  32K boot   : %.2f MiB (+ %.2f MiB shared RKV = %.2f MiB total; -%.2f MiB / -%.1f%%)\n",
                extra_b / MiB, rkv_b / MiB, (extra_b + rkv_b) / MiB,
                (full32_b - extra_b) / MiB, 100.0 * double(full32_b - extra_b) / double(full32_b));

    // Allocate real GPU compact gathered_kv (unique + shared RKV/Tier-0 = 36 + 432 = 468 MiB) + simulated pf_v7_ws (864 MiB)
    __nv_bfloat16 *d_gathered = nullptr, *d_pf_arena = nullptr;
    unsigned long long* d_bad = nullptr;
    CHECK_CUDA(cudaMalloc(&d_gathered, uniq_b + rkv_b + extra_b));
    CHECK_CUDA(cudaMalloc(&d_pf_arena, full32_b));
    CHECK_CUDA(cudaMalloc(&d_bad, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_bad, 0, sizeof(unsigned long long)));

    __nv_bfloat16* d_mirror_lo = d_gathered + size_t(kimi::rkv::kUniqueRows) * kWidth;
    // 1) Poison unique region [0..36 MiB) and verify Tier 0 (16,384 tokens x 24 layers) does NOT alias it
    CHECK_CUDA(cudaMemset(d_gathered, 0x5A, uniq_b));
    fill_tier_kernel<<<dim3(16380u, kLayers), 256>>>(d_mirror_lo, mm::base_capacity, 16380u, 0u);
    fill_tier_kernel<<<dim3(4u, kLayers), 256>>>(d_mirror_lo, mm::base_capacity, 4u, 16380u);
    verify_tier_kernel<<<dim3(16384u, kLayers), 256>>>(d_mirror_lo, mm::base_capacity, 16384u, d_bad);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Confirm ENTIRE 36 MiB unique region [0..uniq_b) was completely untouched!
    verify_const_byte_kernel<<<256, 256>>>(reinterpret_cast<const uint8_t*>(d_gathered), uniq_b, 0x5Au, d_bad);

    // A releases an 8192-row mirror. B's short suffix shares its length with A's prefix.
    // Poison the live row-cache pool and verify every byte after the writeback decision.
    kimi::rkv::Ticket ticket;
    ticket.begin_step(1, 0);
    mm::MirrorState prefix{8192u, 1u, ticket.epoch};
    prefix.release_sequence(1);
    ticket.end_step(true, 0);
    ticket.release(1);
    ticket.pass_epoch(2);
    CHECK_CUDA(cudaMemset(d_mirror_lo, 0xA5, rkv_b));
    if (prefix.append(ticket, 2, mm::base_capacity, 8192u, 2u))
        fill_tier_kernel<<<dim3(2u, kLayers), 256>>>(d_mirror_lo, mm::base_capacity, 2u, 8192u);
    verify_const_byte_kernel<<<256, 256>>>(reinterpret_cast<const uint8_t*>(d_mirror_lo), rkv_b, 0xA5, d_bad);

    // 2) Verify append_slice_cap across Tier-0 (16,384) and Tier-1 (32,768) boundaries
    uint32_t mlen = 16380u;
    CHECK_TRUE(mm::append_slice_cap(mlen, mm::base_capacity, 16380u, 4u) && mlen == 16384u, "Tier-0 exact cap append");
    CHECK_TRUE(mm::append_slice_cap(mlen, mm::base_capacity, 16384u, 4u) && mlen == 0u, "Tier-0 boundary retire");
    mlen = 32760u;
    CHECK_TRUE(mm::append_slice_cap(mlen, mm::capacity, 32760u, 8u) && mlen == 32768u, "Tier-1 exact cap append");
    CHECK_TRUE(mm::append_slice_cap(mlen, mm::capacity, 32768u, 1u) && mlen == 0u, "Tier-1 boundary retire");

    // 3) Transition to Tier 1 (borrowed pf_v7_ws.dev_arena, 32,768 tokens x 24 layers)
    fill_tier_kernel<<<dim3(32760u, kLayers), 256>>>(d_pf_arena, mm::capacity, 32760u, 0u);
    fill_tier_kernel<<<dim3(8u, kLayers), 256>>>(d_pf_arena, mm::capacity, 8u, 32760u);
    verify_tier_kernel<<<dim3(32768u, kLayers), 256>>>(d_pf_arena, mm::capacity, 32768u, d_bad);
    CHECK_CUDA(cudaDeviceSynchronize());

    unsigned long long bad = 0ull;
    CHECK_CUDA(cudaMemcpy(&bad, d_bad, sizeof(bad), cudaMemcpyDeviceToHost));
    CHECK_TRUE(bad == 0ull, "GPU compact mirror exactness mismatch: %llu bad BF16 elements!", bad);

    cudaFree(d_bad);
    cudaFree(d_pf_arena);
    cudaFree(d_gathered);
    std::printf("PASS: test_mla_mirror_compact (0 diffs across 24 layers x 16K Tier-0 + 32K Tier-1)\n");
    return 0;
}
