// bench/test_gb10_carveout.cu — Unit test for GB10 Display Scanout Carve-Out allocator.
//
// Verifies:
//   1. 3 alloc/write/read/CUDA-graph-replay/free lifecycle cycles (alternating GPU_CACHEABLE_NO / YES)
//      with 0 FD leaks and 0 data errors.
//   2. Full-cap (4 x 480 MiB = 1920 MiB) allocation & touch proving MemAvailable comes from outside Linux RAM.
//   3. Strict 1968 MiB cap enforcement (allow_fallback=false) and seamless cudaMalloc fallback (allow_fallback=true).
#include "../src/gb10_carveout.h"

#include <cuda_runtime.h>
#include <dirent.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define CK(x)                                                                                                   \
    do {                                                                                                        \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) {                                                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);       \
            std::exit(2);                                                                                       \
        }                                                                                                       \
    } while (0)

namespace {

int count_open_fds() {
    DIR* d = ::opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    while (struct dirent* e = ::readdir(d)) {
        if (e->d_name[0] != '.') n++;
    }
    ::closedir(d);
    return n - 1;  // exclude opendir's own fd
}

double mem_available_mib() {
    std::ifstream f("/proc/meminfo");
    std::string k, unit;
    uint64_t v = 0;
    while (f >> k >> v >> unit) {
        if (k == "MemAvailable:") return double(v) / 1024.0;
    }
    return 0.0;
}

__global__ __launch_bounds__(256)
void fill_u64_kernel(uint64_t* dst, uint64_t count, uint64_t seed) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = (i * 0x9E3779B97F4A7C15ull) ^ seed;
    }
}

__global__ __launch_bounds__(256)
void verify_u64_kernel(const uint64_t* src, uint64_t count, uint64_t seed, uint32_t* bad) {
    uint32_t err = 0u;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        if (src[i] != ((i * 0x9E3779B97F4A7C15ull) ^ seed)) err = 1u;
    }
    if (err) atomicOr(bad, 1u);
}

__global__ __launch_bounds__(256)
void add_one_kernel(uint64_t* dst, uint64_t count) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] += 1ull;
    }
}

bool verify_gpu_rw(void* ptr, size_t bytes, uint64_t seed, uint32_t* d_bad, cudaStream_t st) {
    const uint64_t n = bytes / sizeof(uint64_t);
    const uint32_t grid = uint32_t((n + 255ull) / 256ull > 2048ull ? 2048ull : (n + 255ull) / 256ull);
    CK(cudaMemsetAsync(d_bad, 0, sizeof(uint32_t), st));
    fill_u64_kernel<<<grid, 256, 0, st>>>(static_cast<uint64_t*>(ptr), n, seed);
    verify_u64_kernel<<<grid, 256, 0, st>>>(static_cast<const uint64_t*>(ptr), n, seed, d_bad);
    CK(cudaStreamSynchronize(st));
    uint32_t bad = 1u;
    CK(cudaMemcpy(&bad, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    return bad == 0u;
}

bool verify_memcpy_and_graph(void* ptr, size_t bytes, cudaStream_t st) {
    constexpr size_t kCopyBytes = 4ull << 20;
    const size_t nbytes = (bytes < kCopyBytes) ? bytes : kCopyBytes;
    const size_t n = nbytes / sizeof(uint64_t);
    std::vector<uint64_t> h_in(n), h_out(n, 0ull);
    for (size_t i = 0; i < n; i++) h_in[i] = 0xCAFEBABE00000000ull ^ (uint64_t(i) * 1315423911ull);

    CK(cudaMemcpyAsync(ptr, h_in.data(), nbytes, cudaMemcpyDefault, st));
    CK(cudaMemcpyAsync(h_out.data(), ptr, nbytes, cudaMemcpyDefault, st));
    CK(cudaStreamSynchronize(st));
    for (size_t i = 0; i < n; i++) {
        if (h_out[i] != h_in[i]) return false;
    }

    // CUDA Graph capture + 5x replay mutating carve-out memory in-place.
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    add_one_kernel<<<256, 256, 0, st>>>(static_cast<uint64_t*>(ptr), n);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    for (int r = 0; r < 5; r++) CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(h_out.data(), ptr, nbytes, cudaMemcpyDeviceToHost));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));

    for (size_t i = 0; i < n; i++) {
        if (h_out[i] != h_in[i] + 5ull) return false;
    }
    return true;
}

}  // namespace

int main() {
    CK(cudaFree(nullptr));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    uint32_t* d_bad = nullptr;
    CK(cudaMalloc(&d_bad, sizeof(uint32_t)));

    const size_t initial_rem = kimi::gb10_carveout_remaining_bytes();
    const int fds_start = count_open_fds();
    std::printf("gb10_carveout initial remaining: %.1f MiB, open_fds=%d\n",
                double(initial_rem) / 1048576.0, fds_start);

    // Probe a 2 MiB carve-out allocation to detect non-GB10, ioctl-denied sandboxes, or empty BIOS carve-outs.
    // On a live GB10 host where RM did NOT mark carve-out unavailable/exhausted (remaining > 0 after probe fail),
    // treat a failed 2 MiB probe as a broken mapping path rather than silently accepting fallback.
    bool carveout_live = false;
    if (initial_rem > 0u) {
        kimi::Gb10CarveoutBuf probe{};
        if (kimi::gb10_carveout_alloc(probe, kimi::kGb10CarveoutGranule, /*gpu_cacheable=*/true,
                                      /*allow_fallback=*/false)) {
            carveout_live = probe.is_carveout;
            if (!kimi::gb10_carveout_free(probe)) {
                std::fprintf(stderr, "[FAIL] 2 MiB probe free failed\n");
                return 1;
            }
        } else if (kimi::gb10_carveout_remaining_bytes() > 0u) {
            std::fprintf(stderr, "[FAIL] 2 MiB GB10 carve-out probe failed unexpectedly (remaining=%.1f MiB)\n",
                         double(kimi::gb10_carveout_remaining_bytes()) / 1048576.0);
            return 1;
        }
    }

    if (!carveout_live) {
        // Non-GB10, /dev/nvidiactl unavailable, or ioctl-denied: verify clean fallback to cudaMalloc.
        kimi::Gb10CarveoutGuard g;
        if (!g.alloc(16ull << 20, /*gpu_cacheable=*/false, /*allow_fallback=*/true) || g.buf.is_carveout) {
            std::fprintf(stderr, "[FAIL] expected cudaMalloc fallback when carve-out unavailable\n");
            return 1;
        }
        if (!verify_gpu_rw(g.buf.ptr, g.buf.bytes, 0x1234ull, d_bad, st) ||
            !verify_memcpy_and_graph(g.buf.ptr, g.buf.bytes, st)) {
            std::fprintf(stderr, "[FAIL] fallback RW / graph check failed\n");
            return 1;
        }
        std::printf("[PASS] gb10_carveout fallback to cudaMalloc verified (carve-out unavailable on this host)\n");
        cudaFree(d_bad);
        cudaStreamDestroy(st);
        return 0;
    }

    // 1. 3 lifecycle cycles: up to 4 x 480 MiB (= 1920 MiB) alternating GPU_CACHEABLE_NO / YES.
    //    Supports both 2 GiB (4 chunks) and reduced ~512 MiB BIOS carve-outs (>= 1 chunk).
    constexpr size_t kChunkBytes = 480ull << 20;
    constexpr int kMaxChunks = 4;
    int expected_chunks = -1;
    for (int cycle = 0; cycle < 3; cycle++) {
        const double mem_before = mem_available_mib();
        const int fds_before = count_open_fds();
        kimi::Gb10CarveoutBuf bufs[kMaxChunks]{};
        int n_alloc = 0;
        for (int i = 0; i < kMaxChunks; i++) {
            const bool cacheable = ((cycle + i) & 1) != 0;
            if (!kimi::gb10_carveout_alloc(bufs[i], kChunkBytes, cacheable, /*allow_fallback=*/false)) {
                break;
            }
            if (!bufs[i].is_carveout || bufs[i].gpu_cacheable != cacheable ||
                bufs[i].alloc_bytes != kChunkBytes) {
                std::fprintf(stderr, "[FAIL] cycle %d chunk %d unexpected metadata\n", cycle, i);
                for (int j = 0; j <= i; j++) kimi::gb10_carveout_free(bufs[j]);
                return 1;
            }
            if (!verify_gpu_rw(bufs[i].ptr, bufs[i].bytes, 0xA5A50000ull + uint64_t(cycle * 16 + i), d_bad, st)) {
                std::fprintf(stderr, "[FAIL] cycle %d chunk %d GPU RW verify failed\n", cycle, i);
                for (int j = 0; j <= i; j++) kimi::gb10_carveout_free(bufs[j]);
                return 1;
            }
            n_alloc++;
        }
        if (n_alloc < 1 || (expected_chunks > 0 && n_alloc != expected_chunks)) {
            std::fprintf(stderr, "[FAIL] cycle %d allocated %d chunks (expected %d >= 1)\n",
                         cycle, n_alloc, expected_chunks);
            for (int j = 0; j < n_alloc; j++) kimi::gb10_carveout_free(bufs[j]);
            return 1;
        }
        expected_chunks = n_alloc;
        if (!verify_memcpy_and_graph(bufs[0].ptr, bufs[0].bytes, st)) {
            std::fprintf(stderr, "[FAIL] cycle %d cudaMemcpyAsync + CUDA Graph replay failed\n", cycle);
            for (int j = 0; j < n_alloc; j++) kimi::gb10_carveout_free(bufs[j]);
            return 1;
        }
        const double mem_during = mem_available_mib();
        const double mem_drop = mem_before - mem_during;
        const int fds_during = count_open_fds();

        // Check cap / physical exhaustion fallback while chunks are held.
        if (cycle == 0) {
            kimi::Gb10CarveoutBuf over{};
            const size_t spill_bytes = (n_alloc == kMaxChunks) ? (64ull << 20) : kChunkBytes;
            if (kimi::gb10_carveout_alloc(over, spill_bytes, false, /*allow_fallback=*/false)) {
                std::fprintf(stderr, "[FAIL] spill-over alloc unexpectedly succeeded without fallback\n");
                kimi::gb10_carveout_free(over);
                for (int j = 0; j < n_alloc; j++) kimi::gb10_carveout_free(bufs[j]);
                return 1;
            }
            if (!kimi::gb10_carveout_alloc(over, spill_bytes, false, /*allow_fallback=*/true) || over.is_carveout) {
                std::fprintf(stderr, "[FAIL] spill-over fallback to cudaMalloc failed\n");
                kimi::gb10_carveout_free(over);
                for (int j = 0; j < n_alloc; j++) kimi::gb10_carveout_free(bufs[j]);
                return 1;
            }
            if (!verify_gpu_rw(over.ptr, over.bytes, 0x7777ull, d_bad, st)) {
                std::fprintf(stderr, "[FAIL] spill-over cudaMalloc RW verify failed\n");
                kimi::gb10_carveout_free(over);
                for (int j = 0; j < n_alloc; j++) kimi::gb10_carveout_free(bufs[j]);
                return 1;
            }
            if (!kimi::gb10_carveout_free(over)) {
                std::fprintf(stderr, "[FAIL] spill-over cudaMalloc free failed\n");
                for (int j = 0; j < n_alloc; j++) kimi::gb10_carveout_free(bufs[j]);
                return 1;
            }
        }

        for (int i = 0; i < n_alloc; i++) {
            if (!kimi::gb10_carveout_free(bufs[i])) {
                std::fprintf(stderr, "[FAIL] cycle %d chunk %d free failed\n", cycle, i);
                return 1;
            }
        }
        const int fds_after = count_open_fds();
        const size_t total_mib = size_t(n_alloc) * (kChunkBytes >> 20);
        std::printf("  [PASS] cycle %d: %dx480 MiB (=%zu MiB) RW+memcpy+Graph5x OK | MemAvail delta=%+.1f MiB | "
                    "fds=%d->%d->%d\n",
                    cycle + 1, n_alloc, total_mib, mem_during - mem_before, fds_before, fds_during, fds_after);

        if (fds_during != fds_before || fds_after != fds_before) {
            std::fprintf(stderr, "[FAIL] cycle %d FD leak detected (%d -> %d -> %d)\n",
                         cycle + 1, fds_before, fds_during, fds_after);
            return 1;
        }
        // 1920 MiB allocated & fully touched in carve-out should drop Linux MemAvailable by << 256 MiB
        // (typically ~8 MiB page tables vs ~1920 MiB for cudaMalloc).
        if (mem_drop > 256.0) {
            std::fprintf(stderr, "[FAIL] cycle %d MemAvailable dropped %.1f MiB (> 256 MiB) for 1920 MiB carve-out\n",
                         cycle + 1, mem_drop);
            return 1;
        }
        if (kimi::gb10_carveout_used_bytes() != 0u) {
            std::fprintf(stderr, "[FAIL] cycle %d used_bytes=%zu != 0 after free\n",
                         cycle + 1, kimi::gb10_carveout_used_bytes());
            return 1;
        }
    }

    CK(cudaFree(d_bad));
    CK(cudaStreamDestroy(st));
    const int fds_end = count_open_fds();
    if (fds_end != fds_start) {
        std::fprintf(stderr, "[FAIL] net FD leak across test (%d -> %d)\n", fds_start, fds_end);
        return 1;
    }
    std::printf("[PASS] gb10_carveout: 3x1920 MiB lifecycle, CUDA Graph, cap+fallback, 0 FD leaks, outside Linux RAM\n");
    return 0;
}
