// gb10_carveout.h — GB10 Display Scanout Carve-Out allocator (/dev/nvidiactl RM ISO_YES + CUDA VMM).
//
// Allocates 2 MiB huge-page physical memory from the GB10 display scanout reserve (outside Linux's managed
// RAM pool, up to 1968 MiB total) with selectable GPU L2 cacheability (GPU_CACHEABLE_NO for single-pass cold
// decode weights). Gracefully falls back to cudaMalloc on non-GB10 GPUs, missing /dev/nvidiactl, or carve-out
// exhaustion (NV_ERR_NO_MEMORY).
#pragma once

#include <cstddef>
#include <cstdint>

namespace kimi {

constexpr size_t kGb10CarveoutGranule  = 2ull << 20;     // 2 MiB huge pages (matches CUDA VMM granularity)
constexpr size_t kGb10CarveoutMaxBytes = 1968ull << 20;  // Safe cap leaving >= 64 MiB of the 2044 MiB reserve

inline size_t gb10_carveout_align(size_t nbytes) {
    if (nbytes == 0u) return 0u;
    const size_t mask = kGb10CarveoutGranule - 1u;
    if (nbytes > ~size_t(0) - mask) return 0u;
    return (nbytes + mask) & ~mask;
}

struct Gb10CarveoutBuf {
    void*    ptr           = nullptr;
    size_t   bytes         = 0u;     // requested size in bytes
    size_t   alloc_bytes   = 0u;     // physical bytes (2 MiB aligned for carve-out, raw for cudaMalloc)
    uint64_t vmm_handle    = 0ull;   // CUmemGenericAllocationHandle (valid iff is_carveout)
    bool     is_carveout   = false;  // true = GB10 display carve-out; false = cudaMalloc fallback
    bool     gpu_cacheable = true;   // GPU L2 cacheability attribute (carve-out only)
    bool     unmapped      = false;  // true after cuMemUnmap succeeded during a partial teardown retry
};

// Allocates `nbytes` of GPU-accessible memory. Tries the GB10 display carve-out first (aligned to 2 MiB, within
// the 1968 MiB process budget); if unavailable or exhausted and `allow_fallback` is true, falls back to
// cudaMalloc. Pass `gpu_cacheable = false` for pure single-pass L2-bypass streaming buffers. Frees any prior
// allocation held in `out` first.
bool gb10_carveout_alloc(Gb10CarveoutBuf& out, size_t nbytes, bool gpu_cacheable = true, bool allow_fallback = true);

// Releases `buf` (cuMemUnmap + cuMemAddressFree + cuMemRelease for carve-out, cudaFree for fallback) and
// resets all fields. Safe to call on an empty buffer.
bool gb10_carveout_free(Gb10CarveoutBuf& buf);

// Current process-wide carve-out bytes held / remaining under the safe cap (0 on non-GB10 or unavailable RM).
size_t gb10_carveout_used_bytes();
size_t gb10_carveout_remaining_bytes();

// RAII owner for a Gb10CarveoutBuf until handed off via release().
struct Gb10CarveoutGuard {
    Gb10CarveoutBuf buf{};
    Gb10CarveoutGuard() = default;
    Gb10CarveoutGuard(const Gb10CarveoutGuard&) = delete;
    Gb10CarveoutGuard& operator=(const Gb10CarveoutGuard&) = delete;
    ~Gb10CarveoutGuard() { gb10_carveout_free(buf); }

    bool alloc(size_t nbytes, bool gpu_cacheable = true, bool allow_fallback = true) {
        return gb10_carveout_alloc(buf, nbytes, gpu_cacheable, allow_fallback);
    }
    uint8_t* bytes_ptr() const { return static_cast<uint8_t*>(buf.ptr); }
    Gb10CarveoutBuf release() {
        Gb10CarveoutBuf r = buf;
        buf = Gb10CarveoutBuf{};
        return r;
    }
};

}  // namespace kimi
