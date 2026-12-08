// kimi_fast_load_v6.cpp — Fail-Closed Pipelined Direct-to-VMM Fast Loader for rank{r}.kimi
// Overlaps 3 stages in parallel:
//   Stage 1: Parallel 2 MiB HOST_NUMA VMM slab allocation into one contiguous VA per section
//   Stage 2: Multi-threaded O_DIRECT DMA straight into HOST_NUMA VMM (or bounded aligned bounce ring)
//   Stage 3: Overlapped streaming XXH64 checksum verification (16+ GB/s/core > Gen5 NVMe!)
// Strictly self-contained inside kimi-fast/pack_v6/. Zero modifications outside pack_v6/.
#include "kimi_pack_v6.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace kimi_v6 {

namespace {

void ensure_cuda_init() {
    static std::once_flag cu_once;
    std::call_once(cu_once, []() {
        cudaFree(0);
        cuInit(0);
    });
}

size_t get_host_numa_gran() {
    ensure_cuda_init();
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id = 0;
    size_t g = PACK_V6_HUGEPAGE_ALIGN;
    if (cuMemGetAllocationGranularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS) {
        if (g < PACK_V6_HUGEPAGE_ALIGN) g = PACK_V6_HUGEPAGE_ALIGN;
    }
    return g;
}

}  // namespace

// ============================================================================
// 1. 2 MiB HOST_NUMA VMM Allocation (Monolithic + Pipelined Slab Backing)
// ============================================================================
VmmBuf::VmmBuf(VmmBuf&& o) noexcept
    : ptr(o.ptr), bytes(o.bytes), alloc_bytes(o.alloc_bytes),
      gran(o.gran), is_vmm(o.is_vmm), slabs(std::move(o.slabs)) {
    o.ptr = nullptr;
    o.bytes = 0;
    o.alloc_bytes = 0;
    o.is_vmm = false;
    o.slabs.clear();
}

VmmBuf& VmmBuf::operator=(VmmBuf&& o) noexcept {
    if (this != &o) {
        free();
        ptr = o.ptr;
        bytes = o.bytes;
        alloc_bytes = o.alloc_bytes;
        gran = o.gran;
        is_vmm = o.is_vmm;
        slabs = std::move(o.slabs);
        o.ptr = nullptr;
        o.bytes = 0;
        o.alloc_bytes = 0;
        o.is_vmm = false;
        o.slabs.clear();
    }
    return *this;
}

bool VmmBuf::reserve_va(size_t nbytes) {
    free();
    if (nbytes == 0) return true;
    ensure_cuda_init();
    gran = get_host_numa_gran();
    bytes = nbytes;
    alloc_bytes = (nbytes + gran - 1ull) & ~(gran - 1ull);
    CUdeviceptr dptr = 0;
    if (cuMemAddressReserve(&dptr, alloc_bytes, gran, 0, 0) != CUDA_SUCCESS) {
        bytes = 0;
        alloc_bytes = 0;
        return false;
    }
    ptr = reinterpret_cast<void*>(dptr);
    is_vmm = true;
    return true;
}

bool VmmBuf::map_slab(size_t offset, size_t len, VmmSlab& out_slab) {
    if (!is_vmm || !ptr || len == 0 || offset + len > alloc_bytes) return false;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id = 0;

    CUmemGenericAllocationHandle handle = 0;
    if (cuMemCreate(&handle, len, &prop, 0) != CUDA_SUCCESS) return false;
    CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr) + offset;
    if (cuMemMap(dptr, len, 0, handle, 0) != CUDA_SUCCESS) {
        cuMemRelease(handle);
        return false;
    }
    CUmemAccessDesc access[2]{};
    access[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access[0].location.id = 0;
    access[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    access[1].location.type = CU_MEM_LOCATION_TYPE_HOST;
    access[1].location.id = 0;
    access[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (cuMemSetAccess(dptr, len, access, 2) != CUDA_SUCCESS) {
        cuMemUnmap(dptr, len);
        cuMemRelease(handle);
        return false;
    }
    out_slab = {offset, len, static_cast<uint64_t>(handle)};
    return true;
}

bool VmmBuf::alloc(size_t nbytes, bool allow_managed_fallback) {
    free();
    if (nbytes == 0) return true;
    if (reserve_va(nbytes)) {
        VmmSlab slab{};
        if (map_slab(0, alloc_bytes, slab)) {
            slabs.push_back(slab);
            return true;
        }
        free();
    }
    if (!allow_managed_fallback) return false;

    bytes = nbytes;
    alloc_bytes = (nbytes + PACK_V6_DIRECT_ALIGN - 1ull) & ~(PACK_V6_DIRECT_ALIGN - 1ull);
    is_vmm = false;
    if (cudaMallocManaged(&ptr, alloc_bytes) != cudaSuccess) {
        ptr = nullptr;
        bytes = 0;
        alloc_bytes = 0;
        return false;
    }
    return true;
}

void VmmBuf::free() {
    if (!ptr) return;
    if (is_vmm) {
        CUdeviceptr base = reinterpret_cast<CUdeviceptr>(ptr);
        for (const auto& s : slabs) {
            if (s.handle == 0) continue;
            if (s.len > 0) cuMemUnmap(base + s.off, s.len);  // len == 0: already unmapped (see VmmSlab)
            cuMemRelease(static_cast<CUmemGenericAllocationHandle>(s.handle));
        }
        cuMemAddressFree(base, alloc_bytes);
    } else {
        cudaFree(ptr);
    }
    slabs.clear();
    ptr = nullptr;
    bytes = 0;
    alloc_bytes = 0;
    is_vmm = false;
}

// ============================================================================
// 2. /proc/meminfo Reader (MemAvailable & Cached in KiB)
// ============================================================================
bool read_proc_meminfo_kb(int64_t& mem_avail_kb, int64_t& cached_kb) {
    mem_avail_kb = -1;
    cached_kb = -1;
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return false;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        long long val = 0;
        if (std::sscanf(line, "MemAvailable: %lld kB", &val) == 1) {
            mem_avail_kb = static_cast<int64_t>(val);
        } else if (std::sscanf(line, "Cached: %lld kB", &val) == 1) {
            cached_kb = static_cast<int64_t>(val);
        }
        if (mem_avail_kb >= 0 && cached_kb >= 0) break;
    }
    std::fclose(f);
    return (mem_avail_kb >= 0 && cached_kb >= 0);
}

// ============================================================================
// 3. LoadedPackV6 Accessors
// ============================================================================
const PackV6TensorDesc* LoadedPackV6::find_tensor(const char* name) const {
    if (!name) return nullptr;
    for (const auto& t : tensors) {
        if (std::strcmp(t.name, name) == 0) return &t;
    }
    return nullptr;
}

const void* LoadedPackV6::tensor_ptr(const PackV6TensorDesc& t) const {
    if (t.section_idx >= sections.size() || t.section_idx >= section_bufs.size()) return nullptr;
    const auto& buf = section_bufs[t.section_idx];
    const uint64_t limit = std::min<uint64_t>(sections[t.section_idx].logical_bytes,
                                               std::min(buf.bytes, buf.alloc_bytes));
    if (!buf.ptr || t.offset_in_section > limit || t.byte_len > limit - t.offset_in_section) return nullptr;
    return static_cast<const uint8_t*>(buf.ptr) + t.offset_in_section;
}

const void* LoadedPackV6::tensor_ptr(const char* name) const {
    const auto* t = find_tensor(name);
    return t ? tensor_ptr(*t) : nullptr;
}

void LoadedPackV6::clear() {
    section_bufs.clear();
    tensors.clear();
    layers.clear();
    sections.clear();
    header = {};
}

// ============================================================================
// 4. Fail-Closed 3-Stage Pipelined Direct-to-VMM Loader
// ============================================================================
namespace {

bool pread_all(int fd, void* buf, size_t len, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t rem = len;
    uint64_t cur = off;
    while (rem > 0) {
        ssize_t r = ::pread(fd, p, rem, static_cast<off_t>(cur));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        p += r;
        cur += uint64_t(r);
        rem -= size_t(r);
    }
    return true;
}

struct IoChunk {
    uint32_t sec_idx;
    uint32_t chunk_idx_in_sec;
    uint64_t rel_off;
    size_t   len;
};

struct SlabTask {
    uint32_t sec_idx;
    uint32_t slab_slot;
    size_t   off;
    size_t   len;
    uint32_t first_chunk_in_sec;
    uint32_t num_chunks;
};

}  // namespace

bool load_pack_v6(const std::string& path,
                  const LoadV6Options& opts,
                  LoadedPackV6& out,
                  LoadV6Stats* stats,
                  std::string* err_msg) {
    using Clock = std::chrono::steady_clock;
    auto t_total0 = Clock::now();

    out.clear();
    LoadV6Stats local_stats{};
    read_proc_meminfo_kb(local_stats.mem_avail_before_kb, local_stats.cached_before_kb);

    auto fail = [&](const std::string& msg) -> bool {
        out.clear();
        if (err_msg) *err_msg = msg;
        if (stats) *stats = local_stats;
        return false;
    };

    // 1. Open buffered fd for header/manifest & fstat
    int fd_buf = ::open(path.c_str(), O_RDONLY);
    if (fd_buf < 0) {
        return fail("Failed to open " + path + ": " + std::strerror(errno));
    }
    struct ScopedFd {
        int& f;
        ~ScopedFd() {
            if (f >= 0) {
#ifdef POSIX_FADV_DONTNEED
                ::posix_fadvise(f, 0, 0, POSIX_FADV_DONTNEED);
#endif
                ::close(f);
                f = -1;
            }
        }
    } guard_buf{fd_buf};

    struct stat st{};
    if (::fstat(fd_buf, &st) != 0 || st.st_size < static_cast<off_t>(PACK_V6_HEADER_BYTES)) {
        return fail("File too small or fstat failed");
    }
    const uint64_t actual_file_size = static_cast<uint64_t>(st.st_size);

    // 2. Read & validate 4 KiB Header (fail-closed)
    std::vector<uint8_t> hdr_page(PACK_V6_HEADER_BYTES);
    if (!pread_all(fd_buf, hdr_page.data(), PACK_V6_HEADER_BYTES, 0)) {
        return fail("Failed to read 4 KiB PackV6Header");
    }
    PackV6Header hdr{};
    std::memcpy(&hdr, hdr_page.data(), sizeof(hdr));
    if (hdr.magic != PACK_V6_MAGIC) return fail("Invalid PACK_V6_MAGIC");
    if (hdr.version != PACK_V6_VERSION) return fail("Unsupported PackV6 version");
    if (hdr.precision_contract != PACK_V6_PRECISION_CONTRACT) return fail("Precision contract mismatch");
    if (xxh64(&hdr, offsetof(PackV6Header, header_xxh64), 0) != hdr.header_xxh64) {
        return fail("Header XXH64 checksum mismatch");
    }
    if (hdr.total_file_bytes != actual_file_size ||
        (hdr.total_file_bytes % PACK_V6_DIRECT_ALIGN) != 0ull) {
        return fail("File size mismatch or not 4 KiB aligned");
    }
    if (hdr.manifest_off != PACK_V6_HEADER_BYTES || hdr.num_sections == 0u || hdr.num_sections > SEC_MAX) {
        return fail("Invalid manifest offset or section count");
    }
    const uint64_t expected_manifest =
        uint64_t(hdr.num_sections) * sizeof(PackV6SectionDesc) +
        uint64_t(hdr.num_layers)   * sizeof(PackV6LayerMeta) +
        uint64_t(hdr.num_tensors)  * sizeof(PackV6TensorDesc);
    if (hdr.manifest_bytes != expected_manifest ||
        hdr.manifest_off + hdr.manifest_bytes > actual_file_size) {
        return fail("Manifest byte length mismatch or out of bounds");
    }

    // 3. Read & validate Manifest XXH64 (fail-closed)
    std::vector<uint8_t> manifest_buf(hdr.manifest_bytes);
    if (!pread_all(fd_buf, manifest_buf.data(), manifest_buf.size(), hdr.manifest_off)) {
        return fail("Failed to read manifest");
    }
#ifdef POSIX_FADV_DONTNEED
    ::posix_fadvise(fd_buf, 0, static_cast<off_t>(hdr.manifest_off + hdr.manifest_bytes), POSIX_FADV_DONTNEED);
#endif
    if (xxh64(manifest_buf.data(), manifest_buf.size(), 0) != hdr.manifest_xxh64) {
        return fail("Manifest XXH64 checksum mismatch");
    }

    out.header = hdr;
    out.sections.resize(hdr.num_sections);
    out.layers.resize(hdr.num_layers);
    out.tensors.resize(hdr.num_tensors);
    const uint8_t* mp = manifest_buf.data();
    std::memcpy(out.sections.data(), mp, out.sections.size() * sizeof(PackV6SectionDesc));
    mp += out.sections.size() * sizeof(PackV6SectionDesc);
    std::memcpy(out.layers.data(), mp, out.layers.size() * sizeof(PackV6LayerMeta));
    mp += out.layers.size() * sizeof(PackV6LayerMeta);
    std::memcpy(out.tensors.data(), mp, out.tensors.size() * sizeof(PackV6TensorDesc));

    uint64_t prev_end = hdr.manifest_off + hdr.manifest_bytes;
    uint64_t total_disk_bytes = 0;
    uint64_t total_logical_bytes = 0;
    for (uint32_t s = 0; s < hdr.num_sections; s++) {
        const auto& sec = out.sections[s];
        if ((sec.file_off % PACK_V6_HUGEPAGE_ALIGN) != 0ull ||
            (sec.file_bytes % PACK_V6_DIRECT_ALIGN) != 0ull ||
            sec.logical_bytes > sec.file_bytes ||
            sec.file_off < prev_end ||
            sec.file_off + sec.file_bytes > actual_file_size) {
            return fail("Section alignment/bounds check failed");
        }
        prev_end = sec.file_off + sec.file_bytes;
        total_disk_bytes += sec.file_bytes;
        total_logical_bytes += sec.logical_bytes;
    }
    for (const auto& t : out.tensors) {
        if (t.section_idx >= hdr.num_sections) return fail("Tensor section_idx out of bounds");
        const auto& sec = out.sections[t.section_idx];
        if (t.offset_in_section > sec.logical_bytes || t.byte_len > sec.logical_bytes - t.offset_in_section) {
            return fail("Tensor range exceeds section logical_bytes");
        }
    }

    // Open O_DIRECT fd upfront
    int fd_direct = -1;
    struct ScopedDirectFd {
        int& f;
        ~ScopedDirectFd() { if (f >= 0) { ::close(f); f = -1; } }
    } guard_direct{fd_direct};

    if (opts.io_mode != LoadIoMode::BUFFERED_DONTNEED) {
#ifdef O_DIRECT
        fd_direct = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd_direct < 0) {
            return fail("Failed to open O_DIRECT on " + path + ": " + std::strerror(errno));
        }
#else
        return fail("O_DIRECT not supported on this OS");
#endif
    }

    // Align chunk_bytes (4 KiB) and vmm_slab_bytes (multiple of chunk_bytes & 2 MiB gran)
    const size_t gran = get_host_numa_gran();
    size_t chunk_sz = std::max<size_t>(PACK_V6_DIRECT_ALIGN,
                                       (opts.chunk_bytes + PACK_V6_DIRECT_ALIGN - 1ull) & ~(PACK_V6_DIRECT_ALIGN - 1ull));
    size_t slab_align = std::max(gran, chunk_sz);
    size_t slab_sz = std::max<size_t>(slab_align,
                                      ((opts.vmm_slab_bytes + slab_align - 1u) / slab_align) * slab_align);

    // Reserve contiguous VAs (takes <1 ms total!) or do upfront monolithic alloc if !pipeline
    auto t_alloc0 = Clock::now();
    out.section_bufs.resize(hdr.num_sections);
    std::vector<SlabTask> all_slabs;
    std::vector<std::vector<IoChunk>> sec_chunks(hdr.num_sections);

    bool use_pipelined_vmm = opts.pipeline_alloc_and_hash;
    if (use_pipelined_vmm) {
        for (uint32_t s = 0; s < hdr.num_sections; s++) {
            size_t fbytes = static_cast<size_t>(out.sections[s].file_bytes);
            if (fbytes == 0) continue;
            if (!out.section_bufs[s].reserve_va(fbytes)) {
                if (!opts.allow_managed_fallback) {
                    return fail("HOST_NUMA VMM VA reservation failed for section " + std::to_string(s));
                }
                use_pipelined_vmm = false;
                break;
            }
        }
    }

    if (!use_pipelined_vmm) {
        // Legacy monolithic upfront allocation
        for (uint32_t s = 0; s < hdr.num_sections; s++) {
            size_t fbytes = static_cast<size_t>(out.sections[s].file_bytes);
            if (fbytes == 0) continue;
            if (!out.section_bufs[s].alloc(fbytes, opts.allow_managed_fallback)) {
                return fail("HOST_NUMA VMM allocation failed for section " + std::to_string(s));
            }
        }
    } else {
        // Build slab plan + chunk plan per section
        for (uint32_t s = 0; s < hdr.num_sections; s++) {
            size_t fbytes = static_cast<size_t>(out.sections[s].file_bytes);
            size_t abytes = out.section_bufs[s].alloc_bytes;
            if (fbytes == 0) continue;
            // SEC_EMBED uses 1 monolithic VMM slab so kimi_pack_bridge can zero-copy transfer
            // its single CUmemGenericAllocationHandle directly into HostNumaBuf (0 copy, 0 extra RAM)!
            size_t sec_slab_sz = (out.sections[s].kind == SEC_EMBED) ? abytes : slab_sz;
            uint32_t nslabs = static_cast<uint32_t>((abytes + sec_slab_sz - 1ull) / sec_slab_sz);
            out.section_bufs[s].slabs.resize(nslabs);
            uint32_t ci = 0;
            for (uint32_t sl = 0; sl < nslabs; sl++) {
                size_t soff = size_t(sl) * sec_slab_sz;
                size_t slen = std::min(sec_slab_sz, abytes - soff);
                uint32_t c_start = ci;
                size_t c_end_limit = std::min(soff + slen, fbytes);
                for (size_t coff = soff; coff < c_end_limit; coff += chunk_sz) {
                    size_t clen = std::min(chunk_sz, c_end_limit - coff);
                    sec_chunks[s].push_back({s, ci, coff, clen});
                    ci++;
                }
                all_slabs.push_back({s, sl, soff, slen, c_start, ci - c_start});
            }
        }
        // Map ONLY the first slab so we can probe O_DIRECT -> VMM before launching pipeline!
        if (!all_slabs.empty()) {
            const auto& first = all_slabs[0];
            if (!out.section_bufs[first.sec_idx].map_slab(first.off, first.len,
                                                          out.section_bufs[first.sec_idx].slabs[first.slab_slot])) {
                return fail("Initial HOST_NUMA VMM slab map failed");
            }
        }
    }
    local_stats.alloc_sec = std::chrono::duration<double>(Clock::now() - t_alloc0).count();

    // Probe O_DIRECT directly into VMM
    auto t_io0 = Clock::now();
    bool use_direct_vmm = false;
    bool use_direct_bounce = false;
    if (opts.io_mode != LoadIoMode::BUFFERED_DONTNEED) {
        if (opts.io_mode == LoadIoMode::DIRECT_BOUNCE) {
            use_direct_bounce = true;
        } else {
            uint32_t probe_s = 0;
            while (probe_s < hdr.num_sections && out.sections[probe_s].file_bytes == 0) probe_s++;
            if (probe_s < hdr.num_sections) {
                ssize_t pr = ::pread(fd_direct, out.section_bufs[probe_s].ptr,
                                     PACK_V6_DIRECT_ALIGN,
                                     static_cast<off_t>(out.sections[probe_s].file_off));
                if (pr == static_cast<ssize_t>(PACK_V6_DIRECT_ALIGN)) {
                    use_direct_vmm = true;
                } else {
                    int saved_err = errno;
                    if (opts.io_mode == LoadIoMode::DIRECT_VMM_ONLY) {
                        return fail(std::string("O_DIRECT directly into HOST_NUMA VMM rejected: ") +
                                    std::strerror(saved_err));
                    }
                    use_direct_bounce = true;
                }
            }
        }
    }
    local_stats.used_direct_vmm = use_direct_vmm;
    local_stats.used_direct_bounce = use_direct_bounce;

    // Build chunk lists if non-pipelined
    if (!use_pipelined_vmm) {
        for (uint32_t s = 0; s < hdr.num_sections; s++) {
            uint64_t fbytes = out.sections[s].file_bytes;
            uint32_t ci = 0;
            for (uint64_t off = 0; off < fbytes; off += chunk_sz) {
                size_t len = static_cast<size_t>(std::min<uint64_t>(chunk_sz, fbytes - off));
                sec_chunks[s].push_back({s, ci++, off, len});
            }
        }
    }

    // Per-section chunk completion flags for overlapped streaming XXH64!
    std::vector<std::unique_ptr<std::atomic<uint8_t>[]>> chunk_done(hdr.num_sections);
    for (uint32_t s = 0; s < hdr.num_sections; s++) {
        size_t n = sec_chunks[s].size();
        chunk_done[s].reset(new std::atomic<uint8_t>[n]);
        for (size_t i = 0; i < n; i++) chunk_done[s][i].store(0, std::memory_order_relaxed);
    }

    std::atomic<bool> failed{false};
    std::mutex err_mtx;
    std::string shared_err;
    auto record_fail = [&](const std::string& m) {
        std::lock_guard<std::mutex> lk(err_mtx);
        if (shared_err.empty()) shared_err = m;
        failed.store(true, std::memory_order_release);
    };

    // Ready-chunk queue connecting Stage 1 (VMM alloc) -> Stage 2 (O_DIRECT I/O)
    std::mutex io_mtx;
    std::condition_variable io_cv;
    std::deque<IoChunk> io_ready_q;
    bool alloc_done = false;

    // Wakeup cv connecting Stage 2 (O_DIRECT I/O) -> Stage 3 (Streaming XXH64)
    std::mutex hash_mtx;
    std::condition_variable hash_cv;

    auto notify_all_on_fail = [&]() {
        {
            std::lock_guard<std::mutex> lk(io_mtx);
            alloc_done = true;
        }
        io_cv.notify_all();
        {
            std::lock_guard<std::mutex> lk(hash_mtx);
        }
        hash_cv.notify_all();
    };

    if (!use_pipelined_vmm) {
        for (uint32_t s = 0; s < hdr.num_sections; s++) {
            for (const auto& ch : sec_chunks[s]) io_ready_q.push_back(ch);
        }
        alloc_done = true;
    } else if (!all_slabs.empty()) {
        // Push slab 0's chunks (already mapped during probe!) right away so I/O starts at t=0!
        const auto& sl0 = all_slabs[0];
        for (uint32_t k = 0; k < sl0.num_chunks; k++) {
            io_ready_q.push_back(sec_chunks[sl0.sec_idx][sl0.first_chunk_in_sec + k]);
        }
        if (all_slabs.size() == 1) alloc_done = true;
    } else {
        alloc_done = true;
    }

    // Stage 1: Parallel VMM slab allocator threads (starting from slab 1)
    std::atomic<size_t> next_slab{1};
    std::atomic<uint32_t> active_alloc_workers{0};
    std::vector<std::thread> alloc_workers;
    if (use_pipelined_vmm && all_slabs.size() > 1) {
        uint32_t naw = std::max(1u, std::min<uint32_t>(opts.alloc_threads,
                                                       static_cast<uint32_t>(all_slabs.size() - 1)));
        active_alloc_workers.store(naw, std::memory_order_relaxed);
        alloc_workers.reserve(naw);
        for (uint32_t t = 0; t < naw; t++) {
            alloc_workers.emplace_back([&]() {
                while (!failed.load(std::memory_order_relaxed)) {
                    size_t si = next_slab.fetch_add(1u, std::memory_order_relaxed);
                    if (si >= all_slabs.size()) break;
                    const auto& task = all_slabs[si];
                    VmmSlab slab{};
                    if (!out.section_bufs[task.sec_idx].map_slab(task.off, task.len, slab)) {
                        record_fail("HOST_NUMA VMM map_slab failed on section " + std::to_string(task.sec_idx));
                        notify_all_on_fail();
                        break;
                    }
                    out.section_bufs[task.sec_idx].slabs[task.slab_slot] = slab;
                    {
                        std::lock_guard<std::mutex> lk(io_mtx);
                        for (uint32_t k = 0; k < task.num_chunks; k++) {
                            io_ready_q.push_back(sec_chunks[task.sec_idx][task.first_chunk_in_sec + k]);
                        }
                    }
                    io_cv.notify_all();
                }
                if (active_alloc_workers.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    {
                        std::lock_guard<std::mutex> lk(io_mtx);
                        alloc_done = true;
                    }
                    io_cv.notify_all();
                }
            });
        }
    }

    // Stage 3: Overlapped Streaming XXH64 Verifier threads (1 per non-empty section, chasing Stage 2!)
    std::vector<std::thread> hash_workers;
    if (opts.verify_checksums && opts.pipeline_alloc_and_hash) {
        hash_workers.reserve(hdr.num_sections);
        for (uint32_t s = 0; s < hdr.num_sections; s++) {
            hash_workers.emplace_back([&, s]() {
                const auto& sec = out.sections[s];
                const uint8_t* base = static_cast<const uint8_t*>(out.section_bufs[s].ptr);
                Xxh64Stream hst;
                hst.reset(0);
                size_t nchunks = sec_chunks[s].size();
                for (size_t ci = 0; ci < nchunks; ci++) {
                    if (chunk_done[s][ci].load(std::memory_order_acquire) == 0) {
                        std::unique_lock<std::mutex> lk(hash_mtx);
                        hash_cv.wait(lk, [&]() {
                            return chunk_done[s][ci].load(std::memory_order_acquire) != 0 ||
                                   failed.load(std::memory_order_acquire);
                        });
                    }
                    if (failed.load(std::memory_order_acquire)) return;
                    const auto& ch = sec_chunks[s][ci];
                    if (ch.rel_off < sec.logical_bytes) {
                        size_t hlen = static_cast<size_t>(std::min<uint64_t>(ch.len, sec.logical_bytes - ch.rel_off));
                        hst.update(base + ch.rel_off, hlen);
                    }
                }
                if (!failed.load(std::memory_order_acquire)) {
                    uint64_t got = hst.digest();
                    if (got != sec.xxh64) {
                        record_fail("Section " + std::to_string(s) + " XXH64 checksum mismatch");
                        notify_all_on_fail();
                    }
                }
            });
        }
    }

    // Stage 2: Multi-threaded O_DIRECT DMA workers
    const uint32_t nw = std::max(1u, opts.num_threads);
    std::vector<std::thread> io_workers;
    io_workers.reserve(nw);
    for (uint32_t t = 0; t < nw; t++) {
        io_workers.emplace_back([&]() {
            void* bounce = nullptr;
            if (use_direct_bounce) {
                if (::posix_memalign(&bounce, PACK_V6_DIRECT_ALIGN, chunk_sz) != 0 || !bounce) {
                    record_fail("posix_memalign bounce buffer failed");
                    notify_all_on_fail();
                    return;
                }
            }
            while (!failed.load(std::memory_order_relaxed)) {
                IoChunk ch{};
                {
                    std::unique_lock<std::mutex> lk(io_mtx);
                    io_cv.wait(lk, [&]() {
                        return !io_ready_q.empty() || alloc_done || failed.load(std::memory_order_acquire);
                    });
                    if (failed.load(std::memory_order_acquire)) break;
                    if (io_ready_q.empty()) {
                        if (alloc_done) break;
                        continue;
                    }
                    ch = io_ready_q.front();
                    io_ready_q.pop_front();
                }

                const auto& sec = out.sections[ch.sec_idx];
                uint8_t* dst = static_cast<uint8_t*>(out.section_bufs[ch.sec_idx].ptr) + ch.rel_off;
                uint64_t foff = sec.file_off + ch.rel_off;

                bool ok = false;
                if (use_direct_vmm) {
                    ok = pread_all(fd_direct, dst, ch.len, foff);
                } else if (use_direct_bounce) {
                    ok = pread_all(fd_direct, bounce, ch.len, foff);
                    if (ok) std::memcpy(dst, bounce, ch.len);
                } else {
                    ok = pread_all(fd_buf, dst, ch.len, foff);
#ifdef POSIX_FADV_DONTNEED
                    if (ok) ::posix_fadvise(fd_buf, static_cast<off_t>(foff), static_cast<off_t>(ch.len), POSIX_FADV_DONTNEED);
#endif
                }
                if (!ok) {
                    record_fail("pread failed at offset " + std::to_string(foff) + ": " + std::strerror(errno));
                    notify_all_on_fail();
                    break;
                }
                chunk_done[ch.sec_idx][ch.chunk_idx_in_sec].store(1, std::memory_order_release);
                if (opts.verify_checksums && opts.pipeline_alloc_and_hash) {
                    std::lock_guard<std::mutex> lk(hash_mtx);
                    hash_cv.notify_all();
                }
            }
            if (bounce) std::free(bounce);
        });
    }

    for (auto& w : alloc_workers) w.join();
    for (auto& w : io_workers) w.join();
    // Wake hash threads in case of any late exit
    hash_cv.notify_all();
    for (auto& w : hash_workers) w.join();

    if (failed.load(std::memory_order_acquire)) {
        return fail(shared_err.empty() ? "Pipeline load failure" : shared_err);
    }

    // Non-pipelined post-I/O section verification (when pipeline_alloc_and_hash == false)
    if (opts.verify_checksums && !opts.pipeline_alloc_and_hash) {
        std::vector<std::thread> hw;
        hw.reserve(hdr.num_sections);
        for (uint32_t s = 0; s < hdr.num_sections; s++) {
            hw.emplace_back([&, s]() {
                const auto& sec = out.sections[s];
                if (xxh64(out.section_bufs[s].ptr, sec.logical_bytes, 0) != sec.xxh64) {
                    record_fail("Section " + std::to_string(s) + " XXH64 checksum mismatch");
                }
            });
        }
        for (auto& w : hw) w.join();
        if (failed.load(std::memory_order_acquire)) return fail(shared_err);
    }

    // Optional per-tensor parallel verification
    if (opts.verify_checksums && opts.verify_tensor_hashes && !out.tensors.empty()) {
        std::atomic<size_t> next_t{0};
        uint32_t tnw = std::max(1u, std::min<uint32_t>(opts.num_threads, static_cast<uint32_t>(out.tensors.size())));
        std::vector<std::thread> tw;
        tw.reserve(tnw);
        for (uint32_t i = 0; i < tnw; i++) {
            tw.emplace_back([&]() {
                while (!failed.load(std::memory_order_relaxed)) {
                    size_t ti = next_t.fetch_add(1u, std::memory_order_relaxed);
                    if (ti >= out.tensors.size()) break;
                    const auto& td = out.tensors[ti];
                    const void* p = out.tensor_ptr(td);
                    if (!p || xxh64(p, td.byte_len, 0) != td.xxh64) {
                        record_fail(std::string("Tensor ") + td.name + " XXH64 checksum mismatch");
                        break;
                    }
                }
            });
        }
        for (auto& w : tw) w.join();
        if (failed.load(std::memory_order_acquire)) return fail(shared_err);
    }

    local_stats.io_and_hash_sec = std::chrono::duration<double>(Clock::now() - t_io0).count();
    local_stats.total_sec = std::chrono::duration<double>(Clock::now() - t_total0).count();
    local_stats.bytes_read = total_disk_bytes;
    local_stats.logical_bytes = total_logical_bytes;
    local_stats.effective_gbps = (double(total_disk_bytes) / 1e9) / std::max(local_stats.io_and_hash_sec, 1e-9);
    local_stats.total_gbps = (double(total_disk_bytes) / 1e9) / std::max(local_stats.total_sec, 1e-9);
    read_proc_meminfo_kb(local_stats.mem_avail_after_kb, local_stats.cached_after_kb);

    if (stats) *stats = local_stats;
    return true;
}

}  // namespace kimi_v6
