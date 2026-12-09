// z2b_dense.cu — Default-mode lossless Z2B-MXFP8 dense weights: registry, launch hooks, decode scratch, boot check.
//
//   * Registry: compressed tensors keep their original MXFP8 pointers as lookup keys (the MXFP8 slabs are
//     released at boot), so every call site keeps passing LoadedLayer pointers.
//   * Decode GEMV hook: Z2B segments run on launch_z2b_mxfp8_gemv_multi (0 ULP vs the MXFP8 kernel), the
//     remaining segments on the MXFP8 kernel. Explicit 17..64 rows (wide verification) use the multi-tile Z2B
//     kernel, which decodes every weight fragment once for all row tiles.
//   * Prefill GEMM hook (M < 256): a GEMM that decodes the Z2B panels into its SMEM B tiles (no MXFP8 copy).
//   * Repack hook: prefill_v7 repacks decode Z2B straight into the repacked layout (no MXFP8 copy).
//   * Materialize hook: the remaining prefill / wide-GEMM consumers of L1 tiles get an exact MXFP8 copy (tiles +
//     UE8M0 scales) decoded into a per-stream scratch.
//   * Prefetch hook: decode L2 prefetches of a Z2B key are pointed at its panel records.
// Format and kernels: include/kimi_z2b_mxfp8.h, src/kernels_z2b_mxfp8.cu. Hooks: include/kimi_z2b_hooks.cuh.
#include "kimi_kernels.cuh"
#include "kimi_z2b_hooks.cuh"
#include "kimi_z2b_mxfp8_cuda.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <shared_mutex>
#include <vector>

namespace kimi {

namespace {

using kimi_z2b::Z2bView;

constexpr uint32_t kMaxSplitSegs = 64u;  // segments one launch_mxfp8_gemv_multi call may split
constexpr uint32_t kMaxMatSegs   = 8u;   // segments one materialize call may decode
constexpr size_t   kMinScratch   = kZ2bDecodeScratchBytes;
constexpr uint32_t kFusedGemmMaxM = 256u;  // prefill_gemm hook: rows below this run the fused Z2B GEMM

inline size_t align256(size_t v) { return (v + 255ull) & ~size_t(255); }

// Bytes of the exact MXFP8 copy (L1 tiles, then UE8M0 scales) of `rows` rows.
inline size_t l1_copy_bytes(uint32_t rows, uint32_t K) {
    return align256(size_t(rows) * K) + align256((size_t(rows) * K) >> 5u);
}

struct Entry {
    uintptr_t kw;
    uintptr_t ks;
    Z2bView   v;
};

// Readers (launch hooks) take the shared lock; claim, register and unregister take it exclusively. The Z2B blobs
// an entry points to belong to the owner and outlive its entries.
struct Registry {
    std::shared_mutex  mu;
    const void*        owner = nullptr;
    std::vector<Entry> entries;  // sorted by kw, non-overlapping
};

Registry& registry() {
    static Registry r;
    return r;
}

struct StreamScratch {
    cudaStream_t st;
    uint8_t*     ptr;
    size_t       cap;
};

// Guards the scratch list. Never held while acquiring the registry lock (lock order: registry, then scratch).
std::mutex& scratch_mutex() {
    static std::mutex m;
    return m;
}

std::vector<StreamScratch>& scratches() {
    static std::vector<StreamScratch> v;
    return v;
}

struct DeviceBuf {
    uint8_t* p = nullptr;
    DeviceBuf() = default;
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    ~DeviceBuf() { if (p) cudaFree(p); }
    uint8_t* release() { uint8_t* r = p; p = nullptr; return r; }
};

bool capturing(cudaStream_t st) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone;
}

// Scratch of `st` with at least `need` bytes, allocated or grown outside capture. On allocation failure the CUDA
// error stays set so the caller's failure path reports it.
uint8_t* scratch_for_stream(cudaStream_t st, size_t need) {
    std::lock_guard<std::mutex> lk(scratch_mutex());
    auto& list = scratches();
    StreamScratch* sc = nullptr;
    for (auto& e : list) {
        if (e.st == st) { sc = &e; break; }
    }
    if (sc && sc->cap >= need) return sc->ptr;
    if (capturing(st)) return nullptr;  // a graph must never record a pointer that a later growth frees
    if (!sc) list.reserve(list.size() + 1u);  // the push_back below cannot throw after the allocation
    if (sc && sc->ptr) {
        if (cudaStreamSynchronize(st) != cudaSuccess) return nullptr;  // queued kernels may still read it
        cudaFree(sc->ptr);
        sc->ptr = nullptr;
        sc->cap = 0u;
    }
    const size_t cap = std::max(need, kMinScratch);
    DeviceBuf buf;
    if (cudaMalloc(&buf.p, cap) != cudaSuccess) {
        buf.p = nullptr;
        std::fprintf(stderr, "[z2b] decode scratch cudaMalloc(%zu B) on stream %p failed: %s\n",
                     cap, static_cast<void*>(st), cudaGetErrorString(cudaPeekAtLastError()));
        return nullptr;
    }
    if (sc) {
        sc->ptr = buf.release();
        sc->cap = cap;
        return sc->ptr;
    }
    list.push_back({st, buf.p, cap});
    return buf.release();
}

// Entry containing address p, or nullptr. Caller holds registry().mu.
const Entry* find_locked(const Registry& reg, uintptr_t p) {
    const auto& r = reg.entries;
    auto it = std::upper_bound(r.begin(), r.end(), p, [](uintptr_t v, const Entry& e) { return v < e.kw; });
    if (it == r.begin()) return nullptr;
    --it;
    return (p < it->kw + uint64_t(it->v.N) * it->v.K) ? &*it : nullptr;
}

// Caller holds registry().mu (shared or exclusive).
int resolve_locked(const Registry& reg, const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K, Z2bView* out) {
    if (reg.entries.empty() || !w) return 0;
    const Entry* e = find_locked(reg, reinterpret_cast<uintptr_t>(w));
    if (!e) return 0;
    const uint64_t off = reinterpret_cast<uintptr_t>(w) - e->kw;
    if (K != e->v.K || (off % (8ull * K)) != 0ull || rows == 0u || (rows & 7u) != 0u) return -1;
    const uint64_t r0 = off / K;
    if (r0 + rows > e->v.N) return -1;
    if (reinterpret_cast<uintptr_t>(s) != e->ks + r0 * (K >> 5u)) return -1;
    *out = kimi_z2b::z2b_subview(e->v, uint32_t(r0), rows);
    return 1;
}

bool materialize_impl(const uint8_t** w, const uint8_t** s, const uint32_t* rows, uint32_t count, uint32_t K,
                      cudaStream_t stream) {
    if (count == 0u) return true;
    if (count > kMaxMatSegs) {
        std::fprintf(stderr, "[z2b] materialize: %u segments > %u\n", count, kMaxMatSegs);
        return false;
    }
    Z2bView v[kMaxMatSegs];
    int kind[kMaxMatSegs] = {};
    size_t need = 0u;
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        for (uint32_t i = 0u; i < count; i++) {
            kind[i] = resolve_locked(reg, w[i], s[i], rows[i], K, &v[i]);
            if (kind[i] < 0) {
                std::fprintf(stderr, "[z2b] materialize: misaligned Z2B key w=%p s=%p rows=%u K=%u\n",
                             static_cast<const void*>(w[i]), static_cast<const void*>(s[i]), rows[i], K);
                return false;
            }
            if (kind[i] > 0) need += l1_copy_bytes(rows[i], K);
        }
    }
    if (need == 0u) return true;
    if (capturing(stream)) {
        std::fprintf(stderr, "[z2b] materialize: the Z2B -> MXFP8 decode cannot be recorded into a CUDA graph "
                     "(stream %p is capturing)\n", static_cast<void*>(stream));
        return false;
    }
    uint8_t* base = scratch_for_stream(stream, need);
    if (!base) return false;
    size_t off = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        if (kind[i] == 0) continue;
        uint8_t* wd = base + off;
        uint8_t* sd = wd + align256(size_t(rows[i]) * K);
        if (!launch_z2b_mxfp8_decode_l1(v[i], wd, sd, stream) || cudaGetLastError() != cudaSuccess) return false;
        w[i] = wd;
        s[i] = sd;
        off += l1_copy_bytes(rows[i], K);
    }
    return true;
}

void prefetch_impl(const void** p, uint32_t* bytes) {
    Registry& reg = registry();
    std::shared_lock<std::shared_mutex> lk(reg.mu);
    if (reg.entries.empty()) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(*p);
    const Entry* e = find_locked(reg, a);
    if (!e) return;
    // Panel records keep the L1 (row tile, panel) order at 384 of every 512 bytes.
    const uint64_t span = uint64_t(e->v.N) * e->v.K * 3u / 4u;
    const uint64_t off = (a - e->kw) * 3u / 4u;
    *p = reinterpret_cast<const uint8_t*>(e->v.panels) + off;
    *bytes = uint32_t(std::min<uint64_t>(uint64_t(*bytes) * 3u / 4u, span - off));
}

Z2bSplit split_fail(cudaError_t err, const char* what, uint32_t N, uint32_t K, uint32_t m) {
    latch_launch_error(err != cudaSuccess ? err : cudaErrorInvalidValue);
    std::fprintf(stderr, "[z2b] decode GEMV not launched: %s (N=%u K=%u M=%u, %s)\n", what, N, K, m,
                 cudaGetErrorString(err));
    return Z2bSplit::kFailed;
}

// Up to 16 rows (or d_state-driven rows), or explicit 17..64 rows (wide verification, multi-tile kernel): every
// row gets exactly the MXFP8 kernel's result.
cudaError_t launch_z2b_rows(const uint8_t* xq, const uint8_t* xs, const Z2bSeg* zs, uint32_t nz, uint32_t K,
                            const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    if (!launch_z2b_mxfp8_gemv_multi(xq, xs, zs, nz, K, d_state, explicit_m, stream)) return cudaErrorInvalidValue;
    return cudaGetLastError();
}

Z2bSplit split_gemv_impl(const uint8_t* xq, const uint8_t* xs, const Fp8Seg* segs, uint32_t num_segs, uint32_t K,
                         const KimiStepState* d_state, uint32_t explicit_m, const RdmaQuarterHook* rdma,
                         cudaStream_t stream) {
    Z2bSeg zs[kMaxSplitSegs];
    Fp8Seg f8[kMaxSplitSegs];
    uint32_t nz = 0u, n8 = 0u;
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        if (reg.entries.empty()) return Z2bSplit::kNotZ2b;
        for (uint32_t i = 0u; i < num_segs; i++) {
            Z2bView v{};
            const int kind = resolve_locked(reg, segs[i].w, segs[i].s, segs[i].N, K, &v);
            if (kind < 0) return split_fail(cudaErrorInvalidValue, "misaligned Z2B key", segs[i].N, K, explicit_m);
            if (kind > 0 && num_segs > kMaxSplitSegs) {
                return split_fail(cudaErrorInvalidValue, "too many segments", segs[i].N, K, explicit_m);
            }
            if (num_segs > kMaxSplitSegs) continue;
            if (kind > 0) zs[nz++] = Z2bSeg{v, segs[i].out};
            else          f8[n8++] = segs[i];
        }
    }
    if (nz == 0u) return Z2bSplit::kNotZ2b;
    if (rdma && rdma->stage_buf) {
        return split_fail(cudaErrorNotSupported, "RDMA quarter staging is not supported on Z2B weights",
                          zs[0].w.N, K, explicit_m);
    }
    const cudaError_t err = launch_z2b_rows(xq, xs, zs, nz, K, d_state, explicit_m, stream);
    if (err != cudaSuccess) return split_fail(err, "Z2B GEMV launch failed", zs[0].w.N, K, explicit_m);
    if (n8 > 0u && !launch_mxfp8_gemv_multi(xq, xs, f8, n8, K, d_state, explicit_m, rdma, stream, false)) {
        return split_fail(cudaErrorInvalidValue, "MXFP8 remainder launch failed", f8[0].N, K, explicit_m);
    }
    return Z2bSplit::kLaunched;
}

// Fused prefill GEMM below kFusedGemmMaxM rows: the weights are read once, compressed, and decoded into SMEM. At
// 256 rows and above the prefill paths repack (repack_v7_impl) or fall back to the scratch decode.
Z2bSplit prefill_gemm_impl(const uint8_t* xq, const uint8_t* xs, const L1GemmTarget* t, uint32_t count, uint32_t M,
                           uint32_t K, cudaStream_t stream) {
    if (M == 0u || M >= kFusedGemmMaxM || count == 0u || count > kZ2bGemmMaxSegs || !t) return Z2bSplit::kNotZ2b;
    // The fused GEMM reads each activation scale pair as one uint16; byte-aligned scales keep the caller's
    // scratch-decode path (its previous behavior) instead of failing.
    if ((reinterpret_cast<uintptr_t>(xs) & 1u) != 0u) return Z2bSplit::kNotZ2b;
    Z2bGemmSeg zs[kZ2bGemmMaxSegs];
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        if (reg.entries.empty()) return Z2bSplit::kNotZ2b;
        for (uint32_t i = 0u; i < count; i++) {
            const int kind = resolve_locked(reg, t[i].w, t[i].s, t[i].rows, K, &zs[i].w);
            if (kind == 0) return Z2bSplit::kNotZ2b;  // MXFP8 (or mixed): the caller's path handles every target
            if (kind < 0) {
                latch_launch_error(cudaErrorInvalidValue);
                std::fprintf(stderr, "[z2b] prefill GEMM: misaligned Z2B key w=%p rows=%u K=%u\n",
                             static_cast<const void*>(t[i].w), t[i].rows, K);
                return Z2bSplit::kFailed;
            }
            zs[i].out = t[i].out;
            zs[i].ld = t[i].ld;
        }
    }
    if (!launch_z2b_mxfp8_prefill_gemm(xq, xs, zs, count, M, K, stream)) {
        latch_launch_error(cudaErrorInvalidValue);
        return Z2bSplit::kFailed;
    }
    if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
        latch_launch_error(err);
        return Z2bSplit::kFailed;
    }
    return Z2bSplit::kLaunched;
}

int repack_v7_impl(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K, uint2* d_w, uint16_t* d_s,
                   cudaStream_t stream) {
    Z2bView v{};
    int kind;
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        kind = resolve_locked(reg, w, s, rows, K, &v);
    }
    if (kind == 0) return 0;
    if (kind < 0) {
        latch_launch_error(cudaErrorInvalidValue);
        std::fprintf(stderr, "[z2b] repack: misaligned Z2B key w=%p rows=%u K=%u\n", static_cast<const void*>(w), rows,
                     K);
        return -1;
    }
    if (!launch_z2b_mxfp8_decode_v7(v, d_w, d_s, stream)) {  // rejects a destination that is not 16 B aligned
        latch_launch_error(cudaErrorInvalidValue);
        return -1;
    }
    if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
        latch_launch_error(err);
        return -1;
    }
    return 1;
}

void install_hooks() {
    Z2bHooks& h = z2b_hooks();
    h.materialize.store(&materialize_impl, std::memory_order_release);
    h.split_gemv.store(&split_gemv_impl, std::memory_order_release);
    h.prefetch.store(&prefetch_impl, std::memory_order_release);
    h.prefill_gemm.store(&prefill_gemm_impl, std::memory_order_release);
    h.repack_v7.store(&repack_v7_impl, std::memory_order_release);
}

void clear_hooks() {
    Z2bHooks& h = z2b_hooks();
    h.repack_v7.store(nullptr, std::memory_order_release);
    h.prefill_gemm.store(nullptr, std::memory_order_release);
    h.prefetch.store(nullptr, std::memory_order_release);
    h.split_gemv.store(nullptr, std::memory_order_release);
    h.materialize.store(nullptr, std::memory_order_release);
}

// Byte-exact comparison of n bytes; a and b are 16 B aligned and n % 16 == 0 on the vector path.
__global__ __launch_bounds__(256)
void z2b_cmp_u4_kernel(const uint4* __restrict__ a, const uint4* __restrict__ b, uint64_t n4, uint32_t* bad) {
    uint32_t diff = 0u;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint4 x = a[i], y = b[i];
        diff |= (x.x ^ y.x) | (x.y ^ y.y) | (x.z ^ y.z) | (x.w ^ y.w);
    }
    if (diff) atomicOr(bad, 1u);
}

__global__ __launch_bounds__(256)
void z2b_cmp_u8_kernel(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, uint64_t n, uint32_t* bad) {
    uint32_t diff = 0u;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        diff |= uint32_t(a[i] ^ b[i]);
    }
    if (diff) atomicOr(bad, 1u);
}

bool launch_cmp(const uint8_t* a, const uint8_t* b, uint64_t n, uint32_t* bad, cudaStream_t st) {
    if (n == 0u) return true;
    const bool vec = ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | n) & 15u) == 0u;
    const uint64_t items = vec ? n / 16u : n;
    const uint32_t grid = uint32_t(std::min<uint64_t>((items + 255u) / 256u, 1024u));
    if (vec) {
        z2b_cmp_u4_kernel<<<grid, 256, 0, st>>>(reinterpret_cast<const uint4*>(a), reinterpret_cast<const uint4*>(b),
                                                items, bad);
    } else {
        z2b_cmp_u8_kernel<<<grid, 256, 0, st>>>(a, b, n, bad);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

// ============================================================================
// Public API
// ============================================================================
bool z2b_active() {
    Registry& reg = registry();
    std::shared_lock<std::shared_mutex> lk(reg.mu);
    return reg.owner != nullptr;
}

int z2b_resolve(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K, Z2bView* out) {
    Registry& reg = registry();
    std::shared_lock<std::shared_mutex> lk(reg.mu);
    return resolve_locked(reg, w, s, rows, K, out);
}

size_t z2b_l1_decode_bytes(const uint8_t* const* w, const uint8_t* const* s, const uint32_t* rows, uint32_t count,
                           uint32_t K) {
    if (count == 0u) return 0u;
    if (!w || !s || !rows) return kZ2bDecodeBytesInvalid;
    Registry& reg = registry();
    std::shared_lock<std::shared_mutex> lk(reg.mu);
    uint64_t need = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        Z2bView v{};
        const int kind = resolve_locked(reg, w[i], s[i], rows[i], K, &v);
        if (kind == 0) continue;                       // plain MXFP8: nothing to decode
        if (kind < 0) return kZ2bDecodeBytesInvalid;   // misaligned / mismatched key: never size from caller dims
        // Size from the registry's validated view (N rows of K), 64-bit and overflow-checked.
        if (!kimi_z2b::z2b_shape_ok(v.N, v.K)) return kZ2bDecodeBytesInvalid;
        const uint64_t tiles = uint64_t(v.N) * uint64_t(v.K);  // < 2^64: both factors are 32-bit
        const uint64_t bytes = align256(size_t(tiles)) + align256(size_t(tiles >> 5u));
        if (bytes < tiles || need > UINT64_MAX - bytes) return kZ2bDecodeBytesInvalid;
        need += bytes;
    }
    return (need >= uint64_t(kZ2bDecodeBytesInvalid)) ? kZ2bDecodeBytesInvalid : size_t(need);
}

bool z2b_claim(const void* owner) {
    if (!owner) return false;
    Registry& reg = registry();
    std::unique_lock<std::shared_mutex> lk(reg.mu);
    if (reg.owner && reg.owner != owner) {
        std::fprintf(stderr, "[z2b] another engine owns the Z2B registry in this process; keeping MXFP8 weights\n");
        return false;
    }
    reg.owner = owner;
    install_hooks();
    return true;
}

bool z2b_register(const void* owner, const uint8_t* key_w, const uint8_t* key_s, const Z2bView& v) {
    if (!owner || !key_w || !key_s || !v.panels || !v.esc || !v.b || !v.scale || (v.scale4 && !v.rbase) ||
        !kimi_z2b::z2b_shape_ok(v.N, v.K)) {
        return false;
    }
    Registry& reg = registry();
    std::unique_lock<std::shared_mutex> lk(reg.mu);
    if (reg.owner != owner) return false;
    auto& r = reg.entries;
    const uintptr_t kw = reinterpret_cast<uintptr_t>(key_w);
    const uint64_t span = uint64_t(v.N) * v.K;
    for (const auto& e : r) {
        if (kw < e.kw + uint64_t(e.v.N) * e.v.K && e.kw < kw + span) return false;  // overlapping keys
    }
    const Entry entry{kw, reinterpret_cast<uintptr_t>(key_s), v};
    r.insert(std::upper_bound(r.begin(), r.end(), kw, [](uintptr_t x, const Entry& e) { return x < e.kw; }),
             entry);  // may throw bad_alloc before anything changed; callers treat that as a failed boot
    return true;
}

uint8_t* z2b_scratch(const void* owner, cudaStream_t stream, size_t bytes) {
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        if (!owner || reg.owner != owner) return nullptr;
    }
    return scratch_for_stream(stream, bytes);
}

bool z2b_reserve_scratch(const void* owner, cudaStream_t stream, size_t bytes) {
    return z2b_scratch(owner, stream, bytes) != nullptr;
}

void z2b_unregister_all(const void* owner) {
    Registry& reg = registry();
    std::unique_lock<std::shared_mutex> lk(reg.mu);
    if (!owner || reg.owner != owner) return;  // never tear down another engine's registry
    clear_hooks();
    reg.entries.clear();
    reg.entries.shrink_to_fit();
    reg.owner = nullptr;
    std::lock_guard<std::mutex> slk(scratch_mutex());
    if (!scratches().empty()) cudaDeviceSynchronize();  // queued decodes / consumers may still use the scratch
    for (auto& sc : scratches()) {
        if (sc.ptr) cudaFree(sc.ptr);
    }
    scratches().clear();
}

bool launch_z2b_verify_l1(const Z2bView& v, const uint8_t* raw_w, const uint8_t* raw_s, uint8_t* scratch,
                          size_t scratch_bytes, uint32_t* d_bad, cudaStream_t stream) {
    if (!raw_w || !raw_s || !scratch || !d_bad || !kimi_z2b::z2b_shape_ok(v.N, v.K)) return false;
    const uint32_t K = v.K;
    uint32_t chunk = uint32_t(std::min<uint64_t>(v.N, scratch_bytes / (uint64_t(K) + (K >> 5u) + 512u))) & ~7u;
    if (chunk == 0u) return false;
    while (chunk > 8u && l1_copy_bytes(chunk, K) > scratch_bytes) chunk -= 8u;
    if (l1_copy_bytes(chunk, K) > scratch_bytes) return false;
    for (uint32_t r0 = 0u; r0 < v.N; r0 += chunk) {
        const uint32_t rows = std::min(chunk, v.N - r0);
        uint8_t* wd = scratch;
        uint8_t* sd = scratch + align256(size_t(rows) * K);
        if (!launch_z2b_mxfp8_decode_l1(kimi_z2b::z2b_subview(v, r0, rows), wd, sd, stream) ||
            cudaGetLastError() != cudaSuccess ||
            !launch_cmp(wd, raw_w + uint64_t(r0) * K, uint64_t(rows) * K, d_bad, stream) ||
            !launch_cmp(sd, raw_s + uint64_t(r0) * (K >> 5u), uint64_t(rows) * (K >> 5u), d_bad, stream)) {
            return false;
        }
    }
    return true;
}

}  // namespace kimi
