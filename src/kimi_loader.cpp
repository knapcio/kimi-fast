// kimi_loader.cpp — Direct POSIX_FADV_DONTNEED exlr8-v4 -> 2 MiB HOST_NUMA VMM Loader
// Zero OS page-cache bloat, folds layer signs.in/signs.out into native F16 scales,
// transposes down item128 [kb][ob] -> [ob][kb] into contiguous [E, gate|up|down|f16_scales]!
#include "../include/kimi_loader.h"
#if KIMI_DSPARK_FC_W6A8
#include "../dspark_tree/dspark_kernels.cuh"
#endif
#include "../kernels/kda_mla_v5.cuh"

#include <cuda.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <malloc.h>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace kimi {

// ============================================================================
// 1. 2 MiB HOST_NUMA VMM Allocator (exact Pico pattern: 236 GB/s GPU read + ibv_reg_mr!)
// ============================================================================
bool HostNumaBuf::alloc(size_t nbytes) {
    return alloc_cuda(nbytes) == cudaSuccess;
}

cudaError_t HostNumaBuf::alloc_cuda(size_t nbytes) {
    free();
    if (nbytes == 0) return cudaSuccess;
    bytes = nbytes;

    // Ensure CUDA primary context is initialized once (thread-safe!) before VMM cuMemSetAccess!
    static std::once_flag cu_once;
    std::call_once(cu_once, []() {
        cudaFree(0);
        cuInit(0);
    });

    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id = 0;

    size_t gran = KIMI_HUGEPAGE_ALIGN;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS) {
        if (gran < KIMI_HUGEPAGE_ALIGN) gran = KIMI_HUGEPAGE_ALIGN;
        alloc_bytes = (nbytes + gran - 1) & ~(gran - 1);
        CUmemGenericAllocationHandle handle = 0;
        if (cuMemCreate(&handle, alloc_bytes, &prop, 0) == CUDA_SUCCESS) {
            CUdeviceptr dptr = 0;
            if (cuMemAddressReserve(&dptr, alloc_bytes, gran, 0, 0) == CUDA_SUCCESS) {
                if (cuMemMap(dptr, alloc_bytes, 0, handle, 0) == CUDA_SUCCESS) {
                    CUmemAccessDesc access[2]{};
                    access[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access[0].location.id = 0;
                    access[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access[1].location.type = CU_MEM_LOCATION_TYPE_HOST;
                    access[1].location.id = 0;
                    access[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    if (cuMemSetAccess(dptr, alloc_bytes, access, 2) == CUDA_SUCCESS) {
                        ptr = reinterpret_cast<void*>(dptr);
                        vmm_handle = static_cast<uint64_t>(handle);
                        is_vmm = true;
                        return cudaSuccess;
                    }
                    cuMemUnmap(dptr, alloc_bytes);
                }
                cuMemAddressFree(dptr, alloc_bytes);
            }
            cuMemRelease(handle);
        }
    }

    // Fallback to cudaMallocManaged (CPU + GPU coherent on unified-memory GB10!)
    alloc_bytes = nbytes;
    is_vmm = false;
    const cudaError_t rc = cudaMallocManaged(&ptr, nbytes);
    if (rc != cudaSuccess) {
        ptr = nullptr;
        bytes = alloc_bytes = 0;
    }
    return rc;
}

bool HostNumaBuf::free() {
    if (borrowed) {
        *this = {};
        return true;
    }
    if (!ptr) return true;
    bool ok;
    if (is_vmm) {
        CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr);
        const CUresult unmap = cuMemUnmap(dptr, alloc_bytes);
        const CUresult address = cuMemAddressFree(dptr, alloc_bytes);
        const CUresult release = cuMemRelease(static_cast<CUmemGenericAllocationHandle>(vmm_handle));
        ok = unmap == CUDA_SUCCESS && address == CUDA_SUCCESS && release == CUDA_SUCCESS;
    } else {
        ok = cudaFree(ptr) == cudaSuccess;
    }
    ptr = nullptr;
    bytes = 0;
    alloc_bytes = 0;
    is_vmm = false;
    vmm_handle = 0;
    return ok;
}

bool LoadedDSpark::compact_head(uint32_t row0, uint32_t rows) {
    constexpr uint64_t kFcIn = 35840u, kHidden = 7168u, kMarkovBytes = 163840ull * 512u * 2u;
    if (!loaded || head_dev || fc_sliced() || rows == 0u || uint64_t(row0) + rows > kHidden || !w_fc || !s_fc ||
        !hidden_norm || !final_norm || !markov_w1 || !markov_w2) {
        return false;
    }
    const void* src[8] = {w_fc + uint64_t(row0) * kFcIn, s_fc + uint64_t(row0) * (kFcIn / 32u), hidden_norm,
                          final_norm, conf_w, conf_b, markov_w1, markov_w2};
#if KIMI_DSPARK_FC_W6A8
    if ((row0 & 7u) != 0u || (rows & 7u) != 0u) return false;  // whole 8-row W6 tile groups
    constexpr uint64_t kFcRowBytes = kFcIn / 4u * 3u;
#else
    constexpr uint64_t kFcRowBytes = kFcIn;
#endif
    const uint64_t len[8] = {uint64_t(rows) * kFcRowBytes, uint64_t(rows) * (kFcIn / 32u), kHidden * 2u, kHidden * 2u,
                             conf_w ? 7680u * 2u : 0u, conf_b ? 2u : 0u, kMarkovBytes, kMarkovBytes};
    uint64_t off[8], total = 0ull;
    for (int i = 0; i < 8; i++) {
        off[i] = total;
        total += (len[i] + 255ull) & ~255ull;
    }
    void* arena = nullptr;
    if (cudaMalloc(&arena, total) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    auto* base = static_cast<uint8_t*>(arena);
    bool ok = true;
#if KIMI_DSPARK_FC_W6A8
    // w_fc / s_fc: MXFP8 rows -> W6 tiles + scales in the arena; the other tensors are copied below.
    uint32_t* d_bad = nullptr;
    ok = cudaMalloc(reinterpret_cast<void**>(&d_bad), sizeof(uint32_t)) == cudaSuccess &&
         cudaMemset(d_bad, 0, sizeof(uint32_t)) == cudaSuccess &&
         kimi::dspark::launch_dspark_quant_w6(static_cast<const uint8_t*>(src[0]), static_cast<const uint8_t*>(src[1]),
                                              base + off[0], base + off[1], rows, uint32_t(kFcIn), d_bad, nullptr);
    uint32_t bad = 1u;
    ok = ok && cudaDeviceSynchronize() == cudaSuccess &&
         cudaMemcpy(&bad, d_bad, sizeof(bad), cudaMemcpyDeviceToHost) == cudaSuccess && bad == 0u;
    if (d_bad) cudaFree(d_bad);
    for (int i = 2; i < 8 && ok; i++) {
        if (len[i]) ok = cudaMemcpy(base + off[i], src[i], len[i], cudaMemcpyDefault) == cudaSuccess;
    }
#else
    for (int i = 0; i < 8 && ok; i++) {
        if (len[i]) ok = cudaMemcpy(base + off[i], src[i], len[i], cudaMemcpyDefault) == cudaSuccess;
    }
#endif
    // Device-to-device cudaMemcpy may return before the copy finished: drain it before the sources are released.
    ok = (cudaDeviceSynchronize() == cudaSuccess) && ok;
    if (!ok) {
        (void)cudaGetLastError();
        cudaFree(arena);
        return false;
    }
    auto bf = [&](int i) { return reinterpret_cast<__nv_bfloat16*>(base + off[i]); };
    w_fc        = base + off[0];
    s_fc        = base + off[1];
    hidden_norm = bf(2);
    final_norm  = bf(3);
    conf_w      = conf_w ? bf(4) : nullptr;
    conf_b      = conf_b ? bf(5) : nullptr;
    markov_w1   = bf(6);
    markov_w2   = bf(7);
    fc_row0 = row0;
    fc_rows = rows;
#if KIMI_DSPARK_FC_W6A8
    fc_w6 = true;
#endif
    head_dev = arena;
    head_dev_bytes = total;
    return true;
}

void LoadedDSpark::free() {
    buf.free();
    layer_buf.free();
    if (head_dev) cudaFree(head_dev);
    head_dev = nullptr;
    head_dev_bytes = 0ull;
    fc_row0 = 0u;
    fc_rows = 7168u;
#if KIMI_DSPARK_FC_W6A8
    fc_w6 = false;
#endif
    loaded = false;
}

// ============================================================================
// 2. Minimal Zero-Dependency Safetensors Header Parser + DONTNEED Streaming Reader
// ============================================================================
namespace {

void skip_ws(const char* s, size_t len, size_t& i) {
    while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
}

bool parse_json_str(const char* s, size_t len, size_t& i, std::string& out) {
    skip_ws(s, len, i);
    if (i >= len || s[i] != '"') return false;
    i++;
    out.clear();
    while (i < len && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < len) { i++; out.push_back(s[i++]); }
        else out.push_back(s[i++]);
    }
    if (i >= len || s[i] != '"') return false;
    i++;
    return true;
}

bool parse_json_u64(const char* s, size_t len, size_t& i, uint64_t& out) {
    skip_ws(s, len, i);
    if (i >= len || s[i] < '0' || s[i] > '9') return false;
    uint64_t v = 0;
    while (i < len && s[i] >= '0' && s[i] <= '9') v = v * 10 + uint64_t(s[i++] - '0');
    out = v;
    return true;
}

void skip_json_val(const char* s, size_t len, size_t& i) {
    skip_ws(s, len, i);
    if (i >= len) return;
    if (s[i] == '"') { std::string tmp; parse_json_str(s, len, i, tmp); return; }
    if (s[i] == '{' || s[i] == '[') {
        char open = s[i], close = (open == '{') ? '}' : ']';
        int depth = 1; i++;
        while (i < len && depth > 0) {
            if (s[i] == '"') { std::string tmp; parse_json_str(s, len, i, tmp); continue; }
            if (s[i] == open) depth++;
            else if (s[i] == close) depth--;
            i++;
        }
        return;
    }
    while (i < len && s[i] != ',' && s[i] != '}' && s[i] != ']') i++;
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_f16_bits(float f) {
    __half_raw r = __float2half(f);
    return r.x;
}

inline float f16_bits_to_f32(uint16_t b) {
    __half_raw r;
    r.x = b;
    return __half2float(__half(r));
}

inline uint8_t cpu_float_to_e4m3(float v) {
    if (std::isnan(v)) return 0x7Fu;
    if (v > 448.0f) v = 448.0f;
    if (v < -448.0f) v = -448.0f;
    uint8_t sign = std::signbit(v) ? 0x80u : 0u;
    float a = std::fabs(v);
    if (a == 0.0f) return sign;
    // Subnormal range: [0, 2^-6) where step = 2^-9 = 1/512; round to nearest-even BEFORE zero check!
    if (a < std::ldexp(1.0f, -6)) {
        int mant = int(std::nearbyint(a * 512.0f));
        if (mant <= 0) return sign;
        if (mant >= 8) return sign | (1u << 3u);
        return sign | uint8_t(mant);
    }
    int exp;
    float m = std::frexp(a, &exp);  // a = m * 2^exp, m in [0.5, 1)
    int e_biased = (exp - 1) + 7;
    int mant = int(std::nearbyint((m * 2.0f - 1.0f) * 8.0f));
    if (mant == 8) { mant = 0; e_biased++; }
    if (e_biased > 15 || (e_biased == 15 && mant > 6)) { e_biased = 15; mant = 6; }  // 448.0 max finite E4M3
    return sign | uint8_t((e_biased << 3) | (mant & 7));
}

}  // namespace

bool StFile::open(const std::string& p) {
    close();
    path = p;
    fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) return false;

    uint64_t hdr_len = 0;
    if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len > (64ull << 20)) {
        close();
        return false;
    }
    std::string json(hdr_len, '\0');
    if (::pread(fd, json.data(), hdr_len, 8) != ssize_t(hdr_len)) {
        close();
        return false;
    }
    data_base = 8ull + hdr_len;

    size_t i = 0;
    skip_ws(json.data(), hdr_len, i);
    if (i >= hdr_len || json[i] != '{') { close(); return false; }
    i++;
    while (i < hdr_len) {
        skip_ws(json.data(), hdr_len, i);
        if (i < hdr_len && json[i] == '}') break;
        std::string key;
        if (!parse_json_str(json.data(), hdr_len, i, key)) break;
        skip_ws(json.data(), hdr_len, i);
        if (i < hdr_len && json[i] == ':') i++;
        if (key == "__metadata__") {
            skip_json_val(json.data(), hdr_len, i);
        } else {
            skip_ws(json.data(), hdr_len, i);
            if (i >= hdr_len || json[i] != '{') { skip_json_val(json.data(), hdr_len, i); }
            else {
                i++;
                StTensor t{};
                while (i < hdr_len) {
                    skip_ws(json.data(), hdr_len, i);
                    if (i < hdr_len && json[i] == '}') { i++; break; }
                    std::string fk;
                    if (!parse_json_str(json.data(), hdr_len, i, fk)) break;
                    skip_ws(json.data(), hdr_len, i);
                    if (i < hdr_len && json[i] == ':') i++;
                    if (fk == "dtype") {
                        parse_json_str(json.data(), hdr_len, i, t.dtype);
                    } else if (fk == "shape" || fk == "data_offsets") {
                        skip_ws(json.data(), hdr_len, i);
                        if (i < hdr_len && json[i] == '[') {
                            i++;
                            std::vector<uint64_t> arr;
                            while (i < hdr_len) {
                                skip_ws(json.data(), hdr_len, i);
                                if (i < hdr_len && json[i] == ']') { i++; break; }
                                uint64_t v = 0;
                                if (!parse_json_u64(json.data(), hdr_len, i, v)) { close(); return false; }
                                arr.push_back(v);
                                skip_ws(json.data(), hdr_len, i);
                                if (i < hdr_len && json[i] == ',') i++;
                            }
                            if (fk == "shape") t.shape = std::move(arr);
                            else if (arr.size() == 2) { t.off_begin = arr[0]; t.off_end = arr[1]; }
                        }
                    } else {
                        skip_json_val(json.data(), hdr_len, i);
                    }
                    skip_ws(json.data(), hdr_len, i);
                    if (i < hdr_len && json[i] == ',') i++;
                }
                tensors.emplace(std::move(key), std::move(t));
            }
        }
        skip_ws(json.data(), hdr_len, i);
        if (i < hdr_len && json[i] == ',') i++;
    }
    return true;
}

void StFile::close() {
    if (fd >= 0) {
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        fd = -1;
    }
    tensors.clear();
}

bool StFile::read_range(const StTensor& t, uint64_t rel_off, void* dst, size_t len) const {
    if (fd < 0) return false;
    if (t.off_end < t.off_begin) return false;
    uint64_t tlen = t.off_end - t.off_begin;
    if (rel_off > tlen || len > size_t(tlen - rel_off)) return false;
    uint64_t file_off = data_base + t.off_begin + rel_off;
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t rem = len;
    uint64_t cur = file_off;
    while (rem > 0) {
        ssize_t got = ::pread(fd, p, rem, cur);
        if (got <= 0) return false;
        p += got;
        cur += uint64_t(got);
        rem -= size_t(got);
    }
    // Immediately drop read pages from OS page cache so 128 GB Sparks NEVER bloat RAM!
    posix_fadvise(fd, file_off, len, POSIX_FADV_DONTNEED);
    return true;
}

bool StFile::read_all(const std::string& name, std::vector<uint8_t>& out) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) return false;
    size_t len = size_t(it->second.off_end - it->second.off_begin);
    out.resize(len);
    return read_range(it->second, 0, out.data(), len);
}

// ============================================================================
// 3. Direct BF16 -> L1 Tile-Packed MXFP8 Quantizer
// ============================================================================
void Exlr8Loader::quantize_bf16_to_l1_mxfp8(
    const uint16_t* bf16_src, uint32_t N, uint32_t K,
    uint8_t* dst_l1_w, uint8_t* dst_scales)
{
    const uint32_t KB = K >> 5u;
    const uint32_t P  = K >> 6u;
    for (uint32_t n = 0; n < N; n++) {
        const uint16_t* row = bf16_src + uint64_t(n) * K;
        uint8_t* srow = dst_scales + uint64_t(n) * KB;
        for (uint32_t p = 0; p < P; p++) {
            uint64_t tidx = uint64_t(n >> 3u) * P + p;
            uint8_t* tile_row = dst_l1_w + tidx * 512ull + uint64_t(n & 7u) * 64ull;
            for (uint32_t half = 0; half < 2; half++) {
                uint32_t kb = 2u * p + half;
                const uint16_t* blk = row + kb * 32u;
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    vals[i] = bf16_bits_to_f32(blk[i]);
                    amax = std::max(amax, std::fabs(vals[i]));
                }
                float v = std::max(amax, 1e-4f) * (1.0f / 448.0f);
                uint32_t ub;
                std::memcpy(&ub, &v, 4);
                uint32_t sb = ((ub >> 23u) & 0xFFu) + ((ub & 0x7FFFFFu) != 0u);
                if (sb > 254u) sb = 254u;
                srow[kb] = static_cast<uint8_t>(sb);
                uint32_t inv_bits = (254u - sb) << 23u;
                float inv;
                std::memcpy(&inv, &inv_bits, 4);
                for (int i = 0; i < 32; i++) {
                    tile_row[half * 32u + i] = cpu_float_to_e4m3(vals[i] * inv);
                }
            }
        }
    }
}

// ============================================================================
// 4. Exlr8Loader — Real Layer Loader (Dense + Contiguous TP6 MoE + Shared k2)
// ============================================================================
Exlr8Loader::Exlr8Loader(const std::string& model_dir, uint32_t rank, uint32_t world_size)
    : model_dir_(model_dir), rank_(rank), world_(world_size) {
    // Keep glibc heap arenas lean so temporary vectors return pages immediately to OS
    mallopt(M_MMAP_THRESHOLD, 8 * 1024 * 1024);
}

bool Exlr8Loader::load_dense_weights(uint32_t layer_idx, LoadedLayer& out) {
    out.layer_idx = layer_idx;
    out.is_mla = ((layer_idx + 1u) % 4u == 0u) || (layer_idx + 1u == KIMI_NUM_LAYERS);
    out.is_dense_ffn = (layer_idx == 0u);

    char path[512];
    std::snprintf(path, sizeof(path), "%s/dense/exlr8-dense-%03u.safetensors", model_dir_.c_str(), layer_idx);
    StFile df;
    if (!df.open(path)) {
        std::fprintf(stderr, "[kimi_loader] Failed to open %s\n", path);
        return false;
    }

    // Tight per-layer dense arena in 2 MiB HOST_NUMA VMM:
    //   Layer 0 (Dense FFN): ~204 MiB -> 212 MiB
    //   TP6-sharded MoE dense (world==6): saves ~55 MiB/layer (-4.9 GiB across 92 layers!)
    const bool tp6_moe_dense = (world_ == 6u);
    const size_t dense_arena_sz = out.is_dense_ffn ? (212ull << 20)
        : (tp6_moe_dense ? (out.is_mla ? (82ull << 20) : (90ull << 20))
                         : (out.is_mla ? (132ull << 20) : (140ull << 20)));
    if (!out.dense_buf.alloc(dense_arena_sz)) return false;
    uint8_t* base = static_cast<uint8_t*>(out.dense_buf.ptr);
    size_t cur = 0;
    auto bump = [&](size_t n) -> uint8_t* {
        cur = (cur + 255ull) & ~255ull;
        if (cur + n > dense_arena_sz) {
            std::fprintf(stderr, "[kimi_loader] Layer %u dense arena overflow (%zu + %zu > %zu)\n",
                         layer_idx, cur, n, dense_arena_sz);
            return nullptr;
        }
        uint8_t* p = base + cur;
        cur += n;
        return p;
    };

    auto load_raw_copy = [&](const char* tname, size_t expected_bytes, size_t& bytes_read) -> uint8_t* {
        auto it = df.tensors.find(tname);
        if (it == df.tensors.end()) return nullptr;
        size_t len = size_t(it->second.off_end - it->second.off_begin);
        if (len != expected_bytes) return nullptr;
        uint8_t* p = bump(len);
        if (!p || !df.read_range(it->second, 0, p, len)) return nullptr;
        bytes_read = len;
        return p;
    };

    auto load_bf16_quant_rows = [&](const char* tname, uint32_t row0, uint32_t N, uint32_t K,
                                    uint8_t*& dst_w, uint8_t*& dst_s) -> bool {
        auto it = df.tensors.find(tname);
        if (it == df.tensors.end()) return false;
        std::vector<uint16_t> tmp(uint64_t(N) * K);
        if (!df.read_range(it->second, uint64_t(row0) * K * 2ull, tmp.data(), tmp.size() * 2ull)) return false;
        dst_w = bump(uint64_t(N) * K);
        dst_s = bump(uint64_t(N) * (K >> 5u));
        if (!dst_w || !dst_s) return false;
        quantize_bf16_to_l1_mxfp8(tmp.data(), N, K, dst_w, dst_s);
        return true;
    };

    auto load_bf16_quant_cols = [&](const char* tname, uint32_t N, uint32_t full_K,
                                    uint32_t col0, uint32_t local_K,
                                    uint8_t*& dst_w, uint8_t*& dst_s) -> bool {
        auto it = df.tensors.find(tname);
        if (it == df.tensors.end()) return false;
        std::vector<uint16_t> slice(uint64_t(N) * local_K);
        for (uint32_t r = 0; r < N; r++) {
            if (!df.read_range(it->second, (uint64_t(r) * full_K + col0) * 2ull,
                               slice.data() + uint64_t(r) * local_K, uint64_t(local_K) * 2ull)) return false;
        }
        dst_w = bump(uint64_t(N) * local_K);
        dst_s = bump(uint64_t(N) * (local_K >> 5u));
        if (!dst_w || !dst_s) return false;
        quantize_bf16_to_l1_mxfp8(slice.data(), N, local_K, dst_w, dst_s);
        return true;
    };

    auto load_bf16_vec = [&](const char* tname, size_t elems) -> __nv_bfloat16* {
        auto it = df.tensors.find(tname);
        if (it == df.tensors.end()) return nullptr;
        size_t len = size_t(it->second.off_end - it->second.off_begin);
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(bump(elems * 2ull));
        if (!dst) return nullptr;
        if (it->second.dtype == "BF16") {
            if (len != elems * 2ull || !df.read_range(it->second, 0, dst, len)) return nullptr;
            return dst;
        }
        if (it->second.dtype == "F32") {
            if (len != elems * 4ull) return nullptr;
            std::vector<float> ftmp(elems);
            if (!df.read_range(it->second, 0, ftmp.data(), len)) return nullptr;
            for (size_t i = 0; i < elems; i++) dst[i] = __float2bfloat16(ftmp[i]);
            return dst;
        }
        std::fprintf(stderr, "[kimi_loader] Unexpected dtype %s for %s\n", it->second.dtype.c_str(), tname);
        return nullptr;
    };

    out.input_ln      = load_bf16_vec("input_layernorm.weight", 7168u);
    out.post_attn_ln  = load_bf16_vec("post_attention_layernorm.weight", 7168u);
    out.attn_res_norm = load_bf16_vec("self_attention_res_norm.weight", 7168u);
    out.attn_res_proj = load_bf16_vec("self_attention_res_proj.bf16", 7168u);
    out.mlp_res_norm  = load_bf16_vec("mlp_res_norm.weight", 7168u);
    out.mlp_res_proj  = load_bf16_vec("mlp_res_proj.bf16", 7168u);

    // TP6 column slice of o_proj [7168, 12288] -> [7168, 2048]
    if (!out.input_ln || !out.post_attn_ln) return false;
    if (!load_bf16_quant_cols("self_attn.o_proj.bf16", 7168u, 12288u, rank_ * 2048u, 2048u, out.w_o, out.s_o)) return false;

    if (!out.is_mla) {
        // KDA: fused QKV-G [8192, 7168] L1 MXFP8 (TP6 row slice: 2048 per projection)
        const char* names[4] = {"self_attn.q_proj.bf16", "self_attn.k_proj.bf16",
                                "self_attn.v_proj.bf16", "self_attn.g_proj.bf16"};
        out.w_qkvg = bump(8192ull * 7168ull);
        out.s_qkvg = bump(8192ull * (7168ull / 32ull));
        if (!out.w_qkvg || !out.s_qkvg) return false;
        std::vector<uint16_t> tmp(2048ull * 7168ull);
        for (int s = 0; s < 4; s++) {
            auto it = df.tensors.find(names[s]);
            if (it == df.tensors.end()) return false;
            if (!df.read_range(it->second, uint64_t(rank_) * 2048ull * 7168ull * 2ull,
                               tmp.data(), tmp.size() * 2ull)) return false;
            quantize_bf16_to_l1_mxfp8(tmp.data(), 2048u, 7168u,
                                      out.w_qkvg + uint64_t(s) * 2048ull * 7168ull,
                                      out.s_qkvg + uint64_t(s) * 2048ull * 224ull);
        }
        // KDA decay projections: f_a [128, 7168], f_b TP6 [2048, 128], b TP6 [16, 7168]
        if (!load_bf16_quant_rows("self_attn.f_a_proj.bf16", 0u, 128u, 7168u, out.w_fa, out.s_fa)) return false;
        if (!load_bf16_quant_rows("self_attn.f_b_proj.bf16", rank_ * 2048u, 2048u, 128u, out.w_fb, out.s_fb)) return false;
        if (!load_bf16_quant_rows("self_attn.b_proj.bf16",   rank_ * 16u,   16u,   7168u, out.w_b,  out.s_b)) return false;

        // KDA conv1d weights are F32 [12288, 1, 4] on disk -> slice rank's [2048, 4] and convert to BF16!
        auto load_conv_f32_to_bf16 = [&](const char* tname) -> __nv_bfloat16* {
            auto it = df.tensors.find(tname);
            if (it == df.tensors.end()) return nullptr;
            std::vector<float> ftmp(2048u * 4u);
            if (!df.read_range(it->second, uint64_t(rank_) * 2048ull * 4ull * 4ull, ftmp.data(), ftmp.size() * 4ull)) return nullptr;
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(bump(2048u * 4u * 2u));
            if (!dst) return nullptr;
            for (size_t i = 0; i < ftmp.size(); i++) dst[i] = __float2bfloat16(ftmp[i]);
            return dst;
        };
        out.conv_q = load_conv_f32_to_bf16("self_attn.q_conv1d.weight");
        out.conv_k = load_conv_f32_to_bf16("self_attn.k_conv1d.weight");
        out.conv_v = load_conv_f32_to_bf16("self_attn.v_conv1d.weight");
        if (!out.conv_q || !out.conv_k || !out.conv_v) return false;

        // dt_bias F32 [12288] -> TP6 [2048], A_log F32 [128] (padded 96) -> TP6 [16], o_norm F32 [128] -> BF16 [128]
        auto it_dt = df.tensors.find("self_attn.dt_bias");
        auto it_al = df.tensors.find("self_attn.A_log");
        auto it_on = df.tensors.find("self_attn.o_norm.weight");
        if (it_dt == df.tensors.end() || it_al == df.tensors.end() || it_on == df.tensors.end()) return false;
        out.dt_bias = reinterpret_cast<float*>(bump(2048u * 4u));
        out.a_log   = reinterpret_cast<float*>(bump(16u * 4u));
        out.o_norm  = reinterpret_cast<__nv_bfloat16*>(bump(128u * 2u));
        if (!out.dt_bias || !out.a_log || !out.o_norm) return false;
        if (!df.read_range(it_dt->second, uint64_t(rank_) * 2048ull * 4ull, out.dt_bias, 2048u * 4u)) return false;
        if (!df.read_range(it_al->second, uint64_t(rank_) * 16ull * 4ull, out.a_log, 16u * 4u)) return false;
        float fbuf[128];
        if (!df.read_range(it_on->second, 0, fbuf, sizeof(fbuf))) return false;
        for (int i = 0; i < 128; i++) out.o_norm[i] = __float2bfloat16(fbuf[i]);
    } else {
        // MLA + DSA Indexer weights
        if (!load_bf16_quant_rows("self_attn.q_a_proj.bf16",           0u,            1536u, 7168u, out.w_qa,  out.s_qa)) return false;
        out.q_norm = load_bf16_vec("self_attn.q_a_layernorm.weight", 1536u);
        if (!out.q_norm) return false;
        if (!load_bf16_quant_rows("self_attn.q_b_proj.bf16",           rank_ * 3072u, 3072u, 1536u, out.w_qb,  out.s_qb)) return false;
        if (!load_bf16_quant_rows("self_attn.kv_a_proj_with_mqa.bf16", 0u,            576u,  7168u, out.w_kva, out.s_kva)) return false;
        out.kv_norm = load_bf16_vec("self_attn.kv_a_layernorm.weight", 512u);
        if (!out.kv_norm) return false;
        if (!load_bf16_quant_rows("self_attn.kv_b_proj.bf16",          rank_ * 4096u, 4096u, 512u,  out.w_kvb, out.s_kvb)) return false;
        auto it_kvb = df.tensors.find("self_attn.kv_b_proj.bf16");
        if (it_kvb == df.tensors.end()) return false;
        out.kv_b_bf16 = reinterpret_cast<__nv_bfloat16*>(bump(4096ull * 512ull * 2ull));
        out.wuv_packed = reinterpret_cast<__nv_bfloat162*>(bump(16ull * 256ull * 128ull * 4ull));
        out.wuk_stride_rows = 256u;
        if (!out.kv_b_bf16 || !out.wuv_packed) return false;
        if (!df.read_range(it_kvb->second, uint64_t(rank_) * 4096ull * 512ull * 2ull,
                           out.kv_b_bf16, 4096ull * 512ull * 2ull)) return false;
        kimi_v5::pack_wuv_coalesced_host(out.kv_b_bf16, out.wuv_packed);
        if (!load_bf16_quant_rows("self_attn.g_proj.bf16",             rank_ * 2048u, 2048u, 7168u, out.w_g,   out.s_g)) return false;
        // DSA Indexer
        if (!load_bf16_quant_rows("self_attn.indexer.wq_b.bf16",         0u, 4096u, 1536u, out.w_idx_wq, out.s_idx_wq)) return false;
        if (!load_bf16_quant_rows("self_attn.indexer.wk.bf16",           0u, 128u,  7168u, out.w_idx_wk, out.s_idx_wk)) return false;
        if (!load_bf16_quant_rows("self_attn.indexer.weights_proj.bf16", 0u, 32u,   7168u, out.w_idx_w,  out.s_idx_w)) return false;
        out.idx_knorm_w = load_bf16_vec("self_attn.indexer.k_norm.weight", 128u);
        out.idx_knorm_b = load_bf16_vec("self_attn.indexer.k_norm.bias",   128u);
        if (!out.idx_knorm_w || !out.idx_knorm_b) return false;
    }

    if (out.is_dense_ffn) {
        // Layer 0 Dense FFN (TP6: 33792 / 6 = 5632)
        if (!load_bf16_quant_rows("mlp.gate_proj.bf16", rank_ * 5632u, 5632u, 7168u, out.w_dense_gate, out.s_dense_gate)) return false;
        if (!load_bf16_quant_rows("mlp.up_proj.bf16",   rank_ * 5632u, 5632u, 7168u, out.w_dense_up,   out.s_dense_up)) return false;
        if (!load_bf16_quant_cols("mlp.down_proj.bf16", 7168u, 33792u, rank_ * 5632u, 5632u, out.w_dense_down, out.s_dense_down)) return false;
    } else {
        if (tp6_moe_dense) {
            // Exact output-row TP6 sharding (full K preserved for exact KL=0.0 rounding!):
            //   router    : [150x4, 148x2] = 896
            //   down_proj : [608x4, 576x2] = 3584 (all multiples of 32)
            //   up_proj   : [1216x2, 1184x4] = 7168 (all multiples of 32)
            out.router_offset = (rank_ < 4u) ? (rank_ * 150u) : (600u + (rank_ - 4u) * 148u);
            out.router_count  = (rank_ < 4u) ? 150u : 148u;
            out.down_offset   = (rank_ < 4u) ? (rank_ * 608u) : (2432u + (rank_ - 4u) * 576u);
            out.down_count    = (rank_ < 4u) ? 608u : 576u;
            out.up_offset     = (rank_ < 2u) ? (rank_ * 1216u) : (2432u + (rank_ - 2u) * 1184u);
            out.up_count      = (rank_ < 2u) ? 1216u : 1184u;

            auto it_rb = df.tensors.find("block_sparse_moe.gate.e_score_correction_bias");
            auto it_wr = df.tensors.find("block_sparse_moe.gate.bf16");
            if (it_rb == df.tensors.end() || it_wr == df.tensors.end()) return false;
            out.router_bias_bytes = size_t(out.router_count) * sizeof(float);
            out.router_w_bytes = size_t(out.router_count) * KIMI_HIDDEN * sizeof(__nv_bfloat16);
            out.router_bias = reinterpret_cast<float*>(bump(out.router_bias_bytes));
            out.w_router    = reinterpret_cast<__nv_bfloat16*>(bump(out.router_w_bytes));
            out.routed_norm = load_bf16_vec("block_sparse_moe.routed_expert_norm.weight", 3584u);
            if (!out.router_bias || !out.w_router || !out.routed_norm) return false;
            if (!df.read_range(it_rb->second, uint64_t(out.router_offset) * 4ull,
                               out.router_bias, out.router_bias_bytes)) return false;
            if (!df.read_range(it_wr->second, uint64_t(out.router_offset) * 7168ull * 2ull,
                               out.w_router, out.router_w_bytes)) return false;
            if (!load_bf16_quant_rows("block_sparse_moe.routed_expert_down_proj.bf16",
                                      out.down_offset, out.down_count, 7168u, out.w_down_proj, out.s_down_proj)) return false;
            if (!load_bf16_quant_rows("block_sparse_moe.routed_expert_up_proj.bf16",
                                      out.up_offset, out.up_count, 3584u, out.w_up_proj, out.s_up_proj)) return false;
        } else {
            out.router_offset = 0u; out.router_count = KIMI_EXPERTS;
            out.down_offset   = 0u; out.down_count   = KIMI_ROUTED_HIDDEN;
            out.up_offset     = 0u; out.up_count     = KIMI_HIDDEN;
            out.router_bias = reinterpret_cast<float*>(load_raw_copy(
                "block_sparse_moe.gate.e_score_correction_bias", KIMI_EXPERTS * sizeof(float), out.router_bias_bytes));
            out.w_router    = reinterpret_cast<__nv_bfloat16*>(load_raw_copy(
                "block_sparse_moe.gate.bf16", KIMI_EXPERTS * KIMI_HIDDEN * sizeof(__nv_bfloat16), out.router_w_bytes));
            out.routed_norm = load_bf16_vec("block_sparse_moe.routed_expert_norm.weight", 3584u);
            if (!out.router_bias || !out.w_router || !out.routed_norm) return false;
            if (!load_bf16_quant_rows("block_sparse_moe.routed_expert_down_proj.bf16", 0u, 3584u, 7168u, out.w_down_proj, out.s_down_proj)) return false;
            if (!load_bf16_quant_rows("block_sparse_moe.routed_expert_up_proj.bf16",   0u, 7168u, 3584u, out.w_up_proj,   out.s_up_proj)) return false;
        }
    }
    return true;
}

bool Exlr8Loader::load_layer(uint32_t layer_idx, LoadedLayer& out, bool load_moe) {
    if (!load_dense_weights(layer_idx, out)) return false;

    // Load Routed TP6 k1p5 MoE + Shared k2 MLP directly from experts/exlr8-layer-{L:03d}.*
    if (!out.is_dense_ffn && load_moe) {
        char idx_p[512], k1p5_p[512], k2_p[512];
        std::snprintf(idx_p,  sizeof(idx_p),  "%s/experts/exlr8-layer-%03u.index.safetensors", model_dir_.c_str(), layer_idx);
        std::snprintf(k1p5_p, sizeof(k1p5_p), "%s/experts/exlr8-layer-%03u.k1p5.safetensors",  model_dir_.c_str(), layer_idx);
        std::snprintf(k2_p,   sizeof(k2_p),   "%s/experts/exlr8-layer-%03u.k2.safetensors",    model_dir_.c_str(), layer_idx);

        StFile f_idx, f_k1p5, f_k2;
        if (!f_idx.open(idx_p) || !f_k1p5.open(k1p5_p) || !f_k2.open(k2_p)) {
            std::fprintf(stderr, "[kimi_loader] Failed to open expert files for layer %u\n", layer_idx);
            return false;
        }

        // Read layer signs & F16 scale tables (validated sizes!)
        std::vector<uint8_t> signs_in_b, signs_out_b, sh_sin_b, sh_sout_b;
        std::vector<uint8_t> g_svh_b, g_sub_b, u_svh_b, u_sub_b, d_suh_b, d_svb_b;
        if (!f_idx.read_all("signs.in", signs_in_b) || signs_in_b.size() != 3584u ||
            !f_idx.read_all("signs.out", signs_out_b) || signs_out_b.size() != 3584u ||
            !f_idx.read_all("k1p5.gate.svh", g_svh_b) || g_svh_b.size() != 896ull * 3072ull * 2ull ||
            !f_idx.read_all("k1p5.gate.su_block", g_sub_b) || g_sub_b.size() != 896ull * 28ull * 2ull ||
            !f_idx.read_all("k1p5.up.svh", u_svh_b) || u_svh_b.size() != 896ull * 3072ull * 2ull ||
            !f_idx.read_all("k1p5.up.su_block", u_sub_b) || u_sub_b.size() != 896ull * 28ull * 2ull ||
            !f_idx.read_all("k1p5.down.suh", d_suh_b) || d_suh_b.size() != 896ull * 3072ull * 2ull ||
            !f_idx.read_all("k1p5.down.sv_block", d_svb_b) || d_svb_b.size() != 896ull * 28ull * 2ull) {
            std::fprintf(stderr, "[kimi_loader] Invalid/missing expert index scales for layer %u\n", layer_idx);
            return false;
        }

        const int8_t*  s_in  = reinterpret_cast<const int8_t*>(signs_in_b.data());
        const int8_t*  s_out = reinterpret_cast<const int8_t*>(signs_out_b.data());
        const uint16_t* g_svh = reinterpret_cast<const uint16_t*>(g_svh_b.data());
        const uint16_t* g_sub = reinterpret_cast<const uint16_t*>(g_sub_b.data());
        const uint16_t* u_svh = reinterpret_cast<const uint16_t*>(u_svh_b.data());
        const uint16_t* u_sub = reinterpret_cast<const uint16_t*>(u_sub_b.data());
        const uint16_t* d_suh = reinterpret_cast<const uint16_t*>(d_suh_b.data());
        const uint16_t* d_svb = reinterpret_cast<const uint16_t*>(d_svb_b.data());

        // Allocate 946.9 MB contiguous TP6 MoE blob in 2 MiB HOST_NUMA VMM
        if (!out.moe_tp6_buf.alloc(uint64_t(KIMI_EXPERTS) * KIMI_EXPERT_STRIDE_BYTES)) return false;
        uint8_t* moe_dst = static_cast<uint8_t*>(out.moe_tp6_buf.ptr);

        auto it_tg = f_k1p5.tensors.find("trellis.gate.pmul1x-f16");
        auto it_tu = f_k1p5.tensors.find("trellis.up.pmul1x-f16");
        auto it_td = f_k1p5.tensors.find("trellis.down.pmul1x-f16");
        if (it_tg == f_k1p5.tensors.end() || it_tu == f_k1p5.tensors.end() || it_td == f_k1p5.tensors.end()) {
            std::fprintf(stderr, "[kimi_loader] Missing trellis k1p5 tensors for layer %u\n", layer_idx);
            return false;
        }
        const auto& tg = it_tg->second;
        const auto& tu = it_tu->second;
        const auto& td = it_td->second;

        // Each expert has 24 units of 86,016 B (= 28 blks x 3072 B).
        // TP6 rank r reads 4 contiguous units: u = 4*r .. 4*r+3 (344,064 B per projection!)
        constexpr uint64_t UNIT_BYTES = 28ull * 3072ull;  // 86,016 B
        constexpr uint64_t EXP_FULL_BYTES = 24ull * UNIT_BYTES;
        uint64_t rank_unit_off = uint64_t(rank_) * 4ull * UNIT_BYTES;
        std::vector<uint8_t> down_tmp(4ull * UNIT_BYTES);

        for (uint32_t e = 0; e < KIMI_EXPERTS; e++) {
            uint8_t* blob = moe_dst + uint64_t(e) * KIMI_EXPERT_STRIDE_BYTES;
            // 1. gate_k1p5 (already [ob=0..3][kb=0..27] contiguous!)
            if (!f_k1p5.read_range(tg, uint64_t(e) * EXP_FULL_BYTES + rank_unit_off,
                                   blob + 0u * KIMI_EXPERT_CODES_BYTES, KIMI_EXPERT_CODES_BYTES)) return false;
            // 2. up_k1p5 (already [ob=0..3][kb=0..27] contiguous!)
            if (!f_k1p5.read_range(tu, uint64_t(e) * EXP_FULL_BYTES + rank_unit_off,
                                   blob + 1u * KIMI_EXPERT_CODES_BYTES, KIMI_EXPERT_CODES_BYTES)) return false;
            // 3. down_k1p5: on-disk item128 is [kb=0..3][ob=0..27] -> transpose 3072B blocks to [ob=0..27][kb=0..3]!
            if (!f_k1p5.read_range(td, uint64_t(e) * EXP_FULL_BYTES + rank_unit_off,
                                   down_tmp.data(), KIMI_EXPERT_CODES_BYTES)) return false;
            uint8_t* down_dst = blob + 2u * KIMI_EXPERT_CODES_BYTES;
            for (uint32_t kb = 0; kb < 4u; kb++) {
                for (uint32_t ob = 0; ob < 28u; ob++) {
                    std::memcpy(down_dst + (uint64_t(ob) * 4u + kb) * 3072ull,
                                down_tmp.data() + (uint64_t(kb) * 28u + ob) * 3072ull, 3072ull);
                }
            }
            // 4. Native F16 scales with layer signs.in/signs.out FOLDED IN (zero runtime sign read!)
            uint16_t* sc = reinterpret_cast<uint16_t*>(blob + 3u * KIMI_EXPERT_CODES_BYTES);
            // gate_su[3584] = su_block[e, b] * signs.in[c]
            for (uint32_t b = 0; b < 28u; b++) {
                float sb = f16_bits_to_f32(g_sub[e * 28u + b]);
                for (uint32_t c = 0; c < 128u; c++) {
                    uint32_t ch = b * 128u + c;
                    sc[ch] = f32_to_f16_bits(sb * float(s_in[ch]));
                }
            }
            sc += 3584u;
            // gate_sv[512]
            std::memcpy(sc, g_svh + uint64_t(e) * 3072u + rank_ * 512u, 512u * 2u);
            sc += 512u;
            // up_su[3584] = up_su_block[e, b] * signs.in[c]
            for (uint32_t b = 0; b < 28u; b++) {
                float sb = f16_bits_to_f32(u_sub[e * 28u + b]);
                for (uint32_t c = 0; c < 128u; c++) {
                    uint32_t ch = b * 128u + c;
                    sc[ch] = f32_to_f16_bits(sb * float(s_in[ch]));
                }
            }
            sc += 3584u;
            // up_sv[512]
            std::memcpy(sc, u_svh + uint64_t(e) * 3072u + rank_ * 512u, 512u * 2u);
            sc += 512u;
            // down_su[512]
            std::memcpy(sc, d_suh + uint64_t(e) * 3072u + rank_ * 512u, 512u * 2u);
            sc += 512u;
            // down_sv[3584] = down_sv_block[e, b] * signs.out[c]
            for (uint32_t b = 0; b < 28u; b++) {
                float sb = f16_bits_to_f32(d_svb[e * 28u + b]);
                for (uint32_t c = 0; c < 128u; c++) {
                    uint32_t ch = b * 128u + c;
                    sc[ch] = f32_to_f16_bits(sb * float(s_out[ch]));
                }
            }
        }

        // Load Shared trellis_k2 (TP6 rank r: 8 units of 56 * 4096 B = 1,835,008 B each)
        constexpr size_t SH_CODES = 8ull * 56ull * 4096ull;
        constexpr size_t SH_SCALES = (7168u + 1024u + 7168u + 1024u + 1024u + 7168u) * 2u;
        out.shared_k2_bytes = 3ull * SH_CODES + SH_SCALES;
        if (!out.shared_k2_buf.alloc(out.shared_k2_bytes + 4096u)) return false;
        uint8_t* sh_base = static_cast<uint8_t*>(out.shared_k2_buf.ptr);
        out.shared_gate_k2 = sh_base;
        out.shared_up_k2   = sh_base + SH_CODES;
        out.shared_down_k2 = sh_base + 2ull * SH_CODES;
        out.shared_scales  = reinterpret_cast<__half*>(sh_base + 3ull * SH_CODES);

        uint64_t sh_off = uint64_t(rank_) * SH_CODES;
        auto it_sg = f_k2.tensors.find("shared.trellis.gate.pmul1x-f16");
        auto it_su = f_k2.tensors.find("shared.trellis.up.pmul1x-f16");
        auto it_sd = f_k2.tensors.find("shared.trellis.down.pmul1x-f16");
        if (it_sg == f_k2.tensors.end() || it_su == f_k2.tensors.end() || it_sd == f_k2.tensors.end()) return false;
        if (!f_k2.read_range(it_sg->second, sh_off, out.shared_gate_k2, SH_CODES)) return false;
        if (!f_k2.read_range(it_su->second, sh_off, out.shared_up_k2,   SH_CODES)) return false;
        std::vector<uint8_t> sh_dn_tmp(SH_CODES);
        if (!f_k2.read_range(it_sd->second, sh_off, sh_dn_tmp.data(), SH_CODES)) return false;
        for (uint32_t kb = 0; kb < 8u; kb++) {
            for (uint32_t ob = 0; ob < 56u; ob++) {
                std::memcpy(out.shared_down_k2 + (uint64_t(ob) * 8u + kb) * 4096ull,
                            sh_dn_tmp.data() + (uint64_t(kb) * 56u + ob) * 4096ull, 4096ull);
            }
        }

        // Fold shared.signs.in / shared.signs.out directly into shared F16 scales!
        // Fallback to signs.{in,out} if shared.signs.* is absent in the checkpoint.
        std::vector<uint8_t> sg_svh_b, sg_sub_b, su_svh_b, su_sub_b, sd_suh_b, sd_svb_b;
        bool has_sh_in  = f_idx.read_all("shared.signs.in", sh_sin_b);
        bool has_sh_out = f_idx.read_all("shared.signs.out", sh_sout_b);
        if (!has_sh_in)  has_sh_in  = f_idx.read_all("signs.in", sh_sin_b);
        if (!has_sh_out) has_sh_out = f_idx.read_all("signs.out", sh_sout_b);
        if (!has_sh_in || sh_sin_b.size() != 7168u ||
            !has_sh_out || sh_sout_b.size() != 7168u ||
            !f_idx.read_all("shared.k2.gate.svh", sg_svh_b) || sg_svh_b.size() != 6144u * 2u ||
            !f_idx.read_all("shared.k2.gate.su_block", sg_sub_b) || sg_sub_b.size() != 56u * 2u ||
            !f_idx.read_all("shared.k2.up.svh", su_svh_b) || su_svh_b.size() != 6144u * 2u ||
            !f_idx.read_all("shared.k2.up.su_block", su_sub_b) || su_sub_b.size() != 56u * 2u ||
            !f_idx.read_all("shared.k2.down.suh", sd_suh_b) || sd_suh_b.size() != 6144u * 2u ||
            !f_idx.read_all("shared.k2.down.sv_block", sd_svb_b) || sd_svb_b.size() != 56u * 2u) {
            return false;
        }
        const int8_t*   sh_sin  = reinterpret_cast<const int8_t*>(sh_sin_b.data());
        const int8_t*   sh_sout = reinterpret_cast<const int8_t*>(sh_sout_b.data());
        const uint16_t* sg_svh  = reinterpret_cast<const uint16_t*>(sg_svh_b.data());
        const uint16_t* sg_sub  = reinterpret_cast<const uint16_t*>(sg_sub_b.data());
        const uint16_t* su_svh  = reinterpret_cast<const uint16_t*>(su_svh_b.data());
        const uint16_t* su_sub  = reinterpret_cast<const uint16_t*>(su_sub_b.data());
        const uint16_t* sd_suh  = reinterpret_cast<const uint16_t*>(sd_suh_b.data());
        const uint16_t* sd_svb  = reinterpret_cast<const uint16_t*>(sd_svb_b.data());

        uint16_t* ssc = reinterpret_cast<uint16_t*>(out.shared_scales);
        // gate_su[7168]
        for (uint32_t b = 0; b < 56u; b++) {
            float sb = f16_bits_to_f32(sg_sub[b]);
            for (uint32_t c = 0; c < 128u; c++) {
                uint32_t ch = b * 128u + c;
                ssc[ch] = f32_to_f16_bits(sb * float(sh_sin[ch]));
            }
        }
        ssc += 7168u;
        // gate_sv[1024]
        std::memcpy(ssc, sg_svh + rank_ * 1024u, 1024u * 2u);
        ssc += 1024u;
        // up_su[7168]
        for (uint32_t b = 0; b < 56u; b++) {
            float sb = f16_bits_to_f32(su_sub[b]);
            for (uint32_t c = 0; c < 128u; c++) {
                uint32_t ch = b * 128u + c;
                ssc[ch] = f32_to_f16_bits(sb * float(sh_sin[ch]));
            }
        }
        ssc += 7168u;
        // up_sv[1024]
        std::memcpy(ssc, su_svh + rank_ * 1024u, 1024u * 2u);
        ssc += 1024u;
        // down_su[1024]
        std::memcpy(ssc, sd_suh + rank_ * 1024u, 1024u * 2u);
        ssc += 1024u;
        // down_sv[7168]
        for (uint32_t b = 0; b < 56u; b++) {
            float sb = f16_bits_to_f32(sd_svb[b]);
            for (uint32_t c = 0; c < 128u; c++) {
                uint32_t ch = b * 128u + c;
                ssc[ch] = f32_to_f16_bits(sb * float(sh_sout[ch]));
            }
        }

        f_idx.close();
        f_k1p5.close();
        f_k2.close();
    }
    return true;
}

bool Exlr8Loader::load_vocab(HostNumaBuf& embed_buf, HostNumaBuf& lm_head_buf,
                             uint8_t** out_lm_w, uint8_t** out_lm_s, __nv_bfloat16** out_final_norm,
                             __nv_bfloat16** out_res_norm, __nv_bfloat16** out_res_proj) {
    std::string vp = model_dir_ + "/dense/exlr8-vocab.safetensors";
    StFile vf;
    if (!vf.open(vp)) return false;

    // 1. Host-pinned embed_tokens [163840, 7168] BF16 (2.35 GB, read on demand)
    auto it_te = vf.tensors.find("embed_tokens.bf16");
    auto it_th = vf.tensors.find("lm_head.bf16");
    auto it_tn = vf.tensors.find("norm.weight");
    if (it_te == vf.tensors.end() || it_th == vf.tensors.end() || it_tn == vf.tensors.end()) return false;
    const auto& te = it_te->second;
    constexpr uint64_t kExpectedEmbedBytes =
        uint64_t(KIMI_VOCAB) * uint64_t(KIMI_HIDDEN) * sizeof(uint16_t);
    if (te.dtype != "BF16" ||
        te.shape.size() != 2u || te.shape[0] != KIMI_VOCAB || te.shape[1] != KIMI_HIDDEN ||
        te.off_end < te.off_begin || (te.off_end - te.off_begin) != kExpectedEmbedBytes) {
        std::fprintf(stderr, "[kimi_loader] Invalid embed_tokens.bf16: dtype=%s ndims=%zu bytes=%llu (expected BF16 [%u, %u] %llu B)\n",
                     te.dtype.c_str(), te.shape.size(),
                     (unsigned long long)(te.off_end >= te.off_begin ? (te.off_end - te.off_begin) : 0ull),
                     KIMI_VOCAB, KIMI_HIDDEN, (unsigned long long)kExpectedEmbedBytes);
        return false;
    }
    size_t ebytes = static_cast<size_t>(kExpectedEmbedBytes);
    if (!embed_buf.alloc(ebytes)) return false;
    if (!vf.read_range(te, 0, embed_buf.ptr, ebytes)) {
        embed_buf.free();
        return false;
    }

    // 2. Sharded lm_head (uneven 6-rank slice: [27312, 27312, 27312, 27312, 27296, 27296]) -> L1 MXFP8!
    uint32_t v_off = (rank_ < 4u) ? (rank_ * 27312u) : (4u * 27312u + (rank_ - 4u) * 27296u);
    uint32_t v_cnt = (rank_ < 4u) ? 27312u : 27296u;
    const auto& th = it_th->second;
    std::vector<uint16_t> htmp(uint64_t(v_cnt) * 7168ull);
    if (!vf.read_range(th, uint64_t(v_off) * 7168ull * 2ull, htmp.data(), htmp.size() * 2ull)) return false;

    size_t w_sz = uint64_t(v_cnt) * 7168ull;
    size_t s_sz = uint64_t(v_cnt) * (7168ull / 32ull);
    if (!lm_head_buf.alloc(w_sz + s_sz + 3ull * 7168ull * 2ull + 2048ull)) return false;
    uint8_t* p = static_cast<uint8_t*>(lm_head_buf.ptr);
    *out_lm_w = p;
    *out_lm_s = p + w_sz;
    *out_final_norm = reinterpret_cast<__nv_bfloat16*>(p + w_sz + s_sz + 256u);
    __nv_bfloat16* res_n = reinterpret_cast<__nv_bfloat16*>(p + w_sz + s_sz + 256u + 7168u * 2u);
    __nv_bfloat16* res_p = reinterpret_cast<__nv_bfloat16*>(p + w_sz + s_sz + 256u + 2u * 7168u * 2u);
    quantize_bf16_to_l1_mxfp8(htmp.data(), v_cnt, 7168u, *out_lm_w, *out_lm_s);
    if (!vf.read_range(it_tn->second, 0, *out_final_norm, 7168u * 2u)) return false;
    if (auto it = vf.tensors.find("output_attn_res_norm.weight"); it != vf.tensors.end()) {
        if (!vf.read_range(it->second, 0, res_n, 7168u * 2u)) return false;
        if (out_res_norm) *out_res_norm = res_n;
    } else if (out_res_norm) {
        return false;
    }
    if (auto it = vf.tensors.find("output_attn_res_proj.bf16"); it != vf.tensors.end()) {
        if (!vf.read_range(it->second, 0, res_p, 7168u * 2u)) return false;
        if (out_res_proj) *out_res_proj = res_p;
    } else if (out_res_proj) {
        return false;
    }
    vf.close();
    return true;
}

bool Exlr8Loader::load_layers_parallel(std::vector<LoadedLayer>& out_layers, uint32_t num_layers,
                                       uint32_t num_threads, bool load_moe) {
    out_layers.resize(num_layers);
    if (num_layers == 0u) return true;
    uint32_t nw = std::max(1u, std::min(num_threads, num_layers));
    // Pre-initialize CUDA primary context on main thread before spawning worker threads
    cudaFree(0);

    std::atomic<uint32_t> next_l{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    try {
        workers.reserve(nw);
        for (uint32_t t = 0; t < nw; t++) {
            workers.emplace_back([&]() {
                try {
                    while (!failed.load(std::memory_order_relaxed)) {
                        uint32_t l = next_l.fetch_add(1u, std::memory_order_relaxed);
                        if (l >= num_layers) break;
                        if (!load_layer(l, out_layers[l], load_moe)) {
                            failed.store(true, std::memory_order_release);
                            break;
                        }
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[kimi_loader] Worker thread exception: %s\n", e.what());
                    failed.store(true, std::memory_order_release);
                } catch (...) {
                    std::fprintf(stderr, "[kimi_loader] Unknown worker thread exception\n");
                    failed.store(true, std::memory_order_release);
                }
            });
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_loader] Failed to spawn loader thread: %s\n", e.what());
        failed.store(true, std::memory_order_release);
    } catch (...) {
        std::fprintf(stderr, "[kimi_loader] Unknown error spawning loader thread\n");
        failed.store(true, std::memory_order_release);
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
    malloc_trim(0);
    return !failed.load(std::memory_order_acquire);
}

bool Exlr8Loader::load_dspark(const std::string& dspark_dir, LoadedDSpark& out,
                              uint32_t rank, uint32_t world_size) {
    out.free();
    std::string p = dspark_dir + "/model.safetensors";
    StFile sf;
    if (!sf.open(p)) {
        std::fprintf(stderr, "[kimi_loader] Failed to open DSpark %s\n", p.c_str());
        return false;
    }

    const bool tp6 = (world_size == 6u);
    uint32_t qh_off = 0u, qh_cnt = 96u;
    uint32_t kvh_off = 0u, kvh_cnt = 16u;
    uint32_t inter_off = 0u, inter_cnt = 14336u;
    if (tp6) {
        // Exact GQA KV-group TP6 partition: 6 Q heads per KV head preserved on EVERY rank!
        //   KV heads: [3, 3, 3, 3, 2, 2] (sum = 16), Q heads: [18, 18, 18, 18, 12, 12] (sum = 96)
        //   MLP inter: [2432, 2432, 2432, 2432, 2304, 2304] (sum = 14336, ALL multiples of 128!)
        kvh_off   = (rank < 4u) ? (rank * 3u) : (12u + (rank - 4u) * 2u);
        kvh_cnt   = (rank < 4u) ? 3u : 2u;
        qh_off    = kvh_off * 6u;
        qh_cnt    = kvh_cnt * 6u;
        inter_off = (rank < 4u) ? (rank * 2432u) : (9728u + (rank - 4u) * 2304u);
        inter_cnt = (rank < 4u) ? 2432u : 2304u;
    }
    out.local_q_heads  = qh_cnt;
    out.local_kv_heads = kvh_cnt;
    out.local_inter    = inter_cnt;

    const uint32_t q_dim  = qh_cnt * 64u;
    const uint32_t kv_dim = kvh_cnt * 64u;

    // Head tensors (w_fc, norms, confidence + Markov heads) and the 5 layers live in separate exact-size arenas, so
    // the engine can free the MXFP8 layer storage once a draft-only W6A8 context holds its own copy.
    auto al = [](uint64_t n) { return (n + 255ull) & ~255ull; };
    auto mat = [&](uint64_t N, uint64_t K) { return al(N * K) + al(N * (K >> 5u)); };
    auto raw_len = [&](const std::string& name) -> uint64_t {
        auto it = sf.tensors.find(name);
        return (it == sf.tensors.end() || it->second.off_end < it->second.off_begin)
                   ? 0ull : al(it->second.off_end - it->second.off_begin);
    };
    uint64_t head_sz = mat(7168u, 35840u);
    for (const char* n : {"hidden_norm.weight", "norm.weight", "confidence_head.proj.weight",
                          "confidence_head.proj.bias", "markov_head.markov_w1.weight", "markov_head.markov_w2.weight"}) {
        head_sz += raw_len(n);
    }
    uint64_t layer_sz = 0ull;
    for (uint32_t l = 0; l < 5u; l++) {
        const std::string sp = "layers." + std::to_string(l) + ".";
        for (const char* n : {"input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight",
                              "self_attn.k_norm.weight"}) {
            layer_sz += raw_len(sp + n);
        }
        layer_sz += 2u * mat(q_dim, 7168u) + 2u * mat(kv_dim, 7168u) + 3u * mat(inter_cnt, 7168u);
    }
    if (!out.buf.alloc(head_sz) || !out.layer_buf.alloc(layer_sz)) { sf.close(); out.free(); return false; }
    struct Bump {
        uint8_t* base;
        size_t   cap, cur;
        uint8_t* take(size_t n) {
            cur = (cur + 255ull) & ~255ull;
            if (cur + n > cap) return nullptr;
            uint8_t* r = base + cur;
            cur += n;
            return r;
        }
    };
    Bump head{static_cast<uint8_t*>(out.buf.ptr), head_sz, 0u};
    Bump lay{static_cast<uint8_t*>(out.layer_buf.ptr), layer_sz, 0u};
    Bump* arena = &head;  // switched to the layer arena before the layer tensors
    auto bump = [&](size_t n) -> uint8_t* { return arena->take(n); };
    auto copy_raw = [&](const std::string& name) -> __nv_bfloat16* {
        auto it = sf.tensors.find(name);
        if (it == sf.tensors.end()) return nullptr;
        size_t len = size_t(it->second.off_end - it->second.off_begin);
        uint8_t* dst = bump(len);
        if (!dst || !sf.read_range(it->second, 0, dst, len)) return nullptr;
        return reinterpret_cast<__nv_bfloat16*>(dst);
    };
    auto quant_rows = [&](const std::string& name, uint32_t row0, uint32_t N, uint32_t K,
                          uint8_t*& dst_w, uint8_t*& dst_s) -> bool {
        auto it = sf.tensors.find(name);
        if (it == sf.tensors.end()) return false;
        std::vector<uint16_t> tmp(uint64_t(N) * K);
        if (!sf.read_range(it->second, uint64_t(row0) * K * 2ull, tmp.data(), tmp.size() * 2ull)) return false;
        dst_w = bump(uint64_t(N) * K);
        dst_s = bump(uint64_t(N) * (K >> 5u));
        if (!dst_w || !dst_s) return false;
        quantize_bf16_to_l1_mxfp8(tmp.data(), N, K, dst_w, dst_s);
        return true;
    };
    auto quant_cols = [&](const std::string& name, uint32_t N, uint32_t full_K,
                          uint32_t col0, uint32_t local_K,
                          uint8_t*& dst_w, uint8_t*& dst_s) -> bool {
        auto it = sf.tensors.find(name);
        if (it == sf.tensors.end()) return false;
        std::vector<uint16_t> slice(uint64_t(N) * local_K);
        for (uint32_t r = 0; r < N; r++) {
            if (!sf.read_range(it->second, (uint64_t(r) * full_K + col0) * 2ull,
                               slice.data() + uint64_t(r) * local_K, uint64_t(local_K) * 2ull)) return false;
        }
        dst_w = bump(uint64_t(N) * local_K);
        dst_s = bump(uint64_t(N) * (local_K >> 5u));
        if (!dst_w || !dst_s) return false;
        quantize_bf16_to_l1_mxfp8(slice.data(), N, local_K, dst_w, dst_s);
        return true;
    };

    if (!quant_rows("fc.weight", 0u, 7168u, 35840u, out.w_fc, out.s_fc)) { sf.close(); out.free(); return false; }
    out.hidden_norm = copy_raw("hidden_norm.weight");
    out.final_norm  = copy_raw("norm.weight");
    out.conf_w      = copy_raw("confidence_head.proj.weight");
    out.conf_b      = copy_raw("confidence_head.proj.bias");
    out.markov_w1   = copy_raw("markov_head.markov_w1.weight");
    out.markov_w2   = copy_raw("markov_head.markov_w2.weight");
    if (!out.hidden_norm || !out.final_norm || !out.markov_w1 || !out.markov_w2) {
        sf.close(); out.free(); return false;
    }

    arena = &lay;
    for (uint32_t l = 0; l < 5u; l++) {
        char pre[64];
        std::snprintf(pre, sizeof(pre), "layers.%u.", l);
        std::string sp(pre);
        auto& L = out.layers[l];
        L.input_ln = copy_raw(sp + "input_layernorm.weight");
        L.post_ln  = copy_raw(sp + "post_attention_layernorm.weight");
        L.q_norm   = copy_raw(sp + "self_attn.q_norm.weight");
        L.k_norm   = copy_raw(sp + "self_attn.k_norm.weight");
        bool ok = L.input_ln && L.post_ln && L.q_norm && L.k_norm &&
                  quant_rows(sp + "self_attn.q_proj.weight", qh_off * 64u,    q_dim,     7168u, L.w_q, L.s_q) &&
                  quant_rows(sp + "self_attn.k_proj.weight", kvh_off * 64u,   kv_dim,    7168u, L.w_k, L.s_k) &&
                  quant_rows(sp + "self_attn.v_proj.weight", kvh_off * 64u,   kv_dim,    7168u, L.w_v, L.s_v) &&
                  quant_cols(sp + "self_attn.o_proj.weight", 7168u, 6144u, qh_off * 64u, q_dim, L.w_o, L.s_o) &&
                  quant_rows(sp + "mlp.gate_proj.weight",    inter_off,       inter_cnt, 7168u, L.w_gate, L.s_gate) &&
                  quant_rows(sp + "mlp.up_proj.weight",      inter_off,       inter_cnt, 7168u, L.w_up,   L.s_up) &&
                  quant_cols(sp + "mlp.down_proj.weight",    7168u, 14336u, inter_off, inter_cnt, L.w_down, L.s_down);
        if (!ok) { sf.close(); out.free(); return false; }
    }
    sf.close();
    malloc_trim(0);
    out.loaded = true;
    return true;
}

}  // namespace kimi
