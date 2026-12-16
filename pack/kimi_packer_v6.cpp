// kimi_packer_v6.cpp — Streaming Single-Pass ModelManifest v6 Packer + Exact Math Primitives
// Strictly self-contained inside kimi-fast/pack/. Zero modifications outside pack/.
#include "kimi_pack_v6.h"
#include "kimi_routed_expert_shard.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <unistd.h>

#ifdef __linux__
#include <malloc.h>
#endif

namespace kimi_v6 {

// ============================================================================
// 1. Standard Streaming & One-Shot XXH64
// ============================================================================
namespace {

static constexpr uint64_t XXH_P1 = 0x9E3779B185EBCA87ull;
static constexpr uint64_t XXH_P2 = 0xC2B2AE3D27D4EB4Full;
static constexpr uint64_t XXH_P3 = 0x165667B19E3779F9ull;
static constexpr uint64_t XXH_P4 = 0x85EBCA77C2B2AE63ull;
static constexpr uint64_t XXH_P5 = 0x27D4EB2F165667C5ull;

inline uint64_t xxh_rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

inline uint64_t xxh_read64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

inline uint32_t xxh_read32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint64_t xxh_round(uint64_t acc, uint64_t input) {
    acc += input * XXH_P2;
    acc = xxh_rotl64(acc, 31);
    return acc * XXH_P1;
}

inline uint64_t xxh_merge_round(uint64_t acc, uint64_t val) {
    val = xxh_round(0, val);
    acc ^= val;
    return acc * XXH_P1 + XXH_P4;
}

}  // namespace

void Xxh64Stream::reset(uint64_t s) {
    total_len = 0;
    seed = s;
    v1 = s + XXH_P1 + XXH_P2;
    v2 = s + XXH_P2;
    v3 = s;
    v4 = s - XXH_P1;
    memsize = 0;
}

void Xxh64Stream::update(const void* input, size_t len) {
    if (len == 0) return;
    const uint8_t* p = static_cast<const uint8_t*>(input);
    const uint8_t* bEnd = p + len;
    total_len += len;

    if (memsize + len < 32u) {
        std::memcpy(mem + memsize, p, len);
        memsize += static_cast<uint32_t>(len);
        return;
    }
    if (memsize > 0u) {
        std::memcpy(mem + memsize, p, 32u - memsize);
        v1 = xxh_round(v1, xxh_read64(mem + 0));
        v2 = xxh_round(v2, xxh_read64(mem + 8));
        v3 = xxh_round(v3, xxh_read64(mem + 16));
        v4 = xxh_round(v4, xxh_read64(mem + 24));
        p += 32u - memsize;
        memsize = 0;
    }
    if (p + 32 <= bEnd) {
        const uint8_t* limit = bEnd - 32;
        uint64_t l1 = v1, l2 = v2, l3 = v3, l4 = v4;
        do {
            l1 = xxh_round(l1, xxh_read64(p + 0));
            l2 = xxh_round(l2, xxh_read64(p + 8));
            l3 = xxh_round(l3, xxh_read64(p + 16));
            l4 = xxh_round(l4, xxh_read64(p + 24));
            p += 32;
        } while (p <= limit);
        v1 = l1; v2 = l2; v3 = l3; v4 = l4;
    }
    if (p < bEnd) {
        memsize = static_cast<uint32_t>(bEnd - p);
        std::memcpy(mem, p, memsize);
    }
}

uint64_t Xxh64Stream::digest() const {
    uint64_t h64;
    if (total_len >= 32ull) {
        h64 = xxh_rotl64(v1, 1) + xxh_rotl64(v2, 7) +
              xxh_rotl64(v3, 12) + xxh_rotl64(v4, 18);
        h64 = xxh_merge_round(h64, v1);
        h64 = xxh_merge_round(h64, v2);
        h64 = xxh_merge_round(h64, v3);
        h64 = xxh_merge_round(h64, v4);
    } else {
        h64 = seed + XXH_P5;
    }
    h64 += total_len;

    const uint8_t* p = mem;
    const uint8_t* bEnd = mem + memsize;
    while (p + 8 <= bEnd) {
        uint64_t k1 = xxh_round(0, xxh_read64(p));
        h64 ^= k1;
        h64 = xxh_rotl64(h64, 27) * XXH_P1 + XXH_P4;
        p += 8;
    }
    if (p + 4 <= bEnd) {
        h64 ^= uint64_t(xxh_read32(p)) * XXH_P1;
        h64 = xxh_rotl64(h64, 23) * XXH_P2 + XXH_P3;
        p += 4;
    }
    while (p < bEnd) {
        h64 ^= uint64_t(*p) * XXH_P5;
        h64 = xxh_rotl64(h64, 11) * XXH_P1;
        p++;
    }
    h64 ^= h64 >> 33;
    h64 *= XXH_P2;
    h64 ^= h64 >> 29;
    h64 *= XXH_P3;
    h64 ^= h64 >> 32;
    return h64;
}

namespace {

// ============================================================================
// 2. Bit-Exact BF16 / F32 / F16 Helpers (Zero CUDA/libm dependence)
// ============================================================================
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    uint32_t lsb = (u >> 16u) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
}

inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ull) & ~(a - 1ull);
}

// ============================================================================
// 3. Minimal Self-Contained Safetensors Reader (with POSIX_FADV_DONTNEED)
// ============================================================================
struct StTensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

class StReader {
public:
    int fd = -1;
    uint64_t data_base = 0;
    std::unordered_map<std::string, StTensor> tensors;

    ~StReader() { close(); }

    static void skip_ws(const char* s, size_t len, size_t& i) {
        while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
    }

    static bool parse_str(const char* s, size_t len, size_t& i, std::string& out) {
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

    static bool parse_u64(const char* s, size_t len, size_t& i, uint64_t& out) {
        skip_ws(s, len, i);
        if (i >= len || s[i] < '0' || s[i] > '9') return false;
        uint64_t v = 0;
        while (i < len && s[i] >= '0' && s[i] <= '9') v = v * 10ull + uint64_t(s[i++] - '0');
        out = v;
        return true;
    }

    static void skip_val(const char* s, size_t len, size_t& i) {
        skip_ws(s, len, i);
        if (i >= len) return;
        if (s[i] == '"') { std::string tmp; parse_str(s, len, i, tmp); return; }
        if (s[i] == '{' || s[i] == '[') {
            char open = s[i], close_c = (open == '{') ? '}' : ']';
            int depth = 1;
            i++;
            while (i < len && depth > 0) {
                if (s[i] == '"') { std::string tmp; parse_str(s, len, i, tmp); continue; }
                if (s[i] == open) depth++;
                else if (s[i] == close_c) depth--;
                i++;
            }
            return;
        }
        while (i < len && s[i] != ',' && s[i] != '}' && s[i] != ']') i++;
    }

    bool open(const std::string& p) {
        close();
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint64_t hdr_len = 0;
        if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len > (64ull << 20)) {
            close();
            return false;
        }
        std::string json(hdr_len, '\0');
        size_t got = 0;
        while (got < hdr_len) {
            ssize_t r = ::pread(fd, json.data() + got, hdr_len - got, 8 + got);
            if (r <= 0) { close(); return false; }
            got += size_t(r);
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
            if (!parse_str(json.data(), hdr_len, i, key)) break;
            skip_ws(json.data(), hdr_len, i);
            if (i < hdr_len && json[i] == ':') i++;
            if (key == "__metadata__") {
                skip_val(json.data(), hdr_len, i);
            } else {
                skip_ws(json.data(), hdr_len, i);
                if (i >= hdr_len || json[i] != '{') {
                    skip_val(json.data(), hdr_len, i);
                } else {
                    i++;
                    StTensor t{};
                    while (i < hdr_len) {
                        skip_ws(json.data(), hdr_len, i);
                        if (i < hdr_len && json[i] == '}') { i++; break; }
                        std::string fk;
                        if (!parse_str(json.data(), hdr_len, i, fk)) break;
                        skip_ws(json.data(), hdr_len, i);
                        if (i < hdr_len && json[i] == ':') i++;
                        if (fk == "dtype") {
                            parse_str(json.data(), hdr_len, i, t.dtype);
                        } else if (fk == "shape" || fk == "data_offsets") {
                            skip_ws(json.data(), hdr_len, i);
                            if (i < hdr_len && json[i] == '[') {
                                i++;
                                std::vector<uint64_t> arr;
                                while (i < hdr_len) {
                                    skip_ws(json.data(), hdr_len, i);
                                    if (i < hdr_len && json[i] == ']') { i++; break; }
                                    uint64_t v = 0;
                                    if (!parse_u64(json.data(), hdr_len, i, v)) { close(); return false; }
                                    arr.push_back(v);
                                    skip_ws(json.data(), hdr_len, i);
                                    if (i < hdr_len && json[i] == ',') i++;
                                }
                                if (fk == "shape") t.shape = std::move(arr);
                                else if (arr.size() == 2) { t.off_begin = arr[0]; t.off_end = arr[1]; }
                            }
                        } else {
                            skip_val(json.data(), hdr_len, i);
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

    void close() {
        if (fd >= 0) {
#ifdef POSIX_FADV_DONTNEED
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            ::close(fd);
            fd = -1;
        }
        tensors.clear();
    }

    bool read_range(const StTensor& t, uint64_t rel_off, void* dst, size_t len) const {
        if (fd < 0 || t.off_end < t.off_begin) return false;
        uint64_t tlen = t.off_end - t.off_begin;
        if (rel_off > tlen || len > size_t(tlen - rel_off)) return false;
        uint64_t foff = data_base + t.off_begin + rel_off;
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = len;
        uint64_t cur = foff;
        while (rem > 0) {
            ssize_t r = ::pread(fd, p, rem, static_cast<off_t>(cur));
            if (r <= 0) return false;
            p += r;
            cur += uint64_t(r);
            rem -= size_t(r);
        }
#ifdef POSIX_FADV_DONTNEED
        ::posix_fadvise(fd, static_cast<off_t>(foff), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
#endif
        return true;
    }

    bool read_all(const std::string& name, std::vector<uint8_t>& out) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        size_t len = size_t(it->second.off_end - it->second.off_begin);
        out.resize(len);
        return read_range(it->second, 0, out.data(), len);
    }

    // Batched column slice: reads chunks of `batch_rows` contiguous rows -> slices [col0..col0+local_K)
    // Eliminates thousands of tiny 4 KiB preads!
    bool read_bf16_col_slice(const std::string& name, uint32_t N, uint32_t full_K,
                             uint32_t col0, uint32_t local_K, std::vector<uint16_t>& out) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        out.resize(uint64_t(N) * local_K);
        const uint32_t batch = 256u;
        std::vector<uint16_t> chunk(uint64_t(batch) * full_K);
        for (uint32_t r0 = 0; r0 < N; r0 += batch) {
            uint32_t rc = std::min(batch, N - r0);
            if (!read_range(it->second, uint64_t(r0) * full_K * 2ull,
                            chunk.data(), uint64_t(rc) * full_K * 2ull)) {
                return false;
            }
            for (uint32_t i = 0; i < rc; i++) {
                std::memcpy(out.data() + uint64_t(r0 + i) * local_K,
                            chunk.data() + uint64_t(i) * full_K + col0,
                            uint64_t(local_K) * 2ull);
            }
        }
        return true;
    }
};

// ============================================================================
// 4. Streaming File Writer with Section Alignment, Tensor Registry, & XXH64
// ============================================================================
bool pwrite_all(int fd, const void* buf, size_t len, uint64_t off) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t rem = len;
    uint64_t cur = off;
    while (rem > 0) {
        ssize_t w = ::pwrite(fd, p, rem, static_cast<off_t>(cur));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        p += w;
        cur += uint64_t(w);
        rem -= size_t(w);
    }
    return true;
}

class PackWriter {
public:
    int fd = -1;
    uint64_t file_pos = 0;
    std::vector<PackV6SectionDesc> sections;
    std::vector<PackV6TensorDesc>  tensors;

    bool sec_open = false;
    PackV6SectionDesc cur_sec{};
    uint32_t cur_sec_idx = 0;
    uint64_t sec_rel_pos = 0;
    Xxh64Stream sec_hash{};
    std::vector<uint8_t> zero_pad;

    PackWriter() : zero_pad(4096, 0) {}
    PackWriter(const PackWriter&) = delete;
    PackWriter& operator=(const PackWriter&) = delete;
    ~PackWriter() {
        if (fd >= 0) ::close(fd);
    }

    // Writes in place: callers that must not destroy an existing file pass a staged path (kimi_pack_v6 does).
    bool open(const std::string& path, uint64_t manifest_reserve) {
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) return false;
        file_pos = align_up(manifest_reserve, PACK_V6_HUGEPAGE_ALIGN);
        return true;
    }

    bool begin_section(PackV6SectionKind kind, uint32_t flags = 0u) {
        if (sec_open) return false;
        file_pos = align_up(file_pos, PACK_V6_HUGEPAGE_ALIGN);
        cur_sec = {};
        cur_sec.kind = kind;
        cur_sec.flags = flags;
        cur_sec.file_off = file_pos;
        cur_sec_idx = static_cast<uint32_t>(sections.size());
        sec_rel_pos = 0;
        sec_hash.reset(0);
        sec_open = true;
        return true;
    }

    bool write_section_bytes(const void* data, size_t len) {
        if (!sec_open) return false;
        if (len == 0) return true;
        uint64_t off = cur_sec.file_off + sec_rel_pos;
        if (!pwrite_all(fd, data, len, off)) return false;
        sec_hash.update(data, len);
        sec_rel_pos += len;
#ifdef POSIX_FADV_DONTNEED
        if (len >= (1ull << 20)) {
            ::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
        }
#endif
        return true;
    }

    bool align_in_section(uint64_t alignment) {
        uint64_t aligned = align_up(sec_rel_pos, alignment);
        uint64_t pad = aligned - sec_rel_pos;
        while (pad > 0) {
            size_t n = static_cast<size_t>(std::min<uint64_t>(pad, zero_pad.size()));
            if (!write_section_bytes(zero_pad.data(), n)) return false;
            pad -= n;
        }
        return true;
    }

    bool append_tensor(const char* name, PackV6Dtype dtype, PackV6Layout layout,
                       uint32_t layer_idx, const void* data, size_t len,
                       uint32_t rank_row0, uint32_t rank_rows,
                       uint32_t d0, uint32_t d1 = 0, uint32_t d2 = 0, uint32_t d3 = 0) {
        if (!sec_open) return false;
        if (!align_in_section(PACK_V6_TENSOR_ALIGN)) return false;
        PackV6TensorDesc td{};
        std::strncpy(td.name, name, sizeof(td.name) - 1);
        td.section_idx = cur_sec_idx;
        td.dtype = dtype;
        td.layout = layout;
        td.layer_idx = layer_idx;
        td.offset_in_section = sec_rel_pos;
        td.byte_len = len;
        td.rank_row0 = rank_row0;
        td.rank_rows = rank_rows;
        td.dims[0] = d0; td.dims[1] = d1; td.dims[2] = d2; td.dims[3] = d3;
        td.xxh64 = xxh64(data, len, 0);
        if (!write_section_bytes(data, len)) return false;
        tensors.push_back(td);
        return true;
    }

    bool end_section(uint32_t* out_sec_idx = nullptr) {
        if (!sec_open) return false;
        cur_sec.logical_bytes = sec_rel_pos;
        cur_sec.xxh64 = sec_hash.digest();
        uint64_t disk_bytes = align_up(sec_rel_pos, PACK_V6_DIRECT_ALIGN);
        uint64_t tail_pad = disk_bytes - sec_rel_pos;
        if (tail_pad > 0) {
            // Tail padding is outside logical_bytes (not included in section.xxh64)
            uint64_t off = cur_sec.file_off + sec_rel_pos;
            if (!pwrite_all(fd, zero_pad.data(), size_t(tail_pad), off)) return false;
        }
        cur_sec.file_bytes = disk_bytes;
        file_pos = cur_sec.file_off + disk_bytes;
#ifdef POSIX_FADV_DONTNEED
        ::posix_fadvise(fd, static_cast<off_t>(cur_sec.file_off),
                        static_cast<off_t>(cur_sec.file_bytes), POSIX_FADV_DONTNEED);
#endif
        if (out_sec_idx) *out_sec_idx = cur_sec_idx;
        sections.push_back(cur_sec);
        sec_open = false;
        return true;
    }

    // Writes the header page and the manifest, sets the final file size, then flushes the file to stable storage
    // and closes it. Logs the failing step; on an early failure the destructor closes the descriptor.
    bool finish(const std::vector<uint8_t>& hdr_page, const std::vector<uint8_t>& manifest, uint64_t total_bytes,
                const std::string& path) {
        if (fd < 0) return false;
        if (!pwrite_all(fd, hdr_page.data(), hdr_page.size(), 0) ||
            !pwrite_all(fd, manifest.data(), manifest.size(), PACK_V6_HEADER_BYTES) ||
            ::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
            std::fprintf(stderr, "[pack_v6] Failed to write the header / manifest of %s: %s\n", path.c_str(),
                         std::strerror(errno));
            return false;
        }
        int err = 0;
        while (::fsync(fd) != 0) {
            if (errno != EINTR) { err = errno; break; }
        }
#ifdef POSIX_FADV_DONTNEED
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        if (::close(fd) != 0 && err == 0 && errno != EINTR) err = errno;
        fd = -1;
        if (err != 0) std::fprintf(stderr, "[pack_v6] Failed to sync %s to disk: %s\n", path.c_str(), std::strerror(err));
        return err == 0;
    }
};

// In-memory staging buffer for parallel layer packing (serialized to PackWriter in exact layer order)
struct StagedTensor {
    std::string name;
    PackV6Dtype dtype = DTYPE_BF16;
    PackV6Layout layout = LAYOUT_ROW_MAJOR;
    uint32_t layer_idx = 0;
    uint32_t rank_row0 = 0;
    uint32_t rank_rows = 0;
    uint32_t dims[4]{};
    std::vector<uint8_t> data;
};

// Pack dense matrix either as L1 MXFP8 (w + scales) or lossless EC-MXFP8 blob
bool stage_quant_matrix(std::vector<StagedTensor>& dst,
                        const std::string& base_name,
                        uint32_t layer_idx,
                        const uint16_t* bf16_src,
                        uint32_t N, uint32_t K,
                        uint32_t rank_row0, uint32_t rank_rows,
                        bool use_ec_mxfp8,
                        std::atomic<uint64_t>& ec_weighted_bpw_num,
                        std::atomic<uint64_t>& ec_weighted_bpw_den) {
    if (use_ec_mxfp8) {
        StagedTensor t{};
        t.name = base_name + ".ec";
        t.dtype = DTYPE_EC_MXFP8;
        t.layout = LAYOUT_EC_MXFP8_BLOB;
        t.layer_idx = layer_idx;
        t.rank_row0 = rank_row0;
        t.rank_rows = rank_rows;
        t.dims[0] = N; t.dims[1] = K;
        double bpw = 0.0;
        if (!quantize_bf16_to_ec_mxfp8_blob(bf16_src, N, K, t.data, &bpw)) return false;
        uint64_t elems = uint64_t(N) * K;
        ec_weighted_bpw_num.fetch_add(static_cast<uint64_t>(std::llround(bpw * double(elems))),
                                      std::memory_order_relaxed);
        ec_weighted_bpw_den.fetch_add(elems, std::memory_order_relaxed);
        dst.push_back(std::move(t));
        return true;
    } else {
        StagedTensor tw{}, ts{};
        tw.name = base_name + ".w";
        tw.dtype = DTYPE_MXFP8_L1_W;
        tw.layout = LAYOUT_L1_TILE_8X64;
        tw.layer_idx = layer_idx;
        tw.rank_row0 = rank_row0;
        tw.rank_rows = rank_rows;
        tw.dims[0] = N; tw.dims[1] = K;
        tw.data.resize(uint64_t(N) * K);

        ts.name = base_name + ".s";
        ts.dtype = DTYPE_MXFP8_SCALE;
        ts.layout = LAYOUT_ROW_MAJOR;
        ts.layer_idx = layer_idx;
        ts.rank_row0 = rank_row0;
        ts.rank_rows = rank_rows;
        ts.dims[0] = N; ts.dims[1] = K >> 5u;
        ts.data.resize(uint64_t(N) * (K >> 5u));

        quantize_bf16_to_l1_mxfp8_exact(bf16_src, N, K, tw.data.data(), ts.data.data());
        dst.push_back(std::move(tw));
        dst.push_back(std::move(ts));
        return true;
    }
}

bool pack_sign_bits(const std::vector<uint8_t>& raw_i8, uint32_t expected_len,
                    std::vector<uint8_t>& out_bits) {
    if (raw_i8.size() != expected_len || (expected_len & 7u) != 0u) return false;
    out_bits.assign(expected_len >> 3u, 0u);
    const int8_t* s = reinterpret_cast<const int8_t*>(raw_i8.data());
    for (uint32_t i = 0; i < expected_len; i++) {
        if (s[i] != 1 && s[i] != -1) return false;
        if (s[i] == -1) out_bits[i >> 3u] |= static_cast<uint8_t>(1u << (i & 7u));
    }
    return true;
}

bool make_tp5_compact_signs(uint8_t* tail, const std::vector<uint8_t>& in, const std::vector<uint8_t>& out,
                           const std::array<const uint16_t*, 3>& scales) {
    namespace cs = kimi::moe_cs;
    std::memset(tail, 0, cs::kSignTailBytes);
    for (uint32_t side = 0u; side < 2u; ++side) {
        const auto& signs = side == 0u ? in : out;
        auto* relative = tail + side * cs::kMaskWords * sizeof(uint32_t);
        for (uint32_t block = 0u; block < cs::kBlocks; ++block) {
            bool nonzero = false;
            const uint32_t first_table = side == 0u ? 0u : 2u;
            const uint32_t end_table = side == 0u ? 2u : 3u;
            for (uint32_t table = first_table; table < end_table; ++table) {
                for (uint32_t expert = 0u; expert < KIMI_EXPERTS; ++expert) {
                    const uint16_t magnitude = scales[table][size_t(expert) * cs::kBlocks + block] & 0x7FFFu;
                    if (magnitude >= 0x7C00u) return false;
                    nonzero |= magnitude != 0u;
                }
            }
            constexpr uint32_t block_bytes = 16u;
            const uint32_t begin = block * block_bytes;
            const uint8_t polarity = (signs[begin] & 1u) != 0u ? 0xFFu : 0u;
            for (uint32_t i = begin; i < begin + block_bytes; ++i) {
                relative[i] = signs[i] ^ polarity;
                if (!nonzero && relative[i] != 0u) return false;
            }
        }
    }
    std::memcpy(tail + cs::kTailMagicOff, &cs::kTailMagic, sizeof(cs::kTailMagic));
    std::memcpy(tail + cs::kTailMagicOff + sizeof(cs::kTailMagic), &cs::kTailVersion, sizeof(cs::kTailVersion));
    return true;
}

}  // namespace

// ============================================================================
// Public Deterministic Math & Checksum Primitives
// ============================================================================
uint64_t xxh64(const void* data, size_t len, uint64_t seed) {
    Xxh64Stream st;
    st.reset(seed);
    st.update(data, len);
    return st.digest();
}

// Bit-exact IEEE-754 FP32 -> OCP E4M3FN saturating round-to-nearest-even.
// Zero libm calls, independent of CPU rounding mode, matches GB10 PTX cvt.rn.satfinite.e4m3x2.f32!
uint8_t f32_to_e4m3fn_exact(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    uint8_t sign = static_cast<uint8_t>((u >> 24u) & 0x80u);
    uint32_t abs_u = u & 0x7FFFFFFFu;

    // NaN -> E4M3FN NaN (PTX cvt.rn.satfinite.e4m3x2.f32 emits 0x7F / sign|0x7F; preserve sign on NaN)
    if (abs_u > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    // Saturate >= 448.0f (including +inf/-inf) to max finite E4M3FN (e=15, m=6 -> 0x7E)
    if (abs_u >= 0x43E00000u) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    // Normal E4M3FN range: abs >= 2^-6 (exp32 >= 121 -> 0x3C800000)
    if (abs_u >= 0x3C800000u) {
        uint32_t exp32 = abs_u >> 23u;
        uint32_t e4 = exp32 - 120u;           // 1..15
        uint32_t m23 = abs_u & 0x7FFFFFu;
        uint32_t m3 = m23 >> 20u;             // 0..7
        uint32_t rem = m23 & 0xFFFFFu;
        bool round_up = (rem > 0x80000u) || (rem == 0x80000u && ((m3 & 1u) != 0u));
        uint32_t payload = (e4 << 3u) | m3;
        if (round_up) payload++;
        if (payload > 0x7Eu) payload = 0x7Eu; // Clamp 448.0 max finite (never produce NaN from finite!)
        return static_cast<uint8_t>(sign | payload);
    }
    // Subnormal E4M3FN range: [2^-10, 2^-6) -> exp32 in [117..120]
    uint32_t exp32 = abs_u >> 23u;
    if (exp32 < 117u) {
        return sign;  // Strictly < 0.5 * 2^-9 -> rounds to signed zero
    }
    uint32_t sig = 0x800000u | (abs_u & 0x7FFFFFu);
    uint32_t shift = 141u - exp32;            // 21..24
    uint32_t q = sig >> shift;                // 0..7
    uint32_t half = 1u << (shift - 1u);
    uint32_t rem = sig & ((1u << shift) - 1u);
    bool round_up = (rem > half) || (rem == half && ((q & 1u) != 0u));
    uint32_t payload = q + (round_up ? 1u : 0u);  // If 7+1=8 -> 0x08 (exact min normal!)
    return static_cast<uint8_t>(sign | payload);
}

void quantize_bf16_to_l1_mxfp8_exact(
    const uint16_t* bf16_src, uint32_t N, uint32_t K,
    uint8_t* dst_l1_w, uint8_t* dst_scales)
{
    if (!bf16_src || !dst_l1_w || !dst_scales || N == 0u || (N & 7u) != 0u || K == 0u || (K & 63u) != 0u) return;
    const uint32_t KB = K >> 5u;
    const uint32_t P  = K >> 6u;
    for (uint32_t n = 0; n < N; n++) {
        const uint16_t* row = bf16_src + uint64_t(n) * K;
        uint8_t* srow = dst_scales + uint64_t(n) * KB;
        for (uint32_t p = 0; p < P; p++) {
            uint64_t tidx = uint64_t(n >> 3u) * P + p;
            uint8_t* tile_row = dst_l1_w + tidx * 512ull + uint64_t(n & 7u) * 64ull;
            for (uint32_t half = 0; half < 2u; half++) {
                uint32_t kb = 2u * p + half;
                const uint16_t* blk = row + kb * 32u;
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    vals[i] = bf16_to_f32(blk[i]);
                    float a = std::fabs(vals[i]);
                    if (a > amax) amax = a;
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
                uint8_t* dst32 = tile_row + half * 32u;
                for (int i = 0; i < 32; i++) {
                    dst32[i] = f32_to_e4m3fn_exact(vals[i] * inv);
                }
            }
        }
    }
}

bool quantize_bf16_to_ec_mxfp8_blob(
    const uint16_t* bf16_src, uint32_t N, uint32_t K,
    std::vector<uint8_t>& out_blob, double* out_avg_bpw)
{
    if (!bf16_src || N == 0u || (N & 7u) != 0u || K == 0u || (K & 63u) != 0u) return false;
    const uint32_t KB = K >> 5u;
    const uint32_t P  = K >> 6u;
    const uint64_t total = uint64_t(N) * K;

    // 1. Quantize to row-major E4M3FN + UE8M0 scales using exact primitive
    std::vector<uint8_t> e4m3_rm(total);
    std::vector<uint8_t> scales_rm(uint64_t(N) * KB);
    uint64_t freq[16] = {};

    for (uint32_t n = 0; n < N; n++) {
        const uint16_t* row = bf16_src + uint64_t(n) * K;
        uint8_t* wrow = e4m3_rm.data() + uint64_t(n) * K;
        uint8_t* srow = scales_rm.data() + uint64_t(n) * KB;
        for (uint32_t kb = 0; kb < KB; kb++) {
            const uint16_t* blk = row + kb * 32u;
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                vals[i] = bf16_to_f32(blk[i]);
                float a = std::fabs(vals[i]);
                if (a > amax) amax = a;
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
            uint8_t* dst32 = wrow + kb * 32u;
            for (int i = 0; i < 32; i++) {
                uint8_t q = f32_to_e4m3fn_exact(vals[i] * inv);
                dst32[i] = q;
                freq[(q >> 3u) & 0xFu]++;
            }
        }
    }

    // 2. Build <=8-bit canonical Huffman table for 16 exponent symbols (exact Kraft sum = 256)
    int order[16];
    for (int i = 0; i < 16; i++) order[i] = i;
    std::sort(order, order + 16, [&](int a, int b) {
        if (freq[a] != freq[b]) return freq[a] > freq[b];
        return a < b;
    });

    struct Node { uint64_t f; int l, r; };
    Node tree[31];
    std::vector<int> active;
    active.reserve(16);
    for (int i = 0; i < 16; i++) {
        tree[i] = {std::max<uint64_t>(freq[i], 1ull), -1, -1};
        active.push_back(i);
    }
    int next_id = 16;
    while (active.size() > 1) {
        std::sort(active.begin(), active.end(), [&](int a, int b) { return tree[a].f > tree[b].f; });
        int b = active.back(); active.pop_back();
        int a = active.back(); active.pop_back();
        tree[next_id] = {tree[a].f + tree[b].f, a, b};
        active.push_back(next_id++);
    }
    int len[16]{};
    auto dfs = [&](auto&& self, int u, int d) -> void {
        if (u < 16) { len[u] = std::max(1, d); return; }
        self(self, tree[u].l, d + 1);
        self(self, tree[u].r, d + 1);
    };
    dfs(dfs, active[0], 0);

    for (int i = 0; i < 16; i++) if (len[i] > 8) len[i] = 8;
    int kraft = 0;
    for (int i = 0; i < 16; i++) kraft += (1 << (8 - len[i]));
    while (kraft > 256) {
        for (int k = 15; k >= 0; k--) {
            int s = order[k];
            if (len[s] < 8) {
                kraft -= (1 << (8 - len[s]));
                len[s]++;
                kraft += (1 << (8 - len[s]));
                break;
            }
        }
    }
    while (kraft < 256) {
        for (int k = 0; k < 16; k++) {
            int s = order[k];
            if (len[s] > 1 && kraft + (1 << (8 - len[s])) <= 256) {
                kraft += (1 << (8 - len[s]));
                len[s]--;
                break;
            }
        }
    }

    int sym_by_len[16];
    for (int i = 0; i < 16; i++) sym_by_len[i] = i;
    std::sort(sym_by_len, sym_by_len + 16, [&](int a, int b) {
        if (len[a] != len[b]) return len[a] < len[b];
        return a < b;
    });
    uint32_t code_lsb[16]{};
    uint32_t c = 0;
    int prev_l = len[sym_by_len[0]];
    for (int i = 0; i < 16; i++) {
        int s = sym_by_len[i];
        c <<= (len[s] - prev_l);
        uint32_t rev = 0;
        for (int b = 0; b < len[s]; b++) rev = (rev << 1u) | ((c >> b) & 1u);
        code_lsb[s] = rev;
        c++;
        prev_l = len[s];
    }

    EcMxfp8BlobHdr hdr{};
    hdr.magic = EC_MXFP8_MAGIC;
    hdr.N = N;
    hdr.K = K;
    std::memset(hdr.lut, 0, sizeof(hdr.lut));
    for (int s = 0; s < 16; s++) {
        uint32_t l = uint32_t(len[s]);
        uint32_t cl = code_lsb[s];
        uint32_t step = 1u << l;
        for (uint32_t idx = cl; idx < 256u; idx += step) {
            hdr.lut[idx] = static_cast<uint8_t>((s << 4u) | l);
        }
    }

    // 3. Encode fixed [N, K/64, 36], row_off [N], and 8B-aligned per-row LSB-first exp_bits
    const uint64_t fixed_bytes = uint64_t(N) * P * 36ull;
    const uint64_t row_off_bytes = uint64_t(N) * 4ull;
    std::vector<uint8_t> fixed(fixed_bytes, 0);
    std::vector<uint32_t> row_off(N, 0);
    std::vector<uint8_t> exp_bits;
    exp_bits.reserve(total / 3 + 64);

    uint64_t total_exp_bits = 0;
    for (uint32_t r = 0; r < N; r++) {
        while ((exp_bits.size() & 7u) != 0u) exp_bits.push_back(0);
        row_off[r] = static_cast<uint32_t>(exp_bits.size());

        const uint8_t* wrow = e4m3_rm.data() + uint64_t(r) * K;
        const uint8_t* srow = scales_rm.data() + uint64_t(r) * KB;
        uint64_t bb = 0;
        uint32_t nb = 0;
        for (uint32_t p = 0; p < P; p++) {
            uint8_t* fp = fixed.data() + (uint64_t(r) * P + p) * 36ull;
            fp[0] = srow[2u * p];
            fp[1] = srow[2u * p + 1u];
            fp[2] = 0;
            fp[3] = 0;
            for (uint32_t q = 0; q < 8u; q++) {
                uint32_t nib8 = 0;
                for (uint32_t j = 0; j < 8u; j++) {
                    uint8_t b = wrow[p * 64u + q * 8u + j];
                    uint32_t nib = (b & 7u) | ((b >> 4u) & 8u);
                    nib8 |= (nib << (4u * j));
                    uint32_t e = (b >> 3u) & 0xFu;
                    bb |= (uint64_t(code_lsb[e]) << nb);
                    nb += uint32_t(len[e]);
                    total_exp_bits += uint64_t(len[e]);
                    while (nb >= 8u) {
                        exp_bits.push_back(static_cast<uint8_t>(bb & 0xFFu));
                        bb >>= 8u;
                        nb -= 8u;
                    }
                }
                std::memcpy(fp + 4u + q * 4u, &nib8, 4);
            }
        }
        if (nb > 0u) exp_bits.push_back(static_cast<uint8_t>(bb & 0xFFu));
    }
    for (int i = 0; i < 16; i++) exp_bits.push_back(0);

    hdr.fixed_bytes = static_cast<uint32_t>(fixed_bytes);
    hdr.exp_bytes = static_cast<uint32_t>(exp_bits.size());
    hdr.row_off_bytes = static_cast<uint32_t>(row_off_bytes);

    // Assemble self-describing blob: [hdr | fixed | row_off | exp_bits]
    out_blob.resize(sizeof(EcMxfp8BlobHdr) + fixed_bytes + row_off_bytes + exp_bits.size());
    uint8_t* p = out_blob.data();
    std::memcpy(p, &hdr, sizeof(hdr)); p += sizeof(hdr);
    std::memcpy(p, fixed.data(), fixed_bytes); p += fixed_bytes;
    std::memcpy(p, row_off.data(), row_off_bytes); p += row_off_bytes;
    std::memcpy(p, exp_bits.data(), exp_bits.size());

    if (out_avg_bpw) {
        *out_avg_bpw = 4.25 + double(total_exp_bits) / double(total);
    }
    return true;
}

bool decode_ec_mxfp8_blob_to_l1(
    const uint8_t* blob, size_t blob_bytes,
    uint8_t* dst_l1_w, uint8_t* dst_scales)
{
    if (!blob || !dst_l1_w || !dst_scales || blob_bytes < sizeof(EcMxfp8BlobHdr)) return false;
    EcMxfp8BlobHdr hdr{};
    std::memcpy(&hdr, blob, sizeof(hdr));
    if (hdr.magic != EC_MXFP8_MAGIC || hdr.N == 0u || (hdr.N & 7u) != 0u ||
        hdr.K == 0u || (hdr.K & 63u) != 0u) return false;
    const uint32_t P = hdr.K >> 6u;
    const uint32_t KB = hdr.K >> 5u;
    const uint64_t expected_fixed = uint64_t(hdr.N) * P * 36ull;
    const uint64_t expected_roff = uint64_t(hdr.N) * 4ull;
    if (hdr.fixed_bytes != expected_fixed || hdr.row_off_bytes != expected_roff) return false;
    const uint64_t need = sizeof(EcMxfp8BlobHdr) + uint64_t(hdr.fixed_bytes) +
                          uint64_t(hdr.row_off_bytes) + uint64_t(hdr.exp_bytes);
    if (blob_bytes < need || hdr.exp_bytes < 16u) return false;

    const uint8_t* fixed = blob + sizeof(EcMxfp8BlobHdr);
    const uint32_t* row_off = reinterpret_cast<const uint32_t*>(fixed + hdr.fixed_bytes);
    const uint8_t* exp_bits = reinterpret_cast<const uint8_t*>(row_off) + hdr.row_off_bytes;

    for (uint32_t r = 0; r < hdr.N; r++) {
        uint32_t ro = row_off[r];
        if (ro + 8u > hdr.exp_bytes) return false;
        const uint8_t* ep = exp_bits + ro;
        const uint8_t* ep_end = exp_bits + hdr.exp_bytes;
        uint64_t bb = 0;
        std::memcpy(&bb, ep, 8);
        ep += 8;
        uint32_t nb = 64u;

        uint8_t* srow = dst_scales + uint64_t(r) * KB;
        for (uint32_t p = 0; p < P; p++) {
            const uint8_t* fp = fixed + (uint64_t(r) * P + p) * 36ull;
            srow[2u * p]      = fp[0];
            srow[2u * p + 1u] = fp[1];
            uint64_t tidx = uint64_t(r >> 3u) * P + p;
            uint8_t* tile_row = dst_l1_w + tidx * 512ull + uint64_t(r & 7u) * 64ull;
            for (uint32_t q = 0; q < 8u; q++) {
                uint32_t nib8 = 0;
                std::memcpy(&nib8, fp + 4u + q * 4u, 4);
                for (uint32_t j = 0; j < 8u; j++) {
                    if (nb < 16u && ep < ep_end) {
                        uint32_t pull = static_cast<uint32_t>(std::min<ptrdiff_t>(4, ep_end - ep));
                        uint32_t w = 0;
                        std::memcpy(&w, ep, pull);
                        bb |= (uint64_t(w) << nb);
                        nb += pull * 8u;
                        ep += pull;
                    }
                    uint8_t ent = hdr.lut[bb & 0xFFu];
                    uint32_t elen = ent & 0xFu;
                    uint32_t esym = (ent >> 4u) & 0xFu;
                    if (elen == 0u || elen > 8u) return false;
                    bb >>= elen;
                    nb -= elen;
                    uint32_t nib = (nib8 >> (4u * j)) & 0xFu;
                    uint8_t byte_out = static_cast<uint8_t>(((nib & 8u) << 4u) | (esym << 3u) | (nib & 7u));
                    tile_row[q * 8u + j] = byte_out;
                }
            }
        }
    }
    return true;
}

// Permute MLA kv_b_bf16 [H=16, 256, L=512] ->
//   w_uk [H=16, D=128, L=512] (rows 0..127 of each head)
//   w_uv_coalesced [H=16][L/2=256][D=128][2 BF16] (rows 128..255 of each head, transposed & paired!)
static void split_and_coalesce_mla_kvb_heads(
    const uint16_t* kv_b_bf16,
    uint16_t* dst_w_uk,
    uint16_t* dst_w_uv_coalesced,
    uint32_t heads)
{
    constexpr uint32_t D = KIMI_HEAD_DIM;    // 128
    constexpr uint32_t L = KIMI_KV_LATENT;   // 512
    for (uint32_t h = 0; h < heads; h++) {
        const uint16_t* h_src = kv_b_bf16 + uint64_t(h) * (2u * D) * L;
        // 1. W_uk: rows [0..128) contiguous
        std::memcpy(dst_w_uk + uint64_t(h) * D * L, h_src, uint64_t(D) * L * sizeof(uint16_t));
        // 2. W_uv: rows [128..256) coalesced as [h][lp=0..255][d=0..127][2]
        const uint16_t* v_src = h_src + uint64_t(D) * L;
        uint16_t* v_dst = dst_w_uv_coalesced + uint64_t(h) * (L / 2u) * D * 2u;
        for (uint32_t lp = 0; lp < L / 2u; lp++) {
            uint16_t* lp_dst = v_dst + uint64_t(lp) * D * 2u;
            for (uint32_t d = 0; d < D; d++) {
                lp_dst[d * 2u + 0u] = v_src[uint64_t(d) * L + 2u * lp + 0u];
                lp_dst[d * 2u + 1u] = v_src[uint64_t(d) * L + 2u * lp + 1u];
            }
        }
    }
}

void split_and_coalesce_mla_kvb(const uint16_t* kv_b_bf16,
                               uint16_t* dst_w_uk, uint16_t* dst_w_uv_coalesced) {
    split_and_coalesce_mla_kvb_heads(kv_b_bf16, dst_w_uk, dst_w_uv_coalesced, KIMI_HEADS_TP6);
}

// ============================================================================
// 5. Streaming Single-Pass Shard Packer
// ============================================================================
bool pack_shard_v6(const PackV6Options& opts, PackV6Summary* out_summary) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    const bool tp5_probe = opts.world_size == 5u;
    const bool tp5_compact = opts.tp5_compact_expert_scales;
    const bool tp5_rotated = opts.tp5_rotate_moe_shards;
    if ((opts.world_size != KIMI_TP_WORLD && !tp5_probe) || opts.rank >= opts.world_size) {
        std::fprintf(stderr, "[pack_v6] Invalid rank=%u world=%u (expected TP6)\n",
                     opts.rank, opts.world_size);
        return false;
    }
    if (opts.start_layer >= KIMI_NUM_LAYERS ||
        opts.num_layers == 0u ||
        opts.num_layers > KIMI_NUM_LAYERS - opts.start_layer) {
        std::fprintf(stderr, "[pack_v6] Invalid layer range [%u, %u)\n",
                     opts.start_layer, opts.start_layer + opts.num_layers);
        return false;
    }
    if (tp5_probe && opts.compact_scales) {
        std::fprintf(stderr, "[pack_v6] Experimental TP5 does not support the legacy scale format\n");
        return false;
    }
    if (tp5_compact && (!tp5_probe || !opts.pack_moe)) {
        std::fprintf(stderr, "[pack_v6] Experimental TP5 compact scales require TP5 MoE packing\n");
        return false;
    }
    if (tp5_rotated && (!tp5_probe || !opts.pack_moe)) {
        std::fprintf(stderr, "[pack_v6] Rotating expert shards require TP5 MoE packing\n");
        return false;
    }
#ifdef __linux__
    mallopt(M_MMAP_THRESHOLD, 8 * 1024 * 1024);
#endif

    const uint64_t MANIFEST_RESERVE = PACK_V6_HUGEPAGE_ALIGN;  // 2 MiB (holds >15,000 tensors)
    PackWriter pw;
    if (!pw.open(opts.out_path, MANIFEST_RESERVE)) {
        std::fprintf(stderr, "[pack_v6] Failed to open output %s: %s\n", opts.out_path.c_str(), std::strerror(errno));
        return false;
    }

    const uint32_t num_threads = std::max(1u, opts.num_threads);
    const uint32_t rank = opts.rank;
    const auto heads = kimi::shards::attention_heads(opts.world_size, rank);
    const uint32_t padded_heads = kimi::shards::packed_attention_heads(opts.world_size, rank);
    const uint32_t attn_begin = heads.first * KIMI_HEAD_DIM;
    const uint32_t attn_rows = heads.count * KIMI_HEAD_DIM;
    const uint32_t attn_padded = padded_heads * KIMI_HEAD_DIM;
    const auto dense = kimi::shards::dense_channels(opts.world_size, rank);
    const uint32_t dense_padded = kimi::shards::packed_dense_channels(opts.world_size, rank);
    const auto fixed_shard = kimi::shards::routed_units(opts.world_size, rank);
    const auto fixed_layout = kimi::shards::full_expert_layout(fixed_shard.count);
    static_assert(kimi::shards::full_expert_layout(4u).record_bytes == KIMI_EXPERT_STRIDE_FULL);
    static_assert(kimi::shards::compact_expert_layout(4u).record_bytes == KIMI_EXPERT_STRIDE_CS);
    auto stride_for_units = [&](uint32_t units) -> uint32_t {
        if (opts.compact_scales) return KIMI_EXPERT_STRIDE_COMP;
        if (tp5_compact) return static_cast<uint32_t>(kimi::shards::compact_expert_layout(units).record_bytes);
        return static_cast<uint32_t>(kimi::shards::full_expert_layout(units).record_bytes);
    };
    std::atomic<uint64_t> ec_bpw_num{0};
    std::atomic<uint64_t> ec_bpw_den{0};

    uint32_t flags = PACK_V6_FLAG_SHARDED_ROUTED |
                     PACK_V6_FLAG_COALESCED_WUV;
    if (opts.sharded_embed)  flags |= PACK_V6_FLAG_SHARDED_EMBED;
    if (opts.use_ec_mxfp8)   flags |= PACK_V6_FLAG_EC_MXFP8;
    if (opts.compact_scales) flags |= PACK_V6_FLAG_COMPACT_SCALES;
    if (opts.pack_vocab)     flags |= PACK_V6_FLAG_HAS_VOCAB;
    if (!opts.dspark_dir.empty()) flags |= PACK_V6_FLAG_HAS_DSPARK;
    if (tp5_probe) flags |= PACK_V6_FLAG_TP5_EXPERIMENT;
    if (tp5_compact) flags |= PACK_V6_FLAG_COMPACT_EXPERT_SCALES;
    if (tp5_rotated) flags |= PACK_V6_FLAG_TP5_ROTATED_MOE;

    uint32_t sec_idx_map[SEC_MAX];
    for (uint32_t i = 0; i < SEC_MAX; i++) sec_idx_map[i] = 0xFFFFFFFFu;

    // ------------------------------------------------------------------------
    // Section 0: SEC_VOCAB (sharded embed_tokens + sharded lm_head + final norms)
    // ------------------------------------------------------------------------
    if (opts.pack_vocab) {
        StReader vf;
        std::string vp = opts.model_dir + "/dense/exlr8-vocab.safetensors";
        if (!vf.open(vp)) {
            std::fprintf(stderr, "[pack_v6] Failed to open %s\n", vp.c_str());
            return false;
        }
        auto it_e  = vf.tensors.find("embed_tokens.bf16");
        auto it_h  = vf.tensors.find("lm_head.bf16");
        auto it_n  = vf.tensors.find("norm.weight");
        auto it_rn = vf.tensors.find("output_attn_res_norm.weight");
        auto it_rp = vf.tensors.find("output_attn_res_proj.bf16");
        if (it_e == vf.tensors.end() || it_h == vf.tensors.end() ||
            it_n == vf.tensors.end() || it_rn == vf.tensors.end() || it_rp == vf.tensors.end()) {
            std::fprintf(stderr, "[pack_v6] Missing vocab tensors in %s\n", vp.c_str());
            return false;
        }

        if (!pw.begin_section(SEC_VOCAB)) return false;
        const auto vs = kimi::shards::vocab_rows(opts.world_size, rank);

        // 1. If sharded_embed, place TP6 slice inside SEC_VOCAB; otherwise full embed goes in dedicated SEC_EMBED!
        if (opts.sharded_embed) {
            std::vector<uint8_t> embed_slice(uint64_t(vs.count) * KIMI_HIDDEN * 2ull);
            if (!vf.read_range(it_e->second, uint64_t(vs.first) * KIMI_HIDDEN * 2ull,
                               embed_slice.data(), embed_slice.size())) return false;
            if (!pw.append_tensor("vocab.embed_tokens", DTYPE_BF16, LAYOUT_ROW_MAJOR,
                                  0xFFFFFFFEu, embed_slice.data(), embed_slice.size(),
                                  vs.first, vs.count, vs.count, KIMI_HIDDEN)) return false;
            embed_slice.clear(); embed_slice.shrink_to_fit();
        }

        // 2. Sharded lm_head [v_cnt, 7168] -> L1 MXFP8 or EC-MXFP8
        std::vector<uint16_t> head_slice(uint64_t(vs.count) * KIMI_HIDDEN);
        if (!vf.read_range(it_h->second, uint64_t(vs.first) * KIMI_HIDDEN * 2ull,
                           head_slice.data(), head_slice.size() * 2ull)) return false;
        std::vector<StagedTensor> head_staged;
        if (!stage_quant_matrix(head_staged, "vocab.lm_head", 0xFFFFFFFEu,
                                head_slice.data(), vs.count, KIMI_HIDDEN,
                                vs.first, vs.count, opts.use_ec_mxfp8,
                                ec_bpw_num, ec_bpw_den)) return false;
        head_slice.clear(); head_slice.shrink_to_fit();
        for (const auto& t : head_staged) {
            if (!pw.append_tensor(t.name.c_str(), t.dtype, t.layout, t.layer_idx,
                                  t.data.data(), t.data.size(),
                                  t.rank_row0, t.rank_rows,
                                  t.dims[0], t.dims[1], t.dims[2], t.dims[3])) return false;
        }
        head_staged.clear();

        // 3. Final norms [7168] BF16
        auto write_vocab_norm = [&](const StTensor& st, const char* dst_name) -> bool {
            std::vector<uint8_t> buf(KIMI_HIDDEN * 2u);
            if (!vf.read_range(st, 0, buf.data(), buf.size())) return false;
            return pw.append_tensor(dst_name, DTYPE_BF16, LAYOUT_ROW_MAJOR,
                                    0xFFFFFFFEu, buf.data(), buf.size(), 0, KIMI_HIDDEN, KIMI_HIDDEN);
        };
        if (!write_vocab_norm(it_n->second,  "vocab.norm") ||
            !write_vocab_norm(it_rn->second, "vocab.output_attn_res_norm") ||
            !write_vocab_norm(it_rp->second, "vocab.output_attn_res_proj")) return false;

        if (!pw.end_section(&sec_idx_map[SEC_VOCAB])) return false;
        if (opts.verbose) {
            std::printf("[pack_v6] SEC_VOCAB packed: %.2f MiB\n",
                        double(pw.sections[sec_idx_map[SEC_VOCAB]].logical_bytes) / (1024.0 * 1024.0));
        }

        // Dedicated SEC_EMBED for full self-contained [163840, 7168] BF16 embed_tokens!
        // Loaded as ONE monolithic 2 MiB HOST_NUMA VMM handle -> zero-copy transfer to HostNumaBuf!
        if (!opts.sharded_embed) {
            if (!pw.begin_section(SEC_EMBED)) return false;
            const uint64_t emb_bytes = uint64_t(KIMI_VOCAB) * KIMI_HIDDEN * 2ull;
            if (it_e->second.off_end - it_e->second.off_begin != emb_bytes) return false;
            // Stream in 64 MiB chunks to keep packer peak RAM low!
            std::vector<uint8_t> chunk(64ull << 20);
            Xxh64Stream thash;
            thash.reset(0);
            uint64_t off_in_sec = pw.sec_rel_pos;
            for (uint64_t rel = 0; rel < emb_bytes; rel += chunk.size()) {
                size_t n = static_cast<size_t>(std::min<uint64_t>(chunk.size(), emb_bytes - rel));
                if (!vf.read_range(it_e->second, rel, chunk.data(), n)) return false;
                thash.update(chunk.data(), n);
                if (!pw.write_section_bytes(chunk.data(), n)) return false;
            }
            PackV6TensorDesc td{};
            std::strncpy(td.name, "vocab.embed_tokens", sizeof(td.name) - 1);
            td.section_idx = pw.cur_sec_idx;
            td.dtype = DTYPE_BF16;
            td.layout = LAYOUT_ROW_MAJOR;
            td.layer_idx = 0xFFFFFFFEu;
            td.offset_in_section = off_in_sec;
            td.byte_len = emb_bytes;
            td.rank_row0 = 0u;
            td.rank_rows = KIMI_VOCAB;
            td.dims[0] = KIMI_VOCAB;
            td.dims[1] = KIMI_HIDDEN;
            td.xxh64 = thash.digest();
            pw.tensors.push_back(td);
            if (!pw.end_section(&sec_idx_map[SEC_EMBED])) return false;
            if (opts.verbose) {
                std::printf("[pack_v6] SEC_EMBED packed: %.2f MiB (self-contained full vocab)\n",
                            double(pw.sections[sec_idx_map[SEC_EMBED]].logical_bytes) / (1024.0 * 1024.0));
            }
        }
        vf.close();
    }

    // Prepare layer metadata table
    std::vector<PackV6LayerMeta> layer_metas(opts.num_layers);
    bool any_moe_layer = false;
    for (uint32_t i = 0; i < opts.num_layers; i++) {
        uint32_t L = opts.start_layer + i;
        auto& m = layer_metas[i];
        m = {};
        m.layer_idx    = L;
        m.is_mla       = (((L + 1u) % 4u == 0u) || (L + 1u == KIMI_NUM_LAYERS)) ? 1u : 0u;
        m.is_dense_ffn = (L == 0u) ? 1u : 0u;
        m.has_moe      = (!m.is_dense_ffn && opts.pack_moe) ? 1u : 0u;
        if (m.has_moe) any_moe_layer = true;
        if (!m.is_dense_ffn) {
            const auto dr = kimi::shards::routed_down_rows(opts.world_size, rank);
            const auto ur = kimi::shards::routed_up_rows(opts.world_size, rank);
            const auto rr = kimi::shards::router_rows(opts.world_size, rank);
            m.down_row0 = dr.first; m.down_rows = dr.count;
            m.up_row0   = ur.first; m.up_rows   = ur.count;
            m.router_row0 = rr.first; m.router_rows = rr.count;
        }
        m.dense_sec  = 0xFFFFFFFFu;
        m.shared_sec = 0xFFFFFFFFu;
        m.moe_sec    = 0xFFFFFFFFu;
    }
    if (any_moe_layer) flags |= PACK_V6_FLAG_HAS_MOE;

    // ------------------------------------------------------------------------
    // Section 1: SEC_DENSE (parallel batch quantization, sequential stream write)
    // ------------------------------------------------------------------------
    if (!pw.begin_section(SEC_DENSE)) return false;

    auto pack_one_dense_layer = [&](uint32_t meta_i, std::vector<StagedTensor>& out_tensors) -> bool {
        const auto& lm = layer_metas[meta_i];
        const uint32_t L = lm.layer_idx;
        char path[512];
        std::snprintf(path, sizeof(path), "%s/dense/exlr8-dense-%03u.safetensors",
                      opts.model_dir.c_str(), L);
        StReader df;
        if (!df.open(path)) {
            std::fprintf(stderr, "[pack_v6] Failed to open %s\n", path);
            return false;
        }
        char pfx[32];
        std::snprintf(pfx, sizeof(pfx), "L%02u.", L);
        std::string sp(pfx);

        auto stage_bf16_vec = [&](const char* st_name, const std::string& out_name, uint32_t elems) -> bool {
            auto it = df.tensors.find(st_name);
            if (it == df.tensors.end()) return false;
            StagedTensor t{};
            t.name = out_name;
            t.dtype = DTYPE_BF16;
            t.layout = LAYOUT_ROW_MAJOR;
            t.layer_idx = L;
            t.rank_row0 = 0; t.rank_rows = elems;
            t.dims[0] = elems;
            t.data.resize(uint64_t(elems) * 2ull);
            size_t len = size_t(it->second.off_end - it->second.off_begin);
            if (it->second.dtype == "BF16") {
                if (len != elems * 2ull || !df.read_range(it->second, 0, t.data.data(), len)) return false;
            } else if (it->second.dtype == "F32") {
                if (len != elems * 4ull) return false;
                std::vector<float> ftmp(elems);
                if (!df.read_range(it->second, 0, ftmp.data(), len)) return false;
                uint16_t* dst = reinterpret_cast<uint16_t*>(t.data.data());
                for (uint32_t i = 0; i < elems; i++) dst[i] = f32_to_bf16_rne(ftmp[i]);
            } else {
                return false;
            }
            out_tensors.push_back(std::move(t));
            return true;
        };

        auto stage_quant_rows = [&](const char* st_name, const std::string& out_name,
                                    uint32_t row0, uint32_t N, uint32_t K) -> bool {
            auto it = df.tensors.find(st_name);
            if (it == df.tensors.end()) return false;
            std::vector<uint16_t> tmp(uint64_t(N) * K);
            if (!df.read_range(it->second, uint64_t(row0) * K * 2ull,
                               tmp.data(), tmp.size() * 2ull)) return false;
            return stage_quant_matrix(out_tensors, out_name, L, tmp.data(), N, K,
                                      row0, N, opts.use_ec_mxfp8, ec_bpw_num, ec_bpw_den);
        };

        auto stage_quant_cols = [&](const char* st_name, const std::string& out_name,
                                    uint32_t N, uint32_t full_K,
                                    uint32_t col0, uint32_t local_K) -> bool {
            std::vector<uint16_t> slice;
            if (!df.read_bf16_col_slice(st_name, N, full_K, col0, local_K, slice)) return false;
            return stage_quant_matrix(out_tensors, out_name, L, slice.data(), N, local_K,
                                      0u, N, opts.use_ec_mxfp8, ec_bpw_num, ec_bpw_den);
        };

        auto stage_padded_rows = [&](const char* st_name, const std::string& out_name,
                                     uint32_t first, uint32_t rows, uint32_t pitch, uint32_t cols) -> bool {
            if (rows == pitch) return stage_quant_rows(st_name, out_name, first, rows, cols);
            auto it = df.tensors.find(st_name);
            if (it == df.tensors.end()) return false;
            std::vector<uint16_t> padded(uint64_t(pitch) * cols);
            if (!df.read_range(it->second, uint64_t(first) * cols * 2u,
                               padded.data(), uint64_t(rows) * cols * 2u)) return false;
            return stage_quant_matrix(out_tensors, out_name, L, padded.data(), pitch, cols,
                                      first, rows, opts.use_ec_mxfp8, ec_bpw_num, ec_bpw_den);
        };

        auto stage_padded_cols = [&](const char* st_name, const std::string& out_name, uint32_t rows,
                                     uint32_t full, uint32_t first, uint32_t cols, uint32_t pitch) -> bool {
            if (cols == pitch) return stage_quant_cols(st_name, out_name, rows, full, first, cols);
            std::vector<uint16_t> slice;
            if (!df.read_bf16_col_slice(st_name, rows, full, first, cols, slice)) return false;
            std::vector<uint16_t> padded(uint64_t(rows) * pitch);
            for (uint32_t row = 0u; row < rows; ++row) {
                std::copy_n(slice.data() + uint64_t(row) * cols, cols, padded.data() + uint64_t(row) * pitch);
            }
            return stage_quant_matrix(out_tensors, out_name, L, padded.data(), rows, pitch,
                                      0u, rows, opts.use_ec_mxfp8, ec_bpw_num, ec_bpw_den);
        };

        // 1. Common layer norms & residuals
        if (!stage_bf16_vec("input_layernorm.weight",         sp + "input_ln",      7168u) ||
            !stage_bf16_vec("post_attention_layernorm.weight", sp + "post_attn_ln", 7168u) ||
            !stage_bf16_vec("self_attention_res_norm.weight",  sp + "attn_res_norm", 7168u) ||
            !stage_bf16_vec("self_attention_res_proj.bf16",    sp + "attn_res_proj", 7168u) ||
            !stage_bf16_vec("mlp_res_norm.weight",             sp + "mlp_res_norm",  7168u) ||
            !stage_bf16_vec("mlp_res_proj.bf16",               sp + "mlp_res_proj",  7168u)) {
            return false;
        }

        // The extra attention slots in the probe have a zero output projection.
        if (!stage_padded_cols("self_attn.o_proj.bf16", sp + "o_proj",
                               7168u, 12288u, attn_begin, attn_rows, attn_padded)) return false;

        // 3. Attention weights (KDA vs MLA+DSA)
        if (!lm.is_mla) {
            // Pad Q, K, V and G independently to their local slot widths.
            const char* qnames[4] = {"self_attn.q_proj.bf16", "self_attn.k_proj.bf16",
                                     "self_attn.v_proj.bf16", "self_attn.g_proj.bf16"};
            std::vector<uint16_t> qkvg(uint64_t(4u * attn_padded) * 7168u);
            for (int s = 0; s < 4; s++) {
                auto it = df.tensors.find(qnames[s]);
                if (it == df.tensors.end()) return false;
                if (!df.read_range(it->second, uint64_t(attn_begin) * 7168u * 2u,
                                   qkvg.data() + uint64_t(s) * attn_padded * 7168u,
                                   uint64_t(attn_rows) * 7168u * 2u)) return false;
            }
            if (!stage_quant_matrix(out_tensors, sp + "qkvg", L, qkvg.data(), 4u * attn_padded, 7168u,
                                    attn_begin, 4u * attn_rows, opts.use_ec_mxfp8, ec_bpw_num, ec_bpw_den)) {
                return false;
            }
            qkvg.clear(); qkvg.shrink_to_fit();

            if (!stage_quant_rows("self_attn.f_a_proj.bf16", sp + "f_a", 0u, 128u, 7168u) ||
                !stage_padded_rows("self_attn.f_b_proj.bf16", sp + "f_b", attn_begin, attn_rows, attn_padded, 128u) ||
                !stage_padded_rows("self_attn.b_proj.bf16", sp + "b", heads.first, heads.count, padded_heads, 7168u)) {
                return false;
            }

            // KDA conv1d F32 [12288, 1, 4] -> TP6 [2048, 4] BF16
            auto stage_conv = [&](const char* st_name, const std::string& out_name) -> bool {
                auto it = df.tensors.find(st_name);
                if (it == df.tensors.end()) return false;
                std::vector<float> ftmp(attn_rows * 4u);
                if (!df.read_range(it->second, uint64_t(attn_begin) * 4u * 4u,
                                   ftmp.data(), ftmp.size() * 4ull)) return false;
                StagedTensor t{};
                t.name = out_name; t.dtype = DTYPE_BF16; t.layout = LAYOUT_ROW_MAJOR;
                t.layer_idx = L; t.rank_row0 = attn_begin; t.rank_rows = attn_rows;
                t.dims[0] = attn_padded; t.dims[1] = 4u;
                t.data.resize(attn_padded * 4u * 2u);
                uint16_t* dst = reinterpret_cast<uint16_t*>(t.data.data());
                for (size_t i = 0; i < ftmp.size(); i++) dst[i] = f32_to_bf16_rne(ftmp[i]);
                out_tensors.push_back(std::move(t));
                return true;
            };
            if (!stage_conv("self_attn.q_conv1d.weight", sp + "conv_q") ||
                !stage_conv("self_attn.k_conv1d.weight", sp + "conv_k") ||
                !stage_conv("self_attn.v_conv1d.weight", sp + "conv_v")) return false;

            // dt_bias F32 [2048], A_log F32 [16], o_norm BF16 [128]
            auto it_dt = df.tensors.find("self_attn.dt_bias");
            auto it_al = df.tensors.find("self_attn.A_log");
            auto it_on = df.tensors.find("self_attn.o_norm.weight");
            if (it_dt == df.tensors.end() || it_al == df.tensors.end() || it_on == df.tensors.end()) return false;
            {
                StagedTensor t{};
                t.name = sp + "dt_bias"; t.dtype = DTYPE_F32; t.layout = LAYOUT_ROW_MAJOR;
                t.layer_idx = L; t.rank_row0 = attn_begin; t.rank_rows = attn_rows; t.dims[0] = attn_padded;
                t.data.resize(attn_padded * 4u);
                if (!df.read_range(it_dt->second, uint64_t(attn_begin) * 4u, t.data.data(), attn_rows * 4u)) return false;
                out_tensors.push_back(std::move(t));
            }
            {
                StagedTensor t{};
                t.name = sp + "a_log"; t.dtype = DTYPE_F32; t.layout = LAYOUT_ROW_MAJOR;
                t.layer_idx = L; t.rank_row0 = heads.first; t.rank_rows = heads.count; t.dims[0] = padded_heads;
                t.data.resize(padded_heads * 4u);
                if (!df.read_range(it_al->second, uint64_t(heads.first) * 4u, t.data.data(), heads.count * 4u)) return false;
                out_tensors.push_back(std::move(t));
            }
            if (!stage_bf16_vec("self_attn.o_norm.weight", sp + "o_norm", 128u)) return false;
        } else {
            // MLA + DSA Indexer
            if (!stage_quant_rows("self_attn.q_a_proj.bf16",           sp + "q_a",  0u,           1536u, 7168u) ||
                !stage_bf16_vec  ("self_attn.q_a_layernorm.weight",    sp + "q_ln", 1536u) ||
                !stage_padded_rows("self_attn.q_b_proj.bf16",          sp + "q_b",
                                   heads.first * 192u, heads.count * 192u, padded_heads * 192u, 1536u) ||
                !stage_quant_rows("self_attn.kv_a_proj_with_mqa.bf16", sp + "kv_a", 0u,           576u,  7168u) ||
                !stage_bf16_vec  ("self_attn.kv_a_layernorm.weight",   sp + "kv_ln", 512u)) {
                return false;
            }
            // Write packed kv_b plus the split and coalesced weights, all with the same padded slots.
            auto it_kvb = df.tensors.find("self_attn.kv_b_proj.bf16");
            if (it_kvb == df.tensors.end()) return false;
            std::vector<uint16_t> kvb_bf16(uint64_t(padded_heads) * 256u * 512u);
            if (!df.read_range(it_kvb->second, uint64_t(heads.first) * 256u * 512u * 2u,
                               kvb_bf16.data(), uint64_t(heads.count) * 256u * 512u * 2u)) return false;
            if (!stage_quant_matrix(out_tensors, sp + "kv_b", L, kvb_bf16.data(), padded_heads * 256u, 512u,
                                    heads.first * 256u, heads.count * 256u, opts.use_ec_mxfp8, ec_bpw_num, ec_bpw_den)) {
                return false;
            }
            {
                StagedTensor t_uk{}, t_uv{};
                t_uk.name = sp + "w_uk"; t_uk.dtype = DTYPE_BF16; t_uk.layout = LAYOUT_ROW_MAJOR;
                t_uk.layer_idx = L; t_uk.rank_row0 = heads.first; t_uk.rank_rows = heads.count;
                t_uk.dims[0] = padded_heads; t_uk.dims[1] = 128u; t_uk.dims[2] = 512u;
                t_uk.data.resize(uint64_t(padded_heads) * 128u * 512u * 2u);

                t_uv.name = sp + "w_uv"; t_uv.dtype = DTYPE_BF16; t_uv.layout = LAYOUT_WUV_COALESCED;
                t_uv.layer_idx = L; t_uv.rank_row0 = heads.first; t_uv.rank_rows = heads.count;
                t_uv.dims[0] = padded_heads; t_uv.dims[1] = 256u; t_uv.dims[2] = 128u; t_uv.dims[3] = 2u;
                t_uv.data.resize(uint64_t(padded_heads) * 256u * 128u * 2u * 2u);

                split_and_coalesce_mla_kvb_heads(kvb_bf16.data(),
                                                 reinterpret_cast<uint16_t*>(t_uk.data.data()),
                                                 reinterpret_cast<uint16_t*>(t_uv.data.data()), padded_heads);
                out_tensors.push_back(std::move(t_uk));
                out_tensors.push_back(std::move(t_uv));
            }
            kvb_bf16.clear(); kvb_bf16.shrink_to_fit();

            if (!stage_padded_rows("self_attn.g_proj.bf16",              sp + "g_proj", attn_begin, attn_rows, attn_padded, 7168u) ||
                !stage_quant_rows("self_attn.indexer.wq_b.bf16",         sp + "idx_wq",   0u,           4096u, 1536u) ||
                !stage_quant_rows("self_attn.indexer.wk.bf16",           sp + "idx_wk",   0u,           128u,  7168u) ||
                !stage_quant_rows("self_attn.indexer.weights_proj.bf16", sp + "idx_w",    0u,           32u,   7168u) ||
                !stage_bf16_vec  ("self_attn.indexer.k_norm.weight",     sp + "idx_kn_w", 128u) ||
                !stage_bf16_vec  ("self_attn.indexer.k_norm.bias",       sp + "idx_kn_b", 128u)) {
                return false;
            }
        }

        // 4. MLP / MoE Dense projections (TP6 output-row sharded!)
        if (lm.is_dense_ffn) {
            if (!stage_padded_rows("mlp.gate_proj.bf16", sp + "mlp_gate", dense.first, dense.count, dense_padded, 7168u) ||
                !stage_padded_rows("mlp.up_proj.bf16", sp + "mlp_up", dense.first, dense.count, dense_padded, 7168u) ||
                !stage_padded_cols("mlp.down_proj.bf16", sp + "mlp_down", 7168u, 33792u,
                                   dense.first, dense.count, dense_padded)) {
                return false;
            }
        } else {
            auto it_rb = df.tensors.find("block_sparse_moe.gate.e_score_correction_bias");
            auto it_wr = df.tensors.find("block_sparse_moe.gate.bf16");
            if (it_rb == df.tensors.end() || it_wr == df.tensors.end()) return false;
            {
                StagedTensor t{};
                t.name = sp + "router_bias"; t.dtype = DTYPE_F32; t.layout = LAYOUT_ROW_MAJOR;
                t.layer_idx = L; t.rank_row0 = lm.router_row0; t.rank_rows = lm.router_rows;
                t.dims[0] = lm.router_rows;
                t.data.resize(uint64_t(lm.router_rows) * 4ull);
                if (!df.read_range(it_rb->second, uint64_t(lm.router_row0) * 4ull,
                                   t.data.data(), t.data.size())) return false;
                out_tensors.push_back(std::move(t));
            }
            {
                StagedTensor t{};
                t.name = sp + "router_w"; t.dtype = DTYPE_BF16; t.layout = LAYOUT_ROW_MAJOR;
                t.layer_idx = L; t.rank_row0 = lm.router_row0; t.rank_rows = lm.router_rows;
                t.dims[0] = lm.router_rows; t.dims[1] = 7168u;
                t.data.resize(uint64_t(lm.router_rows) * 7168ull * 2ull);
                if (!df.read_range(it_wr->second, uint64_t(lm.router_row0) * 7168ull * 2ull,
                                   t.data.data(), t.data.size())) return false;
                out_tensors.push_back(std::move(t));
            }
            if (!stage_bf16_vec("block_sparse_moe.routed_expert_norm.weight", sp + "routed_norm", 3584u) ||
                !stage_quant_rows("block_sparse_moe.routed_expert_down_proj.bf16",
                                  sp + "down_proj", lm.down_row0, lm.down_rows, 7168u) ||
                !stage_quant_rows("block_sparse_moe.routed_expert_up_proj.bf16",
                                  sp + "up_proj", lm.up_row0, lm.up_rows, 3584u)) {
                return false;
            }

            // Also store 448 B layer-shared sign bitmasks for compact exact expert scales!
            if (lm.has_moe && opts.compact_scales) {
                char idx_p[512];
                std::snprintf(idx_p, sizeof(idx_p), "%s/experts/exlr8-layer-%03u.index.safetensors",
                              opts.model_dir.c_str(), L);
                StReader f_idx;
                if (!f_idx.open(idx_p)) return false;
                std::vector<uint8_t> sin_b, sout_b;
                if (!f_idx.read_all("signs.in", sin_b) || !f_idx.read_all("signs.out", sout_b)) return false;
                StagedTensor t_in{}, t_out{};
                t_in.name = sp + "signs_in_bits"; t_in.dtype = DTYPE_SIGN_BITS; t_in.layout = LAYOUT_ROW_MAJOR;
                t_in.layer_idx = L; t_in.dims[0] = 3584u;
                t_out.name = sp + "signs_out_bits"; t_out.dtype = DTYPE_SIGN_BITS; t_out.layout = LAYOUT_ROW_MAJOR;
                t_out.layer_idx = L; t_out.dims[0] = 3584u;
                if (!pack_sign_bits(sin_b, 3584u, t_in.data) ||
                    !pack_sign_bits(sout_b, 3584u, t_out.data)) {
                    std::fprintf(stderr, "[pack_v6] Non +/-1 sign detected in layer %u!\n", L);
                    return false;
                }
                out_tensors.push_back(std::move(t_in));
                out_tensors.push_back(std::move(t_out));
                f_idx.close();
            }
        }
        df.close();
        return true;
    };

    // Process dense layers in bounded parallel batches of `num_threads`
    for (uint32_t b0 = 0; b0 < opts.num_layers; b0 += num_threads) {
        uint32_t bc = std::min(num_threads, opts.num_layers - b0);
        std::vector<std::vector<StagedTensor>> batch_tensors(bc);
        std::atomic<bool> failed{false};
        std::vector<std::thread> workers;
        workers.reserve(bc);
        for (uint32_t k = 0; k < bc; k++) {
            workers.emplace_back([&, k]() {
                if (!pack_one_dense_layer(b0 + k, batch_tensors[k])) {
                    failed.store(true, std::memory_order_release);
                }
            });
        }
        for (auto& w : workers) w.join();
        if (failed.load(std::memory_order_acquire)) return false;

        for (uint32_t k = 0; k < bc; k++) {
            if (!pw.align_in_section(PACK_V6_TENSOR_ALIGN)) return false;
            layer_metas[b0 + k].dense_sec = pw.cur_sec_idx;
            layer_metas[b0 + k].dense_off = pw.sec_rel_pos;
            uint64_t start_off = pw.sec_rel_pos;
            for (const auto& t : batch_tensors[k]) {
                if (!pw.append_tensor(t.name.c_str(), t.dtype, t.layout, t.layer_idx,
                                      t.data.data(), t.data.size(),
                                      t.rank_row0, t.rank_rows,
                                      t.dims[0], t.dims[1], t.dims[2], t.dims[3])) return false;
            }
            layer_metas[b0 + k].dense_bytes = pw.sec_rel_pos - start_off;
            batch_tensors[k].clear();
        }
    }
    if (!pw.end_section(&sec_idx_map[SEC_DENSE])) return false;
    if (opts.verbose) {
        std::printf("[pack_v6] SEC_DENSE packed: %.2f MiB (%u layers)\n",
                    double(pw.sections[sec_idx_map[SEC_DENSE]].logical_bytes) / (1024.0 * 1024.0),
                    opts.num_layers);
    }

    // ------------------------------------------------------------------------
    // Section 2: SEC_SHARED_K2 (pre-transposed shared trellis_k2 + folded F16 scales)
    // ------------------------------------------------------------------------
    if (any_moe_layer) {
        if (!pw.begin_section(SEC_SHARED_K2)) return false;
        const auto shared = kimi::shards::shared_channels(opts.world_size, rank);
        const uint32_t shared_blocks = shared.count / kimi::shards::kRoutedUnitChannels;
        const size_t shared_code_bytes = kimi::shards::shared_k2_code_bytes(shared.count);
        const size_t SH_BLOB_BYTES = kimi::shards::shared_k2_weight_bytes(shared.count);
        std::vector<uint8_t> sh_blob(SH_BLOB_BYTES);
        std::vector<uint8_t> sh_dn_tmp(shared_code_bytes);

        for (uint32_t i = 0; i < opts.num_layers; i++) {
            auto& lm = layer_metas[i];
            if (!lm.has_moe) continue;
            uint32_t L = lm.layer_idx;

            char idx_p[512], k2_p[512];
            std::snprintf(idx_p, sizeof(idx_p), "%s/experts/exlr8-layer-%03u.index.safetensors",
                          opts.model_dir.c_str(), L);
            std::snprintf(k2_p,  sizeof(k2_p),  "%s/experts/exlr8-layer-%03u.k2.safetensors",
                          opts.model_dir.c_str(), L);
            StReader f_idx, f_k2;
            if (!f_idx.open(idx_p) || !f_k2.open(k2_p)) return false;

            auto it_sg = f_k2.tensors.find("shared.trellis.gate.pmul1x-f16");
            auto it_su = f_k2.tensors.find("shared.trellis.up.pmul1x-f16");
            auto it_sd = f_k2.tensors.find("shared.trellis.down.pmul1x-f16");
            if (it_sg == f_k2.tensors.end() || it_su == f_k2.tensors.end() || it_sd == f_k2.tensors.end()) return false;

            const uint64_t sh_off = kimi::shards::shared_k2_code_bytes(shared.first);
            if (!f_k2.read_range(it_sg->second, sh_off, sh_blob.data(), shared_code_bytes)) return false;
            if (!f_k2.read_range(it_su->second, sh_off, sh_blob.data() + shared_code_bytes, shared_code_bytes)) return false;
            if (!f_k2.read_range(it_sd->second, sh_off, sh_dn_tmp.data(), shared_code_bytes)) return false;

            uint8_t* dn_dst = sh_blob.data() + 2u * shared_code_bytes;
            for (uint32_t kb = 0; kb < shared_blocks; kb++) {
                for (uint32_t ob = 0; ob < 56u; ob++) {
                    std::memcpy(dn_dst + (uint64_t(ob) * shared_blocks + kb) * 4096ull,
                                sh_dn_tmp.data() + (uint64_t(kb) * 56u + ob) * 4096ull, 4096ull);
                }
            }

            std::vector<uint8_t> sh_sin_b, sh_sout_b, sg_svh_b, sg_sub_b, su_svh_b, su_sub_b, sd_suh_b, sd_svb_b;
            bool has_in  = f_idx.read_all("shared.signs.in", sh_sin_b);
            bool has_out = f_idx.read_all("shared.signs.out", sh_sout_b);
            if (!has_in)  has_in  = f_idx.read_all("signs.in", sh_sin_b);
            if (!has_out) has_out = f_idx.read_all("signs.out", sh_sout_b);
            if (!has_in || sh_sin_b.size() != 7168u ||
                !has_out || sh_sout_b.size() != 7168u ||
                !f_idx.read_all("shared.k2.gate.svh",      sg_svh_b) || sg_svh_b.size() != 6144u * 2u ||
                !f_idx.read_all("shared.k2.gate.su_block", sg_sub_b) || sg_sub_b.size() != 56u * 2u ||
                !f_idx.read_all("shared.k2.up.svh",        su_svh_b) || su_svh_b.size() != 6144u * 2u ||
                !f_idx.read_all("shared.k2.up.su_block",   su_sub_b) || su_sub_b.size() != 56u * 2u ||
                !f_idx.read_all("shared.k2.down.suh",      sd_suh_b) || sd_suh_b.size() != 6144u * 2u ||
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

            // Bit-exact sign-XOR F16 folding (validate +/-1!)
            uint16_t* ssc = reinterpret_cast<uint16_t*>(sh_blob.data() + 3u * shared_code_bytes);
            for (uint32_t b = 0; b < 56u; b++) {
                uint16_t sb = sg_sub[b];
                for (uint32_t c = 0; c < 128u; c++) {
                    uint32_t ch = b * 128u + c;
                    if (sh_sin[ch] != 1 && sh_sin[ch] != -1) return false;
                    ssc[ch] = static_cast<uint16_t>(sb ^ (sh_sin[ch] < 0 ? 0x8000u : 0u));
                }
            }
            ssc += 7168u;
            std::memcpy(ssc, sg_svh + shared.first, shared.count * 2u);
            ssc += shared.count;
            for (uint32_t b = 0; b < 56u; b++) {
                uint16_t sb = su_sub[b];
                for (uint32_t c = 0; c < 128u; c++) {
                    uint32_t ch = b * 128u + c;
                    ssc[ch] = static_cast<uint16_t>(sb ^ (sh_sin[ch] < 0 ? 0x8000u : 0u));
                }
            }
            ssc += 7168u;
            std::memcpy(ssc, su_svh + shared.first, shared.count * 2u);
            ssc += shared.count;
            std::memcpy(ssc, sd_suh + shared.first, shared.count * 2u);
            ssc += shared.count;
            for (uint32_t b = 0; b < 56u; b++) {
                uint16_t sb = sd_svb[b];
                for (uint32_t c = 0; c < 128u; c++) {
                    uint32_t ch = b * 128u + c;
                    if (sh_sout[ch] != 1 && sh_sout[ch] != -1) return false;
                    ssc[ch] = static_cast<uint16_t>(sb ^ (sh_sout[ch] < 0 ? 0x8000u : 0u));
                }
            }

            char tname[64];
            std::snprintf(tname, sizeof(tname), "L%02u.shared_k2", L);
            if (!pw.align_in_section(PACK_V6_TENSOR_ALIGN)) return false;
            lm.shared_sec = pw.cur_sec_idx;
            lm.shared_off = pw.sec_rel_pos;
            lm.shared_bytes = SH_BLOB_BYTES;
            const auto layout = tp5_probe ? LAYOUT_SHARED_K2_TP5_PROBE : LAYOUT_SHARED_K2_TP6;
            if (!pw.append_tensor(tname, DTYPE_TRELLIS_K2, layout,
                                  L, sh_blob.data(), SH_BLOB_BYTES,
                                  shared.first, shared.count, uint32_t(SH_BLOB_BYTES))) return false;
            f_idx.close();
            f_k2.close();
        }
        if (!pw.end_section(&sec_idx_map[SEC_SHARED_K2])) return false;
        if (opts.verbose) {
            std::printf("[pack_v6] SEC_SHARED_K2 packed: %.2f MiB\n",
                        double(pw.sections[sec_idx_map[SEC_SHARED_K2]].logical_bytes) / (1024.0 * 1024.0));
        }

        // --------------------------------------------------------------------
        // Section 3: SEC_MOE_K1P5 (parallel 896-expert pack per layer, streamed!)
        // --------------------------------------------------------------------
        if (!pw.begin_section(SEC_MOE_K1P5)) return false;
        const uint32_t tail_bytes = tp5_compact ? kimi::moe_cs::kSignTailBytes : 0u;
        std::vector<uint8_t> moe_layer_buf;
        moe_layer_buf.reserve(uint64_t(KIMI_EXPERTS) * stride_for_units(tp5_rotated ? 5u : fixed_shard.count) + tail_bytes);

        for (uint32_t i = 0; i < opts.num_layers; i++) {
            auto& lm = layer_metas[i];
            if (!lm.has_moe) continue;
            uint32_t L = lm.layer_idx;
            const auto routed = tp5_rotated ? kimi::shards::tp5_routed_units(rank, L) : fixed_shard;
            const auto routed_layout = kimi::shards::full_expert_layout(routed.count);
            const auto compact_layout = kimi::shards::compact_expert_layout(routed.count);
            const uint32_t exp_stride = stride_for_units(routed.count);
            const uint64_t expert_bytes = uint64_t(KIMI_EXPERTS) * exp_stride;
            const uint64_t layer_moe_bytes = expert_bytes + tail_bytes;
            moe_layer_buf.resize(layer_moe_bytes);

            char idx_p[512], k1p5_p[512];
            std::snprintf(idx_p,  sizeof(idx_p),  "%s/experts/exlr8-layer-%03u.index.safetensors",
                          opts.model_dir.c_str(), L);
            std::snprintf(k1p5_p, sizeof(k1p5_p), "%s/experts/exlr8-layer-%03u.k1p5.safetensors",
                          opts.model_dir.c_str(), L);
            StReader f_idx, f_k1p5;
            if (!f_idx.open(idx_p) || !f_k1p5.open(k1p5_p)) return false;

            std::vector<uint8_t> sin_b, sout_b, g_svh_b, g_sub_b, u_svh_b, u_sub_b, d_suh_b, d_svb_b;
            if (!f_idx.read_all("signs.in",         sin_b)   || sin_b.size()   != 3584u ||
                !f_idx.read_all("signs.out",        sout_b)  || sout_b.size()  != 3584u ||
                !f_idx.read_all("k1p5.gate.svh",    g_svh_b) || g_svh_b.size() != 896ull * 3072ull * 2ull ||
                !f_idx.read_all("k1p5.gate.su_block", g_sub_b) || g_sub_b.size() != 896ull * 28ull * 2ull ||
                !f_idx.read_all("k1p5.up.svh",      u_svh_b) || u_svh_b.size() != 896ull * 3072ull * 2ull ||
                !f_idx.read_all("k1p5.up.su_block", u_sub_b) || u_sub_b.size() != 896ull * 28ull * 2ull ||
                !f_idx.read_all("k1p5.down.suh",    d_suh_b) || d_suh_b.size() != 896ull * 3072ull * 2ull ||
                !f_idx.read_all("k1p5.down.sv_block", d_svb_b) || d_svb_b.size() != 896ull * 28ull * 2ull) {
                return false;
            }
            std::vector<uint8_t> sin_bits, sout_bits;
            if (!pack_sign_bits(sin_b, 3584u, sin_bits) || !pack_sign_bits(sout_b, 3584u, sout_bits)) {
                return false;
            }

            auto it_tg = f_k1p5.tensors.find("trellis.gate.pmul1x-f16");
            auto it_tu = f_k1p5.tensors.find("trellis.up.pmul1x-f16");
            auto it_td = f_k1p5.tensors.find("trellis.down.pmul1x-f16");
            if (it_tg == f_k1p5.tensors.end() || it_tu == f_k1p5.tensors.end() || it_td == f_k1p5.tensors.end()) {
                return false;
            }
            const auto& tg = it_tg->second;
            const auto& tu = it_tu->second;
            const auto& td = it_td->second;

            const uint16_t* g_svh = reinterpret_cast<const uint16_t*>(g_svh_b.data());
            const uint16_t* g_sub = reinterpret_cast<const uint16_t*>(g_sub_b.data());
            const uint16_t* u_svh = reinterpret_cast<const uint16_t*>(u_svh_b.data());
            const uint16_t* u_sub = reinterpret_cast<const uint16_t*>(u_sub_b.data());
            const uint16_t* d_suh = reinterpret_cast<const uint16_t*>(d_suh_b.data());
            const uint16_t* d_svb = reinterpret_cast<const uint16_t*>(d_svb_b.data());
            const std::array<const uint16_t*, 3> block_scales{g_sub, u_sub, d_svb};
            const std::array<const uint16_t*, 3> local_scales{g_svh, u_svh, d_suh};
            if (tp5_compact && !make_tp5_compact_signs(moe_layer_buf.data() + expert_bytes,
                                                       sin_bits, sout_bits, block_scales)) {
                std::fprintf(stderr, "[pack_v6] Layer %u has nonfinite scales or noncanonical signed zeros\n", L);
                return false;
            }

            constexpr uint64_t UNIT_BYTES = kimi::shards::kRoutedCodeUnitBytes;
            constexpr uint64_t EXP_FULL_BYTES = kimi::shards::kRoutedUnits * UNIT_BYTES;
            const uint64_t rank_unit_off = uint64_t(routed.first) * UNIT_BYTES;
            const size_t expert_code_bytes = routed_layout.code_bytes;
            const uint32_t routed_channels = routed.count * kimi::shards::kRoutedUnitChannels;
            const uint32_t first_channel = routed.first * kimi::shards::kRoutedUnitChannels;

            // Parallelize all 896 experts across num_threads (pread is thread-safe!)
            std::atomic<uint32_t> next_e{0};
            std::atomic<bool> failed{false};
            std::vector<std::thread> workers;
            workers.reserve(num_threads);
            for (uint32_t t = 0; t < num_threads; t++) {
                workers.emplace_back([&]() {
                    std::vector<uint8_t> down_tmp(expert_code_bytes);
                    while (!failed.load(std::memory_order_relaxed)) {
                        uint32_t e = next_e.fetch_add(1u, std::memory_order_relaxed);
                        if (e >= KIMI_EXPERTS) break;
                        uint8_t* blob = moe_layer_buf.data() + uint64_t(e) * exp_stride;
                        uint64_t base_off = uint64_t(e) * EXP_FULL_BYTES + rank_unit_off;
                        if (!f_k1p5.read_range(tg, base_off, blob, expert_code_bytes) ||
                            !f_k1p5.read_range(tu, base_off, blob + expert_code_bytes, expert_code_bytes) ||
                            !f_k1p5.read_range(td, base_off, down_tmp.data(), expert_code_bytes)) {
                            failed.store(true, std::memory_order_release);
                            break;
                        }
                        kimi::shards::transpose_routed_down_codes(
                            routed.count, down_tmp.data(), blob + 2u * expert_code_bytes);

                        if (tp5_probe) {
                            namespace cs = kimi::moe_cs;
                            constexpr uint32_t (*compact_mag[])(uint32_t) = {cs::mag_gate, cs::mag_up, cs::mag_down};
                            auto* record = reinterpret_cast<uint16_t*>(blob + 3u * expert_code_bytes);
                            if (tp5_compact) std::memset(record, 0, kimi::shards::kRoutedCompactScalePrefixBytes);
                            for (size_t projection = 0; projection < block_scales.size(); ++projection) {
                                const auto* signs = projection == 2u ? sout_bits.data() : sin_bits.data();
                                const auto* blocks = block_scales[projection] + uint64_t(e) * 28u;
                                size_t dst_local = routed_layout.local_scale_offsets[projection];
                                if (tp5_compact) {
                                    for (uint32_t block = 0u; block < cs::kBlocks; ++block) {
                                        const uint16_t sign = (signs[block * 16u] & 1u) << 15u;
                                        record[compact_mag[projection](block)] = blocks[block] ^ sign;
                                    }
                                    dst_local = compact_layout.local_scale_offsets[projection];
                                } else {
                                    auto* wide = reinterpret_cast<uint16_t*>(blob + routed_layout.replica_scale_offsets[projection]);
                                    for (uint32_t channel = 0u; channel < 3584u; ++channel) {
                                        const uint16_t sign = ((signs[channel / 8u] >> (channel % 8u)) & 1u) << 15u;
                                        wide[channel] = blocks[channel / 128u] ^ sign;
                                    }
                                }
                                std::memcpy(blob + dst_local,
                                            local_scales[projection] + uint64_t(e) * 3072u + first_channel,
                                            routed_channels * sizeof(uint16_t));
                            }
                            continue;
                        }

                        // Build compact exact scales (4 KiB) — or legacy expanded (24 KiB) if requested
                        CompactExpertScales comp{};
                        std::memcpy(comp.gate_su_block, g_sub + uint64_t(e) * 28u, 28u * 2u);
                        std::memcpy(comp.up_su_block,   u_sub + uint64_t(e) * 28u, 28u * 2u);
                        std::memcpy(comp.down_sv_block, d_svb + uint64_t(e) * 28u, 28u * 2u);
                        std::memcpy(comp.gate_sv, g_svh + uint64_t(e) * 3072u + rank * 512u, 512u * 2u);
                        std::memcpy(comp.up_sv,   u_svh + uint64_t(e) * 3072u + rank * 512u, 512u * 2u);
                        std::memcpy(comp.down_su, d_suh + uint64_t(e) * 3072u + rank * 512u, 512u * 2u);

                        uint8_t* sc_dst = blob + 3u * KIMI_EXPERT_CODES_BYTES;
                        if (opts.compact_scales) {
                            std::memcpy(sc_dst, &comp, sizeof(comp));
                        } else {
                            expand_compact_expert_scales(comp, sin_bits.data(), sout_bits.data(),
                                                         reinterpret_cast<uint16_t*>(sc_dst));
                        }
                    }
                });
            }
            for (auto& w : workers) w.join();
            if (failed.load(std::memory_order_acquire)) return false;

            char tname[64];
            std::snprintf(tname, sizeof(tname), "L%02u.moe_k1p5", L);
            if (!pw.align_in_section(PACK_V6_DIRECT_ALIGN)) return false;
            lm.moe_sec = pw.cur_sec_idx;
            lm.moe_off = pw.sec_rel_pos;
            lm.moe_bytes = layer_moe_bytes;
            auto layout = tp5_probe ? LAYOUT_MOE_FULL_TP5_PROBE : LAYOUT_MOE_COMPACT_TP6;
            if (tp5_compact) layout = LAYOUT_MOE_CS_TP5_PROBE;
            if (!pw.append_tensor(tname, DTYPE_TRELLIS_K1P5, layout,
                                  L, moe_layer_buf.data(), layer_moe_bytes,
                                  0u, KIMI_EXPERTS, KIMI_EXPERTS, exp_stride,
                                  tail_bytes)) return false;
            f_idx.close();
            f_k1p5.close();
            if (opts.verbose) {
                std::printf("[pack_v6]   MoE Layer %02u streamed (%.1f MiB)\n",
                            L, double(layer_moe_bytes) / (1024.0 * 1024.0));
            }
        }
        moe_layer_buf.clear(); moe_layer_buf.shrink_to_fit();
        if (!pw.end_section(&sec_idx_map[SEC_MOE_K1P5])) return false;
        if (opts.verbose) {
            std::printf("[pack_v6] SEC_MOE_K1P5 packed: %.2f MiB\n",
                        double(pw.sections[sec_idx_map[SEC_MOE_K1P5]].logical_bytes) / (1024.0 * 1024.0));
        }
    }

    // ------------------------------------------------------------------------
    // Section 4: SEC_DSPARK (optional TP6-sharded DSpark speculative drafter)
    // ------------------------------------------------------------------------
    if (!opts.dspark_dir.empty()) {
        std::string dp = opts.dspark_dir + "/model.safetensors";
        StReader sf;
        if (!sf.open(dp)) {
            std::fprintf(stderr, "[pack_v6] Failed to open DSpark %s\n", dp.c_str());
            return false;
        }
        if (!pw.begin_section(SEC_DSPARK)) return false;

        const auto kv_heads = kimi::shards::draft_kv_heads(opts.world_size, rank);
        const auto q_heads = kimi::shards::draft_q_heads(opts.world_size, rank);
        const auto inter = kimi::shards::draft_intermediate(opts.world_size, rank);
        const uint32_t q_dim = q_heads.count * 64u;
        const uint32_t kv_dim = kv_heads.count * 64u;

        auto write_ds_raw = [&](const std::string& st_name, const std::string& out_name, bool required) -> bool {
            auto it = sf.tensors.find(st_name);
            if (it == sf.tensors.end()) return !required;
            std::vector<uint8_t> buf(size_t(it->second.off_end - it->second.off_begin));
            if (!sf.read_range(it->second, 0, buf.data(), buf.size())) return false;
            uint32_t d0 = it->second.shape.size() > 0 ? uint32_t(it->second.shape[0]) : uint32_t(buf.size() / 2);
            uint32_t d1 = it->second.shape.size() > 1 ? uint32_t(it->second.shape[1]) : 0u;
            return pw.append_tensor(out_name.c_str(), DTYPE_BF16, LAYOUT_ROW_MAJOR,
                                    0xFFFFFFFFu, buf.data(), buf.size(), 0u, d0, d0, d1);
        };

        auto write_ds_qrows = [&](const std::string& st_name, const std::string& out_name,
                                  uint32_t row0, uint32_t N, uint32_t K) -> bool {
            auto it = sf.tensors.find(st_name);
            if (it == sf.tensors.end()) return false;
            std::vector<uint16_t> tmp(uint64_t(N) * K);
            if (!sf.read_range(it->second, uint64_t(row0) * K * 2ull,
                               tmp.data(), tmp.size() * 2ull)) return false;
            std::vector<StagedTensor> st;
            if (!stage_quant_matrix(st, out_name, 0xFFFFFFFFu, tmp.data(), N, K,
                                    row0, N, opts.use_ec_mxfp8, ec_bpw_num, ec_bpw_den)) return false;
            for (const auto& t : st) {
                if (!pw.append_tensor(t.name.c_str(), t.dtype, t.layout, t.layer_idx,
                                      t.data.data(), t.data.size(), t.rank_row0, t.rank_rows,
                                      t.dims[0], t.dims[1], t.dims[2], t.dims[3])) return false;
            }
            return true;
        };

        auto write_ds_qcols = [&](const std::string& st_name, const std::string& out_name,
                                  uint32_t N, uint32_t full_K, uint32_t col0, uint32_t local_K) -> bool {
            std::vector<uint16_t> slice;
            if (!sf.read_bf16_col_slice(st_name, N, full_K, col0, local_K, slice)) return false;
            std::vector<StagedTensor> st;
            if (!stage_quant_matrix(st, out_name, 0xFFFFFFFFu, slice.data(), N, local_K,
                                    0u, N, opts.use_ec_mxfp8, ec_bpw_num, ec_bpw_den)) return false;
            for (const auto& t : st) {
                if (!pw.append_tensor(t.name.c_str(), t.dtype, t.layout, t.layer_idx,
                                      t.data.data(), t.data.size(), t.rank_row0, t.rank_rows,
                                      t.dims[0], t.dims[1], t.dims[2], t.dims[3])) return false;
            }
            return true;
        };

        if (!write_ds_qrows("fc.weight", "dspark.fc", 0u, 7168u, 35840u) ||
            !write_ds_raw("hidden_norm.weight",           "dspark.hidden_norm", true) ||
            !write_ds_raw("norm.weight",                  "dspark.final_norm",  true) ||
            !write_ds_raw("confidence_head.proj.weight",  "dspark.conf_w",      false) ||
            !write_ds_raw("confidence_head.proj.bias",    "dspark.conf_b",      false) ||
            !write_ds_raw("markov_head.markov_w1.weight", "dspark.markov_w1",   true) ||
            !write_ds_raw("markov_head.markov_w2.weight", "dspark.markov_w2",   true)) {
            return false;
        }
        for (uint32_t l = 0; l < 5u; l++) {
            char sp[32], dpfx[32];
            std::snprintf(sp, sizeof(sp), "layers.%u.", l);
            std::snprintf(dpfx, sizeof(dpfx), "dspark.L%u.", l);
            std::string s(sp), d(dpfx);
            if (!write_ds_raw(s + "input_layernorm.weight",          d + "input_ln", true) ||
                !write_ds_raw(s + "post_attention_layernorm.weight", d + "post_ln",  true) ||
                !write_ds_raw(s + "self_attn.q_norm.weight",         d + "q_norm",   true) ||
                !write_ds_raw(s + "self_attn.k_norm.weight",         d + "k_norm",   true) ||
                !write_ds_qrows(s + "self_attn.q_proj.weight", d + "q_proj", q_heads.first * 64u, q_dim, 7168u) ||
                !write_ds_qrows(s + "self_attn.k_proj.weight", d + "k_proj", kv_heads.first * 64u, kv_dim, 7168u) ||
                !write_ds_qrows(s + "self_attn.v_proj.weight", d + "v_proj", kv_heads.first * 64u, kv_dim, 7168u) ||
                !write_ds_qcols(s + "self_attn.o_proj.weight", d + "o_proj", 7168u, 6144u, q_heads.first * 64u, q_dim) ||
                !write_ds_qrows(s + "mlp.gate_proj.weight",    d + "gate",   inter.first, inter.count, 7168u) ||
                !write_ds_qrows(s + "mlp.up_proj.weight",      d + "up",     inter.first, inter.count, 7168u) ||
                !write_ds_qcols(s + "mlp.down_proj.weight",    d + "down",   7168u, 14336u, inter.first, inter.count)) {
                return false;
            }
        }
        if (!pw.end_section(&sec_idx_map[SEC_DSPARK])) return false;
        sf.close();
        if (opts.verbose) {
            std::printf("[pack_v6] SEC_DSPARK packed: %.2f MiB\n",
                        double(pw.sections[sec_idx_map[SEC_DSPARK]].logical_bytes) / (1024.0 * 1024.0));
        }
    }

    // ------------------------------------------------------------------------
    // Serialize Manifest & 4 KiB Header (with fail-closed XXH64 checksums!)
    // ------------------------------------------------------------------------
    const size_t sec_bytes = pw.sections.size() * sizeof(PackV6SectionDesc);
    const size_t lyr_bytes = layer_metas.size() * sizeof(PackV6LayerMeta);
    const size_t tns_bytes = pw.tensors.size()  * sizeof(PackV6TensorDesc);
    const size_t manifest_bytes = sec_bytes + lyr_bytes + tns_bytes;
    if (PACK_V6_HEADER_BYTES + manifest_bytes > MANIFEST_RESERVE) {
        std::fprintf(stderr, "[pack_v6] Manifest (%zu B) exceeded 2 MiB reserve!\n", manifest_bytes);
        return false;
    }

    std::vector<uint8_t> manifest_buf(manifest_bytes);
    uint8_t* mp = manifest_buf.data();
    std::memcpy(mp, pw.sections.data(), sec_bytes); mp += sec_bytes;
    std::memcpy(mp, layer_metas.data(), lyr_bytes); mp += lyr_bytes;
    std::memcpy(mp, pw.tensors.data(),  tns_bytes);

    PackV6Header hdr{};
    hdr.magic = PACK_V6_MAGIC;
    hdr.version = PACK_V6_VERSION;
    hdr.precision_contract = PACK_V6_PRECISION_CONTRACT;
    hdr.rank = rank;
    hdr.world_size = opts.world_size;
    hdr.start_layer = opts.start_layer;
    hdr.num_layers = opts.num_layers;
    hdr.total_model_layers = KIMI_NUM_LAYERS;
    hdr.flags = flags;
    hdr.num_sections = static_cast<uint32_t>(pw.sections.size());
    hdr.num_tensors  = static_cast<uint32_t>(pw.tensors.size());
    hdr.manifest_off = PACK_V6_HEADER_BYTES;
    hdr.manifest_bytes = manifest_bytes;
    hdr.manifest_xxh64 = xxh64(manifest_buf.data(), manifest_buf.size(), 0);
    hdr.total_file_bytes = align_up(pw.file_pos, PACK_V6_DIRECT_ALIGN);
    if (!tp5_rotated) {
        hdr.expert_stride_bytes = stride_for_units(fixed_shard.count);
        hdr.expert_scales_bytes = static_cast<uint32_t>(hdr.expert_stride_bytes - 3u * fixed_layout.code_bytes);
    }
    hdr.header_xxh64 = xxh64(&hdr, offsetof(PackV6Header, header_xxh64), 0);

    std::vector<uint8_t> hdr_page(PACK_V6_HEADER_BYTES, 0);
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));

    if (!pw.finish(hdr_page, manifest_buf, hdr.total_file_bytes, opts.out_path)) return false;

#ifdef __linux__
    malloc_trim(0);
#endif

    double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();
    if (out_summary) {
        *out_summary = {};
        out_summary->total_file_bytes = hdr.total_file_bytes;
        for (const auto& s : pw.sections) {
            if (s.kind < SEC_TEXT_MAX) out_summary->section_bytes[s.kind] = s.logical_bytes;
        }
        out_summary->num_tensors = hdr.num_tensors;
        out_summary->elapsed_sec = elapsed;
        uint64_t den = ec_bpw_den.load(std::memory_order_relaxed);
        out_summary->avg_ec_bpw = (den > 0) ? (double(ec_bpw_num.load(std::memory_order_relaxed)) / double(den)) : 8.25;
    }
    if (opts.verbose) {
        std::printf("[pack_v6] DONE %s: %.2f GiB, %u tensors, %.2f s (%.2f GB/s out)\n",
                    opts.out_path.c_str(),
                    double(hdr.total_file_bytes) / double(1ull << 30),
                    hdr.num_tensors, elapsed,
                    (double(hdr.total_file_bytes) / 1e9) / std::max(elapsed, 1e-6));
    }
    return true;
}

}  // namespace kimi_v6
