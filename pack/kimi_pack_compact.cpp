// kimi_pack_compact.cpp — Full -> CompactExpertScales streaming pack converter (compact_pack_v6).
//
// Reads a full-layout rank{r}.kimi once, front to back, and writes a new file in which only SEC_MOE_K1P5 and the
// header / manifest change. Every source checksum is verified on the way: each section's XXH64 (SEC_MOE_K1P5
// included) and each tensor's XXH64. Each MoE layer is also checked for the bitwise sign factorization and the
// per-expert round trip (kimi::moe_cs::compact_layer) before its compact bytes are written; every other section
// is copied byte for byte. Layer i + 1 is read while layer i is compacted and layer i - 1 is written.
//
// All offsets and sizes are validated (subtraction-based, overflow-free) and the whole output layout is planned
// before any bulk I/O. The output goes to a unique staged file next to the destination (StagedFile, mkstemp),
// is optionally verified, and is published with link(2), which never replaces an existing destination. The source
// is opened read-only. Bulk data moves with O_DIRECT (4 KiB aligned buffers / offsets / lengths), switched on with
// F_SETFL on the same descriptors, when the filesystem allows it.
#include "kimi_pack_v6.h"
#include "kimi_routed_expert_shard.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <future>
#include <set>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace kimi_v6 {

// ---------------------------------------------------------------------------------------------------------------
// UniqueFd / StagedFile
// ---------------------------------------------------------------------------------------------------------------
void UniqueFd::reset(int fd) {
    if (fd_ >= 0) ::close(fd_);
    fd_ = fd;
}

namespace {

std::string dir_of(const std::string& p) {
    const size_t k = p.find_last_of('/');
    if (k == std::string::npos) return ".";
    return k == 0u ? std::string("/") : p.substr(0u, k);
}

std::string base_of(const std::string& p) {
    const size_t k = p.find_last_of('/');
    return k == std::string::npos ? p : p.substr(k + 1u);
}

std::string errno_str() { return std::strerror(errno); }

}  // namespace

bool path_absent(const std::string& path, std::string& why) {
    struct stat st{};
    if (::lstat(path.c_str(), &st) == 0) {
        why = path + " already exists";
        return false;
    }
    if (errno != ENOENT) {
        why = "cannot stat " + path + ": " + errno_str();
        return false;
    }
    return true;
}

StagedFile::~StagedFile() {
    if (!published_ && fd_.get() >= 0 && owns_path()) ::unlink(path_.c_str());
}

bool StagedFile::create(const std::string& dst, const char* tag, std::string& why) {
    if (fd_.get() >= 0) {
        why = "staged file already created";
        return false;
    }
    const std::string base = base_of(dst);
    if (base.empty() || base == "." || base == "..") {
        why = "invalid destination path " + dst;
        return false;
    }
    std::string tmpl = dir_of(dst) + "/." + base + "." + tag + ".XXXXXX";
    std::vector<char> name(tmpl.begin(), tmpl.end());
    name.push_back('\0');
    const int fd = ::mkstemp(name.data());
    if (fd < 0) {
        why = "cannot create a staged file " + tmpl + ": " + errno_str();
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        why = "cannot stat staged file " + std::string(name.data()) + ": " + errno_str();
        ::unlink(name.data());  // just created by mkstemp above
        ::close(fd);
        return false;
    }
    fd_.reset(fd);
    path_.assign(name.data());
    dev_ = uint64_t(st.st_dev);
    ino_ = uint64_t(st.st_ino);
    return true;
}

bool StagedFile::owns_path() const {
    struct stat st{};
    return !path_.empty() && ::lstat(path_.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
           uint64_t(st.st_dev) == dev_ && uint64_t(st.st_ino) == ino_;
}

std::string StagedFile::reopen_path() const {
#ifdef __linux__
    const std::string self = "/proc/self/fd/" + std::to_string(fd_.get());
    struct stat st{};
    if (fd_.get() >= 0 && ::stat(self.c_str(), &st) == 0 && uint64_t(st.st_dev) == dev_ &&
        uint64_t(st.st_ino) == ino_) {
        return self;
    }
#endif
    return path_;
}

bool StagedFile::prepare_publish(std::string& why) {
    if (fd_.get() < 0 || published_) {
        why = "nothing staged to publish";
        return false;
    }
    const mode_t um = ::umask(0);
    ::umask(um);
    if (::fchmod(fd_.get(), 0644 & ~um) != 0) {
        why = "cannot set the mode of " + path_ + ": " + errno_str();
        return false;
    }
    return true;
}

bool StagedFile::publish(const std::string& dst, std::string& why) {
    if (!prepare_publish(why)) return false;
    int rc = -1;
#ifdef __linux__
    // Link the inode this object holds open, not whatever the staged name refers to now.
    const std::string self = "/proc/self/fd/" + std::to_string(fd_.get());
    rc = ::linkat(AT_FDCWD, self.c_str(), AT_FDCWD, dst.c_str(), AT_SYMLINK_FOLLOW);
    if (rc != 0 && errno == EEXIST) {
        why = "cannot publish " + dst + ": it already exists";
        return false;
    }
#endif
    if (rc != 0) {
        if (!owns_path()) {
            why = "staged file " + path_ + " was replaced; not publishing";
            return false;
        }
        rc = ::link(path_.c_str(), dst.c_str());
    }
    if (rc != 0) {
        why = "cannot publish " + dst + " (link): " + errno_str();
        return false;
    }
    published_ = true;
    if (owns_path()) ::unlink(path_.c_str());
    UniqueFd dir(::open(dir_of(dst).c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (dir.get() >= 0) ::fsync(dir.get());
    return true;
}

bool StagedFile::publish_replace(const std::string& dst, std::string& why) {
    if (!prepare_publish(why)) return false;
    if (!owns_path()) {
        why = "staged file " + path_ + " was replaced; not publishing";
        return false;
    }
    if (::rename(path_.c_str(), dst.c_str()) != 0) {
        why = "cannot publish " + dst + " (rename): " + errno_str();
        return false;
    }
    published_ = true;
    UniqueFd dir(::open(dir_of(dst).c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (dir.get() < 0 || ::fsync(dir.get()) != 0) {
        why = dst + " is in place but syncing its directory failed: " + errno_str();
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Converter
// ---------------------------------------------------------------------------------------------------------------
namespace {

constexpr size_t   kCopyChunk  = 64ull << 20;
constexpr size_t   kHashChunk  = 1ull << 20;          // hash slices stay cache-resident for the second hash
constexpr uint32_t kMaxLayers  = 1024u;               // manifest sanity bounds (the model has 93 layers)
constexpr uint32_t kMaxTensors = 1u << 20;
constexpr uint64_t kMaxFileOff = uint64_t(INT64_MAX);  // off_t range

// [off, off + len) lies inside [0, total), without overflow.
bool range_ok(uint64_t off, uint64_t len, uint64_t total) { return off <= total && len <= total - off; }

// v rounded up to a multiple of a, false if the result would leave the off_t range.
bool align_up_checked(uint64_t v, uint64_t a, uint64_t& out) {
    if (v > kMaxFileOff - (a - 1u)) return false;
    out = (v + a - 1u) / a * a;
    return true;
}

// 4 KiB aligned host buffer (O_DIRECT).
struct AlignedBuf {
    uint8_t* p = nullptr;
    size_t   n = 0;
    AlignedBuf() = default;
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    ~AlignedBuf() { std::free(p); }
    bool alloc(size_t bytes) {
        void* q = nullptr;
        if (::posix_memalign(&q, PACK_V6_DIRECT_ALIGN, bytes) != 0) return false;
        p = static_cast<uint8_t*>(q);
        n = bytes;
        return true;
    }
};

// Switches O_DIRECT on or off for an open descriptor (no reopen by name). False if the filesystem refuses, in
// which case the descriptor stays buffered.
bool set_direct(int fd, bool on) {
#ifdef O_DIRECT
    const int fl = ::fcntl(fd, F_GETFL);
    if (fl < 0) return false;
    const int nf = on ? (fl | O_DIRECT) : (fl & ~O_DIRECT);
    return nf == fl || ::fcntl(fd, F_SETFL, nf) == 0;
#else
    (void)fd;
    return !on;
#endif
}

bool pread_full(int fd, void* dst, size_t len, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (len > 0u) {
        const ssize_t r = ::pread(fd, p, len, static_cast<off_t>(off));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r; off += uint64_t(r); len -= size_t(r);
    }
    return true;
}

bool pwrite_full(int fd, const void* src, size_t len, uint64_t off) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    while (len > 0u) {
        const ssize_t w = ::pwrite(fd, p, len, static_cast<off_t>(off));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        p += w; off += uint64_t(w); len -= size_t(w);
    }
    return true;
}

// Drops [off, off + len) of a file from the page cache (written ranges are flushed first).
void drop_cache(int fd, uint64_t off, uint64_t len, bool written) {
#ifdef __linux__
    if (written) {
        ::sync_file_range(fd, static_cast<off64_t>(off), static_cast<off64_t>(len),
                          SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
    }
#else
    (void)written;
#endif
#ifdef POSIX_FADV_DONTNEED
    ::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
#else
    (void)fd; (void)off; (void)len;
#endif
}

struct SrcPack {
    PackV6Header                   hdr{};
    std::vector<PackV6SectionDesc> secs;
    std::vector<PackV6LayerMeta>   layers;
    std::vector<PackV6TensorDesc>  tensors;
    uint64_t                       file_bytes = 0;
};

bool check_src_ranges(SrcPack& sp, std::string& why) {
    uint64_t prev_end = sp.hdr.manifest_off + sp.hdr.manifest_bytes;  // in range: checked by the caller
    for (const auto& s : sp.secs) {
        if ((s.file_off % PACK_V6_HUGEPAGE_ALIGN) != 0u || (s.file_bytes % PACK_V6_DIRECT_ALIGN) != 0u ||
            s.logical_bytes > s.file_bytes || s.file_off < prev_end || !range_ok(s.file_off, s.file_bytes, sp.file_bytes)) {
            why = "section bounds invalid";
            return false;
        }
        prev_end = s.file_off + s.file_bytes;
    }
    for (const auto& t : sp.tensors) {
        if (std::memchr(t.name, 0, sizeof(t.name)) == nullptr) {
            why = "tensor name is not NUL-terminated";
            return false;
        }
        if (t.section_idx >= sp.secs.size() ||
            !range_ok(t.offset_in_section, t.byte_len, sp.secs[t.section_idx].logical_bytes)) {
            why = std::string("tensor ") + t.name + " exceeds its section's logical bytes";
            return false;
        }
    }
    return true;
}

bool read_src_manifest(int fd, SrcPack& sp, std::string& why) {
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(PACK_V6_HEADER_BYTES)) {
        why = "source is not a regular file of at least one header page";
        return false;
    }
    sp.file_bytes = static_cast<uint64_t>(st.st_size);
    if (!pread_full(fd, &sp.hdr, sizeof(sp.hdr), 0u)) { why = "cannot read header"; return false; }
    const PackV6Header& h = sp.hdr;
    if (h.magic != PACK_V6_MAGIC || h.version != PACK_V6_VERSION || h.precision_contract != PACK_V6_PRECISION_CONTRACT) {
        why = "not a pack_v6 file (magic / version / precision contract)";
        return false;
    }
    if (xxh64(&h, offsetof(PackV6Header, header_xxh64), 0) != h.header_xxh64) { why = "header XXH64 mismatch"; return false; }
    if (h.total_file_bytes != sp.file_bytes || h.manifest_off != PACK_V6_HEADER_BYTES ||
        h.num_sections == 0u || h.num_sections > SEC_MAX || h.num_layers > kMaxLayers || h.num_tensors > kMaxTensors) {
        why = "header size / manifest fields invalid";
        return false;
    }
    const uint64_t want = uint64_t(h.num_sections) * sizeof(PackV6SectionDesc) +  // < 2^28 with the bounds above
                          uint64_t(h.num_layers) * sizeof(PackV6LayerMeta) +
                          uint64_t(h.num_tensors) * sizeof(PackV6TensorDesc);
    if (h.manifest_bytes != want || !range_ok(h.manifest_off, want, sp.file_bytes)) {
        why = "manifest size mismatch";
        return false;
    }
    std::vector<uint8_t> man(want);
    if (!pread_full(fd, man.data(), man.size(), h.manifest_off)) { why = "cannot read manifest"; return false; }
    if (xxh64(man.data(), man.size(), 0) != h.manifest_xxh64) { why = "manifest XXH64 mismatch"; return false; }
    sp.secs.resize(h.num_sections);
    sp.layers.resize(h.num_layers);
    sp.tensors.resize(h.num_tensors);
    const uint8_t* mp = man.data();
    std::memcpy(sp.secs.data(), mp, sp.secs.size() * sizeof(PackV6SectionDesc));
    mp += sp.secs.size() * sizeof(PackV6SectionDesc);
    std::memcpy(sp.layers.data(), mp, sp.layers.size() * sizeof(PackV6LayerMeta));
    mp += sp.layers.size() * sizeof(PackV6LayerMeta);
    std::memcpy(sp.tensors.data(), mp, sp.tensors.size() * sizeof(PackV6TensorDesc));
    return check_src_ranges(sp, why);
}

// The MoE section's tensors in file order, each one full layer bound to exactly one layer meta
// (meta index = layer_idx - start_layer). They must tile [0, logical_bytes) of the section, so streaming them in
// order also covers the whole section hash.
bool plan_moe_tensors(const SrcPack& sp, uint32_t ms, PackV6Layout layout,
                      std::vector<uint32_t>& order, std::vector<uint32_t>& meta_idx, std::string& why) {
    for (uint32_t i = 0; i < sp.tensors.size(); i++) {
        if (sp.tensors[i].section_idx == ms) order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return sp.tensors[a].offset_in_section < sp.tensors[b].offset_in_section;
    });
    uint32_t n_moe_layers = 0u;
    for (const auto& lm : sp.layers) n_moe_layers += (lm.has_moe != 0u) ? 1u : 0u;
    if (order.empty() || order.size() != n_moe_layers) { why = "MoE tensor count does not match the layer metas"; return false; }
    const uint32_t start = sp.hdr.start_layer;
    const uint32_t tail_bytes = layout == LAYOUT_MOE_CS_TP5_PROBE ? kimi::moe_cs::kSignTailBytes : 0u;
    const bool rotated = (sp.hdr.flags & PACK_V6_FLAG_TP5_ROTATED_MOE) != 0u;
    std::vector<uint8_t> bound(sp.layers.size(), 0u);
    uint64_t next_off = 0u;
    for (uint32_t i : order) {
        const PackV6TensorDesc& t = sp.tensors[i];
        if (t.layer_idx < start || t.layer_idx - start >= sp.layers.size()) {
            why = std::string("MoE tensor ") + t.name + " is outside [start_layer, start_layer + num_layers)";
            return false;
        }
        const uint32_t li = t.layer_idx - start;
        const PackV6LayerMeta& lm = sp.layers[li];
        const bool lm_ok = lm.layer_idx == t.layer_idx && lm.has_moe != 0u && lm.moe_sec == ms &&
                           lm.moe_off == t.offset_in_section && lm.moe_bytes == t.byte_len && bound[li] == 0u;
        bound[li] = 1u;
        char want_name[64];
        std::snprintf(want_name, sizeof(want_name), "L%02u.moe_k1p5", t.layer_idx);
        size_t stride = sp.hdr.expert_stride_bytes;
        if (rotated) {
            const uint32_t units = kimi::shards::tp5_routed_units(sp.hdr.rank, t.layer_idx).count;
            stride = layout == LAYOUT_MOE_CS_TP5_PROBE ? kimi::shards::compact_expert_layout(units).record_bytes
                                                       : kimi::shards::full_expert_layout(units).record_bytes;
        }
        if (std::strncmp(t.name, want_name, sizeof(t.name)) != 0 || t.dtype != DTYPE_TRELLIS_K1P5 ||
            t.layout != layout || t.byte_len != uint64_t(KIMI_EXPERTS) * stride + tail_bytes ||
            t.dims[0] != KIMI_EXPERTS || t.dims[1] != stride ||
            (t.offset_in_section % PACK_V6_DIRECT_ALIGN) != 0u || !lm_ok) {
            why = std::string("unexpected MoE tensor ") + t.name;
            return false;
        }
        if (t.offset_in_section != next_off) {
            why = std::string("MoE section is not tiled by its layer tensors at ") + t.name;
            return false;
        }
        next_off += t.byte_len;
        meta_idx.push_back(li);
    }
    if (next_off != sp.secs[ms].logical_bytes) { why = "MoE section has bytes outside its layer tensors"; return false; }
    return true;
}

// Output section offsets / sizes, all checked before any bulk I/O: hugepage aligned offsets, 4 KiB multiple sizes,
// nothing past the off_t range. Every section keeps its order; the first one keeps its offset (same manifest).
bool plan_output(const SrcPack& sp, uint32_t ms, uint64_t moe_logical, std::vector<PackV6SectionDesc>& secs,
                 uint64_t& total, std::string& why) {
    secs = sp.secs;
    uint64_t pos = sp.secs[0].file_off;
    for (uint32_t s = 0; s < secs.size(); s++) {
        uint64_t off = 0u;
        if (s == ms) {
            secs[s].logical_bytes = moe_logical;
            if (!align_up_checked(moe_logical, PACK_V6_DIRECT_ALIGN, secs[s].file_bytes)) {
                why = "output MoE section size overflows";
                return false;
            }
        }
        if (!align_up_checked(pos, PACK_V6_HUGEPAGE_ALIGN, off) || secs[s].file_bytes > kMaxFileOff - off ||
            (off % PACK_V6_DIRECT_ALIGN) != 0u || (secs[s].file_bytes % PACK_V6_DIRECT_ALIGN) != 0u) {
            why = "output section offsets overflow or are misaligned";
            return false;
        }
        secs[s].file_off = off;
        pos = off + secs[s].file_bytes;
    }
    if (!align_up_checked(pos, PACK_V6_DIRECT_ALIGN, total)) { why = "output file size overflows"; return false; }
    return true;
}

// Per-tensor XXH64 of one copied section, fed in file order from the copy stream.
struct TensorCheck {
    uint64_t    off = 0u, end = 0u, want = 0u;
    const char* name = nullptr;
    Xxh64Stream h;
};

// Copies section si verbatim (including its zero tail padding) to dst_off, checking the source section XXH64 and
// the XXH64 of every tensor in it.
bool copy_section(int sfd, int dfd, const SrcPack& sp, uint32_t si, uint64_t dst_off, AlignedBuf& buf,
                  std::string& why) {
    const PackV6SectionDesc& s = sp.secs[si];
    std::vector<TensorCheck> tc;
    for (const auto& t : sp.tensors) {
        if (t.section_idx != si) continue;
        tc.emplace_back();
        tc.back().off  = t.offset_in_section;
        tc.back().end  = t.offset_in_section + t.byte_len;  // in range: check_src_ranges
        tc.back().want = t.xxh64;
        tc.back().name = t.name;
        tc.back().h.reset(0);
    }
    std::sort(tc.begin(), tc.end(), [](const TensorCheck& a, const TensorCheck& b) { return a.off < b.off; });
    size_t first = 0u;  // tensors before `first` are complete
    Xxh64Stream hs;
    hs.reset(0);
    for (uint64_t rel = 0; rel < s.file_bytes; rel += kCopyChunk) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kCopyChunk, s.file_bytes - rel));
        if (!pread_full(sfd, buf.p, n, s.file_off + rel)) { why = "source read failed"; return false; }
        const uint64_t lim = std::min<uint64_t>(rel + n, s.logical_bytes);  // hashes cover logical bytes only
        for (uint64_t a = rel; a < lim; a += kHashChunk) {
            const uint64_t b = std::min<uint64_t>(a + kHashChunk, lim);
            hs.update(buf.p + (a - rel), static_cast<size_t>(b - a));
            while (first < tc.size() && tc[first].end <= a) first++;
            for (size_t j = first; j < tc.size() && tc[j].off < b; j++) {
                const uint64_t lo = std::max(a, tc[j].off), hi = std::min(b, tc[j].end);
                if (lo < hi) tc[j].h.update(buf.p + (lo - rel), static_cast<size_t>(hi - lo));
            }
        }
        if (!pwrite_full(dfd, buf.p, n, dst_off + rel)) { why = "destination write failed"; return false; }
        drop_cache(sfd, s.file_off + rel, n, false);
        drop_cache(dfd, dst_off + rel, n, true);
    }
    if (hs.digest() != s.xxh64) { why = "source section XXH64 mismatch (kind " + std::to_string(s.kind) + ")"; return false; }
    for (const auto& t : tc) {
        if (t.h.digest() != t.want) { why = std::string("source tensor ") + t.name + " XXH64 mismatch"; return false; }
    }
    return true;
}

struct LayerIo {
    AlignedBuf full;
    AlignedBuf comp;
};

struct MoeJob {
    int                          sfd = -1, dfd = -1;
    const SrcPack*               sp = nullptr;
    uint32_t                     ms = 0u;
    const std::vector<uint32_t>* order = nullptr;
    const std::vector<uint32_t>* meta_idx = nullptr;
    uint64_t                     dst_sec_off = 0u;
    uint32_t                     threads = 1u;
    bool                         verbose = false;
};

// Rewrites the MoE section: read + verify layer i+1 || compact + hash layer i || write layer i-1. The source
// section XXH64 is accumulated by the (strictly sequential) reads; dst_hash gets the output section XXH64.
bool convert_moe_section(const MoeJob& job, std::vector<PackV6TensorDesc>& tensors,
                         std::vector<PackV6LayerMeta>& layers, uint64_t& dst_hash, std::string& why) {
    const SrcPack& sp = *job.sp;
    const std::vector<uint32_t>& order = *job.order;
    const uint64_t src_sec_off = sp.secs[job.ms].file_off;
    LayerIo io[2];
    for (auto& b : io) {
        if (!b.full.alloc(KIMI_MOE_LAYER_BYTES_FULL) || !b.comp.alloc(KIMI_MOE_LAYER_BYTES_CS)) {
            why = "out of host memory for the layer buffers";
            return false;
        }
    }
    Xxh64Stream src_hash, out_hash;
    src_hash.reset(0);
    out_hash.reset(0);
    const int sfd = job.sfd, dfd = job.dfd;
    auto read_layer = [&](uint32_t k, uint32_t slot) -> bool {
        const PackV6TensorDesc& t = sp.tensors[order[k]];
        const uint64_t off = src_sec_off + t.offset_in_section;
        const uint8_t* p = io[slot].full.p;
        if (!pread_full(sfd, io[slot].full.p, io[slot].full.n, off)) return false;
        drop_cache(sfd, off, t.byte_len, false);
        Xxh64Stream th;
        th.reset(0);
        for (uint64_t c = 0; c < t.byte_len; c += kHashChunk) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kHashChunk, t.byte_len - c));
            th.update(p + c, n);
            src_hash.update(p + c, n);
        }
        return th.digest() == t.xxh64;
    };
    // Declared after `io`: a std::async future's destructor waits for its task, so no early return or exception
    // can free the buffers under an in-flight read or write.
    std::future<bool> rd = std::async(std::launch::async, read_layer, 0u, 0u);
    std::future<bool> wr;
    uint64_t logical = 0u;
    for (uint32_t k = 0; k < order.size(); k++) {
        const uint32_t slot = k & 1u;
        const bool rd_ok = rd.get();
        if (wr.valid() && !wr.get()) { why = "destination write failed"; return false; }
        if (k + 1u < order.size()) rd = std::async(std::launch::async, read_layer, k + 1u, slot ^ 1u);
        PackV6TensorDesc& t = tensors[order[k]];
        if (!rd_ok) { why = std::string(t.name) + ": source read failed or tensor XXH64 mismatch"; break; }
        std::string cerr;
        if (!kimi::moe_cs::compact_layer(io[slot].full.p, io[slot].comp.p, &cerr, nullptr, job.threads)) {
            why = std::string(t.name) + ": " + cerr;
            break;
        }
        const uint64_t rel = logical;  // kCompactLayerBytes is 4 KiB aligned: no padding between layers
        t.offset_in_section = rel;
        t.byte_len          = KIMI_MOE_LAYER_BYTES_CS;
        t.layout            = LAYOUT_MOE_CS_TP6;
        t.dims[1]           = KIMI_EXPERT_STRIDE_CS;
        t.dims[2]           = kimi::moe_cs::kSignTailBytes;
        Xxh64Stream th;  // tensor and section hashes in one pass (1 MiB chunks stay cache-resident)
        th.reset(0);
        for (uint64_t c = 0; c < io[slot].comp.n; c += kHashChunk) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kHashChunk, io[slot].comp.n - c));
            th.update(io[slot].comp.p + c, n);
            out_hash.update(io[slot].comp.p + c, n);
        }
        t.xxh64 = th.digest();
        PackV6LayerMeta& lm = layers[(*job.meta_idx)[k]];
        lm.moe_off   = rel;
        lm.moe_bytes = KIMI_MOE_LAYER_BYTES_CS;
        logical = rel + KIMI_MOE_LAYER_BYTES_CS;
        const uint8_t* src = io[slot].comp.p;
        const uint64_t dst = job.dst_sec_off + rel;
        wr = std::async(std::launch::async, [dfd, src, dst]() {
            const bool ok = pwrite_full(dfd, src, KIMI_MOE_LAYER_BYTES_CS, dst);
            drop_cache(dfd, dst, KIMI_MOE_LAYER_BYTES_CS, true);
            return ok;
        });
        if (job.verbose) {
            std::printf("[kimi_pack_compact]   %s verified + compacted (%.1f -> %.1f MiB)\n", t.name,
                        double(KIMI_MOE_LAYER_BYTES_FULL) / 1048576.0, double(KIMI_MOE_LAYER_BYTES_CS) / 1048576.0);
            std::fflush(stdout);
        }
    }
    // Drain in-flight I/O before the buffers go away.
    const bool wr_ok = !wr.valid() || wr.get();
    if (rd.valid()) rd.get();
    if (!why.empty()) return false;
    if (!wr_ok) { why = "destination write failed"; return false; }
    if (src_hash.digest() != sp.secs[job.ms].xxh64) { why = "source MoE section XXH64 mismatch"; return false; }
    dst_hash = out_hash.digest();
    return true;
}

uint32_t find_moe_section(const SrcPack& sp, size_t stride, size_t scales, std::string& why, bool compact = false) {
    const PackV6Header& h = sp.hdr;
    if ((h.flags & PACK_V6_FLAG_HAS_MOE) == 0u ||
        (h.flags & PACK_V6_FLAG_COMPACT_SCALES) != 0u ||
        ((h.flags & PACK_V6_FLAG_COMPACT_EXPERT_SCALES) != 0u) != compact ||
        h.expert_stride_bytes != stride || h.expert_scales_bytes != scales) {
        why = compact ? "source is not a compact-layout MoE pack (flags / expert stride)"
                      : "source is not a full-layout MoE pack (flags / expert stride)";
        return UINT32_MAX;
    }
    uint32_t ms = UINT32_MAX;
    for (uint32_t s = 0; s < sp.secs.size(); s++) {
        if (sp.secs[s].kind != SEC_MOE_K1P5) continue;
        if (ms != UINT32_MAX) { why = "more than one SEC_MOE_K1P5 section"; return UINT32_MAX; }
        ms = s;
    }
    if (ms == UINT32_MAX) why = "no SEC_MOE_K1P5 section";
    return ms;
}

// Manifest + header (fresh XXH64s), file size, fsync. The descriptor is buffered again at this point.
bool write_manifest_and_header(int dfd, const SrcPack& sp, const std::vector<PackV6SectionDesc>& secs,
                               const std::vector<PackV6LayerMeta>& layers, const std::vector<PackV6TensorDesc>& tensors,
                               uint64_t total, std::string& why) {
    std::vector<uint8_t> man(sp.hdr.manifest_bytes);
    uint8_t* mp = man.data();
    std::memcpy(mp, secs.data(), secs.size() * sizeof(PackV6SectionDesc));       mp += secs.size() * sizeof(PackV6SectionDesc);
    std::memcpy(mp, layers.data(), layers.size() * sizeof(PackV6LayerMeta));     mp += layers.size() * sizeof(PackV6LayerMeta);
    std::memcpy(mp, tensors.data(), tensors.size() * sizeof(PackV6TensorDesc));
    PackV6Header nh = sp.hdr;
    nh.flags              |= PACK_V6_FLAG_COMPACT_EXPERT_SCALES;
    nh.expert_stride_bytes = KIMI_EXPERT_STRIDE_CS;
    nh.expert_scales_bytes = KIMI_EXPERT_SCALES_CS;
    nh.manifest_xxh64      = xxh64(man.data(), man.size(), 0);
    nh.total_file_bytes    = total;
    nh.header_xxh64        = xxh64(&nh, offsetof(PackV6Header, header_xxh64), 0);
    std::vector<uint8_t> page(PACK_V6_HEADER_BYTES, 0u);
    std::memcpy(page.data(), &nh, sizeof(nh));
    if (!pwrite_full(dfd, man.data(), man.size(), PACK_V6_HEADER_BYTES) ||
        !pwrite_full(dfd, page.data(), page.size(), 0u) ||
        ::ftruncate(dfd, static_cast<off_t>(total)) != 0 || ::fsync(dfd) != 0) {
        why = "failed to finalize the staged pack: " + errno_str();
        return false;
    }
    drop_cache(dfd, 0u, total, false);
    return true;
}

bool compact_impl(const std::string& src_path, const std::string& dst_path, CompactPackStats* stats, bool verbose,
                  CompactVerifyFn verify, void* verify_ctx, std::string& why) {
    const auto t0 = std::chrono::steady_clock::now();
    // Refuse an existing destination (in particular the source itself) before any work; publish() re-checks
    // atomically.
    if (!path_absent(dst_path, why)) return false;
    UniqueFd sfd(::open(src_path.c_str(), O_RDONLY | O_CLOEXEC));
    if (sfd.get() < 0) { why = "cannot open " + src_path + ": " + errno_str(); return false; }
    SrcPack sp;
    if (!read_src_manifest(sfd.get(), sp, why)) return false;
    const uint32_t ms = find_moe_section(sp, KIMI_EXPERT_STRIDE_FULL, KIMI_EXPERT_SCALES_FULL, why);
    if (ms == UINT32_MAX) return false;
    std::vector<uint32_t> order, meta_idx;
    if (!plan_moe_tensors(sp, ms, LAYOUT_MOE_COMPACT_TP6, order, meta_idx, why)) return false;
    std::vector<PackV6SectionDesc> secs;
    uint64_t total = 0u;
    if (!plan_output(sp, ms, uint64_t(order.size()) * KIMI_MOE_LAYER_BYTES_CS, secs, total, why)) return false;

    StagedFile out;
    if (!out.create(dst_path, "compact", why)) return false;
    set_direct(sfd.get(), true);
    const bool d_direct = set_direct(out.fd(), true);
    std::vector<PackV6LayerMeta>  layers  = sp.layers;
    std::vector<PackV6TensorDesc> tensors = sp.tensors;
    {
        AlignedBuf buf;
        if (!buf.alloc(kCopyChunk)) { why = "out of host memory"; return false; }
        for (uint32_t s = 0; s < secs.size(); s++) {
            if (s != ms) {
                if (!copy_section(sfd.get(), out.fd(), sp, s, secs[s].file_off, buf, why)) return false;
                continue;
            }
            MoeJob job;
            job.sfd = sfd.get(); job.dfd = out.fd(); job.sp = &sp; job.ms = ms; job.order = &order;
            job.meta_idx = &meta_idx; job.dst_sec_off = secs[s].file_off; job.verbose = verbose;
            job.threads = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
            if (!convert_moe_section(job, tensors, layers, secs[s].xxh64, why)) return false;
        }
    }
    if (d_direct && !set_direct(out.fd(), false)) { why = "cannot switch the staged file back to buffered I/O"; return false; }
    if (!write_manifest_and_header(out.fd(), sp, secs, layers, tensors, total, why)) return false;
    if (verify != nullptr && !verify(out.reopen_path(), verify_ctx, why)) {
        if (why.empty()) why = "staged pack verification failed";
        return false;
    }
    if (!out.publish(dst_path, why)) return false;

    if (stats) {
        *stats = {};
        stats->src_bytes        = sp.file_bytes;
        stats->dst_bytes        = total;
        stats->moe_bytes_before = sp.secs[ms].logical_bytes;
        stats->moe_bytes_after  = secs[ms].logical_bytes;
        stats->moe_layers       = static_cast<uint32_t>(order.size());
        stats->elapsed_sec      = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

}  // namespace

bool read_tp5_embedding_shard(const std::string& path, uint32_t rank,
                            void* output, size_t output_bytes, std::string& why) {
    const auto vocab = kimi::shards::vocab_rows(5u, rank);
    const uint64_t expected_bytes = uint64_t(vocab.count) * KIMI_HIDDEN * sizeof(uint16_t);
    if (vocab.count == 0u || !output || output_bytes != expected_bytes) {
        why = "invalid rank or buffer size for TP5 embeddings";
        return false;
    }

    UniqueFd input(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (input.get() < 0) { why = "cannot open " + path + ": " + errno_str(); return false; }
    SrcPack pack;
    if (!read_src_manifest(input.get(), pack, why)) return false;
    constexpr uint32_t required = PACK_V6_FLAG_TP5_EXPERIMENT | PACK_V6_FLAG_SHARDED_EMBED;
    if (pack.hdr.world_size != 5u || pack.hdr.rank != rank || (pack.hdr.flags & required) != required) {
        why = "pack identity or embedding flags mismatch";
        return false;
    }

    const PackV6TensorDesc* embed = nullptr;
    for (const auto& t : pack.tensors) {
        if (std::strcmp(t.name, "vocab.embed_tokens") != 0) continue;
        if (embed) { why = "duplicate embedding tensor"; return false; }
        embed = &t;
    }
    if (!embed || pack.secs[embed->section_idx].kind != SEC_VOCAB || embed->layer_idx != 0xFFFFFFFEu ||
        embed->dtype != DTYPE_BF16 || embed->layout != LAYOUT_ROW_MAJOR ||
        embed->rank_row0 != vocab.first || embed->rank_rows != vocab.count ||
        embed->dims[0] != vocab.count || embed->dims[1] != KIMI_HIDDEN ||
        embed->dims[2] != 0u || embed->dims[3] != 0u || embed->byte_len != expected_bytes ||
        embed->offset_in_section % PACK_V6_TENSOR_ALIGN != 0u) {
        why = "invalid TP5 embedding descriptor";
        return false;
    }

    const uint64_t file_offset = pack.secs[embed->section_idx].file_off + embed->offset_in_section;
    if (!pread_full(input.get(), output, output_bytes, file_offset) ||
        xxh64(output, output_bytes, 0) != embed->xxh64) {
        why = "embedding read or XXH64 check failed";
        return false;
    }
    drop_cache(input.get(), file_offset, output_bytes, false);
    why.clear();
    return true;
}

bool read_pack_v6_dense_layer(const std::string& path, uint32_t world, uint32_t rank, uint32_t layer,
                              size_t max_bytes, PackedDenseLayer& output, std::string& why) {
    UniqueFd input(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (input.get() < 0) { why = "cannot open " + path + ": " + errno_str(); return false; }
    SrcPack pack;
    if (!read_src_manifest(input.get(), pack, why)) return false;
    const auto& header = pack.hdr;
    if ((world != 5u && world != 6u) || rank >= world || header.rank != rank || header.world_size != world ||
        ((header.flags & PACK_V6_FLAG_TP5_EXPERIMENT) != 0u) != (world == 5u) ||
        (header.flags & PACK_V6_FLAG_EC_MXFP8) != 0u ||
        header.total_model_layers != KIMI_NUM_LAYERS || header.start_layer >= KIMI_NUM_LAYERS ||
        header.num_layers > KIMI_NUM_LAYERS - header.start_layer ||
        layer < header.start_layer || layer - header.start_layer >= header.num_layers) {
        why = "pack identity or dense layer range mismatch";
        return false;
    }

    const auto& meta = pack.layers[layer - header.start_layer];
    if (meta.layer_idx != layer || meta.dense_sec >= pack.secs.size()) {
        why = "dense layer metadata mismatch";
        return false;
    }
    const auto& section = pack.secs[meta.dense_sec];
    if (section.kind != SEC_DENSE || meta.dense_bytes == 0u || meta.dense_bytes > max_bytes ||
        !range_ok(meta.dense_off, meta.dense_bytes, section.logical_bytes)) {
        why = "dense layer extent or allocation limit mismatch";
        return false;
    }

    PackedDenseLayer candidate;
    candidate.meta = meta;
    std::set<std::string> names;
    for (const auto& tensor : pack.tensors) {
        if (tensor.section_idx != meta.dense_sec || tensor.layer_idx != layer) continue;
        if (tensor.offset_in_section < meta.dense_off ||
            tensor.offset_in_section % PACK_V6_TENSOR_ALIGN != 0u ||
            !range_ok(tensor.offset_in_section - meta.dense_off, tensor.byte_len, meta.dense_bytes) ||
            tensor.byte_len == 0u || !names.insert(tensor.name).second) {
            why = std::string("invalid or duplicate dense tensor ") + tensor.name;
            return false;
        }
        auto& relative = candidate.tensors.emplace_back(tensor);
        relative.offset_in_section -= meta.dense_off;
    }
    if (candidate.tensors.empty()) { why = "no tensors in dense layer"; return false; }

    const uint64_t file_offset = section.file_off + meta.dense_off;
    candidate.bytes.resize(meta.dense_bytes);
    if (!pread_full(input.get(), candidate.bytes.data(), candidate.bytes.size(), file_offset)) {
        why = "cannot read dense layer";
        return false;
    }
    uint64_t previous_end = 0u;
    std::sort(candidate.tensors.begin(), candidate.tensors.end(),
              [](const auto& a, const auto& b) { return a.offset_in_section < b.offset_in_section; });
    for (const auto& tensor : candidate.tensors) {
        if (tensor.offset_in_section < previous_end ||
            xxh64(candidate.bytes.data() + tensor.offset_in_section, tensor.byte_len, 0) != tensor.xxh64) {
            why = std::string("dense tensor overlap or XXH64 mismatch: ") + tensor.name;
            return false;
        }
        previous_end = tensor.offset_in_section + tensor.byte_len;
    }
    drop_cache(input.get(), file_offset, meta.dense_bytes, false);
    output = std::move(candidate);
    why.clear();
    return true;
}

bool read_tp5_moe_layer(const std::string& path, uint32_t rank, uint32_t layer,
                       std::vector<uint8_t>& output, std::string& why, kimi::MoeLayout scales, bool rotated) {
    const auto geometry = kimi::shards::tp5_routed_units(rank, rotated ? layer : 0u);
    if (geometry.count == 0u || layer == 0u || layer >= KIMI_NUM_LAYERS) {
        why = "invalid rank or routed layer for TP5";
        return false;
    }

    UniqueFd input(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (input.get() < 0) { why = "cannot open " + path + ": " + errno_str(); return false; }
    SrcPack pack;
    if (!read_src_manifest(input.get(), pack, why)) return false;
    const auto& header = pack.hdr;
    if (header.world_size != 5u || header.rank != rank ||
        (header.flags & PACK_V6_FLAG_TP5_EXPERIMENT) == 0u ||
        ((header.flags & PACK_V6_FLAG_TP5_ROTATED_MOE) != 0u) != rotated ||
        header.total_model_layers != KIMI_NUM_LAYERS || header.start_layer >= KIMI_NUM_LAYERS ||
        header.num_layers > KIMI_NUM_LAYERS - header.start_layer ||
        layer < header.start_layer || layer - header.start_layer >= header.num_layers) {
        why = "TP5 pack identity or layer range mismatch";
        return false;
    }
    if (scales != kimi::MoeLayout::Full && scales != kimi::MoeLayout::Compact) {
        why = "unknown MoE scale format";
        return false;
    }
    const bool compact = scales == kimi::MoeLayout::Compact;
    const auto layout = kimi::shards::full_expert_layout(geometry.count);
    const size_t stride = compact ? kimi::shards::compact_expert_layout(geometry.count).record_bytes
                                  : layout.record_bytes;
    const size_t codes = 3u * layout.code_bytes;
    const uint32_t section = find_moe_section(pack, rotated ? 0u : stride, rotated ? 0u : stride - codes, why, compact);
    if (section == UINT32_MAX) return false;
    std::vector<uint32_t> order, meta_indices;
    const auto tensor_layout = compact ? LAYOUT_MOE_CS_TP5_PROBE : LAYOUT_MOE_FULL_TP5_PROBE;
    if (!plan_moe_tensors(pack, section, tensor_layout, order, meta_indices, why)) return false;
    const auto layer_it = std::find(meta_indices.begin(), meta_indices.end(), layer - header.start_layer);
    if (layer_it == meta_indices.end()) { why = "missing routed layer"; return false; }
    const auto& tensor = pack.tensors[order[layer_it - meta_indices.begin()]];
    if (tensor.rank_row0 != 0u || tensor.rank_rows != KIMI_EXPERTS ||
        tensor.dims[2] != (compact ? kimi::moe_cs::kSignTailBytes : 0u) || tensor.dims[3] != 0u) {
        why = "TP5 MoE layer tensor dimensions mismatch";
        return false;
    }

    const uint64_t offset = pack.secs[section].file_off + tensor.offset_in_section;
    std::vector<uint8_t> bytes(tensor.byte_len);
    Xxh64Stream hash;
    hash.reset(0u);
    for (size_t rel = 0u; rel < bytes.size(); rel += kCopyChunk) {
        const size_t count = std::min(kCopyChunk, bytes.size() - rel);
        auto* destination = bytes.data() + rel;
        if (!pread_full(input.get(), destination, count, offset + rel)) {
            why = "cannot read TP5 MoE layer";
            return false;
        }
        hash.update(destination, count);
        drop_cache(input.get(), offset + rel, count, false);
    }
    if (hash.digest() != tensor.xxh64) { why = "TP5 MoE layer XXH64 mismatch"; return false; }
    if (compact && !kimi::moe_cs::validate_compact_layer(bytes.data(), &why, stride, codes)) return false;
    output.swap(bytes);
    why.clear();
    return true;
}

bool compact_pack_v6(const std::string& src_path, const std::string& dst_path, CompactPackStats* stats,
                     std::string* err_msg, bool verbose, CompactVerifyFn verify, void* verify_ctx) {
    std::string why;
    bool ok = false;
    try {
        ok = compact_impl(src_path, dst_path, stats, verbose, verify, verify_ctx, why);
    } catch (const std::exception& e) {
        why = std::string("exception: ") + e.what();  // RAII already closed / removed everything this call made
        ok = false;
    } catch (...) {
        why = "unknown exception";
        ok = false;
    }
    if (!ok && err_msg) *err_msg = why;
    return ok;
}

bool compact_pack_v6(const std::string& src_path, const std::string& dst_path,
                     CompactPackStats* stats, std::string* err_msg, bool verbose) {
    return compact_pack_v6(src_path, dst_path, stats, err_msg, verbose, nullptr, nullptr);
}

}  // namespace kimi_v6
