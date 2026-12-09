// kimi_pack_compact.cpp — Full -> CompactExpertScales streaming pack converter (compact_pack_v6).
//
// Reads a full-layout rank{r}.kimi once, front to back, and writes a new file in which only SEC_MOE_K1P5 and the
// header / manifest change. Each MoE layer is verified (source tensor XXH64 + bitwise sign factorization +
// per-expert round trip, kimi::moe_cs::compact_layer) before its compact bytes are written; every other section
// is copied byte for byte with its source XXH64 checked. Layer i + 1 is read while layer i is compacted and
// layer i - 1 is written. The source file is opened read-only; the destination is created with O_EXCL. Section and
// MoE tensor data move with O_DIRECT (4 KiB aligned buffers / offsets / lengths) when the filesystem allows it.
#include "kimi_pack_v6.h"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <future>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace kimi_v6 {

namespace {

constexpr size_t kCopyChunk = 64ull << 20;

uint64_t align_up_u64(uint64_t v, uint64_t a) { return (v + a - 1ull) / a * a; }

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

// Opens `path` again with O_DIRECT for the bulk data path; falls back to the buffered descriptor.
int open_direct_or(const std::string& path, int flags, int buffered_fd) {
#ifdef O_DIRECT
    const int fd = ::open(path.c_str(), flags | O_DIRECT);
    if (fd >= 0) return fd;
#else
    (void)path; (void)flags;
#endif
    return buffered_fd;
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

bool read_src_manifest(int fd, SrcPack& sp, std::string& why) {
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(PACK_V6_HEADER_BYTES)) { why = "source too small"; return false; }
    sp.file_bytes = static_cast<uint64_t>(st.st_size);
    if (!pread_full(fd, &sp.hdr, sizeof(sp.hdr), 0u)) { why = "cannot read header"; return false; }
    const PackV6Header& h = sp.hdr;
    if (h.magic != PACK_V6_MAGIC || h.version != PACK_V6_VERSION || h.precision_contract != PACK_V6_PRECISION_CONTRACT) {
        why = "not a pack_v6 file (magic / version / precision contract)";
        return false;
    }
    if (xxh64(&h, offsetof(PackV6Header, header_xxh64), 0) != h.header_xxh64) { why = "header XXH64 mismatch"; return false; }
    if (h.total_file_bytes != sp.file_bytes || h.manifest_off != PACK_V6_HEADER_BYTES ||
        h.num_sections == 0u || h.num_sections > SEC_MAX) {
        why = "header size / manifest fields invalid";
        return false;
    }
    const uint64_t want = uint64_t(h.num_sections) * sizeof(PackV6SectionDesc) +
                          uint64_t(h.num_layers) * sizeof(PackV6LayerMeta) +
                          uint64_t(h.num_tensors) * sizeof(PackV6TensorDesc);
    if (h.manifest_bytes != want || h.manifest_off + want > sp.file_bytes) { why = "manifest size mismatch"; return false; }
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
    uint64_t prev_end = h.manifest_off + h.manifest_bytes;
    for (const auto& s : sp.secs) {
        if ((s.file_off % PACK_V6_HUGEPAGE_ALIGN) != 0u || (s.file_bytes % PACK_V6_DIRECT_ALIGN) != 0u ||
            s.logical_bytes > s.file_bytes || s.file_off < prev_end || s.file_off + s.file_bytes > sp.file_bytes) {
            why = "section bounds invalid";
            return false;
        }
        prev_end = s.file_off + s.file_bytes;
    }
    return true;
}

// The MoE section's tensors, in file order, each one full layer bound to exactly one layer meta.
bool plan_moe_tensors(const SrcPack& sp, uint32_t ms, std::vector<uint32_t>& order, std::string& why) {
    for (uint32_t i = 0; i < sp.tensors.size(); i++) {
        if (sp.tensors[i].section_idx == ms) order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return sp.tensors[a].offset_in_section < sp.tensors[b].offset_in_section;
    });
    uint32_t n_moe_layers = 0u;
    for (const auto& lm : sp.layers) n_moe_layers += (lm.has_moe != 0u) ? 1u : 0u;
    if (order.empty() || order.size() != n_moe_layers) { why = "MoE tensor count does not match the layer metas"; return false; }
    for (uint32_t i : order) {
        const PackV6TensorDesc& t = sp.tensors[i];
        char want_name[64];
        std::snprintf(want_name, sizeof(want_name), "L%02u.moe_k1p5", t.layer_idx);
        const bool lm_ok = t.layer_idx < sp.layers.size() && sp.layers[t.layer_idx].layer_idx == t.layer_idx &&
                           sp.layers[t.layer_idx].has_moe != 0u && sp.layers[t.layer_idx].moe_sec == ms &&
                           sp.layers[t.layer_idx].moe_off == t.offset_in_section &&
                           sp.layers[t.layer_idx].moe_bytes == t.byte_len;
        if (std::strncmp(t.name, want_name, sizeof(t.name)) != 0 || t.dtype != DTYPE_TRELLIS_K1P5 ||
            t.layout != LAYOUT_MOE_COMPACT_TP6 || t.byte_len != KIMI_MOE_LAYER_BYTES_FULL ||
            t.dims[0] != KIMI_EXPERTS || t.dims[1] != KIMI_EXPERT_STRIDE_FULL ||
            (t.offset_in_section % PACK_V6_DIRECT_ALIGN) != 0u || !lm_ok) {
            why = std::string("unexpected MoE tensor ") + t.name;
            return false;
        }
    }
    return true;
}

// Copies section s verbatim (including its zero tail padding) to dst_off, checking the source XXH64.
bool copy_section(int sfd, int dfd, const PackV6SectionDesc& s, uint64_t dst_off, AlignedBuf& buf,
                  std::string& why) {
    Xxh64Stream hs;
    hs.reset(0);
    for (uint64_t rel = 0; rel < s.file_bytes; rel += kCopyChunk) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kCopyChunk, s.file_bytes - rel));
        if (!pread_full(sfd, buf.p, n, s.file_off + rel)) { why = "source read failed"; return false; }
        if (rel < s.logical_bytes) hs.update(buf.p, static_cast<size_t>(std::min<uint64_t>(n, s.logical_bytes - rel)));
        if (!pwrite_full(dfd, buf.p, n, dst_off + rel)) { why = "destination write failed"; return false; }
        drop_cache(sfd, s.file_off + rel, n, false);
        drop_cache(dfd, dst_off + rel, n, true);
    }
    if (hs.digest() != s.xxh64) { why = "source section XXH64 mismatch (kind " + std::to_string(s.kind) + ")"; return false; }
    return true;
}

struct LayerIo {
    AlignedBuf full;
    AlignedBuf comp;
};

// Rewrites the MoE section: read + verify layer i+1 || compact + hash layer i || write layer i-1.
bool convert_moe_section(int sfd, int dfd, const SrcPack& sp, const std::vector<uint32_t>& order, uint32_t threads,
                         uint64_t src_sec_off, uint64_t dst_sec_off, std::vector<PackV6TensorDesc>& tensors,
                         std::vector<PackV6LayerMeta>& layers, Xxh64Stream& sec_hash, uint64_t& logical,
                         bool verbose, std::string& why) {
    LayerIo io[2];
    for (auto& b : io) {
        if (!b.full.alloc(KIMI_MOE_LAYER_BYTES_FULL) || !b.comp.alloc(KIMI_MOE_LAYER_BYTES_CS)) {
            why = "out of host memory for the layer buffers";
            return false;
        }
    }
    auto read_layer = [&](uint32_t k, uint32_t slot) -> bool {
        const PackV6TensorDesc& t = sp.tensors[order[k]];
        const uint64_t off = src_sec_off + t.offset_in_section;
        if (!pread_full(sfd, io[slot].full.p, io[slot].full.n, off)) return false;
        drop_cache(sfd, off, t.byte_len, false);
        return xxh64(io[slot].full.p, io[slot].full.n, 0) == t.xxh64;
    };
    std::future<bool> rd = std::async(std::launch::async, read_layer, 0u, 0u);
    std::future<bool> wr;
    logical = 0u;
    for (uint32_t k = 0; k < order.size(); k++) {
        const uint32_t slot = k & 1u;
        const bool rd_ok = rd.get();
        if (wr.valid() && !wr.get()) { why = "destination write failed"; return false; }
        if (k + 1u < order.size()) rd = std::async(std::launch::async, read_layer, k + 1u, slot ^ 1u);
        PackV6TensorDesc& t = tensors[order[k]];
        if (!rd_ok) { why = std::string(t.name) + ": source read failed or tensor XXH64 mismatch"; break; }
        std::string cerr;
        if (!kimi::moe_cs::compact_layer(io[slot].full.p, io[slot].comp.p, &cerr, nullptr, threads)) {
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
        for (uint64_t c = 0; c < io[slot].comp.n; c += 1ull << 20) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(1ull << 20, io[slot].comp.n - c));
            th.update(io[slot].comp.p + c, n);
            sec_hash.update(io[slot].comp.p + c, n);
        }
        t.xxh64 = th.digest();
        layers[t.layer_idx].moe_off   = rel;
        layers[t.layer_idx].moe_bytes = KIMI_MOE_LAYER_BYTES_CS;
        logical = rel + KIMI_MOE_LAYER_BYTES_CS;
        const uint8_t* src = io[slot].comp.p;
        const uint64_t dst = dst_sec_off + rel;
        wr = std::async(std::launch::async, [dfd, src, dst]() {
            const bool ok = pwrite_full(dfd, src, KIMI_MOE_LAYER_BYTES_CS, dst);
            drop_cache(dfd, dst, KIMI_MOE_LAYER_BYTES_CS, true);
            return ok;
        });
        if (verbose) {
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
    return true;
}

}  // namespace

bool compact_pack_v6(const std::string& src_path, const std::string& dst_path,
                     CompactPackStats* stats, std::string* err_msg, bool verbose) {
    const auto t0 = std::chrono::steady_clock::now();
    std::string why;
    int sfd = -1, dfd = -1, sdat = -1, ddat = -1;  // buffered (header / manifest) and bulk-data descriptors
    bool created = false;
    auto finish = [&](bool ok) -> bool {
        if (sdat >= 0 && sdat != sfd) ::close(sdat);
        if (ddat >= 0 && ddat != dfd) ::close(ddat);
        if (sfd >= 0) ::close(sfd);
        if (dfd >= 0) ::close(dfd);
        if (!ok && created) ::unlink(dst_path.c_str());
        if (!ok && err_msg) *err_msg = why;
        return ok;
    };

    sfd = ::open(src_path.c_str(), O_RDONLY);
    if (sfd < 0) { why = "cannot open " + src_path + ": " + std::strerror(errno); return finish(false); }
    SrcPack sp;
    if (!read_src_manifest(sfd, sp, why)) return finish(false);
    const PackV6Header& h = sp.hdr;
    if ((h.flags & PACK_V6_FLAG_HAS_MOE) == 0u ||
        (h.flags & (PACK_V6_FLAG_COMPACT_SCALES | PACK_V6_FLAG_COMPACT_EXPERT_SCALES)) != 0u ||
        h.expert_stride_bytes != KIMI_EXPERT_STRIDE_FULL || h.expert_scales_bytes != KIMI_EXPERT_SCALES_FULL) {
        why = "source is not a full-layout MoE pack (flags / expert stride)";
        return finish(false);
    }
    uint32_t ms = 0xFFFFFFFFu;
    for (uint32_t s = 0; s < sp.secs.size(); s++) {
        if (sp.secs[s].kind != SEC_MOE_K1P5) continue;
        if (ms != 0xFFFFFFFFu) { why = "more than one SEC_MOE_K1P5 section"; return finish(false); }
        ms = s;
    }
    std::vector<uint32_t> order;
    if (ms == 0xFFFFFFFFu) { why = "no SEC_MOE_K1P5 section"; return finish(false); }
    if (!plan_moe_tensors(sp, ms, order, why)) return finish(false);

    // Refuse any destination that already exists (in particular the source itself).
    dfd = ::open(dst_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (dfd < 0) { why = "cannot create " + dst_path + " (O_EXCL): " + std::strerror(errno); return finish(false); }
    created = true;
    sdat = open_direct_or(src_path, O_RDONLY, sfd);
    ddat = open_direct_or(dst_path, O_WRONLY, dfd);

    std::vector<PackV6SectionDesc> secs = sp.secs;
    std::vector<PackV6LayerMeta>   layers = sp.layers;
    std::vector<PackV6TensorDesc>  tensors = sp.tensors;
    AlignedBuf buf;
    if (!buf.alloc(kCopyChunk)) { why = "out of host memory"; return finish(false); }
    uint64_t pos = sp.secs[0].file_off;  // same manifest size, so the first section keeps its offset
    for (uint32_t s = 0; s < secs.size(); s++) {
        secs[s].file_off = align_up_u64(pos, PACK_V6_HUGEPAGE_ALIGN);
        if (s != ms) {
            if (!copy_section(sdat, ddat, sp.secs[s], secs[s].file_off, buf, why)) return finish(false);
        } else {
            Xxh64Stream sec_hash;
            sec_hash.reset(0);
            uint64_t logical = 0u;
            const uint32_t threads = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
            if (!convert_moe_section(sdat, ddat, sp, order, threads, sp.secs[s].file_off, secs[s].file_off, tensors, layers,
                                     sec_hash, logical, verbose, why)) {
                return finish(false);
            }
            secs[s].logical_bytes = logical;
            secs[s].file_bytes    = align_up_u64(logical, PACK_V6_DIRECT_ALIGN);
            secs[s].xxh64         = sec_hash.digest();
        }
        pos = secs[s].file_off + secs[s].file_bytes;
    }

    // Manifest + header last (fresh XXH64s), then size the file.
    std::vector<uint8_t> man(h.manifest_bytes);
    uint8_t* mp = man.data();
    std::memcpy(mp, secs.data(), secs.size() * sizeof(PackV6SectionDesc));       mp += secs.size() * sizeof(PackV6SectionDesc);
    std::memcpy(mp, layers.data(), layers.size() * sizeof(PackV6LayerMeta));     mp += layers.size() * sizeof(PackV6LayerMeta);
    std::memcpy(mp, tensors.data(), tensors.size() * sizeof(PackV6TensorDesc));
    PackV6Header nh = h;
    nh.flags              |= PACK_V6_FLAG_COMPACT_EXPERT_SCALES;
    nh.expert_stride_bytes = KIMI_EXPERT_STRIDE_CS;
    nh.expert_scales_bytes = KIMI_EXPERT_SCALES_CS;
    nh.manifest_xxh64      = xxh64(man.data(), man.size(), 0);
    nh.total_file_bytes    = align_up_u64(pos, PACK_V6_DIRECT_ALIGN);
    nh.header_xxh64        = xxh64(&nh, offsetof(PackV6Header, header_xxh64), 0);
    std::vector<uint8_t> page(PACK_V6_HEADER_BYTES, 0u);
    std::memcpy(page.data(), &nh, sizeof(nh));
    if (!pwrite_full(dfd, man.data(), man.size(), PACK_V6_HEADER_BYTES) ||
        !pwrite_full(dfd, page.data(), page.size(), 0u) ||
        ::ftruncate(dfd, static_cast<off_t>(nh.total_file_bytes)) != 0 || ::fsync(dfd) != 0 ||
        (ddat != dfd && ::fdatasync(ddat) != 0)) {
        why = "failed to finalize " + dst_path;
        return finish(false);
    }
    drop_cache(dfd, 0u, nh.total_file_bytes, false);

    if (stats) {
        *stats = {};
        stats->src_bytes        = sp.file_bytes;
        stats->dst_bytes        = nh.total_file_bytes;
        stats->moe_bytes_before = sp.secs[ms].logical_bytes;
        stats->moe_bytes_after  = secs[ms].logical_bytes;
        stats->moe_layers       = static_cast<uint32_t>(order.size());
        stats->elapsed_sec      = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return finish(true);
}

}  // namespace kimi_v6
