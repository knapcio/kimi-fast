// kimi_pack_bridge.cpp — Strictly Isolated Translation Unit Bridging pack_v6::LoadedPackV6 -> kimi::LoadedLayer
#include "../pack/kimi_pack_v6.h"
#include "../pack/kimi_routed_expert_shard.h"
// Carefully isolate kimi_v6 helpers before including kimi_fast.h macros!
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

struct PackV6Box {
    kimi_v6::LoadedPackV6 pack;
    // --turbo / Z2B: released SEC_DENSE / SEC_VOCAB slabs are re-backed by one shared read-only zero page so
    // stray L2 prefetches of the old MXFP8 addresses stay harmless. Unmapped before the section VA is freed.
    std::vector<std::pair<uint64_t, size_t>> zero_maps;
    uint64_t zero_handle = 0;
    size_t   zero_len    = 0;

    ~PackV6Box() {
        for (const auto& m : zero_maps) cuMemUnmap(static_cast<CUdeviceptr>(m.first), m.second);
        zero_maps.clear();
        if (zero_handle) cuMemRelease(static_cast<CUmemGenericAllocationHandle>(zero_handle));
        zero_handle = 0;
    }
};

uint32_t section_idx(const PackV6Box* box, uint32_t kind) {
    const auto& secs = box->pack.sections;
    for (uint32_t i = 0; i < secs.size(); i++) {
        if (secs[i].kind == kind && i < box->pack.section_bufs.size()) return i;
    }
    return 0xFFFFFFFFu;
}

CUmemAccessDesc device_access(CUmemAccess_flags flags) {
    CUmemAccessDesc acc{};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id   = 0;
    acc.flags         = flags;
    return acc;
}

// Creates the shared zero page (len = slab granularity) and zero-fills it through a private scratch VA, before
// any slab is unmapped. All-or-nothing: on failure nothing is kept, so a later attempt starts from scratch.
bool ensure_zero_page(PackV6Box* box, size_t len) {
    if (box->zero_handle) return box->zero_len == len;
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id   = 0;
    CUmemGenericAllocationHandle h = 0;
    if (cuMemCreate(&h, len, &prop, 0) != CUDA_SUCCESS) return false;
    CUdeviceptr va = 0;
    const bool reserved = cuMemAddressReserve(&va, len, len, 0, 0) == CUDA_SUCCESS;
    const bool mapped   = reserved && cuMemMap(va, len, 0, h, 0) == CUDA_SUCCESS;
    const CUmemAccessDesc rw = device_access(CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
    const bool ok = mapped && cuMemSetAccess(va, len, &rw, 1) == CUDA_SUCCESS &&
                    cudaMemset(reinterpret_cast<void*>(va), 0, len) == cudaSuccess &&
                    cudaDeviceSynchronize() == cudaSuccess;
    if (mapped) cuMemUnmap(va, len);  // the physical page keeps its zeros
    if (reserved) cuMemAddressFree(va, len);
    if (!ok) {
        cuMemRelease(h);
        return false;
    }
    box->zero_handle = static_cast<uint64_t>(h);
    box->zero_len    = len;
    return true;
}

// Maps the zero-filled page read-only at [va, va + len). The caller reserved zero_maps capacity beforehand,
// so recording the mapping cannot throw after it succeeded.
bool map_zero_page(PackV6Box* box, uint64_t va, size_t len) {
    const auto h = static_cast<CUmemGenericAllocationHandle>(box->zero_handle);
    if (!h || len != box->zero_len || cuMemMap(static_cast<CUdeviceptr>(va), len, 0, h, 0) != CUDA_SUCCESS) {
        return false;
    }
    const CUmemAccessDesc ro = device_access(CU_MEM_ACCESS_FLAGS_PROT_READ);
    if (cuMemSetAccess(static_cast<CUdeviceptr>(va), len, &ro, 1) != CUDA_SUCCESS) {
        cuMemUnmap(static_cast<CUdeviceptr>(va), len);
        return false;
    }
    box->zero_maps.emplace_back(va, len);
    return true;
}

// Something exists at p (any file type, a dangling symlink included), or p cannot be checked. Such a path is
// treated as this rank's pack: it must load, there is no fallback past it.
bool path_present(const std::string& p) {
    struct stat st{};
    if (::lstat(p.c_str(), &st) == 0) return true;
    return errno != ENOENT && errno != ENOTDIR;
}

bool load_v6_raw(const std::string& path, uint32_t rank, uint32_t world_size, uint32_t num_layers,
                 PackV6Box*& out_box) {
    const bool tp5 = world_size == 5u;
    if (tp5 && rank >= world_size) return false;
    out_box = new (std::nothrow) PackV6Box();
    if (!out_box) {
        std::fprintf(stderr, "[pack_v6 bridge] %s: out of host memory\n", path.c_str());
        return false;
    }
    kimi_v6::LoadV6Options opts{};
    opts.num_threads = 4u;
    opts.alloc_threads = 4u;
    opts.chunk_bytes = 8ull << 20;
    opts.vmm_slab_bytes = 128ull << 20;
    opts.pipeline_alloc_and_hash = true;
    opts.verify_checksums = true;
    opts.allow_managed_fallback = false;
    if (tp5) {
        opts.tp5_rank = rank;
        opts.tp5_layers = num_layers;
    }
    kimi_v6::LoadV6Stats stats{};
    std::string err;
    if (!kimi_v6::load_pack_v6(path, opts, out_box->pack, &stats, &err)) {
        std::fprintf(stderr, "[pack_v6 bridge] load failed (%s): %s\n", path.c_str(), err.c_str());
        delete out_box;
        out_box = nullptr;
        return false;
    }
    const auto& hdr = out_box->pack.header;
    // Fail-closed validation: require matching rank/world/layers, vocab, raw L1 MXFP8, MoE payload whenever
    // loading > 1 layer (layers 1..92 are MoE), and either full F16 serving scales or CompactExpertScales with
    // its exact stride (never the legacy v0 4 KiB compact scales).
    const bool need_moe = (num_layers > 1u);
    const bool cs = (hdr.flags & kimi_v6::PACK_V6_FLAG_COMPACT_EXPERT_SCALES) != 0u;
    const bool stride_ok = tp5 || (cs ? (hdr.expert_stride_bytes == kimi_v6::KIMI_EXPERT_STRIDE_CS &&
                                       hdr.expert_scales_bytes == kimi_v6::KIMI_EXPERT_SCALES_CS)
                                    : hdr.expert_stride_bytes == kimi_v6::KIMI_EXPERT_STRIDE_FULL);
    if (hdr.rank != rank || hdr.world_size != world_size || hdr.start_layer != 0u ||
        hdr.num_layers < num_layers ||
        (hdr.flags & kimi_v6::PACK_V6_FLAG_HAS_VOCAB) == 0u ||
        (need_moe && (hdr.flags & kimi_v6::PACK_V6_FLAG_HAS_MOE) == 0u) ||
        (hdr.flags & kimi_v6::PACK_V6_FLAG_COMPACT_SCALES) != 0u ||
        (hdr.flags & kimi_v6::PACK_V6_FLAG_EC_MXFP8) != 0u || !stride_ok) {
        std::fprintf(stderr, "[pack_v6 bridge] %s: incompatible pack (rank=%u/%u world=%u/%u start_layer=%u layers=%u/%u "
                     "flags=0x%x stride=%u)\n", path.c_str(), hdr.rank, rank, hdr.world_size, world_size,
                     hdr.start_layer, hdr.num_layers, num_layers, hdr.flags, hdr.expert_stride_bytes);
        delete out_box;
        out_box = nullptr;
        return false;
    }
    std::fprintf(stderr, "[pack_v6 r%u] O_DIRECT VMM boot OK: %.2f GiB in %.2f s (e2e=%.2f GB/s)\n",
                 rank, double(stats.bytes_read) / (1024.0 * 1024.0 * 1024.0),
                 stats.total_sec, stats.total_gbps);
    return true;
}

const void* find_ptr(const PackV6Box* box, const std::string& name) {
    return box->pack.tensor_ptr(name.c_str());
}

const kimi_v6::PackV6TensorDesc* find_desc(const PackV6Box* box, const std::string& name) {
    return box->pack.find_tensor(name.c_str());
}

// Only expose bytes covered by both the named descriptor and its backing mapping.
void* gather_source(const PackV6Box* box, const std::string& name, size_t required, size_t& bytes) {
    const auto* td = find_desc(box, name);
    if (!td || td->byte_len < required) return nullptr;
    const void* ptr = box->pack.tensor_ptr(*td);
    if (ptr) bytes = td->byte_len;
    return const_cast<void*>(ptr);
}

bool is_valid_full_embed_desc(const kimi_v6::PackV6TensorDesc* td) {
    constexpr uint64_t kExpectedEmbedBytes =
        uint64_t(kimi_v6::KIMI_VOCAB) * uint64_t(kimi_v6::KIMI_HIDDEN) * sizeof(uint16_t);
    return td &&
           td->dtype == kimi_v6::DTYPE_BF16 &&
           td->layout == kimi_v6::LAYOUT_ROW_MAJOR &&
           td->dims[0] == kimi_v6::KIMI_VOCAB &&
           td->dims[1] == kimi_v6::KIMI_HIDDEN &&
           td->dims[2] == 0u &&
           td->dims[3] == 0u &&
           td->byte_len == kExpectedEmbedBytes;
}

// Zero-copy transfer of dedicated monolithic SEC_EMBED VMM handle -> HostNumaBuf!
// Guarantees 0 safetensors reopening, 0 memcpy, 0 duplicated RAM, and 100% safe HostNumaBuf::free()!
bool steal_monolithic_embed_vmm(PackV6Box* box,
                                void*& out_ptr, size_t& out_bytes,
                                size_t& out_alloc_bytes, uint64_t& out_vmm_handle) {
    const auto* td = box->pack.find_tensor("vocab.embed_tokens");
    if (!is_valid_full_embed_desc(td) ||
        td->offset_in_section != 0ull || td->section_idx >= box->pack.sections.size() ||
        td->section_idx >= box->pack.section_bufs.size()) {
        return false;
    }
    if (box->pack.sections[td->section_idx].kind != kimi_v6::SEC_EMBED) return false;
    auto& vb = box->pack.section_bufs[td->section_idx];
    if (!vb.is_vmm || !vb.ptr || vb.slabs.size() != 1u ||
        vb.bytes < td->byte_len || vb.alloc_bytes < td->byte_len ||
        vb.slabs[0].off != 0u || vb.slabs[0].len != vb.alloc_bytes || vb.slabs[0].handle == 0ull) {
        return false;
    }
    out_ptr         = vb.ptr;
    out_bytes       = static_cast<size_t>(td->byte_len);
    out_alloc_bytes = vb.alloc_bytes;
    out_vmm_handle  = vb.slabs[0].handle;
    // Disarm VmmBuf so PackV6Box destructor will NOT double-free!
    vb.ptr         = nullptr;
    vb.bytes       = 0;
    vb.alloc_bytes = 0;
    vb.is_vmm      = false;
    vb.slabs.clear();
    return true;
}

uint32_t box_flags(const PackV6Box* box) { return box->pack.header.flags; }

// Binds layer `name`'s routed expert blob. Full packs: unchanged check (>= 896 full experts). CompactExpertScales
// packs: exactly one LAYOUT_MOE_CS_TP6 tensor of 896 compact experts + the 4 KiB sign tail, 256 B aligned in its
// section and in memory, whose structure (tail magic, mask invariants, finite block values) is re-checked here on
// top of the loader's section XXH64 (kimi::moe_cs::check_compact_blob). Anything else fails closed with `why` set.
const uint8_t* box_moe_blob(const PackV6Box* box, const std::string& name, bool& compact, size_t& bytes,
                            std::string& why) {
    const auto& hdr = box->pack.header;
    compact = (hdr.flags & kimi_v6::PACK_V6_FLAG_COMPACT_EXPERT_SCALES) != 0u;
    const auto* td = box->pack.find_tensor(name.c_str());
    // The TP5 metadata path has already checked the complete tensor shape against the rank and layer.
    const bool tp5 = hdr.world_size == 5u;
    const bool desc_ok = td && (tp5 || (compact ? (td->dtype == kimi_v6::DTYPE_TRELLIS_K1P5 &&
                                           td->layout == kimi_v6::LAYOUT_MOE_CS_TP6 &&
                                           td->dims[0] == kimi_v6::KIMI_EXPERTS &&
                                           td->dims[1] == kimi_v6::KIMI_EXPERT_STRIDE_CS &&
                                           td->byte_len == kimi_v6::KIMI_MOE_LAYER_BYTES_CS)
                                        : td->byte_len >= kimi_v6::KIMI_MOE_LAYER_BYTES_FULL));
    if (!desc_ok) {
        why = "missing MoE/shared/router tensor";
        if (td) why = "MoE expert tensor does not match the pack's expert layout";
        return nullptr;
    }
    const auto* p = static_cast<const uint8_t*>(box->pack.tensor_ptr(*td));
    if (!p) {
        why = "MoE expert tensor is not mapped";
        return nullptr;
    }
    if (compact) {
        const uint32_t layer = (hdr.flags & kimi_v6::PACK_V6_FLAG_TP5_ROTATED_MOE) ? td->layer_idx : 0u;
        const size_t codes = tp5 ? 3u * kimi::shards::compact_expert_layout(
            kimi::shards::tp5_routed_units(hdr.rank, layer).count).code_bytes : kimi::moe_cs::kScalesOff;
        if (!kimi::moe_cs::check_compact_blob(p, td->offset_in_section, &why, td->dims[1], codes)) return nullptr;
    }
    bytes = td->byte_len;
    return p;
}
uint32_t box_has_dspark_flag()    { return kimi_v6::PACK_V6_FLAG_HAS_DSPARK; }
uint32_t box_has_moe_flag()       { return kimi_v6::PACK_V6_FLAG_HAS_MOE; }
uint32_t box_sharded_embed_flag() { return kimi_v6::PACK_V6_FLAG_SHARDED_EMBED; }
const kimi_v6::PackV6LayerMeta* box_layer_meta(const PackV6Box* box, uint32_t i) {
    return (i < box->pack.layers.size()) ? &box->pack.layers[i] : nullptr;
}

}  // namespace

// Now include kimi_pack_bridge.h (which pulls in kimi_fast.h macros safely AFTER kimi_v6 code above!)
#include "../include/kimi_pack_bridge.h"

namespace kimi {

struct PackV6OwnedHandle {
    PackV6Box* box = nullptr;
};

uint64_t pack_v6_manifest_hash(const PackV6OwnedHandle* handle) {
    return handle && handle->box ? handle->box->pack.header.manifest_xxh64 : 0;
}

uint64_t pack_v6_tp5_common_hash(const PackV6OwnedHandle* handle) {
    return handle && handle->box ? handle->box->pack.tp5_common_xxh64 : 0u;
}

void free_pack_v6_bridge(PackV6OwnedHandle* handle) {
    if (!handle) return;
    delete handle->box;
    delete handle;
}

namespace {

// Every non-empty tensor of section `sec`, sorted by address.
bool section_spans(const PackV6Box* box, uint32_t sec, std::vector<PackDenseSpan>& out) {
    out.clear();
    const auto& pk = box->pack;
    for (const auto& td : pk.tensors) {
        if (td.section_idx != sec || td.byte_len == 0) continue;
        const void* p = pk.tensor_ptr(td);
        if (!p) return false;
        out.push_back({reinterpret_cast<uintptr_t>(p), td.byte_len, td.layer_idx});
    }
    std::sort(out.begin(), out.end(),
              [](const PackDenseSpan& a, const PackDenseSpan& b) { return a.ptr < b.ptr; });
    return true;
}

// Releases every VMM slab of section `sec` that overlaps no span with live[i] != 0 (see
// pack_v6_release_dense_slabs). `what` names the section in error messages.
bool release_section_slabs(PackV6Box* box, uint32_t sec, const char* what, const std::vector<PackDenseSpan>& spans,
                           const std::vector<uint8_t>& live, uint64_t* released_bytes) {
    auto& vb = box->pack.section_bufs[sec];
    if (!vb.is_vmm || !vb.ptr || vb.gran == 0) return true;  // managed fallback: nothing can be released
    const uint64_t base = reinterpret_cast<uint64_t>(vb.ptr);
    for (auto& sl : vb.slabs) {
        if (sl.len == 0 || sl.handle == 0 || (sl.len % vb.gran) != 0) continue;
        const uint64_t lo = base + sl.off, hi = lo + sl.len;
        // First span that could overlap [lo, hi): spans are sorted, non-empty and non-overlapping (validated).
        auto it = std::lower_bound(spans.begin(), spans.end(), lo,
                                   [](const PackDenseSpan& s, uint64_t v) { return s.ptr + s.bytes <= v; });
        bool busy = false;
        for (; it != spans.end() && it->ptr < hi; ++it) {
            if (live[size_t(it - spans.begin())]) { busy = true; break; }
        }
        if (busy) continue;
        // Everything that can fail without side effects comes first: the zero page and the bookkeeping capacity.
        if (!ensure_zero_page(box, vb.gran)) {
            std::fprintf(stderr, "[pack_v6 bridge] %s: creating the shared zero page failed\n", what);
            return false;
        }
        box->zero_maps.reserve(box->zero_maps.size() + sl.len / vb.gran);
        if (cuMemUnmap(static_cast<CUdeviceptr>(lo), sl.len) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[pack_v6 bridge] unmapping %s slab at %p failed\n", what,
                         reinterpret_cast<void*>(lo));
            return false;
        }
        // Unmapped: len = 0 keeps VmmBuf::free from unmapping it again. The handle is cleared only once the
        // physical memory is released, so a failed cuMemRelease is retried by VmmBuf::free at teardown.
        sl.len = 0;
        if (cuMemRelease(static_cast<CUmemGenericAllocationHandle>(sl.handle)) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[pack_v6 bridge] releasing %s slab at %p failed\n", what,
                         reinterpret_cast<void*>(lo));
            return false;
        }
        sl.handle = 0;
        if (released_bytes) *released_bytes += hi - lo;
        // Decode kernels may still touch the old VAs (registry keys); every page must be readable again.
        for (uint64_t va = lo; va < hi; va += vb.gran) {
            if (!map_zero_page(box, va, vb.gran)) {
                std::fprintf(stderr, "[pack_v6 bridge] %s: zero-page re-backing failed at %p\n", what,
                             reinterpret_cast<void*>(va));
                return false;
            }
        }
    }
    return true;
}

}  // namespace

bool pack_v6_dense_spans(PackV6OwnedHandle* handle, std::vector<PackDenseSpan>& out) {
    out.clear();
    if (!handle || !handle->box) return false;
    const uint32_t sec = section_idx(handle->box, kimi_v6::SEC_DENSE);
    return sec != 0xFFFFFFFFu && section_spans(handle->box, sec, out);
}

bool pack_v6_release_dense_slabs(PackV6OwnedHandle* handle, const std::vector<PackDenseSpan>& spans,
                                 const std::vector<uint8_t>& live, uint64_t* released_bytes) {
    if (released_bytes) *released_bytes = 0;
    if (!handle || !handle->box || live.size() != spans.size()) return false;
    const uint32_t sec = section_idx(handle->box, kimi_v6::SEC_DENSE);
    if (sec == 0xFFFFFFFFu) return false;
    return release_section_slabs(handle->box, sec, "SEC_DENSE", spans, live, released_bytes);
}

bool pack_v6_vocab_spans(PackV6OwnedHandle* handle, std::vector<PackDenseSpan>& out) {
    out.clear();
    if (!handle || !handle->box) return false;
    const uint32_t sec = section_idx(handle->box, kimi_v6::SEC_VOCAB);
    return sec != 0xFFFFFFFFu && section_spans(handle->box, sec, out);
}

bool pack_v6_release_vocab_slabs(PackV6OwnedHandle* handle, const std::vector<PackDenseSpan>& spans,
                                 const std::vector<uint8_t>& live, uint64_t* released_bytes) {
    if (released_bytes) *released_bytes = 0;
    if (!handle || !handle->box || live.size() != spans.size()) return false;
    const uint32_t sec = section_idx(handle->box, kimi_v6::SEC_VOCAB);
    if (sec == 0xFFFFFFFFu) return false;
    return release_section_slabs(handle->box, sec, "SEC_VOCAB", spans, live, released_bytes);
}

bool pack_v6_release_dspark_slabs(PackV6OwnedHandle* handle, const std::vector<const void*>& dropped,
                                  uint64_t* released_bytes) {
    if (released_bytes) *released_bytes = 0;
    if (!handle || !handle->box) return false;
    const uint32_t sec = section_idx(handle->box, kimi_v6::SEC_DSPARK);
    if (sec == 0xFFFFFFFFu) return true;  // DSpark came from safetensors: nothing in the pack to release
    std::vector<PackDenseSpan> spans;
    if (!section_spans(handle->box, sec, spans)) return false;
    for (size_t i = 1; i < spans.size(); i++) {
        if (spans[i - 1].ptr + spans[i - 1].bytes > spans[i].ptr) return false;  // overlapping descriptors
    }
    std::vector<uintptr_t> dead;
    dead.reserve(dropped.size());
    for (const void* p : dropped) {
        if (p) dead.push_back(reinterpret_cast<uintptr_t>(p));
    }
    std::sort(dead.begin(), dead.end());
    // Only spans that are exactly a dropped tensor are dead; anything else (a tensor still in use, an interior
    // pointer, unknown tensors) keeps its slab mapped.
    std::vector<uint8_t> live(spans.size(), 1u);
    for (size_t i = 0; i < spans.size(); i++) {
        live[i] = std::binary_search(dead.begin(), dead.end(), spans[i].ptr) ? 0u : 1u;
    }
    return release_section_slabs(handle->box, sec, "SEC_DSPARK", spans, live, released_bytes);
}

bool try_load_pack_v6_bridge(
    const std::string& model_dir,
    uint32_t rank,
    uint32_t world_size,
    uint32_t num_layers,
    bool want_dspark,
    PackV6OwnedHandle** out_handle,
    std::vector<LoadedLayer>& out_layers,
    HostNumaBuf& out_embed_buf,
    uint8_t** out_lm_w,
    uint8_t** out_lm_s,
    __nv_bfloat16** out_final_norm,
    __nv_bfloat16** out_res_norm,
    __nv_bfloat16** out_res_proj,
    LoadedDSpark& out_dspark,
    std::string* out_pack_path)
{
    if (out_pack_path) out_pack_path->clear();
    if (!out_handle) return false;
    *out_handle = nullptr;

    char fname[64];
    std::snprintf(fname, sizeof(fname), "/rank%u.kimi", rank);
    std::string pack_path;
    if (const char* env_p = std::getenv("KIMI_FAST_PACK_DIR"); env_p && env_p[0] != '\0') {
        if (std::strcmp(env_p, "off") == 0 || std::strcmp(env_p, "none") == 0 || std::strcmp(env_p, "0") == 0) {
            std::fprintf(stderr, "[pack_v6 bridge] r%u: KIMI_FAST_PACK_DIR=%s, packed loading disabled\n", rank, env_p);
            return false;
        }
        pack_path = std::string(env_p) + fname;
        if (!path_present(pack_path)) {
            std::fprintf(stderr, "[pack_v6 bridge] r%u: no pack at %s\n", rank, pack_path.c_str());
            return false;
        }
    } else {
        std::string cand1 = model_dir + fname;
        std::string cand2 = model_dir + "/../kimi-pack-v6" + fname;
        if (path_present(cand1))      pack_path = cand1;
        else if (path_present(cand2)) pack_path = cand2;
        else {
            std::fprintf(stderr, "[pack_v6 bridge] r%u: no pack at %s or %s\n", rank, cand1.c_str(), cand2.c_str());
            return false;
        }
    }
    // From here on a pack file is present: every failure below is reported with this path.
    if (out_pack_path) *out_pack_path = pack_path;

    PackV6Box* box = nullptr;
    if (!load_v6_raw(pack_path, rank, world_size, num_layers, box)) return false;
    const bool tp5 = world_size == 5u;

    auto get_u8  = [&](const std::string& n) -> uint8_t*       { return const_cast<uint8_t*>(static_cast<const uint8_t*>(find_ptr(box, n))); };
    auto get_bf  = [&](const std::string& n) -> __nv_bfloat16* { return const_cast<__nv_bfloat16*>(static_cast<const __nv_bfloat16*>(find_ptr(box, n))); };
    auto get_bf2 = [&](const std::string& n) -> __nv_bfloat162*{ return const_cast<__nv_bfloat162*>(static_cast<const __nv_bfloat162*>(find_ptr(box, n))); };
    auto get_f32 = [&](const std::string& n) -> float*         { return const_cast<float*>(static_cast<const float*>(find_ptr(box, n))); };

    // Bind vocab (lm_head + final norms)
    auto* lm_w       = get_u8("vocab.lm_head.w");
    auto* lm_s       = get_u8("vocab.lm_head.s");
    auto* final_norm = get_bf("vocab.norm");
    auto* res_norm   = get_bf("vocab.output_attn_res_norm");
    auto* res_proj   = get_bf("vocab.output_attn_res_proj");
    if (!lm_w || !lm_s || !final_norm || !res_norm || !res_proj) {
        std::fprintf(stderr, "[pack_v6 bridge] %s: missing vocab lm_head / norm tensors\n", pack_path.c_str());
        delete box;
        return false;
    }

    // Bind embed_tokens [163840, 7168] BF16:
    //   1. Self-contained SEC_EMBED -> ZERO-COPY VMM handle ownership transfer (0 safetensors, 0 memcpy, 0 extra RAM!)
    //   2. Full embed inside SEC_VOCAB -> in-RAM copy (0 safetensors!)
    //   3. Legacy --sharded-embed pack -> single fallback read from exlr8-vocab.safetensors
    out_embed_buf.free();
    void* emb_ptr = nullptr;
    size_t emb_bytes = 0, emb_alloc = 0;
    uint64_t emb_handle = 0;
    const auto* etd = find_desc(box, "vocab.embed_tokens");
    const bool pack_has_sharded_embed = (box_flags(box) & box_sharded_embed_flag()) != 0u;
    if (tp5) {
        // The rank-local rows live inside SEC_VOCAB and share its lifetime with lm_head.
        const void* src = etd ? box->pack.tensor_ptr(*etd) : nullptr;
        if (!src) {
            std::fprintf(stderr, "[pack_v6 bridge] %s: missing mapped TP5 embedding shard\n", pack_path.c_str());
            delete box;
            return false;
        }
        out_embed_buf.ptr = const_cast<void*>(src);
        out_embed_buf.bytes = etd->byte_len;
        out_embed_buf.borrowed = true;
    } else if (steal_monolithic_embed_vmm(box, emb_ptr, emb_bytes, emb_alloc, emb_handle)) {
        out_embed_buf.ptr         = emb_ptr;
        out_embed_buf.bytes       = emb_bytes;
        out_embed_buf.alloc_bytes = emb_alloc;
        out_embed_buf.is_vmm      = true;
        out_embed_buf.vmm_handle  = emb_handle;
    } else if (is_valid_full_embed_desc(etd)) {
        const void* src = find_ptr(box, "vocab.embed_tokens");
        size_t eb = static_cast<size_t>(etd->byte_len);
        if (!src || !out_embed_buf.alloc(eb)) {
            std::fprintf(stderr, "[pack_v6 bridge] %s: cannot copy vocab.embed_tokens (%zu B)\n", pack_path.c_str(), eb);
            delete box;
            return false;
        }
        std::memcpy(out_embed_buf.ptr, src, eb);
    } else if (etd && !pack_has_sharded_embed) {
        std::fprintf(stderr, "[pack_v6 bridge] %s: invalid vocab.embed_tokens descriptor (dtype=%u layout=%u dims=[%u,%u,%u,%u] bytes=%llu)\n",
                     pack_path.c_str(), etd->dtype, etd->layout, etd->dims[0], etd->dims[1], etd->dims[2], etd->dims[3],
                     (unsigned long long)etd->byte_len);
        delete box;
        return false;
    } else {
        StFile vf;
        if (!vf.open(model_dir + "/dense/exlr8-vocab.safetensors")) {
            std::fprintf(stderr, "[pack_v6 bridge] %s: sharded-embed pack, cannot open %s/dense/exlr8-vocab.safetensors\n",
                         pack_path.c_str(), model_dir.c_str());
            delete box;
            return false;
        }
        auto it = vf.tensors.find("embed_tokens.bf16");
        constexpr uint64_t kExpectedEmbedBytes =
            uint64_t(KIMI_VOCAB) * uint64_t(KIMI_HIDDEN) * sizeof(uint16_t);
        if (it == vf.tensors.end() ||
            it->second.dtype != "BF16" ||
            it->second.shape.size() != 2u ||
            it->second.shape[0] != KIMI_VOCAB ||
            it->second.shape[1] != KIMI_HIDDEN ||
            it->second.off_end < it->second.off_begin ||
            (it->second.off_end - it->second.off_begin) != kExpectedEmbedBytes) {
            std::fprintf(stderr, "[pack_v6 bridge] %s: invalid embed_tokens.bf16 metadata in exlr8-vocab.safetensors\n",
                         pack_path.c_str());
            delete box;
            return false;
        }
        size_t eb = static_cast<size_t>(kExpectedEmbedBytes);
        if (!out_embed_buf.alloc(eb) || !vf.read_range(it->second, 0, out_embed_buf.ptr, eb)) {
            std::fprintf(stderr, "[pack_v6 bridge] %s: cannot read embed_tokens.bf16 from exlr8-vocab.safetensors\n",
                         pack_path.c_str());
            out_embed_buf.free();
            delete box;
            return false;
        }
    }

    // Bind all layers[0..num_layers-1] zero-copy directly into VMM slabs (strict fail-closed validation!)
    out_layers.clear();
    out_layers.resize(num_layers);
    auto fail_close = [&](const char* reason, uint32_t layer_idx) -> bool {
        std::fprintf(stderr, "[pack_v6 bridge] %s: invalid at L%02u (%s)\n", pack_path.c_str(), layer_idx, reason);
        for (auto& L : out_layers) L.moe_tp6_buf.ptr = nullptr;
        out_layers.clear();
        out_embed_buf.free();
        out_dspark = {};
        delete box;
        return false;
    };
    const bool has_moe = (box_flags(box) & box_has_moe_flag()) != 0u;
    const bool moe_rotated = (box_flags(box) & kimi_v6::PACK_V6_FLAG_TP5_ROTATED_MOE) != 0u;
    const uint32_t shared_cols = tp5 ? shards::shared_channels(world_size, rank).count : 1024u;
    const size_t shared_codes = shards::shared_k2_code_bytes(shared_cols);
    const size_t shared_bytes = shards::shared_k2_weight_bytes(shared_cols);
    for (uint32_t l = 0; l < num_layers; l++) {
        const auto* lm = box_layer_meta(box, l);
        if (!lm) return fail_close("missing layer meta", l);
        auto& L = out_layers[l];
        char pfx[16];
        std::snprintf(pfx, sizeof(pfx), "L%02u.", l);
        std::string sp(pfx);

        L.layer_idx     = l;
        L.is_mla        = (lm->is_mla != 0u);
        L.is_dense_ffn  = (lm->is_dense_ffn != 0u);
        L.input_ln      = get_bf(sp + "input_ln");
        L.post_attn_ln  = get_bf(sp + "post_attn_ln");
        L.attn_res_norm = get_bf(sp + "attn_res_norm");
        L.attn_res_proj = get_bf(sp + "attn_res_proj");
        L.mlp_res_norm  = get_bf(sp + "mlp_res_norm");
        L.mlp_res_proj  = get_bf(sp + "mlp_res_proj");
        L.w_o           = get_u8(sp + "o_proj.w");
        L.s_o           = get_u8(sp + "o_proj.s");
        if (!L.input_ln || !L.post_attn_ln || !L.attn_res_norm || !L.attn_res_proj ||
            !L.mlp_res_norm || !L.mlp_res_proj || !L.w_o || !L.s_o) {
            return fail_close("missing common norm/o_proj tensor", l);
        }

        if (!L.is_mla) {
            L.w_qkvg  = get_u8(sp + "qkvg.w"); L.s_qkvg = get_u8(sp + "qkvg.s");
            L.w_fa    = get_u8(sp + "f_a.w");  L.s_fa   = get_u8(sp + "f_a.s");
            L.w_fb    = get_u8(sp + "f_b.w");  L.s_fb   = get_u8(sp + "f_b.s");
            L.w_b     = get_u8(sp + "b.w");    L.s_b    = get_u8(sp + "b.s");
            L.conv_q  = get_bf(sp + "conv_q");
            L.conv_k  = get_bf(sp + "conv_k");
            L.conv_v  = get_bf(sp + "conv_v");
            L.dt_bias = get_f32(sp + "dt_bias");
            L.a_log   = get_f32(sp + "a_log");
            L.o_norm  = get_bf(sp + "o_norm");
            if (!L.w_qkvg || !L.s_qkvg || !L.w_fa || !L.s_fa || !L.w_fb || !L.s_fb ||
                !L.w_b || !L.s_b || !L.conv_q || !L.conv_k || !L.conv_v ||
                !L.dt_bias || !L.a_log || !L.o_norm) {
                return fail_close("missing KDA tensor", l);
            }
        } else {
            L.w_qa        = get_u8(sp + "q_a.w");    L.s_qa     = get_u8(sp + "q_a.s");
            L.q_norm      = get_bf(sp + "q_ln");
            L.w_qb        = get_u8(sp + "q_b.w");    L.s_qb     = get_u8(sp + "q_b.s");
            L.w_kva       = get_u8(sp + "kv_a.w");   L.s_kva    = get_u8(sp + "kv_a.s");
            L.kv_norm     = get_bf(sp + "kv_ln");
            L.w_kvb       = get_u8(sp + "kv_b.w");   L.s_kvb    = get_u8(sp + "kv_b.s");
            L.kv_b_bf16   = get_bf(sp + "w_uk");
            L.wuv_packed  = get_bf2(sp + "w_uv");
            L.wuk_stride_rows = 128u;  // pack_v6 stores compact [16, 128, 512] W_uk!
            L.w_g         = get_u8(sp + "g_proj.w"); L.s_g      = get_u8(sp + "g_proj.s");
            L.w_idx_wq    = get_u8(sp + "idx_wq.w"); L.s_idx_wq = get_u8(sp + "idx_wq.s");
            L.w_idx_wk    = get_u8(sp + "idx_wk.w"); L.s_idx_wk = get_u8(sp + "idx_wk.s");
            L.w_idx_w     = get_u8(sp + "idx_w.w");  L.s_idx_w  = get_u8(sp + "idx_w.s");
            L.idx_knorm_w = get_bf(sp + "idx_kn_w");
            L.idx_knorm_b = get_bf(sp + "idx_kn_b");
            if (!L.w_qa || !L.s_qa || !L.q_norm || !L.w_qb || !L.s_qb ||
                !L.w_kva || !L.s_kva || !L.kv_norm || !L.w_kvb || !L.s_kvb ||
                !L.kv_b_bf16 || !L.wuv_packed || !L.w_g || !L.s_g ||
                !L.w_idx_wq || !L.s_idx_wq || !L.w_idx_wk || !L.s_idx_wk ||
                !L.w_idx_w || !L.s_idx_w || !L.idx_knorm_w || !L.idx_knorm_b) {
                return fail_close("missing MLA/DSA tensor", l);
            }
        }

        if (L.is_dense_ffn) {
            L.w_dense_gate = get_u8(sp + "mlp_gate.w"); L.s_dense_gate = get_u8(sp + "mlp_gate.s");
            L.w_dense_up   = get_u8(sp + "mlp_up.w");   L.s_dense_up   = get_u8(sp + "mlp_up.s");
            L.w_dense_down = get_u8(sp + "mlp_down.w"); L.s_dense_down = get_u8(sp + "mlp_down.s");
            if (!L.w_dense_gate || !L.s_dense_gate || !L.w_dense_up || !L.s_dense_up ||
                !L.w_dense_down || !L.s_dense_down) {
                return fail_close("missing dense FFN tensor", l);
            }
        } else {
            L.router_offset = lm->router_row0; L.router_count = lm->router_rows;
            L.down_offset   = lm->down_row0;   L.down_count   = lm->down_rows;
            L.up_offset     = lm->up_row0;     L.up_count     = lm->up_rows;
            const size_t w_bytes = size_t(L.router_count) * KIMI_HIDDEN * sizeof(__nv_bfloat16);
            const size_t bias_bytes = size_t(L.router_count) * sizeof(float);
            L.w_router = static_cast<__nv_bfloat16*>(gather_source(box, sp + "router_w", w_bytes, L.router_w_bytes));
            L.router_bias = static_cast<float*>(gather_source(box, sp + "router_bias", bias_bytes, L.router_bias_bytes));
            L.routed_norm   = get_bf(sp + "routed_norm");
            L.w_down_proj   = get_u8(sp + "down_proj.w"); L.s_down_proj = get_u8(sp + "down_proj.s");
            L.w_up_proj     = get_u8(sp + "up_proj.w");   L.s_up_proj   = get_u8(sp + "up_proj.s");
            if (!has_moe) return fail_close("PACK_V6_FLAG_HAS_MOE not set", l);
            auto* sh = static_cast<uint8_t*>(gather_source(box, sp + "shared_k2", shared_bytes, L.shared_k2_bytes));
            size_t moe_bytes = 0u;
            bool moe_compact = false;
            std::string moe_why;
            auto* moe_p = const_cast<uint8_t*>(box_moe_blob(box, sp + "moe_k1p5", moe_compact, moe_bytes, moe_why));
            if (!moe_p) return fail_close(moe_why.c_str(), l);
            if (!L.w_router || !L.router_bias || !L.routed_norm ||
                !L.w_down_proj || !L.s_down_proj || !L.w_up_proj || !L.s_up_proj || !sh) {
                return fail_close("missing MoE/shared/router tensor", l);
            }
            L.shared_gate_k2 = sh;
            L.shared_up_k2   = sh + shared_codes;
            L.shared_down_k2 = sh + 2u * shared_codes;
            L.shared_scales  = reinterpret_cast<__half*>(sh + 3u * shared_codes);
            L.moe_tp6_buf.ptr   = moe_p;
            L.moe_tp6_buf.bytes = moe_bytes;
            L.moe_tp6_buf.borrowed = true;
            L.moe_layout        = moe_compact ? kimi::MoeLayout::Compact : kimi::MoeLayout::Full;
            L.moe_rotated       = moe_rotated;
        }
    }

    // Bind the optional draft using the same head groups and FFN slices as the packer.
    if (want_dspark && (box_flags(box) & box_has_dspark_flag()) != 0u) {
        out_dspark.local_kv_heads = tp5 ? shards::draft_kv_heads(world_size, rank).count : (rank < 4u ? 3u : 2u);
        out_dspark.local_q_heads = out_dspark.local_kv_heads * 6u;
        out_dspark.local_inter = tp5 ? shards::draft_intermediate(world_size, rank).count : (rank < 4u ? 2432u : 2304u);
        out_dspark.w_fc           = get_u8("dspark.fc.w");
        out_dspark.s_fc           = get_u8("dspark.fc.s");
        out_dspark.hidden_norm    = get_bf("dspark.hidden_norm");
        out_dspark.final_norm     = get_bf("dspark.final_norm");
        out_dspark.conf_w         = get_bf("dspark.conf_w");
        out_dspark.conf_b         = get_bf("dspark.conf_b");
        out_dspark.markov_w1      = get_bf("dspark.markov_w1");
        out_dspark.markov_w2      = get_bf("dspark.markov_w2");
        bool ds_ok = (out_dspark.w_fc && out_dspark.s_fc &&
                      out_dspark.hidden_norm && out_dspark.final_norm &&
                      out_dspark.markov_w1 && out_dspark.markov_w2);
        for (uint32_t i = 0; i < 5u && ds_ok; i++) {
            char dp[32]; std::snprintf(dp, sizeof(dp), "dspark.L%u.", i);
            std::string d(dp);
            auto& dl = out_dspark.layers[i];
            dl.input_ln = get_bf(d + "input_ln"); dl.post_ln = get_bf(d + "post_ln");
            dl.q_norm   = get_bf(d + "q_norm");   dl.k_norm  = get_bf(d + "k_norm");
            dl.w_q      = get_u8(d + "q_proj.w"); dl.s_q     = get_u8(d + "q_proj.s");
            dl.w_k      = get_u8(d + "k_proj.w"); dl.s_k     = get_u8(d + "k_proj.s");
            dl.w_v      = get_u8(d + "v_proj.w"); dl.s_v     = get_u8(d + "v_proj.s");
            dl.w_o      = get_u8(d + "o_proj.w"); dl.s_o     = get_u8(d + "o_proj.s");
            dl.w_gate   = get_u8(d + "gate.w");   dl.s_gate  = get_u8(d + "gate.s");
            dl.w_up     = get_u8(d + "up.w");     dl.s_up    = get_u8(d + "up.s");
            dl.w_down   = get_u8(d + "down.w");   dl.s_down  = get_u8(d + "down.s");
            ds_ok = (dl.input_ln && dl.post_ln && dl.q_norm && dl.k_norm &&
                     dl.w_q && dl.s_q && dl.w_k && dl.s_k && dl.w_v && dl.s_v &&
                     dl.w_o && dl.s_o && dl.w_gate && dl.s_gate &&
                     dl.w_up && dl.s_up && dl.w_down && dl.s_down);
        }
        if (!ds_ok) return fail_close("incomplete DSpark section", 0);
        out_dspark.loaded = true;
    }

    *out_handle = new (std::nothrow) PackV6OwnedHandle{box};
    if (!*out_handle) return fail_close("out of host memory for pack handle", 0u);
    *out_lm_w = lm_w;
    *out_lm_s = lm_s;
    *out_final_norm = final_norm;
    *out_res_norm = res_norm;
    *out_res_proj = res_proj;
    return true;
}

}  // namespace kimi
