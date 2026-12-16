// kimi_fast_load_v6.cpp — Fail-Closed Pipelined Direct-to-VMM Fast Loader for rank{r}.kimi
// Overlaps 3 stages in parallel:
//   Stage 1: Parallel 2 MiB HOST_NUMA VMM slab allocation into one contiguous VA per section
//   Stage 2: Multi-threaded O_DIRECT DMA straight into HOST_NUMA VMM (or bounded aligned bounce ring)
//   Stage 3: Overlapped streaming XXH64 checksum verification (16+ GB/s/core > Gen5 NVMe!)
// Strictly self-contained inside kimi-fast/pack/. Zero modifications outside pack/.
#include "kimi_pack_v6.h"
#include "kimi_routed_expert_shard.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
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
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <unistd.h>

namespace kimi_v6 {

namespace {

bool validate_tp5_manifest(LoadedPackV6& pack, std::string& why) {
    namespace shards = kimi::shards;
    const auto& hdr = pack.header;
    const bool compact = (hdr.flags & PACK_V6_FLAG_COMPACT_EXPERT_SCALES) != 0u;
    const bool rotated = (hdr.flags & PACK_V6_FLAG_TP5_ROTATED_MOE) != 0u;
    const bool with_moe = hdr.num_layers > 1u;
    const bool with_draft = (hdr.flags & PACK_V6_FLAG_HAS_DSPARK) != 0u;
    const uint32_t common_header[] = {hdr.version, hdr.precision_contract, hdr.world_size, hdr.start_layer,
                                      hdr.num_layers, hdr.total_model_layers, hdr.flags};
    Xxh64Stream common;
    common.reset(0u);
    common.update(common_header, sizeof(common_header));

    const uint32_t units = shards::tp5_routed_units(hdr.rank).count;
    const auto fixed = shards::full_expert_layout(units);
    const size_t stride = compact ? shards::compact_expert_layout(units).record_bytes : fixed.record_bytes;
    if (hdr.expert_stride_bytes != (rotated ? 0u : stride) ||
        hdr.expert_scales_bytes != (rotated ? 0u : stride - 3u * fixed.code_bytes)) {
        why = "invalid TP5 header expert stride";
        return false;
    }

    std::array<uint32_t, SEC_MAX> sections;
    sections.fill(UINT32_MAX);
    for (uint32_t i = 0u; i < pack.sections.size(); ++i) {
        const auto& s = pack.sections[i];
        if (s.kind >= SEC_MAX || sections[s.kind] != UINT32_MAX || s.flags != 0u || s.logical_bytes == 0u ||
            s.file_bytes - s.logical_bytes >= PACK_V6_DIRECT_ALIGN) {
            why = "invalid or duplicate TP5 section";
            return false;
        }
        sections[s.kind] = i;
    }
    const uint32_t dense_sec = sections[SEC_DENSE];
    const uint32_t shared_sec = sections[SEC_SHARED_K2];
    const uint32_t moe_sec = sections[SEC_MOE_K1P5];
    const uint32_t vocab_sec = sections[SEC_VOCAB];
    const uint32_t draft_sec = sections[SEC_DSPARK];
    if (dense_sec == UINT32_MAX || vocab_sec == UINT32_MAX ||
        (shared_sec != UINT32_MAX) != with_moe || (moe_sec != UINT32_MAX) != with_moe ||
        (draft_sec != UINT32_MAX) != with_draft || sections[SEC_EMBED] != UINT32_MAX ||
        sections[SEC_VISION] != UINT32_MAX) {
        why = "TP5 sections do not match model flags";
        return false;
    }

    std::unordered_map<std::string_view, const PackV6TensorDesc*> tensors;
    std::vector<std::vector<const PackV6TensorDesc*>> by_section(pack.sections.size());
    for (const auto& t : pack.tensors) {
        if (t.name[0] == '\0' || !tensors.emplace(t.name, &t).second) {
            why = std::string("empty or duplicate TP5 tensor name: ") + t.name;
            return false;
        }
        by_section[t.section_idx].push_back(&t);
    }
    for (uint32_t i = 0u; i < by_section.size(); ++i) {
        auto& ts = by_section[i];
        std::sort(ts.begin(), ts.end(), [](const auto* a, const auto* b) {
            return a->offset_in_section < b->offset_in_section;
        });
        const auto align = (i == moe_sec) ? PACK_V6_DIRECT_ALIGN : PACK_V6_TENSOR_ALIGN;
        uint64_t end = 0u;
        for (const auto* t : ts) {
            const uint64_t next = (end + align - 1u) & ~(align - 1u);
            if (t->offset_in_section != next || t->byte_len == 0u) {
                why = std::string("unexpected TP5 tensor offset or overlap: ") + t->name;
                return false;
            }
            end = t->offset_in_section + t->byte_len;
        }
        if (end != pack.sections[i].logical_bytes) {
            why = "unclaimed bytes in a TP5 section";
            return false;
        }
    }

    uint32_t layer = PACK_V6_LAYER_VOCAB;
    std::string prefix = "vocab.";
    uint32_t sec = vocab_sec;
    uint64_t offset = 0u;
    uint64_t bytes = pack.sections[sec].logical_bytes;
    auto expect = [&](const std::string& name, PackV6Dtype dtype, PackV6Layout layout, shards::Range owned,
                      std::array<uint32_t, 4> shape, uint64_t len, bool replicated = false) {
        const auto qualified = prefix + name;
        auto it = tensors.find(qualified);
        if (it != tensors.end()) {
            const auto& t = *it->second;
            if (t.section_idx == sec && t.layer_idx == layer && t.dtype == dtype && t.layout == layout &&
                t.rank_row0 == owned.first && t.rank_rows == owned.count && t.byte_len == len &&
                std::equal(shape.begin(), shape.end(), std::begin(t.dims)) && t.offset_in_section >= offset &&
                t.offset_in_section - offset <= bytes && len <= bytes - (t.offset_in_section - offset)) {
                if (replicated) {
                    common.update(qualified.c_str(), qualified.size() + 1u);
                    common.update(&t.xxh64, sizeof(t.xxh64));
                }
                tensors.erase(it);
                return true;
            }
        }
        why = "missing or invalid TP5 tensor " + qualified;
        return false;
    };
    auto linear = [&](const char* name, uint32_t n, uint32_t k, shards::Range owned, bool replicated = false) {
        return expect(std::string(name) + ".w", DTYPE_MXFP8_L1_W, LAYOUT_L1_TILE_8X64, owned,
                      {n, k}, uint64_t(n) * k, replicated) &&
               expect(std::string(name) + ".s", DTYPE_MXFP8_SCALE, LAYOUT_ROW_MAJOR, owned,
                      {n, k / 32u}, uint64_t(n) * (k / 32u), replicated);
    };
    auto bf16 = [&](const char* name, uint32_t n, uint32_t k = 0u) {
        return expect(name, DTYPE_BF16, LAYOUT_ROW_MAJOR, {0u, n}, {n, k}, uint64_t(n) * std::max(k, 1u) * 2u, true);
    };
    const auto vocab = shards::vocab_rows(5u, hdr.rank);
    if (!expect("embed_tokens", DTYPE_BF16, LAYOUT_ROW_MAJOR, vocab, {vocab.count, KIMI_HIDDEN},
                uint64_t(vocab.count) * KIMI_HIDDEN * 2u) ||
        !linear("lm_head", vocab.count, KIMI_HIDDEN, vocab) || !bf16("norm", KIMI_HIDDEN) ||
        !bf16("output_attn_res_norm", KIMI_HIDDEN) || !bf16("output_attn_res_proj", KIMI_HIDDEN)) return false;

    const auto heads = shards::attention_heads(5u, hdr.rank);
    const uint32_t packed = shards::packed_attention_heads(5u, hdr.rank);
    const uint32_t width = packed * KIMI_HEAD_DIM;
    const shards::Range attn{heads.first * KIMI_HEAD_DIM, heads.count * KIMI_HEAD_DIM};
    const auto down = shards::routed_down_rows(5u, hdr.rank);
    const auto up = shards::routed_up_rows(5u, hdr.rank);
    const auto router = shards::router_rows(5u, hdr.rank);
    const auto shared = shards::shared_channels(5u, hdr.rank);
    const auto shared_bytes = shards::shared_k2_weight_bytes(shared.count);
    constexpr uint64_t dense_align = PACK_V6_TENSOR_ALIGN;
    uint64_t dense_end = 0u;
    for (layer = 0u; layer < hdr.num_layers; ++layer) {
        const auto& m = pack.layers[layer];
        const bool mla = ((layer + 1u) % 4u == 0u || layer + 1u == KIMI_NUM_LAYERS);
        const bool is_dense = layer == 0u;
        if (m.layer_idx != layer || m.is_dense_ffn != uint32_t(is_dense) || m.is_mla != uint32_t(mla) ||
            m.has_moe != uint32_t(!is_dense) || m.dense_sec != dense_sec ||
            m.dense_off != ((dense_end + dense_align - 1u) & ~(dense_align - 1u)) ||
            m.dense_off > pack.sections[dense_sec].logical_bytes ||
            m.dense_bytes == 0u || m.dense_bytes > pack.sections[dense_sec].logical_bytes - m.dense_off) {
            why = "invalid TP5 layer metadata at layer " + std::to_string(layer);
            return false;
        }
        dense_end = m.dense_off + m.dense_bytes;
        prefix = (layer < 10u ? "L0" : "L") + std::to_string(layer) + ".";
        sec = dense_sec;
        offset = m.dense_off;
        bytes = m.dense_bytes;
        for (const char* n : {"input_ln", "post_attn_ln", "attn_res_norm", "attn_res_proj", "mlp_res_norm", "mlp_res_proj"}) {
            if (!bf16(n, KIMI_HIDDEN)) return false;
        }
        if (!linear("o_proj", KIMI_HIDDEN, width, {0u, KIMI_HIDDEN})) return false;
        if (mla) {
            if (!linear("q_a", 1536u, KIMI_HIDDEN, {0u, 1536u}, true) || !bf16("q_ln", 1536u) ||
                !linear("q_b", packed * 192u, 1536u, {heads.first * 192u, heads.count * 192u}) ||
                !linear("kv_a", 576u, KIMI_HIDDEN, {0u, 576u}, true) || !bf16("kv_ln", KIMI_KV_LATENT) ||
                !linear("kv_b", packed * 256u, KIMI_KV_LATENT, {heads.first * 256u, heads.count * 256u}) ||
                !expect("w_uk", DTYPE_BF16, LAYOUT_ROW_MAJOR, heads, {packed, 128u, 512u}, packed * 128ull * 512u * 2u) ||
                !expect("w_uv", DTYPE_BF16, LAYOUT_WUV_COALESCED, heads, {packed, 256u, 128u, 2u}, packed * 256ull * 128u * 4u) ||
                !linear("g_proj", width, KIMI_HIDDEN, attn) || !linear("idx_wq", 4096u, 1536u, {0u, 4096u}, true) ||
                !linear("idx_wk", 128u, KIMI_HIDDEN, {0u, 128u}, true) || !linear("idx_w", 32u, KIMI_HIDDEN, {0u, 32u}, true) ||
                !bf16("idx_kn_w", 128u) || !bf16("idx_kn_b", 128u)) return false;
        } else {
            if (!linear("qkvg", 4u * width, KIMI_HIDDEN, {attn.first, 4u * attn.count}) ||
                !linear("f_a", 128u, KIMI_HIDDEN, {0u, 128u}, true) || !linear("f_b", width, 128u, attn) ||
                !linear("b", packed, KIMI_HIDDEN, heads) || !bf16("o_norm", KIMI_HEAD_DIM) ||
                !expect("dt_bias", DTYPE_F32, LAYOUT_ROW_MAJOR, attn, {width}, width * 4u) ||
                !expect("a_log", DTYPE_F32, LAYOUT_ROW_MAJOR, heads, {packed}, packed * 4u)) return false;
            for (const char* n : {"conv_q", "conv_k", "conv_v"}) {
                if (!expect(n, DTYPE_BF16, LAYOUT_ROW_MAJOR, attn, {width, 4u}, width * 8u)) return false;
            }
        }
        if (is_dense) {
            const auto ff = shards::dense_channels(5u, hdr.rank);
            const auto padded = shards::packed_dense_channels(5u, hdr.rank);
            if (!linear("mlp_gate", padded, KIMI_HIDDEN, ff) || !linear("mlp_up", padded, KIMI_HIDDEN, ff) ||
                !linear("mlp_down", KIMI_HIDDEN, padded, {0u, KIMI_HIDDEN})) return false;
            continue;
        }

        if (m.router_row0 != router.first || m.router_rows != router.count || m.down_row0 != down.first ||
            m.down_rows != down.count || m.up_row0 != up.first || m.up_rows != up.count ||
            m.shared_sec != shared_sec || m.shared_bytes != shared_bytes || m.moe_sec != moe_sec) {
            why = "invalid TP5 routed layer ownership at layer " + std::to_string(layer);
            return false;
        }
        if (!expect("router_w", DTYPE_BF16, LAYOUT_ROW_MAJOR, router, {router.count, KIMI_HIDDEN},
                    uint64_t(router.count) * KIMI_HIDDEN * 2u) ||
            !expect("router_bias", DTYPE_F32, LAYOUT_ROW_MAJOR, router, {router.count}, router.count * 4u) ||
            !bf16("routed_norm", 3584u) || !linear("down_proj", down.count, KIMI_HIDDEN, down) ||
            !linear("up_proj", up.count, 3584u, up)) return false;

        sec = shared_sec;
        offset = m.shared_off;
        bytes = m.shared_bytes;
        if (!expect("shared_k2", DTYPE_TRELLIS_K2, LAYOUT_SHARED_K2_TP5_PROBE, shared,
                    {uint32_t(shared_bytes)}, shared_bytes)) return false;

        const uint32_t blocks = rotated ? shards::tp5_routed_units(hdr.rank, layer).count : units;
        const auto record = uint32_t(compact ? shards::compact_expert_layout(blocks).record_bytes
                                             : shards::full_expert_layout(blocks).record_bytes);
        const uint32_t tail = compact ? kimi::moe_cs::kSignTailBytes : 0u;
        const auto layout = compact ? LAYOUT_MOE_CS_TP5_PROBE : LAYOUT_MOE_FULL_TP5_PROBE;
        sec = moe_sec;
        offset = m.moe_off;
        bytes = m.moe_bytes;
        const uint64_t wanted = uint64_t(KIMI_EXPERTS) * record + tail;
        if (bytes != wanted) {
            why = "invalid TP5 expert layer length at layer " + std::to_string(layer);
            return false;
        }
        if (!expect("moe_k1p5", DTYPE_TRELLIS_K1P5, layout, {0u, KIMI_EXPERTS},
                    {KIMI_EXPERTS, record, tail}, wanted)) return false;
    }

    // The target boot may retain a draft section for a subsequent speculative decode run.
    // Its tensor shapes must also match the five-rank geometry before use.
    if (with_draft) {
        sec = draft_sec;
        offset = 0u;
        bytes = pack.sections[sec].logical_bytes;
        layer = PACK_V6_LAYER_DSPARK;
        prefix = "dspark.";
        if (!linear("fc", KIMI_HIDDEN, 35840u, {0u, KIMI_HIDDEN}, true) || !bf16("hidden_norm", KIMI_HIDDEN) ||
            !bf16("final_norm", KIMI_HIDDEN) || !bf16("markov_w1", KIMI_VOCAB, 512u) ||
            !bf16("markov_w2", KIMI_VOCAB, 512u)) return false;
        if (tensors.count("dspark.conf_w") && !bf16("conf_w", 1u, 7680u)) return false;
        if (tensors.count("dspark.conf_b") && !bf16("conf_b", 1u)) return false;
        const auto q = shards::draft_q_heads(5u, hdr.rank);
        const auto kv = shards::draft_kv_heads(5u, hdr.rank);
        const auto ff = shards::draft_intermediate(5u, hdr.rank);
        for (uint32_t d = 0u; d < 5u; ++d) {
            prefix = "dspark.L" + std::to_string(d) + ".";
            if (!bf16("input_ln", KIMI_HIDDEN) || !bf16("post_ln", KIMI_HIDDEN) ||
                !bf16("q_norm", 64u) || !bf16("k_norm", 64u) ||
                !linear("q_proj", q.count * 64u, KIMI_HIDDEN, {q.first * 64u, q.count * 64u}) ||
                !linear("k_proj", kv.count * 64u, KIMI_HIDDEN, {kv.first * 64u, kv.count * 64u}) ||
                !linear("v_proj", kv.count * 64u, KIMI_HIDDEN, {kv.first * 64u, kv.count * 64u}) ||
                !linear("o_proj", KIMI_HIDDEN, q.count * 64u, {0u, KIMI_HIDDEN}) ||
                !linear("gate", ff.count, KIMI_HIDDEN, ff) || !linear("up", ff.count, KIMI_HIDDEN, ff) ||
                !linear("down", KIMI_HIDDEN, ff.count, {0u, KIMI_HIDDEN})) return false;
        }
    }
    if (!tensors.empty() || dense_end != pack.sections[dense_sec].logical_bytes) {
        why = "unexpected tensor or trailing dense bytes in TP5 manifest";
        return false;
    }
    pack.tp5_common_xxh64 = common.digest();
    return true;
}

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
    tp5_common_xxh64 = 0u;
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
    int fd_buf = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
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
    const bool tp5 = (hdr.flags & PACK_V6_FLAG_TP5_EXPERIMENT) != 0u;
    if (opts.tp5_rank == UINT32_MAX && opts.tp5_layers != 0u) {
        return fail("A TP5 layer count requires a valid TP5 rank");
    }
    if (tp5 != (opts.tp5_rank != UINT32_MAX)) {
        return fail(tp5 ? "Experimental TP5 pack requires explicit loader rank and layer count"
                        : "Expected an experimental TP5 pack");
    }
    if (tp5) {
        const uint32_t required = PACK_V6_FLAG_TP5_EXPERIMENT | PACK_V6_FLAG_SHARDED_EMBED |
            PACK_V6_FLAG_SHARDED_ROUTED | PACK_V6_FLAG_HAS_VOCAB | PACK_V6_FLAG_COALESCED_WUV |
            (opts.tp5_layers > 1u ? PACK_V6_FLAG_HAS_MOE : 0u);
        const uint32_t optional = PACK_V6_FLAG_HAS_DSPARK | (opts.tp5_layers > 1u
            ? PACK_V6_FLAG_TP5_ROTATED_MOE | PACK_V6_FLAG_COMPACT_EXPERT_SCALES : 0u);
        if (hdr.world_size != 5u || hdr.rank >= 5u || hdr.rank != opts.tp5_rank || hdr.start_layer != 0u ||
            hdr.total_model_layers != KIMI_NUM_LAYERS || hdr.num_layers != opts.tp5_layers ||
            opts.tp5_layers == 0u || opts.tp5_layers > KIMI_NUM_LAYERS ||
            (hdr.flags & required) != required || (hdr.flags & ~(required | optional)) != 0u ||
            hdr.manifest_bytes > PACK_V6_HUGEPAGE_ALIGN - PACK_V6_HEADER_BYTES ||
            (!opts.metadata_only && !opts.verify_checksums)) {
            return fail("TP5 pack rank, layer range, flags or checksum options do not match the requested layout");
        }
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
            sec.file_off > actual_file_size || sec.file_bytes > actual_file_size - sec.file_off) {
            return fail("Section alignment/bounds check failed");
        }
        prev_end = sec.file_off + sec.file_bytes;
        total_disk_bytes += sec.file_bytes;
        total_logical_bytes += sec.logical_bytes;
    }
    for (const auto& t : out.tensors) {
        if (!std::memchr(t.name, '\0', sizeof(t.name))) return fail("Tensor name is not NUL-terminated");
        if (t.section_idx >= hdr.num_sections) return fail("Tensor section_idx out of bounds");
        const auto& sec = out.sections[t.section_idx];
        if (t.offset_in_section > sec.logical_bytes || t.byte_len > sec.logical_bytes - t.offset_in_section) {
            return fail("Tensor range exceeds section logical_bytes");
        }
    }
    if (tp5) {
        std::string why;
        if (!validate_tp5_manifest(out, why)) return fail(why);
    }
    if (opts.metadata_only) {
        local_stats.logical_bytes = total_logical_bytes;
        local_stats.total_sec = std::chrono::duration<double>(Clock::now() - t_total0).count();
        if (stats) *stats = local_stats;
        if (err_msg) err_msg->clear();
        return true;
    }

    // Open O_DIRECT fd upfront
    int fd_direct = -1;
    struct ScopedDirectFd {
        int& f;
        ~ScopedDirectFd() { if (f >= 0) { ::close(f); f = -1; } }
    } guard_direct{fd_direct};

    if (opts.io_mode != LoadIoMode::BUFFERED_DONTNEED) {
#ifdef O_DIRECT
        fd_direct = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd_direct < 0) {
            return fail("Failed to open O_DIRECT on " + path + ": " + std::strerror(errno));
        }
        struct stat direct_st{};
        if (::fstat(fd_direct, &direct_st) != 0 || direct_st.st_dev != st.st_dev || direct_st.st_ino != st.st_ino ||
            direct_st.st_size != st.st_size) {
            return fail("Pack file changed between metadata validation and O_DIRECT open");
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
    if (err_msg) err_msg->clear();
    return true;
}

}  // namespace kimi_v6
