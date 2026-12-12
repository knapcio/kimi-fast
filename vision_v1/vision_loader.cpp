// vision_v1/vision_loader.cpp — Standalone fail-closed pack_v6 SEC_VISION loader & XXH64 verifier.
#include "kimi_vision.h"
#include "../pack_v6/kimi_pack_v6.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace kimi_vision {

namespace {

// Self-contained exact XXH64 matching pack_v6/kimi_packer_v6.cpp (zero link dependency on pack_v6 objects).
static inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
static inline uint64_t load64_le(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
static inline uint32_t load32_le(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static constexpr uint64_t kP1 = 11400714785074694791ull;
static constexpr uint64_t kP2 = 14029467366897019727ull;
static constexpr uint64_t kP3 = 1609587929392839161ull;
static constexpr uint64_t kP4 = 9650029242287828579ull;
static constexpr uint64_t kP5 = 2870177450012600261ull;

static inline uint64_t xxh_round(uint64_t acc, uint64_t inp) {
    acc += inp * kP2;
    acc = rotl64(acc, 31);
    return acc * kP1;
}

static inline uint64_t xxh_merge(uint64_t acc, uint64_t val) {
    val = xxh_round(0ull, val);
    acc ^= val;
    return acc * kP1 + kP4;
}

static uint64_t xxh64_local(const void* data, size_t len, uint64_t seed = 0ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    const uint8_t* end = p + len;
    uint64_t h = 0ull;
    if (len >= 32u) {
        uint64_t v1 = seed + kP1 + kP2;
        uint64_t v2 = seed + kP2;
        uint64_t v3 = seed;
        uint64_t v4 = seed - kP1;
        const uint8_t* lim = end - 32u;
        do {
            v1 = xxh_round(v1, load64_le(p));      p += 8;
            v2 = xxh_round(v2, load64_le(p));      p += 8;
            v3 = xxh_round(v3, load64_le(p));      p += 8;
            v4 = xxh_round(v4, load64_le(p));      p += 8;
        } while (p <= lim);
        h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h = xxh_merge(h, v1);
        h = xxh_merge(h, v2);
        h = xxh_merge(h, v3);
        h = xxh_merge(h, v4);
    } else {
        h = seed + kP5;
    }
    h += static_cast<uint64_t>(len);
    while (p + 8u <= end) {
        h ^= xxh_round(0ull, load64_le(p));
        h = rotl64(h, 27) * kP1 + kP4;
        p += 8;
    }
    if (p + 4u <= end) {
        h ^= static_cast<uint64_t>(load32_le(p)) * kP1;
        h = rotl64(h, 23) * kP2 + kP3;
        p += 4;
    }
    while (p < end) {
        h ^= static_cast<uint64_t>(*p++) * kP5;
        h = rotl64(h, 11) * kP1;
    }
    h ^= h >> 33;
    h *= kP2;
    h ^= h >> 29;
    h *= kP3;
    h ^= h >> 32;
    return h;
}

static bool fail(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
    else std::fprintf(stderr, "[kimi_vision] %s\n", msg.c_str());
    return false;
}

struct ExpectedTensor {
    std::string name;
    uint32_t    dims[4];
    uint64_t    bytes;
};

static std::vector<ExpectedTensor> make_expected_tensors() {
    using C = VisionConfig;
    std::vector<ExpectedTensor> out;
    out.reserve(C::kExpectedTensors);
    auto add = [&](const std::string& n, uint32_t d0, uint32_t d1 = 0u, uint32_t d2 = 0u, uint32_t d3 = 0u) {
        uint64_t numel = d0;
        if (d1) numel *= d1;
        if (d2) numel *= d2;
        if (d3) numel *= d3;
        out.push_back({n, {d0, d1, d2, d3}, numel * 2ull});
    };
    add("vision_tower.patch_embed.proj.weight", C::kHidden, 3u, C::kPatchSize, C::kPatchSize);
    add("vision_tower.patch_embed.pos_emb.weight", C::kPosEmbH, C::kPosEmbW, C::kHidden);
    for (uint32_t i = 0u; i < C::kNumLayers; i++) {
        const std::string b = "vision_tower.encoder.blocks." + std::to_string(i) + ".";
        add(b + "norm0.weight", C::kHidden);
        add(b + "norm1.weight", C::kHidden);
        add(b + "wqkv.weight", 3u * C::kQkvHidden, C::kHidden);
        add(b + "wo.weight", C::kHidden, C::kQkvHidden);
        add(b + "mlp.fc0.weight", C::kMlpInter, C::kHidden);
        add(b + "mlp.fc1.weight", C::kHidden, C::kMlpInter);
    }
    add("vision_tower.encoder.final_layernorm.weight", C::kHidden);
    add("mm_projector.proj.0.weight", C::kMergeDim, C::kMergeDim);
    add("mm_projector.proj.2.weight", C::kTextHidden, C::kMergeDim);
    add("mm_projector.post_norm.weight", C::kTextHidden);
    return out;
}

struct ParsedVisionPack {
    uint64_t file_bytes = 0;
    uint64_t pack_checksum = 0;
    kimi_v6::PackV6SectionDesc sec{};
    std::vector<uint8_t>       payload;
    std::unordered_map<std::string, uint64_t> offsets;
};

static bool read_and_verify_pack(const char* pack_path, ParsedVisionPack& out, std::string* err_out,
                                 uint64_t max_file_bytes = UINT64_MAX) {
    if (!pack_path || !pack_path[0]) return fail(err_out, "empty pack_path");
    std::ifstream f(pack_path, std::ios::binary | std::ios::ate);
    if (!f) return fail(err_out, std::string("failed to open ") + pack_path);
    const std::streamoff fsize_off = f.tellg();
    if (fsize_off < std::streamoff(kimi_v6::PACK_V6_HEADER_BYTES)) {
        return fail(err_out, "file smaller than 4 KiB PackV6 header");
    }
    const uint64_t fsize = static_cast<uint64_t>(fsize_off);
    if (fsize > max_file_bytes) return fail(err_out, "vision pack exceeds available memory");
    f.seekg(0, std::ios::beg);

    kimi_v6::PackV6Header hdr{};
    if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return fail(err_out, "short read on header");
    if (hdr.magic != kimi_v6::PACK_V6_MAGIC) return fail(err_out, "invalid PACK_V6_MAGIC");
    if (hdr.version != kimi_v6::PACK_V6_VERSION) return fail(err_out, "unsupported PackV6 version");
    if (hdr.precision_contract != kimi_v6::PACK_V6_PRECISION_CONTRACT) {
        return fail(err_out, "precision_contract mismatch");
    }
    const uint64_t want_hdr_xxh = xxh64_local(&hdr, offsetof(kimi_v6::PackV6Header, header_xxh64), 0ull);
    if (want_hdr_xxh != hdr.header_xxh64) return fail(err_out, "header XXH64 mismatch");
    if ((hdr.flags & kimi_v6::PACK_V6_FLAG_HAS_VISION) == 0u) {
        return fail(err_out, "pack does not set PACK_V6_FLAG_HAS_VISION");
    }
    if ((fsize & (kimi_v6::PACK_V6_DIRECT_ALIGN - 1ull)) != 0ull) {
        return fail(err_out, "file size not 4 KiB aligned");
    }
    if (hdr.manifest_off != kimi_v6::PACK_V6_HEADER_BYTES || hdr.num_sections == 0u ||
        hdr.num_sections > kimi_v6::SEC_MAX || hdr.total_file_bytes != fsize) {
        return fail(err_out, "invalid PackV6 header geometry");
    }
    const uint64_t expect_man = uint64_t(hdr.num_sections) * sizeof(kimi_v6::PackV6SectionDesc) +
                                uint64_t(hdr.num_layers) * sizeof(kimi_v6::PackV6LayerMeta) +
                                uint64_t(hdr.num_tensors) * sizeof(kimi_v6::PackV6TensorDesc);
    if (hdr.manifest_bytes != expect_man || hdr.manifest_off > fsize ||
        hdr.manifest_bytes > fsize - hdr.manifest_off) {
        return fail(err_out, "manifest_bytes geometry mismatch");
    }

    std::vector<uint8_t> man(static_cast<size_t>(hdr.manifest_bytes));
    f.seekg(static_cast<std::streamoff>(hdr.manifest_off), std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(man.data()), static_cast<std::streamsize>(man.size()))) {
        return fail(err_out, "short read on manifest");
    }
    if (xxh64_local(man.data(), man.size(), 0ull) != hdr.manifest_xxh64) {
        return fail(err_out, "manifest XXH64 mismatch");
    }

    const auto* secs = reinterpret_cast<const kimi_v6::PackV6SectionDesc*>(man.data());
    uint32_t vis_sec_idx = 0xFFFFFFFFu;
    for (uint32_t s = 0u; s < hdr.num_sections; s++) {
        if (secs[s].kind == kimi_v6::SEC_VISION) {
            if (vis_sec_idx != 0xFFFFFFFFu) return fail(err_out, "duplicate SEC_VISION section");
            vis_sec_idx = s;
        }
    }
    if (vis_sec_idx == 0xFFFFFFFFu) return fail(err_out, "SEC_VISION section not found");
    const kimi_v6::PackV6SectionDesc& vsec = secs[vis_sec_idx];
    if (vsec.logical_bytes == 0u || vsec.logical_bytes > vsec.file_bytes ||
        (vsec.file_off & (kimi_v6::PACK_V6_HUGEPAGE_ALIGN - 1ull)) != 0ull ||
        (vsec.file_bytes & (kimi_v6::PACK_V6_DIRECT_ALIGN - 1ull)) != 0ull ||
        vsec.file_off < hdr.manifest_off + hdr.manifest_bytes ||
        vsec.file_off > fsize || vsec.file_bytes > fsize - vsec.file_off) {
        return fail(err_out, "SEC_VISION section bounds invalid");
    }

    out.sec = vsec;
    out.payload.resize(static_cast<size_t>(vsec.logical_bytes));
    f.seekg(static_cast<std::streamoff>(vsec.file_off), std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(out.payload.data()), static_cast<std::streamsize>(out.payload.size()))) {
        return fail(err_out, "short read on SEC_VISION payload");
    }
    if (xxh64_local(out.payload.data(), out.payload.size(), 0ull) != vsec.xxh64) {
        return fail(err_out, "SEC_VISION payload XXH64 mismatch");
    }

    const size_t t_off = size_t(hdr.num_sections) * sizeof(kimi_v6::PackV6SectionDesc) +
                         size_t(hdr.num_layers) * sizeof(kimi_v6::PackV6LayerMeta);
    const auto* tdescs = reinterpret_cast<const kimi_v6::PackV6TensorDesc*>(man.data() + t_off);

    std::unordered_map<std::string, const kimi_v6::PackV6TensorDesc*> by_name;
    for (uint32_t i = 0u; i < hdr.num_tensors; i++) {
        if (tdescs[i].section_idx != vis_sec_idx) continue;
        const size_t nlen = strnlen(tdescs[i].name, sizeof(tdescs[i].name));
        if (nlen == 0u || nlen == sizeof(tdescs[i].name)) return fail(err_out, "unterminated tensor name");
        std::string nm(tdescs[i].name, nlen);
        if (!by_name.emplace(std::move(nm), &tdescs[i]).second) {
            return fail(err_out, "duplicate vision tensor descriptor");
        }
    }

    const auto expected = make_expected_tensors();
    if (by_name.size() != expected.size()) {
        return fail(err_out, "SEC_VISION tensor count mismatch: got " + std::to_string(by_name.size()) +
                                 ", want " + std::to_string(expected.size()));
    }
    out.offsets.clear();
    out.offsets.reserve(expected.size());
    for (const auto& exp : expected) {
        auto it = by_name.find(exp.name);
        if (it == by_name.end()) return fail(err_out, "missing vision tensor: " + exp.name);
        const auto& td = *it->second;
        if (td.dtype != kimi_v6::DTYPE_BF16 || td.layout != kimi_v6::LAYOUT_ROW_MAJOR) {
            return fail(err_out, "unexpected dtype/layout for " + exp.name);
        }
        if (td.byte_len != exp.bytes ||
            td.dims[0] != exp.dims[0] || td.dims[1] != exp.dims[1] ||
            td.dims[2] != exp.dims[2] || td.dims[3] != exp.dims[3]) {
            return fail(err_out, "shape/size mismatch for " + exp.name);
        }
        if ((td.offset_in_section & (kimi_v6::PACK_V6_TENSOR_ALIGN - 1ull)) != 0ull ||
            td.offset_in_section > vsec.logical_bytes ||
            td.byte_len > vsec.logical_bytes - td.offset_in_section) {
            return fail(err_out, "offset/alignment error for " + exp.name);
        }
        const uint64_t got_xxh = xxh64_local(out.payload.data() + td.offset_in_section,
                                             static_cast<size_t>(td.byte_len), 0ull);
        if (got_xxh != td.xxh64) return fail(err_out, "tensor XXH64 mismatch for " + exp.name);
        out.offsets.emplace(exp.name, td.offset_in_section);
    }
    out.pack_checksum = hdr.header_xxh64;
    out.file_bytes = fsize;
    return true;
}

}  // namespace

void image_content_hash(const float* patches, size_t count, uint32_t gh, uint32_t gw, uint64_t out[2]) {
    const uint64_t shape = (uint64_t(gh) << 32) | gw;
    out[0] = xxh64_local(patches, count * sizeof(float), shape);
    out[1] = xxh64_local(patches, count * sizeof(float), ~shape);
}

uint64_t verified_vision_pack_bytes(const char* path, uint64_t max_file_bytes, std::string* err_out) {
    ParsedVisionPack parsed{};
    return read_and_verify_pack(path, parsed, err_out, max_file_bytes) ? parsed.file_bytes : 0;
}

bool verify_vision_pack_host(const char* pack_path, PackVisionSummary* out_summary, std::string* err_out) {
    ParsedVisionPack parsed{};
    if (!read_and_verify_pack(pack_path, parsed, err_out)) return false;
    if (out_summary) {
        out_summary->num_tensors   = static_cast<uint32_t>(parsed.offsets.size());
        out_summary->logical_bytes = parsed.sec.logical_bytes;
        out_summary->section_xxh64 = parsed.sec.xxh64;
    }
    return true;
}

#ifndef KIMI_VISION_HOST_ONLY
bool load_vision_pack_cuda(const char* pack_path, VisionWeights& out, cudaStream_t stream, std::string* err_out) {
    free_vision_weights(out);
    ParsedVisionPack parsed{};
    if (!read_and_verify_pack(pack_path, parsed, err_out)) return false;

    void* d_mem = nullptr;
    cudaError_t err = cudaMalloc(&d_mem, parsed.payload.size());
    if (err != cudaSuccess) {
        return fail(err_out, std::string("cudaMalloc SEC_VISION failed: ") + cudaGetErrorString(err));
    }
    std::unique_ptr<void, decltype(&cudaFree)> slab(d_mem, cudaFree);
    err = cudaMemcpyAsync(d_mem, parsed.payload.data(), parsed.payload.size(), cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        return fail(err_out, std::string("cudaMemcpy SEC_VISION failed: ") + cudaGetErrorString(err));
    }

    auto ptr = [&](const std::string& name) -> const __nv_bfloat16* {
        return reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(d_mem) + parsed.offsets.at(name));
    };
    VisionWeights weights{};
    weights.slab_bytes  = parsed.payload.size();
    weights.pack_checksum = parsed.pack_checksum;
    weights.section_xxh = parsed.sec.xxh64;
    weights.patch_proj  = ptr("vision_tower.patch_embed.proj.weight");
    weights.pos_emb     = ptr("vision_tower.patch_embed.pos_emb.weight");
    for (uint32_t i = 0u; i < VisionConfig::kNumLayers; i++) {
        const std::string b = "vision_tower.encoder.blocks." + std::to_string(i) + ".";
        weights.blocks[i].norm0 = ptr(b + "norm0.weight");
        weights.blocks[i].norm1 = ptr(b + "norm1.weight");
        weights.blocks[i].wqkv  = ptr(b + "wqkv.weight");
        weights.blocks[i].wo    = ptr(b + "wo.weight");
        weights.blocks[i].fc0   = ptr(b + "mlp.fc0.weight");
        weights.blocks[i].fc1   = ptr(b + "mlp.fc1.weight");
    }
    weights.final_norm = ptr("vision_tower.encoder.final_layernorm.weight");
    weights.proj0      = ptr("mm_projector.proj.0.weight");
    weights.proj2      = ptr("mm_projector.proj.2.weight");
    weights.post_norm  = ptr("mm_projector.post_norm.weight");
    weights.d_slab = slab.release();
    out = weights;
    return true;
}

void free_vision_weights(VisionWeights& w) {
    if (w.d_slab) cudaFree(w.d_slab);
    w = VisionWeights{};
}
#endif  // KIMI_VISION_HOST_ONLY

}  // namespace kimi_vision
