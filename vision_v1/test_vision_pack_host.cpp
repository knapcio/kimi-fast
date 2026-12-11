// vision_v1/test_vision_pack_host.cpp — Host unit test for pack_v6 SEC_VISION loader & format (no GPU).
#include "kimi_vision.h"
#include "../pack_v6/kimi_pack_v6.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                           \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

static inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
static inline uint64_t load64_le(const uint8_t* p) { uint64_t v = 0; std::memcpy(&v, p, 8); return v; }
static inline uint32_t load32_le(const uint8_t* p) { uint32_t v = 0; std::memcpy(&v, p, 4); return v; }

static uint64_t test_xxh64(const void* data, size_t len) {
    constexpr uint64_t P1 = 11400714785074694791ull, P2 = 14029467366897019727ull,
                       P3 = 1609587929392839161ull,  P4 = 9650029242287828579ull,
                       P5 = 2870177450012600261ull;
    auto rnd = [](uint64_t a, uint64_t b) { return rotl64(a + b * P2, 31) * P1; };
    auto mrg = [&](uint64_t a, uint64_t v) { return (a ^ rnd(0, v)) * P1 + P4; };
    const uint8_t* p = static_cast<const uint8_t*>(data);
    const uint8_t* end = p + len;
    uint64_t h = 0;
    if (len >= 32) {
        uint64_t v1 = P1 + P2, v2 = P2, v3 = 0, v4 = 0ull - P1;
        for (const uint8_t* lim = end - 32; p <= lim; p += 32) {
            v1 = rnd(v1, load64_le(p));      v2 = rnd(v2, load64_le(p + 8));
            v3 = rnd(v3, load64_le(p + 16)); v4 = rnd(v4, load64_le(p + 24));
        }
        h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h = mrg(mrg(mrg(mrg(h, v1), v2), v3), v4);
    } else {
        h = P5;
    }
    h += len;
    for (; p + 8 <= end; p += 8) h = rotl64(h ^ rnd(0, load64_le(p)), 27) * P1 + P4;
    if (p + 4 <= end) { h = rotl64(h ^ (uint64_t(load32_le(p)) * P1), 23) * P2 + P3; p += 4; }
    while (p < end) h = rotl64(h ^ (uint64_t(*p++) * P5), 11) * P1;
    h ^= h >> 33; h *= P2; h ^= h >> 29; h *= P3; h ^= h >> 32;
    return h;
}

void write_bytes(const std::string& path, const std::vector<uint8_t>& buf) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    CHECK(bool(f), "failed to create temp pack %s", path.c_str());
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    CHECK(bool(f), "short write on %s", path.c_str());
}

void test_config_and_layout() {
    using C = kimi_vision::VisionConfig;
    static_assert(sizeof(kimi_v6::PackV6Header) == 160u, "PackV6Header size");
    static_assert(sizeof(kimi_v6::PackV6SectionDesc) == 40u, "PackV6SectionDesc size");
    static_assert(sizeof(kimi_v6::PackV6TensorDesc) == 128u, "PackV6TensorDesc size");
    static_assert(sizeof(kimi_v6::PackV6Summary) == 80u, "PackV6Summary ABI size");
    static_assert(kimi_v6::SEC_VISION == 6u && kimi_v6::SEC_MAX == 7u, "SEC_VISION enum");
    CHECK(C::kPatchDim == 588u, "patch dim");
    CHECK(C::kNumHeads * C::kHeadDim == C::kQkvHidden, "12 * 128 == 1536");
    CHECK(C::kExpectedTensors == 168u, "168 vision+projector tensors");
    CHECK(C{}.vt_norm_eps > 1e-7f && C{}.vt_norm_eps < 2e-7f, "default vt_norm_eps should be 2^-23");
}

void test_loader_rejects_malformed_packs() {
    const std::string tmp = "/tmp/test_vision_bad_" + std::to_string(static_cast<long>(getpid())) + ".kimi";
    std::string err;

    // Helper: emit a 2 MiB + 4 KiB pack with one SEC_VISION section and custom manifest/section tampering
    auto make_base = [&](uint64_t file_size, kimi_v6::PackV6SectionDesc vsec,
                         const std::vector<kimi_v6::PackV6TensorDesc>& tdescs,
                         uint64_t declared_total_bytes = 0) {
        std::vector<uint8_t> buf(static_cast<size_t>(file_size), 0u);
        std::vector<uint8_t> man(sizeof(vsec) + tdescs.size() * sizeof(kimi_v6::PackV6TensorDesc), 0u);
        std::memcpy(man.data(), &vsec, sizeof(vsec));
        if (!tdescs.empty()) {
            std::memcpy(man.data() + sizeof(vsec), tdescs.data(), tdescs.size() * sizeof(kimi_v6::PackV6TensorDesc));
        }
        kimi_v6::PackV6Header hdr{};
        hdr.magic = kimi_v6::PACK_V6_MAGIC;
        hdr.version = kimi_v6::PACK_V6_VERSION;
        hdr.precision_contract = kimi_v6::PACK_V6_PRECISION_CONTRACT;
        hdr.world_size = 1u;
        hdr.total_model_layers = 93u;
        hdr.flags = kimi_v6::PACK_V6_FLAG_HAS_VISION;
        hdr.num_sections = 1u;
        hdr.num_tensors = static_cast<uint32_t>(tdescs.size());
        hdr.manifest_off = kimi_v6::PACK_V6_HEADER_BYTES;
        hdr.manifest_bytes = man.size();
        hdr.manifest_xxh64 = test_xxh64(man.data(), man.size());
        hdr.total_file_bytes = declared_total_bytes ? declared_total_bytes : file_size;
        hdr.header_xxh64 = test_xxh64(&hdr, offsetof(kimi_v6::PackV6Header, header_xxh64));
        std::memcpy(buf.data(), &hdr, sizeof(hdr));
        if (hdr.manifest_off + man.size() <= buf.size()) {
            std::memcpy(buf.data() + hdr.manifest_off, man.data(), man.size());
        }
        write_bytes(tmp, buf);
    };

    const uint64_t sec_off = kimi_v6::PACK_V6_HUGEPAGE_ALIGN;
    const uint64_t base_sz = sec_off + kimi_v6::PACK_V6_DIRECT_ALIGN;

    // 1) Unaligned file size (not 4 KiB aligned)
    {
        kimi_v6::PackV6SectionDesc s{};
        s.kind = kimi_v6::SEC_VISION; s.file_off = sec_off; s.file_bytes = 4096u; s.logical_bytes = 256u;
        make_base(base_sz + 13u, s, {});
        CHECK(!kimi_vision::verify_vision_pack_host(tmp.c_str(), nullptr, &err), "must reject unaligned file size");
    }
    // 2) Declared total_file_bytes smaller than actual file
    {
        kimi_v6::PackV6SectionDesc s{};
        s.kind = kimi_v6::SEC_VISION; s.file_off = sec_off; s.file_bytes = 4096u; s.logical_bytes = 256u;
        make_base(base_sz, s, {}, base_sz - 4096u);
        CHECK(!kimi_vision::verify_vision_pack_host(tmp.c_str(), nullptr, &err), "must reject trailing extra bytes");
    }
    // 3) Wrapped u64 overflow in section file_off + file_bytes
    {
        kimi_v6::PackV6SectionDesc s{};
        s.kind = kimi_v6::SEC_VISION; s.file_off = sec_off; s.file_bytes = (~0ull - sec_off + 1ull); s.logical_bytes = 256u;
        make_base(base_sz, s, {});
        CHECK(!kimi_vision::verify_vision_pack_host(tmp.c_str(), nullptr, &err), "must reject u64 section wrap");
    }
    // 4) Section file_off not 2 MiB aligned
    {
        kimi_v6::PackV6SectionDesc s{};
        s.kind = kimi_v6::SEC_VISION; s.file_off = 8192u; s.file_bytes = 4096u; s.logical_bytes = 256u;
        make_base(base_sz, s, {});
        CHECK(!kimi_vision::verify_vision_pack_host(tmp.c_str(), nullptr, &err), "must reject non-2MiB section offset");
    }
    // 5) Tensor offset overflow (offset_in_section + byte_len wraps around u64)
    {
        kimi_v6::PackV6SectionDesc s{};
        s.kind = kimi_v6::SEC_VISION; s.file_off = sec_off; s.file_bytes = 4096u; s.logical_bytes = 4096u;
        std::vector<uint8_t> zeros(4096u, 0u);
        s.xxh64 = test_xxh64(zeros.data(), zeros.size());
        kimi_v6::PackV6TensorDesc td{};
        std::strncpy(td.name, "vision_tower.patch_embed.proj.weight", sizeof(td.name) - 1);
        td.dtype = kimi_v6::DTYPE_BF16;
        td.layout = kimi_v6::LAYOUT_ROW_MAJOR;
        td.dims[0] = 1024; td.dims[1] = 3; td.dims[2] = 14; td.dims[3] = 14;
        td.byte_len = 1024ull * 3ull * 14ull * 14ull * 2ull;
        td.offset_in_section = (0ull - td.byte_len) & ~(kimi_v6::PACK_V6_TENSOR_ALIGN - 1ull);
        make_base(base_sz, s, {td});
        CHECK(!kimi_vision::verify_vision_pack_host(tmp.c_str(), nullptr, &err), "must reject wrapped tensor offset");
    }
    CHECK(kimi_vision::verified_vision_pack_bytes(tmp.c_str(), UINT64_MAX, &err) == 0,
          "corrupt pack must reserve zero bytes");
    std::remove(tmp.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("[TEST] vision_v1 pack_v6 SEC_VISION host test\n");
    // Same digest as the Rust front for the legacy native acquire entry point.
    const float patches[] = {0.25f, -0.5f};
    uint64_t hash[2];
    kimi_vision::image_content_hash(patches, 2, 2, 4, hash);
    CHECK(hash[0] == 0xf9e0e9f51cfb4b87ull && hash[1] == 0xcd043cdfd4ca1021ull, "front/native patch hash");
    test_config_and_layout();
    test_loader_rejects_malformed_packs();
    if (argc >= 2) {
        kimi_vision::PackVisionSummary sum{};
        std::string err;
        CHECK(kimi_vision::verify_vision_pack_host(argv[1], &sum, &err),
              "verify_vision_pack_host(%s) failed: %s", argv[1], err.c_str());
        CHECK(sum.num_tensors == kimi_vision::VisionConfig::kExpectedTensors,
              "unexpected tensor count %u", sum.num_tensors);
        CHECK(kimi_vision::verified_vision_pack_bytes(argv[1], UINT64_MAX, &err) >= sum.logical_bytes,
              "standalone pack must reserve its verified weights");
        CHECK(kimi_vision::verified_vision_pack_bytes(argv[1], sum.logical_bytes - 1, &err) == 0,
              "oversized pack must reserve zero bytes");
        std::printf("PASS: verified SEC_VISION pack %s (%u tensors, %.2f MiB, xxh64=0x%016llx)\n",
                    argv[1], sum.num_tensors, double(sum.logical_bytes) / (1024.0 * 1024.0),
                    (unsigned long long)sum.section_xxh64);
    }
    std::printf("PASS: test_vision_pack_host\n");
    return 0;
}
