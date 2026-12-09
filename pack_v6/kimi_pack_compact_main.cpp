// kimi_pack_compact_main.cpp — build/kimi_pack_compact: full rank{r}.kimi -> lossless CompactExpertScales pack.
//
//   kimi_pack_compact <src_rank.kimi> <dst_rank.kimi> [--verify] [--quiet]
//
// The source is only read. The destination must not exist (O_EXCL) and is removed again if anything fails:
// a bad source checksum, a MoE layer whose expert scales do not factor bit-exactly, or an I/O error.
// --verify then loads the new pack through the pack_v6 loader (section + tensor XXH64) and re-checks the
// structure of every compact MoE layer.
#include "kimi_pack_v6.h"

#include <cstdio>
#include <cstring>
#include <string>

namespace {

int run_post_verify(const std::string& path) {
    kimi_v6::LoadV6Options lo{};
    lo.verify_checksums     = true;
    lo.verify_tensor_hashes = true;
    kimi_v6::LoadedPackV6 lp;
    kimi_v6::LoadV6Stats st{};
    std::string err;
    if (!kimi_v6::load_pack_v6(path, lo, lp, &st, &err)) {
        std::fprintf(stderr, "[kimi_pack_compact --verify] load failed: %s\n", err.c_str());
        return 1;
    }
    uint32_t n = 0u;
    for (const auto& t : lp.tensors) {
        if (t.layout != kimi_v6::LAYOUT_MOE_CS_TP6) continue;
        const auto* p = static_cast<const uint8_t*>(lp.tensor_ptr(t));
        if (!p || t.byte_len != kimi_v6::KIMI_MOE_LAYER_BYTES_CS || !kimi::moe_cs::validate_compact_layer(p, &err)) {
            std::fprintf(stderr, "[kimi_pack_compact --verify] %s: %s\n", t.name, err.c_str());
            return 1;
        }
        n++;
    }
    std::printf("[kimi_pack_compact --verify] PASS: %u compact MoE layers, %.2f GiB loaded in %.2f s\n", n,
                double(st.bytes_read) / double(1ull << 30), st.total_sec);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string src, dst;
    bool verify = false, verbose = true;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--verify") == 0) {
            verify = true;
        } else if (std::strcmp(argv[i], "--quiet") == 0) {
            verbose = false;
        } else if (src.empty()) {
            src = argv[i];
        } else if (dst.empty()) {
            dst = argv[i];
        } else {
            src.clear();
            break;
        }
    }
    if (src.empty() || dst.empty()) {
        std::fprintf(stderr, "Usage: %s <src_rank.kimi> <dst_rank.kimi> [--verify] [--quiet]\n", argv[0]);
        return 2;
    }
    kimi_v6::CompactPackStats st{};
    std::string err;
    if (!kimi_v6::compact_pack_v6(src, dst, &st, &err, verbose)) {
        std::fprintf(stderr, "[kimi_pack_compact] FAILED: %s\n", err.c_str());
        return 1;
    }
    std::printf("[kimi_pack_compact] DONE %s: %u MoE layers, file %.3f -> %.3f GiB, MoE %.3f -> %.3f GiB "
                "(-%.3f GiB), %.1f s (%.2f GB/s read)\n",
                dst.c_str(), st.moe_layers, double(st.src_bytes) / double(1ull << 30),
                double(st.dst_bytes) / double(1ull << 30), double(st.moe_bytes_before) / double(1ull << 30),
                double(st.moe_bytes_after) / double(1ull << 30),
                double(st.moe_bytes_before - st.moe_bytes_after) / double(1ull << 30), st.elapsed_sec,
                double(st.src_bytes) / 1e9 / (st.elapsed_sec > 0.0 ? st.elapsed_sec : 1.0));
    return verify ? run_post_verify(dst) : 0;
}
