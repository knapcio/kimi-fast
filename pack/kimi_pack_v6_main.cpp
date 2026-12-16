// kimi_pack_v6_main.cpp — Standalone CLI Tool for Packing & Verifying rank{r}.kimi (ModelManifest v6)
#include "kimi_pack_v6.h"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage:\n"
        "  Pack:   %s --model <exlr8-k1p5-dir> --out <rank.kimi> [options]\n"
        "  Verify: %s --verify <rank.kimi> [--threads N] [--alloc-threads N] [--verify-tensors]\n"
        "Packing writes a unique staged file next to <out> and renames it over <out> only once it is complete\n"
        "and synced, so a failed run leaves an existing <out> untouched (needs free space for both meanwhile).\n"
        "Options:\n"
        "  --dspark <dir>         Optional DSpark checkpoint directory\n"
        "  --rank <0..5>          Rank index (default: 0)\n"
        "  --experimental-tp5    Write an experimental five-rank pack\n"
        "  --rotate-tp5-moe      Cycle the four-block expert shard through all five ranks by layer\n"
        "  --start-layer <0..92>  First layer to pack (default: 0)\n"
        "  --num-layers <1..93>   Number of layers to pack (default: 93)\n"
        "  --threads <N>          Parallel worker threads (default: 8 pack / 4 verify)\n"
        "  --alloc-threads <N>    Parallel VMM slab allocator threads (default: 4)\n"
        "  --verify-tensors       With --verify: also check every per-tensor XXH64 (default: header,\n"
        "                         manifest and section checksums only)\n"
        "  --metadata-only        With --verify: check header and manifest without mapping CUDA memory\n"
        "                         For TP5 verification, pass --experimental-tp5, --rank and --num-layers\n"
        "  --ec-mxfp8             [REMOVED] Unsupported; libkimi_fast requires raw L1 MXFP8\n"
        "  --compact-scales       Write lossless CompactExpertScales MoE layers. TP5 writes compact records\n"
        "                         directly. TP6 stages the full layout and converts it. <out> must not exist.\n"
        "  --full-scales          Use full F16 expert scales (default)\n"
        "  --sharded-embed        Shard embed_tokens across ranks (default: full self-contained SEC_EMBED)\n"
        "  --no-vocab             Skip vocab section\n"
        "  --no-moe               Skip MoE k1p5 + shared k2 sections\n"
        "  --quiet                Minimal output\n",
        prog, prog);
}

static uint64_t read_self_rss_mb() {
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        long long v = 0;
        if (std::sscanf(line, "VmRSS: %lld kB", &v) == 1) { kb = static_cast<uint64_t>(v); break; }
    }
    std::fclose(f);
    return kb / 1024ull;
}

static int run_verify(const std::string& path, uint32_t io_threads, uint32_t alloc_threads,
                      bool verify_tensors, bool metadata_only, const kimi_v6::PackV6Options& requested) {
    if (!metadata_only) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
#ifdef POSIX_FADV_DONTNEED
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            ::close(fd);
        }
    }
    kimi_v6::LoadV6Options lo{};
    lo.num_threads = io_threads;
    lo.alloc_threads = alloc_threads;
    lo.chunk_bytes = 8ull << 20;
    lo.vmm_slab_bytes = 128ull << 20;
    lo.io_mode = kimi_v6::LoadIoMode::DIRECT_AUTO;
    lo.pipeline_alloc_and_hash = true;
    lo.verify_checksums = true;
    lo.verify_tensor_hashes = verify_tensors;
    lo.allow_managed_fallback = false;
    lo.metadata_only = metadata_only;
    if (requested.world_size == 5u) {
        lo.tp5_rank = requested.rank;
        lo.tp5_layers = requested.num_layers;
    }

    kimi_v6::LoadedPackV6 lp;
    kimi_v6::LoadV6Stats st{};
    std::string err;
    if (!kimi_v6::load_pack_v6(path, lo, lp, &st, &err)) {
        std::fprintf(stderr, "[kimi_pack_v6 --verify] FAILED (%s): %s\n", path.c_str(), err.c_str());
        return 1;
    }
    const auto& h = lp.header;
    if (metadata_only) {
        std::printf("[kimi_pack_v6 --verify] Metadata PASS %s: rank=%u/%u layers=%u..%u manifest=%016llx, "
                    "logical weights=%.3f GiB\n", path.c_str(), h.rank, h.world_size, h.start_layer,
                    h.start_layer + h.num_layers - 1u, static_cast<unsigned long long>(h.manifest_xxh64),
                    double(st.logical_bytes) / double(1ull << 30));
        if (h.flags & kimi_v6::PACK_V6_FLAG_TP5_EXPERIMENT) {
            std::printf("  TP5 common=%016llx\n", static_cast<unsigned long long>(lp.tp5_common_xxh64));
        }
        return 0;
    }
    double cached_delta_mb = double(st.cached_after_kb - st.cached_before_kb) / 1024.0;
    double avail_delta_mb  = double(st.mem_avail_after_kb - st.mem_avail_before_kb) / 1024.0;
    const char* path_str = st.used_direct_vmm ? "DIRECT_VMM"
                         : (st.used_direct_bounce ? "DIRECT_BOUNCE" : "BUF_DONTNEED");

    // Verify self-contained serving invariants
    const auto* emb = lp.find_tensor("vocab.embed_tokens");
    bool has_sec_embed = false;
    if (emb && emb->section_idx < lp.sections.size() &&
        lp.sections[emb->section_idx].kind == kimi_v6::SEC_EMBED &&
        lp.section_bufs[emb->section_idx].slabs.size() == 1u) {
        has_sec_embed = true;
    }

    std::printf("[kimi_pack_v6 --verify] PASS %s [%s]\n"
                "  rank=%u/%u layers=%u..%u flags=0x%x expert_stride=%u sections=%u tensors=%u self_contained_embed=%d\n"
                "  bytes=%.2f GiB (%.2f GB) | alloc=%.3fs pipe=%.3fs total=%.3fs | pipe_bw=%.2f GB/s e2e_bw=%.2f GB/s\n"
                "  dCached=%+.1f MiB dAvail=%+.1f MiB RSS=%llu MiB\n",
                path.c_str(), path_str,
                h.rank, h.world_size, h.start_layer, h.start_layer + h.num_layers - 1u,
                h.flags, h.expert_stride_bytes, h.num_sections, h.num_tensors, int(has_sec_embed),
                double(st.bytes_read) / double(1ull << 30), double(st.bytes_read) / 1e9,
                st.alloc_sec, st.io_and_hash_sec, st.total_sec,
                st.effective_gbps, st.total_gbps,
                cached_delta_mb, avail_delta_mb, (unsigned long long)read_self_rss_mb());
    lp.clear();
    return 0;
}

// Default (full layout): packs into a unique staged file next to <out> and renames it over <out> once it is
// complete and fsynced. Until then an existing <out> stays intact; on any failure the staged file is removed.
static int pack_staged(kimi_v6::PackV6Options opts, kimi_v6::PackV6Summary& sum) {
    const std::string final_out = opts.out_path;
    std::string why;
    struct stat st{};
    if (::lstat(final_out.c_str(), &st) == 0 && !S_ISREG(st.st_mode)) {
        std::fprintf(stderr, "[kimi_pack_v6] %s exists and is not a regular file (%s); pass the real file path\n",
                     final_out.c_str(), S_ISLNK(st.st_mode) ? "symlink" : "not a file");
        return 1;
    }
    kimi_v6::StagedFile staged;
    if ((opts.tp5_compact_expert_scales && !kimi_v6::path_absent(final_out, why)) ||
        !staged.create(final_out, "partial", why)) {
        std::fprintf(stderr, "[kimi_pack_v6] %s\n", why.c_str());
        return 1;
    }
    opts.out_path = staged.path();
    if (!kimi_v6::pack_shard_v6(opts, &sum)) {
        std::fprintf(stderr, "[kimi_pack_v6] FAILED! (%s left unchanged)\n", final_out.c_str());
        return 1;
    }
    const bool published = opts.tp5_compact_expert_scales ? staged.publish(final_out, why)
                                                          : staged.publish_replace(final_out, why);
    if (!published) {
        std::fprintf(stderr, "[kimi_pack_v6] FAILED: %s\n", why.c_str());
        return 1;
    }
    if (opts.verbose) std::printf("[kimi_pack_v6] Published %s\n", final_out.c_str());
    return 0;
}

// --compact-scales: <out> must not exist. The full layout is packed into a unique staged file next to <out>
// (mkstemp; StagedFile removes it on every exit path, and only while the name is still the file it created), then
// converted into <out>, which compact_pack_v6 publishes atomically with link(2) only on success.
static int pack_compact(kimi_v6::PackV6Options opts, kimi_v6::PackV6Summary& sum) {
    const std::string final_out = opts.out_path;
    std::string why;
    kimi_v6::StagedFile full;
    if (!kimi_v6::path_absent(final_out, why) || !full.create(final_out, "full", why)) {
        std::fprintf(stderr, "[kimi_pack_v6] --compact-scales: %s\n", why.c_str());
        return 1;
    }
    opts.out_path = full.path();
    if (!kimi_v6::pack_shard_v6(opts, &sum)) {
        std::fprintf(stderr, "[kimi_pack_v6] FAILED!\n");
        return 1;
    }
    if (!full.owns_path()) {
        std::fprintf(stderr, "[kimi_pack_v6] --compact-scales: staged file %s was replaced\n", full.path().c_str());
        return 1;
    }
    kimi_v6::CompactPackStats cs{};
    if (!kimi_v6::compact_pack_v6(full.reopen_path(), final_out, &cs, &why, opts.verbose)) {
        std::fprintf(stderr, "[kimi_pack_v6] --compact-scales FAILED: %s\n", why.c_str());
        return 1;
    }
    if (opts.verbose) {
        std::printf("[kimi_pack_v6] CompactExpertScales: %s (%.2f GiB, MoE -%.2f GiB)\n", final_out.c_str(),
                    double(cs.dst_bytes) / double(1ull << 30),
                    double(cs.moe_bytes_before - cs.moe_bytes_after) / double(1ull << 30));
    }
    return 0;
}

static bool read_uint32(const char* text, uint32_t& result) {
    const auto* end = text + std::strlen(text);
    const auto read = std::from_chars(text, end, result);
    return read.ec == std::errc{} && read.ptr == end;
}

int main(int argc, char** argv) {
    kimi_v6::PackV6Options opts;
    std::string verify_path;
    uint32_t verify_threads = 4u;
    uint32_t alloc_threads = 4u;
    bool verify_tensors = false;
    bool metadata_only = false;
    bool threads_explicit = false;
    bool compact_expert_scales = false;

    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--verify") == 0 && i + 1 < argc) {
            verify_path = argv[++i];
        } else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            opts.model_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--dspark") == 0 && i + 1 < argc) {
            opts.dspark_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            opts.out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--rank") == 0 && i + 1 < argc) {
            if (!read_uint32(argv[++i], opts.rank)) { print_usage(argv[0]); return 1; }
        } else if (std::strcmp(argv[i], "--experimental-tp5") == 0) {
            opts.world_size = 5u;
        } else if (std::strcmp(argv[i], "--rotate-tp5-moe") == 0) {
            opts.tp5_rotate_moe_shards = true;
        } else if (std::strcmp(argv[i], "--start-layer") == 0 && i + 1 < argc) {
            opts.start_layer = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--num-layers") == 0 && i + 1 < argc) {
            if (!read_uint32(argv[++i], opts.num_layers)) { print_usage(argv[0]); return 1; }
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            uint32_t n = static_cast<uint32_t>(std::atoi(argv[++i]));
            opts.num_threads = n;
            verify_threads = n;
            threads_explicit = true;
        } else if (std::strcmp(argv[i], "--alloc-threads") == 0 && i + 1 < argc) {
            alloc_threads = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--verify-tensors") == 0) {
            verify_tensors = true;
        } else if (std::strcmp(argv[i], "--metadata-only") == 0) {
            metadata_only = true;
        } else if (std::strcmp(argv[i], "--ec-mxfp8") == 0) {
            std::fprintf(stderr,
                "[kimi_pack_v6] ERROR: --ec-mxfp8 has been removed because libkimi_fast requires raw L1 MXFP8 shards.\n"
                "[kimi_pack_v6] Re-run without --ec-mxfp8.\n");
            return 1;
        } else if (std::strcmp(argv[i], "--compact-scales") == 0) {
            compact_expert_scales = true;
        } else if (std::strcmp(argv[i], "--full-scales") == 0) {
            compact_expert_scales = false;
        } else if (std::strcmp(argv[i], "--sharded-embed") == 0) {
            opts.sharded_embed = true;
        } else if (std::strcmp(argv[i], "--no-vocab") == 0) {
            opts.pack_vocab = false;
        } else if (std::strcmp(argv[i], "--no-moe") == 0) {
            opts.pack_moe = false;
        } else if (std::strcmp(argv[i], "--quiet") == 0) {
            opts.verbose = false;
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (metadata_only && (verify_path.empty() || verify_tensors)) {
        std::fprintf(stderr, "--metadata-only requires --verify and excludes --verify-tensors\n");
        return 1;
    }
    if (!verify_path.empty()) {
        return run_verify(verify_path, threads_explicit ? verify_threads : 4u,
                          alloc_threads, verify_tensors, metadata_only, opts);
    }

    if (opts.model_dir.empty() || opts.out_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    kimi_v6::PackV6Summary sum{};
    opts.tp5_compact_expert_scales = opts.world_size == 5u && compact_expert_scales;
    if (compact_expert_scales && !opts.tp5_compact_expert_scales) {
        const int rc = pack_compact(opts, sum);
        if (rc != 0) return rc;
    } else {
        const int rc = pack_staged(opts, sum);
        if (rc != 0) return rc;
    }
    if (opts.use_ec_mxfp8 && opts.verbose) {
        std::printf("[kimi_pack_v6] Average EC-MXFP8 density: %.3f bits/weight\n", sum.avg_ec_bpw);
    }
    return 0;
}
