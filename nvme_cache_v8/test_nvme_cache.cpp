// test_nvme_cache.cpp — Unit tests for L2 NVMe Prefix-Tree Block Cache
#include "kimi_nvme_cache.h"

#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#include <vector>

static void make_block(uint32_t base, uint32_t out[256]) {
    for (uint32_t i = 0u; i < 256u; i++) out[i] = base * 1000u + i;
}

static std::string block_file_path(const std::string& dir, uint64_t fp, NvmeBlockKey k) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/fp_%016llx/%02x/%016llx_%016llx.kblk",
                  dir.c_str(), static_cast<unsigned long long>(fp),
                  static_cast<unsigned>(k.lo & 0xFFu),
                  static_cast<unsigned long long>(k.lo),
                  static_cast<unsigned long long>(k.hi));
    return std::string(buf);
}

static void test_image_chain() {
    std::array<uint32_t, 1024> tokens{};
    for (uint32_t i = 0; i < tokens.size(); ++i) tokens[i] = i;
    auto chain = [&](const kimi::prefix::Images* images) {
        std::array<NvmeBlockKey, 4> keys{};
        NvmeBlockKey parent{};
        for (uint32_t i = 0; i < keys.size(); ++i) {
            uint32_t begin = i * 256;
            parent = nvme_cache_image_chain_key(parent, tokens.data() + begin, 17, 0, images, begin);
            keys[i] = parent;
        }
        return keys;
    };
    const auto text = chain(nullptr);
    const NvmeBlockKey golden[] = {{0x4b4b6ee7f664a6ba, 0xc63f0d8e052ac242},
                                    {0x733a8ebf257ead04, 0x348a57d0832c5dfe},
                                    {0xb841724ac895bd1e, 0x1ea11a52a974db01},
                                    {0xa84695948cb58962, 0x0a469de6dd0a541e}};
    assert(!std::memcmp(text.data(), golden, sizeof(golden)));
    kimi::prefix::Images images{2, 19, {{480, 540, {7, 11}}, {580, 600, {17, 13}}}};
    const auto original = chain(&images);
    auto check = [&](const auto& a, const auto& b, size_t shared) {
        for (size_t i = 0; i < a.size(); ++i)
            assert((a[i].lo == b[i].lo && a[i].hi == b[i].hi) == (i < shared));
    };
    check(original, text, 1);
    check(original, chain(&images), 4);
    auto straddling_page = [&] {
        return nvme_cache_image_chain_key({}, tokens.data() + 512, 17, 0, &images, 512);
    };
    const auto middle = straddling_page();
    ++images.spans[0].hash[0];
    const auto changed = straddling_page();
    assert(middle.lo != changed.lo || middle.hi != changed.hi);
    --images.spans[0].hash[0];
    ++images.spans[1].hash[1];
    check(original, chain(&images), 2);
    ++images.spans[0].hash[0];
    check(original, chain(&images), 1);
    --images.spans[0].hash[0];
    --images.spans[1].hash[1];
    ++images.pack_checksum;
    check(original, chain(&images), 1);
}

static void test_disk_image_probe(NvmeCacheConfig cfg) {
    cfg.env_fingerprint = 17;
    auto* h = nvme_cache_open(&cfg);
    assert(h);
    std::array<uint32_t, 1025> tokens{};
    kimi::prefix::Images images{2, 19, {{480, 540, {7, 11}}, {790, 820, {17, 13}}}};
    std::fill(tokens.begin() + 480, tokens.begin() + 540, 163605);
    std::fill(tokens.begin() + 790, tokens.begin() + 820, 163605);
    NvmeBlockKey parent{};
    uint8_t payload = 42;
    for (uint32_t begin = 0; begin < 1024; begin += 256) {
        auto key = nvme_cache_image_chain_key(parent, tokens.data() + begin, 17, 0, &images, begin);
        assert(!nvme_cache_spill_async(h, parent, key, tokens.data() + begin, 0, &payload, 1, &payload, 1));
        parent = key;
    }
    nvme_cache_close(h);
    h = nvme_cache_open(&cfg);
    assert(h);
    auto probe = [&](uint32_t end, uint32_t blocks, uint32_t resumable) {
        uint32_t matched = 0;
        uint8_t kda[4]{};
        assert(nvme_cache_probe_image_prefix(h, tokens.data(), end, 0, &matched, kda, 4, &images) == resumable);
        assert(matched == blocks && !kda[1]); // 512 is inside the first image
    };
    probe(1025, 4, 4);
    probe(513, 2, 1);
    ++images.spans[1].hash[1];
    probe(1025, 3, 3);
    ++images.pack_checksum;
    probe(1025, 1, 1);
    nvme_cache_close(h);
}

int main() {
    test_image_chain();
    // 1. Standard Castagnoli CRC32C vector ("123456789" -> 0xE3069283)
    uint32_t crc = nvme_cache_crc32c("123456789", 9u, 0u);
    assert(crc == 0xE3069283u);
    std::printf("[PASS] 1. Castagnoli CRC32C vector == 0x%08x\n", crc);

    char tmpl[] = "/tmp/kimi_nvme_test_XXXXXX";
    char* tmpdir = ::mkdtemp(tmpl);
    assert(tmpdir != nullptr);
    std::string dir(tmpdir);

    // 2. Opt-in disabled when cache_dir is NULL/empty
    NvmeCacheConfig c_off{};
    c_off.cache_dir = "";
    assert(nvme_cache_open(&c_off) == nullptr);
    c_off.cache_dir = nullptr;
    assert(nvme_cache_open(&c_off) == nullptr);
    std::printf("[PASS] 2. Opt-in disabled by default\n");

    // 3. Open with 0700 perms, spill 4-block chain (KV-only on 0..2, KDA on 3), restart & restore!
    const uint64_t fp1 = 0x1122334455667788ull;
    const uint64_t ns1 = 0xAABBCCDDull;
    const uint64_t ns2 = 0xEEFF0011ull;

    std::vector<uint32_t> prompt(1025u, 0u);
    for (uint32_t b = 0u; b < 4u; b++) make_block(b + 1u, prompt.data() + b * 256u);
    prompt[1024] = 99999u;

    std::vector<uint8_t> kv_payload(4096u, 0x5Au);
    std::vector<uint8_t> kda_payload(8192u, 0xA5u);

    NvmeCacheConfig cfg{};
    cfg.cache_dir       = dir.c_str();
    cfg.env_fingerprint = fp1;
    cfg.max_disk_bytes  = 64ull << 20;
    cfg.min_free_bytes  = 1ull << 20;  // 1 MiB for local unit test

    test_disk_image_probe(cfg);
    NvmeCacheHandle* h = nvme_cache_open(&cfg);
    assert(h != nullptr);
    const auto empty_reservation = nvme_cache_reserved_bytes(h);
    assert(empty_reservation > 0 && nvme_cache_reserved_bytes(nullptr) == 0);

    struct stat st{};
    assert(::stat(dir.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700);
    std::printf("[PASS] 3. Directory permissions enforced 0700\n");

    NvmeBlockKey keys[4];
    NvmeBlockKey parent{0ull, 0ull};
    for (uint32_t b = 0u; b < 4u; b++) {
        keys[b] = nvme_cache_chain_key(parent, prompt.data() + b * 256u, fp1, ns1);
        kv_payload[0] = static_cast<uint8_t>(b);
        int rc = nvme_cache_spill_async(
            h, parent, keys[b], prompt.data() + b * 256u, ns1,
            kv_payload.data(), kv_payload.size(),
            (b == 3u) ? kda_payload.data() : nullptr,
            (b == 3u) ? kda_payload.size() : 0u);
        assert(rc == 0);
        parent = keys[b];
    }
    nvme_cache_flush(h);
    nvme_cache_close(h);

    // Reopen (simulating server restart!)
    h = nvme_cache_open(&cfg);
    assert(h != nullptr);
    assert(nvme_cache_reserved_bytes(h) > empty_reservation);  // index reconstructed from disk
    uint32_t tot_blks = 0u;
    uint8_t has_kda[4] = {};
    uint32_t kda_blks = nvme_cache_probe_prefix(h, prompt.data(), uint32_t(prompt.size()), ns1, &tot_blks, has_kda, 4u);
    assert(tot_blks == 4u && kda_blks == 4u && has_kda[0] == 0u && has_kda[3] == 1u);

    // Namespace isolation check
    assert(nvme_cache_probe_prefix(h, prompt.data(), uint32_t(prompt.size()), ns2, &tot_blks, has_kda, 4u) == 0u);

    // Verify exact read back of block 3
    std::vector<uint8_t> r_kv(4096u, 0u), r_kda(8192u, 0u);
    size_t out_kv = 0u, out_kda = 0u;
    assert(nvme_cache_read_block(h, keys[3], prompt.data() + 3u * 256u, ns1,
                                 r_kv.data(), r_kv.size(), &out_kv,
                                 r_kda.data(), r_kda.size(), &out_kda) == 0);
    assert(out_kv == 4096u && out_kda == 8192u && r_kv[0] == 3u && r_kda[100] == 0xA5u);
    std::printf("[PASS] 4. Cross-restart restore & namespace isolation verified\n");

    // 5. Fingerprint isolation check
    NvmeCacheConfig cfg_fp2 = cfg;
    cfg_fp2.env_fingerprint = fp1 ^ 1ull;
    NvmeCacheHandle* h2 = nvme_cache_open(&cfg_fp2);
    assert(h2 != nullptr);
    assert(nvme_cache_probe_prefix(h2, prompt.data(), uint32_t(prompt.size()), ns1, &tot_blks, has_kda, 4u) == 0u);
    nvme_cache_close(h2);
    std::printf("[PASS] 5. StartupDigest fingerprint isolation verified\n");

    // 6. Bit-flip CRC32C corruption detection -> fail-closed miss + auto-cleanup!
    std::string corrupt_path = block_file_path(dir, fp1, keys[3]);
    int fd = ::open(corrupt_path.c_str(), O_RDWR);
    assert(fd >= 0);
    uint8_t b0 = 0u;
    assert(::pread(fd, &b0, 1, 1500) == 1);
    b0 ^= 0x01u;
    assert(::pwrite(fd, &b0, 1, 1500) == 1);
    ::close(fd);
    assert(nvme_cache_read_block(h, keys[3], prompt.data() + 3u * 256u, ns1,
                                 r_kv.data(), r_kv.size(), &out_kv,
                                 r_kda.data(), r_kda.size(), &out_kda) == -3);
    NvmeCacheStats st_corrupt{};
    nvme_cache_get_stats(h, &st_corrupt);
    assert(st_corrupt.corrupt_blocks == 1u);
    std::printf("[PASS] 6. CRC32C bit-flip corruption caught & purged cleanly\n");

    // 7. Leaf-first LRU eviction under tight disk budget
    nvme_cache_close(h);
    NvmeCacheConfig cfg_tight = cfg;
    cfg_tight.max_disk_bytes = 25000u;  // Fits ~4 small KV blocks (~5.2 KB each), must evict leaf before root!
    h = nvme_cache_open(&cfg_tight);
    assert(h != nullptr);
    nvme_cache_purge(h, 0ull);
    parent = {0ull, 0ull};
    for (uint32_t b = 0u; b < 6u; b++) {
        uint32_t blk[256];
        make_block(100u + b, blk);
        NvmeBlockKey k = nvme_cache_chain_key(parent, blk, fp1, ns1);
        assert(nvme_cache_spill_async(h, parent, k, blk, ns1, kv_payload.data(), kv_payload.size(), nullptr, 0u) == 0);
        nvme_cache_flush(h);
        parent = k;
    }
    NvmeCacheStats st_ev{};
    nvme_cache_get_stats(h, &st_ev);
    assert(st_ev.bytes_on_disk <= cfg_tight.max_disk_bytes);
    assert(st_ev.evictions >= 1u);
    // Block 0 (root) must still exist while leaves were evicted first!
    uint32_t blk0[256];
    make_block(100u, blk0);
    NvmeBlockKey k0 = nvme_cache_chain_key({0ull, 0ull}, blk0, fp1, ns1);
    assert(nvme_cache_read_block(h, k0, blk0, ns1, r_kv.data(), r_kv.size(), &out_kv, nullptr, 0u, &out_kda) == 0);
    std::printf("[PASS] 7. Leaf-first LRU eviction verified (bytes=%llu <= %llu, evictions=%llu)\n",
                static_cast<unsigned long long>(st_ev.bytes_on_disk),
                static_cast<unsigned long long>(cfg_tight.max_disk_bytes),
                static_cast<unsigned long long>(st_ev.evictions));
    nvme_cache_purge(h, 0ull);
    nvme_cache_close(h);

    // 8. Hardening Fix (a): Recursive mkdir_p_0700 for nested cache directories
    std::string nested_a = dir + "/nested";
    std::string nested_b = nested_a + "/deep/nvme_l2";
    NvmeCacheConfig cfg_nested = cfg;
    cfg_nested.cache_dir = nested_b.c_str();
    h = nvme_cache_open(&cfg_nested);
    assert(h != nullptr);
    assert(::stat(nested_a.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && (st.st_mode & 0777) == 0700);
    assert(::stat(nested_b.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && (st.st_mode & 0777) == 0700);
    char fp_sub[512];
    std::snprintf(fp_sub, sizeof(fp_sub), "%s/fp_%016llx", nested_b.c_str(), static_cast<unsigned long long>(fp1));
    assert(::stat(fp_sub, &st) == 0 && S_ISDIR(st.st_mode) && (st.st_mode & 0777) == 0700);
    std::printf("[PASS] 8. Recursive mkdir_p_0700 verified for nested cache dirs\n");

    // 9. Hardening Fix (b): CRC-verified KDA-skip when kda_buf == nullptr && kda_cap == 0 on non-tip blocks
    // Use >64 KiB KDA payload (150 KiB) so multi-chunk streaming scratch buffer is exercised!
    std::vector<uint8_t> big_kda(150u * 1024u, 0x3Cu);
    big_kda[123456] = 0xEEu;
    uint32_t skip_blk[256];
    make_block(200u, skip_blk);
    NvmeBlockKey k_skip = nvme_cache_chain_key({0ull, 0ull}, skip_blk, fp1, ns1);
    kv_payload[0] = 0x77u;
    assert(nvme_cache_spill_async(h, {0ull, 0ull}, k_skip, skip_blk, ns1,
                                  kv_payload.data(), kv_payload.size(),
                                  big_kda.data(), big_kda.size()) == 0);
    nvme_cache_flush(h);

    // 9a. Skipping KDA succeeds with *out_kda_bytes == 0 and valid KV payload
    std::fill(r_kv.begin(), r_kv.end(), 0u);
    out_kv = 0u;
    out_kda = 999u;
    assert(nvme_cache_read_block(h, k_skip, skip_blk, ns1,
                                 r_kv.data(), r_kv.size(), &out_kv,
                                 nullptr, 0u, &out_kda) == 0);
    assert(out_kv == kv_payload.size() && out_kda == 0u && r_kv[0] == 0x77u);

    // 9b. Undersized non-null kda_buf still returns -4 (not silently skipped!)
    uint8_t tiny_kda[16];
    assert(nvme_cache_read_block(h, k_skip, skip_blk, ns1,
                                 r_kv.data(), r_kv.size(), &out_kv,
                                 tiny_kda, sizeof(tiny_kda), &out_kda) == -4);

    // 9c. Flip 1 bit deep inside the KDA payload -> KDA-skip read MUST still detect CRC mismatch (-3)!
    std::string skip_path = block_file_path(nested_b, fp1, k_skip);
    fd = ::open(skip_path.c_str(), O_RDWR);
    assert(fd >= 0);
    const off_t kda_bit_off = 120000;
    assert(::pread(fd, &b0, 1, kda_bit_off) == 1);
    b0 ^= 0x80u;
    assert(::pwrite(fd, &b0, 1, kda_bit_off) == 1);
    ::close(fd);
    assert(nvme_cache_read_block(h, k_skip, skip_blk, ns1,
                                 r_kv.data(), r_kv.size(), &out_kv,
                                 nullptr, 0u, &out_kda) == -3);
    NvmeCacheStats st_skip{};
    nvme_cache_get_stats(h, &st_skip);
    assert(st_skip.corrupt_blocks == 1u);
    std::printf("[PASS] 9. CRC-verified KDA-skip (150 KiB multi-chunk + corruption detect) verified\n");
    nvme_cache_close(h);

    // 10. Sliding TTL (72h default), hard max age (30d default), and free-space guard
    std::string ttl_dir = dir + "/ttl_test";
    NvmeCacheConfig cfg_ttl{};
    cfg_ttl.cache_dir         = ttl_dir.c_str();
    cfg_ttl.env_fingerprint   = fp1;
    cfg_ttl.max_disk_bytes    = 64ull << 20;
    cfg_ttl.min_free_bytes    = 1ull << 20;
    cfg_ttl.ttl_seconds       = 60ull;   // 60s sliding TTL
    cfg_ttl.hard_max_age_secs = 300ull;  // 300s hard max age
    h = nvme_cache_open(&cfg_ttl);
    assert(h != nullptr);

    uint32_t ttl_blk[256];
    make_block(300u, ttl_blk);
    NvmeBlockKey k_ttl = nvme_cache_chain_key({0ull, 0ull}, ttl_blk, fp1, ns1);
    assert(nvme_cache_spill_async(h, {0ull, 0ull}, k_ttl, ttl_blk, ns1,
                                  kv_payload.data(), kv_payload.size(),
                                  kda_payload.data(), kda_payload.size()) == 0);
    nvme_cache_flush(h);
    nvme_cache_close(h);

    // Backdate mtime by 120s (> 60s TTL) -> reopen must expire and unlink it!
    std::string ttl_path = block_file_path(ttl_dir, fp1, k_ttl);
    const auto now_sec = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    struct timeval tv[2]{};
    tv[0].tv_sec = static_cast<long>(now_sec - 120);
    tv[1].tv_sec = static_cast<long>(now_sec - 120);
    assert(::utimes(ttl_path.c_str(), tv) == 0);

    h = nvme_cache_open(&cfg_ttl);
    assert(h != nullptr);
    NvmeCacheStats st_ttl{};
    nvme_cache_get_stats(h, &st_ttl);
    assert(st_ttl.blocks_on_disk == 0u);
    assert(::stat(ttl_path.c_str(), &st) != 0);
    nvme_cache_close(h);

    // Hard max age expiration (even when mtime / sliding TTL is fresh!)
    NvmeCacheConfig cfg_hard = cfg_ttl;
    cfg_hard.ttl_seconds       = 3600ull;  // 1h sliding TTL (not expired)
    cfg_hard.hard_max_age_secs = 1ull;     // 1s hard max age
    h = nvme_cache_open(&cfg_hard);
    assert(h != nullptr);
    assert(nvme_cache_spill_async(h, {0ull, 0ull}, k_ttl, ttl_blk, ns1,
                                  kv_payload.data(), kv_payload.size(), nullptr, 0u) == 0);
    nvme_cache_flush(h);
    nvme_cache_close(h);
    ::sleep(2);
    assert(::utimes(ttl_path.c_str(), nullptr) == 0);  // Refresh mtime so sliding TTL is fresh
    h = nvme_cache_open(&cfg_hard);
    assert(h != nullptr);
    NvmeCacheStats st_hard{};
    nvme_cache_get_stats(h, &st_hard);
    assert(st_hard.blocks_on_disk == 0u);
    assert(::stat(ttl_path.c_str(), &st) != 0);
    nvme_cache_close(h);

    // Free-space guard: require impossibly high min_free_bytes -> writes skipped cleanly
    NvmeCacheConfig cfg_space = cfg_ttl;
    cfg_space.min_free_bytes = (1ull << 60);  // 1 EiB > any local disk
    h = nvme_cache_open(&cfg_space);
    assert(h != nullptr);
    assert(nvme_cache_spill_async(h, {0ull, 0ull}, k_ttl, ttl_blk, ns1,
                                  kv_payload.data(), kv_payload.size(), nullptr, 0u) == 0);
    nvme_cache_flush(h);
    NvmeCacheStats st_sp{};
    nvme_cache_get_stats(h, &st_sp);
    assert(st_sp.writes_skipped_space == 1u && st_sp.blocks_on_disk == 0u);
    nvme_cache_close(h);
    std::printf("[PASS] 10. Sliding TTL, hard max age, & free-space guard verified\n");

    std::string rm_cmd = "rm -rf " + dir;
    int rm_rc = std::system(rm_cmd.c_str());
    (void)rm_rc;
    std::printf("ALL 10 NVME_CACHE_V8 UNIT TESTS PASSED!\n");
    return 0;
}
