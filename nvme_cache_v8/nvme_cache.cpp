// nvme_cache.cpp — Model-Agnostic L2 NVMe Prefix-Tree Block Cache
#include "kimi_nvme_cache.h"
#include "../include/kimi_retained_memory.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <fcntl.h>
#include <memory_resource>
#include <mutex>
#include <new>
#include <string>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

static constexpr uint64_t KBLK_MAGIC      = 0x4B424C4B56383031ull;  // "KBLKV801"
static constexpr uint32_t KBLK_VERSION    = 1u;
static constexpr uint32_t KBLK_TOKENS     = 256u;
static constexpr uint64_t DEF_MAX_DISK    = 200ull << 30;           // 200 GiB
static constexpr uint64_t DEF_MIN_FREE    = 150ull << 30;           // 150 GiB
static constexpr uint64_t DEF_TTL_SECS    = 72ull * 3600ull;        // 72 hours
static constexpr uint64_t DEF_HARD_AGE    = 30ull * 86400ull;       // 30 days
static constexpr uint32_t DEF_MIN_PROMPT  = 2048u;
static constexpr uint32_t DEF_MAX_PENDING = 128u;

#pragma pack(push, 1)
struct KblkHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t flags;           // bit0: has_kda
    uint64_t env_fingerprint;
    uint64_t namespace_hash;
    uint64_t parent_lo;
    uint64_t parent_hi;
    uint64_t key_lo;
    uint64_t key_hi;
    uint64_t created_unix;
    uint64_t kv_bytes;
    uint64_t kda_bytes;
    uint32_t tokens[KBLK_TOKENS];
};
#pragma pack(pop)

static inline uint64_t now_unix() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
}

using kimi::prefix::mix64;

struct KeyHash {
    size_t operator()(const NvmeBlockKey& k) const noexcept {
        return static_cast<size_t>(mix64(k.lo ^ mix64(k.hi)));
    }
};

struct KeyEq {
    bool operator()(const NvmeBlockKey& a, const NvmeBlockKey& b) const noexcept {
        return a.lo == b.lo && a.hi == b.hi;
    }
};

static inline bool is_zero_key(const NvmeBlockKey& k) {
    return k.lo == 0ull && k.hi == 0ull;
}

static uint32_t g_crc32c_table[256];
static std::once_flag g_crc32c_once;

static void init_crc32c_table() {
    for (uint32_t i = 0u; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0x82F63B78u ^ (c >> 1u)) : (c >> 1u);
        }
        g_crc32c_table[i] = c;
    }
}

// Recursive mkdir -p enforcing 0700 on all newly created directories and on the target directory.
// Pre-existing ancestor system directories (e.g. /tmp, /var) are verified as directories without chmod.
static bool mkdir_p_0700(const std::string& raw_path) {
    if (raw_path.empty()) return false;
    std::string path = raw_path;
    while (path.size() > 1u && path.back() == '/') {
        path.pop_back();
    }

    // Create missing intermediate ancestors with 0700
    size_t pos = 1u;
    while ((pos = path.find('/', pos)) != std::string::npos) {
        std::string sub = path.substr(0u, pos);
        if (!sub.empty()) {
            if (::mkdir(sub.c_str(), 0700) == 0) {
                if (::chmod(sub.c_str(), 0700) != 0) return false;
            } else if (errno == EEXIST) {
                struct stat st{};
                if (::stat(sub.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
            } else {
                return false;
            }
        }
        pos++;
    }

    // Create final target directory and always enforce 0700
    if (::mkdir(path.c_str(), 0700) != 0) {
        if (errno != EEXIST) return false;
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
    }
    if (::chmod(path.c_str(), 0700) != 0) return false;
    return true;
}

static bool write_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t off = 0u;
    while (off < len) {
        ssize_t n = ::write(fd, p + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

static bool read_all(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t off = 0u;
    while (off < len) {
        ssize_t n = ::read(fd, p + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

struct BlockMeta {
    NvmeBlockKey key{};
    NvmeBlockKey parent{};
    uint64_t     namespace_hash = 0ull;
    uint64_t     file_bytes = 0ull;
    uint64_t     kv_bytes = 0ull;
    uint64_t     kda_bytes = 0ull;
    uint64_t     created_unix = 0ull;
    uint64_t     last_hit_unix = 0ull;
    uint64_t     lru_tick = 0ull;
    bool         has_kda = false;
};

struct WriteJob {
    NvmeBlockKey         parent{};
    NvmeBlockKey         key{};
    uint64_t             namespace_hash = 0ull;
    uint32_t             tokens[KBLK_TOKENS];
    std::pmr::vector<uint8_t> kv_data, kda_data;
    explicit WriteJob(kimi::RetainedMemory& memory) : kv_data(&memory), kda_data(&memory) {}
};

}  // namespace

struct NvmeCacheHandle {
    kimi::RetainedMemory memory;
    std::pmr::string base_dir{&memory};
    uint64_t    env_fingerprint = 0ull;
    uint64_t    max_disk_bytes = DEF_MAX_DISK;
    uint64_t    min_free_bytes = DEF_MIN_FREE;
    uint64_t    ttl_seconds = DEF_TTL_SECS;
    uint64_t    hard_max_age_secs = DEF_HARD_AGE;
    uint32_t    min_prompt_tokens = DEF_MIN_PROMPT;
    uint32_t    max_pending_writes = DEF_MAX_PENDING;

    mutable std::mutex mu;
    std::pmr::unordered_map<NvmeBlockKey, BlockMeta, KeyHash, KeyEq> index{&memory};
    using ChildSet = std::pmr::unordered_set<NvmeBlockKey, KeyHash, KeyEq>;
    std::pmr::unordered_map<NvmeBlockKey, ChildSet, KeyHash, KeyEq> children{&memory};
    uint64_t bytes_on_disk = 0ull;
    uint64_t lru_clock = 0ull;
    uint64_t tmp_seq = 0ull;

    // Telemetry
    uint64_t hits = 0ull;
    uint64_t misses = 0ull;
    uint64_t corrupt_blocks = 0ull;
    uint64_t writes_enqueued = 0ull;
    uint64_t writes_completed = 0ull;
    uint64_t writes_dropped_queue = 0ull;
    uint64_t writes_skipped_space = 0ull;
    uint64_t evictions = 0ull;

    // Async writer thread
    std::mutex              q_mu;
    std::condition_variable q_cv;
    std::condition_variable q_idle_cv;
    std::pmr::deque<WriteJob> queue{&memory};
    bool                    stop_worker = false;
    bool                    worker_busy = false;
    std::thread             worker;

    std::string shard_dir(NvmeBlockKey k) const {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%02x", static_cast<unsigned>(k.lo & 0xFFu));
        return std::string(base_dir) + "/" + buf;
    }

    std::string block_path(NvmeBlockKey k) const {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%02x/%016llx_%016llx.kblk",
                      static_cast<unsigned>(k.lo & 0xFFu),
                      static_cast<unsigned long long>(k.lo),
                      static_cast<unsigned long long>(k.hi));
        return std::string(base_dir) + "/" + buf;
    }

    bool is_expired(const BlockMeta& m, uint64_t now_s) const {
        if (ttl_seconds > 0ull && now_s > m.last_hit_unix && (now_s - m.last_hit_unix) > ttl_seconds) {
            return true;
        }
        if (hard_max_age_secs > 0ull && now_s > m.created_unix && (now_s - m.created_unix) > hard_max_age_secs) {
            return true;
        }
        return false;
    }

    uint64_t free_disk_bytes() const {
        struct statvfs st{};
        if (statvfs(base_dir.c_str(), &st) != 0) return 0ull;
        return static_cast<uint64_t>(st.f_bavail) * static_cast<uint64_t>(st.f_frsize);
    }

    // Must be called with `mu` held!
    void index_insert_locked(const BlockMeta& m) {
        auto it = index.find(m.key);
        if (it != index.end()) {
            bytes_on_disk = (bytes_on_disk >= it->second.file_bytes)
                                ? (bytes_on_disk - it->second.file_bytes) : 0ull;
            if (!is_zero_key(it->second.parent)) {
                auto cit = children.find(it->second.parent);
                if (cit != children.end()) {
                    cit->second.erase(m.key);
                    if (cit->second.empty()) children.erase(cit);
                }
            }
        }
        index[m.key] = m;
        bytes_on_disk += m.file_bytes;
        if (!is_zero_key(m.parent)) {
            children[m.parent].insert(m.key);
        }
    }

    // Must be called with `mu` held!
    void index_remove_locked(NvmeBlockKey k, bool unlink_file) {
        auto it = index.find(k);
        if (it != index.end()) {
            bytes_on_disk = (bytes_on_disk >= it->second.file_bytes)
                                ? (bytes_on_disk - it->second.file_bytes) : 0ull;
            if (!is_zero_key(it->second.parent)) {
                auto cit = children.find(it->second.parent);
                if (cit != children.end()) {
                    cit->second.erase(k);
                    if (cit->second.empty()) children.erase(cit);
                }
            }
            index.erase(it);
        }
        if (unlink_file) {
            ::unlink(block_path(k).c_str());
        }
    }

    // Leaf-first LRU eviction (tip -> root) until bytes_on_disk + incoming <= max_disk_bytes.
    // Must be called with `mu` held!
    void evict_for_budget_locked(uint64_t incoming_bytes, uint64_t now_s) {
        // 1) First drop expired leaves
        bool progress = true;
        while (progress) {
            progress = false;
            std::vector<NvmeBlockKey> to_drop;
            for (const auto& kv : index) {
                if (is_expired(kv.second, now_s) && children.find(kv.first) == children.end()) {
                    to_drop.push_back(kv.first);
                }
            }
            for (const auto& k : to_drop) {
                index_remove_locked(k, true);
                evictions++;
                progress = true;
            }
        }

        // 2) Evict oldest leaf (LRU tip -> root) until budget satisfied
        while (bytes_on_disk + incoming_bytes > max_disk_bytes && !index.empty()) {
            bool found = false;
            NvmeBlockKey victim{};
            uint64_t best_tick = UINT64_MAX;
            uint64_t best_time = UINT64_MAX;
            for (const auto& kv : index) {
                if (children.find(kv.first) != children.end()) continue;  // Only evict leaves!
                if (!found || kv.second.lru_tick < best_tick ||
                    (kv.second.lru_tick == best_tick && kv.second.last_hit_unix < best_time)) {
                    found = true;
                    victim = kv.first;
                    best_tick = kv.second.lru_tick;
                    best_time = kv.second.last_hit_unix;
                }
            }
            if (!found) {
                // Fallback if cycle somehow existed: pick globally oldest
                for (const auto& kv : index) {
                    if (!found || kv.second.lru_tick < best_tick) {
                        found = true;
                        victim = kv.first;
                        best_tick = kv.second.lru_tick;
                    }
                }
            }
            if (!found) break;
            index_remove_locked(victim, true);
            evictions++;
        }
    }

    void scan_existing_files() {
        const uint64_t now_s = now_unix();
        for (uint32_t sh = 0u; sh < 256u; sh++) {
            char sub[8];
            std::snprintf(sub, sizeof(sub), "%02x", sh);
            std::string dir_path = std::string(base_dir) + "/" + sub;
            DIR* d = ::opendir(dir_path.c_str());
            if (!d) continue;
            struct dirent* ent = nullptr;
            while ((ent = ::readdir(d)) != nullptr) {
                std::string name(ent->d_name);
                if (name == "." || name == "..") continue;
                std::string full = dir_path + "/" + name;
                // Clean up stale temp files left by a crash
                if (name.find(".tmp.") != std::string::npos) {
                    ::unlink(full.c_str());
                    continue;
                }
                if (name.size() < 5u || name.compare(name.size() - 5u, 5u, ".kblk") != 0) {
                    continue;
                }
                struct stat st{};
                if (::stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
                int fd = ::open(full.c_str(), O_RDONLY);
                if (fd < 0) continue;
                KblkHeader hdr{};
                bool ok = read_all(fd, &hdr, sizeof(hdr));
                ::close(fd);
                uint64_t expected_sz = sizeof(KblkHeader) + hdr.kv_bytes + hdr.kda_bytes + sizeof(uint32_t);
                if (!ok || hdr.magic != KBLK_MAGIC || hdr.version != KBLK_VERSION ||
                    static_cast<uint64_t>(st.st_size) != expected_sz) {
                    ::unlink(full.c_str());
                    continue;
                }
                if (hdr.env_fingerprint != env_fingerprint) {
                    // Belongs to another model/precision/rank fingerprint; leave untouched or ignore
                    continue;
                }
                BlockMeta m{};
                m.key            = {hdr.key_lo, hdr.key_hi};
                m.parent         = {hdr.parent_lo, hdr.parent_hi};
                m.namespace_hash = hdr.namespace_hash;
                m.file_bytes     = expected_sz;
                m.kv_bytes       = hdr.kv_bytes;
                m.kda_bytes      = hdr.kda_bytes;
                m.created_unix   = hdr.created_unix;
                m.last_hit_unix  = static_cast<uint64_t>(st.st_mtime);
                m.lru_tick       = ++lru_clock;
                m.has_kda        = ((hdr.flags & 1u) != 0u) && (hdr.kda_bytes > 0ull);
                if (is_expired(m, now_s)) {
                    ::unlink(full.c_str());
                    continue;
                }
                index_insert_locked(m);
            }
            ::closedir(d);
        }
        evict_for_budget_locked(0ull, now_s);
    }

    void process_write_job(const WriteJob& job) {
        const uint64_t file_bytes = sizeof(KblkHeader) + job.kv_data.size() + job.kda_data.size() + sizeof(uint32_t);
        const uint64_t now_s = now_unix();

        {
            std::lock_guard<std::mutex> lk(mu);
            // Skip if already present with KDA (or identical coverage)
            auto it = index.find(job.key);
            if (it != index.end() && (it->second.has_kda || job.kda_data.empty())) {
                return;
            }
            evict_for_budget_locked(file_bytes, now_s);
            if (file_bytes > max_disk_bytes) {
                writes_skipped_space++;
                return;
            }
            uint64_t avail = free_disk_bytes();
            if (avail < min_free_bytes + file_bytes) {
                writes_skipped_space++;
                return;
            }
        }

        std::string sdir = shard_dir(job.key);
        if (!mkdir_p_0700(sdir)) return;

        uint64_t seq = 0ull;
        {
            std::lock_guard<std::mutex> lk(mu);
            seq = ++tmp_seq;
        }
        std::string final_path = block_path(job.key);
        char tmp_buf[128];
        std::snprintf(tmp_buf, sizeof(tmp_buf), ".tmp.%d.%llu",
                      static_cast<int>(::getpid()), static_cast<unsigned long long>(seq));
        std::string tmp_path = final_path + tmp_buf;

        KblkHeader hdr{};
        hdr.magic           = KBLK_MAGIC;
        hdr.version         = KBLK_VERSION;
        hdr.flags           = job.kda_data.empty() ? 0u : 1u;
        hdr.env_fingerprint = env_fingerprint;
        hdr.namespace_hash  = job.namespace_hash;
        hdr.parent_lo       = job.parent.lo;
        hdr.parent_hi       = job.parent.hi;
        hdr.key_lo          = job.key.lo;
        hdr.key_hi          = job.key.hi;
        hdr.created_unix    = now_s;
        hdr.kv_bytes        = job.kv_data.size();
        hdr.kda_bytes       = job.kda_data.size();
        std::memcpy(hdr.tokens, job.tokens, sizeof(hdr.tokens));

        uint32_t crc = nvme_cache_crc32c(&hdr, sizeof(hdr), 0u);
        if (!job.kv_data.empty()) {
            crc = nvme_cache_crc32c(job.kv_data.data(), job.kv_data.size(), crc);
        }
        if (!job.kda_data.empty()) {
            crc = nvme_cache_crc32c(job.kda_data.data(), job.kda_data.size(), crc);
        }

        int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) return;

        bool ok = write_all(fd, &hdr, sizeof(hdr));
        if (ok && !job.kv_data.empty()) ok = write_all(fd, job.kv_data.data(), job.kv_data.size());
        if (ok && !job.kda_data.empty()) ok = write_all(fd, job.kda_data.data(), job.kda_data.size());
        if (ok) ok = write_all(fd, &crc, sizeof(crc));
        if (::close(fd) != 0) ok = false;

        if (!ok || ::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            return;
        }

        std::lock_guard<std::mutex> lk(mu);
        BlockMeta m{};
        m.key            = job.key;
        m.parent         = job.parent;
        m.namespace_hash = job.namespace_hash;
        m.file_bytes     = file_bytes;
        m.kv_bytes       = job.kv_data.size();
        m.kda_bytes      = job.kda_data.size();
        m.created_unix   = now_s;
        m.last_hit_unix  = now_s;
        m.lru_tick       = ++lru_clock;
        m.has_kda        = !job.kda_data.empty();
        index_insert_locked(m);
        writes_completed++;
    }

    void worker_loop() {
        while (true) {
            WriteJob job(memory);
            {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait(lk, [&]() { return stop_worker || !queue.empty(); });
                if (stop_worker && queue.empty()) {
                    worker_busy = false;
                    q_idle_cv.notify_all();
                    return;
                }
                job = std::move(queue.front());
                queue.pop_front();
                worker_busy = true;
            }
            process_write_job(job);
            {
                std::lock_guard<std::mutex> lk(q_mu);
                worker_busy = false;
                if (queue.empty()) q_idle_cv.notify_all();
            }
        }
    }
};

extern "C" {

uint32_t nvme_cache_crc32c(const void* data, size_t len, uint32_t init_crc) {
    std::call_once(g_crc32c_once, init_crc32c_table);
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t crc = ~init_crc;
    for (size_t i = 0u; i < len; i++) {
        crc = g_crc32c_table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8u);
    }
    return ~crc;
}

NvmeBlockKey nvme_cache_chain_key(
    NvmeBlockKey parent_key,
    const uint32_t* tokens_256,
    uint64_t env_fingerprint,
    uint64_t namespace_hash)
{
    return nvme_cache_image_chain_key(parent_key, tokens_256, env_fingerprint, namespace_hash, nullptr, 0);
}

NvmeBlockKey nvme_cache_image_chain_key(NvmeBlockKey parent_key, const uint32_t* tokens_256,
    uint64_t env_fingerprint, uint64_t namespace_hash, const kimi::prefix::Images* images, uint32_t begin) {
    uint64_t h0 = mix64(0x243F6A8885A308D3ull ^ parent_key.lo ^ env_fingerprint);
    uint64_t h1 = mix64(0x13198A2E03707344ull ^ parent_key.hi ^ namespace_hash);
    if (tokens_256) {
        kimi::prefix::mix_page(tokens_256, begin, KBLK_TOKENS, {images, begin, begin + KBLK_TOKENS}, h0, h1);
    }
    // Never return all-zero key (reserved for root sentinel)
    if (h0 == 0ull && h1 == 0ull) h0 = 1ull;
    return NvmeBlockKey{h0, h1};
}

NvmeCacheHandle* nvme_cache_open(const NvmeCacheConfig* cfg) {
    if (!cfg || !cfg->cache_dir || cfg->cache_dir[0] == '\0') return nullptr;
    std::string root(cfg->cache_dir);
    if (!mkdir_p_0700(root)) return nullptr;

    char fp_hex[24];
    std::snprintf(fp_hex, sizeof(fp_hex), "fp_%016llx",
                  static_cast<unsigned long long>(cfg->env_fingerprint));
    std::string fp_dir = root + "/" + fp_hex;
    if (!mkdir_p_0700(fp_dir)) return nullptr;

    auto* h = new (std::nothrow) NvmeCacheHandle();
    if (!h) return nullptr;
    h->base_dir           = fp_dir;
    h->env_fingerprint    = cfg->env_fingerprint;
    h->max_disk_bytes     = (cfg->max_disk_bytes > 0ull) ? cfg->max_disk_bytes : DEF_MAX_DISK;
    h->min_free_bytes     = (cfg->min_free_bytes > 0ull) ? cfg->min_free_bytes : DEF_MIN_FREE;
    h->ttl_seconds        = (cfg->ttl_seconds > 0ull) ? cfg->ttl_seconds : DEF_TTL_SECS;
    h->hard_max_age_secs  = (cfg->hard_max_age_secs > 0ull) ? cfg->hard_max_age_secs : DEF_HARD_AGE;
    h->min_prompt_tokens  = (cfg->min_prompt_tokens > 0u) ? cfg->min_prompt_tokens : DEF_MIN_PROMPT;
    h->max_pending_writes = (cfg->max_pending_writes > 0u) ? cfg->max_pending_writes : DEF_MAX_PENDING;

    {
        std::lock_guard<std::mutex> lk(h->mu);
        h->scan_existing_files();
    }
    h->worker = std::thread([h]() { h->worker_loop(); });
    return h;
}

void nvme_cache_close(NvmeCacheHandle* h) {
    if (!h) return;
    {
        std::lock_guard<std::mutex> lk(h->q_mu);
        h->stop_worker = true;
    }
    h->q_cv.notify_all();
    if (h->worker.joinable()) h->worker.join();
    delete h;
}

uint32_t nvme_cache_probe_prefix(
    NvmeCacheHandle* h,
    const uint32_t* prompt_tokens,
    uint32_t prompt_len,
    uint64_t namespace_hash,
    uint32_t* out_total_blocks,
    uint8_t* out_has_kda,
    uint32_t max_out_blocks)
{
    return nvme_cache_probe_image_prefix(h, prompt_tokens, prompt_len, namespace_hash, out_total_blocks,
                                         out_has_kda, max_out_blocks, nullptr);
}

uint32_t nvme_cache_probe_image_prefix(NvmeCacheHandle* h, const uint32_t* prompt_tokens, uint32_t prompt_len,
    uint64_t namespace_hash, uint32_t* out_total_blocks, uint8_t* out_has_kda, uint32_t max_out_blocks,
    const kimi::prefix::Images* images) {
    if (out_total_blocks) *out_total_blocks = 0u;
    if (!h || !prompt_tokens || prompt_len <= KBLK_TOKENS) return 0u;

    const uint32_t max_blocks = (prompt_len - 1u) / KBLK_TOKENS;
    const uint64_t now_s = now_unix();
    NvmeBlockKey cur_parent{0ull, 0ull};
    uint32_t matched = 0u;
    uint32_t deepest_kda_blocks = 0u;

    std::lock_guard<std::mutex> lk(h->mu);
    for (uint32_t b = 0u; b < max_blocks; b++) {
        const uint32_t begin = b * KBLK_TOKENS;
        NvmeBlockKey k = nvme_cache_image_chain_key(cur_parent, prompt_tokens + begin, h->env_fingerprint,
                                                    namespace_hash, images, begin);
        auto it = h->index.find(k);
        if (it == h->index.end()) break;
        if (it->second.namespace_hash != namespace_hash || h->is_expired(it->second, now_s)) break;
        matched = b + 1u;
        const bool resumable = it->second.has_kda && kimi::prefix::valid_boundary(images, begin + KBLK_TOKENS);
        if (out_has_kda && b < max_out_blocks) {
            out_has_kda[b] = resumable;
        }
        if (resumable) {
            deepest_kda_blocks = b + 1u;
        }
        cur_parent = k;
    }
    if (out_total_blocks) *out_total_blocks = matched;
    return deepest_kda_blocks;
}

static int read_block_unchecked(
    NvmeCacheHandle* h,
    NvmeBlockKey key,
    const uint32_t* expected_tokens_256,
    uint64_t namespace_hash,
    void* kv_buf,
    size_t kv_cap,
    size_t* out_kv_bytes,
    void* kda_buf,
    size_t kda_cap,
    size_t* out_kda_bytes)
{
    if (out_kv_bytes) *out_kv_bytes = 0u;
    if (out_kda_bytes) *out_kda_bytes = 0u;
    if (!h || !expected_tokens_256) return -1;

    std::string path;
    {
        std::lock_guard<std::mutex> lk(h->mu);
        auto it = h->index.find(key);
        if (it == h->index.end() || it->second.namespace_hash != namespace_hash ||
            h->is_expired(it->second, now_unix())) {
            h->misses++;
            return -2;
        }
        path = h->block_path(key);
    }

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::lock_guard<std::mutex> lk(h->mu);
        h->index_remove_locked(key, false);
        h->misses++;
        return -2;
    }

    KblkHeader hdr{};
    bool ok = read_all(fd, &hdr, sizeof(hdr));
    if (!ok || hdr.magic != KBLK_MAGIC || hdr.version != KBLK_VERSION ||
        hdr.env_fingerprint != h->env_fingerprint || hdr.namespace_hash != namespace_hash ||
        hdr.key_lo != key.lo || hdr.key_hi != key.hi ||
        std::memcmp(hdr.tokens, expected_tokens_256, sizeof(hdr.tokens)) != 0) {
        ::close(fd);
        std::lock_guard<std::mutex> lk(h->mu);
        h->index_remove_locked(key, true);
        h->corrupt_blocks++;
        h->misses++;
        return -3;
    }

    // Allow CRC-verified KDA skip on non-tip blocks when caller explicitly passes kda_buf == nullptr && kda_cap == 0.
    const bool skip_kda = (hdr.kda_bytes > 0ull && kda_buf == nullptr && kda_cap == 0u);
    if (hdr.kv_bytes > kv_cap || (!skip_kda && hdr.kda_bytes > kda_cap)) {
        ::close(fd);
        return -4;
    }
    if ((hdr.kv_bytes > 0ull && !kv_buf) || (!skip_kda && hdr.kda_bytes > 0ull && !kda_buf)) {
        ::close(fd);
        return -4;
    }

    uint32_t calc_crc = nvme_cache_crc32c(&hdr, sizeof(hdr), 0u);
    if (hdr.kv_bytes > 0ull) {
        ok = read_all(fd, kv_buf, static_cast<size_t>(hdr.kv_bytes));
        if (ok) calc_crc = nvme_cache_crc32c(kv_buf, static_cast<size_t>(hdr.kv_bytes), calc_crc);
    }
    if (ok && hdr.kda_bytes > 0ull) {
        if (skip_kda) {
            uint8_t scratch[65536];
            uint64_t rem = hdr.kda_bytes;
            while (ok && rem > 0ull) {
                const size_t chunk = (rem > sizeof(scratch))
                                         ? sizeof(scratch)
                                         : static_cast<size_t>(rem);
                ok = read_all(fd, scratch, chunk);
                if (ok) calc_crc = nvme_cache_crc32c(scratch, chunk, calc_crc);
                rem -= chunk;
            }
        } else {
            ok = read_all(fd, kda_buf, static_cast<size_t>(hdr.kda_bytes));
            if (ok) calc_crc = nvme_cache_crc32c(kda_buf, static_cast<size_t>(hdr.kda_bytes), calc_crc);
        }
    }
    uint32_t stored_crc = 0u;
    if (ok) ok = read_all(fd, &stored_crc, sizeof(stored_crc));
    ::close(fd);

    if (!ok || calc_crc != stored_crc) {
        std::lock_guard<std::mutex> lk(h->mu);
        h->index_remove_locked(key, true);
        h->corrupt_blocks++;
        h->misses++;
        return -3;
    }

    // Sliding TTL refresh (touch mtime + update LRU)
    ::utimes(path.c_str(), nullptr);
    const uint64_t now_s = now_unix();
    {
        std::lock_guard<std::mutex> lk(h->mu);
        auto it = h->index.find(key);
        if (it != h->index.end()) {
            it->second.last_hit_unix = now_s;
            it->second.lru_tick = ++h->lru_clock;
        }
        h->hits++;
    }
    if (out_kv_bytes) *out_kv_bytes = static_cast<size_t>(hdr.kv_bytes);
    if (out_kda_bytes) *out_kda_bytes = skip_kda ? 0u : static_cast<size_t>(hdr.kda_bytes);
    return 0;
}

// The block path and index bookkeeping allocate; a failed allocation is a read failure, so a
// caller inside a cross-rank restore vote reports it through the vote instead of unwinding past it.
int nvme_cache_read_block(
    NvmeCacheHandle* h,
    NvmeBlockKey key,
    const uint32_t* expected_tokens_256,
    uint64_t namespace_hash,
    void* kv_buf,
    size_t kv_cap,
    size_t* out_kv_bytes,
    void* kda_buf,
    size_t kda_cap,
    size_t* out_kda_bytes)
{
    try {
        return read_block_unchecked(h, key, expected_tokens_256, namespace_hash,
                                    kv_buf, kv_cap, out_kv_bytes, kda_buf, kda_cap, out_kda_bytes);
    } catch (const std::bad_alloc&) {
        if (out_kv_bytes) *out_kv_bytes = 0u;
        if (out_kda_bytes) *out_kda_bytes = 0u;
        return -1;
    }
}

int nvme_cache_spill_async(
    NvmeCacheHandle* h,
    NvmeBlockKey parent_key,
    NvmeBlockKey key,
    const uint32_t* tokens_256,
    uint64_t namespace_hash,
    const void* kv_data,
    size_t kv_bytes,
    const void* kda_data,
    size_t kda_bytes)
{
    if (!h || !tokens_256 || (kv_bytes > 0u && !kv_data) || (kda_bytes > 0u && !kda_data)) {
        return -1;
    }
    {
        std::lock_guard<std::mutex> lk(h->mu);
        auto it = h->index.find(key);
        if (it != h->index.end() && (it->second.has_kda || kda_bytes == 0u)) {
            return 1;  // Already cached
        }
    }
    WriteJob job(h->memory);
    job.parent         = parent_key;
    job.key            = key;
    job.namespace_hash = namespace_hash;
    std::memcpy(job.tokens, tokens_256, sizeof(job.tokens));
    if (kv_bytes > 0u) {
        job.kv_data.resize(kv_bytes);
        std::memcpy(job.kv_data.data(), kv_data, kv_bytes);
    }
    if (kda_bytes > 0u) {
        job.kda_data.resize(kda_bytes);
        std::memcpy(job.kda_data.data(), kda_data, kda_bytes);
    }

    {
        std::lock_guard<std::mutex> lk(h->q_mu);
        if (h->stop_worker || h->queue.size() >= h->max_pending_writes) {
            std::lock_guard<std::mutex> mlk(h->mu);
            h->writes_dropped_queue++;
            return 1;
        }
        h->queue.push_back(std::move(job));
        {
            std::lock_guard<std::mutex> mlk(h->mu);
            h->writes_enqueued++;
        }
    }
    h->q_cv.notify_one();
    return 0;
}

uint64_t nvme_cache_reserved_bytes(const NvmeCacheHandle* h) {
    return h ? sizeof(*h) + h->memory.bytes() : 0;
}

void nvme_cache_flush(NvmeCacheHandle* h) {
    if (!h) return;
    std::unique_lock<std::mutex> lk(h->q_mu);
    h->q_idle_cv.wait(lk, [&]() { return h->queue.empty() && !h->worker_busy; });
}

uint64_t nvme_cache_purge(NvmeCacheHandle* h, uint64_t namespace_hash) {
    if (!h) return 0ull;
    nvme_cache_flush(h);
    std::lock_guard<std::mutex> lk(h->mu);
    std::vector<NvmeBlockKey> keys;
    keys.reserve(h->index.size());
    for (const auto& kv : h->index) {
        if (namespace_hash == 0ull || kv.second.namespace_hash == namespace_hash) {
            keys.push_back(kv.first);
        }
    }
    for (const auto& k : keys) {
        h->index_remove_locked(k, true);
    }
    return static_cast<uint64_t>(keys.size());
}

void nvme_cache_get_stats(NvmeCacheHandle* h, NvmeCacheStats* out_stats) {
    if (!out_stats) return;
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!h) return;
    std::lock_guard<std::mutex> lk(h->mu);
    out_stats->blocks_on_disk       = h->index.size();
    out_stats->bytes_on_disk        = h->bytes_on_disk;
    out_stats->hits                 = h->hits;
    out_stats->misses               = h->misses;
    out_stats->corrupt_blocks       = h->corrupt_blocks;
    out_stats->writes_enqueued      = h->writes_enqueued;
    out_stats->writes_completed     = h->writes_completed;
    out_stats->writes_dropped_queue = h->writes_dropped_queue;
    out_stats->writes_skipped_space = h->writes_skipped_space;
    out_stats->evictions            = h->evictions;
}

}  // extern "C"
