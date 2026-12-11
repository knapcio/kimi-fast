#pragma once
// kimi_nvme_cache.h — Model-Agnostic L2 NVMe Prefix-Tree Block Cache
//
// Design:
//   - Content-addressed 256-token chained block keys:
//       block_hash = H(parent_hash, tokens[256], env_fingerprint, namespace_hash)
//   - On-disk binary format (.kblk) with magic, header version, exact 256-token payload
//     for zero-collision verification, optional KDA+conv checkpoint blob, optional KV page blob,
//     and Castagnoli CRC32C over header + payload.
//   - Atomic writes (.tmp + rename) on a dedicated background writer thread
//     so decode/prefill steps never stall on NVMe I/O.
//   - Opt-in (disabled unless cache_dir is non-empty), enforces 0700 directory permissions
//     (recursive mkdir_p_0700 for nested paths), sliding TTL (default 72h), hard max age
//     (default 30d), per-Spark disk budget (default 200 GiB), min free space guard
//     (default 150 GiB via statvfs), and LRU leaf-first eviction.
#include "../include/kimi_prefix_images.h"
#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NvmeCacheConfig {
    const char* cache_dir;          // NULL or "" -> disabled (opt-in)
    uint64_t    env_fingerprint;    // Hash of StartupDigest (weights, engine ver, precision, world, rank, sharded)
    uint64_t    max_disk_bytes;     // Default: 200 GiB (0 -> default)
    uint64_t    min_free_bytes;     // Default: 150 GiB (0 -> default)
    uint64_t    ttl_seconds;        // Sliding TTL since last hit; default: 72h (0 -> default)
    uint64_t    hard_max_age_secs;  // Hard max age since creation; default: 30d (0 -> default)
    uint32_t    min_prompt_tokens;  // Minimum prompt length to spill; default: 2048 (0 -> default)
    uint32_t    max_pending_writes; // Bounded async write queue; default: 128 (0 -> default)
} NvmeCacheConfig;

typedef struct NvmeCacheStats {
    uint64_t blocks_on_disk;
    uint64_t bytes_on_disk;
    uint64_t hits;
    uint64_t misses;
    uint64_t corrupt_blocks;
    uint64_t writes_enqueued;
    uint64_t writes_completed;
    uint64_t writes_dropped_queue;
    uint64_t writes_skipped_space;
    uint64_t evictions;
} NvmeCacheStats;

typedef struct NvmeBlockKey {
    uint64_t lo;
    uint64_t hi;
} NvmeBlockKey;

typedef struct NvmeCacheHandle NvmeCacheHandle;

// Castagnoli CRC32C utility (exposed for testing & verification).
uint32_t nvme_cache_crc32c(const void* data, size_t len, uint32_t init_crc);

// Compute chained 128-bit content-addressed block key for a 256-token block.
// Pass parent_key = {0, 0} for block 0.
NvmeBlockKey nvme_cache_chain_key(
    NvmeBlockKey parent_key,
    const uint32_t* tokens_256,
    uint64_t env_fingerprint,
    uint64_t namespace_hash);

// Open / initialize L2 NVMe cache (creates cache_dir recursively with 0700 perms,
// scans existing index, starts writer thread).
// Returns NULL if cache_dir is NULL/empty or initialization fails.
NvmeCacheHandle* nvme_cache_open(const NvmeCacheConfig* cfg);

// Flush pending writes (bounded) and destroy handle.
void nvme_cache_close(NvmeCacheHandle* h);

// Probe longest intact prefix chain on local disk (stops at first missing/expired/corrupt block).
// Writes per-block metadata into out_has_kda[b] (1 if block b carries a KDA checkpoint, else 0)
// and returns the deepest block count (up to max_blocks) that ends on a valid KDA checkpoint
// (or 0 if no KDA checkpoint is present in the matched prefix).
// Also writes the full matched chain length (including trailing KV-only blocks) to *out_total_blocks if non-NULL.
uint32_t nvme_cache_probe_prefix(
    NvmeCacheHandle* h,
    const uint32_t* prompt_tokens,
    uint32_t prompt_len,
    uint64_t namespace_hash,
    uint32_t* out_total_blocks,
    uint8_t* out_has_kda,
    uint32_t max_out_blocks);

// Read a single verified block from disk (checks magic, env_fingerprint, namespace_hash, exact 256-token match,
// and CRC32C). Refreshes sliding TTL / LRU tick on hit.
// Pass kv_buf/kda_buf sized to expected capacities; actual byte counts written to *out_kv_bytes / *out_kda_bytes.
// Non-tip KDA-skip: if kda_buf == NULL && kda_cap == 0 on a block that carries a KDA payload, the KDA bytes
// are streamed through a scratch buffer to verify the full-file CRC32C without copying them out (*out_kda_bytes = 0).
// Returns 0 on success, non-zero on miss/corruption/buffer-too-small.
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
    size_t* out_kda_bytes);

// Enqueue an asynchronous block spill to NVMe (copies buffers into an owned write job; never blocks caller on disk I/O).
// Returns 0 if enqueued, 1 if skipped (already cached or queue full), <0 on error.
int nvme_cache_spill_async(
    NvmeCacheHandle* h,
    NvmeBlockKey parent_key,
    NvmeBlockKey key,
    const uint32_t* tokens_256,
    uint64_t namespace_hash,
    const void* kv_data,
    size_t kv_bytes,
    const void* kda_data,
    size_t kda_bytes);

// Host RAM retained by the cache index, queue and in-flight payloads.
uint64_t nvme_cache_reserved_bytes(const NvmeCacheHandle* h);

// Wait until all currently enqueued async writes have completed (for tests / clean shutdown).
void nvme_cache_flush(NvmeCacheHandle* h);

// Purge all blocks (namespace_hash == 0) or only blocks belonging to a specific namespace_hash.
uint64_t nvme_cache_purge(NvmeCacheHandle* h, uint64_t namespace_hash);

// Snapshot telemetry counters.
void nvme_cache_get_stats(NvmeCacheHandle* h, NvmeCacheStats* out_stats);

#ifdef __cplusplus
// Image-aware variants take absolute page offsets and identical metadata for probe, read and spill.
NvmeBlockKey nvme_cache_image_chain_key(NvmeBlockKey parent, const uint32_t* tokens,
    uint64_t env, uint64_t ns, const kimi::prefix::Images* images, uint32_t begin);
uint32_t nvme_cache_probe_image_prefix(NvmeCacheHandle* h, const uint32_t* tokens, uint32_t len,
    uint64_t ns, uint32_t* blocks, uint8_t* has_kda, uint32_t capacity, const kimi::prefix::Images* images);
}
#endif
