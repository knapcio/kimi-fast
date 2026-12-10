#pragma once
// uu_bitmap.h — state of the bitmap form of the committed-key union (host + device, CUDA runtime only).
//
// The union of the rows' selected committed keys (uu_unique_keys: ascending distinct keys owner << 40 | gp << 8 |
// off, with its owner partition, uu_meta and every row's remap) is built by default with a per-row bitonic sort, a
// merge tree over the rows and a one-CTA dedup. The bitmap form marks every key in a bitmap over the KV pool's key
// space and compacts it with per-word popcount prefixes; the arrays it writes are byte-identical (src/uu_union.cuh).
//
// Key space. A key's page index is owner * page_span + local, local = the page's local physical index on its owner
// (sched_page_local_index). A sharded page has local = gp / world < repl_base; a replicated page has
// local = gp & ~REPL in [repl_base, local_pages) (KvPagePool::init). Within one owner both gp and local grow together
// and every replicated gp is above every sharded one, so ascending page index then offset is ascending key order,
// and the key is rebuilt from (owner, local, off) alone. page_span is local_pages rounded up to 64 pages, so a
// chunk of 256 bitmap words (64 pages) never spans two owners.
//
// Between two unions every bitmap word and every chunk counter is zero: the compaction clears the words it consumed
// and the remap clears the counters, so a union touches only what its keys set.
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// Compile-time switch, default 0: make EXTRA_CXXFLAGS=-DKIMI_UNION_BITMAP=1 builds the union with the bitmap. Same
// bytes, same collectives, so builds with and without it may share a cluster.
#ifndef KIMI_UNION_BITMAP
#define KIMI_UNION_BITMAP 0
#endif
// Debug cross-check (requires the switch): every union is also built the default way into separate arrays and
// compared on the device; "[ubm-check]" lines on stderr.
#ifndef KIMI_UNION_BITMAP_CHECK
#define KIMI_UNION_BITMAP_CHECK 0
#endif
static_assert((KIMI_UNION_BITMAP) == 0 || (KIMI_UNION_BITMAP) == 1, "KIMI_UNION_BITMAP must be 0 or 1");
static_assert((KIMI_UNION_BITMAP_CHECK) == 0 || (KIMI_UNION_BITMAP_CHECK) == 1, "KIMI_UNION_BITMAP_CHECK must be 0 or 1");
static_assert((KIMI_UNION_BITMAP_CHECK) == 0 || (KIMI_UNION_BITMAP) == 1, "KIMI_UNION_BITMAP_CHECK requires KIMI_UNION_BITMAP=1");

namespace kimi {
namespace ubm {

constexpr uint32_t kPageWords  = 4u;    // 256 offsets per page
constexpr uint32_t kChunkWords = 256u;  // one compaction CTA (one word per thread)
constexpr uint32_t kChunkPages = kChunkWords / kPageWords;
constexpr uint32_t kThreads    = 256u;
constexpr uint32_t kMaxOwners  = 8u;    // owner offset / count arrays (uu_owner_offs / uu_owner_cnts)

// Check build: device counters (unsigned long long for atomicAdd).
struct CheckCounters {
    unsigned long long unions;       // unions built both ways
    unsigned long long keys;         // union keys compared
    unsigned long long entries;      // remap entries compared
    unsigned long long mismatches;   // differing keys, meta / owner words, row counts or remap entries
    uint32_t           first_what;   // first mismatch: 0 none, 1 key, 2 meta / owner word, 3 row count, 4 remap entry
    uint32_t           first_index;  // its key index, word, row, or row * 2048 + entry
};

// Kernel view of the state (passed by value).
struct View {
    unsigned long long* bits;   // [n_words] marked keys, zero between unions
    unsigned long long* snap;   // [n_words] consumed words, read by the remap of the same union
    uint32_t* wbase;            // [n_words] union index of the first key of a consumed word
    uint32_t* chunk_cnt;        // [n_chunks] distinct keys per chunk, zero between unions
    uint32_t* bad;              // keys outside the key space (never expected; reported by the check build)
    uint32_t  page_span;        // pages per owner (multiple of kChunkPages)
    uint32_t  repl_base;        // first local index of a replicated page
    uint32_t  local_pages;      // local pages per owner
    uint32_t  owners;           // owners the state covers
};

enum class AllocResult { ready, unavailable, error };

struct State {
    void*          mem = nullptr;
    View           v{};
    uint32_t       n_words = 0u, n_chunks = 0u;
    CheckCounters* check = nullptr;
    // Check build: arrays of the default form (union keys, owner offsets / counts, meta, remap rows, row counts).
    uint64_t* ref_keys = nullptr;
    uint32_t* ref_offs = nullptr;
    uint32_t* ref_cnts = nullptr;
    uint32_t* ref_meta = nullptr;
    uint32_t* ref_remap = nullptr;
    uint32_t* ref_row_cnts = nullptr;

    static size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }
    static uint32_t span(uint32_t local_pages) { return (local_pages + kChunkPages - 1u) / kChunkPages * kChunkPages; }

    // Bytes for `owners` owners of `local_pages` pages. The check build adds the reference arrays: `union_keys`
    // keys, `rows` remap rows of `row_keys` entries.
    static size_t bytes(uint32_t owners, uint32_t local_pages, uint32_t rows, uint32_t row_keys, uint32_t union_keys) {
        const size_t words = size_t(owners) * span(local_pages) * kPageWords;
        size_t b = 2u * align256(words * 8u) + align256(words * 4u) + align256(words / kChunkWords * 4u) + 256u;
        if (KIMI_UNION_BITMAP_CHECK) {
            b += align256(sizeof(CheckCounters)) + align256(size_t(union_keys) * 8u) + 3u * 256u +
                 align256(size_t(rows) * row_keys * 4u) + align256(size_t(rows) * 4u);
        }
        return b;
    }

    bool ready(uint32_t world) const { return mem != nullptr && world >= 1u && world <= v.owners; }

    // Zeroed on `stream` and synchronized: the first union may run on any stream.
    AllocResult alloc(uint32_t owners, uint32_t local_pages, uint32_t repl_base, uint32_t rows, uint32_t row_keys,
                      uint32_t union_keys, cudaStream_t stream) {
        if (mem != nullptr) return AllocResult::ready;
        if (owners == 0u || owners > kMaxOwners || local_pages == 0u || repl_base > local_pages) {
            return AllocResult::unavailable;
        }
        const size_t total = bytes(owners, local_pages, rows, row_keys, union_keys);
        const cudaError_t err = cudaMalloc(&mem, total);
        if (err != cudaSuccess) {
            mem = nullptr;
            if (err != cudaErrorMemoryAllocation) return AllocResult::error;
            // A later eager launch checks this thread's last error.
            const cudaError_t pending = cudaGetLastError();
            return (pending == err || pending == cudaSuccess) ? AllocResult::unavailable : AllocResult::error;
        }
        if (cudaMemsetAsync(mem, 0, total, stream) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            release();
            return AllocResult::error;
        }
        n_words  = owners * span(local_pages) * kPageWords;
        n_chunks = n_words / kChunkWords;
        char* p = static_cast<char*>(mem);
        auto take = [&](size_t n) { void* r = p; p += align256(n); return r; };
        v.bits        = static_cast<unsigned long long*>(take(size_t(n_words) * 8u));
        v.snap        = static_cast<unsigned long long*>(take(size_t(n_words) * 8u));
        v.wbase       = static_cast<uint32_t*>(take(size_t(n_words) * 4u));
        v.chunk_cnt   = static_cast<uint32_t*>(take(size_t(n_chunks) * 4u));
        v.bad         = static_cast<uint32_t*>(take(256u));
        v.page_span   = span(local_pages);
        v.repl_base   = repl_base;
        v.local_pages = local_pages;
        v.owners      = owners;
        if (KIMI_UNION_BITMAP_CHECK) {
            check        = static_cast<CheckCounters*>(take(sizeof(CheckCounters)));
            ref_keys     = static_cast<uint64_t*>(take(size_t(union_keys) * 8u));
            ref_offs     = static_cast<uint32_t*>(take(256u));
            ref_cnts     = static_cast<uint32_t*>(take(256u));
            ref_meta     = static_cast<uint32_t*>(take(256u));
            ref_remap    = static_cast<uint32_t*>(take(size_t(rows) * row_keys * 4u));
            ref_row_cnts = static_cast<uint32_t*>(take(size_t(rows) * 4u));
        }
        return AllocResult::ready;
    }

    void release() {
        if (mem != nullptr) cudaFree(mem);
        *this = State{};
    }
};

}  // namespace ubm
}  // namespace kimi
