// sched_internal.h — Internal C++17 ownership structures for sched_v7
#pragma once

#include "sched_v7.h"
#include "../include/kimi_retained_memory.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kimi::sched {

// ============================================================================
// Exact Prefix-Tree Cache Node (256-token block aligned, zero hash-collision!)
// ============================================================================
struct PrefixBlockKey {
    uint64_t parent_node_id;
    uint64_t hash_lo;
    uint64_t hash_hi;
    uint64_t model_precision_id;

    bool operator==(const PrefixBlockKey& o) const {
        return parent_node_id == o.parent_node_id &&
               hash_lo == o.hash_lo &&
               hash_hi == o.hash_hi &&
               model_precision_id == o.model_precision_id;
    }
};

struct PrefixBlockKeyHash {
    size_t operator()(const PrefixBlockKey& k) const {
        uint64_t h = k.parent_node_id ^ (k.hash_lo * 0x9E3779B97F4A7C15ull);
        h ^= (k.hash_hi * 0xBF58476D1CE4E5B9ull) ^ (k.model_precision_id * 0x94D049BB133111EBull);
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

using PrefixLinks = std::vector<uint64_t>;

struct PrefixNode {
    std::shared_ptr<const kimi::prefix::Images> images;
    uint64_t node_id = 0;
    uint64_t parent_id = 0;
    PrefixBlockKey key{};
    uint32_t tokens[SCHED_PAGE_TOKENS] = {};
    uint32_t kv_phys_page = SCHED_INVALID_SLOT;
    uint32_t kda_ckpt_slot = SCHED_INVALID_SLOT;
#if KIMI_PARTIAL_TIP_CACHE
    bool tip_derived = false;  // This execution resumed inside a KV page. RAM-only lineage.
    uint8_t ready_tip_pins = 0;  // Scratch refreshed before each owner-capacity or eviction scan.
    bool unfenced_tip_below = false;
#endif
    uint32_t pin_count = 0;      // Live sequences holding this block or descendants
    uint64_t lru_tick = 0;
    uint64_t last_use_epoch = 0; // Highest GPU epoch that may still read kv_phys_page / kda_ckpt_slot
    uint32_t scan_idx = 0;       // Position in PrefixTreeCache::reclaim_scan.order while that scan is valid
    PrefixLinks children;
};

// Per-reclaim view of the radix tree (prefix_cache.cpp scan_tree). The topology (order, depth, parent_idx) is kept
// between reclaims: an added node is appended, an evicted node clears `valid`.
struct KdaReclaimScan {
    bool                     valid = false;
    std::vector<uint64_t>    roots;
    std::vector<PrefixNode*> order;            // parents before children
    std::vector<uint32_t>    depth;
    std::vector<uint32_t>    parent_idx;
    std::vector<uint32_t>    prev_ckpt_depth;  // depth of the deepest checkpointed proper ancestor (0 = none)
    std::vector<uint32_t>    ckpt_anc;         // its index in `order`
    std::vector<uint32_t>    next_ckpt;        // depth of the first checkpoint below (forks: the farthest one)
    std::vector<uint32_t>    below;            // number of checkpoints below
    std::vector<uint8_t>     branch;           // branch checkpoint marks
    uint32_t                 fork_ckpt = SCHED_INVALID_SLOT;  // branch checkpoint of the fork being registered

    // A tree holds at most one node per KV page, so reserving that many keeps every later scan allocation-free.
    void reserve(size_t n) {
        roots.reserve(n);
        order.reserve(n);
        depth.reserve(n);
        parent_idx.reserve(n);
        prev_ckpt_depth.reserve(n);
        ckpt_anc.reserve(n);
        next_ckpt.reserve(n);
        below.reserve(n);
        branch.reserve(n);
    }
};

#if KIMI_PARTIAL_TIP_CACHE
struct PartialTip {
    std::shared_ptr<const kimi::prefix::Images> images;
    uint64_t parent = 0;
    uint64_t ready_epoch = 0;
    uint64_t tick = 0;
    uint32_t blocks = 0;
    uint32_t length = 0;  // zero marks an empty entry
    uint32_t tokens[SCHED_PAGE_TOKENS - 1u]{};
    uint32_t page = SCHED_INVALID_SLOT;
    uint32_t slot = SCHED_INVALID_SLOT;
};
#endif

// Mutable view of one radix node during an admission quote, indexed by physical KV page.
struct QuoteNode {
    uint32_t children;       // SCHED_INVALID_SLOT once evicted
    uint32_t pins;
    uint32_t publish_at;     // first logical page allocated after this block can be published
    uint32_t alias_refs = 0; // only used for private pages, never a radix node
};

struct PrefixTreeCache {
#if KIMI_PARTIAL_TIP_CACHE
    PartialTip tips[4]{};
    bool has_tip_pin_marks = false;
#endif
    // Admission scratch, sized at initialization for a full radix tree.
    std::vector<QuoteNode> quote_nodes;
    std::vector<uint32_t> quote_free;
    std::vector<std::pair<const PrefixNode*, uint32_t>> quote_paths;
    uint64_t next_node_id = 1;
    uint64_t tick = 0;
    uint64_t last_thinned_node_id = 0;
    uint64_t total_thinned_kda_ckpts = 0;
    std::unordered_map<uint64_t, std::unique_ptr<PrefixNode>> nodes;
    // Bucket map handles theoretical 128-bit hash collisions via exact 256-token memcmp!
    std::unordered_map<PrefixBlockKey, PrefixLinks, PrefixBlockKeyHash> index;
    // Lookup scratch, reserved to max_seq_pages at init so a lookup never allocates.
    std::vector<PrefixNode*> match_scratch;
    KdaReclaimScan reclaim_scan;
    // Replicated-leaf eviction heap of (lru_tick, node id), reserved to the page count at init (one node per page).
    std::vector<std::pair<uint64_t, uint64_t>> repl_heap;
};

// ============================================================================
// Refcounted Shared Global KV Page Pool (4M BF16 / 7M FP8-MLA + BF16-DSA!)
// Epoch-safe retirement mirrors KdaSlabPool so GPU kernels NEVER read freed pages!
// ============================================================================
// A sequence's first kHeadPages logical pages (its first 2,048 tokens) are its head pages: taken from the replicated
// pool while it has pages, so that a sequence no longer than that has every page on every rank and batches made only
// of such sequences run attention locally.
constexpr uint32_t kHeadPages = 8u;

struct RetiredKvPage {
    uint32_t page;
    uint64_t retire_epoch;
};

struct KvPagePool {
    // Keep RAM checkpoints bound to the pages used to create them.
    // The radix tree stays unique by token. A checkpoint keeps the subset of
    // immutable pages where its publisher had a different physical history.
#define KIMI_AST_ALIAS_CAP 2048
    struct PageBinding {
        uint32_t slot, block, page;
        uint64_t retire;
    };
    PageBinding alt[KIMI_AST_ALIAS_CAP]{};
    uint32_t alt_size=0, alt_peak=0, alt_binds=0, alt_hits=0, alt_refused=0;
    // A private page may be shared by multiple KDA slots or by a later reader.
    // Its last detach must observe EVERY reader, including a different prefix.
    std::vector<uint64_t> alias_last_use;
    void detach_bindings(uint32_t slot, uint64_t epoch) {
        if (slot==SCHED_INVALID_SLOT) return;
        uint32_t dst=0;
        for(uint32_t i=0;i<alt_size;++i) {
            auto v=alt[i];
            if(v.slot==slot) {
                // Relinquish this ownership now. A newer sequence still using
                // the page must be free to queue its own, later retirement.
                release_safe(v.page,epoch,false,false);
                if (refcount[index(v.page)]) continue;
                v.slot=SCHED_INVALID_SLOT;
                v.retire=alias_last_use[index(v.page)];
            }
            alt[dst++]=v;
        }
        alt_size=dst;
    }
    void reclaim_bindings(uint64_t safe) {
        uint32_t dst=0;
        for(uint32_t i=0;i<alt_size;++i) {
            const auto v=alt[i];
            if (v.slot==SCHED_INVALID_SLOT && v.retire<=safe) {
                if(!refcount[index(v.page)]) recycle(v.page);
            }
            else alt[dst++]=v;
        }
        alt_size=dst;
    }
    // Entries for a slot are contiguous and sorted by block. Stable compaction
    // preserves this property across eviction and immediate slot reuse.
    uint32_t first_binding(uint32_t slot) const {
        if(slot!=SCHED_INVALID_SLOT)
            for(uint32_t i=0;i<alt_size;++i) if(alt[i].slot==slot) return i;
        return alt_size;
    }
    uint32_t page_for(uint32_t slot, uint32_t block, uint32_t fallback, uint32_t& i) {
        if (i>=alt_size || alt[i].slot!=slot || alt[i].block!=block) return fallback;
        ++alt_hits;
        return alt[i++].page;
    }
    uint32_t total_pages = 0;
    uint32_t used_pages = 0;
    uint32_t prefix_only_pages = 0;
    uint32_t world_size = 1;
    uint32_t free_pages_count = 0;
    uint32_t next_rr_owner = 0;
    std::vector<uint32_t> refcount;
    std::vector<uint8_t>  in_prefix_cache;
    // Owner-bucketed free lists: owner_free[r] stores free global pages p with (p % world_size) == r.
    std::vector<std::vector<uint32_t>> owner_free;
    kimi::RetainedMemory queue_memory;
    std::pmr::deque<RetiredKvPage> retired{&queue_memory};

    std::vector<uint32_t> repl_free;
    uint32_t sharded_pages = 0;
    uint32_t repl_base = 0;
    // Head pages (logical page < 8) allocated sharded although the world has replicated pages: by
    // alloc_page_for_logical because the replicated pool was empty, or by an NVMe restore (sharded pages only).
    uint64_t head_sharded_fallbacks = 0;
    // Head pages allocated sharded by design for a sequence whose prompt exceeds kHeadPages pages (sharded_heads).
    uint64_t head_long_prompt = 0;

    uint32_t index(uint32_t page) const {
        if (page < sharded_pages) return page;
        const uint32_t local = page & ~SCHED_PAGE_REPL_BIT;
        if ((page & SCHED_PAGE_REPL_BIT) && local >= repl_base &&
            local - repl_base < total_pages - sharded_pages)
            return sharded_pages + local - repl_base;
        return total_pages;
    }

    void init(uint32_t n, uint32_t ws = 1u, uint32_t replicas = 0u) {
        alt_size=alt_peak=alt_binds=alt_hits=alt_refused=0;
        sharded_pages = n;
        repl_base = 1u + (n - 1u) / (ws ? ws : 1u);
        repl_free.clear();
        for (uint32_t i = replicas; i > 0u; --i)
            repl_free.push_back(SCHED_PAGE_REPL_BIT | (repl_base + i - 1u));
        total_pages = n + replicas;
        head_sharded_fallbacks = 0;
        head_long_prompt = 0;
        used_pages = 0;
        prefix_only_pages = 0;
        world_size = (ws > 0u) ? ws : 1u;
        free_pages_count = total_pages;
        next_rr_owner = 0u;
        refcount.assign(total_pages, 0u);
        alias_last_use.assign(total_pages, 0u);
        in_prefix_cache.assign(total_pages, 0u);
        owner_free.assign(world_size, {});
        for (uint32_t r = 0u; r < world_size; r++) {
            owner_free[r].reserve((n + world_size - 1u) / world_size);
        }
        // Push descending so pop_back() yields ascending global page IDs (0, 1, 2, ...)
        // deterministically across all ranks.
        for (uint32_t i = n; i > 0u; i--) {
            uint32_t p = i - 1u;
            owner_free[p % world_size].push_back(p);
        }
        retired.clear();
    }

    uint32_t free_count() const {
        return free_pages_count;
    }

    uint32_t free_count_for_owner(uint32_t owner_rank) const {
        if (world_size == 0u || owner_free.empty()) return 0u;
        return static_cast<uint32_t>(owner_free[owner_rank % world_size].size());
    }

    // Allocates a physical global page owned by `owner_rank % world_size` in O(1).
    // When `strict == false` and the target bucket is empty, falls back to the next non-empty bucket.
    uint32_t alloc_page_for_owner(uint32_t owner_rank, bool strict = false) {
        if (free_pages_count == 0u || world_size == 0u) return SCHED_INVALID_SLOT;
        uint32_t target = owner_rank % world_size;
        uint32_t chosen = target;
        if (owner_free[chosen].empty()) {
            if (strict) return SCHED_INVALID_SLOT;
            bool found = false;
            for (uint32_t off = 1u; off < world_size; off++) {
                uint32_t cand = (target + off) % world_size;
                if (!owner_free[cand].empty()) {
                    chosen = cand;
                    found = true;
                    break;
                }
            }
            if (!found) return SCHED_INVALID_SLOT;
        }
        uint32_t p = owner_free[chosen].back();
        owner_free[chosen].pop_back();
        free_pages_count--;
        refcount[p] = 1u;
        used_pages++;
        return p;
    }

    static uint32_t head_pages(uint32_t first, uint32_t count) {
        return first < 8u ? std::min(count, 8u - first) : 0u;
    }

    uint32_t alloc_page_for_logical(uint32_t lp) {
        if (lp >= 8u) return alloc_page_for_owner(lp);
        if (repl_free.empty()) {
            const uint32_t p = alloc_page_for_owner(lp);
            if (p != SCHED_INVALID_SLOT && total_pages > sharded_pages) ++head_sharded_fallbacks;
            return p;
        }
        uint32_t page = repl_free.back();
        repl_free.pop_back();
        refcount[index(page)] = 1u;
        --free_pages_count;
        ++used_pages;
        return page;
    }

    void recycle(uint32_t page) {
        alias_last_use[index(page)]=0u;
        if (page & SCHED_PAGE_REPL_BIT) repl_free.push_back(page);
        else owner_free[page % world_size].push_back(page);
        --used_pages;
        ++free_pages_count;
    }

    uint32_t alloc_page() {
        uint32_t owner = next_rr_owner;
        next_rr_owner = (world_size > 0u) ? ((next_rr_owner + 1u) % world_size) : 0u;
        return alloc_page_for_owner(owner, false);
    }

    void retain(uint32_t page, bool as_prefix = false) {
        uint32_t p = index(page);
        if (p >= total_pages) return;
        refcount[p]++;
        if (as_prefix && !in_prefix_cache[p]) {
            in_prefix_cache[p] = 1u;
        }
    }

    // Immediate release for rollback or a cache page whose GPU uses have completed.
    void release_immediate(uint32_t page, bool from_prefix = false) {
        uint32_t p = index(page);
        if (p >= total_pages || refcount[p] == 0u) return;
        if (from_prefix) in_prefix_cache[p] = 0u;
        refcount[p]--;
        if (refcount[p] == 0u) {
            recycle(page);
        }
    }

    // Epoch-safe release: queues into retired with `retire_epoch` when refcount hits 0
    // so in-flight GPU work reading `p` NEVER gets overwritten until GPU completion!
    // queue = false: the caller has already queued that entry (sched_v7_seq_release queues before it mutates).
    void release_safe(uint32_t page, uint64_t retire_epoch, bool from_prefix = false, bool queue = true) {
        uint32_t p = index(page);
        if (p >= total_pages || refcount[p] == 0u) return;
        if (from_prefix) in_prefix_cache[p] = 0u;
        alias_last_use[p]=std::max(alias_last_use[p],retire_epoch);
        refcount[p]--;
        if (refcount[p] == 0u && queue) {
            retired.push_back(RetiredKvPage{page, retire_epoch});
        }
    }

    // Non-head-of-line-blocking reclaim across arbitrary retirement epochs.
    uint32_t reclaim(uint64_t completed_epoch) {
        uint32_t reclaimed = 0u;
        const uint32_t used=used_pages;
        reclaim_bindings(completed_epoch);
        reclaimed+=used-used_pages;
        size_t n = retired.size();
        for (size_t i = 0; i < n; i++) {
            RetiredKvPage e = retired.front();
            retired.pop_front();
            if (e.retire_epoch <= completed_epoch) {
                if (refcount[index(e.page)] == 0u) {
                    recycle(e.page);
                    reclaimed++;
                }
            } else {
                retired.push_back(e);
            }
        }
        return reclaimed;
    }

    uint32_t count_prefix_cached() const {
        uint32_t c = 0u;
        for (uint32_t i = 0; i < total_pages; i++) {
            if (in_prefix_cache[i]) c++;
        }
        return c;
    }
};

// ============================================================================
// Generation-Safe KDA State Slab Pool (0-Byte Pointer Swap + Safe Reclamation!)
// ============================================================================
struct RetiredKdaSlot {
    uint32_t slot;
    uint64_t retire_epoch;
};

struct KdaSlabPool {
    uint32_t total_slots = 0;
    uint32_t used_slots = 0;
    std::vector<uint32_t> refcount;
    std::vector<uint64_t> generation;
    std::vector<uint64_t> last_gpu_use_epoch;
    std::vector<uint8_t>  in_prefix_cache;
    std::vector<uint32_t> free_list;
    kimi::RetainedMemory queue_memory;
    std::pmr::deque<RetiredKdaSlot> retired{&queue_memory};

    void init(uint32_t n) {
        total_slots = n;
        used_slots = 0;
        refcount.assign(n, 0u);
        generation.assign(n, 1ull);
        last_gpu_use_epoch.assign(n, 0ull);
        in_prefix_cache.assign(n, 0u);
        free_list.resize(n);
        for (uint32_t i = 0; i < n; i++) free_list[i] = n - 1u - i;
        retired.clear();
    }

    uint32_t alloc_slot(uint64_t* out_gen = nullptr) {
        if (free_list.empty()) return SCHED_INVALID_SLOT;
        uint32_t s = free_list.back();
        free_list.pop_back();
        refcount[s] = 1u;
        last_gpu_use_epoch[s] = 0ull;
        used_slots++;
        if (out_gen) *out_gen = generation[s];
        return s;
    }

    void retain(uint32_t s, bool as_prefix = false) {
        if (s >= total_slots) return;
        refcount[s]++;
        if (as_prefix) in_prefix_cache[s] = 1u;
    }

    // Immediate release for rollback or a cache slot whose GPU uses have completed.
    void release_immediate(uint32_t s, bool from_prefix = false) {
        if (s >= total_slots || refcount[s] == 0u) return;
        if (from_prefix) in_prefix_cache[s] = 0u;
        refcount[s]--;
        if (refcount[s] == 0u) {
            generation[s]++;
            used_slots--;
            free_list.push_back(s);
        }
    }

    // Generation-safe release: ALWAYS records latest GPU-use epoch (even when refcount stays > 0,
    // e.g. COW dropping a seq ref while prefix cache still owns the slot!), and queues into retired
    // when refcount hits 0 so in-flight GPU kernels NEVER get overwritten before completed_epoch!
    // queue = false: the caller has already queued that entry (sched_v7_seq_release queues before it mutates).
    void release_safe(uint32_t s, uint64_t retire_epoch, bool from_prefix = false, bool queue = true) {
        if (s >= total_slots || refcount[s] == 0u) return;
        if (retire_epoch > last_gpu_use_epoch[s]) {
            last_gpu_use_epoch[s] = retire_epoch;
        }
        if (from_prefix) in_prefix_cache[s] = 0u;
        refcount[s]--;
        if (refcount[s] == 0u) {
            generation[s]++;
            if (queue) retired.push_back(RetiredKdaSlot{s, last_gpu_use_epoch[s]});
        }
    }

    // Non-head-of-line-blocking reclaim across arbitrary retirement epochs.
    uint32_t reclaim(uint64_t completed_epoch) {
        uint32_t reclaimed = 0u;
        size_t n = retired.size();
        for (size_t i = 0; i < n; i++) {
            RetiredKdaSlot e = retired.front();
            retired.pop_front();
            if (e.retire_epoch <= completed_epoch) {
                if (refcount[e.slot] == 0u) {
                    used_slots--;
                    free_list.push_back(e.slot);
                    reclaimed++;
                }
            } else {
                retired.push_back(e);
            }
        }
        return reclaimed;
    }
};

// ============================================================================
// Per-Sequence State (Strict Domain B Ownership)
// ============================================================================
struct SequenceState {
    std::shared_ptr<const kimi::prefix::Images> images;
    uint32_t          seq_id = SCHED_INVALID_SEQ;
    SchedSeqLifecycle state = SCHED_SEQ_FREE;

    std::vector<uint32_t> tokens;      // Full token history (prompt + generated)
    uint32_t prompt_len = 0;
    uint32_t prefill_done = 0;
#if KIMI_COALESCE_COLD_PREFIX
    uint32_t cold_boundary = 0;  // next requested interior snapshot
#endif
    uint32_t committed_pos = 0;
    uint32_t max_new_tokens = 0;
    uint32_t generated_tokens = 0;
    uint32_t prefix_cached_tokens = 0;

    // Committed KDA + conv_hist root slot (updated via 0-Byte Pointer Swap!)
    uint32_t kda_root_slot = SCHED_INVALID_SLOT;
    uint64_t kda_root_gen = 0;

    // Sequence logical -> physical 256-token KV page table
    std::vector<uint32_t> kv_pages;
    uint32_t pending_decode_page = SCHED_INVALID_SLOT;  // reserved for a possible winning row on the next page
    void discard_decode_page(KvPagePool& pool) {
        if (pending_decode_page != SCHED_INVALID_SLOT) pool.release_immediate(pending_decode_page);
        pending_decode_page = SCHED_INVALID_SLOT;
    }
    bool all_pages_replicated = true;
    void append_page(uint32_t page) {
        kv_pages.push_back(page);
        all_pages_replicated &= (page & SCHED_PAGE_REPL_BIT) != 0u;
    }
    // Set at creation when the prompt is longer than kHeadPages pages: such a sequence is never all-replicated, so it
    // runs the sharded attention path, which gathers every page from its canonical owner (replicas included) and
    // gains nothing from a replicated head page. Its head pages still to be allocated then come from the sharded
    // owner buckets, leaving the replicated pool to short sequences. Pages shared from a prefix-cache hit keep their
    // kind; a sequence that grows past kHeadPages pages later keeps the replicated pages it has.
    bool sharded_heads = false;
    uint32_t* d_page_table = nullptr;  // Stable device buffer [max_seq_pages]
    uint32_t  d_page_table_synced = 0; // How many entries uploaded to d_page_table

    // Independent per-sequence Philox4x32 RNG state
    uint64_t rng_seed = 0;
    uint64_t rng_step = 0;

    // Prefix cache attachment: deepest matched/inserted block node id (0 = root)
    uint64_t prefix_tip_node = 0;
    uint32_t prefix_cached_blocks = 0;  // Number of 256-token blocks already registered/pinned in prefix cache
    // Sticky until release: no further prefix-cache (RAM radix / NVMe) publication of this sequence's KV pages or
    // KDA checkpoints (sched_v7_seq_disable_prefix_publish; --turbo Foveated-EDV draft rows committed).
#if KIMI_PARTIAL_TIP_CACHE
    bool tip_derived = false;  // This execution resumed inside a KV page. RAM-only lineage.
#endif
    bool no_prefix_publish = false;
    std::vector<uint64_t> pinned_prefix_nodes;

    // Ephemeral speculative KDA slots & generations allocated for this sequence in current in-flight batch
    std::vector<uint32_t> pending_spec_kda_slots;
    std::vector<uint64_t> pending_spec_kda_gens;

    // Epoch at which a released sequence slot may safely transition SCHED_SEQ_RETIRED -> SCHED_SEQ_FREE
    uint64_t retire_epoch = 0ull;
};

// Head-page demand for a logical range or a batch of ranges.
#if KIMI_REPL_HEAD_DEMOTE
struct HeadDemand {
    uint32_t replicas;
    uint32_t strict[kHeadPages]{};
    HeadDemand(uint32_t n = 0u) : replicas(n) {}
    HeadDemand& operator+=(const HeadDemand& rhs) {
        replicas += rhs.replicas;
        for (uint32_t i = 0; i < kHeadPages; ++i) strict[i] += rhs.strict[i];
        return *this;
    }
    uint32_t strict_for_owner(uint32_t r, uint32_t world) const {
        uint32_t need = 0;
        for (uint32_t lp = r; lp < kHeadPages; lp += world) need += strict[lp];
        return need;
    }
    uint32_t deficient_owner(const KvPagePool& pool) const {
        for (uint32_t r = 0; r < std::min(pool.world_size, kHeadPages); ++r) {
            if (strict_for_owner(r, pool.world_size) > pool.free_count_for_owner(r)) return r;
        }
        return SCHED_INVALID_SLOT;
    }
};
inline HeadDemand repl_head_pages(bool sharded_heads, uint32_t first, uint32_t count) {
    const uint32_t n = KvPagePool::head_pages(first, count);
    HeadDemand demand(sharded_heads ? 0u : n);
    if (sharded_heads) {
        for (uint32_t i = 0; i < n; ++i) demand.strict[first + i] = 1u;
    }
    return demand;
}
#else
using HeadDemand = uint32_t;
inline HeadDemand repl_head_pages(bool sharded_heads, uint32_t first, uint32_t count) {
    return sharded_heads ? 0u : KvPagePool::head_pages(first, count);
}
#endif
inline HeadDemand repl_head_pages(const SequenceState& seq, uint32_t first, uint32_t count) {
    return repl_head_pages(seq.sharded_heads, first, count);
}

// Allocates the page for logical page `lp` of `seq`: a sharded_heads sequence's head pages from the owner buckets.
inline uint32_t alloc_seq_page(KvPagePool& pool, const SequenceState& seq, uint32_t lp) {
    if (!seq.sharded_heads || lp >= kHeadPages) return pool.alloc_page_for_logical(lp);
    const uint32_t p = pool.alloc_page_for_owner(lp, KIMI_REPL_HEAD_DEMOTE != 0);
    if (p != SCHED_INVALID_SLOT && pool.total_pages > pool.sharded_pages) ++pool.head_long_prompt;
    return p;
}

struct PendingEpochEvent {
    uint64_t    epoch = 0ull;
    cudaEvent_t event = nullptr;
};

// ============================================================================
// Shared ExecutionArena (Domain C — ONE Arena Shared Across C=1..16!)
// ============================================================================
struct ExecutionArena {
    SchedRowDesc* d_rows = nullptr;          // [max_batch_rows]
    uint32_t*     d_seq_kda_roots = nullptr; // [max_seqs] device indirection table for 0-byte swap!
    uint32_t*     d_tree_head_arrivals = nullptr; // [layer, seq_id, head], three value-slice CTAs per head
    uint32_t*     d_swap_seqs = nullptr;     // [max_seqs]
    uint32_t*     d_swap_slots = nullptr;    // [max_seqs]
    uint32_t*     d_kv_src_rows = nullptr;   // [max_batch_rows]
    uint32_t*     d_kv_dst_pages = nullptr;  // [max_batch_rows]
    uint32_t*     d_kv_dst_offs = nullptr;   // [max_batch_rows]
};

// Accepted decode writes fit in the CUDA kernel argument buffer.
template<class Columns>
struct KvWriteRows {
    Columns src;
    Columns page;
    Columns offset;
};
using AcceptedKvRows = KvWriteRows<uint32_t[SCHED_MAX_BATCH_ROWS]>;

SchedStatus launch_accepted_kv(SchedEngine* eng, const SchedStagedKv& kv,
                               const AcceptedKvRows& rows, uint32_t count, cudaStream_t stream);

// Prefix-cache internal helpers (defined in prefix_cache.cpp)
void prefix_hash_block(const uint32_t* tokens_256, uint64_t* out_lo, uint64_t* out_hi);
SchedPrefixMatch prefix_cache_lookup_and_pin(
    SchedEngine* eng, SequenceState& seq, const uint32_t* prompt_tokens, uint32_t prompt_len);
void prefix_cache_unpin_seq(SchedEngine* eng, SequenceState& seq, uint64_t retire_epoch);
bool prefix_cache_reclaim_interior_kda(
    SchedEngine* eng,
    const SequenceState* cur_seq,
    uint32_t exclude_slot = SCHED_INVALID_SLOT,
    uint64_t* out_victim_node_id = nullptr,
    bool spare_branches = false);
// Detaches one KDA checkpoint that the cache alone owns: interior thinning without branch checkpoints (cur_seq's tip
// and two newest checkpoints protected), then the oldest unpinned checkpoint, then interior thinning with branch
// checkpoints last, then the unpinned checkpoints held back so far. `fork_parent` is a node about to get another
// child (0 = none); its checkpoint is held back from the unpinned tier. With `need_free_slot` the slot must be free
// at once, so a checkpoint still read by GPU work is taken only when nothing else is left. False (nothing
// detached) also when the scan cannot be allocated; that case sets the sticky scheduler fault.
bool prefix_cache_reclaim_one_kda(
    SchedEngine* eng,
    const SequenceState* cur_seq,
    uint32_t exclude_slot,
    uint64_t fork_parent,
    bool need_free_slot);
void prefix_cache_register_completed_blocks(
    SchedEngine* eng, SequenceState& seq, uint32_t kda_slot_at_block_end);
// Removes the unpinned leaf `victim_id` from the tree and its hash index and drops the cache's references to its KV
// page and KDA checkpoint, retired behind the node's last GPU use: if that epoch has completed, the caller's next
// reclaim returns them to their free lists; otherwise in-flight GPU work keeps them until it completes. False when
// the node does not exist, or when queueing a retirement failed (host allocation; nothing changed, sticky fault set).
bool prefix_cache_evict_leaf(SchedEngine* eng, uint64_t victim_id);
// An unpinned leaf with no GPU use after `safe_ep` whose KV page is replicated and referenced by the cache alone, so
// its eviction returns that page to the replicated pool at once.
bool prefix_cache_repl_leaf_evictable(const SchedEngine* eng, const PrefixNode* nd, uint64_t safe_ep);
#if KIMI_REPL_HEAD_DEMOTE
bool evict_for_sharded_page(SchedEngine* eng, uint32_t owner);
#endif
// Evicts eligible leaves (prefix_cache_repl_leaf_evictable) oldest first (lru_tick, then node id) until `want_free`
// replicated pages are free or none is left, and returns how many it evicted. A leaf holding a sharded page is never
// taken, so a cached prefix longer than the 8 head pages keeps its head pages (they are interior nodes) until its
// sharded tail is evicted under total memory pressure.
uint32_t prefix_cache_evict_repl_leaves(SchedEngine* eng, uint32_t want_free);

}  // namespace kimi::sched

// ============================================================================
// Top-Level SchedEngine Struct
// ============================================================================
struct SchedEngine {
    std::shared_ptr<const kimi::prefix::Images> acquire_images;
    SchedConfig       cfg{};
    SchedPhysicalPlan physical_plan{};
    uint64_t          kv_page_bytes = 0;
    uint64_t          kda_slot_bytes = 0;
    uint32_t          inplace_non_speculative = 0u;
    uint32_t          lockstep_reclaim = 0u;
    uint64_t          current_epoch = 1;
    uint64_t          completed_epoch = 0;
    // Admission evicts cached replicated leaves to give head pages a replicated page (ensure_admission). Off only
    // in host tests that reproduce the allocation without that eviction.
    bool              repl_head_evict = true;
#if KIMI_PARTIAL_TIP_CACHE
    bool              reservation_blocked = false;  // Last batch build refused a candidate with available rows.
#endif
    bool              dynk_prefill = false;
    uint64_t          repl_head_evictions = 0;  // leaves evicted for that purpose

    kimi::sched::KvPagePool      kv_pool;
    kimi::sched::KdaSlabPool     kda_pool;
    kimi::sched::PrefixTreeCache prefix_cache;
    kimi::sched::ExecutionArena  arena;
    std::vector<kimi::sched::SequenceState> seqs;
    kimi::RetainedMemory queue_memory;
    std::pmr::deque<kimi::sched::PendingEpochEvent> pending_events{&queue_memory};
    // Sticky fault: an error that may have left this rank's pools or cache different from the other ranks' (a failed
    // epoch-event wait, a host allocation failure in a reclaim scan). Once set, the entry points that start a step or
    // a sequence return SCHED_ERR_CUDA, which the engine's existing status votes turn into a fatal outcome.
    SchedStatus fault = SCHED_OK;
    void note_fault(SchedStatus st) {
        if (fault == SCHED_OK) fault = st;
    }
    // Prompt token storage reserved by sched_v7_reserve_prompt_tokens before the engine's acquire vote and handed to
    // the slot sched_v7_seq_create picks, so creating a sequence does not allocate for its prompt.
    std::vector<uint32_t> prompt_stage;

#if KIMI_REPL_HEAD_DEMOTE
    struct Demotion {
        uint64_t node = 0;
        uint32_t logical = 0;
        uint32_t destination = SCHED_INVALID_SLOT;
    };
    std::vector<Demotion> demotions;  // Indexed by replica slot, sized at initialization.
    bool has_marked_heads = false;
    void mark_long_heads(const kimi::sched::SequenceState& seq);
    void demote_reclaimed_heads();
    bool copy_head_page(uint32_t src, uint32_t dst);
#endif

    // Real GPU slabs (allocated when cfg.allocate_gpu_slabs != 0, matching physical_plan!)
    uint32_t         gpu_kv_pages_allocated = 0;
    float*           d_kda_state_slab = nullptr;   // [kda_slab_slots, num_kda_layers, 16, 128, 128]
    __nv_bfloat16*   d_kda_conv_slab = nullptr;    // [kda_slab_slots, num_kda_layers, 9, 2048]
    __nv_bfloat16*   d_mla_kv_slab = nullptr;      // BF16 mode: [gpu_kv_pages, num_mla_layers, 256, 576] BF16
    uint8_t*         d_mla_kv_slab_fp8 = nullptr;  // FP8 mode:  [gpu_kv_pages, num_mla_layers, 256, 594] B
    __nv_bfloat16*   d_dsa_kv_slab = nullptr;      // [gpu_kv_pages, num_mla_layers, 256, 128] BF16
    CtxV6PageBounds* d_kv_page_bounds = nullptr;   // [gpu_kv_pages, num_mla_layers] CtxV6PageBounds

    // Epoch & CUDA-event lifetime management (P0 #13)
    uint64_t    poll_completed_gpu_events();
    uint64_t    safe_reclaim_epoch(uint64_t requested_epoch);
    uint32_t    reclaim_all(uint64_t requested_epoch);
    uint32_t    reclaim_explicit(uint64_t requested_epoch);
    SchedStatus record_epoch_event(uint64_t epoch, cudaStream_t stream);

    // Helper: check explicit admission inequality (auto-evicts LRU prefix blocks if needed!)
    uint64_t used_kv_bytes() const {
        const uint64_t replicas = kv_pool.total_pages - kv_pool.sharded_pages - kv_pool.repl_free.size();
        return replicas * physical_plan.local_total_page_bytes + (kv_pool.used_pages - replicas) * kv_page_bytes;
    }

    bool private_root(uint32_t slot) const {
        return slot < kda_pool.total_slots && kda_pool.refcount[slot] == 1u && !kda_pool.in_prefix_cache[slot];
    }
    bool ensure_admission(uint32_t need_kv_pages, uint32_t need_kda_slots, kimi::sched::HeadDemand demand = 0u
#if KIMI_PARTIAL_TIP_CACHE
                          , uint32_t writable_root = SCHED_INVALID_SLOT
#endif
    );
    // The admission inequality as it stands, without reclaiming or evicting anything.
    bool admission_fits(uint32_t need_kv_pages, uint32_t need_kda_slots, kimi::sched::HeadDemand demand = 0u) const;
};
