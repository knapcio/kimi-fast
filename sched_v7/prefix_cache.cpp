// prefix_cache.cpp — Exact Lossless Multi-Turn Prefix-Tree Cache (256-token blocks)
// Stores refcounted ctx_v6 MLA+DSA KV pages + exact KDA+conv_hist boundary snapshots,
// keyed by (parent_id, 128-bit block hash, exact 256-token memcmp, model_precision_id),
// with LRU eviction of unreferenced leaf blocks under explicit memory pressure!
#include "sched_internal.h"
#include "restore_ancestors.h"
#include "../include/kimi_prefill_dynk.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <tuple>
#include <type_traits>

#if KIMI_TURBO_PREFILL_DYNK
void sched_v7_enable_dynk_prefill(SchedEngine* eng) {
    eng->dynk_prefill = true;
}
#endif

namespace kimi::sched {

static void hash_page(const uint32_t* tokens, uint32_t begin, prefix::ImageRange range,
                      uint64_t* out_lo, uint64_t* out_hi) {
    uint64_t h0 = 0x243F6A8885A308D3ull;
    uint64_t h1 = 0x13198A2E03707344ull;
    prefix::mix_page(tokens, begin, SCHED_PAGE_TOKENS, range, h0, h1);
    *out_lo = h0;
    *out_hi = h1;
}

void prefix_hash_block(const uint32_t* tokens, uint64_t* lo, uint64_t* hi) {
    hash_page(tokens, 0, {nullptr, 0, 0}, lo, hi);
}

static PrefixNode* find_exact_child(
    const PrefixTreeCache& cache, uint64_t parent_id, const uint32_t* block_tokens, uint64_t model_prec_id,
    const prefix::Images* images, uint32_t block)
{
    uint64_t hlo = 0, hhi = 0;
    const uint32_t begin = block * SCHED_PAGE_TOKENS;
    const prefix::ImageRange range(images, begin, begin + SCHED_PAGE_TOKENS);
    hash_page(block_tokens, begin, range, &hlo, &hhi);
    PrefixBlockKey key{parent_id, hlo, hhi, model_prec_id};
    auto it = cache.index.find(key);
    if (it == cache.index.end()) return nullptr;
    for (uint64_t nid : it->second) {
        auto nit = cache.nodes.find(nid);
        if (nit == cache.nodes.end()) continue;
        // Verify both the token bytes and the intersecting image descriptors on a bucket hit.
        if (!(range == prefix::ImageRange(nit->second->images.get(), begin, begin + SCHED_PAGE_TOKENS))) continue;
        if (std::memcmp(nit->second->tokens, block_tokens, SCHED_PAGE_TOKENS * sizeof(uint32_t)) == 0) {
            return nit->second.get();
        }
    }
    return nullptr;
}

#if KIMI_PREFILL_SUPERCHUNK
// Validate all storage before the finalize advances the sequence or reclaims an older checkpoint.
bool prefix_can_finalize(const SchedEngine* eng, const SequenceState& seq, uint32_t end) {
    const auto& c = eng->prefix_cache;
    if (c.staged_seq == SCHED_INVALID_SEQ) return true;
    if (!c.permits(seq.seq_id, seq.committed_pos, end)) return false;
    const size_t blocks = end >> SCHED_PAGE_SHIFT;
    if (end > seq.tokens.size() || blocks > seq.kv_pages.size()) return false;
    uint64_t parent = seq.prefix_tip_node;
    size_t b = seq.prefix_cached_blocks;
    for (; b < blocks; ++b) {
        const auto* node = find_exact_child(c, parent, seq.tokens.data() + b * SCHED_PAGE_TOKENS,
                                            eng->cfg.model_precision_id, seq.images.get(), b);
        if (!node) break;
        parent = node->node_id;
    }
    const size_t missing = b < blocks ? blocks - b : 0;
    const auto& r = c.reserve;
    if (missing > r.nodes_free.size() || missing > r.buckets_free.size() || 2 * missing > r.links.size()) return false;
    for (size_t i = 0; i < missing; ++i) {
        const auto& node = r.nodes_free[r.nodes_free.size() - 1 - i];
        if (!node || !node.mapped() || !r.buckets_free[r.buckets_free.size() - 1 - i]) return false;
    }
    return true;
}

// A published page consumes one node, at most one bucket and two links (bucket and parent).
// Eviction returns them to the same pool, including when a collision bucket or fork survives.
static void append_link(PrefixTreeCache& cache, PrefixLinks& dst, uint64_t id) {
    auto& links = cache.reserve.links;
    links.front() = id;
    dst.splice(dst.end(), links, links.begin());
}

static void remove_link(PrefixTreeCache& cache, PrefixLinks& src, uint64_t id) {
    auto it = std::find(src.begin(), src.end(), id);
    if (it == src.end()) return;
    if (cache.reserve.links.size() < 2 * cache.reserve.capacity)
        cache.reserve.links.splice(cache.reserve.links.end(), src, it);
    else src.erase(it);
}

static PrefixNode* take_reserved_node(PrefixTreeCache& c, const PrefixBlockKey& key) {
    auto& pool = c.reserve;
    const auto parent = c.nodes.find(key.parent_node_id);
    auto bucket = c.index.find(key);
    if (pool.nodes_free.empty() || !pool.nodes_free.back() || !pool.nodes_free.back().mapped() ||
        pool.links.size() < 1u + (parent != c.nodes.end()) ||
        (bucket == c.index.end() && (pool.buckets_free.empty() || !pool.buckets_free.back()))) return nullptr;
    auto h = std::move(pool.nodes_free.back());
    pool.nodes_free.pop_back();
    h.key() = c.next_node_id;
    if (parent != c.nodes.end()) append_link(c, parent->second->children, c.next_node_id);
    if (bucket == c.index.end()) {
        auto entry = std::move(pool.buckets_free.back());
        pool.buckets_free.pop_back();
        entry.key() = key;
        bucket = c.index.insert(std::move(entry)).position;
    }
    append_link(c, bucket->second, c.next_node_id);
    return c.nodes.insert(std::move(h)).position->second.get();
}
#endif

#if KIMI_REPL_HEAD_DEMOTE
static bool noncanonical_long_head(const SchedEngine* eng, uint32_t page, uint32_t block, uint32_t prompt_len) {
    return prompt_len > kHeadPages * SCHED_PAGE_TOKENS && block < kHeadPages &&
           sched_page_owner(page, block, eng->kv_pool.world_size) != block % eng->kv_pool.world_size;
}
#endif

#if KIMI_PARTIAL_TIP_CACHE
// A tip holds its parent in the radix tree. Its KV is immutable and only read by the
// synchronous acquire copy. Its KDA root uses the existing shared-checkpoint CoW path.
static bool tip_ready(const SchedEngine* eng, const PartialTip& tip) {
    return tip.length && tip.ready_epoch <= eng->completed_epoch;
}

static bool tip_evictable(const SchedEngine* eng, const PartialTip& tip) {
    return tip_ready(eng, tip) && eng->kda_pool.last_gpu_use_epoch[tip.slot] <= eng->completed_epoch;
}

template<class Eligible>
static PartialTip* oldest_ready_tip_if(SchedEngine* eng, Eligible eligible) {
    PartialTip* oldest = nullptr;
    for (auto& tip : eng->prefix_cache.tips) {
        if (tip_evictable(eng, tip) && eligible(tip) && (!oldest || tip.tick < oldest->tick)) oldest = &tip;
    }
    return oldest;
}

static PartialTip* oldest_ready_tip(SchedEngine* eng, bool replicated_only = false, bool free_slot = false) {
    return oldest_ready_tip_if(eng, [&](const PartialTip& tip) {
        return (!replicated_only || (tip.page & SCHED_PAGE_REPL_BIT)) &&
               (!free_slot || eng->kda_pool.refcount[tip.slot] == 1u);
    });
}

#if KIMI_REPL_HEAD_DEMOTE
// Sequence pins cover whole paths. Count droppable tip pins at their parents and mark
// the paths we cannot peel yet. Shared ancestors need only one visit per scan.
static void refresh_tip_pins(SchedEngine& eng) {
    auto& cache = eng.prefix_cache;
    cache.has_tip_pin_marks = std::any_of(std::begin(cache.tips), std::end(cache.tips),
        [](const PartialTip& tip) { return tip.length && tip.parent; });
    if (!cache.has_tip_pin_marks) return;
    for (auto& entry : cache.nodes) {
        entry.second->ready_tip_pins = 0;
        entry.second->unfenced_tip_below = false;
    }
    for (const auto& tip : cache.tips) {
        if (!tip.length || !tip.parent) continue;
        if (tip_evictable(&eng, tip)) {
            ++cache.nodes.at(tip.parent)->ready_tip_pins;
        } else {
            for (auto id = tip.parent; id;) {
                auto& n = *cache.nodes.at(id);
                if (n.unfenced_tip_below) break;
                n.unfenced_tip_below = true;
                id = n.parent_id;
            }
        }
    }
}

static bool shard_pins_allow_eviction(const PrefixTreeCache& cache, const PrefixNode& node) {
    return cache.has_tip_pin_marks ? node.pin_count == node.ready_tip_pins && !node.unfenced_tip_below
                                   : node.pin_count == 0;
}
#endif
#endif

// Save the verified chain in preallocated scratch for either admission or pinning. With KIMI_REPL_HEAD_DEMOTE the walk
// of a prompt longer than the head stops before a noncanonical head page (prompt_len 0 walks the whole chain).
static int32_t walk_prefix(SchedEngine* eng, const uint32_t* prompt_tokens, uint32_t max_blocks, uint32_t prompt_len) {
    uint64_t cur_parent = 0;
    std::vector<PrefixNode*>& matched_nodes = eng->prefix_cache.match_scratch;
    matched_nodes.clear();
    int32_t deepest_kda_idx = -1;
    for (uint32_t b = 0u; b < max_blocks; b++) {
        const uint32_t* blk_ptr = prompt_tokens + size_t(b) * SCHED_PAGE_TOKENS;
        PrefixNode* node = find_exact_child(eng->prefix_cache, cur_parent, blk_ptr, eng->cfg.model_precision_id,
                                            eng->acquire_images.get(), b);
        if (!node || node->kv_phys_page == SCHED_INVALID_SLOT) break;
#if KIMI_REPL_HEAD_DEMOTE
        if (kimi::sched::noncanonical_long_head(eng, node->kv_phys_page, b, prompt_len)) break;
#else
        (void)prompt_len;
#endif
        matched_nodes.push_back(node);
        if (node->kda_ckpt_slot != SCHED_INVALID_SLOT &&
            kimi::prefix::valid_boundary(eng->acquire_images.get(), (b + 1u) * SCHED_PAGE_TOKENS)) {
            deepest_kda_idx = int32_t(b);
        }
        cur_parent = node->node_id;
    }
    return deepest_kda_idx;
}

#if KIMI_PARTIAL_TIP_CACHE
struct TipPlan {
    PartialTip* tip = nullptr;
    bool transfer = false;
    uint32_t shard_owner = SCHED_INVALID_SLOT;  // A copy with no shard owner takes a replica.
    uint64_t replica_leaf = 0;
    PartialTip* replica_donor = nullptr;
};

static TipPlan plan_tip(SchedEngine* eng, PartialTip& tip, uint32_t len) {
    TipPlan plan{&tip};
    const auto& pool = eng->kv_pool;
    const bool long_prompt = len > kHeadPages * SCHED_PAGE_TOKENS;
    const bool replicated = (tip.page & SCHED_PAGE_REPL_BIT) != 0;
    const bool wants_replica = replicated && !long_prompt && tip.blocks < kHeadPages;
    if (wants_replica && pool.repl_free.empty() && eng->repl_head_evict && eng->admission_fits(0u, 1u)) {
        // Preserve the source while following the normal replica eviction order.
        plan.replica_donor = oldest_ready_tip_if(eng, [&](const PartialTip& t) {
            return &t != &tip && (t.page & SCHED_PAGE_REPL_BIT);
        });
        if (plan.replica_donor) return plan;
        const PrefixNode* oldest = nullptr;
        for (const auto& entry : eng->prefix_cache.nodes) {
            const auto* node = entry.second.get();
            if (prefix_cache_repl_leaf_evictable(eng, node, eng->completed_epoch) &&
                (!oldest || std::tie(node->lru_tick, node->node_id) < std::tie(oldest->lru_tick, oldest->node_id)))
                oldest = node;
        }
        if (oldest) {
            plan.replica_leaf = oldest->node_id;
            return plan;
        }
    }
    const auto demand = replicated ? repl_head_pages(long_prompt, tip.blocks, 1u) : HeadDemand{};
    plan.transfer = !eng->admission_fits(1u, 1u, demand);
    if (plan.transfer || (wants_replica && !pool.repl_free.empty())) return plan;
    const uint32_t preferred = (replicated ? tip.blocks : tip.page) % pool.world_size;
    const bool strict = !replicated || (KIMI_REPL_HEAD_DEMOTE && long_prompt && tip.blocks < kHeadPages);
    for (uint32_t off = 0; off < (strict ? 1u : pool.world_size); ++off) {
        const uint32_t owner = (preferred + off) % pool.world_size;
        if (pool.free_count_for_owner(owner)) {
            plan.shard_owner = owner;
            return plan;
        }
    }
    plan.transfer = true;
    return plan;
}

// Match only complete tips along the verified chain and leave a prompt token for logits.
// A KV-only block below a matched tip need not have its own KDA checkpoint. A tip must end before `limit`
// (at most `len`: the request's prefix-cache limit, see prefill_dynk::cache_limit).
static TipPlan match_tip(SchedEngine* eng, const uint32_t* tokens, uint32_t len, uint32_t limit, uint32_t aligned) {
    const auto& chain = eng->prefix_cache.match_scratch;
    TipPlan best{};
    uint32_t longest = aligned;
    for (auto& tip : eng->prefix_cache.tips) {
        const uint32_t end = tip.blocks * SCHED_PAGE_TOKENS + tip.length;
        if (!tip_ready(eng, tip) || end <= longest || end >= limit || tip.blocks > chain.size()) continue;
        if (tip.parent != (tip.blocks ? chain[tip.blocks - 1u]->node_id : 0ull)) continue;
        const auto begin = end - tip.length;
        if (!prefix::valid_boundary(eng->acquire_images.get(), end) ||
            !(prefix::ImageRange(eng->acquire_images.get(), begin, end) ==
              prefix::ImageRange(tip.images.get(), begin, end))) continue;
        if (std::memcmp(tip.tokens, tokens + end - tip.length, tip.length * sizeof(*tokens))) continue;
#if KIMI_REPL_HEAD_DEMOTE
        if (noncanonical_long_head(eng, tip.page, tip.blocks, len)) continue;
#endif
        TipPlan plan = plan_tip(eng, tip, len);
        // Under pressure a sole, fenced owner can hand both references directly to the new sequence.
        if (plan.transfer && (eng->kda_pool.refcount[tip.slot] != 1u || !tip_evictable(eng, tip))) continue;
        longest = end;
        best = plan;
    }
    return best;
}

// Use the lookup's exact verified chain and dynamic-prefill limit for both the capacity quote and the copy.
static int32_t lookup_chain(SchedEngine* eng, const uint32_t* tokens, uint32_t len, TipPlan& plan) {
    const uint32_t limit = std::min(len, prefill_dynk::cache_limit(eng->dynk_prefill, len));
    const uint32_t blocks = std::min((len - 1u) >> SCHED_PAGE_SHIFT, limit >> SCHED_PAGE_SHIFT);
    const int32_t deepest = walk_prefix(eng, tokens, blocks, len);
    plan = match_tip(eng, tokens, len, limit, uint32_t(deepest + 1) * SCHED_PAGE_TOKENS);
    return deepest;
}
#endif

namespace {

#if KIMI_REPL_HEAD_DEMOTE
// Number of pages in [first, first + count) whose cyclic owner is r.
uint32_t owner_pages(uint32_t first, uint32_t count, uint32_t r, uint32_t world) {
    if (!count) return 0;
    const uint32_t start = first % world;
    const uint32_t offset = r >= start ? r - start : world - (start - r);
    return offset < count ? 1u + (count - 1u - offset) / world : 0u;
}
#endif

struct GrowthRange {
    uint32_t first, heads, tail;
    bool sharded_heads;
};

// Incumbent requests can interleave with the simulated request. Keep the owner
// reservation for their strict heads across all such interleavings.
struct KvDemand {
#if KIMI_REPL_HEAD_DEMOTE
    uint64_t growth = 0;
    HeadDemand placement;
#endif
    GrowthRange ranges[SCHED_MAX_SEQS + 1]{};
    uint32_t range_count = 0;

    void add(uint32_t pages, uint32_t attached, bool sharded_heads) {
        if (pages <= attached) return;
        const uint32_t head_count = KvPagePool::head_pages(attached, pages - attached);
        ranges[range_count++] = {attached, head_count, pages - attached - head_count, sharded_heads};
#if KIMI_REPL_HEAD_DEMOTE
        growth += pages - attached;
        placement += repl_head_pages(sharded_heads, attached, pages - attached);
#endif
    }
};

uint64_t token_end(uint32_t context_limit, uint32_t prompt_len, uint32_t max_tokens) {
    return max_tokens ? uint64_t(prompt_len) + max_tokens - 1u : context_limit;
}

uint32_t page_count(uint64_t end) {
    return uint32_t((end + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT);
}

// Reserve the byte cost of every KDA slot and replica. Production allocates both slabs in full at init.
// Use the same rounded per-shard byte charge as admission_fits.
int64_t shard_capacity(const SchedEngine& eng) {
    uint64_t bytes = eng.cfg.usable_mem_bytes;
    const auto& plan = eng.physical_plan;
    for (uint64_t fixed : {eng.cfg.resident_weights_bytes, eng.cfg.reserve_bytes, plan.effective_arena_bytes,
                           plan.kda_slab_bytes, uint64_t(eng.cfg.repl_kv_pages) * plan.local_total_page_bytes}) {
        if (fixed > bytes) return -1;
        bytes -= fixed;
    }
    return uint32_t(std::min<uint64_t>(eng.kv_pool.sharded_pages, bytes / eng.kv_page_bytes));
}

bool page_reusable(const KvPagePool& pool, const PrefixNode& node, uint64_t safe_epoch) {
    const auto index = pool.index(node.kv_phys_page);
    return node.last_use_epoch <= safe_epoch && index < pool.total_pages && pool.refcount[index] == 1;
}

#if KIMI_REPL_HEAD_DEMOTE
// A flexible allocation prefers its logical owner and can spill into another bucket only
// after its preferred bucket is exhausted. Bound the competing allocations that could consume
// owner r before it finishes its strict heads, including spill from the other buckets.
uint64_t competing_shards(const std::vector<uint32_t>& free_by_owner, const KvDemand& demand, uint32_t r, uint32_t last,
                          uint64_t replicas, uint32_t restore_start, uint32_t restore_count) {
    const uint32_t world = uint32_t(free_by_owner.size());
    const uint32_t eligible_heads = demand.placement.replicas;
    const uint64_t uncovered_heads = eligible_heads - std::min<uint64_t>(eligible_heads, replicas);
    uint64_t competing = 0;
    for (uint32_t q = 0; q < world; ++q) {
        uint32_t heads = 0;
        uint64_t tails = 0;
        for (uint32_t i = 0; i < demand.range_count; ++i) {
            const auto& g = demand.ranges[i];
            if (i == last) continue;  // Its tail follows the last strict allocation on r.
            if (!g.sharded_heads) heads += owner_pages(g.first, g.heads, q, world);
            tails += owner_pages(g.first + g.heads, g.tail, q, world);
        }
        const uint64_t flexible = tails + std::min<uint64_t>(heads, uncovered_heads);
        uint64_t other_room = 0;
        if (q != r) {
            const uint32_t restore = owner_pages(restore_start, restore_count, q, world);
            const uint32_t reserved = restore + demand.placement.strict_for_owner(q, world);
            if (free_by_owner[q] > reserved) other_room = free_by_owner[q] - reserved;
        }
        competing += flexible - std::min(flexible, other_room);
    }
    return competing;
}

bool strict_capacity_fits(const std::vector<uint32_t>& free_by_owner, const KvDemand& demand, const uint32_t* reusable,
                          uint64_t replicas, uint32_t restore_start, uint32_t restore_count) {
    const uint32_t world = uint32_t(free_by_owner.size());
    for (uint32_t r = 0; r < std::min(world, kHeadPages); ++r) {
        const uint32_t strict = demand.placement.strict_for_owner(r, world);
        const uint32_t reserve = owner_pages(restore_start, restore_count, r, world);
        if (!strict && !reserve) continue;
        const uint64_t available = free_by_owner[r] + reusable[r];
        if (strict + reserve > available) return false;
        // The common case fits even if all flexible growth lands here.
        if (demand.growth <= available || demand.range_count <= 1) continue;
        for (uint32_t last = 0; last < demand.range_count; ++last) {
            const auto& g = demand.ranges[last];
            if (!g.sharded_heads || !owner_pages(g.first, g.heads, r, world)) continue;
            if (strict + reserve + competing_shards(free_by_owner, demand, r, last, replicas, restore_start, restore_count) >
                available) return false;
        }
    }
    return true;
}

// The live allocator and the quote select the same owner victim and peel its subtree
// in the same order. Only the view of which nodes still exist and are pinned differs.
template<class Present, class Leaf, class CanPeel>
const PrefixNode* shard_victim(const SchedEngine& eng, uint32_t owner, uint64_t safe,
                               Present present, Leaf leaf, CanPeel can_peel) {
    const auto& nodes = eng.prefix_cache.nodes;
    const auto& pool = eng.kv_pool;
    auto priority = [&](const PrefixNode& n) { return std::make_tuple(!leaf(n), n.lru_tick, n.node_id); };
    const PrefixNode* target = nullptr;
    for (const auto& entry : nodes) {
        const auto& n = *entry.second;
        const uint32_t p = n.kv_phys_page;
        if (!present(n) || p >= pool.sharded_pages || !page_reusable(pool, n, safe) ||
            (owner != SCHED_INVALID_SLOT && p % pool.world_size != owner) || !can_peel(n)) continue;
        if (!target || priority(n) < priority(*target)) target = &n;
    }
    while (target && !leaf(*target)) {
        const PrefixNode* child = nullptr;
        for (auto id : target->children) {
            const auto& n = *nodes.at(id);
            if (present(n) && (!child || priority(n) < priority(*child))) child = &n;
        }
        target = child;
    }
    return target;
}
#endif

// Global LRU prefers a completed epoch, then the oldest tick, then the lowest node id.
template<class Eligible>
const PrefixNode* oldest_leaf(const PrefixTreeCache& cache, uint64_t safe, Eligible eligible) {
    auto priority = [safe](const PrefixNode& n) {
        return std::make_tuple(n.last_use_epoch > safe, n.lru_tick, n.node_id);
    };
    const PrefixNode* victim = nullptr;
    for (const auto& entry : cache.nodes) {
        const auto& n = *entry.second;
        if (eligible(n) && (!victim || priority(n) < priority(*victim))) victim = &n;
    }
    return victim;
}

struct CapacityQuote {
    SchedEngine& eng;
    PrefixTreeCache& cache;
    const KvPagePool& pool;
    std::vector<uint32_t>& free_by_owner;
    uint32_t free_shards;
    uint32_t replicas;
    uint32_t next_page = 0;
#if KIMI_PARTIAL_TIP_CACHE
    // CoW reads the copied tip's KDA root before later growth. Its fence can still be outstanding.
    bool removed_tip[std::extent_v<decltype(PrefixTreeCache::tips)>]{};
    const PartialTip* copy_source = nullptr;
#endif

    explicit CapacityQuote(SchedEngine& e)
        : eng(e), cache(e.prefix_cache), pool(e.kv_pool), free_by_owner(cache.quote_free),
          free_shards(pool.free_count() - pool.repl_free.size()), replicas(pool.repl_free.size()) {
        for (uint32_t r = 0; r < pool.world_size; ++r) free_by_owner[r] = pool.free_count_for_owner(r);
        for (const auto& entry : cache.nodes) {
            const auto& n = *entry.second;
            state(n) = {uint32_t(n.children.size()), n.pin_count, UINT32_MAX};
        }
#if KIMI_PARTIAL_TIP_CACHE && KIMI_REPL_HEAD_DEMOTE
        refresh_tip_pins(e);
#endif
    }

    QuoteNode& state(const PrefixNode& n) const { return cache.quote_nodes[pool.index(n.kv_phys_page)]; }

    bool pinned(const PrefixNode& n) const {
        return state(n).pins || state(n).publish_at <= next_page;
    }

    void recycle(uint32_t page) {
        if (page & SCHED_PAGE_REPL_BIT) ++replicas;
        else {
            ++free_by_owner[page % pool.world_size];
            ++free_shards;
        }
    }

    void remove_leaf(const PrefixNode& n) {
        if (page_reusable(pool, n, eng.completed_epoch)) recycle(n.kv_phys_page);
        state(n).children = SCHED_INVALID_SLOT;
        if (n.parent_id) --state(*cache.nodes.at(n.parent_id)).children;
    }

#if KIMI_PARTIAL_TIP_CACHE
    void remove_tip(const PartialTip& tip, bool release_page = true) {
        removed_tip[&tip - cache.tips] = true;
        if (release_page) recycle(tip.page);
        if (tip.parent) --state(*cache.nodes.at(tip.parent)).pins;
    }

    bool available_tip(const PartialTip& t) const {
        return &t != copy_source && !removed_tip[&t - cache.tips];
    }

    template<class Eligible>
    bool evict_tip(Eligible eligible) {
        const auto* victim = oldest_ready_tip_if(&eng, [&](const PartialTip& t) {
            return available_tip(t) && eligible(t);
        });
        if (victim) remove_tip(*victim);
        return victim != nullptr;
    }

    void acquire_tip(const TipPlan& plan) {
        if (plan.transfer) {
            remove_tip(*plan.tip, false);
            return;
        }
        copy_source = plan.tip;
        if (plan.shard_owner != SCHED_INVALID_SLOT) {
            --free_by_owner[plan.shard_owner];
            --free_shards;
        } else {
            if (plan.replica_donor) remove_tip(*plan.replica_donor);
            if (plan.replica_leaf) remove_leaf(*cache.nodes.at(plan.replica_leaf));
            --replicas;
        }
    }
#endif

    // A known replay block can fund its own replacement until it is published.
    // Unknown output tokens can follow any matching continuation below the known prefix.
    void reserve_path(uint64_t parent, uint32_t first, const uint32_t* tokens, uint32_t known,
                      uint64_t end, bool incumbent, [[maybe_unused]] bool tip_derived, const prefix::Images* images) {
        const uint32_t blocks = uint32_t(end >> SCHED_PAGE_SHIFT);
        auto mark = [&](const PrefixNode& n, uint32_t block) {
            auto& at = state(n).publish_at;
            at = std::min(at, incumbent ? 0u : block + 1);
        };
        uint32_t b = first;
        for (; b < std::min(blocks, known / SCHED_PAGE_TOKENS); ++b) {
            const auto* n = find_exact_child(cache, parent, tokens + size_t(b) * SCHED_PAGE_TOKENS,
                                             eng.cfg.model_precision_id, images, b);
            if (!n) return;
#if KIMI_PARTIAL_TIP_CACHE
            if (!incumbent && (tip_derived || n->tip_derived)) return; // private recomputation stops publication here
#endif
            mark(*n, b);
            parent = n->node_id;
        }
        if (b >= blocks) return;
        auto& pending = cache.quote_paths;
        pending.clear();
        auto push = [&](const PrefixNode& n) {
            const uint32_t partial = known % SCHED_PAGE_TOKENS;
            if (b == known / SCHED_PAGE_TOKENS && partial &&
                std::memcmp(n.tokens, tokens + size_t(b) * SCHED_PAGE_TOKENS, partial * sizeof(*tokens))) return;
            pending.emplace_back(&n, b);
        };
        if (parent) for (auto id : cache.nodes.at(parent)->children) push(*cache.nodes.at(id));
        else for (const auto& entry : cache.nodes) if (!entry.second->parent_id) push(*entry.second);
        while (!pending.empty()) {
            auto [n, depth] = pending.back();
            pending.pop_back();
#if KIMI_PARTIAL_TIP_CACHE
            if (!incumbent && (tip_derived || n->tip_derived)) continue;
#endif
            mark(*n, depth);
            if (depth + 1 < blocks)
                for (auto id : n->children) pending.emplace_back(cache.nodes.at(id).get(), depth + 1);
        }
    }

    bool evict_leaf(bool replica_only) {
#if KIMI_PARTIAL_TIP_CACHE
        if (evict_tip([&](const PartialTip& t) { return !replica_only || (t.page & SCHED_PAGE_REPL_BIT); })) return true;
#endif
        const auto* n = oldest_leaf(cache, eng.completed_epoch, [&](const PrefixNode& node) {
            return state(node).children == 0 && !pinned(node) &&
                   (!replica_only || ((node.kv_phys_page & SCHED_PAGE_REPL_BIT) &&
                    page_reusable(pool, node, eng.completed_epoch)));
        });
        if (n) remove_leaf(*n);
        return n != nullptr;
    }

#if KIMI_REPL_HEAD_DEMOTE
    bool can_peel(const PrefixNode& n) const {
        if (state(n).publish_at <= next_page) return false;
#if KIMI_PARTIAL_TIP_CACHE
        // Dropping a ready tip reduces pin_count and ready_tip_pins equally. Acquired
        // paths (including a copied tip's ancestors) are protected by publish_at above.
        return shard_pins_allow_eviction(cache, n);
#else
        return !n.pin_count;
#endif
    }

    bool evict_shard(uint32_t owner) {
#if KIMI_PARTIAL_TIP_CACHE
        if (evict_tip([&](const PartialTip& t) {
            return t.page < pool.sharded_pages && (owner == SCHED_INVALID_SLOT || t.page % pool.world_size == owner);
        })) return true;
#endif
        const auto* n = shard_victim(eng, owner, eng.completed_epoch,
            [&](const PrefixNode& node) { return state(node).children != SCHED_INVALID_SLOT; },
            [&](const PrefixNode& node) { return state(node).children == 0; },
            [&](const PrefixNode& node) { return can_peel(node); });
        if (!n) return false;
#if KIMI_PARTIAL_TIP_CACHE
        if (pinned(*n)) return evict_tip([&](const PartialTip& t) { return t.parent == n->node_id; });
#endif
        remove_leaf(*n);
        return true;
    }
#endif

    bool allocate(uint32_t logical, bool wants_replica, bool strict) {
        const uint32_t owner = logical % pool.world_size;
        for (;;) {
            if (wants_replica) {
                if (!replicas && eng.repl_head_evict && pool.total_pages > pool.sharded_pages) evict_leaf(true);
                if (replicas) {
                    --replicas;
                    return true;
                }
            }
            if (free_by_owner[owner] || (!strict && free_shards)) {
                uint32_t r = owner;
                while (!free_by_owner[r]) r = (r + 1) % pool.world_size;
                --free_by_owner[r];
                --free_shards;
                return true;
            }
#if KIMI_REPL_HEAD_DEMOTE
            if (!evict_shard(strict ? owner : SCHED_INVALID_SLOT)) return false;
#else
            if (!evict_leaf(false)) return false;
#endif
        }
    }

    bool grow(uint32_t first, uint32_t pages, bool sharded_heads, bool incoming) {
        for (uint32_t b = first; b < pages; ++b) {
            const bool head = b < kHeadPages;
            if (!allocate(b, head && !sharded_heads, head && sharded_heads && KIMI_REPL_HEAD_DEMOTE)) return false;
            if (incoming) next_page = b + 1;
        }
        return true;
    }
};

// Invariant: the quote returns OK only if the simulated allocation sequence succeeds.
// Free counts, child counts, tip releases and publication pins advance together. A page
// exposed by eviction can only satisfy an allocation at or after that eviction.
bool capacity_fits(SchedEngine& eng, const uint32_t* prompt, uint32_t len, uint64_t end,
                   uint32_t restore, uint32_t context_limit, bool lookup,
                   uint32_t restore_start = SCHED_INVALID_SLOT) {
    const int64_t capacity = shard_capacity(eng);
    if (capacity < 0) return false;
    CapacityQuote quote(eng);
    uint32_t hit = 0, attached = 0;
    bool tip_derived = false;
    KvDemand demand{};
    if (lookup && len > 1) {
#if KIMI_PARTIAL_TIP_CACHE
        TipPlan plan{};
        hit = lookup_chain(&eng, prompt, len, plan) + 1;
        if (plan.tip) {
            quote.acquire_tip(plan);
            hit = plan.tip->blocks;
            attached = hit + 1;
        }
        tip_derived = plan.tip || (hit && eng.prefix_cache.match_scratch[hit - 1]->tip_derived);
#else
        const uint32_t limit = std::min(len - 1, prefill_dynk::cache_limit(eng.dynk_prefill, len));
        hit = walk_prefix(&eng, prompt, limit >> SCHED_PAGE_SHIFT, len) + 1;
#endif
    }
    attached = std::max(attached, hit);
    uint64_t parent = 0;
    for (uint32_t i = 0; i < hit; ++i) {
        const auto& n = *eng.prefix_cache.match_scratch[i];
        quote.state(n).publish_at = 0;
        parent = n.node_id;
    }
    quote.reserve_path(parent, hit, prompt, len, end, false, tip_derived, eng.acquire_images.get());
    const bool sharded_heads = len > kHeadPages * SCHED_PAGE_TOKENS;
    demand.add(page_count(end), attached, sharded_heads);
    const bool incoming_growth = demand.range_count != 0;
    for (const auto& seq : eng.seqs) {
        if (seq.state == SCHED_SEQ_FREE || seq.state == SCHED_SEQ_RETIRED) continue;
        const uint64_t last = token_end(context_limit, seq.prompt_len, seq.max_new_tokens);
        if (!seq.no_prefix_publish)
            quote.reserve_path(seq.prefix_tip_node, seq.prefix_cached_blocks, seq.tokens.data(), seq.tokens.size(),
                               last, true, false, seq.images.get());
        demand.add(page_count(last), seq.kv_pages.size(), seq.sharded_heads);
    }
#if KIMI_REPL_HEAD_DEMOTE
    demand.growth += restore;
    if (demand.range_count > 1 || (restore && demand.range_count)) {
        uint32_t reusable[kHeadPages]{};
        for (const auto& entry : eng.prefix_cache.nodes) {
            const auto& n = *entry.second;
            const auto p = n.kv_phys_page, r = p % eng.kv_pool.world_size;
            if (p < eng.kv_pool.sharded_pages && r < kHeadPages && quote.can_peel(n) &&
                quote.state(n).publish_at == UINT32_MAX && page_reusable(eng.kv_pool, n, eng.completed_epoch)) ++reusable[r];
        }
#if KIMI_PARTIAL_TIP_CACHE
        for (const auto& t : eng.prefix_cache.tips) {
            const auto r = t.page % eng.kv_pool.world_size;
            if (quote.available_tip(t) && t.page < eng.kv_pool.sharded_pages && r < kHeadPages &&
                tip_evictable(&eng, t)) ++reusable[r];
        }
#endif
        if (!strict_capacity_fits(quote.free_by_owner, demand, reusable, quote.replicas, restore_start,
                                  restore_start == SCHED_INVALID_SLOT ? 0 : restore)) return false;
    }
    // prepare_restore fills each deficient owner in rank order before taking the span.
    if (restore_start != SCHED_INVALID_SLOT) {
        for (uint32_t r = 0; r < eng.kv_pool.world_size; ++r) {
            const uint32_t need = owner_pages(restore_start, restore, r, eng.kv_pool.world_size);
            while (quote.free_by_owner[r] < need)
                if (!quote.evict_shard(r)) return false;
        }
    }
#endif
    for (uint32_t i = 0; i < restore; ++i) {
        const bool strict = restore_start != SCHED_INVALID_SLOT;
        if (!quote.allocate(strict ? restore_start + i : i, false, strict)) return false;
    }
    quote.next_page = attached;
    // Acquire allocates its first missing page immediately (a partial hit already owns it).
    if (incoming_growth && attached == hit) {
        auto& g = demand.ranges[0];
        if (!quote.grow(g.first, g.first + 1, g.sharded_heads, true)) return false;
        ++g.first;
        if (g.heads) --g.heads;
        else --g.tail;
    }
    // A peer may need its remaining heads before another sequence's shard pressure
    // exposes a replica. Spend replica-eligible heads first, then strict heads, then tails.
    for (bool sharded : {false, true}) {
        for (uint32_t i = 0; i < demand.range_count; ++i) {
            const auto& g = demand.ranges[i];
            if (g.sharded_heads == sharded && !quote.grow(g.first, g.first + g.heads, sharded, incoming_growth && i == 0))
                return false;
        }
    }
    for (uint32_t i = 0; i < demand.range_count; ++i) {
        const auto& g = demand.ranges[i];
        const uint32_t first = g.first + g.heads;
        if (!quote.grow(first, first + g.tail, g.sharded_heads, incoming_growth && i == 0)) return false;
    }
    return eng.kv_pool.sharded_pages - quote.free_shards <= uint64_t(capacity);
}

}  // namespace

#if KIMI_PARTIAL_TIP_CACHE
static void drop_ready_tip(SchedEngine* eng, PartialTip& tip) {
    if (tip.parent) --eng->prefix_cache.nodes.at(tip.parent)->pin_count;
    eng->kv_pool.release_immediate(tip.page, true);
    eng->kda_pool.release_immediate(tip.slot, true);
    tip.images.reset();
    tip.length = 0;
}

static uint32_t alloc_tip_copy(SchedEngine* eng, const TipPlan& plan, bool long_prompt) {
    auto& pool = eng->kv_pool;
    if (plan.shard_owner != SCHED_INVALID_SLOT) {
        const uint32_t page = pool.alloc_page_for_owner(plan.shard_owner, true);
        if (page != SCHED_INVALID_SLOT && (plan.tip->page & SCHED_PAGE_REPL_BIT) && plan.tip->blocks < kHeadPages) {
            if (long_prompt) ++pool.head_long_prompt;
            else ++pool.head_sharded_fallbacks;
        }
        return page;
    }
    if (plan.replica_donor) {
        drop_ready_tip(eng, *plan.replica_donor);
        ++eng->repl_head_evictions;
    } else if (plan.replica_leaf) {
        if (!prefix_cache_evict_leaf(eng, plan.replica_leaf)) return SCHED_INVALID_SLOT;
        eng->reclaim_all(eng->completed_epoch);
        ++eng->repl_head_evictions;
    }
    return pool.repl_free.empty() ? SCHED_INVALID_SLOT : pool.alloc_page_for_logical(plan.tip->blocks);
}

static bool copy_tip_page(SchedEngine* eng, const PartialTip& tip, uint32_t dst) {
    const uint32_t world = eng->kv_pool.world_size;
    uint32_t src_local = 0, dst_local = 0;
    if (!eng->cfg.allocate_gpu_slabs ||
        !sched_page_decode_local(dst, tip.blocks, eng->cfg.rank, world, true, &dst_local)) return true;
    if (!sched_page_decode_local(tip.page, tip.blocks, eng->cfg.rank, world, true, &src_local)) return false;
    const auto& plan = eng->physical_plan;
    auto copy_rows = [&](void* slab, size_t page_bytes) {
        auto* base = static_cast<uint8_t*>(slab);
        const size_t pitch = page_bytes / eng->cfg.num_mla_layers;
        const size_t width = (pitch / SCHED_PAGE_TOKENS) * tip.length;
        return cudaMemcpy2DAsync(base + dst_local * page_bytes, pitch, base + src_local * page_bytes, pitch,
                                 width, eng->cfg.num_mla_layers, cudaMemcpyDeviceToDevice, nullptr) == cudaSuccess;
    };
    void* mla = eng->d_mla_kv_slab_fp8 ? static_cast<void*>(eng->d_mla_kv_slab_fp8) : eng->d_mla_kv_slab;
    const size_t layers = eng->cfg.num_mla_layers;
    const bool ok = copy_rows(mla, plan.local_mla_page_bytes) && copy_rows(eng->d_dsa_kv_slab, plan.local_dsa_page_bytes) &&
                    cudaMemcpyAsync(eng->d_kv_page_bounds + dst_local * layers, eng->d_kv_page_bounds + src_local * layers,
                                    plan.local_bounds_page_bytes, cudaMemcpyDeviceToDevice, nullptr) == cudaSuccess;
    return cudaStreamSynchronize(nullptr) == cudaSuccess && ok;
}
#endif

SchedPrefixMatch prefix_cache_lookup_and_pin(
    SchedEngine* eng, SequenceState& seq, const uint32_t* prompt_tokens, uint32_t prompt_len)
{
    SchedPrefixMatch res{};
    res.kda_ckpt_slot = SCHED_INVALID_SLOT;
#if KIMI_PARTIAL_TIP_CACHE
    if (!eng || !prompt_tokens || prompt_len < 2u) return res;
#else
    if (!eng || !prompt_tokens || prompt_len < SCHED_PAGE_TOKENS) return res;
#endif

    // Never match all prompt_len tokens if prompt_len is an exact multiple of 256 — leave at least
    // 1 token OR match full blocks up to (prompt_len - 1) / 256 so the final prompt token always
    // executes to produce the first next-token logit cleanly (matching standard LM serving)!
#if KIMI_PARTIAL_TIP_CACHE
    TipPlan plan{};
    int32_t deepest_kda_idx = lookup_chain(eng, prompt_tokens, prompt_len, plan);
#else
    uint32_t max_blocks = (prompt_len > 1u) ? ((prompt_len - 1u) >> SCHED_PAGE_SHIFT) : 0u;
#if KIMI_TURBO_PREFILL_DYNK
    max_blocks = std::min(max_blocks, prefill_dynk::cache_limit(eng->dynk_prefill, prompt_len) >> SCHED_PAGE_SHIFT);
#endif
    int32_t deepest_kda_idx = walk_prefix(eng, prompt_tokens, max_blocks, prompt_len);
#endif
    uint64_t tick = ++eng->prefix_cache.tick;
    auto& matched_nodes = eng->prefix_cache.match_scratch;

#if KIMI_PARTIAL_TIP_CACHE
    const bool transfer = plan.transfer;
    auto* partial = plan.tip;
    uint32_t private_page = SCHED_INVALID_SLOT;
    if (partial && !transfer) {
        private_page = alloc_tip_copy(eng, plan, seq.sharded_heads);
        if (private_page == SCHED_INVALID_SLOT) {
            eng->note_fault(SCHED_ERR_STATE);
            return res;
        }
        if (!copy_tip_page(eng, *partial, private_page)) {
            eng->note_fault(SCHED_ERR_CUDA);  // quarantine the destination on a failed DMA fence
            return res;
        }
    }
    seq.tip_derived = partial || (deepest_kda_idx >= 0 && matched_nodes[deepest_kda_idx]->tip_derived);
    if (partial) deepest_kda_idx = int32_t(partial->blocks) - 1;
#endif
    uint64_t cur_parent = 0ull;
    if (deepest_kda_idx >= 0) {
        const uint32_t n_pin = uint32_t(deepest_kda_idx) + 1u;
        for (uint32_t b = 0u; b < n_pin; b++) {
            PrefixNode* node = matched_nodes[b];
            node->pin_count++;
            node->lru_tick = tick;
            if (eng->current_epoch > node->last_use_epoch) node->last_use_epoch = eng->current_epoch;
            eng->kv_pool.retain(node->kv_phys_page, false);
            seq.append_page(node->kv_phys_page);
            seq.pinned_prefix_nodes.push_back(node->node_id);
            cur_parent = node->node_id;
        }
        PrefixNode* tip    = matched_nodes[deepest_kda_idx];
        res.matched_blocks = n_pin;
        res.matched_tokens = n_pin * SCHED_PAGE_TOKENS;
        res.kda_ckpt_slot  = tip->kda_ckpt_slot;
        res.cache_node_id  = tip->node_id;
    }

#if KIMI_PARTIAL_TIP_CACHE
    if (partial) {
        seq.append_page(transfer ? partial->page : private_page);
        res.matched_tokens += partial->length;
        res.kda_ckpt_slot = partial->slot;
        if (transfer) {
            eng->kv_pool.in_prefix_cache[eng->kv_pool.index(partial->page)] = 0u;
            eng->kda_pool.in_prefix_cache[partial->slot] = 0u;
            seq.kda_root_slot = partial->slot;
            if (partial->parent) --matched_nodes[partial->blocks - 1u]->pin_count;
            partial->images.reset();
            partial->length = 0;
        } else {
            partial->tick = tick;
        }
    }
#endif
    seq.prefix_tip_node      = cur_parent;
    seq.prefix_cached_blocks = res.matched_blocks;
    return res;
}

void prefix_cache_unpin_seq(SchedEngine* eng, SequenceState& seq, uint64_t retire_epoch) {
    if (!eng) return;
    for (uint64_t nid : seq.pinned_prefix_nodes) {
        auto it = eng->prefix_cache.nodes.find(nid);
        if (it != eng->prefix_cache.nodes.end()) {
            if (retire_epoch > it->second->last_use_epoch) {
                it->second->last_use_epoch = retire_epoch;
            }
            if (it->second->pin_count > 0u) {
                it->second->pin_count--;
            }
        }
    }
    seq.pinned_prefix_nodes.clear();
    seq.prefix_tip_node = 0ull;
    seq.prefix_cached_blocks = 0u;
}

namespace {

// Rebuilds the scan topology: roots by ascending id, then children in insertion order.
void scan_rebuild_topology(PrefixTreeCache& c) {
    KdaReclaimScan& s = c.reclaim_scan;
    s.valid = false;
    s.roots.clear();
    s.order.clear();
    s.depth.clear();
    s.parent_idx.clear();
    for (const auto& kv : c.nodes) {
        if (kv.second->parent_id == 0ull) s.roots.push_back(kv.first);
    }
    std::sort(s.roots.begin(), s.roots.end());
    auto push = [&s](PrefixNode* n, uint32_t d, uint32_t parent) {
        n->scan_idx = static_cast<uint32_t>(s.order.size());
        s.order.push_back(n);
        s.depth.push_back(d);
        s.parent_idx.push_back(parent);
    };
    for (uint64_t rid : s.roots) {
        auto it = c.nodes.find(rid);
        if (it != c.nodes.end()) push(it->second.get(), 1u, SCHED_INVALID_SLOT);
    }
    for (size_t i = 0u; i < s.order.size(); i++) {
        const uint32_t d = s.depth[i];
        for (uint64_t cid : s.order[i]->children) {
            auto it = c.nodes.find(cid);
            if (it != c.nodes.end()) push(it->second.get(), d + 1u, static_cast<uint32_t>(i));
        }
    }
    s.valid = true;
}

// Fills the cache's reclaim scan for the current tree: each node's depth, the depth and index of its deepest
// checkpointed proper ancestor, the depth of the checkpoint below it (on a fork the farthest first checkpoint across
// the children) and the branch checkpoint marks. A branch checkpoint is the deepest checkpoint at or above a node
// with two or more children: every request that diverges there resumes from it. `fork_parent` is a node about to
// get one more child and counts as a fork. Only the topology (parents before children) is kept between scans;
// the victim choice below is a total order, so it does not depend on that order.
bool scan_tree(PrefixTreeCache& c, uint64_t fork_parent) {
    KdaReclaimScan& s = c.reclaim_scan;
    try {
        if (!s.valid || s.order.size() != c.nodes.size()) scan_rebuild_topology(c);
        const size_t n = s.order.size();
        s.prev_ckpt_depth.resize(n);
        s.ckpt_anc.resize(n);
        s.next_ckpt.assign(n, 0u);
        s.below.assign(n, 0u);
        s.branch.assign(n, 0u);
    } catch (const std::bad_alloc&) {
        s.valid = false;
        return false;
    }
    const size_t n = s.order.size();
    for (size_t i = 0u; i < n; i++) {
        const uint32_t pi = s.parent_idx[i];
        if (pi == SCHED_INVALID_SLOT) {
            s.prev_ckpt_depth[i] = 0u;
            s.ckpt_anc[i] = SCHED_INVALID_SLOT;
        } else if (s.order[pi]->kda_ckpt_slot != SCHED_INVALID_SLOT) {
            s.prev_ckpt_depth[i] = s.depth[pi];
            s.ckpt_anc[i] = pi;
        } else {
            s.prev_ckpt_depth[i] = s.prev_ckpt_depth[pi];
            s.ckpt_anc[i] = s.ckpt_anc[pi];
        }
    }
    for (size_t r = n; r > 0u; r--) {
        const size_t i = r - 1u;
        const bool has_ckpt = (s.order[i]->kda_ckpt_slot != SCHED_INVALID_SLOT);
        const uint32_t first = has_ckpt ? s.depth[i] : s.next_ckpt[i];
        const uint32_t pi = s.parent_idx[i];
        if (pi == SCHED_INVALID_SLOT) continue;
        if (first > s.next_ckpt[pi]) s.next_ckpt[pi] = first;
        s.below[pi] += s.below[i] + (has_ckpt ? 1u : 0u);
    }
    s.fork_ckpt = SCHED_INVALID_SLOT;
    for (size_t i = 0u; i < n; i++) {
        const PrefixNode* u = s.order[i];
        const bool forking = (u->node_id == fork_parent);
        if (u->children.size() + (forking ? 1u : 0u) < 2u) continue;
        const uint32_t anc = (u->kda_ckpt_slot != SCHED_INVALID_SLOT) ? static_cast<uint32_t>(i) : s.ckpt_anc[i];
        if (anc == SCHED_INVALID_SLOT) continue;
        s.branch[anc] = 1u;
        if (forking) s.fork_ckpt = anc;
    }
    return true;
}

// Keeps the scan topology current for a node just added to the tree (its parent is already in it). The scan is
// invalid while it is being extended, so a failed allocation leaves it to be rebuilt by the next reclaim and does
// not fail the publication.
void scan_add_node(PrefixTreeCache& c, PrefixNode* n) noexcept {
    KdaReclaimScan& s = c.reclaim_scan;
    if (!s.valid) return;
    s.valid = false;
    uint32_t pi = SCHED_INVALID_SLOT;
    if (n->parent_id != 0ull) {
        auto it = c.nodes.find(n->parent_id);
        if (it == c.nodes.end() || it->second->scan_idx >= s.order.size() ||
            s.order[it->second->scan_idx] != it->second.get()) {
            return;
        }
        pi = it->second->scan_idx;
    }
    try {
        s.order.push_back(n);
        s.depth.push_back(pi == SCHED_INVALID_SLOT ? 1u : s.depth[pi] + 1u);
        s.parent_idx.push_back(pi);
    } catch (const std::bad_alloc&) {
        return;
    }
    n->scan_idx = static_cast<uint32_t>(s.order.size() - 1u);
    s.valid = true;
}

// The checkpoint's slot is owned by the prefix cache alone (no sequence root shares it) and is not `exclude_slot`.
bool cache_owned(const SchedEngine* eng, const PrefixNode* u, uint32_t exclude_slot) {
    const uint32_t slot = u->kda_ckpt_slot;
    return slot != SCHED_INVALID_SLOT && slot < eng->kda_pool.total_slots && slot != exclude_slot &&
           eng->kda_pool.in_prefix_cache[slot] != 0u && eng->kda_pool.refcount[slot] == 1u;
}

// No GPU work that may still read the slot is pending, so a detach frees it at once.
bool slot_ready(const SchedEngine* eng, const PrefixNode* u, uint64_t safe_ep) {
    return std::max(u->last_use_epoch, eng->kda_pool.last_gpu_use_epoch[u->kda_ckpt_slot]) <= safe_ep;
}

// Interior thinning over a fresh scan: a ready checkpoint with a checkpoint below it, smallest gap (next - prev
// depth) first, ties by node id. `cur_seq` protects its tip and its two most recent checkpoints. Without
// `with_branches` branch checkpoints are skipped. With it they rank last, and a branch checkpoint stays eligible
// after the checkpoints below it are gone: an unpinned descendant may be detached first, and the pin a live
// sequence holds on the branch would otherwise leave its slot unreclaimable.
PrefixNode* pick_interior(const SchedEngine* eng, uint64_t safe_ep, const SequenceState* cur_seq,
                          uint32_t exclude_slot, bool with_branches) {
    const KdaReclaimScan& s = eng->prefix_cache.reclaim_scan;
    uint64_t protected_ids[3] = {0ull, 0ull, 0ull};
    if (cur_seq) {
        protected_ids[0] = cur_seq->prefix_tip_node;
        uint32_t n_prot = 0u;
        for (auto rit = cur_seq->pinned_prefix_nodes.rbegin();
             rit != cur_seq->pinned_prefix_nodes.rend() && n_prot < 2u; ++rit) {
            auto it = eng->prefix_cache.nodes.find(*rit);
            if (it != eng->prefix_cache.nodes.end() && it->second->kda_ckpt_slot != SCHED_INVALID_SLOT) {
                protected_ids[1u + n_prot++] = it->second->node_id;
            }
        }
    }
    PrefixNode* victim = nullptr;
    bool best_branch = true;
    uint32_t best_gap = std::numeric_limits<uint32_t>::max();
    uint64_t best_nid = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0u; i < s.order.size(); i++) {
        PrefixNode* u = s.order[i];
        if (!cache_owned(eng, u, exclude_slot) || !slot_ready(eng, u, safe_ep)) continue;
        if (cur_seq && (u->node_id == protected_ids[0] || u->node_id == protected_ids[1] ||
                        u->node_id == protected_ids[2])) {
            continue;
        }
        const bool branch = (s.branch[i] != 0u);
        const bool interior = (s.next_ckpt[i] > s.depth[i]);
        if (branch ? !with_branches : !interior) continue;
        const uint32_t gap = interior ? s.next_ckpt[i] - s.prev_ckpt_depth[i] : std::numeric_limits<uint32_t>::max();
        if (std::tie(branch, gap, u->node_id) < std::tie(best_branch, best_gap, best_nid)) {
            best_branch = branch;
            best_gap    = gap;
            best_nid    = u->node_id;
            victim      = u;
        }
    }
    return victim;
}

// Oldest unpinned checkpoint (lru_tick, ties by node id) over a fresh scan, ready slots first; `ready_only` skips
// slots that GPU work may still read. Unless `with_deferred`, two kinds wait for tier 4: the checkpoint at the fork
// being registered, and the last checkpoint below a pinned non-branch checkpoint whose slot is still being read
// (detaching it would leave that checkpoint without a descendant, and a pinned one is then never reclaimable).
PrefixNode* pick_unpinned(const SchedEngine* eng, uint64_t safe_ep, uint32_t exclude_slot, bool ready_only,
                          bool with_deferred) {
    const KdaReclaimScan& s = eng->prefix_cache.reclaim_scan;
    PrefixNode* victim = nullptr;
    bool best_late = true;
    uint64_t best_tick = std::numeric_limits<uint64_t>::max();
    uint64_t best_nid  = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0u; i < s.order.size(); i++) {
        PrefixNode* u = s.order[i];
        if (u->pin_count != 0u || !cache_owned(eng, u, exclude_slot)) continue;
        const bool late = !slot_ready(eng, u, safe_ep);
        if (late && ready_only) continue;
        if (!with_deferred) {
            if (i == s.fork_ckpt) continue;
            const uint32_t a = s.ckpt_anc[i];
            if (a != SCHED_INVALID_SLOT && s.below[a] == 1u && s.branch[a] == 0u && s.order[a]->pin_count != 0u &&
                cache_owned(eng, s.order[a], SCHED_INVALID_SLOT) && !slot_ready(eng, s.order[a], safe_ep)) {
                continue;
            }
        }
        if (std::tie(late, u->lru_tick, u->node_id) < std::tie(best_late, best_tick, best_nid)) {
            best_late = late;
            best_tick = u->lru_tick;
            best_nid  = u->node_id;
            victim    = u;
        }
    }
    return victim;
}

// Detaches only the KDA checkpoint: KV page, pins and the radix tree stay intact.
void detach_kda_ckpt(SchedEngine* eng, PrefixNode* u, bool thinned) {
    const uint32_t old_slot   = u->kda_ckpt_slot;
    const uint64_t eff_use_ep = std::max(u->last_use_epoch, eng->kda_pool.last_gpu_use_epoch[old_slot]);
    u->kda_ckpt_slot = SCHED_INVALID_SLOT;
#if KIMI_PREFILL_SUPERCHUNK
    if (eng->prefix_cache.staged_seq != SCHED_INVALID_SEQ && eff_use_ep <= eng->completed_epoch && eng->kda_pool.retired.empty()) {
        // The synchronized pass can return this slot in the same order as queue + immediate reclaim.
        eng->kda_pool.last_gpu_use_epoch[old_slot] = eff_use_ep;
        eng->kda_pool.release_immediate(old_slot, true);
    } else
#endif
    eng->kda_pool.release_safe(old_slot, eff_use_ep, true);
    eng->reclaim_all(eng->completed_epoch);
    if (thinned) {
        eng->prefix_cache.last_thinned_node_id = u->node_id;
        eng->prefix_cache.total_thinned_kda_ckpts++;
    }
}

// Walks the blocks a registration is about to add, from the sequence's tip node. Returns whether the registration
// can store a new checkpoint: false when its last block will not be registered (token or page list too short) or
// already exists with a checkpoint, which the registration keeps. `fork_parent` gets the node the first new block
// hangs under (0 when every block already exists).
bool tip_takes_new_ckpt(const SchedEngine* eng, const SequenceState& seq, uint32_t completed_blocks,
                        uint64_t* fork_parent) {
    *fork_parent = 0ull;
    uint64_t parent = seq.prefix_tip_node;
    const PrefixNode* last = nullptr;
    for (uint32_t b = seq.prefix_cached_blocks; b < completed_blocks; b++) {
        if (b >= seq.kv_pages.size() || size_t(b + 1u) * SCHED_PAGE_TOKENS > seq.tokens.size()) return false;
        last = find_exact_child(eng->prefix_cache, parent, seq.tokens.data() + size_t(b) * SCHED_PAGE_TOKENS,
                                eng->cfg.model_precision_id, seq.images.get(), b);
        if (!last) {
            *fork_parent = parent;
            return true;
        }
#if KIMI_PARTIAL_TIP_CACHE
        if ((seq.tip_derived || last->tip_derived) && last->kv_phys_page != seq.kv_pages[b]) return false;
#endif
        parent = last->node_id;
    }
    return last && last->kda_ckpt_slot == SCHED_INVALID_SLOT;
}

}  // namespace

bool prefix_cache_evict_leaf(SchedEngine* eng, uint64_t victim_id) {
    auto it = eng->prefix_cache.nodes.find(victim_id);
    if (it == eng->prefix_cache.nodes.end()) return false;
    // Queue the retirements of the references that drop to zero first, the only step that can fail (host allocation):
    // on failure nothing has changed. The releases below then do not queue again. Same entries as release_safe queues.
    const PrefixNode& v = *it->second;
#if KIMI_PARTIAL_TIP_CACHE
    if (v.pin_count || !v.children.empty()) return false;
#endif
    KvPagePool& kv = eng->kv_pool;
    KdaSlabPool& kda = eng->kda_pool;
    const uint32_t kv_i = (v.kv_phys_page != SCHED_INVALID_SLOT) ? kv.index(v.kv_phys_page) : kv.total_pages;
    const bool kv_last = kv_i < kv.total_pages && kv.refcount[kv_i] == 1u;
    const uint32_t slot = v.kda_ckpt_slot;
    const bool kda_last = slot < kda.total_slots && kda.refcount[slot] == 1u;
    bool kv_queued = false;
    try {
        if (kv_last) {
            kv.retired.push_back(RetiredKvPage{v.kv_phys_page, v.last_use_epoch});
            kv_queued = true;
        }
        if (kda_last) kda.retired.push_back(RetiredKdaSlot{slot, std::max(kda.last_gpu_use_epoch[slot], v.last_use_epoch)});
    } catch (const std::bad_alloc&) {
        if (kv_queued) kv.retired.pop_back();
        eng->note_fault(SCHED_ERR_OOM);  // the other ranks may evict this leaf
        return false;
    }

#if KIMI_PREFILL_SUPERCHUNK
    auto& cache = eng->prefix_cache;
    auto handle = cache.nodes.extract(it);
    auto& victim = handle.mapped();
#else
    auto victim = std::move(it->second);
    eng->prefix_cache.nodes.erase(it);
#endif
    eng->prefix_cache.reclaim_scan.valid = false;

    // Detach from parent's children list
    if (victim->parent_id != 0ull) {
        auto pit = eng->prefix_cache.nodes.find(victim->parent_id);
        if (pit != eng->prefix_cache.nodes.end()) {
            auto& ch = pit->second->children;
#if KIMI_PREFILL_SUPERCHUNK
            remove_link(cache, ch, victim_id);
#else
            ch.erase(std::remove(ch.begin(), ch.end(), victim_id), ch.end());
#endif
        }
    }

    // Remove from hash index
    auto iit = eng->prefix_cache.index.find(victim->key);
    if (iit != eng->prefix_cache.index.end()) {
        auto& vec = iit->second;
#if KIMI_PREFILL_SUPERCHUNK
        remove_link(cache, vec, victim_id);
        if (vec.empty() && cache.reserve.buckets_free.size() < cache.reserve.capacity)
            cache.reserve.buckets_free.push_back(cache.index.extract(iit));
        else
#else
        vec.erase(std::remove(vec.begin(), vec.end(), victim_id), vec.end());
#endif
        if (vec.empty()) eng->prefix_cache.index.erase(iit);
    }

    if (victim->kv_phys_page != SCHED_INVALID_SLOT) {
        kv.release_safe(victim->kv_phys_page, victim->last_use_epoch, true, false);
    }
    if (victim->kda_ckpt_slot != SCHED_INVALID_SLOT) {
        kda.release_safe(victim->kda_ckpt_slot, victim->last_use_epoch, true, false);
    }
#if KIMI_PREFILL_SUPERCHUNK
    if (cache.reserve.nodes_free.size() < cache.reserve.capacity) {
        victim->images.reset();
        cache.reserve.nodes_free.push_back(std::move(handle));
    }
#endif
    return true;
}

bool prefix_cache_repl_leaf_evictable(const SchedEngine* eng, const PrefixNode* nd, uint64_t safe_ep) {
    return nd->pin_count == 0 && nd->children.empty() && (nd->kv_phys_page & SCHED_PAGE_REPL_BIT) &&
           page_reusable(eng->kv_pool, *nd, safe_ep);
}

uint32_t prefix_cache_evict_repl_leaves(SchedEngine* eng, uint32_t want_free) {
    if (!eng) return 0u;
    KvPagePool& pool = eng->kv_pool;
    if (pool.repl_free.size() >= want_free) return 0u;
    uint32_t evicted = 0u;
#if KIMI_PARTIAL_TIP_CACHE
    while (pool.repl_free.size() < want_free) {
        auto* tip = oldest_ready_tip(eng, true);
        if (!tip) break;
        drop_ready_tip(eng, *tip);
        ++evicted;
        ++eng->repl_head_evictions;
    }
    if (pool.repl_free.size() >= want_free) return evicted;
#endif
    // Fixed for the call: replicated pages exist only with world_size > 1, where the engine runs in lockstep_reclaim
    // mode, safe_ep == completed_epoch on every rank and the reclaims below do not advance it.
    const uint64_t safe_ep = eng->safe_reclaim_epoch(eng->completed_epoch);
    // Min-heap of eligible leaves by (lru_tick, node id), built in one pass. An eviction changes the eligibility of
    // no node but the victim's parent (it may have lost its last child; refcounts, pins and epochs of other nodes are
    // untouched), so pushing that parent when it qualifies picks the same victims, in the same order, as a fresh scan
    // before every eviction.
    auto& heap = eng->prefix_cache.repl_heap;
    const auto later = std::greater<std::pair<uint64_t, uint64_t>>();
    try {
        heap.clear();
        for (const auto& kv : eng->prefix_cache.nodes) {
            const PrefixNode* nd = kv.second.get();
            if (prefix_cache_repl_leaf_evictable(eng, nd, safe_ep)) heap.emplace_back(nd->lru_tick, nd->node_id);
        }
        std::make_heap(heap.begin(), heap.end(), later);
        while (pool.repl_free.size() < want_free && !heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), later);
            const uint64_t id = heap.back().second;
            heap.pop_back();
            auto it = eng->prefix_cache.nodes.find(id);
            if (it == eng->prefix_cache.nodes.end()) continue;  // not reached: each node is pushed once
            const uint64_t parent_id = it->second->parent_id;
            const size_t free_before = pool.repl_free.size();
            if (!prefix_cache_evict_leaf(eng, id)) break;
            eng->reclaim_all(eng->completed_epoch);
            ++evicted;
            ++eng->repl_head_evictions;
            if (pool.repl_free.size() <= free_before) break;  // not reached: the page had no pending GPU use
            auto pit = (parent_id != 0ull) ? eng->prefix_cache.nodes.find(parent_id) : eng->prefix_cache.nodes.end();
            if (pit != eng->prefix_cache.nodes.end() && prefix_cache_repl_leaf_evictable(eng, pit->second.get(), safe_ep)) {
                heap.emplace_back(pit->second->lru_tick, parent_id);
                std::push_heap(heap.begin(), heap.end(), later);
            }
        }
    } catch (const std::bad_alloc&) {
        eng->note_fault(SCHED_ERR_OOM);  // not reached: the heap holds at most one entry per node, reserved at init
    }
    heap.clear();
    return evicted;
}

bool prefix_cache_reclaim_interior_kda(
    SchedEngine* eng,
    const SequenceState* cur_seq,
    uint32_t exclude_slot,
    uint64_t* out_victim_node_id,
    bool spare_branches)
{
    if (out_victim_node_id) *out_victim_node_id = 0ull;
    if (!eng || eng->prefix_cache.nodes.empty()) return false;
    // In lockstep_reclaim mode safe_ep == completed_epoch with no async event polling, so every rank agrees.
    eng->reclaim_all(eng->completed_epoch);
    const uint64_t safe_ep = eng->safe_reclaim_epoch(eng->completed_epoch);
    if (!scan_tree(eng->prefix_cache, 0ull)) {
        eng->note_fault(SCHED_ERR_OOM);  // could not scan: not the same as "no victim" on the other ranks
        return false;
    }
    PrefixNode* victim = pick_interior(eng, safe_ep, cur_seq, exclude_slot, !spare_branches);
    if (!victim) return false;
    detach_kda_ckpt(eng, victim, true);
    if (out_victim_node_id) *out_victim_node_id = victim->node_id;
    return true;
}

bool prefix_cache_reclaim_one_kda(
    SchedEngine* eng,
    const SequenceState* cur_seq,
    uint32_t exclude_slot,
    uint64_t fork_parent,
    bool need_free_slot)
{
#if KIMI_PARTIAL_TIP_CACHE
    if (eng) {
        if (auto* tip = oldest_ready_tip(eng, false, need_free_slot)) {
            drop_ready_tip(eng, *tip);
            return true;
        }
    }
#endif
    if (!eng || eng->prefix_cache.nodes.empty()) return false;
    eng->reclaim_all(eng->completed_epoch);
    const uint64_t safe_ep = eng->safe_reclaim_epoch(eng->completed_epoch);
    if (!scan_tree(eng->prefix_cache, fork_parent)) {
        // Could not scan: the other ranks may detach a victim here, so this is a fault, not "no victim".
        eng->note_fault(SCHED_ERR_OOM);
        return false;
    }
    // 1) Thin interior checkpoints except branch checkpoints (0 KV pages and 0 conversation tips lost).
    PrefixNode* victim = pick_interior(eng, safe_ep, cur_seq, exclude_slot, false);
    bool thinned = true;
    // 2) Detach the oldest unpinned checkpoint, except deferred ones (pick_unpinned). A caller that needs a free
    //    slot now takes only ready ones here.
    if (!victim && (victim = pick_unpinned(eng, safe_ep, exclude_slot, need_free_slot, false))) thinned = false;
    // 3) Thin any interior checkpoint, cur_seq's tail included, and branch checkpoints last.
    if (!victim) victim = pick_interior(eng, safe_ep, nullptr, exclude_slot, true);
    // 4) Any unpinned checkpoint, deferred ones and (for a free slot now) ones the GPU still reads included.
    if (!victim && (victim = pick_unpinned(eng, safe_ep, exclude_slot, false, true))) thinned = false;
    if (!victim) return false;
    detach_kda_ckpt(eng, victim, thinned);
    return true;
}

void prefix_cache_register_completed_blocks(
    SchedEngine* eng, SequenceState& seq, uint32_t kda_slot_at_block_end)
{
    if (!eng || kda_slot_at_block_end == SCHED_INVALID_SLOT) return;
    // sched_v7_seq_disable_prefix_publish (--turbo Foveated-EDV draft rows committed): the sequence's KV pages and
    // KDA checkpoints from here on depend on its own draft tree, so they are never published as an exact prefix.
    if (seq.no_prefix_publish) return;
#if KIMI_TURBO_PREFILL_DYNK
    if (seq.committed_pos > prefill_dynk::cache_limit(eng->dynk_prefill, seq.prompt_len)) return;
#endif

    uint32_t completed_blocks = seq.committed_pos >> SCHED_PAGE_SHIFT;
    if (completed_blocks <= seq.prefix_cached_blocks) return;

    // Register every newly completed 256-token block up to `completed_blocks`:
    //   - When called at an exact 256-token boundary (prefill chunk or SpecTree boundary node),
    //     `completed_blocks == seq.prefix_cached_blocks + 1` and `kda_slot_at_block_end` is the
    //     EXACT KDA + conv_hist snapshot for that block!
    //   - If a commit crossed multiple blocks without per-node snapshots, only attach the exact
    //     KDA checkpoint to the final boundary when `committed_pos` landed on that boundary;
    //     earlier crossed blocks still never get a stale/wrong KDA state (exact KL = 0.0!).
    bool exact_boundary = ((seq.committed_pos & (SCHED_PAGE_TOKENS - 1u)) == 0u);
    if (!exact_boundary) return;

    // Enforce KDA checkpoint cap before inserting a multi-block chain: detach existing checkpoints
    // (prefix_cache_reclaim_one_kda, KV pages stay). Even if no KDA slot can be freed (e.g. 16 concurrent
    // sequences each holding only 1 tip), still register KV-only radix nodes (kda_ckpt_slot = SCHED_INVALID_SLOT)
    // so the radix chain never silently stalls or drops blocks!
    uint32_t live_seqs = 0u;
    for (const auto& s : eng->seqs) {
        if (s.state == SCHED_SEQ_PREFILL || s.state == SCHED_SEQ_DECODE) live_seqs++;
    }
    uint32_t working_reserve = (eng->inplace_non_speculative != 0u)
        ? std::max(4u, live_seqs + std::min<uint32_t>(4u, std::max<uint32_t>(1u, eng->kda_pool.total_slots / 6u)))
        : std::max(4u, live_seqs * 2u);
    uint32_t half_pool       = eng->kda_pool.total_slots / 2u;
    if (eng->inplace_non_speculative == 0u && working_reserve > half_pool && half_pool >= 2u) {
        working_reserve = half_pool;
    }
    uint32_t max_prefix_kda = (eng->kda_pool.total_slots > working_reserve)
                                  ? (eng->kda_pool.total_slots - working_reserve)
                                  : 0u;
    auto count_prefix_kda = [&]() -> uint32_t {
        uint32_t cnt = 0u;
        for (uint32_t s = 0u; s < eng->kda_pool.total_slots; s++) {
            if (eng->kda_pool.in_prefix_cache[s]) cnt++;
        }
        return cnt;
    };

    bool allow_kda_ckpt = (max_prefix_kda > 0u);
    if (allow_kda_ckpt && !eng->kda_pool.in_prefix_cache[kda_slot_at_block_end]) {
        // A full cache makes room only for a checkpoint this registration will store: republishing a tip that is
        // already checkpointed (a page-aligned prompt sent again) detaches nothing. `fork_parent` is the node the
        // first new block hangs under: if it already has a child, this registration makes it a fork, so the
        // reclaim below must already treat it as one.
        uint64_t fork_parent = 0ull;
        if (count_prefix_kda() >= max_prefix_kda &&
            tip_takes_new_ckpt(eng, seq, completed_blocks, &fork_parent)) {
            // Each pass detaches one checkpoint (interior thinning, then the oldest unpinned checkpoint, then branch
            // checkpoints); with none left the block is registered KV-only.
            while (count_prefix_kda() >= max_prefix_kda) {
                if (!prefix_cache_reclaim_one_kda(eng, &seq, kda_slot_at_block_end, fork_parent, false)) break;
            }
        }
        if (count_prefix_kda() >= max_prefix_kda) {
            allow_kda_ckpt = false;
        }
    }

    for (uint32_t b = seq.prefix_cached_blocks; b < completed_blocks; b++) {
        if (b >= seq.kv_pages.size() || size_t(b + 1u) * SCHED_PAGE_TOKENS > seq.tokens.size()) break;

        // Intermediate blocks in a multi-block chunk (e.g. M=4096 -> 16 blocks) store exact KV pages
        // with kda_ckpt_slot = SCHED_INVALID_SLOT (0 KDA slots used!), while the final block attaches
        // the exact KDA checkpoint when a prefix KDA slot is available (1 KDA slot per full chunk!).
        const bool is_tip = (b + 1u == completed_blocks);
        const uint32_t ckpt_slot = (is_tip && allow_kda_ckpt) ? kda_slot_at_block_end : SCHED_INVALID_SLOT;

        const uint32_t* blk_tokens = seq.tokens.data() + size_t(b) * SCHED_PAGE_TOKENS;
        uint64_t tick = ++eng->prefix_cache.tick;

        PrefixNode* existing = find_exact_child(
            eng->prefix_cache, seq.prefix_tip_node, blk_tokens, eng->cfg.model_precision_id, seq.images.get(), b);
        if (existing) {
#if KIMI_PARTIAL_TIP_CACHE
            // A partial resume may have used different prefill boundaries to compute these same tokens.
            if ((seq.tip_derived || existing->tip_derived) && existing->kv_phys_page != seq.kv_pages[b]) {
                seq.no_prefix_publish = true;
                return;
            }
#endif
            if (is_tip && ckpt_slot != SCHED_INVALID_SLOT &&
                existing->kda_ckpt_slot == SCHED_INVALID_SLOT) {
                existing->kda_ckpt_slot = ckpt_slot;
                eng->kda_pool.retain(ckpt_slot, true);
            }
            existing->pin_count++;
            existing->lru_tick = tick;
            if (eng->current_epoch > existing->last_use_epoch) {
                existing->last_use_epoch = eng->current_epoch;
            }
            seq.pinned_prefix_nodes.push_back(existing->node_id);
            seq.prefix_tip_node = existing->node_id;
            seq.prefix_cached_blocks = b + 1u;
            continue;
        }

        uint64_t hlo = 0, hhi = 0;
        const uint32_t begin = b * SCHED_PAGE_TOKENS;
        const kimi::prefix::ImageRange range(seq.images.get(), begin, begin + SCHED_PAGE_TOKENS);
        hash_page(blk_tokens, begin, range, &hlo, &hhi);
        const PrefixBlockKey key{seq.prefix_tip_node, hlo, hhi, eng->cfg.model_precision_id};
        std::unique_ptr<PrefixNode> owned;
        PrefixNode* node;
#if KIMI_PREFILL_SUPERCHUNK
        if (eng->prefix_cache.reserve.capacity) {
            node = take_reserved_node(eng->prefix_cache, key);
            if (!node) { eng->note_fault(SCHED_ERR_STATE); return; }
        } else
#endif
        {
            owned = std::make_unique<PrefixNode>();
            node = owned.get();
        }
        node->images = range.count ? seq.images : nullptr;
        node->node_id = eng->prefix_cache.next_node_id++;
        node->parent_id = seq.prefix_tip_node;
        node->key = key;
        std::memcpy(node->tokens, blk_tokens, SCHED_PAGE_TOKENS * sizeof(uint32_t));
#if KIMI_PARTIAL_TIP_CACHE
        node->tip_derived = seq.tip_derived;
#endif
        node->kv_phys_page   = seq.kv_pages[b];
        node->kda_ckpt_slot  = ckpt_slot;
        node->pin_count      = 1u;
        node->lru_tick       = tick;
        node->last_use_epoch = eng->current_epoch;

        eng->kv_pool.retain(node->kv_phys_page, true);
        if (ckpt_slot != SCHED_INVALID_SLOT) eng->kda_pool.retain(ckpt_slot, true);
        const uint64_t nid = node->node_id;
#if KIMI_PREFILL_SUPERCHUNK
        if (owned)
#endif
        {
            if (node->parent_id != 0ull) {
                auto pit = eng->prefix_cache.nodes.find(node->parent_id);
                if (pit != eng->prefix_cache.nodes.end()) pit->second->children.push_back(nid);
            }
            eng->prefix_cache.index[node->key].push_back(nid);
            eng->prefix_cache.nodes.emplace(nid, std::move(owned));
        }
        scan_add_node(eng->prefix_cache, node);

        seq.pinned_prefix_nodes.push_back(nid);
        seq.prefix_tip_node = nid;
        seq.prefix_cached_blocks = b + 1u;
    }
}

}  // namespace kimi::sched

#if KIMI_REPL_HEAD_DEMOTE
namespace kimi::sched {
// Peel one leaf or tip per retry so admission observes the page and pin counts after every release.
bool evict_for_sharded_page(SchedEngine* eng, uint32_t owner) {
    const uint64_t safe = eng->safe_reclaim_epoch(eng->completed_epoch);
#if KIMI_PARTIAL_TIP_CACHE
    const auto& pool = eng->kv_pool;
    if (auto* tip = oldest_ready_tip_if(eng, [&](const PartialTip& t) {
            return t.page < pool.sharded_pages && (owner == SCHED_INVALID_SLOT || t.page % pool.world_size == owner);
        })) {
        drop_ready_tip(eng, *tip);
        return true;
    }
    refresh_tip_pins(*eng);
#endif
    const auto* target = shard_victim(*eng, owner, safe, [](const PrefixNode&) { return true; },
        [](const PrefixNode& n) { return n.children.empty(); }, [&](const PrefixNode& n) {
#if KIMI_PARTIAL_TIP_CACHE
            return shard_pins_allow_eviction(eng->prefix_cache, n);
#else
            return !n.pin_count;
#endif
        });
    if (!target) return false;
#if KIMI_PARTIAL_TIP_CACHE
    if (target->pin_count) {
        auto* tip = oldest_ready_tip_if(eng, [&](const PartialTip& t) { return t.parent == target->node_id; });
        if (!tip) return false;
        drop_ready_tip(eng, *tip);
        return true;
    }
#endif
    return prefix_cache_evict_leaf(eng, target->node_id);
}
}  // namespace kimi::sched
#endif

namespace kimi::sched {
// Disk can extend a missing suffix, but commit reuses every existing RAM node it encounters.
static uint32_t compatible_restore_blocks(SchedEngine* eng, const uint32_t* tokens, uint32_t end, uint32_t len) {
    walk_prefix(eng, tokens, end, 0);
    const auto& chain = eng->prefix_cache.match_scratch;
    for (uint32_t b = 0; b < chain.size(); ++b) {
#if KIMI_REPL_HEAD_DEMOTE
        if (noncanonical_long_head(eng, chain[b]->kv_phys_page, b, len)) return b;
#else
        (void)len;
#endif
#if KIMI_PARTIAL_TIP_CACHE
        if (chain[b]->tip_derived) return b;
#endif
    }
    return end;
}

SchedStatus RestoreAncestors::prepare(const uint32_t* tokens, uint32_t len, uint32_t start, uint32_t end,
                                      uint32_t* pages, uint32_t* slot) {
    if (!eng || !tokens || parent || start >= end || end > eng->cfg.max_seq_pages) return SCHED_ERR_INVALID_ARG;
    if (end > len / SCHED_PAGE_TOKENS || compatible_restore_blocks(eng, tokens, end, len) < end) return SCHED_ERR_STATE;
    const auto& chain = eng->prefix_cache.match_scratch;
    if (chain.size() < start) return SCHED_ERR_STATE;
    for (uint32_t b = 0; b < start; ++b) {
        auto* node = chain[b];
        ++node->pin_count;
        parent = node->node_id;
    }
    return sched_v7_prefix_cache_prepare_restore(eng, start, end, pages, slot);
}

RestoreAncestors::~RestoreAncestors() {
    while (parent) {
        auto& node = *eng->prefix_cache.nodes.at(parent);
        --node.pin_count;
        parent = node.parent_id;
    }
}
}  // namespace kimi::sched

extern "C" {

uint64_t sched_v7_prefix_reservation_bytes(uint32_t pages) {
    // Includes both maps' bucket arrays, handles, and allocator overhead for the four nodes per page.
    return uint64_t(pages) * (sizeof(kimi::sched::PrefixNode) + 384u);
}

#if KIMI_PREFILL_SUPERCHUNK
SchedStatus sched_v7_reserve_prefill_prefix(SchedEngine* eng) {
    if (!eng) return SCHED_ERR_INVALID_ARG;
    auto& c = eng->prefix_cache;
    if (c.reserve.capacity) return SCHED_OK;
    const size_t n = eng->kv_pool.total_pages;
    try {
        decltype(c.reserve) pool;
        pool.nodes_free.reserve(n);
        pool.buckets_free.reserve(n);
        pool.links.resize(2 * n);
        decltype(c.nodes) nodes;
        decltype(c.index) buckets;
        for (size_t i = 0; i < n; ++i) {
            auto h = nodes.emplace(0, std::make_unique<kimi::sched::PrefixNode>());
            pool.nodes_free.push_back(nodes.extract(h.first));
            auto b = buckets.try_emplace(kimi::sched::PrefixBlockKey{});
            pool.buckets_free.push_back(buckets.extract(b.first));
        }
        c.nodes.reserve(n);
        c.index.reserve(n);
        pool.capacity = n;
        c.reserve = std::move(pool);
    } catch (const std::bad_alloc&) {
        return SCHED_ERR_OOM;
    }
    return SCHED_OK;
}

void sched_v7_release_prefill_prefix(SchedEngine* eng) {
    if (!eng) return;
    sched_v7_discard_staged_prefix(eng);
    eng->prefix_cache.reserve = {};
    if (eng->prefix_cache.nodes.empty()) {
        decltype(eng->prefix_cache.nodes){}.swap(eng->prefix_cache.nodes);
        decltype(eng->prefix_cache.index){}.swap(eng->prefix_cache.index);
    }
}

void sched_v7_discard_staged_prefix(SchedEngine* eng) {
    if (eng) eng->prefix_cache.staged_seq = SCHED_INVALID_SEQ;
}

SchedStatus sched_v7_stage_prefill_prefix(SchedEngine* eng, uint32_t seq_id, uint32_t end) {
    if (!eng || seq_id >= eng->seqs.size()) return SCHED_ERR_INVALID_ARG;
    auto& c = eng->prefix_cache;
    const auto& seq = eng->seqs[seq_id];
    if (!c.reserve.capacity || c.staged_seq != SCHED_INVALID_SEQ || seq.state != SCHED_SEQ_PREFILL ||
        seq.committed_pos != seq.prefill_done || end <= seq.committed_pos || end > seq.prompt_len ||
        end > seq.tokens.size() || end % SCHED_PAGE_TOKENS || (end >> SCHED_PAGE_SHIFT) > seq.kv_pages.size())
        return SCHED_ERR_INVALID_ARG;
    c.staged_seq = seq_id;
    c.staged_start = seq.committed_pos;
    c.staged_end = end;
    if (!kimi::sched::prefix_can_finalize(eng, seq, end)) {
        sched_v7_discard_staged_prefix(eng);
        return SCHED_ERR_STATE;
    }
    return SCHED_OK;
}
#endif

#if KIMI_PARTIAL_TIP_CACHE
uint32_t sched_v7_has_pending_tip(const SchedEngine* eng) {
    if (!eng) return 0;
    for (const auto& tip : eng->prefix_cache.tips) {
        if (tip.length && !kimi::sched::tip_evictable(eng, tip)) return 1;
    }
    return 0;
}

uint32_t sched_v7_seq_tip_derived(const SchedEngine* eng, uint32_t sid) {
    return eng && sid < eng->seqs.size() && eng->seqs[sid].tip_derived;
}

#endif

uint32_t sched_v7_probe_restore(SchedEngine* eng, const uint32_t* tokens, uint32_t len,
                                uint32_t* full_blocks, uint32_t* disk_limit) {
    using namespace kimi::sched;
    if (!full_blocks || !disk_limit) return 0u;
    *full_blocks = 0u;
    if (!eng || !tokens || len < 2u) { *disk_limit = 0u; return 0u; }
    const uint32_t walk_limit = std::min({*disk_limit, (len - 1u) >> SCHED_PAGE_SHIFT, eng->cfg.max_seq_pages});
    *disk_limit = compatible_restore_blocks(eng, tokens, walk_limit, len);
    *full_blocks = uint32_t(walk_prefix(eng, tokens, walk_limit, len) + 1);
    const uint32_t aligned = *full_blocks * SCHED_PAGE_TOKENS;
#if KIMI_PARTIAL_TIP_CACHE
    const uint32_t limit = std::min(len, kimi::prefill_dynk::cache_limit(eng->dynk_prefill, len));
    const auto* tip = match_tip(eng, tokens, len, limit, aligned).tip;
    if (tip) return tip->blocks * SCHED_PAGE_TOKENS + tip->length;
#endif
    return aligned;
}

#if KIMI_PARTIAL_TIP_CACHE
uint32_t sched_v7_seq_can_cache_tip(const SchedEngine* eng, uint32_t sid) {
    if (!eng || sid >= eng->seqs.size() || eng->fault != SCHED_OK) return 0u;
    const auto& seq = eng->seqs[sid];
    const uint32_t blocks = seq.committed_pos >> SCHED_PAGE_SHIFT;
    const uint32_t len = seq.committed_pos % SCHED_PAGE_TOKENS;
    if (!len || (seq.state != SCHED_SEQ_DECODE && seq.state != SCHED_SEQ_FINISHED) ||
        !kimi::prefix::valid_boundary(seq.images.get(), seq.committed_pos) ||
        seq.no_prefix_publish || !seq.pending_spec_kda_slots.empty() ||
        seq.tokens.size() < seq.committed_pos || seq.kv_pages.size() <= blocks ||
        seq.prefix_cached_blocks != blocks || seq.pinned_prefix_nodes.size() != blocks) return 0u;
#if KIMI_TURBO_PREFILL_DYNK
    // --turbo dynamic experts: state past the prompt's cache limit is never published, a tip included.
    if (seq.committed_pos > kimi::prefill_dynk::cache_limit(eng->dynk_prefill, seq.prompt_len)) return 0u;
#endif
    const uint32_t root = seq.kda_root_slot;
    const uint32_t page_idx = eng->kv_pool.index(seq.kv_pages[blocks]);
    if (root >= eng->kda_pool.total_slots || page_idx >= eng->kv_pool.total_pages ||
        eng->kv_pool.refcount[page_idx] != 1u) return 0u;
    // A mirror flush may need a private root. Do not evict other checkpoints to publish an optional tip.
    if ((eng->kda_pool.refcount[root] != 1u || eng->kda_pool.in_prefix_cache[root]) &&
        !eng->admission_fits(0u, 1u)) return 0u;
    // Duplicate radix nodes may contain a different forward pass's page. The KDA snapshot must
    // accompany precisely the pages that were visible when this sequence produced its tail.
    for (uint32_t b = 0; b < blocks; ++b) {
        const auto it = eng->prefix_cache.nodes.find(seq.pinned_prefix_nodes[b]);
        if (it == eng->prefix_cache.nodes.end() || it->second->kv_phys_page != seq.kv_pages[b]) return 0u;
    }
    const auto* tail = seq.tokens.data() + seq.committed_pos - len;
    for (const auto& tip : eng->prefix_cache.tips) {
        if (tip.parent == seq.prefix_tip_node && tip.length == len &&
            kimi::prefix::ImageRange(seq.images.get(), seq.committed_pos - len, seq.committed_pos) ==
            kimi::prefix::ImageRange(tip.images.get(), seq.committed_pos - len, seq.committed_pos) &&
            !std::memcmp(tip.tokens, tail, len * sizeof(*tail))) return 0u;
    }
    return 1u;
}

SchedStatus sched_v7_seq_release_with_tip(SchedEngine* eng, uint32_t sid, cudaStream_t stream) {
    using namespace kimi::sched;
    if (!sched_v7_seq_can_cache_tip(eng, sid)) return sched_v7_seq_release(eng, sid, stream);
    const auto& seq = eng->seqs[sid];
    const uint32_t blocks = seq.prefix_cached_blocks;
    const uint32_t page = seq.kv_pages[blocks];
    const uint32_t slot = seq.kda_root_slot;
    if (eng->kda_pool.refcount[slot] != 1u || eng->kda_pool.in_prefix_cache[slot]) {
        return sched_v7_seq_release(eng, sid, stream);
    }
    PartialTip* dest = nullptr;
    for (auto& tip : eng->prefix_cache.tips) {
        if (!tip.length) { dest = &tip; break; }
    }
    if (!dest) dest = oldest_ready_tip(eng);
    if (!dest) return sched_v7_seq_release(eng, sid, stream);

    PartialTip fresh{};
    fresh.parent = seq.prefix_tip_node;
    fresh.blocks = blocks;
    fresh.length = seq.committed_pos % SCHED_PAGE_TOKENS;
    if (kimi::prefix::ImageRange(seq.images.get(), seq.committed_pos - fresh.length, seq.committed_pos).count)
        fresh.images = seq.images;
    fresh.page = page;
    fresh.slot = slot;
    std::memcpy(fresh.tokens, seq.tokens.data() + seq.committed_pos - fresh.length, fresh.length * sizeof(uint32_t));
    eng->kv_pool.retain(page, true);
    eng->kda_pool.retain(slot, true);
    const SchedStatus rc = sched_v7_seq_release(eng, sid, stream);
    if (rc != SCHED_OK) {
        eng->kv_pool.release_immediate(page, true);
        eng->kda_pool.release_immediate(slot, true);
        return rc;
    }
    if (dest->length) drop_ready_tip(eng, *dest);
    if (fresh.parent) ++eng->prefix_cache.nodes.at(fresh.parent)->pin_count;
    fresh.ready_epoch = eng->current_epoch;
    fresh.tick = ++eng->prefix_cache.tick;
    *dest = fresh;
    return SCHED_OK;
}
#endif

SchedStatus sched_v7_check_acquire_capacity(SchedEngine* eng, const uint32_t* prompt,
                                            uint32_t len, uint32_t max_tokens, uint32_t enable_prefix_cache) {
    if (!eng || !prompt || !len) return SCHED_ERR_INVALID_ARG;
    if (eng->fault != SCHED_OK) return SCHED_ERR_CUDA;
    const uint32_t context_limit = eng->cfg.admission_context;
    if (!context_limit) return SCHED_OK;
    const uint64_t end = kimi::sched::token_end(context_limit, len, max_tokens);
    if (end < len || end > context_limit || end > UINT32_MAX - (SCHED_PAGE_TOKENS - 1u) ||
        kimi::sched::page_count(end) > eng->cfg.max_seq_pages) return SCHED_ERR_KV_CAP;
    return kimi::sched::capacity_fits(*eng, prompt, len, end, 0, context_limit, enable_prefix_cache) ? SCHED_OK : SCHED_ERR_KV_CAP;
}

uint32_t sched_v7_restore_capacity_fits(SchedEngine* eng, uint32_t pages) {
    // Charge the entire strict-owner span. On success each reserved block either becomes one new cache page
    // or is returned for one existing node. A later refused acquire must still leave incumbents room to finish.
    return eng && (!eng->cfg.admission_context ||
                   kimi::sched::capacity_fits(*eng, nullptr, 0, 0, pages, eng->cfg.admission_context, false));
}

uint64_t sched_v7_prefix_cache_evict_lru(SchedEngine* eng, uint64_t target_free_bytes) {
    if (!eng || target_free_bytes == 0ull) return 0ull;
    // Poll completed GPU events first so already-completed blocks reclaim immediately!
    eng->reclaim_all(eng->completed_epoch);
    uint64_t safe_ep = eng->safe_reclaim_epoch(eng->completed_epoch);
    uint64_t freed_total = 0ull;

    while (freed_total < target_free_bytes) {
#if KIMI_PARTIAL_TIP_CACHE
        if (auto* tip = kimi::sched::oldest_ready_tip(eng)) {
            const uint64_t before = eng->used_kv_bytes();
            const uint32_t slots = eng->kda_pool.used_slots;
            kimi::sched::drop_ready_tip(eng, *tip);
            freed_total += before - eng->used_kv_bytes() + (slots - eng->kda_pool.used_slots) * eng->kda_slot_bytes;
            continue;
        }
#endif
        // Prefer oldest unpinned LEAF whose GPU epoch already completed (last_use_epoch <= safe_ep);
        // if none exist, fall back to oldest unpinned leaf (retiring safely behind last_use_epoch!).
        const auto* victim = kimi::sched::oldest_leaf(eng->prefix_cache, safe_ep, [](const auto& n) {
            return !n.pin_count && n.children.empty();
        });
        if (!victim) break;

        uint64_t kv_before = eng->used_kv_bytes();
        uint32_t kda_before = eng->kda_pool.used_slots;
        if (!kimi::sched::prefix_cache_evict_leaf(eng, victim->node_id)) break;
        eng->reclaim_all(eng->completed_epoch);

        uint64_t freed_this = (kv_before - eng->used_kv_bytes()) +
                              uint64_t(kda_before - eng->kda_pool.used_slots) * eng->kda_slot_bytes;
        // Count at least 1 byte progress if node was evicted (even if still retired-pending or shared)
        freed_total += (freed_this > 0ull) ? freed_this : 1ull;
    }

    return freed_total;
}

uint32_t sched_v7_prefix_cache_reclaim_kda_slots(SchedEngine* eng, uint32_t target_slots) {
    if (!eng || target_slots == 0u) return 0u;
    uint32_t reclaimed = 0u;

    while (reclaimed < target_slots &&
           kimi::sched::prefix_cache_reclaim_one_kda(eng, nullptr, SCHED_INVALID_SLOT, 0ull, true)) {
        reclaimed++;
    }
    return reclaimed;
}

uint32_t sched_v7_seq_can_inplace_kda(const SchedEngine* eng, uint32_t seq_id) {
    if (!eng || seq_id >= eng->seqs.size() || eng->inplace_non_speculative == 0u) return 0u;
    const auto& seq = eng->seqs[seq_id];
    if (seq.state != SCHED_SEQ_DECODE) return 0u;
    if (seq.kda_root_slot == SCHED_INVALID_SLOT ||
        seq.kda_root_slot >= eng->kda_pool.total_slots) {
        return 0u;
    }
    return (eng->kda_pool.refcount[seq.kda_root_slot] == 1u &&
            eng->kda_pool.in_prefix_cache[seq.kda_root_slot] == 0u) ? 1u : 0u;
}

uint32_t sched_v7_prefix_cache_num_blocks(const SchedEngine* eng) {
    return eng ? static_cast<uint32_t>(eng->prefix_cache.nodes.size()) : 0u;
}

uint32_t sched_v7_prefix_cache_probe_blocks(
    const SchedEngine* eng,
    const uint32_t* prompt_tokens,
    uint32_t prompt_len)
{
    if (!eng || !prompt_tokens || prompt_len < SCHED_PAGE_TOKENS) return 0u;
    const uint32_t max_blocks = (prompt_len > 1u) ? ((prompt_len - 1u) >> SCHED_PAGE_SHIFT) : 0u;
    uint64_t cur_parent = 0ull;
    uint32_t deepest_kda_blocks = 0u;
    for (uint32_t b = 0u; b < max_blocks; b++) {
        const uint32_t* blk_ptr = prompt_tokens + size_t(b) * SCHED_PAGE_TOKENS;
        const kimi::sched::PrefixNode* node = kimi::sched::find_exact_child(
            eng->prefix_cache, cur_parent, blk_ptr, eng->cfg.model_precision_id, eng->acquire_images.get(), b);
        if (!node || node->kv_phys_page == SCHED_INVALID_SLOT) break;
#if KIMI_REPL_HEAD_DEMOTE
        if (kimi::sched::noncanonical_long_head(eng, node->kv_phys_page, b, prompt_len)) break;
#endif
        if (node->kda_ckpt_slot != SCHED_INVALID_SLOT &&
            kimi::prefix::valid_boundary(eng->acquire_images.get(), (b + 1u) * SCHED_PAGE_TOKENS)) {
            deepest_kda_blocks = b + 1u;
        }
        cur_parent = node->node_id;
    }
    return deepest_kda_blocks;
}

#if KIMI_COALESCE_COLD_PREFIX
uint32_t sched_v7_cold_prefix_overlap(SchedEngine* eng, const uint32_t* prompt, uint32_t count, uint64_t* decoding) {
    if (decoding) *decoding = 0;
    if (!eng || !prompt || count <= SCHED_PAGE_TOKENS) return SCHED_INVALID_SEQ;
    uint32_t warm = UINT32_MAX;
    for (auto& seq : eng->seqs) {
        const bool decoder = seq.state == SCHED_SEQ_DECODE;
        if ((seq.state != SCHED_SEQ_PREFILL && !(decoder && decoding)) || seq.no_prefix_publish) continue;
        uint32_t shared = kimi::sched::shared_boundary(prompt, count, seq.tokens.data(),
                                                       seq.prompt_len, SCHED_PAGE_TOKENS);
        if (seq.images || eng->acquire_images) {
            for (uint32_t pos = 0; pos < shared; pos += SCHED_PAGE_TOKENS) {
                const uint32_t end = pos + SCHED_PAGE_TOKENS;
                if (!(kimi::prefix::ImageRange(seq.images.get(), pos, end) ==
                      kimi::prefix::ImageRange(eng->acquire_images.get(), pos, end))) {
                    shared = pos;
                    break;
                }
            }
            while (shared && !kimi::prefix::valid_boundary(eng->acquire_images.get(), shared))
                shared -= SCHED_PAGE_TOKENS;
        }
        if (!shared) continue;
        if (warm == UINT32_MAX) warm = sched_v7_prefix_cache_probe_blocks(eng, prompt, count) * SCHED_PAGE_TOKENS;
        if (warm > shared) continue;
        if (!decoder && shared > seq.prefill_done && shared > warm) {
            if (seq.cold_boundary <= seq.prefill_done || shared < seq.cold_boundary) seq.cold_boundary = shared;
            return seq.seq_id;
        }
        // Keep the producer's remaining prefill on its original execution path.
        if (kimi::sched::needs_serial_release(shared, warm, seq.cold_boundary, seq.prefill_done,
                                             seq.prefix_cached_tokens)) {
            if (!decoder) return seq.seq_id;
            *decoding |= uint64_t{1} << seq.seq_id;
        }
    }
    return SCHED_INVALID_SEQ;
}

uint32_t sched_v7_cold_prefix_producer(SchedEngine* eng, const uint32_t* prompt, uint32_t count) {
    return sched_v7_cold_prefix_overlap(eng, prompt, count, nullptr);
}

uint32_t sched_v7_cold_boundary(const SchedEngine* eng, uint32_t sid) {
    return eng && sid < eng->seqs.size() ? eng->seqs[sid].cold_boundary : 0u;
}
#endif

SchedStatus sched_v7_prefix_cache_prepare_restore(
    SchedEngine* eng,
    uint32_t start_block,
    uint32_t end_block,
    uint32_t* out_kv_pages,
    uint32_t* out_kda_slot)
{
    if (!eng || !out_kv_pages || !out_kda_slot ||
        start_block >= end_block || end_block > eng->cfg.max_seq_pages) {
        return SCHED_ERR_INVALID_ARG;
    }
    *out_kda_slot = SCHED_INVALID_SLOT;
    const uint32_t num_blocks = end_block - start_block;
#if KIMI_REPL_HEAD_DEMOTE
    if (eng->cfg.admission_context && !kimi::sched::capacity_fits(*eng, nullptr, 0, 0, num_blocks,
                                                                  eng->cfg.admission_context, false, start_block))
#else
    if (eng->cfg.admission_context && !sched_v7_restore_capacity_fits(eng, num_blocks))
#endif
        return SCHED_ERR_ADMISSION;
    const uint32_t world = eng->kv_pool.world_size ? eng->kv_pool.world_size : 1u;

    // Blocks b in [0, n) with b % world == r, so the per-owner need is computed without allocating.
    auto blocks_below = [world](uint32_t n, uint32_t r) -> uint32_t {
        return (n > r) ? ((n - r - 1u) / world + 1u) : 0u;
    };
    auto deficient_owner = [&]() -> uint32_t {
        for (uint32_t r = 0u; r < world; r++) {
            const uint32_t need = blocks_below(end_block, r) - blocks_below(start_block, r);
            if (eng->kv_pool.free_count_for_owner(r) < need) return r;
        }
        return SCHED_INVALID_SLOT;
    };

    eng->reclaim_all(eng->completed_epoch);
#if !KIMI_REPL_HEAD_DEMOTE
    if (!eng->ensure_admission(num_blocks, 1u)) {
        return SCHED_ERR_ADMISSION;
    }
#endif
    for (uint32_t owner; (owner = deficient_owner()) != SCHED_INVALID_SLOT;) {
#if KIMI_REPL_HEAD_DEMOTE
        uint64_t freed = kimi::sched::evict_for_sharded_page(eng, owner);
#else
        uint64_t freed = sched_v7_prefix_cache_evict_lru(eng, 1ull);
#endif
        eng->reclaim_all(eng->completed_epoch);
        if (freed == 0ull) break;
    }
    if (deficient_owner() != SCHED_INVALID_SLOT || !eng->ensure_admission(num_blocks, 1u)) {
        return SCHED_ERR_ADMISSION;
    }

    for (uint32_t i = 0u; i < num_blocks; i++) {
        uint32_t p = eng->kv_pool.alloc_page_for_owner(start_block + i, true);
        if (p == SCHED_INVALID_SLOT) {
            for (uint32_t j = 0u; j < i; j++) {
                eng->kv_pool.release_immediate(out_kv_pages[j], false);
                out_kv_pages[j] = SCHED_INVALID_SLOT;
            }
            return SCHED_ERR_ADMISSION;
        }
        out_kv_pages[i] = p;
    }

    uint32_t kda_slot = eng->kda_pool.alloc_slot();
    if (kda_slot == SCHED_INVALID_SLOT) {
        for (uint32_t i = 0u; i < num_blocks; i++) {
            eng->kv_pool.release_immediate(out_kv_pages[i], false);
            out_kv_pages[i] = SCHED_INVALID_SLOT;
        }
        return SCHED_ERR_ADMISSION;
    }
    if (eng->kv_pool.total_pages > eng->kv_pool.sharded_pages) {
        eng->kv_pool.head_sharded_fallbacks += kimi::sched::KvPagePool::head_pages(start_block, num_blocks);
    }
    *out_kda_slot = kda_slot;
    return SCHED_OK;
}

SchedStatus sched_v7_prefix_cache_commit_restore(
    SchedEngine* eng,
    const uint32_t* prompt_tokens,
    uint32_t start_block,
    uint32_t end_block,
    const uint32_t* kv_pages,
    uint32_t kda_slot)
{
    if (!eng || !prompt_tokens || !kv_pages ||
        start_block >= end_block || end_block > eng->cfg.max_seq_pages) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (kda_slot >= eng->kda_pool.total_slots ||
        eng->kda_pool.refcount[kda_slot] == 0u ||
        eng->kda_pool.in_prefix_cache[kda_slot] != 0u) {
        return SCHED_ERR_INVALID_ARG;
    }
    const uint32_t num_blocks = end_block - start_block;
    for (uint32_t i = 0u; i < num_blocks; i++) {
        uint32_t p = kv_pages[i];
        if (p >= eng->kv_pool.sharded_pages ||
            eng->kv_pool.refcount[p] == 0u ||
            eng->kv_pool.in_prefix_cache[p] != 0u) {
            return SCHED_ERR_INVALID_ARG;
        }
    }

#if KIMI_PARTIAL_TIP_CACHE
    // Restore transfers ownership below. Reject an incompatible path before consuming its first reservation.
    kimi::sched::walk_prefix(eng, prompt_tokens, end_block, 0u);
    for (const auto* node : eng->prefix_cache.match_scratch) {
        if (node->tip_derived) return SCHED_ERR_STATE;
    }
#endif
    // Verify existing L1 ancestor chain [0 .. start_block-1] BEFORE mutating anything.
    uint64_t cur_parent = 0ull;
    for (uint32_t b = 0u; b < start_block; b++) {
        const uint32_t* blk_tokens = prompt_tokens + size_t(b) * SCHED_PAGE_TOKENS;
        kimi::sched::PrefixNode* anc = kimi::sched::find_exact_child(
            eng->prefix_cache, cur_parent, blk_tokens, eng->cfg.model_precision_id, eng->acquire_images.get(), b);
        if (!anc || anc->kv_phys_page == SCHED_INVALID_SLOT) {
            return SCHED_ERR_STATE;
        }
        cur_parent = anc->node_id;
    }

    const uint64_t tick = ++eng->prefix_cache.tick;
    for (uint32_t b = start_block; b < end_block; b++) {
        const bool is_tip = (b + 1u == end_block);
        const uint32_t page = kv_pages[b - start_block];
        const uint32_t* blk_tokens = prompt_tokens + size_t(b) * SCHED_PAGE_TOKENS;

        kimi::sched::PrefixNode* existing = kimi::sched::find_exact_child(
            eng->prefix_cache, cur_parent, blk_tokens, eng->cfg.model_precision_id, eng->acquire_images.get(), b);
        if (existing) {
            // Existing L1 node already covers this KV block; return our reserved page cleanly.
            eng->kv_pool.release_immediate(page, false);
            if (is_tip) {
                if (existing->kda_ckpt_slot == SCHED_INVALID_SLOT) {
                    existing->kda_ckpt_slot = kda_slot;
                    eng->kda_pool.in_prefix_cache[kda_slot] = 1u;
                } else {
                    eng->kda_pool.release_immediate(kda_slot, false);
                }
            }
            existing->lru_tick = tick;
            if (eng->current_epoch > existing->last_use_epoch) {
                existing->last_use_epoch = eng->current_epoch;
            }
            cur_parent = existing->node_id;
            continue;
        }

        uint64_t hlo = 0ull, hhi = 0ull;
        const uint32_t begin = b * SCHED_PAGE_TOKENS;
        const kimi::prefix::ImageRange range(eng->acquire_images.get(), begin, begin + SCHED_PAGE_TOKENS);
        kimi::sched::hash_page(blk_tokens, begin, range, &hlo, &hhi);
        auto node = std::make_unique<kimi::sched::PrefixNode>();
        node->images = range.count ? eng->acquire_images : nullptr;
        node->node_id        = eng->prefix_cache.next_node_id++;
        node->parent_id      = cur_parent;
        node->key            = kimi::sched::PrefixBlockKey{cur_parent, hlo, hhi, eng->cfg.model_precision_id};
        std::memcpy(node->tokens, blk_tokens, SCHED_PAGE_TOKENS * sizeof(uint32_t));
        node->kv_phys_page   = page;
        node->kda_ckpt_slot  = is_tip ? kda_slot : SCHED_INVALID_SLOT;
        node->pin_count      = 0u;
        node->lru_tick       = tick;
        node->last_use_epoch = eng->current_epoch;

        // Transfer ownership of caller's single refcount into prefix cache (refcount stays 1).
        eng->kv_pool.in_prefix_cache[page] = 1u;
        if (is_tip) {
            eng->kda_pool.in_prefix_cache[kda_slot] = 1u;
        }

        const uint64_t nid = node->node_id;
        if (cur_parent != 0ull) {
            auto pit = eng->prefix_cache.nodes.find(cur_parent);
            if (pit != eng->prefix_cache.nodes.end()) {
                pit->second->children.push_back(nid);
            }
        }
        eng->prefix_cache.index[node->key].push_back(nid);
        kimi::sched::PrefixNode* added = node.get();
        eng->prefix_cache.nodes.emplace(nid, std::move(node));
        kimi::sched::scan_add_node(eng->prefix_cache, added);
        cur_parent = nid;
    }

    return SCHED_OK;
}

void sched_v7_prefix_cache_abort_restore(
    SchedEngine* eng,
    uint32_t num_blocks,
    const uint32_t* kv_pages,
    uint32_t kda_slot)
{
    if (!eng) return;
    if (kv_pages) {
        for (uint32_t i = 0u; i < num_blocks; i++) {
            uint32_t p = kv_pages[i];
            if (p < eng->kv_pool.sharded_pages && eng->kv_pool.in_prefix_cache[p] == 0u) {
                eng->kv_pool.release_immediate(p, false);
            }
        }
    }
    if (kda_slot < eng->kda_pool.total_slots && eng->kda_pool.in_prefix_cache[kda_slot] == 0u) {
        eng->kda_pool.release_immediate(kda_slot, false);
    }
}

}  // extern "C"

void sched_v7_set_acquire_images(SchedEngine* eng, std::shared_ptr<const kimi::prefix::Images> images) {
    eng->acquire_images = std::move(images);
}
