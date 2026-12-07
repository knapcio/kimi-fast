// prefix_cache.cpp — Exact Lossless Multi-Turn Prefix-Tree Cache (256-token blocks)
// Stores refcounted ctx_v6 MLA+DSA KV pages + exact KDA+conv_hist boundary snapshots,
// keyed by (parent_id, 128-bit block hash, exact 256-token memcmp, model_precision_id),
// with LRU eviction of unreferenced leaf blocks under explicit memory pressure!
#include "sched_internal.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>

namespace kimi::sched {

static inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

void prefix_hash_block(const uint32_t* tokens_256, uint64_t* out_lo, uint64_t* out_hi) {
    uint64_t h0 = 0x243F6A8885A308D3ull;
    uint64_t h1 = 0x13198A2E03707344ull;
    for (uint32_t i = 0u; i < SCHED_PAGE_TOKENS; i++) {
        uint64_t v = uint64_t(tokens_256[i]) + (uint64_t(i) << 32);
        h0 = mix64(h0 ^ v);
        h1 = mix64(h1 ^ (v * 0x9E3779B97F4A7C15ull));
    }
    *out_lo = h0;
    *out_hi = h1;
}

static PrefixNode* find_exact_child(
    const PrefixTreeCache& cache, uint64_t parent_id, const uint32_t* block_tokens, uint64_t model_prec_id)
{
    uint64_t hlo = 0, hhi = 0;
    prefix_hash_block(block_tokens, &hlo, &hhi);
    PrefixBlockKey key{parent_id, hlo, hhi, model_prec_id};
    auto it = cache.index.find(key);
    if (it == cache.index.end()) return nullptr;
    for (uint64_t nid : it->second) {
        auto nit = cache.nodes.find(nid);
        if (nit == cache.nodes.end()) continue;
        // Exact 256-token byte verification -> ZERO hash-collision risk!
        if (std::memcmp(nit->second->tokens, block_tokens, SCHED_PAGE_TOKENS * sizeof(uint32_t)) == 0) {
            return nit->second.get();
        }
    }
    return nullptr;
}

SchedPrefixMatch prefix_cache_lookup_and_pin(
    SchedEngine* eng, SequenceState& seq, const uint32_t* prompt_tokens, uint32_t prompt_len)
{
    SchedPrefixMatch res{};
    res.kda_ckpt_slot = SCHED_INVALID_SLOT;
    if (!eng || !prompt_tokens || prompt_len < SCHED_PAGE_TOKENS) return res;

    // Never match all prompt_len tokens if prompt_len is an exact multiple of 256 — leave at least
    // 1 token OR match full blocks up to (prompt_len - 1) / 256 so the final prompt token always
    // executes to produce the first next-token logit cleanly (matching standard LM serving)!
    uint32_t max_blocks = (prompt_len > 1u) ? ((prompt_len - 1u) >> SCHED_PAGE_SHIFT) : 0u;
    uint64_t cur_parent = 0ull;
    uint64_t tick = ++eng->prefix_cache.tick;

    // Walk exact 256-token radix chain; intermediate blocks inside a large prefill chunk (e.g. 4096)
    // may hold exact KV pages with kda_ckpt_slot == SCHED_INVALID_SLOT, while chunk-end boundaries
    // carry exact KDA checkpoints. We pin ONLY up to the deepest matched block with a valid exact KDA
    // checkpoint so KDA restoration is ALWAYS 100% bit-exact (KL = 0.0)!
    std::vector<PrefixNode*> matched_nodes;
    matched_nodes.reserve(max_blocks);
    int32_t deepest_kda_idx = -1;
    for (uint32_t b = 0u; b < max_blocks; b++) {
        const uint32_t* blk_ptr = prompt_tokens + size_t(b) * SCHED_PAGE_TOKENS;
        PrefixNode* node = find_exact_child(eng->prefix_cache, cur_parent, blk_ptr, eng->cfg.model_precision_id);
        if (!node || node->kv_phys_page == SCHED_INVALID_SLOT) break;
        matched_nodes.push_back(node);
        if (node->kda_ckpt_slot != SCHED_INVALID_SLOT) {
            deepest_kda_idx = int32_t(b);
        }
        cur_parent = node->node_id;
    }

    cur_parent = 0ull;
    if (deepest_kda_idx >= 0) {
        const uint32_t n_pin = uint32_t(deepest_kda_idx) + 1u;
        for (uint32_t b = 0u; b < n_pin; b++) {
            PrefixNode* node = matched_nodes[b];
            node->pin_count++;
            node->lru_tick = tick;
            if (eng->current_epoch > node->last_use_epoch) node->last_use_epoch = eng->current_epoch;
            eng->kv_pool.retain(node->kv_phys_page, false);
            seq.kv_pages.push_back(node->kv_phys_page);
            seq.pinned_prefix_nodes.push_back(node->node_id);
            cur_parent = node->node_id;
        }
        PrefixNode* tip    = matched_nodes[deepest_kda_idx];
        res.matched_blocks = n_pin;
        res.matched_tokens = n_pin * SCHED_PAGE_TOKENS;
        res.kda_ckpt_slot  = tip->kda_ckpt_slot;
        res.cache_node_id  = tip->node_id;
    }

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

void prefix_cache_register_completed_blocks(
    SchedEngine* eng, SequenceState& seq, uint32_t kda_slot_at_block_end)
{
    if (!eng || kda_slot_at_block_end == SCHED_INVALID_SLOT) return;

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

    // Pre-check KDA checkpoint cap before inserting a multi-block chain so we don't leave
    // dangling KV-only intermediate blocks without a terminating exact KDA checkpoint.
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
    if (max_prefix_kda == 0u) return;
    if (!eng->kda_pool.in_prefix_cache[kda_slot_at_block_end]) {
        while (count_prefix_kda() >= max_prefix_kda) {
            uint64_t freed = sched_v7_prefix_cache_evict_lru(eng, 1ull);
            if (freed == 0ull) break;
        }
        if (count_prefix_kda() >= max_prefix_kda) return;
    }

    for (uint32_t b = seq.prefix_cached_blocks; b < completed_blocks; b++) {
        if (b >= seq.kv_pages.size() || size_t(b + 1u) * SCHED_PAGE_TOKENS > seq.tokens.size()) break;

        // Intermediate blocks in a multi-block chunk (e.g. M=4096 -> 16 blocks) store exact KV pages
        // with kda_ckpt_slot = SCHED_INVALID_SLOT (0 KDA slots used!), while the final block attaches
        // the exact KDA checkpoint (1 KDA slot per full prefill chunk!).
        const bool is_tip = (b + 1u == completed_blocks);
        const uint32_t ckpt_slot = is_tip ? kda_slot_at_block_end : SCHED_INVALID_SLOT;

        const uint32_t* blk_tokens = seq.tokens.data() + size_t(b) * SCHED_PAGE_TOKENS;
        uint64_t tick = ++eng->prefix_cache.tick;

        PrefixNode* existing = find_exact_child(
            eng->prefix_cache, seq.prefix_tip_node, blk_tokens, eng->cfg.model_precision_id);
        if (existing) {
            if (is_tip && existing->kda_ckpt_slot == SCHED_INVALID_SLOT) {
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
        prefix_hash_block(blk_tokens, &hlo, &hhi);
        auto node = std::make_unique<PrefixNode>();
        node->node_id = eng->prefix_cache.next_node_id++;
        node->parent_id = seq.prefix_tip_node;
        node->key = PrefixBlockKey{seq.prefix_tip_node, hlo, hhi, eng->cfg.model_precision_id};
        std::memcpy(node->tokens, blk_tokens, SCHED_PAGE_TOKENS * sizeof(uint32_t));
        node->kv_phys_page   = seq.kv_pages[b];
        node->kda_ckpt_slot  = ckpt_slot;
        node->pin_count      = 1u;
        node->lru_tick       = tick;
        node->last_use_epoch = eng->current_epoch;

        eng->kv_pool.retain(node->kv_phys_page, true);
        if (ckpt_slot != SCHED_INVALID_SLOT) {
            eng->kda_pool.retain(ckpt_slot, true);
        }

        uint64_t nid = node->node_id;
        if (node->parent_id != 0ull) {
            auto pit = eng->prefix_cache.nodes.find(node->parent_id);
            if (pit != eng->prefix_cache.nodes.end()) {
                pit->second->children.push_back(nid);
            }
        }
        eng->prefix_cache.index[node->key].push_back(nid);
        eng->prefix_cache.nodes.emplace(nid, std::move(node));

        seq.pinned_prefix_nodes.push_back(nid);
        seq.prefix_tip_node = nid;
        seq.prefix_cached_blocks = b + 1u;
    }
}

}  // namespace kimi::sched

extern "C" {

uint64_t sched_v7_prefix_cache_evict_lru(SchedEngine* eng, uint64_t target_free_bytes) {
    if (!eng || target_free_bytes == 0ull) return 0ull;
    // Poll completed GPU events first so already-completed blocks reclaim immediately!
    eng->reclaim_all(eng->completed_epoch);
    uint64_t safe_ep = eng->safe_reclaim_epoch(eng->completed_epoch);
    uint64_t freed_total = 0ull;

    while (freed_total < target_free_bytes) {
        // Prefer oldest unpinned LEAF whose GPU epoch already completed (last_use_epoch <= safe_ep);
        // if none exist, fall back to oldest unpinned leaf (retiring safely behind last_use_epoch!).
        uint64_t victim_ready = 0ull;
        uint64_t tick_ready   = std::numeric_limits<uint64_t>::max();
        uint64_t victim_any   = 0ull;
        uint64_t tick_any     = std::numeric_limits<uint64_t>::max();
        for (const auto& kv : eng->prefix_cache.nodes) {
            const auto& nd = kv.second;
            if (nd->pin_count == 0u && nd->children.empty()) {
                if (nd->last_use_epoch <= safe_ep &&
                    (nd->lru_tick < tick_ready ||
                     (nd->lru_tick == tick_ready && (victim_ready == 0ull || nd->node_id < victim_ready)))) {
                    tick_ready   = nd->lru_tick;
                    victim_ready = nd->node_id;
                }
                if (nd->lru_tick < tick_any ||
                    (nd->lru_tick == tick_any && (victim_any == 0ull || nd->node_id < victim_any))) {
                    tick_any   = nd->lru_tick;
                    victim_any = nd->node_id;
                }
            }
        }
        uint64_t victim_id = (victim_ready != 0ull) ? victim_ready : victim_any;
        if (victim_id == 0ull) break;  // No evictable unpinned leaves left

        auto it = eng->prefix_cache.nodes.find(victim_id);
        if (it == eng->prefix_cache.nodes.end()) break;
        auto victim = std::move(it->second);
        eng->prefix_cache.nodes.erase(it);

        // Detach from parent's children list
        if (victim->parent_id != 0ull) {
            auto pit = eng->prefix_cache.nodes.find(victim->parent_id);
            if (pit != eng->prefix_cache.nodes.end()) {
                auto& ch = pit->second->children;
                ch.erase(std::remove(ch.begin(), ch.end(), victim_id), ch.end());
            }
        }

        // Remove from hash index
        auto iit = eng->prefix_cache.index.find(victim->key);
        if (iit != eng->prefix_cache.index.end()) {
            auto& vec = iit->second;
            vec.erase(std::remove(vec.begin(), vec.end(), victim_id), vec.end());
            if (vec.empty()) eng->prefix_cache.index.erase(iit);
        }

        // P0 #13: Retire BOTH KV page and KDA checkpoint slot behind victim->last_use_epoch!
        // If victim->last_use_epoch <= safe_ep, reclaim_all immediately returns them to free_list;
        // if GPU stream work from last_use_epoch is still active, they remain safely protected!
        uint32_t kv_before  = eng->kv_pool.used_pages;
        uint32_t kda_before = eng->kda_pool.used_slots;
        if (victim->kv_phys_page != SCHED_INVALID_SLOT) {
            eng->kv_pool.release_safe(victim->kv_phys_page, victim->last_use_epoch, true);
        }
        if (victim->kda_ckpt_slot != SCHED_INVALID_SLOT) {
            eng->kda_pool.release_safe(victim->kda_ckpt_slot, victim->last_use_epoch, true);
        }
        eng->reclaim_all(eng->completed_epoch);

        uint64_t freed_this = uint64_t(kv_before - eng->kv_pool.used_pages) * eng->kv_page_bytes +
                              uint64_t(kda_before - eng->kda_pool.used_slots) * eng->kda_slot_bytes;
        // Count at least 1 byte progress if node was evicted (even if still retired-pending or shared)
        freed_total += (freed_this > 0ull) ? freed_this : 1ull;
    }

    return freed_total;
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
            eng->prefix_cache, cur_parent, blk_ptr, eng->cfg.model_precision_id);
        if (!node || node->kv_phys_page == SCHED_INVALID_SLOT) break;
        if (node->kda_ckpt_slot != SCHED_INVALID_SLOT) {
            deepest_kda_blocks = b + 1u;
        }
        cur_parent = node->node_id;
    }
    return deepest_kda_blocks;
}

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
    const uint32_t world = eng->kv_pool.world_size ? eng->kv_pool.world_size : 1u;

    std::vector<uint32_t> need_per_owner(world, 0u);
    for (uint32_t b = start_block; b < end_block; b++) {
        need_per_owner[b % world]++;
    }

    auto buckets_ready = [&]() -> bool {
        for (uint32_t r = 0u; r < world; r++) {
            if (eng->kv_pool.free_count_for_owner(r) < need_per_owner[r]) return false;
        }
        return true;
    };

    eng->reclaim_all(eng->completed_epoch);
    if (!eng->ensure_admission(num_blocks, 1u)) {
        return SCHED_ERR_ADMISSION;
    }
    while (!buckets_ready()) {
        uint64_t freed = sched_v7_prefix_cache_evict_lru(eng, 1ull);
        eng->reclaim_all(eng->completed_epoch);
        if (freed == 0ull) break;
    }
    if (!buckets_ready() || !eng->ensure_admission(num_blocks, 1u)) {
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
        if (p >= eng->kv_pool.total_pages ||
            eng->kv_pool.refcount[p] == 0u ||
            eng->kv_pool.in_prefix_cache[p] != 0u) {
            return SCHED_ERR_INVALID_ARG;
        }
    }

    // Verify existing L1 ancestor chain [0 .. start_block-1] BEFORE mutating anything.
    uint64_t cur_parent = 0ull;
    for (uint32_t b = 0u; b < start_block; b++) {
        const uint32_t* blk_tokens = prompt_tokens + size_t(b) * SCHED_PAGE_TOKENS;
        kimi::sched::PrefixNode* anc = kimi::sched::find_exact_child(
            eng->prefix_cache, cur_parent, blk_tokens, eng->cfg.model_precision_id);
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
            eng->prefix_cache, cur_parent, blk_tokens, eng->cfg.model_precision_id);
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
        kimi::sched::prefix_hash_block(blk_tokens, &hlo, &hhi);
        auto node = std::make_unique<kimi::sched::PrefixNode>();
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
        eng->prefix_cache.nodes.emplace(nid, std::move(node));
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
            if (p < eng->kv_pool.total_pages && eng->kv_pool.in_prefix_cache[p] == 0u) {
                eng->kv_pool.release_immediate(p, false);
            }
        }
    }
    if (kda_slot < eng->kda_pool.total_slots && eng->kda_pool.in_prefix_cache[kda_slot] == 0u) {
        eng->kda_pool.release_immediate(kda_slot, false);
    }
}

}  // extern "C"
