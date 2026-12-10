// Scheduler test of replicated head pages on the real scheduler in metadata-only mode (no GPU slabs, no CUDA call;
// runs on a machine without a GPU). A sequence's first 8 logical pages come from the small replicated pool; finished
// requests keep their pages in the prefix cache, and admission evicts cached replicated leaves that nothing else
// references so that later head pages are replicated again (SchedEngine::ensure_admission). Checks:
//   - 40 short requests (two pages each, at most 16 live) all get replicated head pages and no sharded fallback;
//     with that eviction switched off the pool is empty from the 33rd request on;
//   - a cached entry that a live sequence shares is not evicted;
//   - a cached entry with sharded pages is not evicted to obtain replicated pages: the head page falls back to sharded
//     until total memory pressure has evicted its sharded tail;
//   - when total room evicts a cached prefix's sharded tail, its replicated parent is evicted for the head page in the
//     same admission;
//   - two schedulers of different ranks fed the same calls end with identical pools, caches and page tables;
//   - the single-pass eviction picks the same victims in the same order as a fresh scan before every victim.
#include "sched_v7.h"
#include "sched_internal.h"

#include <algorithm>
#include <cstdio>
#include <deque>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

static int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            g_failures++;                                                          \
        }                                                                          \
    } while (0)

namespace {

constexpr uint32_t kPage = SCHED_PAGE_TOKENS;
constexpr uint32_t kWorld = 6u;

using EnginePtr = std::unique_ptr<SchedEngine, decltype(&sched_v7_free)>;

EnginePtr make_engine(uint32_t repl_pages, uint32_t rank = 0u) {
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.world_size = kWorld;
    cfg.rank = rank;
    cfg.allocate_gpu_slabs = 0;
    cfg.kv_phys_pages = 8192;
    cfg.repl_kv_pages = repl_pages;
    cfg.max_seq_pages = 1024;
    cfg.num_kda_layers = 1;
    cfg.num_mla_layers = 1;
    SchedEngine* raw = nullptr;
    if (sched_v7_init(&cfg, &raw) != SCHED_OK) raw = nullptr;
    if (raw) sched_v7_set_lockstep_reclaim(raw, 1u);
    return EnginePtr(raw, sched_v7_free);
}

std::vector<uint32_t> make_prompt(uint32_t n, uint32_t seed) {
    std::vector<uint32_t> p(n);
    for (uint32_t i = 0; i < n; i++) p[i] = 1000u + ((i * 2654435761u) ^ (seed * 40503u)) % 50000u;
    return p;
}

bool is_repl(uint32_t page) { return (page & SCHED_PAGE_REPL_BIT) != 0u; }

uint32_t repl_heads(const SchedEngine* e, uint32_t sid) {
    const auto& pages = e->seqs[sid].kv_pages;
    uint32_t n = 0;
    for (size_t lp = 0; lp < pages.size() && lp < 8u; lp++) n += is_repl(pages[lp]) ? 1u : 0u;
    return n;
}

uint32_t head_count(const SchedEngine* e, uint32_t sid) {
    return uint32_t(std::min<size_t>(e->seqs[sid].kv_pages.size(), 8u));
}

// Acquires `prompt` (prefix cache on) and prefills it in one C=1 step, registering its completed blocks. Returns the
// sequence id, or SCHED_INVALID_SEQ.
uint32_t run_prefill(SchedEngine* e, const std::vector<uint32_t>& prompt) {
    const uint32_t n = uint32_t(prompt.size());
    uint32_t sid = SCHED_INVALID_SEQ;
    SchedPrefixMatch pm{};
    if (sched_v7_seq_create(e, prompt.data(), n, 64u, 0, 1u, &sid, &pm) != SCHED_OK) return SCHED_INVALID_SEQ;
    const uint32_t pos = e->seqs[sid].prefill_done;
    if (pos < n) {
        uint32_t slot = SCHED_INVALID_SLOT, need = 0;
        if (sched_v7_c1_prepare_step(e, sid, n, 1u, 1u, &slot, &need, 0) != SCHED_OK) return SCHED_INVALID_SEQ;
        const uint32_t reg = (n % kPage == 0u) ? 1u : 0u;
        if (sched_v7_c1_finalize_step(e, sid, nullptr, n - pos, 1u, reg, slot, 0) != SCHED_OK) return SCHED_INVALID_SEQ;
    }
    return sid;
}

void release(SchedEngine* e, uint32_t sid) {
    CHECK(sched_v7_seq_release(e, sid, 0) == SCHED_OK);
    sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
}

uint64_t evictions(const SchedEngine* e) {
    uint64_t n = 0;
    sched_v7_get_repl_head_stats(e, &n, nullptr);
    return n;
}

uint64_t fallbacks(const SchedEngine* e) {
    uint64_t n = 0;
    sched_v7_get_repl_head_stats(e, nullptr, &n);
    return n;
}

// Page accounting: free + used = total, and every replicated page is either free or referenced.
bool pool_consistent(const SchedEngine* e) {
    const auto& p = e->kv_pool;
    if (p.free_count() + p.used_pages != p.total_pages) return false;
    uint32_t repl_ref = 0;
    for (uint32_t i = p.sharded_pages; i < p.total_pages; i++) repl_ref += p.refcount[i] != 0u ? 1u : 0u;
    return repl_ref + p.repl_free.size() == p.total_pages - p.sharded_pages;
}

struct WindowResult {
    uint32_t requests = 0;
    uint32_t fully_replicated = 0;  // requests whose head pages were all replicated
    int32_t first_sharded = -1;     // first request with a sharded head page
};

// `n` short requests (`tokens` each, distinct) acquired, prefilled and published one after another; once `live` are
// running, the oldest is released before the next is acquired. All are released at the end.
WindowResult run_window(SchedEngine* e, uint32_t n, uint32_t tokens, uint32_t live, uint32_t seed0) {
    WindowResult r;
    std::deque<uint32_t> running;
    for (uint32_t i = 0; i < n; i++) {
        if (running.size() == live) {
            release(e, running.front());
            running.pop_front();
        }
        const uint32_t sid = run_prefill(e, make_prompt(tokens, seed0 + i));
        CHECK(sid != SCHED_INVALID_SEQ);
        if (sid == SCHED_INVALID_SEQ) break;
        r.requests++;
        if (repl_heads(e, sid) == head_count(e, sid)) {
            r.fully_replicated++;
        } else if (r.first_sharded < 0) {
            r.first_sharded = int32_t(i);
        }
        running.push_back(sid);
    }
    while (!running.empty()) {
        release(e, running.front());
        running.pop_front();
    }
    return r;
}

// (a) The many-stream regression: 40 two-page requests, at most 16 live, a 64-page replicated pool.
void test_short_requests_window() {
    for (bool evict : {true, false}) {
        auto e = make_engine(64u);
        CHECK(e != nullptr);
        if (!e) return;
        e->repl_head_evict = evict;
        const WindowResult r = run_window(e.get(), 40u, 2u * kPage, 16u, 1u);
        CHECK(r.requests == 40u);
        CHECK(pool_consistent(e.get()));
        if (evict) {
            CHECK(r.fully_replicated == 40u && r.first_sharded == -1);
            CHECK(fallbacks(e.get()) == 0u);
            // Requests 32..39 each evict the two nodes of the oldest cached request.
            CHECK(evictions(e.get()) == 16u);
            CHECK(sched_v7_prefix_cache_num_blocks(e.get()) == 64u);
            CHECK(e->kv_pool.repl_free.empty());
        } else {
            // 16 live + 16 cached two-page requests fill the 64 pages: request 32 is the first without them.
            CHECK(r.first_sharded == 32 && r.fully_replicated == 32u);
            CHECK(fallbacks(e.get()) == 16u);
            CHECK(evictions(e.get()) == 0u);
        }
        std::printf("  window, eviction %s: %u of %u requests with replicated heads, first sharded %d, evictions %llu, "
                    "sharded fallbacks %llu\n", evict ? "on " : "off", r.fully_replicated, r.requests, r.first_sharded,
                    (unsigned long long)evictions(e.get()), (unsigned long long)fallbacks(e.get()));
    }
}

// (b) A cached entry that a live sequence shares (prefix hit) holds its pages by reference: it is not evicted, while
// an unshared cached entry is.
void test_shared_entry_kept() {
    auto e = make_engine(8u);
    CHECK(e != nullptr);
    if (!e) return;
    const std::vector<uint32_t> hist = make_prompt(3u * kPage, 500u);
    const uint32_t a = run_prefill(e.get(), hist);
    CHECK(a != SCHED_INVALID_SEQ);
    const std::vector<uint32_t> a_pages = e->seqs[a].kv_pages;
    release(e.get(), a);
    // b hits a's three cached blocks and takes one fresh head page: 4 of 8 replicated pages left.
    std::vector<uint32_t> turn = hist;
    const std::vector<uint32_t> tail = make_prompt(100u, 501u);
    turn.insert(turn.end(), tail.begin(), tail.end());
    const uint32_t b = run_prefill(e.get(), turn);
    CHECK(b != SCHED_INVALID_SEQ);
    CHECK(e->seqs[b].prefix_cached_tokens == 3u * kPage);
    CHECK(std::equal(a_pages.begin(), a_pages.end(), e->seqs[b].kv_pages.begin()));
    CHECK(repl_heads(e.get(), b) == 4u && e->kv_pool.repl_free.size() == 4u);
    // d is cached and unshared; s stays live: the pool is empty.
    const uint32_t d = run_prefill(e.get(), make_prompt(2u * kPage, 502u));
    release(e.get(), d);
    const uint32_t s = run_prefill(e.get(), make_prompt(2u * kPage, 503u));
    CHECK(s != SCHED_INVALID_SEQ && repl_heads(e.get(), s) == 2u);
    CHECK(e->kv_pool.repl_free.empty());
    const uint32_t blocks0 = sched_v7_prefix_cache_num_blocks(e.get());
    // c evicts d's entry, not the one b shares.
    const uint32_t c = run_prefill(e.get(), make_prompt(2u * kPage, 504u));
    CHECK(c != SCHED_INVALID_SEQ && repl_heads(e.get(), c) == 2u);
    CHECK(evictions(e.get()) == 2u && fallbacks(e.get()) == 0u);
    CHECK(sched_v7_prefix_cache_num_blocks(e.get()) == blocks0 - 2u + 2u);  // d's two nodes out, c's two in
    for (uint32_t p : a_pages) CHECK(e->kv_pool.refcount[e->kv_pool.index(p)] == 2u);  // cache + b
    // Nothing unshared is left: the next request falls back to sharded head pages, b's entry stays.
    const uint32_t f = run_prefill(e.get(), make_prompt(2u * kPage, 505u));
    CHECK(f != SCHED_INVALID_SEQ && repl_heads(e.get(), f) == 0u);
    CHECK(evictions(e.get()) == 2u && fallbacks(e.get()) == 2u);
    for (uint32_t p : a_pages) CHECK(e->kv_pool.refcount[e->kv_pool.index(p)] == 2u);
    CHECK(std::equal(a_pages.begin(), a_pages.end(), e->seqs[b].kv_pages.begin()));
    CHECK(pool_consistent(e.get()));
    std::printf("  shared entry: kept (refcount 2 on its %zu pages), unshared entry evicted, then %llu sharded "
                "fallbacks\n", a_pages.size(), (unsigned long long)fallbacks(e.get()));
}

// (c) A cached 10-page conversation (8 replicated head pages, 2 sharded) is not evicted to obtain replicated pages:
// the new head pages fall back to sharded. Once total pressure has evicted its sharded tail, its last head page is a
// replicated leaf like any other and can be evicted.
void test_long_entry_not_evicted() {
    auto e = make_engine(8u);
    CHECK(e != nullptr);
    if (!e) return;
    const uint32_t l = run_prefill(e.get(), make_prompt(10u * kPage, 600u));
    CHECK(l != SCHED_INVALID_SEQ);
    CHECK(repl_heads(e.get(), l) == 8u && !e->seqs[l].all_pages_replicated);
    const std::vector<uint32_t> l_pages = e->seqs[l].kv_pages;
    release(e.get(), l);
    CHECK(e->kv_pool.repl_free.empty() && sched_v7_prefix_cache_num_blocks(e.get()) == 10u);
    const uint32_t s = run_prefill(e.get(), make_prompt(2u * kPage, 601u));
    CHECK(s != SCHED_INVALID_SEQ && repl_heads(e.get(), s) == 0u);
    CHECK(evictions(e.get()) == 0u && fallbacks(e.get()) == 2u);
    CHECK(sched_v7_prefix_cache_num_blocks(e.get()) == 12u);  // l's 10 + s's 2
    for (uint32_t p : l_pages) CHECK(e->kv_pool.refcount[e->kv_pool.index(p)] == 1u);
    // Total pressure takes the oldest leaves: l's two sharded tail nodes.
    CHECK(sched_v7_prefix_cache_evict_lru(e.get(), 1u) > 0u);
    CHECK(sched_v7_prefix_cache_evict_lru(e.get(), 1u) > 0u);
    CHECK(sched_v7_prefix_cache_num_blocks(e.get()) == 10u && e->kv_pool.repl_free.empty());
    const uint32_t t = run_prefill(e.get(), make_prompt(kPage + 7u, 602u));
    CHECK(t != SCHED_INVALID_SEQ && repl_heads(e.get(), t) == 2u);
    CHECK(evictions(e.get()) == 2u && fallbacks(e.get()) == 2u);
    CHECK(sched_v7_prefix_cache_num_blocks(e.get()) == 8u);  // l's head pages 0..5 + s's 2 (t is not page-aligned)
    CHECK(pool_consistent(e.get()));
    std::printf("  long entry: kept while it has a sharded tail (%llu fallbacks), its head leaves evicted after\n",
                (unsigned long long)fallbacks(e.get()));
}

// (c2) Total room first evicts the oldest leaf, the sharded tail of a cached 9-page prefix; that leaves the prefix's
// last replicated page an eligible leaf, and the same admission evicts it for the head page instead of handing out a
// sharded page.
void test_lru_exposes_replica() {
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.world_size = kWorld;
    cfg.allocate_gpu_slabs = 0;
    cfg.kv_phys_pages = 12;
    cfg.repl_kv_pages = 8;
    cfg.max_seq_pages = 64;
    cfg.num_kda_layers = 1;
    cfg.num_mla_layers = 1;
    SchedEngine* raw = nullptr;
    CHECK(sched_v7_init(&cfg, &raw) == SCHED_OK);
    if (!raw) return;
    EnginePtr e(raw, sched_v7_free);
    sched_v7_set_lockstep_reclaim(raw, 1u);
    const uint32_t l = run_prefill(raw, make_prompt(9u * kPage, 650u));
    CHECK(l != SCHED_INVALID_SEQ && repl_heads(raw, l) == 8u);
    release(raw, l);
    // A live 11-page sequence takes the other 11 sharded pages (its heads fall back: nothing replicated is eligible).
    const uint32_t hog = run_prefill(raw, make_prompt(11u * kPage, 651u));
    CHECK(hog != SCHED_INVALID_SEQ && repl_heads(raw, hog) == 0u && fallbacks(raw) == 8u);
    CHECK(raw->kv_pool.free_count() == 0u);
    const uint32_t s = run_prefill(raw, make_prompt(2u * kPage, 652u));
    CHECK(s != SCHED_INVALID_SEQ && repl_heads(raw, s) == 2u);
    CHECK(evictions(raw) == 2u && fallbacks(raw) == 8u);
    CHECK(sched_v7_prefix_cache_num_blocks(raw) == 6u + 11u + 2u);  // l's first 6, hog's 11, s's 2
    CHECK(pool_consistent(raw));
    std::printf("  total-room eviction exposes a replicated leaf: head pages replicated=%u, evictions %llu\n",
                repl_heads(raw, s), (unsigned long long)evictions(raw));
}

// Everything the scheduler decides from: pools, retirement queue, cache nodes, sequences and counters.
struct Snapshot {
    std::vector<uint32_t> repl_free, refcount;
    std::vector<uint8_t> in_cache;
    std::vector<std::vector<uint32_t>> owner_free;
    std::vector<std::pair<uint32_t, uint64_t>> retired;
    std::vector<uint32_t> kda_free;
    std::map<uint64_t, std::tuple<uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, std::vector<uint64_t>>> nodes;
    std::vector<std::vector<uint32_t>> seq_pages;
    std::vector<uint32_t> seq_state;
    uint64_t evictions = 0, fallbacks = 0, epoch = 0;
    bool operator==(const Snapshot& o) const {
        return repl_free == o.repl_free && refcount == o.refcount && in_cache == o.in_cache &&
               owner_free == o.owner_free && retired == o.retired && kda_free == o.kda_free && nodes == o.nodes &&
               seq_pages == o.seq_pages && seq_state == o.seq_state && evictions == o.evictions &&
               fallbacks == o.fallbacks && epoch == o.epoch;
    }
};

Snapshot snapshot(const SchedEngine* e) {
    Snapshot s;
    s.repl_free = e->kv_pool.repl_free;
    s.refcount = e->kv_pool.refcount;
    s.in_cache = e->kv_pool.in_prefix_cache;
    s.owner_free = e->kv_pool.owner_free;
    for (const auto& r : e->kv_pool.retired) s.retired.emplace_back(r.page, r.retire_epoch);
    s.kda_free = e->kda_pool.free_list;
    for (const auto& kv : e->prefix_cache.nodes) {
        const auto& n = *kv.second;
        s.nodes[kv.first] = std::make_tuple(n.parent_id, n.kv_phys_page, n.kda_ckpt_slot, n.pin_count, n.lru_tick,
                                            n.children);
    }
    for (const auto& q : e->seqs) {
        s.seq_pages.push_back(q.kv_pages);
        s.seq_state.push_back(uint32_t(q.state));
    }
    s.evictions = evictions(e);
    s.fallbacks = fallbacks(e);
    s.epoch = e->current_epoch;
    return s;
}

// A mixed load: a long cached conversation, a follow-up that hits it, and windows of short requests that evict,
// fall back and evict again.
void mixed_load(SchedEngine* e) {
    const std::vector<uint32_t> hist = make_prompt(10u * kPage, 700u);
    release(e, run_prefill(e, hist));
    std::vector<uint32_t> turn = hist;
    const std::vector<uint32_t> tail = make_prompt(300u, 701u);
    turn.insert(turn.end(), tail.begin(), tail.end());
    const uint32_t hit = run_prefill(e, turn);
    run_window(e, 30u, 2u * kPage, 12u, 800u);
    release(e, hit);
    run_window(e, 25u, 3u * kPage, 16u, 900u);
    sched_v7_prefix_cache_evict_lru(e, 1u);
    run_window(e, 20u, 2u * kPage, 16u, 1000u);
}

// (d) The decisions are a pure function of the scheduler state: ranks fed the same calls end identical.
void test_rank_determinism() {
    auto a = make_engine(64u, 0u), b = make_engine(64u, 5u);
    CHECK(a && b);
    if (!a || !b) return;
    mixed_load(a.get());
    mixed_load(b.get());
    const bool equal = snapshot(a.get()) == snapshot(b.get());
    CHECK(equal);
    CHECK(evictions(a.get()) > 0u);
    CHECK(pool_consistent(a.get()) && pool_consistent(b.get()));
    std::printf("  ranks 0 and 5 after a mixed load: identical=%d (evictions %llu, sharded fallbacks %llu, cache %u "
                "blocks)\n", equal ? 1 : 0, (unsigned long long)evictions(a.get()),
                (unsigned long long)fallbacks(a.get()), sched_v7_prefix_cache_num_blocks(a.get()));
}

// The eviction before the single-pass heap: a fresh scan of every node before each victim.
uint32_t reference_evict_repl_leaves(SchedEngine* e, uint32_t want_free) {
    uint32_t evicted = 0;
    while (e->kv_pool.repl_free.size() < want_free) {
        const uint64_t safe_ep = e->safe_reclaim_epoch(e->completed_epoch);
        const kimi::sched::PrefixNode* victim = nullptr;
        for (const auto& kv : e->prefix_cache.nodes) {
            const kimi::sched::PrefixNode* nd = kv.second.get();
            if (!kimi::sched::prefix_cache_repl_leaf_evictable(e, nd, safe_ep)) continue;
            if (!victim || std::tie(nd->lru_tick, nd->node_id) < std::tie(victim->lru_tick, victim->node_id)) {
                victim = nd;
            }
        }
        if (!victim) break;
        const size_t before = e->kv_pool.repl_free.size();
        if (!kimi::sched::prefix_cache_evict_leaf(e, victim->node_id)) break;
        e->reclaim_all(e->completed_epoch);
        ++evicted;
        ++e->repl_head_evictions;
        if (e->kv_pool.repl_free.size() <= before) break;
    }
    return evicted;
}

// A branching cache built without replica eviction: shared base prefixes with page-aligned tails of several lengths,
// follow-ups that hit a base (re-ticking its nodes, so parents can be newer than their children), short and long
// requests, at most 12 live, all released at the end.
void branching_load(SchedEngine* e, uint32_t seed) {
    e->repl_head_evict = false;
    uint32_t x = seed * 2654435761u + 1u;
    auto rnd = [&x](uint32_t n) { x = x * 1664525u + 1013904223u; return (x >> 8) % n; };
    std::vector<std::vector<uint32_t>> bases;
    for (uint32_t b = 0; b < 5; b++) bases.push_back(make_prompt((1u + rnd(6)) * kPage, 3000u + seed * 10u + b));
    std::deque<uint32_t> running;
    for (uint32_t i = 0; i < 60; i++) {
        if (running.size() == 12u || (running.size() > 0u && rnd(3) == 0u)) {
            release(e, running.front());
            running.pop_front();
        }
        std::vector<uint32_t> p;
        if (rnd(4) == 0u) {
            p = make_prompt((1u + rnd(3)) * kPage, 4000u + seed * 100u + i);
        } else {
            p = bases[rnd(uint32_t(bases.size()))];
            const std::vector<uint32_t> t = make_prompt(rnd(5) * kPage + (rnd(2) ? 0u : 37u), 5000u + seed * 100u + i);
            p.insert(p.end(), t.begin(), t.end());
        }
        const uint32_t sid = run_prefill(e, p);
        CHECK(sid != SCHED_INVALID_SEQ);
        if (sid != SCHED_INVALID_SEQ) running.push_back(sid);
    }
    while (!running.empty()) {
        release(e, running.front());
        running.pop_front();
    }
    e->repl_head_evict = true;
}

// (e) The single-pass heap evicts the same leaves in the same order as a fresh scan per victim: for every shortfall
// k on branching caches, the pools (replicated free list order = victim order), caches and counters are identical.
void test_heap_matches_reference() {
    uint32_t cases = 0, max_k = 0, parents_exposed = 0;
    for (uint32_t seed = 1; seed <= 6; seed++) {
        auto probe = make_engine(64u);
        CHECK(probe != nullptr);
        if (!probe) return;
        branching_load(probe.get(), seed);
        const uint32_t cached_repl = 64u - uint32_t(probe->kv_pool.repl_free.size());
        for (uint32_t k = 1; k <= cached_repl + 1u; k++) {
            auto a = make_engine(64u), b = make_engine(64u);
            CHECK(a && b);
            if (!a || !b) return;
            branching_load(a.get(), seed);
            branching_load(b.get(), seed);
            const uint32_t want = uint32_t(a->kv_pool.repl_free.size()) + k;
            uint32_t eligible0 = 0;
            for (const auto& kv : a->prefix_cache.nodes) {
                eligible0 += kimi::sched::prefix_cache_repl_leaf_evictable(a.get(), kv.second.get(), a->completed_epoch);
            }
            const uint32_t na = kimi::sched::prefix_cache_evict_repl_leaves(a.get(), want);
            const uint32_t nb = reference_evict_repl_leaves(b.get(), want);
            CHECK(na == nb);
            CHECK(snapshot(a.get()) == snapshot(b.get()));
            cases++;
            max_k = std::max(max_k, na);
            if (na > eligible0) parents_exposed++;  // took parents that became leaves during the call
        }
    }
    std::printf("  single-pass heap vs a scan per victim: %u cases identical, up to %u victims per call, %u calls "
                "took parents exposed during the call\n", cases, max_k, parents_exposed);
}

}  // namespace

int main() {
    test_short_requests_window();
    test_shared_entry_kept();
    test_long_entry_not_evicted();
    test_lru_exposes_replica();
    test_rank_determinism();
    test_heap_matches_reference();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_repl_head_sched_host: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_repl_head_sched_host: all tests passed\n");
    return 0;
}
