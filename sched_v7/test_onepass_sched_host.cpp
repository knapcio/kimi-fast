// Scheduler test of the one-pass C=1 prefill plan (prefill_plan.h, KIMI_PREFILL_ONE_PASS) on the real scheduler in
// metadata-only mode (no GPU slabs, no CUDA call; runs on a machine without a GPU). It drives the scheduler calls of
// exec_batch_c1_fast_prefill for the chunk plan and for the one-pass plan on identically built schedulers and checks:
//   - with 0, 1 and 2 free KDA slots at the merged pass (tight pools), the one-pass run makes progress whenever the
//     chunk plan does: a merge that does not fit falls back to the chunk in the same prepare;
//   - the radix chain it leaves (blocks, and which blocks carry a KDA checkpoint) equals the chunk plan's, and so do
//     the KDA slots and KV pages in use afterwards;
//   - a merged prepare undone after a rejected agreement leaves the sequence and the pools exactly as before.
#include "prefill_plan.h"
#include "sched_v7.h"
#include "sched_internal.h"
#include "../include/kimi_prefill_dynk.h"
#include "../include/kimi_vision_inject.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#if KIMI_PREFILL_SUPERCHUNK
#include <cstdlib>
#include <new>
static bool count_allocations = false;
static size_t step_allocations = 0;
static size_t fail_nth_allocation = 0;
void* operator new(size_t n) {
    if (count_allocations) ++step_allocations;
    if (fail_nth_allocation && --fail_nth_allocation == 0) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
#endif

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
constexpr uint32_t kKvCap = 2048u;     // replicated range of a fresh prompt under sharded KV
constexpr uint32_t kMaxChunk = 4096u;  // pf_v7_chunk_m
constexpr SchedV7C1MergeLimits kLimits = {2048u, 16384u, 262144u};

using EnginePtr = std::unique_ptr<SchedEngine, decltype(&sched_v7_free)>;

EnginePtr make_engine(uint32_t kda_slots, uint32_t world = 1u, uint32_t rank = 0u) {
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.world_size = world;
    cfg.rank = rank;
    cfg.allocate_gpu_slabs = 0;
    cfg.kv_phys_pages = 2048;
    cfg.repl_kv_pages = world > 1u ? 8u : 0u;
    cfg.max_seq_pages = 1024;
    cfg.num_kda_layers = 1;
    cfg.num_mla_layers = 1;
    cfg.kda_slab_slots = kda_slots;
    SchedEngine* raw = nullptr;
    if (sched_v7_init(&cfg, &raw) != SCHED_OK) raw = nullptr;
#if KIMI_PREFILL_SUPERCHUNK
    if (raw && sched_v7_reserve_prefill_prefix(raw) != SCHED_OK) { sched_v7_free(raw); raw = nullptr; }
#endif
    return EnginePtr(raw, sched_v7_free);
}

std::vector<uint32_t> make_prompt(uint32_t n, uint32_t seed) {
    std::vector<uint32_t> p(n);
    for (uint32_t i = 0; i < n; i++) p[i] = 1000u + ((i * 2654435761u) ^ seed) % 50000u;
    return p;
}

struct RunResult {
    bool done = false;
    uint32_t passes = 0;
    uint32_t merged = 0;
    uint32_t max_pass = 0;
    std::vector<std::pair<uint32_t, bool>> chain;  // (block index, has KDA checkpoint), root first
    uint32_t kda_used = 0;
    uint32_t kv_used = 0;
};

// One chunk-plan step: prepare to `end`, finalize with registration at a page boundary (sched_v7_c1_finalize_step).
bool chunk_step(SchedEngine* e, uint32_t sid, uint32_t pos, uint32_t len) {
    uint32_t slot = SCHED_INVALID_SLOT, need = 0;
    if (sched_v7_c1_prepare_step(e, sid, pos + len, 1u, 1u, &slot, &need, 0) != SCHED_OK) return false;
    const uint32_t reg = ((pos + len) % kPage == 0u) ? 1u : 0u;
#if KIMI_PREFILL_SUPERCHUNK
    sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
#endif
    return sched_v7_c1_finalize_step(e, sid, nullptr, len, 1u, reg, slot, 0) == SCHED_OK;
}

// One one-pass step as the engine takes it: a merged prepare (falling back to the chunk), the interior checkpoints,
// then the rest of the pass as a chunk. Returns the pass length taken, 0 on a rejection.
uint32_t one_pass_step(SchedEngine* e, uint32_t sid, uint32_t pos, const SchedV7C1PrefillPass& pass, RunResult& r) {
    if (pass.n_ckpt == 0u) return chunk_step(e, sid, pos, pass.len) ? pass.len : 0u;
#if KIMI_PREFILL_SUPERCHUNK
    struct StagedPrefix {
        SchedEngine* e;
        bool active;
        ~StagedPrefix() {
            if (active) {
                count_allocations = false;
                CHECK(step_allocations == 0u);
                sched_v7_discard_staged_prefix(e);
            }
        }
    } stage{e, pass.len > kMaxChunk};
    step_allocations = 0;
    count_allocations = stage.active;
#endif
    uint32_t slot = SCHED_INVALID_SLOT, need = 0, merged = 0, pages_before = 0;
    uint32_t slots[SCHED_V7_C1_MAX_KDA_CKPTS] = {};
    if (sched_v7_c1_prepare_prefill_pass(e, sid, pos + pass.chunk, pos + pass.len, pass.n_ckpt, &slot, &need, slots,
                                         &merged, &pages_before, 0) != SCHED_OK) {
        return 0u;
    }
#if KIMI_PREFILL_SUPERCHUNK
    sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
#endif
    if (merged == 0u) {
        const uint32_t reg = ((pos + pass.chunk) % kPage == 0u) ? 1u : 0u;
        return sched_v7_c1_finalize_step(e, sid, nullptr, pass.chunk, 1u, reg, slot, 0) == SCHED_OK ? pass.chunk : 0u;
    }
#if KIMI_PREFILL_SUPERCHUNK
    if (stage.active) {
        CHECK(sched_v7_stage_prefill_prefix(e, sid, 0) == SCHED_ERR_INVALID_ARG);
        const auto count = e->prefix_cache.nodes.size();
        const auto next = e->prefix_cache.next_node_id;
        if (sched_v7_stage_prefill_prefix(e, sid, pos + pass.len) != SCHED_OK) return 0u;
        // A rejected pass must expose no new nodes before the normal plan retries it.
        sched_v7_discard_staged_prefix(e);
        CHECK(e->prefix_cache.nodes.size() == count && e->prefix_cache.next_node_id == next);
        if (sched_v7_stage_prefill_prefix(e, sid, pos + pass.len) != SCHED_OK) return 0u;
        CHECK(sched_v7_c1_finalize_step(e, sid, nullptr, pass.len + kPage, 1u, 1u, slot, 0) != SCHED_OK);
        CHECK(e->seqs[sid].committed_pos == pos);
    }
#endif
    r.merged++;
    uint32_t at = pos;
    for (uint32_t i = 0; i < pass.n_ckpt; i++) {
        if (sched_v7_c1_finalize_prefill_ckpt(e, sid, pass.ckpt[i] - at, slots[i]) != SCHED_OK) return 0u;
        sched_v7_c1_release_kda_ckpts(e, &slots[i], 1u);
        at = pass.ckpt[i];
    }
    const uint32_t end = pos + pass.len;
    const uint32_t reg = (end % kPage == 0u) ? 1u : 0u;
    return sched_v7_c1_finalize_step(e, sid, nullptr, end - at, 1u, reg, slot, 0) == SCHED_OK ? pass.len : 0u;
}

void read_chain(SchedEngine* e, uint32_t sid, RunResult& r) {
    std::vector<bool> rev;  // tip first
    uint64_t id = e->seqs[sid].prefix_tip_node;
    while (id != 0ull) {
        auto it = e->prefix_cache.nodes.find(id);
        if (it == e->prefix_cache.nodes.end()) break;
        rev.push_back(it->second->kda_ckpt_slot != SCHED_INVALID_SLOT);
        id = it->second->parent_id;
    }
    for (size_t i = 0; i < rev.size(); i++) r.chain.emplace_back(uint32_t(i), bool(rev[rev.size() - 1u - i]));
}

// Prefills `prompt` (hit from the prefix cache when one exists) with the chunk plan or the one-pass plan.
RunResult prefill(SchedEngine* e, const std::vector<uint32_t>& prompt, bool one_pass, uint32_t* out_sid = nullptr,
                  [[maybe_unused]] bool super = false, uint32_t kv_cap = kKvCap) {
    RunResult r;
    const uint32_t n = uint32_t(prompt.size());
    uint32_t sid = 0;
    SchedPrefixMatch pm{};
    if (sched_v7_seq_create(e, prompt.data(), n, 64u, 0, 1u, &sid, &pm) != SCHED_OK) return r;
    const uint32_t origin = e->seqs[sid].prefill_done;
    uint32_t pos = origin;
    while (pos < n && r.passes < 1000u) {
        const bool replicated = (origin == 0u && pos < kv_cap) || n <= 2048u;
        const uint32_t limit = replicated ? std::min(n, kv_cap) : n;
        uint32_t len = 0;
        if (replicated || !one_pass) {
            len = sched_v7_c1_prefill_chunk(pos, n, limit, kMaxChunk, replicated);
            len = chunk_step(e, sid, pos, len) ? len : 0u;
        } else {
            auto pass = sched_v7_c1_prefill_pass(pos, n, n, kMaxChunk, false, &kLimits);
#if KIMI_PREFILL_SUPERCHUNK
            if (super) pass = sched_v7_c1_superchunk(pass, pos, n, kMaxChunk, kLimits);
#endif
            len = one_pass_step(e, sid, pos, pass, r);
        }
        if (len == 0u) break;
        r.max_pass = std::max(r.max_pass, len);
        pos += len;
        r.passes++;
    }
    r.done = (pos == n);
    read_chain(e, sid, r);
    r.kda_used = e->kda_pool.used_slots;
    r.kv_used = e->kv_pool.used_pages;
    if (out_sid) *out_sid = sid;
    return r;
}

bool same_outcome(const RunResult& a, const RunResult& b) {
    return a.done == b.done && a.chain == b.chain && a.kda_used == b.kda_used && a.kv_used == b.kv_used;
}

// Cold prompts whose last pass merges, in pools with 0, 1 and 2 KDA slots free beside the sequence's root (the
// scheduler's minimum pool is 2 slots; an idle second sequence holds one for the 0-free case). The prefix-checkpoint
// cap is zero in these pools, so every registration is KV-only and the root stays private across chunks.
void test_tight_pools() {
    struct Pool { uint32_t total, hogs; };
    const Pool pools[] = {{2u, 1u}, {2u, 0u}, {3u, 0u}};
    const uint32_t lengths[] = {33000u, 32868u, 40000u, 24700u, 3872u};
    for (const Pool& pool : pools) {
        for (uint32_t n : lengths) {
            auto a = make_engine(pool.total), b = make_engine(pool.total);
            CHECK(a && b);
            if (!a || !b) return;
            for (uint32_t h = 0; h < pool.hogs; h++) {
                const std::vector<uint32_t> idle = make_prompt(100u, 99u + h);
                uint32_t hs = 0;
                SchedPrefixMatch hm{};
                CHECK(sched_v7_seq_create(a.get(), idle.data(), 100u, 8u, 0, 1u, &hs, &hm) == SCHED_OK);
                CHECK(sched_v7_seq_create(b.get(), idle.data(), 100u, 8u, 0, 1u, &hs, &hm) == SCHED_OK);
            }
            const std::vector<uint32_t> prompt = make_prompt(n, 7u * n + pool.total);
            const RunResult old_r = prefill(a.get(), prompt, false);
            const uint32_t free_at_start = uint32_t(b->kda_pool.free_list.size()) - 1u;  // before b's root
            const RunResult new_r = prefill(b.get(), prompt, true);
            CHECK(old_r.done);
            CHECK(new_r.done);
            CHECK(same_outcome(old_r, new_r));
            CHECK(new_r.passes <= old_r.passes);
            std::printf("  tight pool: %u slot(s), %u free beside the root, %u tokens: chunk plan %u passes, one-pass "
                        "%u passes (%u merged), chain %zu blocks, equal=%d\n", pool.total, free_at_start, n,
                        old_r.passes, new_r.passes, new_r.merged, new_r.chain.size(),
                        same_outcome(old_r, new_r) ? 1 : 0);
        }
    }
}

// Follow-up turns after a cached history in a roomy pool: one merged pass, the same checkpoints as the chunk plan.
void test_follow_ups() {
    const uint32_t fresh[] = {30u, 286u, 903u, 1277u, 1500u, 4000u};
    for (uint32_t f : fresh) {
        auto a = make_engine(24u), b = make_engine(24u);
        CHECK(a && b);
        if (!a || !b) return;
        const std::vector<uint32_t> history = make_prompt(30976u, 11u);
        std::vector<uint32_t> turn = history;
        const std::vector<uint32_t> tail = make_prompt(f, 13u + f);
        turn.insert(turn.end(), tail.begin(), tail.end());
        RunResult hist_a = prefill(a.get(), history, false), hist_b = prefill(b.get(), history, false);
        CHECK(hist_a.done && hist_b.done);
        for (uint32_t s = 0; s < a->cfg.max_seqs; s++) {
            if (a->seqs[s].state == SCHED_SEQ_DECODE) sched_v7_seq_release(a.get(), s, 0);
            if (b->seqs[s].state == SCHED_SEQ_DECODE) sched_v7_seq_release(b.get(), s, 0);
        }
        const RunResult old_r = prefill(a.get(), turn, false);
        const RunResult new_r = prefill(b.get(), turn, true);
        CHECK(old_r.done && new_r.done);
        CHECK(same_outcome(old_r, new_r));
        CHECK(new_r.passes == 1u);
        std::printf("  follow-up: %u fresh tokens after 30,976: chunk plan %u passes, one-pass %u passes, chain %zu "
                    "blocks (%zu with KDA checkpoint), equal=%d\n", f, old_r.passes, new_r.passes, new_r.chain.size(),
                    size_t(std::count_if(new_r.chain.begin(), new_r.chain.end(),
                                         [](const std::pair<uint32_t, bool>& c) { return c.second; })),
                    same_outcome(old_r, new_r) ? 1 : 0);
    }
}

void test_concurrent_near_tail() {
    auto e = make_engine(22u);
    CHECK(e != nullptr);
    if (!e) return;
    auto prompt = make_prompt(3872u, 13u);
    const uint32_t n = uint32_t(prompt.size());
    uint32_t sid = 0u;
    SchedPrefixMatch pm{};
    CHECK(sched_v7_seq_create(e.get(), prompt.data(), n, 64u, 0, 1u, &sid, &pm) == SCHED_OK);
    std::vector<uint32_t> ends;
    for (uint32_t pos = 0u; pos < n;) {
        const uint32_t len = sched_v7_concurrent_prefill_chunk(pos, n, 2048u);
        if (!len || !chunk_step(e.get(), sid, pos, len)) {
            CHECK(false);
            return;
        }
        pos += len;
        ends.push_back(pos);
    }
    CHECK(ends == (KIMI_PREFILL_NEAR_TAIL_CKPT ? std::vector<uint32_t>{2048u, 3584u, 3840u, n}
                                               : std::vector<uint32_t>{2048u, 3840u, n}));
    CHECK(sched_v7_seq_release(e.get(), sid, 0) == SCHED_OK);
    for (auto it = prompt.end() - 40; it != prompt.end(); ++it) ++*it;
    CHECK(sched_v7_seq_create(e.get(), prompt.data(), n, 64u, 0, 1u, &sid, &pm) == SCHED_OK);
    CHECK(pm.matched_tokens == (KIMI_PREFILL_NEAR_TAIL_CKPT ? 3584u : 2048u));
    CHECK(sched_v7_seq_release(e.get(), sid, 0) == SCHED_OK);
}

// A single live sequence leaves four working slots in a pool of 22. Fill all 18 cache slots
// with unrelated documents, then replay each newest document with its last 40 tokens changed.
void test_near_tail_slot_budget() {
    auto e = make_engine(22u);
    CHECK(e != nullptr);
    if (!e) return;
    for (uint32_t doc = 0; doc < 20u; ++doc) {
        auto prompt = make_prompt(3872u, doc);
        uint32_t sid = 0;
        const RunResult r = prefill(e.get(), prompt, true, &sid, false, 4096u);
        CHECK(r.done);
        CHECK(sched_v7_seq_release(e.get(), sid, 0) == SCHED_OK);
        sched_v7_reclaim_retired_slots(e.get(), sched_v7_current_epoch(e.get()));
        const uint32_t per_doc = KIMI_PREFILL_NEAR_TAIL_CKPT ? 2u : 1u;
        CHECK(e->kda_pool.used_slots == std::min(18u, (doc + 1u) * per_doc));
        for (auto it = prompt.end() - 40; it != prompt.end(); ++it) ++*it;
        SchedPrefixMatch pm{};
        CHECK(sched_v7_seq_create(e.get(), prompt.data(), uint32_t(prompt.size()), 64u, 0, 1u, &sid, &pm) == SCHED_OK);
        CHECK(pm.matched_tokens == (KIMI_PREFILL_NEAR_TAIL_CKPT ? 3584u : 0u));
        CHECK(sched_v7_seq_release(e.get(), sid, 0) == SCHED_OK);
        sched_v7_reclaim_retired_slots(e.get(), sched_v7_current_epoch(e.get()));
    }
}

// A merged prepare that the ranks did not all agree is undone: same pages, same free slots, same root.
void test_unprepare() {
    auto e = make_engine(24u);
    CHECK(e != nullptr);
    if (!e) return;
    const std::vector<uint32_t> prompt = make_prompt(33000u, 3u);
    uint32_t sid = 0;
    SchedPrefixMatch pm{};
    CHECK(sched_v7_seq_create(e.get(), prompt.data(), 33000u, 64u, 0, 1u, &sid, &pm) == SCHED_OK);
    uint32_t pos = 0;
    while (pos < 30720u) {
        const bool replicated = pos < kKvCap;
        const uint32_t len = sched_v7_c1_prefill_chunk(pos, 33000u, replicated ? kKvCap : 33000u, kMaxChunk, replicated);
        CHECK(chunk_step(e.get(), sid, pos, len));
        pos += len;
    }
    const SchedV7C1PrefillPass pass = sched_v7_c1_prefill_pass(pos, 33000u, 33000u, kMaxChunk, false, &kLimits);
    CHECK(pass.n_ckpt == 2u && pass.len == 2280u);
    const size_t pages0 = e->seqs[sid].kv_pages.size();
    const uint32_t free0 = uint32_t(e->kda_pool.free_list.size()), kv0 = e->kv_pool.used_pages;
    uint32_t slot = 0, need = 0, merged = 0, pages_before = 0, slots[SCHED_V7_C1_MAX_KDA_CKPTS] = {};
    CHECK(sched_v7_c1_prepare_prefill_pass(e.get(), sid, pos + pass.chunk, pos + pass.len, pass.n_ckpt, &slot, &need,
                                           slots, &merged, &pages_before, 0) == SCHED_OK);
    CHECK(merged == 1u && pages_before == pages0);
    const uint32_t root = e->seqs[sid].kda_root_slot;
    sched_v7_c1_unprepare_prefill_pass(e.get(), sid, pages_before, slots, pass.n_ckpt);
    CHECK(e->seqs[sid].kv_pages.size() == pages0);
    CHECK(e->kv_pool.used_pages == kv0);
    CHECK(e->seqs[sid].kda_root_slot == root);
    // The root may have been copied on write (one private slot for the same state), as for any agreed-away prepare;
    // the checkpoint slots are back.
    const uint32_t free1 = uint32_t(e->kda_pool.free_list.size());
    CHECK(free1 == free0 || free1 + 1u == free0);
    CHECK(e->seqs[sid].committed_pos == pos && e->seqs[sid].prefill_done == pos);
    // The pass then runs as the chunk plan would have had it.
    RunResult r;
    CHECK(one_pass_step(e.get(), sid, pos, pass, r) == pass.len);
    CHECK(r.merged == 1u);
}

// After a redo, or when not every rank took the merge, the merged prepare shrinks back to the chunk plan's first
// chunk: the pools (free lists in order, counters) and the sequence's pages and root must then equal those of an
// engine that prepared only that chunk, so admission of later requests is the chunk plan's.
struct PoolState {
    std::vector<uint32_t> kda_free, kda_ref, repl_free, seq_pages;
    std::vector<std::vector<uint32_t>> owner_free;
    uint32_t kda_used = 0, kv_used = 0, kv_free = 0, root = 0;
    bool operator==(const PoolState& o) const {
        return kda_free == o.kda_free && kda_ref == o.kda_ref && repl_free == o.repl_free &&
               seq_pages == o.seq_pages && owner_free == o.owner_free && kda_used == o.kda_used &&
               kv_used == o.kv_used && kv_free == o.kv_free && root == o.root;
    }
};

PoolState pool_state(SchedEngine* e, uint32_t sid) {
    PoolState p;
    p.kda_free = e->kda_pool.free_list;
    p.kda_ref = e->kda_pool.refcount;
    p.repl_free = e->kv_pool.repl_free;
    p.owner_free = e->kv_pool.owner_free;
    p.seq_pages = e->seqs[sid].kv_pages;
    p.kda_used = e->kda_pool.used_slots;
    p.kv_used = e->kv_pool.used_pages;
    p.kv_free = e->kv_pool.free_pages_count;
    p.root = e->seqs[sid].kda_root_slot;
    return p;
}

// Prefills a 33,000-token prompt with the chunk plan up to the merged pass at 30,720 and returns the sequence.
uint32_t prefill_to_merge(SchedEngine* e, const std::vector<uint32_t>& prompt) {
    const uint32_t n = uint32_t(prompt.size());
    uint32_t sid = 0, pos = 0;
    SchedPrefixMatch pm{};
    CHECK(sched_v7_seq_create(e, prompt.data(), n, 64u, 0, 1u, &sid, &pm) == SCHED_OK);
    while (pos < 30720u) {
        const bool replicated = pos < kKvCap;
        const uint32_t len = sched_v7_c1_prefill_chunk(pos, n, replicated ? kKvCap : n, kMaxChunk, replicated);
        CHECK(chunk_step(e, sid, pos, len));
        pos += len;
    }
    return sid;
}

void test_shrink_equals_chunk_prepare() {
    for (uint32_t slots : {4u, 24u}) {
        auto a = make_engine(slots), b = make_engine(slots);
        CHECK(a && b);
        if (!a || !b) return;
        const std::vector<uint32_t> prompt = make_prompt(33000u, 5u);
        const uint32_t sa = prefill_to_merge(a.get(), prompt), sb = prefill_to_merge(b.get(), prompt);
        const SchedV7C1PrefillPass pass = sched_v7_c1_prefill_pass(30720u, 33000u, 33000u, kMaxChunk, false, &kLimits);
        CHECK(pass.n_ckpt == 2u && pass.chunk == 1792u);
        uint32_t slot_a = 0, slot_b = 0, need = 0, merged = 0, pages_before = 0;
        uint32_t ck[SCHED_V7_C1_MAX_KDA_CKPTS] = {};
        // a: the chunk plan's prepare of its first chunk.
        CHECK(sched_v7_c1_prepare_step(a.get(), sa, 30720u + pass.chunk, 1u, 1u, &slot_a, &need, 0) == SCHED_OK);
        // b: the merged prepare, then the shrink the engine does on a redo or a merge not taken by every rank.
        CHECK(sched_v7_c1_prepare_prefill_pass(b.get(), sb, 30720u + pass.chunk, 30720u + pass.len, pass.n_ckpt,
                                               &slot_b, &need, ck, &merged, &pages_before, 0) == SCHED_OK);
        const uint32_t keep = std::max(pages_before, (30720u + pass.chunk + kPage - 1u) / kPage);
        sched_v7_c1_unprepare_prefill_pass(b.get(), sb, keep, ck, merged ? pass.n_ckpt : 0u);
        const bool equal = pool_state(a.get(), sa) == pool_state(b.get(), sb) && slot_a == slot_b;
        CHECK(equal);
        // The chunk plan then continues identically on both.
        CHECK(sched_v7_c1_finalize_step(a.get(), sa, nullptr, pass.chunk, 1u, 1u, slot_a, 0) == SCHED_OK);
        CHECK(sched_v7_c1_finalize_step(b.get(), sb, nullptr, pass.chunk, 1u, 1u, slot_b, 0) == SCHED_OK);
        const bool equal_after = pool_state(a.get(), sa) == pool_state(b.get(), sb);
        CHECK(equal_after);
        std::printf("  shrink after redo: %u KDA slots, merged=%u, equal to the chunk prepare=%d, after its finalize=%d\n",
                    slots, merged, equal ? 1 : 0, equal_after ? 1 : 0);
    }
}

#if KIMI_PREFILL_SUPERCHUNK
void test_reservation_failure() {
    auto e = make_engine(12u);
    CHECK(e);
    if (!e) return;
    sched_v7_release_prefill_prefix(e.get());
    fail_nth_allocation = 80;
    CHECK(sched_v7_reserve_prefill_prefix(e.get()) == SCHED_ERR_OOM);
    fail_nth_allocation = 0;
    sched_v7_release_prefill_prefix(e.get());
    const auto run = prefill(e.get(), make_prompt(18000u, 153u), true);
    CHECK(run.done && run.max_pass <= kMaxChunk && !run.chain.empty());
}

void test_staged_interval() {
    auto e = make_engine(12u);
    CHECK(e);
    if (!e) return;
    uint32_t sid[2], slot[2], need;
    for (unsigned i = 0; i < 2; ++i) {
        const auto tokens = make_prompt(2 * kPage, i);
        SchedPrefixMatch pm{};
        CHECK(sched_v7_seq_create(e.get(), tokens.data(), 2 * kPage, 1, 0, 0, &sid[i], &pm) == SCHED_OK);
        CHECK(sched_v7_c1_prepare_step(e.get(), sid[i], 2 * kPage, 1, 1, &slot[i], &need, 0) == SCHED_OK);
    }
    CHECK(sched_v7_stage_prefill_prefix(e.get(), sid[0], 0) == SCHED_ERR_INVALID_ARG);
    CHECK(sched_v7_stage_prefill_prefix(e.get(), sid[0], kPage) == SCHED_OK);
    auto finalize = [&](unsigned i, uint32_t count) {
        return sched_v7_c1_finalize_step(e.get(), sid[i], nullptr, count, 1, 1, slot[i], 0);
    };
    CHECK(finalize(1, kPage) == SCHED_ERR_STATE && finalize(0, 2 * kPage) == SCHED_ERR_STATE);
    CHECK(e->seqs[sid[0]].committed_pos == 0 && e->seqs[sid[1]].committed_pos == 0);
    CHECK(e->prefix_cache.nodes.empty() && e->prefix_cache.next_node_id == 1);
    CHECK(finalize(0, kPage) == SCHED_OK);
    sched_v7_discard_staged_prefix(e.get());
    CHECK(finalize(1, kPage) == SCHED_OK);
}
#endif

#if KIMI_PARTIAL_TIP_CACHE
void test_partial_tips() {
    auto owner = make_engine(16);
    auto* e = owner.get();
    CHECK(e);
    if (!e) return;
    sched_v7_set_lockstep_reclaim(e, 1u);
    auto reclaim = [&] { sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e)); };
    auto acquire = [&](const std::vector<uint32_t>& tokens, uint32_t len, uint32_t hit) {
        uint32_t sid = SCHED_INVALID_SEQ;
        SchedPrefixMatch pm{};
        CHECK(sched_v7_seq_create(e, tokens.data(), len, 16, 1, 1, &sid, &pm) == SCHED_OK);
        CHECK(pm.matched_tokens == hit && pm.matched_blocks == hit / kPage);
        return sid;
    };
    auto release = [&](uint32_t sid) { CHECK(sched_v7_seq_release(e, sid, nullptr) == SCHED_OK); reclaim(); };
    auto tokens = make_prompt(530, 123);
    const uint32_t seed = acquire(tokens, 510, 0);
    CHECK(chunk_step(e, seed, 0, 256) && chunk_step(e, seed, 256, 254));
    // Reserve across a boundary for speculation, then commit a single decode input.
    uint32_t slot = SCHED_INVALID_SLOT, sync = 0;
    CHECK(sched_v7_c1_prepare_step(e, seed, 516, 0, 1, &slot, &sync, nullptr) == SCHED_OK);
    CHECK(sched_v7_c1_finalize_step(e, seed, tokens.data() + 510, 1, 0, 0, slot, nullptr) == SCHED_OK);
    const auto src = e->seqs[seed].kv_pages[1];
    const auto root = e->seqs[seed].kda_root_slot;
    CHECK(sched_v7_seq_release_with_tip(e, seed, nullptr) == SCHED_OK);
    // The device release event hasn't been explicitly reclaimed on any rank.
    release(acquire(tokens, 512, 256));
    release(acquire(tokens, 511, 256));  // exact prompt still needs a logit
    tokens[510] ^= 1u;
    release(acquire(tokens, 512, 256));
    tokens[510] ^= 1u;
    tokens[0] ^= 1u;
    release(acquire(tokens, 512, 0));
    tokens[0] ^= 1u;
    const auto a = acquire(tokens, 513, 511);
    const auto b = acquire(tokens, 530, 511);
    CHECK(e->seqs[a].kv_pages.back() != src && e->seqs[b].kv_pages.back() != src);
    CHECK(e->seqs[a].kv_pages.back() != e->seqs[b].kv_pages.back());
    CHECK(e->seqs[a].kda_root_slot == root && e->seqs[b].kda_root_slot == root);
    CHECK(chunk_step(e, a, 511, 1) && chunk_step(e, a, 512, 1));
    CHECK(e->seqs[a].kda_root_slot != root && e->seqs[b].kda_root_slot == root);
    CHECK(sched_v7_seq_tip_derived(e, a));
    release(a);
    release(b);
    uint32_t full = 0, disk_limit = 2;
    CHECK(sched_v7_probe_restore(e, tokens.data(), 514, &full, &disk_limit) == 512);
    CHECK(full == 2 && disk_limit == 1);  // disk may not extend the RAM-only second page
    const auto descendant = acquire(tokens, 514, 512);
    CHECK(sched_v7_seq_tip_derived(e, descendant));
    release(descendant);  // full checkpoint beats the shorter tip

    auto publish = [&](uint32_t n, uint32_t hit, bool taint) {
        const auto sid = acquire(tokens, n, hit);
        CHECK(chunk_step(e, sid, hit, n - hit));
        if (taint) CHECK(sched_v7_seq_disable_prefix_publish(e, sid) == SCHED_OK);
        CHECK(sched_v7_seq_release_with_tip(e, sid, nullptr) == SCHED_OK);
        reclaim();
    };
    publish(1, 0, false);
    publish(3, 1, false);
    publish(5, 3, false);
    publish(7, 5, true);
    release(acquire(tokens, 8, 5));
    release(acquire(tokens, 2, 1));  // refresh the shortest root tip
    publish(9, 5, false);  // evicts the older 511-token tip
    publish(10, 9, false); // evicts the 3-token tip
    release(acquire(tokens, 4, 1));
    release(acquire(tokens, 8, 5));
    // Fill the KDA slab. The exclusive, fenced 5-token tip transfers its references without a copy.
    std::vector<uint32_t> held;
    while (!e->kda_pool.free_list.empty()) held.push_back(e->kda_pool.alloc_slot());
    const uint32_t used = e->kv_pool.used_pages;
    const auto handoff = acquire(tokens, 8, 5);
    CHECK(e->kv_pool.used_pages == used && e->kda_pool.refcount[e->seqs[handoff].kda_root_slot] == 1u);
    CHECK(e->kda_pool.in_prefix_cache[e->seqs[handoff].kda_root_slot] == 0u);
    release(handoff);
    for (auto slot_id : held) e->kda_pool.release_immediate(slot_id);
    release(acquire(tokens, 8, 1));
    CHECK(sched_v7_prefix_cache_evict_lru(e, UINT64_MAX) > 0);
    CHECK(e->kda_pool.used_slots == 0 && e->kv_pool.used_pages == 0 && e->prefix_cache.nodes.empty());

    // A KV-only parent supplies the full page while the partial tip supplies the recurrent snapshot.
    owner = make_engine(2);
    e = owner.get();
    CHECK(e);
    if (!e) return;
    const auto kv_only = acquire(tokens, 511, 0);
    CHECK(chunk_step(e, kv_only, 0, 256) && chunk_step(e, kv_only, 256, 255));
    CHECK(sched_v7_seq_release_with_tip(e, kv_only, nullptr) == SCHED_OK);
    reclaim();
    const auto held_slot = e->kda_pool.alloc_slot();
    CHECK(held_slot != SCHED_INVALID_SLOT && e->kda_pool.free_list.empty());
    disk_limit = 2;
    CHECK(sched_v7_probe_restore(e, tokens.data(), 513, &full, &disk_limit) == 511);
    CHECK(full == 0 && disk_limit == 2);  // only disk block 2 could improve the exclusive handoff
    release(acquire(tokens, 513, 511));
    e->kda_pool.release_immediate(held_slot);
}

void test_tip_registration_collision() {
    auto e = make_engine(24);
    CHECK(e);
    if (!e) return;
    auto tokens = make_prompt(770, 353);
    SchedPrefixMatch pm{};
    uint32_t sid = SCHED_INVALID_SEQ;
    auto start = [&](uint32_t len, uint32_t hit) {
        return sched_v7_seq_create(e.get(), tokens.data(), len, 16, 1, 1, &sid, &pm) == SCHED_OK &&
               pm.matched_tokens == hit;
    };
    auto release = [&]() {
        CHECK(sched_v7_seq_release_with_tip(e.get(), sid, nullptr) == SCHED_OK);
        sched_v7_reclaim_retired_slots(e.get(), sched_v7_current_epoch(e.get()));
    };
    CHECK(start(768, 0) && chunk_step(e.get(), sid, 0, 256) && chunk_step(e.get(), sid, 256, 512));
    release();  // 512 is KV-only
    CHECK(start(383, 256) && chunk_step(e.get(), sid, 256, 127));
    release();
    CHECK(start(639, 383) && chunk_step(e.get(), sid, 383, 129) && chunk_step(e.get(), sid, 512, 127));
    CHECK(!sched_v7_seq_prefix_publish_allowed(e.get(), sid));
    release();
    CHECK(start(640, 383));  // neither a 512 checkpoint nor a 639 tip was attached to the older page
    release();
}

void test_concurrent_tip_crossing() {
    auto e = make_engine(16);
    CHECK(e);
    if (!e) return;
    const auto tokens = make_prompt(640, 511);
    uint32_t sid = SCHED_INVALID_SEQ;
    SchedPrefixMatch pm{};
    for (const uint32_t len : {511u, 639u, 640u}) {
        CHECK(sched_v7_seq_create(e.get(), tokens.data(), len, 16, 1, 1, &sid, &pm) == SCHED_OK);
        const uint32_t expected = len == 511 ? 0u : (len == 639 ? 511u : 639u);
        CHECK(pm.matched_tokens == expected);
        for (uint32_t pos = pm.matched_tokens; pos < len;) {
            const uint32_t chunk = sched_v7_concurrent_prefill_chunk(pos, len, 2048);
            CHECK(chunk && chunk <= len - pos);
            if (!chunk || !chunk_step(e.get(), sid, pos, chunk)) { CHECK(false); return; }
            pos += chunk;
        }
        CHECK(sched_v7_seq_release_with_tip(e.get(), sid, nullptr) == SCHED_OK);
        sched_v7_reclaim_retired_slots(e.get(), sched_v7_current_epoch(e.get()));
    }
}

void test_long_tip_destination() {
    const auto tokens = make_prompt(2050, 177);
    for (uint32_t rank = 0; rank < 6; ++rank) {
        auto e = make_engine(16, 6, rank);
        CHECK(e);
        if (!e) return;
        uint32_t sid = SCHED_INVALID_SEQ;
        SchedPrefixMatch pm{};
        CHECK(sched_v7_seq_create(e.get(), tokens.data(), 255, 16, 1, 1, &sid, &pm) == SCHED_OK);
        CHECK(chunk_step(e.get(), sid, 0, 255));
        CHECK(e->seqs[sid].kv_pages[0] & SCHED_PAGE_REPL_BIT);
        CHECK(sched_v7_seq_release_with_tip(e.get(), sid, nullptr) == SCHED_OK);
        sched_v7_reclaim_retired_slots(e.get(), sched_v7_current_epoch(e.get()));
        const auto free_repl = e->kv_pool.repl_free.size();
        CHECK(sched_v7_seq_create(e.get(), tokens.data(), 2050, 16, 1, 1, &sid, &pm) == SCHED_OK);
        CHECK(pm.matched_tokens == 255 && e->kv_pool.repl_free.size() == free_repl);
        CHECK(!(e->seqs[sid].kv_pages[0] & SCHED_PAGE_REPL_BIT));
        CHECK(e->seqs[sid].kv_pages[0] % 6u == 0u);
        CHECK(sched_v7_seq_release(e.get(), sid, nullptr) == SCHED_OK);
    }
}

#if KIMI_TURBO_PREFILL_DYNK
// --turbo dynamic experts: a partial tip, like a full block, is matched only below the request's prefix-cache limit
// (prefill_dynk::cache_limit, prompt length - 256). The tip is published before the limit is switched on, since a
// --turbo engine publishes no tip past its own prompt's limit.
void test_dynk_tip_limit() {
    auto e = make_engine(16);
    CHECK(e);
    if (!e) return;
    const auto tokens = make_prompt(800, 919);
    uint32_t sid = SCHED_INVALID_SEQ;
    SchedPrefixMatch pm{};
    CHECK(sched_v7_seq_create(e.get(), tokens.data(), 511, 16, 1, 1, &sid, &pm) == SCHED_OK);
    CHECK(chunk_step(e.get(), sid, 0, 256) && chunk_step(e.get(), sid, 256, 255));
    CHECK(sched_v7_seq_release_with_tip(e.get(), sid, nullptr) == SCHED_OK);
    sched_v7_reclaim_retired_slots(e.get(), sched_v7_current_epoch(e.get()));
    sched_v7_enable_dynk_prefill(e.get());
    // Limit 444: the 511-token tip is past it, only the checkpointed first block is a hit. Limit 544: the tip is in.
    for (const auto& [len, hit] : {std::pair<uint32_t, uint32_t>{700u, 256u}, {800u, 511u}}) {
        CHECK(sched_v7_seq_create(e.get(), tokens.data(), len, 16, 1, 1, &sid, &pm) == SCHED_OK);
        CHECK(pm.matched_tokens == hit);
        CHECK(sched_v7_seq_release(e.get(), sid, nullptr) == SCHED_OK);
        sched_v7_reclaim_retired_slots(e.get(), sched_v7_current_epoch(e.get()));
    }
}
#endif

#endif

#if KIMI_VISION
void test_concurrent_images() {
    auto e = make_engine(32);
    CHECK(e);
    if (!e) return;
    const uint32_t pos[] = {4, 5};
    kimi::vision::ProjectionLease slab;
    const kimi::vision::InjectDesc rows{nullptr, pos, 2};
    auto admit = [&](uint32_t tag, bool image) {
        auto prompt = make_prompt(12, tag);
        auto spans = std::make_shared<kimi::prefix::Images>();
        if (image) {
            spans->count = 1;
            spans->spans[0] = {4, 6, {tag, 11}};
            prompt[4] = prompt[5] = kimi::vision::kPlaceholderTokenId;
        }
        sched_v7_set_acquire_images(e.get(), image ? spans : nullptr);
        uint32_t sid = SCHED_INVALID_SEQ;
        SchedPrefixMatch pm{};
        CHECK(sched_v7_seq_create(e.get(), prompt.data(), prompt.size(), 8, tag, 1, &sid, &pm) == SCHED_OK);
        sched_v7_set_acquire_images(e.get(), nullptr);
        if (image) slab.acquire(sid, rows, pm.matched_tokens);
        return sid;
    };
    uint32_t ids[3];
    ids[0] = admit(1, true);
    ids[2] = admit(2, false);
    CHECK(slab.owner == ids[0]);
    CHECK(chunk_step(e.get(), ids[0], 0, 5));
    slab.committed(ids[0], 5);
    CHECK(slab.owner == ids[0]);  // the next chunk still reads row 5
    CHECK(chunk_step(e.get(), ids[0], 5, 1));
    slab.committed(ids[0], 6);
    CHECK(slab.owner == UINT32_MAX);
    ids[1] = admit(3, true);      // first image still has six prompt tokens to prefill
    slab.release(ids[0]);         // unrelated cancellation cannot free the second projection
    CHECK(slab.owner == ids[1]);
    CHECK(chunk_step(e.get(), ids[1], 0, 6));
    slab.committed(ids[1], 6);
    CHECK(slab.owner == UINT32_MAX);
    CHECK(e->seqs[ids[0]].images->spans[0].hash[0] == 1);
    CHECK(e->seqs[ids[1]].images->spans[0].hash[0] == 3);
    CHECK(!e->seqs[ids[2]].images);

    uint32_t counts[SCHED_MAX_SEQS]{};
    for (auto sid : ids) counts[sid] = 1;
    auto batch = [&](bool prefill) {
        BatchedStepDescriptor step{};
        CHECK(sched_v7_build_batch_active(e.get(), ids, 3, counts, nullptr, nullptr, 4,
                                          0.7f, &step, nullptr) == SCHED_OK);
        CHECK(step.num_seqs == 3);
        for (uint32_t i = 0; i < step.num_seqs; ++i) CHECK(bool(step.seqs[i].is_prefill) == prefill);
        CHECK(sched_v7_abandon_batch(e.get(), &step, nullptr) == SCHED_OK);
    };
    batch(true);
    for (unsigned i = 0; i < 3; ++i) {
        const uint32_t from = i == 2 ? 0 : 6;
        CHECK(chunk_step(e.get(), ids[i], from, 12 - from));
    }
    batch(false);
    slab.acquire(ids[0], rows, 6);
    CHECK(slab.owner == UINT32_MAX);  // full cache hit needs no projection
    slab.acquire(ids[1], rows, 0);
    slab.release(ids[1]);             // cancel before the first injection
    slab.acquire(ids[2], rows, 0);
    slab.release(ids[1]);             // stale release after reuse
    CHECK(slab.owner == ids[2]);
    for (auto sid : ids) CHECK(sched_v7_seq_release(e.get(), sid, nullptr) == SCHED_OK);
}
#endif

void test_image_prefix() {
    auto e = make_engine(32);
    CHECK(e);
    if (!e) return;
    uint32_t page[kPage];
    for (uint32_t i = 0; i < kPage; ++i) page[i] = i;
    uint64_t lo, hi;
    kimi::sched::prefix_hash_block(page, &lo, &hi);
    CHECK(lo == 0x3356bb79b5ce1e77ull && hi == 0xd6e575d9ff1e53fcull);
    auto tokens = make_prompt(900, 17);
    kimi::prefix::Images images{2, 19, {{450, 580, {7, 11}}, {780, 800, {9, 17}}}};
    for (uint32_t i = 0; i < images.count; ++i)
        std::fill(tokens.begin() + images.spans[i].begin, tokens.begin() + images.spans[i].end, 163605);
    uint32_t sid = SCHED_INVALID_SEQ;
    auto start = [&](uint32_t len, uint32_t expected, const kimi::prefix::Images* input) {
        sched_v7_set_acquire_images(e.get(), input ? std::make_shared<const kimi::prefix::Images>(*input) : nullptr);
        SchedPrefixMatch pm{};
        CHECK(sched_v7_seq_create(e.get(), tokens.data(), len, 16, 1, 1, &sid, &pm) == SCHED_OK);
        sched_v7_set_acquire_images(e.get(), nullptr);
        CHECK(pm.matched_tokens == expected);
    };
    auto cancel = [&] {
        CHECK(sched_v7_seq_release(e.get(), sid, nullptr) == SCHED_OK);
        sched_v7_reclaim_retired_slots(e.get(), sched_v7_current_epoch(e.get()));
    };
    start(840, 0, &images);
    CHECK(chunk_step(e.get(), sid, 0, 256) && chunk_step(e.get(), sid, 256, 256));
    cancel(); // page 2 is complete but its checkpoint ends inside image 1
    start(840, 256, &images);
    cancel();
    // Start from an empty tree: a partial tip must own the same physical pages as its ancestors.
    sched_v7_prefix_cache_evict_lru(e.get(), UINT64_MAX);
    start(840, 0, &images);
    CHECK(chunk_step(e.get(), sid, 0, 256) && chunk_step(e.get(), sid, 256, 256) && chunk_step(e.get(), sid, 512, 256));
    CHECK(chunk_step(e.get(), sid, 768, 72));
#if KIMI_PARTIAL_TIP_CACHE
    CHECK(sched_v7_seq_release_with_tip(e.get(), sid, nullptr) == SCHED_OK);
    sched_v7_reclaim_retired_slots(e.get(), sched_v7_current_epoch(e.get()));
    start(900, 840, &images);
#else
    cancel();
    start(900, 768, &images);
#endif
    cancel();
    ++images.spans[1].hash[1];
    start(900, 768, &images);
    cancel();
    ++images.spans[0].hash[0];
    start(900, 256, &images);
    cancel();
    start(900, 256, nullptr);
    cancel();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--image-prefix") == 0) {
        test_image_prefix();
        return g_failures ? 1 : 0;
    }
#if KIMI_VISION
    if (argc == 2 && std::strcmp(argv[1], "--image-concurrency") == 0) {
        test_concurrent_images();
        return g_failures ? 1 : 0;
    }
#endif
    // --dynk-tip: only the --turbo dynamic-experts tip limit (sched_v7/Makefile test_dynk_tip_cpu, host stubs).
    if (argc == 2 && std::strcmp(argv[1], "--dynk-tip") == 0) {
#if KIMI_PARTIAL_TIP_CACHE && KIMI_TURBO_PREFILL_DYNK
        test_dynk_tip_limit();
        if (g_failures) return 1;
        std::printf("test_onepass_sched_host --dynk-tip: passed\n");
#else
        std::printf("test_onepass_sched_host --dynk-tip: not built (KIMI_PARTIAL_TIP_CACHE and KIMI_TURBO_PREFILL_DYNK)\n");
#endif
        return 0;
    }
    if (argc != 1) return 2;
#if KIMI_PREFILL_SUPERCHUNK
    test_reservation_failure();
    test_staged_interval();
    for (auto slots : {12u, 32u}) {
        auto a = make_engine(slots), b = make_engine(slots);
        if (!a || !b) return 1;
        const auto prompt = make_prompt(180000u, 153u);
        const auto ref = prefill(a.get(), prompt, true), wide = prefill(b.get(), prompt, true, nullptr, true);
        std::printf("  superchunk: slots=%u done=%d/%d passes=%u/%u kda=%u/%u kv=%u/%u blocks=%zu/%zu\n",
                    slots, ref.done, wide.done, ref.passes, wide.passes, ref.kda_used, wide.kda_used,
                    ref.kv_used, wide.kv_used, ref.chain.size(), wide.chain.size());
        CHECK(ref.max_pass <= kMaxChunk && wide.max_pass > kMaxChunk);
        CHECK(wide.done && same_outcome(ref, wide) && wide.passes < ref.passes);
    }
#endif
#if KIMI_PARTIAL_TIP_CACHE
    test_partial_tips();
    test_tip_registration_collision();
    test_long_tip_destination();
    test_concurrent_tip_crossing();
#if KIMI_TURBO_PREFILL_DYNK
    test_dynk_tip_limit();
#endif
#endif
    test_concurrent_near_tail();
    test_near_tail_slot_budget();
    test_tight_pools();
    test_follow_ups();
    test_unprepare();
    test_shrink_equals_chunk_prepare();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_onepass_sched_host: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_onepass_sched_host: all tests passed\n");
    return 0;
}
