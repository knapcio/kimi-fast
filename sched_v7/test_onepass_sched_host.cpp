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

#include <algorithm>
#include <cstdio>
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

EnginePtr make_engine(uint32_t kda_slots) {
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.world_size = 1;
    cfg.allocate_gpu_slabs = 0;
    cfg.kv_phys_pages = 2048;
    cfg.repl_kv_pages = 0;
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
RunResult prefill(SchedEngine* e, const std::vector<uint32_t>& prompt, bool one_pass, uint32_t* out_sid = nullptr, [[maybe_unused]] bool super = false) {
    RunResult r;
    const uint32_t n = uint32_t(prompt.size());
    uint32_t sid = 0;
    SchedPrefixMatch pm{};
    if (sched_v7_seq_create(e, prompt.data(), n, 64u, 0, 1u, &sid, &pm) != SCHED_OK) return r;
    const uint32_t origin = e->seqs[sid].prefill_done;
    uint32_t pos = origin;
    while (pos < n && r.passes < 1000u) {
        const bool replicated = (origin == 0u && pos < kKvCap) || n <= 2048u;
        const uint32_t limit = replicated ? (n < kKvCap ? n : kKvCap) : n;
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
    const uint32_t lengths[] = {33000u, 32868u, 40000u, 24700u};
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

}  // namespace

int main() {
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
