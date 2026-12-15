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
//   - a prompt longer than 2,048 tokens takes sharded head pages and leaves the replicated pool untouched; the
//     benchmark pattern (two long prompts, then 40 short requests at 16 live, three rounds) never runs short; a hit on
//     a cached short conversation that then grows keeps its replicated pages;
//   - two schedulers of different ranks fed the same calls end with identical pools, caches and page tables;
//   - the single-pass eviction picks the same victims in the same order as a fresh scan before every victim.
#include "sched_v7.h"
#include "sched_page.h"
#include "sched_internal.h"
#include "restore_ancestors.h"
#include "prefill_pick.h"
#include "../src/remote_kv_cache.h"
#include "../spec_boost/copy_index.hpp"
#include "../src/batch_step_control.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <random>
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

EnginePtr make_engine(uint32_t repl_pages, uint32_t rank = 0u, uint32_t shards = 8192, bool device = false,
                      bool cap = false, uint32_t max_pages = 1024, uint32_t slots = 0) {
    SchedConfig cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.world_size = kWorld;
    cfg.rank = rank;
    cfg.allocate_gpu_slabs = device;
    cfg.kv_phys_pages = shards;
    cfg.repl_kv_pages = repl_pages;
    cfg.max_seq_pages = max_pages;
    if (slots) cfg.kda_slab_slots = slots;
    cfg.admission_context = cap ? max_pages * kPage : 0;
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
uint32_t run_prefill(SchedEngine* e, const std::vector<uint32_t>& prompt, uint32_t outputs = 64) {
    const uint32_t n = uint32_t(prompt.size());
    uint32_t sid = SCHED_INVALID_SEQ;
    SchedPrefixMatch pm{};
    if (sched_v7_seq_create(e, prompt.data(), n, outputs, 0, 1u, &sid, &pm) != SCHED_OK) return SCHED_INVALID_SEQ;
    const uint32_t pos = e->seqs[sid].prefill_done;
    if (pos < n) {
        uint32_t slot = SCHED_INVALID_SLOT, need = 0;
        if (sched_v7_c1_prepare_step(e, sid, n, 1u, 1u, &slot, &need, 0) != SCHED_OK) return SCHED_INVALID_SEQ;
        const uint32_t reg = (n % kPage == 0u) ? 1u : 0u;
        if (sched_v7_c1_finalize_step(e, sid, nullptr, n - pos, 1u, reg, slot, 0) != SCHED_OK) return SCHED_INVALID_SEQ;
    }
    return sid;
}

// Prefills `prompt` as the engine publishes it: the page-aligned part registered, the unaligned rest not.
uint32_t run_prefill_published(SchedEngine* e, const std::vector<uint32_t>& prompt) {
    const uint32_t n = uint32_t(prompt.size());
    uint32_t sid = SCHED_INVALID_SEQ;
    SchedPrefixMatch pm{};
    if (sched_v7_seq_create(e, prompt.data(), n, 64u, 0, 1u, &sid, &pm) != SCHED_OK) return SCHED_INVALID_SEQ;
    uint32_t pos = e->seqs[sid].prefill_done;
    const uint32_t aligned = n / kPage * kPage;
    for (uint32_t end : {aligned, n}) {
        if (end <= pos) continue;
        uint32_t slot = SCHED_INVALID_SLOT, need = 0;
        if (sched_v7_c1_prepare_step(e, sid, end, 1u, 1u, &slot, &need, 0) != SCHED_OK) return SCHED_INVALID_SEQ;
        const uint32_t reg = (end % kPage == 0u) ? 1u : 0u;
        if (sched_v7_c1_finalize_step(e, sid, nullptr, end - pos, 1u, reg, slot, 0) != SCHED_OK) return SCHED_INVALID_SEQ;
        pos = end;
    }
    return sid;
}

// Generates `n` tokens on a decoding sequence in one C=1 step, registering the blocks it completes.
bool grow(SchedEngine* e, uint32_t sid, uint32_t n, uint32_t seed) {
    const uint32_t end = e->seqs[sid].committed_pos + n;
    const std::vector<uint32_t> toks = make_prompt(n, seed);
    uint32_t slot = SCHED_INVALID_SLOT, need = 0;
    if (sched_v7_c1_prepare_step(e, sid, end, 0u, 1u, &slot, &need, 0) != SCHED_OK) return false;
    return sched_v7_c1_finalize_step(e, sid, toks.data(), n, 0u, (end % kPage == 0u) ? 1u : 0u, slot, 0) == SCHED_OK;
}

// Count point-to-point sends on the control transport. GPU work is omitted; the
// command, reservation wrapper and scheduler prepare/finalize run as in serving.
struct StepWire {
    uint32_t rank;
    unsigned sends = 0;
    CommV5Status fault = COMM_V5_OK;
    uint8_t peer_mask = 0xff;

    friend int kimi_comm_v5_bcast_ctrl(StepWire* w, const void* data, size_t size) {
        CHECK(w->rank == 0 && size == sizeof(kimi::ctrl::CtrlCmd) + sizeof(uint32_t));
        CHECK(static_cast<const kimi::ctrl::CtrlCmd*>(data)->op == kimi::ctrl::CTRL_BATCH_STEP);
        w->sends += kWorld - 1;
        return 1;
    }
    friend int kimi_comm_v5_ctrl_allreduce_and_bytes(StepWire* w, const uint8_t* src, uint8_t* dst, size_t size) {
        w->sends += w->rank ? 1 : kWorld - 1;
        for (size_t i = 0; i < size; ++i) dst[i] = src[i] & w->peer_mask;
        return 1;
    }
    friend CommV5Status kimi_comm_v5_get_error(StepWire* w) { return w->fault; }
};

struct StepControlEngine {
    SchedEngine* sched;
    StepWire* comm;
    bool has_ctrl = true, wide_results = false;
    cudaStream_t stream_main{};
    struct { uint32_t copy_tokens[KIMI_MAX_VERIFY_ROWS]; } batch_seqs[1]{};
    uint32_t copy_rows(uint32_t, uint32_t) { return 0; }
    int32_t with_sched_fault(int32_t rc) { return sched_v7_fault_status(sched) == SCHED_OK ? rc : KIMI_BATCH_ERR_CUDA; }
    bool wait_pending_side_commit(cudaStream_t, bool) { std::abort(); }
    int32_t sync_ctrl_status(int32_t rc) { CHECK(rc != KIMI_BATCH_OK); return rc; }
    friend void stop_control_mesh(StepControlEngine* e, int32_t) { e->comm->fault = COMM_V5_ERR_STOPPED; }
};

// Run the same proposal, wire decoding and commit builder as the two ranks. The
// stop is the final sample; the KDA root and KV path end on its predecessor.
void test_copy_stop_commit() {
    SchedRowDesc rows[64]{};
    uint32_t drafts[63], samples[64], emitted[64];
    for (unsigned i = 0; i < 64; ++i) {
        rows[i].token_id = 100 + i;
        rows[i].kda_out_slot = 600 + i;
        samples[i] = 101 + i;
        if (i < 63) drafts[i] = samples[i];
    }
    const uint32_t stops[] = {144, 120};
    for (uint32_t width : {24u, 64u}) {
        using kimi::ctrl::WideCopyPlan;
        WideCopyPlan leader{width, kimi::spec_boost::copy_commit_limit(drafts, width, stops, 2), true}, peer{};
        CHECK(WideCopyPlan::decode(leader.word(), peer) && peer.rows == width && peer.needs_horizon);
        SchedSeqCommitReq commit{};
        CHECK(kimi::commit_copy_prefix(rows, 0, peer.commit_limit, samples, commit, emitted) == 20);
        CHECK(commit.accepted_count == 20 && commit.winning_kda_slot == 619 && commit.bonus_token == 120);
        for (unsigned i = 0; i < commit.accepted_count; ++i)
            CHECK(commit.accepted_rows[i] == i && commit.accepted_tokens[i] == 100 + i && emitted[i] == 101 + i);
        samples[0] = 144; // an unexpected stop is already a target mismatch
        CHECK(kimi::commit_copy_prefix(rows, 0, peer.commit_limit, samples, commit, emitted) == 1);
        CHECK(commit.winning_kda_slot == 600 && commit.bonus_token == 144);
        samples[0] = 101;
        CHECK(kimi::spec_boost::copy_commit_limit(drafts, width, nullptr, 0) == width);
    }
}

void test_copy_handoff_refusal() {
    auto e = make_engine(64);
    const auto sid = run_prefill(e.get(), make_prompt(kPage, 17));
    CHECK(sid != SCHED_INVALID_SEQ);
    if (sid == SCHED_INVALID_SEQ) return;
    auto& seq = e->seqs[sid];
    const auto pages = seq.kv_pages;
    const auto root = seq.kda_root_slot;
    // Keep the root shared even if its cache entry is evicted. Occupy every other slot.
    e->kda_pool.retain(root);
    while (!e->kda_pool.free_list.empty()) e->kda_pool.alloc_slot();
    const auto free_pages = e->kv_pool.repl_free;
    for (unsigned retry = 0; retry < 2; ++retry) {
        uint32_t slot, need;
        CHECK(sched_v7_c1_prepare_step(e.get(), sid, kPage + 1, 0, 0, &slot, &need, 0) == SCHED_OK);
        CHECK(seq.kv_pages.size() == pages.size() + 1);
        bool wide = false;
        int rc = kimi::ctrl::verify_or_handoff_copy(e.get(), sid, pages.size(), wide,
            [&] { wide = true; return KIMI_BATCH_OK; },
            [&] {
                const auto st = sched_v7_prepare_writable_kda_root(e.get(), sid, &slot, 0);
                return st == SCHED_ERR_ADMISSION ? KIMI_BATCH_ERR_ADMISSION : KIMI_BATCH_ERR_STATE;
            });
        CHECK(rc == KIMI_BATCH_ERR_ADMISSION && seq.kv_pages == pages && e->kv_pool.repl_free == free_pages);
        CHECK(seq.kda_root_slot == root && seq.committed_pos == kPage);
    }
}

void test_copy_handoff_ticket() {
    kimi::rkv::Ticket state;
    uint64_t generation = 0;
    uint32_t fills = 0, previous_epoch = 0;
    for (unsigned i = 0; i < 3; ++i) {
        bool wide = false;
        auto probe = [&] { ++generation; wide = true; return KIMI_BATCH_OK; };
        auto copy = [&] {
            CHECK(state.open);
            const auto epoch = state.pass_epoch(7);
            fills += epoch != previous_epoch;
            previous_epoch = epoch;
            state.pass_launched();
            return KIMI_BATCH_OK;
        };
        auto step = [&] { return kimi::ctrl::verify_or_handoff_copy(nullptr, 7, 0, wide, probe, copy); };
        CHECK(kimi::ctrl::run_with_decode_ticket(kimi::rkv::TicketStep(state, 7, &generation, nullptr, nullptr),
                                                step) == KIMI_BATCH_OK);
        CHECK(state.continues(7, generation));
    }
    CHECK(fills == 1);
}

void test_decode_step_control_messages() {
    for (uint32_t context : {65536u, 131072u}) {
        unsigned sends = 0;
        const auto prompt = make_prompt(context + 1u, 191);
        for (uint32_t rank = 0; rank < kWorld; ++rank) {
            auto scheduler = make_engine(64, rank);
            CHECK(scheduler);
            if (!scheduler) return;
            const uint32_t sid = run_prefill(scheduler.get(), prompt);
            CHECK(sid != SCHED_INVALID_SEQ);
            if (sid == SCHED_INVALID_SEQ) return;
            CHECK(grow(scheduler.get(), sid, 1, 192));  // first post-prefill decode, outside the count
            const uint32_t pos = scheduler->seqs[sid].committed_pos;
            StepWire wire{rank};
            StepControlEngine e{scheduler.get(), &wire};
            if (!rank) CHECK(kimi::ctrl::broadcast_batch_step(e, &sid, 1));
            const int32_t rc = kimi::ctrl::run_reservation(&e, [&] {
                uint32_t slot, need;
                if (sched_v7_c1_prepare_step(e.sched, sid, pos + KIMI_MAX_DECODE_M, 0, 0, &slot, &need, 0) != SCHED_OK)
                    return KIMI_BATCH_ERR_STATE;
                const uint32_t token = 7;
                return sched_v7_c1_finalize_step(e.sched, sid, &token, 1, 0, 0, slot, 0) == SCHED_OK
                    ? KIMI_BATCH_OK : KIMI_BATCH_ERR_STATE;
            });
            CHECK(rc == KIMI_BATCH_OK && e.sched->seqs[sid].committed_pos == pos + 1);
            sends += wire.sends;
            const auto sent = wire.sends;
            CHECK(kimi::ctrl::run_reservation(&e, [] { return KIMI_BATCH_ERR_ADMISSION; }) == KIMI_BATCH_ERR_ADMISSION);
            CHECK(wire.sends > sent);
            // A peer that stops during an agreed refusal prevents a fence or retry.
            wire.peer_mask = 0;
            unsigned attempts = 0;
            CHECK(kimi::ctrl::run_reservation(&e, [&] { ++attempts; return KIMI_BATCH_ERR_ADMISSION; })
                  == KIMI_BATCH_ERR_STATE);
            CHECK(attempts == 1 && wire.fault == COMM_V5_ERR_STOPPED);
            wire.peer_mask = 0xff;
            // A sticky local error on either side of admission cannot become a retry.
            e.sched->fault = SCHED_ERR_CUDA;
            for (int32_t soft : {KIMI_BATCH_OK, KIMI_BATCH_ERR_ADMISSION}) {
                wire.fault = COMM_V5_OK;
                CHECK(kimi::ctrl::run_reservation(&e, [&] { return soft; }) == KIMI_BATCH_ERR_CUDA);
                CHECK(wire.fault == COMM_V5_ERR_STOPPED);
            }
        }
        // v1.5.2 sends CTRL_BATCH_STEP once to each follower on a warm within-page decode.
        CHECK(sends == kWorld - 1);
        std::printf("  C=1 decode at %u: %u control messages across %u ranks\n", context, sends, kWorld);
    }
}

void release(SchedEngine* e, uint32_t sid) {
    CHECK(sched_v7_seq_release(e, sid, 0) == SCHED_OK);
    sched_v7_reclaim_retired_slots(e, sched_v7_current_epoch(e));
}

// A checkpoint can be retired while another batch is being prepared. Its private
// KV page waits for the current epoch even when the KDA slot is already safe.
void test_detached_checkpoint_pending() {
    auto e = make_engine(0);
    CHECK(e);
    if (!e) return;
    const auto prompt = make_prompt(kPage, 441);
    for (unsigned pass = 0; pass < 2; ++pass) {
        const auto sid = run_prefill(e.get(), prompt);
        CHECK(sid != SCHED_INVALID_SEQ);
        if (sid == SCHED_INVALID_SEQ) return;
        release(e.get(), sid);
        // Keep the canonical radix page. The second publisher uses a different page.
        if (!pass) CHECK(sched_v7_prefix_cache_reclaim_kda_slots(e.get(), 1) == 1);
    }
    const auto other = run_prefill(e.get(), make_prompt(1, 442));
    CHECK(other != SCHED_INVALID_SEQ);
    if (other == SCHED_INVALID_SEQ) return;
    BatchedStepDescriptor batch{};
    uint32_t rows[SCHED_MAX_SEQS]{};
    rows[other] = 1;
    CHECK(sched_v7_build_batch_active(e.get(), &other, 1, rows, nullptr, nullptr, 1, 0.7f, &batch, 0) == SCHED_OK);
    CHECK(batch.step_epoch > e->completed_epoch);
    SchedMemUsage usage{};
    sched_v7_get_mem_usage(e.get(), &usage);
    CHECK(!usage.kv_pages_retired_pending);
    const auto used = usage.kv_pages_used;
    CHECK(sched_v7_prefix_cache_reclaim_kda_slots(e.get(), 1) == 1);
    sched_v7_reclaim_retired_slots(e.get(), batch.step_epoch - 1);
    sched_v7_get_mem_usage(e.get(), &usage);
    CHECK(!usage.kda_slots_retired_pending && !usage.seqs_retired_pending);
    CHECK(usage.kv_pages_used == used);
    CHECK(usage.kv_pages_retired_pending == 1);
    sched_v7_reclaim_retired_slots(e.get(), batch.step_epoch);
    sched_v7_get_mem_usage(e.get(), &usage);
    CHECK(usage.kv_pages_used + 1 == used && !usage.kv_pages_retired_pending);
    release(e.get(), other);
}

uint64_t evictions(const SchedEngine* e) {
    uint64_t n = 0;
    sched_v7_get_repl_head_stats(e, &n, nullptr, nullptr);
    return n;
}

uint64_t fallbacks(const SchedEngine* e) {
    uint64_t n = 0;
    sched_v7_get_repl_head_stats(e, nullptr, &n, nullptr);
    return n;
}

uint64_t long_prompt_heads(const SchedEngine* e) {
    uint64_t n = 0;
    sched_v7_get_repl_head_stats(e, nullptr, nullptr, &n);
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

#if KIMI_REPL_HEAD_DEMOTE
void test_shared_demotion() {
    for (uint32_t rank = 0; rank < kWorld; ++rank) {
        auto e = make_engine(8u, rank);
        auto prompt = make_prompt(7u * kPage, 600u);
        uint32_t sid = run_prefill(e.get(), prompt);
        CHECK(sid != SCHED_INVALID_SEQ && grow(e.get(), sid, 2u * kPage, 601u));
        prompt.push_back(1);
        uint32_t hit = run_prefill(e.get(), prompt);
        CHECK(hit != SCHED_INVALID_SEQ);
        const auto nodes = e->seqs[sid].pinned_prefix_nodes;
        const auto pages = e->seqs[sid].kv_pages;
        CHECK(nodes.size() == 9u && e->seqs[hit].prefix_cached_blocks == 7u);
        CHECK(sched_v7_seq_release(e.get(), sid, 0) == SCHED_OK);
        sched_v7_reclaim_retired_slots(e.get(), e->current_epoch - 1u);
        CHECK(e->kv_pool.repl_free.empty());
        sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
        for (unsigned i = 0; i < 7; ++i) {
            CHECK(e->prefix_cache.nodes.at(nodes[i])->kv_phys_page == pages[i]);
            CHECK(e->seqs[hit].kv_pages[i] == pages[i]);
        }
        CHECK(e->kv_pool.repl_free.size() == 1u);
        release(e.get(), hit);
        CHECK(e->kv_pool.repl_free.size() == 8u);
        for (unsigned i = 0; i < 9; ++i) {
            const uint32_t gp = e->prefix_cache.nodes.at(nodes[i])->kv_phys_page;
            CHECK(!is_repl(gp) && gp % kWorld == i % kWorld);
            CHECK(e->kv_pool.refcount[gp] == 1u && e->kv_pool.in_prefix_cache[gp]);
        }
        hit = run_prefill(e.get(), prompt);
        CHECK(e->seqs[hit].prefix_cached_blocks == 7u && !e->seqs[hit].all_pages_replicated);
        CHECK(pool_consistent(e.get()));
    }
}

void test_demotion_owner_retry() {
    auto e = make_engine(8u);
    const uint32_t sid = run_prefill(e.get(), make_prompt(7u * kPage, 610u));
    CHECK(sid != SCHED_INVALID_SEQ && grow(e.get(), sid, 2u * kPage, 611u));
    const auto nodes = e->seqs[sid].pinned_prefix_nodes;
    const auto pages = e->seqs[sid].kv_pages;
    std::vector<uint32_t> held;
    while (e->kv_pool.free_count_for_owner(0)) held.push_back(e->kv_pool.alloc_page_for_owner(0, true));
    release(e.get(), sid);
    CHECK(e->kv_pool.repl_free.size() == 6u && e->prefix_cache.nodes.size() == 9u);
    for (uint32_t lp : {0u, 6u}) CHECK(e->prefix_cache.nodes.at(nodes[lp])->kv_phys_page == pages[lp]);
    for (uint32_t gp : held) e->kv_pool.release_immediate(gp);
    release(e.get(), run_prefill(e.get(), make_prompt(1u, 612u)));
    CHECK(e->kv_pool.repl_free.size() == 8u && pool_consistent(e.get()));
    for (uint32_t lp : {0u, 6u}) {
        const auto gp = e->prefix_cache.nodes.at(nodes[lp])->kv_phys_page;
        CHECK(!is_repl(gp) && gp % kWorld == 0u);
    }
}

void test_overlapping_release_epochs() {
    auto e = make_engine(8);
    auto sid = run_prefill(e.get(), make_prompt(7 * kPage, 617));
    CHECK(sid != SCHED_INVALID_SEQ && grow(e.get(), sid, 2 * kPage, 618));
    auto other = run_prefill(e.get(), make_prompt(1, 619));
    CHECK(sched_v7_seq_release(e.get(), sid, nullptr) == SCHED_OK);
    const auto epoch = e->current_epoch;
    CHECK(sched_v7_seq_release(e.get(), other, nullptr) == SCHED_OK && e->current_epoch == epoch + 1);
    sched_v7_reclaim_retired_slots(e.get(), epoch - 1);
    CHECK(e->kv_pool.repl_free.empty());
    sched_v7_reclaim_retired_slots(e.get(), epoch);
    CHECK(e->kv_pool.repl_free.size() == 8 && e->seqs[other].state == SCHED_SEQ_RETIRED);
}

void test_noncanonical_hit(uint32_t block) {
    auto e = make_engine(0);
    auto& pool = e->kv_pool;
    auto prompt = make_prompt(9 * kPage, 623);
    if (block) release(e.get(), run_prefill(e.get(), {prompt.begin(), prompt.begin() + block * kPage}));
    std::vector<uint32_t> held;
    while (pool.free_count_for_owner(block)) held.push_back(pool.alloc_page_for_owner(block, true));
    const auto end = (block + 1) * kPage;
    auto sid = run_prefill(e.get(), {prompt.begin(), prompt.begin() + end});
    CHECK(sid != SCHED_INVALID_SEQ);
    if (sid == SCHED_INVALID_SEQ) return;
    CHECK(e->seqs[sid].kv_pages[block] % kWorld == block + 1);
    uint32_t full = 0, limit = 8;
    CHECK(sched_v7_probe_restore(e.get(), prompt.data(), prompt.size(), &full, &limit) == block * kPage);
    CHECK(limit == block);
    {
        kimi::sched::RestoreAncestors ancestors(e.get());
        uint32_t pages[8], slot;
        const auto free_before = pool.free_count();
        CHECK(ancestors.prepare(prompt.data(), prompt.size(), block, block + 2, pages, &slot) == SCHED_ERR_STATE);
        CHECK(pool.free_count() == free_before);
    }
    release(e.get(), sid);
    CHECK(sched_v7_prefix_cache_probe_blocks(e.get(), prompt.data(), end + 1) == block + 1);
    CHECK(sched_v7_prefix_cache_probe_blocks(e.get(), prompt.data(), prompt.size()) == block);
    CHECK(run_prefill(e.get(), prompt) == SCHED_INVALID_SEQ);
    if (!block) CHECK(run_prefill(e.get(), make_prompt(9 * kPage, 628)) == SCHED_INVALID_SEQ);
    uint32_t page, slot;
    CHECK(sched_v7_prefix_cache_prepare_restore(e.get(), block, block + 1, &page, &slot) == SCHED_ERR_ADMISSION);
    CHECK(e->prefix_cache.nodes.size() == block + 1);
    for (auto gp : held) pool.release_immediate(gp);
    sid = run_prefill(e.get(), prompt);
    CHECK(sid != SCHED_INVALID_SEQ);
    if (sid == SCHED_INVALID_SEQ) return;
    CHECK(e->seqs[sid].prefix_cached_tokens == block * kPage && e->seqs[sid].kv_pages[block] % kWorld == block);
}

void test_mixed_branch_eviction(bool restore) {
    auto e = make_engine(2);
    auto& pool = e->kv_pool;
    const auto prompt = make_prompt(2 * kPage, 624);
    // Keep both replicas live while publishing the sharded parent.
    auto occupied = run_prefill(e.get(), make_prompt(kPage + 1, 625));
    auto sid = run_prefill(e.get(), {prompt.begin(), prompt.begin() + kPage});
    CHECK(sid != SCHED_INVALID_SEQ);
    if (sid == SCHED_INVALID_SEQ) return;
    const auto parent_page = e->seqs[sid].kv_pages[0];
    CHECK(!is_repl(parent_page) && parent_page % kWorld == 0);
    release(e.get(), sid);
    release(e.get(), occupied);
    sid = run_prefill(e.get(), prompt);
    CHECK(e->seqs[sid].kv_pages[0] == parent_page && is_repl(e->seqs[sid].kv_pages[1]));
    release(e.get(), sid);
    auto unrelated = make_prompt(kPage, 626);
    release(e.get(), run_prefill(e.get(), unrelated));
    std::vector<uint32_t> held;
    while (pool.free_count_for_owner(0)) held.push_back(pool.alloc_page_for_owner(0, true));
    uint32_t page, slot;
    if (restore) {
        auto rc = sched_v7_prefix_cache_prepare_restore(e.get(), 0, 1, &page, &slot);
        CHECK(rc == SCHED_OK);
        if (rc != SCHED_OK) return;
        CHECK(page == parent_page);
        sched_v7_prefix_cache_abort_restore(e.get(), 1, &page, slot);
    } else {
        auto long_prompt = make_prompt(9 * kPage, 627);
        CHECK(sched_v7_seq_create(e.get(), long_prompt.data(), long_prompt.size(), 0, 0, 1, &sid, nullptr) == SCHED_OK);
        CHECK(e->seqs[sid].kv_pages[0] == parent_page);
    }
    unrelated.push_back(1);
    CHECK(sched_v7_prefix_cache_probe_blocks(e.get(), unrelated.data(), unrelated.size()) == 1);
    for (auto gp : held) pool.release_immediate(gp);
}

void test_owner_shortage() {
    auto e = make_engine(8u);
    release(e.get(), run_prefill(e.get(), make_prompt(2u * kPage, 620u)));
    auto& pool = e->kv_pool;
    std::vector<uint32_t> held;
    while (pool.free_count_for_owner(0)) held.push_back(pool.alloc_page_for_owner(0, true));
    auto long_prompt = make_prompt(9u * kPage, 621u);
    // Acquire can take page zero, but the remaining head range needs another page on owner zero.
    pool.release_immediate(held.back());
    held.pop_back();
    uint32_t sid, slot, need;
    CHECK(sched_v7_seq_create(e.get(), long_prompt.data(), long_prompt.size(), 0, 0, 1, &sid, nullptr) == SCHED_OK);
    CHECK(sched_v7_c1_prepare_step(e.get(), sid, 8u * kPage, 1u, 1u, &slot, &need, 0) == SCHED_ERR_ADMISSION);
    CHECK(e->seqs[sid].kv_pages.size() == 1u && e->prefix_cache.nodes.size() == 2u);
    release(e.get(), sid);
    held.push_back(pool.alloc_page_for_owner(0, true));
    CHECK(run_prefill(e.get(), long_prompt) == SCHED_INVALID_SEQ);
    CHECK(e->prefix_cache.nodes.size() == 2u && pool.repl_free.size() == 6u);
    for (uint32_t r = 1; r < kWorld; ++r)
        while (pool.free_count_for_owner(r)) held.push_back(pool.alloc_page_for_owner(r, true));
    CHECK(!e->ensure_admission(1u, 0u));
    CHECK(e->prefix_cache.nodes.size() == 2u && pool.repl_free.size() == 6u);
    for (uint32_t gp : held) pool.release_immediate(gp);
    CHECK(run_prefill(e.get(), long_prompt) != SCHED_INVALID_SEQ);
}
#else
// (c) A cached 10-page conversation (8 replicated head pages from a 2,048-token prompt, then 2 sharded pages generated)
// is not evicted to obtain replicated pages: the new head pages fall back to sharded. Once total pressure has evicted its sharded tail, its last head page is a
// replicated leaf like any other and can be evicted.
void test_long_entry_not_evicted() {
    auto e = make_engine(8u);
    CHECK(e != nullptr);
    if (!e) return;
    const uint32_t l = run_prefill(e.get(), make_prompt(8u * kPage, 600u));
    CHECK(l != SCHED_INVALID_SEQ && grow(e.get(), l, 2u * kPage, 610u));
    CHECK(repl_heads(e.get(), l) == 8u && !e->seqs[l].all_pages_replicated && e->seqs[l].kv_pages.size() == 10u);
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

// (c2) Total room first evicts the oldest leaf, the sharded tail of a cached 9-page conversation; that leaves the prefix's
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
    const uint32_t l = run_prefill(raw, make_prompt(8u * kPage, 650u));
    CHECK(l != SCHED_INVALID_SEQ && grow(raw, l, kPage, 660u));
    CHECK(repl_heads(raw, l) == 8u && raw->seqs[l].kv_pages.size() == 9u);
    release(raw, l);
    // A live 11-page sequence takes the other 11 sharded pages (a long prompt: sharded head pages by design).
    const uint32_t hog = run_prefill(raw, make_prompt(11u * kPage, 651u));
    CHECK(hog != SCHED_INVALID_SEQ && repl_heads(raw, hog) == 0u && fallbacks(raw) == 0u);
    CHECK(long_prompt_heads(raw) == 8u);
    CHECK(raw->kv_pool.free_count() == 0u);
    const uint32_t s = run_prefill(raw, make_prompt(2u * kPage, 652u));
    CHECK(s != SCHED_INVALID_SEQ && repl_heads(raw, s) == 2u);
    CHECK(evictions(raw) == 2u && fallbacks(raw) == 0u);
    CHECK(sched_v7_prefix_cache_num_blocks(raw) == 6u + 11u + 2u);  // l's first 6, hog's 11, s's 2
    CHECK(pool_consistent(raw));
    std::printf("  total-room eviction exposes a replicated leaf: head pages replicated=%u, evictions %llu\n",
                repl_heads(raw, s), (unsigned long long)evictions(raw));
}

#endif

// (f) A prompt longer than 2,048 tokens takes its head pages from the sharded owner buckets: the replicated pool is
// untouched, and they count as long-prompt head pages, not as a shortage.
void test_long_prompt_sharded_heads() {
    auto e = make_engine(64u);
    CHECK(e != nullptr);
    if (!e) return;
    const std::vector<uint32_t> repl0 = e->kv_pool.repl_free;
    const uint32_t l = run_prefill_published(e.get(), make_prompt(3000u, 1100u));
    CHECK(l != SCHED_INVALID_SEQ);
    const auto& pages = e->seqs[l].kv_pages;
    CHECK(pages.size() == 12u && repl_heads(e.get(), l) == 0u);
    for (uint32_t lp = 0; lp < pages.size(); lp++) CHECK(!is_repl(pages[lp]) && pages[lp] % kWorld == lp % kWorld);
    CHECK(e->kv_pool.repl_free == repl0);
    CHECK(long_prompt_heads(e.get()) == 8u && fallbacks(e.get()) == 0u && evictions(e.get()) == 0u);
    // A 2,048-token prompt is still replicated whole.
    const uint32_t s = run_prefill_published(e.get(), make_prompt(8u * kPage, 1101u));
    CHECK(s != SCHED_INVALID_SEQ && repl_heads(e.get(), s) == 8u && e->seqs[s].all_pages_replicated);
    CHECK(long_prompt_heads(e.get()) == 8u && e->kv_pool.repl_free.size() == 56u);
    CHECK(pool_consistent(e.get()));
    std::printf("  3,000-token prompt: 12 sharded pages, replicated pool untouched (%zu free), long-prompt head pages "
                "%llu\n", repl0.size(), (unsigned long long)long_prompt_heads(e.get()));
}

// (g) The benchmark pattern, three rounds of: two long prompts (3,462 and 9,716 tokens) published to the cache and
// released, then 40 short requests with 16 live. The long conversations hold no replicated page, so the short
// sequences always get replicated head pages and nothing falls back for a shortage.
void test_benchmark_rounds() {
    auto e = make_engine(64u);
    CHECK(e != nullptr);
    if (!e) return;
    uint32_t short_total = 0, short_repl = 0;
    for (uint32_t round = 0; round < 3; round++) {
        for (uint32_t n : {3462u, 9716u}) {
            const uint32_t l = run_prefill_published(e.get(), make_prompt(n, 1200u + n + 7u * round));  // new priming prompts each round
            CHECK(l != SCHED_INVALID_SEQ);
            if (l == SCHED_INVALID_SEQ) return;
            CHECK(repl_heads(e.get(), l) == 0u);
            release(e.get(), l);
        }
        const WindowResult r = run_window(e.get(), 40u, 2u * kPage, 16u, 1300u);
        CHECK(r.requests == 40u && r.fully_replicated == 40u);
        short_total += r.requests;
        short_repl += r.fully_replicated;
        // Cached replicated pages belong to short entries only.
        for (const auto& kv : e->prefix_cache.nodes) {
            const auto& nd = *kv.second;
            if (is_repl(nd.kv_phys_page)) CHECK(nd.parent_id == 0u || nd.children.empty());
        }
    }
    CHECK(fallbacks(e.get()) == 0u);
    CHECK(long_prompt_heads(e.get()) == 3u * 2u * 8u);
    CHECK(pool_consistent(e.get()));
    std::printf("  benchmark pattern, 3 rounds: %u of %u short requests replicated, shortage fallbacks %llu, "
                "evictions %llu, long-prompt head pages %llu\n", short_repl, short_total,
                (unsigned long long)fallbacks(e.get()), (unsigned long long)evictions(e.get()),
                (unsigned long long)long_prompt_heads(e.get()));
}

// (h) A follow-up on a cached short conversation shares its replicated pages and takes replicated pages for its new
// head pages; generated past 2,048 tokens it continues on sharded pages and keeps the replicated ones it has.
void test_short_hit_then_grows() {
    auto e = make_engine(64u);
    CHECK(e != nullptr);
    if (!e) return;
    const std::vector<uint32_t> hist = make_prompt(3u * kPage, 1400u);
    const uint32_t a = run_prefill(e.get(), hist);
    CHECK(a != SCHED_INVALID_SEQ);
    const std::vector<uint32_t> a_pages = e->seqs[a].kv_pages;
    release(e.get(), a);
    std::vector<uint32_t> turn = hist;
    const std::vector<uint32_t> tail = make_prompt(300u, 1401u);
    turn.insert(turn.end(), tail.begin(), tail.end());
    const uint32_t b = run_prefill(e.get(), turn);
    CHECK(b != SCHED_INVALID_SEQ && e->seqs[b].prefix_cached_tokens == 3u * kPage);
    CHECK(std::equal(a_pages.begin(), a_pages.end(), e->seqs[b].kv_pages.begin()));
    CHECK(e->seqs[b].kv_pages.size() == 5u && repl_heads(e.get(), b) == 5u && e->seqs[b].all_pages_replicated);
    CHECK(grow(e.get(), b, 3u * kPage, 1402u));  // to 3 * 256 + 300 + 768 = 1,836 tokens: 8 pages
    CHECK(e->seqs[b].kv_pages.size() == 8u && repl_heads(e.get(), b) == 8u && e->seqs[b].all_pages_replicated);
    CHECK(grow(e.get(), b, kPage, 1403u));  // past 2,048: page 8 is sharded, the head pages stay
    CHECK(e->seqs[b].kv_pages.size() == 9u && repl_heads(e.get(), b) == 8u && !e->seqs[b].all_pages_replicated);
    CHECK(!is_repl(e->seqs[b].kv_pages[8]));
    for (uint32_t p : a_pages) CHECK(e->kv_pool.refcount[e->kv_pool.index(p)] == 2u);  // cache + b
    CHECK(fallbacks(e.get()) == 0u && long_prompt_heads(e.get()) == 0u);
    release(e.get(), b);
    CHECK(pool_consistent(e.get()));
    std::printf("  hit on a cached short conversation, grown to 9 pages: 8 replicated head pages kept, page 8 sharded\n");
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
                                            std::vector<uint64_t>(n.children.begin(), n.children.end()));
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

SchedStatus check_budget(SchedEngine* e, const std::vector<uint32_t>& p, uint32_t outputs) {
    return sched_v7_check_acquire_capacity(e, p.data(), uint32_t(p.size()), outputs, 1);
}

// A full accepted linear verify opens its next page in the same commit path as a serving batch.
bool commit_verify(SchedEngine* e, uint32_t sid, uint32_t accepted) {
    constexpr uint32_t width = SCHED_MAX_TREE_PER_SEQ;
    uint32_t counts[SCHED_MAX_SEQS]{};
    counts[sid] = width;
    BatchedStepDescriptor batch{};
    if (sched_v7_build_batch_active(e, &sid, 1, counts, nullptr, nullptr, 1, 0.7f, &batch, 0) != SCHED_OK ||
        batch.num_rows != width) return false;
    SchedSeqCommitReq cm{};
    cm.seq_id = sid;
    cm.accepted_count = accepted;
    for (uint32_t r = 0; r < accepted; ++r) {
        cm.accepted_rows[r] = r;
        cm.accepted_tokens[r] = batch.rows[r].token_id;
    }
    cm.winning_kda_slot = batch.rows[accepted - 1].kda_out_slot;
    return sched_v7_commit_batch(e, &batch, &cm, 1, 1, 0) == SCHED_OK;
}

// A checkpoint exists only at the two-block tip. Replaying the aligned prompt misses the tip,
// recomputes both pages, then pins both canonical pages as well. Only one shard remains for decode.
void test_republished_page_budget(uint32_t rank, bool device) {
    auto e = make_engine(0, rank, 5, device, true);
    CHECK(e);
    if (!e) return;
    auto p = make_prompt(2 * kPage, 17);
    auto short_prompt = make_prompt(1, 21);
    CHECK(check_budget(e.get(), p, 64) == SCHED_OK);
    auto sid = run_prefill(e.get(), p);
    CHECK(sid != SCHED_INVALID_SEQ);
    if (sid == SCHED_INVALID_SEQ) return;
    const auto canonical = e->seqs[sid].kv_pages;
    release(e.get(), sid);

    CHECK(check_budget(e.get(), p, 64) == SCHED_OK);
    CHECK(sched_v7_seq_create(e.get(), p.data(), p.size(), 64, 0, 1, &sid, nullptr) == SCHED_OK);
    uint32_t slot = SCHED_INVALID_SLOT, need = 0;
    CHECK(sched_v7_c1_prepare_step(e.get(), sid, p.size(), 1, 1, &slot, &need, 0) == SCHED_OK);
    CHECK(e->seqs[sid].kv_pages.size() == 2 && e->seqs[sid].kv_pages != canonical);
    const auto before = snapshot(e.get());
    CHECK(check_budget(e.get(), short_prompt, 1) == SCHED_ERR_KV_CAP);
    uint32_t restore_page, restore_slot;
    CHECK(sched_v7_prefix_cache_prepare_restore(e.get(), 0, 1, &restore_page, &restore_slot) == SCHED_ERR_ADMISSION);
    CHECK(snapshot(e.get()) == before);
    CHECK(sched_v7_c1_finalize_step(e.get(), sid, nullptr, p.size(), 1, 1, slot, 0) == SCHED_OK);
    CHECK(check_budget(e.get(), short_prompt, 1) == SCHED_ERR_KV_CAP);
    CHECK(commit_verify(e.get(), sid, SCHED_MAX_TREE_PER_SEQ));  // last shard
    sched_v7_reclaim_retired_slots(e.get(), sched_v7_current_epoch(e.get()));
    CHECK(commit_verify(e.get(), sid, 1));                     // short acceptance
    CHECK(grow(e.get(), sid, 63 - SCHED_MAX_TREE_PER_SEQ - 1, 22));
    CHECK(e->kv_pool.free_count() == 0);
    CHECK(sched_v7_seq_release(e.get(), sid, 0) == SCHED_OK);
    CHECK(check_budget(e.get(), short_prompt, 1) == SCHED_ERR_KV_CAP);
    sched_v7_reclaim_retired_slots(e.get(), sched_v7_current_epoch(e.get()));
    CHECK(check_budget(e.get(), short_prompt, 1) == SCHED_OK);
}

// Credit an actual shared hit, including an attached replica. Restore always needs shards.
void test_shared_page_budget(uint32_t rank, bool device) {
    auto e = make_engine(1, rank, 3, device, true);
    CHECK(e);
    if (!e) return;
    auto p = make_prompt(2 * kPage, 31);
    auto sid = run_prefill(e.get(), p);
    CHECK(sid != SCHED_INVALID_SEQ);
    if (sid == SCHED_INVALID_SEQ) return;
    auto pages = e->seqs[sid].kv_pages;
    p.push_back(42);
    auto other = make_prompt(p.size(), 32);
    CHECK(check_budget(e.get(), other, 64) == SCHED_ERR_KV_CAP);
    CHECK(check_budget(e.get(), p, 64) == SCHED_OK);
    CHECK(sched_v7_restore_capacity_fits(e.get(), 1));
    CHECK(!sched_v7_restore_capacity_fits(e.get(), 2));
    uint32_t reserved = SCHED_INVALID_SLOT, slot = SCHED_INVALID_SLOT;
    // Aggregate room for one block, but owner one holds a live shard, so a strict restore there misses.
    CHECK(sched_v7_prefix_cache_prepare_restore(e.get(), 1, 2, &reserved, &slot) == SCHED_ERR_ADMISSION);
    CHECK(sched_v7_prefix_cache_prepare_restore(e.get(), 0, 1, &reserved, &slot) == SCHED_OK);
    sched_v7_prefix_cache_abort_restore(e.get(), 1, &reserved, slot);
    const uint32_t peer = run_prefill(e.get(), p);
    CHECK(peer != SCHED_INVALID_SEQ);
    if (peer == SCHED_INVALID_SEQ) return;
    CHECK(std::equal(pages.begin(), pages.end(), e->seqs[peer].kv_pages.begin()));
    CHECK(grow(e.get(), peer, 63, 33));
    CHECK(grow(e.get(), sid, 63, 34));
    release(e.get(), peer);
    release(e.get(), sid);
    CHECK(check_budget(e.get(), p, UINT32_MAX) == SCHED_ERR_KV_CAP);
    CHECK(check_budget(e.get(), p, 0) == SCHED_ERR_KV_CAP);
    // Exact 256-token end and one token beyond, including one genuinely free head replica.
    auto fresh = make_engine(1, rank, 3, device, true);
    CHECK(fresh);
    if (!fresh) return;
    fresh->cfg.admission_context = 4 * kPage;
    CHECK(check_budget(fresh.get(), p, 0) == SCHED_OK);
    ++fresh->cfg.admission_context;
    CHECK(check_budget(fresh.get(), p, 0) == SCHED_ERR_KV_CAP);
    CHECK(check_budget(fresh.get(), p, 4 * kPage - p.size() + 1) == SCHED_OK);
    CHECK(check_budget(fresh.get(), p, 4 * kPage - p.size() + 2) == SCHED_ERR_KV_CAP);
}

void test_restore_keeps_ram_ancestor(uint32_t rank, bool device) {
    for (bool cap : {false, true}) {
        auto e = make_engine(0, rank, 6, device, cap);
        CHECK(e);
        if (!e) return;
        auto prompt = make_prompt(7 * kPage + 1, 234);
        auto sid = run_prefill(e.get(), {prompt.begin(), prompt.begin() + kPage}, 1);
        CHECK(sid != SCHED_INVALID_SEQ);
        if (sid == SCHED_INVALID_SEQ) return;
        release(e.get(), sid);
        uint32_t pages[6], slot;
        {
            kimi::sched::RestoreAncestors ancestors(e.get());
            const auto rc = ancestors.prepare(prompt.data(), prompt.size(), 1, 7, pages, &slot);
            CHECK(rc == SCHED_ERR_ADMISSION);
            if (rc == SCHED_OK) sched_v7_prefix_cache_abort_restore(e.get(), 6, pages, slot);
        }
        CHECK(sched_v7_prefix_cache_probe_blocks(e.get(), prompt.data(), prompt.size()) == 1);
        // Both rollback and successful publication release the ancestor pins.
        for (bool commit : {false, true}) {
            {
                kimi::sched::RestoreAncestors ancestors(e.get());
                const auto rc = ancestors.prepare(prompt.data(), prompt.size(), 1, 3, pages, &slot);
                CHECK(rc == SCHED_OK);
                if (rc != SCHED_OK) return;
                CHECK(e->prefix_cache.nodes.begin()->second->pin_count == 1);
                if (commit)
                    CHECK(sched_v7_prefix_cache_commit_restore(e.get(), prompt.data(), 1, 3, pages, slot) == SCHED_OK);
                else
                    sched_v7_prefix_cache_abort_restore(e.get(), 2, pages, slot);
            }
            for (const auto& entry : e->prefix_cache.nodes) CHECK(entry.second->pin_count == 0);
            CHECK(sched_v7_prefix_cache_probe_blocks(e.get(), prompt.data(), prompt.size()) == (commit ? 3u : 1u));
        }
    }
}

void test_restore_then_refuse(uint32_t rank, bool device) {
    auto e = make_engine(0, rank, 4, device, true);
    CHECK(e);
    if (!e) return;
    auto p = make_prompt(kPage, 80);
    auto sid = run_prefill(e.get(), p);
    CHECK(sid != SCHED_INVALID_SEQ);
    if (sid == SCHED_INVALID_SEQ) return;
    auto restored = make_prompt(2 * kPage + 1, 81);
    uint32_t pages[2]{SCHED_INVALID_SLOT, SCHED_INVALID_SLOT}, slot = SCHED_INVALID_SLOT;
    // The incumbent holds owner zero. A restore beginning at zero misses despite two shards of headroom.
    CHECK(sched_v7_restore_capacity_fits(e.get(), 2));
    CHECK(sched_v7_prefix_cache_prepare_restore(e.get(), 0, 2, pages, &slot) == SCHED_ERR_ADMISSION);
    // Restore blocks one and two under its published ancestor instead.
    restored.resize(3 * kPage + 1);
    std::copy(p.begin(), p.end(), restored.begin());
    CHECK(sched_v7_prefix_cache_prepare_restore(e.get(), 1, 3, pages, &slot) == SCHED_OK);
    CHECK(sched_v7_prefix_cache_commit_restore(e.get(), restored.data(), 1, 3, pages, slot) == SCHED_OK);
    CHECK(check_budget(e.get(), restored, 64) == SCHED_ERR_KV_CAP);
    CHECK(commit_verify(e.get(), sid, SCHED_MAX_TREE_PER_SEQ));
    CHECK(grow(e.get(), sid, 63 - SCHED_MAX_TREE_PER_SEQ, 82));
    release(e.get(), sid);
    // An unrelated request can now fund a multi-page prefill by evicting the cold chain.
    auto other = make_prompt(4 * kPage - 64, 83);
    CHECK(check_budget(e.get(), other, 64) == SCHED_OK);
    sid = run_prefill(e.get(), other);
    CHECK(sid != SCHED_INVALID_SEQ);
    if (sid != SCHED_INVALID_SEQ) {
        CHECK(grow(e.get(), sid, 63, 84));
        release(e.get(), sid);
    }
}

void test_replica_fallback_budget(uint32_t rank, bool device) {
    auto e = make_engine(1, rank, 10, device, true);
    CHECK(e);
    if (!e) return;
    auto cached = run_prefill(e.get(), make_prompt(kPage, 91));
    CHECK(cached != SCHED_INVALID_SEQ);
    if (cached == SCHED_INVALID_SEQ) return;
    release(e.get(), cached);
    // A long prompt allocates all nine logical pages sharded. Its decoder must still open page nine.
    auto long_prompt = make_prompt(9 * kPage, 92);
    CHECK(check_budget(e.get(), long_prompt, 64) == SCHED_OK);
    auto sid = run_prefill(e.get(), long_prompt);
    CHECK(sid != SCHED_INVALID_SEQ);
    if (sid == SCHED_INVALID_SEQ) return;
    CHECK(e->kv_pool.repl_free.empty() && e->kv_pool.free_count() == 1);
    const auto peer = run_prefill(e.get(), make_prompt(1, 93), 1);
    CHECK(peer != SCHED_INVALID_SEQ);
    if (peer == SCHED_INVALID_SEQ) return;
    CHECK(repl_heads(e.get(), peer) == 1 && e->kv_pool.free_count() == 1);
    CHECK(commit_verify(e.get(), sid, SCHED_MAX_TREE_PER_SEQ));
    CHECK(grow(e.get(), sid, 63 - SCHED_MAX_TREE_PER_SEQ, 94));
    release(e.get(), peer);
    release(e.get(), sid);
}

// A new head can use both an evicted leaf and the replica its eviction exposes.
void test_reclaim_replica_chain(uint32_t rank, bool device, uint32_t replicas) {
    auto e = make_engine(replicas, rank, kWorld, device, true);
    CHECK(e);
    if (!e) return;
    auto cached = run_prefill(e.get(), make_prompt(2 * kPage, 251), 1);
    CHECK(cached != SCHED_INVALID_SEQ);
    if (cached == SCHED_INVALID_SEQ) return;
    std::vector<uint32_t> held;
    for (uint32_t r = 0; r < kWorld; ++r)
        while (e->kv_pool.free_count_for_owner(r)) held.push_back(e->kv_pool.alloc_page_for_owner(r, true));
    auto prompt = make_prompt(kPage + 1, 252);
    CHECK(check_budget(e.get(), prompt, 1) == SCHED_ERR_KV_CAP);
    release(e.get(), cached);
    CHECK(check_budget(e.get(), prompt, 1) == SCHED_OK);
    CHECK(run_prefill(e.get(), prompt, 1) != SCHED_INVALID_SEQ);
    for (auto page : held) e->kv_pool.release_immediate(page);
}

void test_matching_leaf_after_free_replica(uint32_t rank, bool device) {
    auto e = make_engine(4, rank, 9, device, true);
    CHECK(e);
    if (!e) return;
    // A live nine-page prompt holds every shard. Publish checkpoints on blocks 0 and 2.
    CHECK(run_prefill(e.get(), make_prompt(9 * kPage, 273), 1) != SCHED_INVALID_SEQ);
    auto prompt = make_prompt(3 * kPage, 274);
    auto seed = run_prefill(e.get(), {prompt.begin(), prompt.begin() + kPage}, 1);
    CHECK(seed != SCHED_INVALID_SEQ);
    if (seed == SCHED_INVALID_SEQ) return;
    release(e.get(), seed);
    seed = run_prefill(e.get(), prompt, 1);
    CHECK(seed != SCHED_INVALID_SEQ);
    if (seed == SCHED_INVALID_SEQ) return;
    release(e.get(), seed);
    CHECK(e->kv_pool.repl_free.size() == 1 && e->kv_pool.free_count() == 1);
    SchedPrefixMatch pm{};
    uint32_t sid, slot, need;
    // One more output would open block 3 after block 1 has already become pinned.
    CHECK(check_budget(e.get(), prompt, 2) == SCHED_ERR_KV_CAP);
    CHECK(check_budget(e.get(), prompt, 1) == SCHED_OK);
    const auto rc = sched_v7_seq_create(e.get(), prompt.data(), prompt.size(), 1, 0, 1, &sid, &pm);
    CHECK(rc == SCHED_OK && pm.matched_tokens == kPage);
    if (rc != SCHED_OK) return;
    for (uint32_t end : {2 * kPage, 3 * kPage}) {
        CHECK(sched_v7_c1_prepare_step(e.get(), sid, end, 1, 1, &slot, &need, 0) == SCHED_OK);
        CHECK(sched_v7_c1_finalize_step(e.get(), sid, nullptr, kPage, 1, 1, slot, 0) == SCHED_OK);
    }
    CHECK(evictions(e.get()) == 1 && e->seqs[sid].committed_pos == prompt.size());
}

void test_known_pin_union(uint32_t rank, bool device) {
    auto e = make_engine(0, rank, 5, device, true);
    CHECK(e);
    if (!e) return;
    auto p = make_prompt(kPage, 10);
    for (uint32_t seed : {10u, 11u, 12u}) {
        auto sid = run_prefill(e.get(), make_prompt(kPage, seed), 1);
        CHECK(sid != SCHED_INVALID_SEQ);
        if (sid == SCHED_INVALID_SEQ) return;
        release(e.get(), sid);
    }
    uint32_t ids[2];
    for (auto& sid : ids) {
        auto st = sched_v7_seq_create(e.get(), p.data(), kPage, 64, 0, 1, &sid, nullptr);
        CHECK(st == SCHED_OK);
        if (st != SCHED_OK) return;
    }
    for (auto sid : ids) {
        uint32_t slot, need;
        CHECK(sched_v7_c1_prepare_step(e.get(), sid, kPage, 1, 1, &slot, &need, 0) == SCHED_OK);
        CHECK(sched_v7_c1_finalize_step(e.get(), sid, nullptr, kPage, 1, 1, slot, 0) == SCHED_OK);
        CHECK(grow(e.get(), sid, 63, 13));
    }
    CHECK(e->kv_pool.free_count() == 0);
}

void test_leaf_budget(uint32_t rank, bool device) {
    auto e = make_engine(0, rank, 4, device, true);
    CHECK(e);
    if (!e) return;
    const auto cold = run_prefill(e.get(), make_prompt(kPage, 20), 1);
    CHECK(cold != SCHED_INVALID_SEQ);
    if (cold == SCHED_INVALID_SEQ) return;
    release(e.get(), cold);
    auto sid = run_prefill(e.get(), make_prompt(kPage, 21), kPage + 2);
    CHECK(sid != SCHED_INVALID_SEQ);
    if (sid == SCHED_INVALID_SEQ) return;
    CHECK(run_prefill(e.get(), make_prompt(1, 22), 1) != SCHED_INVALID_SEQ);
    CHECK(grow(e.get(), sid, kPage + 1, 23));
    CHECK(e->kv_pool.free_count() == 0);
}

void test_unknown_pin(uint32_t rank, bool device) {
    auto e = make_engine(0, rank, 2, device, true);
    CHECK(e);
    if (!e) return;
    auto p = make_prompt(kPage, 26);
    auto cached = run_prefill(e.get(), p, 1);
    CHECK(cached != SCHED_INVALID_SEQ);
    if (cached == SCHED_INVALID_SEQ) return;
    release(e.get(), cached);
    std::vector<uint32_t> prefix{p[0]};
    for (bool matches : {true, false}) {
        if (!matches) ++prefix[0];
        auto sid = run_prefill(e.get(), prefix, kPage);
        CHECK(sid != SCHED_INVALID_SEQ);
        if (sid == SCHED_INVALID_SEQ) return;
        CHECK(check_budget(e.get(), make_prompt(1, 27), 1) == (matches ? SCHED_ERR_KV_CAP : SCHED_OK));
        release(e.get(), sid);
    }
}

void test_context_budget(uint32_t rank, bool device) {
    auto e = make_engine(0, rank, 1, device, true, 1);
    CHECK(e);
    if (!e) return;
    auto p = make_prompt(kPage, 30);
    uint32_t sid;
    CHECK(sched_v7_seq_create(e.get(), p.data(), kPage, 2, 0, 1, &sid, nullptr) == SCHED_ERR_KV_CAP);
    CHECK(sched_v7_seq_create(e.get(), p.data(), kPage, UINT32_MAX, 0, 1, &sid, nullptr) == SCHED_ERR_KV_CAP);
    for (uint32_t outputs : {1u, 0u}) {
        auto st = sched_v7_seq_create(e.get(), p.data(), kPage, outputs, 0, 1, &sid, nullptr);
        CHECK(st == SCHED_OK);
        if (st != SCHED_OK) return;
        CHECK(e->seqs[sid].max_new_tokens == 1);
        release(e.get(), sid);
    }
}

// Time acquire with identical live slots, prompts and free lists. Compare page placement after every sample.
void time_budget(uint32_t lanes, uint32_t len, bool device) {
    auto old = make_engine(64, 0, 8192, device);
    auto cap = make_engine(64, 0, 8192, device, true);
    CHECK(old && cap);
    if (!old || !cap) return;
    const bool overload = lanes == 16;
    constexpr uint32_t outputs = 2048;
    double samples[2][15]{};
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        const bool timed = lane + 1 == lanes;
        const auto prompt = make_prompt(len, 97 + lane);
        for (int i = 0; i < (timed ? 18 : 1); ++i) {
            uint32_t sid[2]{};
            for (int v = 0; v < 2; ++v) {
                auto* e = v ? cap.get() : old.get();
                CHECK(sched_v7_reserve_prompt_tokens(e, len) == SCHED_OK);
                auto start = std::chrono::steady_clock::now();
                auto st = sched_v7_seq_create(e, prompt.data(), len, outputs, 0, 1, &sid[v], nullptr);
                const auto expected = v && overload && timed ? SCHED_ERR_KV_CAP : SCHED_OK;
                CHECK(st == expected);
                if (st != expected) return;
                if (device) CHECK(cudaStreamSynchronize(0) == cudaSuccess);
                if (i >= 3) samples[v][i - 3] =
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            }
            if (!overload || !timed) CHECK(sid[0] == sid[1] && snapshot(old.get()) == snapshot(cap.get()));
            if (timed) {
                release(old.get(), sid[0]);
                if (!overload) release(cap.get(), sid[1]);
            } else {
                for (auto* engine : {old.get(), cap.get()}) {
                    uint32_t slot, need;
                    CHECK(sched_v7_c1_prepare_step(engine, sid[0], len, 1, 1, &slot, &need, 0) == SCHED_OK);
                    CHECK(sched_v7_c1_finalize_step(engine, sid[0], nullptr, len, 1, 1, slot, 0) == SCHED_OK);
                }
            }
        }
    }
    for (auto& sample : samples) std::sort(sample, sample + 15);
    std::printf("kv-acquire lanes=%u prompt=%u outputs=%u capped=%s baseline_us=%.2f capped_us=%.2f\n",
                lanes, len, outputs, overload ? "refused" : "admitted", samples[0][7], samples[1][7]);
}

#if KIMI_COALESCE_COLD_PREFIX
void test_decode_releases_follower(uint32_t rank, bool device) {
    auto e = make_engine(0, rank, 18, device);
    CHECK(e);
    if (!e) return;
    auto prompt = make_prompt(kPage + 1, 200);
    uint32_t leader = SCHED_INVALID_SEQ, follower = SCHED_INVALID_SEQ, slot = SCHED_INVALID_SLOT, need;
    CHECK(sched_v7_seq_create(e.get(), prompt.data(), kPage, 64, 0, 1, &leader, nullptr) == SCHED_OK);
    CHECK(sched_v7_cold_prefix_producer(e.get(), prompt.data(), prompt.size()) == leader);
    CHECK(sched_v7_c1_prepare_step(e.get(), leader, kPage, 1, 1, &slot, &need, 0) == SCHED_OK);
    CHECK(sched_v7_c1_finalize_step(e.get(), leader, nullptr, kPage, 1, 1, slot, 0) == SCHED_OK);
    if (leader == SCHED_INVALID_SEQ) return;
    CHECK(e->seqs[leader].state == SCHED_SEQ_DECODE);
    uint64_t decoding = 0;
    CHECK(sched_v7_cold_prefix_overlap(e.get(), prompt.data(), prompt.size(), &decoding) == SCHED_INVALID_SEQ);
    CHECK(decoding == (uint64_t{1} << leader));
    SchedPrefixMatch pm{};
    CHECK(sched_v7_seq_create(e.get(), prompt.data(), prompt.size(), 1, 0, 1, &follower, &pm) == SCHED_OK);
    CHECK(pm.matched_tokens == kPage && follower != leader);
}
#endif

#if KIMI_PARTIAL_TIP_CACHE
void publish_tip(SchedEngine* e, const std::vector<uint32_t>& tokens) {
    const auto sid = run_prefill_published(e, tokens);
    CHECK(sid != SCHED_INVALID_SEQ && sched_v7_seq_can_cache_tip(e, sid));
    CHECK(sched_v7_seq_release_with_tip(e, sid, nullptr) == SCHED_OK);
}

void test_root_private_after_eviction(uint32_t rank, bool device, bool batch) {
    auto e = make_engine(0, rank, 18, device, false, 16, 2);
    CHECK(e);
    if (!e) return;
    // Leave an unrelated KV-only leaf available to the global LRU.
    auto warm = run_prefill(e.get(), make_prompt(kPage, 220), 1);
    CHECK(warm != SCHED_INVALID_SEQ);
    if (warm == SCHED_INVALID_SEQ) return;
    release(e.get(), warm);
    sched_v7_prefix_cache_reclaim_kda_slots(e.get(), 1);
    CHECK(e->prefix_cache.nodes.size() == 1 &&
          e->prefix_cache.nodes.begin()->second->kda_ckpt_slot == SCHED_INVALID_SLOT);
    auto prompt = make_prompt(255, 201);
    publish_tip(e.get(), prompt);
    sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
    prompt.push_back(1);
    uint32_t sid = SCHED_INVALID_SEQ, slot = SCHED_INVALID_SLOT;
    SchedPrefixMatch pm{};
    CHECK(sched_v7_seq_create(e.get(), prompt.data(), prompt.size(), 1, 0, 1, &sid, &pm) == SCHED_OK);
    CHECK(pm.matched_tokens == 255);
    CHECK(run_prefill(e.get(), make_prompt(1, 202), 1) != SCHED_INVALID_SEQ);
    CHECK(e->kda_pool.free_list.empty());
    const auto epoch = e->current_epoch;
    if (batch) {
        CHECK(sched_v7_set_inplace_non_speculative(e.get(), 1) == SCHED_OK);
        BatchedStepDescriptor step{};
        CHECK(sched_v7_build_batch_active(e.get(), &sid, 1, nullptr, nullptr, nullptr, 1, 0.7f, &step, 0) == SCHED_OK);
        CHECK(step.num_rows == 1 && step.rows[0].seq_id == sid && step.rows[0].kda_in_slot == pm.kda_ckpt_slot);
        slot = step.rows[0].kda_out_slot;
    } else {
        CHECK(sched_v7_prepare_writable_kda_root(e.get(), sid, &slot, nullptr) == SCHED_OK);
        CHECK(e->current_epoch == epoch);
    }
    CHECK(slot == pm.kda_ckpt_slot && e->kda_pool.refcount[slot] == 1);
    CHECK(e->prefix_cache.nodes.size() == 1 && !e->prefix_cache.tips[0].length);
}

void test_decode_root_private_after_eviction(uint32_t rank, bool device, bool logged) {
    auto e = make_engine(0, rank, 18, device, false, 16, 2);
    CHECK(e);
    if (!e) return;
    auto prompt = make_prompt(15, 257);
    publish_tip(e.get(), prompt);
    sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
    prompt.push_back(1);
    uint32_t sid;
    SchedPrefixMatch pm{};
    const auto rc = sched_v7_seq_create(e.get(), prompt.data(), prompt.size(), 8, 0, 1, &sid, &pm);
    CHECK(rc == SCHED_OK && pm.matched_tokens == 15);
    if (rc != SCHED_OK) return;
    // Finish a mirror-only suffix. The scheduler still holds its shared input root.
    CHECK(sched_v7_c1_finalize_step(e.get(), sid, nullptr, 1, 1, 0, SCHED_INVALID_SLOT, nullptr) == SCHED_OK);
    CHECK(run_prefill(e.get(), make_prompt(1, 258), 1) != SCHED_INVALID_SEQ);
    e->cfg.tree_log_decode = logged;
    sched_v7_set_inplace_non_speculative(e.get(), 1);
    uint32_t widths[SCHED_MAX_SEQS]{};
    widths[sid] = logged ? 2 : 1;
    BatchedStepDescriptor batch{};
    CHECK(sched_v7_build_batch_active(e.get(), &sid, 1, widths, nullptr, nullptr, 1, 0.7f, &batch, 0) == SCHED_OK);
    CHECK(batch.num_seqs == 1 && batch.rows[0].kda_out_slot == pm.kda_ckpt_slot && e->private_root(pm.kda_ckpt_slot));
}

void test_shared_tip_fence(uint32_t rank, bool device, uint8_t* peer_vote) {
    auto e = make_engine(0, rank, 18, device, false, 16, 2);
    CHECK(e);
    if (!e) return;
    auto prompt = make_prompt(250, 231);
    publish_tip(e.get(), prompt);
    sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
    prompt.push_back(1);
    uint32_t ids[2]{};
    for (auto& sid : ids) {
        SchedPrefixMatch pm{};
        CHECK(sched_v7_seq_create(e.get(), prompt.data(), prompt.size(), 1, 0, 1, &sid, &pm) == SCHED_OK);
        CHECK(pm.matched_tokens == 250);
    }
    CHECK(sched_v7_set_inplace_non_speculative(e.get(), 1) == SCHED_OK);
    BatchedStepDescriptor batch{};
    auto build = [&](uint32_t sid) {
        return sched_v7_build_batch_active(e.get(), &sid, 1, nullptr, nullptr, nullptr, 1, 0.7f, &batch, 0);
    };
    CHECK(build(ids[0]) == SCHED_OK);
    SchedSeqCommitReq cm{};
    cm.seq_id = ids[0];
    cm.accepted_count = 1;
    cm.accepted_tokens[0] = prompt.back();
    cm.winning_kda_slot = batch.rows[0].kda_out_slot;
    CHECK(sched_v7_commit_batch(e.get(), &batch, &cm, 1, 0, 0) == SCHED_OK);
    SchedMemUsage usage{};
    sched_v7_get_mem_usage(e.get(), &usage);
    CHECK(!usage.kda_slots_retired_pending && !usage.kv_pages_retired_pending && !usage.seqs_retired_pending);
    if (peer_vote) {
        // Only rank zero still needs the fence. Peers must discard even a fully runnable first plan.
        if (rank) sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
        uint32_t widths[SCHED_MAX_SEQS]{};
        widths[ids[0]] = 1;  // Private decoder root can advance even before the fence.
        unsigned builds = 0, fences = 0;
        const auto st = kimi::sched::build_with_tip_fence(e.get(), batch, [&] {
            ++builds;
            return sched_v7_build_batch_active(e.get(), ids, 2, widths, nullptr, nullptr, 1, 0.7f, &batch, 0);
        }, [&](uint8_t local, uint8_t& agreed) {
            if (builds == 1) {
                if (!rank) *peer_vote = local;
                else CHECK(local != *peer_vote);
                agreed = local & *peer_vote;
            } else agreed = local;
            return true;
        }, [&] {
            ++fences;
            sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
            return SCHED_OK;
        });
        CHECK(st == SCHED_OK && builds == 2 && fences == 1 && batch.num_seqs == 2);
        return;
    }
    unsigned attempts = 0, votes = 0, fences = 0;
    const auto rc = kimi::sched::step_with_tip_retry(e.get(), [&] {
        ++attempts;
        const auto st = build(ids[1]);
        CHECK(st == (attempts == 1 ? SCHED_ERR_ADMISSION : SCHED_OK));
        return st == SCHED_OK ? KIMI_BATCH_OK : KIMI_BATCH_ERR_ADMISSION;
    }, [&](uint8_t local, uint8_t& agreed) {
        ++votes;
        CHECK(!local);
        agreed = local;
        return true;
    }, [&] {
        ++fences;
        sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
        return KIMI_BATCH_OK;
    });
    CHECK(rc == KIMI_BATCH_OK && attempts == 2 && votes == 1 && fences == 1);
    CHECK(batch.num_rows == 1 && batch.rows[0].kda_in_slot == batch.rows[0].kda_out_slot);
    // This rank has no remaining pending tip, but a peer requests a fence. A failed
    // fence vote must return to the caller without making a second reservation.
    attempts = 0;
    fences = 0;
    CHECK(kimi::sched::step_with_tip_retry(e.get(), [&] {
        ++attempts;
        return KIMI_BATCH_ERR_ADMISSION;
    }, [](uint8_t local, uint8_t& agreed) {
        CHECK(local == 1);
        agreed = 0;
        return true;
    }, [&] {
        ++fences;
        return KIMI_BATCH_ERR_CUDA;
    }) == KIMI_BATCH_ERR_CUDA);
    CHECK(attempts == 1 && fences == 1);
}

void test_reclaim_replica_tip_budget(uint32_t rank, bool device, uint32_t replicas) {
    auto e = make_engine(replicas, rank, 6, device, true);
    CHECK(e);
    if (!e) return;
    publish_tip(e.get(), make_prompt(13, 232));
    CHECK(is_repl(e->prefix_cache.tips[0].page));
    // The final head page needs the tip's replica after its fence.
    uint32_t held[kWorld];
    for (uint32_t r = 0; r < kWorld; ++r) held[r] = e->kv_pool.alloc_page_for_owner(r, true);
    const auto request = make_prompt((replicas - 1) * kPage + 1, 233);
    CHECK(check_budget(e.get(), request, 1) == SCHED_ERR_KV_CAP);
    sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
    CHECK(run_prefill(e.get(), request, 1) != SCHED_INVALID_SEQ);
    CHECK(!e->prefix_cache.tips[0].length);
    for (auto page : held) e->kv_pool.release_immediate(page);
}

void test_replica_tip_copy_donor(uint32_t rank, bool device) {
    auto e = make_engine(2, rank, kWorld, device, true);
    CHECK(e);
    if (!e) return;
    auto prompt = make_prompt(13, 255);
    publish_tip(e.get(), prompt);
    publish_tip(e.get(), make_prompt(21, 256));
    sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
    const auto src = e->prefix_cache.tips[0].page, donor = e->prefix_cache.tips[1].page;
    prompt.push_back(1);
    uint32_t sid;
    SchedPrefixMatch pm{};
    const auto st = sched_v7_seq_create(e.get(), prompt.data(), prompt.size(), 1, 0, 1, &sid, &pm);
    CHECK(st == SCHED_OK);
    if (st == SCHED_OK) {
        CHECK(pm.matched_tokens == 13 && e->seqs[sid].kv_pages[0] == donor);
        CHECK(e->prefix_cache.tips[0].page == src && !e->prefix_cache.tips[1].length);
    }
}

void test_evictable_tip_budget(uint32_t rank, bool device) {
    auto e = make_engine(0, rank, 6, device, true);
    CHECK(e);
    if (!e) return;
    publish_tip(e.get(), make_prompt(255, 221));
    auto prompt = make_prompt(6 * kPage, 222);
    CHECK(check_budget(e.get(), prompt, 1) == SCHED_ERR_KV_CAP);
    sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
    CHECK(run_prefill(e.get(), prompt, 1) != SCHED_INVALID_SEQ);
    CHECK(!e->prefix_cache.tips[0].length);
}
#endif

#if KIMI_PARTIAL_TIP_CACHE && KIMI_REPL_HEAD_DEMOTE
void test_owner_eviction_preserves_parent(uint32_t rank, bool device) {
    auto e = make_engine(0, rank, 6, device);
    CHECK(e);
    if (!e) return;
    publish_tip(e.get(), make_prompt(2 * kPage + 1, 203));
    const auto& tip = e->prefix_cache.tips[0];
    const auto parent = tip.parent;
    sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
    CHECK(tip.length && e->prefix_cache.nodes.at(parent)->pin_count == 1);
    CHECK(kimi::sched::evict_for_sharded_page(e.get(), 0));
    CHECK(!tip.length || e->prefix_cache.nodes.count(parent));
    if (tip.length && !e->prefix_cache.nodes.count(parent)) return;
    uint32_t page, slot;
    const auto rc = sched_v7_prefix_cache_prepare_restore(e.get(), 0, 1, &page, &slot);
    CHECK(rc == SCHED_OK);
    if (rc != SCHED_OK) return;
    CHECK(!tip.length && !e->prefix_cache.nodes.count(parent));
    sched_v7_prefix_cache_abort_restore(e.get(), 1, &page, slot);
}

void test_replicated_tip_owner_pressure(uint32_t rank, bool device) {
    auto e = make_engine(1, rank, 6, device);
    CHECK(e);
    if (!e) return;
    auto prompt = make_prompt(2050, 204);
    publish_tip(e.get(), {prompt.begin(), prompt.begin() + 255});
    sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
    const auto page = e->prefix_cache.tips[0].page;
    CHECK(is_repl(page));
    // A copy first shares its KDA slot. With that reader attached, transfer is forbidden.
    uint32_t reader = SCHED_INVALID_SEQ, sid = SCHED_INVALID_SEQ;
    SchedPrefixMatch pm{};
    CHECK(sched_v7_seq_create(e.get(), prompt.data(), 256, 1, 0, 1, &reader, &pm) == SCHED_OK);
    CHECK(pm.matched_tokens == 255 && !e->kv_pool.free_count_for_owner(0));
    CHECK(sched_v7_seq_create(e.get(), prompt.data(), prompt.size(), 1, 0, 1, &sid, &pm) == SCHED_ERR_ADMISSION);
    CHECK(pm.matched_tokens == 0 && e->fault == SCHED_OK);
    release(e.get(), reader);
    const auto occupied = e->kv_pool.alloc_page_for_owner(0, true);
    auto rc = sched_v7_seq_create(e.get(), prompt.data(), prompt.size(), 1, 0, 1, &sid, &pm);
    CHECK(rc == SCHED_OK && e->fault == SCHED_OK);
    if (rc == SCHED_OK) CHECK(pm.matched_tokens == 255 && e->seqs[sid].kv_pages[0] == page);
    e->kv_pool.release_immediate(occupied);
}

void test_tip_copy_uses_replica_leaf(uint32_t rank, bool device) {
    auto e = make_engine(2, rank, 12, device, true);
    CHECK(e);
    if (!e) return;
    auto incumbent = make_prompt(2049, 223);
    uint32_t sid, reader;
    auto leaf = run_prefill(e.get(), make_prompt(kPage, 224), 1);
    CHECK(leaf != SCHED_INVALID_SEQ);
    if (leaf == SCHED_INVALID_SEQ) return;
    release(e.get(), leaf);
    auto prompt = make_prompt(255, 225);
    publish_tip(e.get(), prompt);
    sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
    CHECK(sched_v7_seq_create(e.get(), incumbent.data(), incumbent.size(), 1, 0, 1, &sid, nullptr) == SCHED_OK);
    CHECK(e->kv_pool.repl_free.empty() && e->kv_pool.free_count_for_owner(0) == 1);
    prompt.push_back(1);
    SchedPrefixMatch pm{};
    const auto rc = sched_v7_seq_create(e.get(), prompt.data(), prompt.size(), 1, 0, 1, &reader, &pm);
    CHECK(rc == SCHED_OK);
    if (rc != SCHED_OK) return;
    CHECK(pm.matched_tokens == 255 && is_repl(e->seqs[reader].kv_pages[0]));
    CHECK(e->prefix_cache.nodes.empty() && e->prefix_cache.tips[0].length == 255);
    uint32_t slot, need;
    CHECK(sched_v7_c1_prepare_step(e.get(), sid, incumbent.size(), 1, 1, &slot, &need, 0) == SCHED_OK);
}

void test_page_seven_transfer_budget(uint32_t rank, bool device) {
    auto e = make_engine(8, rank, 6, device, true);
    CHECK(e);
    if (!e) return;
    auto prompt = make_prompt(2049, 226);
    publish_tip(e.get(), {prompt.begin(), prompt.begin() + 2047});
    sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
    const auto source = e->prefix_cache.tips[0].page;
    CHECK(is_repl(source));
    const auto occupied = e->kv_pool.alloc_page_for_owner(1, true);
    uint32_t sid, slot, need;
    SchedPrefixMatch pm{};
    const auto rc = sched_v7_seq_create(e.get(), prompt.data(), prompt.size(), 1, 0, 1, &sid, &pm);
    CHECK(rc == SCHED_OK);
    if (rc != SCHED_OK) return;
    CHECK(pm.matched_tokens == 2047 && e->seqs[sid].kv_pages.back() == source);
    CHECK(sched_v7_c1_prepare_step(e.get(), sid, prompt.size(), 1, 1, &slot, &need, 0) == SCHED_OK);
    CHECK(e->seqs[sid].kv_pages.back() % kWorld == 2);
    e->kv_pool.release_immediate(occupied);
}

void test_sharded_tip_supplies_owner(uint32_t rank, bool device, bool restore) {
    auto e = make_engine(0, rank, 18, device, true);
    CHECK(e);
    if (!e) return;
    CHECK(run_prefill(e.get(), make_prompt(kPage, 205), 1) != SCHED_INVALID_SEQ);
    publish_tip(e.get(), make_prompt(255, 206));
    publish_tip(e.get(), make_prompt(255, 210));
    const auto page = e->prefix_cache.tips[0].page;
    CHECK(page % kWorld == 0 && !e->kv_pool.free_count_for_owner(0));
    CHECK(!kimi::sched::evict_for_sharded_page(e.get(), 0));  // release still in flight
    sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
    if (restore) {
        uint32_t reserved, slot;
        const auto rc = sched_v7_prefix_cache_prepare_restore(e.get(), 0, 1, &reserved, &slot);
        CHECK(rc == SCHED_OK);
        if (rc != SCHED_OK) return;
        CHECK(reserved == page);
        sched_v7_prefix_cache_abort_restore(e.get(), 1, &reserved, slot);
    } else {
        uint32_t sid;
        const auto p = make_prompt(2049, 207);
        const auto rc = sched_v7_seq_create(e.get(), p.data(), p.size(), 1, 0, 1, &sid, nullptr);
        CHECK(rc == SCHED_OK);
        if (rc != SCHED_OK) return;
        CHECK(e->seqs[sid].kv_pages[0] == page);
    }
    CHECK(!e->prefix_cache.tips[0].length && e->prefix_cache.nodes.size() == 1);
}
#endif

#if KIMI_REPL_HEAD_DEMOTE
void test_refused_long_decode_burst(uint32_t rank, bool device) {
    auto e = make_engine(1, rank, kWorld, device);
    CHECK(e);
    if (!e) return;
    auto decoder = run_prefill(e.get(), make_prompt(1, 253), 16);
    auto prompt = make_prompt(9 * kPage, 254);
    uint32_t sid = SCHED_INVALID_SEQ;
    CHECK(decoder != SCHED_INVALID_SEQ);
    const auto rc = sched_v7_seq_create(e.get(), prompt.data(), prompt.size(), 1, 0, 1, &sid, nullptr);
    CHECK(rc == SCHED_OK);
    if (decoder == SCHED_INVALID_SEQ || rc != SCHED_OK) return;
    const auto held = e->kv_pool.alloc_page_for_owner(1, true);
    for (unsigned turn = 0; turn < 3; ++turn) {
        uint32_t budget = 0, cursor = 0;
#if KIMI_COALESCE_COLD_PREFIX
        kimi::sched::begin_slice(false, 1, budget, cursor);
#endif
        (void)cursor;
        CHECK(sched_v7_run_slices(budget, 1, [&] {
            uint32_t slot, need;
            return int32_t(sched_v7_c1_prepare_step(e.get(), sid, kPage + 1, 1, 1, &slot, &need, 0));
        }, [&] { return grow(e.get(), decoder, 1, turn) ? KIMI_BATCH_OK : KIMI_BATCH_ERR_STATE; }) == KIMI_BATCH_OK);
        CHECK(e->seqs[decoder].committed_pos == turn + 2 && !e->seqs[sid].prefill_done);
    }
    e->kv_pool.release_immediate(held);
}

void test_strict_head_budget(uint32_t rank, bool device) {
    auto e = make_engine(0, rank, 18, device, true);
    CHECK(e);
    if (!e) return;
    auto incumbent = make_prompt(2049, 208);
    auto peer = make_prompt(2049, 209);
    uint32_t sid = SCHED_INVALID_SEQ, other = SCHED_INVALID_SEQ;
    CHECK(sched_v7_seq_create(e.get(), incumbent.data(), incumbent.size(), 1, 0, 1, &sid, nullptr) == SCHED_OK);
    CHECK(sched_v7_seq_create(e.get(), peer.data(), peer.size(), 1, 0, 1, &other, nullptr) == SCHED_ERR_KV_CAP);
    // Owners 0 and 1 still owe head pages. Reserving seven blocks starting at 7 takes two on owner 1.
    uint32_t pages[7], restore_slot;
    CHECK(sched_v7_prefix_cache_prepare_restore(e.get(), 7, 14, pages, &restore_slot) == SCHED_ERR_ADMISSION);
    const auto rc = sched_v7_prefix_cache_prepare_restore(e.get(), 8, 15, pages, &restore_slot);
    CHECK(rc == SCHED_OK);
    if (rc == SCHED_OK) sched_v7_prefix_cache_abort_restore(e.get(), 7, pages, restore_slot);
    uint32_t slot, need;
    CHECK(sched_v7_c1_prepare_step(e.get(), sid, incumbent.size(), 1, 1, &slot, &need, 0) == SCHED_OK);
    release(e.get(), sid);
    CHECK(check_budget(e.get(), peer, 1) == SCHED_OK);
    // A real aligned checkpoint shares the eight strict pages between the two requests.
    auto cached = run_prefill(e.get(), {incumbent.begin(), incumbent.end() - 1}, 1);
    CHECK(cached != SCHED_INVALID_SEQ);
    if (cached == SCHED_INVALID_SEQ) return;
    release(e.get(), cached);
    SchedPrefixMatch pm{};
    for (auto* id : {&sid, &other}) {
        CHECK(sched_v7_seq_create(e.get(), incumbent.data(), incumbent.size(), 1, 0, 1, id, &pm) == SCHED_OK);
        CHECK(pm.matched_tokens == 8 * kPage);
    }
}

// Two staged slices cross page boundaries at logical pages 8 and 2 (both prefer owner 2).
void test_staged_decode_reserves_strict_owner(uint32_t rank, bool device) {
    auto e = make_engine(0, rank, 18, device);
    CHECK(e);
    if (!e) return;
    uint32_t ids[] = {run_prefill(e.get(), make_prompt(8 * kPage, 271)),
                      run_prefill(e.get(), make_prompt(2 * kPage, 272))};
    CHECK(ids[0] < ids[1] && ids[1] != SCHED_INVALID_SEQ);
    if (ids[1] == SCHED_INVALID_SEQ || ids[0] == SCHED_INVALID_SEQ) return;
    // Exercise the scheduler placement flag directly. Normal long-prompt prefill
    // has already populated the head by the time the sequence starts decoding.
    e->seqs[ids[1]].sharded_heads = true;
    for (uint32_t r = 0; r < kWorld; ++r)
        while (e->kv_pool.free_count_for_owner(r) > unsigned(r == 2 || r == 3))
            e->kv_pool.alloc_page_for_owner(r, true);
    uint32_t widths[SCHED_MAX_SEQS]{};
    widths[ids[0]] = widths[ids[1]] = 2;
    BatchedStepDescriptor batch{};
    for (bool accept : {false, true}) {
        CHECK(sched_v7_build_batch_active(e.get(), ids, 2, widths, nullptr, nullptr, 1, 0.7f, &batch, 0) == SCHED_OK);
        CHECK(batch.num_seqs == 2 && e->kv_pool.free_count() == 0);
        if (batch.num_seqs != 2) return;
        SchedSeqCommitReq commits[2]{};
        for (unsigned i = 0; i < 2; ++i) {
            const auto& slice = batch.seqs[i];
            auto& cm = commits[slice.seq_id == ids[0] ? 0 : 1];  // flexible slice commits first
            cm.seq_id = slice.seq_id;
            cm.accepted_count = unsigned(accept);
            cm.accepted_rows[0] = slice.row_start;
            cm.winning_kda_slot = accept ? batch.rows[slice.row_start].kda_out_slot : SCHED_INVALID_SLOT;
        }
        CHECK(sched_v7_commit_batch(e.get(), &batch, commits, 2, 0, 0) == SCHED_OK);
        CHECK(e->kv_pool.free_count() == (accept ? 0u : 2u));
    }
    CHECK(e->seqs[ids[0]].kv_pages.back() % kWorld == 3 && e->seqs[ids[1]].kv_pages.back() % kWorld == 2);
}

void test_last_strict_head_before_tail(uint32_t rank, bool device) {
    auto e = make_engine(0, rank, 30, device, true);
    CHECK(e);
    if (!e) return;
    uint32_t ids[2];
    for (uint32_t i = 0; i < 2; ++i) {
        auto prompt = make_prompt(3073, 227 + i);
        const auto rc = sched_v7_seq_create(e.get(), prompt.data(), prompt.size(), 1, 0, 1, &ids[i], nullptr);
        CHECK(rc == SCHED_OK);
        if (rc != SCHED_OK) return;
    }
    for (auto sid : ids) {
        uint32_t slot, need;
        CHECK(sched_v7_c1_prepare_step(e.get(), sid, 3073, 1, 1, &slot, &need, 0) == SCHED_OK);
    }
    CHECK(e->seqs[ids[0]].kv_pages.back() % kWorld == 0 && e->seqs[ids[1]].kv_pages.back() % kWorld == 1);
}

void test_short_peer_head_budget(uint32_t rank, bool device) {
    for (uint32_t replicas : {0u, 1u}) {
        auto e = make_engine(replicas, rank, 12, device, true);
        CHECK(e);
        if (!e) return;
        auto incumbent = make_prompt(2049, 211);
        uint32_t sid = SCHED_INVALID_SEQ, other = SCHED_INVALID_SEQ;
        CHECK(sched_v7_seq_create(e.get(), incumbent.data(), incumbent.size(), 1, 0, 1, &sid, nullptr) == SCHED_OK);
        const uint32_t token = 1;
        CHECK(sched_v7_seq_create(e.get(), &token, 1, 1, 0, 1, &other, nullptr) ==
              (replicas ? SCHED_OK : SCHED_ERR_KV_CAP));
        uint32_t slot, need;
        CHECK(sched_v7_c1_prepare_step(e.get(), sid, incumbent.size(), 1, 1, &slot, &need, 0) == SCHED_OK);
    }
}
#endif

void test_disk_restore_partial_submission() {
    using kimi::sched::DiskRestore;
    for (bool fence_ok : {true, false}) {
        // Rank 2 queued MLA before DSA submission failed. Every rank votes before fallback.
        uint8_t votes[6]{};
        auto run = [&](uint32_t r, auto vote, auto abort) {
            return kimi::sched::finish_disk_restore(r != 2, [&] { return r != 2 || fence_ok; }, vote, abort);
        };
        for (uint32_t r = 0; r < 6; ++r)
            run(r, [&](uint8_t local, uint8_t&) { votes[r] = local; return true; }, [] {});
        for (uint32_t r = 0; r < 6; ++r) {
            bool writing = r == 2, recycled = false;
            const auto outcome = kimi::sched::finish_disk_restore(r != 2, [&] {
                if (fence_ok) writing = false;
                return !writing;
            }, [&](uint8_t local, uint8_t& agreed) {
                CHECK(local == votes[r]);
                for (auto v : votes) agreed &= v;
                return true;
            }, [&] { CHECK(!writing); recycled = true; });
            CHECK(outcome == (fence_ok ? DiskRestore::miss : DiskRestore::cuda_error));
            CHECK(recycled == fence_ok);
        }
    }
}

// Independent oracle: bypass the cap for acquire and open each subsequent page through
// the production C=1 prefill/decode path. Publish at each completed page boundary.
SchedStatus allocate_request(SchedEngine* e, const std::vector<uint32_t>& prompt, uint32_t outputs) {
    e->cfg.admission_context = 0;
    uint32_t sid, slot, need;
    auto st = sched_v7_seq_create(e, prompt.data(), prompt.size(), outputs, 0, 1, &sid, nullptr);
    if (st != SCHED_OK) return st;
    const uint32_t last = uint32_t(prompt.size()) + outputs - 1;
    const auto decode = make_prompt(kPage, 910);
    for (uint32_t pos = e->seqs[sid].prefill_done; pos < last;) {
        const bool prefill = pos < prompt.size();
        const uint32_t end = std::min(prefill ? uint32_t(prompt.size()) : last, (pos / kPage + 1) * kPage);
        st = sched_v7_c1_prepare_step(e, sid, end, prefill, 1, &slot, &need, 0);
        if (st != SCHED_OK) return st;
        st = sched_v7_c1_finalize_step(e, sid, prefill ? nullptr : decode.data(), end - pos, prefill,
                                       end % kPage == 0, slot, 0);
        if (st != SCHED_OK) return st;
        pos = end;
    }
    return SCHED_OK;
}

void hold_free_shards(SchedEngine* e, uint32_t leave) {
    for (uint32_t r = 0; r < kWorld; ++r)
        while (e->kv_pool.free_count_for_owner(r) && e->kv_pool.free_count() - e->kv_pool.repl_free.size() > leave)
            e->kv_pool.alloc_page_for_owner(r, true);
}

void test_replica_exposed_after_last_head() {
    auto e = make_engine(8, 0, kWorld, false, true, 16);
    CHECK(e);
    if (!e) return;
    auto prompt = make_prompt(7 * kPage, 301);
    e->repl_head_evict = false;
    for (auto p : {prompt, make_prompt(2 * kPage, 302)}) {
        auto sid = run_prefill(e.get(), p, 1);
        CHECK(sid != SCHED_INVALID_SEQ);
        if (sid == SCHED_INVALID_SEQ) return;
        release(e.get(), sid);
    }
    e->repl_head_evict = true;
    hold_free_shards(e.get(), 1);
    prompt.push_back(1);
    CHECK(sched_v7_prefix_cache_probe_blocks(e.get(), prompt.data(), prompt.size()) == 7);
    CHECK(check_budget(e.get(), prompt, 513) == SCHED_ERR_KV_CAP);
    CHECK(allocate_request(e.get(), prompt, 513) == SCHED_ERR_ADMISSION);
    CHECK(e->seqs[0].committed_pos == 9 * kPage && e->seqs[0].kv_pages.size() == 9);
}

#if KIMI_PARTIAL_TIP_CACHE
void test_evicted_tip_unpins_replayed_leaf() {
    auto e = make_engine(4, 0, kWorld, false, true, 16);
    CHECK(e);
    if (!e) return;
    auto prompt = make_prompt(3 * kPage + 1, 303);
    auto sid = run_prefill(e.get(), {prompt.begin(), prompt.begin() + kPage}, 1);
    CHECK(sid != SCHED_INVALID_SEQ);
    if (sid == SCHED_INVALID_SEQ) return;
    release(e.get(), sid);
    publish_tip(e.get(), prompt);
    sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
    hold_free_shards(e.get(), 0);
    prompt.pop_back();
    CHECK(sched_v7_prefix_cache_probe_blocks(e.get(), prompt.data(), prompt.size()) == 1);
    const auto& tip = e->prefix_cache.tips[0];
    const auto& parent = *e->prefix_cache.nodes.at(tip.parent);
    const auto tip_page = tip.page, parent_page = parent.kv_phys_page;
    CHECK(e->kv_pool.free_count() == 0 && parent.pin_count == 1);
    CHECK(check_budget(e.get(), prompt, 1) == SCHED_OK);
    CHECK(allocate_request(e.get(), prompt, 1) == SCHED_OK);
    const auto& pages = e->seqs[0].kv_pages;
    CHECK(!tip.length && pages.size() == 3 && pages[1] == tip_page && pages[2] == parent_page);
}
#endif

void test_random_capacity() {
    std::mt19937 rng(0xa151);
    auto draw = [&](uint32_t limit) { return uint32_t(rng() % limit); };
    uint32_t accepted = 0;
    for (uint32_t trial = 0; trial < 3000; ++trial) {
        const uint32_t replicas = draw(9), rank = draw(kWorld), shards = 24 + draw(7);
        auto e = make_engine(replicas, rank, shards, false, true, 24);
        CHECK(e);
        if (!e) return;
        e->cfg.admission_context = 0;
        auto base = make_prompt(10 * kPage, 304);
        for (uint32_t i = 0, n = 1 + draw(4); i < n; ++i) {
            uint32_t blocks = 1 + draw(8);
            auto warm = make_prompt(blocks * kPage, 310 + i);
            std::copy_n(base.begin(), draw(blocks + 1) * kPage, warm.begin());
#if KIMI_PARTIAL_TIP_CACHE
            if (blocks < 8 && draw(3) == 0) {
                warm.push_back(base[warm.size()]);
                auto sid = run_prefill_published(e.get(), warm);
                CHECK(sid != SCHED_INVALID_SEQ);
                if (sid == SCHED_INVALID_SEQ) return;
                CHECK(sched_v7_seq_release_with_tip(e.get(), sid, nullptr) == SCHED_OK);
            } else
#endif
            {
                auto sid = run_prefill(e.get(), warm, 1);
                CHECK(sid != SCHED_INVALID_SEQ);
                if (sid == SCHED_INVALID_SEQ) return;
                // Sometimes keep a finished prefill attached, with no outstanding page growth.
                if (i + 1 != n || draw(4)) release(e.get(), sid);
            }
            if (i + 1 != n || draw(4)) sched_v7_reclaim_retired_slots(e.get(), e->current_epoch);
        }
        // Vary both the preferred owner and spill buckets left for the request.
        for (uint32_t r = 0; r < kWorld; ++r) {
            const auto leave = draw(1 + std::min(2u, e->kv_pool.free_count_for_owner(r)));
            while (e->kv_pool.free_count_for_owner(r) > leave) e->kv_pool.alloc_page_for_owner(r, true);
        }
        const uint32_t blocks = draw(10);
        base.resize(blocks * kPage + (draw(4) ? 1 + draw(kPage) : kPage));
        const uint32_t outputs = draw(4) ? 1 + draw(4 * kPage) : 1;
        // The lifetime quote covers every possible output. Make the decode suffix
        // unambiguous: no generated continuation can republish a different cached path.
        if (outputs > 1) base.back() = 0;  // outside the cached token range
        e->repl_head_evict = draw(5) != 0;
        e->cfg.admission_context = e->cfg.max_seq_pages * kPage;
        const auto before = snapshot(e.get());
        const auto quote = check_budget(e.get(), base, outputs);
        CHECK(snapshot(e.get()) == before);
        const auto actual = allocate_request(e.get(), base, outputs);
        if ((actual != SCHED_OK && actual != SCHED_ERR_ADMISSION) ||
            quote != (actual == SCHED_OK ? SCHED_OK : SCHED_ERR_KV_CAP)) {
            std::fprintf(stderr, "capacity mismatch on trial %u, prompt %zu, outputs %u, quote %d, allocation status %d\n",
                         trial, base.size(), outputs, int(quote), int(actual));
            CHECK(false);
            return;
        }
        accepted += actual == SCHED_OK;
    }
    CHECK(accepted && accepted < 3000);
    std::printf("  ordered capacity quote matched allocation in 3000 cases (%u admitted, %u refused)\n",
                accepted, 3000 - accepted);
}

static void test_prefix_page_count() {
    CHECK(sched_prefix_page_count(nullptr, 0, 8192) == 0);
    for (unsigned rank = 0; rank < 6; ++rank) {
        uint32_t pages[8];
        for (unsigned i = 0; i < 8; ++i) pages[i] = 6 * i + rank;
        for (unsigned prefix : {0u, 1u, 8191u, 8192u, 8193u, 12288u}) {
            unsigned count = sched_prefix_page_count(pages, 8, prefix);
            unsigned expected = 0;
            for (auto page : pages) expected += page * 256 < prefix;
            CHECK(count == expected);
            if (prefix == 8192 && count == expected)
                CHECK((count - 1) * 256 + std::min(256u, prefix - pages[count - 1] * 256) ==
                      (rank < 2 ? 1536u : 1280u));
        }
    }
}

int run_admission_tests(bool device) {
    test_prefix_page_count();
    test_disk_restore_partial_submission();
    if (!device) {
        test_replica_exposed_after_last_head();
#if KIMI_PARTIAL_TIP_CACHE
        test_evicted_tip_unpins_replayed_leaf();
#endif
        test_random_capacity();
    }
#if KIMI_PARTIAL_TIP_CACHE
    uint8_t peer_vote = 0;
#endif
    for (uint32_t r = 0; r < kWorld; ++r) {
#if KIMI_COALESCE_COLD_PREFIX
        test_decode_releases_follower(r, device);
#endif
#if KIMI_PARTIAL_TIP_CACHE
        test_root_private_after_eviction(r, device, false);
        test_root_private_after_eviction(r, device, true);
        test_decode_root_private_after_eviction(r, device, false);
        test_decode_root_private_after_eviction(r, device, true);
        test_shared_tip_fence(r, device, nullptr);
        test_shared_tip_fence(r, device, &peer_vote);
        test_reclaim_replica_tip_budget(r, device, 1);
        test_reclaim_replica_tip_budget(r, device, 2);
        test_replica_tip_copy_donor(r, device);
        test_evictable_tip_budget(r, device);
#endif
#if KIMI_PARTIAL_TIP_CACHE && KIMI_REPL_HEAD_DEMOTE
        test_owner_eviction_preserves_parent(r, device);
        test_replicated_tip_owner_pressure(r, device);
        test_tip_copy_uses_replica_leaf(r, device);
        test_page_seven_transfer_budget(r, device);
        test_sharded_tip_supplies_owner(r, device, false);
        test_sharded_tip_supplies_owner(r, device, true);
#endif
#if KIMI_REPL_HEAD_DEMOTE
        test_refused_long_decode_burst(r, device);
        test_strict_head_budget(r, device);
        test_short_peer_head_budget(r, device);
        test_last_strict_head_before_tail(r, device);
        test_staged_decode_reserves_strict_owner(r, device);
#endif
        test_republished_page_budget(r, device);
        test_shared_page_budget(r, device);
        test_known_pin_union(r, device);
        test_matching_leaf_after_free_replica(r, device);
        test_leaf_budget(r, device);
        test_context_budget(r, device);
        test_unknown_pin(r, device);
        test_restore_keeps_ram_ancestor(r, device);
        test_restore_then_refuse(r, device);
        test_replica_fallback_budget(r, device);
        test_reclaim_replica_chain(r, device, 1);
        test_reclaim_replica_chain(r, device, 2);
    }
    time_budget(1, 256, device);
    time_budget(4, 100 * 1024, device);
    time_budget(16, 128 * 1024, device);
    if (g_failures) return 1;
    std::puts("KV admission tests passed");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--kv-admission") == 0) return run_admission_tests(false);
    if (argc == 2 && std::strcmp(argv[1], "--kv-admission-gpu") == 0) return run_admission_tests(true);
    if (argc != 1) return 2;
    CHECK(sched_v7_decision_policy_version(0u) == SCHED_V7_DECISION_POLICY_VERSION);
    CHECK(sched_v7_decision_policy_version(1u) ==
          SCHED_V7_DECISION_POLICY_VERSION + SCHED_V7_POLICY_BIT_KV_ADMISSION_CAP + 2u);
    test_detached_checkpoint_pending();
    test_copy_stop_commit();
    test_copy_handoff_refusal();
    test_copy_handoff_ticket();
    test_decode_step_control_messages();
    test_short_requests_window();
    test_shared_entry_kept();
#if KIMI_REPL_HEAD_DEMOTE
    test_shared_demotion();
    test_demotion_owner_retry();
    test_owner_shortage();
    test_overlapping_release_epochs();
    test_noncanonical_hit(0);
    test_noncanonical_hit(1);
    test_mixed_branch_eviction(false);
    test_mixed_branch_eviction(true);
#else
    test_long_entry_not_evicted();
    test_lru_exposes_replica();
#endif
    test_long_prompt_sharded_heads();
    test_benchmark_rounds();
    test_short_hit_then_grows();
    test_rank_determinism();
    test_heap_matches_reference();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_repl_head_sched_host: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_repl_head_sched_host: all tests passed\n");
    return 0;
}
