// Host tests for the C=1 prefill chunk plan (prefill_plan.h): unchanged from a page-aligned start, every chunk but a
// prompt's last ends on a page boundary, and every completed 256-token block is registered after an unaligned restart.
// The one-pass plan (sched_v7_c1_prefill_pass) registers the same page boundaries in fewer passes, takes one pass for
// a follow-up whose suffix fits in one chunk, and keeps a cold prompt's chunks up to its last pass.
#include "prefill_plan.h"
#if KIMI_PREFILL_SUPERCHUNK
#include "../comm_v5/prefill_reservation.h"
#include <array>
#endif
#include "../src/packed_prefill.h"
#if KIMI_PACKED_PREFILL
#include "packed_roots.h"
#endif
#include "../src/short_suffix.h"

#include <algorithm>
#include <cstdio>
#include <vector>

static int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            g_failures++;                                                          \
        }                                                                          \
    } while (0)

static const uint32_t kPage = SCHED_V7_PLAN_PAGE_TOKENS;

// The plan before unaligned starts were cut at a page boundary (engine_api.cu at the parent revision).
static uint32_t original_chunk(uint32_t pos, uint32_t n_prompt, uint32_t limit, uint32_t max_chunk, bool replicated) {
    uint32_t chunk = 0u;
    if (replicated) {
        const uint32_t rem = limit - pos;
        chunk = rem;
        if (rem >= kPage) {
            const uint32_t cap = rem < max_chunk ? rem : max_chunk;
            const uint32_t aligned_end = (pos + cap) & ~(kPage - 1u);
            if (aligned_end > pos) {
                chunk = aligned_end - pos;
            } else {
                const uint32_t to_blk = kPage - (pos & (kPage - 1u));
                chunk = rem < to_blk ? rem : to_blk;
            }
        }
    } else {
        const uint32_t rem = n_prompt - pos;
        chunk = rem < max_chunk ? rem : max_chunk;
        if (rem >= kPage) {
            const uint32_t to_blk = kPage - (pos & (kPage - 1u));
            if (to_blk < kPage) {
                chunk = rem < to_blk ? rem : to_blk;
            } else {
                chunk = (chunk / kPage) * kPage;
                if (chunk == 0u) chunk = rem < kPage ? rem : kPage;
            }
        }
    }
    const uint32_t end_aligned = n_prompt & ~(kPage - 1u);
    const uint32_t min_pages = KIMI_PREFILL_NEAR_TAIL_CKPT ? 2u : 128u;
    if (n_prompt / kPage >= min_pages && pos < end_aligned - kPage && pos + chunk >= end_aligned) {
        chunk = (end_aligned - kPage) - pos;
    }
    return chunk;
}

struct Config {
    bool sharded;
    uint32_t kv_cap;     // end of the replicated range under sharded KV
    uint32_t max_chunk;  // replicated-path bound
    uint32_t sh_max;     // sharded-path bound
};

// Chunk ends of a C=1 run as the engine's loop plans it (path choice included). `origin` is the position the run
// started at (0 for a fresh prompt).
template <class Plan>
static std::vector<uint32_t> run_ends(const Config& cfg, uint32_t origin, uint32_t start, uint32_t n_prompt, Plan plan) {
    std::vector<uint32_t> ends;
    const uint32_t ctx_limit = cfg.sharded ? (n_prompt < cfg.kv_cap ? n_prompt : cfg.kv_cap) : n_prompt;
    for (uint32_t pos = start; pos < n_prompt;) {
        const bool replicated = !cfg.sharded || (origin == 0u && pos < ctx_limit) || n_prompt <= 2048u;
        const uint32_t chunk = replicated ? plan(pos, n_prompt, ctx_limit, cfg.max_chunk, true)
                                          : plan(pos, n_prompt, n_prompt, cfg.sh_max, false);
        if (chunk == 0u || ends.size() > 100000u) {
            CHECK(false);
            break;
        }
        pos += chunk;
        ends.push_back(pos);
    }
    return ends;
}

static uint32_t new_plan(uint32_t pos, uint32_t n, uint32_t limit, uint32_t max_chunk, bool replicated) {
    return sched_v7_c1_prefill_chunk(pos, n, limit, max_chunk, replicated);
}

// Every chunk but the last ends on a page boundary, and some chunk ends on the prompt's last page boundary when the
// run crosses it (the blocks before it are then registered).
static bool registers_every_block(const std::vector<uint32_t>& ends, uint32_t start, uint32_t n_prompt) {
    for (size_t i = 0; i + 1 < ends.size(); i++) {
        if (ends[i] % kPage != 0u) return false;
    }
    const uint32_t last_boundary = n_prompt & ~(kPage - 1u);
    if (last_boundary <= start) return true;
    for (uint32_t e : ends) {
        if (e == last_boundary) return true;
    }
    return false;
}

static const Config kConfigs[] = {
    {true, 2048u, 4096u, 4096u},   // smaller replicated head
    {true, 4096u, 4096u, 256u},    // sharded without prefill_v7
    {false, 0u, 4096u, 4096u},     // replicated KV
    {true, 2048u, 2048u, 4096u},
    {true, 4096u, 4096u, 4096u},
    {true, 4096u, 1536u, 1536u},
};

static void test_aligned_starts_unchanged() {
    for (const Config& cfg : kConfigs) {
        for (uint32_t n = 1u; n <= 70000u; n += (n < 5000u ? 1u : 97u)) {
            for (uint32_t start = 0u; start < n; start += (start < 8192u ? kPage : 7u * kPage)) {
                const std::vector<uint32_t> a = run_ends(cfg, start, start, n, new_plan);
                const std::vector<uint32_t> b = run_ends(cfg, start, start, n, original_chunk);
                CHECK(a == b);
                CHECK(registers_every_block(a, start, n));
            }
        }
    }
}

static void test_unaligned_restarts_register_every_block() {
    for (const Config& cfg : kConfigs) {
        for (uint32_t n = 300u; n <= 40000u; n += 131u) {
            for (uint32_t start = 1u; start < n; start += 61u) {
                if (start % kPage == 0u) continue;
                // A run entering C=1 mid-prefill has origin == start.
                const std::vector<uint32_t> ends = run_ends(cfg, start, start, n, new_plan);
                CHECK(registers_every_block(ends, start, n));
                CHECK(ends.back() == n);
            }
        }
    }
}

static void test_review_example() {
    // 4,353 tokens, restarted at 4,112 after a generic batch step advanced it from 4,096.
    const Config cfg = kConfigs[0];
    const std::vector<uint32_t> ends = run_ends(cfg, 4112u, 4112u, 4353u, new_plan);
    CHECK((ends == std::vector<uint32_t>{4352u, 4353u}));
    const std::vector<uint32_t> old_ends = run_ends(cfg, 4112u, 4112u, 4353u, original_chunk);
    CHECK((old_ends == std::vector<uint32_t>{4353u}));
    CHECK(!registers_every_block(old_ends, 4112u, 4353u));
}

// A C=1 run planned in passes (sched_v7_c1_prefill_pass), as the engine's loop takes them.
struct PassRun {
    std::vector<uint32_t> ends;   // pass ends
    std::vector<uint32_t> ckpts;  // page boundaries registered: interior checkpoints and page-aligned pass ends
    bool within_bounds = true;    // every pass <= its path's chunk bound, every interior checkpoint inside its pass
};

// Merge limits that never refuse (the plan alone), and the engine's on a 256K two-stage workspace.
static const SchedV7C1MergeLimits kAnyMerge = {0u, 0u, 0xFFFFFFFFu};
static const SchedV7C1MergeLimits kEngineLimits = {2048u, 16384u, 262144u};

static PassRun run_passes(const Config& cfg, uint32_t origin, uint32_t start, uint32_t n_prompt, bool one_pass,
                          const SchedV7C1MergeLimits* lim = &kAnyMerge) {
    PassRun run;
    const uint32_t ctx_limit = cfg.sharded ? (n_prompt < cfg.kv_cap ? n_prompt : cfg.kv_cap) : n_prompt;
    for (uint32_t pos = start; pos < n_prompt;) {
        const bool replicated = !cfg.sharded || (origin == 0u && pos < ctx_limit) || n_prompt <= 2048u;
        const SchedV7C1PrefillPass p = replicated
            ? sched_v7_c1_prefill_pass(pos, n_prompt, ctx_limit, cfg.max_chunk, true, one_pass ? lim : nullptr)
            : sched_v7_c1_prefill_pass(pos, n_prompt, n_prompt, cfg.sh_max, false, one_pass ? lim : nullptr);
        if (p.len == 0u || p.chunk == 0u || run.ends.size() > 100000u ||
            (p.n_ckpt == 0u && p.len != p.chunk) || (p.n_ckpt > 0u && p.chunk != p.ckpt[0] - pos)) {
            CHECK(false);
            break;
        }
        const uint32_t bound = replicated ? cfg.max_chunk : cfg.sh_max;
        if (p.len > bound && p.n_ckpt > 0u) run.within_bounds = false;
        for (uint32_t i = 0u; i < p.n_ckpt; i++) {
            if (p.ckpt[i] <= pos || p.ckpt[i] >= pos + p.len || (i > 0u && p.ckpt[i] <= p.ckpt[i - 1u])) {
                run.within_bounds = false;
            }
            run.ckpts.push_back(p.ckpt[i]);
        }
        pos += p.len;
        run.ends.push_back(pos);
        if (pos % kPage == 0u) run.ckpts.push_back(pos);
    }
    return run;
}

static std::vector<uint32_t> aligned_only(const std::vector<uint32_t>& ends) {
    std::vector<uint32_t> out;
    for (uint32_t e : ends) {
        if (e % kPage == 0u) out.push_back(e);
    }
    return out;
}

// Without the one-pass switch every pass is today's chunk; with it the registered page boundaries (and so the KDA
// checkpoints used) are exactly today's, every run ends at the prompt end, and the number of passes never grows.
static void test_one_pass_keeps_checkpoints() {
    for (const Config& cfg : kConfigs) {
        for (uint32_t n = 1u; n <= 70000u; n += (n < 5000u ? 1u : 97u)) {
            for (uint32_t start = 0u; start < n; start += (start < 8192u ? 61u : 7u * kPage + 13u)) {
                const std::vector<uint32_t> chunks = run_ends(cfg, start, start, n, new_plan);
                const PassRun off = run_passes(cfg, start, start, n, false);
                CHECK(off.ends == chunks);
                CHECK(off.ckpts == aligned_only(chunks));
                const PassRun on = run_passes(cfg, start, start, n, true);
                CHECK(on.within_bounds);
                CHECK(on.ckpts == aligned_only(chunks));
                CHECK(!on.ends.empty() && on.ends.back() == n);
                CHECK(on.ends.size() <= chunks.size());
            }
        }
    }
}

// A follow-up turn (page-aligned prefix hit on the sharded path) whose suffix fits in one chunk takes one pass.
static void test_one_pass_follow_ups() {
    const Config cfg = kConfigs[0];
    for (uint32_t hit = 4096u; hit <= 160000u; hit += 37u * kPage) {
        for (uint32_t fresh = 1u; fresh <= cfg.sh_max; fresh += 7u) {
            const PassRun on = run_passes(cfg, hit, hit, hit + fresh, true);
            CHECK(on.ends.size() == 1u);
        }
    }
    // 100K-token history plus a 1,500-token tool result: chunks [1024, 256, 220] become one pass.
    const uint32_t hit = 98304u, n = hit + 1500u;
    CHECK((run_ends(cfg, hit, hit, n, new_plan) == std::vector<uint32_t>{hit + 1024u, hit + 1280u, n}));
    const SchedV7C1PrefillPass p = sched_v7_c1_prefill_pass(hit, n, n, cfg.sh_max, false, &kEngineLimits);
    CHECK(p.len == 1500u && p.n_ckpt == 2u && p.ckpt[0] == hit + 1024u && p.ckpt[1] == hit + 1280u);
}

// A cold prompt keeps its early chunks. A bounded merge can end on the final full page.
static void test_one_pass_cold_prompts() {
    for (const Config& cfg : kConfigs) {
        for (uint32_t n = 1u; n <= 160000u; n += (n < 9000u ? 3u : 1009u)) {
            const std::vector<uint32_t> chunks = run_ends(cfg, 0u, 0u, n, new_plan);
            const PassRun on = run_passes(cfg, 0u, 0u, n, true);
            CHECK(on.ends.size() >= 1u && on.ends.size() <= chunks.size());
            size_t unchanged = on.ends.size() - 1u;
            // A bounded merge can also consume the two chunks immediately before an unaligned tail.
            if (KIMI_PREFILL_NEAR_TAIL_CKPT && unchanged && on.ends[unchanged - 1u] != chunks[unchanged - 1u]) {
                CHECK(on.ends[unchanged - 1u] == (n / kPage) * kPage && n % kPage != 0u);
                --unchanged;
            }
            for (size_t i = 0; i < unchanged; i++) CHECK(on.ends[i] == chunks[i]);
        }
    }
    // 33,000 tokens: [2048, 4096 x 7, 1792, 256 (near-tail), 232]. From 30,720 the rest (2,280) fits in one chunk,
    // so the last three chunks become one pass with interior checkpoints at 32,512 and 32,768.
    const Config cfg = kConfigs[0];
    const std::vector<uint32_t> chunks = run_ends(cfg, 0u, 0u, 33000u, new_plan);
    const PassRun on = run_passes(cfg, 0u, 0u, 33000u, true);
    CHECK(chunks.size() == 11u && on.ends.size() == 9u);
    CHECK(chunks[7] == 30720u && chunks[8] == 32512u && chunks[9] == 32768u);
    CHECK(on.ends[7] == 30720u && on.ends[8] == 33000u);
}

// The engine's limits keep every merged pass on one attention path: no merge from below 2,048 tokens, across the
// one-/two-stage split at 16,384, or past the 256K full-prefix range; checkpoints stay those of the chunk plan.
static void test_one_pass_limits() {
    const Config cfg = kConfigs[0];
    for (uint32_t hit = 256u; hit <= 300000u; hit += (hit < 20000u ? 256u : 29u * kPage)) {
        for (uint32_t fresh : {30u, 286u, 903u, 1500u, 4000u}) {
            const uint32_t n = hit + fresh;
            const SchedV7C1PrefillPass p = sched_v7_c1_prefill_pass(hit, n, n, cfg.sh_max, false, &kEngineLimits);
            const uint32_t first_end = hit + p.chunk;
            const bool crosses = first_end <= 16384u && n > 16384u;
            if (p.n_ckpt > 0u) {
                CHECK(hit >= 2048u && hit + p.len <= 262144u && (first_end > 16384u || hit + p.len <= 16384u));
            } else if (hit >= 2048u && n <= 262144u && !crosses && fresh <= cfg.sh_max) {
                CHECK(p.len == p.chunk && hit + p.len == n);  // nothing to merge: one chunk already
            }
            const PassRun on = run_passes(cfg, hit, hit, n, true, &kEngineLimits);
            CHECK(on.ckpts == aligned_only(run_ends(cfg, hit, hit, n, new_plan)));
        }
    }
}

#if KIMI_PREFILL_SUPERCHUNK
static void test_prefill_reservation() {
    struct Hello { uint32_t qpn[2][6]; };
    std::array<Hello, 6> peers{};
    for (auto& peer : peers) for (auto& rail : peer.qpn) for (auto& qp : rail) qp = 12345;
    for (size_t r = 0; r < peers.size(); ++r) peers[r].qpn[0][r] = 3000;
    CHECK(kimi::comm::prefill_reservation_mib(peers) == 3000);
    for (size_t r = 0; r < peers.size(); ++r) {
        peers[r].qpn[0][r] = 3224;
        CHECK(kimi::comm::prefill_reservation_mib(peers) == 3224);
        peers[r].qpn[0][r] = 0;
        CHECK(kimi::comm::prefill_reservation_mib(peers) == 0);
        peers[r].qpn[0][r] = 3000;
    }
}

static void test_superchunks() {
    unsigned covered = 0;
    for (uint32_t pos : {0u, 2047u, 2048u, 4096u, 12288u, 20480u, 32001u, 253952u}) {
        for (uint32_t left = 1u; left <= 24576u; ++left) {
            const uint32_t n = pos + left;
            auto p = sched_v7_c1_prefill_pass(pos, n, n, 4096u, false, &kEngineLimits);
            auto w = sched_v7_c1_superchunk(p, pos, n, 4096u, kEngineLimits);
            CHECK(sched_v7_c1_superchunk(p, pos, n, 1536u, kEngineLimits).len == p.len);
            if (w.len == p.len) continue;
            CHECK(w.n_ckpt <= 3u && w.n_ckpt > 0u && w.len == (1u + w.n_ckpt) * 4096u);
            covered |= 1u << w.n_ckpt;
            CHECK(pos >= kEngineLimits.min_start && pos + w.len <= kEngineLimits.max_end);
            CHECK(pos + p.chunk > kEngineLimits.path_split || pos + w.len <= kEngineLimits.path_split);
            for (uint32_t i = 0; i <= w.n_ckpt; ++i) {
                const uint32_t at = pos + i * 4096u;
                CHECK(sched_v7_c1_prefill_chunk(at, n, n, 4096u, false) == 4096u);
                if (i) CHECK(w.ckpt[i - 1u] == at);
            }
        }
    }
    CHECK(covered == 14u);
    auto p = sched_v7_c1_prefill_pass(20480u, 50000u, 50000u, 4096u, false, nullptr);
    CHECK(sched_v7_c1_superchunk(p, 20480u, 50000u, 4096u, kEngineLimits).len == 16384u);
}
#endif

#if KIMI_DSA_PERSIST_BOUNDS
static void test_selected_waves() {
    CHECK(sched_v7_gather_selected(4096u, 1048576u, 4096u, false));
    CHECK(sched_v7_gather_selected(4097u, 8192u, 4097u, false));
    CHECK(!sched_v7_gather_selected(4097u, 1048576u, 4096u, false));
    CHECK(!sched_v7_gather_selected(0u, 65536u, 32768u));
    CHECK(sched_v7_gather_selected(32768u, 65537u, 32768u));
    CHECK(!sched_v7_gather_selected(32769u, 65537u, 65536u));
    CHECK(!sched_v7_gather_selected(32768u, 65537u, 32767u));
    constexpr uint32_t peer = 1152u * 256u;
    CHECK(sched_v7_selected_wave_bound(0u, 6u, 2u, peer) == 0u);
    CHECK(sched_v7_selected_wave_bound(256u, 6u, 2u, peer) == 256u);
    CHECK(sched_v7_selected_wave_bound(257u, 6u, 2u, peer) == 0u);
    CHECK(sched_v7_selected_wave_bound(1537u, 6u, 2u, peer) == 512u);
    CHECK(sched_v7_selected_wave_bound(1537u, 6u, 1u, peer) == 0u);
    CHECK(sched_v7_selected_wave_bound(65536u, 2u, 256u, 0xffffffffu) == 0u);
    for (uint32_t a = 1u; a <= 512u; a += 7u) {
        for (uint32_t b = 0u; b <= 512u; b += 5u) {
            uint32_t bound = sched_v7_selected_wave_bound(a + b, 2u, 2u, peer);
            if (bound) CHECK((bound - 1u) / 256u == ((a > b ? a : b) - 1u) / 256u);
        }
    }
}
#endif

#if KIMI_PACKED_PREFILL
static void test_packed_roots() {
    kimi::sched::KdaSlabPool pool;
    pool.init(4);
    uint32_t shared = pool.alloc_slot(), other = pool.alloc_slot();
    pool.retain(shared, true);
    pool.retain(shared);
    uint32_t src[2] = {shared, shared}, dst[2]{}, clones;
    auto plan = [&] { return kimi::sched::plan_packed_roots(pool, src, dst, clones); };
    CHECK(plan() == SCHED_OK && clones == 2 && dst[0] == 2 && dst[1] == 3);
    uint32_t held = pool.alloc_slot();
    auto free = pool.free_list;
    auto refs = pool.refcount;
    CHECK(plan() == SCHED_ERR_ADMISSION && pool.free_list == free && pool.refcount == refs);
    src[1] = other;
    CHECK(plan() == SCHED_OK && clones == 1 && dst[0] == 3 && dst[1] == other);
    src[0] = held;
    CHECK(plan() == SCHED_OK && clones == 0 && dst[0] == held && dst[1] == other);
}

static void test_packed_page_map() {
    kimi_prefill_v7::PackedPageMap<6, 256> map;
    for (uint32_t i = 0; i < map.max_pages; ++i) map.pages[i] = 1001u + 19u * i;
    auto owner = [](uint32_t page, uint32_t) { return page % 6u; };
    for (uint32_t np : {128u, 65u, 1u}) {
        const uint32_t start = (np - 1u) * 256u;
        const uint32_t stride = map.partition(start, 255u, owner);
        CHECK(stride == (np + 5u) / 6u);
        uint32_t seen[6]{};
        for (uint32_t lp = 0; lp < np; ++lp) {
            const uint32_t rank = owner(map.pages[lp], lp);
            CHECK(map.logical[rank * stride + seen[rank]++] == lp);
        }
        for (unsigned r = 0; r < 6; ++r) CHECK(map.counts[r] == seen[r]);
        for (uint32_t i = 0; i < 255; ++i) {
            CHECK(map.rows[i] == i && map.offsets[i] == i && map.dest[i] == map.pages[np - 1u]);
        }
    }
    CHECK(map.partition(0, 0, owner) == 0);
    CHECK(map.partition(32768, 1, owner) == 0);
    CHECK(map.partition(0, 9, [](uint32_t, uint32_t) { return 6u; }) == 0);
}

static void test_packed_plan() {
    using namespace kimi_prefill_v7;
    CHECK(packed_pair_fits(1, 511, 512));
    CHECK(packed_pair_fits(255, 255, 510));
    CHECK(!packed_pair_fits(255, 255, 509));
    CHECK(!packed_pair_fits(0, 9, 512));
    CHECK(!packed_pair_fits(10, 0, 512));
    CHECK(!packed_pair_fits(512, 10, 1024));
    CHECK(!packed_pair_fits(10, UINT32_MAX, 512));
    for (uint32_t n = 0; n <= 512; ++n) {
        CHECK(packed_fresh_member(0, n, 256, 4096, 0, 0) == (n > 8 && n < 256));
    }
    CHECK(!packed_fresh_member(1, 9, 256, 4096, 0, 0));
    CHECK(!packed_fresh_member(0, 9, 256, 8, 0, 0));
    CHECK(!packed_fresh_member(0, 9, 256, 4096, 0.1f, 0));
    CHECK(!packed_fresh_member(0, 9, 256, 4096, 0, 1));
    CHECK(packed_cached_member(31744, 31744, 1, 256, 32768, 0, 0));
    CHECK(packed_cached_member(32512, 32512, 255, 256, 32768, 0, 0));
    CHECK(!packed_cached_member(31744, 31744, 256, 256, 32768, 0, 0));
    CHECK(!packed_cached_member(31744, 31744, 25, 256, 31745, 0, 0));
    CHECK(!packed_cached_member(31744, 30976, 25, 256, 32768, 0, 0));
    CHECK(!packed_cached_member(31745, 31745, 25, 256, 32768, 0, 0));
    CHECK(!packed_cached_member(16128, 16128, 25, 256, 32768, 0, 0));
    CHECK(!packed_cached_member(32768, 32768, 1, 256, 65536, 0, 0));
    CHECK(!packed_cached_member(UINT32_MAX, UINT32_MAX, 1, 256, UINT32_MAX, 0, 0));
    for (uint32_t i = 0; i < 4; ++i) {
        for (uint32_t j = 0; j < 4; ++j) {
            uint32_t trace[4] = {i & 1u, i >> 1u, j & 1u, j >> 1u};
            CHECK(packed_moe_needs_replay(trace) == ((i & ~j) != 0u));
        }
    }
}
#endif

static void test_short_suffix() {
    for (auto limits : {&kEngineLimits, static_cast<const SchedV7C1MergeLimits*>(nullptr)}) {
        for (auto pos : {32768u, 33024u}) {
            auto pass = sched_v7_c1_prefill_pass(pos, 33032u, 33032u, 1536u, false, limits);
            const auto rows = kimi::plan_short_suffix(pass, false, pos, 33032u);
            CHECK(pass.n_ckpt == 0u && pass.len == (pos == 32768u ? 256u : 8u));
            CHECK(rows == (pos == 32768u ? 0u : 8u));
        }
    }
    // A longer merge still coalesces complete pages. Refusal or redo reaches the same decode tail.
    for (bool admit : {true, false}) {
        uint32_t pos = 32768u;
        constexpr uint32_t end = 33288u;
        while (pos < end) {
            auto pass = sched_v7_c1_prefill_pass(pos, end, end, 1536u, false, &kEngineLimits);
            const auto rows = kimi::plan_short_suffix(pass, false, pos, end);
            if (pos == 32768u) CHECK(pass.n_ckpt == 1 && pass.len == 512 && pass.chunk == 256);
            CHECK(rows == (pos == end - 8 ? 8u : 0u));
            pos += admit ? pass.len : pass.chunk;
        }
        CHECK(pos == end);
    }
    uint32_t tokens[KIMI_MAX_DECODE_M];
    for (uint32_t i = 0; i < KIMI_MAX_DECODE_M; ++i) tokens[i] = 1000u + 13u * i;
    for (uint32_t pos = 32768u; pos < 32768u + kPage; ++pos) {
        for (uint32_t tail = 0; tail <= 17u; ++tail) {
            CHECK(kimi::short_suffix_rows(true, pos, pos + tail, kPage) == 0u);
            const auto m = kimi::short_suffix_rows(false, pos, pos + tail, kPage);
            CHECK(m == (tail > 16u ? 0u : std::min(tail, kPage - pos % kPage)));
            if (!m) continue;
            const auto s = kimi::short_suffix_state(3u, tokens, m, pos);
            CHECK(s.seq_id == 3u && s.kv_len == pos && s.active_rows == m);
            for (uint32_t r = 0; r < m; ++r) {
                CHECK(s.tokens[r] == tokens[r] && s.positions[r] == pos + r && s.accepted_path[r] == r);
                CHECK(s.tree_parent[r] == int32_t(r) - 1 && s.ancestor_mask[r] == (1u << (r + 1u)) - 1u);
            }
        }
    }
}

// Exact prefix reuse requires every token through a checkpoint to match.
static void test_near_tail_replay() {
    const Config cfg = {true, 4096u, 4096u, 4096u};
    const uint32_t n = 3872u;
    std::vector<uint32_t> cold(n);
    for (uint32_t i = 0; i < n; ++i) cold[i] = i;
    auto follow_up = cold;
    for (uint32_t i = n - 40u; i < n; ++i) follow_up[i] += n;
    const PassRun run = run_passes(cfg, 0u, 0u, n, true, &kEngineLimits);
    uint32_t hit = 0;
    for (uint32_t end : run.ckpts) {
        if (std::equal(cold.begin(), cold.begin() + end, follow_up.begin())) hit = end;
    }
    CHECK(hit == (KIMI_PREFILL_NEAR_TAIL_CKPT ? 3584u : 0u));
    CHECK(run.ends.size() == (KIMI_PREFILL_NEAR_TAIL_CKPT ? 3u : 2u));
    const auto bounded = sched_v7_c1_prefill_pass(12288u, 16416u, 16416u, 4096u, false, &kEngineLimits);
    CHECK(bounded.len == 4096u && bounded.n_ckpt == (KIMI_PREFILL_NEAR_TAIL_CKPT ? 1u : 0u));
    if (bounded.n_ckpt) CHECK(bounded.chunk == 3840u && bounded.ckpt[0] == 16128u);
    CHECK((run_passes(cfg, 0u, 0u, 16416u, true, &kEngineLimits).ends ==
           std::vector<uint32_t>{4096u, 8192u, 12288u, 16384u, 16416u}));
    // The same tail one 4K chunk later is sharded and fits in a single final pass.
    const PassRun sh = run_passes(cfg, 0u, 0u, n + 4096u, true, &kEngineLimits);
    CHECK((sh.ends == std::vector<uint32_t>{4096u, 7968u}));
    CHECK(sh.ckpts == (KIMI_PREFILL_NEAR_TAIL_CKPT ? std::vector<uint32_t>{4096u, 7680u, 7936u}
                                                  : std::vector<uint32_t>{4096u, 7936u}));
}

int main() {
#if KIMI_DSA_PERSIST_BOUNDS
    test_selected_waves();
#endif
#if KIMI_PACKED_PREFILL
    test_packed_roots();
    test_packed_plan();
    test_packed_page_map();
#endif
    test_short_suffix();
    test_near_tail_replay();
    test_aligned_starts_unchanged();
    test_unaligned_restarts_register_every_block();
    test_review_example();
    test_one_pass_keeps_checkpoints();
    test_one_pass_follow_ups();
    test_one_pass_cold_prompts();
    test_one_pass_limits();
#if KIMI_PREFILL_SUPERCHUNK
    test_prefill_reservation();
    test_superchunks();
#endif
    if (g_failures != 0) {
        std::fprintf(stderr, "test_prefill_plan_host: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_prefill_plan_host: all tests passed\n");
    return 0;
}
