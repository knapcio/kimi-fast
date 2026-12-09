// Host tests for the C=1 prefill chunk plan (prefill_plan.h): unchanged from a page-aligned start, every chunk but a
// prompt's last ends on a page boundary, and every completed 256-token block is registered after an unaligned restart.
#include "prefill_plan.h"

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
    if (n_prompt >= 32768u && end_aligned >= 32768u && pos < end_aligned - kPage && pos + chunk >= end_aligned) {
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
    {true, 2048u, 4096u, 4096u},   // default sharded KV
    {true, 4096u, 4096u, 256u},    // sharded without prefill_v7
    {false, 0u, 4096u, 4096u},     // replicated KV
    {true, 2048u, 2048u, 4096u},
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

int main() {
    test_aligned_starts_unchanged();
    test_unaligned_restarts_register_every_block();
    test_review_example();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_prefill_plan_host: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_prefill_plan_host: all tests passed\n");
    return 0;
}
