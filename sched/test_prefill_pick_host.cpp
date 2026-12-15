// Host tests for the concurrent prefill slice choice (prefill_pick.h): order independence, determinism, short-first
// behaviour, the aging bound and freedom from starvation under a simulated serving loop.
#include "prefill_pick.h"
#include "cold_prefix.h"
#include "page_restore.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            g_failures++;                                                          \
        }                                                                          \
    } while (0)

// std::mt19937::result_type is wider than uint32_t on LP64 targets.
static uint32_t draw(std::mt19937& rng, uint32_t mod) { return uint32_t(rng() % mod); }

static uint32_t picked_seq(const std::vector<SchedPrefillCand>& c, uint32_t age) {
    const uint32_t i = sched_v7_prefill_pick(c.data(), uint32_t(c.size()), age);
    return i < c.size() ? c[i].seq_id : UINT32_MAX;
}

static void test_empty_and_single() {
    CHECK(sched_v7_prefill_pick(nullptr, 0u, SCHED_V7_PREFILL_AGE_SLICES) == 0u);
    std::vector<SchedPrefillCand> one{{7u, 150000u, 0u, 0u}};
    CHECK(picked_seq(one, SCHED_V7_PREFILL_AGE_SLICES) == 7u);
}

static void test_short_first() {
    // A 150K cold prompt listed first does not hold back a 3K follow-up or a 300-token tool result.
    std::vector<SchedPrefillCand> c{{0u, 150000u, 0u, 0u}, {1u, 3000u, 0u, 0u}, {2u, 300u, 0u, 0u}};
    CHECK(picked_seq(c, SCHED_V7_PREFILL_AGE_SLICES) == 2u);
    // Equal remainders: the longer wait goes first, then the lower id.
    std::vector<SchedPrefillCand> tie{{5u, 4096u, 1u, 0u}, {3u, 4096u, 2u, 0u}};
    CHECK(picked_seq(tie, SCHED_V7_PREFILL_AGE_SLICES) == 3u);
    std::vector<SchedPrefillCand> tie2{{5u, 4096u, 2u, 0u}, {3u, 4096u, 2u, 0u}};
    CHECK(picked_seq(tie2, SCHED_V7_PREFILL_AGE_SLICES) == 3u);
}

static void test_aging() {
    // The long prompt is served once it has waited `age` slices, even against a shorter one.
    std::vector<SchedPrefillCand> c{{0u, 150000u, SCHED_V7_PREFILL_AGE_SLICES - 1u, 0u}, {1u, 2048u, 0u, 0u}};
    CHECK(picked_seq(c, SCHED_V7_PREFILL_AGE_SLICES) == 1u);
    c[0].waited = SCHED_V7_PREFILL_AGE_SLICES;
    CHECK(picked_seq(c, SCHED_V7_PREFILL_AGE_SLICES) == 0u);
    // Among overdue candidates the longest wait wins regardless of length.
    std::vector<SchedPrefillCand> od{{0u, 100u, 9u, 0u}, {1u, 90000u, 12u, 0u}, {2u, 500u, 3u, 0u}};
    CHECK(picked_seq(od, SCHED_V7_PREFILL_AGE_SLICES) == 1u);
    // Charging restarts the served wait and ages the others, saturating.
    std::vector<SchedPrefillCand> ch{{0u, 1u, 4u, 0u}, {1u, 1u, UINT32_MAX, 0u}, {2u, 1u, 0u, 0u}};
    sched_v7_prefill_charge(ch.data(), 3u, 0u, SCHED_V7_PREFILL_AGE_SLICES);
    CHECK(ch[0].waited == 0u && ch[1].waited == UINT32_MAX && ch[2].waited == 1u);
}

static void test_order_independence_and_determinism() {
    std::mt19937 rng(12345u);
    for (int iter = 0; iter < 20000; iter++) {
        const uint32_t n = 1u + draw(rng, 16u);
        std::vector<SchedPrefillCand> c(n);
        std::vector<uint32_t> ids(64);
        for (uint32_t i = 0; i < 64u; i++) ids[i] = i;
        std::shuffle(ids.begin(), ids.end(), rng);
        for (uint32_t i = 0; i < n; i++) {
            // Small value ranges so ties on remaining and waited are common.
            c[i] = {ids[i], 128u + (draw(rng, 4u)) * 256u, draw(rng, 12u), draw(rng, 3u) == 0u ? draw(rng, 4u) : 0u};
        }
        const uint32_t age = draw(rng, 10u);
        const uint32_t want = picked_seq(c, age);
        CHECK(picked_seq(c, age) == want);
        for (int p = 0; p < 4; p++) {
            std::shuffle(c.begin(), c.end(), rng);
            CHECK(picked_seq(c, age) == want);
        }
        std::reverse(c.begin(), c.end());
        CHECK(picked_seq(c, age) == want);
    }
}

// Simulates the serving loop: one slice per step, `chunk` tokens per slice, sequences arriving at random steps and
// leaving when their prompt is done. Candidates are listed in an order drawn from `list_seed`. Checks that no sequence
// ever waits more than age + N - 1 slices in a row (N = the most candidates ever present at once) and returns the
// sequence of decisions.
static std::vector<uint32_t> simulate(uint32_t seed, uint32_t list_seed, uint32_t age) {
    std::mt19937 rng(seed);
    std::mt19937 list_rng(list_seed);
    struct Seq { uint32_t id, remaining, waited, arrive; bool done; };
    std::vector<Seq> seqs;
    const uint32_t n_seq = 2u + draw(rng, 15u);
    for (uint32_t i = 0; i < n_seq; i++) {
        const uint32_t rem = (draw(rng, 3u) == 0u) ? 100000u + draw(rng, 60000u) : 128u + draw(rng, 9000u);
        seqs.push_back({i, rem, 0u, draw(rng, 200u), false});
    }
    const uint32_t chunk = 2048u;
    uint32_t max_present = 0u, max_wait = 0u;
    std::vector<uint32_t> decisions;
    for (uint32_t step = 0; step < 100000u; step++) {
        bool all_done = true;
        for (const auto& s : seqs) all_done = all_done && s.done;
        if (all_done) break;
        std::vector<SchedPrefillCand> c;
        for (const auto& s : seqs) {
            if (!s.done && s.arrive <= step) c.push_back({s.id, s.remaining, s.waited, 0u});
        }
        if (c.empty()) continue;
        std::shuffle(c.begin(), c.end(), list_rng);
        max_present = std::max<uint32_t>(max_present, uint32_t(c.size()));
        const uint32_t a = sched_v7_prefill_pick(c.data(), uint32_t(c.size()), age);
        decisions.push_back(c[a].seq_id);
        sched_v7_prefill_charge(c.data(), uint32_t(c.size()), a, age);
        for (const auto& cand : c) {
            Seq& s = seqs[cand.seq_id];
            s.waited = cand.waited;
            max_wait = std::max(max_wait, s.waited);
            if (cand.seq_id == c[a].seq_id) {
                s.remaining -= std::min(s.remaining, chunk);
                s.done = s.remaining == 0u;
            }
        }
    }
    for (const auto& s : seqs) CHECK(s.done);
    CHECK(max_wait <= age + (max_present ? max_present - 1u : 0u));
    return decisions;
}

static void test_no_starvation_and_list_order_independence() {
    for (uint32_t seed = 1u; seed <= 400u; seed++) {
        const uint32_t age = (seed % 2u) ? SCHED_V7_PREFILL_AGE_SLICES : seed % 7u;
        const std::vector<uint32_t> a = simulate(seed, seed * 7919u, age);
        const std::vector<uint32_t> b = simulate(seed, seed * 104729u + 1u, age);
        CHECK(a == b);
    }
}

static void test_cold_prompt_progresses_against_a_stream_of_followups() {
    // One 150K cold prompt against an endless stream of 3K follow-ups: it still gets one slice in every age + 1.
    uint32_t cold_rem = 150000u, cold_wait = 0u, slices = 0u, cold_slices = 0u;
    uint32_t follow_rem = 3000u, follow_wait = 0u, follow_id = 1u;
    while (cold_rem > 0u && slices < 100000u) {
        std::vector<SchedPrefillCand> c{{0u, cold_rem, cold_wait, 0u}, {follow_id, follow_rem, follow_wait, 0u}};
        const uint32_t i = sched_v7_prefill_pick(c.data(), 2u, SCHED_V7_PREFILL_AGE_SLICES);
        sched_v7_prefill_charge(c.data(), 2u, i, SCHED_V7_PREFILL_AGE_SLICES);
        cold_wait = c[0].waited;
        follow_wait = c[1].waited;
        CHECK(cold_wait <= SCHED_V7_PREFILL_AGE_SLICES);
        if (i == 0u) {
            cold_rem -= std::min(cold_rem, 2048u);
            cold_slices++;
        } else {
            follow_rem -= std::min(follow_rem, 2048u);
            if (follow_rem == 0u) {
                follow_rem = 3000u;
                follow_wait = 0u;
                follow_id++;
            }
        }
        slices++;
    }
    CHECK(cold_rem == 0u);
    CHECK(cold_slices * (SCHED_V7_PREFILL_AGE_SLICES + 1u) >= slices);
}

// One serving step with refusals: picks by the rule, skips candidates whose reservation `refuses` rejects, and charges
// the slice. Returns the served sequence id, or UINT32_MAX when every candidate was refused (nothing changes then).
// `first` receives the sequence tried first.
template <class Refuses>
static uint32_t step_with_refusals(std::vector<SchedPrefillCand>& c, uint32_t age, Refuses refuses,
                                   uint32_t* first = nullptr) {
    uint8_t refused[64] = {};
    for (uint32_t attempt = 0; attempt < c.size(); attempt++) {
        const uint32_t i = sched_v7_prefill_pick_runnable(c.data(), uint32_t(c.size()), age, refused);
        if (i >= c.size()) break;
        if (attempt == 0u && first) *first = c[i].seq_id;
        if (!refuses(c[i].seq_id)) {
            const uint32_t id = c[i].seq_id;
            sched_v7_prefill_charge(c.data(), uint32_t(c.size()), i, age, refused);
            return id;
        }
        refused[i] = 1u;
    }
    return UINT32_MAX;
}

static void test_refused_shortest_does_not_block() {
    // B (200 left) cannot reserve a page; A (240 left) can. A runs in the same step, and B is deferred.
    std::vector<SchedPrefillCand> c{{1u, 200u, 0u, 0u}, {0u, 240u, 0u, 0u}};
    auto b_refused = [](uint32_t id) { return id == 1u; };
    uint32_t first = UINT32_MAX;
    CHECK(step_with_refusals(c, SCHED_V7_PREFILL_AGE_SLICES, b_refused, &first) == 0u);
    CHECK(first == 1u);
    CHECK(c[0].deferred == SCHED_V7_PREFILL_AGE_SLICES && c[0].waited == 1u);  // not service, not reset
    // While deferred, B is no longer tried first.
    CHECK(step_with_refusals(c, SCHED_V7_PREFILL_AGE_SLICES, b_refused, &first) == 0u);
    CHECK(first == 0u);
    // With every candidate refused nothing changes (the step reports the refusal).
    std::vector<SchedPrefillCand> before = c;
    CHECK(step_with_refusals(c, SCHED_V7_PREFILL_AGE_SLICES, [](uint32_t) { return true; }) == UINT32_MAX);
    for (size_t i = 0; i < c.size(); i++) {
        CHECK(c[i].waited == before[i].waited && c[i].deferred == before[i].deferred);
    }
    // A deferred candidate is still served when it is the only one that can run.
    std::vector<SchedPrefillCand> d{{1u, 200u, 3u, 5u}, {0u, 240u, 0u, 0u}};
    CHECK(step_with_refusals(d, SCHED_V7_PREFILL_AGE_SLICES, [](uint32_t id) { return id == 0u; }) == 1u);
    CHECK(d[0].waited == 0u && d[0].deferred == 0u && d[1].deferred == SCHED_V7_PREFILL_AGE_SLICES);
}

static void test_refused_candidate_leaves_the_head_and_returns() {
    // B is the shortest and refused for the first 30 steps; two long prompts can always run. B is tried first at
    // most once per age + 1 served slices, every step serves someone, and once B can run it is served within
    // age + N - 1 slices.
    const uint32_t age = SCHED_V7_PREFILL_AGE_SLICES;
    std::vector<SchedPrefillCand> c{{7u, 300u, 0u, 0u}, {2u, 90000u, 0u, 0u}, {4u, 120000u, 0u, 0u}};
    uint32_t b_first = 0u, step = 0u, b_served_at = UINT32_MAX;
    for (; step < 200u && b_served_at == UINT32_MAX; step++) {
        uint32_t first = UINT32_MAX;
        const uint32_t served = step_with_refusals(c, age, [&](uint32_t id) { return id == 7u && step < 30u; }, &first);
        CHECK(served != UINT32_MAX);
        if (step < 30u && first == 7u) b_first++;
        if (served == 7u) b_served_at = step;
    }
    CHECK(b_first <= 30u / (age + 1u) + 1u);
    CHECK(b_served_at != UINT32_MAX && b_served_at < 30u + age + uint32_t(c.size()) - 1u);
}

// Random refusals keyed by (sequence, step): the decisions do not depend on the order candidates are listed in, a
// step with a candidate that can run always serves one, and a sequence that is never refused never waits more than
// age + N - 1 slices.
static std::vector<uint32_t> simulate_refusals(uint32_t seed, uint32_t list_seed, uint32_t age) {
    std::mt19937 rng(seed), list_rng(list_seed);
    const uint32_t n = 2u + draw(rng, 10u);
    std::vector<SchedPrefillCand> state(n);
    std::vector<uint32_t> remaining(n);
    std::vector<bool> flaky(n);
    for (uint32_t i = 0; i < n; i++) {
        remaining[i] = 128u + draw(rng, 40000u);
        state[i] = {i, remaining[i], 0u, 0u};
        flaky[i] = draw(rng, 3u) == 0u;
    }
    std::vector<uint32_t> decisions;
    uint32_t max_wait_steady = 0u;
    for (uint32_t step = 0; step < 20000u; step++) {
        std::vector<SchedPrefillCand> c;
        for (uint32_t i = 0; i < n; i++) {
            if (remaining[i] > 0u) c.push_back({i, remaining[i], state[i].waited, state[i].deferred});
        }
        if (c.empty()) break;
        std::shuffle(c.begin(), c.end(), list_rng);
        auto refuses = [&](uint32_t id) { return flaky[id] && ((id * 2654435761u + step * 40503u) >> 7) % 3u == 0u; };
        bool any_runnable = false;
        for (const auto& x : c) any_runnable = any_runnable || !refuses(x.seq_id);
        const uint32_t served = step_with_refusals(c, age, refuses);
        CHECK((served != UINT32_MAX) == any_runnable);
        decisions.push_back(served);
        if (served == UINT32_MAX) continue;
        for (const auto& x : c) {
            state[x.seq_id] = x;
            if (!flaky[x.seq_id]) max_wait_steady = std::max(max_wait_steady, x.waited);
        }
        remaining[served] -= std::min<uint32_t>(remaining[served], 2048u);
    }
    for (uint32_t i = 0; i < n; i++) CHECK(remaining[i] == 0u);
    CHECK(max_wait_steady <= age + n - 1u);
    return decisions;
}

static void test_refusals_order_independent_and_bounded() {
    for (uint32_t seed = 1u; seed <= 300u; seed++) {
        const uint32_t age = (seed % 2u) ? SCHED_V7_PREFILL_AGE_SLICES : 1u + seed % 7u;
        CHECK(simulate_refusals(seed, seed * 31u, age) == simulate_refusals(seed, seed * 977u + 5u, age));
    }
}

#if KIMI_COALESCE_COLD_PREFIX
static void test_shared_checkpoint() {
    std::vector<uint32_t> producer(1600u, 42u), follower = producer;
    auto boundary = [&](uint32_t count, uint32_t producer_count) {
        return kimi::sched::shared_boundary(follower.data(), count, producer.data(), producer_count, 256u);
    };
    CHECK(boundary(0u, 512u) == 0u);
    CHECK(boundary(256u, 512u) == 0u);
    CHECK(boundary(257u, 255u) == 0u);
    CHECK(boundary(265u, 256u) == 256u);
    CHECK(boundary(512u, 512u) == 256u);
    CHECK(boundary(513u, 512u) == 512u);
    using kimi::sched::needs_serial_release;
    CHECK(needs_serial_release(256u, 256u, 256u, 512u, 0u));
    CHECK(needs_serial_release(256u, 256u, 0u, 256u, 0u));
    CHECK(!needs_serial_release(256u, 4096u, 256u, 1024u, 0u));
    CHECK(!needs_serial_release(256u, 256u, 0u, 256u, 256u));
    follower[1024] = 17u;
    CHECK(boundary(1600u, 1600u) == 1024u);
    follower[255] = 19u;
    CHECK(boundary(1600u, 1600u) == 0u);
}
#endif


// Rank 2 fails to record the staging event. Every rank votes, and none enters the gather.
static void test_restore_preparation_vote() {
    using namespace kimi::sched;
    for (unsigned scenario = 0; scenario < 4; ++scenario) {
        PageRestoreVote votes[6];
        for (unsigned rank = 0; rank < 6; ++rank) {
            PageRestore mode = PageRestore::gather;
            if (rank == 2 && scenario == 1) mode = PageRestore::failed;
            if (rank == 2 && scenario == 2) mode = PageRestore::local;
            votes[rank] = page_restore_vote(mode, rank == 2 && scenario == 3 ? 609 : 608, 24);
        }
        unsigned reductions = 0, gathers = 0;
        for (const auto& local : votes) {
            bool voted = false;
            const bool ok = restore_prepared_pages(local, [&](const auto& sent, auto& agreed) {
                CHECK(sent == local);
                ++reductions;
                voted = true;
                for (const auto& peer : votes)
                    for (size_t i = 0; i < agreed.size(); ++i) agreed[i] &= peer[i];
                return true;
            }, [&] { CHECK(voted); ++gathers; }, [] { return true; });
            CHECK(ok == (scenario == 0));
        }
        CHECK(reductions == 6 && gathers == (scenario == 0 ? 6u : 0u));
    }
}

static void test_refused_slice_fallback() {
    for (uint32_t budget : {0u, 1u}) {
        for (int32_t status : {KIMI_BATCH_ERR_ADMISSION, KIMI_BATCH_ERR_CUDA, KIMI_BATCH_OK}) {
            unsigned prefills = 0, bursts = 0;
            const auto rc = sched_v7_run_slices(budget, 1,
                [&] { ++prefills; return budget ? KIMI_BATCH_OK : status; },
                [&] { ++bursts; return budget ? status : KIMI_BATCH_OK; });
            CHECK(rc == (status == KIMI_BATCH_ERR_ADMISSION ? KIMI_BATCH_OK : status));
            CHECK(prefills == unsigned(!budget || status == KIMI_BATCH_ERR_ADMISSION));
            CHECK(bursts == unsigned(budget || status == KIMI_BATCH_ERR_ADMISSION));
        }
    }
}

static void test_sharded_restore_completion() {
    using namespace kimi::sched;
    bool all_ok = true;
    for (unsigned rank = 0; rank < 6; ++rank) {
        bool queued = false, fenced = false;
        uint32_t length = 0;
        const bool ok = restore_prepared_pages(page_restore_vote(PageRestore::gather, 257, 24),
            [](const auto&, auto&) { return true; }, [&] { queued = true; }, [&] {
                CHECK(queued);
                fenced = true;
                return rank != 3;  // scatter execution error after the preparation vote
            });
        if (ok) length = 257;
        CHECK(fenced && length == (rank == 3 ? 0u : 257u));
        all_ok &= ok;
    }
    CHECK(!all_ok);
}

static void test_replicated_restore_failure() {
    for (unsigned failure : {0u, 1u, 2u}) {
        bool all = true;
        for (unsigned rank = 0; rank < 6; ++rank) {
            unsigned length = 0, completions = 0;
            const bool restored = kimi::sched::finish_page_copy([&] { return rank != 3 || failure != 1; },
                [&] { ++completions; return rank != 3 || failure != 2; }, [&] { length = 250; });
            CHECK(length == (rank == 3 && failure ? 0u : 250u));
            CHECK(completions == unsigned(rank != 3 || failure != 1));
            all &= restored;
        }
        CHECK(all == (failure == 0));
    }
}

#if KIMI_B18_PREFILL
static void test_short_prefill() {
    struct Meta {
        uint32_t prefill_pos, prefix_hit_tokens, top_logprobs, pf_waited, pf_deferred;
        float temp;
    } seqs[32]{};
    uint32_t ids[16]{21u, 3u}, rem[16]{127u, 32u};
    SchedPrefillCand c[16]{};
    auto eligible = [&] { return sched_v7_b18_candidates(seqs, 3, 1, 0, 2, ids, rem, c); };
    CHECK(!sched_v7_b18_candidates(seqs, 1, 0, 0, 1, ids, rem, c));
    CHECK(!sched_v7_b18_candidates(seqs, 3, 0, 1, 2, ids, rem, c));
    CHECK(!sched_v7_b18_candidates(seqs, 3, 0, 0, 2, ids, rem, c));
    CHECK(!sched_v7_b18_candidates(seqs, 3, 3, 0, 0, ids, rem, c));
    CHECK(eligible());
    for (uint32_t tail : {0u, 31u, 128u}) {
        rem[1] = tail;
        CHECK(!eligible());
    }
    rem[1] = 32u;
    auto& m = seqs[3];
    for (auto field : {&m.prefill_pos, &m.prefix_hit_tokens, &m.top_logprobs}) {
        *field = 1u;
        CHECK(!eligible());
        *field = 0u;
    }
    m.temp = 0.1f;
    CHECK(!eligible());
    m.temp = 0.f;
    m.pf_deferred = 1u;
    seqs[21].pf_waited = 8u;
    CHECK(eligible() && c[0].seq_id == 21u && c[0].waited == 8u && c[1].deferred == 1u);
    CHECK(sched_v7_prefill_pick(c, 2, SCHED_V7_PREFILL_AGE_SLICES) == 0u);

    for (uint32_t width = 2; width <= 16; ++width) {
        for (auto& seq : seqs) seq = {};
        uint32_t budget = 0, dec = 0, steps = 0;
        while (dec < width && steps < 2 * width) {
            for (uint32_t i = 0; i < width - dec; ++i) {
                ids[i] = 31u - i - dec;
                rem[i] = 32u + i + dec;
            }
            CHECK(sched_v7_b18_candidates(seqs, width, dec, 0, width - dec, ids, rem, c));
            const auto rc = sched_v7_b18_run(budget, dec, [&] {
                CHECK(!(steps % 2u));
                const auto pick = sched_v7_prefill_pick(c, width - dec, SCHED_V7_PREFILL_AGE_SLICES);
                CHECK(pick == 0 && c[0].seq_id == 31u - dec && c[0].waited == dec);
                sched_v7_prefill_charge(c, width - dec, pick, SCHED_V7_PREFILL_AGE_SLICES);
                for (uint32_t i = 0; i < width - dec; ++i) seqs[ids[i]].pf_waited = c[i].waited;
                ++dec;
                budget = dec == 1 ? 0u : 4u;  // baseline slice writes this before returning
                return KIMI_BATCH_OK;
            }, [&] {
                CHECK(steps % 2u && dec);
                return KIMI_BATCH_OK;
            });
            CHECK(rc == KIMI_BATCH_OK);
            ++steps;
        }
        CHECK(steps == 2 * width - 1 && dec == width && budget == 1);
    }
    for (uint32_t initial : {0u, 1u, 4u}) {
        for (auto status : {KIMI_BATCH_ERR_CUDA, KIMI_BATCH_ERR_ADMISSION, KIMI_BATCH_OK}) {
            uint32_t budget = initial, calls = 0;
            auto run = [&] { ++calls; return status; };
            CHECK(sched_v7_b18_run(budget, 3, run, run) == status);
            CHECK(calls == (status == KIMI_BATCH_ERR_ADMISSION ? 2u : 1u));
            CHECK(budget == (status == KIMI_BATCH_OK ? uint32_t(!initial) : initial));
        }
    }
}
#endif

int main() {
#if KIMI_B18_PREFILL
    test_short_prefill();
#endif
    test_refused_slice_fallback();
    test_restore_preparation_vote();
    test_replicated_restore_failure();
    test_sharded_restore_completion();
#if KIMI_COALESCE_COLD_PREFIX
    uint32_t budget = 3, cursor = 7;
    for (unsigned turn = 0; turn < 3; ++turn) {
        kimi::sched::begin_slice(false, 1, budget, cursor);
        kimi::sched::begin_slice(true, 2, budget, cursor);
        CHECK(budget == 3 - turn && cursor == 7 + turn);
        --budget;
        ++cursor;
    }
    kimi::sched::begin_slice(true, 1, budget, cursor);
    CHECK(!budget && !cursor);
    test_shared_checkpoint();
#endif
    test_empty_and_single();
    test_short_first();
    test_aging();
    test_order_independence_and_determinism();
    test_no_starvation_and_list_order_independence();
    test_cold_prompt_progresses_against_a_stream_of_followups();
    test_refused_shortest_does_not_block();
    test_refused_candidate_leaves_the_head_and_returns();
    test_refusals_order_independent_and_bounded();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_prefill_pick_host: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_prefill_pick_host: all tests passed\n");
    return 0;
}
