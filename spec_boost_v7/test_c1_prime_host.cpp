// test_c1_prime_host.cpp — Host-only checks of the C=1 DSpark prime (c1_draft_prime.hpp).
//
// A small model of the engine drives the real C1DraftPrime through the transitions the engine makes:
//   C=1 prefill end                 -> prime(sid, prompt_len)          (exec_batch_c1_fast_prefill)
//   C=1 decode step                 -> switch_to_seq on a mirror change, may_draft, advance  (C1DecodeStep)
//   batched step / isolated copy    -> invalidate, mirror cleared; a copy also sets resume_c1  (exec_batched_forward_v8)
//   time-sliced prefill chunk       -> invalidate, mirror cleared      (exec_batch_conc_pf_v7_chunk)
//   release                         -> mirror and prime dropped if they belong to the sequence
//
//   1. Steady C=1 decode drafts on every step.
//   2. One shared step (an overlapping request or a health probe): with resume, drafting continues on the first C=1
//      step back; without, never again unless a wide copy re-primes (the defect this switch fixes).
//   3. The resumed drafter floor is the committed position at the switch, so the context refills from the
//      sequence's own taps only, and the decisions do not depend on what the other request was.
//   4. Releases drop only the released sequence's prime.
//
// Build: make -C spec_boost_v7 test_c1_prime_host
#include "c1_draft_prime.hpp"

#include <cstdio>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  [FAIL] %s:%d: ", __FILE__, __LINE__);           \
            std::printf(__VA_ARGS__);                                      \
            std::printf("\n");                                             \
            g_fail++;                                                      \
        }                                                                  \
    } while (0)

using kimi::spec_boost::C1DraftPrime;
constexpr uint32_t kNone = C1DraftPrime::kNone;

struct Seq {
    uint32_t prefill_pos = 0u, pos = 0u;  // field names as in BatchSeqMeta
    bool resume_c1 = false;
};

struct Engine {
    explicit Engine(bool resume_draft) : resume(resume_draft) {}
    bool resume;  // KIMI_C1_RESUME_DRAFT
    C1DraftPrime prime;
    uint32_t mirror = kNone;
    uint32_t floor = 0u;
    Seq seqs[8];

    void c1_prefill(uint32_t sid, uint32_t n) {
        prime.invalidate();
        seqs[sid] = Seq{n, n, false};
        mirror = sid;
        prime.prime(sid, n);
        floor = 0u;
    }
    // Returns whether the step drafted. `n` tokens are committed (1 when it did not draft).
    bool c1_step(uint32_t sid, uint32_t n) {
        Seq& m = seqs[sid];
        if (mirror != sid) {
            prime.invalidate();
            struct { uint32_t committed_pos; } info{m.pos};  // as SchedSeqInfo
            floor = prime.switch_to_seq(sid, info, m, resume);
            mirror = sid;
        }
        const bool drafted = prime.may_draft(sid, m.pos);
        const uint32_t committed = drafted ? n : 1u;
        prime.advance(drafted, m.pos, committed);
        m.pos += committed;
        return drafted;
    }
    void batched_step(const std::vector<uint32_t>& sids, bool isolated_copy = false) {
        prime.invalidate();
        mirror = kNone;
        for (uint32_t s : sids) {
            seqs[s].pos += 1u;
            if (isolated_copy && sids.size() == 1u) seqs[s].resume_c1 = true;
        }
    }
    void conc_pf_chunk() {
        mirror = kNone;
        prime.invalidate();
    }
    void release(uint32_t sid) {
        if (mirror == sid) mirror = kNone;
        if (prime.primed_for(sid)) prime.invalidate();
    }
};

uint32_t count_drafted(Engine& e, uint32_t sid, uint32_t steps) {
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < steps; i++) n += e.c1_step(sid, 3u) ? 1u : 0u;
    return n;
}

void test_steady() {
    std::printf("[1] steady C=1 decode drafts on every step\n");
    for (bool resume : {false, true}) {
        Engine e{resume};
        e.c1_prefill(0u, 100u);
        CHECK(count_drafted(e, 0u, 50u) == 50u, "resume=%d: a steady C=1 step did not draft", int(resume));
        CHECK(e.seqs[0].pos == 250u, "resume=%d: position %u", int(resume), e.seqs[0].pos);
    }
}

void test_one_shared_step() {
    std::printf("[2] one shared step in the middle of a long C=1 decode\n");
    for (bool resume : {false, true}) {
        // Overlapping request: one batched step, the peer finishes and is released.
        Engine e{resume};
        e.c1_prefill(0u, 100u);
        count_drafted(e, 0u, 20u);
        e.batched_step({0u, 1u});
        e.release(1u);
        const uint32_t after = count_drafted(e, 0u, 60u);
        CHECK(after == (resume ? 60u : 0u), "resume=%d: %u of 60 steps drafted after the shared step",
              int(resume), after);

        // Health probe on a sharded server: a time-sliced prefill chunk, then a batched burst.
        Engine p{resume};
        p.c1_prefill(0u, 100u);
        count_drafted(p, 0u, 20u);
        p.conc_pf_chunk();
        p.batched_step({0u, 1u});
        p.release(1u);
        const uint32_t probe_after = count_drafted(p, 0u, 60u);
        CHECK(probe_after == (resume ? 60u : 0u), "resume=%d: %u of 60 steps drafted after the probe",
              int(resume), probe_after);

        // A C=1 wide copy re-primes in both builds.
        e.batched_step({0u}, true);
        CHECK(count_drafted(e, 0u, 10u) == 10u, "resume=%d: no drafting after a wide copy", int(resume));
        CHECK(!e.seqs[0].resume_c1, "resume=%d: the switch did not consume resume_c1", int(resume));
    }
}

void test_resumed_floor_and_isolation() {
    std::printf("[3] resumed context starts at the switch point and ignores the peer\n");
    std::vector<bool> traces[2];
    uint32_t floors[2] = {};
    for (uint32_t variant = 0u; variant < 2u; variant++) {
        Engine e{true};
        e.c1_prefill(0u, 100u);
        count_drafted(e, 0u, 10u);
        // Different peers (id, prompt, number of shared steps) around the same transition of sequence 0.
        const uint32_t peer = variant ? 5u : 2u;
        e.seqs[peer] = Seq{variant ? 900u : 7u, variant ? 900u : 7u, false};
        e.batched_step({0u, peer});
        e.release(peer);
        const uint32_t pos_at_switch = e.seqs[0].pos;
        for (uint32_t i = 0u; i < 30u; i++) traces[variant].push_back(e.c1_step(0u, 1u + (i % 4u)));
        floors[variant] = e.floor;
        CHECK(e.floor == pos_at_switch, "drafter floor %u, committed position at the switch %u", e.floor,
              pos_at_switch);
    }
    CHECK(traces[0] == traces[1] && floors[0] == floors[1], "the peer changed sequence 0's drafting decisions");
}

void test_release() {
    std::printf("[4] releases drop only the released sequence's prime\n");
    Engine e{true};
    e.c1_prefill(0u, 100u);
    e.release(3u);
    CHECK(e.prime.may_draft(0u, 100u), "releasing another sequence dropped the prime");
    e.release(0u);
    CHECK(!e.prime.primed_for(0u) && e.mirror == kNone, "releasing the primed sequence kept its prime");
}

}  // namespace

int main() {
    test_steady();
    test_one_shared_step();
    test_resumed_floor_and_isolation();
    test_release();
    if (g_fail) {
        std::printf("test_c1_prime_host: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_c1_prime_host: all checks passed\n");
    return 0;
}
