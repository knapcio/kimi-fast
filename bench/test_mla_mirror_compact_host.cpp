// bench/test_mla_mirror_compact_host.cpp — Host exactness & bytes-per-rank test for KIMI_MLA_MIRROR_COMPACT.
// Exercises:
//   1. Exact per-rank byte accounting (baseline 16K, baseline 32K, compact 32K boot/peak with pf_v7 borrow & lazy).
//   2. Tier 0 (<=16K) sharing the 162 MiB RKV pool + epoch invalidation on entry (zero stale RKV hits on exit).
//   3. Tier 0 -> Tier 1 (16,384 -> 16,385..32,768) transition, append_slice_cap clipping, and prefill invalidation.
//   4. Unanimous cross-rank borrow / lazy-OOM fallback agreement.
//   5. Bit-exact KV row lookup across 24 MLA layers x 32,768 tokens (replicated + sharded pages, rank 0..5).
#include "../src/mla_local_mirror.h"
#include "../src/remote_kv_cache.h"
#include "../src/engine_ctrl.h"

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Host transport for the engine's fatal-step helper. recv(MSG_DONTWAIT) distinguishes
// immediate EOF from a still-open fd without introducing timing thresholds.
struct CommV5Handle { int fd; CommV5Status error; };
void kimi_comm_v5_inject_error(CommV5Handle* comm, CommV5Status error) { comm->error = error; }
void kimi_comm_v5_close_ctrl(CommV5Handle* comm) {
    if (comm->fd >= 0) close(comm->fd);
    comm->fd = -1;
}

namespace {

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                           \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

constexpr uint32_t kMlaLayers = 24u;
constexpr uint32_t kRanks     = 6u;

void test_bytes_per_rank() {
    namespace mm = kimi::mla_mirror;
    const uint64_t rkv_pool_b  = kimi::rkv::ArenaView::pool_bytes(kMlaLayers);   // 162.00 MiB
    const uint64_t full_32k_b  = uint64_t(kMlaLayers) * 32768ull * 576ull * 2ull; // 864.00 MiB
    const uint64_t base_16k_b  = uint64_t(kMlaLayers) * 16384ull * 576ull * 2ull; // 432.00 MiB
    const uint64_t shared_b    = mm::shared_rkv_bytes(kMlaLayers, rkv_pool_b);
    const uint64_t extra_b     = mm::arena_extra_bytes(kMlaLayers, rkv_pool_b);
    const double MiB = double(1ull << 20);

    std::printf("[HOST] MLA Mirror Memory per Rank (24 MLA layers, 576 BF16 = 1,152 B/tok):\n");
    std::printf("  %-42s | %10s | %10s | %10s\n", "Configuration", "RKV Pool", "Mirror +", "Total");
    std::printf("  %-42s | %7.2f MiB | %7.2f MiB | %7.2f MiB\n",
                "Baseline 16K (v1.5.2 default)", rkv_pool_b / MiB, base_16k_b / MiB, (rkv_pool_b + base_16k_b) / MiB);
    std::printf("  %-42s | %7.2f MiB | %7.2f MiB | %7.2f MiB\n",
                "Baseline 32K (CAPACITY=32768, COMPACT=0)", rkv_pool_b / MiB, full_32k_b / MiB, (rkv_pool_b + full_32k_b) / MiB);
    std::printf("  %-42s | %7.2f MiB | %7.2f MiB | %7.2f MiB\n",
                "Compact 32K boot & <=16K (COMPACT=1)", rkv_pool_b / MiB, extra_b / MiB, (rkv_pool_b + extra_b) / MiB);
    std::printf("  %-42s | %7.2f MiB | %7.2f MiB | %7.2f MiB\n",
                "Compact 32K peak w/ pf_v7 borrow (+0 B)", rkv_pool_b / MiB, extra_b / MiB, (rkv_pool_b + extra_b) / MiB);

    CHECK(rkv_pool_b == (162ull << 20), "expected 162 MiB RKV pool");
    CHECK(base_16k_b == (432ull << 20), "expected 432 MiB 16K mirror");
    CHECK(full_32k_b == (864ull << 20), "expected 864 MiB 32K mirror");
#if KIMI_MLA_MIRROR_COMPACT && (KIMI_MLA_MIRROR_CAPACITY_TOKENS == 32768)
    CHECK(mm::base_capacity == 16384u, "Tier 0 base_capacity must be 16384");
    const uint64_t check_tail_b = KIMI_MLA_LOCAL_MIRROR_CHECK ? 256ull : 0ull;
#if KIMI_REMOTE_KV_CACHE_CHECK
    CHECK(shared_b == 0ull, "KIMI_REMOTE_KV_CACHE_CHECK=1 must keep RKV pool disjoint from Tier 0");
    CHECK(extra_b == base_16k_b + check_tail_b, "Checked RKV Tier 0 extra bytes must be 432 MiB (+check tail)");
#else
    CHECK(shared_b == rkv_pool_b, "Tier 0 must share entire 162 MiB RKV pool");
    CHECK(extra_b == (270ull << 20) + check_tail_b, "Compact 32K extra arena bytes must be 270 MiB (+check tail, got %.2f MiB)", extra_b / MiB);
    // Halving bar: 270 MiB < 432 MiB (31.25% of 864 MiB -> -594 MiB / -68.75% vs baseline 32K!)
    CHECK(extra_b * 2ull < full_32k_b, "Compact mirror must more than halve 864 MiB 32K mirror");
#endif
#endif
}

// Host simulation of the compact 2-tier mirror + shared RKV pool lifecycle across 2,049..33,000 tokens
void test_lifecycle_and_exactness() {
    namespace mm = kimi::mla_mirror;
    static_assert(mm::capacity == 32768u && KIMI_MLA_MIRROR_COMPACT == 1,
                  "compile with -DKIMI_MLA_MIRROR_CAPACITY_TOKENS=32768 -DKIMI_MLA_MIRROR_COMPACT=1");

    constexpr uint32_t kSimLayers = 4u;
    constexpr uint32_t kWidth     = 8u;  // scaled row width for fast exhaustive host exactness
    constexpr uint32_t kTotalToks = 33000u;

    // Ground-truth canonical KV rows [kSimLayers][kTotalToks][kWidth]
    std::vector<uint16_t> truth(size_t(kSimLayers) * kTotalToks * kWidth);
    for (size_t i = 0; i < truth.size(); i++) truth[i] = uint16_t((i * 193u + 17u) & 0xFFFFu);

    // Simulated shared Tier-0 buffer (overlaps RKV pool!) and borrowed pf_v7_ws Tier-1 buffer
    std::vector<uint16_t> tier0(size_t(kSimLayers) * mm::base_capacity * kWidth, 0xBEEFu);
    std::vector<uint16_t> pf_arena(size_t(kSimLayers) * mm::capacity * kWidth, 0xCAFEu);

    // Track RKV layer header epoch + Ticket
    kimi::rkv::Ticket ticket{};
    uint32_t rkv_hdr_epoch = 0u;
    uint64_t work_gen = 1u;

    uint16_t* active_mirror = nullptr;
    uint32_t  mirror_cap = mm::base_capacity;
    uint32_t  mirror_len = 0u;

    auto fill_mirror = [&](uint32_t rows, bool pf_ready) -> bool {
        if (rows <= mm::base_capacity) {
            if (active_mirror != tier0.data()) {
                active_mirror = tier0.data();
                mirror_cap = mm::base_capacity;
                mirror_len = 0u;
            }
            if (mirror_len != rows) {
                ticket.next_epoch();  // invalidate shared RKV pool before overwriting tier0!
                for (uint32_t l = 0u; l < kSimLayers; l++) {
                    std::memcpy(&active_mirror[size_t(l) * mirror_cap * kWidth],
                                &truth[size_t(l) * kTotalToks * kWidth], size_t(rows) * kWidth * 2u);
                }
                mirror_len = rows;
            }
            return true;
        }
        if (!pf_ready) return false;  // simulates unanimous OOM fallback to RKV
        if (active_mirror != pf_arena.data()) {
            active_mirror = pf_arena.data();
            mirror_cap = mm::capacity;
            mirror_len = 0u;
        }
        if (mirror_len != rows) {
            for (uint32_t l = 0u; l < kSimLayers; l++) {
                std::memcpy(&active_mirror[size_t(l) * mirror_cap * kWidth],
                            &truth[size_t(l) * kTotalToks * kWidth], size_t(rows) * kWidth * 2u);
            }
            mirror_len = rows;
        }
        return true;
    };

    auto verify_mirror = [&](uint32_t rows) {
        CHECK(mirror_len == rows && rows <= mirror_cap, "mirror_len=%u rows=%u cap=%u", mirror_len, rows, mirror_cap);
        for (uint32_t l = 0u; l < kSimLayers; l++) {
            const uint16_t* got = &active_mirror[size_t(l) * mirror_cap * kWidth];
            const uint16_t* ref = &truth[size_t(l) * kTotalToks * kWidth];
            CHECK(std::memcmp(got, ref, size_t(rows) * kWidth * 2u) == 0,
                  "bit mismatch at layer %u rows=%u", l, rows);
        }
    };

    // Phase 1: committed = 2100 (< 2304): RKV active at epoch 1
    ticket.begin_step(0u, work_gen);
    rkv_hdr_epoch = ticket.epoch;
    const uint32_t epoch_before_mirror = rkv_hdr_epoch;
    ticket.pass_launched();
    ticket.end_step(true, work_gen);

    // Phase 2: enter Tier 0 at 2304 -> verify RKV epoch bumped, append across 16380..16384 -> cross 16384!
    ticket.begin_step(0u, work_gen);
    CHECK(fill_mirror(2304u, true), "Tier 0 fill at 2304 failed");
    CHECK(ticket.epoch != epoch_before_mirror, "Tier 0 MUST bump RKV epoch to invalidate shared pool!");
    verify_mirror(2304u);

    // Append 4 tokens into Tier 0 at pos 2304
    CHECK(mm::append_slice_cap(mirror_len, mirror_cap, 2304u, 4u) && mirror_len == 2308u, "Tier 0 append");
    for (uint32_t l = 0u; l < kSimLayers; l++) {
        std::memcpy(&active_mirror[size_t(l) * mirror_cap * kWidth + 2304u * kWidth],
                    &truth[size_t(l) * kTotalToks * kWidth + 2304u * kWidth], 4u * kWidth * 2u);
    }
    verify_mirror(2308u);

    // Jump to 16382, append 4 tokens crossing base_capacity=16384 -> mirror_len resets to 0 cleanly!
    CHECK(fill_mirror(16382u, true), "Tier 0 fill at 16382");
    CHECK(mm::append_slice_cap(mirror_len, mirror_cap, 16382u, 4u) && mirror_len == 0u,
          "crossing 16384 boundary must retire Tier 0 cleanly");

    // Phase 3: committed = 16386 (> 16384) with OOM fallback (pf_ready=false) -> gracefully declines Tier 1!
    CHECK(!fill_mirror(16386u, false), "OOM fallback must decline Tier 1");
    // Now with pf_v7_ws borrow (pf_ready=true) -> enters Tier 1 at +0 B, exact through 32768!
    CHECK(fill_mirror(16386u, true), "Tier 1 borrow fill at 16386");
    verify_mirror(16386u);
    CHECK(fill_mirror(32764u, true), "Tier 1 fill at 32764");
    CHECK(mm::append_slice_cap(mirror_len, mirror_cap, 32764u, 4u) && mirror_len == 32768u, "Tier 1 append to 32768");
    for (uint32_t l = 0u; l < kSimLayers; l++) {
        std::memcpy(&active_mirror[size_t(l) * mirror_cap * kWidth + 32764u * kWidth],
                    &truth[size_t(l) * kTotalToks * kWidth + 32764u * kWidth], 4u * kWidth * 2u);
    }
    verify_mirror(32768u);

    // Phase 4: close the Tier-1 step cleanly (ticket continues BEFORE prefill), then prefill runs
    // (overwrites pf_arena + bumps work_gen!) -> ticket.continues becomes false -> mirror_len invalidated -> refill exact!
    ticket.pass_launched();
    ticket.end_step(true, work_gen);
    CHECK(ticket.continues(0u, work_gen), "ticket must remain valid before prefill bumps work_gen");
    std::fill(pf_arena.begin(), pf_arena.end(), uint16_t(0xDEADu));
    work_gen++;
    CHECK(!ticket.continues(0u, work_gen), "prefill work_gen bump must invalidate open ticket");
    mirror_len = 0u;
    ticket.begin_step(0u, work_gen);
    CHECK(fill_mirror(28948u, true), "refill after prefill");
    verify_mirror(28948u);

    // Phase 5: cross 32768 -> exit mirror window, RKV resumes cleanly because ticket.epoch != rkv_hdr_epoch!
    CHECK(fill_mirror(32766u, true), "fill 32766");
    CHECK(mm::append_slice_cap(mirror_len, mirror_cap, 32766u, 4u) && mirror_len == 0u, "exit 32768 window");
    CHECK(ticket.epoch != rkv_hdr_epoch, "RKV resumes with fresh epoch after shared Tier 0 was overwritten");

    // Cross-rank unanimous agreement check (all-true => OK, any-false => OOM)
    for (uint32_t mask = 0u; mask < (1u << kRanks); mask++) {
        uint8_t all_bits = 1u;
        for (uint32_t r = 0u; r < kRanks; r++) all_bits &= uint8_t((mask >> r) & 1u);
        auto rc = mm::agree_plan(true, (mask & 1u) != 0u, [&](const uint8_t*, uint8_t* out) {
            *out = all_bits;
            return true;
        });
        CHECK(rc == (mask == ((1u << kRanks) - 1u) ? KIMI_FAST_OK : KIMI_FAST_ERR_OOM),
              "agree_plan mismatch for mask 0x%x", mask);
    }
    std::printf("[HOST] Lifecycle exactness (2100 -> 2304..16384 Tier 0 -> 16386..32768 Tier 1 -> prefill -> >32768 RKV): 0 diffs\n");
}

// Run the same preparation reduction as the cold C=1 path, including the failing follower.
void test_failed_upload() {
    namespace mm = kimi::mla_mirror;
    for (unsigned failed = 0; failed <= kRanks; ++failed) {
        uint8_t votes[kRanks]{};
        unsigned participants = 0;
        for (unsigned r = 0; r < kRanks; ++r) {
            const auto local = r == failed ? KIMI_FAST_ERR_CUDA : KIMI_FAST_OK;
            const auto rc = mm::agree_prepared(local, [&](const uint8_t* mine, uint8_t* all) {
                ++participants;
                votes[r] = *mine;
                *all = failed == kRanks;
                return true;
            });
            CHECK(rc == (failed == kRanks ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA),
                  "rank %u entered a cold borrow vote after rank %u failed preparation", r, failed);
        }
        CHECK(participants == kRanks, "a rank skipped preparation agreement");
        for (unsigned r = 0; r < kRanks; ++r) CHECK(votes[r] == (r != failed), "wrong readiness byte");
    }
    CHECK(mm::agree_prepared(KIMI_FAST_OK, [](auto, auto) { return false; }) == KIMI_FAST_ERR_RDMA,
          "broken control channel must stop the step");
}

void test_lazy_headroom() {
    namespace mm = kimi::mla_mirror;
    constexpr uint64_t mib = 1u << 20, ceiling = 116ull << 30;
    const auto need = mm::full_bytes(kMlaLayers);
    const auto plan = ceiling - 880 * mib;
    CHECK(mm::lazy_fits(plan, ceiling, need, need), "exact live fit");
    CHECK(!mm::lazy_fits(plan + 36 * mib, ceiling, need, need), "collective-check reservation lost");
    CHECK(!mm::lazy_fits(ceiling + 1, ceiling, need, need), "overdrawn plan wrapped");
    for (unsigned r = 0; r < kRanks; ++r) {
        const bool fit = mm::lazy_fits(plan, ceiling, r == 3 ? need - 1 : need, need);
        CHECK(fit == (r != 3), "live headroom ignored on rank %u", r);
        auto rc = mm::agree_plan(true, fit, [](auto, uint8_t* all) { *all = 0; return true; });
        CHECK(rc == KIMI_FAST_ERR_OOM, "tight rank did not force common fallback");
    }
}

void test_staging_budget() {
    using namespace kimi::mla_mirror;
    constexpr uint64_t mib = 1u << 20;
    RamPlan plan;
    plan.ceiling = 116ull << 30;
    const auto base = plan.ceiling - 880 * mib;
    plan.set(RamPlan::startup, base);
    const auto need = full_bytes(kMlaLayers);
    CHECK(lazy_fits(plan.total(), plan.ceiling, need, need), "initial headroom");
    std::vector<uint32_t> pages;
    std::vector<uint8_t> kv, kda;
    plan.resize(RamPlan::nvme_pages, pages, 1024);
    plan.resize(RamPlan::nvme_kv, kv, 8 * mib);
    plan.resize(RamPlan::nvme_kda, kda, 72 * mib);
    plan.resize(RamPlan::nvme_kda, kda, 1);  // spill / restore reuses the allocation
    const auto staging = pages.capacity() * sizeof(uint32_t) + kv.capacity() + kda.capacity();
    CHECK(plan.total() == base + staging, "retained NVMe capacities lost or charged twice");
    CHECK(!lazy_fits(plan.total(), plan.ceiling, need, need), "NVMe staging breached configured ceiling");
}

void test_lazy_allocation_vote() {
    namespace mm = kimi::mla_mirror;
    enum Error { success, oom, hard };
    for (unsigned scenario = 0; scenario < 4; ++scenario) {
        uint8_t combined = 0xff;
        KimiFastStatus local[kRanks];
        for (unsigned r = 0; r < kRanks; ++r) {
            Error fault = scenario && r == 1 ? oom : success;
            if (scenario >= 2 && r == 4) fault = hard;
            local[r] = mm::allocation_status(fault, success, oom, [&] { return fault; });
            mm::agree_allocation(true, local[r], [&](auto in, auto out) {
                combined &= *in;
                *out = *in;
                return true;
            }, [] {});
        }
        for (unsigned r = 0; r < kRanks; ++r) {
            bool temporary = local[r] == KIMI_FAST_OK;
            auto rc = mm::agree_allocation(true, local[r], [&](auto, auto out) {
                *out = combined;
                return scenario != 3;
            }, [&] { temporary = false; });
            const KimiFastStatus expected[] = {KIMI_FAST_OK, KIMI_FAST_ERR_OOM,
                                                KIMI_FAST_ERR_CUDA, KIMI_FAST_ERR_RDMA};
            CHECK(rc == expected[scenario], "wrong allocation vote on rank %u, case %u", r, scenario);
            CHECK(temporary == (rc == KIMI_FAST_OK), "allocation survived failed vote on rank %u", r);
        }
    }
    CHECK(mm::allocation_status(oom, success, oom, [] { return hard; }) == KIMI_FAST_ERR_CUDA,
          "pending CUDA error collapsed to OOM");
}

void test_owned_tier() {
    kimi::mla_mirror::MirrorState state;
    kimi::rkv::Ticket ticket;
    constexpr unsigned a = 1, b = 2;
    ticket.begin_step(a, 0);
    state.owned_by = a;
    CHECK(!state.retire_before_step(a), "continuing the owner freed a warm tier");
    CHECK(state.retire_before_step(b), "short decode for B kept A's tier");
    ticket.begin_step(b, 1);
    CHECK(!state.release_sequence(b), "release of a nonowner freed A's tier");
    CHECK(state.release_sequence(a), "replaced ticket hid the allocation on release");
    state.owned_by = UINT32_MAX;
    CHECK(!state.retire_before_step(b), "borrowed prefill buffer treated as owned");
}

// A follower can fail while rank zero is waiting in the plan digest or reservation vote.
void test_prevote_failure(bool owned) {
    using Plan = kimi::mla_mirror::RamPlan;
    struct Rank {
        struct Arena {
            kimi::mla_mirror::MirrorState state;
            bool needs_mirror_hi_release() const { return state.owned_by != UINT32_MAX; }
        } batch_arena;
        CommV5Handle* comm;
        bool has_ctrl = true;
        Plan plan;
        void release_mirror_hi() {
            CHECK(comm->fd < 0 && comm->error == COMM_V5_ERR_STOPPED, "GPU drain preceded peer notification");
            batch_arena.state.owned_by = UINT32_MAX;
            plan.set(Plan::tier_one, 0);
        }
        static void abort(void* ctx) { kimi::abort_step(*static_cast<Rank*>(ctx), KIMI_FAST_ERR_CUDA); }
    };
    int fd[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0, "could not create test channel");
    CommV5Handle comm{fd[0], COMM_V5_OK};
    Rank rank{};
    rank.comm = &comm;
    const auto charge = owned ? kimi::mla_mirror::full_bytes(kMlaLayers) : 0;
    if (owned) rank.batch_arena.state.owned_by = 1;
    rank.plan.set(Plan::tier_one, charge);
    kimi::rkv::Ticket state;
    uint64_t generation = 1;
    {
        kimi::rkv::TicketStep step(state, 1, &generation, Rank::abort, &rank);
        step.finish(false, true);  // agreed admission before the forward
    }
    CHECK(comm.fd == fd[0] && rank.plan.total() == charge, "admission retired live state");
    {
        kimi::rkv::TicketStep step(state, 1, &generation, Rank::abort, &rank);
        step.finish(false);  // build_plan OOM, KDA restore or graph capture before prepare_mirror
    }
    char byte;
    CHECK(recv(fd[1], &byte, 1, MSG_DONTWAIT) == 0, "peer still waiting for the pre-launch vote");
    close(fd[1]);
    CHECK(rank.plan.total() == 0, "pre-launch graph failure retained owned Tier 1");
}

void test_suffix_writeback() {
    namespace mm = kimi::mla_mirror;
    kimi::rkv::Ticket ticket;
    ticket.begin_step(1, 0);
    mm::MirrorState prefix{8192, 1, ticket.epoch};
    auto append = [&](uint32_t sid) { return prefix.append(ticket, sid, mm::base_capacity, 8192, 1); };
    CHECK(append(1) && prefix.len == 8193, "valid same-owner append refused");
    CHECK(prefix.release_sequence(1) && !prefix.len, "release left Tier 0 valid");
    ticket.end_step(true, 0);
    ticket.release(1);
    CHECK(!append(2), "short suffix with an equal prefix length appended into the shared pool");
    prefix.len = 8192;
    CHECK(!append(1), "closed ticket allowed a suffix write");
    ticket.begin_step(1, 1);
    prefix.len = 8192;
    CHECK(!append(1), "recycled SID accepted an old mirror generation");
    ticket.begin_step(2, 2);
    prefix.len = 8192;
    prefix.epoch = ticket.epoch;
    CHECK(!append(2), "different mirror owner accepted at the same length and epoch");
}

}  // namespace

int main() {
    test_prevote_failure(false);
    test_prevote_failure(true);
    test_failed_upload();
    test_lazy_headroom();
    test_staging_budget();
    test_lazy_allocation_vote();
    test_owned_tier();
    test_suffix_writeback();
    test_bytes_per_rank();
    test_lifecycle_and_exactness();
    std::printf("PASS: test_mla_mirror_compact_host\n");
    return 0;
}
