// test_remote_kv_cache_host.cpp — host model of the C=1 remote-KV delta cache (src/remote_kv_cache.h).
//
// The device plan is written as barrier-separated steps over (thread id, shared block, per-thread registers); this
// test runs the same step functions for all 1,024 threads of the CTA, step by step, so it exercises the kernel's own
// algorithm. Around it the test simulates the scheduler (page tables, page reuse after release, committed rows), the
// gather (owners send their current rows) and the engine's ticket rules, and checks:
//   1. exactness: for every attention input entry, the row the cache path presents equals the row today's path
//      gathers, over random sequences with switches, batched steps, failures, static-path steps, releases with page
//      reuse, flushes and unions larger than the pool;
//   2. the plan against a sequential reference of the policy (same keys, ages, slots, misses), K = 1, 2, 4;
//   3. the gather's wire bytes against the overlap probe's set-difference accounting on a synthetic ~80 % overlap
//      trace (K = 1, 2, 4);
//   4. negative controls: a cache that keeps its state across a release, or never changes its epoch, serves stale
//      rows on the same script (the checks above can see the failure they guard against).
// Build: make build/host/test_remote_kv_cache (g++, no CUDA).
#include "remote_kv_cache.h"
#include "longctx_ctrl.h"
#include "mla_local_mirror.h"
#include "../comm_v5/prefill_reservation.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <vector>

using namespace kimi::rkv;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (!(cond)) {                                         \
            g_fail++;                                          \
            if (g_fail <= 20) {                                \
                std::printf("  [FAIL] %s:%d: ", __FILE__, __LINE__); \
                std::printf(__VA_ARGS__);                      \
                std::printf("\n");                             \
            }                                                  \
        }                                                      \
    } while (0)

constexpr uint32_t kWorld     = 6u;
constexpr uint32_t kReplBit   = 0x40000000u;  // SCHED_PAGE_REPL_BIT
constexpr uint32_t kPageToks  = 256u;
constexpr uint32_t kReplPages = 8u;           // logical pages that get a replica (sched_internal.h)

uint64_t mix64(uint64_t x) {
    x ^= x >> 33u;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33u;
    x *= 0xc4ceb3fe1a85ec53ull;
    x ^= x >> 33u;
    return x;
}

void count_stop(void* ctx) { ++*static_cast<uint32_t*>(ctx); }

uint32_t page_owner(uint32_t gp, uint32_t lp) { return ((gp & kReplBit) ? lp : gp) % kWorld; }

uint64_t make_key(uint32_t gp, uint32_t lp, uint32_t off) {
    return (uint64_t(page_owner(gp, lp)) << 40u) | (uint64_t(gp) << 8u) | uint64_t(off);
}

// ---- Runs the device plan's steps for every thread of the CTA, in order (each step ends at a barrier). ----
template <class PlanT>
void emulate_plan(const PlanArgs& a) {
    auto sh = std::make_unique<typename PlanT::Shared>();
    std::vector<typename PlanT::Thread> th(kThreads);
    for (uint32_t s = 0u; s < PlanT::kNumSteps; s++) {
        if (!PlanT::step_used(s)) continue;
        for (uint32_t t = 0u; t < kThreads; t++) PlanT::step(s, t, a, *sh, th[t]);
    }
}

// ---- Scheduler model: physical pages, rows behind (page, offset), sequences. ----
struct Store {
    uint32_t next_gp = 0u, next_repl = 0u;
    std::vector<uint32_t> free_gp, free_repl;          // reused first-in first-out, so a released page comes back
    std::map<uint64_t, uint64_t> row;                  // (gp << 8 | off) -> committed row content
    uint32_t alloc(uint32_t lp) {
        std::vector<uint32_t>& fl = (lp < kReplPages) ? free_repl : free_gp;
        if (!fl.empty()) {
            const uint32_t gp = fl.front();
            fl.erase(fl.begin());
            return gp;
        }
        return (lp < kReplPages) ? (kReplBit | next_repl++) : next_gp++;
    }
};

struct Seq {
    uint32_t sid = 0u, incarnation = 0u, committed = 0u;
    std::vector<uint32_t> pages;  // logical page -> gp
};

void commit_tokens(Store& st, Seq& s, uint32_t n) {
    for (uint32_t k = 0u; k < n; k++) {
        const uint32_t pos = s.committed + k, lp = pos / kPageToks;
        if (lp >= s.pages.size()) s.pages.push_back(st.alloc(lp));
        st.row[(uint64_t(s.pages[lp]) << 8u) | (pos % kPageToks)] = mix64((uint64_t(s.incarnation) << 32u) ^ pos ^ 0x5bd1e995ull);
    }
    s.committed += n;
}

void release_seq(Store& st, Seq& s) {
    for (uint32_t lp = 0u; lp < s.pages.size(); lp++) {
        ((s.pages[lp] & kReplBit) ? st.free_repl : st.free_gp).push_back(s.pages[lp]);
    }
    s.pages.clear();
    s.committed = 0u;
}

uint64_t row_value(const Store& st, uint32_t layer, uint64_t key) {
    const uint64_t pk = (key & 0xFFFFFFFFFFull);  // gp << 8 | off
    auto it = st.row.find(pk);
    return mix64((it == st.row.end() ? 0xDEADull : it->second) + 0x9E3779B97F4A7C15ull * (layer + 1u));
}

// ---- Device memory of the cache for a few layers, as the arena lays it out. ----
template <class PlanT, uint32_t P>
struct DeviceModel {
    uint32_t layers;
    std::vector<LayerHdr> hdr;
    std::vector<uint64_t> keys;
    std::vector<uint32_t> ents;
    std::vector<uint64_t> miss_keys = std::vector<uint64_t>(kUniqueRows);
    std::vector<uint32_t> miss_rows = std::vector<uint32_t>(kUniqueRows);
    std::vector<uint32_t> miss_offs = std::vector<uint32_t>(kOwnerSlots), miss_cnts = std::vector<uint32_t>(kOwnerSlots);
    std::vector<uint32_t> miss_meta = std::vector<uint32_t>(kMetaWords);
    std::vector<uint32_t> row_of_u = std::vector<uint32_t>(P), kept_prefix = std::vector<uint32_t>(P + 1u);
    std::vector<uint64_t> kv;  // gathered_kv rows: [0, kUniqueRows) + layers * P (row contents)
    explicit DeviceModel(uint32_t n) : layers(n), hdr(n, LayerHdr{0u, 0u, 0u, 0u}), keys(size_t(n) * 2u * P),
                                       ents(size_t(n) * 2u * P), kv(kUniqueRows + size_t(n) * P, 0xBADull) {}
    PlanArgs args(uint32_t l, const uint64_t* u, const uint32_t* uu_meta, const uint32_t* offs, const uint32_t* cnts,
                  const uint32_t* epoch) {
        PlanArgs a{};
        a.u_keys = u; a.uu_meta = uu_meta; a.uu_offs = offs; a.uu_cnts = cnts; a.epoch = epoch;
        a.hdr = &hdr[l]; a.keys = keys.data() + size_t(l) * 2u * P; a.ents = ents.data() + size_t(l) * 2u * P;
        a.miss_keys = miss_keys.data(); a.miss_rows = miss_rows.data(); a.miss_offs = miss_offs.data();
        a.miss_cnts = miss_cnts.data(); a.miss_meta = miss_meta.data(); a.row_of_u = row_of_u.data();
        a.kept_prefix = kept_prefix.data(); a.kv_base = nullptr; a.row_base = kUniqueRows + l * P; a.world = kWorld;
        return a;
    }
};

// The union and the dedup kernel's owner partition for a list of keys.
struct Union {
    std::vector<uint64_t> keys;
    uint32_t meta[8] = {}, offs[8] = {}, cnts[8] = {};
    explicit Union(std::vector<uint64_t> k) : keys(std::move(k)) {
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        const uint32_t U = uint32_t(keys.size());
        uint32_t max_own = 0u;
        for (uint32_t r = 0u; r < 8u; r++) {
            uint32_t first = U, c = 0u;
            for (uint32_t u = 0u; u < U; u++) {
                if (key_owner(keys[u]) == r) {
                    if (c == 0u) first = u;
                    c++;
                }
            }
            offs[r] = c ? first : U;
            cnts[r] = c;
            max_own = std::max(max_own, c);
        }
        meta[0] = U;
        meta[1] = max_own;
        if (keys.empty()) keys.push_back(0u);  // keep data() valid
    }
    uint32_t size() const { return meta[0]; }
};

// Runs one layer's plan, the gather, the translation and the attention-input comparison. Returns the gather's busiest
// owner row count (the padded round size).
template <class PlanT, uint32_t P>
uint32_t run_layer(DeviceModel<PlanT, P>& dm, const Store& st, uint32_t l, const Union& un, uint32_t epoch,
                   const std::vector<std::vector<uint32_t>>& remap_in, bool* stale = nullptr, bool expect_exact = true) {
    PlanArgs a = dm.args(l, un.keys.data(), un.meta, un.offs, un.cnts, &epoch);
    emulate_plan<PlanT>(a);
    const uint32_t U = un.size();
    const uint32_t n_miss = dm.miss_meta[kMetaRows];
    const bool identity = dm.miss_meta[kMetaIdentity] != 0u;
    CHECK(identity == (U > P), "layer %u: identity path %d for U=%u P=%u", l, int(identity), U, P);
    CHECK(dm.miss_meta[kMetaUnion] == U, "layer %u: miss_meta union %u != %u", l, dm.miss_meta[kMetaUnion], U);
    // The miss list is sorted, owner-partitioned as the gather expects, and its busiest owner is miss_meta[1].
    uint32_t max_own = 0u, total = 0u;
    for (uint32_t r = 0u; r < 8u; r++) {
        const uint32_t c = dm.miss_cnts[r];
        for (uint32_t j = 0u; j < c; j++) {
            CHECK(key_owner(dm.miss_keys[dm.miss_offs[r] + j]) == r, "layer %u: miss owner partition", l);
        }
        max_own = std::max(max_own, c);
        total += c;
    }
    CHECK(total == n_miss && max_own == dm.miss_meta[kMetaMaxOwner], "layer %u: miss counts %u/%u max %u/%u", l,
          total, n_miss, max_own, dm.miss_meta[kMetaMaxOwner]);
    for (uint32_t i = 1u; i < n_miss; i++) CHECK(dm.miss_keys[i - 1u] < dm.miss_keys[i], "layer %u: miss order", l);
    // Gather: every owner sends the row it holds now, into the planned row.
    for (uint32_t i = 0u; i < n_miss; i++) {
        const uint32_t row = dm.miss_rows[i];
        CHECK(identity ? (row == i) : (row >= kUniqueRows + l * P && row < kUniqueRows + (l + 1u) * P),
              "layer %u: miss row %u out of the layer's pool", l, row);
        dm.kv[row] = row_value(st, l, dm.miss_keys[i]);
    }
    // Translation and attention input: every committed entry must read the row today's path would have gathered.
    for (const auto& row_sel : remap_in) {
        for (uint32_t v : row_sel) {
            const uint32_t t = identity ? v : translate_slot(v, U, dm.row_of_u.data());
            if ((v & kStagedBit) != 0u) {
                CHECK(t == v, "staged / invalid entry changed");
                continue;
            }
            const uint64_t want = row_value(st, l, un.keys[v]);
            const uint64_t got  = dm.kv[t];
            if (got != want) {
                if (stale) *stale = true;
                if (expect_exact) CHECK(false, "layer %u: entry %u reads row %u: stale or wrong content", l, v, t);
            }
        }
    }
    return dm.miss_meta[kMetaMaxOwner];
}

// Selections of `rows` verify rows over a union: indices into the union plus some staged / invalid entries.
std::vector<std::vector<uint32_t>> make_remap(std::mt19937_64& rng, uint32_t U, uint32_t rows) {
    std::vector<std::vector<uint32_t>> out(rows);
    for (uint32_t r = 0u; r < rows; r++) {
        for (uint32_t k = 0u; k < std::min<uint32_t>(U, 300u); k++) out[r].push_back(uint32_t(rng() % std::max(U, 1u)));
        out[r].push_back(kStagedBit | r);
        out[r].push_back(0xFFFFFFFFu);
    }
    if (U > 0u) out[0].push_back(U - 1u);
    return out;
}

// Union positions for one layer: about `keep` of the previous positions plus new committed positions.
std::vector<uint32_t> next_positions(std::mt19937_64& rng, const std::vector<uint32_t>& prev, uint32_t committed,
                                     uint32_t target, double keep) {
    std::set<uint32_t> s;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    for (uint32_t p : prev) {
        if (p < committed && uni(rng) < keep) s.insert(p);
    }
    const uint32_t want = std::min(target, committed);
    while (s.size() < want) s.insert(uint32_t(rng() % committed));
    return std::vector<uint32_t>(s.begin(), s.end());
}

Union union_of(const Seq& s, const std::vector<uint32_t>& pos) {
    std::vector<uint64_t> k;
    k.reserve(pos.size());
    for (uint32_t p : pos) k.push_back(make_key(s.pages[p / kPageToks], p / kPageToks, p % kPageToks));
    return Union(std::move(k));
}

// ---- 1 + 4: random event script through the engine's ticket rules. ----
// engine: the engine's rules. no_release_rule: neither the ticket release nor the header clear at release.
// never_flush: one epoch for ever, no header clear. epoch_repeats: one epoch for ever (every epoch value repeats) and no
// ticket release, but the headers are cleared at release, which alone must keep a reused page from serving old rows.
enum class TicketMode { engine, no_release_rule, never_flush, epoch_repeats };

struct ScriptResult {
    uint64_t entries = 0u;
    bool     stale   = false;
    uint32_t identity_layers = 0u, flushes = 0u, steps = 0u;
};

template <uint32_t K, uint32_t P>
ScriptResult run_script(uint64_t seed, TicketMode mode, bool expect_exact) {
    using PlanT = Plan<K, P>;
    constexpr uint32_t kLayers = 3u;
    std::mt19937_64 rng(seed);
    Store st;
    DeviceModel<PlanT, P> dm(kLayers);
    Ticket ticket;
    uint64_t work_gen = 0u;
    Seq seqs[2];
    for (uint32_t i = 0u; i < 2u; i++) {
        seqs[i].sid = i;
        seqs[i].incarnation = i + 1u;
        commit_tokens(st, seqs[i], 2300u + uint32_t(rng() % 3000u));
        work_gen++;  // prefill touches the working state
    }
    std::vector<uint32_t> prev_pos[2][kLayers];
    ScriptResult res;
    uint32_t cur = 0u, next_incarnation = 3u, last_epoch = 0u;
    for (uint32_t step = 0u; step < 260u; step++) {
        const uint32_t ev = uint32_t(rng() % 100u);
        if (ev < 6u) {
            cur ^= 1u;  // sequence switch: the next C=1 step serves the other sequence
        } else if (ev < 10u) {
            work_gen++;  // batched step / wide copy / single-session call: touches the working state
            commit_tokens(st, seqs[cur], 1u + uint32_t(rng() % 3u));
        } else if (ev < 15u) {
            // Release and re-acquire with the same id: the pages come back with other rows. With `fresh_prefill`
            // false, nothing touches the working state before the new incarnation's first C=1 step (a fully cached
            // prompt), which only the release rule catches.
            Seq& s = seqs[cur];
            if (mode == TicketMode::engine) ticket.release(s.sid);
            if (mode == TicketMode::engine || mode == TicketMode::epoch_repeats) {
                for (auto& h : dm.hdr) h = LayerHdr{0u, 0u, 0u, 0u};
            }
            const std::vector<uint32_t> old_pos[kLayers] = {prev_pos[cur][0], prev_pos[cur][1], prev_pos[cur][2]};
            const uint32_t old_len = s.committed;
            release_seq(st, s);
            s.incarnation = next_incarnation++;
            commit_tokens(st, s, old_len);
            const bool fresh_prefill = (rng() % 2u) == 0u;
            if (fresh_prefill) work_gen++;
            for (uint32_t l = 0u; l < kLayers; l++) prev_pos[cur][l] = old_pos[l];
            continue;
        }
        Seq& s = seqs[cur];
        uint32_t stops = 0u;
        TicketStep scope(ticket, s.sid, &work_gen, count_stop, &stops);
        work_gen++;  // exec_verify_local
        const uint32_t rows = 1u + uint32_t(rng() % 8u);
        const bool static_path = (rng() % 50u) == 0u;
        const bool fail = (rng() % 40u) == 0u;
        if (!static_path) {
            uint32_t epoch = ticket.pass_epoch(s.sid);
            if (mode == TicketMode::never_flush || mode == TicketMode::epoch_repeats) epoch = 1u;
            if (epoch != last_epoch) res.flushes++;
            last_epoch = epoch;
            for (uint32_t l = 0u; l < kLayers; l++) {
                const bool big = (rng() % 25u) == 0u;
                const uint32_t target = big ? std::min<uint32_t>(s.committed, P + 1u + uint32_t(rng() % 500u))
                                            : std::min<uint32_t>(P - 64u, 600u + uint32_t(rng() % 900u) * (l + 1u));
                prev_pos[cur][l] = next_positions(rng, prev_pos[cur][l], s.committed, target, 0.8);
                const Union un = union_of(s, prev_pos[cur][l]);
                const auto remap = make_remap(rng, un.size(), rows);
                bool stale = false;
                run_layer<PlanT, P>(dm, st, l, un, epoch, remap, &stale, expect_exact);
                res.stale = res.stale || stale;
                res.identity_layers += (dm.miss_meta[kMetaIdentity] != 0u) ? 1u : 0u;
                for (const auto& r : remap) res.entries += r.size();
            }
            ticket.pass_launched();
        }
        work_gen++;  // exec_commit_local
        commit_tokens(st, s, fail ? 0u : (1u + uint32_t(rng() % 4u)));
        scope.finish(!fail);
        res.steps++;
    }
    return res;
}

// ---- 2: sequential reference of the policy, compared with the plan's state, slots and misses. ----
struct RefEntry {
    uint64_t key;
    uint32_t slot, age;
};

template <uint32_t K, uint32_t P>
void test_reference(uint64_t seed) {
    using PlanT = Plan<K, P>;
    std::mt19937_64 rng(seed);
    DeviceModel<PlanT, P> dm(1u);
    std::vector<RefEntry> ref;  // sorted by key
    uint32_t epoch = 7u;
    std::set<uint64_t> universe_used;
    uint32_t steps_checked = 0u, evicting_steps = 0u, flush_steps = 0u;
    std::vector<uint64_t> prev;
    for (uint32_t step = 0u; step < 120u; step++) {
        if (rng() % 30u == 0u) {
            epoch++;
            ref.clear();
            flush_steps++;
        }
        // Keys over a universe of 3 * P to make the policy evict; occasionally more than P keys.
        const uint32_t target = (rng() % 20u == 0u) ? (P + 1u + uint32_t(rng() % 300u)) : (P / 4u + uint32_t(rng() % (P / 2u)));
        std::set<uint64_t> s;
        for (uint64_t k : prev) {
            if (rng() % 10u < 8u) s.insert(k);
        }
        while (s.size() < target) {
            const uint32_t gp = uint32_t(rng() % 64u), off = uint32_t(rng() % 256u);
            s.insert(make_key(gp, gp, off));
        }
        std::vector<uint64_t> keys(s.begin(), s.end());
        if (keys.size() > target) keys.resize(target);
        prev = keys;
        Union un(keys);
        const uint32_t U = un.size();
        PlanArgs a = dm.args(0u, un.keys.data(), un.meta, un.offs, un.cnts, &epoch);
        emulate_plan<PlanT>(a);
        // Reference.
        std::vector<RefEntry> next;
        std::vector<uint64_t> ref_miss;
        std::vector<uint32_t> ref_miss_slot;
        if (U > P) {
            ref.clear();
            CHECK(dm.miss_meta[kMetaIdentity] == 1u && dm.hdr[0].n == 0u, "reference: overflow handling");
            continue;
        }
        std::vector<bool> used(P, false);
        std::vector<RefEntry> cands;
        size_t j = 0u;
        std::vector<uint32_t> slot_of(U, kNoSlot);
        for (uint32_t u = 0u; u < U; u++) {
            while (j < ref.size() && ref[j].key < un.keys[u]) j++;
            if (j < ref.size() && ref[j].key == un.keys[u]) {
                slot_of[u] = ref[j].slot;
                used[ref[j].slot] = true;
            }
        }
        for (const RefEntry& e : ref) {
            if (!std::binary_search(un.keys.begin(), un.keys.begin() + U, e.key) && e.age + 1u < K) {
                cands.push_back(RefEntry{e.key, e.slot, e.age + 1u});
            }
        }
        std::stable_sort(cands.begin(), cands.end(), [](const RefEntry& x, const RefEntry& y) {
            return x.age != y.age ? x.age < y.age : x.key < y.key;
        });
        if (cands.size() > P - U) {
            cands.resize(P - U);
            evicting_steps++;
        }
        for (const RefEntry& c : cands) used[c.slot] = true;
        uint32_t free_cursor = 0u;
        for (uint32_t u = 0u; u < U; u++) {
            if (slot_of[u] == kNoSlot) {
                while (used[free_cursor]) free_cursor++;
                slot_of[u] = free_cursor++;
                ref_miss.push_back(un.keys[u]);
                ref_miss_slot.push_back(slot_of[u]);
            }
            next.push_back(RefEntry{un.keys[u], slot_of[u], 0u});
        }
        for (const RefEntry& c : cands) next.push_back(c);
        std::sort(next.begin(), next.end(), [](const RefEntry& x, const RefEntry& y) { return x.key < y.key; });
        ref = next;
        // Compare.
        const LayerHdr& h = dm.hdr[0];
        CHECK(h.n == ref.size(), "reference K=%u P=%u step %u: state size %u != %zu", K, P, step, h.n, ref.size());
        const uint64_t* nk = dm.keys.data() + size_t(h.parity) * P;
        const uint32_t* ne = dm.ents.data() + size_t(h.parity) * P;
        for (uint32_t i = 0u; i < std::min<uint32_t>(h.n, uint32_t(ref.size())); i++) {
            CHECK(nk[i] == ref[i].key && entry_slot(ne[i]) == ref[i].slot && entry_age(ne[i]) == ref[i].age,
                  "reference K=%u P=%u step %u: entry %u differs", K, P, step, i);
        }
        CHECK(dm.miss_meta[kMetaRows] == ref_miss.size(), "reference: miss count");
        for (uint32_t i = 0u; i < std::min<uint32_t>(dm.miss_meta[kMetaRows], uint32_t(ref_miss.size())); i++) {
            CHECK(dm.miss_keys[i] == ref_miss[i] && dm.miss_rows[i] == kUniqueRows + ref_miss_slot[i],
                  "reference: miss %u", i);
        }
        for (uint32_t u = 0u; u < U; u++) CHECK(dm.row_of_u[u] == kUniqueRows + slot_of[u], "reference: row_of_u");
        steps_checked++;
    }
    std::printf("  K=%u P=%u: %u steps match the reference (%u evicting, %u flushes)\n", K, P, steps_checked,
                evicting_steps, flush_steps);
}

// ---- 3: wire bytes against the probe's set-difference accounting (H_k = union of the last k unions). ----
template <uint32_t K>
void test_bytes(uint64_t seed) {
    using PlanT = Plan<K, kPoolRows>;
    constexpr uint32_t kLayers = 4u;
    std::mt19937_64 rng(seed);
    Store st;
    Seq s;
    s.incarnation = 1u;
    commit_tokens(st, s, 40000u);
    DeviceModel<PlanT, kPoolRows> dm(kLayers);
    std::vector<uint32_t> pos[kLayers];
    std::vector<std::set<uint64_t>> hist[kLayers];
    uint64_t probe_today = 0u, probe_delta = 0u, cache_delta = 0u, overlap_num = 0u, overlap_den = 0u;
    const uint32_t epoch = 1u;
    for (uint32_t step = 0u; step < 200u; step++) {
        for (uint32_t l = 0u; l < kLayers; l++) {
            pos[l] = next_positions(rng, pos[l], s.committed, 1400u + uint32_t(rng() % 600u), 0.8);
            const Union un = union_of(s, pos[l]);
            const uint32_t got_max = run_layer<PlanT, kPoolRows>(dm, st, l, un, epoch, {});
            // Probe accounting.
            std::set<uint64_t> h;
            for (uint32_t k = 0u; k < K && k < hist[l].size(); k++) h.insert(hist[l][hist[l].size() - 1u - k].begin(), hist[l][hist[l].size() - 1u - k].end());
            uint32_t new_own[8] = {}, max_new = 0u;
            for (uint32_t u = 0u; u < un.size(); u++) {
                const bool cached = h.count(un.keys[u]) != 0u;
                if (!cached) max_new = std::max(max_new, ++new_own[key_owner(un.keys[u])]);
                overlap_num += cached ? 1u : 0u;
            }
            overlap_den += un.size();
            CHECK(got_max == max_new, "bytes K=%u step %u layer %u: busiest-owner misses %u != probe %u", K, step, l,
                  got_max, max_new);
            CHECK(dm.hdr[l].n == [&] { std::set<uint64_t> a = h; a.insert(un.keys.begin(), un.keys.begin() + un.size());
                                       if (K == 1u) return uint32_t(un.size());
                                       std::set<uint64_t> b; for (uint32_t k = 0u; k + 1u < K && k < hist[l].size(); k++)
                                           b.insert(hist[l][hist[l].size() - 1u - k].begin(), hist[l][hist[l].size() - 1u - k].end());
                                       b.insert(un.keys.begin(), un.keys.begin() + un.size()); return uint32_t(b.size()); }(),
                  "bytes K=%u: state is not the union of the last K unions", K);
            hist[l].push_back(std::set<uint64_t>(un.keys.begin(), un.keys.begin() + un.size()));
            probe_today += padded_wire_bytes(un.meta[1], kWorld);
            probe_delta += padded_wire_bytes(max_new, kWorld);
            cache_delta += padded_wire_bytes(got_max, kWorld);
        }
    }
    CHECK(probe_delta == cache_delta, "bytes K=%u: totals differ", K);
    std::printf("  K=%u: overlap %.1f %%, padded wire per rank %.2f MB today -> %.2f MB (probe accounting %.2f MB)\n",
                K, 100.0 * double(overlap_num) / double(overlap_den), double(probe_today) / 1e6,
                double(cache_delta) / 1e6, double(probe_delta) / 1e6);
}

// ---- 5: the check build's comparison (engine_batch.cu rkv_check_*), with deliberate faults. ----
enum class Fault { none, corrupt_hit_row, miss_to_wrong_row, identity_wrong_row, corrupt_row0 };

struct CheckResult {
    uint64_t entries = 0u, entry_bad = 0u, rows = 0u, row_bad = 0u;
};

// One layer: plan, gather (with an optional fault), translation, then the check against a reference gathered into
// separate scratch (`separate_ref`), or into the same rows [0, U) as the check build first did.
template <uint32_t P>
CheckResult checked_layer(DeviceModel<Plan<1u, P>, P>& dm, const Store& st, const Union& un, uint32_t epoch,
                          const std::vector<std::vector<uint32_t>>& remap, Fault fault, bool separate_ref) {
    PlanArgs a = dm.args(0u, un.keys.data(), un.meta, un.offs, un.cnts, &epoch);
    emulate_plan<Plan<1u, P>>(a);
    const uint32_t U = un.size(), n_miss = dm.miss_meta[kMetaRows];
    const bool identity = dm.miss_meta[kMetaIdentity] != 0u;
    for (uint32_t i = 0u; i < n_miss; i++) {
        uint32_t row = dm.miss_rows[i];
        if ((fault == Fault::miss_to_wrong_row && !identity && i == n_miss / 2u) ||
            (fault == Fault::identity_wrong_row && identity && i == U / 2u)) {
            row += 1u;  // a destination bug: the row lands next to its planned row
        }
        dm.kv[row] = row_value(st, 0u, dm.miss_keys[i]);
    }
    std::vector<uint64_t> ref(U);
    for (uint32_t u = 0u; u < U; u++) ref[u] = row_value(st, 0u, un.keys[u]);
    if (!separate_ref) {
        for (uint32_t u = 0u; u < U; u++) dm.kv[u] = ref[u];  // reference written over rows [0, U)
    }
    if (fault == Fault::corrupt_hit_row && !identity && n_miss < U) {
        for (uint32_t u = 0u; u < U; u++) {
            if (std::find(dm.miss_keys.begin(), dm.miss_keys.begin() + n_miss, un.keys[u]) ==
                dm.miss_keys.begin() + n_miss) {
                dm.kv[dm.row_of_u[u]] ^= 1u;  // a pool row served from an earlier step went bad
                break;
            }
        }
    }
    if (fault == Fault::corrupt_row0 && U > 0u) dm.kv[check_union_row(0u, identity, dm.row_of_u.data())] ^= 1u;
    CheckResult res;
    const uint32_t pool_lo = kUniqueRows;
    for (const auto& row_sel : remap) {
        for (uint32_t v : row_sel) {
            const uint32_t t = identity ? v : translate_slot(v, U, dm.row_of_u.data());
            const uint32_t cls = check_entry(v, t, U, identity, pool_lo);
            const bool bad = (cls == kCheckEntryBad) || (cls == kCheckEntryCompare && dm.kv[t] != ref[v]);
            res.entries++;
            res.entry_bad += bad ? 1u : 0u;
        }
    }
    for (uint32_t u = 0u; u < U; u++) {
        const uint32_t row = check_union_row(u, identity, dm.row_of_u.data());
        const bool out = !identity && (row < pool_lo || row >= pool_lo + P);
        res.rows++;
        res.row_bad += (out || dm.kv[row] != ref[u]) ? 1u : 0u;
    }
    return res;
}

void test_check_model() {
    constexpr uint32_t P = 1024u;
    std::mt19937_64 rng(31u);
    Store st;
    Seq s;
    s.incarnation = 1u;
    commit_tokens(st, s, 6000u);
    struct Case { const char* name; Fault fault; bool big; bool separate; bool expect_report; };
    const Case cases[] = {
        {"clean, cache path", Fault::none, false, true, false},
        {"clean, identity path", Fault::none, true, true, false},
        {"corrupted hit row", Fault::corrupt_hit_row, false, true, true},
        {"miss gathered to a wrong row", Fault::miss_to_wrong_row, false, true, true},
        {"identity path, wrong row", Fault::identity_wrong_row, true, true, true},
        {"positive control (row of union key 0), cache path", Fault::corrupt_row0, false, true, true},
        {"positive control (row of union key 0), identity path", Fault::corrupt_row0, true, true, true},
        {"identity path, wrong row, reference over rows [0, U)", Fault::identity_wrong_row, true, false, false},
    };
    for (const Case& c : cases) {
        DeviceModel<Plan<1u, P>, P> dm(1u);
        std::vector<uint32_t> pos;
        CheckResult last;
        for (uint32_t step = 0u; step < 4u; step++) {  // warm the cache, the fault lands on the last step
            const uint32_t target = (c.big && step == 3u) ? P + 200u : 700u;
            pos = next_positions(rng, pos, s.committed, target, 0.8);
            const Union un = union_of(s, pos);
            last = checked_layer<P>(dm, st, un, 1u, make_remap(rng, un.size(), 4u), (step == 3u) ? c.fault : Fault::none,
                                    c.separate);
        }
        const bool reported = (last.entry_bad + last.row_bad) > 0u;
        std::printf("  %-55s rows %llu (bad %llu), entries %llu (bad %llu)\n", c.name, (unsigned long long)last.rows,
                    (unsigned long long)last.row_bad, (unsigned long long)last.entries,
                    (unsigned long long)last.entry_bad);
        CHECK(reported == c.expect_report, "%s: reported %d, expected %d", c.name, int(reported), int(c.expect_report));
        CHECK(last.rows > 0u && last.entries > 0u, "%s: nothing compared", c.name);
    }
}

// ---- Ticket rules alone. ----
void test_partial_pass_failure() {
    C1PassState state;
    uint64_t gen = 0;
    uint32_t stops = 0;
    { TicketStep step(state, 1u, &gen, count_stop, &stops); step.finish(false); }
    CHECK(stops == 0u, "failure before launch");
    { TicketStep step(state, 1u, &gen, count_stop, &stops); state.launched = true; step.finish(true); }
    CHECK(stops == 0u, "successful partial step");
    { TicketStep step(state, 1u, &gen, count_stop, &stops); state.launched = true; step.finish(false); }
    CHECK(stops == 1u, "readback failure after partial launch must stop the mesh");
    { TicketStep step(state, 1u, &gen, count_stop, &stops); state.launched = true; }
    CHECK(stops == 2u, "unwinding after partial launch must stop the mesh");
}

void test_ticket() {
    Ticket t;
    uint32_t stops = 0u;
    uint64_t gen = 10u;
    const uint32_t e0 = t.epoch;
    {
        TicketStep s(t, 3u, &gen, count_stop, &stops);
        gen += 2u;
        CHECK(t.pass_epoch(3u) == e0 + 1u, "first step starts a new epoch");
        t.pass_launched();
        gen++;
        s.finish(true);
    }
    CHECK(t.valid && t.work_gen == gen, "a successful sharded step continues");
    {
        TicketStep s(t, 3u, &gen, count_stop, &stops);
        CHECK(t.pass_epoch(3u) == e0 + 1u, "consecutive step of the same sequence keeps the epoch");
        t.pass_launched();
        s.finish(true);
    }
    gen++;  // a batched step
    {
        TicketStep s(t, 3u, &gen, count_stop, &stops);
        CHECK(t.pass_epoch(3u) == e0 + 2u, "a touch in between flushes");
        t.pass_launched();
        s.finish(true);
    }
    { TicketStep s(t, 3u, &gen, count_stop, &stops); s.finish(true); }  // static path: no pass
    { TicketStep s(t, 3u, &gen, count_stop, &stops); CHECK(t.pass_epoch(3u) == e0 + 3u, "a step without the pass ends the cache"); t.pass_launched(); s.finish(true); }
    { TicketStep s(t, 3u, &gen, count_stop, &stops); t.pass_epoch(3u); t.pass_launched(); }  // exception / early return: not finished
    { TicketStep s(t, 3u, &gen, count_stop, &stops); CHECK(t.pass_epoch(3u) == e0 + 4u, "an unfinished step ends the cache"); t.pass_launched(); s.finish(true); }
    t.release(3u);
    { TicketStep s(t, 3u, &gen, count_stop, &stops); CHECK(t.pass_epoch(3u) == e0 + 5u, "release ends the cache"); t.pass_launched(); s.finish(true); }
    { TicketStep s(t, 4u, &gen, count_stop, &stops); CHECK(t.pass_epoch(4u) == e0 + 6u, "another sequence starts a new epoch"); t.pass_launched(); s.finish(true); }
    CHECK(t.pass_epoch(4u) == e0 + 7u, "a pass outside a C=1 decode step starts cold");
    { TicketStep s(t, 4u, &gen, count_stop, &stops); CHECK(t.pass_epoch(4u) == e0 + 8u, "and does not continue"); t.pass_launched(); s.finish(false); }
    { TicketStep s(t, 4u, &gen, count_stop, &stops); CHECK(t.pass_epoch(4u) == e0 + 9u, "a failed step ends the cache"); t.pass_launched(); s.finish(true); }
    CHECK(stops == 2u, "a step that failed after its pass asks to stop the mesh (unfinished and failed steps): %u",
          stops);
    { TicketStep s(t, 4u, &gen, count_stop, &stops); s.finish(false); }
    CHECK(stops == 2u, "a step that failed before any pass does not stop the mesh");

    // Two ranks, one rank-local failure after the pass (e.g. a failed token readback submission on rank 0): the
    // failing rank stops the mesh, so no later step can plan with the differing tickets.
    Ticket r0, r1;
    uint64_t g0 = 5u, g1 = 5u;
    uint32_t stop0 = 0u, stop1 = 0u;
    for (int step = 0; step < 3; step++) {
        TicketStep a(r0, 9u, &g0, count_stop, &stop0), b(r1, 9u, &g1, count_stop, &stop1);
        r0.pass_epoch(9u); r1.pass_epoch(9u);
        r0.pass_launched(); r1.pass_launched();
        a.finish(step != 2); b.finish(true);
    }
    CHECK(r0.valid != r1.valid && stop0 == 1u && stop1 == 0u,
          "rank-local post-pass failure: tickets differ (%d/%d) and only a mesh stop (%u) keeps them apart",
          int(r0.valid), int(r1.valid), stop0);

#if KIMI_MLA_LOCAL_MIRROR
    {
        TicketStep step(t, 4u, &gen, count_stop, &stops);
        t.arm_stop();
        step.finish(false);  // metadata upload failed before pass_launched
    }
    CHECK(stops == 3u && !t.valid, "cold-fill preparation failure must stop peers");
#endif

    Ticket w;
    w.epoch = 0xFFFFFFFFu;
    w.next_epoch();
    CHECK(w.epoch == 1u, "the epoch never takes the value 0 of a zeroed layer header");
}

template <uint32_t K, uint32_t P>
void test_script_family(const char* name) {
    uint64_t entries = 0u;
    uint32_t ident = 0u, flushes = 0u, steps = 0u;
    for (uint64_t seed = 1u; seed <= 6u; seed++) {
        const ScriptResult r = run_script<K, P>(seed * 7919u, TicketMode::engine, true);
        CHECK(!r.stale, "%s seed %llu: the engine rules served a stale row", name, (unsigned long long)seed);
        entries += r.entries;
        ident += r.identity_layers;
        flushes += r.flushes;
        steps += r.steps;
    }
    std::printf("  %s: %u steps, %llu attention entries identical to today's rows, %u epoch changes, %u identity layers\n",
                name, steps, (unsigned long long)entries, flushes, ident);
}

void test_mirror_startup() {
    namespace mirror = kimi::mla_mirror;
    struct Hello { uint32_t qpn[2][kWorld]{}; };
    std::array<Hello, kWorld> peers{};
    for (unsigned r = 0; r < kWorld; ++r) peers[r].qpn[1][r] = 1u;
    CHECK(kimi::comm::mirror_plan_vote(peers) == 0, "default window changed startup protocol");
    peers[0].qpn[1][0] = 0u;
    CHECK(kimi::comm::mirror_plan_vote(peers) == 0, "legacy/default mesh changed startup protocol");
    peers[5].qpn[1][5] = 2u;
    CHECK(kimi::comm::mirror_plan_vote(peers) < 0, "legacy rank admitted to custom plan vote");
    peers[0].qpn[1][0] = 1u;
    const int vote = kimi::comm::mirror_plan_vote(peers);
    CHECK(vote == 1, "one custom follower must request the vote for the whole mesh");
    // Inject plan failure on any subset of the six ranks, including a failed leader or follower alone.
    for (unsigned failures = 0; failures < (1u << kWorld); ++failures) {
        for (unsigned rank = 0; rank < kWorld; ++rank) {
            const bool local_fit = !(failures & (1u << rank));
            unsigned votes = 0;
            const auto rc = mirror::agree_plan(vote, local_fit, [&](const uint8_t* local, uint8_t* all) {
                ++votes;
                CHECK(*local == local_fit, "failed plan lost on rank %u", rank);
                *all = *local && !(failures & ~(1u << rank));
                return true;
            });
            CHECK(votes == 1 && rc == (failures ? KIMI_FAST_ERR_OOM : KIMI_FAST_OK),
                  "rank %u disagreed on plan failures 0x%x", rank, failures);
        }
    }
    const auto broken_link = [](const uint8_t*, uint8_t*) { return false; };
    CHECK(mirror::agree_plan(false, true, broken_link) == KIMI_FAST_OK &&
          mirror::agree_plan(false, false, broken_link) == KIMI_FAST_ERR_OOM, "default plan takes no vote");
    CHECK(mirror::agree_plan(true, true, broken_link) == KIMI_FAST_ERR_RDMA, "plan vote transport failure");

    constexpr uint64_t v7 = 5ull << 30, legacy = 210ull << 20;
    constexpr mirror::PrefillBudget budget{v7, legacy};
    for (bool v7_ready : {false, true}) {
        for (bool legacy_ready : {false, true}) {
            const uint64_t want = (v7_ready ? 0u : v7) + (legacy_ready ? 0u : legacy);
            CHECK(budget.outstanding(v7_ready, legacy_ready) == want, "outstanding prefill bytes");
            unsigned queries = 0;
            CHECK(budget.fits(v7_ready, legacy_ready, [&] { ++queries; return want; }), "exact prefill fit");
            CHECK(queries == unsigned(want != 0u), "queried headroom with fully reserved workspaces");
            if (want) CHECK(!budget.fits(v7_ready, legacy_ready, [&] { return want - 1; }),
                            "rank one byte short passed startup");
        }
    }
}

void test_above_mirror_capacity() {
    namespace mirror = kimi::mla_mirror;
    constexpr uint32_t layers = 24u, rows = 6144u;
    const uint32_t context = std::max(65536u, mirror::capacity + 1u);
    CHECK(!mirror::in_window(context), "long context selected the mirror");
    struct alignas(256) Block { unsigned char data[256]; };
    std::vector<Block> state(ArenaView::state_bytes(layers) / sizeof(Block));
    ArenaView cache;
    cache.bind(state.data(), layers);
    CHECK(cache.rows_total == kUniqueRows + layers * rows &&
          cache.pool_bytes(layers) == (162ull << 20), "long-context row-cache capacity");

    std::vector<uint64_t> keys;
    for (uint32_t pos = context - rows; pos < context; ++pos)
        keys.push_back(make_key(pos / kPageToks, pos / kPageToks, pos % kPageToks));
    Union u(std::move(keys));
    const uint32_t epoch = 1u;
    auto plan = cache.plan_args(layers - 1u, u.keys.data(), u.meta, u.offs, u.cnts, &epoch, nullptr, kWorld);
    emulate_plan<EnginePlan>(plan);
    CHECK(!cache.miss_meta[kMetaIdentity] && cache.miss_meta[kMetaRows] == rows &&
          cache.row_of_u[rows - 1u] == cache.rows_total - 1u, "last cache slot unreachable");
    emulate_plan<EnginePlan>(plan);
    CHECK(cache.miss_meta[kMetaRows] == 0u, "repeated full layer must hit all 6144 rows");
}

void test_mirror_plan() {
    namespace mirror = kimi::mla_mirror;
    const uint32_t first = mirror::first_length, cap = mirror::capacity;
    static_assert(mirror::min_local_kv_pages(65536u, 6u) == 43u);
    static_assert(mirror::min_local_kv_pages(0u, 6u) == 3u);
    CHECK(!mirror::in_window(first - 1) && mirror::in_window(first) && mirror::in_window(cap) &&
          !mirror::in_window(cap + 1), "mirror window");
    CHECK(mirror::bytes(0u) == 0u &&
          mirror::bytes(24u) == (432ull << 20u) * cap / 16384u + (KIMI_MLA_LOCAL_MIRROR_CHECK ? 256u : 0u),
          "mirror arena size");
    uint32_t valid = cap - 8;
    CHECK(mirror::append_slice(valid, cap - 8, 1) && mirror::append_slice(valid, cap - 7, 5) && valid == cap - 2,
          "split accepted path");
    CHECK(!mirror::append_slice(valid, cap - 1, 1) && !valid && !mirror::append_slice(valid, 0, 1),
          "discontinuous or cold append");
    valid = cap - 2;
    CHECK(mirror::append_slice(valid, cap - 2, 2) && valid == cap &&
          mirror::append_slice(valid, cap, 1) && !valid, "capacity crossing");
    auto owner = [](uint32_t gp, uint32_t lp, uint32_t world) { return ((gp & (1u << 30)) ? lp : gp) % world; };
    for (bool skew : {false, true}) {
        uint32_t table[mirror::capacity / mirror::page_size];
        for (uint32_t p = 0; p < cap / mirror::page_size; ++p)
            table[p] = skew ? 5u : ((p % 3 == 0) ? (1u << 30 | 7u) : p % 17u);
        for (uint32_t n : {first, std::min(cap, 32769u), cap - 1, cap}) {
            for (uint32_t start = 0; start < n; start += mirror::chunk_rows) {
                const uint32_t count = std::min(n - start, mirror::chunk_rows);
                mirror::FillPlan plan{};
                plan.build(table, start / 256, count, 6, owner);
                uint32_t cursor = 0, peak = 0;
                for (uint32_t r = 0; r < 6; ++r) {
                    const uint32_t base = cursor;
                    CHECK(plan.offsets[r] == cursor, "owner offset");
                    for (uint32_t pos = start; pos < start + count; ++pos) {
                        const uint32_t p = pos / 256, local = (pos - start) / 256;
                        if (owner(table[p], p, 6) != r) continue;
                        CHECK(plan.gp[local] == table[p] && plan.packed[local] + pos % 256 == cursor, "packed row");
                        ++cursor;
                    }
                    CHECK(plan.counts[r] == cursor - base, "owner count");
                    peak = std::max(peak, cursor - base);
                }
                CHECK(cursor == count && plan.peak == peak && plan.first_page == start / 256 &&
                      plan.pages == (count + 255) / 256, "fill bounds");
            }
        }
    }
}

}  // namespace

#if KIMI_LONGCTX_CTRL_SLIM
static void test_longctx_ctrl() {
    using namespace kimi::longctx;
    for (unsigned config = 0; config < 4096; ++config) {
        uint8_t result = 0xff;
        unsigned lowest = 3;
        for (unsigned r = 0; r < 6; ++r) {
            unsigned mode = (config >> (2 * r)) & 3u;
            // 0 failed, 1 legacy succeeds, 2 compact, 3 compact + check.
            result &= ready_vote(mode != 0, mode >= 2, mode == 3);
            lowest = std::min(lowest, mode);
        }
        const unsigned expected[4] = {0u, 1u, 1u | slim_bit, 1u | slim_bit | check_bit};
        CHECK(result == expected[lowest], "six-rank readiness mask %u: got %u", config, result);
    }
    const uint32_t depths[] = {0, 1, 1, 2};
    for (uint32_t base : {2049u, 32768u, 131072u, 2097151u}) {
        CHECK(position(base - 1, base, depths, 4) == base - 1, "committed position");
        CHECK(position(0xffffffffu, base, depths, 4) == 0xffffffffu, "padding position");
        CHECK(position(0x80000004u, base, depths, 4) == 0xffffffffu, "out-of-range staged position");
        for (uint32_t j = 0; j < 4; ++j) {
            CHECK(position(0x80000000u | j, base, depths, 4) == base + depths[j], "tree position");
            CHECK(position(0x80000000u | j, base, nullptr, 4) == base + j, "linear position");
        }
    }
}
#endif

int main() {
#if KIMI_LONGCTX_CTRL_SLIM
    std::printf("[TEST] six-rank format agreement and DSA position reconstruction\n");
    test_longctx_ctrl();
#endif
    test_mirror_startup();
    test_mirror_plan();
    test_above_mirror_capacity();
    std::printf("[TEST] ticket rules\n");
    test_ticket();
    test_partial_pass_failure();
    std::printf("[TEST] plan versus the sequential policy reference\n");
    test_reference<1u, 1024u>(11u);
    test_reference<2u, 1024u>(12u);
    test_reference<4u, 1024u>(13u);
    test_reference<1u, kPoolRows>(14u);
    test_reference<4u, kPoolRows>(15u);
    std::printf("[TEST] exactness over random event scripts (page reuse, switches, batched steps, overflow)\n");
    test_script_family<1u, 1024u>("K=1 P=1024");
    test_script_family<2u, 1024u>("K=2 P=1024");
    test_script_family<4u, 1024u>("K=4 P=1024");
    test_script_family<1u, kPoolRows>("K=1 P=6144");
    std::printf("[TEST] every epoch value repeats, headers cleared at release: still exact\n");
    for (uint64_t seed = 1u; seed <= 6u; seed++) {
        const ScriptResult r = run_script<1u, 1024u>(seed * 7919u, TicketMode::epoch_repeats, true);
        CHECK(!r.stale, "epoch_repeats seed %llu: a stale row was served", (unsigned long long)seed);
    }
    std::printf("  no stale row over 6 scripts\n");
    std::printf("[TEST] check-build comparison with deliberate faults (reference in separate scratch)\n");
    test_check_model();
    std::printf("[TEST] negative controls (must serve stale rows)\n");
    bool stale_release = false, stale_never = false;
    for (uint64_t seed = 1u; seed <= 6u; seed++) {
        stale_release = run_script<1u, 1024u>(seed * 7919u, TicketMode::no_release_rule, false).stale || stale_release;
        stale_never   = run_script<1u, 1024u>(seed * 7919u, TicketMode::never_flush, false).stale || stale_never;
    }
    CHECK(stale_release, "a cache without the release rule never served a stale row: the script cannot see ABA");
    CHECK(stale_never, "a cache that never changes its epoch never served a stale row");
    std::printf("  without the release rule: %s; without any flush: %s\n", stale_release ? "stale rows served" : "none",
                stale_never ? "stale rows served" : "none");
    std::printf("[TEST] wire bytes versus the overlap probe's accounting (synthetic ~80 %% overlap)\n");
    test_bytes<1u>(21u);
    test_bytes<2u>(22u);
    test_bytes<4u>(23u);
    if (g_fail != 0) {
        std::printf("[FAIL] %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("[PASS] remote-KV cache host model\n");
    return 0;
}
